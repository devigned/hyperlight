// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! ELF segment loading, canonical Stage-1 page tables, per-boot writable
//! segment privatization, and reusable sealed initrd backings for WHP SMP.

use std::ops::Range;

use hyperlight_common::layout::scratch_base_gpa;
use hyperlight_common::vmem::{BasicMapping, PAGE_SIZE};

use super::Partition;
use crate::bindings::{
    WHV_MAP_GPA_RANGE_FLAGS, WHvMapGpaRangeFlagExecute, WHvMapGpaRangeFlagRead,
    WHvMapGpaRangeFlagWrite,
};
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    X86ApStart, check_sealed_initrd_lengths, initialize_x86_smp_scratch,
    parse_and_stage_x86_smp_elf, validate_x86_ap_start, validate_x86_bsp_init_halt,
};
use crate::mem::layout::SandboxMemoryLayout;
use crate::mem::memory_region::SurrogateMapping;
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, GuestSharedMemory, HostSharedMemory, ReadonlySharedMemory, SharedMemory,
};
use crate::{Result, new_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Privatization {
    /// Share read-only segments via `ReadonlySharedMemory` (`SurrogateMapping::ReadOnlyFile`)
    /// and copy writable segments into private `GuestSharedMemory` per boot.
    Eager,
    /// Copy all segments into private host-writable memory so GDB software
    /// breakpoints (`0xCC`) mutate only this sandbox's private code pages.
    #[cfg(gdb)]
    DebugPrivate,
}

pub(super) struct Image {
    template: ReadonlySharedMemory,
    #[cfg(gdb)]
    debug_private_all: bool,
    segments: Vec<(Range<usize>, BasicMapping)>,
    pub(super) base: u64,
    pub(super) entry: u64,
    pub(super) cpl0_syscall_entry: Option<u64>,
    pub(super) layout: SandboxMemoryLayout,
    tables: Box<[u8]>,
}

/// Immutable page-padded initrd archive backed by a Windows file-mapping
/// section (`SurrogateMapping::ReadOnlyFile` `PAGE_READONLY` in the surrogate
/// process, read-only NX in guest Stage-2 EPT) with a cached SHA-256 digest.
#[derive(Clone, Debug)]
pub struct SealedWhpSmpInitrd {
    memory: ReadonlySharedMemory,
    orig_len: usize,
    padded_sha256: [u8; 32],
}

const _: () = {
    fn assert_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    let _ = assert_traits::<SealedWhpSmpInitrd>;
};

impl SealedWhpSmpInitrd {
    /// Stage `bytes` into an immutable page-padded backing and cache its SHA-256 digest.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        use sha2::{Digest, Sha256};

        let orig_len = bytes.len();
        let padded_len = check_sealed_initrd_lengths(orig_len)?;
        let mut staged = ExclusiveSharedMemory::new(padded_len)?;
        staged.copy_from_slice(bytes, 0)?;
        let memory = staged.freeze(padded_len)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let pad = padded_len - orig_len;
        if pad != 0 {
            hasher.update(&[0u8; PAGE_SIZE][..pad]);
        }
        Ok(Self {
            memory,
            orig_len,
            padded_sha256: hasher.finalize().into(),
        })
    }

    /// Stream `path` into an immutable page-padded backing and cache its SHA-256 digest.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use std::io::Read;

        use sha2::{Digest, Sha256};

        let mut src = std::fs::File::open(path.as_ref())?;
        let orig_len = usize::try_from(src.metadata()?.len())
            .map_err(|_| new_error!("SMP initrd file exceeds addressable range"))?;
        let padded_len = check_sealed_initrd_lengths(orig_len)?;
        let mut staged = ExclusiveSharedMemory::new(padded_len)?;
        let mut hasher = Sha256::new();
        {
            let dst = &mut staged.as_mut_slice()[..orig_len];
            let mut written = 0usize;
            while written < orig_len {
                let n = src.read(&mut dst[written..])?;
                if n == 0 {
                    return Err(new_error!("SMP initrd file truncated during seal"));
                }
                hasher.update(&dst[written..written + n]);
                written += n;
            }
        }
        if src.read(&mut [0u8; 1])? != 0 {
            return Err(new_error!("SMP initrd file grew during seal"));
        }
        let pad = padded_len - orig_len;
        if pad != 0 {
            hasher.update(&[0u8; PAGE_SIZE][..pad]);
        }
        let memory = staged.freeze(padded_len)?;
        Ok(Self {
            memory,
            orig_len,
            padded_sha256: hasher.finalize().into(),
        })
    }

    /// Unpadded archive byte length supplied by the caller.
    pub const fn orig_len(&self) -> usize {
        self.orig_len
    }

    /// Page-aligned Stage-2 mapping byte length.
    pub fn padded_len(&self) -> usize {
        self.memory.mem_size()
    }

    /// SHA-256 digest of the zero-padded `padded_len` archive bytes.
    pub const fn padded_sha256(&self) -> [u8; 32] {
        self.padded_sha256
    }

    #[cfg(test)]
    pub(super) fn as_padded_slice(&self) -> &[u8] {
        self.memory.as_slice()
    }
}

#[derive(Clone)]
pub(super) struct Initrd {
    gpa: u64,
    memory: ReadonlySharedMemory,
}

#[cfg(any(crashdump, gdb))]
impl Initrd {
    #[cfg(crashdump)]
    pub(super) fn byte_len(&self) -> usize {
        self.memory.mem_size()
    }

    #[cfg(gdb)]
    pub(super) fn debug_span(&self) -> (u64, usize, usize) {
        (self.gpa, self.memory.base_addr(), self.memory.mem_size())
    }
}

pub(super) struct Backing {
    template: ReadonlySharedMemory,
    writable: Writable,
}

enum Writable {
    Eager(Vec<GuestSharedMemory>),
    #[cfg(gdb)]
    DebugAll(Vec<GuestSharedMemory>),
}

#[cfg(gdb)]
impl Backing {
    pub(super) fn debug_all_bases(&self) -> Option<Box<[usize]>> {
        match &self.writable {
            Writable::DebugAll(copies) => Some(copies.iter().map(|c| c.base_addr()).collect()),
            _ => None,
        }
    }
}

impl Image {
    pub(super) fn attach_sealed_initrd(
        &self,
        gpa: u64,
        sealed: SealedWhpSmpInitrd,
    ) -> Result<Initrd> {
        let len = self.layout.smp_initrd_slot_size(gpa, sealed.orig_len())?;
        if len != sealed.padded_len() {
            return Err(new_error!("sealed WHP SMP initrd slot length mismatch"));
        }
        Ok(Initrd {
            gpa,
            memory: sealed.memory,
        })
    }

    #[allow(deprecated)]
    pub(super) fn load(
        bytes: Vec<u8>,
        config: crate::sandbox::SandboxConfiguration,
        mode: Privatization,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        let parsed = parse_and_stage_x86_smp_elf(bytes, config, cpl0_syscalls)?;
        #[cfg(gdb)]
        let debug_private_all = matches!(mode, Privatization::DebugPrivate);
        #[cfg(not(gdb))]
        let _ = mode;
        let template = parsed.staged.freeze(parsed.staged_len)?;
        Ok(Self {
            template,
            #[cfg(gdb)]
            debug_private_all,
            segments: parsed.segments,
            base: parsed.base,
            entry: parsed.entry,
            cpl0_syscall_entry: parsed.cpl0_syscall_entry,
            layout: parsed.layout,
            tables: parsed.tables,
        })
    }

    pub(super) fn initialize_scratch(&self, scratch: &mut ExclusiveSharedMemory) -> Result<()> {
        initialize_x86_smp_scratch(&self.layout, &self.tables, scratch)
    }

    pub(super) fn validate_bsp_init(
        &self,
        mailbox: &HostSharedMemory,
        dispatch_rip: u64,
        dispatch_rsp: u64,
    ) -> Result<()> {
        validate_x86_bsp_init_halt(
            self.base,
            &self.segments,
            &self.layout,
            mailbox,
            dispatch_rip,
            dispatch_rsp,
        )
    }

    pub(super) fn ap_start(&self, id: u8, block: [u64; 8]) -> Result<X86ApStart> {
        validate_x86_ap_start(
            self.base,
            &self.segments,
            self.layout.get_transport_arena().num_vcpus(),
            id,
            block,
        )
    }

    #[cfg(crashdump)]
    pub(super) fn baseline_len(&self) -> usize {
        self.template.mem_size()
    }

    pub(super) fn attach(
        &self,
        mut partition: Partition,
        initrd: Option<&Initrd>,
    ) -> Result<Partition> {
        if partition.image.is_some()
            || partition.scratch.mem_size() != self.layout.get_scratch_size()
            || partition.count != self.layout.get_transport_arena().num_vcpus()
            || partition.scratch_gpa != scratch_base_gpa(partition.scratch.mem_size())
        {
            return Err(new_error!("incompatible WHP SMP partition for ELF image"));
        }

        let writable = {
            #[cfg(gdb)]
            {
                if self.debug_private_all {
                    Writable::DebugAll(Vec::with_capacity(self.segments.len()))
                } else {
                    Writable::Eager(Vec::new())
                }
            }
            #[cfg(not(gdb))]
            {
                Writable::Eager(Vec::new())
            }
        };
        partition.image = Some(Backing {
            template: self.template.clone(),
            writable,
        });

        let code_gpa = self.layout.get_guest_code_gpa() as u64;
        for (r, perms) in &self.segments {
            let mut flags: WHV_MAP_GPA_RANGE_FLAGS = WHvMapGpaRangeFlagRead;
            if perms.writable {
                flags |= WHvMapGpaRangeFlagWrite;
            }
            if perms.executable {
                flags |= WHvMapGpaRangeFlagExecute;
            }

            let (host_base, sub_off, mapping_kind) = {
                let backing = partition
                    .image
                    .as_mut()
                    .ok_or_else(|| new_error!("missing WHP SMP image backing"))?;
                match (&mut backing.writable, perms.writable) {
                    #[cfg(gdb)]
                    (Writable::DebugAll(copies), _) => {
                        let mut copy = ExclusiveSharedMemory::new(r.len())?;
                        copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                        let (_, guest) = copy.build();
                        let hb = guest.host_region_base();
                        copies.push(guest);
                        (hb, 0usize, SurrogateMapping::SandboxMemory)
                    }
                    (_, false) => (
                        backing.template.host_region_base(),
                        r.start,
                        SurrogateMapping::ReadOnlyFile,
                    ),
                    (Writable::Eager(copies), true) => {
                        let mut copy = ExclusiveSharedMemory::new(r.len())?;
                        copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                        let (_, guest) = copy.build();
                        let hb = guest.host_region_base();
                        copies.push(guest);
                        (hb, 0usize, SurrogateMapping::SandboxMemory)
                    }
                }
            };
            partition.map_gpa_span(
                host_base,
                sub_off,
                code_gpa + r.start as u64,
                r.len(),
                flags,
                mapping_kind,
            )?;
        }

        if let Some(initrd) = initrd {
            let mem = initrd.memory.clone();
            let hb = mem.host_region_base();
            let len = mem.mem_size();
            partition.initrd = Some(mem);
            partition.map_gpa_span(
                hb,
                0,
                initrd.gpa,
                len,
                WHvMapGpaRangeFlagRead,
                SurrogateMapping::ReadOnlyFile,
            )?;
        }

        Ok(partition)
    }

    #[cfg_attr(not(any(crashdump, gdb)), allow(dead_code))]
    pub(super) fn resolve_host_range(
        &self,
        backing: &Backing,
        scratch: &HostSharedMemory,
        initrd: Option<&Initrd>,
        gpa: u64,
        len: usize,
    ) -> Option<(Range<usize>, bool)> {
        if len == 0 {
            return None;
        }
        let end_gpa = gpa.checked_add(u64::try_from(len).ok()?)?;

        let scratch_base = scratch_base_gpa(scratch.mem_size());
        let scratch_end = scratch_base.checked_add(scratch.mem_size() as u64)?;
        if gpa >= scratch_base && end_gpa <= scratch_end {
            let off = usize::try_from(gpa - scratch_base).ok()?;
            let host = scratch.base_addr().checked_add(off)?;
            return Some((host..host.checked_add(len)?, true));
        }

        let code_base = self.layout.get_guest_code_gpa() as u64;
        let code_end = code_base.checked_add(self.template.mem_size() as u64)?;
        if gpa >= code_base && end_gpa <= code_end {
            let off = usize::try_from(gpa - code_base).ok()?;
            let off_end = off.checked_add(len)?;
            let (seg_idx, (r, perms)) = self
                .segments
                .iter()
                .enumerate()
                .find(|(_, (r, _))| r.start <= off && off_end <= r.end)?;
            #[cfg(gdb)]
            if let Writable::DebugAll(copies) = &backing.writable {
                let host = copies
                    .get(seg_idx)?
                    .base_addr()
                    .checked_add(off - r.start)?;
                return Some((host..host.checked_add(len)?, perms.writable));
            }
            let _ = seg_idx;
            if !perms.writable {
                let host = backing.template.base_addr().checked_add(off)?;
                return Some((host..host.checked_add(len)?, false));
            }
            let writable_idx = self
                .segments
                .iter()
                .take_while(|(sr, _)| sr.start < r.start)
                .filter(|(_, sp)| sp.writable)
                .count();
            #[cfg(gdb)]
            let Writable::Eager(copies) = &backing.writable else {
                return None;
            };
            #[cfg(not(gdb))]
            let Writable::Eager(copies) = &backing.writable;
            let host = copies
                .get(writable_idx)?
                .base_addr()
                .checked_add(off - r.start)?;
            return Some((host..host.checked_add(len)?, true));
        }

        if let Some(initrd) = initrd {
            let initrd_end = initrd.gpa.checked_add(initrd.memory.mem_size() as u64)?;
            if gpa >= initrd.gpa && end_gpa <= initrd_end {
                let off = usize::try_from(gpa - initrd.gpa).ok()?;
                let host = initrd.memory.base_addr().checked_add(off)?;
                return Some((host..host.checked_add(len)?, false));
            }
        }

        None
    }

    #[cfg(gdb)]
    pub(super) fn resolve_debug_range(
        &self,
        debug_bases: &[usize],
        scratch_span: (usize, usize),
        initrd_span: Option<(u64, usize, usize)>,
        gpa: u64,
        len: usize,
        allow_code_bp: bool,
    ) -> Option<(Range<usize>, bool)> {
        if len == 0 {
            return None;
        }
        let end_gpa = gpa.checked_add(u64::try_from(len).ok()?)?;

        let (scratch_host_base, scratch_len) = scratch_span;
        let scratch_base = scratch_base_gpa(scratch_len);
        let scratch_end = scratch_base.checked_add(scratch_len as u64)?;
        if gpa >= scratch_base && end_gpa <= scratch_end {
            let off = usize::try_from(gpa - scratch_base).ok()?;
            let host = scratch_host_base.checked_add(off)?;
            return Some((host..host.checked_add(len)?, true));
        }

        let code_base = self.layout.get_guest_code_gpa() as u64;
        let code_end = code_base.checked_add(self.template.mem_size() as u64)?;
        if gpa >= code_base && end_gpa <= code_end {
            let off = usize::try_from(gpa - code_base).ok()?;
            let off_end = off.checked_add(len)?;
            let (seg_idx, (r, perms)) = self
                .segments
                .iter()
                .enumerate()
                .find(|(_, (r, _))| r.start <= off && off_end <= r.end)?;
            let host = debug_bases.get(seg_idx)?.checked_add(off - r.start)?;
            let writable = perms.writable || (allow_code_bp && perms.executable);
            return Some((host..host.checked_add(len)?, writable));
        }

        if let Some((initrd_gpa, initrd_host, initrd_len)) = initrd_span {
            let initrd_end = initrd_gpa.checked_add(initrd_len as u64)?;
            if gpa >= initrd_gpa && end_gpa <= initrd_end {
                let off = usize::try_from(gpa - initrd_gpa).ok()?;
                let host = initrd_host.checked_add(off)?;
                return Some((host..host.checked_add(len)?, false));
            }
        }

        None
    }
}
