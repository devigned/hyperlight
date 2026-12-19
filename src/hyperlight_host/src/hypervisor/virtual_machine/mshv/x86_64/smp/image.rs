// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! ELF segment loading, canonical Stage-1 page tables, per-boot writable
//! segment privatization, and reusable sealed initrd backings for MSHV SMP.

use std::ops::Range;

use hyperlight_common::layout::scratch_base_gpa;
use hyperlight_common::vmem::{BasicMapping, PAGE_SIZE};
use mshv_bindings::{MSHV_SET_MEM_BIT_EXECUTABLE, MSHV_SET_MEM_BIT_WRITABLE, mshv_user_mem_region};

use super::Partition;
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    X86ApStart, check_sealed_initrd_lengths, contains_x86_smp_va, initialize_x86_smp_scratch,
    parse_and_stage_x86_smp_elf, validate_x86_ap_start, validate_x86_bsp_init_halt,
};
use crate::mem::layout::SandboxMemoryLayout;
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, GuestSharedMemory, HostSharedMemory, ReadonlySharedMemory, SharedMemory,
};
use crate::sandbox::snapshot::paused::{
    SparsePageBlob, SparsePageBuilder, decode_scalar_out_bytes, verify_sparse_readonly_range,
};
use crate::{Result, new_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Privatization {
    /// Share read-only segments via `ReadonlySharedMemory` and copy writable
    /// segments into private `GuestSharedMemory` per boot.
    Eager,
    /// Copy all segments into private host-writable memory so GDB software
    /// breakpoints (`0xCC`) mutate only this sandbox's private code pages.
    #[cfg(gdb)]
    DebugPrivate,
}

pub(super) struct Image {
    pub(super) elf_sha256: [u8; 32],
    pub(super) guest_features: u64,
    pub(super) stopped_move_capable: bool,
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

/// Immutable page-padded initrd archive backed by host-pinnable shared memory
/// (`PROT_READ | PROT_WRITE` on the host, read-only NX in guest Stage-2 EPT)
/// with a cached SHA-256 digest for reuse across MSHV SMP sandboxes.
#[derive(Clone, Debug)]
pub struct SealedMshvSmpInitrd {
    memory: ReadonlySharedMemory,
    orig_len: usize,
    padded_sha256: [u8; 32],
}

const _: () = {
    fn assert_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    let _ = assert_traits::<SealedMshvSmpInitrd>;
};

impl SealedMshvSmpInitrd {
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
    sha256: [u8; 32],
}

impl Initrd {
    pub(super) const fn gpa_and_sha256(&self) -> (u64, [u8; 32]) {
        (self.gpa, self.sha256)
    }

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
        sealed: SealedMshvSmpInitrd,
    ) -> Result<Initrd> {
        let len = self.layout.smp_initrd_slot_size(gpa, sealed.orig_len())?;
        if len != sealed.padded_len() {
            return Err(new_error!("sealed MSHV SMP initrd slot length mismatch"));
        }
        Ok(Initrd {
            gpa,
            sha256: sealed.padded_sha256,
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
            elf_sha256: parsed.elf_sha256,
            guest_features: parsed.guest_features,
            stopped_move_capable: parsed.stopped_move_capable,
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

    pub(super) fn baseline_len(&self) -> usize {
        self.template.mem_size()
    }

    pub(super) fn contains(&self, va: u64, writable: bool, executable: bool) -> bool {
        contains_x86_smp_va(self.base, &self.segments, va, writable, executable)
    }

    /// Decode an immutable 32-bit scalar `OUT` (`0xEF` or `0xE7 ib`) at flat `rip`,
    /// returning `(insn_len, expected_gpa)` inside the sealed read-only `.text` segment.
    pub(super) fn decode_scalar_out(
        &self,
        rip: u64,
        rdx: u64,
        port: u16,
        cpu_id: usize,
        startup: bool,
    ) -> Result<(u64, u64)> {
        let invalid = || crate::HyperlightError::InvalidPausedMachine {
            reason: "scalar OUT RIP is outside immutable executable image memory",
        };
        let offset = rip
            .checked_sub(self.base)
            .and_then(|off| usize::try_from(off).ok())
            .ok_or_else(invalid)?;
        let (range, _) = self
            .segments
            .iter()
            .find(|(r, p)| p.executable && !p.writable && r.contains(&offset))
            .ok_or_else(invalid)?;
        let slice = self
            .template
            .as_slice()
            .get(offset..range.end)
            .ok_or_else(invalid)?;
        let insn_len = decode_scalar_out_bytes(slice, rdx, port, cpu_id, startup)?;
        offset
            .checked_add(usize::try_from(insn_len)?)
            .filter(|&end| end <= range.end)
            .ok_or_else(invalid)?;
        let expected_gpa = (self.layout.get_guest_code_gpa() as u64)
            .checked_add(offset as u64)
            .ok_or_else(invalid)?;
        Ok((insn_len, expected_gpa))
    }

    /// Stage same-GPA ELF mappings from sparse stopped-machine pages onto a fresh MSHV partition.
    pub(super) fn attach_paused(
        &self,
        mut partition: Partition,
        live_image: &SparsePageBlob,
        initrd: Option<&Initrd>,
    ) -> Result<Partition> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        if partition.image.is_some()
            || partition.scratch.mem_size() != self.layout.get_scratch_size()
            || partition.count != self.layout.get_transport_arena().num_vcpus()
            || partition.scratch_gpa != scratch_base_gpa(partition.scratch.mem_size())
        {
            return Err(invalid(
                "incompatible destination MSHV SMP partition for paused image",
            ));
        }
        let source = self.template.as_slice();
        live_image.validate_with_len(source.len())?;
        let mut cursor = 0usize;
        for (range, perms) in &self.segments {
            if perms.writable {
                verify_sparse_readonly_range(live_image, source, cursor..range.start)?;
                cursor = range.end;
            }
        }
        verify_sparse_readonly_range(live_image, source, cursor..source.len())?;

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
        let mut backing = Backing {
            template: self.template.clone(),
            writable,
        };

        let code_gpa = self.layout.get_guest_code_gpa() as u64;
        for (r, perms) in &self.segments {
            let addr = match (&mut backing.writable, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), _) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    addr
                }
                (_, false) => backing.template.base_addr() + r.start,
                (Writable::Eager(copies), true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    addr
                }
            };
            let mut flags = 0u8;
            if perms.writable {
                flags |= 1 << MSHV_SET_MEM_BIT_WRITABLE;
            }
            if perms.executable {
                flags |= 1 << MSHV_SET_MEM_BIT_EXECUTABLE;
            }
            let region = mshv_user_mem_region {
                guest_pfn: (code_gpa + r.start as u64) / PAGE_SIZE as u64,
                size: r.len() as u64,
                userspace_addr: addr as u64,
                flags,
                ..Default::default()
            };
            partition
                .vm
                .map_user_memory(region)
                .map_err(|e| new_error!("map paused MSHV SMP image span: {e}"))?;
        }
        partition.image = Some(backing);

        if let Some(initrd) = initrd {
            let mem = partition.initrd.insert(initrd.memory.clone());
            let region = mshv_user_mem_region {
                guest_pfn: initrd.gpa / PAGE_SIZE as u64,
                size: mem.mem_size() as u64,
                userspace_addr: mem.base_addr() as u64,
                flags: 0,
                ..Default::default()
            };
            partition
                .vm
                .map_user_memory(region)
                .map_err(|e| new_error!("map paused MSHV SMP initrd: {e}"))?;
        }

        Ok(partition)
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
            return Err(new_error!("incompatible MSHV SMP partition for ELF image"));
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
        let backing = partition.image.insert(Backing {
            template: self.template.clone(),
            writable,
        });

        let code_gpa = self.layout.get_guest_code_gpa() as u64;
        for (r, perms) in &self.segments {
            let addr = match (&mut backing.writable, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), _) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    addr
                }
                (_, false) => backing.template.base_addr() + r.start,
                (Writable::Eager(copies), true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    addr
                }
            };
            let mut flags = 0u8;
            if perms.writable {
                flags |= 1 << MSHV_SET_MEM_BIT_WRITABLE;
            }
            if perms.executable {
                flags |= 1 << MSHV_SET_MEM_BIT_EXECUTABLE;
            }
            let region = mshv_user_mem_region {
                guest_pfn: (code_gpa + r.start as u64) / PAGE_SIZE as u64,
                size: r.len() as u64,
                userspace_addr: addr as u64,
                flags,
                ..Default::default()
            };
            partition
                .vm
                .map_user_memory(region)
                .map_err(|e| new_error!("map MSHV SMP image span: {e}"))?;
        }

        if let Some(initrd) = initrd {
            let mem = partition.initrd.insert(initrd.memory.clone());
            let region = mshv_user_mem_region {
                guest_pfn: initrd.gpa / PAGE_SIZE as u64,
                size: mem.mem_size() as u64,
                userspace_addr: mem.base_addr() as u64,
                flags: 0,
                ..Default::default()
            };
            partition
                .vm
                .map_user_memory(region)
                .map_err(|e| new_error!("map MSHV SMP initrd: {e}"))?;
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

impl Partition {
    /// Capture sparse live image pages for a stopped-machine move in a single pass.
    ///
    /// # Safety
    ///
    /// All vCPU workers and host callbacks must have stopped and joined.
    pub(super) unsafe fn capture_live_image_sparse(
        &mut self,
        image: &Image,
    ) -> Result<SparsePageBlob> {
        let template = image.template.as_slice();
        let mut builder = SparsePageBuilder::new(template.len())?;
        let backing = self
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing MSHV image backing"))?;
        let mut cursor = 0usize;
        match &mut backing.writable {
            Writable::Eager(copies) => {
                let writable_segs = image.segments.iter().filter(|(_, perms)| perms.writable);
                for ((range, _), copy) in writable_segs.zip(copies.iter_mut()) {
                    if cursor < range.start {
                        builder.push_slice(&template[cursor..range.start])?;
                    }
                    copy.with_contents(|src| builder.push_slice(src))??;
                    cursor = range.end;
                }
            }
            #[cfg(gdb)]
            Writable::DebugAll(copies) => {
                for ((range, _), copy) in image.segments.iter().zip(copies.iter_mut()) {
                    if cursor < range.start {
                        builder.push_slice(&template[cursor..range.start])?;
                    }
                    copy.with_contents(|src| builder.push_slice(src))??;
                    cursor = range.end;
                }
            }
        }
        if cursor < template.len() {
            builder.push_slice(&template[cursor..])?;
        }
        builder.finish()
    }
}
