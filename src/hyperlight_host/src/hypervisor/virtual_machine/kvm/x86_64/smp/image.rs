// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! ELF segment loading, canonical page tables, `HostCow` memfd backing, and initrd slots.

use std::ops::Range;

use hyperlight_common::layout::{XAPIC_BASE_GPA, scratch_base_gva};
use hyperlight_common::vmem::{self, BasicMapping, Mapping, MappingKind, MmioMapping, PAGE_SIZE};
use kvm_bindings::{KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY, kvm_userspace_memory_region};

use super::Partition;
use crate::mem::elf::ElfInfo;
use crate::mem::layout::SandboxMemoryLayout;
use crate::mem::mgr::GuestPageTableBuffer;
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, GuestSharedMemory, PrivateFileView, ReadonlySharedMemory, SharedMemory,
};
use crate::{Result, new_error};

/// How a partition gets private copies of writable ELF pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Privatization {
    /// Copy every writable page into fresh anonymous memory per boot.
    #[cfg_attr(not(test), allow(dead_code))]
    Eager,
    /// Copy all segments into private host-writable memory so GDB software
    /// breakpoints mutate only this sandbox's private code pages.
    #[cfg(gdb)]
    DebugPrivate,
    /// Map a sealed baseline file privately. Pages are copied on first
    /// write and discarded on reset. Falls back to `Eager` when the host
    /// cannot create a sealed memfd.
    HostCow,
}

pub(super) struct Image {
    pub(super) elf_sha256: [u8; 32],
    pub(super) guest_features: u64,
    pub(super) stopped_move_capable: bool,
    template: ReadonlySharedMemory,
    /// Sealed baseline behind `template` under [`Privatization::HostCow`].
    baseline: Option<std::fs::File>,
    #[cfg(gdb)]
    debug_private_all: bool,
    segments: Vec<(Range<usize>, BasicMapping)>,
    pub(super) base: u64,
    pub(super) entry: u64,
    pub(super) cpl0_syscall_entry: Option<u64>,
    pub(super) layout: SandboxMemoryLayout,
    tables: Box<[u8]>,
}

/// Immutable page-padded initrd archive sealed once into a read-only `memfd`
/// with a precomputed SHA-256 digest for zero-copy reuse across KVM SMP sandboxes.
#[derive(Clone, Debug)]
pub struct SealedKvmSmpInitrd {
    memory: ReadonlySharedMemory,
    orig_len: usize,
    padded_sha256: [u8; 32],
}

const _: () = {
    fn assert_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    let _ = assert_traits::<SealedKvmSmpInitrd>;
};

impl SealedKvmSmpInitrd {
    fn check_lengths(orig_len: usize) -> Result<usize> {
        use crate::mem::layout::KVM_SMP_HIGH_INITRD_LIMIT;

        if orig_len == 0 {
            return Err(new_error!("SMP initrd must not be empty"));
        }
        orig_len
            .checked_next_multiple_of(PAGE_SIZE)
            .filter(|&padded| {
                padded.is_multiple_of(page_size::get())
                    && padded as u64 <= KVM_SMP_HIGH_INITRD_LIMIT
            })
            .ok_or_else(|| {
                new_error!(
                    "SMP initrd of {orig_len:#x} bytes exceeds {KVM_SMP_HIGH_INITRD_LIMIT:#x}"
                )
            })
    }

    /// Seal `bytes` once into an immutable page-padded `memfd` and cache its SHA-256 digest.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        use sha2::{Digest, Sha256};

        let orig_len = bytes.len();
        let padded_len = Self::check_lengths(orig_len)?;
        let (memory, _) = ReadonlySharedMemory::sealed_padded(bytes, padded_len)?;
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

    /// Stream `path` into an immutable page-padded `memfd` and cache its SHA-256 digest
    /// without buffering the entire archive on the host heap.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use std::io::Read;
        use std::os::unix::fs::FileExt;

        use sha2::{Digest, Sha256};

        let mut src = std::fs::File::open(path.as_ref())?;
        let orig_len = usize::try_from(src.metadata()?.len())
            .map_err(|_| new_error!("SMP initrd file exceeds addressable range"))?;
        let padded_len = Self::check_lengths(orig_len)?;
        let page = page_size::get();
        let mut hasher = Sha256::new();
        let (memory, _) = ReadonlySharedMemory::sealed_with_writer(padded_len, |dst| {
            let mut buf = vec![0u8; 16 * page];
            let mut tail = vec![0u8; page];
            let mut written = 0usize;
            while written < orig_len {
                let want = (orig_len - written).min(buf.len());
                let mut filled = 0usize;
                while filled < want {
                    let n = src.read(&mut buf[filled..want])?;
                    if n == 0 {
                        return Err(new_error!("SMP initrd file truncated during seal"));
                    }
                    filled += n;
                }
                hasher.update(&buf[..filled]);
                for (i, chunk) in buf[..filled].chunks(page).enumerate() {
                    if !chunk.iter().any(|&b| b != 0) {
                        continue;
                    }
                    let off = (written + i * page) as u64;
                    if chunk.len() == page {
                        dst.write_all_at(chunk, off)?;
                    } else {
                        tail[..chunk.len()].copy_from_slice(chunk);
                        tail[chunk.len()..].fill(0);
                        dst.write_all_at(&tail, off)?;
                    }
                }
                written += filled;
            }
            if src.read(&mut [0u8; 1])? != 0 {
                return Err(new_error!("SMP initrd file grew during seal"));
            }
            Ok(())
        })?;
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

    /// Unpadded archive byte length supplied by the caller.
    pub const fn orig_len(&self) -> usize {
        self.orig_len
    }

    /// Page-aligned memslot byte length mapped into the guest.
    pub fn padded_len(&self) -> usize {
        self.memory.mem_size()
    }

    /// SHA-256 digest of the zero-padded `padded_len` memslot bytes.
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

impl Image {
    pub(super) fn attach_sealed_initrd(
        &self,
        gpa: u64,
        sealed: SealedKvmSmpInitrd,
        slots: usize,
    ) -> Result<Initrd> {
        let len = self.layout.smp_initrd_slot_size(gpa, sealed.orig_len())?;
        if len != sealed.padded_len() {
            return Err(new_error!("sealed SMP initrd slot length mismatch"));
        }
        if self.segments.len() + 1 >= slots {
            return Err(new_error!(
                "no KVM memory slot available for the SMP initrd"
            ));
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
        use goblin::elf::header::{
            EI_CLASS, EI_DATA, ELFCLASS64, ELFDATA2LSB, EM_X86_64, ET_DYN, ET_EXEC,
        };
        let header = goblin::elf64::header::Header::parse(&bytes)?;
        if header.e_ident[EI_CLASS] != ELFCLASS64
            || header.e_ident[EI_DATA] != ELFDATA2LSB
            || header.e_machine != EM_X86_64
            || !matches!(header.e_type, ET_DYN | ET_EXEC)
        {
            return Err(new_error!(
                "SMP boot requires a little-endian x86-64 ELF executable"
            ));
        }
        let elf_sha256 = <sha2::Sha256 as sha2::Digest>::digest(&bytes).into();
        let elf = ElfInfo::new(bytes)?;
        let count = config.get_num_vcpus();
        if !(2..=8).contains(&count) {
            return Err(new_error!(
                "SMP execution requires 2 to 8 vCPUs, got {count}"
            ));
        }
        let Some(max) = elf.guest_features().and_then(|f| f.smp_max_vcpus()) else {
            return Err(crate::HyperlightError::GuestNotSmpCapable { requested: count });
        };
        if count > max {
            return Err(crate::HyperlightError::InvalidVcpuCount {
                requested: count,
                max,
            });
        }
        if elf
            .guest_bin_version()
            .is_some_and(|v| v != env!("CARGO_PKG_VERSION"))
        {
            return Err(new_error!("incompatible SMP ELF version"));
        }
        let segments = elf.smp_segments()?;
        let len = elf
            .get_va_size()
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or_else(|| new_error!("SMP image length overflows"))?;
        let mut layout = SandboxMemoryLayout::new(config, len)?;
        let gpa = layout.get_guest_code_gpa() as u64;
        let base = if elf.is_pie() { gpa } else { elf.get_base_va() };
        if base == 0
            || base.checked_add(len as u64).is_none_or(|end| {
                end > (1 << 47)
                    || end > scratch_base_gva(layout.get_scratch_size())
                    || (base < XAPIC_BASE_GPA + PAGE_SIZE as u64 && end > XAPIC_BASE_GPA)
            })
            || gpa
                .checked_add(len as u64)
                .is_none_or(|end| end > XAPIC_BASE_GPA)
        {
            return Err(new_error!("SMP ELF overlaps a reserved address range"));
        }
        layout.set_code_gva(base)?;
        let entry_offset = elf
            .entrypoint_va()
            .checked_sub(elf.get_base_va())
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|offset| {
                segments
                    .iter()
                    .any(|(range, perms)| perms.executable && range.contains(offset))
            })
            .ok_or_else(|| new_error!("SMP ELF entry is outside executable pages"))?;
        let entry = base + entry_offset as u64;
        let cpl0_syscall_entry = cpl0_syscalls
            .then(|| elf.smp_cpl0_syscall_entry(base))
            .transpose()?;
        let guest_features = elf.guest_features().map_or(0, |f| f.features);
        let stopped_move_capable = elf.guest_features().is_some_and(|f| f.smp_stopped_move());

        let mut staged = ExclusiveSharedMemory::new(len)?;
        elf.load_at(base, staged.as_mut_slice())?;
        #[cfg(gdb)]
        let debug_private_all = matches!(mode, Privatization::DebugPrivate);
        let sealed = match mode {
            Privatization::Eager => None,
            #[cfg(gdb)]
            Privatization::DebugPrivate => None,
            Privatization::HostCow => match ReadonlySharedMemory::sealed(staged.as_slice()) {
                Ok(sealed) => Some(sealed),
                Err(e) => {
                    log::warn!("SMP host copy-on-write unavailable, copying eagerly: {e}");
                    None
                }
            },
        };
        let (template, baseline) = match sealed {
            Some((template, file)) => (template, Some(file)),
            None => (staged.freeze(len)?, None),
        };
        let tables = Self::build_tables(&layout, &segments, base)?;
        Ok(Self {
            elf_sha256,
            guest_features,
            stopped_move_capable,
            template,
            baseline,
            #[cfg(gdb)]
            debug_private_all,
            segments,
            base,
            entry,
            cpl0_syscall_entry,
            layout,
            tables,
        })
    }

    fn build_tables(
        layout: &SandboxMemoryLayout,
        segments: &[(Range<usize>, BasicMapping)],
        base: u64,
    ) -> Result<Box<[u8]>> {
        let gpa = layout.get_guest_code_gpa() as u64;
        let pt = GuestPageTableBuffer::new(layout.get_pt_base_gpa() as usize);
        for (r, perms) in segments {
            let mapping = Mapping {
                phys_base: gpa + r.start as u64,
                virt_base: base + r.start as u64,
                len: r.len() as u64,
                kind: MappingKind::Basic(*perms),
            };
            // SAFETY: The fresh table buffer owns its pages. ELF ranges are aligned and disjoint.
            unsafe { vmem::map(&pt, mapping) };
        }
        crate::sandbox::snapshot::map_specials(&pt, layout.get_scratch_size());
        // SAFETY: The checked image and scratch ranges exclude the aligned APIC page.
        unsafe {
            vmem::map(
                &pt,
                Mapping {
                    phys_base: XAPIC_BASE_GPA,
                    virt_base: XAPIC_BASE_GPA,
                    len: PAGE_SIZE as u64,
                    kind: MappingKind::Mmio(MmioMapping { writable: true }),
                },
            );
        }
        let tables = pt.into_bytes();
        layout.ensure_page_tables_fit(tables.len())?;
        Ok(tables)
    }

    pub(super) fn initialize_scratch(&self, scratch: &mut ExclusiveSharedMemory) -> Result<()> {
        if scratch.mem_size() != self.layout.get_scratch_size() {
            return Err(new_error!("SMP image scratch size mismatch"));
        }
        use hyperlight_common::layout::*;
        let size = scratch.mem_size();
        let arena = self.layout.get_transport_arena();
        for (offset, value) in [
            (SCRATCH_TOP_NUM_VCPUS_OFFSET, arena.num_vcpus() as u64),
            (SCRATCH_TOP_SIZE_OFFSET, size as u64),
            (SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET, arena.base_addr()),
            (
                SCRATCH_TOP_G2H_QUEUE_SIZE_OFFSET,
                self.layout.get_g2h_queue_size() as u64,
            ),
            (
                SCRATCH_TOP_H2G_QUEUE_SIZE_OFFSET,
                self.layout.get_h2g_queue_size() as u64,
            ),
            (
                SCRATCH_TOP_G2H_POOL_PAGES_OFFSET,
                self.layout.get_g2h_pool_pages() as u64,
            ),
            (
                SCRATCH_TOP_H2G_POOL_PAGES_OFFSET,
                self.layout.get_h2g_pool_pages() as u64,
            ),
            (
                SCRATCH_TOP_G2H_BUFFER_SIZE_OFFSET,
                self.layout.get_g2h_buffer_size() as u64,
            ),
            (
                SCRATCH_TOP_H2G_BUFFER_SIZE_OFFSET,
                self.layout.get_h2g_buffer_size() as u64,
            ),
            (
                SCRATCH_TOP_ALLOCATOR_OFFSET,
                self.layout.get_pt_base_gpa() + self.tables.len() as u64,
            ),
            (
                SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET,
                self.layout.get_pt_base_gpa(),
            ),
        ] {
            scratch.copy_from_slice(&value.to_le_bytes(), size - offset as usize)?;
        }
        Ok(scratch.copy_from_slice(&self.tables, self.layout.get_pt_base_scratch_offset())?)
    }

    pub(super) fn contains(&self, va: u64, writable: bool, executable: bool) -> bool {
        let Some(offset) = va.checked_sub(self.base) else {
            return false;
        };
        self.segments.iter().any(|(r, p)| {
            r.contains(&(offset as usize))
                && (!writable || p.writable)
                && (!executable || p.executable)
        })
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
        let insn_len = super::decode_scalar_out_bytes(slice, rdx, port, cpu_id, startup)?;
        offset
            .checked_add(usize::try_from(insn_len)?)
            .filter(|&end| end <= range.end)
            .ok_or_else(invalid)?;
        let expected_gpa = (self.layout.get_guest_code_gpa() as u64)
            .checked_add(offset as u64)
            .ok_or_else(invalid)?;
        Ok((insn_len, expected_gpa))
    }

    pub(super) fn ap_registers(
        &self,
        id: u8,
        block: [u64; 8],
    ) -> Result<(kvm_bindings::kvm_regs, u64, u64)> {
        let [entry, resume, stack, gs, arg, ..] = block;
        if id == 0
            || usize::from(id) >= self.layout.get_transport_arena().num_vcpus()
            || entry == 0
            || resume == 0
            || stack == 0
            || stack >= (1 << 47)
            || !stack.is_multiple_of(16)
            || !self.contains(entry, false, true)
            || !self.contains(resume, false, true)
            || !self.contains(stack - 1, true, false)
            || (gs != 0 && !self.contains(gs, true, false))
            || (arg != 0 && !self.contains(arg, false, false))
        {
            return Err(new_error!("invalid SMP ELF start block for vCPU {id}"));
        }
        Ok((
            kvm_bindings::kvm_regs {
                rip: entry,
                rsp: stack,
                rdi: id.into(),
                rsi: arg,
                rflags: 2,
                ..Default::default()
            },
            gs,
            resume,
        ))
    }

    /// Consuming the partition keeps partial slot registration private on error.
    /// A `HostCow` backing from an earlier partition of this image is reset
    /// and reused. Its partition must be gone.
    pub(super) fn attach(
        &self,
        mut partition: Partition,
        reuse: Option<Backing>,
        initrd: Option<&Initrd>,
    ) -> Result<Partition> {
        if partition.image.is_some()
            || partition.scratch.mem_size() != self.layout.get_scratch_size()
            || partition.count != self.layout.get_transport_arena().num_vcpus()
            || partition.scratch_gpa
                != hyperlight_common::layout::scratch_base_gpa(partition.scratch.mem_size())
        {
            return Err(new_error!("incompatible SMP partition for ELF image"));
        }
        let writable = || self.segments.iter().filter(|(_, perms)| perms.writable);
        let backing = match (&self.baseline, reuse) {
            #[cfg(gdb)]
            _ if self.debug_private_all => Backing {
                template: self.template.clone(),
                writable: Writable::DebugAll(Vec::with_capacity(self.segments.len())),
            },
            (None, _) => Backing {
                template: self.template.clone(),
                writable: Writable::Eager(Vec::new()),
            },
            (Some(_), Some(mut old)) if old.template.base_addr() == self.template.base_addr() => {
                old.reset()?;
                old
            }
            (Some(file), _) => Backing {
                template: self.template.clone(),
                writable: Writable::HostCow {
                    views: writable()
                        .map(|(r, _)| PrivateFileView::new(file, r.start, r.len()))
                        .collect::<std::result::Result<_, _>>()?,
                    dirty: vec![0; self.template.mem_size().div_ceil(PAGE_SIZE * 64)],
                },
            },
        };
        let backing = partition.image.insert(backing);
        let mut private = 0;
        for (i, (r, perms)) in self.segments.iter().enumerate() {
            let (addr, flags) = match (&mut backing.writable, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), is_writable) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    (addr, if is_writable { 0 } else { KVM_MEM_READONLY })
                }
                (_, false) => (backing.template.base_addr() + r.start, KVM_MEM_READONLY),
                (Writable::Eager(copies), true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    (addr, 0)
                }
                (Writable::HostCow { views, .. }, true) => {
                    let view = &views[private];
                    private += 1;
                    if view.mem_size() != r.len() {
                        return Err(new_error!("SMP image backing does not match its segments"));
                    }
                    (view.base_addr(), KVM_MEM_LOG_DIRTY_PAGES)
                }
            };
            let slot = kvm_userspace_memory_region {
                slot: u32::try_from(i + 1)?,
                flags,
                guest_phys_addr: (self.layout.get_guest_code_gpa() + r.start) as u64,
                memory_size: r.len() as u64,
                userspace_addr: addr as u64,
            };
            // SAFETY: The VM drops before its owned backings, including after a registration error.
            unsafe { partition.vm.set_user_memory_region(slot) }
                .map_err(|e| new_error!("map SMP image slot {}: {e}", slot.slot))?;
        }
        if let Some(initrd) = initrd {
            let backing = partition.initrd.insert(initrd.memory.clone());
            let slot = kvm_userspace_memory_region {
                slot: u32::try_from(self.segments.len() + 1)?,
                flags: KVM_MEM_READONLY,
                guest_phys_addr: initrd.gpa,
                memory_size: backing.mem_size() as u64,
                userspace_addr: backing.base_addr() as u64,
            };
            // SAFETY: The partition owns the sealed mapping until after the VM drops.
            unsafe { partition.vm.set_user_memory_region(slot) }
                .map_err(|e| new_error!("map SMP initrd: {e}"))?;
        }
        Ok(partition)
    }

    /// Stage same-GPA ELF memslots from sparse stopped-machine pages, pre-marking
    /// every host-populated page in destination `HostCow` `Backing.dirty`.
    pub(super) fn attach_paused(
        &self,
        mut partition: Partition,
        live_image: &crate::sandbox::snapshot::paused::SparsePageBlob,
        initrd: Option<&Initrd>,
    ) -> Result<Partition> {
        use crate::sandbox::snapshot::paused::{
            apply_sparse_to_cow_segment, verify_sparse_readonly_range,
        };

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        if partition.image.is_some()
            || partition.scratch.mem_size() != self.layout.get_scratch_size()
            || partition.count != self.layout.get_transport_arena().num_vcpus()
            || partition.scratch_gpa
                != hyperlight_common::layout::scratch_base_gpa(partition.scratch.mem_size())
        {
            return Err(invalid(
                "incompatible destination SMP partition for paused image",
            ));
        }
        let source = self.template.as_slice();
        live_image.validate_with_len(source.len())?;
        let mut cursor = 0usize;
        for (_, range) in self.writable_slots() {
            verify_sparse_readonly_range(live_image, source, cursor..range.start)?;
            cursor = range.end;
        }
        verify_sparse_readonly_range(live_image, source, cursor..source.len())?;

        let writable = || self.segments.iter().filter(|(_, perms)| perms.writable);
        let mut backing = match &self.baseline {
            #[cfg(gdb)]
            _ if self.debug_private_all => Backing {
                template: self.template.clone(),
                writable: Writable::DebugAll(Vec::with_capacity(self.segments.len())),
            },
            None => Backing {
                template: self.template.clone(),
                writable: Writable::Eager(Vec::new()),
            },
            Some(file) => Backing {
                template: self.template.clone(),
                writable: Writable::HostCow {
                    views: writable()
                        .map(|(r, _)| PrivateFileView::new(file, r.start, r.len()))
                        .collect::<std::result::Result<_, _>>()?,
                    dirty: vec![0; self.template.mem_size().div_ceil(PAGE_SIZE * 64)],
                },
            },
        };

        let mut private = 0usize;
        for (i, (r, perms)) in self.segments.iter().enumerate() {
            let (addr, flags) = match (&mut backing.writable, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), is_writable) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    (addr, if is_writable { 0 } else { KVM_MEM_READONLY })
                }
                (_, false) => (backing.template.base_addr() + r.start, KVM_MEM_READONLY),
                (Writable::Eager(copies), true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    copies.push(guest);
                    (addr, 0)
                }
                (Writable::HostCow { views, dirty }, true) => {
                    let view = &mut views[private];
                    private += 1;
                    if view.mem_size() != r.len() {
                        return Err(new_error!("SMP image backing does not match its segments"));
                    }
                    apply_sparse_to_cow_segment(
                        live_image,
                        r.start,
                        &source[r.clone()],
                        dirty,
                        |off, page| {
                            // SAFETY: `view` is exclusively owned here before any memslot or vCPU runs.
                            unsafe { view.write_at(off, page).map_err(Into::into) }
                        },
                    )?;
                    (view.base_addr(), KVM_MEM_LOG_DIRTY_PAGES)
                }
            };
            let slot = kvm_userspace_memory_region {
                slot: u32::try_from(i + 1)?,
                flags,
                guest_phys_addr: (self.layout.get_guest_code_gpa() + r.start) as u64,
                memory_size: r.len() as u64,
                userspace_addr: addr as u64,
            };
            // SAFETY: `partition.image` stores `backing` below and outlives `partition.vm`.
            unsafe { partition.vm.set_user_memory_region(slot) }
                .map_err(|e| new_error!("map paused SMP image slot {}: {e}", slot.slot))?;
        }
        partition.image = Some(backing);
        if let Some(initrd) = initrd {
            let mem = partition.initrd.insert(initrd.memory.clone());
            let slot = kvm_userspace_memory_region {
                slot: u32::try_from(self.segments.len() + 1)?,
                flags: KVM_MEM_READONLY,
                guest_phys_addr: initrd.gpa,
                memory_size: mem.mem_size() as u64,
                userspace_addr: mem.base_addr() as u64,
            };
            // SAFETY: `partition` owns the sealed mapping until after `partition.vm` drops.
            unsafe { partition.vm.set_user_memory_region(slot) }
                .map_err(|e| new_error!("map paused SMP initrd: {e}"))?;
        }
        Ok(partition)
    }

    pub(super) fn baseline_len(&self) -> usize {
        self.template.mem_size()
    }

    #[cfg(test)]
    pub(super) fn baseline(&self) -> Option<&std::fs::File> {
        self.baseline.as_ref()
    }

    /// Writable segments as `(slot, image range)`.
    fn writable_slots(&self) -> impl Iterator<Item = (u32, &Range<usize>)> {
        self.segments
            .iter()
            .enumerate()
            .filter(|(_, (_, perms))| perms.writable)
            .map(|(i, (r, _))| (i as u32 + 1, r))
    }

    /// Resolve a guest physical address range `[gpa, gpa + len)` within a single
    /// memslot to `(host_range, stage2_writable)`.
    #[cfg_attr(not(any(crashdump, gdb)), allow(dead_code))]
    pub(super) fn resolve_host_range(
        &self,
        backing: &Backing,
        scratch: &crate::mem::shared_mem::HostSharedMemory,
        initrd: Option<&Initrd>,
        gpa: u64,
        len: usize,
    ) -> Option<(Range<usize>, bool)> {
        if len == 0 {
            return None;
        }
        let end_gpa = gpa.checked_add(u64::try_from(len).ok()?)?;

        let scratch_base = hyperlight_common::layout::scratch_base_gpa(scratch.mem_size());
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
            let rel = off - r.start;
            let base = match &backing.writable {
                Writable::HostCow { views, .. } => views.get(writable_idx)?.base_addr(),
                Writable::Eager(copies) => copies.get(writable_idx)?.base_addr(),
                #[cfg(gdb)]
                Writable::DebugAll(_) => unreachable!(),
            };
            let host = base.checked_add(rel)?;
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
        let scratch_base = hyperlight_common::layout::scratch_base_gpa(scratch_len);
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

/// Memory behind one partition's image slots. The partition's VM must drop first.
pub(super) struct Backing {
    template: ReadonlySharedMemory,
    writable: Writable,
}

enum Writable {
    Eager(Vec<GuestSharedMemory>),
    #[cfg(gdb)]
    DebugAll(Vec<GuestSharedMemory>),
    HostCow {
        views: Vec<PrivateFileView>,
        dirty: Vec<u64>,
    },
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

impl Backing {
    fn reset(&mut self) -> Result<()> {
        let Writable::HostCow { views, dirty } = &mut self.writable else {
            return Err(new_error!("eager SMP image backing cannot be reset"));
        };
        for view in views {
            view.discard()?;
        }
        dirty.fill(0);
        Ok(())
    }

    /// Private views as `(image offset, bytes)`.
    ///
    /// # Safety
    ///
    /// No vCPU may run while the slices live.
    #[cfg(test)]
    pub(super) unsafe fn views<'a>(&'a self, image: &'a Image) -> Vec<(usize, &'a [u8])> {
        let Writable::HostCow { views, .. } = &self.writable else {
            return Vec::new();
        };
        image
            .writable_slots()
            .zip(views)
            // SAFETY: The caller keeps vCPUs out.
            .map(|((_, r), view)| (r.start, unsafe { view.as_slice() }))
            .collect()
    }
}

impl Partition {
    /// Capture sparse live image pages for a stopped-machine move in a single pass,
    /// merging harvested `KVM_GET_DIRTY_LOG` bits back into source `HostCow` `Backing.dirty`.
    ///
    /// # Safety
    ///
    /// All vCPU workers and host callbacks must have stopped and joined.
    pub(super) unsafe fn capture_live_image_sparse(
        &mut self,
        image: &Image,
    ) -> Result<crate::sandbox::snapshot::paused::SparsePageBlob> {
        use crate::sandbox::snapshot::paused::SparsePageBuilder;

        if let Some(Backing {
            writable: Writable::HostCow { dirty, .. },
            ..
        }) = &mut self.image
        {
            for (slot, r) in image.writable_slots() {
                let log = self
                    .vm
                    .get_dirty_log(slot, r.len())
                    .map_err(|e| new_error!("harvest SMP dirty log for slot {slot}: {e}"))?;
                crate::sandbox::snapshot::paused::merge_slot_dirty_log(
                    dirty,
                    r.start / PAGE_SIZE,
                    r.len() / PAGE_SIZE,
                    &log,
                )?;
            }
        }
        let template = image.template.as_slice();
        let mut builder = SparsePageBuilder::new(template.len())?;
        let backing = self
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing image backing"))?;
        let mut cursor = 0usize;
        match &mut backing.writable {
            Writable::HostCow { views, .. } => {
                for ((_, range), view) in image.writable_slots().zip(views.iter()) {
                    if cursor < range.start {
                        builder.push_slice(&template[cursor..range.start])?;
                    }
                    // SAFETY: All workers and callbacks have stopped and joined.
                    let src = unsafe { view.as_slice() };
                    builder.push_slice(src)?;
                    cursor = range.end;
                }
            }
            Writable::Eager(copies) => {
                for ((_, range), copy) in image.writable_slots().zip(copies.iter_mut()) {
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

    /// Image pages written since the backing was last reset, as page indices.
    #[cfg(test)]
    pub(super) fn dirty_pages(&mut self, image: &Image) -> Result<Vec<usize>> {
        let Some(Backing {
            writable: Writable::HostCow { dirty, .. },
            ..
        }) = &mut self.image
        else {
            return Err(new_error!("SMP image backing has no dirty log"));
        };
        for (slot, r) in image.writable_slots() {
            let log = self
                .vm
                .get_dirty_log(slot, r.len())
                .map_err(|e| new_error!("read SMP dirty log for slot {slot}: {e}"))?;
            crate::sandbox::snapshot::paused::merge_slot_dirty_log(
                dirty,
                r.start / PAGE_SIZE,
                r.len() / PAGE_SIZE,
                &log,
            )?;
        }
        Ok(crate::sandbox::snapshot::paused::dirty_page_indices(
            dirty,
            image.template.mem_size() / PAGE_SIZE,
        ))
    }

    pub(super) fn into_backing(self) -> Option<Backing> {
        let Self { vm, image, .. } = self;
        debug_assert_eq!(std::sync::Arc::strong_count(&vm), 1);
        drop(vm);
        image
    }

    #[cfg(crashdump)]
    pub(super) fn into_crash_backings(
        self,
    ) -> Option<(Backing, crate::mem::shared_mem::HostSharedMemory)> {
        let Self {
            vm, image, scratch, ..
        } = self;
        debug_assert_eq!(std::sync::Arc::strong_count(&vm), 1);
        drop(vm);
        image.map(|b| (b, scratch))
    }
}
