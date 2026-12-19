// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! ARM64 SMP ELF loading, 4 KiB Stage-1 page tables, 16 KiB host-page `HostCow` backing,
//! and reusable sealed initrd archives for macOS Apple Silicon HVF.

use std::ops::Range;
use std::sync::Arc;

use hyperlight_common::layout::{
    SNAPSHOT_PT_GVA_MAX, SNAPSHOT_PT_GVA_MIN, VIRTQ_BUFFER_GVA_END, VIRTQ_BUFFER_GVA_START,
    io_page, scratch_base_gpa, scratch_base_gva,
};
use hyperlight_common::vmem::{self, BasicMapping, Mapping, MappingKind, PAGE_SIZE};

use super::super::MemorySpace;
use crate::mem::elf::ElfInfo;
use crate::mem::layout::{KVM_SMP_HIGH_INITRD_LIMIT, KVM_SMP_INITRD_GPA, SandboxMemoryLayout};
use crate::mem::memory_region::{MemoryRegion, MemoryRegionFlags, MemoryRegionType};
use crate::mem::mgr::GuestPageTableBuffer;
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, GuestSharedMemory, HostSharedMemory, PrivateFileView,
    ReadonlySharedMemory, SharedMemory,
};
use crate::sandbox::snapshot::paused::{
    SparsePageBlob, SparsePageBuilder, apply_sparse_to_cow_segment, verify_sparse_readonly_range,
};
use crate::{Result, new_error};

/// How an HVF SMP partition obtains private writable ELF pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Privatization {
    /// Copy writable Stage-2 spans into fresh anonymous host memory per boot.
    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    Eager,
    /// Copy all Stage-2 spans into private host-writable memory so GDB software
    /// breakpoints mutate only this sandbox's private code pages.
    #[cfg(gdb)]
    DebugPrivate,
    /// Map an unlinked read-only baseline file via `MAP_PRIVATE` so untouched pages
    /// stay shared across sandboxes and fault private copies on first write.
    HostCow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stage2Perms {
    writable: bool,
    executable: bool,
}

pub(super) struct Image {
    pub(super) elf_sha256: [u8; 32],
    pub(super) guest_features: u64,
    pub(super) stopped_move_capable: bool,
    template: ReadonlySharedMemory,
    baseline: Option<std::fs::File>,
    #[cfg(gdb)]
    debug_private_all: bool,
    segments: Vec<(Range<usize>, BasicMapping)>,
    stage2_spans: Vec<(Range<usize>, Stage2Perms)>,
    pub(super) base: u64,
    pub(super) entry: u64,
    pub(super) layout: SandboxMemoryLayout,
    tables: Box<[u8]>,
}

/// Immutable host-page-padded initrd archive backed by an unlinked read-only file
/// with a cached SHA-256 digest for zero-copy reuse across HVF SMP sandboxes.
#[derive(Clone, Debug)]
pub struct SealedHvfSmpInitrd {
    memory: ReadonlySharedMemory,
    orig_len: usize,
    padded_sha256: [u8; 32],
}

const _: () = {
    fn assert_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    let _ = assert_traits::<SealedHvfSmpInitrd>;
};

impl SealedHvfSmpInitrd {
    fn check_lengths(orig_len: usize) -> Result<usize> {
        let align = SandboxMemoryLayout::host_page_size();
        if orig_len == 0 {
            return Err(new_error!("SMP initrd must not be empty"));
        }
        orig_len
            .checked_next_multiple_of(align)
            .filter(|&padded| padded as u64 <= KVM_SMP_HIGH_INITRD_LIMIT)
            .ok_or_else(|| {
                new_error!(
                    "SMP initrd of {orig_len:#x} bytes exceeds {KVM_SMP_HIGH_INITRD_LIMIT:#x}"
                )
            })
    }

    /// Seal `bytes` once into an immutable host-page-padded mapping and cache its SHA-256 digest.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        use sha2::{Digest, Sha256};

        let orig_len = bytes.len();
        let padded_len = Self::check_lengths(orig_len)?;
        let (memory, _) = ReadonlySharedMemory::unlinked_file_padded(bytes, padded_len)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let pad = padded_len - orig_len;
        if pad != 0 {
            hasher.update(vec![0u8; pad]);
        }
        Ok(Self {
            memory,
            orig_len,
            padded_sha256: hasher.finalize().into(),
        })
    }

    /// Stream `path` into an immutable host-page-padded mapping and cache its SHA-256 digest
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
        let (memory, _) = ReadonlySharedMemory::unlinked_file_with_writer(padded_len, |dst| {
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
            hasher.update(vec![0u8; pad]);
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

    /// Host-page-aligned Stage-2 mapping byte length.
    pub fn padded_len(&self) -> usize {
        self.memory.mem_size()
    }

    /// SHA-256 digest of the zero-padded `padded_len` archive bytes.
    pub const fn padded_sha256(&self) -> [u8; 32] {
        self.padded_sha256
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

#[derive(Clone, Copy, Debug)]
pub(super) struct ApStart {
    pub(super) entry: u64,
    pub(super) resume: u64,
    pub(super) stack: u64,
    pub(super) percpu_base: u64,
    pub(super) argument: u64,
}

#[allow(dead_code)]
pub(in crate::hypervisor::virtual_machine::hvf) struct Backing {
    template: ReadonlySharedMemory,
    writable: Writable,
}

enum Writable {
    Eager(Vec<GuestSharedMemory>),
    #[cfg(gdb)]
    DebugAll(Vec<GuestSharedMemory>),
    HostCow(Vec<PrivateFileView>),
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

fn host_memory_region(
    host_addr: usize,
    gpa: u64,
    len: usize,
    flags: MemoryRegionFlags,
    region_type: MemoryRegionType,
) -> MemoryRegion {
    let guest_start = gpa as usize;
    MemoryRegion {
        host_region: host_addr..(host_addr + len),
        guest_region: guest_start..(guest_start + len),
        flags,
        region_type,
    }
}

fn flush_icache_if_executable(addr: usize, len: usize, executable: bool) {
    if executable && len != 0 {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *mut core::ffi::c_void, len: usize);
        }
        // SAFETY: `[addr, addr + len)` is a live host mapping owned by the caller.
        unsafe {
            sys_icache_invalidate(addr as *mut core::ffi::c_void, len);
        }
    }
}

impl Image {
    pub(super) fn attach_sealed_initrd(
        &self,
        gpa: u64,
        sealed: SealedHvfSmpInitrd,
    ) -> Result<Initrd> {
        let align = SandboxMemoryLayout::host_page_size();
        let len = self
            .layout
            .smp_initrd_slot_size_aligned(gpa, sealed.orig_len(), align)?;
        if len != sealed.padded_len() {
            return Err(new_error!("sealed HVF SMP initrd slot length mismatch"));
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
    ) -> Result<Self> {
        use goblin::elf::header::{
            EI_CLASS, EI_DATA, ELFCLASS64, ELFDATA2LSB, EM_AARCH64, ET_DYN, ET_EXEC,
        };
        let header = goblin::elf64::header::Header::parse(&bytes)?;
        if header.e_ident[EI_CLASS] != ELFCLASS64
            || header.e_ident[EI_DATA] != ELFDATA2LSB
            || header.e_machine != EM_AARCH64
            || !matches!(header.e_type, ET_DYN | ET_EXEC)
        {
            return Err(new_error!(
                "HVF SMP boot requires a little-endian AArch64 ELF executable"
            ));
        }
        let elf_sha256: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&bytes).into();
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
        let host_page = SandboxMemoryLayout::host_page_size();
        let len = elf
            .get_va_size()
            .checked_next_multiple_of(host_page)
            .ok_or_else(|| new_error!("SMP image length overflows"))?;
        let mut layout = SandboxMemoryLayout::new(config, len)?;
        if !layout.get_scratch_size().is_multiple_of(host_page) {
            return Err(new_error!(
                "HVF SMP scratch size ({:#x}) must be a multiple of host page size ({host_page:#x})",
                layout.get_scratch_size()
            ));
        }
        let gpa = layout.get_guest_code_gpa() as u64;
        let base = if elf.is_pie() { gpa } else { elf.get_base_va() };
        let io_page_gva = const {
            match io_page() {
                Some((_, gva)) => gva,
                None => 0,
            }
        };
        let overlaps =
            |a_start: u64, a_end: u64, b_start: u64, b_end: u64| a_start < b_end && b_start < a_end;
        if base == 0
            || !base.is_multiple_of(PAGE_SIZE as u64)
            || base.checked_add(len as u64).is_none_or(|end| {
                end > (1u64 << 48)
                    || end > scratch_base_gva(layout.get_scratch_size())
                    || overlaps(
                        base,
                        end,
                        SNAPSHOT_PT_GVA_MIN as u64,
                        SNAPSHOT_PT_GVA_MAX as u64 + 1,
                    )
                    || overlaps(base, end, VIRTQ_BUFFER_GVA_START, VIRTQ_BUFFER_GVA_END)
                    || overlaps(base, end, io_page_gva, io_page_gva + PAGE_SIZE as u64)
            })
            || gpa
                .checked_add(len as u64)
                .is_none_or(|end| end > KVM_SMP_INITRD_GPA)
        {
            return Err(new_error!("SMP ELF overlaps a reserved address range"));
        }
        layout.set_code_gva(base)?;
        let entry_offset = elf
            .entrypoint_va()
            .checked_sub(elf.get_base_va())
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|&offset| {
                offset.is_multiple_of(4)
                    && segments
                        .iter()
                        .any(|(range, perms)| perms.executable && range.contains(&offset))
            })
            .ok_or_else(|| new_error!("SMP ELF entry is misaligned or outside executable pages"))?;
        let entry = base + entry_offset as u64;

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
            Privatization::HostCow => {
                match ReadonlySharedMemory::unlinked_file_padded(staged.as_slice(), len) {
                    Ok(sealed) => Some(sealed),
                    Err(e) => {
                        log::warn!("HVF SMP host copy-on-write unavailable, copying eagerly: {e}");
                        None
                    }
                }
            }
        };
        let (template, baseline) = match sealed {
            Some((template, file)) => (template, Some(file)),
            None => (staged.freeze(len)?, None),
        };
        let stage2_spans = Self::compute_stage2_spans(&segments, len, host_page);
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
            stage2_spans,
            base,
            entry,
            layout,
            tables,
        })
    }

    fn compute_stage2_spans(
        segments: &[(Range<usize>, BasicMapping)],
        len: usize,
        host_page: usize,
    ) -> Vec<(Range<usize>, Stage2Perms)> {
        let mut spans: Vec<(Range<usize>, Stage2Perms)> = Vec::new();
        for start in (0..len).step_by(host_page) {
            let end = start + host_page;
            let mut any_overlap = false;
            let mut writable = false;
            let mut executable = false;
            for (r, perms) in segments {
                if r.start < end && start < r.end {
                    any_overlap = true;
                    writable |= perms.writable;
                    executable |= perms.executable;
                }
            }
            if !any_overlap {
                continue;
            }
            let p = Stage2Perms {
                writable,
                executable,
            };
            if let Some((prev_range, prev_perms)) = spans.last_mut()
                && prev_range.end == start
                && *prev_perms == p
            {
                prev_range.end = end;
            } else {
                spans.push((start..end, p));
            }
        }
        spans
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
        let Ok(offset) = usize::try_from(offset) else {
            return false;
        };
        self.segments.iter().any(|(r, p)| {
            r.contains(&offset) && (!writable || p.writable) && (!executable || p.executable)
        })
    }

    pub(super) fn ap_start_state(&self, id: u8, block: [u64; 8]) -> Result<ApStart> {
        let [entry, resume, stack, percpu_base, argument, ..] = block;
        if id == 0
            || usize::from(id) >= self.layout.get_transport_arena().num_vcpus()
            || entry == 0
            || !entry.is_multiple_of(4)
            || resume == 0
            || !resume.is_multiple_of(4)
            || stack == 0
            || stack >= (1u64 << 48)
            || !stack.is_multiple_of(16)
            || !self.contains(entry, false, true)
            || !self.contains(resume, false, true)
            || !self.contains(stack - 1, true, false)
            || (percpu_base != 0 && !self.contains(percpu_base, true, false))
            || (argument != 0 && !self.contains(argument, false, false))
        {
            return Err(new_error!("invalid HVF SMP ELF start block for vCPU {id}"));
        }
        Ok(ApStart {
            entry,
            resume,
            stack,
            percpu_base,
            argument,
        })
    }

    pub(super) fn attach(
        &self,
        scratch: &HostSharedMemory,
        initrd: Option<&Initrd>,
    ) -> Result<(Arc<MemorySpace>, Backing)> {
        let scratch_size = scratch.mem_size();
        if scratch_size != self.layout.get_scratch_size() {
            return Err(new_error!("incompatible HVF SMP scratch size"));
        }
        let mut space = MemorySpace::new();
        let mut next_slot = 0u32;

        // Slot 0: Scratch memory (leaving IO_PAGE_GPA unmapped in Stage-2 so IO writes trap).
        let scratch_rgn = host_memory_region(
            scratch.base_addr(),
            scratch_base_gpa(scratch_size),
            scratch_size,
            MemoryRegionFlags::READ | MemoryRegionFlags::WRITE | MemoryRegionFlags::EXECUTE,
            MemoryRegionType::Scratch,
        );
        space
            .map_memory((next_slot, &scratch_rgn))
            .map_err(|e| new_error!("map HVF SMP scratch: {e}"))?;
        next_slot += 1;

        let mut backing = Backing {
            template: self.template.clone(),
            writable: {
                #[cfg(gdb)]
                if self.debug_private_all {
                    Writable::DebugAll(Vec::with_capacity(self.stage2_spans.len()))
                } else {
                    match &self.baseline {
                        Some(_) => Writable::HostCow(Vec::new()),
                        None => Writable::Eager(Vec::new()),
                    }
                }
                #[cfg(not(gdb))]
                match &self.baseline {
                    Some(_) => Writable::HostCow(Vec::new()),
                    None => Writable::Eager(Vec::new()),
                }
            },
        };

        let code_gpa = self.layout.get_guest_code_gpa() as u64;
        for (r, perms) in &self.stage2_spans {
            let mut flags = MemoryRegionFlags::READ;
            if perms.writable {
                flags |= MemoryRegionFlags::WRITE;
            }
            if perms.executable {
                flags |= MemoryRegionFlags::EXECUTE;
            }
            let host_addr = match (&mut backing.writable, &self.baseline, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), _, _) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    copies.push(guest);
                    addr
                }
                (_, _, false) => backing.template.base_addr() + r.start,
                (Writable::HostCow(views), Some(file), true) => {
                    let view = PrivateFileView::new(file, r.start, r.len())?;
                    let addr = view.base_addr();
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    views.push(view);
                    addr
                }
                (Writable::Eager(copies), _, true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    copy.copy_from_slice(&self.template.as_slice()[r.clone()], 0)?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    copies.push(guest);
                    addr
                }
                (Writable::HostCow(_), None, true) => {
                    return Err(new_error!("missing HVF HostCow baseline file"));
                }
            };
            let rgn = host_memory_region(
                host_addr,
                code_gpa + r.start as u64,
                r.len(),
                flags,
                MemoryRegionType::Code,
            );
            space
                .map_memory((next_slot, &rgn))
                .map_err(|e| new_error!("map HVF SMP image span: {e}"))?;
            next_slot += 1;
        }

        if let Some(initrd) = initrd {
            let rgn = host_memory_region(
                initrd.memory.base_addr(),
                initrd.gpa,
                initrd.memory.mem_size(),
                MemoryRegionFlags::READ,
                MemoryRegionType::Snapshot,
            );
            space
                .map_memory((next_slot, &rgn))
                .map_err(|e| new_error!("map HVF SMP initrd: {e}"))?;
        }

        Ok((Arc::new(space), backing))
    }

    pub(super) fn baseline_len(&self) -> usize {
        self.template.mem_size()
    }

    /// Capture sparse live ELF image pages across `16 KiB` Stage-2 spans.
    ///
    /// # Safety
    ///
    /// All vCPU workers and host callbacks must have stopped and joined.
    pub(super) unsafe fn capture_live_image_sparse(
        &self,
        backing: &mut Backing,
    ) -> Result<SparsePageBlob> {
        let template = self.template.as_slice();
        let mut builder = SparsePageBuilder::new(template.len())?;
        let mut cursor = 0usize;
        match &mut backing.writable {
            Writable::HostCow(views) => {
                let mut w_idx = 0usize;
                for (r, perms) in &self.stage2_spans {
                    if cursor < r.start {
                        builder.push_slice(&template[cursor..r.start])?;
                    }
                    if perms.writable {
                        let view = views
                            .get(w_idx)
                            .ok_or_else(|| new_error!("missing HVF HostCow span view"))?;
                        w_idx += 1;
                        // SAFETY: All workers and callbacks have stopped and joined.
                        let src = unsafe { view.as_slice() };
                        builder.push_slice(src)?;
                    } else {
                        builder.push_slice(&template[r.clone()])?;
                    }
                    cursor = r.end;
                }
            }
            Writable::Eager(copies) => {
                let mut w_idx = 0usize;
                for (r, perms) in &self.stage2_spans {
                    if cursor < r.start {
                        builder.push_slice(&template[cursor..r.start])?;
                    }
                    if perms.writable {
                        let copy = copies
                            .get_mut(w_idx)
                            .ok_or_else(|| new_error!("missing HVF Eager span copy"))?;
                        w_idx += 1;
                        copy.with_contents(|src| builder.push_slice(src))??;
                    } else {
                        builder.push_slice(&template[r.clone()])?;
                    }
                    cursor = r.end;
                }
            }
            #[cfg(gdb)]
            Writable::DebugAll(copies) => {
                for ((r, _), copy) in self.stage2_spans.iter().zip(copies.iter_mut()) {
                    if cursor < r.start {
                        builder.push_slice(&template[cursor..r.start])?;
                    }
                    copy.with_contents(|src| builder.push_slice(src))??;
                    cursor = r.end;
                }
            }
        }
        if cursor < template.len() {
            builder.push_slice(&template[cursor..])?;
        }
        builder.finish()
    }

    /// Stage same-GPA `16 KiB` Stage-2 spans from sparse stopped-machine pages,
    /// verifying `4 KiB` read-only ELF segments against `self.template` and flushing
    /// instruction caches after populating executable spans.
    pub(super) fn attach_paused(
        &self,
        scratch: &HostSharedMemory,
        live_image: &SparsePageBlob,
        initrd: Option<&Initrd>,
    ) -> Result<(Arc<MemorySpace>, Backing)> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let scratch_size = scratch.mem_size();
        if scratch_size != self.layout.get_scratch_size() {
            return Err(invalid("incompatible destination HVF SMP scratch size"));
        }
        let source = self.template.as_slice();
        live_image.validate_with_len(source.len())?;

        // `[V7-7]`: Verify every 4 KiB read-only segment and inter-segment gap against
        // `self.template` so `.text`/`.rodata` inside mixed 16 KiB spans cannot be altered.
        let mut cursor = 0usize;
        for (range, perms) in &self.segments {
            if perms.writable {
                verify_sparse_readonly_range(live_image, source, cursor..range.start)?;
                cursor = range.end;
            }
        }
        verify_sparse_readonly_range(live_image, source, cursor..source.len())?;

        let mut space = MemorySpace::new();
        let mut next_slot = 0u32;

        let scratch_rgn = host_memory_region(
            scratch.base_addr(),
            scratch_base_gpa(scratch_size),
            scratch_size,
            MemoryRegionFlags::READ | MemoryRegionFlags::WRITE | MemoryRegionFlags::EXECUTE,
            MemoryRegionType::Scratch,
        );
        space
            .map_memory((next_slot, &scratch_rgn))
            .map_err(|e| new_error!("map paused HVF SMP scratch: {e}"))?;
        next_slot += 1;

        let mut backing = Backing {
            template: self.template.clone(),
            writable: {
                #[cfg(gdb)]
                if self.debug_private_all {
                    Writable::DebugAll(Vec::with_capacity(self.stage2_spans.len()))
                } else {
                    match &self.baseline {
                        Some(_) => Writable::HostCow(Vec::new()),
                        None => Writable::Eager(Vec::new()),
                    }
                }
                #[cfg(not(gdb))]
                match &self.baseline {
                    Some(_) => Writable::HostCow(Vec::new()),
                    None => Writable::Eager(Vec::new()),
                }
            },
        };

        let mut dummy_dirty = vec![0u64; source.len().div_ceil(PAGE_SIZE * 64)];
        let code_gpa = self.layout.get_guest_code_gpa() as u64;
        for (r, perms) in &self.stage2_spans {
            let mut flags = MemoryRegionFlags::READ;
            if perms.writable {
                flags |= MemoryRegionFlags::WRITE;
            }
            if perms.executable {
                flags |= MemoryRegionFlags::EXECUTE;
            }
            let host_addr = match (&mut backing.writable, &self.baseline, perms.writable) {
                #[cfg(gdb)]
                (Writable::DebugAll(copies), _, _) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    copies.push(guest);
                    addr
                }
                (_, _, false) => backing.template.base_addr() + r.start,
                (Writable::HostCow(views), Some(file), true) => {
                    let mut view = PrivateFileView::new(file, r.start, r.len())?;
                    apply_sparse_to_cow_segment(
                        live_image,
                        r.start,
                        &source[r.clone()],
                        &mut dummy_dirty,
                        |off, page| {
                            // SAFETY: `view` is exclusively owned here before Stage-2 map or vCPU run.
                            unsafe { view.write_at(off, page).map_err(Into::into) }
                        },
                    )?;
                    let addr = view.base_addr();
                    // `[V7-7]`: Invalidate I-cache after writing paused bytes into executable spans.
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    views.push(view);
                    addr
                }
                (Writable::Eager(copies), _, true) => {
                    let mut copy = ExclusiveSharedMemory::new(r.len())?;
                    live_image.apply_range_to_fresh_zeroed(r.clone(), copy.as_mut_slice())?;
                    let (_, guest) = copy.build();
                    let addr = guest.base_addr();
                    flush_icache_if_executable(addr, r.len(), perms.executable);
                    copies.push(guest);
                    addr
                }
                (Writable::HostCow(_), None, true) => {
                    return Err(new_error!("missing HVF HostCow baseline file"));
                }
            };
            let rgn = host_memory_region(
                host_addr,
                code_gpa + r.start as u64,
                r.len(),
                flags,
                MemoryRegionType::Code,
            );
            space
                .map_memory((next_slot, &rgn))
                .map_err(|e| new_error!("map paused HVF SMP image span: {e}"))?;
            next_slot += 1;
        }

        if let Some(initrd) = initrd {
            let rgn = host_memory_region(
                initrd.memory.base_addr(),
                initrd.gpa,
                initrd.memory.mem_size(),
                MemoryRegionFlags::READ,
                MemoryRegionType::Snapshot,
            );
            space
                .map_memory((next_slot, &rgn))
                .map_err(|e| new_error!("map paused HVF SMP initrd: {e}"))?;
        }

        Ok((Arc::new(space), backing))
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
            let (span_idx, (r, perms)) = self
                .stage2_spans
                .iter()
                .enumerate()
                .find(|(_, (r, _))| r.start <= off && off_end <= r.end)?;
            #[cfg(gdb)]
            if let Writable::DebugAll(copies) = &backing.writable {
                let host = copies
                    .get(span_idx)?
                    .base_addr()
                    .checked_add(off - r.start)?;
                return Some((host..host.checked_add(len)?, perms.writable));
            }
            let _ = span_idx;
            if !perms.writable {
                let host = backing.template.base_addr().checked_add(off)?;
                return Some((host..host.checked_add(len)?, false));
            }
            let writable_idx = self
                .stage2_spans
                .iter()
                .take_while(|(sr, _)| sr.start < r.start)
                .filter(|(_, sp)| sp.writable)
                .count();
            let rel = off - r.start;
            let base = match &backing.writable {
                Writable::HostCow(views) => views.get(writable_idx)?.base_addr(),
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
            let (span_idx, (r, perms)) = self
                .stage2_spans
                .iter()
                .enumerate()
                .find(|(_, (r, _))| r.start <= off && off_end <= r.end)?;
            let host = debug_bases.get(span_idx)?.checked_add(off - r.start)?;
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

    #[cfg(all(test, not(loom)))]
    pub(super) fn read_backing_u64(&self, backing: &Backing, page: usize) -> u64 {
        let byte_off = page * PAGE_SIZE;
        let (r, perms) = self
            .stage2_spans
            .iter()
            .find(|(r, _)| r.contains(&byte_off))
            .expect("page inside Stage-2 span");
        if !perms.writable {
            return u64::from_le_bytes(
                backing.template.as_slice()[byte_off..byte_off + 8]
                    .try_into()
                    .unwrap(),
            );
        }
        let writable_idx = self
            .stage2_spans
            .iter()
            .take_while(|(sr, _)| sr.start < r.start)
            .filter(|(_, sp)| sp.writable)
            .count();
        let rel = byte_off - r.start;
        match &backing.writable {
            Writable::HostCow(views) => {
                // SAFETY: Test helper called only while all vCPUs are stopped between epochs.
                let slice = unsafe { views[writable_idx].as_slice() };
                u64::from_le_bytes(slice[rel..rel + 8].try_into().unwrap())
            }
            Writable::Eager(copies) => {
                // SAFETY: Test helper called only while all vCPUs are stopped between epochs.
                let slice = unsafe {
                    std::slice::from_raw_parts(
                        copies[writable_idx].base_addr() as *const u8,
                        copies[writable_idx].mem_size(),
                    )
                };
                u64::from_le_bytes(slice[rel..rel + 8].try_into().unwrap())
            }
            #[cfg(gdb)]
            Writable::DebugAll(copies) => {
                let span_idx = self
                    .stage2_spans
                    .iter()
                    .position(|(sr, _)| sr == r)
                    .unwrap();
                // SAFETY: Test helper called only while all vCPUs are stopped between epochs.
                let slice = unsafe {
                    std::slice::from_raw_parts(
                        copies[span_idx].base_addr() as *const u8,
                        copies[span_idx].mem_size(),
                    )
                };
                u64::from_le_bytes(slice[rel..rel + 8].try_into().unwrap())
            }
        }
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn baseline_file(&self) -> Option<&std::fs::File> {
        self.baseline.as_ref()
    }
}
