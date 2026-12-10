// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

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
    /// Map a sealed baseline file privately. Pages are copied on first
    /// write and discarded on reset. Falls back to `Eager` when the host
    /// cannot create a sealed memfd.
    HostCow,
}

#[cfg(all(test, feature = "private-smp-receipt"))]
#[test]
fn private_receipt_image_and_archive_preserve_raw_identity() {
    let mut cfg = crate::sandbox::SandboxConfiguration::default();
    cfg.set_num_vcpus(2).unwrap();
    let image = Image::load(
        crate::private_receipt::tests::inert_elf(),
        cfg,
        Privatization::Eager,
        false,
    )
    .unwrap();
    assert_eq!(image.elf_len, 4368);
    assert_eq!(
        hex::encode(image.elf_sha256),
        "07bfd7ba3374a642e76e5f4040433d3c6d2897b36f03c92101ab00e8a0416ca1"
    );
    let seal = || {
        image
            .seal_initrd(crate::mem::layout::KVM_SMP_INITRD_GPA, b"raw".to_vec(), 32)
            .unwrap()
    };
    let archive = seal();
    let backing = archive.memory.clone();
    assert_eq!(archive.mapped_len(Some(&backing)), Some(3));
    assert_eq!(archive.mapped_len(Some(&seal().memory)), None);
    assert_eq!(archive.mapped_len(None), None);
    assert_eq!(&backing.as_slice()[..4], b"raw\0");
    assert_eq!(backing.mem_size(), PAGE_SIZE);
}

pub(super) struct Image {
    #[cfg(test)]
    pub(super) boot_plan: Option<super::pt_boot::Plan>,
    #[cfg(test)]
    pub(super) runtime_slot: Option<RuntimeSlot>,
    #[cfg(test)]
    fixed: Option<crate::sandbox::snapshot::smp_file::FixedBinding>,
    pub(super) elf_sha256: [u8; 32],
    #[cfg(feature = "private-smp-receipt")]
    pub(super) elf_len: u64,
    roots: u32,
    template: ReadonlySharedMemory,
    /// Sealed baseline behind `template` under [`Privatization::HostCow`].
    baseline: Option<std::fs::File>,
    segments: Vec<(Range<usize>, BasicMapping)>,
    base: u64,
    pub(super) entry: u64,
    pub(super) cpl0_syscall_entry: Option<u64>,
    pub(super) snapshot_resume: bool,
    resume_symbols: Option<crate::mem::elf::SmpResumeSymbols>,
    pub(super) layout: SandboxMemoryLayout,
    tables: Box<[u8]>,
}

#[derive(Clone)]
pub(super) struct Initrd {
    gpa: u64,
    #[cfg(any(test, feature = "private-smp-receipt"))]
    raw_len: usize,
    memory: ReadonlySharedMemory,
}

#[cfg(feature = "private-smp-receipt")]
impl Initrd {
    pub(super) fn mapped_len(&self, backing: Option<&ReadonlySharedMemory>) -> Option<u64> {
        // attach() returns this partition only after registering its sealed slot read-only.
        let mapped = backing?;
        (mapped.base_addr() == self.memory.base_addr()
            && mapped.mem_size() == self.memory.mem_size())
        .then_some(self.raw_len as u64)
    }
}

#[cfg(test)]
pub(super) const RUNTIME_BYTES: usize = 2 * PAGE_SIZE;
#[cfg(test)]
pub(super) const RUNTIME_GPA: u64 = crate::mem::layout::KVM_SMP_INITRD_GPA + 2 * PAGE_SIZE as u64;
#[cfg(test)]
pub(super) const ALLOCATOR_GPA: u64 = 8 << 30;
#[cfg(test)]
pub(super) const ALLOCATOR_BYTES: usize = 192 << 20;

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) struct RuntimeSlot {
    pub(super) id: u32,
    pub(super) gpa: u64,
    pub(super) bytes: usize,
}

#[cfg(test)]
impl RuntimeSlot {
    pub(super) fn checked(
        layout: &SandboxMemoryLayout,
        (gpa, bytes): (u64, usize),
        segments: usize,
        slots: usize,
    ) -> Result<Self> {
        use hyperlight_common::layout::{SCRATCH_TOP_GPA, scratch_base_gpa};

        use crate::mem::layout::{
            KVM_SMP_HIGH_INITRD_GPA, KVM_SMP_HIGH_INITRD_LIMIT, KVM_SMP_INITRD_GPA,
        };

        match (gpa, bytes) {
            (RUNTIME_GPA, RUNTIME_BYTES) => {
                layout.smp_initrd_slot_size(KVM_SMP_INITRD_GPA, 2 * PAGE_SIZE + bytes)?;
            }
            (ALLOCATOR_GPA, ALLOCATOR_BYTES) => {
                const END: u64 = ALLOCATOR_GPA + ALLOCATOR_BYTES as u64;
                const {
                    assert!(ALLOCATOR_GPA.is_multiple_of(PAGE_SIZE as u64));
                    assert!(ALLOCATOR_BYTES.is_multiple_of(PAGE_SIZE));
                    // Above both archive windows and all 32-bit MMIO and KVM private pages.
                    assert!(ALLOCATOR_GPA >= KVM_SMP_HIGH_INITRD_GPA + KVM_SMP_HIGH_INITRD_LIMIT);
                    assert!(END - 1 <= SCRATCH_TOP_GPA as u64 && END <= 1 << 47);
                }
                let size = layout.get_scratch_size();
                if END > scratch_base_gpa(size) || END > scratch_base_gva(size) {
                    return Err(new_error!("allocator fixture overlaps scratch"));
                }
                let len = layout.get_memory_size()?;
                for base in [layout.get_guest_code_gpa(), layout.get_guest_code_gva()] {
                    let end = base
                        .checked_add(len)
                        .ok_or_else(|| new_error!("ELF extent wraps"))?;
                    if (base as u64) < END && end as u64 > gpa {
                        return Err(new_error!("allocator fixture overlaps ELF"));
                    }
                }
            }
            _ => return Err(new_error!("incompatible fixed runtime RAM geometry")),
        }
        let id = segments
            .checked_add(2)
            .filter(|&n| n < slots)
            .ok_or_else(|| new_error!("no KVM slot for fixed runtime RAM"))?;
        Ok(Self {
            id: u16::try_from(id)?.into(),
            gpa,
            bytes,
        })
    }
}

impl Image {
    pub(super) fn seal_initrd(&self, gpa: u64, mut bytes: Vec<u8>, slots: usize) -> Result<Initrd> {
        let len = self.layout.smp_initrd_slot_size(gpa, bytes.len())?;
        if self.segments.len() + 1 >= slots {
            return Err(new_error!(
                "no KVM memory slot available for the SMP initrd"
            ));
        }
        #[cfg(any(test, feature = "private-smp-receipt"))]
        let raw_len = bytes.len();
        bytes.resize(len, 0);
        Ok(Initrd {
            gpa,
            #[cfg(any(test, feature = "private-smp-receipt"))]
            raw_len,
            memory: ReadonlySharedMemory::sealed(&bytes)?.0,
        })
    }

    pub(super) fn format(&self) -> crate::sandbox::snapshot::smp_file::Format {
        use crate::sandbox::snapshot::smp_file::Format;
        #[cfg(test)]
        if let Some(binding) = self.fixed {
            return Format::Fixed(binding);
        }
        Format::V7
    }

    #[cfg(test)]
    pub(super) fn fixed_windows(&self) -> Option<[Range<u64>; 2]> {
        use hyperlight_common::layout::SCRATCH_TOP_ALLOCATOR_OFFSET;
        self.fixed?;
        let size = self.layout.get_scratch_size();
        let base = scratch_base_gva(size);
        let tables = base + self.layout.get_pt_base_scratch_offset() as u64;
        let allocator = base + (size as u64 - SCRATCH_TOP_ALLOCATOR_OFFSET);
        Some([
            tables..tables + self.tables.len() as u64,
            allocator..allocator + 8,
        ])
    }

    #[cfg(test)]
    pub(super) fn bind_fixed(
        &mut self,
        archive: &Initrd,
        runtime: Option<(u64, usize)>,
        slots: usize,
    ) -> Result<()> {
        use sha2::{Digest, Sha256};

        use crate::mem::layout::KVM_SMP_INITRD_GPA;
        use crate::sandbox::snapshot::smp_file::FixedBinding;
        let len = self
            .layout
            .smp_initrd_slot_size(archive.gpa, archive.raw_len)?;
        if archive.gpa != KVM_SMP_INITRD_GPA
            || len != 2 * PAGE_SIZE
            || len != archive.memory.mem_size()
        {
            return Err(new_error!("fixed reference requires two low archive pages"));
        }
        let lstar = self
            .cpl0_syscall_entry
            .ok_or_else(|| new_error!("fixed reference requires CPL0 syscall ABI"))?;
        let pt = Self::canonical_buffer(&self.layout, &self.segments, self.base);
        let runtime_slot = runtime
            .map(|geometry| {
                RuntimeSlot::checked(&self.layout, geometry, self.segments.len(), slots)
            })
            .transpose()?;
        // SAFETY: The buffer is private. The validated low range is aligned and disjoint.
        unsafe {
            vmem::map(
                &pt,
                Mapping {
                    phys_base: archive.gpa,
                    virt_base: archive.gpa,
                    len: len as u64,
                    kind: MappingKind::Basic(BasicMapping {
                        readable: true,
                        writable: false,
                        executable: false,
                    }),
                },
            );
        }
        if pt.size() != self.tables.len() {
            return Err(new_error!("fixed archive requires another lower table"));
        }
        self.install_runtime_tables(pt, runtime_slot)?;
        self.fixed = Some(FixedBinding {
            archive_gpa: archive.gpa,
            archive_bytes: archive.raw_len,
            archive_sha256: Sha256::digest(&archive.memory.as_slice()[..archive.raw_len]).into(),
            lstar,
        });
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn bind_native_allocator(&mut self, slots: usize) -> Result<()> {
        if self.boot_plan.is_some()
            || self.fixed.is_some()
            || self.runtime_slot.is_some()
            || self.cpl0_syscall_entry.is_some()
            || self.snapshot_resume
            || self.layout.get_transport_arena().num_vcpus() != 2
        {
            return Err(new_error!(
                "allocator witness requires a fresh native bit-0-only SMP image"
            ));
        }
        let slot = RuntimeSlot::checked(
            &self.layout,
            (ALLOCATOR_GPA, ALLOCATOR_BYTES),
            self.segments.len(),
            slots,
        )?;
        let pt = Self::canonical_buffer(&self.layout, &self.segments, self.base);
        self.install_runtime_tables(pt, Some(slot))
    }

    #[cfg(test)]
    pub(super) fn native_allocator_slot(&self) -> Option<RuntimeSlot> {
        self.runtime_slot.filter(|_| self.fixed.is_none())
    }

    #[cfg(test)]
    fn install_runtime_tables(
        &mut self,
        pt: GuestPageTableBuffer,
        runtime_slot: Option<RuntimeSlot>,
    ) -> Result<()> {
        if let Some(slot) = runtime_slot {
            let mapping = Mapping {
                phys_base: slot.gpa,
                virt_base: slot.gpa,
                len: slot.bytes as u64,
                kind: MappingKind::Basic(BasicMapping {
                    readable: true,
                    writable: true,
                    executable: false,
                }),
            };
            // SAFETY: Only host-built tables in this private buffer are reachable.
            let walk = || unsafe {
                vmem::walk_va_spaces(&pt, &[pt.initial_root()], mapping.virt_base, mapping.len)
            };
            if !matches!(walk().as_slice(), [(_, ranges)] if ranges.is_empty()) {
                return Err(new_error!("fixed runtime VA is already mapped"));
            }
            // SAFETY: The checked physical slot is disjoint and the entire VA range is free.
            unsafe { vmem::map(&pt, mapping) };
            if !matches!(walk().as_slice(), [(_, ranges)] if matches!(ranges.as_slice(),
                [vmem::SpaceAwareMapping::ThisSpace(m)] if m.virt_base == slot.gpa
                    && m.phys_base == slot.gpa && m.len == mapping.len && m.kind == mapping.kind))
            {
                return Err(new_error!("incomplete fixed runtime identity mapping"));
            }
        }
        let tables = pt.into_bytes();
        self.layout.ensure_page_tables_fit(tables.len())?;
        self.runtime_slot = runtime_slot;
        self.tables = tables;
        Ok(())
    }

    pub(super) fn check_kernel_gs_base(&self, base: u64) -> Result<()> {
        if base != 0 && !self.contains(base, true, false) {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "kernel GS base outside writable image memory",
            });
        }
        Ok(())
    }

    pub(super) fn check_resume_registers(
        &self,
        s: &crate::hypervisor::regs::CommonSpecialRegisters,
    ) -> Result<()> {
        let expected = crate::hypervisor::regs::CommonSpecialRegisters::standard_64bit_defaults(0);
        if s.cr0 != expected.cr0
            || s.cr4 != expected.cr4
            || s.efer != expected.efer
            || s.cs.l != 1
            || s.cs.dpl != 0
            || s.cs.present != 1
            || s.ss.dpl != 0
            || s.ds.dpl != 0
        {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "unsupported long-mode register state",
            });
        }
        self.check_table_range(s.gdt.base, s.gdt.limit.into())?;
        self.check_table_range(s.idt.base, s.idt.limit.into())?;
        self.check_table_range(s.tr.base, s.tr.limit.into())?;
        for segment in [s.cs, s.ds, s.es, s.fs, s.gs, s.ss, s.ldt] {
            if segment.base != 0 && !self.contains(segment.base, true, false) {
                return Err(crate::HyperlightError::InvalidSmpSnapshot {
                    reason: "vCPU segment references memory outside the image",
                });
            }
        }
        Ok(())
    }

    pub(super) fn check_table_range(&self, base: u64, limit: u64) -> Result<()> {
        let end = base
            .checked_add(limit)
            .and_then(|end| end.checked_sub(self.base));
        if !self.segments.iter().any(|(r, p)| {
            p.writable
                && base
                    .checked_sub(self.base)
                    .is_some_and(|start| r.contains(&(start as usize)))
                && end.is_some_and(|e| r.contains(&(e as usize)))
        }) {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "descriptor table outside writable image memory",
            });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn check_fixed_tables(
        &self,
        host: &crate::mem::shared_mem::HostSharedMemory,
    ) -> Result<u32> {
        self.check_table_windows(host, host)
    }

    #[cfg(test)]
    pub(super) fn check_table_windows(
        &self,
        host: &crate::mem::shared_mem::HostSharedMemory,
        metadata: &crate::mem::shared_mem::HostSharedMemory,
    ) -> Result<u32> {
        use hyperlight_common::layout::SCRATCH_TOP_ALLOCATOR_OFFSET;
        let allocator = metadata
            .read::<u64>(self.layout.get_scratch_size() - SCRATCH_TOP_ALLOCATOR_OFFSET as usize)?;
        self.check_table_bytes(
            allocator,
            |dst, offset| Ok(host.copy_to_slice(dst, offset)?),
        )
    }

    pub(super) fn check_frozen_tables(
        &self,
        frozen: &crate::mem::shared_mem::FrozenScratch,
    ) -> Result<u32> {
        use hyperlight_common::layout::SCRATCH_TOP_ALLOCATOR_OFFSET;
        let mut allocator = [0; 8];
        frozen.copy_to_slice(
            &mut allocator,
            self.layout.get_scratch_size() - SCRATCH_TOP_ALLOCATOR_OFFSET as usize,
        )?;
        self.check_table_bytes(u64::from_le_bytes(allocator), |dst, offset| {
            Ok(frozen.copy_to_slice(dst, offset)?)
        })
    }

    fn check_table_bytes(
        &self,
        allocator: u64,
        read: impl Fn(&mut [u8], usize) -> Result<()>,
    ) -> Result<u32> {
        let extra = allocator
            .checked_sub(self.layout.get_pt_base_gpa() + self.tables.len() as u64)
            .filter(|n| n.is_multiple_of(PAGE_SIZE as u64) && *n <= 7 * PAGE_SIZE as u64)
            .ok_or(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "invalid scratch allocator",
            })?;
        let roots = 1 + (extra / PAGE_SIZE as u64) as u32;
        self.table_len(roots)?;
        let mut page = [0; PAGE_SIZE];
        let pages = self.tables.as_chunks::<PAGE_SIZE>().0;
        for (n, original) in pages
            .iter()
            .chain(std::iter::repeat_n(&pages[0], roots as usize - 1))
            .enumerate()
        {
            read(
                &mut page,
                self.layout.get_pt_base_scratch_offset() + n * PAGE_SIZE,
            )?;
            for (a, b) in original
                .as_chunks::<8>()
                .0
                .iter()
                .zip(page.as_chunks::<8>().0)
            {
                // Hardware can set accessed and dirty bits on present entries.
                let mask = if a[0] & 1 == 1 { 0x60 } else { 0 };
                if a[0] & !mask != b[0] & !mask || a[1..] != b[1..] {
                    return Err(crate::HyperlightError::InvalidSmpSnapshot {
                        reason: "guest changed the fixed page tables",
                    });
                }
            }
        }
        Ok(roots)
    }

    fn table_len(&self, roots: u32) -> Result<usize> {
        Self::checked_table_len(&self.layout, self.tables.len(), roots)
    }

    fn checked_table_len(
        layout: &SandboxMemoryLayout,
        canonical: usize,
        roots: u32,
    ) -> Result<usize> {
        if !(1..=8).contains(&roots) {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "invalid root count",
            });
        }
        let len = canonical + (roots as usize - 1) * PAGE_SIZE;
        layout.ensure_page_tables_fit(len)?;
        Ok(len)
    }

    pub(super) fn root_index(&self, gpa: u64) -> Result<u32> {
        let base = self.layout.get_pt_base_gpa();
        if gpa == base {
            return Ok(0);
        }
        gpa.checked_sub(base + self.tables.len() as u64)
            .filter(|offset| {
                offset.is_multiple_of(PAGE_SIZE as u64) && *offset < 7 * PAGE_SIZE as u64
            })
            .map(|offset| 1 + (offset / PAGE_SIZE as u64) as u32)
            .ok_or(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "unsupported page-table root",
            })
    }

    pub(super) fn root_gpa(&self, index: u32) -> Result<u64> {
        if index >= self.roots {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "root index outside rebuilt tables",
            });
        }
        Ok(self.layout.get_pt_base_gpa()
            + if index == 0 {
                0
            } else {
                self.table_len(index)? as u64
            })
    }
    pub(super) fn load(
        bytes: Vec<u8>,
        config: crate::sandbox::SandboxConfiguration,
        mode: Privatization,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        Self::load_inner(
            bytes,
            config,
            mode,
            cpl0_syscalls,
            #[cfg(test)]
            None,
        )
    }

    pub(super) fn load_inner(
        bytes: Vec<u8>,
        config: crate::sandbox::SandboxConfiguration,
        mode: Privatization,
        cpl0_syscalls: bool,
        #[cfg(test)] profile: Option<(super::pt_boot::Inputs, [u8; 32], usize)>,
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
        let (elf_sha256, _elf_len) = ElfInfo::original_identity(&bytes);
        #[cfg(test)]
        if profile
            .as_ref()
            .is_some_and(|(input, _, _)| input.elf != elf_sha256)
        {
            return Err(new_error!("profile original ELF digest mismatch"));
        }
        let mut elf = ElfInfo::new(bytes)?;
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
        let mut layout = SandboxMemoryLayout::new(config, elf.get_va_size())?;
        let gpa = layout.get_guest_code_gpa() as u64;
        let base = if elf.is_pie() { gpa } else { elf.get_base_va() };
        let end = base
            .checked_add(len as u64)
            .ok_or_else(|| new_error!("SMP image wraps"))?;
        if end > (1 << 47)
            || end > scratch_base_gva(layout.get_scratch_size())
            || (base < XAPIC_BASE_GPA + PAGE_SIZE as u64 && end > XAPIC_BASE_GPA)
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
        #[cfg(test)]
        let mut veneer_hashes = Vec::new();
        #[cfg(test)]
        let boot_plan = profile
            .map(|(input, pin, slots)| {
                for stack in &input.stacks {
                    if stack.span.base < 1 << 47
                        && !stack
                            .span
                            .base
                            .checked_sub(base)
                            .is_some_and(|rva| elf.profile_stack_fits(rva, stack.span.bytes))
                    {
                        return Err(new_error!("profile stack exceeds writable ELF memory"));
                    }
                }
                for v in &input.veneers {
                    let expected = <sha2::Sha256 as sha2::Digest>::digest(
                        elf.profile_veneer(v.base, v.bytes)?,
                    );
                    veneer_hashes.push((v.base as usize..(v.base + v.bytes) as usize, expected));
                }
                input
                    .propose(&layout, &segments, entry, elf_sha256, slots)?
                    .pin(&pin)
            })
            .transpose()?;
        let cpl0_syscall_entry = cpl0_syscalls
            .then(|| elf.smp_cpl0_syscall_entry(base))
            .transpose()?;
        let snapshot_resume = elf
            .guest_features()
            .is_some_and(|f| f.smp_snapshot_resume());
        #[cfg(test)]
        if boot_plan.is_some() && (snapshot_resume || cpl0_syscall_entry.is_some()) {
            return Err(new_error!(
                "profile admits only fresh native SMP without CPL0 syscalls"
            ));
        }
        let resume_symbols = elf.take_resume_symbols().and_then(|mut symbols| {
            for value in symbols
                .entries
                .iter_mut()
                .chain(symbols.stacks[..count as usize].iter_mut())
            {
                *value = value.checked_sub(elf.get_base_va())?.checked_add(base)?;
            }
            Some(symbols)
        });
        let mut staged = ExclusiveSharedMemory::new(len)?;
        elf.load_at(base, staged.as_mut_slice())?;
        #[cfg(test)]
        for (r, expected) in veneer_hashes {
            if staged
                .as_slice()
                .get(r)
                .is_none_or(|actual| <sha2::Sha256 as sha2::Digest>::digest(actual) != expected)
            {
                return Err(new_error!("profile relocation changed linked veneer bytes"));
            }
        }
        let sealed = match mode {
            Privatization::Eager => None,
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
        #[cfg(test)]
        let tables = if boot_plan.is_some() {
            Box::default()
        } else {
            Self::build_tables(&layout, &segments, base)?
        };
        #[cfg(not(test))]
        let tables = Self::build_tables(&layout, &segments, base)?;
        Ok(Self {
            #[cfg(test)]
            boot_plan,
            #[cfg(test)]
            fixed: None,
            #[cfg(test)]
            runtime_slot: None,
            elf_sha256,
            #[cfg(feature = "private-smp-receipt")]
            elf_len: _elf_len,
            roots: 1,
            template,
            baseline,
            segments,
            base,
            entry,
            cpl0_syscall_entry,
            snapshot_resume,
            resume_symbols,
            layout,
            tables,
        })
    }

    fn build_tables(
        layout: &SandboxMemoryLayout,
        segments: &[(Range<usize>, BasicMapping)],
        base: u64,
    ) -> Result<Box<[u8]>> {
        let tables = Self::canonical_buffer(layout, segments, base).into_bytes();
        layout.ensure_page_tables_fit(tables.len())?;
        Ok(tables)
    }

    fn canonical_buffer(
        layout: &SandboxMemoryLayout,
        segments: &[(Range<usize>, BasicMapping)],
        base: u64,
    ) -> GuestPageTableBuffer {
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
        pt
    }

    pub(super) fn initialize_scratch(&self, scratch: &mut ExclusiveSharedMemory) -> Result<()> {
        if scratch.mem_size() != self.layout.get_scratch_size() {
            return Err(new_error!("SMP image scratch size mismatch"));
        }
        use hyperlight_common::layout::*;
        let size = scratch.mem_size();
        let arena = self.layout.get_transport_arena();
        let table_len = self.tables.len();
        let table_len = {
            for index in 1..self.roots {
                scratch.copy_from_slice(
                    &self.tables[..PAGE_SIZE],
                    self.layout.get_pt_base_scratch_offset()
                        + table_len
                        + (index as usize - 1) * PAGE_SIZE,
                )?;
            }
            self.table_len(self.roots)?
        };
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
                self.layout.get_pt_base_gpa() + table_len as u64,
            ),
            (
                SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET,
                self.layout.get_pt_base_gpa(),
            ),
        ] {
            #[cfg(test)]
            if self.boot_plan.is_some()
                && matches!(
                    offset,
                    SCRATCH_TOP_ALLOCATOR_OFFSET | SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET
                )
            {
                continue;
            }
            scratch.copy_from_slice(&value.to_le_bytes(), size - offset as usize)?;
        }
        #[cfg(test)]
        if self.boot_plan.is_some() {
            return Ok(());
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

    pub(super) fn resume_boundary(&self, id: usize) -> Result<(u64, u64)> {
        let invalid = || crate::HyperlightError::InvalidSmpSnapshot {
            reason: "ELF has no valid fixed vCPU resume boundary",
        };
        let symbols = self.resume_symbols.as_ref().ok_or_else(invalid)?;
        let entry = symbols.entries[usize::from(id != 0)];
        let stack = *symbols.stacks.get(id).ok_or_else(invalid)?;
        if !self.contains(entry, false, true)
            || !stack.is_multiple_of(16)
            || stack
                .checked_sub(1)
                .is_none_or(|sp| !self.contains(sp, true, false))
        {
            return Err(invalid());
        }
        Ok((entry, stack))
    }

    pub(super) fn ap_registers(
        &self,
        id: u8,
        block: [u64; 8],
    ) -> Result<(kvm_bindings::kvm_regs, u64, u64)> {
        let [entry, resume, stack, gs, arg, ..] = block;
        #[cfg(test)]
        if let Some(p) = &self.boot_plan
            && (!p.accepts_ap(id, entry, resume, stack) || gs != 0 || arg != 0)
        {
            return Err(new_error!(
                "AP start block differs from admitted boot tuple"
            ));
        }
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
        #[cfg(test)]
        if let Some(p) = &self.boot_plan {
            if initrd.is_some() || self.runtime_slot.is_some() || reuse.is_some() {
                return Err(new_error!(
                    "profile accepts only fresh private backing without an archive"
                ));
            }
            p.attach(&mut partition)?;
        }
        let writable = || self.segments.iter().filter(|(_, perms)| perms.writable);
        let backing = match (&self.baseline, reuse) {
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
            #[cfg(test)]
            if let Some(p) = &self.boot_plan {
                let planned = p.slot(i + 1);
                if (
                    slot.guest_phys_addr,
                    slot.memory_size,
                    slot.flags & KVM_MEM_READONLY != 0,
                ) != (planned.gpa, planned.bytes, planned.readonly)
                {
                    return Err(new_error!("ELF backing differs from pinned profile slot"));
                }
            }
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

    /// Writable segments as `(slot, image range)`.
    fn writable_slots(&self) -> impl Iterator<Item = (u32, &Range<usize>)> {
        self.segments
            .iter()
            .enumerate()
            .filter(|(_, (_, perms))| perms.writable)
            .map(|(i, (r, _))| (i as u32 + 1, r))
    }

    #[cfg(test)]
    pub(super) fn baseline(&self) -> Option<&std::fs::File> {
        self.baseline.as_ref()
    }

    pub(super) fn checkpoint_bytes(&self) -> &[u8] {
        self.template.as_slice()
    }

    pub(super) fn read_checkpoint_gpa(&self, gpa: u64, dst: &mut [u8]) -> Result<()> {
        let invalid = || crate::HyperlightError::InvalidSmpSnapshot {
            reason: "root finder read outside an image segment",
        };
        let start = gpa
            .checked_sub(self.layout.get_guest_code_gpa() as u64)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(invalid)?;
        let end = start.checked_add(dst.len()).ok_or_else(invalid)?;
        if !self
            .segments
            .iter()
            .any(|(r, _)| r.contains(&start) && end <= r.end)
        {
            return Err(invalid());
        }
        dst.copy_from_slice(
            self.checkpoint_bytes()
                .get(start..end)
                .ok_or_else(invalid)?,
        );
        Ok(())
    }

    pub(super) fn checkpoint_tables(
        &self,
        size: usize,
    ) -> Result<(SandboxMemoryLayout, Box<[u8]>)> {
        let layout = self.layout.with_scratch_size(size)?;
        #[cfg(test)]
        if self.fixed.is_some() {
            if size != self.layout.get_scratch_size() {
                return Err(new_error!(
                    "fixed reference requires original scratch geometry"
                ));
            }
            return Ok((layout, self.tables.clone()));
        }
        if self
            .base
            .checked_add(self.template.mem_size() as u64)
            .is_none_or(|end| end > scratch_base_gva(size))
        {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "scratch overlaps the image",
            });
        }
        let tables = Self::build_tables(&layout, &self.segments, self.base)?;
        Ok((layout, tables))
    }

    pub(super) fn with_checkpoint_bytes(
        &self,
        bytes: &[u8],
        size: usize,
        roots: u32,
    ) -> Result<Self> {
        #[cfg(test)]
        if self.boot_plan.is_some() {
            return Err(new_error!("profile does not admit checkpoint bytes"));
        }
        let (layout, tables) = self.checkpoint_tables(size)?;
        Self::checked_table_len(&layout, tables.len(), roots)?;
        let source = self.template.as_slice();
        let invalid = || crate::HyperlightError::InvalidSmpSnapshot {
            reason: "image bytes differ outside writable segments",
        };
        if bytes.len() != source.len() {
            return Err(invalid());
        }
        let mut cursor = 0;
        for (_, range) in self.writable_slots() {
            if source
                .get(cursor..range.start)
                .is_none_or(|s| s != &bytes[cursor..range.start])
            {
                return Err(invalid());
            }
            cursor = range.end;
        }
        if source[cursor..] != bytes[cursor..] {
            return Err(invalid());
        }
        let (template, baseline) = if self.baseline.is_some() {
            let (template, file) = ReadonlySharedMemory::sealed(bytes)?;
            (template, Some(file))
        } else {
            (ReadonlySharedMemory::from_bytes(bytes, bytes.len())?, None)
        };
        Ok(Self {
            #[cfg(test)]
            boot_plan: None,
            #[cfg(test)]
            fixed: self.fixed,
            #[cfg(test)]
            runtime_slot: self.runtime_slot,
            elf_sha256: self.elf_sha256,
            #[cfg(feature = "private-smp-receipt")]
            elf_len: self.elf_len,
            roots,
            template,
            baseline,
            segments: self.segments.clone(),
            base: self.base,
            entry: self.entry,
            cpl0_syscall_entry: self.cpl0_syscall_entry,
            snapshot_resume: self.snapshot_resume,
            resume_symbols: self.resume_symbols.clone(),
            tables,
            layout,
        })
    }
}

/// Memory behind one partition's image slots. The partition's VM must
/// drop first.
pub(super) struct Backing {
    template: ReadonlySharedMemory,
    writable: Writable,
}

enum Writable {
    Eager(Vec<GuestSharedMemory>),
    HostCow {
        /// One view per writable segment, in segment order.
        views: Vec<PrivateFileView>,
        /// Image pages written since the last reset, one bit per page.
        dirty: Vec<u64>,
    },
}

impl Backing {
    #[cfg(test)]
    pub(super) fn scalar_fields<'a>(
        &'a mut self,
        image: &Image,
        binding: &crate::mem::pt_graph::reservations::Admitted,
    ) -> Result<ScalarFields<'a>> {
        let Writable::HostCow { views, .. } = &mut self.writable else {
            return Err(new_error!("structural read requires private image views"));
        };
        if self.template.base_addr() != image.template.base_addr()
            || !binding.check_loaded(self.template.as_slice())
            || views.len() != image.writable_slots().count()
            || !views.iter_mut().all(PrivateFileView::sole_mapping_owner)
        {
            return Err(new_error!("unexpected or shared structural image backing"));
        }
        let mut fields = Vec::with_capacity(8);
        for (i, &rva) in binding.scalars().iter().enumerate() {
            let width = crate::mem::pt_graph::reservations::width(i);
            let start = usize::try_from(rva)?;
            let end = start
                .checked_add(width)
                .ok_or_else(|| new_error!("scalar wraps"))?;
            let ((_, range), view) = image
                .writable_slots()
                .zip(views.iter())
                .find(|((_, r), view)| {
                    r.start <= start && end <= r.end && r.len() == view.mem_size()
                })
                .ok_or_else(|| new_error!("scalar exceeds registered image extent"))?;
            fields.push((view, start - range.start, width));
        }
        Ok(ScalarFields(fields))
    }

    /// Return every writable page to baseline bytes. The caller must hold
    /// the only reference to the backing, so no vCPU or callback can touch it.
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

#[cfg(test)]
pub(super) struct ScalarFields<'a>(Vec<(&'a PrivateFileView, usize, usize)>);

#[cfg(test)]
impl ScalarFields<'_> {
    /// # Safety
    /// The registered machine must exclude all writers through the last field copy.
    pub(super) unsafe fn copy(&self) -> [u64; 8] {
        let mut out = [0; 8];
        for (dst, &(view, offset, len)) in out.iter_mut().zip(&self.0) {
            let mut word = [0; 8];
            // SAFETY: scalar_fields checked the full private view extent and width.
            // The caller excludes guest and kernel writes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (view.base_addr() as *const u8).add(offset),
                    word.as_mut_ptr(),
                    len,
                )
            };
            *dst = u64::from_le_bytes(word);
        }
        out
    }
}

impl Partition {
    /// # Safety
    /// The candidate must still be private and no vCPU may have entered it.
    pub(super) unsafe fn verify_staged_image(&mut self, image: &Image) -> Result<()> {
        let backing = self
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing staged image"))?;
        if backing.template.base_addr() != image.template.base_addr() {
            return Err(new_error!(
                "staged image has a different immutable baseline"
            ));
        }
        for (i, (_, range)) in image.writable_slots().enumerate() {
            let expected = &image.template.as_slice()[range.clone()];
            let matches = match &mut backing.writable {
                // SAFETY: The candidate has not run and the backing is private.
                Writable::HostCow { views, .. } => views
                    .get(i)
                    .is_some_and(|v| unsafe { v.as_slice() } == expected),
                Writable::Eager(copies) => copies
                    .get_mut(i)
                    .ok_or_else(|| new_error!("missing staged segment"))?
                    .with_contents(|bytes| bytes == expected)?,
            };
            if !matches {
                return Err(new_error!(
                    "staged writable segment differs from checkpoint"
                ));
            }
        }
        Ok(())
    }

    /// Capture the image with no writable mapping shared with the source.
    ///
    /// # Safety
    ///
    /// All vCPU workers and host callbacks must have joined.
    pub(super) unsafe fn capture_image(
        &mut self,
        image: &Image,
        layout: SandboxMemoryLayout,
        tables: Box<[u8]>,
        roots: u32,
    ) -> Result<Image> {
        #[cfg(test)]
        if image.boot_plan.is_some() {
            return Err(new_error!("profile does not admit capture"));
        }
        Image::checked_table_len(&layout, tables.len(), roots)?;
        let mut bytes = ExclusiveSharedMemory::new(image.template.mem_size())?;
        bytes.copy_from_slice(image.template.as_slice(), 0)?;
        let backing = self
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing image backing"))?;
        let (template, baseline) = match &mut backing.writable {
            Writable::HostCow { views, .. } => {
                for ((_, range), view) in image.writable_slots().zip(views) {
                    // SAFETY: All writers joined before capture.
                    let src = unsafe { view.as_slice() };
                    bytes.copy_from_slice(src, range.start)?;
                }
                let (template, file) = ReadonlySharedMemory::sealed(bytes.as_slice())?;
                (template, Some(file))
            }
            Writable::Eager(copies) => {
                for ((_, range), copy) in image.writable_slots().zip(copies) {
                    copy.with_contents(|src| bytes.copy_from_slice(src, range.start))??;
                }
                (bytes.freeze(image.template.mem_size())?, None)
            }
        };
        Ok(Image {
            #[cfg(test)]
            boot_plan: None,
            #[cfg(test)]
            fixed: image.fixed,
            #[cfg(test)]
            runtime_slot: image.runtime_slot,
            elf_sha256: image.elf_sha256,
            #[cfg(feature = "private-smp-receipt")]
            elf_len: image.elf_len,
            roots,
            template,
            baseline,
            segments: image.segments.clone(),
            base: image.base,
            entry: image.entry,
            cpl0_syscall_entry: image.cpl0_syscall_entry,
            snapshot_resume: image.snapshot_resume,
            resume_symbols: image.resume_symbols.clone(),
            layout,
            tables,
        })
    }

    /// Image pages written since the backing was last reset, as page indices.
    /// Valid only between runs. KVM logs every guest write. The host never
    /// writes the private views, so the log is exact. A host writer would
    /// have to record its pages in the same bitmap.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn dirty_pages(&mut self, image: &Image) -> Result<Vec<usize>> {
        let Some(Backing {
            writable: Writable::HostCow { dirty, .. },
            ..
        }) = &mut self.image
        else {
            return Err(new_error!("SMP image backing has no dirty log"));
        };
        for (slot, r) in image.writable_slots() {
            // Without manual protection, KVM clears the log as it reads it.
            let log = self
                .vm
                .get_dirty_log(slot, r.len())
                .map_err(|e| new_error!("read SMP dirty log for slot {slot}: {e}"))?;
            let first = r.start / PAGE_SIZE;
            for (word, bits) in log.into_iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let page = first + word * 64 + bits.trailing_zeros() as usize;
                    dirty[page / 64] |= 1 << (page % 64);
                    bits &= bits - 1;
                }
            }
        }
        Ok((0..dirty.len() * 64)
            .filter(|page| dirty[page / 64] & (1 << (page % 64)) != 0)
            .collect())
    }

    /// Close the VM and keep its image memory.
    pub(super) fn into_backing(self) -> Option<Backing> {
        let Self { vm, image, .. } = self;
        drop(vm);
        image
    }
}
