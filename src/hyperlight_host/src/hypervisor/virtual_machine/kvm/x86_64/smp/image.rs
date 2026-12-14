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
    #[allow(dead_code)]
    Eager,
    /// Map a sealed baseline file privately. Pages are copied on first
    /// write and discarded on reset. Falls back to `Eager` when the host
    /// cannot create a sealed memfd.
    HostCow,
}

pub(super) struct Image {
    template: ReadonlySharedMemory,
    /// Sealed baseline behind `template` under [`Privatization::HostCow`].
    baseline: Option<std::fs::File>,
    segments: Vec<(Range<usize>, BasicMapping)>,
    base: u64,
    pub(super) entry: u64,
    pub(super) cpl0_syscall_entry: Option<u64>,
    pub(super) layout: SandboxMemoryLayout,
    tables: Box<[u8]>,
}

#[derive(Clone)]
pub(super) struct Initrd {
    gpa: u64,
    memory: ReadonlySharedMemory,
}

impl Image {
    pub(super) fn seal_initrd(&self, gpa: u64, mut bytes: Vec<u8>, slots: usize) -> Result<Initrd> {
        let len = self.layout.smp_initrd_slot_size(gpa, bytes.len())?;
        if self.segments.len() + 1 >= slots {
            return Err(new_error!(
                "no KVM memory slot available for the SMP initrd"
            ));
        }
        bytes.resize(len, 0);
        Ok(Initrd {
            gpa,
            memory: ReadonlySharedMemory::sealed(&bytes)?.0,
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

        let mut staged = ExclusiveSharedMemory::new(len)?;
        elf.load_at(base, staged.as_mut_slice())?;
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
        let tables = Self::build_tables(&layout, &segments, base)?;
        Ok(Self {
            template,
            baseline,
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
}

/// Memory behind one partition's image slots. The partition's VM must drop first.
pub(super) struct Backing {
    template: ReadonlySharedMemory,
    writable: Writable,
}

enum Writable {
    Eager(Vec<GuestSharedMemory>),
    HostCow {
        views: Vec<PrivateFileView>,
        dirty: Vec<u64>,
    },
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
}

impl Partition {
    pub(super) fn into_backing(self) -> Option<Backing> {
        let Self { vm, image, .. } = self;
        drop(vm);
        image
    }
}
