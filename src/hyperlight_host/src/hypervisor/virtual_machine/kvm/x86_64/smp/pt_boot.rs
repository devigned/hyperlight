// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Private fresh-boot layout. All inputs describe destination-owned memory.

use std::ops::Range;

use hyperlight_common::layout::{
    SCRATCH_TOP_GPA, SCRATCH_TOP_GVA, XAPIC_BASE_GPA, scratch_base_gpa, scratch_base_gva,
    scratch_reserved_top_gpa, scratch_reserved_top_gva, scratch_transport_end_gva,
};
use hyperlight_common::vmem::{self, BasicMapping, Mapping, MappingKind, MmioMapping, PAGE_SIZE};
use sha2::{Digest, Sha256};

use crate::mem::layout::{KVM_IDENTITY_MAP_GPA, SandboxMemoryLayout};
use crate::mem::mgr::GuestPageTableBuffer;
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, GuestSharedMemory, ReadonlySharedMemory, SharedMemory,
};
use crate::{Result, new_error};

const PAGE: u64 = PAGE_SIZE as u64;

#[derive(Debug, thiserror::Error)]
#[error("profile Abort on vCPU {cpu}: {reason:#010x} ({what})")]
pub(super) struct Refusal {
    pub(super) cpu: usize,
    pub(super) reason: u32,
    what: &'static str,
}

pub(super) fn abort(cpu: usize, reason: u32) -> crate::HyperlightError {
    let what = match reason {
        0x48500001 => "descriptor",
        0x48500002 => "entry/mode",
        0x48500003 => "early fault",
        0x48500004 => "post-IDT write protection",
        0x48500005 => "unsupported fixup",
        _ => return new_error!("profile Abort on vCPU {cpu}: unknown reason {reason:#010x}"),
    };
    anyhow::Error::new(Refusal { cpu, reason, what }).into()
}

#[derive(Clone, Copy)]
pub(super) struct Extent {
    pub(super) base: u64,
    pub(super) bytes: u64,
}

impl Extent {
    fn pages(self, ceiling: u64) -> Result<Range<u64>> {
        let end = self
            .base
            .checked_add(self.bytes)
            .filter(|&end| end <= ceiling);
        if self.base == 0 || self.bytes == 0 || !(self.base | self.bytes).is_multiple_of(PAGE) {
            return Err(new_error!("invalid profile page extent"));
        }
        Ok(self.base..end.ok_or_else(|| new_error!("profile page extent overflows"))?)
    }
}

fn disjoint(ranges: &[Range<u64>]) -> Result<()> {
    for (i, a) in ranges.iter().enumerate() {
        if ranges[..i]
            .iter()
            .any(|b| a.start < b.end && b.start < a.end)
        {
            return Err(new_error!("overlapping profile address ranges"));
        }
    }
    Ok(())
}

pub(super) struct Geometry {
    pub(super) locator_rva: u64,
    pub(super) descriptor_gpa: u64,
    pub(super) data: Extent,
    pub(super) bootstrap: Extent,
    pub(super) pool_bytes: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Stack {
    pub(super) span: Extent,
    pub(super) rsp: u64,
}

/// Input from the paired link and the destination. This is not a guest wire format.
pub(super) struct Inputs {
    pub(super) geometry: Geometry,
    pub(super) elf: [u8; 32],
    pub(super) veneers: [Extent; 4],
    pub(super) stacks: Vec<Stack>,
    pub(super) slot_cap: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) gpa: u64,
    pub(super) bytes: u64,
    pub(super) readonly: bool,
}

pub(super) struct Proposal {
    layout: Layout,
    entries: [u64; 4],
    stacks: Vec<Stack>,
    slots: Vec<Slot>,
    bytes: Vec<u8>,
    segments: Vec<(Range<usize>, BasicMapping)>,
}

pub(super) struct Plan {
    launch: Proposal,
    descriptor: [u8; PAGE_SIZE],
    tables: Box<[u8]>,
}

pub(super) struct Backing {
    descriptor: ReadonlySharedMemory,
    data: GuestSharedMemory,
    tables: GuestSharedMemory,
}

impl Backing {
    /// # Safety
    /// The caller must qualify both slots and exclude all writers throughout the copy.
    pub(super) unsafe fn copy_structure(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        use crate::mem::pt_graph::reservations::{BOOT, CAPACITY, POOL, ROLE_BYTES, STRIDE};
        let mut tables = vec![0; (BOOT + POOL) * PAGE_SIZE];
        let mut ledger = vec![0; ROLE_BYTES];
        let mut records = vec![0; CAPACITY * STRIDE];
        // SAFETY: qualify checks these private extents. The admitted layout fixes each
        // offset. The caller excludes concurrent access by writers to either slot.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.tables.base_ptr(),
                tables.as_mut_ptr(),
                tables.len(),
            );
            std::ptr::copy_nonoverlapping(self.data.base_ptr(), ledger.as_mut_ptr(), ledger.len());
            std::ptr::copy_nonoverlapping(
                self.data
                    .base_ptr()
                    .add(ROLE_BYTES.next_multiple_of(PAGE_SIZE)),
                records.as_mut_ptr(),
                records.len(),
            );
        }
        (tables, ledger, records)
    }

    pub(super) fn qualify(
        &mut self,
        graph: &crate::mem::pt_graph::Policy<'_>,
        descriptor: &[u8; PAGE_SIZE],
    ) -> Result<()> {
        if self.descriptor.as_slice() != descriptor
            || self.tables.mem_size()
                != (crate::mem::pt_graph::reservations::BOOT
                    + crate::mem::pt_graph::reservations::POOL)
                    * PAGE_SIZE
            || self.data.mem_size() != 64 << 20
            || self.tables.mem_size() as u64 != graph.pool.end - graph.bootstrap.start
            || self.data.mem_size() as u64 != graph.data.end - graph.data.start
            || !self.tables.sole_mapping_owner()
            || !self.data.sole_mapping_owner()
        {
            return Err(new_error!("missing exclusive native table/data backing"));
        }
        Ok(())
    }
}

impl Plan {
    pub(super) fn qualify_structure(
        &self,
        backing: &mut Backing,
        graph: &crate::mem::pt_graph::Policy<'_>,
    ) -> Result<()> {
        backing.qualify(graph, &self.descriptor)
    }

    pub(super) fn reservation_graph(
        &self,
        binding: &crate::mem::pt_graph::reservations::Admitted,
    ) -> Result<crate::mem::pt_graph::Policy<'_>> {
        let l = &self.launch.layout;
        if !binding.matches(
            self.launch.bytes[8..40].try_into()?,
            &self.descriptor[112..144],
        ) || l.bootstrap.end - l.bootstrap.start != 128 * PAGE
            || l.pool.end - l.pool.start != 64 * PAGE
            || l.data.end - l.data.start != 64 << 20
            || l.data.start != 6 << 30
            || l.cpus != 2
        {
            return Err(new_error!("reservation policy does not bind this machine"));
        }
        let graph = crate::mem::pt_graph::Policy {
            bootstrap: l.bootstrap.clone(),
            pool: l.pool.clone(),
            data: l.data.clone(),
            cpus: 2,
            template: &self.tables,
            windows: &[],
        };
        let page = binding.envelope_page();
        graph
            .check_native_template(
                l.elf_gpa
                    .checked_add(page)
                    .ok_or_else(|| new_error!("native envelope GPA overflow"))?,
                l.elf_gva
                    .checked_add(page)
                    .ok_or_else(|| new_error!("native envelope GVA overflow"))?,
            )
            .map_err(|e| new_error!("native bootstrap: {e}"))?;
        Ok(graph)
    }
    pub(super) fn root(&self) -> u64 {
        self.launch.layout.bootstrap.start
    }
    pub(super) fn slot(&self, id: usize) -> Slot {
        self.launch.slots[id]
    }
    pub(super) fn bsp(&self, dispatch: bool) -> (u64, u64) {
        let i = usize::from(dispatch);
        (self.launch.entries[i], self.launch.stacks[i].rsp)
    }
    pub(super) fn accepts_ap(&self, id: u8, entry: u64, resume: u64, rsp: u64) -> bool {
        id != 0
            && entry == self.launch.entries[2]
            && resume == self.launch.entries[3]
            && self
                .launch
                .stacks
                .get(usize::from(id) + 1)
                .is_some_and(|s| s.rsp == rsp)
    }

    pub(super) fn check_mode(&self, fd: &kvm_ioctls::VcpuFd) -> Result<()> {
        let s = fd
            .get_sregs()
            .map_err(|e| new_error!("read profile entry controls: {e}"))?;
        let cr0 = (1 << 31) | (1 << 16) | 1; // PG, WP, PE
        let efer = (1 << 11) | (1 << 10) | (1 << 8); // NXE, LMA, LME
        if s.cr3 != self.root()
            || s.cr0 & cr0 != cr0
            || s.efer & efer != efer
            || s.cr4 & ((1 << 17) | (1 << 12) | (1 << 5)) != 1 << 5
            || s.cs.l != 1
            || s.cs.dpl != 0
        {
            return Err(new_error!(
                "profile entry requires the admitted root and supervisor four-level paging with WP and NX"
            ));
        }
        Ok(())
    }
    pub(super) fn attach(&self, p: &mut super::Partition) -> Result<()> {
        if p.profile.is_some() {
            return Err(new_error!("profile backing already attached"));
        }
        let [ds, ram, pt] = self.launch.slots[self.launch.layout.first_slot as usize..] else {
            return Err(new_error!("invalid profile slot count"));
        };
        let descriptor = ReadonlySharedMemory::sealed(&self.descriptor)?.0;
        let data = ExclusiveSharedMemory::new(ram.bytes.try_into()?)?.build().1;
        let mut tables = ExclusiveSharedMemory::new(pt.bytes.try_into()?)?;
        tables.copy_from_slice(&self.tables, 0)?;
        let tables = tables.build().1;
        let b = p.profile.insert(Backing {
            descriptor,
            data,
            tables,
        });
        for (index, (slot, ptr, size)) in [
            (ds, b.descriptor.base_addr(), b.descriptor.mem_size()),
            (ram, b.data.base_addr(), b.data.mem_size()),
            (pt, b.tables.base_addr(), b.tables.mem_size()),
        ]
        .into_iter()
        .enumerate()
        {
            if size as u64 != slot.bytes {
                return Err(new_error!("profile slot size differs from backing"));
            }
            let region = kvm_bindings::kvm_userspace_memory_region {
                slot: self.launch.layout.first_slot + index as u32,
                flags: if slot.readonly {
                    kvm_bindings::KVM_MEM_READONLY
                } else {
                    0
                },
                guest_phys_addr: slot.gpa,
                memory_size: slot.bytes,
                userspace_addr: ptr as u64,
            };
            // SAFETY: Each checked slot has disjoint backing owned by the partition until after VM teardown.
            unsafe { p.vm.set_user_memory_region(region) }
                .map_err(|e| new_error!("register profile slot {}: {e}", region.slot))?;
        }
        Ok(())
    }
}

impl Inputs {
    pub(super) fn propose(
        self,
        image: &SandboxMemoryLayout,
        segments: &[(Range<usize>, BasicMapping)],
        entry: u64,
        digest: [u8; 32],
        available: usize,
    ) -> Result<Proposal> {
        let image_len = image
            .code_size()
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or_else(|| new_error!("profile ELF memory size wraps"))?;
        if digest != self.elf || self.slot_cap > available || self.slot_cap > 1 << 16 {
            return Err(new_error!(
                "profile ELF digest or KVM slot capacity mismatch"
            ));
        }
        let l = self
            .geometry
            .admit(image, image_len.try_into()?, segments.len(), self.slot_cap)?;
        if self.stacks.len() != usize::from(l.cpus) + 1 || !(2..=8).contains(&l.cpus) {
            return Err(new_error!(
                "profile requires entry stacks for all configured CPUs"
            ));
        }
        let mut policy = b"HLPTPOL1".to_vec();
        policy.extend(digest);
        let mut words = |items: &[u64]| {
            for n in items {
                policy.extend(n.to_le_bytes());
            }
        };
        words(&[
            l.cpus.into(),
            l.elf_gva,
            self.geometry.locator_rva,
            36,
            self.slot_cap.try_into()?,
        ]);
        let mut entries = [0; 4];
        let contains = |span: &Range<u64>, write: bool| {
            segments.iter().any(|(r, p)| {
                p.readable
                    && p.writable == write
                    && p.executable != write
                    && span.start >= l.elf_gva
                    && span.start - l.elf_gva >= r.start as u64
                    && span.end - l.elf_gva <= r.end as u64
            })
        };
        let mut code = Vec::new();
        for (i, v) in self.veneers.iter().enumerate() {
            let base = l
                .elf_gva
                .checked_add(v.base)
                .ok_or_else(|| new_error!("profile entry wraps"))?;
            let end = base
                .checked_add(v.bytes)
                .filter(|_| v.bytes > 0)
                .ok_or_else(|| new_error!("invalid profile veneer extent"))?;
            let span = base..end;
            // The locator follows the ELF. Bound displacement from every next RIP in this veneer.
            if !contains(&span, false)
                || l.descriptor_gva
                    .checked_sub(base)
                    .is_none_or(|d| d > i32::MAX as u64)
            {
                return Err(new_error!(
                    "profile veneer outside RX backing or locator reach"
                ));
            }
            code.push(span);
            entries[i] = base;
            words(&[v.base, v.bytes]);
        }
        disjoint(&code)?;
        if entry != entries[0] {
            return Err(new_error!("profile ELF entry differs from BSP veneer"));
        }
        let top =
            SCRATCH_TOP_GVA as u64 + 1 - hyperlight_common::layout::SCRATCH_TOP_EXN_STACK_OFFSET;
        let mut stack_ranges = Vec::new();
        for (i, s) in self.stacks.iter().enumerate() {
            let end = s
                .span
                .base
                .checked_add(s.span.bytes)
                .ok_or_else(|| new_error!("profile stack wraps"))?;
            let span = s.span.base..end;
            let scratch_ok = s.span.base >= scratch_reserved_top_gva() && end <= top;
            // Leave room for an aligned long-mode exception frame including its error code.
            if (s.rsp & !15)
                .checked_sub(6 * 8)
                .is_none_or(|bottom| bottom < span.start)
                || s.rsp > end
                || if i == 0 {
                    s.rsp != top - 8 || !scratch_ok
                } else {
                    !s.rsp.is_multiple_of(16) || !(contains(&span, true) || (i == 1 && scratch_ok))
                }
            {
                return Err(new_error!(
                    "profile stack does not fit the writable entry span"
                ));
            }
            if i >= 2
                && stack_ranges
                    .iter()
                    .any(|r: &Range<u64>| span.start < r.end && r.start < span.end)
            {
                return Err(new_error!("profile AP stack overlaps another entry stack"));
            }
            stack_ranges.push(span);
            words(&[s.span.base, s.span.bytes, s.rsp]);
        }
        let mut slots = vec![Slot {
            gpa: l.scratch.start,
            bytes: l.scratch.end - l.scratch.start,
            readonly: false,
        }];
        for (r, p) in segments {
            let end = l
                .elf_gpa
                .checked_add(r.end as u64)
                .filter(|_| r.end <= image_len && r.start < r.end)
                .ok_or_else(|| new_error!("invalid profile ELF slot"))?;
            slots.push(Slot {
                gpa: end - r.len() as u64,
                bytes: r.len() as u64,
                readonly: !p.writable,
            });
        }
        for (gpa, gva, bytes) in [
            (l.descriptor_gpa, l.descriptor_gva, PAGE),
            (
                l.scratch.start,
                l.scratch_gva,
                l.scratch.end - l.scratch.start,
            ),
            (l.data.start, l.data.start, l.data.end - l.data.start),
            (
                l.bootstrap.start,
                l.bootstrap.start,
                l.bootstrap.end - l.bootstrap.start,
            ),
            (l.pool.start, l.pool.start, l.pool.end - l.pool.start),
        ] {
            words(&[gpa, gva, bytes]);
        }
        slots.extend([
            Slot {
                gpa: l.descriptor_gpa,
                bytes: PAGE,
                readonly: true,
            },
            Slot {
                gpa: l.data.start,
                bytes: l.data.end - l.data.start,
                readonly: false,
            },
            Slot {
                gpa: l.bootstrap.start,
                bytes: l.pool.end - l.bootstrap.start,
                readonly: false,
            },
        ]);
        words(&[slots.len().try_into()?]);
        for (id, slot) in slots.iter().enumerate() {
            words(&[id as u64, slot.gpa, slot.bytes, u64::from(slot.readonly)]);
        }
        Ok(Proposal {
            layout: l,
            entries,
            stacks: self.stacks,
            slots,
            bytes: policy,
            segments: segments.to_vec(),
        })
    }
}

impl Proposal {
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(super) fn pin(self, pin: &[u8; 32]) -> Result<Plan> {
        if <[u8; 32]>::from(Sha256::digest(self.bytes())) != *pin {
            return Err(new_error!("profile launch policy digest mismatch"));
        }
        let descriptor = self.layout.descriptor(pin, self.bytes[8..40].try_into()?);
        let tables = self.layout.build_tables(&self.segments)?;
        Ok(Plan {
            launch: self,
            descriptor,
            tables,
        })
    }
}

pub(super) struct Layout {
    pub(super) descriptor_gpa: u64,
    pub(super) descriptor_gva: u64,
    pub(super) data: Range<u64>,
    pub(super) bootstrap: Range<u64>,
    pub(super) pool: Range<u64>,
    scratch: Range<u64>,
    scratch_gva: u64,
    cpus: u16,
    pub(super) first_slot: u32,
    elf_gpa: u64,
    elf_gva: u64,
}

impl Geometry {
    /// `image_bytes` is the page-rounded maximum PT_LOAD memory end relative to the load base.
    pub(super) fn admit(
        &self,
        image: &SandboxMemoryLayout,
        image_bytes: u64,
        segments: usize,
        slots: usize,
    ) -> Result<Layout> {
        let physical_end = SCRATCH_TOP_GPA as u64 + 1;
        let code_gpa = image.get_guest_code_gpa() as u64;
        let code_gva = image.get_guest_code_gva() as u64;
        if image_bytes != self.locator_rva || image_bytes == 0 || !image_bytes.is_multiple_of(PAGE)
        {
            return Err(new_error!(
                "profile locator is not at the rounded ELF memory end"
            ));
        }
        let descriptor_gva = code_gva
            .checked_add(image_bytes)
            .ok_or_else(|| new_error!("profile locator wraps"))?;
        let locator = Extent {
            base: descriptor_gva,
            bytes: PAGE,
        }
        .pages(1 << 47)?;
        let descriptor = Extent {
            base: self.descriptor_gpa,
            bytes: PAGE,
        }
        .pages(physical_end)?;
        let data = self.data.pages(physical_end)?;
        let bootstrap = self.bootstrap.pages(physical_end)?;
        let pool = Extent {
            base: bootstrap.end,
            bytes: self.pool_bytes,
        }
        .pages(physical_end)?;
        let tables = bootstrap.start..pool.end;
        let scratch = scratch_base_gpa(image.get_scratch_size())..physical_end;
        let elf_end = code_gpa
            .checked_add(image_bytes)
            .filter(|&end| end <= physical_end)
            .ok_or_else(|| new_error!("profile ELF GPA overflows"))?;
        // KVM's identity page is followed by the three-page real-mode TSS.
        let reserved = KVM_IDENTITY_MAP_GPA..KVM_IDENTITY_MAP_GPA + 4 * PAGE;
        let apic = XAPIC_BASE_GPA..XAPIC_BASE_GPA + PAGE;
        disjoint(&[
            code_gpa..elf_end,
            descriptor,
            data.clone(),
            tables.clone(),
            scratch.clone(),
            apic.clone(),
            reserved.clone(),
        ])?;
        // Scratch including its guards is in the upper canonical half. All
        // profile aliases and the whole ELF extent are in the lower half.
        disjoint(&[
            code_gva..descriptor_gva,
            locator,
            data.clone(),
            tables,
            apic,
            reserved,
        ])?;
        let first = segments
            .checked_add(1)
            .ok_or_else(|| new_error!("profile slot count overflows"))?;
        if first
            .checked_add(3)
            .is_none_or(|end| end > slots || end > 1 << 16)
        {
            return Err(new_error!(
                "no KVM slots for profile descriptor, data and tables"
            ));
        }
        Ok(Layout {
            descriptor_gpa: self.descriptor_gpa,
            descriptor_gva,
            data,
            bootstrap,
            pool,
            scratch,
            scratch_gva: scratch_base_gva(image.get_scratch_size()),
            cpus: image.get_transport_arena().num_vcpus().try_into()?,
            first_slot: first.try_into()?,
            elf_gpa: code_gpa,
            elf_gva: code_gva,
        })
    }
}

impl Layout {
    pub(super) fn build_tables(
        &self,
        segments: &[(Range<usize>, BasicMapping)],
    ) -> Result<Box<[u8]>> {
        let rw = MappingKind::Basic(BasicMapping {
            readable: true,
            writable: true,
            executable: false,
        });
        let mut maps = Vec::new();
        let mut previous_end = 0;
        for (r, p) in segments {
            if r.is_empty()
                || r.start < previous_end
                || !(r.start | r.end).is_multiple_of(PAGE_SIZE)
                || r.end as u64 > self.descriptor_gva - self.elf_gva
                || !p.readable
                || (p.writable && p.executable)
            {
                return Err(new_error!("invalid profile ELF mapping"));
            }

            previous_end = r.end;
            maps.push(Mapping {
                phys_base: self.elf_gpa + r.start as u64,
                virt_base: self.elf_gva + r.start as u64,
                len: r.len() as u64,
                kind: MappingKind::Basic(*p),
            });
        }
        let low_len = scratch_transport_end_gva()
            .checked_sub(self.scratch_gva)
            .filter(|&n| n > 0)
            .ok_or_else(|| new_error!("profile scratch does not contain transport and guard"))?;
        for (phys_base, virt_base, len, kind) in [
            (self.scratch.start, self.scratch_gva, low_len, rw),
            (
                scratch_reserved_top_gpa(),
                scratch_reserved_top_gva(),
                SCRATCH_TOP_GVA as u64 + 1 - scratch_reserved_top_gva(),
                rw,
            ),
            (
                self.data.start,
                self.data.start,
                self.data.end - self.data.start,
                rw,
            ),
            (
                self.bootstrap.start,
                self.bootstrap.start,
                self.pool.end - self.bootstrap.start,
                rw,
            ),
            (
                self.descriptor_gpa,
                self.descriptor_gva,
                PAGE,
                MappingKind::Basic(BasicMapping {
                    readable: true,
                    writable: false,
                    executable: false,
                }),
            ),
            (
                XAPIC_BASE_GPA,
                XAPIC_BASE_GPA,
                PAGE,
                MappingKind::Mmio(MmioMapping { writable: true }),
            ),
        ] {
            maps.push(Mapping {
                phys_base,
                virt_base,
                len,
                kind,
            });
        }
        maps.sort_unstable_by_key(|m| m.virt_base);
        // Each distinct VA prefix needs one child table at that level.
        let mut frames = 1;
        for shift in [39, 30, 21] {
            let mut next = 0;
            for m in &maps {
                let first = m.virt_base >> shift;
                let end = ((m.virt_base + (m.len - 1)) >> shift) + 1;
                frames += end.saturating_sub(first.max(next));
                next = end;
            }
        }
        if frames > (self.bootstrap.end - self.bootstrap.start) / PAGE {
            return Err(new_error!(
                "profile bootstrap cannot hold all initial mappings"
            ));
        }
        let pt = GuestPageTableBuffer::new(self.bootstrap.start.try_into()?);
        for m in maps {
            // SAFETY: The admitted disjoint mappings need only the counted frames in this fresh root.
            unsafe { vmem::map(&pt, m) };
        }
        let bytes = pt.into_bytes();
        if bytes.len() as u64 != frames * PAGE {
            return Err(new_error!("unexpected profile bootstrap table size"));
        }
        Ok(bytes)
    }

    pub(super) fn descriptor(
        &self,
        policy_sha256: &[u8; 32],
        elf_sha256: &[u8; 32],
    ) -> [u8; PAGE_SIZE] {
        let mut page = [0; PAGE_SIZE];
        page[..8].copy_from_slice(b"HLPTBOOT");
        page[8..10].copy_from_slice(&1u16.to_le_bytes());
        page[10..12].copy_from_slice(&176u16.to_le_bytes());
        page[16..18].copy_from_slice(&self.cpus.to_le_bytes());
        page[18] = 12;
        page[19] = 4;
        for (field, value) in page[24..112].as_chunks_mut::<8>().0.iter_mut().zip([
            self.descriptor_gva,
            self.data.start,
            self.data.end - self.data.start,
            self.bootstrap.start,
            self.bootstrap.end - self.bootstrap.start,
            self.pool.start,
            self.pool.end - self.pool.start,
            self.bootstrap.start,
            self.scratch.start,
            self.scratch.end - self.scratch.start,
            self.scratch_gva,
        ]) {
            field.copy_from_slice(&value.to_le_bytes());
        }
        page[112..144].copy_from_slice(policy_sha256);
        page[144..176].copy_from_slice(elf_sha256);
        page
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::SandboxConfiguration;

    fn image(bytes: usize) -> SandboxMemoryLayout {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);
        SandboxMemoryLayout::new(cfg, bytes).unwrap()
    }

    fn geometry() -> Geometry {
        Geometry {
            locator_rva: PAGE,
            descriptor_gpa: 4 << 20,
            data: Extent {
                base: 8 << 20,
                bytes: 2 * PAGE,
            },
            bootstrap: Extent {
                base: 16 << 20,
                bytes: 32 * PAGE,
            },
            pool_bytes: 3 * PAGE,
        }
    }

    #[test]
    fn native_partial_backing_acquisition_is_reversible() {
        use crate::mem::pt_graph::Policy;
        use crate::mem::pt_graph::reservations::{BOOT, POOL};
        let root = PAGE;
        let pool = root + BOOT as u64 * PAGE;
        let g = Policy {
            bootstrap: root..pool,
            pool: pool..pool + POOL as u64 * PAGE,
            data: 6 << 30..(6 << 30) + (64 << 20),
            cpus: 2,
            template: &[],
            windows: &[],
        };
        let bytes = [0; PAGE_SIZE];
        let mut data = ExclusiveSharedMemory::new(64 << 20).unwrap();
        data.copy_from_slice(&[0xaa, 0x77], 10239).unwrap();
        data.copy_from_slice(&[0x99, 0xbb], 0x2fff).unwrap();
        let (other, data) = data.build();
        let mut backing = Backing {
            descriptor: ReadonlySharedMemory::sealed(&bytes).unwrap().0,
            data,
            tables: ExclusiveSharedMemory::new((BOOT + POOL) * PAGE_SIZE)
                .unwrap()
                .build()
                .1,
        };
        assert!(backing.qualify(&g, &bytes).is_err());
        drop(other);
        assert!(backing.qualify(&g, &[1; PAGE_SIZE]).is_err());
        assert!(backing.qualify(&g, &bytes).is_ok());
        // SAFETY: These mappings have never been registered with a VM and have no twins.
        let (tables, ledger, records) = unsafe { backing.copy_structure() };
        assert_eq!(
            (tables.len(), ledger.len(), records.len()),
            (786432, 10240, 6144)
        );
        assert_eq!((ledger.last(), records.first()), (Some(&0xaa), Some(&0xbb)));
    }

    #[test]
    fn profile_extents_precede_table_construction() {
        let im = image(PAGE_SIZE);
        let admit = |g: Geometry| g.admit(&im, PAGE, 1, 5);
        assert!(geometry().admit(&im, PAGE, 1, 4).is_err());
        assert!(geometry().admit(&im, PAGE * 2, 1, 5).is_err());
        for gpa in [
            im.get_guest_code_gpa() as u64,
            XAPIC_BASE_GPA,
            KVM_IDENTITY_MAP_GPA,
            KVM_IDENTITY_MAP_GPA + 3 * PAGE,
            scratch_base_gpa(im.get_scratch_size()),
            geometry().bootstrap.base + PAGE,
            4 << 20,
            (8 << 20) + 1,
            u64::MAX - (PAGE - 1),
        ] {
            let mut g = geometry();
            g.data.base = gpa;
            assert!(admit(g).is_err());
        }

        let mut short = geometry();
        short.bootstrap.bytes = PAGE;
        let rx = BasicMapping {
            readable: true,
            writable: false,
            executable: true,
        };
        assert!(
            admit(short)
                .unwrap()
                .build_tables(&[(0..PAGE_SIZE, rx)])
                .is_err()
        );
    }

    #[test]
    fn independently_pinned_policy_covers_stack_tuples_and_slots() {
        let im = image(2 * PAGE_SIZE);
        let base = im.get_guest_code_gva() as u64;
        let top =
            SCRATCH_TOP_GVA as u64 + 1 - hyperlight_common::layout::SCRATCH_TOP_EXN_STACK_OFFSET;
        let segments = [
            (
                0..PAGE_SIZE,
                BasicMapping {
                    readable: true,
                    writable: false,
                    executable: true,
                },
            ),
            (
                PAGE_SIZE..2 * PAGE_SIZE,
                BasicMapping {
                    readable: true,
                    writable: true,
                    executable: false,
                },
            ),
        ];
        let stack = |base, bytes, rsp| Stack {
            span: Extent { base, bytes },
            rsp,
        };
        let inputs = || Inputs {
            geometry: Geometry {
                locator_rva: 2 * PAGE,
                ..geometry()
            },
            elf: [0x55; 32],
            veneers: std::array::from_fn(|i| Extent {
                base: i as u64 * 16,
                bytes: 16,
            }),
            slot_cap: 6,
            stacks: vec![
                stack(top - PAGE, PAGE, top - 8),
                stack(base + PAGE, 512, base + PAGE + 512),
                stack(base + PAGE + 512, 512, base + PAGE + 1024),
            ],
        };
        let propose = |i: Inputs| i.propose(&im, &segments, base, [0x55; 32], 6);
        let pin = [
            0xa4, 0x3e, 0xa3, 0xb0, 0x01, 0x32, 0xaa, 0x98, 0x67, 0xd4, 0x28, 0x0e, 0xaf, 0xe2,
            0xfd, 0x46, 0x76, 0x17, 0x7d, 0xa6, 0xb2, 0x07, 0xc2, 0x90, 0x6a, 0x17, 0x23, 0x0d,
            0x23, 0xf3, 0xd7, 0x7d,
        ];
        let p = propose(inputs()).unwrap();
        assert_eq!(p.bytes.len(), 536);
        assert_eq!(&p.pin(&pin).unwrap().descriptor[112..144], &pin);
        let mut moved = inputs();
        moved.stacks[2].rsp -= 16;
        assert!(propose(moved).unwrap().pin(&pin).is_err());
        let mut wrong = inputs();
        wrong.veneers[3].base = PAGE;
        assert!(propose(wrong).is_err());
        let mut overlap = inputs();
        overlap.stacks[2] = overlap.stacks[1];
        assert!(propose(overlap).is_err());
    }
    #[test]
    fn profile_descriptor_and_bootstrap_agree() {
        let im = image(PAGE_SIZE);
        let l = geometry().admit(&im, PAGE, 1, 5).unwrap();
        assert_eq!(l.first_slot, 2);
        let page = l.descriptor(&[0xa5; 32], &[0x5a; 32]);
        assert_eq!(
            &page[..24],
            b"HLPTBOOT\x01\x00\xb0\x00\0\0\0\0\x02\x00\x0c\x04\0\0\0\0"
        );
        let read = |offset| u64::from_le_bytes(page[offset..offset + 8].try_into().unwrap());
        assert_eq!(
            (read(24), read(32), read(40)),
            (im.get_guest_code_gva() as u64 + PAGE, 8 << 20, 2 * PAGE)
        );
        assert_eq!(
            (read(48), read(56), read(64), read(72), read(80)),
            (
                16 << 20,
                32 * PAGE,
                (16 << 20) + 32 * PAGE,
                3 * PAGE,
                16 << 20
            )
        );
        assert_eq!(
            (read(88), read(96), read(104)),
            (
                scratch_base_gpa(4 << 20),
                4 << 20,
                scratch_base_gva(4 << 20)
            )
        );
        assert_eq!(page[112..144], [0xa5; 32]);
        assert_eq!(page[144..176], [0x5a; 32]);
        assert!(page[176..].iter().all(|&b| b == 0));
        let rx = BasicMapping {
            readable: true,
            writable: false,
            executable: true,
        };
        let bytes = l.build_tables(&[(0..PAGE_SIZE, rx)]).unwrap();
        let mut slot = bytes.to_vec();
        slot.resize((l.pool.end - l.bootstrap.start) as usize, 0);
        crate::mem::pt_graph::Policy {
            bootstrap: l.bootstrap.clone(),
            pool: l.pool.clone(),
            data: l.data.clone(),
            cpus: usize::from(l.cpus),
            template: &bytes,
            windows: &[],
        }
        .validate(
            &[l.bootstrap.start; 2],
            &slot,
            &[crate::mem::pt_graph::Role::Free; 3],
        )
        .unwrap();
        // Inspect only host-generated bytes. Every non-leaf must be in the used bootstrap.
        let leaf = |va: u64| {
            let mut offset = 0;
            for shift in [39, 30, 21, 12] {
                let i = offset + (((va >> shift) & 511) * 8) as usize;
                let pte = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                if pte & 1 == 0 {
                    return None;
                }
                assert_eq!(pte & ((1 << 2) | (1 << 9)), 0);
                let pa = pte & 0x000f_ffff_ffff_f000;
                if shift == 12 {
                    return Some((pa, pte & 2 != 0, pte >> 63 != 0));
                }
                assert_eq!((pte >> 63, pte & 2, pte & 128), (0, 2, 0));
                offset = (pa - l.bootstrap.start) as usize;
                assert!(offset + PAGE_SIZE <= bytes.len());
            }
            unreachable!()
        };
        assert_eq!(
            leaf(l.descriptor_gva),
            Some((l.descriptor_gpa, false, true))
        );
        assert_eq!(leaf(l.descriptor_gpa), None);
        assert_eq!(leaf(l.elf_gva), Some((l.elf_gpa, false, false)));
        for va in [l.data.start, l.bootstrap.start, l.pool.end - PAGE] {
            assert_eq!(leaf(va), Some((va, true, true)));
        }
        assert_eq!(leaf(scratch_transport_end_gva()), None);
        assert_eq!(
            leaf(scratch_reserved_top_gva()),
            Some((scratch_reserved_top_gpa(), true, true))
        );
    }
}
