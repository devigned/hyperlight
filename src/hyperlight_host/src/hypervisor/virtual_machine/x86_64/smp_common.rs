// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Shared x86-64 SMP ELF validation, 4-level Stage-1 page tables, scratch
//! metadata layout, AP start-block validation, port decoding, LAPIC page
//! initialization, and CPL0 syscall MSR constants used across KVM, MSHV, and WHP.

use std::ops::Range;

use hyperlight_common::layout::{XAPIC_BASE_GPA, scratch_base_gva};
use hyperlight_common::outb::{OutBAction, VmAction};
use hyperlight_common::transport::MailboxValue;
use hyperlight_common::vmem::{self, BasicMapping, Mapping, MappingKind, MmioMapping, PAGE_SIZE};

use crate::hypervisor::regs::{CommonRegisters, MSR_LSTAR, MSR_SFMASK, MSR_STAR};
use crate::mem::elf::ElfInfo;
use crate::mem::layout::{KVM_SMP_HIGH_INITRD_LIMIT, SandboxMemoryLayout};
use crate::mem::mgr::GuestPageTableBuffer;
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory, SharedMemory};
use crate::{Result, new_error};

/// QEMU debugcon port rejected on all x86-64 SMP partitions.
#[cfg(any(mshv3, target_os = "windows"))]
pub(crate) const FORBIDDEN_PIO_PORT: u16 = 0x7e;

/// Validated x86-64 SMP ELF image staged in host memory together with its
/// canonical 4-level Stage-1 page tables.
pub(crate) struct ParsedX86SmpElf {
    #[cfg_attr(not(any(kvm, mshv3)), allow(dead_code))]
    pub(crate) elf_sha256: [u8; 32],
    #[cfg_attr(not(any(kvm, mshv3)), allow(dead_code))]
    pub(crate) guest_features: u64,
    #[cfg_attr(not(any(kvm, mshv3)), allow(dead_code))]
    pub(crate) stopped_move_capable: bool,
    pub(crate) staged: ExclusiveSharedMemory,
    pub(crate) staged_len: usize,
    pub(crate) segments: Vec<(Range<usize>, BasicMapping)>,
    pub(crate) base: u64,
    pub(crate) entry: u64,
    pub(crate) cpl0_syscall_entry: Option<u64>,
    pub(crate) layout: SandboxMemoryLayout,
    pub(crate) tables: Box<[u8]>,
}

/// Validated AP startup and warm-resume parameters decoded from `VcpuStartBlock`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct X86ApStart {
    pub(crate) entry: u64,
    pub(crate) resume: u64,
    pub(crate) stack: u64,
    pub(crate) gs: u64,
    pub(crate) argument: u64,
}

impl X86ApStart {
    pub(crate) fn initial_common_regs(&self, id: u8) -> CommonRegisters {
        CommonRegisters {
            rip: self.entry,
            rsp: self.stack,
            rdi: u64::from(id),
            rsi: self.argument,
            rflags: 2,
            ..Default::default()
        }
    }
}

/// Validate `orig_len` for a reusable sealed x86-64 SMP initrd and return the
/// page-aligned slot size (`<= 256 MiB`).
pub(crate) fn check_sealed_initrd_lengths(orig_len: usize) -> Result<usize> {
    if orig_len == 0 {
        return Err(new_error!("SMP initrd must not be empty"));
    }
    orig_len
        .checked_next_multiple_of(PAGE_SIZE)
        .filter(|&padded| {
            padded.is_multiple_of(page_size::get()) && padded as u64 <= KVM_SMP_HIGH_INITRD_LIMIT
        })
        .ok_or_else(|| {
            new_error!("SMP initrd of {orig_len:#x} bytes exceeds {KVM_SMP_HIGH_INITRD_LIMIT:#x}")
        })
}

/// Parse, validate, and stage an x86-64 SMP ELF image (`2..=8` vCPUs) and build
/// its canonical 4-level Stage-1 page tables.
#[allow(deprecated)]
pub(crate) fn parse_and_stage_x86_smp_elf(
    bytes: Vec<u8>,
    config: crate::sandbox::SandboxConfiguration,
    cpl0_syscalls: bool,
) -> Result<ParsedX86SmpElf> {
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
    let staged_len = elf
        .get_va_size()
        .checked_next_multiple_of(PAGE_SIZE)
        .ok_or_else(|| new_error!("SMP image length overflows"))?;
    let mut layout = SandboxMemoryLayout::new(config, staged_len)?;
    let gpa = layout.get_guest_code_gpa() as u64;
    let base = if elf.is_pie() { gpa } else { elf.get_base_va() };
    if base == 0
        || base.checked_add(staged_len as u64).is_none_or(|end| {
            end > (1 << 47)
                || end > scratch_base_gva(layout.get_scratch_size())
                || (base < XAPIC_BASE_GPA + PAGE_SIZE as u64 && end > XAPIC_BASE_GPA)
        })
        || gpa
            .checked_add(staged_len as u64)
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

    let mut staged = ExclusiveSharedMemory::new(staged_len)?;
    elf.load_at(base, staged.as_mut_slice())?;
    let tables = build_x86_smp_tables(&layout, &segments, base)?;
    Ok(ParsedX86SmpElf {
        elf_sha256,
        guest_features,
        stopped_move_capable,
        staged,
        staged_len,
        segments,
        base,
        entry,
        cpl0_syscall_entry,
        layout,
        tables,
    })
}

/// Build the canonical 4-level x86-64 Stage-1 page tables mapping ELF segments,
/// scratch, I/O metadata, and the 4 KiB supervisor UC/NX xAPIC MMIO page at `0xFEE0_0000`.
pub(crate) fn build_x86_smp_tables(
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

/// Populate `SCRATCH_TOP_*` metadata words and install `tables` into a fresh `scratch` allocation.
pub(crate) fn initialize_x86_smp_scratch(
    layout: &SandboxMemoryLayout,
    tables: &[u8],
    scratch: &mut ExclusiveSharedMemory,
) -> Result<()> {
    if scratch.mem_size() != layout.get_scratch_size() {
        return Err(new_error!("SMP image scratch size mismatch"));
    }
    use hyperlight_common::layout::*;
    let size = scratch.mem_size();
    let arena = layout.get_transport_arena();
    for (offset, value) in [
        (SCRATCH_TOP_NUM_VCPUS_OFFSET, arena.num_vcpus() as u64),
        (SCRATCH_TOP_SIZE_OFFSET, size as u64),
        (SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET, arena.base_addr()),
        (
            SCRATCH_TOP_G2H_QUEUE_SIZE_OFFSET,
            layout.get_g2h_queue_size() as u64,
        ),
        (
            SCRATCH_TOP_H2G_QUEUE_SIZE_OFFSET,
            layout.get_h2g_queue_size() as u64,
        ),
        (
            SCRATCH_TOP_G2H_POOL_PAGES_OFFSET,
            layout.get_g2h_pool_pages() as u64,
        ),
        (
            SCRATCH_TOP_H2G_POOL_PAGES_OFFSET,
            layout.get_h2g_pool_pages() as u64,
        ),
        (
            SCRATCH_TOP_G2H_BUFFER_SIZE_OFFSET,
            layout.get_g2h_buffer_size() as u64,
        ),
        (
            SCRATCH_TOP_H2G_BUFFER_SIZE_OFFSET,
            layout.get_h2g_buffer_size() as u64,
        ),
        (
            SCRATCH_TOP_ALLOCATOR_OFFSET,
            layout.get_pt_base_gpa() + tables.len() as u64,
        ),
        (
            SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET,
            layout.get_pt_base_gpa(),
        ),
    ] {
        scratch.copy_from_slice(&value.to_le_bytes(), size - offset as usize)?;
    }
    Ok(scratch.copy_from_slice(tables, layout.get_pt_base_scratch_offset())?)
}

/// Check whether virtual address `va` lies inside an ELF segment matching `writable` / `executable`.
pub(crate) fn contains_x86_smp_va(
    base: u64,
    segments: &[(Range<usize>, BasicMapping)],
    va: u64,
    writable: bool,
    executable: bool,
) -> bool {
    let Some(offset) = va.checked_sub(base) else {
        return false;
    };
    let Ok(off) = usize::try_from(offset) else {
        return false;
    };
    segments.iter().any(|(r, p)| {
        r.contains(&off) && (!writable || p.writable) && (!executable || p.executable)
    })
}

/// Validate the BSP initialization `Halt(108)` dispatch `(rax, rsp)` and `InitComplete` mailbox word.
pub(crate) fn validate_x86_bsp_init_halt(
    base: u64,
    segments: &[(Range<usize>, BasicMapping)],
    layout: &SandboxMemoryLayout,
    mailbox: &HostSharedMemory,
    dispatch_rip: u64,
    dispatch_rsp: u64,
) -> Result<()> {
    if mailbox.read::<u64>(layout.mbx_scratch_offset())? != MailboxValue::InitComplete.raw()
        || !contains_x86_smp_va(base, segments, dispatch_rip, false, true)
        || !dispatch_rsp.is_multiple_of(16)
        || dispatch_rsp
            .checked_sub(1)
            .is_none_or(|sp| !contains_x86_smp_va(base, segments, sp, true, false))
    {
        return Err(new_error!(
            "SMP guest did not publish valid initialization state"
        ));
    }
    Ok(())
}

/// Validate an AP `VcpuStartBlock` (`entry`, `resume`, `stack`, `gs`, `arg`).
pub(crate) fn validate_x86_ap_start(
    base: u64,
    segments: &[(Range<usize>, BasicMapping)],
    num_vcpus: usize,
    id: u8,
    block: [u64; 8],
) -> Result<X86ApStart> {
    let [entry, resume, stack, gs, argument, ..] = block;
    if id == 0
        || usize::from(id) >= num_vcpus
        || entry == 0
        || resume == 0
        || stack == 0
        || stack >= (1 << 47)
        || !stack.is_multiple_of(16)
        || !contains_x86_smp_va(base, segments, entry, false, true)
        || !contains_x86_smp_va(base, segments, resume, false, true)
        || !contains_x86_smp_va(base, segments, stack - 1, true, false)
        || (gs != 0 && !contains_x86_smp_va(base, segments, gs, true, false))
        || (argument != 0 && !contains_x86_smp_va(base, segments, argument, false, false))
    {
        return Err(new_error!("invalid SMP ELF start block for vCPU {id}"));
    }
    Ok(X86ApStart {
        entry,
        resume,
        stack,
        gs,
        argument,
    })
}

/// Decode a scalar 32-bit x86-64 SMP I/O port write (`108..=112`).
pub(crate) fn decode_x86_smp_port_value(port: u16, bytes: &[u8]) -> Result<u32> {
    if ![
        OutBAction::VirtqNotify as u16,
        VmAction::Halt as u16,
        VmAction::StartVcpu as u16,
        VmAction::SendIpi as u16,
        VmAction::ParkVcpu as u16,
    ]
    .contains(&port)
    {
        return Err(new_error!("unknown SMP port {port}"));
    }
    Ok(u32::from_le_bytes(bytes.try_into().map_err(|_| {
        new_error!("SMP port {port} requires a 32-bit write")
    })?))
}

/// Initialize an x86-64 xAPIC register page (`state.len() >= 0x380`) for physical IPI
/// delivery on VP `apic_id`: sets `APIC_ID = apic_id << 24`, `TPR = 0`, `LDR = 0`,
/// `DFR = 0xFFFF_FFFF`, `SVR = 0x1FF`, and masks all LVTs (`0x320..=0x370`).
pub(crate) fn init_x86_smp_lapic_page(state: &mut [u8], apic_id: u8) {
    for (off, val) in [
        (0x20usize, u32::from(apic_id) << 24),
        (0x80, 0),
        (0xD0, 0),
        (0xE0, 0xFFFF_FFFF),
        (0xF0, 0x1FF),
        (0x320, 1 << 16),
        (0x330, 1 << 16),
        (0x340, 1 << 16),
        (0x350, 1 << 16),
        (0x360, 1 << 16),
        (0x370, 1 << 16),
    ] {
        state[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
}

/// Return the three architectural MSRs (`MSR_STAR`, `MSR_LSTAR`, `MSR_SFMASK`) for
/// same-privilege CPL0 `syscall` entry at `entry`.
pub(crate) const fn cpl0_syscall_msrs(entry: u64) -> [(u32, u64); 3] {
    let star = (8u64 << 48) | (8u64 << 32);
    let mask = (1u64 << 8) | (1 << 9) | (1 << 10) | (1 << 14) | (1 << 18);
    [(MSR_STAR, star), (MSR_LSTAR, entry), (MSR_SFMASK, mask)]
}

#[cfg(any(mshv3, target_os = "windows"))]
struct ArmedEpoch<K: crate::hypervisor::epoch::EpochKicker + 'static> {
    seq: u64,
    deadline: std::time::Instant,
    timed_out: bool,
    epoch: std::sync::Weak<crate::hypervisor::epoch::Epoch>,
    kicks: std::sync::Weak<K>,
}

#[cfg(any(mshv3, target_os = "windows"))]
struct WatchdogState<K: crate::hypervisor::epoch::EpochKicker + 'static> {
    next_seq: u64,
    armed: Option<ArmedEpoch<K>>,
    sleeping_until: Option<std::time::Instant>,
    shutdown: bool,
}

#[cfg(any(mshv3, target_os = "windows"))]
struct WatchdogShared<K: crate::hypervisor::epoch::EpochKicker + 'static> {
    state: parking_lot::Mutex<WatchdogState<K>>,
    cv: parking_lot::Condvar,
}

/// Persistent deadline watchdog thread shared across all epochs of an x86-64 SMP machine.
#[cfg(any(mshv3, target_os = "windows"))]
pub(crate) struct SmpDeadlineWatchdog<K: crate::hypervisor::epoch::EpochKicker + 'static> {
    shared: std::sync::Arc<WatchdogShared<K>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(any(mshv3, target_os = "windows"))]
pub(crate) struct SmpWatchdogArmGuard<K: crate::hypervisor::epoch::EpochKicker + 'static> {
    shared: std::sync::Arc<WatchdogShared<K>>,
    seq: u64,
    disarmed: bool,
}

#[cfg(any(mshv3, target_os = "windows"))]
impl<K: crate::hypervisor::epoch::EpochKicker + 'static> SmpWatchdogArmGuard<K> {
    pub(crate) fn disarm(&mut self) -> bool {
        if self.disarmed {
            return false;
        }
        self.disarmed = true;
        let mut state = self.shared.state.lock();
        if state.armed.as_ref().is_some_and(|a| a.seq == self.seq) {
            return state.armed.take().is_some_and(|a| a.timed_out);
        }
        false
    }
}

#[cfg(any(mshv3, target_os = "windows"))]
impl<K: crate::hypervisor::epoch::EpochKicker + 'static> Drop for SmpWatchdogArmGuard<K> {
    fn drop(&mut self) {
        let _ = self.disarm();
    }
}

#[cfg(any(mshv3, target_os = "windows"))]
impl<K: crate::hypervisor::epoch::EpochKicker + 'static> SmpDeadlineWatchdog<K> {
    pub(crate) fn new() -> Self {
        Self {
            shared: std::sync::Arc::new(WatchdogShared {
                state: parking_lot::Mutex::new(WatchdogState {
                    next_seq: 0,
                    armed: None,
                    sleeping_until: None,
                    shutdown: false,
                }),
                cv: parking_lot::Condvar::new(),
            }),
            thread: None,
        }
    }

    pub(crate) fn arm(
        &mut self,
        deadline: std::time::Instant,
        epoch: &std::sync::Arc<crate::hypervisor::epoch::Epoch>,
        kicks: &std::sync::Arc<K>,
    ) -> Result<SmpWatchdogArmGuard<K>> {
        if self.thread.is_none() {
            let shared = self.shared.clone();
            let handle = std::thread::Builder::new()
                .name("hl-smp-wd".into())
                .spawn(move || smp_watchdog_loop(shared))
                .map_err(|e| new_error!("spawn SMP deadline watchdog: {e}"))?;
            self.thread = Some(handle);
        }
        let seq = {
            let mut state = self.shared.state.lock();
            state.next_seq = state.next_seq.wrapping_add(1);
            let seq = state.next_seq;
            state.armed = Some(ArmedEpoch {
                seq,
                deadline,
                timed_out: false,
                epoch: std::sync::Arc::downgrade(epoch),
                kicks: std::sync::Arc::downgrade(kicks),
            });
            if state
                .sleeping_until
                .is_none_or(|wake_at| deadline < wake_at)
            {
                self.shared.cv.notify_one();
            }
            seq
        };
        Ok(SmpWatchdogArmGuard {
            shared: self.shared.clone(),
            seq,
            disarmed: false,
        })
    }
}

#[cfg(any(mshv3, target_os = "windows"))]
impl<K: crate::hypervisor::epoch::EpochKicker + 'static> Drop for SmpDeadlineWatchdog<K> {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.armed = None;
            state.shutdown = true;
            self.shared.cv.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(any(mshv3, target_os = "windows"))]
fn smp_watchdog_loop<K: crate::hypervisor::epoch::EpochKicker + 'static>(
    shared: std::sync::Arc<WatchdogShared<K>>,
) {
    let mut state = shared.state.lock();
    loop {
        if state.shutdown {
            return;
        }
        match &mut state.armed {
            None => {
                state.sleeping_until = None;
                shared.cv.wait(&mut state);
            }
            Some(armed) if armed.timed_out => {
                state.sleeping_until = None;
                shared.cv.wait(&mut state);
            }
            Some(armed) => {
                let deadline = armed.deadline;
                if std::time::Instant::now() < deadline {
                    state.sleeping_until = Some(deadline);
                    let _ = shared.cv.wait_until(&mut state, deadline);
                    state.sleeping_until = None;
                    continue;
                }
                let epoch = armed.epoch.clone();
                let kicks = armed.kicks.clone();
                armed.timed_out = true;
                state.sleeping_until = None;
                drop(state);
                if let (Some(epoch), Some(kicks)) = (epoch.upgrade(), kicks.upgrade()) {
                    let _ = epoch.cancel_runs(
                        std::time::Instant::now() + std::time::Duration::from_secs(2),
                        |mask| kicks.send_kick(mask),
                    );
                }
                state = shared.state.lock();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smp_lapic_page_preserves_physical_apic_id_and_masks_lvts() {
        for apic_id in [0u8, 1, 7] {
            let mut page = [0u8; 1024];
            init_x86_smp_lapic_page(&mut page, apic_id);
            let read_u32 = |off: usize| u32::from_le_bytes(page[off..off + 4].try_into().unwrap());
            assert_eq!(read_u32(0x20), u32::from(apic_id) << 24);
            assert_eq!(read_u32(0x80), 0);
            assert_eq!(read_u32(0xD0), 0);
            assert_eq!(read_u32(0xE0), 0xFFFF_FFFF);
            assert_eq!(read_u32(0xF0), 0x1FF);
            for lvt in [0x320, 0x330, 0x340, 0x350, 0x360, 0x370] {
                assert_eq!(read_u32(lvt), 1 << 16);
            }
        }
    }

    #[test]
    fn smp_ports_require_known_action_and_dword() {
        assert!(decode_x86_smp_port_value(0x80, &[0; 4]).is_err());
        assert!(decode_x86_smp_port_value(VmAction::ParkVcpu as u16, &[0]).is_err());
        assert_eq!(
            decode_x86_smp_port_value(VmAction::SendIpi as u16, &[1, 0, 32, 0]).unwrap(),
            (32 << 16) | 1
        );
    }
}
