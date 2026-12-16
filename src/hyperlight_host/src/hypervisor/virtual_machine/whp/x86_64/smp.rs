// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-VP Windows Hypervisor Platform (`WHP`) partition, shared surrogate
//! mapping, `RwLock`-guarded `WHvCancelRunVirtualProcessor` kicks, LAPIC / IPI
//! delivery, and long-mode VP initialization.

mod boot;
mod image;

use std::os::raw::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub(crate) use boot::SmpSandbox;
pub use image::SealedWhpSmpInitrd;
use parking_lot::{Mutex, RwLock};
use windows_result::WIN32_ERROR;

use super::{
    NoSurrogateGuard, WHvMapGpaRange2Func, WhpVm, msr_to_whv_register_name,
    try_load_whv_map_gpa_range2, whp_advise_gpa_populate,
};
use crate::bindings::*;
use crate::hypervisor::epoch::{Epoch, EpochKicker, IpiPacer, IpiPrep};
#[cfg(any(crashdump, gdb))]
use crate::hypervisor::regs::WHP_SREGS_NAMES;
use crate::hypervisor::regs::{
    Align16, CommonDebugRegs, CommonRegisters, CommonSpecialRegisters, FP_CONTROL_WORD_DEFAULT,
    MSR_TSC_AUX, MXCSR_DEFAULT, WHP_DEBUG_REGS_NAMES_LEN, WHP_REGS_NAMES, WHP_REGS_NAMES_LEN,
    WHP_SREGS_NAMES_LEN,
};
#[cfg(gdb)]
use crate::hypervisor::regs::{CommonFpu, WHP_FPU_NAMES, WHP_FPU_NAMES_LEN};
use crate::hypervisor::surrogate_process::SurrogateProcess;
use crate::hypervisor::surrogate_process_manager::{
    get_surrogate_process_manager, surrogates_disabled,
};
use crate::hypervisor::virtual_machine::XSAVE_MIN_SIZE;
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    cpl0_syscall_msrs, init_x86_smp_lapic_page,
};
use crate::mem::memory_region::{HostRegionBase, SurrogateMapping};
use crate::mem::shared_mem::{HostSharedMemory, ReadonlySharedMemory, SharedMemory};
use crate::{Result, new_error};

const LAPIC_STATE_MAX_SIZE: u32 = 4096;
const MIN_LAPIC_STATE_SIZE: usize = 0x374;

#[derive(Clone, Copy, Debug)]
struct WhpHandle(WHV_PARTITION_HANDLE);

// SAFETY: `WHV_PARTITION_HANDLE` is a kernel object handle valid across threads
// within the process; teardown is serialized through `WhpKicks::partition_lock`.
unsafe impl Send for WhpHandle {}
// SAFETY: Concurrent VP operations target disjoint `vp_index` values or
// thread-safe partition APIs (`WHvRequestInterrupt`, `WHvCancelRunVirtualProcessor`).
unsafe impl Sync for WhpHandle {}

#[derive(Clone, Copy, Debug, Default)]
struct VcpuExitStats {
    vm_exits: u64,
    virtq_notify_exits: u64,
    halt_exits: u64,
    start_vcpu_exits: u64,
    send_ipi_exits: u64,
    park_vcpu_exits: u64,
    kick_eintr_exits: u64,
    signal_msis: u64,
    coalesced_ipis: u64,
}

impl VcpuExitStats {
    fn fold_into(&self, dst: &mut crate::sandbox::snapshot::KvmSmpExitStats) {
        dst.vm_exits += self.vm_exits;
        dst.virtq_notify_exits += self.virtq_notify_exits;
        dst.halt_exits += self.halt_exits;
        dst.start_vcpu_exits += self.start_vcpu_exits;
        dst.send_ipi_exits += self.send_ipi_exits;
        dst.park_vcpu_exits += self.park_vcpu_exits;
        dst.kick_eintr_exits += self.kick_eintr_exits;
        dst.signal_msis += self.signal_msis;
        dst.coalesced_ipis += self.coalesced_ipis;
    }
}

struct WhpKicks {
    count: usize,
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
    active_mask: AtomicU8,
    /// Synchronizes `WHvCancelRunVirtualProcessor` readers against
    /// `WHvDeletePartition` in `Partition::delete_partition_handle`.
    partition_lock: RwLock<Option<WhpHandle>>,
}

impl WhpKicks {
    fn arm_active(&self, id: usize) -> ActiveGuard<'_> {
        self.active_mask.fetch_or(1 << id, Ordering::SeqCst);
        ActiveGuard {
            kicks: self,
            bit: 1 << id,
        }
    }

    fn fence_non_kill(&self) {
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    fn reset_for_epoch(&self) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Err(new_error!(
                "retired WHP SMP partition cannot start a new epoch"
            ));
        }
        self.non_kill_fenced.store(false, Ordering::Release);
        Ok(())
    }

    fn send(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) || self.non_kill_fenced.load(Ordering::Acquire) {
            return Err(new_error!(
                "non-kill WHP SMP kicks are fenced after AllEffectsSettled"
            ));
        }
        self.send_raw(mask)
    }

    fn send_raw(&self, mask: u8) -> Result<()> {
        let target = mask & self.active_mask.load(Ordering::Acquire);
        if target == 0 {
            return Ok(());
        }
        let guard = self.partition_lock.read();
        let Some(WhpHandle(partition)) = *guard else {
            return Ok(());
        };
        for id in 0..self.count {
            if target & (1 << id) == 0 {
                continue;
            }
            // SAFETY: `guard` holds a read lock on `partition_lock`, preventing
            // `WHvDeletePartition` until all in-flight cancel calls complete.
            unsafe {
                let _ = WHvCancelRunVirtualProcessor(partition, id as u32, 0);
            }
        }
        Ok(())
    }
}

impl EpochKicker for WhpKicks {
    fn send_kick(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Ok(());
        }
        self.send_raw(mask)
    }

    fn tombstone_kicks(&self) {
        self.tombstoned.store(true, Ordering::Release);
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    #[cfg(all(test, not(loom)))]
    fn has_target(&self, id: usize) -> bool {
        (self.active_mask.load(Ordering::Acquire) & (1 << id)) != 0
    }
}

struct ActiveGuard<'a> {
    kicks: &'a WhpKicks,
    bit: u8,
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.kicks
            .active_mask
            .fetch_and(!self.bit, Ordering::SeqCst);
    }
}

struct Partition {
    handle: Option<WhpHandle>,
    surrogate_process: Option<SurrogateProcess>,
    map_gpa2: Option<WHvMapGpaRange2Func>,
    _no_surrogate_guard: Option<NoSurrogateGuard>,
    image: Option<image::Backing>,
    initrd: Option<ReadonlySharedMemory>,
    scratch_gpa: u64,
    scratch: HostSharedMemory,
    count: usize,
    ipi_pacers: Arc<[Mutex<IpiPacer>]>,
    kicks: Arc<WhpKicks>,
    epoch: Arc<Epoch>,
}

// SAFETY: `SurrogateProcess` holds remote process section addresses used only
// for address arithmetic and `UnmapViewOfFile2` on teardown; all mutations of
// `Partition` require `&mut Partition` and `Drop` deletes the WHP partition
// before unmapping surrogate views.
unsafe impl Send for Partition {}
// SAFETY: Shared `&Partition` accesses only `Send + Sync` fields (`handle`,
// `scratch`, `kicks`, `epoch`, `ipi_pacers`).
unsafe impl Sync for Partition {}

impl Drop for Partition {
    fn drop(&mut self) {
        self.delete_partition_handle();
    }
}

impl Partition {
    fn delete_partition_handle(&mut self) {
        let taken = {
            let mut lock = self.kicks.partition_lock.write();
            let _ = lock.take();
            self.handle.take()
        };
        if let Some(WhpHandle(p)) = taken {
            // Delete the WHP partition BEFORE `surrogate_process`, `image`,
            // `initrd`, and `scratch` drop so GPA mappings are torn down before
            // surrogate views are unmapped and returned to the pool.
            // SAFETY: `partition_lock` write-lock drained all concurrent cancel
            // readers and cleared the handle, and all VPs have exited.
            if let Err(e) = unsafe { WHvDeletePartition(p).ok() } {
                tracing::error!("Failed to delete WHP SMP partition: {e}");
            }
        }
    }

    fn raw_handle(&self) -> Result<WhpHandle> {
        self.handle
            .ok_or_else(|| new_error!("WHP SMP partition handle already torn down"))
    }

    fn reset_ipi_pacers(&self) {
        for pacer in &*self.ipi_pacers {
            pacer.lock().reset();
        }
    }

    #[cfg(crashdump)]
    fn into_crash_backings(mut self) -> Option<(image::Backing, HostSharedMemory)> {
        self.delete_partition_handle();
        let backing = self.image.take()?;
        let _ = self.surrogate_process.take();
        let _ = self.initrd.take();
        let _ = self._no_surrogate_guard.take();
        // Move `scratch` out without running `Drop` a second time on moved fields;
        // `delete_partition_handle` already cleared `self.handle = None`.
        Some((backing, self.scratch.clone()))
    }

    fn map_gpa_span(
        &mut self,
        host_base: HostRegionBase,
        sub_offset: usize,
        gpa: u64,
        len: usize,
        flags: WHV_MAP_GPA_RANGE_FLAGS,
        mapping_kind: SurrogateMapping,
    ) -> Result<()> {
        let WhpHandle(partition) = self.raw_handle()?;
        match &mut self.surrogate_process {
            None => {
                let host_addr =
                    (host_base.handle_base + host_base.offset + sub_offset) as *const c_void;
                // SAFETY: `host_addr..host_addr + len` is backed by a live host
                // file-mapping view that outlives the partition.
                unsafe {
                    WHvMapGpaRange(partition, host_addr, gpa, len as u64, flags)
                        .ok()
                        .map_err(|e| new_error!("WHvMapGpaRange({gpa:#x}, {len:#x}): {e}"))?;
                }
            }
            Some(surrogate) => {
                let map_gpa2 = self
                    .map_gpa2
                    .ok_or_else(|| new_error!("missing WHvMapGpaRange2 entry point"))?;
                let surrogate_base = surrogate
                    .map(
                        host_base.from_handle,
                        host_base.handle_base,
                        host_base.handle_size,
                        &mapping_kind,
                    )
                    .map_err(|e| new_error!("map WHP SMP region into surrogate: {e}"))?;
                let surrogate_addr = surrogate_base.wrapping_add(host_base.offset + sub_offset);
                // SAFETY: `surrogate_addr..surrogate_addr + len` is mapped inside
                // `surrogate.process_handle` until `Partition::delete_partition_handle`
                // deletes `partition`.
                let hr = unsafe {
                    map_gpa2(
                        partition,
                        surrogate.process_handle.into(),
                        surrogate_addr,
                        gpa,
                        len as u64,
                        flags,
                    )
                };
                if hr.is_err() {
                    return Err(new_error!(
                        "WHvMapGpaRange2({gpa:#x}, {len:#x}): {}",
                        windows_result::Error::from_hresult(hr)
                    ));
                }
            }
        }
        whp_advise_gpa_populate(partition, gpa, len, flags);
        Ok(())
    }

    fn send_ipi(
        WhpHandle(partition): WhpHandle,
        epoch: &Arc<Epoch>,
        count: usize,
        payload: u32,
        stats: &mut VcpuExitStats,
    ) -> Result<Option<(usize, crate::hypervisor::epoch::Worker<'static, ()>)>> {
        let target = payload & 0xffff;
        let vector = payload >> 16;
        if target >= count as u32 || !(32..=255).contains(&vector) {
            return Err(new_error!(
                "invalid WHP physical IPI target {target} or vector {vector}"
            ));
        }
        let pre_gen = if target != 0 {
            match epoch.prepare_ipi(target as usize, vector as u8)? {
                IpiPrep::Coalesced(activated) => {
                    stats.coalesced_ipis += 1;
                    return Ok(activated.map(|w| (target as usize, w)));
                }
                IpiPrep::Send { pre_gen } => pre_gen,
            }
        } else {
            None
        };
        let interrupt = WHV_INTERRUPT_CONTROL {
            _bitfield: 0, // Fixed, Physical, Edge-triggered
            Destination: target,
            Vector: vector,
        };
        // SAFETY: `partition` is live throughout the active epoch and `interrupt`
        // points to an initialized `WHV_INTERRUPT_CONTROL`.
        unsafe {
            WHvRequestInterrupt(
                partition,
                &interrupt,
                std::mem::size_of::<WHV_INTERRUPT_CONTROL>() as u32,
            )
            .ok()
            .map_err(|e| new_error!("WHvRequestInterrupt({target}, {vector}): {e}"))?;
        }
        stats.signal_msis += 1;
        if target != 0 {
            let activated =
                epoch.wake_or_activate(target as usize, Some((vector as u8, pre_gen)))?;
            return Ok(activated.map(|w| (target as usize, w)));
        }
        Ok(None)
    }

    fn new(
        count: usize,
        scratch: HostSharedMemory,
        scratch_gpa: u64,
        #[cfg(gdb)] enable_debug_intercepts: bool,
    ) -> Result<Self> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("unsupported WHP SMP vCPU count {count}"));
        }

        const LAPIC_EMULATION_BIT: u64 = 1 << 1;
        let mut cap: WHV_CAPABILITY = Default::default();
        // SAFETY: `cap` has `size_of::<WHV_CAPABILITY>()` writable bytes.
        let has_lapic = unsafe {
            WHvGetCapability(
                WHvCapabilityCodeFeatures,
                &mut cap as *mut _ as *mut c_void,
                std::mem::size_of::<WHV_CAPABILITY>() as u32,
                std::ptr::null_mut(),
            )
            .is_ok()
                && (cap.Features.AsUINT64 & LAPIC_EMULATION_BIT != 0)
        };
        if !has_lapic {
            return Err(crate::HyperlightError::NotSupported {
                reason: "WHP LocalApicEmulation capability is required for x86-64 SMP",
            });
        }

        let no_surrogate = surrogates_disabled();
        let no_surrogate_guard = if no_surrogate {
            Some(
                NoSurrogateGuard::acquire()
                    .map_err(|e| new_error!("acquire WHP no-surrogate guard: {e}"))?,
            )
        } else {
            None
        };
        let (surrogate_process, map_gpa2) = if no_surrogate {
            (None, None)
        } else {
            // SAFETY: Loads `winhvplatform.dll!WHvMapGpaRange2` dynamically.
            let func = unsafe { try_load_whv_map_gpa_range2() }
                .map_err(|e| new_error!("load WHvMapGpaRange2: {e}"))?;
            let mgr = get_surrogate_process_manager()
                .map_err(|e| new_error!("get WHP surrogate manager: {e}"))?;
            let proc = mgr
                .get_surrogate_process()
                .map_err(|e| new_error!("acquire WHP surrogate process: {e}"))?;
            (Some(proc), Some(func))
        };

        let mut raw_p: WHV_PARTITION_HANDLE = std::ptr::null_mut();
        // SAFETY: `raw_p` is valid output storage for `WHvCreatePartition`.
        unsafe {
            WHvCreatePartition(&mut raw_p)
                .ok()
                .map_err(|e| new_error!("WHvCreatePartition: {e}"))?;
        }

        let whp_handle = WhpHandle(raw_p);
        let epoch = Arc::new(Epoch::new(count, &scratch)?);
        let ipi_pacers: Vec<Mutex<IpiPacer>> = (0..count)
            .map(|_| Mutex::new(IpiPacer::default()))
            .collect();
        let kicks = Arc::new(WhpKicks {
            count,
            non_kill_fenced: AtomicBool::new(false),
            tombstoned: AtomicBool::new(false),
            active_mask: AtomicU8::new(0),
            partition_lock: RwLock::new(Some(whp_handle)),
        });

        let mut partition = Self {
            handle: Some(whp_handle),
            surrogate_process,
            map_gpa2,
            _no_surrogate_guard: no_surrogate_guard,
            image: None,
            initrd: None,
            scratch_gpa,
            scratch: scratch.clone(),
            count,
            ipi_pacers: ipi_pacers.into(),
            kicks,
            epoch,
        };

        let proc_count = count as u32;
        let apic_mode = WHvX64LocalApicEmulationModeXApic;
        // SAFETY: `raw_p` is an uninitialized partition owned by `partition` (which
        // deletes it on error drop). All property buffers match their declared sizes.
        unsafe {
            WHvSetPartitionProperty(
                raw_p,
                WHvPartitionPropertyCodeProcessorCount,
                &proc_count as *const _ as *const c_void,
                std::mem::size_of_val(&proc_count) as u32,
            )
            .ok()
            .map_err(|e| new_error!("set WHP ProcessorCount={proc_count}: {e}"))?;

            WhpVm::disable_tsc_adjust(raw_p)
                .map_err(|e| new_error!("disable WHP TSC_ADJUST: {e}"))?;

            WHvSetPartitionProperty(
                raw_p,
                WHvPartitionPropertyCodeLocalApicEmulationMode,
                &apic_mode as *const _ as *const c_void,
                std::mem::size_of_val(&apic_mode) as u32,
            )
            .ok()
            .map_err(|e| new_error!("enable WHP xAPIC emulation: {e}"))?;

            #[cfg(gdb)]
            if enable_debug_intercepts {
                let props = [
                    (
                        WHvPartitionPropertyCodeExtendedVmExits,
                        WHV_PARTITION_PROPERTY {
                            ExtendedVmExits: WHV_EXTENDED_VM_EXITS {
                                AsUINT64: 1u64 << 2,
                            },
                        },
                    ),
                    (
                        WHvPartitionPropertyCodeExceptionExitBitmap,
                        WHV_PARTITION_PROPERTY {
                            ExceptionExitBitmap: (1u64 << WHvX64ExceptionTypeDebugTrapOrFault)
                                | (1u64 << WHvX64ExceptionTypeBreakpointTrap),
                        },
                    ),
                ];
                for (code, prop) in props {
                    WHvSetPartitionProperty(
                        raw_p,
                        code,
                        &prop as *const _ as *const c_void,
                        std::mem::size_of::<WHV_PARTITION_PROPERTY>() as u32,
                    )
                    .ok()
                    .map_err(|e| new_error!("set WHP SMP debug partition property: {e}"))?;
                }
            }

            WHvSetupPartition(raw_p)
                .ok()
                .map_err(|e| new_error!("WHvSetupPartition: {e}"))?;

            for vp in 0..proc_count {
                WHvCreateVirtualProcessor(raw_p, vp, 0)
                    .ok()
                    .map_err(|e| new_error!("WHvCreateVirtualProcessor({vp}): {e}"))?;
                init_whp_vp_lapic(raw_p, vp)?;
            }
        }

        let scratch_hb = scratch.host_region_base();
        let scratch_len = scratch.mem_size();
        partition.map_gpa_span(
            scratch_hb,
            0,
            scratch_gpa,
            scratch_len,
            WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute,
            SurrogateMapping::SandboxMemory,
        )?;

        Ok(partition)
    }
}

unsafe fn init_whp_vp_lapic(partition: WHV_PARTITION_HANDLE, vp_index: u32) -> Result<()> {
    let mut state = vec![0u8; LAPIC_STATE_MAX_SIZE as usize];
    let mut written: u32 = 0;
    // SAFETY: `state` has `LAPIC_STATE_MAX_SIZE` writable bytes and `vp_index` was created.
    unsafe {
        WHvGetVirtualProcessorInterruptControllerState2(
            partition,
            vp_index,
            state.as_mut_ptr() as *mut c_void,
            LAPIC_STATE_MAX_SIZE,
            &mut written,
        )
        .ok()
        .map_err(|e| new_error!("get WHP VP {vp_index} LAPIC state: {e}"))?;
    }
    state.truncate(written as usize);
    if state.len() < MIN_LAPIC_STATE_SIZE {
        return Err(new_error!(
            "WHP VP {vp_index} LAPIC buffer too small: {} < {MIN_LAPIC_STATE_SIZE}",
            state.len()
        ));
    }
    init_x86_smp_lapic_page(&mut state, vp_index as u8);
    // SAFETY: `state` contains the read-modified LAPIC page of length `state.len()`.
    unsafe {
        WHvSetVirtualProcessorInterruptControllerState2(
            partition,
            vp_index,
            state.as_ptr() as *const c_void,
            state.len() as u32,
        )
        .ok()
        .map_err(|e| new_error!("set WHP VP {vp_index} LAPIC state: {e}"))
    }
}

fn whp_get_vp_registers(
    WhpHandle(partition): WhpHandle,
    vp: u32,
    names: &[WHV_REGISTER_NAME],
    values: &mut [Align16<WHV_REGISTER_VALUE>],
) -> Result<()> {
    assert_eq!(names.len(), values.len());
    // SAFETY: `names` and `values` have equal length and 16-byte aligned output storage.
    unsafe {
        WHvGetVirtualProcessorRegisters(
            partition,
            vp,
            names.as_ptr(),
            names.len() as u32,
            values.as_mut_ptr() as *mut WHV_REGISTER_VALUE,
        )
        .ok()
        .map_err(|e| new_error!("WHvGetVirtualProcessorRegisters(vp={vp}): {e}"))
    }
}

fn whp_set_vp_registers(
    WhpHandle(partition): WhpHandle,
    vp: u32,
    registers: &[(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>)],
) -> Result<()> {
    let (names, values): (Vec<_>, Vec<_>) = registers.iter().copied().unzip();
    // SAFETY: `names` and `values` have equal length and 16-byte aligned input storage.
    unsafe {
        WHvSetVirtualProcessorRegisters(
            partition,
            vp,
            names.as_ptr(),
            names.len() as u32,
            values.as_ptr() as *const WHV_REGISTER_VALUE,
        )
        .ok()
        .map_err(|e| new_error!("WHvSetVirtualProcessorRegisters(vp={vp}): {e}"))
    }
}

fn whp_read_common_regs(handle: WhpHandle, vp: u32) -> Result<CommonRegisters> {
    // SAFETY: `WHV_REGISTER_VALUE` is plain integer/vector union data.
    let mut vals: [Align16<WHV_REGISTER_VALUE>; WHP_REGS_NAMES_LEN] = unsafe { std::mem::zeroed() };
    whp_get_vp_registers(handle, vp, &WHP_REGS_NAMES, &mut vals)?;
    let pairs: Vec<_> = WHP_REGS_NAMES.into_iter().zip(vals).collect();
    pairs
        .as_slice()
        .try_into()
        .map_err(|e| new_error!("convert WHP VP {vp} GPRs: {e:?}"))
}

fn whp_write_common_regs(handle: WhpHandle, vp: u32, regs: &CommonRegisters) -> Result<()> {
    let pairs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>); WHP_REGS_NAMES_LEN] = regs.into();
    whp_set_vp_registers(handle, vp, &pairs)
}

#[cfg(any(crashdump, gdb))]
fn whp_read_common_sregs(handle: WhpHandle, vp: u32) -> Result<CommonSpecialRegisters> {
    // SAFETY: `WHV_REGISTER_VALUE` is plain integer/vector union data.
    let mut vals: [Align16<WHV_REGISTER_VALUE>; WHP_SREGS_NAMES_LEN] =
        unsafe { std::mem::zeroed() };
    whp_get_vp_registers(handle, vp, &WHP_SREGS_NAMES, &mut vals)?;
    let pairs: Vec<_> = WHP_SREGS_NAMES.into_iter().zip(vals).collect();
    pairs
        .as_slice()
        .try_into()
        .map_err(|e| new_error!("convert WHP VP {vp} sregs: {e:?}"))
}

#[cfg(gdb)]
fn whp_read_common_fpu(handle: WhpHandle, vp: u32) -> Result<CommonFpu> {
    // SAFETY: `WHV_REGISTER_VALUE` is plain integer/vector union data.
    let mut vals: [Align16<WHV_REGISTER_VALUE>; WHP_FPU_NAMES_LEN] = unsafe { std::mem::zeroed() };
    whp_get_vp_registers(handle, vp, &WHP_FPU_NAMES, &mut vals)?;
    let pairs: Vec<_> = WHP_FPU_NAMES.into_iter().zip(vals).collect();
    pairs
        .as_slice()
        .try_into()
        .map_err(|e| new_error!("convert WHP VP {vp} FPU: {e:?}"))
}

#[cfg(gdb)]
fn whp_write_common_fpu(handle: WhpHandle, vp: u32, fpu: &CommonFpu) -> Result<()> {
    let pairs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>); WHP_FPU_NAMES_LEN] = fpu.into();
    whp_set_vp_registers(handle, vp, &pairs)
}

fn whp_reset_xsave(WhpHandle(partition): WhpHandle, vp: u32) -> Result<()> {
    let mut needed: u32 = 0;
    // SAFETY: Null buffer queries the required XSAVE buffer size for `vp`.
    let query = unsafe {
        WHvGetVirtualProcessorXsaveState(partition, vp, std::ptr::null_mut(), 0, &mut needed).ok()
    };
    if let Err(e) = query
        && e.code() != WHV_E_INSUFFICIENT_BUFFER
    {
        return Err(new_error!("query WHP VP {vp} XSAVE size: {e}"));
    }
    if needed < XSAVE_MIN_SIZE as u32 {
        return Err(new_error!(
            "WHP VP {vp} XSAVE size {needed} < {XSAVE_MIN_SIZE}"
        ));
    }
    let mut buf = vec![0u8; needed as usize];
    let mut written: u32 = 0;
    // SAFETY: `buf` has `needed` writable bytes.
    unsafe {
        WHvGetVirtualProcessorXsaveState(
            partition,
            vp,
            buf.as_mut_ptr() as *mut c_void,
            needed,
            &mut written,
        )
        .ok()
        .map_err(|e| new_error!("read WHP VP {vp} XSAVE: {e}"))?;
    }
    buf[0..520].fill(0);
    buf[528..].fill(0);
    buf[0..2].copy_from_slice(&FP_CONTROL_WORD_DEFAULT.to_le_bytes());
    buf[24..28].copy_from_slice(&MXCSR_DEFAULT.to_le_bytes());
    buf[512..520].copy_from_slice(&0x3u64.to_le_bytes());
    // SAFETY: `buf` holds a valid `needed`-byte XSAVE image preserving `XCOMP_BV`.
    unsafe {
        WHvSetVirtualProcessorXsaveState(partition, vp, buf.as_ptr() as *const c_void, needed)
            .ok()
            .map_err(|e| new_error!("write WHP VP {vp} XSAVE: {e}"))
    }
}

#[cfg(crashdump)]
fn whp_read_xsave_for_crashdump(WhpHandle(partition): WhpHandle, vp: u32) -> Result<Vec<u8>> {
    let mut needed: u32 = 0;
    // SAFETY: Null buffer queries the required XSAVE buffer size for `vp`.
    let query = unsafe {
        WHvGetVirtualProcessorXsaveState(partition, vp, std::ptr::null_mut(), 0, &mut needed).ok()
    };
    if let Err(e) = query
        && e.code() != WHV_E_INSUFFICIENT_BUFFER
    {
        return Err(new_error!(
            "query WHP VP {vp} XSAVE size for crashdump: {e}"
        ));
    }
    if needed < XSAVE_MIN_SIZE as u32 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; needed as usize];
    let mut written: u32 = 0;
    // SAFETY: `buf` has `needed` writable bytes.
    unsafe {
        WHvGetVirtualProcessorXsaveState(
            partition,
            vp,
            buf.as_mut_ptr() as *mut c_void,
            needed,
            &mut written,
        )
        .ok()
        .map_err(|e| new_error!("read WHP VP {vp} XSAVE for crashdump: {e}"))?;
    }
    buf.truncate(written as usize);
    if let Some(hdr) = buf.get(512..520) {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(hdr);
        if u64::from_le_bytes(raw) & !0x3 == 0 {
            buf[520..528].fill(0);
        }
    }
    Ok(buf)
}

fn boot_long_mode(
    handle: WhpHandle,
    id: u8,
    root: u64,
    regs: &CommonRegisters,
    gs_base: u64,
    cpl0_syscall_entry: Option<u64>,
) -> Result<()> {
    let vp = u32::from(id);
    // SAFETY: `handle.0` is an initialized WHP partition with `vp` created.
    unsafe {
        init_whp_vp_lapic(handle.0, vp)?;
    }
    whp_reset_xsave(handle, vp)?;

    let mut sregs = CommonSpecialRegisters::standard_64bit_defaults(root);
    sregs.gs.base = gs_base;
    let whp_regs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>); WHP_REGS_NAMES_LEN] =
        regs.into();
    let whp_dregs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>); WHP_DEBUG_REGS_NAMES_LEN] =
        (&CommonDebugRegs::default()).into();
    let whp_sregs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>); WHP_SREGS_NAMES_LEN] =
        (&sregs).into();

    let mut batch =
        Vec::with_capacity(WHP_REGS_NAMES_LEN + WHP_DEBUG_REGS_NAMES_LEN + WHP_SREGS_NAMES_LEN + 6);
    // Skip `WHvX64RegisterApicBase`: WHP rejects host APIC_BASE writes with
    // `ACCESS_DENIED` when `LocalApicEmulationModeXApic` is active and already
    // configures `0xFEE0_0900` on VP 0 and `0xFEE0_0800` on APs.
    batch.extend(
        whp_sregs
            .into_iter()
            .filter(|(name, _)| *name != WHvX64RegisterApicBase),
    );
    batch.extend(whp_dregs);
    batch.push((WHvX64RegisterXCr0, Align16(WHV_REGISTER_VALUE { Reg64: 1 })));
    let tsc_aux_name = msr_to_whv_register_name(MSR_TSC_AUX)
        .ok_or_else(|| new_error!("missing WHP MSR_TSC_AUX mapping"))?;
    batch.push((
        tsc_aux_name,
        Align16(WHV_REGISTER_VALUE {
            Reg64: u64::from(id),
        }),
    ));
    if let Some(entry) = cpl0_syscall_entry {
        for (msr_idx, val) in cpl0_syscall_msrs(entry) {
            let name = msr_to_whv_register_name(msr_idx)
                .ok_or_else(|| new_error!("missing WHP CPL0 MSR {msr_idx:#x} mapping"))?;
            batch.push((name, Align16(WHV_REGISTER_VALUE { Reg64: val })));
        }
    }
    // Hyper-V initializes non-BSP VPs in `WaitForSipi` when xAPIC emulation is
    // enabled; clear `InternalActivityState` and pending interrupt state so direct
    // 64-bit AP entry runs immediately.
    batch.push((
        WHvRegisterInternalActivityState,
        Align16(WHV_REGISTER_VALUE { Reg64: 0 }),
    ));
    batch.push((
        WHvRegisterInterruptState,
        Align16(WHV_REGISTER_VALUE { Reg64: 0 }),
    ));
    batch.push((
        WHvRegisterPendingInterruption,
        Align16(WHV_REGISTER_VALUE { Reg64: 0 }),
    ));
    batch.extend(whp_regs);

    let _ = WIN32_ERROR(0);
    whp_set_vp_registers(handle, vp, &batch)
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;
    #[cfg(gdb)]
    use std::time::Instant;

    use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
    use hyperlight_common::flatbuffer_wrappers::function_types::{
        FunctionCallResult, Value, ValueType, smallvec,
    };
    use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
    use hyperlight_common::transport::PendingMessage;
    use sha2::{Digest, Sha256};

    use super::SealedWhpSmpInitrd;
    use crate::SandboxBuilder;
    use crate::mem::layout::{
        KVM_SMP_HIGH_INITRD_GPA, KVM_SMP_HIGH_INITRD_LIMIT, KVM_SMP_INITRD_GPA,
    };

    fn whp_smp_fixture(extra: &[(&str, &str)], args: &[String]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in extra {
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        let path = dir.path().join("boot.elf");
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/smp_guest");
        let mut buf = Vec::new();
        let write_call = |name: &str, kind: FunctionCallType, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let call = FunctionCall::new(
                name.into(),
                smallvec![Value::UInt(7)],
                kind,
                &[ValueType::UInt],
            );
            let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };
        let write_reply = |val: u32, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let result = FunctionCallResult::new(Ok(smallvec![Value::UInt(val)]));
            let pending = PendingMessage::new_result(result, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };
        write_call("echo", FunctionCallType::Host, "request.bin", &mut buf);
        write_reply(17, "reply.bin", &mut buf);
        write_call("step", FunctionCallType::Guest, "step.bin", &mut buf);
        write_call("spin", FunctionCallType::Guest, "spin.bin", &mut buf);
        write_reply(18, "reply2.bin", &mut buf);

        let clang = std::env::var("HYPERLIGHT_ELF_CLANG").unwrap_or_else(|_| "clang".into());
        let cc = std::process::Command::new(&clang)
            .current_dir(dir.path())
            .args([
                "--target=x86_64-unknown-linux-gnu",
                "-fuse-ld=lld",
                "-O2",
                "-ffreestanding",
                "-fno-pie",
                "-fno-stack-protector",
                "-mno-red-zone",
                "-nostdlib",
                "-static",
                "-no-pie",
                "-Wl,--build-id=none",
                "-o",
            ])
            .arg(&path)
            .arg(source.join("boot.S"))
            .arg(source.join("queues.c"))
            .args(extra.iter().map(|(name, _)| dir.path().join(name)))
            .args(args)
            .output()
            .unwrap();
        assert!(
            cc.status.success(),
            "{clang} failed: {}",
            String::from_utf8_lossy(&cc.stderr)
        );
        std::fs::read(path).unwrap()
    }

    #[test]
    fn sealed_initrd_digest_parity_bounds_and_file_streaming() {
        assert!(SealedWhpSmpInitrd::new(&[]).is_err());

        let unaligned_len = 3 * 4096 + 137;
        let mut raw = vec![0u8; unaligned_len];
        for (i, b) in raw.iter_mut().enumerate() {
            if !(4096..8192).contains(&i) {
                *b = ((i * 31 + 7) & 0xff) as u8;
            }
        }
        let mut expected_padded = raw.clone();
        expected_padded.resize(4 * 4096, 0);
        let expected_sha: [u8; 32] = Sha256::digest(&expected_padded).into();

        let from_mem = SealedWhpSmpInitrd::new(&raw).unwrap();
        assert_eq!(from_mem.orig_len(), unaligned_len);
        assert_eq!(from_mem.padded_len(), 4 * 4096);
        assert_eq!(from_mem.padded_sha256(), expected_sha);
        assert_eq!(from_mem.as_padded_slice(), expected_padded.as_slice());

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&raw).unwrap();
        tmp.flush().unwrap();
        let from_file = SealedWhpSmpInitrd::from_file(tmp.path()).unwrap();
        assert_eq!(from_file.orig_len(), from_mem.orig_len());
        assert_eq!(from_file.padded_len(), from_mem.padded_len());
        assert_eq!(from_file.padded_sha256(), expected_sha);
        assert_eq!(from_file.as_padded_slice(), expected_padded.as_slice());

        let empty_tmp = tempfile::NamedTempFile::new().unwrap();
        assert!(SealedWhpSmpInitrd::from_file(empty_tmp.path()).is_err());

        let oversized_tmp = tempfile::NamedTempFile::new().unwrap();
        oversized_tmp
            .as_file()
            .set_len(KVM_SMP_HIGH_INITRD_LIMIT + 1)
            .unwrap();
        assert!(SealedWhpSmpInitrd::from_file(oversized_tmp.path()).is_err());
    }

    #[test]
    #[ignore = "requires Windows x86-64 WHP and clang+lld ELF cross-assembler"]
    fn whp_smp_boot_and_ipi_across_2_4_8_vcpus() {
        let elf = whp_smp_fixture(&[], &[]);
        for count in [2usize, 4, 8] {
            let echo_calls = Arc::new(AtomicUsize::new(0));
            let echo_ref = echo_calls.clone();

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    echo_ref.fetch_add(1, Ordering::Relaxed);
                    v + 10
                })
                .build_whp_smp(Duration::from_secs(10))
                .unwrap();

            assert_eq!(echo_calls.load(Ordering::Relaxed), count);
            let boot_stats = sbox.whp_smp_exit_stats().unwrap();
            assert_eq!(boot_stats.start_vcpu_exits, (count - 1) as u64);
            assert_eq!(boot_stats.halt_exits, 1);
            assert_eq!(boot_stats.virtq_notify_exits, count as u64);
            assert!(boot_stats.signal_msis >= (count as u64 - 1));
            assert!(boot_stats.park_vcpu_exits >= 2 * (count as u64 - 1));

            let res1: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(res1, 17);
            let res2: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(res2, 18);
        }
    }

    #[test]
    #[ignore = "requires Windows x86-64 WHP and clang+lld ELF cross-assembler"]
    fn whp_smp_cpl0_syscalls_sealed_initrd_and_kill_reuse() {
        let mut initrd_raw = vec![0u8; (16 << 20) + 513];
        initrd_raw[0] = 3;
        *initrd_raw.last_mut().unwrap() = 7;
        let sealed_high = SealedWhpSmpInitrd::new(&initrd_raw).unwrap();

        let elf = whp_smp_fixture(
            &[],
            &[
                "-DTEST_CPL0_SYSCALL=1".into(),
                format!("-DTEST_INITRD_GPA={KVM_SMP_HIGH_INITRD_GPA}ULL"),
                format!("-DTEST_INITRD_LEN={}ULL", initrd_raw.len()),
            ],
        );

        let spin_entered = Arc::new(Barrier::new(2));
        let spin_ref = spin_entered.clone();
        let booted = Arc::new(AtomicUsize::new(0));
        let booted_ref = booted.clone();

        let mut sbox = SandboxBuilder::from_bytes(elf)
            .scratch_size(0x20_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", move |v: u32| -> u32 {
                if booted_ref.load(Ordering::Acquire) == 1 {
                    spin_ref.wait();
                }
                v + 10
            })
            .build_whp_smp_with_sealed_initrd(
                Duration::from_secs(10),
                Some((KVM_SMP_HIGH_INITRD_GPA, sealed_high)),
                true,
            )
            .unwrap();

        assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);

        booted.store(1, Ordering::Release);
        let handle = sbox.interrupt_handle();
        let killer = std::thread::spawn(move || {
            spin_entered.wait();
            std::thread::sleep(Duration::from_millis(10));
            assert!(handle.kill());
        });
        let err = sbox.call::<u32>("spin", 7u32).unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        killer.join().unwrap();
        drop(sbox);

        let mut low_raw = vec![0u8; 8197];
        low_raw[0] = 3;
        *low_raw.last_mut().unwrap() = 7;
        let low_elf = whp_smp_fixture(
            &[],
            &[
                format!("-DTEST_INITRD_GPA={KVM_SMP_INITRD_GPA}ULL"),
                format!("-DTEST_INITRD_LEN={}ULL", low_raw.len()),
            ],
        );
        let mut sbox8 = SandboxBuilder::from_bytes(low_elf)
            .scratch_size(0x20_0000)
            .num_vcpus(8)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_whp_smp_with_initrd(Duration::from_secs(10), KVM_SMP_INITRD_GPA, low_raw)
            .unwrap();
        assert_eq!(sbox8.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[cfg(crashdump)]
    #[test]
    #[ignore = "requires Windows x86-64 WHP and clang+lld ELF cross-assembler"]
    fn whp_smp_crashdump_2_4_vcpus_explicit_and_post_fault() {
        let elf = whp_smp_fixture(&[], &[]);
        for count in [2usize, 4] {
            let dir = tempfile::tempdir().unwrap();
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_core_dump(true)
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_whp_smp(Duration::from_secs(10))
                .unwrap();
            assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);
            sbox.generate_crashdump_to_dir(dir.path()).unwrap();

            let core_path = std::fs::read_dir(dir.path())
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
                })
                .expect("expected hl_core_*.elf");
            let bytes = std::fs::read(core_path).unwrap();
            let parsed = goblin::elf::Elf::parse(&bytes).unwrap();
            assert_eq!(parsed.header.e_type, goblin::elf::header::ET_CORE);
            assert_eq!(parsed.header.e_machine, goblin::elf::header::EM_X86_64);
            let pr_count = parsed
                .iter_note_headers(&bytes)
                .unwrap()
                .filter_map(|n| n.ok())
                .filter(|n| n.name == "CORE" && n.n_type == 1)
                .count();
            assert_eq!(pr_count, count);
        }

        let crash_dir = tempfile::tempdir().unwrap();
        let mut crash_sbox = SandboxBuilder::from_bytes(elf)
            .scratch_size(0x20_0000)
            .num_vcpus(2)
            .unwrap()
            .guest_core_dump(true)
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_whp_smp(Duration::from_secs(10))
            .unwrap();
        assert!(crash_sbox.call::<u32>("boom", 7u32).is_err());
        crash_sbox
            .generate_crashdump_to_dir(crash_dir.path())
            .unwrap();
    }

    #[cfg(gdb)]
    #[test]
    #[ignore = "requires Windows x86-64 WHP and clang+lld ELF cross-assembler"]
    fn whp_smp_gdb_rsp_2_4_vcpu_all_stop_over_tcp() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream, ToSocketAddrs};

        use crate::sandbox::config::DebugInfo;

        let elf = whp_smp_fixture(&[], &[]);
        let parsed = goblin::elf::Elf::parse(&elf).unwrap();
        let sym = |name: &str| -> u64 {
            parsed
                .syms
                .iter()
                .find_map(|s| (parsed.strtab.get_at(s.st_name) == Some(name)).then_some(s.st_value))
                .unwrap()
        };
        let sym_start = sym("_start");
        let sym_dispatch = sym("dispatch");
        let sym_on_ipi = sym("on_ipi");

        for count in [2usize, 4] {
            let port = TcpListener::bind("localhost:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port();
            let boot_done = Arc::new(Barrier::new(2));
            let boot_done_client = boot_done.clone();

            let client = std::thread::spawn(move || {
                let addrs: Vec<_> = ("localhost", port).to_socket_addrs().unwrap().collect();
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut stream = loop {
                    if let Some(s) = addrs
                        .iter()
                        .find_map(|a| TcpStream::connect_timeout(a, Duration::from_millis(50)).ok())
                    {
                        break s;
                    }
                    assert!(Instant::now() < deadline, "GDB connect timed out");
                    std::thread::sleep(Duration::from_millis(10));
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                stream.set_nodelay(true).unwrap();

                let recv = |st: &mut TcpStream| -> String {
                    let mut b = [0u8; 1];
                    loop {
                        st.read_exact(&mut b).unwrap();
                        if b[0] == b'$' {
                            break;
                        }
                    }
                    let mut raw = Vec::new();
                    loop {
                        st.read_exact(&mut b).unwrap();
                        if b[0] == b'#' {
                            break;
                        }
                        raw.push(b[0]);
                    }
                    let mut csum = [0u8; 2];
                    st.read_exact(&mut csum).unwrap();
                    st.write_all(b"+").unwrap();
                    st.flush().unwrap();
                    let mut out = Vec::new();
                    let mut i = 0;
                    while i < raw.len() {
                        if raw[i] == b'*' && i + 1 < raw.len() && !out.is_empty() {
                            let prev = *out.last().unwrap();
                            out.extend(std::iter::repeat_n(prev, usize::from(raw[i + 1] - 29)));
                            i += 2;
                        } else {
                            out.push(raw[i]);
                            i += 1;
                        }
                    }
                    String::from_utf8(out).unwrap()
                };
                let send = |st: &mut TcpStream, cmd: &str| -> String {
                    let sum: u8 = cmd.bytes().fold(0u8, |a, x| a.wrapping_add(x));
                    st.write_all(format!("${cmd}#{sum:02x}").as_bytes())
                        .unwrap();
                    st.flush().unwrap();
                    recv(st)
                };

                let _ = send(&mut stream, "qSupported:multiprocess-;swbreak+;hwbreak+");
                let stop0 = send(&mut stream, "?");
                assert!(stop0.starts_with("T05") || stop0.starts_with("S05"));
                assert_eq!(send(&mut stream, "qfThreadInfo"), "m01");
                assert_eq!(send(&mut stream, "Hg1"), "OK");
                let g0 = send(&mut stream, "g");
                let parse_rip = |hex: &str| -> u64 {
                    let sub = &hex[16 * 16..17 * 16];
                    let mut bytes = [0u8; 8];
                    for (i, slot) in bytes.iter_mut().enumerate() {
                        *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
                    }
                    u64::from_le_bytes(bytes)
                };
                assert_eq!(parse_rip(&g0), sym_start);

                assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
                stream.write_all(b"$vCont;c#a8").unwrap();
                stream.flush().unwrap();
                boot_done_client.wait();

                let sw = recv(&mut stream);
                assert!(sw.contains("T05") && sw.contains("thread:01;"));
                assert_eq!(send(&mut stream, &format!("z0,{sym_dispatch:x},1")), "OK");
                assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");

                let hw = send(&mut stream, "vCont;c");
                assert!(hw.contains("T05") && hw.contains("hwbreak:"));
                let ap_tid = {
                    let after = hw.split("thread:").nth(1).unwrap();
                    u32::from_str_radix(after.split(';').next().unwrap(), 16).unwrap()
                };
                assert_eq!(send(&mut stream, &format!("z1,{sym_on_ipi:x},1")), "OK");
                let step = send(&mut stream, &format!("vCont;s:{ap_tid:x}"));
                assert!(step.contains("T05") && step.contains(&format!("thread:{ap_tid:02x};")));
                assert_eq!(send(&mut stream, "Hg2"), "OK");
                assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
                assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");
                assert_eq!(send(&mut stream, "D"), "OK");
            });

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_debug_info(DebugInfo { port })
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_whp_smp(Duration::from_secs(15))
                .unwrap();
            boot_done.wait();
            assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);
            client.join().unwrap();
            assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 18);
        }
    }
}

#[cfg(all(test, not(loom), gdb, crashdump))]
#[path = "../../x86_64/smp_live_qual.rs"]
mod smp_live_qual;
