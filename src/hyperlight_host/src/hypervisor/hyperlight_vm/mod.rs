// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "aarch64")]
mod aarch64;

#[cfg(all(test, not(gdb)))]
pub(crate) mod test_support;

#[cfg(gdb)]
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

#[cfg(gdb)]
use debug::ProcessDebugRequestError;
use hyperlight_common::log_level::GuestLogFilter;
use tracing_core::LevelFilter;

use crate::HyperlightError;
#[cfg(gdb)]
use crate::hypervisor::gdb::arch::{SW_BP_SIZE, VcpuStopReasonError};
#[cfg(gdb)]
use crate::hypervisor::gdb::{
    DebugCommChannel, DebugError, DebugMemoryAccessError, DebugMsg, DebugResponse, DebuggableVm,
    GdbTargetError, ThreadResumeAction, VcpuStopReason,
};
#[cfg(not(gdb))]
use crate::hypervisor::virtual_machine::VirtualMachine;
use crate::hypervisor::virtual_machine::{
    MapMemoryError, RegisterError, ResetVcpuError, RunVcpuError, UnmapMemoryError, VmError, VmExit,
};
use crate::hypervisor::{InterruptHandle, InterruptHandleImpl};
use crate::mem::memory_region::{MemoryRegion, MemoryRegionFlags, MemoryRegionType};
use crate::mem::mgr::SandboxMemoryManager;
use crate::mem::shared_mem::{GuestSharedMemory, HostSharedMemory, SharedMemory};
use crate::metrics::{METRIC_ERRONEOUS_VCPU_KICKS, METRIC_GUEST_CANCELLATION};
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::outb::{HandleOutbError, handle_outb};
use crate::sandbox::snapshot::{NextAction, SnapshotMemoryBacking};
#[cfg(feature = "mem_profile")]
use crate::sandbox::trace::MemTraceInfo;

/// Get the logging level filter to pass to the guest entrypoint
///
/// The guest entrypoint uses this to determine the maximum log level to enable for the guest.
/// The `RUST_LOG` environment variable is expected to be in the format of comma-separated
/// key-value pairs, where the key is a log target (e.g., "hyperlight_guest_bin") and the value is
/// a log level (e.g., "debug").
///
/// NOTE: This prioritizes the log level for the targets containing "hyperlight_guest" string, then
/// "hyperlight_host", and then general log level. If none of these targets are found, it
/// defaults to "error".
fn get_max_log_level_filter(rust_log: String) -> LevelFilter {
    // This is done as the guest will produce logs based on the log level returned here
    // producing those logs is expensive and we don't want to do it if the host is not
    // going to process them
    let level_str = rust_log
        .split(',')
        // Prioritize targets containing "hyperlight_guest"
        .find_map(|part| {
            let mut kv = part.splitn(2, '=');
            match (kv.next(), kv.next()) {
                (Some(k), Some(v)) if k.trim().contains("hyperlight_guest") => Some(v.trim()),
                _ => None,
            }
        })
        // Then check for "hyperlight_host"
        .or_else(|| {
            rust_log.split(',').find_map(|part| {
                let mut kv = part.splitn(2, '=');
                match (kv.next(), kv.next()) {
                    (Some(k), Some(v)) if k.trim().contains("hyperlight_host") => Some(v.trim()),
                    _ => None,
                }
            })
        })
        // Finally, check for general log level
        .or_else(|| {
            rust_log.split(',').find_map(|part| {
                if part.contains("=") {
                    None
                } else {
                    Some(part.trim())
                }
            })
        })
        .unwrap_or("");

    tracing::info!("Determined guest log level: {}", level_str);

    // If no value is found, default to Error
    LevelFilter::from_str(level_str).unwrap_or(LevelFilter::ERROR)
}

/// Converts a given [`Option<LevelFilter>`] to a `u64` value to be passed to the guest entrypoint
/// If the provided filter is `None`, it uses the `RUST_LOG` environment variable to determine the
/// maximum log level filter for the guest and converts it to a `u64` value.
pub(super) fn get_guest_log_filter(guest_max_log_level: Option<LevelFilter>) -> u64 {
    let guest_log_level_filter = match guest_max_log_level {
        Some(level) => level,
        None => get_max_log_level_filter(std::env::var("RUST_LOG").unwrap_or_default()),
    };
    GuestLogFilter::from(guest_log_level_filter).into()
}

/// DispatchGuestCall error
#[derive(Debug, thiserror::Error)]
pub enum DispatchGuestCallError {
    #[error("Failed to run vm: {0}")]
    Run(#[from] RunVmError),
    #[error("Failed to setup registers: {0}")]
    SetupRegs(RegisterError),
    #[error("VM was uninitialized")]
    Uninitialized,
}

impl DispatchGuestCallError {
    /// Returns true if this error should poison the sandbox
    pub(crate) fn is_poison_error(&self) -> bool {
        match self {
            // These errors poison the sandbox because they can leave it in an inconsistent state
            // by returning before the guest can unwind properly
            DispatchGuestCallError::Run(_) => true,
            DispatchGuestCallError::SetupRegs(_) | DispatchGuestCallError::Uninitialized => false,
        }
    }

    /// Converts a `DispatchGuestCallError` to a `HyperlightError`. Used for backwards compatibility.
    /// Also determines if the sandbox should be poisoned.
    ///
    /// Returns a tuple of (error, should_poison) where should_poison indicates whether
    /// the sandbox should be marked as poisoned due to incomplete guest execution.
    pub(crate) fn promote(self) -> (HyperlightError, bool) {
        let should_poison = self.is_poison_error();
        let promoted_error = match self {
            DispatchGuestCallError::Run(
                RunVmError::CancelledBeforeEntry
                | RunVmError::ExecutionCancelledByHost
                | RunVmError::HandleIo(HandleIoError::Outb(HandleOutbError::CanceledByHost)),
            ) => HyperlightError::ExecutionCanceledByHost(),

            DispatchGuestCallError::Run(RunVmError::HandleIo(HandleIoError::Outb(
                HandleOutbError::GuestAborted { code, message },
            ))) => HyperlightError::GuestAborted(code, message),

            DispatchGuestCallError::Run(RunVmError::MemoryAccessViolation {
                addr,
                access_type,
                region_flags,
            }) => HyperlightError::MemoryAccessViolation(addr, access_type, region_flags),

            // Leave others as is
            other => HyperlightVmError::DispatchGuestCall(other).into(),
        };
        (promoted_error, should_poison)
    }
}

/// Initialize error
#[derive(Debug, thiserror::Error)]
pub enum InitializeError {
    #[error("Failed to convert pointer: {0}")]
    ConvertPointer(String),
    #[error("Failed to run vm: {0}")]
    Run(#[from] RunVmError),
    #[error("Failed to setup registers: {0}")]
    SetupRegs(#[from] RegisterError),
    #[error("Guest initialised stack pointer to architecturally invalid value: {0}")]
    InvalidStackPointer(u64),
}

/// Errors that can occur during VM execution in the run loop
#[derive(Debug, thiserror::Error)]
pub enum RunVmError {
    /// Cancellation was observed before the first vCPU entry of this dispatch.
    #[error("Execution was cancelled before guest entry")]
    CancelledBeforeEntry,
    #[cfg(crashdump)]
    #[error("Crashdump generation error: {0}")]
    CrashdumpGeneration(Box<HyperlightError>),
    #[cfg(gdb)]
    #[error("Debug handler error: {0}")]
    DebugHandler(#[from] HandleDebugError),
    #[error("Execution was cancelled by the host")]
    ExecutionCancelledByHost,
    #[error("Failed to access page: {0}")]
    PageTableAccess(AccessPageTableError),
    #[cfg(feature = "trace_guest")]
    #[error("Failed to get registers: {0}")]
    GetRegs(RegisterError),
    #[error("IO handling error: {0}")]
    HandleIo(#[from] HandleIoError),
    #[error(
        "Memory access violation at address {addr:#x}: {access_type} access, but memory is marked as {region_flags}"
    )]
    MemoryAccessViolation {
        addr: u64,
        access_type: MemoryRegionFlags,
        region_flags: MemoryRegionFlags,
    },
    #[error("MMIO READ access to unmapped address {0:#x}")]
    MmioReadUnmapped(u64),
    #[error("MMIO WRITE access to unmapped address {0:#x}")]
    MmioWriteUnmapped(u64),
    #[error("vCPU run failed: {0}")]
    RunVcpu(#[from] RunVcpuError),
    #[error("Unexpected VM exit: {0}")]
    UnexpectedVmExit(String),
    #[cfg(gdb)]
    #[error("vCPU stop reason error: {0}")]
    VcpuStopReason(#[from] VcpuStopReasonError),
}

/// Errors that can occur during IO (outb) handling
#[derive(Debug, thiserror::Error)]
pub enum HandleIoError {
    #[cfg(feature = "mem_profile")]
    #[error("Failed to get registers: {0}")]
    GetRegs(RegisterError),
    #[error("No data was given in IO interrupt")]
    NoData,
    #[error("{0}")]
    Outb(#[from] HandleOutbError),
}

/// Errors that can occur when mapping a memory region
#[derive(Debug, thiserror::Error)]
pub enum MapRegionError {
    #[error("VM map memory error: {0}")]
    MapMemory(#[from] MapMemoryError),
    #[error("Region is not page-aligned (page size: {0:#x})")]
    NotPageAligned(usize),
    #[error(
        "Region [{new_start:#x}..{new_end:#x}) overlaps existing region [{existing_start:#x}..{existing_end:#x})"
    )]
    Overlapping {
        new_start: usize,
        new_end: usize,
        existing_start: usize,
        existing_end: usize,
    },
}

/// Errors that can occur when unmapping a memory region
#[derive(Debug, thiserror::Error)]
pub enum UnmapRegionError {
    #[error("Region not found in mapped regions")]
    RegionNotFound,
    #[error("VM unmap memory error: {0}")]
    UnmapMemory(#[from] UnmapMemoryError),
}

/// Errors that can occur when updating the scratch mapping
#[derive(Debug, thiserror::Error)]
pub enum UpdateRegionError {
    #[error("VM map memory error: {0}")]
    MapMemory(#[from] MapMemoryError),
    #[error("VM unmap memory error: {0}")]
    UnmapMemory(#[from] UnmapMemoryError),
}

/// Errors that can occur when accessing the root page table state
#[derive(Debug, thiserror::Error)]
pub enum AccessPageTableError {
    #[error("Failed to get/set registers: {0}")]
    AccessRegs(#[from] RegisterError),
}

#[cfg(crashdump)]
#[derive(Debug, thiserror::Error)]
pub enum CrashDumpError {
    #[error("Failed to generate crashdump because of a register error: {0}")]
    GetRegs(#[from] RegisterError),
    #[error("Failed to get root PT during crashdump generation: {0}")]
    GetRootPt(#[from] AccessPageTableError),
    #[error("Failed to get guest memory mapping during crashdump generation: {0}")]
    AccessPageTable(Box<HyperlightError>),
}

/// Errors that can occur during HyperlightVm creation
#[derive(Debug, thiserror::Error)]
pub enum CreateHyperlightVmError {
    #[cfg(gdb)]
    #[error("Failed to add hardware breakpoint: {0}")]
    AddHwBreakpoint(DebugError),
    #[error("No hypervisor was found")]
    NoHypervisorFound,
    #[cfg(gdb)]
    #[error("Failed to send debug message: {0}")]
    SendDbgMsg(#[from] SendDbgMsgError),
    #[error("VM operation error: {0}")]
    Vm(#[from] VmError),
    #[error("Set scratch error: {0}")]
    UpdateRegion(#[from] UpdateRegionError),
}

/// Errors that can occur during debug exit handling
#[cfg(gdb)]
#[derive(Debug, thiserror::Error)]
pub enum HandleDebugError {
    #[error("Debug is not enabled")]
    DebugNotEnabled,
    #[error("Error processing debug request: {0}")]
    ProcessRequest(#[from] ProcessDebugRequestError),
    #[error("Failed to receive message from GDB thread: {0}")]
    ReceiveMessage(#[from] RecvDbgMsgError),
    #[error("Failed to send message to GDB thread: {0}")]
    SendMessage(#[from] SendDbgMsgError),
}

/// Errors that can occur when sending a debug message
#[cfg(gdb)]
#[derive(Debug, thiserror::Error)]
pub enum SendDbgMsgError {
    #[error("Debug is not enabled")]
    DebugNotEnabled,
    #[error("Failed to send message: {0}")]
    SendFailed(#[from] GdbTargetError),
}

/// Errors that can occur when receiving a debug message
#[cfg(gdb)]
#[derive(Debug, thiserror::Error)]
pub enum RecvDbgMsgError {
    #[error("Debug is not enabled")]
    DebugNotEnabled,
    #[error("Failed to receive message: {0}")]
    RecvFailed(#[from] GdbTargetError),
}

/// Unified error type for all HyperlightVm operations
#[derive(Debug, thiserror::Error)]
pub enum HyperlightVmError {
    #[error("Create VM error: {0}")]
    Create(#[from] CreateHyperlightVmError),
    #[error("Dispatch guest call error: {0}")]
    DispatchGuestCall(#[from] DispatchGuestCallError),
    #[error("Initialize error: {0}")]
    Initialize(#[from] InitializeError),
    #[error("Map region error: {0}")]
    MapRegion(#[from] MapRegionError),
    #[error("Restore VM (vcpu) error: {0}")]
    Restore(#[from] ResetVcpuError),
    #[error("Unmap region error: {0}")]
    UnmapRegion(#[from] UnmapRegionError),
    #[error("Update region error: {0}")]
    UpdateRegion(#[from] UpdateRegionError),
    #[error("Access page table error: {0}")]
    AccessPageTable(#[from] AccessPageTableError),
}

/// Represents a Hyperlight Virtual Machine instance.
///
/// This struct manages the lifecycle of the VM, including:
/// - The underlying hypervisor implementation (e.g., KVM, MSHV, WHP).
/// - Memory management, including initial sandbox regions and dynamic mappings.
/// - The vCPU execution loop and handling of VM exits (I/O, MMIO, interrupts).
pub(crate) struct HyperlightVm {
    #[cfg(gdb)]
    pub(super) vm: Box<dyn DebuggableVm>,
    #[cfg(not(gdb))]
    pub(super) vm: Box<dyn VirtualMachine>,
    pub(super) page_size: usize,
    pub(super) next_action: NextAction, // `Initialise` before the guest has run, `Call` afterwards
    pub(super) rsp_gva: u64,
    pub(super) interrupt_handle: Arc<dyn InterruptHandleImpl>,
    pub(crate) user_scratch_slot: Arc<super::SingleScratchSlot>,

    pub(super) next_slot: u32, // Monotonically increasing slot number
    pub(super) freed_slots: Vec<u32>, // Reusable slots from unmapped regions

    // Hypervisor slot and mapping for each snapshot layer.
    pub(super) snapshot_mappings: Vec<(u32, MemoryRegion)>,
    // The current snapshot region, used to keep it alive as long as
    // it is used & when unmapping
    pub(super) snapshot_memory: Option<SnapshotMemoryBacking<GuestSharedMemory>>,
    pub(super) scratch_slot: u32, // The slot number used for the scratch region
    // The current scratch region, used to keep it alive as long as it
    // is used & when unmapping
    pub(super) scratch_memory: Option<GuestSharedMemory>,

    pub(super) mmap_regions: Vec<(u32, MemoryRegion)>, // Later mapped regions (slot number, region)

    #[cfg(target_arch = "aarch64")]
    pub(self) vm_can_reset_vcpu: bool,
    pub(super) pending_tlb_flush: bool,

    #[cfg(gdb)]
    pub(super) gdb_conn: Option<DebugCommChannel<DebugResponse, DebugMsg>>,
    #[cfg(gdb)]
    pub(super) sw_breakpoints: HashMap<u64, [u8; SW_BP_SIZE]>,
    /// One-shot hw breakpoint installed at the entry address when gdb is
    /// enabled, so the gdb stub gets a `VcpuStopped` to enter its event
    /// loop on the first vCPU run after construction. Cleared by the
    /// `VmExit::Debug` arm of `run` the first time a `HwBp` stop fires
    /// at the entry address.
    #[cfg(gdb)]
    pub(super) one_shot_entry_bp: Option<u64>,
    #[cfg(feature = "mem_profile")]
    pub(super) trace_info: MemTraceInfo,
    #[cfg(crashdump)]
    pub(super) guest_core_dump: bool,
    /// MSRs restored on snapshot restore.
    #[cfg(target_arch = "x86_64")]
    pub(super) msr_reset: crate::hypervisor::regs::MsrResetState,
}

impl HyperlightVm {
    /// Returns an unused hypervisor memory slot.
    fn allocate_slot(&mut self) -> u32 {
        if let Some(slot) = self.freed_slots.pop() {
            slot
        } else {
            let slot = self.next_slot;
            self.next_slot += 1;
            slot
        }
    }

    /// Map a region of host memory into the sandbox.
    ///
    /// Safety: The caller must ensure that the region points to valid memory and
    /// that the memory is valid for the duration of Self's lifetime.
    /// Depending on the host platform, there are likely alignment
    /// requirements of at least one page for base and len.
    pub(crate) unsafe fn map_region(
        &mut self,
        region: &MemoryRegion,
    ) -> std::result::Result<(), MapRegionError> {
        if [
            region.guest_region.start,
            region.guest_region.end,
            #[allow(clippy::useless_conversion)]
            region.host_region.start.into(),
            #[allow(clippy::useless_conversion)]
            region.host_region.end.into(),
        ]
        .iter()
        .any(|x| x % self.page_size != 0)
        {
            return Err(MapRegionError::NotPageAligned(self.page_size));
        }

        let new_start = region.guest_region.start;
        let new_end = region.guest_region.end;

        // Check against existing dynamically mapped regions
        for (_, existing) in &self.mmap_regions {
            if new_start < existing.guest_region.end && new_end > existing.guest_region.start {
                return Err(MapRegionError::Overlapping {
                    new_start,
                    new_end,
                    existing_start: existing.guest_region.start,
                    existing_end: existing.guest_region.end,
                });
            }
        }

        // Check against the snapshot region
        if let Some(ref snapshot) = self.snapshot_memory {
            let snap_start = crate::mem::layout::SandboxMemoryLayout::BASE_ADDRESS;
            let snap_end = snap_start + snapshot.gpa_span_len();
            if new_start < snap_end && new_end > snap_start {
                return Err(MapRegionError::Overlapping {
                    new_start,
                    new_end,
                    existing_start: snap_start,
                    existing_end: snap_end,
                });
            }
        }

        // Check against the scratch region
        if let Some(ref scratch) = self.scratch_memory {
            let scratch_start =
                hyperlight_common::layout::scratch_base_gpa(scratch.mem_size()) as usize;
            let scratch_end = scratch_start + scratch.mem_size();
            if new_start < scratch_end && new_end > scratch_start {
                return Err(MapRegionError::Overlapping {
                    new_start,
                    new_end,
                    existing_start: scratch_start,
                    existing_end: scratch_end,
                });
            }
        }

        // Try to reuse a freed slot first, otherwise use next_slot
        let slot = self.allocate_slot();

        // SAFETY: allocate_slot returns an unused slot, and a failed map_memory
        // leaves it unused. The caller keeps the region valid.
        unsafe { self.vm.map_memory((slot, region)) }
            .inspect_err(|_| self.freed_slots.push(slot))?;
        self.mmap_regions.push((slot, region.clone()));
        Ok(())
    }

    /// Unmap a memory region from the sandbox
    pub(crate) fn unmap_region(
        &mut self,
        region: &MemoryRegion,
    ) -> std::result::Result<(), UnmapRegionError> {
        let pos = self
            .mmap_regions
            .iter()
            .position(|(_, r)| r == region)
            .ok_or(UnmapRegionError::RegionNotFound)?;

        let slot = self.mmap_regions[pos].0;
        self.vm.unmap_memory((slot, region))?;
        self.mmap_regions.remove(pos);
        self.freed_slots.push(slot);
        Ok(())
    }

    /// Get the currently mapped dynamic memory regions (not including initial sandbox region)
    pub(crate) fn get_mapped_regions(&self) -> impl Iterator<Item = &MemoryRegion> {
        self.mmap_regions.iter().map(|(_, region)| region)
    }

    /// Updates the VM mappings to match the specified snapshot.
    ///
    /// This method keeps shared mappings. It removes obsolete mappings and
    /// adds new mappings.
    pub(crate) fn update_snapshot_mapping(
        &mut self,
        snapshot: SnapshotMemoryBacking<GuestSharedMemory>,
    ) -> Result<(), UpdateRegionError> {
        let target_mappings = snapshot.mappings();

        for index in (0..self.snapshot_mappings.len()).rev() {
            let (slot, current) = &self.snapshot_mappings[index];
            if target_mappings.contains(current) {
                continue;
            }
            self.vm.unmap_memory((*slot, current))?;
            let (slot, _) = self.snapshot_mappings.remove(index);
            self.freed_slots.push(slot);
        }

        self.snapshot_memory = Some(snapshot);

        for mapping in target_mappings {
            if self
                .snapshot_mappings
                .iter()
                .any(|(_, current)| current == &mapping)
            {
                continue;
            }
            let slot = self.allocate_slot();
            // SAFETY: `self.snapshot_memory` owns the backing for `mapping`.
            unsafe { self.vm.map_memory((slot, &mapping))? };
            self.snapshot_mappings.push((slot, mapping));
        }

        Ok(())
    }

    /// Update the scratch mapping to point to a new GuestSharedMemory
    pub(crate) fn update_scratch_mapping(
        &mut self,
        scratch: GuestSharedMemory,
    ) -> Result<(), UpdateRegionError> {
        let guest_base = hyperlight_common::layout::scratch_base_gpa(scratch.mem_size());
        let rgn = scratch.mapping_at(guest_base, MemoryRegionType::Scratch);

        // Keep the backing memory alive until its VM mapping is removed.
        if let Some(old_scratch) = self.scratch_memory.as_ref() {
            let old_base = hyperlight_common::layout::scratch_base_gpa(old_scratch.mem_size());
            let old_rgn = old_scratch.mapping_at(old_base, MemoryRegionType::Scratch);
            self.vm.unmap_memory((self.scratch_slot, &old_rgn))?;
        }
        self.scratch_memory = None;
        unsafe { self.vm.map_memory((self.scratch_slot, &rgn))? };
        self.scratch_memory = Some(scratch);

        Ok(())
    }

    /// Get the current stack top virtual address
    pub(crate) fn get_stack_top(&mut self) -> u64 {
        self.rsp_gva
    }

    /// Set the current stack top virtual address
    pub(crate) fn set_stack_top(&mut self, gva: u64) {
        self.rsp_gva = gva;
    }

    /// Get the next action to perform when the sandbox resumes
    pub(crate) fn get_next_action(&self) -> NextAction {
        self.next_action
    }

    /// Set the next action to perform when the sandbox resumes
    pub(crate) fn set_next_action(&mut self, next_action: NextAction) {
        self.next_action = next_action
    }

    pub(crate) fn interrupt_handle(&self) -> Arc<dyn InterruptHandle> {
        self.interrupt_handle.clone()
    }

    /// Drops `old` and moves its interrupt and user-scratch handles to this VM,
    /// so handles obtained from `old` control this VM.
    pub(crate) fn adopt_interrupt_handle(&mut self, mut old: HyperlightVm) {
        // Revoke `old`'s scratch backing before swapping slots so `old` drops the
        // unused slot while `self.user_scratch_slot` retains caller identity.
        old.user_scratch_slot.revoke(true);
        std::mem::swap(&mut self.user_scratch_slot, &mut old.user_scratch_slot);
        // Redirect kills before `old` tears down its partition.
        #[cfg(target_os = "windows")]
        old.interrupt_handle
            .set_partition(self.vm.partition_handle());
        // `old` marks this VM's unused handle dropped, so the adopted handle
        // never reports dropped.
        std::mem::swap(&mut self.interrupt_handle, &mut old.interrupt_handle);
        #[cfg(hvf)]
        self.vm.set_interrupt_handle(self.interrupt_handle.clone());
        drop(old);
    }

    pub(crate) fn clear_cancel(&self) {
        self.interrupt_handle.state().clear_cancel();
    }

    pub(super) fn run(
        &mut self,
        mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
        host_funcs: &FunctionRegistry,
    ) -> std::result::Result<(), RunVmError> {
        // Keeps the trace context and open spans
        #[cfg(feature = "trace_guest")]
        let mut tc = crate::sandbox::trace::TraceContext::new();

        let mut entered = false;

        let result = loop {
            // ===== KILL() TIMING POINT 2: Before set_tid() =====
            // If kill() is called and ran to completion BEFORE this line executes:
            //    - CANCEL_BIT will be set and we will return an early VmExit::Cancelled()
            //      without sending any signals/WHV api calls
            #[cfg(any(kvm, mshv3))]
            self.interrupt_handle.set_tid();
            self.interrupt_handle.state().set_running();
            // NOTE: `set_running()`` must be called before checking `is_cancelled()`
            // otherwise we risk missing a call to `kill()` because the vcpu would not be marked as running yet so signals won't be sent

            let exit_reason = if self.interrupt_handle.state().is_cancelled()
                || self.interrupt_handle.state().is_debug_interrupted()
            {
                Ok(VmExit::Cancelled())
            } else {
                // ==== KILL() TIMING POINT 3: Before calling run() ====
                // If kill() is called and ran to completion BEFORE this line executes:
                //    - Will still do a VM entry, but signals will be sent until VM exits
                entered = true;
                let result = {
                    let _guest_run = self.user_scratch_slot.enter_guest_run();
                    self.vm.run_vcpu(
                        #[cfg(feature = "trace_guest")]
                        &mut tc,
                    )
                };

                // End current host trace by closing the current span that captures traces
                // happening when a guest exits and re-enters.
                #[cfg(feature = "trace_guest")]
                {
                    tc.end_host_trace();
                    // The guest reports trace batches only on OUT exits. Other exits
                    // can hold stale registers and must not be checked.
                    if let Ok(VmExit::IoOut(..)) = &result {
                        let regs = self.vm.regs().map_err(RunVmError::GetRegs)?;

                        if tc.has_trace_data(&regs) {
                            let root_pt =
                                self.get_root_pt().map_err(RunVmError::PageTableAccess)?;

                            // If something goes wrong with parsing the trace data, we log the error and
                            // continue execution instead of returning an error since this is not critical
                            // to correct execution of the guest
                            tc.handle_trace(&regs, mem_mgr, root_pt)
                                .unwrap_or_else(|e| {
                                    tracing::error!("Cannot handle trace data: {}", e);
                                });
                        }
                    }
                }
                result
            };

            // ===== KILL() TIMING POINT 4: Before clear_running() =====
            // If kill() is called and ran to completion BEFORE this line executes:
            //    - CANCEL_BIT will be set. Cancellation is deferred to the next iteration.
            //    - Signals will be sent until `clear_running()` is called, which is ok
            self.interrupt_handle.state().clear_running();

            // ===== KILL() TIMING POINT 5: Before capturing cancel_requested =====
            // If kill() is called and ran to completion BEFORE this line executes:
            //    - CANCEL_BIT will be set. Cancellation is deferred to the next iteration.
            //    - Signals will not be sent
            let cancel_requested = self.interrupt_handle.state().is_cancelled();
            let debug_interrupted = self.interrupt_handle.state().is_debug_interrupted();

            // ===== KILL() TIMING POINT 6: Before checking exit_reason =====
            // If kill() is called and ran to completion BEFORE this line executes:
            //    - CANCEL_BIT will be set. Cancellation is deferred to the next iteration.
            //    - Signals will not be sent
            match exit_reason {
                #[cfg(all(gdb, target_arch = "x86_64"))]
                Ok(VmExit::Debug { dr6, exception }) => {
                    let stop_reason = crate::hypervisor::gdb::arch::vcpu_stop_reason(
                        self.vm.as_ref(),
                        dr6,
                        exception,
                    )?;
                    if matches!(stop_reason, VcpuStopReason::HwBp)
                        && let Some(entry_addr) = self.one_shot_entry_bp
                    {
                        let rip = self.vm.regs().map_err(VcpuStopReasonError::GetRegs)?.rip;
                        if rip == entry_addr {
                            self.vm
                                .remove_hw_breakpoint(entry_addr)
                                .map_err(VcpuStopReasonError::RemoveHwBreakpoint)?;
                            self.one_shot_entry_bp = None;
                        }
                    }
                    if let Err(e) = self.handle_debug(mem_mgr, stop_reason) {
                        break Err(e.into());
                    }
                }
                #[cfg(all(gdb, target_arch = "aarch64"))]
                Ok(VmExit::Debug { stop_reason }) => {
                    if matches!(stop_reason, VcpuStopReason::HwBp)
                        && let Some(entry_addr) = self.one_shot_entry_bp
                    {
                        let pc = self.vm.regs().map_err(VcpuStopReasonError::GetRegs)?.pc;
                        if pc == entry_addr {
                            self.vm
                                .remove_hw_breakpoint(entry_addr)
                                .map_err(VcpuStopReasonError::RemoveHwBreakpoint)?;
                            self.one_shot_entry_bp = None;
                        }
                    }
                    if let Err(e) = self.handle_debug(mem_mgr, stop_reason) {
                        break Err(e.into());
                    }
                }

                Ok(VmExit::Halt()) => {
                    break Ok(());
                }
                Ok(VmExit::IoOut(port, data)) => {
                    self.handle_io(mem_mgr, host_funcs, port, data)?;
                }
                Ok(VmExit::MmioRead(addr)) => {
                    let all_regions = self.get_mapped_regions();
                    match get_memory_access_violation(
                        addr as usize,
                        MemoryRegionFlags::READ,
                        all_regions,
                    ) {
                        Some(MemoryAccess::AccessViolation(region_flags)) => {
                            break Err(RunVmError::MemoryAccessViolation {
                                addr,
                                access_type: MemoryRegionFlags::READ,
                                region_flags,
                            });
                        }
                        None => {
                            break Err(RunVmError::MmioReadUnmapped(addr));
                        }
                    }
                }
                Ok(VmExit::MmioWrite(addr)) => {
                    let all_regions = self.get_mapped_regions();
                    match get_memory_access_violation(
                        addr as usize,
                        MemoryRegionFlags::WRITE,
                        all_regions,
                    ) {
                        Some(MemoryAccess::AccessViolation(region_flags)) => {
                            break Err(RunVmError::MemoryAccessViolation {
                                addr,
                                access_type: MemoryRegionFlags::WRITE,
                                region_flags,
                            });
                        }
                        None => {
                            break Err(RunVmError::MmioWriteUnmapped(addr));
                        }
                    }
                }
                Ok(VmExit::Cancelled()) => {
                    // If cancellation was not requested for this specific guest function call,
                    // the vcpu was interrupted by a stale cancellation. This can occur when:
                    // - Linux: A signal from a previous call arrives late
                    // - Windows: WHvCancelRunVirtualProcessor called right after vcpu exits but RUNNING_BIT is still true
                    if !cancel_requested && !debug_interrupted {
                        // Track that an erroneous vCPU kick occurred
                        metrics::counter!(METRIC_ERRONEOUS_VCPU_KICKS).increment(1);
                        // treat this the same as a VmExit::Retry, the cancel was not meant for this call
                        continue;
                    }

                    // If the vcpu was interrupted by a debugger, we need to handle it
                    #[cfg(gdb)]
                    {
                        self.interrupt_handle.state().clear_debug_interrupt();
                        if let Err(e) = self.handle_debug(mem_mgr, VcpuStopReason::Interrupt) {
                            break Err(e.into());
                        }
                    }

                    metrics::counter!(METRIC_GUEST_CANCELLATION).increment(1);

                    if !entered && !debug_interrupted {
                        break Err(RunVmError::CancelledBeforeEntry);
                    }

                    break Err(RunVmError::ExecutionCancelledByHost);
                }
                Ok(VmExit::Unknown(reason)) => {
                    break Err(RunVmError::UnexpectedVmExit(reason));
                }
                Ok(VmExit::Retry()) => continue,
                Err(e) => {
                    break Err(RunVmError::RunVcpu(e));
                }
            }
        };

        match result {
            Ok(_) => Ok(()),
            Err(e @ (RunVmError::CancelledBeforeEntry | RunVmError::ExecutionCancelledByHost)) => {
                Err(e)
            }
            Err(e) => {
                #[cfg(crashdump)]
                if self.guest_core_dump {
                    crate::hypervisor::crashdump::generate_crashdump(self, mem_mgr, None)
                        .map_err(|e| RunVmError::CrashdumpGeneration(Box::new(e)))?;
                }

                // If GDB is enabled, we handle the debug memory access
                // Disregard return value as we want to return the error
                #[cfg(gdb)]
                if self.gdb_conn.is_some() {
                    self.handle_debug(mem_mgr, VcpuStopReason::Crash)?
                }
                Err(e)
            }
        }
    }

    /// Handle an IO exit
    fn handle_io(
        &mut self,
        mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
        host_funcs: &FunctionRegistry,
        port: u16,
        data: Vec<u8>,
    ) -> std::result::Result<(), HandleIoError> {
        if data.is_empty() {
            return Err(HandleIoError::NoData);
        }

        #[allow(clippy::get_first)]
        let val = u32::from_le_bytes([
            data.get(0).copied().unwrap_or(0),
            data.get(1).copied().unwrap_or(0),
            data.get(2).copied().unwrap_or(0),
            data.get(3).copied().unwrap_or(0),
        ]);

        #[cfg(feature = "mem_profile")]
        {
            let regs = self.vm.regs().map_err(HandleIoError::GetRegs)?;
            handle_outb(mem_mgr, host_funcs, port, val, &regs, &mut self.trace_info)?;
        }

        #[cfg(not(feature = "mem_profile"))]
        {
            handle_outb(mem_mgr, host_funcs, port, val)?;
        }

        Ok(())
    }

    #[cfg(gdb)]
    pub(super) fn handle_debug(
        &mut self,
        mem_mgr: &SandboxMemoryManager<HostSharedMemory>,
        stop_reason: VcpuStopReason,
    ) -> std::result::Result<(), HandleDebugError> {
        use crate::hypervisor::gdb::DebugMemoryView;

        if self.gdb_conn.is_none() {
            return Err(HandleDebugError::DebugNotEnabled);
        }

        let mem_access =
            DebugMemoryView::new(mem_mgr, self.get_mapped_regions().cloned().collect());

        match stop_reason {
            VcpuStopReason::Crash => {
                self.send_dbg_msg(DebugResponse::VcpuStopped(1, stop_reason))?;

                loop {
                    let req = self.recv_dbg_msg()?;
                    let mut deny_continue = false;
                    let mut detach = false;

                    let response = match req {
                        DebugMsg::DisableDebug => {
                            detach = true;
                            DebugResponse::DisableDebug
                        }
                        DebugMsg::Resume { .. } => {
                            deny_continue = true;
                            DebugResponse::NotAllowed
                        }
                        DebugMsg::AddHwBreakpoint(_)
                        | DebugMsg::AddSwBreakpoint(_)
                        | DebugMsg::RemoveHwBreakpoint(_)
                        | DebugMsg::RemoveSwBreakpoint(_)
                        | DebugMsg::WriteAddr { .. }
                        | DebugMsg::WriteRegisters { .. } => DebugResponse::NotAllowed,
                        _ => match self.process_dbg_request(req, &mem_access) {
                            Ok(response) => response,
                            Err(ProcessDebugRequestError::ReadMemory(
                                DebugMemoryAccessError::TranslateGuestAddress(_),
                            ))
                            | Err(ProcessDebugRequestError::Debug(DebugError::TranslateGva(_))) => {
                                DebugResponse::ErrorOccurred
                            }
                            Err(e) => return Err(HandleDebugError::ProcessRequest(e)),
                        },
                    };

                    self.send_dbg_msg(response)?;
                    if deny_continue {
                        self.send_dbg_msg(DebugResponse::VcpuStopped(1, VcpuStopReason::Crash))?;
                    }
                    if detach {
                        self.gdb_conn = None;
                        break;
                    }
                }
            }
            _ => {
                self.send_dbg_msg(DebugResponse::VcpuStopped(1, stop_reason))?;

                loop {
                    let req = match self.recv_dbg_msg() {
                        Ok(req) => req,
                        Err(_) => {
                            self.restore_all_sw_breakpoints(&mem_access);
                            let _ = self.vm.set_single_step(false);
                            let _ = self.vm.set_debug(false);
                            self.gdb_conn = None;
                            break;
                        }
                    };
                    let response = match self.process_dbg_request(req, &mem_access) {
                        Ok(response) => response,
                        Err(ProcessDebugRequestError::ReadMemory(
                            DebugMemoryAccessError::TranslateGuestAddress(_),
                        ))
                        | Err(ProcessDebugRequestError::Debug(DebugError::TranslateGva(_))) => {
                            DebugResponse::ErrorOccurred
                        }
                        Err(e) => return Err(HandleDebugError::ProcessRequest(e)),
                    };

                    let is_disable = matches!(response, DebugResponse::DisableDebug);
                    let cont = matches!(
                        response,
                        DebugResponse::Resume | DebugResponse::DisableDebug
                    );

                    if self.send_dbg_msg(response).is_err() {
                        self.restore_all_sw_breakpoints(&mem_access);
                        let _ = self.vm.set_single_step(false);
                        let _ = self.vm.set_debug(false);
                        self.gdb_conn = None;
                        break;
                    }
                    if is_disable {
                        self.gdb_conn = None;
                    }
                    if cont {
                        break;
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(gdb)]
pub(super) mod debug {
    use super::{HyperlightVm, RecvDbgMsgError, SendDbgMsgError, ThreadResumeAction};
    use crate::hypervisor::gdb::arch::{SW_BP, SW_BP_SIZE};
    use crate::hypervisor::gdb::{
        DebugError, DebugMemoryAccessError, DebugMemoryView, DebugMsg, DebugResponse,
    };
    use crate::hypervisor::virtual_machine::VmError;

    /// Errors that can occur during GDB debug request processing
    #[derive(Debug, thiserror::Error)]
    pub enum ProcessDebugRequestError {
        #[error("Debug is not enabled")]
        DebugNotEnabled,
        #[error("VM operation error: {0}")]
        Vm(#[from] VmError),
        #[error("Debug operation error: {0}")]
        Debug(#[from] DebugError),
        #[error("Address {0:#x} is not a software breakpoint")]
        SwBreakpointNotFound(u64),
        #[error("Invalid debugger thread id {0}")]
        InvalidThread(u32),
        #[error("Failed to read memory: {0}")]
        ReadMemory(#[from] DebugMemoryAccessError),
        #[error("Failed to write memory: {0}")]
        WriteMemory(DebugMemoryAccessError),
    }

    impl HyperlightVm {
        pub(crate) fn process_dbg_request(
            &mut self,
            req: DebugMsg,
            mem_access: &DebugMemoryView<'_>,
        ) -> std::result::Result<DebugResponse, ProcessDebugRequestError> {
            if self.gdb_conn.is_none() {
                return Err(ProcessDebugRequestError::DebugNotEnabled);
            }
            match req {
                DebugMsg::AddHwBreakpoint(addr) => Ok(DebugResponse::AddHwBreakpoint(
                    self.vm.add_hw_breakpoint(addr).is_ok(),
                )),
                DebugMsg::AddSwBreakpoint(addr) => Ok(DebugResponse::AddSwBreakpoint(
                    self.add_sw_breakpoint(addr, mem_access).is_ok(),
                )),
                DebugMsg::DisableDebug => {
                    self.restore_all_sw_breakpoints(mem_access);
                    self.vm.set_single_step(false)?;
                    self.vm.set_debug(false)?;
                    Ok(DebugResponse::DisableDebug)
                }
                DebugMsg::GetCodeSectionOffset => Ok(DebugResponse::GetCodeSectionOffset(
                    mem_access.code_section_offset(),
                )),
                DebugMsg::ListThreads => Ok(DebugResponse::ListThreads(vec![1])),
                DebugMsg::ReadAddr { tid, gva, len } => {
                    if tid != 1 {
                        return Ok(DebugResponse::ErrorOccurred);
                    }
                    let mut data = vec![0u8; len];
                    self.read_addrs(gva, &mut data, mem_access)?;
                    Ok(DebugResponse::ReadAddr(data))
                }
                DebugMsg::ReadRegisters { tid } => {
                    if tid != 1 {
                        return Ok(DebugResponse::ErrorOccurred);
                    }
                    let regs = self.vm.regs().map_err(VmError::Register)?;
                    let fpu = self.vm.fpu().map_err(VmError::Register)?;
                    Ok(DebugResponse::ReadRegisters(Box::new((regs, fpu))))
                }
                DebugMsg::RemoveHwBreakpoint(addr) => Ok(DebugResponse::RemoveHwBreakpoint(
                    self.vm.remove_hw_breakpoint(addr).is_ok(),
                )),
                DebugMsg::RemoveSwBreakpoint(addr) => Ok(DebugResponse::RemoveSwBreakpoint(
                    self.remove_sw_breakpoint(addr, mem_access).is_ok(),
                )),
                DebugMsg::Resume {
                    actions,
                    scheduler_lock,
                } => {
                    let action = actions
                        .iter()
                        .find(|(tid, _)| *tid == 1)
                        .map(|(_, a)| *a)
                        .or((!scheduler_lock).then_some(ThreadResumeAction::Continue));
                    let Some(action) = action else {
                        return Err(ProcessDebugRequestError::InvalidThread(0));
                    };
                    self.vm
                        .set_single_step(matches!(action, ThreadResumeAction::Step))?;
                    Ok(DebugResponse::Resume)
                }
                DebugMsg::WriteAddr { tid, gva, data } => {
                    if tid != 1 {
                        return Ok(DebugResponse::ErrorOccurred);
                    }
                    self.write_addrs(gva, &data, mem_access)?;
                    Ok(DebugResponse::WriteAddr)
                }
                DebugMsg::WriteRegisters {
                    tid,
                    regs: boxed_regs,
                } => {
                    if tid != 1 {
                        return Ok(DebugResponse::ErrorOccurred);
                    }
                    let (regs, fpu) = boxed_regs.as_ref();
                    self.vm.set_regs(regs).map_err(VmError::Register)?;
                    self.vm.set_fpu(fpu).map_err(VmError::Register)?;
                    Ok(DebugResponse::WriteRegisters)
                }
            }
        }

        pub(crate) fn recv_dbg_msg(&mut self) -> std::result::Result<DebugMsg, RecvDbgMsgError> {
            let gdb_conn = self
                .gdb_conn
                .as_mut()
                .ok_or(RecvDbgMsgError::DebugNotEnabled)?;
            Ok(gdb_conn.recv()?)
        }

        pub(crate) fn send_dbg_msg(
            &mut self,
            cmd: DebugResponse,
        ) -> std::result::Result<(), SendDbgMsgError> {
            let gdb_conn = self
                .gdb_conn
                .as_mut()
                .ok_or(SendDbgMsgError::DebugNotEnabled)?;
            Ok(gdb_conn.send(cmd)?)
        }

        fn read_addrs(
            &mut self,
            mut gva: u64,
            mut data: &mut [u8],
            mem_access: &DebugMemoryView<'_>,
        ) -> std::result::Result<(), ProcessDebugRequestError> {
            while !data.is_empty() {
                let gpa = self.vm.translate_gva(gva)?;
                let read_len = std::cmp::min(
                    data.len(),
                    page_size::get() - (gpa as usize & (page_size::get() - 1)),
                );
                mem_access.read(&mut data[..read_len], gpa)?;
                data = &mut data[read_len..];
                gva += read_len as u64;
            }
            Ok(())
        }

        fn write_addrs(
            &mut self,
            mut gva: u64,
            mut data: &[u8],
            mem_access: &DebugMemoryView<'_>,
        ) -> std::result::Result<(), ProcessDebugRequestError> {
            while !data.is_empty() {
                let gpa = self.vm.translate_gva(gva)?;
                let write_len = std::cmp::min(
                    data.len(),
                    page_size::get() - (gpa as usize & (page_size::get() - 1)),
                );
                mem_access
                    .write(&data[..write_len], gpa)
                    .map_err(ProcessDebugRequestError::WriteMemory)?;
                data = &data[write_len..];
                gva += write_len as u64;
            }
            Ok(())
        }

        fn add_sw_breakpoint(
            &mut self,
            gva: u64,
            mem_access: &DebugMemoryView<'_>,
        ) -> std::result::Result<(), ProcessDebugRequestError> {
            if self.sw_breakpoints.contains_key(&gva) {
                return Ok(());
            }
            let mut save_data = [0u8; SW_BP_SIZE];
            self.read_addrs(gva, &mut save_data[..], mem_access)?;
            self.write_addrs(gva, &SW_BP, mem_access)?;
            self.sw_breakpoints.insert(gva, save_data);
            Ok(())
        }

        pub(super) fn restore_all_sw_breakpoints(&mut self, mem_access: &DebugMemoryView<'_>) {
            let entries: Vec<(u64, [u8; SW_BP_SIZE])> = self.sw_breakpoints.drain().collect();
            for (gva, saved) in entries {
                let _ = self.write_addrs(gva, &saved, mem_access);
            }
        }

        fn remove_sw_breakpoint(
            &mut self,
            gva: u64,
            mem_access: &DebugMemoryView<'_>,
        ) -> std::result::Result<(), ProcessDebugRequestError> {
            if let Some(saved_data) = self.sw_breakpoints.remove(&gva) {
                self.write_addrs(gva, &saved_data, mem_access)?;
                Ok(())
            } else {
                Err(ProcessDebugRequestError::SwBreakpointNotFound(gva))
            }
        }
    }
}

impl Drop for HyperlightVm {
    fn drop(&mut self) {
        self.user_scratch_slot.mark_dropped();
        self.interrupt_handle.set_dropped();
    }
}

/// The vCPU tried to access the given addr
enum MemoryAccess {
    /// The accessed region has the given flags
    AccessViolation(MemoryRegionFlags),
}

/// Determines if a known memory access violation occurred at the given address with the given action type.
/// Returns Some(reason) if violation reason could be determined, or None if violation occurred but in unmapped region.
fn get_memory_access_violation<'a>(
    gpa: usize,
    tried: MemoryRegionFlags,
    mut mem_regions: impl Iterator<Item = &'a MemoryRegion>,
) -> Option<MemoryAccess> {
    let region = mem_regions.find(|region| region.guest_region.contains(&gpa))?;
    if !region.flags.contains(tried) {
        return Some(MemoryAccess::AccessViolation(region.flags));
    }
    // gpa is in `region`, and region allows the tried access, but we got here anyway.
    // Treat as a generic access violation for now, unsure if this is reachable.
    None
}
