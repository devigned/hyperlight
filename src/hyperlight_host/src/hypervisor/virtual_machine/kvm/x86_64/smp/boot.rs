// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::{OutBAction, VmAction};
use kvm_bindings::kvm_regs;
use kvm_ioctls::{Kvm, VcpuExit, VcpuFd};

use super::image::{Image, Initrd, Privatization};
use super::{Cpu, Partition, Worker};
use crate::hypervisor::epoch::ParkExit;
use crate::hypervisor::{InterruptHandle, InterruptHandleInternal, InterruptHandleStateMachine};
use crate::mem::shared_mem::{ExclusiveSharedMemory, FrozenScratch, HostSharedMemory};
#[cfg(test)]
use crate::mem::shared_mem::{GuestSharedMemory, SharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::{Result, new_error};

#[cfg(test)]
mod rampark;
#[cfg(test)]
pub(super) use rampark::ParkFixture;

enum Action {
    Continue,
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

#[cfg(test)]
mod frozen_native;
#[cfg(test)]
pub(super) use frozen_native::{StepId, StockGraphHost};

fn pending_events(events: &kvm_bindings::kvm_vcpu_events) -> bool {
    [
        events.exception.injected,
        events.exception.pending,
        events.interrupt.injected,
        events.interrupt.shadow,
        events.nmi.injected,
        events.nmi.pending,
        events.nmi.masked,
        events.smi.smm,
        events.smi.pending,
        events.smi.smm_inside_nmi,
        events.smi.latched_init,
        events.triple_fault.pending,
    ]
    .into_iter()
    .any(|flag| flag != 0)
}

fn pending_lapic(lapic: &kvm_bindings::kvm_lapic_state) -> bool {
    // xAPIC ISR and IRR each occupy eight 32-bit words at 16-byte strides.
    [0x100, 0x200].into_iter().any(|base| {
        (0..8).any(|word| {
            let offset = base + 16 * word;
            lapic.regs[offset..offset + 4] != [0; 4]
        })
    }) || lapic.regs[0x380..0x384] != [0; 4]
}

struct WorkerCompletion<'a>(&'a mpsc::Sender<Result<kvm_regs>>);

impl Drop for WorkerCompletion<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // Wake the coordinator before the scope joins the remaining vCPUs.
            let _ = self.0.send(Err(new_error!("SMP worker panicked")));
        }
    }
}

fn port_value(port: u16, bytes: &[u8]) -> Result<u32> {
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

struct Boot<'a> {
    image: &'a Image,
    epoch: &'a super::Epoch,
    kicks: &'a super::Kicks,
    vm: &'a kvm_ioctls::VmFd,
    registry: &'a FunctionRegistry,
    startup: bool,
    online: AtomicU8,
    ipi_slots: Vec<parking_lot::Mutex<[Option<Instant>; 256]>>,
    deadline: Instant,
}

impl Boot<'_> {
    fn step(&self, cpu: &mut Cpu<'_>, worker: &mut Worker<'_, &mut G2hConsumer>) -> Result<Action> {
        let id = usize::from(cpu.id);
        let control = cpu.scratch.clone();
        let layout = &self.image.layout;
        let arena = layout.get_transport_arena();
        let count = arena.num_vcpus();
        let access = || {
            self.epoch
                .pause_for_copy(self.deadline, |mask| self.kicks.send(mask))
        };
        let offset = |addr: Option<u64>| -> Result<usize> {
            Ok(usize::try_from(
                addr.and_then(|a| a.checked_sub(layout.get_pt_base_gpa()))
                    .ok_or_else(|| new_error!("invalid SMP control address"))?,
            )?)
        };
        worker.check_cpu(cpu.epoch, id)?;
        let result = worker.cycle(
            || -> Result<_> {
                cpu.scratch.with_partition_run(|| {
                    cpu.kicks.require_unblocked()?;
                    // SAFETY: The guard removes this worker's pthread ID before it exits.
                    *cpu.target.lock() = Some(unsafe { libc::pthread_self() } as usize);
                    let _registered = super::Registered(cpu.target);
                    let (port, value) =
                        match cpu.fd.run().map_err(crate::HyperlightError::VmmSysError)? {
                            #[cfg(test)]
                            VcpuExit::IoOut(port, bytes)
                                if port == OutBAction::Abort as u16
                                    && self.image.boot_plan.is_some() =>
                            {
                                (
                                    port,
                                    u32::from_le_bytes(bytes.try_into().map_err(|_| {
                                        new_error!("profile Abort requires a single dword")
                                    })?),
                                )
                            }
                            VcpuExit::IoOut(port, bytes) => (port, port_value(port, bytes)?),
                            exit => return Err(new_error!("unexpected SMP exit: {exit:?}")),
                        };
                    // SAFETY: IoOut selects kvm_run.io. Only this worker owns the fd.
                    let io = unsafe { cpu.fd.get_kvm_run().__bindgen_anon_1.io };
                    if io.size != 4 || io.count != 1 {
                        return Err(new_error!("SMP port {port} requires a single dword"));
                    }
                    #[cfg(test)]
                    if port == OutBAction::Abort as u16 {
                        return Err(super::pt_boot::abort(id, value));
                    }
                    Ok((port, value))
                })?
            },
            |exit, queue| {
                let (port, value) = exit?;
                if port == OutBAction::VirtqNotify as u16 && value == 0 {
                    crate::sandbox::outb::handle_g2h(
                        queue,
                        layout.get_g2h_queue_dims(),
                        self.registry,
                        || {
                            access().map_err(|e| {
                                crate::sandbox::outb::HandleOutbError::ReadHostFunctionCall(
                                    e.to_string(),
                                )
                            })
                        },
                    )
                    .map_err(|e| new_error!("SMP G2H: {e}"))?;
                    return Ok(Action::Continue);
                }
                if port == VmAction::Halt as u16 && id == 0 && (self.startup || value == 0) {
                    // RAX also carries the dispatch address at the startup halt.
                    return Ok(Action::Halt);
                }
                if port == VmAction::StartVcpu as u16
                    && id == 0
                    && value > 0
                    && value < count as u32
                {
                    let target = value as usize;
                    let _guard = access()?;
                    return Ok(Action::Start(
                        target,
                        control.read(offset(arena.start_block_addr(target))?)?,
                    ));
                }
                if port == VmAction::ParkVcpu as u16 && id != 0 && value == 0 {
                    let _guard = access()?;
                    let ns = control.read::<u64>(
                        offset(arena.ipi_control_addr(id))?
                            + std::mem::offset_of!(
                                hyperlight_common::layout::VcpuIpiControl,
                                park_deadline_ns
                            ),
                    )?;
                    return Ok(Action::Park(if ns == 0 {
                        None
                    } else {
                        Some(
                            Instant::now()
                                .checked_add(Duration::from_nanos(ns))
                                .ok_or_else(|| new_error!("AP park deadline overflows"))?,
                        )
                    }));
                }
                if port == VmAction::SendIpi as u16 {
                    let target = value & 0xffff;
                    let online = self.online.load(Ordering::Acquire);
                    let mask = if target == 0xffff {
                        let _guard = access()?;
                        control.read::<u64>(offset(arena.ipi_control_addr(id))?)? as u8 & online
                    } else if target < count as u32 && online & (1 << target) != 0 {
                        1 << target
                    } else {
                        return Err(new_error!("IPI target {target} is offline"));
                    };
                    if !(32..=255).contains(&(value >> 16)) {
                        return Err(new_error!("invalid IPI vector"));
                    }
                    for target in 0..count {
                        if mask & (1 << target) != 0 {
                            // Space repeated sends without dropping an interrupt after EOI.
                            let due = {
                                let mut slots = self.ipi_slots[target].lock();
                                let slot = &mut slots[(value >> 16) as usize];
                                let now = Instant::now();
                                let due = slot.unwrap_or(now).max(now);
                                if due >= self.deadline {
                                    return Err(new_error!("SMP IPI deadline expired"));
                                }
                                *slot = Some(due + Duration::from_micros(50));
                                due
                            };
                            let delay = due.saturating_duration_since(Instant::now());
                            if !delay.is_zero() {
                                std::thread::sleep(delay);
                            }
                            Partition::send_ipi(
                                self.vm,
                                self.epoch,
                                count,
                                (value & 0xffff_0000) | target as u32,
                            )?;
                        }
                    }
                    return Ok(Action::Continue);
                }
                Err(new_error!("unexpected SMP port {port} on vCPU {id}"))
            },
        )?;
        if matches!(&result, Err(crate::HyperlightError::VmmSysError(e)) if e.errno() == libc::EINTR)
        {
            return Ok(Action::Continue);
        }
        result
    }

    fn run_ap(
        &self,
        cpu: &mut Cpu<'_>,
        mut worker: Worker<'_, &mut G2hConsumer>,
        ap: &mut Ap,
    ) -> Result<()> {
        #[cfg(test)]
        let mut saw_park_out = false;
        loop {
            if let Some((deadline, retired)) = &mut ap.park {
                if !*retired {
                    cpu.retire_io(&mut worker)?;
                    *retired = true;
                    #[cfg(test)]
                    {
                        ap.same_worker_retirement = saw_park_out;
                    }
                }
                if worker.wait_parked(*deadline)? == ParkExit::Closed {
                    return Ok(());
                }
                let mut current = cpu
                    .fd
                    .get_regs()
                    .map_err(|e| new_error!("read parked registers: {e}"))?;
                current.rip = ap.resume;
                current.rsp = ap.stack;
                current.rdi = u64::from(cpu.id);
                current.rsi = ap.argument;
                #[cfg(test)]
                if let Some(p) = &self.image.boot_plan {
                    p.check_mode(&cpu.fd)?;
                    current.rflags &= !(1 << 9);
                }
                cpu.fd
                    .set_regs(&current)
                    .map_err(|e| new_error!("set resume registers: {e}"))?;
                ap.park = None;
            }
            match self.step(cpu, &mut worker)? {
                Action::Continue => {}
                Action::Park(deadline) => {
                    #[cfg(test)]
                    {
                        saw_park_out = true;
                        ap.same_worker_retirement = false;
                    }
                    #[cfg(test)]
                    if self.image.boot_plan.is_some() {
                        ap.profile_parks.0 += 1;
                        ap.profile_parks.1 += usize::from(deadline.is_some());
                    }
                    ap.park = Some((deadline, false));
                }
                _ => return Err(new_error!("unexpected BSP action on AP")),
            }
        }
    }
}

impl Image {
    /// Boot one fresh private partition. All worker threads join before the
    /// scratch reservation or any writable ELF backing is released.
    #[cfg_attr(
        all(test, feature = "private-smp-receipt"),
        expect(
            clippy::too_many_arguments,
            reason = "only tests also pass a fixed runtime backing"
        )
    )]
    fn prepare_with_scratch(
        &self,
        kvm: &Kvm,
        cfg: &SandboxConfiguration,
        reuse: Option<super::image::Backing>,
        initrd: Option<&Initrd>,
        #[cfg(feature = "private-smp-receipt")] armed: bool,
        #[cfg(test)] runtime: Option<GuestSharedMemory>,
        initialize: impl FnOnce(&mut ExclusiveSharedMemory) -> Result<()>,
    ) -> Result<Machine> {
        #[cfg(test)]
        if self.runtime_slot.is_some() != runtime.is_some()
            || self
                .runtime_slot
                .zip(runtime.as_ref())
                .is_some_and(|(slot, ram)| {
                    ram.mem_size() != slot.bytes
                        || !ram
                            .base_addr()
                            .is_multiple_of(hyperlight_common::vmem::PAGE_SIZE)
                        || initrd.is_none() != self.native_allocator_slot().is_some()
                })
        {
            return Err(new_error!("missing or incompatible fixed runtime backing"));
        }
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let mut scratch = ExclusiveSharedMemory::new(size)?;
        self.initialize_scratch(&mut scratch)?;
        initialize(&mut scratch)?;
        let host = scratch.build().0;
        let token = host.acquire_scratch_lease()?;
        #[cfg(not(test))]
        let queues = bind_smp_queues(&self.layout, &host, token)?;
        #[cfg(test)]
        let (queues, fixed_windows) = if let Some(ranges) = self.fixed_windows() {
            let (queues, windows) = crate::mem::virtq::bind_smp_queues_with_windows(
                &self.layout,
                &host,
                token,
                ranges,
            )?;
            (queues, Some(windows))
        } else {
            (bind_smp_queues(&self.layout, &host, token)?, None)
        };
        let (queues, h2g, control, mailbox) = queues;
        let gpa = scratch_base_gpa(size);
        #[cfg(test)]
        if let Some(p) = &self.boot_plan {
            let s = p.slot(0);
            if s.gpa != gpa || s.bytes != size as u64 || s.readonly {
                return Err(new_error!(
                    "scratch backing differs from pinned profile slot"
                ));
            }
        }
        let partition = Partition::new(kvm, count, control, gpa, cfg)?;
        #[cfg(test)]
        let start = Instant::now();
        let partition = self.attach(partition, reuse, initrd)?;
        #[cfg(test)]
        let partition = if let (Some(slot), Some(ram)) = (self.runtime_slot, runtime) {
            let mut partition = partition;
            let ram = partition.runtime.insert(ram);
            let region = kvm_bindings::kvm_userspace_memory_region {
                slot: slot.id,
                flags: kvm_bindings::KVM_MEM_LOG_DIRTY_PAGES,
                guest_phys_addr: slot.gpa,
                memory_size: ram.mem_size() as u64,
                userspace_addr: ram.base_addr() as u64,
            };
            // SAFETY: The private partition owns the sole handle past VM teardown.
            // The checked fixture slot has no host window and permits only guest writes.
            unsafe { partition.vm.set_user_memory_region(region) }
                .map_err(|e| new_error!("map fixed runtime RAM: {e}"))?;
            partition
        } else {
            partition
        };
        #[cfg(test)]
        RESET.set(RESET.get() + start.elapsed());
        #[cfg(feature = "private-smp-receipt")]
        let mut created = armed
            .then(|| {
                crate::private_receipt::Created::new(
                    u8::try_from(count).map_err(|_| new_error!("unsupported private KVM count"))?,
                )
            })
            .transpose()?;
        let cpus = queues
            .into_iter()
            .enumerate()
            .map(|(i, queue)| {
                let cpu = partition.cpu(i as u8)?;
                #[cfg(feature = "private-smp-receipt")]
                if let Some(created) = &mut created {
                    created.record(cpu.id)?;
                }
                Ok((cpu.fd, queue, None))
            })
            .collect::<Result<_>>()?;
        Ok(Machine {
            #[cfg(feature = "private-smp-receipt")]
            receipt: created
                .map(|ids| {
                    ids.commit(
                        self.elf_sha256,
                        self.elf_len,
                        initrd.and_then(|i| i.mapped_len(partition.initrd.as_ref())),
                    )
                })
                .transpose()?,
            #[cfg(test)]
            fixed_windows,
            cpus,
            mailbox,
            partition,
            host,
            h2g,
            wakes: 0,
            next_cid: 1,
            dispatch: None,
            bsp_controls: None,
        })
    }
}

struct Ap {
    #[cfg(test)]
    same_worker_retirement: bool,
    #[cfg(test)]
    profile_parks: (usize, usize),
    reset_controls: Option<[u8; 32]>,
    resume: u64,
    stack: u64,
    argument: u64,
    park: Option<(Option<Instant>, bool)>,
}

struct Machine {
    #[cfg(feature = "private-smp-receipt")]
    receipt: Option<crate::private_receipt::Ledger>,
    #[cfg(test)]
    fixed_windows: Option<[HostSharedMemory; 2]>,
    // Close vCPU fds before releasing the VM and its memory slots.
    cpus: Vec<(VcpuFd, G2hConsumer, Option<Ap>)>,
    mailbox: HostSharedMemory,
    partition: Partition,
    host: HostSharedMemory,
    h2g: H2gConsumer,
    wakes: u8,
    next_cid: u32,
    dispatch: Option<(u64, u64)>,
    bsp_controls: Option<[u8; 32]>,
}

impl Machine {
    #[cfg(test)]
    fn register_tsc_clock(&self, funcs: &mut crate::HostFunctions) -> Result<()> {
        let khz = self.cpus[0]
            .0
            .get_tsc_khz()
            .map_err(|e| new_error!("read BSP TSC frequency: {e}"))?;
        if khz == 0 {
            return Err(new_error!("BSP TSC frequency is zero"));
        }
        funcs.register_concurrent_host_function("GetTscHz", move || Ok(u64::from(khz) * 1000))
    }

    fn freeze_scratch(&self) -> Result<FrozenScratch> {
        if self
            .partition
            .kicks
            .targets
            .iter()
            .any(|target| target.lock().is_some())
        {
            return Err(new_error!("checkpoint retains a signal target"));
        }
        Ok(self.host.freeze_partition(&self.partition.scratch)?)
    }

    /// Return the stopped VM with sole access to scratch. KVM dirty logs
    /// remain available until the caller drops the partition.
    #[cfg(test)]
    fn drain_for_checkpoint(
        self,
    ) -> Result<(
        Partition,
        HostSharedMemory,
        crate::mem::shared_mem::ScratchLeaseToken,
    )> {
        let Self {
            #[cfg(test)]
            fixed_windows,
            mut partition,
            host,
            cpus,
            h2g,
            mailbox,
            ..
        } = self;
        drop((cpus, h2g, mailbox));
        #[cfg(test)]
        drop(fixed_windows);
        partition.scratch = host.clone();
        let token = partition.epoch.drain()?;
        if !token.guards(&host)
            || partition
                .kicks
                .targets
                .iter()
                .any(|slot| slot.lock().is_some())
        {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "partition retains a worker or mismatched scratch lease",
            });
        }
        Ok((partition, host, token))
    }

    /// Close every vCPU and the VM, keeping the image memory.
    fn into_backing(self) -> Option<super::image::Backing> {
        let Self {
            cpus, partition, ..
        } = self;
        drop(cpus);
        partition.into_backing()
    }
}

#[derive(Debug)]
struct Interrupt {
    state: InterruptHandleStateMachine,
    slot: parking_lot::Mutex<Slot>,
}

#[derive(Debug)]
enum Slot {
    Idle,
    Preparing,
    Active(std::sync::Weak<super::Epoch>, std::sync::Weak<super::Kicks>),
    Cancelled,
    Dropped,
}

struct Operation<'a>(&'a Interrupt);

impl Drop for Operation<'_> {
    fn drop(&mut self) {
        *self.0.slot.lock() = Slot::Idle;
    }
}

impl Interrupt {
    fn new() -> Self {
        Self {
            state: InterruptHandleStateMachine::new(),
            slot: parking_lot::Mutex::new(Slot::Idle),
        }
    }

    fn operation<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        *self.slot.lock() = Slot::Preparing;
        let _operation = Operation(self);
        let result = f();
        let slot = std::mem::replace(&mut *self.slot.lock(), Slot::Idle);
        if matches!(slot, Slot::Cancelled) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        result
    }

    fn activate(&self, partition: &Partition) -> Result<()> {
        let mut slot = self.slot.lock();
        if matches!(*slot, Slot::Cancelled) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if !matches!(*slot, Slot::Preparing) {
            return Err(new_error!("SMP operation is not preparing"));
        }
        *slot = Slot::Active(
            std::sync::Arc::downgrade(&partition.epoch),
            std::sync::Arc::downgrade(&partition.kicks),
        );
        Ok(())
    }
}

impl InterruptHandleInternal for Interrupt {
    fn state(&self) -> &InterruptHandleStateMachine {
        &self.state
    }
    fn common_kill(&self) -> bool {
        let (epoch, kicks) = {
            let mut slot = self.slot.lock();
            match &*slot {
                Slot::Preparing => {
                    *slot = Slot::Cancelled;
                    return true;
                }
                Slot::Active(epoch, kicks) => {
                    let (Some(epoch), Some(kicks)) = (epoch.upgrade(), kicks.upgrade()) else {
                        return false;
                    };
                    if !epoch.kill_active() {
                        return false;
                    }
                    *slot = Slot::Cancelled;
                    (epoch, kicks)
                }
                _ => return false,
            }
        };
        match epoch.cancel_runs(Instant::now() + Duration::from_secs(2), |m| kicks.send(m)) {
            Ok(()) => true,
            Err(error) => {
                tracing::error!(%error, "SMP cancellation failed");
                false
            }
        }
    }
}

impl InterruptHandle for Interrupt {
    fn dropped(&self) -> bool {
        matches!(*self.slot.lock(), Slot::Dropped)
    }
}

impl Machine {
    fn run(
        &mut self,
        image: &Image,
        kvm: &Kvm,
        registry: &FunctionRegistry,
        interrupt: &Interrupt,
        deadline: Instant,
        #[cfg(test)] wait_for_park: bool,
    ) -> Result<kvm_regs> {
        let partition = &mut self.partition;
        partition.epoch = std::sync::Arc::new(super::Epoch::new(partition.count, &self.host)?);
        #[cfg(feature = "private-smp-receipt")]
        if let Some(r) = &mut self.receipt {
            r.begin();
        }
        interrupt.activate(partition)?;
        let epoch = partition.epoch.clone();
        let mut online = 1u8;
        for (i, (_, _, ap)) in self.cpus.iter().enumerate().skip(1) {
            if ap.is_some() {
                online |= 1 << i;
                if self.wakes & (1 << i) != 0 {
                    epoch.wake(i)?;
                }
            }
        }
        let boot = Boot {
            epoch: &epoch,
            kicks: &partition.kicks,
            vm: &partition.vm,
            registry,
            startup: self.dispatch.is_none(),
            image,
            online: AtomicU8::new(online),
            ipi_slots: (0..partition.count)
                .map(|_| parking_lot::Mutex::new([None; 256]))
                .collect(),
            deadline,
        };
        let boot = &boot;
        let root = image.layout.get_pt_base_gpa();
        #[cfg(test)]
        let root = image.boot_plan.as_ref().map_or(root, |p| p.root());
        let mut cpus = std::mem::take(&mut self.cpus)
            .into_iter()
            .enumerate()
            .map(|(id, (fd, queue, ap))| (partition.bind(id as u8, fd), queue, ap))
            .collect::<Vec<_>>();
        let ((bsp, queue, _), aps) = cpus
            .split_first_mut()
            .ok_or_else(|| new_error!("missing BSP"))?;
        if let Some((rip, rsp)) = self.dispatch {
            #[cfg(test)]
            if let Some(p) = &image.boot_plan {
                p.check_mode(&bsp.fd)?;
                if (rip, rsp) != p.bsp(true) {
                    return Err(new_error!("profile dispatch tuple mismatch"));
                }
            }
            bsp.fd
                .set_regs(&kvm_regs {
                    rip,
                    rsp,
                    rflags: 2,
                    ..Default::default()
                })
                .map_err(|e| new_error!("set BSP dispatch registers: {e}"))?;
        } else {
            let entry = (
                image.entry,
                SCRATCH_TOP_GVA as u64 + 1 - SCRATCH_TOP_EXN_STACK_OFFSET - 8,
            );
            #[cfg(test)]
            let entry = image.boot_plan.as_ref().map_or(entry, |p| p.bsp(false));
            bsp.boot_long_mode(
                kvm,
                root,
                kvm_regs {
                    rip: entry.0,
                    rsp: entry.1,
                    rdi: rand::random(),
                    rsi: page_size::get() as u64,
                    rflags: 2,
                    ..Default::default()
                },
                0,
                image.cpl0_syscall_entry,
            )?;
            #[cfg(test)]
            if let Some(p) = &image.boot_plan {
                p.check_mode(&bsp.fd)?;
            }
            if image.snapshot_resume {
                self.bsp_controls = Some(SmpSandbox::fresh_controls(&bsp.fd)?);
            }
        }
        let mut worker = epoch.admit(0, queue)?;
        let (out, done) = mpsc::channel();
        let mut aps: Vec<_> = aps.iter_mut().map(Some).collect();
        let result = std::thread::scope(|scope| {
            scope.spawn(move || {
                let _completion = WorkerCompletion(&out);
                let result = (|| {
                    let mut launch = |id: usize, start: Option<[u64; 8]>| -> Result<()> {
                        let (cpu, queue, ap) = aps
                            .get_mut(id - 1)
                            .and_then(Option::take)
                            .ok_or_else(|| new_error!("AP {id} already started"))?;
                        if let Some(block) = start {
                            let (regs, gs, resume) = image.ap_registers(id as u8, block)?;
                            cpu.boot_long_mode(kvm, root, regs, gs, image.cpl0_syscall_entry)?;
                            #[cfg(test)]
                            if let Some(p) = &image.boot_plan {
                                p.check_mode(&cpu.fd)?;
                            }
                            *ap = Some(Ap {
                                #[cfg(test)]
                                same_worker_retirement: false,
                                #[cfg(test)]
                                profile_parks: (0, 0),
                                reset_controls: image
                                    .snapshot_resume
                                    .then(|| SmpSandbox::fresh_controls(&cpu.fd))
                                    .transpose()?,
                                resume,
                                stack: regs.rsp,
                                argument: regs.rsi,
                                park: None,
                            });
                        }
                        let ap = ap
                            .as_mut()
                            .ok_or_else(|| new_error!("AP {id} not initialized"))?;
                        let worker = boot.epoch.admit(id, queue)?;
                        boot.online.fetch_or(1 << id, Ordering::Release);
                        let out = out.clone();
                        scope.spawn(move || {
                            let _completion = WorkerCompletion(&out);
                            match boot.run_ap(cpu, worker, ap) {
                                Ok(()) | Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                                }
                                Err(e) => {
                                    let _ = out.send(Err(e));
                                }
                            }
                        });
                        Ok(())
                    };
                    for id in 1..boot.image.layout.get_transport_arena().num_vcpus() {
                        if online & (1 << id) != 0 {
                            launch(id, None)?;
                        }
                    }
                    loop {
                        match boot.step(bsp, &mut worker)? {
                            Action::Halt => {
                                #[cfg(test)]
                                if wait_for_park {
                                    boot.epoch.wait_for_parked_aps(
                                        boot.online.load(Ordering::Acquire) & !1,
                                        deadline,
                                    )?;
                                }
                                bsp.retire_io(&mut worker)?;
                                break bsp
                                    .fd
                                    .get_regs()
                                    .map_err(|e| new_error!("read BSP registers: {e}"));
                            }

                            Action::Continue => {}
                            Action::Start(id, block) => launch(id, Some(block))?,
                            Action::Park(_) => break Err(new_error!("BSP cannot park")),
                        }
                    }
                })();
                let _ = out.send(result);
            });
            let result = done
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|e| new_error!("SMP boot did not finish: {e}"));
            let stop = Instant::now() + Duration::from_secs(2);
            if matches!(result, Ok(Ok(_))) {
                epoch.finish_runs(stop, |mask| boot.kicks.send(mask))?;
            } else {
                epoch.cancel_runs(stop, |mask| boot.kicks.send(mask))?;
            }
            result?
        });
        self.wakes = epoch.wait_idle();
        #[cfg(feature = "private-smp-receipt")]
        if let Some(r) = &mut self.receipt {
            r.joined_idle();
        }
        self.cpus = cpus
            .into_iter()
            .map(|(cpu, queue, ap)| (cpu.fd, queue, ap))
            .collect();
        if epoch.killed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let regs = result?;
        for late in done {
            late?;
        }
        Ok(regs)
    }
}

pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: std::sync::Arc<FunctionRegistry>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    #[cfg(test)]
    profile_attempted: bool,
    generation: u64,
    fresh: Option<(std::sync::Arc<Image>, SandboxConfiguration)>,
    machine: Option<Machine>,
    kvm: Kvm,
    image: std::sync::Arc<Image>,
    cfg: SandboxConfiguration,
    interrupt: std::sync::Arc<Interrupt>,
}

pub(super) struct ReferenceSnapshot {
    host_functions:
        hyperlight_common::flatbuffer_wrappers::host_function_details::HostFunctionDetails,
    origin: std::sync::Weak<Image>,
    image: std::sync::Arc<Image>,
    state: crate::sandbox::snapshot::smp::PartitionConfig,
}

impl ReferenceSnapshot {
    pub(super) fn save(
        self,
        path: &std::path::Path,
    ) -> Result<crate::sandbox::snapshot::OciDigest> {
        use crate::sandbox::snapshot::smp_file::{Config, write};
        let config = Config::new(
            self.state,
            &self.image.layout,
            self.image.elf_sha256,
            &self.host_functions,
        );
        write(
            path,
            &config,
            self.image.checkpoint_bytes(),
            self.image.format(),
        )
    }
}

impl SmpSandbox {
    fn fresh_controls(fd: &VcpuFd) -> Result<[u8; 32]> {
        let lapic = fd
            .get_lapic()
            .map_err(|e| new_error!("read fresh LAPIC: {e}"))?;
        Self::reset_controls(fd, &lapic)
    }

    /// State that must match the fresh destination. Guest FPU/XSAVE and GP
    /// registers are transient at fixed re-entry and are never read here.
    fn reset_controls(fd: &VcpuFd, lapic: &kvm_bindings::kvm_lapic_state) -> Result<[u8; 32]> {
        use kvm_bindings::{Msrs, kvm_msr_entry};
        use sha2::{Digest, Sha256};

        use crate::hypervisor::regs::{MSR_CSTAR, MSR_LSTAR, MSR_PAT, MSR_SFMASK, MSR_STAR};
        let mut hash = Sha256::new();
        // Each xAPIC register occupies the low word of a 16-byte slot.
        for word in lapic.regs.as_chunks::<16>().0 {
            hash.update([word[0] as u8, word[1] as u8, word[2] as u8, word[3] as u8]);
        }
        let debug = fd
            .get_debug_regs()
            .map_err(|e| new_error!("read debug reset controls: {e}"))?;
        for value in debug.db.into_iter().chain([debug.dr6, debug.dr7]) {
            hash.update(value.to_le_bytes());
        }
        let entries =
            [MSR_PAT, MSR_STAR, MSR_LSTAR, MSR_CSTAR, MSR_SFMASK].map(|index| kvm_msr_entry {
                index,
                ..Default::default()
            });
        let mut msrs = Msrs::from_entries(&entries)
            .map_err(|e| new_error!("build reset control request: {e}"))?;
        if fd
            .get_msrs(&mut msrs)
            .map_err(|e| new_error!("read reset control MSRs: {e}"))?
            != entries.len()
        {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "incomplete reset control MSRs",
            });
        }
        for entry in msrs.as_slice() {
            hash.update(entry.data.to_le_bytes());
        }
        Ok(hash.finalize().into())
    }

    fn cpuid_digest(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for e in Cpu::topology(&self.kvm, 0, self.cfg.get_num_vcpus())?.as_slice() {
            for field in [e.function, e.index, e.flags, e.eax, e.ebx, e.ecx, e.edx] {
                hash.update(field.to_le_bytes());
            }
        }
        Ok(hash.finalize().into())
    }
    pub(crate) fn capture_to_disk(
        &mut self,
        path: &std::path::Path,
        size: Option<usize>,
        finder: Option<&crate::sandbox::PtRootFinder>,
    ) -> Result<crate::sandbox::snapshot::OciDigest> {
        self.check_guest_resume()?;
        self.capture_reference_with_roots(
            size.unwrap_or(self.image.layout.get_scratch_size()),
            finder,
        )?
        .save(path)
    }

    pub(crate) fn restore_from_disk(
        &mut self,
        path: &std::path::Path,
        trusted_digest: crate::sandbox::snapshot::OciDigest,
    ) -> Result<()> {
        self.check_guest_resume()?;
        let snapshot = self.load_reference(path, trusted_digest)?;
        self.restore_reference(&snapshot)
    }

    pub(super) fn load_reference(
        &self,
        path: &std::path::Path,
        pin: crate::sandbox::snapshot::OciDigest,
    ) -> Result<ReferenceSnapshot> {
        use crate::sandbox::snapshot::smp::VcpuConfig;
        use crate::sandbox::snapshot::smp_file;

        self.check_reference_resume()?;
        let original = self.fresh.as_ref().map_or(&self.image, |(image, _)| image);
        #[cfg(test)]
        if original.runtime_slot.is_some() {
            return Err(new_error!("runtime RAM is not a checkpoint layer"));
        }
        let (mut cfg, bytes) = smp_file::read(
            path,
            pin,
            original.elf_sha256,
            &original.layout,
            original.checkpoint_bytes().len(),
            original.format(),
        )?;
        let invalid = |reason| crate::HyperlightError::InvalidSmpSnapshot { reason };
        let host_functions = cfg.take_host_functions();
        let state = cfg.cpus;
        #[cfg(test)]
        if matches!(
            original.format(),
            crate::sandbox::snapshot::smp_file::Format::Fixed(_)
        ) && state.root_count != 1
        {
            return Err(invalid("fixed archive requires one canonical root"));
        }
        if state.cpuid_sha256 != self.cpuid_digest()? {
            return Err(invalid("incompatible destination CPUID"));
        }
        let mut boundaries = Vec::with_capacity(state.vcpus.len());
        for (index, cpu) in state.vcpus.iter().enumerate() {
            let VcpuConfig::OnlineParked {
                argument,
                sregs,
                kernel_gs_base,
                ..
            } = cpu
            else {
                boundaries.push(None);
                continue;
            };
            if *argument != 0 && (index == 0 || !original.contains(*argument, false, false)) {
                return Err(invalid("invalid resume argument"));
            }
            let (entry, stack) = original.resume_boundary(index)?;
            boundaries.push(Some((entry, stack, *argument)));
            original.check_resume_registers(sregs)?;
            original.check_kernel_gs_base(*kernel_gs_base)?;
        }
        state.validate(self.cfg.get_num_vcpus() as usize, |id| boundaries[id])?;
        let image = std::sync::Arc::new(original.with_checkpoint_bytes(
            &bytes,
            cfg.scratch_size,
            state.root_count,
        )?);
        Ok(ReferenceSnapshot {
            origin: std::sync::Arc::downgrade(original),
            host_functions,
            image,
            state,
        })
    }
    /// Return a checkpoint with the live sandbox bound to its rebuilt roots.
    #[cfg(test)]
    pub(super) fn capture_reference(&mut self, size: usize) -> Result<ReferenceSnapshot> {
        self.capture_reference_with_roots(size, None)
    }

    pub(super) fn capture_reference_with_roots(
        &mut self,
        size: usize,
        finder: Option<&crate::sandbox::PtRootFinder>,
    ) -> Result<ReferenceSnapshot> {
        self.preflight_checkpoint(
            size,
            finder,
            #[cfg(test)]
            || Ok(()),
        )
    }

    fn preflight_checkpoint(
        &mut self,
        size: usize,
        finder: Option<&crate::sandbox::PtRootFinder>,
        #[cfg(test)] staged: impl FnOnce() -> Result<()>,
    ) -> Result<ReferenceSnapshot> {
        #[cfg(test)]
        if self.image.runtime_slot.is_some() {
            return Err(new_error!("runtime RAM requires a live handoff"));
        }
        #[cfg(test)]
        if self.image.fixed_windows().is_some() {
            let snapshot = self.take_checkpoint(size, finder, |_| Ok(()))?;
            self.restore_reference(&snapshot)?;
            return Ok(snapshot);
        }
        let machine = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let epoch = machine.partition.epoch.clone();
        let _admission = epoch.freeze_idle()?;
        let frozen = machine.freeze_scratch()?;
        let mut state = self.captured_cpus()?;
        let (layout, tables) = self.image.checkpoint_tables(size)?;
        state.root_count = self.image.check_frozen_tables(&frozen)?;
        // SAFETY: All workers have joined. The epoch and backing gates exclude
        // guest runs and host window access through publication.
        let image = std::sync::Arc::new(unsafe {
            self.machine
                .as_mut()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?
                .partition
                .capture_image(&self.image, layout, tables, state.root_count)?
        });
        let roots = if let Some(finder) = finder {
            use crate::sandbox::snapshot::smp::VcpuConfig;
            let VcpuConfig::OnlineParked { sregs, .. } = &state.vcpus[0] else {
                return Err(new_error!("missing BSP root"));
            };
            let read = |gpa, dst: &mut [u8]| image.read_checkpoint_gpa(gpa, dst);
            let size = self.image.layout.get_scratch_size();
            let mut copy = Vec::new();
            copy.try_reserve_exact(size)
                .map_err(|e| new_error!("reserve scratch copy for root finder: {e}"))?;
            copy.resize(size, 0);
            frozen.copy_to_slice(&mut copy, 0)?;
            finder(
                &crate::sandbox::SnapshotMemoryReader::smp(&read),
                &copy,
                sregs.cr3,
            )?
        } else {
            Vec::new()
        };
        let snapshot = self.finish_checkpoint(state, image, roots)?;
        let (candidate, generation) = self.stage_reference(
            &snapshot,
            #[cfg(test)]
            None,
        )?;
        #[cfg(test)]
        staged()?;
        self.publish_reference(&snapshot, candidate, generation, Some(frozen))?;
        Ok(snapshot)
    }

    #[cfg(test)]
    fn take_checkpoint(
        &mut self,
        size: usize,
        finder: Option<&crate::sandbox::PtRootFinder>,
        #[cfg(test)] finish: impl FnOnce(Partition) -> Result<()>,
    ) -> Result<ReferenceSnapshot> {
        use crate::sandbox::snapshot::smp::VcpuConfig;
        let mut state = self.captured_cpus()?;
        let (layout, tables) = self.image.checkpoint_tables(size)?;
        #[cfg(test)]
        if matches!(
            self.image.format(),
            crate::sandbox::snapshot::smp_file::Format::Fixed(_)
        ) {
            let machine = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let [table_window, allocator_window] = machine
                .fixed_windows
                .as_ref()
                .ok_or_else(|| new_error!("missing fixed scratch windows"))?;
            if finder.is_some()
                || state.generation == u64::MAX
                || state.root_count != 1
                || self
                    .image
                    .check_table_windows(table_window, allocator_window)?
                    != 1
            {
                return Err(new_error!(
                    "fixed archive requires one canonical root and an available generation"
                ));
            }
        }
        let (mut partition, host, _reservation) = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?
            .drain_for_checkpoint()?;
        state.root_count = self.image.check_fixed_tables(&host)?;
        // SAFETY: run joins its scoped workers and callbacks before returning.
        // The exclusive sandbox borrow prevents entry until the copy completes.
        let image = std::sync::Arc::new(unsafe {
            partition.capture_image(&self.image, layout, tables, state.root_count)?
        });
        let roots = if let Some(finder) = finder {
            let read = |gpa, dst: &mut [u8]| image.read_checkpoint_gpa(gpa, dst);
            let reader = crate::sandbox::SnapshotMemoryReader::smp(&read);
            let VcpuConfig::OnlineParked { sregs, .. } = &state.vcpus[0] else {
                return Err(new_error!("missing BSP root"));
            };
            host.with_exclusive_contents(|scratch| finder(&reader, scratch, sregs.cr3))??
        } else {
            Vec::new()
        };
        let snapshot = self.finish_checkpoint(state, image, roots)?;
        finish(partition)?;
        Ok(snapshot)
    }

    fn finish_checkpoint(
        &self,
        state: crate::sandbox::snapshot::smp::PartitionConfig,
        image: std::sync::Arc<Image>,
        roots: Vec<u64>,
    ) -> Result<ReferenceSnapshot> {
        use crate::sandbox::snapshot::smp::VcpuConfig;
        let mut claimed = 1u32;
        for cpu in &state.vcpus {
            if let VcpuConfig::OnlineParked { root_pt_index, .. } = cpu {
                claimed |= 1 << root_pt_index;
            }
        }
        for root in roots {
            claimed |= 1 << self.image.root_index(root)?;
        }
        if claimed != (1 << state.root_count) - 1 {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "unaccounted scratch root",
            });
        }
        let original = self.fresh.as_ref().map_or(&self.image, |(image, _)| image);
        Ok(ReferenceSnapshot {
            origin: std::sync::Arc::downgrade(original),
            host_functions: self.registry.as_ref().into(),
            image,
            state,
        })
    }

    pub(super) fn restore_reference(&mut self, snapshot: &ReferenceSnapshot) -> Result<()> {
        self.restore_with_backing(
            snapshot,
            #[cfg(test)]
            None,
        )
    }

    fn restore_with_backing(
        &mut self,
        snapshot: &ReferenceSnapshot,
        #[cfg(test)] runtime: Option<GuestSharedMemory>,
    ) -> Result<()> {
        let (candidate, generation) = self.stage_reference(
            snapshot,
            #[cfg(test)]
            runtime,
        )?;
        let epoch = self.machine.as_ref().map(|m| m.partition.epoch.clone());
        let _admission = epoch.as_ref().map(|e| e.freeze_idle()).transpose()?;
        let frozen = self
            .machine
            .as_ref()
            .map(Machine::freeze_scratch)
            .transpose()?;
        self.publish_reference(snapshot, candidate, generation, frozen)
    }

    fn stage_reference(
        &self,
        snapshot: &ReferenceSnapshot,
        #[cfg(test)] runtime: Option<GuestSharedMemory>,
    ) -> Result<(Machine, u64)> {
        use hyperlight_common::layout::SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET;
        use kvm_bindings::{Msrs, kvm_msr_entry};

        use crate::hypervisor::regs::MSR_TSC;
        use crate::mem::virtq::VirtqSnapshot;
        use crate::sandbox::snapshot::smp::VcpuConfig;
        self.check_reference_resume()?;
        crate::sandbox::snapshot::validate_host_functions(
            &snapshot.host_functions,
            &self.registry,
        )?;
        let original = self.fresh.as_ref().map_or(&self.image, |(image, _)| image);
        if !snapshot.origin.ptr_eq(&std::sync::Arc::downgrade(original)) {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "checkpoint was not validated for this image",
            });
        }
        let ReferenceSnapshot { image, state, .. } = snapshot;
        let generation = self.generation.max(state.generation).checked_add(1).ok_or(
            crate::HyperlightError::InvalidSmpSnapshot {
                reason: "snapshot generation exhausted",
            },
        )?;
        if self.cfg.get_num_vcpus() != state.num_vcpus {
            return Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "different vCPU count",
            });
        }
        let mut machine = image.prepare_with_scratch(
            &self.kvm,
            &self.cfg,
            None,
            self.initrd.as_ref(),
            #[cfg(feature = "private-smp-receipt")]
            false,
            #[cfg(test)]
            runtime,
            |scratch| {
                VirtqSnapshot::bootstrap(&image.layout)?
                    .write_rings(&image.layout, |src, offset| {
                        Ok(scratch.copy_from_slice(src, offset)?)
                    })?;
                Ok(scratch.copy_from_slice(
                    &generation.to_le_bytes(),
                    image.layout.get_scratch_size()
                        - SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET as usize,
                )?)
            },
        )?;
        let tsc = Msrs::from_entries(&[kvm_msr_entry {
            index: MSR_TSC,
            data: state.tsc,
            ..Default::default()
        }])
        .map_err(|e| new_error!("build partition clock restore: {e}"))?;
        for (cpu, (fd, queue, offline)) in state.vcpus.iter().zip(std::mem::take(&mut machine.cpus))
        {
            if fd
                .set_msrs(&tsc)
                .map_err(|e| new_error!("restore partition clock: {e}"))?
                != 1
            {
                return Err(new_error!("KVM did not restore the partition clock"));
            }
            let VcpuConfig::OnlineParked {
                id,
                resume_entry_gva,
                resume_sp_gva,
                argument,
                root_pt_index,
                sregs,
                kernel_gs_base,
                reset_controls_sha256,
                ..
            } = cpu
            else {
                machine.cpus.push((fd, queue, offline));
                continue;
            };
            let (id, resume_entry_gva, resume_sp_gva, argument) =
                (*id, *resume_entry_gva, *resume_sp_gva, *argument);
            let mut sregs = **sregs;
            let root = image.root_gpa(*root_pt_index)?;
            sregs.cr3 = root;
            let regs = kvm_regs {
                rip: resume_entry_gva,
                rsp: resume_sp_gva,
                rdi: id.into(),
                rsi: argument,
                rflags: 2,
                ..Default::default()
            };
            // Configure topology and reset LAPIC on a fresh vCPU, before any entry.
            let mut cpu = machine.partition.bind(id as u8, fd);
            cpu.boot_long_mode(
                &self.kvm,
                root,
                regs,
                sregs.gs.base,
                image.cpl0_syscall_entry,
            )?;
            if Self::fresh_controls(&cpu.fd)? != *reset_controls_sha256 {
                return Err(crate::HyperlightError::InvalidSmpSnapshot {
                    reason: "noncanonical vCPU reset controls",
                });
            }
            cpu.fd
                .set_sregs(&(&sregs).into())
                .map_err(|e| new_error!("install resume registers: {e}"))?;
            let msrs = Msrs::from_entries(&[kvm_msr_entry {
                index: crate::hypervisor::regs::MSR_KERNEL_GS_BASE,
                data: *kernel_gs_base,
                ..Default::default()
            }])
            .map_err(|e| new_error!("build kernel GS restore: {e}"))?;
            if cpu
                .fd
                .set_msrs(&msrs)
                .map_err(|e| new_error!("restore vCPU {id} kernel GS base: {e}"))?
                != 1
            {
                return Err(new_error!("KVM did not restore vCPU {id} kernel GS base"));
            }
            let ap = if id == 0 {
                machine.dispatch = Some((resume_entry_gva, resume_sp_gva));
                machine.bsp_controls = Some(*reset_controls_sha256);
                None
            } else {
                Some(Ap {
                    #[cfg(test)]
                    same_worker_retirement: false,
                    #[cfg(test)]
                    profile_parks: (0, 0),
                    reset_controls: Some(*reset_controls_sha256),
                    resume: resume_entry_gva,
                    stack: resume_sp_gva,
                    argument,
                    park: Some((None, true)),
                })
            };
            machine.cpus.push((cpu.fd, queue, ap));
        }
        machine.next_cid = state.next_cid;
        #[cfg(test)]
        let verify = image.runtime_slot.is_none();
        #[cfg(not(test))]
        let verify = true;
        if verify {
            let frozen = machine.freeze_scratch()?;
            if image.check_frozen_tables(&frozen)? != state.root_count {
                return Err(new_error!("staged table roots differ from checkpoint"));
            }
            // SAFETY: No vCPU in this private candidate has entered KVM.
            unsafe { machine.partition.verify_staged_image(image)? };
        }
        Ok((machine, generation))
    }

    fn publish_reference(
        &mut self,
        snapshot: &ReferenceSnapshot,
        machine: Machine,
        generation: u64,
        frozen: Option<FrozenScratch>,
    ) -> Result<()> {
        let slot = self.interrupt.slot.lock();
        if !matches!(*slot, Slot::Idle) {
            return Err(new_error!("checkpoint interrupt route is not idle"));
        }
        if let Some(frozen) = frozen {
            frozen.retire();
        }
        let image = &snapshot.image;
        self.machine = Some(machine);
        self.fresh
            .get_or_insert_with(|| (self.image.clone(), self.cfg));
        self.cfg.set_scratch_size(image.layout.get_scratch_size());
        self.image = image.clone();
        self.generation = generation;
        Ok(())
    }
    pub(crate) fn registry(&self) -> &std::sync::Arc<FunctionRegistry> {
        &self.registry
    }

    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        Self::with_privatization(
            bytes,
            cfg,
            Privatization::HostCow,
            registry,
            initrd,
            cpl0_syscalls,
        )
    }

    pub(super) fn with_privatization(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        mode: Privatization,
        registry: FunctionRegistry,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        let image = Image::load(bytes, cfg, mode, cpl0_syscalls)?;
        let kvm = Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?;
        let initrd = initrd
            .map(|(gpa, bytes)| image.seal_initrd(gpa, bytes, kvm.get_nr_memslots()))
            .transpose()?;
        Ok(Self {
            initrd,
            registry: std::sync::Arc::new(registry),
            #[cfg(test)]
            wait_for_park: false,
            #[cfg(test)]
            profile_attempted: false,
            generation: 0,
            fresh: None,
            machine: None,
            image: std::sync::Arc::new(image),
            kvm,
            cfg,
            interrupt: std::sync::Arc::new(Interrupt::new()),
        })
    }

    #[cfg(test)]
    pub(super) fn private_boot_profile(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        inputs: super::pt_boot::Inputs,
        pin: [u8; 32],
    ) -> Result<Self> {
        let kvm = Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?;
        let supported = kvm
            .get_supported_cpuid(kvm_bindings::KVM_MAX_CPUID_ENTRIES)
            .map_err(|e| new_error!("read supported profile CPUID: {e}"))?;
        if !supported.as_slice().iter().any(|e| {
            e.function == 0x8000_0008 && (e.eax & 0xff) >= 36 && ((e.eax >> 8) & 0xff) >= 48
        }) || !supported
            .as_slice()
            .iter()
            .any(|e| e.function == 0x8000_0001 && e.edx & (1 << 20) != 0)
        {
            return Err(new_error!(
                "profile requires 36 physical bits, four-level long mode and NX"
            ));
        }
        let image = Image::load_inner(
            bytes,
            cfg,
            Privatization::HostCow,
            false,
            Some((inputs, pin, kvm.get_nr_memslots())),
        )?;
        Ok(Self {
            image: std::sync::Arc::new(image),
            kvm,
            cfg,
            registry: std::sync::Arc::new(registry),
            wait_for_park: false,
            profile_attempted: false,
            generation: 0,
            machine: None,
            fresh: None,
            initrd: None,
            interrupt: std::sync::Arc::new(Interrupt::new()),
        })
    }

    #[cfg(test)]
    pub(super) fn bind_fixed_reference(&mut self) -> Result<()> {
        self.bind_fixed_fixture(None)
    }

    #[cfg(test)]
    pub(super) fn witness_profile_fault(mut self, deadline: Instant, reason: u32) -> Result<()> {
        if self.image.boot_plan.is_none() || self.profile_attempted {
            return Err(new_error!("expected unstarted boot profile"));
        }
        match self.boot(deadline) {
            Err(crate::HyperlightError::AnyhowError(e))
                if e.downcast_ref::<super::pt_boot::Refusal>()
                    .is_some_and(|r| r.cpu == 0 && r.reason == reason)
                    && self.machine.is_none() =>
            {
                Ok(())
            }
            Err(e) => Err(e),
            Ok(_) => Err(new_error!("BSP boot succeeded in the fault case")),
        }
    }

    #[cfg(test)]
    fn profile_ap(&self) -> Result<&Ap> {
        self.machine
            .as_ref()
            .filter(|_| self.image.boot_plan.is_some())
            .and_then(|m| m.cpus.get(1))
            .and_then(|(_, _, ap)| ap.as_ref())
            .ok_or_else(|| new_error!("missing profile AP1"))
    }

    #[cfg(test)]
    pub(super) fn profile_ap_parks(&self) -> Result<(usize, usize)> {
        Ok(self.profile_ap()?.profile_parks)
    }

    #[cfg(test)]
    pub(super) fn profile_ap_idle(&self) -> Result<bool> {
        Ok(matches!(self.profile_ap()?.park, Some((None, true))))
    }

    #[cfg(test)]
    pub(super) fn bind_native_allocator(&mut self) -> Result<()> {
        if self.initrd.is_some() || self.machine.is_some() || self.fresh.is_some() {
            return Err(new_error!(
                "bind native allocator before boot, without an archive"
            ));
        }
        std::sync::Arc::get_mut(&mut self.image)
            .ok_or_else(|| new_error!("native allocator requires a private image"))?
            .bind_native_allocator(self.kvm.get_nr_memslots())
    }

    #[cfg(test)]
    pub(super) fn drain_native_allocator(mut self) -> Result<(usize, u32)> {
        let slot = self
            .image
            .native_allocator_slot()
            .ok_or_else(|| new_error!("missing native allocator slot"))?;
        let machine = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let online = 1 + machine
            .cpus
            .iter()
            .skip(1)
            .filter(|(_, _, ap)| ap.is_some())
            .count();
        let (partition, _host, _lease) = machine.drain_for_checkpoint()?;
        let dirty = partition
            .vm
            .get_dirty_log(slot.id, slot.bytes)
            .map_err(|e| new_error!("read native allocator dirty log: {e}"))?;
        Ok((online, dirty.iter().map(|word| word.count_ones()).sum()))
    }

    #[cfg(test)]
    pub(super) fn observe_native_park(&self) -> Result<()> {
        use kvm_bindings::{
            KVM_MAX_CPUID_ENTRIES, KVM_VCPUEVENT_VALID_NMI_PENDING, KVM_VCPUEVENT_VALID_PAYLOAD,
            KVM_VCPUEVENT_VALID_SHADOW, KVM_VCPUEVENT_VALID_SMM, KVM_VCPUEVENT_VALID_TRIPLE_FAULT,
            Msrs, kvm_msr_entry,
        };

        use crate::hypervisor::regs::MSR_TSC_DEADLINE;

        let m = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let [(_, _, None), (_, _, Some(ap))] = &m.cpus[..] else {
            return Err(new_error!("native park requires both CPUs online"));
        };
        // A successful first call retires BSP Halt, joins all exit handlers,
        // waits for idle workers and copies, and consumes the matching H2G result.
        if self.image.native_allocator_slot().is_none()
            || m.next_cid != 2
            || m.wakes != 0
            || ap.park != Some((None, true))
            || m.partition
                .kicks
                .targets
                .iter()
                .any(|target| target.lock().is_some())
            || m.h2g.avail_cursor() != m.h2g.used_cursor()
        {
            return Err(new_error!(
                "native first Step did not reach an idle boundary"
            ));
        }
        let root = self.image.layout.get_pt_base_gpa();
        let msrs = self
            .kvm
            .get_msr_index_list()
            .map_err(|e| new_error!("list KVM MSRs: {e}"))?;
        for (id, (fd, lane, _)) in m.cpus.iter().enumerate() {
            if !lane
                .test_request_lane_idle()
                .map_err(|e| new_error!("observe G2H lane {id}: {e}"))?
            {
                return Err(new_error!("G2H lane {id} has outstanding work"));
            }
            let cr3 = fd
                .get_sregs()
                .map_err(|e| new_error!("read vCPU {id} CR3: {e}"))?
                .cr3;
            if cr3 != root {
                return Err(new_error!("vCPU {id} CR3 differs from the adopted root"));
            }
            let events = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("read vCPU {id} events: {e}"))?;
            let required = KVM_VCPUEVENT_VALID_NMI_PENDING
                | KVM_VCPUEVENT_VALID_SHADOW
                | KVM_VCPUEVENT_VALID_SMM;
            if events.flags & required != required {
                return Err(new_error!(
                    "vCPU {id} lacks required event readback: {:#x}",
                    events.flags
                ));
            }
            if pending_events(&events) {
                return Err(new_error!(
                    "vCPU {id} has an outstanding architectural event"
                ));
            }
            let lapic = fd
                .get_lapic()
                .map_err(|e| new_error!("read vCPU {id} LAPIC: {e}"))?;
            if pending_lapic(&lapic) || lapic.regs[0x390..0x394] != [0; 4] {
                return Err(new_error!("vCPU {id} LAPIC interrupt or timer pending"));
            }
            let cpuid = fd
                .get_cpuid2(KVM_MAX_CPUID_ENTRIES)
                .map_err(|e| new_error!("read vCPU {id} CPUID: {e}"))?;
            let deadline_exposed = cpuid
                .as_slice()
                .iter()
                .find(|e| e.function == 1)
                .ok_or_else(|| new_error!("vCPU {id} has no CPUID feature leaf"))?
                .ecx
                & (1 << 24)
                != 0;
            let timer_mode = (lapic.regs[0x322] as u8 >> 1) & 3;
            let deadline = if msrs.as_slice().contains(&MSR_TSC_DEADLINE) {
                let mut value = Msrs::from_entries(&[kvm_msr_entry {
                    index: MSR_TSC_DEADLINE,
                    ..Default::default()
                }])
                .map_err(|e| new_error!("build TSC-deadline query: {e}"))?;
                let count = fd
                    .get_msrs(&mut value)
                    .map_err(|e| new_error!("read vCPU {id} TSC deadline: {e}"))?;
                (count == 1).then(|| value.as_slice()[0].data)
            } else {
                None
            };
            if timer_mode == 3
                || deadline.is_some_and(|tsc| tsc != 0)
                || (deadline.is_none() && (deadline_exposed || timer_mode == 2))
            {
                return Err(new_error!(
                    "vCPU {id} TSC deadline nonzero or unavailable in deadline-capable state: {deadline:?}"
                ));
            }
            eprintln!(
                "native park: cpu={id} cr3={cr3:#x} exception_pending_separate={} triple_fault_readable={} tsc_deadline={deadline:?} deadline_exposed={deadline_exposed}",
                events.flags & KVM_VCPUEVENT_VALID_PAYLOAD != 0,
                events.flags & KVM_VCPUEVENT_VALID_TRIPLE_FAULT != 0
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn bind_fixed_fixture(&mut self, runtime: Option<(u64, usize)>) -> Result<()> {
        self.check_resume_symbols()?;
        if self.machine.is_some() || self.fresh.is_some() {
            return Err(new_error!("bind fixed reference before boot"));
        }
        let archive = self
            .initrd
            .as_ref()
            .ok_or_else(|| new_error!("missing fixed archive"))?;
        std::sync::Arc::get_mut(&mut self.image)
            .ok_or_else(|| new_error!("fixed reference requires a private image"))?
            .bind_fixed(archive, runtime, self.kvm.get_nr_memslots())
    }

    #[cfg(test)]
    pub(super) fn rebuild_runtime_fixture(&mut self, size: usize) -> Result<Vec<u64>> {
        let slot = self
            .image
            .runtime_slot
            .ok_or_else(|| new_error!("missing runtime slot"))?;
        let mut runtime = None;
        let mut dirty = Vec::new();
        let snapshot = self.take_checkpoint(size, None, |mut partition| {
            dirty = partition
                .vm
                .get_dirty_log(slot.id, slot.bytes)
                .map_err(|e| new_error!("read runtime dirty log: {e}"))?;
            runtime = Some(
                partition
                    .runtime
                    .take()
                    .ok_or_else(|| new_error!("missing runtime backing"))?,
            );
            // No new VM can use the mapping until this partition drops.
            Ok(())
        })?;
        self.restore_with_backing(&snapshot, runtime)?;
        Ok(dirty)
    }

    /// A second sandbox sharing this one's image and baseline.
    #[cfg(test)]
    pub(super) fn sibling(&self) -> Result<Self> {
        if self.image.boot_plan.is_some() {
            return Err(new_error!("profile is private to one fresh boot"));
        }
        Ok(Self {
            initrd: self.initrd.clone(),
            registry: self.registry.clone(),
            wait_for_park: self.wait_for_park,
            profile_attempted: false,
            generation: 0,
            fresh: None,
            machine: None,
            image: self
                .fresh
                .as_ref()
                .map_or_else(|| self.image.clone(), |(image, _)| image.clone()),
            kvm: Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?,
            cfg: self.fresh.as_ref().map_or(self.cfg, |(_, cfg)| *cfg),
            interrupt: std::sync::Arc::new(Interrupt::new()),
        })
    }

    #[cfg(test)]
    pub(super) fn image(&self) -> &Image {
        &self.image
    }

    #[cfg(test)]
    pub(super) fn into_sandbox(self, timeout: Duration) -> crate::Sandbox {
        let config = self.cfg;
        crate::Sandbox::from_smp(self, config, timeout)
    }

    #[cfg(test)]
    pub(super) fn dirty_pages(&mut self) -> Result<Vec<usize>> {
        let machine = self
            .machine
            .as_mut()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        machine.partition.dirty_pages(&self.image)
    }

    /// Private image views as `(image offset, bytes)`.
    #[cfg(test)]
    pub(super) fn image_views(&self) -> Vec<(usize, &[u8])> {
        let Some(backing) = self
            .machine
            .as_ref()
            .and_then(|m| m.partition.image.as_ref())
        else {
            return Vec::new();
        };
        // SAFETY: `&self` excludes `boot` and `call` for the slices' lifetime,
        // so no vCPU runs.
        unsafe { backing.views(&self.image) }
    }

    pub(crate) fn interrupt_handle(&self) -> std::sync::Arc<dyn InterruptHandle> {
        self.interrupt.clone()
    }

    #[cfg(test)]
    pub(super) fn cpu_in_run(&self, id: usize) -> impl Fn() -> bool + use<> {
        let interrupt = self.interrupt.clone();
        move || match &*interrupt.slot.lock() {
            Slot::Active(_, kicks) => kicks
                .upgrade()
                .is_some_and(|k| k.targets[id].lock().is_some()),
            _ => false,
        }
    }

    /// Begin a fresh instance. Calls never enter this path.
    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<kvm_regs> {
        self.boot_inner(
            deadline,
            #[cfg(feature = "private-smp-receipt")]
            false,
        )
    }

    #[cfg(feature = "private-smp-receipt")]
    pub(crate) fn boot_private(
        &mut self,
        deadline: Instant,
    ) -> Result<crate::private_receipt::Admission> {
        self.boot_inner(deadline, true)?;
        self.machine
            .as_ref()
            .and_then(|m| m.receipt.as_ref()?.admission())
            .ok_or_else(|| new_error!("private boot evidence incomplete"))
    }

    #[cfg(feature = "private-smp-receipt")]
    pub(crate) fn private_close(
        &self,
        boot: &crate::private_receipt::Admission,
    ) -> Option<crate::private_receipt::Closed> {
        self.machine.as_ref()?.receipt.as_ref()?.close(boot)
    }

    #[cfg(feature = "private-smp-receipt")]
    pub(crate) fn receipt_mut(&mut self) -> Option<&mut crate::private_receipt::Ledger> {
        self.machine.as_mut()?.receipt.as_mut()
    }

    fn boot_inner(
        &mut self,
        deadline: Instant,
        #[cfg(feature = "private-smp-receipt")] armed: bool,
    ) -> Result<kvm_regs> {
        #[cfg(test)]
        if self.image.boot_plan.is_some() && std::mem::replace(&mut self.profile_attempted, true) {
            return Err(new_error!("profile boot is single-use"));
        }
        if let Some((image, cfg)) = self.fresh.take() {
            (self.image, self.cfg) = (image, cfg);
        }
        #[cfg(test)]
        let start = Instant::now();
        let reuse = self.machine.take().and_then(Machine::into_backing);
        #[cfg(test)]
        RESET.set(start.elapsed());
        #[cfg(test)]
        let mut profile_registry = None;
        let (machine, regs) = self.interrupt.operation(|| {
            let mut machine = self.image.prepare_with_scratch(
                &self.kvm,
                &self.cfg,
                reuse,
                self.initrd.as_ref(),
                #[cfg(feature = "private-smp-receipt")]
                armed,
                #[cfg(test)]
                self.image
                    .runtime_slot
                    .map(|slot| ExclusiveSharedMemory::new(slot.bytes).map(|ram| ram.build().1))
                    .transpose()?,
                |_| Ok(()),
            )?;
            let registry = self.registry.as_ref();
            #[cfg(test)]
            let registry = if self.image.boot_plan.is_some() {
                let mut funcs = crate::HostFunctions::empty();
                machine.register_tsc_clock(&mut funcs)?;
                let mut bound = registry.clone();
                for (name, entry) in funcs.into_iter() {
                    bound.register_host_function(name, entry);
                }
                profile_registry.insert(bound)
            } else {
                registry
            };
            #[cfg(test)]
            let negotiation = self
                .image
                .native_allocator_slot()
                .map(|slot| -> Result<_> {
                    use std::time::SystemTime;

                    use hyperlight_common::layout::{
                        SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA,
                    };

                    if machine.partition.runtime.is_none() {
                        return Err(new_error!("allocator queries require an attached slot"));
                    }
                    let queried = std::sync::Arc::new(AtomicU8::new(0));
                    let mut funcs = crate::HostFunctions::empty();
                    funcs.register_concurrent_host_function("GetExnStackTop", || {
                        Ok(SCRATCH_TOP_GVA as u64 - SCRATCH_TOP_EXN_STACK_OFFSET + 1)
                    })?;
                    funcs.register_concurrent_host_function("GetCmdLine", || Ok(String::new()))?;
                    for name in ["GetInitrdBase", "GetInitrdSize"] {
                        funcs.register_concurrent_host_function(name, || Ok(0u64))?;
                    }
                    funcs.register_concurrent_host_function(
                        "GetWallClockNs",
                        || -> Result<u64> {
                            Ok(SystemTime::now()
                                .duration_since(SystemTime::UNIX_EPOCH)?
                                .as_nanos()
                                .try_into()?)
                        },
                    )?;
                    machine.register_tsc_clock(&mut funcs)?;
                    for (name, value, bit) in [
                        ("GetRuntimeRamBase", slot.gpa, 1),
                        ("GetRuntimeRamSize", slot.bytes as u64, 2),
                    ] {
                        let queried = queried.clone();
                        funcs.register_concurrent_host_function(name, move || {
                            queried.fetch_or(bit, Ordering::Relaxed);
                            Ok(value)
                        })?;
                    }
                    let mut boot = registry.clone();
                    for (name, entry) in funcs.into_iter() {
                        boot.register_host_function(name, entry);
                    }
                    Ok((boot, queried))
                })
                .transpose()?;
            #[cfg(test)]
            let registry = negotiation.as_ref().map_or(registry, |(boot, _)| boot);
            let regs = machine.run(
                &self.image,
                &self.kvm,
                registry,
                &self.interrupt,
                deadline,
                #[cfg(test)]
                self.wait_for_park,
            )?;
            #[cfg(test)]
            if negotiation.is_some_and(|(_, seen)| seen.load(Ordering::Relaxed) != 3) {
                return Err(new_error!(
                    "native guest did not query both runtime RAM values at boot"
                ));
            }
            #[cfg(test)]
            if let Some(p) = &self.image.boot_plan
                && regs.rax != p.bsp(true).0
            {
                return Err(new_error!(
                    "profile dispatch differs from admitted entry tuple"
                ));
            }
            if machine
                .mailbox
                .read::<u64>(self.image.layout.mbx_scratch_offset())?
                != hyperlight_common::transport::MailboxValue::InitComplete.raw()
                || !self.image.contains(regs.rax, false, true)
                || !regs.rsp.is_multiple_of(16)
                || regs
                    .rsp
                    .checked_sub(1)
                    .is_none_or(|sp| !self.image.contains(sp, true, false))
            {
                return Err(new_error!(
                    "SMP guest did not publish valid initialization state"
                ));
            }
            let dispatch = (regs.rax, regs.rsp);
            #[cfg(test)]
            let dispatch = self
                .image
                .boot_plan
                .as_ref()
                .map_or(dispatch, |p| p.bsp(true));
            machine.dispatch = Some(dispatch);
            Ok((machine, regs))
        })?;
        self.machine = Some(machine);
        #[cfg(test)]
        if let Some(bound) = profile_registry {
            self.registry = std::sync::Arc::new(bound);
        }
        {
            self.generation = 0;
        }
        Ok(regs)
    }

    pub(crate) fn call(
        &mut self,
        call: &FunctionCall,
        deadline: Instant,
    ) -> Result<FunctionCallResult> {
        let mut machine = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let mut unchanged = false;
        let result = self.interrupt.operation(|| {
            let cid = crate::mem::mgr::write_bsp_call(
                &mut machine.h2g,
                self.image.layout.get_h2g_buffer_size(),
                &mut machine.next_cid,
                call,
            )
            .inspect_err(|e| unchanged = !e.is_poison_error())?;
            machine.run(
                &self.image,
                &self.kvm,
                &self.registry,
                &self.interrupt,
                deadline,
                #[cfg(test)]
                self.wait_for_park,
            )?;
            crate::mem::mgr::read_bsp_result(
                &mut machine.cpus[0].1,
                self.image.layout.get_g2h_queue_dims().pool_len(),
                cid,
            )
        });
        if result.is_ok()
            || (unchanged
                && !matches!(
                    result,
                    Err(crate::HyperlightError::ExecutionCanceledByHost())
                ))
        {
            self.machine = Some(machine);
        }
        result
    }

    pub(crate) fn ready(&self) -> bool {
        self.machine.is_some()
    }

    pub(crate) fn check_guest_resume(&self) -> Result<()> {
        #[cfg(test)]
        if self.image.boot_plan.is_some() {
            return Err(new_error!("boot profile does not support snapshots"));
        }
        if self.image.cpl0_syscall_entry.is_some() {
            return Err(new_error!(
                "SMP checkpoints do not support CPL0 syscall entry"
            ));
        }
        if self.initrd.is_some() {
            return Err(new_error!(
                "SMP checkpoints do not support an external initrd"
            ));
        }
        self.check_resume_symbols()
    }

    fn check_reference_resume(&self) -> Result<()> {
        #[cfg(test)]
        if matches!(
            self.image.format(),
            crate::sandbox::snapshot::smp_file::Format::Fixed(_)
        ) {
            return self.check_resume_symbols();
        }
        self.check_guest_resume()
    }

    fn check_resume_symbols(&self) -> Result<()> {
        if !self.image.snapshot_resume {
            return Err(crate::HyperlightError::GuestNotSmpResumeCapable);
        }
        for id in 0..self.cfg.get_num_vcpus() {
            self.image.resume_boundary(id as usize)?;
        }
        Ok(())
    }

    pub(super) fn captured_cpus(&self) -> Result<crate::sandbox::snapshot::smp::PartitionConfig> {
        use kvm_bindings::{Msrs, kvm_msr_entry};

        use crate::hypervisor::regs::MSR_TSC;
        use crate::sandbox::snapshot::smp::{PartitionConfig, RESUME_FEATURES, VcpuConfig};

        self.check_reference_resume()?;
        let invalid = |reason| crate::HyperlightError::InvalidSmpSnapshot { reason };
        let machine = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let (rip, rsp) = machine
            .dispatch
            .ok_or_else(|| invalid("BSP has not initialized"))?;
        if machine.wakes != 0 {
            return Err(invalid("AP has a pending wake"));
        }
        let boundary = |id: usize| {
            if id == 0 {
                Some((rip, rsp, 0))
            } else {
                machine.cpus[id]
                    .2
                    .as_ref()
                    .map(|ap| (ap.resume, ap.stack, ap.argument))
            }
        };
        let mut clock = Msrs::from_entries(&[kvm_msr_entry {
            index: MSR_TSC,
            ..Default::default()
        }])
        .map_err(|e| new_error!("build partition clock request: {e}"))?;
        if machine.cpus[0]
            .0
            .get_msrs(&mut clock)
            .map_err(|e| new_error!("read partition clock: {e}"))?
            != 1
        {
            return Err(invalid("KVM returned no partition clock"));
        }
        let mut roots = 1u32;
        let mut vcpus = Vec::with_capacity(machine.cpus.len());
        for (index, (fd, _, ap)) in machine.cpus.iter().enumerate() {
            let id = u32::try_from(index)?;
            let Some((entry, stack, argument)) = boundary(index) else {
                vcpus.push(VcpuConfig::Offline { id });
                continue;
            };
            if self.image.resume_boundary(index)? != (entry, stack) {
                return Err(invalid("vCPU resume tuple differs from the ELF boundary"));
            }
            if ap.as_ref().is_some_and(|ap| ap.park != Some((None, true))) {
                return Err(invalid("AP has not retired an indefinite park"));
            }
            let events = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("read vCPU {id} events: {e}"))?;
            if pending_events(&events) {
                return Err(invalid("vCPU has an outstanding architectural event"));
            }
            let lapic = fd
                .get_lapic()
                .map_err(|e| new_error!("read vCPU {id} LAPIC: {e}"))?;
            if pending_lapic(&lapic) {
                return Err(invalid("vCPU has an outstanding LAPIC interrupt or timer"));
            }
            let sregs = fd
                .get_sregs()
                .map_err(|e| new_error!("read vCPU {id} special registers: {e}"))?;
            let root_pt_index = self.image.root_index(sregs.cr3)?;
            roots |= 1 << root_pt_index;
            let sregs = (&sregs).into();
            self.image.check_resume_registers(&sregs)?;
            let mut msrs = Msrs::from_entries(&[kvm_msr_entry {
                index: crate::hypervisor::regs::MSR_KERNEL_GS_BASE,
                ..Default::default()
            }])
            .map_err(|e| new_error!("build kernel GS request: {e}"))?;
            if fd
                .get_msrs(&mut msrs)
                .map_err(|e| new_error!("read vCPU {id} kernel GS base: {e}"))?
                != 1
            {
                return Err(invalid("KVM returned no kernel GS base"));
            }
            let kernel_gs_base = msrs.as_slice()[0].data;
            self.image.check_kernel_gs_base(kernel_gs_base)?;
            let reset_controls_sha256 = Self::reset_controls(fd, &lapic)?;
            let expected = match ap {
                Some(ap) => ap.reset_controls,
                None => machine.bsp_controls,
            };
            if Some(reset_controls_sha256) != expected {
                return Err(invalid("noncanonical vCPU reset controls"));
            }
            vcpus.push(VcpuConfig::OnlineParked {
                id,
                resume_entry_gva: entry,
                resume_sp_gva: stack,
                argument,
                kernel_gs_base,
                reset_controls_sha256,
                root_pt_index,
                sregs: Box::new(sregs),
            });
        }
        let root_count = u32::BITS - roots.leading_zeros();
        let config = PartitionConfig {
            cpuid_sha256: self.cpuid_digest()?,
            root_count,
            guest_features: RESUME_FEATURES,
            num_vcpus: machine.cpus.len() as u32,
            tsc: clock.as_slice()[0].data,
            next_cid: machine.next_cid,
            generation: self.generation,
            vcpus,
        };
        config.validate(machine.cpus.len(), boundary)?;
        Ok(config)
    }

    /// Exercise guest queue re-entry without changing the VM, memory or CPU state.
    #[cfg(test)]
    pub(super) fn publish_test_generation(&mut self, generation: u64) -> Result<()> {
        if self.image.boot_plan.is_some() {
            return Err(new_error!(
                "boot profile does not support generation re-entry"
            ));
        }
        use hyperlight_common::layout::SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET;

        use crate::mem::virtq::VirtqSnapshot;

        self.check_guest_resume()?;
        let Machine {
            fixed_windows,
            #[cfg(feature = "private-smp-receipt")]
                receipt: _,
            mut partition,
            host,
            cpus,
            h2g,
            mailbox,
            wakes,
            next_cid,
            dispatch,
            bsp_controls,
        } = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let cpus: Vec<_> = cpus.into_iter().map(|(fd, _, ap)| (fd, ap)).collect();
        drop((h2g, mailbox, fixed_windows));
        partition.scratch = host.clone();
        let token = partition.epoch.drain()?;
        let layout = &self.image.layout;
        VirtqSnapshot::bootstrap(layout)?
            .write_rings(layout, |src, offset| Ok(host.copy_from_slice(src, offset)?))?;
        host.write(
            layout.get_scratch_size() - SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET as usize,
            generation,
        )?;
        let (queues, h2g, control, mailbox) = bind_smp_queues(layout, &host, token)?;
        partition.scratch = control;
        self.machine = Some(Machine {
            fixed_windows: None,
            #[cfg(feature = "private-smp-receipt")]
            receipt: None,
            cpus: cpus
                .into_iter()
                .zip(queues)
                .map(|((fd, ap), q)| (fd, q, ap))
                .collect(),
            partition,
            host,
            h2g,
            mailbox,
            wakes,
            next_cid,
            dispatch,
            bsp_controls,
        });
        self.generation = generation;
        Ok(())
    }
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        *self.interrupt.slot.lock() = Slot::Dropped;
    }
}

#[cfg(test)]
thread_local! {
    /// Image reset time of the last `boot` on this thread: VM teardown plus
    /// image slot setup.
    pub(super) static RESET: std::cell::Cell<std::time::Duration> = const {
        std::cell::Cell::new(std::time::Duration::ZERO)
    };
}

#[cfg(test)]
pub(super) fn with_interrupt(partition: &Partition, run: impl FnOnce(&dyn InterruptHandle)) {
    let interrupt = Interrupt::new();
    assert!(matches!(
        interrupt.operation(|| {
            interrupt.activate(partition)?;
            run(&interrupt);
            Ok(())
        }),
        Err(crate::HyperlightError::ExecutionCanceledByHost())
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn rejected_staged_checkpoint_preserves_live_call_and_dirty_state() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCallType;
        use hyperlight_common::flatbuffer_wrappers::function_types::{
            ParameterValue, ReturnType, ReturnValue,
        };
        use hyperlight_common::vmem::PAGE_SIZE;
        let (elf, step) = super::super::tests::smp_fixture(
            &[],
            &["-DSNAPSHOT_QUEUE_ABI".into(), "-DPREFLIGHT_NEXT".into()],
        );
        let binary = goblin::elf::Elf::parse(&elf).unwrap();
        let base = binary
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD)
            .map(|ph| ph.p_vaddr)
            .min()
            .unwrap();
        let offset = |name| {
            binary
                .syms
                .iter()
                .find(|s| binary.strtab.get_at(s.st_name) == Some(name))
                .unwrap()
                .st_value
                - base
        };
        let calls = offset("calls");
        let counter = offset("counter");
        let callbacks = Arc::new(AtomicUsize::new(0));
        let seen = callbacks.clone();
        let size = 4 << 20;
        let mut vm = crate::SandboxBuilder::from_bytes(elf)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(size)
            .concurrent_host_function("echo", move |n: u32| {
                seen.fetch_add(1, Ordering::Relaxed);
                Ok(n + 10)
            })
            .prepare_smp_reference(None, false)
            .unwrap();
        let until = || Instant::now() + Duration::from_secs(5);
        vm.wait_for_park = true;
        vm.boot(until()).unwrap();
        assert_eq!(
            vm.call(&step, until()).unwrap().into_inner().unwrap(),
            ReturnValue::UInt(17)
        );
        let before = callbacks.load(Ordering::Relaxed);
        let machine = vm.machine.as_ref().unwrap();
        let cid = machine.next_cid;
        let generation = vm.generation;
        let window = machine.mailbox.clone();
        let offset = vm.image.layout.mbx_scratch_offset();
        let mailbox = window.read::<u64>(offset).unwrap();
        let handle = vm.interrupt_handle();
        let err = vm
            .preflight_checkpoint(size, None, || {
                assert!(window.write(offset, mailbox).is_err());
                std::thread::scope(|scope| assert!(!scope.spawn(|| handle.kill()).join().unwrap()));
                Err(new_error!("injected after staging"))
            })
            .err()
            .unwrap();
        assert!(err.to_string().contains("injected after staging"));
        assert_eq!(vm.machine.as_ref().unwrap().next_cid, cid);
        assert_eq!(vm.generation, generation);
        assert_eq!(window.read::<u64>(offset).unwrap(), mailbox);
        assert!(
            vm.dirty_pages()
                .unwrap()
                .contains(&(counter as usize / PAGE_SIZE))
        );
        let next = FunctionCall::new(
            "next".into(),
            Some(vec![ParameterValue::UInt(7)]),
            FunctionCallType::Guest,
            ReturnType::UInt,
        );
        assert_eq!(
            vm.call(&next, until()).unwrap().into_inner().unwrap(),
            ReturnValue::UInt(18)
        );
        assert_eq!(callbacks.load(Ordering::Relaxed), before + 1);
        let saved = vm.capture_reference(size).unwrap();
        assert!(window.read::<u64>(offset).is_err());
        assert_eq!(saved.state.next_cid, cid + 1);
        assert_eq!(vm.generation, generation + 1);
        for (offset, value) in [(counter, 42), (calls, 2)] {
            let mut bytes = [0; 4];
            saved
                .image
                .read_checkpoint_gpa(
                    saved.image.layout.get_guest_code_gpa() as u64 + offset,
                    &mut bytes,
                )
                .unwrap();
            assert_eq!(u32::from_le_bytes(bytes), value);
        }
    }

    #[test]
    fn smp_ports_require_known_action_and_dword() {
        assert!(port_value(0x80, &[0; 4]).is_err());
        assert!(port_value(VmAction::ParkVcpu as u16, &[0]).is_err());
        assert_eq!(
            port_value(VmAction::StartVcpu as u16, &1u32.to_le_bytes()).unwrap(),
            1
        );
    }

    #[test]
    fn kill_during_preparation_applies_only_to_that_boot() {
        let interrupt = Interrupt::new();
        assert!(matches!(
            interrupt.operation(|| {
                assert!(interrupt.kill());
                assert!(!interrupt.kill());
                Err::<(), _>(new_error!("setup stopped"))
            }),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(!interrupt.kill());
        assert!(interrupt.operation(|| Ok(())).is_ok());
    }
}
