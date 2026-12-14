// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU KVM boot and call execution loop across `Epoch` workers.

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
use super::{Cpu, Partition};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{EpochKicker, ParkExit, SmpInterrupt, Worker};
use crate::mem::shared_mem::{ExclusiveSharedMemory, FrozenScratch, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::paused::{
    ContinuationTag, FORBIDDEN_PIO_PORT, FrozenContinuation, MSR_IA32_TSC_ADJUST_INDEX,
    MT_PAUSED_MACHINE_CONFIG_V1, MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1,
    PAUSED_MACHINE_FORMAT_VERSION, POISON_GPRS, PausedCpuidEntry, PausedDebugRegs, PausedMachine,
    PausedMachineConfig, PausedMachineInner, PausedMsrEntry, PausedVcpuEvents, PausedVcpuState,
    PausedXcr, STOPPED_MOVE_MSR_MANIFEST, StoppedMoveGuestProfile,
    verify_no_open_external_resources,
};
use crate::{Result, new_error};

enum Action {
    Continue,
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

#[cfg(test)]
mod paused_e2e;

struct WorkerCompletion<'a>(&'a mpsc::Sender<Result<kvm_regs>>);

impl Drop for WorkerCompletion<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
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

fn install_ap_resume_regs(fd: &VcpuFd, id: u8, ap: &Ap) -> Result<()> {
    let mut current = fd
        .get_regs()
        .map_err(|e| new_error!("read parked registers: {e}"))?;
    current.rip = ap.resume;
    current.rsp = ap.stack;
    current.rdi = u64::from(id);
    current.rsi = ap.argument;
    current.rflags = 2;
    fd.set_regs(&current)
        .map_err(|e| new_error!("set resume registers: {e}"))
}

struct Boot<'a> {
    image: &'a Image,
    epoch: &'a super::Epoch,
    kicks: &'a super::Kicks,
    vm: &'a kvm_ioctls::VmFd,
    #[cfg(test)]
    msi_count: &'a std::sync::atomic::AtomicUsize,
    vcpu_mmap_size: usize,
    registry: &'a FunctionRegistry,
    startup: bool,
    online: AtomicU8,
    ipi_slots: Vec<parking_lot::Mutex<[Option<Instant>; 256]>>,
    deadline: Instant,
}

impl Boot<'_> {
    fn step(
        &self,
        cpu: &mut Cpu<'_>,
        worker: &mut Worker<'_, &mut G2hConsumer>,
        owed_out: &mut Option<super::OwedOut>,
        installed_without_entry: &mut bool,
    ) -> Result<Action> {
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
            || -> std::result::Result<(u16, u32, super::OwedOut), (crate::HyperlightError, bool)> {
                let outcome = cpu.scratch.with_partition_run(|| {
                    cpu.kicks.require_unblocked().map_err(|e| (e, false))?;
                    // SAFETY: The guard removes this worker's pthread ID before it exits.
                    let worker_tid = unsafe { libc::pthread_self() } as usize;
                    *cpu.target.lock() = Some(worker_tid);
                    let _registered = super::Registered(cpu.target);
                    let kvm_run_addr = cpu.fd.get_kvm_run() as *const _ as usize;
                    {
                        let run = cpu.fd.get_kvm_run();
                        run.immediate_exit = 0;
                        run.request_interrupt_window = 0;
                        run.kvm_valid_regs = u64::from(kvm_bindings::KVM_SYNC_X86_REGS);
                        run.kvm_dirty_regs = 0;
                        run.s.regs.regs = super::paused_to_regs(&POISON_GPRS);
                    }
                    enum ParsedExit {
                        IoOut(u16, Result<u32>),
                        Other(String),
                    }
                    let parsed = match cpu.fd.run() {
                        Err(e) => Err(e),
                        Ok(VcpuExit::IoOut(port, bytes)) => {
                            Ok(ParsedExit::IoOut(port, port_value(port, bytes)))
                        }
                        Ok(other) => Ok(ParsedExit::Other(format!("{other:?}"))),
                    };
                    let (synced_regs, io, data_end_ok) = {
                        let run = cpu.fd.get_kvm_run();
                        // SAFETY: `KVM_SYNC_X86_REGS` selects `s.regs.regs`, and `io` is plain bytes.
                        let synced = unsafe { run.s.regs.regs };
                        let io = unsafe { run.__bindgen_anon_1.io };
                        let ok = io
                            .data_offset
                            .checked_add(4)
                            .is_some_and(|end| end <= self.vcpu_mmap_size as u64);
                        let _reset = super::ResetKvmRunControls(run);
                        (synced, io, ok)
                    };
                    let entered_guest = super::regs_to_paused(&synced_regs) != POISON_GPRS;
                    let parsed = match parsed {
                        Err(e) => {
                            return Err((
                                crate::HyperlightError::VmmSysError(e),
                                e.errno() == libc::EINTR && entered_guest,
                            ));
                        }
                        Ok(p) => p,
                    };
                    if !entered_guest {
                        return Err((new_error!("KVM_RUN exited without syncing GPRs"), false));
                    }
                    let (port, value) = match parsed {
                        ParsedExit::IoOut(port, res) => (port, res.map_err(|e| (e, true))?),
                        ParsedExit::Other(desc) => {
                            return Err((new_error!("unexpected SMP exit: {desc}"), true));
                        }
                    };
                    if port == FORBIDDEN_PIO_PORT
                        || io.direction != kvm_bindings::KVM_EXIT_IO_OUT as u8
                        || io.size != 4
                        || io.count != 1
                        || io.port != port
                        || !data_end_ok
                    {
                        return Err((
                            new_error!("SMP port {port} violated scalar 32-bit OUT framing"),
                            true,
                        ));
                    }
                    Ok((
                        port,
                        value,
                        super::OwedOut {
                            port,
                            old_regs: synced_regs,
                            worker_tid,
                            kvm_run_addr,
                        },
                    ))
                });
                match outcome {
                    Ok(inner) => inner,
                    Err(mem_err) => Err((mem_err.into(), false)),
                }
            },
            |exit, queue| {
                let (port, value, next_owed) = match exit {
                    Ok(triple) => triple,
                    Err((err, cleared_prior_out)) => {
                        if cleared_prior_out {
                            *owed_out = None;
                            *installed_without_entry = false;
                        }
                        return Err(err);
                    }
                };
                *installed_without_entry = false;
                *owed_out = Some(next_owed);
                if port == OutBAction::VirtqNotify as u16 && value == 0 {
                    let mut mux = hyperlight_common::stream::Mux::new(
                        hyperlight_common::stream::Side::Host,
                        hyperlight_common::stream::DEFAULT_WINDOW,
                    );
                    let mut encode_buffer = Vec::new();
                    crate::sandbox::outb::handle_g2h(
                        queue,
                        layout.get_g2h_queue_dims(),
                        self.registry,
                        &mut mux,
                        &mut encode_buffer,
                        false,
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
                                #[cfg(test)]
                                self.msi_count,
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
    ) -> Result<FrozenContinuation> {
        let abort = self.epoch.arm_abort_guard();
        let mut owed_out: Option<super::OwedOut> = None;
        let mut installed_without_entry = false;
        let mut unclaimed_park: Option<Option<Instant>> = None;
        let mut claimed_park_needs_install = false;

        if let Some(ApPark::RetiredUnclaimed { deadline }) = ap.park {
            match worker.wait_parked(deadline)? {
                ParkExit::Closed => {
                    unclaimed_park = Some(deadline);
                }
                ParkExit::Woken | ParkExit::Deadline => {
                    ap.park = None;
                    if self.epoch.is_closed() {
                        claimed_park_needs_install = true;
                    } else {
                        install_ap_resume_regs(&cpu.fd, cpu.id, ap)?;
                        installed_without_entry = true;
                    }
                }
            }
        }

        if unclaimed_park.is_none() && !claimed_park_needs_install {
            loop {
                match self.step(
                    cpu,
                    &mut worker,
                    &mut owed_out,
                    &mut installed_without_entry,
                ) {
                    Err(crate::HyperlightError::ExecutionCanceledByHost()) => break,
                    Err(e) => return Err(e),
                    Ok(Action::Continue) => {
                        if self.epoch.is_closed() {
                            break;
                        }
                    }
                    Ok(Action::Park(deadline)) => match worker.wait_parked(deadline)? {
                        ParkExit::Closed => {
                            unclaimed_park = Some(deadline);
                            break;
                        }
                        ParkExit::Woken | ParkExit::Deadline => {
                            if self.epoch.is_closed() {
                                claimed_park_needs_install = true;
                                break;
                            }
                            let owed = owed_out
                                .take()
                                .ok_or_else(|| new_error!("missing owed AP ParkVcpu OUT"))?;
                            let mut owed_slot = Some(owed);
                            match worker.cycle(
                                || {
                                    let o = owed_slot.take().unwrap();
                                    cpu.complete_scalar_out(self.image, o, self.startup)
                                },
                                |res, _| res,
                            ) {
                                Ok(completed) => {
                                    completed?;
                                }
                                Err(crate::HyperlightError::ExecutionCanceledByHost())
                                    if owed_slot.is_some() =>
                                {
                                    owed_out = owed_slot;
                                    claimed_park_needs_install = true;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                            install_ap_resume_regs(&cpu.fd, cpu.id, ap)?;
                            ap.park = None;
                            installed_without_entry = true;
                        }
                    },
                    Ok(_) => return Err(new_error!("unexpected BSP action on AP")),
                }
            }
        }

        if self.epoch.killed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if self.epoch.aborted() {
            return Err(new_error!("SMP peer worker aborted"));
        }
        let mut settled = worker.settle_effects(|| self.kicks.fence_non_kill())?;
        if let Some(owed) = owed_out.take() {
            let startup = self.startup;
            let image = self.image;
            settled.complete_once(|_| cpu.complete_scalar_out(image, owed, startup).map(drop))?;
        }
        let continuation = if let Some(deadline) = unclaimed_park {
            ap.park = Some(ApPark::RetiredUnclaimed { deadline });
            FrozenContinuation::RetiredParkUnclaimed { deadline }
        } else if claimed_park_needs_install {
            install_ap_resume_regs(&cpu.fd, cpu.id, ap)?;
            ap.park = None;
            FrozenContinuation::ClaimedWakeInstalled
        } else if installed_without_entry {
            FrozenContinuation::ClaimedWakeInstalled
        } else {
            ap.park = None;
            FrozenContinuation::RunningOrInterrupted
        };
        settled.mark_stopped()?;
        abort.disarm();
        Ok(continuation)
    }
}

impl Image {
    #[allow(deprecated)]
    fn prepare_with_scratch(
        &self,
        kvm: &Kvm,
        cfg: &SandboxConfiguration,
        reuse: Option<super::image::Backing>,
        initrd: Option<&Initrd>,
    ) -> Result<Machine> {
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let mut scratch = ExclusiveSharedMemory::new(size)?;
        self.initialize_scratch(&mut scratch)?;
        let host = scratch.build().0;
        let token = host.acquire_scratch_lease()?;
        let (queues, h2g, control, mailbox) = bind_smp_queues(&self.layout, &host, token)?;
        let gpa = scratch_base_gpa(size);
        let partition = Partition::new(kvm, count, control, gpa, cfg)?;
        let partition = self.attach(partition, reuse, initrd)?;
        let cpus = queues
            .into_iter()
            .enumerate()
            .map(|(i, queue)| Ok((partition.cpu(i as u8)?.fd, queue, None)))
            .collect::<Result<_>>()?;
        Ok(Machine {
            continuations: vec![None; count],
            cpus,
            mailbox,
            partition,
            host,
            h2g,
            wakes: 0,
            next_cid: 1,
            dispatch: None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApPark {
    RetiredUnclaimed { deadline: Option<Instant> },
}

struct Ap {
    resume: u64,
    stack: u64,
    argument: u64,
    park: Option<ApPark>,
    last_continuation: Option<FrozenContinuation>,
}

struct Machine {
    continuations: Vec<Option<FrozenContinuation>>,
    // Close vCPU fds before releasing the VM and its memory slots.
    cpus: Vec<(VcpuFd, G2hConsumer, Option<Ap>)>,
    mailbox: HostSharedMemory,
    partition: Partition,
    host: HostSharedMemory,
    h2g: H2gConsumer,
    wakes: u8,
    next_cid: u32,
    dispatch: Option<(u64, u64)>,
}

impl Machine {
    fn freeze_scratch(&self) -> Result<FrozenScratch> {
        if self
            .partition
            .kicks
            .targets
            .iter()
            .any(|target| target.lock().is_some())
        {
            return Err(new_error!("stopped cut retains a signal target"));
        }
        Ok(self.host.freeze_partition(&self.partition.scratch)?)
    }

    fn into_backing(self) -> Option<super::image::Backing> {
        let Self {
            cpus, partition, ..
        } = self;
        drop(cpus);
        partition.into_backing()
    }

    fn run(
        &mut self,
        (interrupt, op_id): (&SmpInterrupt, u64),
        image: &Image,
        kvm: &Kvm,
        registry: &FunctionRegistry,
        deadline: Instant,
        #[cfg(test)] wait_for_park: bool,
    ) -> Result<kvm_regs> {
        let partition = &mut self.partition;
        partition.kicks.reset_for_epoch()?;
        partition.epoch = std::sync::Arc::new(super::Epoch::new(partition.count, &self.host)?);
        let dyn_kicks: std::sync::Arc<dyn EpochKicker> = partition.kicks.clone();
        interrupt.activate(
            op_id,
            std::sync::Arc::downgrade(&partition.epoch),
            std::sync::Arc::downgrade(&dyn_kicks),
        )?;
        let epoch = partition.epoch.clone();
        let startup = self.dispatch.is_none();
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
            #[cfg(test)]
            msi_count: &partition.msi_count,
            vcpu_mmap_size: partition.vcpu_mmap_size,
            registry,
            startup,
            image,
            online: AtomicU8::new(online),
            ipi_slots: (0..partition.count)
                .map(|_| parking_lot::Mutex::new([None; 256]))
                .collect(),
            deadline,
        };
        let boot = &boot;
        let root = image.layout.get_pt_base_gpa();
        let mut cpus = std::mem::take(&mut self.cpus)
            .into_iter()
            .enumerate()
            .map(|(id, (fd, queue, ap))| (partition.bind(id as u8, fd), queue, ap))
            .collect::<Vec<_>>();
        let ((bsp, queue, _), aps) = cpus
            .split_first_mut()
            .ok_or_else(|| new_error!("missing BSP"))?;
        if let Some((rip, rsp)) = self.dispatch {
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
        }
        let mut worker = epoch.admit(0, queue)?;
        let (out, done) = mpsc::channel();
        let mut aps: Vec<_> = aps.iter_mut().map(Some).collect();
        let result = std::thread::scope(|scope| {
            scope.spawn(move || {
                let _completion = WorkerCompletion(&out);
                let bsp_abort = boot.epoch.arm_abort_guard();
                let result = (|| {
                    let mut launch = |id: usize, start: Option<[u64; 8]>| -> Result<()> {
                        let (cpu, queue, ap) = aps
                            .get_mut(id - 1)
                            .and_then(Option::take)
                            .ok_or_else(|| new_error!("AP {id} already started"))?;
                        if let Some(block) = start {
                            let (regs, gs, resume) = image.ap_registers(id as u8, block)?;
                            cpu.boot_long_mode(kvm, root, regs, gs, image.cpl0_syscall_entry)?;
                            *ap = Some(Ap {
                                resume,
                                stack: regs.rsp,
                                argument: regs.rsi,
                                park: None,
                                last_continuation: None,
                            });
                        }
                        let ap = ap
                            .as_mut()
                            .ok_or_else(|| new_error!("AP {id} not initialized"))?;
                        ap.last_continuation = None;
                        let worker = boot.epoch.admit(id, queue)?;
                        boot.online.fetch_or(1 << id, Ordering::Release);
                        let out = out.clone();
                        scope.spawn(move || {
                            let _completion = WorkerCompletion(&out);
                            match boot.run_ap(cpu, worker, ap) {
                                Ok(cont) => {
                                    ap.last_continuation = Some(cont);
                                }
                                Err(crate::HyperlightError::ExecutionCanceledByHost()) => {}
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
                    let mut bsp_owed_out = None;
                    let mut bsp_installed = false;
                    loop {
                        match boot.step(bsp, &mut worker, &mut bsp_owed_out, &mut bsp_installed)? {
                            Action::Halt => {
                                #[cfg(all(test, not(loom)))]
                                if wait_for_park {
                                    boot.epoch.wait_for_parked_aps(
                                        boot.online.load(Ordering::Acquire) & !1,
                                        deadline,
                                    )?;
                                }
                                let owed = bsp_owed_out
                                    .take()
                                    .ok_or_else(|| new_error!("missing owed BSP Halt OUT"))?;
                                boot.epoch.finish_runs(
                                    Instant::now() + Duration::from_secs(2),
                                    |mask| boot.kicks.send(mask),
                                )?;
                                let mut settled =
                                    worker.settle_effects(|| boot.kicks.fence_non_kill())?;
                                let regs = settled.complete_once(|_| {
                                    bsp.complete_scalar_out(boot.image, owed, boot.startup)
                                })?;
                                settled.mark_stopped()?;
                                bsp_abort.disarm();
                                break Ok(regs);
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
            if !matches!(result, Ok(Ok(_))) {
                let stop = Instant::now() + Duration::from_secs(2);
                let _ = epoch.cancel_runs(stop, |mask| boot.kicks.send_raw(mask));
            }
            result?
        });
        let settled_wakes = epoch.verify_all_stopped();
        self.cpus = cpus
            .into_iter()
            .map(|(cpu, queue, ap)| (cpu.fd, queue, ap))
            .collect();
        if epoch.killed() {
            let _ = epoch.wait_idle();
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let regs = result?;
        for late in done {
            late?;
        }
        self.wakes = settled_wakes?;
        let mut next_cont = vec![None; self.cpus.len()];
        next_cont[0] = (!startup).then_some(FrozenContinuation::CompletedBspHalt);
        for (i, (_, _, ap)) in self.cpus.iter().enumerate().skip(1) {
            next_cont[i] = ap.as_ref().and_then(|a| a.last_continuation);
        }
        self.continuations = next_cont;
        Ok(regs)
    }
}

#[allow(deprecated)]
pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: std::sync::Arc<FunctionRegistry>,
    approved_stopped_move_profile: Option<StoppedMoveGuestProfile>,
    external_resources_clean: Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    machine: Option<Machine>,
    kvm: Kvm,
    image: std::sync::Arc<Image>,
    cfg: SandboxConfiguration,
    interrupt: std::sync::Arc<SmpInterrupt>,
}

#[allow(deprecated)]
impl SmpSandbox {
    pub(crate) fn registry(&self) -> &std::sync::Arc<FunctionRegistry> {
        &self.registry
    }

    pub(crate) fn set_approved_stopped_move_profile(
        &mut self,
        profile: Option<StoppedMoveGuestProfile>,
    ) {
        self.approved_stopped_move_profile = profile;
    }

    pub(crate) fn set_external_resources_clean_guard(
        &mut self,
        guard: Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        self.external_resources_clean = guard;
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
            approved_stopped_move_profile: None,
            external_resources_clean: None,
            #[cfg(test)]
            wait_for_park: false,
            machine: None,
            image: std::sync::Arc::new(image),
            kvm,
            cfg,
            interrupt: std::sync::Arc::new(SmpInterrupt::new()),
        })
    }

    #[cfg(test)]
    pub(super) fn sibling(&self) -> Result<Self> {
        Ok(Self {
            initrd: self.initrd.clone(),
            registry: self.registry.clone(),
            approved_stopped_move_profile: self.approved_stopped_move_profile,
            external_resources_clean: self.external_resources_clean.clone(),
            wait_for_park: self.wait_for_park,
            machine: None,
            image: self.image.clone(),
            kvm: Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?,
            cfg: self.cfg,
            interrupt: std::sync::Arc::new(SmpInterrupt::new()),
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

    #[cfg(test)]
    pub(super) fn image_views(&self) -> Vec<(usize, &[u8])> {
        let Some(backing) = self
            .machine
            .as_ref()
            .and_then(|m| m.partition.image.as_ref())
        else {
            return Vec::new();
        };
        // SAFETY: `&self` excludes `boot` and `call` for the slices' lifetime.
        unsafe { backing.views(&self.image) }
    }

    #[cfg(test)]
    pub(super) fn msi_count(&self) -> usize {
        self.machine
            .as_ref()
            .map_or(0, |m| m.partition.msi_count.load(Ordering::Relaxed))
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn cpu_in_run(&self, id: usize) -> impl Fn() -> bool + use<> {
        let interrupt = self.interrupt.clone();
        move || interrupt.active_kicks().is_some_and(|k| k.has_target(id))
    }

    pub(crate) fn interrupt_handle(&self) -> std::sync::Arc<dyn InterruptHandle> {
        self.interrupt.clone()
    }

    /// Boot a fresh instance. Calls never enter this path.
    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<kvm_regs> {
        let reuse = self.machine.take().and_then(Machine::into_backing);
        let (machine, regs) = self.interrupt.operation(|op_id| {
            let mut machine = self.image.prepare_with_scratch(
                &self.kvm,
                &self.cfg,
                reuse,
                self.initrd.as_ref(),
            )?;
            let regs = machine.run(
                (&self.interrupt, op_id),
                &self.image,
                &self.kvm,
                &self.registry,
                deadline,
                #[cfg(test)]
                self.wait_for_park,
            )?;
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
            machine.dispatch = Some((regs.rax, regs.rsp));
            machine.continuations[0] = Some(FrozenContinuation::CompletedBspHalt);
            Ok((machine, regs))
        })?;
        self.machine = Some(machine);
        Ok(regs)
    }

    pub(crate) fn call(
        &mut self,
        call: FunctionCall,
        deadline: Instant,
    ) -> Result<FunctionCallResult> {
        let mut machine = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let mut unchanged = false;
        let result = self.interrupt.operation(|op_id| {
            let cid = crate::mem::mgr::write_bsp_call(
                &mut machine.h2g,
                self.image.layout.get_h2g_buffer_size(),
                &mut machine.next_cid,
                call,
            )
            .inspect_err(|e| unchanged = !e.is_poison_error())?;
            machine.run(
                (&self.interrupt, op_id),
                &self.image,
                &self.kvm,
                &self.registry,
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

    /// Capture a linear 1-to-1 [`PausedMachine`] and revoke the source partition.
    pub(crate) fn pause_to_token(&mut self) -> Result<PausedMachine> {
        if self.machine.is_none() {
            return Err(crate::HyperlightError::UnrecoverableSandbox);
        }
        let interrupt = self.interrupt.clone();
        interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let (src_epoch, src_kicks) = {
                let m = this
                    .machine
                    .as_ref()
                    .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
                (m.partition.epoch.clone(), m.partition.kicks.clone())
            };
            let dyn_kicks: std::sync::Arc<dyn EpochKicker> = src_kicks.clone();
            interrupt.begin_staging(
                op_id,
                std::sync::Arc::downgrade(&src_epoch),
                std::sync::Arc::downgrade(&dyn_kicks),
            )?;
            let inner = this.capture_stopped_inner()?;
            let paused = PausedMachine::new(inner)?;
            interrupt.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
            this.machine = None;
            interrupt.check_not_cancelled(op_id)?;
            Ok(paused)
        })
    }

    /// Consume a linear [`PausedMachine`] and install its destination VM under this
    /// sandbox's persistent [`InterruptHandle`], preserving `snapshot_generation`.
    pub(crate) fn resume_from_token(&mut self, paused: PausedMachine) -> Result<()> {
        let interrupt = self.interrupt.clone();
        interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let inner = paused.consume()?;
            let prev = this
                .machine
                .as_ref()
                .map(|m| (m.partition.epoch.clone(), m.partition.kicks.clone()));
            let (src_epoch_weak, src_kicks_weak) = match &prev {
                Some((e, k)) => {
                    let dyn_k: std::sync::Arc<dyn EpochKicker> = k.clone();
                    (
                        std::sync::Arc::downgrade(e),
                        std::sync::Arc::downgrade(&dyn_k),
                    )
                }
                None => (
                    std::sync::Weak::new(),
                    std::sync::Weak::<super::Kicks>::new() as _,
                ),
            };
            interrupt.begin_staging(op_id, src_epoch_weak, src_kicks_weak)?;
            let candidate = this.stage_paused_inner(&inner)?;
            this.install_staged_machine(&interrupt, op_id, prev.as_ref(), candidate)
        })
    }

    /// Atomically move the stopped partition to an independent KVM VM instance
    /// under the persistent [`InterruptHandle`].
    pub(crate) fn live_move(&mut self) -> Result<()> {
        if self.machine.is_none() {
            return Err(crate::HyperlightError::UnrecoverableSandbox);
        }
        let interrupt = self.interrupt.clone();
        interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let prev = {
                let m = this
                    .machine
                    .as_ref()
                    .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
                (m.partition.epoch.clone(), m.partition.kicks.clone())
            };
            let dyn_src: std::sync::Arc<dyn EpochKicker> = prev.1.clone();
            interrupt.begin_staging(
                op_id,
                std::sync::Arc::downgrade(&prev.0),
                std::sync::Arc::downgrade(&dyn_src),
            )?;
            let inner = this.capture_stopped_inner()?;
            let candidate = this.stage_paused_inner(&inner)?;
            this.install_staged_machine(&interrupt, op_id, Some(&prev), candidate)
        })
    }

    fn install_staged_machine(
        &mut self,
        interrupt: &SmpInterrupt,
        op_id: u64,
        prev: Option<&(std::sync::Arc<super::Epoch>, std::sync::Arc<super::Kicks>)>,
        candidate: Machine,
    ) -> Result<()> {
        interrupt.commit_replacing(
            op_id,
            prev.map(|(e, _)| e.as_ref()),
            prev.map(|(_, k)| k.as_ref() as &dyn EpochKicker),
        )?;
        self.machine = None;
        let dst_kicks: std::sync::Arc<dyn EpochKicker> = candidate.partition.kicks.clone();
        interrupt.enter_destination_barrier(
            op_id,
            std::sync::Arc::downgrade(&candidate.partition.epoch),
            std::sync::Arc::downgrade(&dst_kicks),
        )?;
        interrupt.check_not_cancelled(op_id)?;
        self.machine = Some(candidate);
        Ok(())
    }

    fn quarantine_source(&mut self) {
        if let Some(m) = self.machine.take() {
            m.partition.epoch.close_tombstone();
            m.partition.kicks.tombstone_kicks();
        }
    }

    fn capture_stopped_inner(&mut self) -> Result<PausedMachineInner> {
        use hyperlight_common::flatbuffer_wrappers::function_types::ValueType;
        use kvm_bindings::{KVM_MAX_CPUID_ENTRIES, Msrs, kvm_msr_entry};

        use crate::hypervisor::regs::MSR_TSC_DEADLINE;

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        PausedMachineConfig::verify_cpl0_policy(
            self.image.cpl0_syscall_entry,
            self.image.stopped_move_capable,
            self.image.elf_sha256,
            self.approved_stopped_move_profile,
        )?;
        verify_no_open_external_resources(
            &self.registry,
            self.external_resources_clean.as_deref(),
        )?;
        let has_get_tsc_hz = self.registry.function_signature("GetTscHz")
            == Some((&[], &[ValueType::ULong] as &[ValueType]));
        let supported_msrs = self
            .kvm
            .get_msr_index_list()
            .map_err(|e| new_error!("list KVM MSRs for stopped capture: {e}"))?;
        let check_tsc_deadline = supported_msrs.as_slice().contains(&MSR_TSC_DEADLINE);

        let (profile, dispatch, wakes, next_cid, continuations, cont_tags, virtq, scratch, image) = {
            let m = self
                .machine
                .as_mut()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let profile = m.partition.capability_profile();
            if !profile.apicv_disabled {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "stopped-machine live move requires x86-64 KVM split-irqchip with enable_apicv=N",
                });
            }
            let dispatch = m
                .dispatch
                .ok_or_else(|| invalid("BSP has not initialized"))?;
            let count = self.image.layout.get_transport_arena().num_vcpus();
            if m.cpus.len() != count || m.continuations.len() != count {
                return Err(invalid("partition vCPU count mismatch"));
            }
            let mut continuations = Vec::with_capacity(count);
            let mut cont_tags = Vec::with_capacity(count);
            for (id, ((fd, _, ap), cont)) in m.cpus.iter().zip(&m.continuations).enumerate() {
                if !super::has_vcpu_tsc_offset(fd) {
                    return Err(crate::HyperlightError::NotSupported {
                        reason: "KVM vCPU lacks KVM_VCPU_TSC_OFFSET device attribute",
                    });
                }
                let cont = (*cont).ok_or_else(|| invalid("vCPU lacks a stopped continuation"))?;
                let tag = match (id, cont, ap.as_ref()) {
                    (0, FrozenContinuation::CompletedBspHalt, None) => {
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: dispatch.0,
                            dispatch_rsp: dispatch.1,
                        }
                    }
                    (i, FrozenContinuation::RunningOrInterrupted, Some(ap)) if i > 0 => {
                        ContinuationTag::RunningOrInterrupted {
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    (i, FrozenContinuation::RetiredParkUnclaimed { deadline }, Some(ap))
                        if i > 0 =>
                    {
                        ContinuationTag::RetiredParkUnclaimed {
                            timed: deadline.is_some(),
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    (i, FrozenContinuation::ClaimedWakeInstalled, Some(ap)) if i > 0 => {
                        ContinuationTag::ClaimedWakeInstalled {
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    _ => return Err(invalid("offline AP or invalid per-vCPU continuation role")),
                };
                continuations.push(cont);
                cont_tags.push(tag);
            }

            let epoch = m.partition.epoch.clone();
            let _idle = epoch.freeze_idle()?;
            let virtq = crate::mem::virtq::export_smp_queues(
                &self.image.layout,
                &m.h2g,
                m.cpus.iter().map(|(_, q, _)| q),
            )?;
            let frozen = m.freeze_scratch()?;
            let scratch =
                frozen.with_slice(crate::sandbox::snapshot::paused::SparsePageBlob::from_slice)?;
            // SAFETY: `_idle` and `frozen` exclude all workers and callbacks.
            let image = unsafe { m.partition.capture_live_image_sparse(&self.image)? };
            (
                profile,
                dispatch,
                m.wakes,
                m.next_cid,
                continuations,
                cont_tags,
                virtq,
                scratch,
                image,
            )
        };

        let read_result = (|| -> Result<Vec<PausedVcpuState>> {
            let m = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let _idle = m.partition.epoch.freeze_idle()?;
            let count = m.cpus.len();

            // Step 1: `KVM_GET_MP_STATE` across CPU 0..count.
            let mut mp_states = Vec::with_capacity(count);
            for (id, (fd, _, _)) in m.cpus.iter().enumerate() {
                let mp = fd
                    .get_mp_state()
                    .map_err(|e| new_error!("capture Step 1 MP_STATE vCPU {id}: {e}"))?
                    .mp_state;
                if mp != kvm_bindings::KVM_MP_STATE_RUNNABLE {
                    return Err(invalid("source vCPU is not KVM_MP_STATE_RUNNABLE"));
                }
                mp_states.push(mp);
            }

            // Step 2: `KVM_GET_VCPU_EVENTS` across CPU 0..count.
            let mut events_vec = Vec::with_capacity(count);
            for (id, (fd, _, _)) in m.cpus.iter().enumerate() {
                let ev = fd
                    .get_vcpu_events()
                    .map_err(|e| new_error!("capture Step 2 VCPU_EVENTS vCPU {id}: {e}"))?;
                let paused_ev = PausedVcpuEvents {
                    exception_injected: ev.exception.injected,
                    exception_nr: ev.exception.nr,
                    exception_has_error_code: ev.exception.has_error_code,
                    exception_pending: ev.exception.pending,
                    exception_error_code: ev.exception.error_code,
                    exception_has_payload: ev.exception_has_payload,
                    exception_payload: ev.exception_payload,
                    interrupt_injected: ev.interrupt.injected,
                    interrupt_nr: ev.interrupt.nr,
                    interrupt_soft: ev.interrupt.soft,
                    interrupt_shadow: ev.interrupt.shadow,
                    nmi_injected: ev.nmi.injected,
                    nmi_pending: ev.nmi.pending,
                    nmi_masked: ev.nmi.masked,
                    sipi_vector: ev.sipi_vector,
                    flags: ev.flags,
                    smi_smm: ev.smi.smm,
                    smi_pending: ev.smi.pending,
                    smi_smm_inside_nmi: ev.smi.smm_inside_nmi,
                    smi_latched_init: ev.smi.latched_init,
                    triple_fault_pending: ev.triple_fault.pending,
                };
                if !matches!(cont_tags[id], ContinuationTag::RunningOrInterrupted { .. })
                    && (paused_ev.exception_pending != 0 || paused_ev.exception_injected != 0)
                {
                    return Err(invalid(
                        "CompletedBspHalt/Park continuation has pending or injected exception",
                    ));
                }
                events_vec.push(paused_ev);
            }

            // Step 3: `KVM_GET_LAPIC` across CPU 0..count, asserting `TMICT == 0 && TMCCT == 0`.
            let mut lapics = Vec::with_capacity(count);
            for (id, (fd, _, _)) in m.cpus.iter().enumerate() {
                let lapic = fd
                    .get_lapic()
                    .map_err(|e| new_error!("capture Step 3 LAPIC vCPU {id}: {e}"))?;
                if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                    return Err(invalid("source vCPU has nonzero LAPIC TMICT or TMCCT"));
                }
                lapics.push(lapic.regs.map(|b| b as u8).to_vec());
            }

            // Step 4: `KVM_GET_REGS` + raw `KVM_GET_SREGS2` across CPU 0..count.
            let mut regs_and_sregs2 = Vec::with_capacity(count);
            for (id, (fd, _, _)) in m.cpus.iter().enumerate() {
                let regs = fd
                    .get_regs()
                    .map_err(|e| new_error!("capture Step 4 REGS vCPU {id}: {e}"))?;
                let sregs2 = super::get_sregs2(fd)?;
                // SAFETY: `get_sregs2` zero-initializes all 320 bytes before the ioctl.
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        (&raw const sregs2).cast::<u8>(),
                        size_of::<kvm_bindings::kvm_sregs2>(),
                    )
                }
                .to_vec();
                regs_and_sregs2.push((super::regs_to_paused(&regs), raw));
            }

            // Step 5: `XCRS`, `max(4096, xsave2_len)` `XSAVE2`, `DEBUGREGS`, 10-MSR manifest + `0x3B == 0`,
            // recorded `CPUID2`, and per-vCPU `KVM_GET_TSC_KHZ` + `KVM_VCPU_TSC_OFFSET`.
            let mut query_indices = Vec::with_capacity(STOPPED_MOVE_MSR_MANIFEST.len() + 2);
            query_indices.extend_from_slice(&STOPPED_MOVE_MSR_MANIFEST);
            query_indices.push(MSR_IA32_TSC_ADJUST_INDEX);
            if check_tsc_deadline {
                query_indices.push(MSR_TSC_DEADLINE);
            }

            let mut vcpus = Vec::with_capacity(count);
            for id in 0..count {
                let fd = &m.cpus[id].0;
                let xcrs = fd
                    .get_xcrs()
                    .map_err(|e| new_error!("capture Step 5 XCRS vCPU {id}: {e}"))?;
                let nr_xcrs = usize::try_from(xcrs.nr_xcrs)?;
                if nr_xcrs > xcrs.xcrs.len() {
                    return Err(invalid("KVM returned out-of-bounds nr_xcrs"));
                }
                let xcrs_list = xcrs.xcrs[..nr_xcrs]
                    .iter()
                    .map(|x| PausedXcr {
                        xcr: x.xcr,
                        value: x.value,
                    })
                    .collect();
                let xsave_words = super::get_xsave2(fd, profile.xsave2_len)?;
                let dregs = fd
                    .get_debug_regs()
                    .map_err(|e| new_error!("capture Step 5 DEBUGREGS vCPU {id}: {e}"))?;
                let msr_req: Vec<kvm_msr_entry> = query_indices
                    .iter()
                    .map(|&index| kvm_msr_entry {
                        index,
                        ..Default::default()
                    })
                    .collect();
                let mut msrs = Msrs::from_entries(&msr_req)
                    .map_err(|e| new_error!("build Step 5 MSR request: {e}"))?;
                if fd
                    .get_msrs(&mut msrs)
                    .map_err(|e| new_error!("capture Step 5 MSRS vCPU {id}: {e}"))?
                    != query_indices.len()
                {
                    return Err(invalid("incomplete Step 5 MSR read"));
                }
                let msr_slice = msrs.as_slice();
                let tsc_adjust = msr_slice[STOPPED_MOVE_MSR_MANIFEST.len()].data;
                if tsc_adjust != 0 {
                    return Err(invalid("source MSR_IA32_TSC_ADJUST (0x3B) is nonzero"));
                }
                if check_tsc_deadline && msr_slice[STOPPED_MOVE_MSR_MANIFEST.len() + 1].data != 0 {
                    return Err(invalid("source MSR_TSC_DEADLINE is armed"));
                }
                let manifest_msrs = msr_slice[..STOPPED_MOVE_MSR_MANIFEST.len()]
                    .iter()
                    .map(|e| PausedMsrEntry {
                        index: e.index,
                        data: e.data,
                    })
                    .collect();
                let cpuid = fd
                    .get_cpuid2(KVM_MAX_CPUID_ENTRIES)
                    .map_err(|e| new_error!("capture Step 5 CPUID2 vCPU {id}: {e}"))?
                    .as_slice()
                    .iter()
                    .map(|e| PausedCpuidEntry {
                        function: e.function,
                        index: e.index,
                        flags: e.flags,
                        eax: e.eax,
                        ebx: e.ebx,
                        ecx: e.ecx,
                        edx: e.edx,
                    })
                    .collect();
                let tsc_khz = fd
                    .get_tsc_khz()
                    .map_err(|e| new_error!("capture Step 5 TSC_KHZ vCPU {id}: {e}"))?;
                let tsc_offset = super::get_vcpu_tsc_offset(fd)?;
                let (regs, ref sregs2_bytes) = regs_and_sregs2[id];
                vcpus.push(PausedVcpuState {
                    id: u32::try_from(id)?,
                    mp_state: mp_states[id],
                    continuation: cont_tags[id],
                    events: events_vec[id],
                    lapic_bytes: std::mem::take(&mut lapics[id]),
                    regs,
                    sregs2_bytes: sregs2_bytes.clone(),
                    xcrs_flags: xcrs.flags,
                    xcrs: xcrs_list,
                    xsave_words,
                    debug_regs: PausedDebugRegs {
                        db: dregs.db,
                        dr6: dregs.dr6,
                        dr7: dregs.dr7,
                        flags: dregs.flags,
                    },
                    msrs: manifest_msrs,
                    tsc_adjust,
                    cpuid,
                    tsc_khz,
                    tsc_offset,
                });
            }
            Ok(vcpus)
        })();

        let vcpus = match read_result {
            Ok(vcpus) => vcpus,
            Err(err) => {
                self.quarantine_source();
                return Err(err);
            }
        };

        let layout = &self.image.layout;
        let config = PausedMachineConfig {
            media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
            image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
            scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
            format_version: PAUSED_MACHINE_FORMAT_VERSION,
            guest_features: self.image.guest_features,
            elf_sha256: self.image.elf_sha256,
            image_sha256: image.compute_sha256(),
            scratch_sha256: scratch.compute_sha256(),
            initrd_gpa_and_sha256: self.initrd.as_ref().map(Initrd::gpa_and_sha256),
            cpl0_syscall_entry: self.image.cpl0_syscall_entry,
            scratch_size: layout.get_scratch_size(),
            transport: [
                layout.get_g2h_queue_size(),
                layout.get_h2g_queue_size(),
                layout.get_g2h_pool_pages(),
                layout.get_h2g_pool_pages(),
                layout.get_g2h_buffer_size(),
                layout.get_h2g_buffer_size(),
            ],
            num_vcpus: vcpus.len() as u32,
            wakes,
            next_cid,
            dispatch,
            has_get_tsc_hz,
            profile,
            virtq,
            vcpus,
        };
        if let Err(err) = config.validate_with_image(
            layout,
            self.image.elf_sha256,
            self.image.stopped_move_capable,
            self.approved_stopped_move_profile,
            |va, writable, executable| self.image.contains(va, writable, executable),
        ) {
            self.quarantine_source();
            return Err(err);
        }

        Ok(PausedMachineInner {
            config,
            host_functions: self.registry.as_ref().into(),
            image,
            scratch,
            continuations,
        })
    }

    fn stage_paused_inner(&self, inner: &PausedMachineInner) -> Result<Machine> {
        use kvm_bindings::{
            CpuId, KVM_CAP_XSAVE2, KVM_MP_STATE_RUNNABLE, Msrs, kvm_cpuid_entry2, kvm_debugregs,
            kvm_lapic_state, kvm_mp_state, kvm_msr_entry, kvm_sregs2, kvm_vcpu_events, kvm_xcr,
            kvm_xcrs,
        };
        use kvm_ioctls::Cap;

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        if !super::probe_intel_apicv_disabled() {
            return Err(crate::HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip with enable_apicv=N",
            });
        }
        crate::sandbox::snapshot::validate_host_functions(&inner.host_functions, &self.registry)?;
        verify_no_open_external_resources(
            &self.registry,
            self.external_resources_clean.as_deref(),
        )?;
        inner.config.validate_with_image(
            &self.image.layout,
            self.image.elf_sha256,
            self.image.stopped_move_capable,
            self.approved_stopped_move_profile,
            |va, writable, executable| self.image.contains(va, writable, executable),
        )?;
        if self.initrd.as_ref().map(Initrd::gpa_and_sha256) != inner.config.initrd_gpa_and_sha256 {
            return Err(invalid("destination initrd differs from paused machine"));
        }

        let size = self.image.layout.get_scratch_size();
        inner.scratch.validate_with_len(size)?;
        inner.image.validate_with_len(self.image.baseline_len())?;
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let mut scratch = ExclusiveSharedMemory::new(size)?;
        inner
            .scratch
            .apply_to_fresh_zeroed(scratch.as_mut_slice())?;
        let host = scratch.build().0;
        let token = host.acquire_scratch_lease()?;
        let (mut queues, mut h2g, control, mailbox) =
            bind_smp_queues(&self.image.layout, &host, token)?;
        crate::mem::virtq::import_smp_queues(
            &self.image.layout,
            &inner.config.virtq,
            &mut h2g,
            queues.iter_mut(),
        )?;

        // Step 1: Create destination VM with matched capabilities and DISABLE_QUIRKS2.
        let gpa = scratch_base_gpa(size);
        let partition = Partition::new_with_quirks(
            &self.kvm,
            count,
            control,
            gpa,
            &self.cfg,
            Some(inner.config.profile.disabled_quirks2),
        )?;
        if !partition.apicv_disabled || partition.xsave2_len != inner.config.profile.xsave2_len {
            return Err(invalid(
                "destination VM XSAVE2 length or APICv profile mismatch",
            ));
        }

        // Step 2: Register independent same-GPA memslots, create vCPUs, install recorded CPUID2,
        // and install per-vCPU `KVM_SET_TSC_KHZ` strictly before `KVM_VCPU_TSC_OFFSET`.
        let partition = self
            .image
            .attach_paused(partition, &inner.image, self.initrd.as_ref())?;
        let mut fds = Vec::with_capacity(count);
        for (id, vcpu_cfg) in inner.config.vcpus.iter().enumerate() {
            let mut cpu = partition.cpu(id as u8)?;
            {
                let run = cpu.fd.get_kvm_run();
                let _reset = super::ResetKvmRunControls(run);
            }
            let cpuid_entries: Vec<kvm_cpuid_entry2> = vcpu_cfg
                .cpuid
                .iter()
                .map(|e| kvm_cpuid_entry2 {
                    function: e.function,
                    index: e.index,
                    flags: e.flags,
                    eax: e.eax,
                    ebx: e.ebx,
                    ecx: e.ecx,
                    edx: e.edx,
                    ..Default::default()
                })
                .collect();
            let cpuid =
                CpuId::from_entries(&cpuid_entries).map_err(|e| new_error!("build CPUID2: {e}"))?;
            cpu.fd
                .set_cpuid2(&cpuid)
                .map_err(|e| new_error!("install recorded CPUID2 on vCPU {id}: {e}"))?;
            let post_cpuid_xsave2 = partition.vm.check_extension_raw(KVM_CAP_XSAVE2.into());
            if post_cpuid_xsave2 <= 0
                || post_cpuid_xsave2 as usize != inner.config.profile.xsave2_len
            {
                return Err(invalid(
                    "destination XSAVE2 size changed after KVM_SET_CPUID2",
                ));
            }
            if !super::has_vcpu_tsc_offset(&cpu.fd) {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "destination KVM vCPU lacks KVM_VCPU_TSC_OFFSET",
                });
            }
            let fresh_khz = cpu
                .fd
                .get_tsc_khz()
                .map_err(|e| new_error!("read fresh destination TSC_KHZ: {e}"))?;
            if fresh_khz != vcpu_cfg.tsc_khz && !self.kvm.check_extension(Cap::TscControl) {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "destination host TSC rate differs without hardware KVM_CAP_TSC_CONTROL",
                });
            }
            cpu.fd
                .set_tsc_khz(vcpu_cfg.tsc_khz)
                .map_err(|e| new_error!("set per-vCPU TSC_KHZ on vCPU {id}: {e}"))?;
            super::set_vcpu_tsc_offset(&cpu.fd, vcpu_cfg.tsc_offset)?;
            fds.push(cpu.fd);
        }

        // Step 3: Per-vCPU `SREGS2`, `XCRS`, `max(4096, xsave2_len)` `XSAVE`,
        // 10-MSR manifest (excluding `0x3B`), `DEBUGREGS`, then `REGS`.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(&inner.config.vcpus).enumerate() {
            // SAFETY: `kvm_sregs2` is a 320-byte plain C struct, and `validate_with_image` checked `sregs2_bytes.len() == 320`.
            let sregs2: kvm_sregs2 = unsafe {
                let mut zeroed: kvm_sregs2 = std::mem::MaybeUninit::zeroed().assume_init();
                std::ptr::copy_nonoverlapping(
                    vcpu_cfg.sregs2_bytes.as_ptr(),
                    (&raw mut zeroed).cast::<u8>(),
                    size_of::<kvm_sregs2>(),
                );
                zeroed
            };
            super::set_sregs2(fd, &sregs2)?;

            let mut xcrs = kvm_xcrs {
                nr_xcrs: u32::try_from(vcpu_cfg.xcrs.len())?,
                flags: 0,
                ..Default::default()
            };
            if vcpu_cfg.xcrs.len() > xcrs.xcrs.len() {
                return Err(invalid("too many XCR entries for KVM_SET_XCRS"));
            }
            for (dst, src) in xcrs.xcrs.iter_mut().zip(&vcpu_cfg.xcrs) {
                *dst = kvm_xcr {
                    xcr: src.xcr,
                    reserved: 0,
                    value: src.value,
                };
            }
            fd.set_xcrs(&xcrs)
                .map_err(|e| new_error!("install XCRS on vCPU {id}: {e}"))?;
            super::set_xsave_dynamic(fd, inner.config.profile.xsave2_len, &vcpu_cfg.xsave_words)?;

            let msr_entries: Vec<kvm_msr_entry> = vcpu_cfg
                .msrs
                .iter()
                .map(|e| kvm_msr_entry {
                    index: e.index,
                    data: e.data,
                    ..Default::default()
                })
                .collect();
            let msrs =
                Msrs::from_entries(&msr_entries).map_err(|e| new_error!("build MSRS: {e}"))?;
            if fd
                .set_msrs(&msrs)
                .map_err(|e| new_error!("install MSRS on vCPU {id}: {e}"))?
                != STOPPED_MOVE_MSR_MANIFEST.len()
            {
                return Err(invalid("KVM_SET_MSRS wrote fewer than manifest entries"));
            }

            let dregs = kvm_debugregs {
                db: vcpu_cfg.debug_regs.db,
                dr6: vcpu_cfg.debug_regs.dr6,
                dr7: vcpu_cfg.debug_regs.dr7,
                flags: 0,
                reserved: [0; 9],
            };
            fd.set_debug_regs(&dregs)
                .map_err(|e| new_error!("install DEBUGREGS on vCPU {id}: {e}"))?;
            fd.set_regs(&super::paused_to_regs(&vcpu_cfg.regs))
                .map_err(|e| new_error!("install REGS on vCPU {id}: {e}"))?;
        }

        // Step 4: `KVM_SET_LAPIC` on all vCPUs after `SREGS2`, with zero `signal_msi`.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(&inner.config.vcpus).enumerate() {
            let mut lapic = kvm_lapic_state::default();
            for (dst, &src) in lapic.regs.iter_mut().zip(&vcpu_cfg.lapic_bytes) {
                *dst = src as i8;
            }
            fd.set_lapic(&lapic)
                .map_err(|e| new_error!("install LAPIC on vCPU {id}: {e}"))?;
        }

        // Step 5: `KVM_SET_MP_STATE(RUNNABLE)` then `KVM_SET_VCPU_EVENTS` last.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(&inner.config.vcpus).enumerate() {
            fd.set_mp_state(kvm_mp_state {
                mp_state: KVM_MP_STATE_RUNNABLE,
            })
            .map_err(|e| new_error!("install MP_STATE on vCPU {id}: {e}"))?;
            let ev = &vcpu_cfg.events;
            // SAFETY: Zeroing initializes union/padding bytes of `kvm_vcpu_events`.
            let mut kvm_ev: kvm_vcpu_events =
                unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
            kvm_ev.exception.injected = ev.exception_injected;
            kvm_ev.exception.nr = ev.exception_nr;
            kvm_ev.exception.has_error_code = ev.exception_has_error_code;
            kvm_ev.exception.pending = ev.exception_pending;
            kvm_ev.exception.error_code = ev.exception_error_code;
            kvm_ev.exception_has_payload = ev.exception_has_payload;
            kvm_ev.exception_payload = ev.exception_payload;
            kvm_ev.interrupt.injected = ev.interrupt_injected;
            kvm_ev.interrupt.nr = ev.interrupt_nr;
            kvm_ev.interrupt.soft = ev.interrupt_soft;
            kvm_ev.interrupt.shadow = ev.interrupt_shadow;
            kvm_ev.nmi.injected = ev.nmi_injected;
            kvm_ev.nmi.pending = ev.nmi_pending;
            kvm_ev.nmi.masked = ev.nmi_masked;
            kvm_ev.sipi_vector = ev.sipi_vector;
            kvm_ev.flags = ev.flags;
            kvm_ev.smi.smm = ev.smi_smm;
            kvm_ev.smi.pending = ev.smi_pending;
            kvm_ev.smi.smm_inside_nmi = ev.smi_smm_inside_nmi;
            kvm_ev.smi.latched_init = ev.smi_latched_init;
            kvm_ev.triple_fault.pending = ev.triple_fault_pending;
            fd.set_vcpu_events(&kvm_ev)
                .map_err(|e| new_error!("install VCPU_EVENTS on vCPU {id}: {e}"))?;
        }

        // Semantic readback in 5-step getter order plus per-vCPU TSC kHz and offset.
        let mut query_indices = Vec::with_capacity(STOPPED_MOVE_MSR_MANIFEST.len() + 1);
        query_indices.extend_from_slice(&STOPPED_MOVE_MSR_MANIFEST);
        query_indices.push(MSR_IA32_TSC_ADJUST_INDEX);
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(&inner.config.vcpus).enumerate() {
            if fd
                .get_mp_state()
                .map_err(|e| new_error!("readback MP_STATE vCPU {id}: {e}"))?
                .mp_state
                != KVM_MP_STATE_RUNNABLE
            {
                return Err(invalid("staged vCPU MP_STATE readback is not RUNNABLE"));
            }
            let ev = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("readback VCPU_EVENTS vCPU {id}: {e}"))?;
            if (
                ev.exception.injected,
                ev.exception.pending,
                ev.exception.nr,
                ev.exception.has_error_code,
                ev.exception.error_code,
                ev.exception_has_payload,
                ev.exception_payload,
                ev.interrupt.injected,
                ev.interrupt.nr,
                ev.interrupt.shadow,
                ev.nmi.injected,
                ev.nmi.pending,
            ) != (
                vcpu_cfg.events.exception_injected,
                vcpu_cfg.events.exception_pending,
                vcpu_cfg.events.exception_nr,
                vcpu_cfg.events.exception_has_error_code,
                vcpu_cfg.events.exception_error_code,
                vcpu_cfg.events.exception_has_payload,
                vcpu_cfg.events.exception_payload,
                vcpu_cfg.events.interrupt_injected,
                vcpu_cfg.events.interrupt_nr,
                vcpu_cfg.events.interrupt_shadow,
                vcpu_cfg.events.nmi_injected,
                vcpu_cfg.events.nmi_pending,
            ) {
                return Err(invalid(
                    "staged vCPU VCPU_EVENTS semantic readback mismatch",
                ));
            }
            let lapic = fd
                .get_lapic()
                .map_err(|e| new_error!("readback LAPIC vCPU {id}: {e}"))?;
            if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                return Err(invalid("staged vCPU armed LAPIC timer on readback"));
            }
            for reg in [0x20usize, 0x80, 0xf0, 0x320]
                .into_iter()
                .chain((0..8).map(|w| 0x100 + 16 * w))
                .chain((0..8).map(|w| 0x180 + 16 * w))
                .chain((0..8).map(|w| 0x200 + 16 * w))
            {
                let got = [
                    lapic.regs[reg] as u8,
                    lapic.regs[reg + 1] as u8,
                    lapic.regs[reg + 2] as u8,
                    lapic.regs[reg + 3] as u8,
                ];
                if got != vcpu_cfg.lapic_bytes[reg..reg + 4] {
                    return Err(invalid("staged vCPU LAPIC register readback mismatch"));
                }
            }
            let regs = fd
                .get_regs()
                .map_err(|e| new_error!("readback REGS vCPU {id}: {e}"))?;
            if super::regs_to_paused(&regs) != vcpu_cfg.regs {
                return Err(invalid("staged vCPU REGS readback mismatch"));
            }
            let sregs2 = super::get_sregs2(fd)?;
            // SAFETY: `kvm_sregs2` is a 320-byte plain C struct, and `validate_with_image` checked length 320.
            let expected_sregs2: kvm_sregs2 = unsafe {
                let mut zeroed: kvm_sregs2 = std::mem::MaybeUninit::zeroed().assume_init();
                std::ptr::copy_nonoverlapping(
                    vcpu_cfg.sregs2_bytes.as_ptr(),
                    (&raw mut zeroed).cast::<u8>(),
                    size_of::<kvm_sregs2>(),
                );
                zeroed
            };
            let seg_eq = |a: &kvm_bindings::kvm_segment, b: &kvm_bindings::kvm_segment| {
                (
                    a.base, a.limit, a.selector, a.type_, a.present, a.dpl, a.db, a.s, a.l, a.g,
                    a.avl, a.unusable,
                ) == (
                    b.base, b.limit, b.selector, b.type_, b.present, b.dpl, b.db, b.s, b.l, b.g,
                    b.avl, b.unusable,
                )
            };
            if [
                sregs2.apic_base,
                sregs2.cr0,
                sregs2.cr2,
                sregs2.cr3,
                sregs2.cr4,
                sregs2.cr8,
                sregs2.efer,
                sregs2.fs.base,
                sregs2.gs.base,
            ] != [
                expected_sregs2.apic_base,
                expected_sregs2.cr0,
                expected_sregs2.cr2,
                expected_sregs2.cr3,
                expected_sregs2.cr4,
                expected_sregs2.cr8,
                expected_sregs2.efer,
                expected_sregs2.fs.base,
                expected_sregs2.gs.base,
            ] || (
                sregs2.cs.base,
                sregs2.cs.l,
                sregs2.cs.dpl,
                sregs2.cs.present,
                sregs2.gdt.base,
                sregs2.gdt.limit,
                sregs2.idt.base,
                sregs2.idt.limit,
            ) != (
                expected_sregs2.cs.base,
                expected_sregs2.cs.l,
                expected_sregs2.cs.dpl,
                expected_sregs2.cs.present,
                expected_sregs2.gdt.base,
                expected_sregs2.gdt.limit,
                expected_sregs2.idt.base,
                expected_sregs2.idt.limit,
            ) || !seg_eq(&sregs2.tr, &expected_sregs2.tr)
            {
                return Err(invalid("staged vCPU SREGS2 readback mismatch"));
            }
            let xcrs = fd
                .get_xcrs()
                .map_err(|e| new_error!("readback XCRS vCPU {id}: {e}"))?;
            for expected in &vcpu_cfg.xcrs {
                let nr = usize::try_from(xcrs.nr_xcrs)?;
                if !xcrs.xcrs[..nr.min(xcrs.xcrs.len())]
                    .iter()
                    .any(|x| x.xcr == expected.xcr && x.value == expected.value)
                {
                    return Err(invalid("staged vCPU XCRS readback mismatch"));
                }
            }
            let xsave_readback = super::get_xsave2(fd, inner.config.profile.xsave2_len)?;
            if xsave_readback != vcpu_cfg.xsave_words {
                return Err(invalid("staged vCPU XSAVE2 readback mismatch"));
            }
            let dregs = fd
                .get_debug_regs()
                .map_err(|e| new_error!("readback DEBUGREGS vCPU {id}: {e}"))?;
            if (dregs.db, dregs.dr6, dregs.dr7)
                != (
                    vcpu_cfg.debug_regs.db,
                    vcpu_cfg.debug_regs.dr6,
                    vcpu_cfg.debug_regs.dr7,
                )
            {
                return Err(invalid("staged vCPU DEBUGREGS readback mismatch"));
            }
            let msr_req: Vec<kvm_msr_entry> = query_indices
                .iter()
                .map(|&index| kvm_msr_entry {
                    index,
                    ..Default::default()
                })
                .collect();
            let mut msrs =
                Msrs::from_entries(&msr_req).map_err(|e| new_error!("build readback MSRS: {e}"))?;
            if fd
                .get_msrs(&mut msrs)
                .map_err(|e| new_error!("readback MSRS vCPU {id}: {e}"))?
                != query_indices.len()
            {
                return Err(invalid("incomplete MSRS readback"));
            }
            let msr_slice = msrs.as_slice();
            if msr_slice[STOPPED_MOVE_MSR_MANIFEST.len()].data != 0
                || msr_slice[..STOPPED_MOVE_MSR_MANIFEST.len()]
                    .iter()
                    .zip(&vcpu_cfg.msrs)
                    .any(|(got, exp)| got.index != exp.index || got.data != exp.data)
            {
                return Err(invalid("staged vCPU MSRS or TSC_ADJUST readback mismatch"));
            }
            let got_khz = fd
                .get_tsc_khz()
                .map_err(|e| new_error!("readback TSC_KHZ vCPU {id}: {e}"))?;
            let got_offset = super::get_vcpu_tsc_offset(fd)?;
            if got_khz != vcpu_cfg.tsc_khz || got_offset != vcpu_cfg.tsc_offset {
                return Err(invalid(
                    "staged vCPU TSC_KHZ or TSC_OFFSET readback mismatch",
                ));
            }
        }

        let mut cpus = Vec::with_capacity(count);
        for (id, ((fd, queue), (&cont, vcpu_cfg))) in fds
            .into_iter()
            .zip(queues)
            .zip(inner.continuations.iter().zip(&inner.config.vcpus))
            .enumerate()
        {
            let ap = if id == 0 {
                None
            } else {
                let (resume, stack, argument) = vcpu_cfg
                    .continuation
                    .ap_resume_tuple()
                    .ok_or_else(|| invalid("AP lacks resume tuple"))?;
                let park = match (cont, vcpu_cfg.continuation) {
                    (
                        FrozenContinuation::RetiredParkUnclaimed { deadline },
                        ContinuationTag::RetiredParkUnclaimed { .. },
                    ) => Some(ApPark::RetiredUnclaimed { deadline }),
                    (
                        FrozenContinuation::ClaimedWakeInstalled,
                        ContinuationTag::ClaimedWakeInstalled { .. },
                    )
                    | (
                        FrozenContinuation::RunningOrInterrupted,
                        ContinuationTag::RunningOrInterrupted { .. },
                    ) => None,
                    _ => return Err(invalid("inconsistent AP continuation metadata")),
                };
                Some(Ap {
                    resume,
                    stack,
                    argument,
                    park,
                    last_continuation: Some(cont),
                })
            };
            cpus.push((fd, queue, ap));
        }

        Ok(Machine {
            continuations: inner.continuations.iter().copied().map(Some).collect(),
            cpus,
            mailbox,
            partition,
            host,
            h2g,
            wakes: inner.config.wakes,
            next_cid: inner.config.next_cid,
            dispatch: Some(inner.config.dispatch),
        })
    }
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        self.interrupt.mark_dropped();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let interrupt = SmpInterrupt::new();
        assert!(matches!(
            interrupt.operation(|_| {
                assert!(interrupt.kill());
                assert!(!interrupt.kill());
                Err::<(), _>(new_error!("setup stopped"))
            }),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(!interrupt.kill());
        assert!(interrupt.operation(|_| Ok(())).is_ok());
    }
}
