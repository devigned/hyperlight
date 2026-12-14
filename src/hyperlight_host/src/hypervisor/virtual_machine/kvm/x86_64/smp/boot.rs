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
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::{Result, new_error};

enum Action {
    Continue,
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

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
                        run.s.regs.regs = super::POISON_REGS;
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
                    let entered_guest = !super::is_poison_regs(&synced_regs);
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
                    if port == super::FORBIDDEN_PIO_PORT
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
        if let Some(deadline) = unclaimed_park {
            ap.park = Some(ApPark::RetiredUnclaimed { deadline });
        } else if claimed_park_needs_install {
            install_ap_resume_regs(&cpu.fd, cpu.id, ap)?;
            ap.park = None;
        } else if !installed_without_entry {
            ap.park = None;
        }
        settled.mark_stopped()?;
        abort.disarm();
        Ok(())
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
}

struct Machine {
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
                    let mut bsp_owed_out = None;
                    let mut bsp_installed = false;
                    loop {
                        match boot.step(bsp, &mut worker, &mut bsp_owed_out, &mut bsp_installed)? {
                            Action::Halt => {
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
        Ok(regs)
    }
}

#[allow(deprecated)]
pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: std::sync::Arc<FunctionRegistry>,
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
            machine: None,
            image: std::sync::Arc::new(image),
            kvm,
            cfg,
            interrupt: std::sync::Arc::new(SmpInterrupt::new()),
        })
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
