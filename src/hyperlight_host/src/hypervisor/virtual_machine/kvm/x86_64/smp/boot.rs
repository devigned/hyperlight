// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::{OutBAction, VmAction};
use kvm_bindings::kvm_regs;
use kvm_ioctls::{Kvm, VcpuExit};

use super::image::Image;
use super::{Cpu, Partition, Worker};
use crate::hypervisor::epoch::ParkExit;
use crate::hypervisor::{InterruptHandle, InterruptHandleInternal, InterruptHandleStateMachine};
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::{Result, new_error};

enum Action {
    Continue,
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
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
    online: AtomicU8,
    ipi_slots: Vec<parking_lot::Mutex<[Option<Instant>; 256]>>,
    deadline: Instant,
}

impl Boot<'_> {
    fn step(&self, cpu: &mut Cpu<'_>, worker: &mut Worker<'_, G2hConsumer>) -> Result<Action> {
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
        let result = cpu.cycle(worker, |exit, queue| {
            let VcpuExit::IoOut(port, bytes) = exit else {
                return Err(new_error!("unexpected SMP exit: {exit:?}"));
            };
            let value = port_value(port, bytes)?;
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
            if port == VmAction::Halt as u16 && id == 0 && value == 0 {
                return Ok(Action::Halt);
            }
            if port == VmAction::StartVcpu as u16 && id == 0 && value > 0 && value < count as u32 {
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
        });
        if matches!(&result, Err(crate::HyperlightError::VmmSysError(e)) if e.errno() == libc::EINTR)
        {
            return Ok(Action::Continue);
        }
        result
    }

    fn run_ap(
        &self,
        mut cpu: Cpu<'_>,
        mut worker: Worker<'_, G2hConsumer>,
        regs: kvm_regs,
        resume: u64,
    ) -> Result<()> {
        loop {
            match self.step(&mut cpu, &mut worker)? {
                Action::Continue => {}
                Action::Park(deadline) => {
                    cpu.retire_io(&mut worker)?;
                    if worker.wait_parked(deadline)? == ParkExit::Closed {
                        return Ok(());
                    }
                    let mut current = cpu
                        .fd
                        .get_regs()
                        .map_err(|e| new_error!("read parked registers: {e}"))?;
                    current.rip = resume;
                    current.rsp = regs.rsp;
                    current.rdi = regs.rdi;
                    current.rsi = regs.rsi;
                    cpu.fd
                        .set_regs(&current)
                        .map_err(|e| new_error!("set resume registers: {e}"))?;
                }
                _ => return Err(new_error!("unexpected BSP action on AP")),
            }
        }
    }
}

impl Image {
    /// Boot one fresh private partition. All worker threads join before the
    /// scratch reservation or any writable ELF backing is released.
    pub(super) fn prepare<'a>(
        &'a self,
        kvm: &'a Kvm,
        cfg: &SandboxConfiguration,
    ) -> Result<PreparedBoot<'a>> {
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let mut scratch = ExclusiveSharedMemory::new(size)?;
        self.initialize_scratch(&mut scratch)?;
        let host = scratch.build().0;
        let (queues, h2g, control) =
            bind_smp_queues(&self.layout, &host, host.acquire_scratch_lease()?)?;
        let partition = self.attach(Partition::new(
            kvm,
            count,
            control,
            scratch_base_gpa(size),
            cfg,
        )?)?;
        Ok(PreparedBoot {
            image: self,
            kvm,
            partition,
            host,
            queues,
            h2g,
        })
    }
}

pub(super) struct PreparedBoot<'a> {
    image: &'a Image,
    kvm: &'a Kvm,
    partition: Partition,
    host: HostSharedMemory,
    queues: Vec<G2hConsumer>,
    h2g: H2gConsumer,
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

impl PreparedBoot<'_> {
    pub(super) fn run(self, registry: &FunctionRegistry, deadline: Instant) -> Result<kvm_regs> {
        let Self {
            image,
            kvm,
            partition,
            host,
            queues,
            h2g,
        } = self;
        let epoch = partition.epoch.clone();
        let boot = Boot {
            epoch: &epoch,
            kicks: &partition.kicks,
            vm: &partition.vm,
            registry,
            image,
            online: AtomicU8::new(1),
            ipi_slots: (0..queues.len())
                .map(|_| parking_lot::Mutex::new([None; 256]))
                .collect(),
            deadline,
        };
        let boot = &boot;
        let root = image.layout.get_pt_base_gpa();
        let mut cpus = queues
            .into_iter()
            .enumerate()
            .map(|(id, queue)| Ok(Some((partition.cpu(id as u8)?, queue))))
            .collect::<Result<Vec<_>>>()?;
        let (mut bsp, queue) = cpus[0].take().ok_or_else(|| new_error!("missing BSP"))?;
        bsp.boot_long_mode(
            kvm,
            root,
            kvm_regs {
                rip: image.entry,
                rsp: SCRATCH_TOP_GVA as u64 + 1 - SCRATCH_TOP_EXN_STACK_OFFSET - 8,
                rdi: rand::random(),
                rsi: page_size::get() as u64,
                rflags: 2,
                ..Default::default()
            },
            0,
        )?;
        let mut worker = epoch.admit(0, queue)?;
        let (out, done) = mpsc::channel();
        let result = std::thread::scope(|scope| {
            scope.spawn(move || {
                let _h2g = h2g;
                let result = (|| loop {
                    match boot.step(&mut bsp, &mut worker)? {
                        Action::Halt => {
                            break bsp
                                .fd
                                .get_regs()
                                .map_err(|e| new_error!("read BSP registers: {e}"));
                        }

                        Action::Continue => {}
                        Action::Start(id, block) => {
                            let (regs, gs, resume) = image.ap_registers(id as u8, block)?;
                            let (mut ap, queue) = cpus[id]
                                .take()
                                .ok_or_else(|| new_error!("AP {id} already started"))?;
                            let worker = boot.epoch.admit(id, queue)?;
                            ap.boot_long_mode(kvm, root, regs, gs)?;
                            boot.online.fetch_or(1 << id, Ordering::Release);
                            let out = out.clone();
                            scope.spawn(move || {
                                if let Err(e) = boot.run_ap(ap, worker, regs, resume) {
                                    let _ = out.send(Err(e));
                                }
                            });
                        }
                        Action::Park(_) => break Err(new_error!("BSP cannot park")),
                    }
                })();
                let _ = out.send(result);
            });
            let result = done
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|e| new_error!("SMP boot did not finish: {e}"));
            partition.cancel(Instant::now() + Duration::from_secs(2))?;
            result?
        });
        drop(partition);
        let reservation = epoch.drain()?;
        if !reservation.guards(&host) {
            return Err(new_error!("SMP drain returned another mapping"));
        }
        if epoch.killed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        result
    }
}

pub(crate) struct SmpSandbox {
    kvm: Kvm,
    image: Image,
    cfg: SandboxConfiguration,
    registry: FunctionRegistry,
    interrupt: std::sync::Arc<Interrupt>,
}

impl SmpSandbox {
    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
    ) -> Result<Self> {
        Ok(Self {
            image: Image::load(bytes, cfg)?,
            kvm: Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?,
            cfg,
            registry,
            interrupt: std::sync::Arc::new(Interrupt::new()),
        })
    }

    pub(crate) fn interrupt_handle(&self) -> std::sync::Arc<dyn InterruptHandle> {
        self.interrupt.clone()
    }

    /// Boot from the immutable ELF template with fresh writable pages.
    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<kvm_regs> {
        self.interrupt.operation(|| {
            let boot = self.image.prepare(&self.kvm, &self.cfg)?;
            self.interrupt.activate(&boot.partition)?;
            boot.run(&self.registry, deadline)
        })
    }
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        *self.interrupt.slot.lock() = Slot::Dropped;
    }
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
