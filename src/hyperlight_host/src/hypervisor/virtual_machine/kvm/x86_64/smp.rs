// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! KVM entry for partitioned scratch. Sandbox AP activation remains disabled.

use kvm_bindings::{
    KVM_CAP_SPLIT_IRQCHIP, KVM_MP_STATE_RUNNABLE, kvm_enable_cap, kvm_mp_state,
    kvm_userspace_memory_region,
};
use kvm_ioctls::{Cap, Kvm, VcpuExit, VcpuFd, VmFd};
use parking_lot::Mutex;

use crate::hypervisor::epoch::Worker;
use crate::mem::shared_mem::{HostSharedMemory, SharedMemory};
use crate::{Result, new_error};

// Only the hardware fixture constructs this backend until SMP boot is available.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Partition {
    vm: VmFd,
    scratch: HostSharedMemory,
    count: usize,
    kicks: Kicks,
}

struct Kicks {
    signal: libc::c_int,
    targets: Vec<Mutex<Option<usize>>>,
}

impl Kicks {
    fn send(&self, mask: u8) -> Result<()> {
        for (id, slot) in self.targets.iter().enumerate() {
            if mask & (1 << id) == 0 {
                continue;
            }
            let target = slot.lock();
            if let Some(thread) = *target {
                // SAFETY: Registration is removed by this thread before it
                // exits. The guard keeps its pthread ID valid through the call.
                let rc = unsafe { libc::pthread_kill(thread as libc::pthread_t, self.signal) };
                if rc != 0 {
                    return Err(new_error!(
                        "kick vCPU {id}: {}",
                        std::io::Error::from_raw_os_error(rc)
                    ));
                }
            }
        }
        Ok(())
    }
}

struct Registered<'a>(&'a Mutex<Option<usize>>);

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl Partition {
    fn cancel(
        &self,
        epoch: &crate::hypervisor::epoch::Epoch,
        deadline: std::time::Instant,
    ) -> Result<()> {
        epoch.cancel_runs(deadline, |mask| self.kicks.send(mask))
    }

    fn new(
        kvm: &Kvm,
        count: usize,
        scratch: HostSharedMemory,
        gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
    ) -> Result<Self> {
        if !(2..=8).contains(&count) || count > kvm.get_max_vcpus() {
            return Err(new_error!("unsupported KVM vCPU count {count}"));
        }
        // A window pins the entire partition and denies unrestricted host access.
        scratch.with_partition_run(|| ())?;
        let vm = kvm
            .create_vm()
            .map_err(|e| new_error!("create SMP VM: {e}"))?;
        for (cap, name) in [
            (Cap::SplitIrqchip, "SPLIT_IRQCHIP"),
            (Cap::SignalMsi, "SIGNAL_MSI"),
            (Cap::MpState, "MP_STATE"),
            (Cap::ImmediateExit, "IMMEDIATE_EXIT"),
            (Cap::UserMemory, "USER_MEMORY"),
        ] {
            if !kvm.check_extension(cap) {
                return Err(new_error!("missing KVM capability {name}"));
            }
        }
        vm.enable_cap(&kvm_enable_cap {
            cap: KVM_CAP_SPLIT_IRQCHIP,
            args: [24, 0, 0, 0],
            ..Default::default()
        })
        .map_err(|e| new_error!("enable split irqchip: {e}"))?;
        // Reserve Intel's real-mode TSS and identity page outside the fixture slot.
        vm.set_tss_address(0xfffb_d000)
            .map_err(|e| new_error!("set TSS address: {e}"))?;
        vm.set_identity_map_address(0xfffb_c000)
            .map_err(|e| new_error!("set identity map address: {e}"))?;
        let slot = kvm_userspace_memory_region {
            slot: 0,
            flags: 0,
            guest_phys_addr: gpa,
            memory_size: scratch.mem_size() as u64,
            userspace_addr: scratch.base_ptr() as u64,
        };
        // SAFETY: Scratch owns the page-aligned guarded mapping. The VM and
        // its private vCPU fds drop before the final scratch window.
        unsafe { vm.set_user_memory_region(slot) }
            .map_err(|e| new_error!("map SMP scratch: {e}"))?;
        crate::signal_handlers::setup_signal_handlers(config)?;
        Ok(Self {
            vm,
            scratch,
            count,
            kicks: Kicks {
                signal: libc::SIGRTMIN() + i32::from(config.get_interrupt_vcpu_sigrtmin_offset()),
                targets: (0..count).map(|_| Mutex::new(None)).collect(),
            },
        })
    }

    fn cpu(&self, id: u8) -> Result<Cpu<'_>> {
        if usize::from(id) >= self.count {
            return Err(new_error!("invalid vCPU id {id}"));
        }
        let fd = self
            .vm
            .create_vcpu(id.into())
            .map_err(|e| new_error!("create vCPU {id}: {e}"))?;
        Ok(Cpu {
            fd,
            scratch: self.scratch.clone(),
            _vm: &self.vm,
            target: &self.kicks.targets[usize::from(id)],
        })
    }
}

#[cfg_attr(not(test), allow(dead_code))]
struct Cpu<'a> {
    fd: VcpuFd,
    scratch: HostSharedMemory,
    _vm: &'a VmFd,
    target: &'a Mutex<Option<usize>>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Cpu<'_> {
    /// Complete a pending `KVM_EXIT_IO` without executing the following
    /// instruction. Only after this entry may the host install a resume RIP.
    fn retire_io<L>(&mut self, worker: &mut Worker<'_, L>) -> Result<()> {
        worker.cycle(
            || {
                self.scratch.with_partition_run(|| {
                    self.fd.set_kvm_immediate_exit(1);
                    let result = match self.fd.run() {
                        Err(e) if e.errno() == libc::EINTR => Ok(()),
                        Err(e) => Err(new_error!("retire KVM I/O: {e}")),
                        Ok(exit) => Err(new_error!("unexpected exit retiring KVM I/O: {exit:?}")),
                    };
                    self.fd.set_kvm_immediate_exit(0);
                    result
                })
            },
            |result, _| result?,
        )?
    }

    fn runnable(&self) -> Result<()> {
        self.fd
            .set_mp_state(kvm_mp_state {
                mp_state: KVM_MP_STATE_RUNNABLE,
            })
            .map_err(|e| new_error!("set runnable MP state: {e}"))
    }

    fn cycle<L, T>(
        &mut self,
        worker: &mut Worker<'_, L>,
        handle: impl FnOnce(VcpuExit<'_>, &mut L) -> Result<T>,
    ) -> Result<T> {
        worker.cycle(
            || {
                self.scratch.with_partition_run(|| {
                    // SAFETY: pthread_self identifies this worker for the duration of KVM_RUN.
                    *self.target.lock() = Some(unsafe { libc::pthread_self() } as usize);
                    let _registered = Registered(self.target);
                    self.fd.run()
                })
            },
            |exit, lease| handle(exit?.map_err(crate::HyperlightError::VmmSysError)?, lease),
        )?
    }
}

#[cfg(test)]
mod tests {
    use kvm_bindings::kvm_regs;

    use super::*;
    use crate::hypervisor::epoch::{Epoch, ParkExit};
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    #[test]
    #[ignore = "requires Linux x86-64 KVM with split irqchip"]
    fn two_cpu_partition_smoke() {
        run_partition(2);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM with eight vCPUs"]
    fn three_to_eight_cpu_partition_smoke() {
        for count in 3..=8 {
            run_partition(count);
        }
    }

    fn run_partition(count: usize) {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        // Real mode: increment the shared word and exit. The second increment
        // must not execute while retiring the first OUT.
        host.copy_from_slice(
            &[
                0xf0, 0xff, 0x06, 0x00, 0x03, 0xe6, 0xe9, 0xf0, 0xff, 0x06, 0x02, 0x03, 0xe6, 0xeb,
            ],
            0x100,
        )
        .unwrap();
        host.copy_from_slice(&[0xe6, 0xea, 0xf4, 0xeb, 0xfd], 0x140)
            .unwrap();
        let epoch = Epoch::new(count, &host).unwrap();
        let mut windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..512, 512..1024])
            .unwrap();
        let partition = Partition::new(
            &Kvm::new().unwrap(),
            count,
            windows.remove(0),
            0,
            &Default::default(),
        )
        .unwrap();
        let mut cpus = Vec::new();
        for id in 0..count as u8 {
            let cpu = partition.cpu(id).unwrap();
            let mut sregs = cpu.fd.get_sregs().unwrap();
            sregs.cs.base = 0;
            sregs.cs.selector = 0;
            cpu.fd.set_sregs(&sregs).unwrap();
            cpu.fd
                .set_regs(&kvm_regs {
                    rip: 0x100,
                    rax: id.into(),
                    rflags: 2,
                    ..Default::default()
                })
                .unwrap();
            cpu.runnable().unwrap();
            cpus.push(cpu);
        }
        let start = std::sync::Barrier::new(count);
        let (entered, ready) = std::sync::mpsc::channel();
        let (release, callback) = std::sync::mpsc::channel();
        let mut callback = Some(callback);
        let kicks = &partition.kicks;
        std::thread::scope(|s| {
            for (id, mut cpu) in cpus.into_iter().enumerate() {
                let start = &start;
                let mut worker = epoch.admit(id, windows[0].clone()).unwrap();
                let entered = entered.clone();
                let callback = if id == 0 { callback.take() } else { None };
                let epoch = &epoch;
                s.spawn(move || {
                    start.wait();
                    cpu.cycle(&mut worker, |exit, _| {
                        assert!(matches!(exit, VcpuExit::IoOut(0xe9, data) if data == [id as u8]));
                        Ok(())
                    })
                    .unwrap();
                    cpu.retire_io(&mut worker).unwrap();
                    if id != 0 {
                        if id % 2 == 1 { epoch.wake(id).unwrap(); }
                        assert_eq!(worker.wait_parked(Some(std::time::Instant::now() + std::time::Duration::from_millis(2))).unwrap(), if id % 2 == 1 { ParkExit::Woken } else { ParkExit::Deadline });
                    }
                    let mut regs = cpu.fd.get_regs().unwrap();
                    assert_eq!(regs.rip, 0x107);
                    regs.rip = 0x140;
                    cpu.fd.set_regs(&regs).unwrap();
                    cpu.cycle(&mut worker, |exit, _| {
                        assert!(matches!(exit, VcpuExit::IoOut(0xea, data) if data == [id as u8]));
                        if let Some(callback) = callback {
                            entered.send(()).unwrap();
                            callback.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
                        }
                        Ok(())
                    })
                    .unwrap();
                    if id == 1 {
                        entered.send(()).unwrap();
                        let error = cpu.cycle(&mut worker, |exit, _| Err::<(),_>(new_error!("unexpected halt exit: {exit:?}"))).unwrap_err();
                        assert!(matches!(error, crate::HyperlightError::VmmSysError(e) if e.errno() == libc::EINTR));
                    } else if id > 1 {
                        cpu.retire_io(&mut worker).unwrap();
                        entered.send(()).unwrap();
                        assert_eq!(worker.wait_parked(None).unwrap(), ParkExit::Closed);
                    }
                });
            }
            drop(entered);
            for _ in 0..count {
                ready
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while kicks.targets[1].lock().is_none() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            partition.cancel(&epoch, deadline).unwrap();
            assert!(host.acquire_scratch_lease().is_err());
            release.send(()).unwrap();
        });
        assert_eq!(epoch.close(), 0);
        drop(partition);
        drop(windows);
        let reservation = epoch.drain().unwrap();
        assert!(reservation.guards(&host));
        assert_eq!(host.read::<u16>(0x300).unwrap(), count as u16);
        assert_eq!(host.read::<u16>(0x302).unwrap(), 0);
    }
}
