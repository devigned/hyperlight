// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use std::path::Path;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::time::Duration;

use hyperlight_common::func::{ParameterTuple, SupportedReturnType};
use tracing_core::LevelFilter;

use crate::func::{HostFunction, IntoConcurrentHostFunction};
use crate::mem::memory_region::MemoryRegion;
#[cfg(gdb)]
use crate::sandbox::config::DebugInfo;
#[cfg(target_arch = "x86_64")]
use crate::sandbox::config::GuestMsrError;
use crate::sandbox::host_funcs::FunctionEntry;
use crate::sandbox::snapshot::Snapshot;
use crate::sandbox::{MemoryResetStrategy, SandboxConfiguration};
use crate::{GuestBinary, HostFunctions, Result, Sandbox, UninitializedSandbox};

/// What a [`SandboxBuilder`] builds the sandbox from.
enum Source {
    GuestBinary(GuestBinary),
    Snapshot(Arc<Snapshot>),
}

impl Source {
    fn file(path: impl AsRef<Path>) -> Self {
        Self::GuestBinary(GuestBinary::FilePath(path.as_ref().to_path_buf()))
    }

    fn bytes(buffer: impl Into<Vec<u8>>) -> Self {
        Self::GuestBinary(GuestBinary::Buffer(buffer.into()))
    }
}

/// Builds a [`Sandbox`].
///
/// Start from [`SandboxBuilder::from_file`],
/// [`SandboxBuilder::from_bytes`] or [`SandboxBuilder::from_snapshot`],
/// chain the settings you need, then call [`SandboxBuilder::build`]. Every
/// setting has a default, so a builder with no adjustments is valid.
///
/// By default only the `HostPrint` host function is registered, which writes
/// guest output to the host's stdout. Replace it with [`Self::host_print`].
///
/// # Examples
///
/// From a guest binary on disk:
///
/// ```no_run
/// # use hyperlight_host::{Result, SandboxBuilder};
/// # fn example() -> Result<()> {
/// let mut sandbox = SandboxBuilder::from_file("guest.bin")
///     .scratch_size(1024 * 1024)
///     .host_function("Add", |a: i32, b: i32| a + b)
///     .build()?;
///
/// let result: String = sandbox.call("Echo", "hello".to_string())?;
/// # Ok(())
/// # }
/// ```
///
/// From a snapshot. The snapshot carries the guest binary and the state it was
/// taken in, so no guest binary is given here. The builder must still register
/// every host function the snapshot was taken with:
///
/// ```no_run
/// # use hyperlight_host::{Result, SandboxBuilder};
/// # fn example() -> Result<()> {
/// let mut sandbox = SandboxBuilder::from_file("guest.bin")
///     .host_function("Add", |a: i32, b: i32| a + b)
///     .build()?;
/// let snapshot = sandbox.snapshot()?;
///
/// let mut restored = SandboxBuilder::from_snapshot(snapshot)
///     .host_function("Add", |a: i32, b: i32| a + b)
///     .build()?;
///
/// let result: String = restored.call("Echo", "hello".to_string())?;
/// # Ok(())
/// # }
/// ```
pub struct SandboxBuilder {
    source: Source,
    cfg: SandboxConfiguration,
    host_funcs: HostFunctions,
    mapped_file_cow: Vec<(std::path::PathBuf, u64)>,
    mapped_memory_regions: Vec<MemoryRegion>,
    guest_log_level: Option<LevelFilter>,
    stopped_move_profile: Option<super::snapshot::StoppedMoveGuestProfile>,
    external_resources_clean: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl SandboxBuilder {
    fn with_source(source: Source) -> Self {
        Self {
            source,
            cfg: SandboxConfiguration::default(),
            host_funcs: HostFunctions::default(),
            mapped_file_cow: Vec::new(),
            mapped_memory_regions: Vec::new(),
            guest_log_level: None,
            stopped_move_profile: None,
            external_resources_clean: None,
        }
    }

    /// Approve a verified guest ELF SHA-256 profile for 1-to-1 stopped-machine
    /// live moves (including `CPL0` syscall guests).
    pub fn stopped_move_profile(
        mut self,
        profile: super::snapshot::StoppedMoveGuestProfile,
    ) -> Self {
        self.stopped_move_profile = Some(profile);
        self
    }

    /// Register a predicate reporting whether external `hostfs`/`hostnet` handles
    /// and host timers are empty (`true` = zero open handles/timers).
    pub fn external_resources_quiesced_guard(
        mut self,
        guard: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Self {
        self.external_resources_clean = Some(guard);
        self
    }

    /// Build a sandbox running the guest binary at `path`, an ELF file.
    pub fn from_file(path: impl AsRef<Path>) -> Self {
        Self::with_source(Source::file(path))
    }

    /// Build a sandbox running the guest binary held in `buffer`, the contents
    /// of an ELF file.
    pub fn from_bytes(buffer: impl Into<Vec<u8>>) -> Self {
        Self::with_source(Source::bytes(buffer))
    }

    /// Build a sandbox restoring the guest from `snapshot`.
    ///
    /// The snapshot's layout overrides scratch and transport settings.
    pub fn from_snapshot(snapshot: Arc<Snapshot>) -> Self {
        Self::with_source(Source::Snapshot(snapshot))
    }

    /// Prepare a fresh SMP partition and its host function registry.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn prepare_smp_reference(
        self,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<crate::hypervisor::virtual_machine::kvm::SmpSandbox> {
        use crate::hypervisor::virtual_machine::kvm::SmpSandbox;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};
        #[cfg(gdb)]
        if self.cfg.get_guest_debug_info().is_some() {
            return Err(crate::new_error!(
                "SMP execution does not support a guest debugger"
            ));
        }
        if self.cfg.get_memory_reset_strategy() != MemoryResetStrategy::PlatformDefault
            || self.cfg.get_interrupt_retry_delay()
                != SandboxConfiguration::default().get_interrupt_retry_delay()
        {
            return Err(crate::new_error!(
                "SMP execution does not support reset or retry-delay overrides"
            ));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Kvm)) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: self.cfg.get_num_vcpus(),
            });
        }
        if !self.mapped_memory_regions.is_empty()
            || !self.mapped_file_cow.is_empty()
            || self.guest_log_level.is_some()
        {
            return Err(crate::new_error!(
                "SMP boot does not support external mappings or guest log overrides"
            ));
        }
        let Source::GuestBinary(bin) = self.source else {
            return Err(crate::new_error!("SMP boot requires an ELF"));
        };
        let bytes = match bin {
            GuestBinary::Buffer(bytes) => bytes,
            GuestBinary::FilePath(path) => std::fs::read(path)?,
        };
        let mut smp = SmpSandbox::new(
            bytes,
            self.cfg,
            self.host_funcs.into_inner(),
            initrd,
            cpl0_syscalls,
        )?;
        smp.set_approved_stopped_move_profile(self.stopped_move_profile);
        smp.set_external_resources_clean_guard(self.external_resources_clean);
        Ok(smp)
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    fn seal_optional_initrd(
        initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<
        Option<(
            u64,
            crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd,
        )>,
    > {
        initrd
            .map(|(gpa, bytes)| {
                Ok((
                    gpa,
                    crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd::new(&bytes)?,
                ))
            })
            .transpose()
    }

    /// Boot an SMP ELF on Linux x86-64 KVM with 2 to 8 vCPUs.
    ///
    /// The VM persists across [`Sandbox::call`] operations. `timeout` limits
    /// guest execution at boot and on each call. Every admitted host callback
    /// must return before the operation finishes, including after cancellation.
    /// Dynamic mappings, debugging and crash dumps are unsupported.
    pub fn build_kvm_smp(self, timeout: std::time::Duration) -> Result<Sandbox> {
        self.build_smp_boot(timeout, None, false)
    }

    /// Boot with one immutable archive at GPA `0xFEF00000` or `0x100000000`. The caller
    /// supplies this address and the original byte length to the guest.
    /// KVM enforces read-only access. Only the guest page tables enforce NX.
    pub fn build_kvm_smp_with_initrd(
        self,
        timeout: std::time::Duration,
        gpa: u64,
        bytes: Vec<u8>,
    ) -> Result<Sandbox> {
        self.build_smp_boot(timeout, Some((gpa, bytes)), false)
    }

    /// Boot an SMP ELF with the x86-64 CPL0 syscall ABI. The original ELF must
    /// export `_hyperlight_cpl0_syscall_v1` as a sized function in read-only
    /// executable code. The guest owns GS, thread stacks and the CPL0 return.
    /// The optional initrd follows [`Self::build_kvm_smp_with_initrd`].
    pub fn build_kvm_smp_with_cpl0_syscalls(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<Sandbox> {
        self.build_smp_boot(timeout, initrd, true)
    }

    /// Boot an x86-64 KVM SMP ELF with an optional pre-sealed [`SealedKvmSmpInitrd`](crate::SealedKvmSmpInitrd)
    /// and optional CPL0 syscall entry.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub fn build_kvm_smp_with_sealed_initrd(
        self,
        timeout: std::time::Duration,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let config = self.cfg;
        let mut cpu = self.prepare_smp_reference(initrd, cpl0_syscalls)?;
        let deadline = std::time::Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| crate::new_error!("SMP boot deadline overflows"))?;
        cpu.boot(deadline)?;
        Ok(Sandbox::from_smp(cpu, config, timeout))
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    fn build_smp_boot(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Kvm)) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: self.cfg.get_num_vcpus(),
            });
        }
        let sealed = Self::seal_optional_initrd(initrd)?;
        self.build_kvm_smp_with_sealed_initrd(timeout, sealed, cpl0_syscalls)
    }

    /// SMP execution requires Linux x86-64 KVM. Other backends never fall back.
    #[cfg(not(all(kvm, target_arch = "x86_64")))]
    fn build_smp_boot(
        self,
        _timeout: std::time::Duration,
        _initrd: Option<(u64, Vec<u8>)>,
        _cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        Err(crate::HyperlightError::MultiVcpuUnsupported {
            requested: self.cfg.get_num_vcpus(),
        })
    }

    /// Consume a linear 1-to-1 [`PausedMachine`](super::snapshot::PausedMachine)
    /// into a fresh x86-64 KVM SMP sandbox with an optional pre-sealed
    /// [`SealedKvmSmpInitrd`](crate::SealedKvmSmpInitrd) without bumping `snapshot_generation`.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub fn restore_paused_kvm_smp_with_sealed_initrd(
        self,
        paused: super::snapshot::PausedMachine,
        timeout: std::time::Duration,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let config = self.cfg;
        let mut cpu = self.prepare_smp_reference(initrd, cpl0_syscalls)?;
        cpu.resume_from_token(paused)?;
        Ok(Sandbox::from_smp(cpu, config, timeout))
    }

    /// Consume a linear 1-to-1 [`PausedMachine`](super::snapshot::PausedMachine)
    /// into a fresh x86-64 KVM SMP sandbox without bumping `snapshot_generation`.
    pub fn restore_paused_kvm_smp(
        self,
        paused: super::snapshot::PausedMachine,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        #[cfg(all(kvm, target_arch = "x86_64"))]
        {
            use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

            if timeout.is_zero() {
                return Err(crate::new_error!("SMP operation timeout must be positive"));
            }
            if !matches!(get_available_hypervisor(), Some(HypervisorType::Kvm)) {
                return Err(crate::HyperlightError::MultiVcpuUnsupported {
                    requested: self.cfg.get_num_vcpus(),
                });
            }
            let sealed = Self::seal_optional_initrd(initrd)?;
            self.restore_paused_kvm_smp_with_sealed_initrd(paused, timeout, sealed, cpl0_syscalls)
        }
        #[cfg(not(all(kvm, target_arch = "x86_64")))]
        {
            let _ = (paused, timeout, initrd, cpl0_syscalls);
            Err(crate::HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
            })
        }
    }

    /// Create the sandbox.
    pub fn build(self) -> Result<Sandbox> {
        let Self {
            source,
            mut cfg,
            host_funcs,
            mapped_file_cow,
            mapped_memory_regions,
            guest_log_level,
            stopped_move_profile: _,
            external_resources_clean: _,
        } = self;

        let mut sandbox = match source {
            Source::GuestBinary(guest_binary) => {
                let mut uninitialized_sandbox = UninitializedSandbox::new(guest_binary, Some(cfg))?;

                uninitialized_sandbox.host_funcs = Arc::new(host_funcs.into_inner());

                for (path, guest_base) in mapped_file_cow {
                    uninitialized_sandbox.map_file_cow(&path, guest_base)?;
                }

                if let Some(log_level) = guest_log_level {
                    uninitialized_sandbox.set_max_guest_log_level(log_level);
                }

                uninitialized_sandbox.evolve()?
            }
            Source::Snapshot(snapshot) => {
                if let Some(log_level) = guest_log_level {
                    cfg.set_max_guest_log_level(log_level);
                }

                let mut sandbox = Sandbox::from_snapshot(snapshot, host_funcs, Some(cfg))?;

                for (path, guest_base) in mapped_file_cow {
                    sandbox.map_file_cow(&path, guest_base)?;
                }

                sandbox
            }
        };

        for region in mapped_memory_regions {
            // SAFETY: the caller of `mapped_memory_region` guaranteed each region
            // stays valid and unmodified for the lifetime of this sandbox.
            unsafe { sandbox.map_region(&region)? };
        }

        Ok(sandbox)
    }
}

impl SandboxBuilder {
    /// Map the contents of the file at `path` into the guest at `guest_base`,
    /// copy-on-write.
    ///
    /// `guest_base` must be page-aligned and lie outside the sandbox's primary
    /// shared memory region. Violations surface as an error from
    /// [`Self::build`], not here. Call this once per file to map several.
    pub fn mapped_file_cow(mut self, path: impl AsRef<Path>, guest_base: u64) -> Self {
        self.mapped_file_cow
            .push((path.as_ref().to_path_buf(), guest_base));
        self
    }

    /// Maps a region of host memory into the sandbox address space.
    ///
    /// The base address and length must meet platform alignment requirements
    /// (typically page-aligned). The `region_type` field is ignored as guest
    /// page table entries are not created.
    ///
    /// # Safety
    ///
    /// The caller must ensure the host memory region remains valid and
    /// unmodified for the lifetime of the sandbox this builder produces.
    pub unsafe fn mapped_memory_region(mut self, region: MemoryRegion) -> Self {
        self.mapped_memory_regions.push(region);
        self
    }

    /// Sets the maximum log level for guest code execution.
    ///
    /// If not set, the log level is determined by the `RUST_LOG` environment variable,
    /// defaulting to [`LevelFilter::ERROR`] if unset.
    ///
    /// When building from a snapshot, this overrides the level captured in the
    /// snapshot for subsequent guest calls.
    pub fn guest_log_level(mut self, level: LevelFilter) -> Self {
        self.guest_log_level = Some(level);
        self
    }

    /// The maximum log level for guest code execution, or `None` if not set.
    pub fn get_guest_log_level(&self) -> Option<LevelFilter> {
        self.guest_log_level
    }
}

impl SandboxBuilder {
    /// Registers a host function that the guest can call.
    ///
    /// Note: registering under the name `HostPrint` overrides guest printing.
    /// Prefer [`Self::host_print`], which checks the signature at compile time.
    pub fn host_function<Args: ParameterTuple, Output: SupportedReturnType>(
        mut self,
        name: impl AsRef<str>,
        host_func: impl Into<HostFunction<Output, Args>>,
    ) -> Self {
        let func = host_func.into().into();
        let name = name.as_ref().to_string();

        let entry = FunctionEntry {
            function: func,
            parameter_types: Args::TYPE,
            return_type: Output::TYPE,
        };

        self.host_funcs
            .inner_mut()
            .register_host_function(name, entry);
        self
    }

    /// Registers a host function that guest calls may run concurrently.
    ///
    /// The function is not wrapped in a mutex, so it must synchronize its own
    /// shared state.
    pub fn concurrent_host_function<Args: ParameterTuple, Output: SupportedReturnType>(
        self,
        name: impl AsRef<str>,
        host_func: impl IntoConcurrentHostFunction<Output, Args>,
    ) -> Self {
        self.host_function(name, HostFunction::concurrent(host_func))
    }

    /// Registers the special "HostPrint" function for guest printing.
    ///
    /// This overrides the default behavior of writing to stdout.
    /// The function expects the signature `FnMut(String) -> i32`
    /// and will be called when the guest wants to print output.
    pub fn host_print(self, print_func: impl Into<HostFunction<i32, (String,)>>) -> Self {
        self.host_function("HostPrint", print_func)
    }

    /// Registers every host function in `host_funcs`.
    ///
    /// Entries whose names are already registered are overwritten.
    ///
    /// Note: an entry named `HostPrint` overrides guest printing. Prefer
    /// [`Self::host_print`], which checks the signature at compile time.
    pub fn host_functions(mut self, host_funcs: HostFunctions) -> Self {
        for (func_name, func_entry) in host_funcs.into_iter() {
            self.host_funcs
                .inner_mut()
                .register_host_function(func_name, func_entry);
        }
        self
    }
}

impl SandboxBuilder {
    /// Set how much writable memory to offer the guest. Scratch backs the
    /// guest heap and stack. On x86-64, a multiple of 2 MiB may let MSHV
    /// fault in guest memory faster.
    pub fn scratch_size(mut self, size: usize) -> Self {
        self.cfg.set_scratch_size(size);
        self
    }

    /// How much writable memory is offered to the guest.
    pub fn get_scratch_size(&self) -> usize {
        self.cfg.get_scratch_size()
    }

    /// Chooses how snapshot restore clears scratch to zero.
    ///
    /// `ZeroInPlace` writes zeros to existing pages and keeps their mappings.
    /// It can be faster for small sandboxes, but clearing a large
    /// [`scratch_size`](Self::scratch_size) can slow restores.
    ///
    /// `Discard` releases pages on KVM and replaces the allocation on WHP.
    /// It can speed up restores for larger sandboxes, but may slow subsequent
    /// guest calls. Accessing the memory can trigger faults that allocate
    /// physical pages and map them into the VM.
    ///
    /// We recommend benchmarking the strategies supported on your platform
    /// with your workload, measuring both restore time and subsequent guest calls.
    ///
    /// | Platform / hypervisor | Supported strategies | `PlatformDefault` |
    /// | --- | --- | --- |
    /// | Linux / KVM | `ZeroInPlace`, `Discard` | `Discard` |
    /// | Linux / MSHV | `ZeroInPlace` | `ZeroInPlace` |
    /// | Windows / WHP | `ZeroInPlace`, `Discard` | `Discard` |
    /// | macOS / HVF | `ZeroInPlace` | `ZeroInPlace` |
    ///
    /// On KVM, `PlatformDefault` falls back to `ZeroInPlace` if discard fails.
    ///
    /// Applies to equal-size restores. Size changes and recreation always allocate
    /// fresh scratch. Unsupported choices fail at [`Self::build`] with
    /// [`crate::HyperlightError::UnsupportedMemoryResetStrategy`].
    pub fn memory_reset_strategy(mut self, strategy: MemoryResetStrategy) -> Self {
        self.cfg.set_memory_reset_strategy(strategy);
        self
    }

    /// Returns the requested strategy, including an unresolved `PlatformDefault`.
    pub fn get_memory_reset_strategy(&self) -> MemoryResetStrategy {
        self.cfg.get_memory_reset_strategy()
    }

    /// Set the G2H virtqueue descriptor count.
    ///
    /// See [`SandboxConfiguration::set_g2h_queue_size`] for normalization.
    pub fn g2h_queue_size(mut self, size: usize) -> Self {
        self.cfg.set_g2h_queue_size(size);
        self
    }

    /// Set the H2G virtqueue descriptor count.
    ///
    /// See [`SandboxConfiguration::set_h2g_queue_size`] for normalization.
    pub fn h2g_queue_size(mut self, size: usize) -> Self {
        self.cfg.set_h2g_queue_size(size);
        self
    }

    /// Set the G2H upper-tier buffer capacity in bytes.
    ///
    /// Clamps the size via [`SandboxConfiguration::set_g2h_buffer_size`]
    /// and grows the pool if needed.
    pub fn g2h_buffer_size(mut self, size: usize) -> Self {
        self.cfg.set_g2h_buffer_size(size);
        self
    }

    /// Set the H2G buffer capacity in bytes.
    ///
    /// Clamps the size via [`SandboxConfiguration::set_h2g_buffer_size`]
    /// and grows the pool if needed.
    pub fn h2g_buffer_size(mut self, size: usize) -> Self {
        self.cfg.set_h2g_buffer_size(size);
        self
    }

    /// Set the G2H pool size in guest pages.
    ///
    /// See [`SandboxConfiguration::set_g2h_pool_pages`] for the minimum capacity.
    pub fn g2h_pool_pages(mut self, pages: usize) -> Self {
        self.cfg.set_g2h_pool_pages(pages);
        self
    }

    /// Set the H2G pool size in guest pages.
    ///
    /// See [`SandboxConfiguration::set_h2g_pool_pages`] for the minimum capacity.
    pub fn h2g_pool_pages(mut self, pages: usize) -> Self {
        self.cfg.set_h2g_pool_pages(pages);
        self
    }

    /// Declare MSRs the guest owns, saved and restored with the rest of the
    /// sandbox state. Adds to the declared set, so repeated calls accumulate.
    ///
    /// See [`SandboxConfiguration::guest_msrs`] for the platform-specific
    /// behavior and the capacity limit.
    ///
    /// # Errors
    ///
    /// Returns [`GuestMsrError::CapacityExceeded`] if the distinct entries
    /// would exceed [`SandboxConfiguration::MAX_GUEST_MSRS`]. The declared set
    /// is unchanged on error.
    #[cfg(target_arch = "x86_64")]
    pub fn guest_msrs(mut self, indices: &[u32]) -> std::result::Result<Self, GuestMsrError> {
        self.cfg.guest_msrs(indices)?;
        Ok(self)
    }

    /// Set how long to wait between attempts to signal the VCPU thread.
    #[cfg(target_os = "linux")]
    pub fn interrupt_retry_delay(mut self, delay: Duration) -> Self {
        self.cfg.set_interrupt_retry_delay(delay);
        self
    }

    /// How long to wait between attempts to signal the VCPU thread.
    #[cfg(target_os = "linux")]
    pub fn get_interrupt_retry_delay(&self) -> Duration {
        self.cfg.get_interrupt_retry_delay()
    }

    /// Set the offset from `SIGRTMIN` for the signal used to interrupt the VCPU
    /// thread.
    ///
    /// # Errors
    ///
    /// Returns an error if `SIGRTMIN + offset` exceeds `SIGRTMAX`.
    #[cfg(target_os = "linux")]
    pub fn interrupt_vcpu_sigrtmin_offset(mut self, offset: u8) -> Result<Self> {
        self.cfg.set_interrupt_vcpu_sigrtmin_offset(offset)?;
        Ok(self)
    }

    /// The offset from `SIGRTMIN` for the signal used to interrupt the VCPU thread.
    #[cfg(target_os = "linux")]
    pub fn get_interrupt_vcpu_sigrtmin_offset(&self) -> u8 {
        self.cfg.get_interrupt_vcpu_sigrtmin_offset()
    }

    /// Set the number of logical vCPUs. The default is 1.
    ///
    /// # Errors
    ///
    /// Returns an error unless `1 <= count <= 64`. Counts above 1 also need a
    /// guest declaring SMP support. Use [`build_kvm_smp`](Self::build_kvm_smp)
    /// for 2 to 8 vCPUs. [`build`](Self::build) supports one vCPU.
    pub fn num_vcpus(mut self, count: u32) -> Result<Self> {
        self.cfg.set_num_vcpus(count)?;
        Ok(self)
    }

    /// The configured number of logical vCPUs.
    pub fn get_num_vcpus(&self) -> u32 {
        self.cfg.get_num_vcpus()
    }

    /// Toggle guest core dump generation.
    #[cfg(crashdump)]
    pub fn guest_core_dump(mut self, enabled: bool) -> Self {
        self.cfg.set_guest_core_dump(enabled);
        self
    }

    /// Whether guest core dump generation is enabled.
    #[cfg(crashdump)]
    pub fn get_guest_core_dump(&self) -> bool {
        self.cfg.get_guest_core_dump()
    }

    /// Set the guest debug configuration.
    #[cfg(gdb)]
    pub fn guest_debug_info(mut self, debug_info: DebugInfo) -> Self {
        self.cfg.set_guest_debug_info(debug_info);
        self
    }

    /// The guest debug configuration, or `None` when debugging is not configured.
    #[cfg(gdb)]
    pub fn get_guest_debug_info(&self) -> Option<DebugInfo> {
        self.cfg.get_guest_debug_info()
    }
}

#[cfg(test)]
mod tests {
    use hyperlight_common::vmem::PAGE_SIZE;
    use hyperlight_testing::simple_guest_as_string;
    use tracing_core::LevelFilter;

    use super::SandboxBuilder;

    #[cfg(not(all(kvm, target_arch = "x86_64")))]
    #[test]
    fn kvm_smp_rejects_other_backends_before_loading_the_guest() {
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_kvm_smp(std::time::Duration::from_secs(1));
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_kvm_smp_with_initrd(std::time::Duration::from_secs(1), 0xfef0_0000, vec![1]);
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
    }

    #[cfg(not(all(kvm, target_arch = "x86_64")))]
    #[test]
    fn stopped_machine_move_returns_typed_not_supported_off_kvm_smp() {
        use crate::mem::layout::SandboxMemoryLayout;
        use crate::mem::shared_mem::ExclusiveSharedMemory;
        use crate::mem::virtq::{VirtqSnapshot, bind_smp_queues, export_smp_queues};
        use crate::sandbox::SandboxConfiguration;
        use crate::sandbox::snapshot::paused::{
            CAP_EXCEPTION_PAYLOAD, CAP_IMMEDIATE_EXIT, CAP_SIGNAL_MSI, CAP_SPLIT_IRQCHIP,
            CAP_SREGS2, CAP_SYNC_REGS, CAP_XSAVE2, MT_PAUSED_MACHINE_CONFIG_V1,
            MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1,
            PAUSED_MACHINE_FORMAT_VERSION, PausedCapabilityProfile, PausedMachine,
            PausedMachineConfig, PausedMachineInner, SparsePageBlob, StoppedMoveGuestProfile,
        };

        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        let layout = SandboxMemoryLayout::new(cfg, PAGE_SIZE).unwrap();
        let size = layout.get_scratch_size();
        let host = ExclusiveSharedMemory::new(size).unwrap().build().0;
        VirtqSnapshot::bootstrap(&layout)
            .unwrap()
            .write_rings(&layout, |src, off| Ok(host.copy_from_slice(src, off)?))
            .unwrap();
        let (g2h, h2g, _sb, _ctls, _m) =
            bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
        let virtq = export_smp_queues(&layout, &h2g, g2h.iter()).unwrap();
        drop((g2h, h2g, _sb, _ctls, _m));
        let scratch = SparsePageBlob::from_slice(&vec![0u8; size]).unwrap();
        let image = SparsePageBlob::from_slice(&vec![0u8; PAGE_SIZE]).unwrap();
        let paused = PausedMachine::new(PausedMachineInner {
            config: PausedMachineConfig {
                media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
                image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
                scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
                format_version: PAUSED_MACHINE_FORMAT_VERSION,
                guest_features: 1,
                elf_sha256: [0; 32],
                image_sha256: image.compute_sha256(),
                scratch_sha256: scratch.compute_sha256(),
                initrd_gpa_and_sha256: None,
                cpl0_syscall_entry: None,
                scratch_size: size,
                transport: [0; 6],
                num_vcpus: 0,
                wakes: 0,
                next_cid: 1,
                dispatch: (0x4000, 0x8000),
                has_get_tsc_hz: true,
                profile: PausedCapabilityProfile {
                    signal_msi_cap: CAP_SIGNAL_MSI,
                    sync_regs_cap: CAP_SYNC_REGS,
                    split_irqchip_cap: CAP_SPLIT_IRQCHIP,
                    split_irqchip_routes: 24,
                    immediate_exit_cap: CAP_IMMEDIATE_EXIT,
                    exception_payload_cap: CAP_EXCEPTION_PAYLOAD,
                    sregs2_cap: CAP_SREGS2,
                    xsave2_cap: CAP_XSAVE2,
                    xsave2_len: 4096,
                    disabled_quirks2: 0,
                    apicv_disabled: true,
                },
                virtq,
                vcpus: Vec::new(),
            },
            host_functions: Default::default(),
            image,
            scratch,
            continuations: Vec::new(),
        })
        .unwrap();

        let res = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .stopped_move_profile(StoppedMoveGuestProfile::from_elf_sha256([0; 32]))
            .external_resources_quiesced_guard(std::sync::Arc::new(|| true))
            .restore_paused_kvm_smp(paused, std::time::Duration::from_secs(1), None, false);
        assert!(matches!(
            res,
            Err(crate::HyperlightError::NotSupported { .. })
        ));
    }

    #[test]
    fn transport_settings_are_normalized() {
        let builder = SandboxBuilder::from_bytes([])
            .g2h_queue_size(3)
            .h2g_queue_size(usize::MAX)
            .g2h_buffer_size(0)
            .h2g_buffer_size(2 * PAGE_SIZE + 1)
            .g2h_pool_pages(0)
            .h2g_pool_pages(0);

        assert_eq!(builder.cfg.get_g2h_queue_size(), 4);
        assert_eq!(builder.cfg.get_h2g_queue_size(), 32_768);
        assert_eq!(builder.cfg.get_g2h_buffer_size(), 256);
        assert_eq!(builder.cfg.get_h2g_buffer_size(), 2 * PAGE_SIZE + 1);
        assert_eq!(builder.cfg.get_g2h_pool_pages(), 2);
        assert_eq!(builder.cfg.get_h2g_pool_pages(), 3);
    }

    #[test]
    fn transport_buffer_growth_raises_pool_minima() {
        let builder = SandboxBuilder::from_bytes([])
            .g2h_pool_pages(0)
            .h2g_pool_pages(0)
            .g2h_buffer_size(PAGE_SIZE + 1)
            .h2g_buffer_size(3 * PAGE_SIZE + 1);

        assert_eq!(builder.cfg.get_g2h_buffer_size(), PAGE_SIZE + 1);
        assert_eq!(builder.cfg.get_h2g_buffer_size(), 3 * PAGE_SIZE + 1);
        assert_eq!(builder.cfg.get_g2h_pool_pages(), 3);
        assert_eq!(builder.cfg.get_h2g_pool_pages(), 4);
    }

    #[test]
    fn build_from_file() {
        let path = simple_guest_as_string().unwrap();
        let mut sandbox = SandboxBuilder::from_file(path).build().unwrap();

        let result = sandbox.call::<String>("Echo", "hello".to_string()).unwrap();
        assert_eq!(result, "hello");
    }

    #[test]
    fn build_from_bytes() {
        let bytes = std::fs::read(simple_guest_as_string().unwrap()).unwrap();
        let mut sandbox = SandboxBuilder::from_bytes(bytes).build().unwrap();

        let result = sandbox.call::<String>("Echo", "hello".to_string()).unwrap();
        assert_eq!(result, "hello");
    }

    #[test]
    fn build_from_snapshot() {
        let path = simple_guest_as_string().unwrap();
        let mut sandbox = SandboxBuilder::from_file(path).build().unwrap();
        let snapshot = sandbox.snapshot().unwrap();

        let mut restored = SandboxBuilder::from_snapshot(snapshot).build().unwrap();

        let result = restored
            .call::<String>("Echo", "hello".to_string())
            .unwrap();
        assert_eq!(result, "hello");
    }

    #[test]
    fn multi_vcpu_request_is_rejected_for_legacy_guest_and_snapshot() {
        use crate::HyperlightError;

        let path = simple_guest_as_string().unwrap();
        let err = SandboxBuilder::from_file(&path)
            .num_vcpus(2)
            .unwrap()
            .build()
            .err()
            .unwrap();
        assert!(matches!(
            err,
            HyperlightError::GuestNotSmpCapable { requested: 2 }
        ));

        let mut sandbox = SandboxBuilder::from_file(path).build().unwrap();
        let snapshot = sandbox.snapshot().unwrap();
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        let err = crate::Sandbox::from_snapshot(snapshot, Default::default(), Some(cfg))
            .err()
            .unwrap();
        assert!(matches!(
            err,
            HyperlightError::MultiVcpuUnsupported { requested: 2 }
        ));
    }

    #[test]
    fn build_from_snapshot_accepts_guest_log_level() {
        let path = simple_guest_as_string().unwrap();
        let mut sandbox = SandboxBuilder::from_file(path).build().unwrap();
        let snapshot = sandbox.snapshot().unwrap();

        assert!(
            SandboxBuilder::from_snapshot(snapshot)
                .guest_log_level(LevelFilter::INFO)
                .build()
                .is_ok()
        );
    }
}
