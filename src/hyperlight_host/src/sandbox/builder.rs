// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use hyperlight_common::func::ValueTuple;
use tracing_core::LevelFilter;

use crate::func::{HostFunction, IntoConcurrentHostFunction};
use crate::mem::memory_region::MemoryRegion;
use crate::sandbox::MemoryResetStrategy;
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
#[cfg(gdb)]
use crate::sandbox::config::DebugInfo;
#[cfg(target_arch = "x86_64")]
use crate::sandbox::config::GuestMsrError;
use crate::sandbox::config::{QueueConfig, defaults};
use crate::sandbox::host_funcs::FunctionEntry;
use crate::sandbox::snapshot::Snapshot;
#[allow(deprecated)]
use crate::{GuestBinary, HostFunctions, Result, Sandbox, UninitializedSandbox};

/// Backend-tagged reusable sealed initrd archive for multi-vCPU sandboxes.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SealedSmpInitrd {
    /// Sealed initrd for Linux x86-64 KVM SMP sandboxes.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    Kvm(crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd),
    /// Sealed initrd for Linux x86-64 MSHV SMP sandboxes.
    #[cfg(all(mshv3, target_arch = "x86_64"))]
    Mshv(crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd),
    /// Sealed initrd for macOS Apple Silicon HVF SMP sandboxes.
    #[cfg(all(hvf, target_arch = "aarch64"))]
    Hvf(crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd),
    /// Sealed initrd for Windows x86-64 WHP SMP sandboxes.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    Whp(crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd),
}

#[cfg(all(kvm, target_arch = "x86_64"))]
impl From<crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd> for SealedSmpInitrd {
    fn from(v: crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd) -> Self {
        Self::Kvm(v)
    }
}

#[cfg(all(mshv3, target_arch = "x86_64"))]
impl From<crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd> for SealedSmpInitrd {
    fn from(v: crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd) -> Self {
        Self::Mshv(v)
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
impl From<crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd> for SealedSmpInitrd {
    fn from(v: crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd) -> Self {
        Self::Hvf(v)
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl From<crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd> for SealedSmpInitrd {
    fn from(v: crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd) -> Self {
        Self::Whp(v)
    }
}

impl SealedSmpInitrd {
    /// Seal `bytes` for this host's available SMP hypervisor.
    pub fn for_available_hypervisor(bytes: &[u8]) -> Result<Self> {
        #[cfg(smp_backend)]
        use crate::hypervisor::virtual_machine::HypervisorType;
        use crate::hypervisor::virtual_machine::get_available_hypervisor;

        match get_available_hypervisor() {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Some(HypervisorType::Kvm) => Ok(Self::Kvm(
                crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd::new(bytes)?,
            )),
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Some(HypervisorType::Mshv) => Ok(Self::Mshv(
                crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd::new(bytes)?,
            )),
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Some(HypervisorType::Hvf) => Ok(Self::Hvf(
                crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd::new(bytes)?,
            )),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Some(HypervisorType::Whp) => Ok(Self::Whp(
                crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd::new(bytes)?,
            )),
            _ => {
                let _ = bytes;
                Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
            }
        }
    }

    /// Stream `path` into a sealed initrd for this host's available SMP hypervisor.
    pub fn from_file_for_available_hypervisor(path: impl AsRef<Path>) -> Result<Self> {
        #[cfg(smp_backend)]
        use crate::hypervisor::virtual_machine::HypervisorType;
        use crate::hypervisor::virtual_machine::get_available_hypervisor;

        match get_available_hypervisor() {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Some(HypervisorType::Kvm) => Ok(Self::Kvm(
                crate::hypervisor::virtual_machine::kvm::SealedKvmSmpInitrd::from_file(path)?,
            )),
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Some(HypervisorType::Mshv) => Ok(Self::Mshv(
                crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd::from_file(path)?,
            )),
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Some(HypervisorType::Hvf) => Ok(Self::Hvf(
                crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd::from_file(path)?,
            )),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Some(HypervisorType::Whp) => Ok(Self::Whp(
                crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd::from_file(path)?,
            )),
            _ => {
                let _ = path;
                Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
            }
        }
    }

    /// Unpadded archive byte length supplied by the caller.
    pub fn orig_len(&self) -> usize {
        match *self {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Self::Kvm(ref s) => s.orig_len(),
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Self::Mshv(ref s) => s.orig_len(),
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Self::Hvf(ref s) => s.orig_len(),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Self::Whp(ref s) => s.orig_len(),
        }
    }

    /// Page-aligned Stage-2 mapping byte length.
    pub fn padded_len(&self) -> usize {
        match *self {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Self::Kvm(ref s) => s.padded_len(),
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Self::Mshv(ref s) => s.padded_len(),
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Self::Hvf(ref s) => s.padded_len(),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Self::Whp(ref s) => s.padded_len(),
        }
    }

    /// SHA-256 digest of the zero-padded archive bytes.
    pub fn padded_sha256(&self) -> [u8; 32] {
        match *self {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Self::Kvm(ref s) => s.padded_sha256(),
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Self::Mshv(ref s) => s.padded_sha256(),
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Self::Hvf(ref s) => s.padded_sha256(),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Self::Whp(ref s) => s.padded_sha256(),
        }
    }
}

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
#[allow(deprecated)]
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
    /// The default interrupt retry delay.
    pub const DEFAULT_INTERRUPT_RETRY_DELAY: Duration = defaults::INTERRUPT_RETRY_DELAY;
    /// The default signal offset from `SIGRTMIN` used to interrupt the VCPU thread.
    pub const INTERRUPT_VCPU_SIGRTMIN_OFFSET: u8 = defaults::INTERRUPT_VCPU_SIGRTMIN_OFFSET;
    /// The default writable memory offered to the guest.
    pub const DEFAULT_SCRATCH_SIZE: usize = defaults::SCRATCH_SIZE;
    /// The default guest-to-host virtqueue descriptor count.
    pub const DEFAULT_GUEST_TO_HOST_QUEUE_SIZE: usize = defaults::G2H_QUEUE_SIZE;
    /// The default host-to-guest virtqueue descriptor count.
    pub const DEFAULT_HOST_TO_GUEST_QUEUE_SIZE: usize = defaults::H2G_QUEUE_SIZE;
    /// The default guest-to-host upper-tier buffer size.
    pub const DEFAULT_GUEST_TO_HOST_BUFFER_SIZE: usize = defaults::G2H_BUFFER_SIZE;
    /// The default host-to-guest buffer size.
    pub const DEFAULT_HOST_TO_GUEST_BUFFER_SIZE: usize = defaults::H2G_BUFFER_SIZE;
    /// The default total number of guest-to-host pool pages.
    pub const DEFAULT_GUEST_TO_HOST_POOL_PAGES: usize = defaults::G2H_POOL_PAGES;
    /// The default total number of host-to-guest pool pages.
    pub const DEFAULT_HOST_TO_GUEST_POOL_PAGES: usize = defaults::H2G_POOL_PAGES;
    /// The maximum number of distinct guest MSRs that can be declared.
    #[cfg(target_arch = "x86_64")]
    pub const MAX_GUEST_MSRS: usize = defaults::MAX_GUEST_MSRS;

    #[allow(deprecated)]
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
    #[allow(deprecated)]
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

    /// Prepare a fresh macOS Apple Silicon HVF SMP partition and its host function registry.
    #[cfg(all(hvf, target_arch = "aarch64"))]
    #[allow(deprecated)]
    pub(crate) fn prepare_hvf_smp_reference(
        self,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd,
        )>,
    ) -> Result<crate::hypervisor::virtual_machine::hvf::smp::SmpSandbox> {
        use crate::hypervisor::virtual_machine::hvf::smp::SmpSandbox;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if self.cfg.get_memory_reset_strategy() != MemoryResetStrategy::PlatformDefault
            || self.cfg.get_interrupt_retry_delay()
                != SandboxConfiguration::default().get_interrupt_retry_delay()
        {
            return Err(crate::new_error!(
                "SMP execution does not support reset or retry-delay overrides"
            ));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Hvf)) {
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
        let mut smp = SmpSandbox::new(bytes, self.cfg, self.host_funcs.into_inner(), initrd)?;
        smp.set_approved_stopped_move_profile(self.stopped_move_profile);
        smp.set_external_resources_clean_guard(self.external_resources_clean);
        Ok(smp)
    }

    /// Boot an AArch64 SMP ELF on macOS Apple Silicon HVF with 2 to 8 vCPUs.
    pub fn build_hvf_smp(self, timeout: std::time::Duration) -> Result<Sandbox> {
        self.build_hvf_smp_boot(timeout, None)
    }

    /// Boot an AArch64 SMP ELF on macOS HVF with one immutable archive at GPA
    /// `0xFEF00000` or `0x100000000`.
    pub fn build_hvf_smp_with_initrd(
        self,
        timeout: std::time::Duration,
        gpa: u64,
        bytes: Vec<u8>,
    ) -> Result<Sandbox> {
        self.build_hvf_smp_boot(timeout, Some((gpa, bytes)))
    }

    /// Boot an AArch64 SMP ELF on macOS HVF with an optional pre-sealed
    /// [`SealedHvfSmpInitrd`](crate::SealedHvfSmpInitrd).
    #[cfg(all(hvf, target_arch = "aarch64"))]
    pub fn build_hvf_smp_with_sealed_initrd(
        self,
        timeout: std::time::Duration,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd,
        )>,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let config = self.cfg;
        let mut cpu = self.prepare_hvf_smp_reference(initrd)?;
        let deadline = std::time::Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| crate::new_error!("SMP boot deadline overflows"))?;
        cpu.boot(deadline)?;
        Ok(Sandbox::from_smp(cpu, config, timeout))
    }

    #[cfg(all(hvf, target_arch = "aarch64"))]
    fn build_hvf_smp_boot(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<Sandbox> {
        use crate::hypervisor::virtual_machine::hvf::SealedHvfSmpInitrd;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Hvf)) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: self.cfg.get_num_vcpus(),
            });
        }
        let sealed = initrd
            .map(|(gpa, bytes)| {
                Ok::<_, crate::HyperlightError>((gpa, SealedHvfSmpInitrd::new(&bytes)?))
            })
            .transpose()?;
        self.build_hvf_smp_with_sealed_initrd(timeout, sealed)
    }

    #[cfg(not(all(hvf, target_arch = "aarch64")))]
    fn build_hvf_smp_boot(
        self,
        _timeout: std::time::Duration,
        _initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<Sandbox> {
        Err(crate::HyperlightError::MultiVcpuUnsupported {
            requested: self.cfg.get_num_vcpus(),
        })
    }

    /// Prepare a fresh Linux x86-64 MSHV SMP partition and its host function registry.
    #[cfg(all(mshv3, target_arch = "x86_64"))]
    #[allow(deprecated)]
    pub(crate) fn prepare_mshv_smp_reference(
        self,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<crate::hypervisor::virtual_machine::mshv::SmpSandbox> {
        use crate::hypervisor::virtual_machine::mshv::SmpSandbox;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if self.cfg.get_memory_reset_strategy() != MemoryResetStrategy::PlatformDefault
            || self.cfg.get_interrupt_retry_delay()
                != SandboxConfiguration::default().get_interrupt_retry_delay()
        {
            return Err(crate::new_error!(
                "SMP execution does not support reset or retry-delay overrides"
            ));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Mshv)) {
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

    /// Boot an x86-64 SMP ELF on Linux MSHV with 2 to 8 vCPUs.
    pub fn build_mshv_smp(self, timeout: std::time::Duration) -> Result<Sandbox> {
        self.build_mshv_smp_boot(timeout, None, false)
    }

    /// Boot an x86-64 SMP ELF on Linux MSHV with one immutable archive at GPA
    /// `0xFEF00000` or `0x100000000`.
    pub fn build_mshv_smp_with_initrd(
        self,
        timeout: std::time::Duration,
        gpa: u64,
        bytes: Vec<u8>,
    ) -> Result<Sandbox> {
        self.build_mshv_smp_boot(timeout, Some((gpa, bytes)), false)
    }

    /// Boot an x86-64 SMP ELF on Linux MSHV with the CPL0 syscall ABI and an
    /// optional initrd archive.
    pub fn build_mshv_smp_with_cpl0_syscalls(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<Sandbox> {
        self.build_mshv_smp_boot(timeout, initrd, true)
    }

    /// Boot an x86-64 MSHV SMP ELF with an optional pre-sealed
    /// [`SealedMshvSmpInitrd`](crate::SealedMshvSmpInitrd) and optional CPL0 syscall entry.
    #[cfg(all(mshv3, target_arch = "x86_64"))]
    pub fn build_mshv_smp_with_sealed_initrd(
        self,
        timeout: std::time::Duration,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let config = self.cfg;
        let mut cpu = self.prepare_mshv_smp_reference(initrd, cpl0_syscalls)?;
        let deadline = std::time::Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| crate::new_error!("SMP boot deadline overflows"))?;
        cpu.boot(deadline)?;
        Ok(Sandbox::from_smp(cpu, config, timeout))
    }

    #[cfg(all(mshv3, target_arch = "x86_64"))]
    fn build_mshv_smp_boot(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        use crate::hypervisor::virtual_machine::mshv::SealedMshvSmpInitrd;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Mshv)) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: self.cfg.get_num_vcpus(),
            });
        }
        let sealed = initrd
            .map(|(gpa, bytes)| {
                Ok::<_, crate::HyperlightError>((gpa, SealedMshvSmpInitrd::new(&bytes)?))
            })
            .transpose()?;
        self.build_mshv_smp_with_sealed_initrd(timeout, sealed, cpl0_syscalls)
    }

    #[cfg(not(all(mshv3, target_arch = "x86_64")))]
    fn build_mshv_smp_boot(
        self,
        _timeout: std::time::Duration,
        _initrd: Option<(u64, Vec<u8>)>,
        _cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        Err(crate::HyperlightError::MultiVcpuUnsupported {
            requested: self.cfg.get_num_vcpus(),
        })
    }

    /// Prepare a fresh Windows x86-64 WHP SMP partition and its host function registry.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[allow(deprecated)]
    pub(crate) fn prepare_whp_smp_reference(
        self,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<crate::hypervisor::virtual_machine::whp::SmpSandbox> {
        use crate::hypervisor::virtual_machine::whp::SmpSandbox;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if self.cfg.get_memory_reset_strategy() != MemoryResetStrategy::PlatformDefault {
            return Err(crate::new_error!(
                "SMP execution does not support memory reset strategy overrides"
            ));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Whp)) {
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
        SmpSandbox::new(
            bytes,
            self.cfg,
            self.host_funcs.into_inner(),
            initrd,
            cpl0_syscalls,
        )
    }

    /// Boot an x86-64 SMP ELF on Windows WHP with 2 to 8 vCPUs.
    pub fn build_whp_smp(self, timeout: std::time::Duration) -> Result<Sandbox> {
        self.build_whp_smp_boot(timeout, None, false)
    }

    /// Boot an x86-64 SMP ELF on Windows WHP with one immutable archive at GPA
    /// `0xFEF00000` or `0x100000000`.
    pub fn build_whp_smp_with_initrd(
        self,
        timeout: std::time::Duration,
        gpa: u64,
        bytes: Vec<u8>,
    ) -> Result<Sandbox> {
        self.build_whp_smp_boot(timeout, Some((gpa, bytes)), false)
    }

    /// Boot an x86-64 SMP ELF on Windows WHP with the CPL0 syscall ABI and an
    /// optional initrd archive.
    pub fn build_whp_smp_with_cpl0_syscalls(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
    ) -> Result<Sandbox> {
        self.build_whp_smp_boot(timeout, initrd, true)
    }

    /// Boot an x86-64 WHP SMP ELF with an optional pre-sealed
    /// [`SealedWhpSmpInitrd`](crate::SealedWhpSmpInitrd) and optional CPL0 syscall entry.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    pub fn build_whp_smp_with_sealed_initrd(
        self,
        timeout: std::time::Duration,
        initrd: Option<(
            u64,
            crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd,
        )>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let config = self.cfg;
        let mut cpu = self.prepare_whp_smp_reference(initrd, cpl0_syscalls)?;
        let deadline = std::time::Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| crate::new_error!("SMP boot deadline overflows"))?;
        cpu.boot(deadline)?;
        Ok(Sandbox::from_smp(cpu, config, timeout))
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn build_whp_smp_boot(
        self,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        use crate::hypervisor::virtual_machine::whp::SealedWhpSmpInitrd;
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        if !matches!(get_available_hypervisor(), Some(HypervisorType::Whp)) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: self.cfg.get_num_vcpus(),
            });
        }
        let sealed = initrd
            .map(|(gpa, bytes)| {
                Ok::<_, crate::HyperlightError>((gpa, SealedWhpSmpInitrd::new(&bytes)?))
            })
            .transpose()?;
        self.build_whp_smp_with_sealed_initrd(timeout, sealed, cpl0_syscalls)
    }

    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    fn build_whp_smp_boot(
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
        use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        match get_available_hypervisor() {
            Some(HypervisorType::Kvm) => {}
            #[allow(unreachable_patterns)]
            Some(_) => {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
                });
            }
            None => {
                return Err(crate::HyperlightError::MultiVcpuUnsupported {
                    requested: self.cfg.get_num_vcpus(),
                });
            }
        }
        if paused.backend_kind() != Some(super::snapshot::PausedBackendKind::KvmX86_64) {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "paused machine backend does not match destination KVM hypervisor",
            });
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
            match get_available_hypervisor() {
                Some(HypervisorType::Kvm) => {}
                #[allow(unreachable_patterns)]
                Some(_) => {
                    return Err(crate::HyperlightError::NotSupported {
                        reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
                    });
                }
                None => {
                    return Err(crate::HyperlightError::MultiVcpuUnsupported {
                        requested: self.cfg.get_num_vcpus(),
                    });
                }
            }
            if paused.backend_kind() != Some(super::snapshot::PausedBackendKind::KvmX86_64) {
                return Err(crate::HyperlightError::InvalidPausedMachine {
                    reason: "paused machine backend does not match destination KVM hypervisor",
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

    /// Consume a linear 1-to-1 [`PausedMachine`](super::snapshot::PausedMachine) into a
    /// fresh matching-backend SMP sandbox (`KVM`, `MSHV`, or `HVF`) with an optional
    /// pre-sealed [`SealedSmpInitrd`] without bumping `snapshot_generation`.
    pub fn restore_paused_smp_with_sealed_initrd(
        self,
        paused: super::snapshot::PausedMachine,
        timeout: std::time::Duration,
        initrd: Option<(u64, SealedSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        use super::snapshot::PausedBackendKind;
        #[cfg(smp_backend)]
        use crate::hypervisor::virtual_machine::HypervisorType;
        use crate::hypervisor::virtual_machine::get_available_hypervisor;

        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        let Some(kind) = paused.backend_kind() else {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine payload already taken",
            });
        };

        match get_available_hypervisor() {
            #[cfg(all(kvm, target_arch = "x86_64"))]
            Some(HypervisorType::Kvm) => {
                if kind != PausedBackendKind::KvmX86_64 {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "paused machine backend does not match destination KVM hypervisor",
                    });
                }
                let kvm_initrd = match initrd {
                    None => None,
                    Some((gpa, SealedSmpInitrd::Kvm(s))) => Some((gpa, s)),
                    #[allow(unreachable_patterns)]
                    Some(_) => {
                        return Err(crate::HyperlightError::InvalidPausedMachine {
                            reason: "sealed initrd backend does not match destination KVM hypervisor",
                        });
                    }
                };
                self.restore_paused_kvm_smp_with_sealed_initrd(
                    paused,
                    timeout,
                    kvm_initrd,
                    cpl0_syscalls,
                )
            }
            #[cfg(all(mshv3, target_arch = "x86_64"))]
            Some(HypervisorType::Mshv) => {
                if kind != PausedBackendKind::MshvX86_64 {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "paused machine backend does not match destination MSHV hypervisor",
                    });
                }
                let mshv_initrd = match initrd {
                    None => None,
                    Some((gpa, SealedSmpInitrd::Mshv(s))) => Some((gpa, s)),
                    #[allow(unreachable_patterns)]
                    Some(_) => {
                        return Err(crate::HyperlightError::InvalidPausedMachine {
                            reason: "sealed initrd backend does not match destination MSHV hypervisor",
                        });
                    }
                };
                let config = self.cfg;
                let mut cpu = self.prepare_mshv_smp_reference(mshv_initrd, cpl0_syscalls)?;
                cpu.resume_from_token(paused)?;
                Ok(Sandbox::from_smp(cpu, config, timeout))
            }
            #[cfg(all(hvf, target_arch = "aarch64"))]
            Some(HypervisorType::Hvf) => {
                if kind != PausedBackendKind::HvfAarch64 {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "paused machine backend does not match destination HVF hypervisor",
                    });
                }
                if cpl0_syscalls {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "AArch64 HVF SMP does not use x86-64 CPL0 syscalls",
                    });
                }
                let hvf_initrd = match initrd {
                    None => None,
                    Some((gpa, SealedSmpInitrd::Hvf(s))) => Some((gpa, s)),
                    #[allow(unreachable_patterns)]
                    Some(_) => {
                        return Err(crate::HyperlightError::InvalidPausedMachine {
                            reason: "sealed initrd backend does not match destination HVF hypervisor",
                        });
                    }
                };
                let config = self.cfg;
                let mut cpu = self.prepare_hvf_smp_reference(hvf_initrd)?;
                cpu.resume_from_token(paused)?;
                Ok(Sandbox::from_smp(cpu, config, timeout))
            }
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            Some(HypervisorType::Whp) => {
                let _ = (initrd, cpl0_syscalls);
                Err(crate::HyperlightError::NotSupported {
                    reason: "stopped-machine live move is not supported on WHP",
                })
            }
            _ => {
                let _ = (initrd, cpl0_syscalls);
                #[cfg(target_arch = "x86_64")]
                if kind == PausedBackendKind::HvfAarch64 {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "paused machine architecture does not match x86-64 host",
                    });
                }
                #[cfg(target_arch = "aarch64")]
                if kind != PausedBackendKind::HvfAarch64 {
                    return Err(crate::HyperlightError::InvalidPausedMachine {
                        reason: "paused machine architecture does not match AArch64 host",
                    });
                }
                Err(crate::HyperlightError::MultiVcpuUnsupported {
                    requested: self.cfg.get_num_vcpus(),
                })
            }
        }
    }

    /// Consume a linear 1-to-1 [`PausedMachine`](super::snapshot::PausedMachine) into a
    /// fresh matching-backend SMP sandbox (`KVM`, `MSHV`, or `HVF`) without bumping
    /// `snapshot_generation`.
    pub fn restore_paused_smp(
        self,
        paused: super::snapshot::PausedMachine,
        timeout: std::time::Duration,
        initrd: Option<(u64, Vec<u8>)>,
        cpl0_syscalls: bool,
    ) -> Result<Sandbox> {
        if timeout.is_zero() {
            return Err(crate::new_error!("SMP operation timeout must be positive"));
        }
        if paused.backend_kind().is_none() {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine payload already taken",
            });
        }
        #[cfg(target_os = "windows")]
        if matches!(
            crate::hypervisor::virtual_machine::get_available_hypervisor(),
            Some(crate::hypervisor::virtual_machine::HypervisorType::Whp)
        ) {
            let _ = initrd;
            return Err(crate::HyperlightError::NotSupported {
                reason: "stopped-machine live move is not supported on WHP",
            });
        }
        let sealed = match initrd {
            None => None,
            Some((gpa, bytes)) => Some((gpa, SealedSmpInitrd::for_available_hypervisor(&bytes)?)),
        };
        self.restore_paused_smp_with_sealed_initrd(paused, timeout, sealed, cpl0_syscalls)
    }

    /// Create the sandbox.
    #[allow(deprecated)]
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
    ///
    /// [`Self::shared_mem_size`] reports the size of that region.
    pub fn mapped_file_cow(mut self, path: impl AsRef<Path>, guest_base: u64) -> Self {
        self.mapped_file_cow
            .push((path.as_ref().to_path_buf(), guest_base));
        self
    }

    /// The size in bytes of the sandbox's primary shared memory region.
    ///
    /// The region starts at `0x4000`. Guest addresses passed to
    /// [`Self::mapped_file_cow`] must lie outside it.
    ///
    /// The size depends on the guest binary, so
    /// this loads the guest binary and lays out guest memory to compute it.
    /// Call it once, after the memory settings are final.
    pub fn shared_mem_size(&self) -> Result<usize> {
        match &self.source {
            Source::Snapshot(snapshot) => Ok(snapshot.snapshot_memory().gpa_span_len()),
            Source::GuestBinary(guest_binary) => {
                Snapshot::mem_size_for_binary(guest_binary, self.cfg)
            }
        }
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
    pub fn host_function<Args: ValueTuple, Output: ValueTuple>(
        mut self,
        name: impl AsRef<str>,
        host_func: impl Into<HostFunction<Output, Args>>,
    ) -> Self {
        let func = host_func.into().into();
        let name = name.as_ref().to_string();

        let entry = FunctionEntry {
            function: func,
            parameter_types: Args::TYPES,
            return_types: Output::TYPES,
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
    pub fn concurrent_host_function<Args: ValueTuple, Output: ValueTuple>(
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

    /// Replace all guest-to-host queue settings, applying [`QueueConfig`] normalization.
    pub fn guest_to_host_queue(mut self, config: QueueConfig) -> Self {
        self.cfg.set_g2h_queue_size(config.queue_size);
        self.cfg.set_g2h_buffer_size(config.buffer_size);
        self.cfg.set_g2h_pool_pages(config.pool_pages);
        self
    }

    /// The normalized guest-to-host queue settings requested for construction.
    ///
    /// A snapshot's layout overrides these settings during [`Self::build`].
    pub fn get_guest_to_host_queue(&self) -> QueueConfig {
        QueueConfig {
            queue_size: self.cfg.get_g2h_queue_size(),
            buffer_size: self.cfg.get_g2h_buffer_size(),
            pool_pages: self.cfg.get_g2h_pool_pages(),
        }
    }

    /// Replace all host-to-guest queue settings, applying [`QueueConfig`] normalization.
    pub fn host_to_guest_queue(mut self, config: QueueConfig) -> Self {
        self.cfg.set_h2g_queue_size(config.queue_size);
        self.cfg.set_h2g_buffer_size(config.buffer_size);
        self.cfg.set_h2g_pool_pages(config.pool_pages);
        self
    }

    /// The normalized host-to-guest queue settings requested for construction.
    ///
    /// A snapshot's layout overrides these settings during [`Self::build`].
    pub fn get_host_to_guest_queue(&self) -> QueueConfig {
        QueueConfig {
            queue_size: self.cfg.get_h2g_queue_size(),
            buffer_size: self.cfg.get_h2g_buffer_size(),
            pool_pages: self.cfg.get_h2g_pool_pages(),
        }
    }

    /// Set the guest-to-host virtqueue descriptor count.
    ///
    /// Values are rounded up to a power of two in `2..=32768`.
    pub fn guest_to_host_queue_size(mut self, size: usize) -> Self {
        self.cfg.set_g2h_queue_size(size);
        self
    }

    /// Set the host-to-guest virtqueue descriptor count.
    ///
    /// Values are rounded up to a power of two in `2..=32768`.
    pub fn host_to_guest_queue_size(mut self, size: usize) -> Self {
        self.cfg.set_h2g_queue_size(size);
        self
    }

    /// Set the guest-to-host upper-tier buffer capacity in bytes.
    ///
    /// Values are clamped to `256..=u32::MAX`. The pool grows if needed.
    pub fn guest_to_host_buffer_size(mut self, size: usize) -> Self {
        self.cfg.set_g2h_buffer_size(size);
        self
    }

    /// Set the host-to-guest buffer capacity in bytes.
    ///
    /// Values are clamped to `256..=u32::MAX`. The pool grows if needed.
    pub fn host_to_guest_buffer_size(mut self, size: usize) -> Self {
        self.cfg.set_h2g_buffer_size(size);
        self
    }

    /// Set the guest-to-host pool size in guest pages.
    ///
    /// The configured value is raised to the minimum transport capacity.
    pub fn guest_to_host_pool_pages(mut self, pages: usize) -> Self {
        self.cfg.set_g2h_pool_pages(pages);
        self
    }

    /// Set the host-to-guest pool size in guest pages.
    ///
    /// The configured value is raised to the minimum transport capacity.
    pub fn host_to_guest_pool_pages(mut self, pages: usize) -> Self {
        self.cfg.set_h2g_pool_pages(pages);
        self
    }

    /// Declare MSRs the guest owns, saved and restored with the rest of the
    /// sandbox state. Adds to the declared set, so repeated calls accumulate.
    ///
    /// On KVM, the guest can access only declared MSRs. On MSHV and WHP,
    /// declarations control saved state but do not restrict guest access.
    ///
    /// # Errors
    ///
    /// Returns [`GuestMsrError::CapacityExceeded`] if the distinct entries
    /// would exceed [`Self::MAX_GUEST_MSRS`]. The declared set is unchanged on
    /// error.
    #[cfg(target_arch = "x86_64")]
    pub fn guest_msrs(mut self, indices: &[u32]) -> std::result::Result<Self, GuestMsrError> {
        self.cfg.guest_msrs(indices)?;
        Ok(self)
    }

    /// Set how long to wait between attempts to signal the VCPU thread.
    #[cfg(any(kvm, mshv3, hvf))]
    pub fn interrupt_retry_delay(mut self, delay: Duration) -> Self {
        self.cfg.set_interrupt_retry_delay(delay);
        self
    }

    /// How long to wait between attempts to signal the VCPU thread.
    #[cfg(any(kvm, mshv3, hvf))]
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
    use std::time::Duration;

    use hyperlight_common::vmem::PAGE_SIZE;
    use hyperlight_testing::simple_guest_as_string;
    use tracing_core::LevelFilter;

    use super::{QueueConfig, SandboxBuilder};

    #[test]
    fn configuration_defaults_are_exposed() {
        assert_eq!(
            SandboxBuilder::DEFAULT_INTERRUPT_RETRY_DELAY,
            Duration::from_micros(500)
        );
        assert_eq!(SandboxBuilder::INTERRUPT_VCPU_SIGRTMIN_OFFSET, 0);
        assert_eq!(SandboxBuilder::DEFAULT_SCRATCH_SIZE, 0x64000);
        assert_eq!(SandboxBuilder::DEFAULT_GUEST_TO_HOST_QUEUE_SIZE, 64);
        assert_eq!(SandboxBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE, 32);
        assert_eq!(SandboxBuilder::DEFAULT_GUEST_TO_HOST_BUFFER_SIZE, PAGE_SIZE);
        assert_eq!(SandboxBuilder::DEFAULT_HOST_TO_GUEST_BUFFER_SIZE, PAGE_SIZE);
        assert_eq!(SandboxBuilder::DEFAULT_GUEST_TO_HOST_POOL_PAGES, 12);
        assert_eq!(SandboxBuilder::DEFAULT_HOST_TO_GUEST_POOL_PAGES, 8);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(SandboxBuilder::MAX_GUEST_MSRS, 16);
    }

    #[test]
    #[allow(deprecated)]
    fn shared_mem_size_matches_the_built_sandbox() {
        let path = simple_guest_as_string().unwrap();

        let builder = SandboxBuilder::from_file(&path).scratch_size(1024 * 1024);
        let reported = builder.shared_mem_size().unwrap();

        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_scratch_size(1024 * 1024);
        let uninit =
            crate::UninitializedSandbox::new(crate::GuestBinary::FilePath(path.into()), Some(cfg))
                .unwrap();

        assert_eq!(reported, uninit.shared_mem_size());
    }

    #[test]
    fn shared_mem_size_handles_multi_gigabyte_layouts() {
        let path = simple_guest_as_string().unwrap();
        let expected = SandboxBuilder::from_file(&path).shared_mem_size().unwrap();

        let size = SandboxBuilder::from_file(&path)
            .scratch_size(4 * 1024 * 1024 * 1024)
            .shared_mem_size()
            .unwrap();

        assert_eq!(size, expected);
    }

    #[test]
    fn shared_mem_size_is_independent_of_scratch_size() {
        let path = simple_guest_as_string().unwrap();

        let small = SandboxBuilder::from_file(&path).shared_mem_size().unwrap();
        let large = SandboxBuilder::from_file(&path)
            .scratch_size(8 * 1024 * 1024)
            .shared_mem_size()
            .unwrap();

        assert_eq!(large, small);
    }

    #[test]
    fn shared_mem_size_bounds_the_file_mapping_region() {
        use std::io::Write;

        use crate::mem::layout::SandboxMemoryLayout;

        let path = simple_guest_as_string().unwrap();
        let size = SandboxBuilder::from_file(&path).shared_mem_size().unwrap();

        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&vec![0u8; PAGE_SIZE]).unwrap();

        let just_outside = SandboxMemoryLayout::BASE_ADDRESS as u64 + size as u64;
        assert!(
            SandboxBuilder::from_file(&path)
                .mapped_file_cow(file.path(), just_outside)
                .build()
                .is_ok()
        );

        let just_inside = just_outside - PAGE_SIZE as u64;
        assert!(
            SandboxBuilder::from_file(&path)
                .mapped_file_cow(file.path(), just_inside)
                .build()
                .is_err()
        );
    }

    #[test]
    fn shared_mem_size_from_snapshot_reports_the_snapshot_region() {
        let path = simple_guest_as_string().unwrap();
        let mut sandbox = SandboxBuilder::from_file(&path).build().unwrap();
        let snapshot = sandbox.snapshot().unwrap();

        let size = SandboxBuilder::from_snapshot(snapshot.clone())
            .shared_mem_size()
            .unwrap();

        assert!(size > 0);
        assert!(size.is_multiple_of(PAGE_SIZE));
        assert_eq!(
            SandboxBuilder::from_snapshot(snapshot)
                .shared_mem_size()
                .unwrap(),
            size
        );
    }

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

    #[cfg(not(all(mshv3, target_arch = "x86_64")))]
    #[test]
    fn mshv_smp_rejects_other_backends_before_loading_the_guest() {
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_mshv_smp(std::time::Duration::from_secs(1));
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_mshv_smp_with_initrd(std::time::Duration::from_secs(1), 0xfef0_0000, vec![1]);
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
    }

    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    #[test]
    fn whp_smp_rejects_other_backends_before_loading_the_guest() {
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_whp_smp(std::time::Duration::from_secs(1));
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
        let result = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .build_whp_smp_with_initrd(std::time::Duration::from_secs(1), 0xfef0_0000, vec![1]);
        assert!(matches!(
            result,
            Err(crate::HyperlightError::MultiVcpuUnsupported { requested: 2 })
        ));
    }

    #[cfg(not(all(kvm, target_arch = "x86_64")))]
    #[test]
    #[allow(deprecated)]
    fn stopped_machine_move_returns_typed_not_supported_off_kvm_smp() {
        use crate::mem::layout::SandboxMemoryLayout;
        use crate::mem::shared_mem::ExclusiveSharedMemory;
        use crate::mem::virtq::{VirtqSnapshot, bind_smp_queues, export_smp_queues};
        use crate::sandbox::SandboxConfiguration;
        use crate::sandbox::snapshot::paused::{
            CAP_EXCEPTION_PAYLOAD, CAP_IMMEDIATE_EXIT, CAP_SIGNAL_MSI, CAP_SPLIT_IRQCHIP,
            CAP_SREGS2, CAP_SYNC_REGS, CAP_XSAVE2, MT_PAUSED_MACHINE_CONFIG_V1,
            MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1,
            PAUSED_MACHINE_FORMAT_VERSION, PausedBackendState, PausedCapabilityProfile,
            PausedMachine, PausedMachineConfig, PausedMachineInner, SparsePageBlob,
            StoppedMoveGuestProfile,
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
        let (g2h, h2g, _sb, _ctls, _m, _u) =
            bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
        let virtq = export_smp_queues(&layout, &h2g, g2h.iter()).unwrap();
        drop((g2h, h2g, _sb, _ctls, _m, _u));
        let scratch = SparsePageBlob::from_slice(&vec![0u8; size]).unwrap();
        let image = SparsePageBlob::from_slice(&vec![0u8; PAGE_SIZE]).unwrap();
        let make_kvm_paused = || {
            PausedMachine::new(PausedMachineInner {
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
                    scratch_size: size,
                    transport: [0; 6],
                    num_vcpus: 0,
                    wakes: 0,
                    next_cid: 1,
                    dispatch: (0x4000, 0x8000),
                    virtq: virtq.clone(),
                    backend: PausedBackendState::KvmX86_64 {
                        cpl0_syscall_entry: None,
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
                        vcpus: Vec::new(),
                    },
                },
                host_functions: Default::default(),
                image: image.clone(),
                scratch: scratch.clone(),
                continuations: Vec::new(),
            })
            .unwrap()
        };

        let res = SandboxBuilder::from_bytes([])
            .num_vcpus(2)
            .unwrap()
            .stopped_move_profile(StoppedMoveGuestProfile::from_elf_sha256([0; 32]))
            .external_resources_quiesced_guard(std::sync::Arc::new(|| true))
            .restore_paused_kvm_smp(
                make_kvm_paused(),
                std::time::Duration::from_secs(1),
                None,
                false,
            );
        assert!(matches!(
            res,
            Err(crate::HyperlightError::NotSupported { .. })
        ));

        #[cfg(all(hvf, target_arch = "aarch64"))]
        if crate::is_hypervisor_present() {
            let mismatch = SandboxBuilder::from_bytes([])
                .num_vcpus(2)
                .unwrap()
                .restore_paused_smp(
                    make_kvm_paused(),
                    std::time::Duration::from_secs(1),
                    None,
                    false,
                );
            assert!(matches!(
                mismatch,
                Err(crate::HyperlightError::InvalidPausedMachine { .. })
            ));
        }
    }

    #[test]
    fn transport_settings_are_normalized() {
        let builder = SandboxBuilder::from_bytes([])
            .guest_to_host_queue_size(3)
            .host_to_guest_queue_size(usize::MAX)
            .guest_to_host_buffer_size(0)
            .host_to_guest_buffer_size(2 * PAGE_SIZE + 1)
            .guest_to_host_pool_pages(0)
            .host_to_guest_pool_pages(0);

        assert_eq!(builder.cfg.get_g2h_queue_size(), 4);
        assert_eq!(builder.cfg.get_h2g_queue_size(), 32_768);
        assert_eq!(builder.cfg.get_g2h_buffer_size(), 256);
        assert_eq!(builder.cfg.get_h2g_buffer_size(), 2 * PAGE_SIZE + 1);
        assert_eq!(builder.cfg.get_g2h_pool_pages(), 2);
        assert_eq!(builder.cfg.get_h2g_pool_pages(), 3);
    }

    #[test]
    fn whole_queue_settings_are_normalized_per_direction() {
        let builder = SandboxBuilder::from_bytes([])
            .guest_to_host_queue(QueueConfig {
                queue_size: 3,
                buffer_size: PAGE_SIZE + 1,
                pool_pages: 0,
            })
            .host_to_guest_queue(QueueConfig {
                queue_size: usize::MAX,
                buffer_size: 0,
                pool_pages: 0,
            });

        assert_eq!(
            builder.get_guest_to_host_queue(),
            QueueConfig {
                queue_size: 4,
                buffer_size: PAGE_SIZE + 1,
                pool_pages: 3,
            }
        );
        assert_eq!(
            builder.get_host_to_guest_queue(),
            QueueConfig {
                queue_size: 32_768,
                buffer_size: 256,
                pool_pages: 1,
            }
        );
    }

    #[test]
    fn whole_queue_settings_replace_enlarged_pools() {
        let builder = SandboxBuilder::from_bytes([])
            .guest_to_host_buffer_size(16 * PAGE_SIZE)
            .host_to_guest_buffer_size(16 * PAGE_SIZE)
            .guest_to_host_queue(QueueConfig::DEFAULT_GUEST_TO_HOST);

        assert_eq!(
            builder.get_guest_to_host_queue(),
            QueueConfig::DEFAULT_GUEST_TO_HOST
        );
        assert_eq!(
            builder.get_host_to_guest_queue().buffer_size,
            16 * PAGE_SIZE
        );
        assert_eq!(builder.get_host_to_guest_queue().pool_pages, 16);

        let builder = builder
            .host_to_guest_queue(QueueConfig::DEFAULT_HOST_TO_GUEST)
            .guest_to_host_queue_size(3)
            .host_to_guest_buffer_size(PAGE_SIZE + 1);

        assert_eq!(
            builder.get_guest_to_host_queue(),
            QueueConfig {
                queue_size: 4,
                ..QueueConfig::DEFAULT_GUEST_TO_HOST
            }
        );
        assert_eq!(
            builder.get_host_to_guest_queue(),
            QueueConfig {
                buffer_size: PAGE_SIZE + 1,
                ..QueueConfig::DEFAULT_HOST_TO_GUEST
            }
        );
    }

    #[test]
    fn transport_buffer_growth_raises_pool_minima() {
        let builder = SandboxBuilder::from_bytes([])
            .guest_to_host_pool_pages(0)
            .host_to_guest_pool_pages(0)
            .guest_to_host_buffer_size(PAGE_SIZE + 1)
            .host_to_guest_buffer_size(3 * PAGE_SIZE + 1);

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
    #[allow(deprecated)]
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
