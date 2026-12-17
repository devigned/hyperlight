// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use std::cell::{Cell, RefCell};
use std::cmp::min;
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;

use elfcore::{
    ArchComponentState, ArchState, CoreDumpBuilder, CoreError, Elf64_Auxv, ProcessInfoSource,
    ReadProcessMemory, ThreadView, VaProtection, VaRegion,
};
use hyperlight_common::vmem::{self, MappingKind, PAGE_SIZE};
use jiff::ZonedDateTime;

use crate::hypervisor::hyperlight_vm::HyperlightVm;
#[cfg(target_arch = "aarch64")]
use crate::hypervisor::regs::CommonFpu;
use crate::hypervisor::regs::CommonRegisters;
#[cfg(target_arch = "x86_64")]
use crate::hypervisor::regs::CommonSpecialRegisters;
use crate::mem::memory_region::{CrashDumpRegion, MemoryRegionFlags};
use crate::mem::mgr::SandboxMemoryManager;
use crate::mem::shared_mem::HostSharedMemory;
use crate::{Result, new_error};

#[cfg(target_arch = "x86_64")]
const NT_X86_XSTATE: u32 = 0x202;
#[cfg(target_arch = "aarch64")]
const NT_PRFPREG: u32 = 2;
#[cfg(target_arch = "aarch64")]
const AARCH64_FPSIMD_BYTES: usize = 528;

/// This constant identifies the entry point of the program in an Auxiliary Vector
/// note of ELF. This tells a debugger whether the entry point of the program changed
/// so it can load the symbols correctly.
const AT_ENTRY: u64 = 9;
/// This constant is used to mark the end of the Auxiliary Vector note
const AT_NULL: u64 = 0;
/// The PID of the core dump process - this is a placeholder value
const CORE_DUMP_PID: i32 = 1;
/// The page size of the core dump
const CORE_DUMP_PAGE_SIZE: usize = 0x1000;

/// Process name and command line in the core dump. Sandboxes do not
/// record which guest binary they run.
const UNKNOWN_PROCESS: &str = "<unknown>";

/// Per-vCPU register and extended FP/SIMD state for an ELF core dump thread (`NT_PRSTATUS`).
#[derive(Clone, Debug)]
pub(crate) struct VcpuCrashState {
    pub(crate) tid: i32,
    #[cfg(target_arch = "x86_64")]
    pub(crate) regs: [u64; 27],
    #[cfg(target_arch = "x86_64")]
    pub(crate) xsave: Vec<u8>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) regs: [u64; 34],
    #[cfg(target_arch = "aarch64")]
    pub(crate) fpsimd: Vec<u8>,
}

impl VcpuCrashState {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_x86_64(
        vcpu_id: usize,
        vcpu_regs: &CommonRegisters,
        sregs: &CommonSpecialRegisters,
        xsave: Vec<u8>,
    ) -> Self {
        let mut regs = [0u64; 27];
        regs[0] = vcpu_regs.r15;
        regs[1] = vcpu_regs.r14;
        regs[2] = vcpu_regs.r13;
        regs[3] = vcpu_regs.r12;
        regs[4] = vcpu_regs.rbp;
        regs[5] = vcpu_regs.rbx;
        regs[6] = vcpu_regs.r11;
        regs[7] = vcpu_regs.r10;
        regs[8] = vcpu_regs.r9;
        regs[9] = vcpu_regs.r8;
        regs[10] = vcpu_regs.rax;
        regs[11] = vcpu_regs.rcx;
        regs[12] = vcpu_regs.rdx;
        regs[13] = vcpu_regs.rsi;
        regs[14] = vcpu_regs.rdi;
        regs[15] = 0; // orig_rax
        regs[16] = vcpu_regs.rip;
        regs[17] = u64::from(sregs.cs.selector);
        regs[18] = vcpu_regs.rflags;
        regs[19] = vcpu_regs.rsp;
        regs[20] = u64::from(sregs.ss.selector);
        regs[21] = sregs.fs.base;
        regs[22] = sregs.gs.base;
        regs[23] = u64::from(sregs.ds.selector);
        regs[24] = u64::from(sregs.es.selector);
        regs[25] = u64::from(sregs.fs.selector);
        regs[26] = u64::from(sregs.gs.selector);
        Self {
            tid: i32::try_from(vcpu_id + 1).unwrap_or(i32::MAX),
            regs,
            xsave,
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn from_aarch64(
        vcpu_id: usize,
        vcpu_regs: &CommonRegisters,
        fpu: &CommonFpu,
    ) -> Self {
        let mut regs = [0u64; 34];
        regs[..31].copy_from_slice(&vcpu_regs.x);
        regs[31] = vcpu_regs.sp;
        regs[32] = vcpu_regs.pc;
        regs[33] = vcpu_regs.pstate;

        let mut fpsimd = Vec::with_capacity(AARCH64_FPSIMD_BYTES);
        for vreg in &fpu.v {
            fpsimd.extend_from_slice(&vreg.to_le_bytes());
        }
        fpsimd.extend_from_slice(&fpu.fpsr.to_le_bytes());
        fpsimd.extend_from_slice(&fpu.fpcr.to_le_bytes());
        fpsimd.extend_from_slice(&[0u8; 8]);
        debug_assert_eq!(fpsimd.len(), AARCH64_FPSIMD_BYTES);

        Self {
            tid: i32::try_from(vcpu_id + 1).unwrap_or(i32::MAX),
            regs,
            fpsimd,
        }
    }
}

/// Structure to hold the crash dump context
/// This structure contains the information needed to create a core dump
#[derive(Clone, Debug)]
pub(crate) struct CrashDumpContext {
    regions: Vec<CrashDumpRegion>,
    threads: Vec<VcpuCrashState>,
    entry: u64,
}

impl CrashDumpContext {
    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    pub(crate) fn new(
        regions: Vec<CrashDumpRegion>,
        regs: [u64; 27],
        xsave: Vec<u8>,
        entry: u64,
    ) -> Self {
        Self::new_threads(
            regions,
            vec![VcpuCrashState {
                tid: 1,
                regs,
                xsave,
            }],
            entry,
        )
    }

    pub(crate) fn new_threads(
        regions: Vec<CrashDumpRegion>,
        threads: Vec<VcpuCrashState>,
        entry: u64,
    ) -> Self {
        Self {
            regions,
            threads,
            entry,
        }
    }
}

/// Structure that contains the process information for the core dump
/// This serves as a source of information for `elfcore`'s [`CoreDumpBuilder`]
struct GuestView {
    regions: Vec<VaRegion>,
    threads: Vec<ThreadView>,
    aux_vector: Vec<elfcore::Elf64_Auxv>,
}

impl GuestView {
    fn new(ctx: &CrashDumpContext) -> Self {
        let regions = ctx
            .regions
            .iter()
            .filter(|r| !r.guest_region.is_empty())
            .map(|r| VaRegion {
                begin: r.guest_region.start as u64,
                end: r.guest_region.end as u64,
                offset: r.host_region.start as u64,
                protection: VaProtection {
                    is_private: false,
                    read: r.flags.contains(MemoryRegionFlags::READ),
                    write: r.flags.contains(MemoryRegionFlags::WRITE),
                    execute: r.flags.contains(MemoryRegionFlags::EXECUTE),
                },
                mapped_file_name: None,
            })
            .collect();

        #[cfg(target_arch = "x86_64")]
        let normalized_xsave_len = ctx
            .threads
            .iter()
            .map(|t| t.xsave.len())
            .max()
            .unwrap_or(0)
            .next_multiple_of(4);

        let threads = ctx
            .threads
            .iter()
            .map(|t| {
                #[cfg(target_arch = "x86_64")]
                let components = if normalized_xsave_len > 0 {
                    let mut data = t.xsave.clone();
                    data.resize(normalized_xsave_len, 0);
                    vec![ArchComponentState {
                        name: "XSAVE",
                        note_type: NT_X86_XSTATE,
                        note_name: b"LINUX",
                        data,
                    }]
                } else {
                    Vec::new()
                };

                #[cfg(target_arch = "aarch64")]
                let components = {
                    let mut data = t.fpsimd.clone();
                    data.resize(AARCH64_FPSIMD_BYTES, 0);
                    vec![ArchComponentState {
                        name: "FPSIMD",
                        note_type: NT_PRFPREG,
                        note_name: b"CORE",
                        data,
                    }]
                };

                ThreadView {
                    flags: 0,
                    tid: t.tid,
                    uid: 0,
                    gid: 0,
                    comm: UNKNOWN_PROCESS.to_string(),
                    ppid: 0,
                    pgrp: 0,
                    nice: 0,
                    state: 0,
                    utime: 0,
                    stime: 0,
                    cutime: 0,
                    cstime: 0,
                    cursig: 0,
                    session: 0,
                    sighold: 0,
                    sigpend: 0,
                    cmd_line: UNKNOWN_PROCESS.to_string(),
                    arch_state: Box::new(ArchState {
                        gpr_state: t.regs.to_vec(),
                        components,
                    }),
                }
            })
            .collect();

        let auxv = vec![
            Elf64_Auxv {
                a_type: AT_ENTRY,
                a_val: ctx.entry,
            },
            Elf64_Auxv {
                a_type: AT_NULL,
                a_val: 0,
            },
        ];

        Self {
            regions,
            threads,
            aux_vector: auxv,
        }
    }
}

impl ProcessInfoSource for GuestView {
    fn pid(&self) -> i32 {
        CORE_DUMP_PID
    }
    fn threads(&self) -> &[elfcore::ThreadView] {
        &self.threads
    }
    fn page_size(&self) -> usize {
        CORE_DUMP_PAGE_SIZE
    }
    fn aux_vector(&self) -> Option<&[elfcore::Elf64_Auxv]> {
        Some(&self.aux_vector)
    }
    fn va_regions(&self) -> &[elfcore::VaRegion] {
        &self.regions
    }
    fn mapped_files(&self) -> Option<&[elfcore::MappedFile]> {
        // We don't have mapped files
        None
    }
}

/// Structure that reads the guest memory
/// This structure serves as a custom memory reader for `elfcore`'s
/// [`CoreDumpBuilder`]
struct GuestMemReader {
    regions: Vec<CrashDumpRegion>,
}

impl GuestMemReader {
    fn new(ctx: &CrashDumpContext) -> Self {
        Self {
            regions: ctx.regions.clone(),
        }
    }
}

impl ReadProcessMemory for GuestMemReader {
    fn read_process_memory(
        &mut self,
        base: usize,
        buf: &mut [u8],
    ) -> std::result::Result<usize, CoreError> {
        for r in self.regions.iter() {
            // Check if the base address is within the guest region
            if base >= r.guest_region.start && base < r.guest_region.end {
                let offset = base - r.guest_region.start;
                let region_slice = unsafe {
                    std::slice::from_raw_parts(
                        r.host_region.start as *const u8,
                        r.guest_region.len(),
                    )
                };

                // Calculate how much we can copy
                let copy_size = min(buf.len(), region_slice.len() - offset);
                if copy_size == 0 {
                    return std::result::Result::Ok(0);
                }

                // Only copy the amount that fits in both buffers
                buf[..copy_size].copy_from_slice(&region_slice[offset..offset + copy_size]);

                // Return the number of bytes copied
                return std::result::Result::Ok(copy_size);
            }
        }

        Err(CoreError::IoError(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unbacked crashdump VA {base:#x}"),
        )))
    }
}

/// Maximum page-table entries inspected during a crashdump Stage-1 walk before
/// rejecting cyclic intermediate guest page tables (`2M` entries covers >`8 GiB`
/// of 4 KiB mappings while terminating `512^4` self-referential loops in milliseconds).
const MAX_CRASHDUMP_PTE_READS: usize = 2 * 1024 * 1024;

struct CallbackPtReader<F> {
    root: u64,
    resolve_gpa: F,
    pte_reads: Cell<usize>,
    failure: Cell<Option<&'static str>>,
    cache: RefCell<(u64, [u8; PAGE_SIZE])>,
}

impl<F> CallbackPtReader<F>
where
    F: Fn(u64, usize) -> Option<Range<usize>>,
{
    fn new(root: u64, resolve_gpa: F) -> Self {
        Self {
            root,
            resolve_gpa,
            pte_reads: Cell::new(0),
            failure: Cell::new(None),
            cache: RefCell::new((u64::MAX, [0u8; PAGE_SIZE])),
        }
    }

    fn read_cached(&self, addr: u64) -> Option<vmem::PageTableEntry> {
        let reads = self.pte_reads.get();
        if reads >= MAX_CRASHDUMP_PTE_READS {
            if self.failure.get().is_none() {
                self.failure
                    .set(Some("crashdump page-table walk exceeded PTE read limit"));
            }
            return None;
        }
        self.pte_reads.set(reads + 1);
        let page = addr & !(PAGE_SIZE as u64 - 1);
        let offset = usize::try_from(addr - page).ok()?;
        let mut cache = self.cache.borrow_mut();
        if cache.0 != page {
            cache.0 = u64::MAX;
            let host = (self.resolve_gpa)(page, PAGE_SIZE)?;
            // SAFETY: `resolve_gpa` returns a live host range of `PAGE_SIZE` bytes
            // while the stopped partition owns its memory backings.
            let slice = unsafe { std::slice::from_raw_parts(host.start as *const u8, PAGE_SIZE) };
            cache.1.copy_from_slice(slice);
            cache.0 = page;
        }
        let entry = cache
            .1
            .get(offset..offset + size_of::<vmem::PageTableEntry>())?;
        Some(vmem::PageTableEntry::from_le_bytes(entry.try_into().ok()?))
    }

    fn finish(&self) -> Result<()> {
        match self.failure.get() {
            Some(msg) => Err(new_error!("{msg}")),
            None => Ok(()),
        }
    }
}

impl<F> core::convert::AsRef<CallbackPtReader<F>> for CallbackPtReader<F> {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl<F> vmem::TableReadOps for CallbackPtReader<F>
where
    F: Fn(u64, usize) -> Option<Range<usize>>,
{
    type TableAddr = u64;

    fn entry_addr(addr: u64, offset: u64) -> u64 {
        addr + offset
    }

    unsafe fn read_entry(&self, addr: u64) -> vmem::PageTableEntry {
        if self.failure.get().is_some() {
            return 0;
        }
        if let Some(entry) = self.read_cached(addr) {
            return entry;
        }
        if self.failure.get().is_none() {
            self.failure
                .set(Some("crashdump page-table walk accessed unbacked GPA"));
        }
        0
    }

    #[allow(clippy::unnecessary_cast)]
    fn to_phys(addr: u64) -> vmem::PhysAddr {
        addr as vmem::PhysAddr
    }

    #[allow(clippy::unnecessary_cast)]
    fn from_phys(addr: vmem::PhysAddr) -> u64 {
        addr as u64
    }

    fn root_table(&self) -> u64 {
        self.root
    }
}

/// Walk the guest Stage-1 page tables rooted at `root_pt` and resolve mapped pages
/// against the partition's Stage-2 host memory backings into coalesced [`CrashDumpRegion`]s.
///
/// Rejects cyclic or massively aliased guest page tables whose cumulative backed
/// `PT_LOAD` span exceeds `max_dumped_bytes` or whose table walk exceeds
/// [`MAX_CRASHDUMP_PTE_READS`].
pub(crate) fn walk_stage1_regions(
    root_pt: u64,
    max_dumped_bytes: usize,
    resolve_gpa: impl Fn(u64, usize) -> Option<Range<usize>>,
) -> Result<Vec<CrashDumpRegion>> {
    use crate::mem::mgr::{mapping_kind_to_flags, try_coalesce_region};

    let len = hyperlight_common::layout::SCRATCH_TOP_GVA.saturating_add(1);
    let pt_reader = CallbackPtReader::new(root_pt, &resolve_gpa);
    let mut regions: Vec<CrashDumpRegion> = Vec::new();
    let mut saw_mapping = false;
    let mut dumped_bytes = 0usize;
    let max_visited_pages = max_dumped_bytes
        .div_ceil(PAGE_SIZE)
        .max(MAX_CRASHDUMP_PTE_READS);
    let mut visited_pages = 0usize;

    // SAFETY: Crashdump runs only while all vCPUs of the partition are stopped,
    // so guest page tables are immutable for the duration of the walk.
    for mapping in unsafe { vmem::virt_to_phys(&pt_reader, 0, len as u64) } {
        pt_reader.finish()?;
        visited_pages = visited_pages
            .checked_add(1)
            .filter(|&count| count <= max_visited_pages)
            .ok_or_else(|| new_error!("crashdump page-table walk exceeded leaf page limit"))?;
        saw_mapping = true;
        if matches!(
            mapping.kind,
            MappingKind::Unmapped | MappingKind::Mmio(_) | MappingKind::ZeroInit(_)
        ) {
            continue;
        }
        let (flags, region_type) = mapping_kind_to_flags(&mapping.kind);
        let mut mapped = 0usize;
        let mapping_len = usize::try_from(mapping.len)?;
        while mapped < mapping_len {
            let chunk_len = (mapping_len - mapped).min(PAGE_SIZE);
            let gpa = mapping
                .phys_base
                .checked_add(u64::try_from(mapped)?)
                .ok_or_else(|| new_error!("crash-dump GPA overflows"))?;
            let Some(host_region) = resolve_gpa(gpa, chunk_len) else {
                mapped += chunk_len;
                continue;
            };
            dumped_bytes = dumped_bytes
                .checked_add(chunk_len)
                .filter(|&total| total <= max_dumped_bytes)
                .ok_or_else(|| {
                    new_error!("crashdump PT_LOAD size exceeded bound ({max_dumped_bytes} bytes)")
                })?;
            let virt_base = usize::try_from(mapping.virt_base)?
                .checked_add(mapped)
                .ok_or_else(|| new_error!("crash-dump GVA overflows"))?;
            let virt_end = virt_base
                .checked_add(chunk_len)
                .ok_or_else(|| new_error!("crash-dump GVA range overflows"))?;

            if !try_coalesce_region(&mut regions, virt_base, virt_end, host_region.start, flags) {
                regions.push(CrashDumpRegion {
                    guest_region: virt_base..virt_end,
                    host_region,
                    flags,
                    region_type,
                });
            }
            mapped += chunk_len;
        }
    }
    pt_reader.finish()?;
    if !saw_mapping || regions.is_empty() {
        return Err(new_error!("No page table mappings found (len {len})"));
    }
    Ok(regions)
}

/// Write an optional [`CrashDumpContext`] to `override_dir`, `HYPERLIGHT_CORE_DUMP_DIR`,
/// or the system temporary directory.
pub(crate) fn write_crashdump_context(
    ctx: Option<CrashDumpContext>,
    override_dir: Option<PathBuf>,
) -> Result<()> {
    let core_dump_dir =
        override_dir.or_else(|| std::env::var_os("HYPERLIGHT_CORE_DUMP_DIR").map(PathBuf::from));
    let file_path = core_dump_file_path(core_dump_dir);
    let create_dump_file = || {
        Ok(Box::new(
            std::fs::File::create(&file_path)
                .map_err(|e| new_error!("Failed to create core dump file: {:?}", e))?,
        ) as Box<dyn Write>)
    };

    if let Ok(nbytes) = checked_core_dump(ctx, create_dump_file) {
        if nbytes > 0 {
            println!("Core dump created successfully: {}", file_path.display());
            tracing::error!("Core dump file: {}", file_path.display());
        }
    } else {
        tracing::error!("Failed to create core dump file");
    }

    Ok(())
}

/// Create core dump file from the hypervisor information if the sandbox is configured
/// to allow core dumps.
///
/// This function generates an ELF core dump file capturing the hypervisor's state,
/// which can be used for debugging when crashes occur.
///
/// If `override_dir` is `Some`, the core dump is placed there. Otherwise, the
/// location is determined by the `HYPERLIGHT_CORE_DUMP_DIR` environment variable.
/// If neither is set, it defaults to the system's temporary directory.
///
/// # Arguments
/// * `hv`: Reference to the hypervisor implementation
/// * `mem_mgr`: Mutable reference to the sandbox memory manager
/// * `override_dir`: Optional directory path that takes priority over the environment variable
///
/// # Returns
/// * `Result<()>`: Success or error
pub(crate) fn generate_crashdump(
    hv: &HyperlightVm,
    mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
    override_dir: Option<PathBuf>,
) -> Result<()> {
    let ctx = hv
        .crashdump_context(mem_mgr)
        .map_err(|e| new_error!("Failed to get crashdump context: {:?}", e))?;
    write_crashdump_context(ctx, override_dir)
}

/// Computes the file path for the core dump file.
///
/// The file path is generated based on the current timestamp and an
/// output directory.
/// If the directory does not exist, it falls back to the system's temp directory.
/// If the variable is not set, it defaults to the system's temporary directory.
/// The filename is formatted as `hl_core_<timestamp>.elf`.
///
/// Arguments:
/// * `dump_dir`: The environment variable value to check for the output directory.
///
/// Returns:
/// * `PathBuf`: The file path for the core dump file.
fn core_dump_file_path(dump_dir: Option<PathBuf>) -> PathBuf {
    let timestamp = ZonedDateTime::now()
        .strftime("%Y%m%d_T%H%M%S.%3f")
        .to_string();

    // Determine the output directory based on environment variable
    let output_dir = if let Some(dump_dir) = dump_dir {
        // Check if the directory exists
        // If it doesn't exist, fall back to the system temp directory
        // This is to ensure that the core dump can be created even if the directory is not set
        if dump_dir.exists() {
            dump_dir
        } else {
            tracing::warn!(
                "Directory \"{}\" does not exist, falling back to temp directory",
                dump_dir.display()
            );
            std::env::temp_dir()
        }
    } else {
        // Fall back to the system temp directory
        std::env::temp_dir()
    };

    // Create the filename with timestamp
    let filename = format!("hl_core_{}.elf", timestamp);
    output_dir.join(filename)
}

/// Create core dump from Hypervisor context if the sandbox is configured to allow core dumps.
///
/// Arguments:
/// * `ctx`: Optional crash dump context from the hypervisor. This contains the information
///   needed to create the core dump. If `None`, no core dump will be created.
/// * `get_writer`: Closure that returns a writer to the output destination.
///
/// Returns:
/// * `Result<usize>`: The number of bytes written to the core dump file.
fn checked_core_dump(
    ctx: Option<CrashDumpContext>,
    get_writer: impl FnOnce() -> Result<Box<dyn Write>>,
) -> Result<usize> {
    let mut nbytes = 0;
    // If the HV returned a context it means we can create a core dump
    // This is the case when the sandbox has been configured at runtime to allow core dumps
    if let Some(ctx) = ctx {
        tracing::info!("Creating core dump file...");

        // Set up data sources for the core dump
        let guest_view = GuestView::new(&ctx);
        let memory_reader = GuestMemReader::new(&ctx);

        // Create and write core dump
        let core_builder = CoreDumpBuilder::from_source(guest_view, memory_reader);

        let writer = get_writer()?;
        // Write the core dump directly to the file
        nbytes = core_builder
            .write(writer)
            .map_err(|e| new_error!("Failed to write core dump: {:?}", e))?;
    }

    Ok(nbytes)
}

/// Test module for the crash dump functionality
#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_crashdump_file_path_timestamp() {
        let path = core_dump_file_path(None);
        let filename = path.file_name().unwrap().to_str().unwrap();
        let timestamp = filename
            .strip_prefix("hl_core_")
            .unwrap()
            .strip_suffix(".elf")
            .unwrap();

        assert_eq!(timestamp.len(), 20);
        assert_eq!(&timestamp[8..10], "_T");
        assert_eq!(&timestamp[16..17], ".");
        assert!(
            timestamp[..8]
                .bytes()
                .chain(timestamp[10..16].bytes())
                .chain(timestamp[17..].bytes())
                .all(|byte| byte.is_ascii_digit())
        );
        jiff::civil::DateTime::strptime("%Y%m%d_T%H%M%S.%3f", timestamp).unwrap();
    }

    /// Test the core_dump_file_path function when the environment variable is set to an existing
    /// directory
    #[test]
    fn test_crashdump_file_path_valid() {
        // Get CWD
        let valid_dir = std::env::current_dir().unwrap();

        // Call the function
        let path = core_dump_file_path(Some(valid_dir.clone()));

        // Check if the path is correct
        assert!(path.starts_with(&valid_dir));
    }

    /// Test the core_dump_file_path function when the environment variable is set to an invalid
    /// directory
    #[test]
    fn test_crashdump_file_path_invalid() {
        // Call the function
        let path = core_dump_file_path(Some(PathBuf::from("/tmp/not_existing_dir")));

        // Get the temp directory
        let temp_dir = std::env::temp_dir();

        // Check if the path is correct
        assert!(path.starts_with(&temp_dir));
    }

    /// Test the core_dump_file_path function when the environment is not set
    /// Check against the default temp directory by using the env::temp_dir() function
    #[test]
    fn test_crashdump_file_path_default() {
        // Call the function
        let path = core_dump_file_path(None);

        let temp_dir = std::env::temp_dir();

        // Check if the path is correct
        assert!(path.starts_with(&temp_dir));
    }

    /// Test core is not created when the context is None
    #[test]
    fn test_crashdump_not_created_when_context_is_none() {
        // Call the function with None context
        let result = checked_core_dump(None, || Ok(Box::new(std::io::empty())));

        // Check if the result is ok and the number of bytes is 0
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 0);
    }

    fn dummy_thread(id: usize) -> VcpuCrashState {
        #[cfg(target_arch = "x86_64")]
        {
            let regs = CommonRegisters {
                rip: 0x1000_0000 + (id as u64) * 0x10,
                rsp: 0x2000_0000 + (id as u64) * 0x1000,
                rdi: id as u64,
                ..Default::default()
            };
            let sregs = CommonSpecialRegisters::default();
            VcpuCrashState::from_x86_64(id, &regs, &sregs, vec![0x5au8; 576])
        }
        #[cfg(target_arch = "aarch64")]
        {
            let mut regs = CommonRegisters {
                pc: 0x1000_0000 + (id as u64) * 0x10,
                sp: 0x2000_0000 + (id as u64) * 0x1000,
                pstate: 0x3c5,
                ..Default::default()
            };
            regs.x[0] = id as u64;
            let mut fpu = CommonFpu::default();
            fpu.v[0] = 0xaabb_ccdd_0000 + id as u128;
            fpu.fpsr = 0x10 + id as u32;
            fpu.fpcr = 0x20 + id as u32;
            VcpuCrashState::from_aarch64(id, &regs, &fpu)
        }
    }

    /// Test the core dump creation with no regions fails
    #[test]
    fn test_crashdump_write_fails_when_no_regions() {
        let ctx = CrashDumpContext::new_threads(vec![], vec![dummy_thread(0)], 0);

        let get_writer = || Ok(Box::new(std::io::empty()) as Box<dyn Write>);
        let result = checked_core_dump(Some(ctx), get_writer);
        assert!(result.is_err());
    }

    /// Check core dump with a dummy region to local vec
    /// This test checks if the core dump is created successfully
    #[test]
    fn test_crashdump_dummy_core_dump() {
        let dummy_vec = vec![0; 0x1000];
        let ptr = dummy_vec.as_ptr() as usize;
        let regions = vec![CrashDumpRegion {
            guest_region: 0x1000..0x2000,
            host_region: ptr..ptr + dummy_vec.len(),
            flags: MemoryRegionFlags::READ | MemoryRegionFlags::WRITE,
            region_type: crate::mem::memory_region::MemoryRegionType::Code,
        }];
        let ctx = CrashDumpContext::new_threads(regions, vec![dummy_thread(0)], 0x1000);

        let get_writer = || Ok(Box::new(std::io::empty()) as Box<dyn Write>);
        let result = checked_core_dump(Some(ctx), get_writer);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 0x2000);
    }

    #[test]
    fn test_multi_vcpu_crashdump_elf_notes_and_pt_load() {
        use std::sync::{Arc, Mutex};

        #[derive(Clone)]
        struct SharedVecWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedVecWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut page = vec![0u8; 0x1000];
        page[..8].copy_from_slice(&0xfeed_face_cafe_babe_u64.to_le_bytes());
        let ptr = page.as_ptr() as usize;
        let regions = vec![CrashDumpRegion {
            guest_region: 0x4000_0000..0x4000_1000,
            host_region: ptr..ptr + page.len(),
            flags: MemoryRegionFlags::READ | MemoryRegionFlags::WRITE,
            region_type: crate::mem::memory_region::MemoryRegionType::Scratch,
        }];
        let threads: Vec<_> = (0..4).map(dummy_thread).collect();
        let ctx = CrashDumpContext::new_threads(regions, threads, 0x0100_0080);

        let sink = Arc::new(Mutex::new(Vec::new()));
        let sink_writer = SharedVecWriter(sink.clone());
        let nbytes = checked_core_dump(Some(ctx), move || Ok(Box::new(sink_writer))).unwrap();
        let bytes = sink.lock().unwrap().clone();
        assert_eq!(bytes.len(), nbytes);

        let elf = goblin::elf::Elf::parse(&bytes).unwrap();
        assert_eq!(elf.header.e_type, goblin::elf::header::ET_CORE);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(elf.header.e_machine, goblin::elf::header::EM_X86_64);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(elf.header.e_machine, goblin::elf::header::EM_AARCH64);

        let mut prstatus_notes = Vec::new();
        let mut ext_fp_notes = Vec::new();
        let mut auxv_entry = None;

        for note in elf.iter_note_headers(&bytes).unwrap() {
            let note = note.unwrap();
            match (note.name, note.n_type) {
                ("CORE", 1) => prstatus_notes.push(note.desc.to_vec()),
                #[cfg(target_arch = "x86_64")]
                ("LINUX", NT_X86_XSTATE) => ext_fp_notes.push(note.desc.to_vec()),
                #[cfg(target_arch = "aarch64")]
                ("CORE", NT_PRFPREG) => ext_fp_notes.push(note.desc.to_vec()),
                ("CORE", 6) => {
                    for chunk in note.desc.as_chunks::<16>().0 {
                        let k = u64::from_le_bytes(chunk[..8].try_into().unwrap());
                        let v = u64::from_le_bytes(chunk[8..].try_into().unwrap());
                        if k == AT_ENTRY {
                            auxv_entry = Some(v);
                        }
                    }
                }
                _ => {}
            }
        }

        assert_eq!(prstatus_notes.len(), 4);
        assert_eq!(ext_fp_notes.len(), 4);
        assert_eq!(auxv_entry, Some(0x0100_0080));

        for (id, (prstatus, fp)) in prstatus_notes.iter().zip(&ext_fp_notes).enumerate() {
            let pid = u32::from_le_bytes(prstatus[32..36].try_into().unwrap());
            assert_eq!(pid, (id + 1) as u32);
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(prstatus.len(), 336);
                let rip =
                    u64::from_le_bytes(prstatus[112 + 16 * 8..112 + 17 * 8].try_into().unwrap());
                let rsp =
                    u64::from_le_bytes(prstatus[112 + 19 * 8..112 + 20 * 8].try_into().unwrap());
                assert_eq!(rip, 0x1000_0000 + (id as u64) * 0x10);
                assert_eq!(rsp, 0x2000_0000 + (id as u64) * 0x1000);
                assert_eq!(fp.len(), 576);
            }
            #[cfg(target_arch = "aarch64")]
            {
                assert_eq!(prstatus.len(), 392);
                let x0 = u64::from_le_bytes(prstatus[112..120].try_into().unwrap());
                let sp =
                    u64::from_le_bytes(prstatus[112 + 31 * 8..112 + 32 * 8].try_into().unwrap());
                let pc =
                    u64::from_le_bytes(prstatus[112 + 32 * 8..112 + 33 * 8].try_into().unwrap());
                assert_eq!(x0, id as u64);
                assert_eq!(sp, 0x2000_0000 + (id as u64) * 0x1000);
                assert_eq!(pc, 0x1000_0000 + (id as u64) * 0x10);
                assert_eq!(fp.len(), AARCH64_FPSIMD_BYTES);
                let v0 = u128::from_le_bytes(fp[..16].try_into().unwrap());
                assert_eq!(v0, 0xaabb_ccdd_0000 + id as u128);
            }
        }

        let load_ph = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD)
            .unwrap();
        assert_eq!(load_ph.p_vaddr, 0x4000_0000);
        let off = load_ph.p_offset as usize;
        assert_eq!(
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()),
            0xfeed_face_cafe_babe
        );
    }

    #[test]
    fn test_crashdump_rejects_cyclic_and_aliased_stage1_page_tables() {
        // 1. Self-referential cyclic leaf/table root (all 512 entries point back to `0x1000`):
        // rejected immediately once cumulative `PT_LOAD` bytes exceed `max_dumped_bytes`.
        let mut self_ref_page = vec![0u8; PAGE_SIZE];
        let cyclic_pte = (0x1000u64 | 0x403).to_le_bytes();
        for slot in self_ref_page.as_chunks_mut::<8>().0 {
            *slot = cyclic_pte;
        }
        let base_ptr = self_ref_page.as_ptr() as usize;
        let err_aliased = walk_stage1_regions(0x1000, 64 * 1024, |gpa, len| {
            (gpa == 0x1000 && len == PAGE_SIZE).then_some(base_ptr..base_ptr + PAGE_SIZE)
        })
        .unwrap_err();
        assert!(
            err_aliased.to_string().contains("exceeded"),
            "unexpected error for aliased/cyclic leaf walk: {err_aliased}"
        );

        // 2. Cyclic intermediate tables reaching an unmapped leaf table (`0x2000` = all zeros)
        // so zero leaf pages are yielded while `512^3` intermediate tables alias: rejected by
        // `MAX_CRASHDUMP_PTE_READS` without spinning across `512^4` entries.
        let mut two_pages = vec![0u8; 2 * PAGE_SIZE];
        // Page `0x1000` (L4/L3/L2) points entries `0..256` to `0x1000` and `256..512` to `0x2000`.
        for i in 0..512usize {
            let target_gpa = if i < 256 { 0x1000u64 } else { 0x2000u64 };
            two_pages[i * 8..(i + 1) * 8].copy_from_slice(&(target_gpa | 0x403).to_le_bytes());
        }
        let two_ptr = two_pages.as_ptr() as usize;
        let err_cyclic = walk_stage1_regions(0x1000, usize::MAX, |gpa, len| match gpa {
            0x1000 if len == PAGE_SIZE => Some(two_ptr..two_ptr + PAGE_SIZE),
            0x2000 if len == PAGE_SIZE => Some(two_ptr + PAGE_SIZE..two_ptr + 2 * PAGE_SIZE),
            _ => None,
        })
        .unwrap_err();
        assert!(
            err_cyclic.to_string().contains("PTE read limit"),
            "unexpected error for cyclic intermediate walk: {err_cyclic}"
        );

        // 3. 512 x 1 GiB unbacked block descriptors (`PS=1` on x86-64 / `0b01` on AArch64):
        // bounded by `max_visited_pages` instead of expanding `512 * 262,144` unbacked pages.
        let mut l0_and_l1 = vec![0u8; 2 * PAGE_SIZE];
        l0_and_l1[..8].copy_from_slice(&(0x2000u64 | 0x3).to_le_bytes());
        #[cfg(target_arch = "x86_64")]
        let unbacked_1g = 0x8000_0000_0000u64 | (1 << 7) | 1;
        #[cfg(target_arch = "aarch64")]
        let unbacked_1g = 0x8000_0000_0000u64 | (1 << 10) | 0b01;
        for slot in l0_and_l1[PAGE_SIZE..].as_chunks_mut::<8>().0 {
            *slot = unbacked_1g.to_le_bytes();
        }
        let l0_ptr = l0_and_l1.as_ptr() as usize;
        let err_unbacked_1g = walk_stage1_regions(0x1000, 64 * 1024, |gpa, len| match gpa {
            0x1000 if len == PAGE_SIZE => Some(l0_ptr..l0_ptr + PAGE_SIZE),
            0x2000 if len == PAGE_SIZE => Some(l0_ptr + PAGE_SIZE..l0_ptr + 2 * PAGE_SIZE),
            _ => None,
        })
        .unwrap_err();
        assert!(
            err_unbacked_1g.to_string().contains("leaf page limit"),
            "unexpected error for unbacked 1 GiB block flood: {err_unbacked_1g}"
        );
    }
}
