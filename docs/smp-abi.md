# SMP ABI

## NAME

smp-abi - multi-vCPU guest/host contract

## DESCRIPTION

This page describes the multi-vCPU guest and host contract on Linux
x86-64 KVM, Linux x86-64 MSHV, Windows x86-64 WHP, and macOS Apple
Silicon HVF. The single-vCPU layout and port behavior are unchanged when
`num_vcpus == 1`.

### Capability note

A guest declares SMP support in `.note.hyperlight-features` (owner
`Hyperlight`, type 2, 16-byte little-endian descriptor):

    0..8    u64  features
    8..12   u32  cpu_maxcount
    12..16  u32  reserved, zero

The host reads the first matching note. A descriptor shorter than 16
bytes, a malformed note stream, a missing `FEATURE_SMP` bit, or a
`cpu_maxcount` of zero means one vCPU only. Longer descriptors and
unknown feature bits are ignored. The effective limit is
`min(cpu_maxcount, 64)`.

* Bit 0 (`FEATURE_SMP = 1 << 0`) permits fresh SMP boot and retained
  calls.
* Bit 2 (`FEATURE_SMP_STOPPED_MOVE = 1 << 2`) requires bit 0 and
  declares that the guest's warm-entry assembly and page-table roots
  satisfy 1-to-1 stopped-machine move invariants.

### Configuration and boot

`SandboxConfiguration::set_num_vcpus` and `SandboxBuilder::num_vcpus`
accept `1..=64` (`MAX_VCPUS`, default 1). For counts above 1,
single-vCPU paths reject the guest with:

* `GuestNotSmpCapable`: no valid note or missing `FEATURE_SMP`.
* `InvalidVcpuCount`: requested count exceeds `cpu_maxcount`.
* `MultiVcpuUnsupported`: the selected builder or backend supports one
  vCPU only.

`SandboxBuilder::build_kvm_smp(timeout)` boots an SMP ELF with 2 to 8
vCPUs on Linux x86-64 KVM (`KVM_CAP_SPLIT_IRQCHIP` with 24 routes,
`KVM_CAP_SIGNAL_MSI`, `KVM_CAP_EXCEPTION_PAYLOAD`, `KVM_CAP_SREGS2`,
`KVM_CAP_XSAVE2`, `KVM_CAP_SYNC_REGS`, `KVM_CAP_IMMEDIATE_EXIT`, and
`KVM_CAP_X86_MSR_FILTER`). Other backends return `MultiVcpuUnsupported`.
Dynamic external mappings, custom guest MSRs, log-level overrides, and
1-to-N clone snapshots are unsupported on SMP sandboxes. Worker threads
must leave the configured kick signal unblocked.

`build_kvm_smp_with_initrd(timeout, gpa, bytes)` maps one non-empty
read-only archive at a fixed GPA. `SealedKvmSmpInitrd` (`new` or
`from_file`) stages the page-padded archive and its SHA-256 digest once
into a 2 MiB-aligned read-only anonymous THP mapping accepted by
`build_kvm_smp_with_sealed_initrd` and
`restore_paused_kvm_smp_with_sealed_initrd`. When supported by the host
kernel (`KVM_CAP_PRE_FAULT_MEMORY`), KVM pre-populates Stage-2 EPT
entries for read-only image segments, initrd mappings, and the
initialized page-table and transport/metadata scratch windows before
guest entry. At `0xFEF00000` the limit is `0x10BC000` bytes (below the
KVM identity page). At `0x100000000` the limit is `0x10000000` bytes
(268,435,456). Neither range may overlap the ELF's physical or virtual
extent or scratch. The caller reports the GPA and unpadded length to the guest, and the guest
maps those pages in its page tables with NX set. Trailing bytes in the
final page read as zero.

`build_kvm_smp_with_cpl0_syscalls(timeout, initrd)` configures a
same-privilege x86-64 `syscall` entry before first vCPU entry. The ELF
must define one global, non-empty `STT_FUNC` symbol
`_hyperlight_cpl0_syscall_v1` inside a file-backed read-only executable
segment. On each vCPU the host sets `MSR_LSTAR` to the loaded entry,
both `MSR_STAR` selector fields to `0x08`, and `MSR_SFMASK` to
`TF | IF | DF | NT | AC`. The guest supplies kernel `CS = 0x08` and
`SS = 0x10`, initializes per-CPU `GS` bases, and returns with a near
jump.

### Image memory

The host loads the ELF image once into a sealed `memfd`. Read-only and
executable segments map as `KVM_MEM_READONLY` memslots. Writable
segments map as private copy-on-write file views with
`KVM_MEM_LOG_DIRTY_PAGES`. Re-booting an instance drops all vCPU and VM
file descriptors and discards private writable pages with
`MADV_DONTNEED` so subsequent accesses fault clean baseline bytes back
in. When sealed `memfd` creation is unavailable, each boot copies
writable segments eagerly.

### Scratch metadata and transport arena

Scratch-top offset `0x70` stores `num_vcpus` (`u64`). Zero reads as 1 on
single-vCPU hosts.

`TransportArena::new_smp` matches `TransportArena::new` when
`num_vcpus == 1`. For `N > 1` it places after the mailbox: `N - 1`
16-byte-aligned G2H rings, `VcpuStartBlock[N]`, and `VcpuIpiControl[N]`
(64 bytes each, 64-byte aligned), padded to 4 KiB, followed by the buffer
pools `G2H[0]`, `H2G[0]`, and `G2H[1..N]`.

Each 64-byte `VcpuIpiControl` entry contains:

    0..8    u64        send_mask
    8..16   u64        pv_irq_pending      (vectors 32..=95)
    16..24  u64        park_deadline_ns
    24..48  [u64; 3]   pv_irq_pending_ext  (vectors 96..=255)
    48..64  [u64; 2]   reserved, zero

For 2 to 8 vCPUs the host partitions scratch into disjoint windows for
the user scratch prefix (`[0 .. arena_scratch_offset)`), each ring, each
pool, BSP `VcpuStartBlock[0..N]`, each per-vCPU `VcpuIpiControl[i]`, and
the mailbox. `Sandbox::user_scratch_handle` (`UserScratchHandle`) grants
bounded host access to `[0 .. arena_scratch_offset)` during active
execution and in the stopped interval before capture or teardown, while
`Sandbox::smp_wake_handle` (`SmpWakeHandle`) signals paravirtualized
interrupt vectors (`32..=255`) from host threads. Only the BSP consumes
H2G. Concurrent host functions registered with
`register_concurrent_host_function` or
`SandboxBuilder::concurrent_host_function` run across vCPUs without a
per-function lock, while `FnMut` registrations serialize on their own
mutex.

### Execution, ports, and `AllEffectsSettled`

At boot the BSP publishes `MailboxValue::InitComplete` and executes a
32-bit `OUT` to port `108` (`VmAction::Halt`) with its dispatch entry in
`RAX` and a 16-byte-aligned stack in `RSP`. On each subsequent call the
host sets BSP `RIP` and `RSP` to that tuple, `RFLAGS = 2`, and zeroes
other GPRs.

* Port `109` (`VmAction::Wait`): drains up to one ring of G2H entries on
  the calling vCPU over its disjoint scratch window without kicking
  running peers.
* Port `110` (`VmAction::StartVcpu`, BSP startup only): starts AP `eax`
  from `VcpuStartBlock[eax]` (`entry`, `resume`, `stack`, `gs`,
  `argument`) on a persistent resident OS worker thread.
* Port `111` (`VmAction::SendIpi`): injects a physical xAPIC MSI vector
  (`32..=255`) to one online vCPU or an online target mask via
  `KVM_SIGNAL_MSI`, paced per target by a 256-IPI zero-delay token
  bucket (`500,000` IPIs/s sustained), coalescing duplicate vectors to
  already-woken parked APs, and waking dormant APs on demand.
* Port `112` (`VmAction::ParkVcpu`, AP only): parks the AP until a wake
  or relative `VcpuIpiControl.park_deadline_ns` expires. Untimed-parked
  APs with no pending wake remain dormant across calls without waking
  their resident OS thread. Port `0x7e` is rejected.

BSP 0 runs inline on the caller thread under a persistent deadline
watchdog, and `Sandbox::kvm_smp_exit_stats` (`KvmSmpExitStats`) reports
host call counts separately from per-port `KVM_RUN` exit, scalar-`OUT`
retirement, MSI, and dormant-AP epoch counters.

When BSP exits on `Halt(108)`, the host enters `Finishing`, kicks any
in-run APs, waits for all admitted exit callbacks, IPIs, and queue
copies to complete (`AllEffectsSettled`), fences non-kill kicks, and
retires each owing vCPU's scalar 32-bit `OUT` (`0xEF` or `0xE7 ib` in
sealed `.text`) on its owning worker thread via a single
`KVM_RUN(immediate_exit = 1, KVM_SYNC_X86_REGS)` over a poison register
sentinel. `ParkVcpu(112)` retirement additionally requires `IF`, `TF`,
`DF`, `NT`, `VM`, and `AC` clear in `RFLAGS` and hardware breakpoints
disabled in `DR7`.

### Stopped-machine 1-to-1 live move (`PausedMachine` v3)

`PausedMachine` (`application/vnd.hyperlight.paused-machine.config.v1+json`,
`PAUSED_MACHINE_FORMAT_VERSION = 3`) represents a linear, single-use
1-to-1 move of a stopped SMP partition on Linux x86-64 KVM
(`enable_apicv=N`), Linux x86-64 MSHV, or macOS Apple Silicon HVF without
bumping `snapshot_generation` or forking guest CSPRNG state. It omits
`Clone` and `Copy`, rejects cross-backend restores before mutating
destination state, and is rejected by clone snapshot loaders.

* `Sandbox::pause_smp` (and KVM wrapper `pause_kvm_smp`) captures a
  `PausedMachine` and revokes the source VM, releasing its CPU
  reservation before returning.
* `Sandbox::resume_paused_smp`, `SandboxBuilder::restore_paused_smp`, and
  `SandboxBuilder::restore_paused_smp_with_sealed_initrd` stage and
  verify a fresh destination VM from a `PausedMachine`, consuming the
  token once.
* `Sandbox::move_smp` performs an atomic in-place move while keeping the
  caller's `InterruptHandle` live across
  `Preparing -> Staging -> Replacing -> DestinationBarrier -> Active`.

`CPL0` syscall guests require either `FEATURE_SMP_STOPPED_MOVE` in their
capability note or an explicit `StoppedMoveGuestProfile` matching the
ELF SHA-256 (`approve_stopped_move_profile`). Sandboxes registering
external host functions require `set_external_resources_quiesced_guard`
reporting zero open host handles or timers.

On KVM, capture and staging follow a 5-step sequence across all vCPUs:
`MP_STATE` (`RUNNABLE`), `VCPU_EVENTS` (asserting zero exceptions on
`CompletedBspHalt` and park continuations), 1024-byte `LAPIC` (asserting
`TMICT == 0` and `TMCCT == 0`, preserving `IRR` and `epoch.wakes`
independently with zero destination `KVM_SIGNAL_MSI`), `REGS` plus raw
320-byte `SREGS2`, and `XCRS`, `max(4096, xsave2_len)` `XSAVE2`,
`DEBUGREGS`, the 11-MSR manifest (including `MSR_KVM_STEAL_TIME` scratch
GPA validation, asserting `MSR_IA32_TSC_ADJUST == 0`, and excluding
`0x3B` from `KVM_SET_MSRS`), `CPUID2`, and per-vCPU `KVM_SET_TSC_KHZ`
installed strictly before `KVM_VCPU_TSC_OFFSET`, followed by semantic
readback. MSHV captures calibrated `HV_X64_REGISTER_TSC`, xAPIC `LAPIC`,
`XCRS` (`HV_X64_REGISTER_XFEM` mirrored to `vp_reg_page.xfem`), `XSAVE`,
uniform `HV_X64_MSR_GUEST_OS_ID` and scratch `HV_X64_MSR_HYPERCALL`, and
5-register `VcpuEvents`. HVF captures architectural GPRs, SIMD/FP
registers, full EL1 system registers (including PAC keys when enabled),
and `CNTVCT_EL0` anchored to `mach_absolute_time()` strictly on each
vCPU's owning OS thread, invalidating the instruction cache after
populating executable spans.

Image and scratch memory inside `PausedMachine` use a canonical 4 KiB
sparse page-run encoding (`HLSPB01\0`) that skips uninstantiated host
pages via `/proc/self/pagemap` on Linux and `mincore` on macOS, elides
zero pages during single-pass capture, memoizes the verified SHA-256
digest once, and materializes only non-zero runs onto fresh zeroed
destination mappings.

### Linux x86-64 MSHV and Windows x86-64 WHP

`SandboxBuilder::build_mshv_smp`, `build_mshv_smp_with_initrd`,
`build_mshv_smp_with_cpl0_syscalls`, and
`build_mshv_smp_with_sealed_initrd` boot an x86-64 SMP ELF with 2 to 8
vCPUs on Linux `/dev/mshv` (`MSHV_PT_BIT_LAPIC`). `SealedMshvSmpInitrd`
(`new` or `from_file`) stages a page-padded read-only archive and its
SHA-256 digest in host-pinnable shared memory for mapping at
`0xFEF00000` or `0x100000000`. Physical xAPIC IPIs (`32..=255`) inject
through `mshv_request_virtual_interrupt`, and host kicks signal worker
threads via `SIGRTMIN + offset`.

`SandboxBuilder::build_whp_smp`, `build_whp_smp_with_initrd`,
`build_whp_smp_with_cpl0_syscalls`, and
`build_whp_smp_with_sealed_initrd` boot an x86-64 SMP ELF with 2 to 8
VPs on Windows Hypervisor Platform (`WHvPartitionPropertyCodeProcessorCount`
and `WHvX64LocalApicEmulationModeXApic`). `SealedWhpSmpInitrd` (`new` or
`from_file`) stages a page-padded read-only archive in a file-mapping
section shared across all VPs through the partition's surrogate process
(or `WHvMapGpaRange` when `HYPERLIGHT_MAX_SURROGATES=0`). When
`WHvAdviseGpaRange` is available, WHP pre-populates SLAT entries for
mapped guest spans at partition setup. Physical xAPIC IPIs inject
through `WHvRequestInterrupt`, and host kicks cancel active VPs via
`WHvCancelRunVirtualProcessor` under a partition teardown lock.

Both backends share the x86-64 SMP Stage-1 page tables (`0xFEE00000`
supervisor UC/NX xAPIC page), `MSR_TSC_AUX` vCPU identity,
`_hyperlight_cpl0_syscall_v1` validation, inline BSP 0 plus persistent
`ApPool` execution, and
`Sandbox::{mshv_smp_exit_stats, whp_smp_exit_stats, smp_exit_stats}`
counters. `PausedMachine` v3 is supported on MSHV and returns
`NotSupported` on WHP.

### macOS Apple Silicon HVF

`SandboxBuilder::build_hvf_smp(timeout)`,
`build_hvf_smp_with_initrd(timeout, gpa, bytes)`, and
`build_hvf_smp_with_sealed_initrd(timeout, initrd)` boot a little-endian
AArch64 SMP ELF with 2 to 8 vCPUs on macOS Apple Silicon
`Hypervisor.framework`. `SealedHvfSmpInitrd` (`new` or `from_file`) seals
one host-page-padded read-only archive and its SHA-256 digest into an
unlinked file for mapping at `0xFEF00000` or `0x100000000`.
`Sandbox::hvf_smp_exit_stats` reports per-sandbox exit, IPI, and
dormant-AP counters.

Each vCPU runs on a dedicated persistent owner thread that creates and
destroys its `hv_vcpu_t`. All vCPUs of the active sandbox share one
read lease on the process Stage-2 memory space after an inner-shareable
`tlbi vmalle1is`. Writable ELF segments map through private copy-on-write
file views aligned to the 16 KiB host page size, while Stage-1 page
tables enforce 4 KiB permissions.

* Identity and per-CPU state: the host sets `TPIDRRO_EL0` to the logical
  vCPU index `0..N-1` on every vCPU. `StartVcpu` and warm `ParkVcpu`
  resume set `TPIDR_EL1` to `VcpuStartBlock.percpu_base`, `SP_EL1` and
  `SP_EL0` to `sp_gva`, `PSTATE` to `EL1h` with `DAIF` masked (`0x3c5`),
  `X0` to the vCPU index, and `X1` to `arg_gva`.
* Ports: AArch64 guests trigger actions `108..=112` by writing a 32-bit
  value to `IO_PAGE_GVA + 8 * port` (`0x0000_FFFF_FFFF_E000 + 8 * port`).
  At boot, `Halt` (`108`) records the dispatch `PC` from `X0` and stack
  from `SP_EL1`.
* Paravirtualized IPIs: `SendIpi` (`111`) atomically sets the target
  vector bit (`32..=255`) in `VcpuIpiControl.pv_irq_pending` or
  `pv_irq_pending_ext`, wakes or activates the target worker, and calls
  `hv_vcpus_exit` when the target is in `hv_vcpu_run`. Before entering
  `hv_vcpu_run`, the owner thread asserts `HV_INTERRUPT_TYPE_IRQ`
  whenever any pending bit is set. After clearing its pending words in
  the EL1 IRQ handler, the guest executes `hvc #0x484d` before `eret` to
  clear the virtual IRQ line.

`PausedMachine` v3 supports `pause_smp`, `resume_paused_smp`,
`restore_paused_smp`, and in-place `move_smp` on HVF. `pause_smp` drops
the source CPU reservation before returning, while `move_smp` installs
state onto the existing owner threads in place.

### Crash dumps and GDB debugging

The `crashdump` Cargo feature enables ELF64 `ET_CORE` core dumps on
single-vCPU and SMP sandboxes across x86-64 and AArch64.
`Sandbox::generate_crashdump` and `Sandbox::generate_crashdump_to_dir`
write one `NT_PRSTATUS` note and one extended floating-point note
(`NT_X86_XSTATE` on x86-64, `NT_PRFPREG` on AArch64) for each
initialized vCPU (`tid = vcpu_id + 1`), `NT_AUXV` (`AT_ENTRY`), and
page-aligned `PT_LOAD` segments resolved from the guest Stage-1 page
tables. Parked APs emit their warm-resume register frames. Automatic
core dumps also run when `SandboxBuilder::guest_core_dump(true)` is set
and a guest faults during boot or call.

The `gdb` Cargo feature (in debug builds) enables a multi-thread
all-stop GDB Remote Serial Protocol stub (`DebugInfo { port }`) across
single-vCPU and 2 to 8 vCPU sandboxes on x86-64 and AArch64 HVF:

* Threads map to initialized vCPUs (`tid = 1..=N`), omitting never-started
  offline APs until `StartVcpu` runs.
* When any vCPU hits a software breakpoint, hardware breakpoint,
  single-step trap, crash, or debugger interrupt, active peer vCPUs stop
  at an owner-thread barrier while parked APs expose their warm-resume
  state.
* Software breakpoints (`INT3` on x86-64, `BRK #0` with instruction-cache
  invalidation on AArch64) copy all ELF segments into private memory per
  sandbox so shared image templates remain untouched.
* `vCont` supports continuing all vCPUs (`vCont;c`), stepping one vCPU
  while continuing others (`vCont;s:<tid>;c`), and scheduler-locked
  single-stepping (`vCont;s:<tid>`).

## SEE ALSO

snapshot-versioning.md, virtio-host-guest-communication.md
