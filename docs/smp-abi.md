# SMP ABI

## NAME

smp-abi - multi-vCPU guest/host contract

## DESCRIPTION

This page describes the Linux x86-64 KVM reference for guests that
declare SMP support. The single-vCPU layout and port behavior are
independent of this ABI.

### Capability note

A guest declares SMP support in an optional ELF section,
`.note.hyperlight-features`. Owner `Hyperlight`, type 2, descriptor of
16 little-endian bytes:

    0..8    u64  features
    8..12   u32  cpu_maxcount
    12..16  u32  reserved, zero

The host reads the first matching note. A descriptor shorter than 16
bytes, a malformed note stream, a missing FEATURE_SMP bit, or a
`cpu_maxcount` of zero all mean "no SMP". Longer descriptors and unknown
feature bits are ignored. The effective limit is
`min(cpu_maxcount, 64)`. A guest without the note supports one vCPU.

Bit 0 (`FEATURE_SMP`) permits fresh SMP boot and retained calls.
Bit 1 (`FEATURE_SMP_SNAPSHOT_RESUME`) also requires bit 0. It declares
that BSP dispatch and each AP's fixed resume trampoline check the
host-published snapshot generation before accessing a queue. On a
generation change each CPU discards its cached queue cursors and buffer
ownership. G2H starts empty on every CPU. Only the BSP owns H2G, which
starts prefilled. Application state survives this transport reset.

SMP capture, restore and recreation reject a guest without bit 1 with
`GuestNotSmpResumeCapable`. Declaring bit 1 does not enable restore on an
unsupported host path.

The fixed-stack KVM reference resolves resume addresses from the original
ELF symbol table. `_hyperlight_bsp_dispatch` and `_hyperlight_ap_resume`
name executable entry addresses. `_hyperlight_bsp_stack_top` and
`_hyperlight_apN_stack_top` (N starts at 1) name aligned tops of writable
stacks. Missing symbols do not prevent fresh boot or retained calls.

`Sandbox::capture_smp_checkpoint(path, options)` writes a v7 OCI
checkpoint to a new directory and continues on rebuilt roots. Keep
the returned manifest digest in trusted storage separate from the
directory. Retain the original ELF and sandbox configuration.
`Sandbox::restore_smp_checkpoint(path, trusted_digest)` replaces the
partition. `SandboxBuilder::restore_kvm_smp` creates a destination from
the original ELF without running its boot entry. Restore requires the
same CPU count, guest CPUID and transport geometry. One layer holds the
image bytes. The host checks immutable
ranges against the ELF and rebuilds the page tables and queues. Up to
eight roots can share the original lower-level mappings. Capture checks
the BSP root, each online AP root and roots supplied by the root finder.
Unaccounted scratch pages and changed mappings are rejected. Each online
CPU receives its own recorded root index when scratch is rebuilt.
Each online CPU retains its kernel GS base across restore. The base must
be zero or point into writable image memory. All CPUs use one saved TSC.
Fixed re-entry discards GP and floating-point state, including x87 and
MXCSR control words. Each CPU starts with the fresh KVM floating-point
environment. Guest code must initialize any nondefault environment on
re-entry. Capture rejects noncanonical LAPIC, debug, PAT and syscall
control state. Custom guest MSRs are unsupported.
Restore requires a matching signature for every host function recorded
at capture. The destination may register additional functions.
The digest checks file integrity. It proves provenance only if the
caller obtained it from a trusted capture. Do not read the expected
digest from the input directory, its index or a tag. `Snapshot::load`
and `Sandbox::from_snapshot` remain single-vCPU interfaces.

Capture requires every online AP to have retired an indefinite park,
with no pending wake, interrupt or timer. Capture freezes the existing
scratch windows and stages the new VM on private writable backing.
Rejection before publication leaves a healthy source, its queues and its
dirty history intact. If writing the directory fails after a successful
capture, the live VM continues on the rebuilt state.

### Configuration

`SandboxConfiguration::set_num_vcpus` and `SandboxBuilder::num_vcpus`
take 1..=64 (`MAX_VCPUS`); other values are errors. The default is 1.
For a count above 1, `Snapshot::from_binary` fails with:

- `GuestNotSmpCapable` - no valid note, or no FEATURE_SMP;
- `InvalidVcpuCount` - above the guest's `cpu_maxcount`;
- `MultiVcpuUnsupported` - this path supports one vCPU.

Use `SandboxBuilder::build_kvm_smp(timeout)` for 2 to 8 vCPUs on Linux
x86-64 KVM. Other backends return `MultiVcpuUnsupported`. `build()` is
the single-vCPU path. SMP requires a fresh ELF, no external mappings,
and the default reset and retry policies. Debuggers, custom MSRs, log
level overrides and core dumps are unsupported.
The configured kick signal must be unblocked on worker threads.

`build_kvm_smp_with_initrd(timeout, gpa, bytes)` accepts one nonempty archive
at either fixed GPA. At `0xFEF00000` the limit is `0x10BC000` bytes, up
to the KVM identity page. At `0x100000000` the limit is `0x441B000` bytes
(71,413,760). This second window sits above 32-bit MMIO and below scratch.
Neither window may overlap the ELF's physical or virtual extent. The caller
reports the GPA and original byte length to the guest. The guest maps those
pages itself. Padding in the last page reads as zero.

The VM retains a sealed, read-only host mapping. KVM enforces write
protection. The x86 KVM slot does not enforce NX. Non-execution depends on
the guest kernel's page tables. The archive cannot be replaced. Checkpoint
capture and restore are unsupported because v7 binds only the original ELF.

`build_kvm_smp_with_cpl0_syscalls(timeout, initrd)` selects a same-privilege
x86-64 ABI for fresh boot. The original ELF must define one global, sized
function `_hyperlight_cpl0_syscall_v1` in file-backed RX code. Before the
first entry on each vCPU, the host sets LSTAR to its loaded address, both
STAR selector fields to `0x08`, and SFMASK to TF | IF | DF | NT | AC.
The guest MSR filter stays default-deny with only TSC_AUX readable.

The guest runs applications at CPL0 and returns there. It supplies kernel
CS `0x08` and SS `0x10`, initializes the GS base used by `swapgs` on each
vCPU, and maintains thread TLS and an auxiliary stack across scheduling.
The host neither initializes thread state nor verifies the handler's behavior.
This configuration does not support checkpoints.

The KVM test fixture has a private checkpoint format for a two-page
archive at `0xFEF00000`. Its manifest binds the original ELF, unpadded
archive digest and length, address, and fixed CPL0 entry. Replay needs an
independently retained manifest digest. The destination supplies the ELF
and archive. Scratch size is fixed. One canonical root maps the archive
read-only and NX in guest page tables. The archive is not a checkpoint
layer. No public checkpoint API accepts this format.

The two-vCPU KVM runtime RAM test uses the same fixed root and low
archive. Its next two pages, `[0xFEF02000, 0xFEF04000)`, are identity
mapped as readable, writable, non-executable guest data. Scratch uses
slot 0. ELF slots start at 1. Runtime RAM occupies the slot after the
read-only archive. Neither its address nor its capacity is a guest input.

One logical instance owns the zeroed runtime backing. After workers and
callbacks join, the host reserves scratch and validates the fixed tables.
It closes the old VM before registering the same backing in the next VM.
The host rebuilds scratch, queues and tables from their templates. Only
the fixture's ordinary data lives in the runtime slot. No checkpoint file
contains it. A fresh boot receives new zeroed runtime RAM.

A paired allocator would need a host-supplied range for its metadata
and dependent frames throughout the logical instance's lifetime. The
second private fixture selects `[0x200000000, 0x20C000000)` as both GPA
and GVA: 49,152 pages of 4 KiB (192 MiB). The host supplies the base
and byte length as fixture constants, not guest pointers or a public
boot descriptor. Guest page tables map the whole slot RW/NX. The host
owns its backing and lifetime under the same drain and rebuild rules.
The low archive and its permissions are unchanged.

The host rejects an overlapping ELF GPA or GVA and requires room in
scratch for the complete fixed table template. The aperture is above the
high archive limit and 32-bit MMIO, below the lowest supported scratch
GPA and within the host's 36-bit physical address model. Before attaching
RAM, the host checks its template for a free VA range and reads back the
complete identity mapping and permissions. With 256 MiB of
scratch, the two-vCPU fixture uses 234 table pages, including 96 leaf
tables and one directory for the aperture. These are transient host-built
tables, not allocator frames. Other sandbox configurations use this
address for external mappings. The SMP fixture admits none, before or
after boot. A paired guest must also reserve the identity VA against
later guest mappings.
The fixture checks the first, middle and last pages across rebuilds.
Neither capacity establishes a production working-set size or Unikraft
allocator correctness. Dynamic tables
and dormant roots need separate accounting. Re-entry also needs valid
thread stacks, TLS and allocator references on every CPU. This fixture
does not establish those properties or enable restore for Unikraft.

The private native allocator boot harness requires a separately pinned
two-vCPU test ELF. It uses no archive or CPL0 syscall override. After
attaching the validated 192 MiB slot, the boot registry answers
`GetRuntimeRamBase()` and `GetRuntimeRamSize()` with unsigned 64-bit
values. Both queries must complete before the first halt. Ordinary
retained calls do not expose them. Native boot receives the common scratch
exception stack top, an empty command line, zero initrd base and size,
Unix wall time in nanoseconds and the BSP's KVM TSC frequency in Hz.
The host environment is empty. Console writes go to a sink.
The harness observes native Step
results and counts dirty slot pages only after draining the partition.
It never rebuilds the native guest's scratch or captures its page tables.

The separate `rampark` test takes `HL_NATIVE_RAMPARK_ELF` and its independent
`HL_NATIVE_RAMPARK_SHA256`. Boot and the first `step` each yield without a
deadline. After the first call joins, the host checks both CR3s against the
layout root, the retired indefinite AP park, the request lanes and KVM's
reported interrupt and timer state. It reports optional readback limits.
The second `step` runs on the same VM and must exit with status zero.
This boundary does not authorize capture or scratch replacement.

The private placement test pins one exact `rampark` ELF. At the stopped
first Step it reads three labels from the live writable image. It checks
their typed spans against the fixture heap window `[0x400000000, 0x430010000)`
before asking KVM to translate each starting address on the AP. Each must
land in runtime RAM. The host reads no target data. Stack, TLS, auxiliary
stack, idle SP and page table ownership remain unverified. After exit the
test checks only the fixed completion count and result, `(1, 167)`.

The bounded variant takes `HL_NATIVE_BOUNDED_RAMPARK_ELF` and
`HL_NATIVE_BOUNDED_RAMPARK_SHA256`. Only its pinned ELF admits four
additional AP1 translations: worker stack carry and TLS subtotal in
`[0x1000000000, 0x1000200000)`, and auxiliary stack tail and idle saved
SP in `[0x1000201000, 0x10003fc000)`. The host checks all seven typed
spans before translating their starts. This does not establish individual
VMA identity, full stack backing or page table ownership.

### Image memory

The guest maps every ELF segment as ordinary memory. The guest page
tables hold no copy-on-write state. The host loads the image once into
a sealed memfd. Read-only and executable segments are read-only
memslots. Each writable segment is a private file mapping, so the
first guest write to a page copies it in the host. Writable memslots
log dirty pages.

A new boot drops every vCPU, then the VM, then discards the private
pages with `MADV_DONTNEED`. The mappings are reused in the new VM. The
VM is not reused because that needs LAPIC and vCPU reset. Discard
never runs while a vCPU or callback can touch memory. The host never
writes these mappings, so the KVM dirty log is the exact set of written
pages. A future host writer must record its own pages.

This backing is specific to Linux KVM. If the host cannot create a
sealed memfd, each boot copies the writable segments instead. Other
backends must verify their own memory contract before using it.

### Scratch metadata

The 8-byte slot at scratch-top offset 0x70, formerly padding, is
`num_vcpus`. Zero reads as 1, 1..=64 as itself, anything else is
invalid. One-vCPU hosts never write it. All other offsets are unchanged.

### Transport arena

`TransportArena::new` is the one-vCPU arena. `TransportArena::new_smp`
with `num_vcpus == 1` returns identical offsets. For N > 1 it adds, with
checked arithmetic, after the mailbox: N-1 extra G2H rings (16-byte
aligned), `VcpuStartBlock[N]` and `VcpuIpiControl[N]` (64 bytes, 64-byte
aligned), padded to a page. Pools follow: G2H[0], H2G[0], G2H[1..N].
It returns `None` for zero or more than 64 vCPUs, unaligned bases, or
overflow.

The host includes every G2H pool in the minimum scratch size. The
single-vCPU transport rejects a multi-vCPU arena before writing rings
or mailbox state. Both BSP queues and their outstanding chains retain
the scratch reservation. For two through eight vCPUs the host can bind
one G2H queue per vCPU and one BSP H2G queue. Ring access and payload
copies use separate windows. Host clones of a window serialize their
access. Unrestricted scratch handles cannot access bytes until the
last window drops. The experimental KVM backend takes a guest permit
for every run. Guest permits exclude host window access. A conflicting
copy or entry returns an error. Binding queues does not start a vCPU.

The host epoch gate closes admission before it selects running vCPUs
to kick. A callback remains active until it returns, even if all runs
have stopped. Drain waits for each worker to release its queue, then
reserves the original scratch mapping. An outstanding payload chain
prevents that reservation. The KVM hardware fixture runs through the
gate. For G2H notifications the host pauses entry and kicks running
peers before it copies guest bytes. A notification processes at most
one ring of entries. Neither the pause nor a coordinator lock spans
a registered callback or guest log delivery. Cancellation prevents a
callback from starting a new reply copy.

The Linux x86-64 KVM reference boots an SMP ELF with 2 to 8 vCPUs.
Each instance shares read-only template pages and owns its writable
pages. Calls retain the VM, vCPU fds, AP state and queue cursors.
Only the BSP consumes H2G. Its G2H response must match the request ID.

The BSP publishes `InitComplete` and halts with its dispatch address
in RAX and a 16-byte-aligned stack in RSP. On each call the host sets
RIP and RSP from that halt, RFLAGS to 2, and other GPRs to zero. The
guest must not expect the previous call stack to survive. Control and
segment registers, GDT, IDT, TSS, FPU, debug registers, MSRs and LAPIC
state persist. The guest must issue EOI for interrupts it services.

At BSP halt the host stops entry and lets admitted exits finish their
queue transactions. It joins every worker before reading the correlated
reply. An AP error during drain invalidates the call. A host kill closes
entry and queue access. The caller waits for any active callback to
return. A cancelled call leaves the instance `Unrecoverable`. Restore a
prior trusted checkpoint or discard it. An H2G request rejected for lack of capacity
leaves the instance ready for a smaller request.

An AP stopped between calls retains its registers, pending I/O, LAPIC
interrupts, park deadline and wake bit. KVM retires pending I/O before
the host changes RIP. A wake or park deadline restores the AP's start
block RSP, RDI and RSI and jumps to its resume address. Other registers,
including RFLAGS, persist.

### Actions and MMIO

In the KVM reference, BSP port 110 starts an AP from its start block.
Port 111 sends a physical xAPIC interrupt to one CPU or an online mask.
AP port 112 parks until a wake or a relative deadline. The host retires
the I/O before setting the AP's fixed resume address.
Port 112 is 0x70, the CMOS index port. A single-vCPU KVM guest's OUT
to that port follows the ordinary unhandled-port path. Do not treat it
as an AP park outside an admitted SMP epoch.

`MappingKind::Mmio` describes an uncached, non-executable device page
(x86-64 only). Snapshots never copy it. The xAPIC page at
`0xFEE0_0000` (`XAPIC_BASE_GPA`) is reserved: snapshot blobs are never
placed on it.

## SEE ALSO

snapshot-versioning.md, virtio-host-guest-communication.md
