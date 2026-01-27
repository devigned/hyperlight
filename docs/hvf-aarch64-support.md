# Apple Hypervisor Framework (HVF) Support for aarch64

This document describes Hyperlight's support for running on Apple Silicon (aarch64) macOS systems using Apple's Hypervisor.framework (HVF).

## Overview

Hyperlight supports running guest binaries on Apple Silicon Macs using the Hypervisor.framework API. This enables developers on macOS to build, test, and run Hyperlight guests without needing a Linux or Windows environment.

**Key feature**: The HVF backend implements a software exclusive monitor via binary rewriting to handle ARM atomic operations, which Hypervisor.framework does not virtualize. This is transparent to guest code.

## Quick Start

```bash
# Build Hyperlight
just build

# Build aarch64 guest binaries
just guests

# Run tests (automatically codesigns binaries)
just test

# Run hello-world example
cargo build --example hello-world
codesign --sign - --entitlements dev/entitlements.plist --deep --force target/debug/examples/hello-world
./target/debug/examples/hello-world
```

**Note**: Binaries using Hypervisor.framework must be signed with the `com.apple.security.hypervisor` entitlement.

## Architecture

### Why Hypervisor.framework?

Apple provides two virtualization APIs:

1. **Virtualization.framework**: High-level API for running full operating systems. Requires booting a complete kernel.

2. **Hypervisor.framework**: Low-level API providing direct hardware virtualization access. Allows running bare-metal code.

Hyperlight uses **Hypervisor.framework** because:
- Hyperlight guests are bare-metal ELF binaries, not full operating systems
- Hyperlight requires sub-millisecond startup times
- Direct control over guest memory layout and execution is needed

### The ARM Exclusive Monitor Problem

ARM processors implement atomic operations using a hardware **exclusive monitor**:

```asm
retry:
    LDXR  X0, [X1]      ; Load-exclusive: read value, set reservation
    ADD   X0, X0, #1    ; Modify value
    STXR  W2, X0, [X1]  ; Store-exclusive: write if reservation valid
    CBNZ  W2, retry     ; Retry if store failed
```

**The issue**: Apple's Hypervisor.framework does not virtualize the ARM exclusive monitor. VM exits clear the physical monitor state, causing all store-exclusive operations to fail. This manifests as infinite retry loops in any code using atomics.

### Solution: Binary Rewriting with HVC Trapping

Hyperlight implements a software exclusive monitor:

1. **At guest load time**: Scan executable regions for exclusive instructions
2. **Patch to HVC**: Replace LDXR/STXR with HVC (Hypervisor Call) instructions
3. **Trap and emulate**: HVC causes VM exit; host emulates the atomic operation
4. **Resume guest**: Return to guest with operation complete

## Implementation Details

### Patched Instructions

The following ARM64 exclusive instructions are detected and patched:

| Instruction | Description |
|-------------|-------------|
| LDXR/LDXRB/LDXRH | Load exclusive (8/16/32/64-bit) |
| LDAXR/LDAXRB/LDAXRH | Load-acquire exclusive |
| STXR/STXRB/STXRH | Store exclusive |
| STLXR/STLXRB/STLXRH | Store-release exclusive |
| CLREX | Clear exclusive monitor |

### HVC Encoding

Each exclusive instruction is replaced with an HVC that encodes the operation:

```
HVC immediate format: imm16 = [op:6][arg1:5][rt:5]

op codes (starting at 0x01 to avoid HVC #0 used for halt):
  0x01-0x04: LDXR (1/2/4/8 byte)
  0x05-0x08: LDAXR (1/2/4/8 byte, acquire semantics)
  0x11-0x14: STXR (1/2/4/8 byte)
  0x15-0x18: STLXR (1/2/4/8 byte, release semantics)
  0x20: CLREX

arg1: Rn (base register) for loads, Rs (status register) for stores
rt: Data register
```

For store instructions, Rn is retrieved from a patch table since it can't fit in the immediate.

### Software Exclusive Monitor

The monitor maintains reservation state:

```rust
struct ExclusiveMonitor {
    reserved_addr: u64,   // Address of reservation (0 if none)
    reserved_value: u64,  // Value read during load-exclusive
    reserved_size: u64,   // Size in bytes (1, 2, 4, or 8)
}
```

**Load-exclusive**: Read value from guest memory, store reservation, write to destination register.

**Store-exclusive**: Check reservation matches, compare current value with reserved value, write if equal, return status (0=success, 1=failure), clear reservation.

### ARM64 ABI Requirements

The HVF backend ensures:

1. **16-byte stack alignment**: ARM64 ABI requires SP to be 16-byte aligned for SIMD instructions. The memory manager rounds SP down with `& !0xF`.

2. **SIMD/FP enablement**: CPACR_EL1.FPEN bits must be set to 0b11 to enable FP/SIMD at EL1, otherwise SIMD instructions cause exceptions.

### Guest Binary Format

aarch64 guests are built as Position Independent Executables (PIE):
- Target: `aarch64-unknown-none`
- Built with: `cargo +nightly build -Z build-std=core,alloc`
- Relocations (R_AARCH64_RELATIVE) are applied at load time

## Build System

### Justfile Recipes

| Recipe | Description |
|--------|-------------|
| `just build` | Build Hyperlight host library |
| `just guests` | Build aarch64 guest binaries |
| `just test` | Run tests (auto-codesigns on macOS) |
| `just codesign-tests debug` | Manually codesign test binaries |
| `just codesign-examples debug` | Manually codesign example binaries |

### Codesigning

macOS requires binaries using Hypervisor.framework to be signed with the hypervisor entitlement. The build system handles this automatically:

```bash
# Manual codesigning if needed
codesign --sign - --entitlements dev/entitlements.plist --deep --force <binary>
```

The entitlement file (`dev/entitlements.plist`) contains:
```xml
<key>com.apple.security.hypervisor</key>
<true/>
```

### Guest Building

The `just guests` command builds aarch64 guests using:
```bash
cargo +nightly build -Z build-std=core,alloc --target aarch64-unknown-none
```

This bypasses `cargo-hyperlight` which has macOS compatibility issues with `libc::execvpe`.

## Current Limitations

1. **Single-threaded guests only**: The software monitor doesn't handle multi-vCPU scenarios
2. **No exclusive pairs**: LDXP/STXP (128-bit atomics) not yet supported
3. **Rust guests only**: C guest support requires porting the C guest library to aarch64
4. **Subset of tests**: Some x86-specific tests are skipped on aarch64

## Performance

The hello-world example completes in approximately 400 vcpu.run() calls, with acceptable overhead:
- Atomic operations cause 2 VM exits per LDXR/STXR pair
- Most atomics occur during initialization
- Runtime execution after initialization has minimal atomic overhead

## File Structure

| File | Description |
|------|-------------|
| `src/hyperlight_host/src/hypervisor/hvf.rs` | Main HVF backend |
| `src/hyperlight_host/src/hypervisor/hvf_exclusive.rs` | Exclusive monitor emulation |
| `src/hyperlight_host/src/hypervisor/regs/aarch64_regs.rs` | ARM64 register definitions |
| `src/tests/rust_guests/simpleguest_aarch64/` | aarch64 test guest |
| `dev/entitlements.plist` | macOS hypervisor entitlement |
| `dev/codesign-hvf.sh` | Batch codesigning helper |

## References

- [ARM Architecture Reference Manual](https://developer.arm.com/documentation/ddi0487/latest) - Exclusive monitor specification
- [Apple Hypervisor.framework Documentation](https://developer.apple.com/documentation/hypervisor)
- [applevisor crate](https://crates.io/crates/applevisor) - Rust bindings for Hypervisor.framework
