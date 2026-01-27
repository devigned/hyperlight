/*
Copyright 2025  The Hyperlight Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#![cfg_attr(not(any(test, debug_assertions)), warn(clippy::panic))]
#![cfg_attr(not(any(test, debug_assertions)), warn(clippy::expect_used))]
#![cfg_attr(not(any(test, debug_assertions)), warn(clippy::unwrap_used))]
// We use Arbitrary during fuzzing, which requires std
#![cfg_attr(not(feature = "fuzzing"), no_std)]

extern crate alloc;

pub mod flatbuffer_wrappers;
/// cbindgen:ignore
/// FlatBuffers-related utilities and (mostly) generated code
#[allow(clippy::all, warnings)]
mod flatbuffers;
/// cbindgen:ignore
pub mod mem;

/// cbindgen:ignore
pub mod outb;

/// cbindgen:ignore
pub mod resource;

/// cbindgen:ignore
pub mod func;

/// MMIO addresses used for guest-to-host communication on aarch64.
/// On x86_64, I/O ports are used instead. On aarch64, we use memory-mapped I/O
/// to a trapped address region that causes VM exits.
pub mod mmio {
    /// Base address for Hyperlight MMIO region (must not overlap with guest memory).
    /// This address is set just below 4GB boundary to avoid conflict with guest memory
    /// while staying within a reasonable physical address range for HVF.
    /// Guest memory typically starts at lower addresses (e.g., 0x200000).
    pub const HYPERLIGHT_MMIO_BASE: u64 = 0xFEE0_0000;

    /// MMIO address for the port/action field (4 bytes).
    pub const HYPERLIGHT_MMIO_PORT: u64 = HYPERLIGHT_MMIO_BASE;

    /// MMIO address for the data field (4 bytes).
    pub const HYPERLIGHT_MMIO_DATA: u64 = HYPERLIGHT_MMIO_BASE + 4;

    /// MMIO address for halt signal (writing here halts the VM).
    pub const HYPERLIGHT_MMIO_HALT: u64 = HYPERLIGHT_MMIO_BASE + 8;

    /// Size of the MMIO region in bytes.
    pub const HYPERLIGHT_MMIO_SIZE: u64 = 0x1000; // 4KB page
}
