// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

//! x86-64 specific helpers shared across hypervisor backends.
#[cfg(feature = "hw-interrupts")]
pub(crate) mod hw_interrupts;
#[cfg(all(smp_backend, target_arch = "x86_64"))]
pub(crate) mod smp_common;
