// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

#[cfg(feature = "hw-interrupts")]
pub(crate) mod hw_interrupts;
#[cfg(smp_backend)]
pub(crate) mod smp_common;
