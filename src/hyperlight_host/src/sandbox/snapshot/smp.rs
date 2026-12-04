// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! CPU metadata for the fixed-root x86-64 SMP reference.

use hyperlight_common::layout::XAPIC_BASE_GPA;
use hyperlight_common::version_note::{FEATURE_SMP, FEATURE_SMP_SNAPSHOT_RESUME};
use serde::{Deserialize, Serialize};

use crate::hypervisor::regs::CommonSpecialRegisters;
use crate::{HyperlightError, Result};

pub(crate) const RESUME_FEATURES: u64 = FEATURE_SMP | FEATURE_SMP_SNAPSHOT_RESUME;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PartitionConfig {
    pub guest_features: u64,
    pub num_vcpus: u32,
    pub cpuid_sha256: [u8; 32],
    pub tsc: u64,
    pub next_cid: u32,
    pub generation: u64,
    pub root_count: u32,
    pub vcpus: Vec<VcpuConfig>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum VcpuConfig {
    Offline {
        id: u32,
    },
    OnlineParked {
        id: u32,
        resume_entry_gva: u64,
        resume_sp_gva: u64,
        argument: u64,
        kernel_gs_base: u64,
        reset_controls_sha256: [u8; 32],
        root_pt_index: u32,
        sregs: Box<CommonSpecialRegisters>,
    },
}

impl PartitionConfig {
    #[cfg(test)]
    pub(crate) fn from_json(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > 64 * 1024 {
            return Err(HyperlightError::InvalidSmpSnapshot {
                reason: "CPU metadata exceeds 64 KiB",
            });
        }
        Ok(serde_json::from_slice(bytes)?)
    }

    /// Compare topology and re-entry tuples with an independent boundary.
    /// An offline CPU has no register or re-entry state.
    pub(crate) fn validate(
        &self,
        count: usize,
        mut boundary: impl FnMut(usize) -> Option<(u64, u64, u64)>,
    ) -> Result<()> {
        let invalid = |reason| HyperlightError::InvalidSmpSnapshot { reason };
        if self.guest_features & RESUME_FEATURES != RESUME_FEATURES
            || !(2..=8).contains(&count)
            || self.num_vcpus as usize != count
            || self.vcpus.len() != count
            || self.next_cid == 0
            || !(1..=8).contains(&self.root_count)
        {
            return Err(invalid(
                "invalid partition topology, resume features or call ID",
            ));
        }
        for (index, cpu) in self.vcpus.iter().enumerate() {
            match cpu {
                VcpuConfig::Offline { id }
                    if *id as usize == index && index != 0 && boundary(index).is_none() => {}
                VcpuConfig::OnlineParked {
                    id,
                    resume_entry_gva,
                    resume_sp_gva,
                    argument,
                    root_pt_index,
                    sregs,
                    ..
                } if *id as usize == index
                    && *root_pt_index < self.root_count
                    && *resume_entry_gva != 0
                    && *resume_entry_gva < 1 << 47
                    && *resume_sp_gva != 0
                    && *resume_sp_gva < 1 << 47
                    && resume_sp_gva.is_multiple_of(16)
                    && boundary(index) == Some((*resume_entry_gva, *resume_sp_gva, *argument))
                    && sregs.interrupt_bitmap == [0; 4]
                    && sregs.cr8 == 0
                    && sregs.apic_base
                        == XAPIC_BASE_GPA | if index == 0 { 0x900 } else { 0x800 } => {}
                _ => return Err(invalid("invalid vCPU identity, root or re-entry state")),
            }
        }
        Ok(())
    }
}
