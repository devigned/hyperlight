// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Pinned OCI layouts for the fixed-root KVM reference.

use hyperlight_common::flatbuffer_wrappers::host_function_details::HostFunctionDetails;

use super::*;
use crate::sandbox::snapshot::smp::PartitionConfig;
use crate::{HyperlightError, Result};

const CONFIG: &str = "application/vnd.hyperlight.snapshot.config.v7+json";
const IMAGE: &str = "application/vnd.hyperlight.snapshot.smp.image.v1";
const CONFIG_LIMIT: u64 = 64 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum Format {
    V7,
    #[cfg(test)]
    Fixed(FixedBinding),
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FixedBinding {
    pub(crate) archive_gpa: u64,
    pub(crate) archive_bytes: usize,
    pub(crate) archive_sha256: [u8; 32],
    pub(crate) lstar: u64,
}

impl Format {
    fn media_type(self) -> &'static str {
        match self {
            Self::V7 => CONFIG,
            // v1 fixes the CPL0 ABI, identity mapping and supervisor RO/NX policy.
            #[cfg(test)]
            Self::Fixed(_) => "application/vnd.hyperlight.test.fixed-cpl0-initrd.v1+json",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    pub(crate) cpus: PartitionConfig,
    host_functions: Vec<config::HostFunction>,
    pub(crate) scratch_size: usize,
    pub(crate) elf_sha256: [u8; 32],
    abi: u32,
    vendor: CpuVendor,
    arch: Arch,
    hypervisor: Hypervisor,
    transport: [usize; 6],
}

impl Config {
    pub(crate) fn new(
        cpus: PartitionConfig,
        layout: &SandboxMemoryLayout,
        elf_sha256: [u8; 32],
        functions: &HostFunctionDetails,
    ) -> Self {
        Self {
            cpus,
            host_functions: functions
                .host_functions
                .iter()
                .flatten()
                .map(Into::into)
                .collect(),
            elf_sha256,
            scratch_size: layout.get_scratch_size(),
            abi: SNAPSHOT_ABI_VERSION,
            vendor: CpuVendor::current(),
            arch: Arch::X86_64,
            hypervisor: Hypervisor::Kvm,
            transport: transport(layout),
        }
    }

    pub(crate) fn take_host_functions(&mut self) -> HostFunctionDetails {
        HostFunctionDetails {
            host_functions: Some(
                std::mem::take(&mut self.host_functions)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
        }
    }
}

fn transport(layout: &SandboxMemoryLayout) -> [usize; 6] {
    [
        layout.get_g2h_queue_size(),
        layout.get_h2g_queue_size(),
        layout.get_g2h_pool_pages(),
        layout.get_h2g_pool_pages(),
        layout.get_g2h_buffer_size(),
        layout.get_h2g_buffer_size(),
    ]
}

pub(crate) fn write(
    path: &Path,
    config: &Config,
    image: &[u8],
    format: Format,
) -> Result<OciDigest> {
    let bytes = match format {
        Format::V7 => serde_json::to_vec(config)?,
        #[cfg(test)]
        Format::Fixed(binding) => serde_json::to_vec(&(config, binding))?,
    };
    let media = format.media_type();
    if bytes.len() as u64 > CONFIG_LIMIT {
        return Err(HyperlightError::InvalidSmpSnapshot {
            reason: "v7 config exceeds 64 KiB",
        });
    }
    // A reference checkpoint has one immutable manifest in its own directory.
    std::fs::create_dir(path)?;
    let blobs = path.join("blobs/sha256");
    std::fs::create_dir_all(&blobs)?;
    let put = |ty, data: &[u8]| {
        let hash = Digest256::from_bytes(data);
        put_blob(&blobs, &hash, data)?;
        blob_descriptor(ty, &hash, data.len())
    };
    let manifest = ImageManifestBuilder::default()
        .schema_version(SCHEMA_VERSION)
        .media_type(MediaType::ImageManifest)
        .artifact_type(MediaType::Other(media.into()))
        .config(put(media, &bytes)?)
        .layers(vec![put(IMAGE, image)?])
        .build()
        .map_err(|e| crate::new_error!("build v7 manifest: {e}"))?;
    let manifest = serde_json::to_vec(&manifest)?;
    let hash = Digest256::from_bytes(&manifest);
    put_blob(&blobs, &hash, &manifest)?;
    let desc = DescriptorBuilder::default()
        .media_type(MediaType::ImageManifest)
        .digest(oci_digest(&hash)?)
        .size(manifest.len() as u64)
        .build()
        .map_err(|e| crate::new_error!("build v7 manifest descriptor: {e}"))?;
    let digest = OciDigest::from_oci_spec_digest(desc.digest());
    let index = ImageIndexBuilder::default()
        .schema_version(SCHEMA_VERSION)
        .media_type(MediaType::ImageIndex)
        .manifests(vec![desc])
        .build()
        .map_err(|e| crate::new_error!("build v7 index: {e}"))?;
    replace_file_atomic(
        &path.join("oci-layout"),
        br#"{"imageLayoutVersion":"1.0.0"}"#,
    )?;
    replace_file_atomic(&path.join("index.json"), &serde_json::to_vec(&index)?)?;
    Ok(digest)
}

pub(crate) fn read(
    path: &Path,
    digest: OciDigest,
    elf: [u8; 32],
    layout: &SandboxMemoryLayout,
    image_len: usize,
    format: Format,
) -> Result<(Config, Vec<u8>)> {
    let invalid = |reason| HyperlightError::InvalidSmpSnapshot { reason };
    read_layout_marker(path)?;
    let blobs = path.join("blobs/sha256");
    let manifest = load_manifest(path, &blobs, &digest.into(), true)?;
    let [layer] = manifest.layers().as_slice() else {
        return Err(invalid("expected one SMP image layer"));
    };
    if !manifest
        .artifact_type()
        .as_ref()
        .is_some_and(|ty| ty.to_string() == format.media_type())
        || manifest.config().media_type().to_string() != format.media_type()
        || layer.media_type().to_string() != IMAGE
        || layer.size() != image_len as u64
        || manifest.config().size() > CONFIG_LIMIT
    {
        return Err(invalid("incompatible SMP manifest descriptors"));
    }
    let bytes = load_blob("v7 config", &blobs, manifest.config(), CONFIG_LIMIT, true)?;
    let cfg: Config = match format {
        Format::V7 => serde_json::from_slice(&bytes)?,
        #[cfg(test)]
        Format::Fixed(expected) => {
            let (cfg, binding): (Config, FixedBinding) = serde_json::from_slice(&bytes)?;
            if binding != expected {
                return Err(invalid("incompatible fixed archive or syscall ABI"));
            }
            cfg
        }
    };
    if cfg.abi != SNAPSHOT_ABI_VERSION
        || cfg.vendor != CpuVendor::current()
        || cfg.arch != Arch::X86_64
        || cfg.hypervisor != Hypervisor::Kvm
        || cfg.elf_sha256 != elf
        || cfg.transport != transport(layout)
        || cfg.cpus.num_vcpus as usize != layout.get_transport_arena().num_vcpus()
    {
        return Err(invalid("snapshot and destination image are incompatible"));
    }
    layout.with_scratch_size(cfg.scratch_size)?;
    Ok((
        cfg,
        load_blob("SMP image", &blobs, layer, image_len as u64, true)?,
    ))
}
