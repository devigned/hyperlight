// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

#[cfg(feature = "mem_profile")]
use std::sync::Arc;

use goblin::elf::header::ET_DYN;
#[cfg(target_arch = "aarch64")]
use goblin::elf::reloc::{R_AARCH64_NONE, R_AARCH64_RELATIVE};
#[cfg(target_arch = "x86_64")]
use goblin::elf::reloc::{R_X86_64_NONE, R_X86_64_RELATIVE};
use goblin::elf::{Elf, ProgramHeaders, Reloc};
#[cfg(test)]
use goblin::elf64::program_header::PF_R;
use goblin::elf64::program_header::{PF_X, PT_LOAD};

use super::exe::LoadInfo;
use crate::{Result, log_then_return, new_error};

fn apply_relative_relocation(
    name: &str,
    relocation_va: u64,
    addend: i64,
    base_va: u64,
    load_gva: u64,
    target: &mut [u8],
) -> Result<()> {
    let offset = relocation_va.checked_sub(base_va).ok_or_else(|| {
        new_error!(
            "{} target VA ({:#x}) is below ELF base VA ({:#x})",
            name,
            relocation_va,
            base_va
        )
    })?;
    let offset: usize = offset.try_into()?;
    let end = offset
        .checked_add(size_of::<u64>())
        .ok_or_else(|| new_error!("{} target offset overflow", name))?;
    let target_len = target.len();
    let destination = target.get_mut(offset..end).ok_or_else(|| {
        new_error!(
            "{} target range [{:#x}, {:#x}) exceeds loaded image size ({:#x})",
            name,
            offset,
            end,
            target_len
        )
    })?;

    let load_bias = i128::from(load_gva) - i128::from(base_va);
    let value = i128::from(addend)
        .checked_add(load_bias)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| {
            new_error!(
                "{} result does not fit in u64: addend ({:#x}) + load bias ({:#x})",
                name,
                addend,
                load_bias
            )
        })?;
    destination.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

#[cfg(feature = "mem_profile")]
struct ResolvedSectionHeader {
    name: String,
    addr: u64,
    offset: u64,
    size: u64,
}

pub(crate) struct ElfInfo {
    payload: Vec<u8>,
    phdrs: ProgramHeaders,
    #[cfg(feature = "mem_profile")]
    shdrs: Vec<ResolvedSectionHeader>,
    entry: u64,
    relocs: Vec<Reloc>,
    /// Lowest `p_vaddr` across all PT_LOAD segments.
    base_va: u64,
    /// Total loaded span: `max(p_vaddr + p_memsz) - min(p_vaddr)`.
    va_size: u64,
    /// Whether this is a position-independent executable (ET_DYN).
    is_pie: bool,
    /// The hyperlight version string embedded by `hyperlight-guest-bin`, if
    /// present. Used to detect version/ABI mismatches between guest and host.
    guest_bin_version: Option<String>,
    guest_features: Option<hyperlight_common::version_note::GuestFeatures>,
    #[cfg(all(kvm, target_arch = "x86_64"))]
    resume_symbols: Option<SmpResumeSymbols>,
}

#[cfg(all(kvm, target_arch = "x86_64"))]
#[derive(Clone)]
pub(crate) struct SmpResumeSymbols {
    pub entries: [u64; 2],
    pub stacks: [u64; 8],
}

#[cfg(all(kvm, target_arch = "x86_64"))]
impl SmpResumeSymbols {
    fn read(elf: &Elf<'_>, count: usize) -> Option<Self> {
        const ENTRIES: [&str; 2] = ["_hyperlight_bsp_dispatch", "_hyperlight_ap_resume"];
        const STACKS: [&str; 8] = [
            "_hyperlight_bsp_stack_top",
            "_hyperlight_ap1_stack_top",
            "_hyperlight_ap2_stack_top",
            "_hyperlight_ap3_stack_top",
            "_hyperlight_ap4_stack_top",
            "_hyperlight_ap5_stack_top",
            "_hyperlight_ap6_stack_top",
            "_hyperlight_ap7_stack_top",
        ];
        if !(2..=8).contains(&count) || elf.syms.len() > 65536 {
            return None;
        }
        let mut result = Self {
            entries: [0; 2],
            stacks: [0; 8],
        };
        for sym in &elf.syms {
            let name = elf.strtab.get_at(sym.st_name)?;
            let slot = if let Some(i) = ENTRIES.iter().position(|&n| n == name) {
                &mut result.entries[i]
            } else if let Some(i) = STACKS[..count].iter().position(|&n| n == name) {
                &mut result.stacks[i]
            } else {
                continue;
            };
            if *slot != 0 || sym.st_shndx == 0 || sym.st_value == 0 {
                return None;
            }
            *slot = sym.st_value;
        }
        (!result.entries.contains(&0) && !result.stacks[..count].contains(&0)).then_some(result)
    }
}

#[cfg(feature = "mem_profile")]
struct UnwindInfo {
    payload: Vec<u8>,
    load_addr: u64,
    va_size: u64,
    base_svma: u64,
    shdrs: Vec<ResolvedSectionHeader>,
}

#[cfg(feature = "mem_profile")]
impl super::exe::UnwindInfo for UnwindInfo {
    fn as_module(&self) -> framehop::Module<Vec<u8>> {
        framehop::Module::new(
            // TODO: plumb through a name from from_file if this
            // came from a file
            "guest".to_string(),
            self.load_addr..self.load_addr + self.va_size,
            self.load_addr,
            self,
        )
    }
    fn hash(&self) -> blake3::Hash {
        blake3::hash(&self.payload)
    }
}

#[cfg(feature = "mem_profile")]
impl UnwindInfo {
    fn resolved_section_header(&self, name: &[u8]) -> Option<&ResolvedSectionHeader> {
        self.shdrs
            .iter()
            .find(|&sh| sh.name.as_bytes()[0..core::cmp::min(name.len(), sh.name.len())] == *name)
    }
}

#[cfg(feature = "mem_profile")]
impl framehop::ModuleSectionInfo<Vec<u8>> for &UnwindInfo {
    fn base_svma(&self) -> u64 {
        self.base_svma
    }
    fn section_svma_range(&mut self, name: &[u8]) -> Option<std::ops::Range<u64>> {
        let shdr = self.resolved_section_header(name)?;
        Some(shdr.addr..shdr.addr + shdr.size)
    }
    fn section_data(&mut self, name: &[u8]) -> Option<Vec<u8>> {
        if name == b".eh_frame" && self.resolved_section_header(b".debug_frame").is_some() {
            /* Rustc does not always emit enough information for stack
             * unwinding in .eh_frame, presumably because we use panic =
             * abort in the guest. Framehop defaults to ignoring
             * .debug_frame if .eh_frame exists, but we want the opposite
             * behaviour here, since .debug_frame will actually contain
             * frame information whereas .eh_frame often doesn't because
             * of the aforementioned behaviour.  Consequently, we hack
             * around this by pretending that .eh_frame doesn't exist if
             * .debug_frame does. */
            return None;
        }
        let shdr = self.resolved_section_header(name)?;
        Some(self.payload[shdr.offset as usize..(shdr.offset + shdr.size) as usize].to_vec())
    }
}

impl ElfInfo {
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn smp_cpl0_syscall_entry(&self, base: u64) -> Result<u64> {
        use goblin::elf::section_header::{
            SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHN_LORESERVE, SHT_PROGBITS,
        };
        use goblin::elf::sym::{STB_GLOBAL, STT_FUNC};
        use goblin::elf64::program_header::{PF_R, PF_W};

        let invalid = || new_error!("invalid SMP CPL0 syscall entry");
        let elf = Elf::parse(&self.payload)?;
        if elf.syms.len() > 65536 {
            return Err(invalid());
        }
        let mut matches = elf
            .syms
            .iter()
            .filter(|s| elf.strtab.get_at(s.st_name) == Some("_hyperlight_cpl0_syscall_v1"));
        let s = matches.next().ok_or_else(invalid)?;
        let sh = elf.section_headers.get(s.st_shndx).ok_or_else(invalid)?;
        let start = s.st_value;
        let end = start.checked_add(s.st_size).ok_or_else(invalid)?;
        if matches.next().is_some()
            || s.st_type() != STT_FUNC
            || s.st_bind() != STB_GLOBAL
            || s.st_size == 0
            || s.st_shndx == 0
            || s.st_shndx >= SHN_LORESERVE as usize
            || sh.sh_type != SHT_PROGBITS
            || sh.sh_flags & u64::from(SHF_ALLOC | SHF_EXECINSTR | SHF_WRITE)
                != u64::from(SHF_ALLOC | SHF_EXECINSTR)
            || start < sh.sh_addr
            || end > sh.sh_addr.checked_add(sh.sh_size).ok_or_else(invalid)?
            || !self.phdrs.iter().any(|p| {
                p.p_type == PT_LOAD
                    && p.p_flags & (PF_R | PF_W | PF_X) == PF_R | PF_X
                    && start >= p.p_vaddr
                    && p.p_vaddr.checked_add(p.p_filesz).is_some_and(|v| end <= v)
                    && p.p_offset.checked_add(start - p.p_vaddr)
                        == sh.sh_offset.checked_add(start - sh.sh_addr)
            })
        {
            return Err(invalid());
        }
        start
            .checked_sub(self.base_va)
            .and_then(|off| base.checked_add(off))
            .filter(|&va| va != 0 && va < 1 << 47)
            .ok_or_else(invalid)
    }

    #[cfg(test)]
    pub(crate) fn profile_stack_fits(&self, rva: u64, bytes: u64) -> bool {
        use goblin::elf64::program_header::{PF_R, PF_W};
        self.phdrs.iter().any(|ph| {
            ph.p_type == PT_LOAD
                && ph.p_flags & (PF_R | PF_W | PF_X) == (PF_R | PF_W)
                && rva
                    .checked_sub(ph.p_vaddr - self.base_va)
                    .and_then(|offset| offset.checked_add(bytes))
                    .is_some_and(|end| bytes != 0 && end <= ph.p_memsz)
        })
    }

    #[cfg(test)]
    pub(crate) fn profile_veneer(&self, rva: u64, bytes: u64) -> Result<&[u8]> {
        self.profile_file_span(rva, bytes, true)
    }

    #[cfg(test)]
    pub(crate) fn profile_file_span(
        &self,
        rva: u64,
        bytes: u64,
        executable: bool,
    ) -> Result<&[u8]> {
        use goblin::elf64::program_header::{PF_R, PF_W};
        let invalid =
            || new_error!("profile span exceeds file-backed segment with expected permissions");
        let va = self.base_va.checked_add(rva).ok_or_else(invalid)?;
        let end = va
            .checked_add(bytes)
            .filter(|_| bytes > 0)
            .ok_or_else(invalid)?;
        for ph in &self.phdrs {
            if ph.p_type == PT_LOAD
                && ph.p_flags & (PF_R | PF_W | PF_X) == (PF_R | if executable { PF_X } else { 0 })
                && ph.p_vaddr <= va
                && ph
                    .p_vaddr
                    .checked_add(ph.p_filesz)
                    .is_some_and(|limit| end <= limit)
            {
                let offset = usize::try_from(
                    ph.p_offset
                        .checked_add(va - ph.p_vaddr)
                        .ok_or_else(invalid)?,
                )?;
                return self
                    .payload
                    .get(offset..offset.checked_add(bytes.try_into()?).ok_or_else(invalid)?)
                    .ok_or_else(invalid);
            }
        }
        Err(invalid())
    }

    /// Page ranges relative to the loaded image. SMP memslots cannot give
    /// two segments different permissions on the same physical page.
    #[cfg(any(test, all(kvm, target_arch = "x86_64")))]
    pub(crate) fn smp_segments(
        &self,
    ) -> Result<
        Vec<(
            std::ops::Range<usize>,
            hyperlight_common::vmem::BasicMapping,
        )>,
    > {
        use goblin::elf64::program_header::{PF_R, PF_W};
        use hyperlight_common::vmem::{BasicMapping, PAGE_SIZE};

        if !self.base_va.is_multiple_of(PAGE_SIZE as u64) {
            return Err(new_error!("SMP ELF base is not page aligned"));
        }
        let mut segments = Vec::new();
        for ph in self
            .phdrs
            .iter()
            .filter(|p| p.p_type == PT_LOAD && p.p_memsz != 0)
        {
            let start = usize::try_from(ph.p_vaddr - self.base_va)?;
            let end = (start + usize::try_from(ph.p_memsz)?).next_multiple_of(PAGE_SIZE);
            let flags = BasicMapping {
                readable: ph.p_flags & PF_R != 0,
                writable: ph.p_flags & PF_W != 0,
                executable: ph.p_flags & PF_X != 0,
            };
            if !flags.readable || (flags.writable && flags.executable) {
                return Err(new_error!("unsupported SMP ELF load permissions"));
            }
            segments.push((start - start % PAGE_SIZE..end, flags));
        }
        segments.sort_unstable_by_key(|(r, _)| r.start);
        if segments.windows(2).any(|p| p[0].0.end > p[1].0.start) {
            return Err(new_error!("SMP ELF load segments share a page"));
        }
        Ok(segments)
    }

    #[cfg(any(
        all(kvm, target_arch = "x86_64"),
        all(test, feature = "private-smp-receipt")
    ))]
    pub(crate) fn original_identity(bytes: &[u8]) -> ([u8; 32], u64) {
        (
            <sha2::Sha256 as sha2::Digest>::digest(bytes).into(),
            bytes.len() as u64,
        )
    }

    pub(crate) fn new(bytes: impl Into<Vec<u8>>) -> Result<Self> {
        let bytes = bytes.into();
        let mut elf = Elf::parse(&bytes)?;
        let relocs: Vec<Reloc> = elf.dynrels.iter().chain(elf.dynrelas.iter()).collect();
        for phdr in elf.program_headers.iter().filter(|p| p.p_type == PT_LOAD) {
            if phdr.p_filesz > phdr.p_memsz {
                log_then_return!(
                    "PT_LOAD segment has p_filesz ({:#x}) > p_memsz ({:#x})",
                    phdr.p_filesz,
                    phdr.p_memsz
                );
            }
            let file_end = phdr.p_offset.checked_add(phdr.p_filesz).ok_or_else(|| {
                new_error!(
                    "PT_LOAD segment file range overflows: p_offset={:#x} p_filesz={:#x}",
                    phdr.p_offset,
                    phdr.p_filesz
                )
            })?;
            if file_end as usize > bytes.len() {
                log_then_return!(
                    "PT_LOAD segment file range [{:#x}..{:#x}) exceeds file size ({:#x})",
                    phdr.p_offset,
                    file_end,
                    bytes.len()
                );
            }
        }

        let base_va = elf
            .program_headers
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| p.p_vaddr)
            .min()
            .ok_or_else(|| new_error!("ELF must have at least one PT_LOAD header"))?;
        let max_va_end = elf
            .program_headers
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| {
                p.p_vaddr.checked_add(p.p_memsz).ok_or_else(|| {
                    new_error!(
                        "PT_LOAD segment virtual address range overflows: p_vaddr={:#x} p_memsz={:#x}",
                        p.p_vaddr,
                        p.p_memsz
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .ok_or_else(|| new_error!("ELF must have at least one PT_LOAD header"))?;
        let entry_is_executable = elf.program_headers.iter().any(|phdr| {
            phdr.p_type == PT_LOAD
                && phdr.p_flags & PF_X != 0
                && phdr.p_vaddr <= elf.entry
                && phdr
                    .p_vaddr
                    .checked_add(phdr.p_memsz)
                    .is_some_and(|end| elf.entry < end)
        });
        if !entry_is_executable {
            log_then_return!(
                "ELF entrypoint ({:#x}) is not inside an executable PT_LOAD segment",
                elf.entry
            );
        }
        let va_size = max_va_end - base_va;
        if va_size > super::layout::SandboxMemoryLayout::MAX_MEMORY_SIZE as u64 {
            log_then_return!(
                "ELF loaded size ({:#x}) exceeds the maximum sandbox memory size ({:#x})",
                va_size,
                super::layout::SandboxMemoryLayout::MAX_MEMORY_SIZE
            );
        }

        const RELOC_WRITE_SIZE: u64 = 8;
        for r in relocs.iter() {
            let end = r.r_offset.checked_add(RELOC_WRITE_SIZE).ok_or_else(|| {
                new_error!("relocation offset overflows: r_offset={:#x}", r.r_offset)
            })?;
            if end > va_size {
                log_then_return!(
                    "relocation target [{:#x}..{:#x}) is outside the loaded image ({:#x} bytes)",
                    r.r_offset,
                    end,
                    va_size
                );
            }
        }

        // Look for the hyperlight version note embedded by
        // hyperlight-guest-bin.
        let guest_bin_version = Self::read_version_note(&elf, &bytes);
        let guest_features = Self::read_features_note(&elf, &bytes);
        #[cfg(all(kvm, target_arch = "x86_64"))]
        let resume_symbols = guest_features
            .filter(|f| f.smp_snapshot_resume())
            .and_then(|f| SmpResumeSymbols::read(&elf, f.cpu_maxcount.min(8) as usize));

        let phdrs = std::mem::take(&mut elf.program_headers);
        let entry = elf.entry;
        let is_pie = elf.header.e_type == ET_DYN;
        #[cfg(feature = "mem_profile")]
        let shdrs = elf
            .section_headers
            .iter()
            .filter_map(|sh| {
                Some(ResolvedSectionHeader {
                    name: elf.shdr_strtab.get_at(sh.sh_name)?.to_string(),
                    addr: sh.sh_addr,
                    offset: sh.sh_offset,
                    size: sh.sh_size,
                })
            })
            .collect();

        drop(elf);

        Ok(ElfInfo {
            payload: bytes,
            phdrs,
            base_va,
            va_size,
            #[cfg(feature = "mem_profile")]
            shdrs,
            entry,
            relocs,
            is_pie,
            guest_bin_version,
            guest_features,
            #[cfg(all(kvm, target_arch = "x86_64"))]
            resume_symbols,
        })
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn take_resume_symbols(&mut self) -> Option<SmpResumeSymbols> {
        self.resume_symbols.take()
    }

    /// Read the optional capability note. The note stream is parsed within
    /// the bounds of its section. The first note with the Hyperlight owner and
    /// capability type counts, but only if the whole stream is well formed.
    /// A short descriptor or malformed stream reads as no capabilities.
    fn read_features_note(
        elf: &Elf<'_>,
        bytes: &[u8],
    ) -> Option<hyperlight_common::version_note::GuestFeatures> {
        use hyperlight_common::version_note::{
            GuestFeatures, HYPERLIGHT_FEATURES_NOTE_TYPE, HYPERLIGHT_FEATURES_SECTION,
            HYPERLIGHT_NOTE_NAME,
        };

        let sh = elf
            .section_headers
            .iter()
            .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(HYPERLIGHT_FEATURES_SECTION))?;
        if sh.sh_type != goblin::elf::section_header::SHT_NOTE {
            return None;
        }
        let start = usize::try_from(sh.sh_offset).ok()?;
        let end = start.checked_add(usize::try_from(sh.sh_size).ok()?)?;
        let mut rest = bytes.get(start..end)?;

        let word = |b: &[u8]| Some(u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as usize);
        let mut found = None;
        while !rest.is_empty() {
            let namesz = word(rest)?;
            let descsz = word(rest.get(4..)?)?;
            let n_type = word(rest.get(8..)?)? as u32;
            let name_off = 12usize;
            let desc_off = name_off.checked_add(namesz)?.checked_next_multiple_of(4)?;
            let desc_end = desc_off.checked_add(descsz)?;
            let next = desc_end.checked_next_multiple_of(4)?;
            let name = rest.get(name_off..name_off.checked_add(namesz)?)?;
            let desc = rest.get(desc_off..desc_end)?;
            // The final note's padding may be absent.
            rest = rest.get(next..).unwrap_or(&[]);
            if found.is_none()
                && name.strip_suffix(&[0]) == Some(HYPERLIGHT_NOTE_NAME.as_bytes())
                && n_type == HYPERLIGHT_FEATURES_NOTE_TYPE
            {
                found = Some(GuestFeatures::from_desc(desc));
            }
        }
        found.flatten()
    }

    /// Read the hyperlight version note from the ELF binary
    fn read_version_note<'a>(elf: &Elf<'a>, bytes: &'a [u8]) -> Option<String> {
        use hyperlight_common::version_note::{
            HYPERLIGHT_NOTE_NAME, HYPERLIGHT_NOTE_TYPE, HYPERLIGHT_VERSION_SECTION,
        };

        let notes = elf.iter_note_sections(bytes, Some(HYPERLIGHT_VERSION_SECTION))?;
        for note in notes {
            let Ok(note) = note else { continue };
            if note.name == HYPERLIGHT_NOTE_NAME && note.n_type == HYPERLIGHT_NOTE_TYPE {
                let desc = core::str::from_utf8(note.desc).ok()?;
                return Some(desc.trim_end_matches('\0').to_string());
            }
        }
        None
    }

    pub(crate) fn entrypoint_va(&self) -> u64 {
        self.entry
    }

    /// Returns whether this is a position-independent executable (ET_DYN).
    pub(crate) fn is_pie(&self) -> bool {
        self.is_pie
    }

    /// Returns the hyperlight version string embedded in the guest binary, if
    /// present. Used to detect version/ABI mismatches between guest and host.
    pub(crate) fn guest_features(&self) -> Option<hyperlight_common::version_note::GuestFeatures> {
        self.guest_features
    }

    pub(crate) fn guest_bin_version(&self) -> Option<&str> {
        self.guest_bin_version.as_deref()
    }

    pub(crate) fn get_base_va(&self) -> u64 {
        self.base_va
    }
    pub(crate) fn get_va_size(&self) -> usize {
        // new() bounds this by MAX_MEMORY_SIZE, which fits in a usize.
        self.va_size as usize
    }
    pub(crate) fn load_at(self, load_gva: u64, target: &mut [u8]) -> Result<LoadInfo> {
        let base_va = self.get_base_va();
        let va_size = self.get_va_size();
        if target.len() < va_size {
            log_then_return!(
                "load target ({:#x} bytes) is smaller than the loaded ELF size ({:#x} bytes)",
                target.len(),
                va_size
            );
        }
        for phdr in self.phdrs.iter().filter(|phdr| phdr.p_type == PT_LOAD) {
            let start_va = usize::try_from(phdr.p_vaddr.checked_sub(base_va).ok_or_else(|| {
                new_error!(
                    "PT_LOAD p_vaddr ({:#x}) is below base_va ({:#x})",
                    phdr.p_vaddr,
                    base_va
                )
            })?)
            .map_err(|_| new_error!("segment offset exceeds addressable range"))?;
            let payload_offset =
                usize::try_from(phdr.p_offset).map_err(|_| new_error!("p_offset too large"))?;
            let payload_len =
                usize::try_from(phdr.p_filesz).map_err(|_| new_error!("p_filesz too large"))?;
            let memsz =
                usize::try_from(phdr.p_memsz).map_err(|_| new_error!("p_memsz too large"))?;
            let file_end = start_va
                .checked_add(payload_len)
                .ok_or_else(|| new_error!("segment file region overflows"))?;
            let payload_src_end = payload_offset
                .checked_add(payload_len)
                .ok_or_else(|| new_error!("payload source range overflows"))?;
            let seg_end = start_va
                .checked_add(memsz)
                .ok_or_else(|| new_error!("segment memory region overflows"))?;
            target
                .get_mut(start_va..file_end)
                .ok_or_else(|| new_error!("segment file region out of bounds"))?
                .copy_from_slice(
                    self.payload
                        .get(payload_offset..payload_src_end)
                        .ok_or_else(|| new_error!("payload slice out of bounds"))?,
                );
            target
                .get_mut(file_end..seg_end)
                .ok_or_else(|| new_error!("segment zero-fill region out of bounds"))?
                .fill(0);
        }
        let get_addend = |name, r: &Reloc| {
            r.r_addend
                .ok_or_else(|| new_error!("{} missing addend", name))
        };
        for r in self.relocs.iter() {
            #[cfg(target_arch = "aarch64")]
            match r.r_type {
                R_AARCH64_RELATIVE => {
                    let addend = get_addend("R_AARCH64_RELATIVE", r)?;
                    apply_relative_relocation(
                        "R_AARCH64_RELATIVE",
                        r.r_offset,
                        addend,
                        base_va,
                        load_gva,
                        target,
                    )?;
                }
                R_AARCH64_NONE => {}
                _ => {
                    log_then_return!("unsupported aarch64 relocation {}", r.r_type);
                }
            }
            #[cfg(target_arch = "x86_64")]
            match r.r_type {
                R_X86_64_RELATIVE => {
                    let addend = get_addend("R_X86_64_RELATIVE", r)?;
                    apply_relative_relocation(
                        "R_X86_64_RELATIVE",
                        r.r_offset,
                        addend,
                        base_va,
                        load_gva,
                        target,
                    )?;
                }
                R_X86_64_NONE => {}
                _ => {
                    log_then_return!("unsupported x86_64 relocation {}", r.r_type);
                }
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(feature = "mem_profile")] {
                let va_size = self.get_va_size() as u64;
                let base_svma = self.get_base_va();
                Ok(LoadInfo {
                    info: Arc::new(UnwindInfo {
                        payload: self.payload,
                        load_addr: load_gva,
                        va_size,
                        base_svma,
                        shdrs: self.shdrs,
                    })
                })
            } else {
                Ok(LoadInfo {})
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const EHDR_SIZE: usize = 64;
    const PHDR_SIZE: usize = 56;
    const ENTRY_OFFSET: usize = 24;
    const PH_FLAGS_OFFSET: usize = 4;

    struct TestPh {
        p_offset: u64,
        p_vaddr: u64,
        p_filesz: u64,
        p_memsz: u64,
    }

    fn build_test_elf(phs: &[TestPh], file_len: usize) -> Vec<u8> {
        let mut v = Vec::new();
        // ELF header
        v.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        v.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
        v.extend_from_slice(&0x3eu16.to_le_bytes()); // e_machine = x86-64
        v.extend_from_slice(&1u32.to_le_bytes()); // e_version
        v.extend_from_slice(&0x1000u64.to_le_bytes()); // e_entry
        v.extend_from_slice(&(EHDR_SIZE as u64).to_le_bytes()); // e_phoff
        v.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
        v.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        v.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes()); // e_ehsize
        v.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
        v.extend_from_slice(&(phs.len() as u16).to_le_bytes()); // e_phnum
        v.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
        v.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
        v.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx
        // Program headers
        for p in phs {
            v.extend_from_slice(&PT_LOAD.to_le_bytes()); // p_type
            v.extend_from_slice(&(PF_R | PF_X).to_le_bytes());
            v.extend_from_slice(&p.p_offset.to_le_bytes());
            v.extend_from_slice(&p.p_vaddr.to_le_bytes());
            v.extend_from_slice(&p.p_vaddr.to_le_bytes()); // p_paddr
            v.extend_from_slice(&p.p_filesz.to_le_bytes());
            v.extend_from_slice(&p.p_memsz.to_le_bytes());
            v.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align
        }
        if v.len() < file_len {
            v.resize(file_len, 0);
        }
        v
    }

    /// Append a section table holding one SHT_NOTE section named
    /// `.note.hyperlight-features` with the given notes, to `elf`.
    fn add_features_section(mut elf: Vec<u8>, notes: &[(&str, u32, &[u8])]) -> Vec<u8> {
        let mut note_bytes = Vec::new();
        for (name, ty, desc) in notes {
            let name_z = [name.as_bytes(), &[0]].concat();
            note_bytes.extend_from_slice(&(name_z.len() as u32).to_le_bytes());
            note_bytes.extend_from_slice(&(desc.len() as u32).to_le_bytes());
            note_bytes.extend_from_slice(&ty.to_le_bytes());
            note_bytes.extend_from_slice(&name_z);
            note_bytes.resize(note_bytes.len().next_multiple_of(4), 0);
            note_bytes.extend_from_slice(desc);
            note_bytes.resize(note_bytes.len().next_multiple_of(4), 0);
        }
        let strtab = b"\0.shstrtab\0.note.hyperlight-features\0";
        let note_off = elf.len();
        elf.extend_from_slice(&note_bytes);
        let str_off = elf.len();
        elf.extend_from_slice(strtab);
        elf.resize(elf.len().next_multiple_of(8), 0);
        let sh_off = elf.len();
        let shdr = |name: u32, ty: u32, off: usize, size: usize, align: u64| {
            let mut h = Vec::new();
            h.extend_from_slice(&name.to_le_bytes());
            h.extend_from_slice(&ty.to_le_bytes());
            h.extend_from_slice(&0u64.to_le_bytes()); // flags
            h.extend_from_slice(&0u64.to_le_bytes()); // addr
            h.extend_from_slice(&(off as u64).to_le_bytes());
            h.extend_from_slice(&(size as u64).to_le_bytes());
            h.extend_from_slice(&0u32.to_le_bytes()); // link
            h.extend_from_slice(&0u32.to_le_bytes()); // info
            h.extend_from_slice(&align.to_le_bytes());
            h.extend_from_slice(&0u64.to_le_bytes()); // entsize
            h
        };
        elf.extend_from_slice(&[0u8; 64]);
        elf.extend_from_slice(&shdr(1, 3, str_off, strtab.len(), 1));
        elf.extend_from_slice(&shdr(11, 7, note_off, note_bytes.len(), 4));
        elf[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
        elf[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        elf[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        elf
    }

    pub(crate) fn elf_with_features(notes: &[(&str, u32, &[u8])]) -> Vec<u8> {
        let base = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        add_features_section(base, notes)
    }

    #[test]
    fn features_note_is_parsed_strictly() {
        use hyperlight_common::version_note::{
            FEATURE_SMP, GuestFeatures, HYPERLIGHT_FEATURES_NOTE_TYPE as T,
        };
        let f = GuestFeatures {
            features: FEATURE_SMP,
            cpu_maxcount: 4,
        };
        let desc = f.to_desc();

        let info = ElfInfo::new(elf_with_features(&[("Hyperlight", T, &desc)])).unwrap();
        assert_eq!(info.guest_features(), Some(f));

        // Wrong owner or type, then a valid one: only the first match counts,
        // others are skipped.
        let info = ElfInfo::new(elf_with_features(&[
            ("Other", T, &[0xff; 16]),
            ("Hyperlight", T + 1, &[0xff; 16]),
            ("Hyperlight", T, &desc),
        ]))
        .unwrap();
        assert_eq!(info.guest_features(), Some(f));

        // Truncated descriptor: no capability.
        let info = ElfInfo::new(elf_with_features(&[("Hyperlight", T, &desc[..15])])).unwrap();
        assert_eq!(info.guest_features(), None);

        // Note whose declared size runs past the section: no capability.
        let mut bad = elf_with_features(&[("Hyperlight", T, &desc)]);
        let hdr = [11u32.to_le_bytes(), 16u32.to_le_bytes()].concat();
        let pos = bad.windows(8).position(|w| w == hdr).unwrap() + 4;
        bad[pos..pos + 4].copy_from_slice(&0x7fff_fff0u32.to_le_bytes());
        assert_eq!(ElfInfo::new(bad).unwrap().guest_features(), None);

        // Descriptor fits in the file but not in its section.
        let mut cut = elf_with_features(&[("Hyperlight", T, &desc)]);
        let note_sh = cut.len() - 64;
        let size_at = note_sh + 32;
        cut[size_at..size_at + 8].copy_from_slice(&(12u64 + 12 + 8).to_le_bytes());
        assert_eq!(ElfInfo::new(cut).unwrap().guest_features(), None);

        // No section at all.
        let plain = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        assert_eq!(ElfInfo::new(plain).unwrap().guest_features(), None);
    }

    #[test]
    #[ignore = "requires the signed Stage 2a ELF and pinned policy bytes, no VM"]
    fn stepwait_link_preflight() {
        paired_link_preflight(
            "1821df4f2a8b7a7db846b1a2ddbcdf4fb70ea98ae7cf2864c01f669ed22734b8",
            [4157231, 4156880, 4084448, 4084086],
            0x272340,
            0x23a000,
        );
    }

    #[test]
    #[ignore = "requires signed native poolcycle ELF and pinned policy bytes, no VM"]
    fn poolcycle_link_preflight() {
        paired_link_preflight(
            "1ee91f64fe1fe04d3b7425e151f9a1521219ea2931bcea13ab6253631bf35cab",
            [4161327, 4160976, 4088368, 4088006],
            0x273380,
            0x23b000,
        );
    }

    fn paired_link_preflight(pin: &str, displacements: [i32; 4], exceptions: u64, boot: u64) {
        use sha2::{Digest, Sha256};
        let read = |name| std::fs::read(std::env::var_os(name).unwrap()).unwrap();
        let original = read("HL_PTBOOT_ELF");
        let policy = read("HL_PTBOOT_POLICY");
        assert_eq!(policy.len(), 568);
        assert_eq!(hex::encode(Sha256::digest(&policy)), pin);
        assert_eq!(&policy[..8], b"HLPTPOL1");
        assert_eq!(&policy[8..40], Sha256::digest(&original).as_slice());
        let word =
            |i: usize| u64::from_le_bytes(policy[40 + 8 * i..48 + 8 * i].try_into().unwrap());
        let elf = ElfInfo::new(original).unwrap();
        let base = elf.get_base_va();
        assert_eq!(base, word(1));
        let locator = base + word(2);
        assert_eq!(word(2), elf.get_va_size().next_multiple_of(4096) as u64);
        assert_eq!(elf.entrypoint_va(), base + word(5));
        let mut linked = Vec::new();
        for (i, disp) in displacements.into_iter().enumerate() {
            let rva = word(5 + 2 * i);
            let code = elf.profile_veneer(rva, word(6 + 2 * i)).unwrap();
            let offset = (locator - u64::try_from(disp).unwrap() - 7 - (base + rva)) as usize;
            assert_eq!(&code[offset..offset + 3], b"\x48\x8d\x3d");
            assert_eq!(&code[offset + 3..offset + 7], &disp.to_le_bytes());
            linked.push((rva as usize, code.to_vec()));
        }
        // AP1 stack, PAL exception-stack array and retired startup Halt stack from the matched link.
        assert!(elf.profile_stack_fits(word(19) - base, word(20)));
        assert_eq!(word(19) + word(20), word(21));
        assert!(elf.profile_stack_fits(exceptions - base, 0x180000));
        assert!(elf.profile_stack_fits(boot - base, 4096));
        let mut staged = vec![0; elf.get_va_size()];
        elf.load_at(base, &mut staged).unwrap();
        for (off, code) in linked {
            assert_eq!(&staged[off..off + code.len()], code);
        }
    }

    fn set_entry(elf: &mut [u8], entry: u64) {
        elf[ENTRY_OFFSET..ENTRY_OFFSET + size_of::<u64>()].copy_from_slice(&entry.to_le_bytes());
    }

    fn set_program_header_flags(elf: &mut [u8], index: usize, flags: u32) {
        let offset = EHDR_SIZE + index * PHDR_SIZE + PH_FLAGS_OFFSET;
        elf[offset..offset + size_of::<u32>()].copy_from_slice(&flags.to_le_bytes());
    }

    pub(crate) fn reservation_elf(envelope: &[u8]) -> Vec<u8> {
        let pages = [0u64, 4096, 8192].map(|off| TestPh {
            p_offset: off,
            p_vaddr: 4096 + off,
            p_filesz: 4096,
            p_memsz: 4096,
        });
        let mut elf = build_test_elf(&pages, 12288);
        set_program_header_flags(&mut elf, 1, 4);
        set_program_header_flags(&mut elf, 2, 6);
        elf[4096..4096 + envelope.len()].copy_from_slice(envelope);
        elf
    }

    #[test]
    fn profile_entries_exclude_page_padding_but_stacks_allow_bss() {
        use goblin::elf64::program_header::PF_W;

        let mut bytes = build_test_elf(
            &[
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x1000,
                    p_filesz: 64,
                    p_memsz: 96,
                },
                TestPh {
                    p_offset: 256,
                    p_vaddr: 0x3000,
                    p_filesz: 0,
                    p_memsz: 512,
                },
            ],
            256,
        );
        set_program_header_flags(&mut bytes, 1, PF_R | PF_W);
        let elf = ElfInfo::new(bytes).unwrap();
        assert_eq!(elf.profile_veneer(0, 4).unwrap(), b"\x7fELF");
        assert!(elf.profile_veneer(63, 2).is_err());
        assert!(elf.profile_veneer(0x2000, 1).is_err());
        assert!(elf.profile_stack_fits(0x2000, 512));
        assert!(!elf.profile_stack_fits(0x2001, 512));
        assert!(!elf.profile_stack_fits(0, 64));
    }

    #[test]
    fn valid_single_segment() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        let info = ElfInfo::new(elf).expect("valid ELF should parse");
        assert_eq!(info.get_base_va(), 0x1000);
        assert_eq!(info.get_va_size(), 0x1000);
    }

    #[test]
    fn unsorted_pt_load_segments_handled_correctly() {
        let elf = build_test_elf(
            &[
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x10000,
                    p_filesz: 0x40,
                    p_memsz: 0x1000,
                },
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x1000,
                    p_filesz: 0x40,
                    p_memsz: 0x1000,
                },
            ],
            0x1000,
        );
        let info = ElfInfo::new(elf).expect("unsorted segments should parse");
        assert_eq!(info.get_base_va(), 0x1000);
        // va_size = max(0x10000+0x1000, 0x1000+0x1000) - 0x1000 = 0x11000 - 0x1000 = 0x10000
        assert_eq!(info.get_va_size(), 0x10000);
    }

    #[test]
    fn smp_load_pages_preserve_gaps_and_permissions() {
        let make = |addr, flags| {
            let mut elf = build_test_elf(
                &[
                    TestPh {
                        p_offset: 0,
                        p_vaddr: 0x1000,
                        p_filesz: 0x40,
                        p_memsz: 0x100,
                    },
                    TestPh {
                        p_offset: 0,
                        p_vaddr: addr,
                        p_filesz: 0,
                        p_memsz: 1,
                    },
                ],
                0x1000,
            );
            set_program_header_flags(&mut elf, 1, flags);
            ElfInfo::new(elf).unwrap().smp_segments()
        };
        use goblin::elf64::program_header::PF_W;
        let ranges = make(0x4000, PF_R | PF_W).unwrap();
        assert_eq!(ranges[0].0, 0..0x1000);
        assert!(ranges[0].1.executable && !ranges[0].1.writable);
        assert_eq!(ranges[1].0, 0x3000..0x4000);
        assert!(ranges[1].1.writable && !ranges[1].1.executable);
        assert!(make(0x1fff, PF_R | PF_W).is_err());
        assert!(make(0x4000, PF_R | PF_W | PF_X).is_err());
    }

    #[test]
    fn reject_entrypoint_in_segment_gap() {
        let mut elf = build_test_elf(
            &[
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x1000,
                    p_filesz: 0x40,
                    p_memsz: 0x1000,
                },
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x3000,
                    p_filesz: 0x40,
                    p_memsz: 0x1000,
                },
            ],
            0x1000,
        );
        set_entry(&mut elf, 0x2000);

        assert!(ElfInfo::new(elf).is_err());
    }

    #[test]
    fn reject_entrypoint_in_non_executable_segment() {
        let mut elf = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        set_program_header_flags(&mut elf, 0, PF_R);

        assert!(ElfInfo::new(elf).is_err());
    }

    #[test]
    fn reject_p_offset_past_eof() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: 0x100000,
                p_vaddr: 0x1000,
                p_filesz: 0x10,
                p_memsz: 0x2000,
            }],
            0x1000,
        );
        assert!(
            ElfInfo::new(elf).is_err(),
            "should reject segment with p_offset past end of file"
        );
    }

    #[test]
    fn reject_p_filesz_greater_than_p_memsz() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x100,
                p_memsz: 0x10,
            }],
            0x1000,
        );
        assert!(
            ElfInfo::new(elf).is_err(),
            "should reject segment with p_filesz > p_memsz"
        );
    }

    #[test]
    fn reject_vaddr_memsz_overflow() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: u64::MAX - 0x100,
                p_filesz: 0x40,
                p_memsz: 0x200,
            }],
            0x1000,
        );
        assert!(
            ElfInfo::new(elf).is_err(),
            "should reject segment where p_vaddr + p_memsz overflows u64"
        );
    }

    #[test]
    fn reject_p_offset_p_filesz_overflow() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: u64::MAX - 0x10,
                p_vaddr: 0x1000,
                p_filesz: 0x20,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        assert!(
            ElfInfo::new(elf).is_err(),
            "should reject segment where p_offset + p_filesz overflows u64"
        );
    }

    #[test]
    fn reject_huge_memsz_exceeding_max_memory() {
        let elf = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x7fff_ffff_0000,
            }],
            0x1000,
        );
        assert!(
            ElfInfo::new(elf).is_err(),
            "should reject ELF whose loaded size exceeds MAX_MEMORY_SIZE"
        );
    }

    #[test]
    fn load_at_rejects_undersized_target() {
        let elf_bytes = build_test_elf(
            &[TestPh {
                p_offset: 0,
                p_vaddr: 0x1000,
                p_filesz: 0x40,
                p_memsz: 0x1000,
            }],
            0x1000,
        );
        let info = ElfInfo::new(elf_bytes.clone()).expect("should parse");
        let mut target = vec![0u8; 0x100];
        assert!(
            info.load_at(0x1000, &mut target).is_err(),
            "should reject target smaller than va_size"
        );
    }

    #[test]
    fn load_at_with_unsorted_segments() {
        let elf_bytes = build_test_elf(
            &[
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x2000,
                    p_filesz: 0x40,
                    p_memsz: 0x40,
                },
                TestPh {
                    p_offset: 0,
                    p_vaddr: 0x1000,
                    p_filesz: 0x40,
                    p_memsz: 0x40,
                },
            ],
            0x1000,
        );
        let info = ElfInfo::new(elf_bytes.clone()).expect("should parse");
        let va_size = info.get_va_size();
        // va_size = max(0x2000+0x40, 0x1000+0x40) - 0x1000 = 0x2040 - 0x1000 = 0x1040
        assert_eq!(va_size, 0x1040);
        let mut target = vec![0u8; va_size];
        info.load_at(0x1000, &mut target)
            .expect("load_at should succeed with unsorted segments");
    }

    #[test]
    fn relative_relocation_uses_link_base() {
        let mut target = [0u8; 16];

        apply_relative_relocation("R_RELATIVE", 0x1008, 0x1010, 0x1000, 0x3000, &mut target)
            .unwrap();

        assert_eq!(u64::from_le_bytes(target[8..].try_into().unwrap()), 0x3010);
    }

    #[test]
    fn relative_relocation_supports_negative_load_bias() {
        let mut target = [0u8; 8];

        apply_relative_relocation("R_RELATIVE", 0x1000, 0x1010, 0x1000, 0x800, &mut target)
            .unwrap();

        assert_eq!(u64::from_le_bytes(target), 0x810);
    }
}
