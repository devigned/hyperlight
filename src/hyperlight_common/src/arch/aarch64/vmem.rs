// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;

use crate::vmem::sealed::TableMovabilityBase;
use crate::vmem::{
    BasicMapping, CowMapping, MapRequest, MapResponse, Mapping, MappingKind, SpaceAwareMapping,
    SpaceId, SpaceReferenceMapping, TableOps, TableReadOps, UpdateParent, UpdateParentNone,
    UpdateParentTable, Void, bits, modify_ptes, write_entry_updating,
};

pub const PAGE_SIZE: usize = 4096;
pub const PAGE_TABLE_SIZE: usize = 4096;
pub const PAGE_PRESENT: u64 = 1; // AArch64: bit 0 is the "valid" bit
pub const PTE_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_F000; // bits [47:12]
pub type PageTableEntry = u64;
pub type VirtAddr = u64;
pub type PhysAddr = u64;

const VA_BITS: usize = 48;
pub const ATTR_INDEX_NORMAL: u8 = 0;
const SOFTWARE_USE_COW: u8 = 0b1;
const L1_BLOCK_RESERVED_MASK: u64 = 0x3ffe_f000; // Bits [29:17] and [15:12] on 1 GiB L1 block (bit 16 is nT)
const L2_BLOCK_RESERVED_MASK: u64 = 0x001e_f000; // Bits [20:17] and [15:12] on 2 MiB L2 block (bit 16 is nT)

const INVALID_KIND_MIN_BIT: u8 = 2;
const INVALID_KIND_MAX_BIT: u8 = 2;
const INVALID_KIND_ZERO_INIT: u8 = 0b1;
const INVALID_KIND_ZERO_INIT_PERM_READABLE_BIT: u8 = 8;
const INVALID_KIND_ZERO_INIT_PERM_WRITABLE_BIT: u8 = 9;
const INVALID_KIND_ZERO_INIT_PERM_EXECUTABLE_BIT: u8 = 10;

// Utility structures
impl<
    Op: TableOps<TableMovability = crate::vmem::MayMoveTable>,
    P: UpdateParent<Op, TableMoveInfo = Op::TableAddr>,
> UpdateParent<Op> for UpdateParentTable<Op, P>
{
    type TableMoveInfo = Op::TableAddr;
    type ChildType = UpdateParentTable<Op, Self>;
    fn update_parent(self, op: &Op, new_ptr: Op::TableAddr) {
        let pte = desc_for_table::<Op>(new_ptr);
        unsafe {
            write_entry_updating(op, self.parent, self.entry_ptr, pte);
        }
    }
    fn for_child_at_entry(self, entry_ptr: Op::TableAddr) -> Self::ChildType {
        Self::ChildType::new(self, entry_ptr)
    }
}
#[derive(Copy, Clone)]
pub(in crate::vmem) struct UpdateParentRoot {}
impl<Op: TableOps<TableMovability = crate::vmem::MayMoveTable>> UpdateParent<Op>
    for UpdateParentRoot
{
    type TableMoveInfo = Op::TableAddr;
    type ChildType = UpdateParentTable<Op, Self>;
    fn update_parent(self, op: &Op, new_ptr: Op::TableAddr) {
        unsafe {
            op.update_root(new_ptr);
        }
    }
    fn for_child_at_entry(self, entry_ptr: Op::TableAddr) -> Self::ChildType {
        Self::ChildType::new(self, entry_ptr)
    }
}
/// This trait is used to select appropriate implementations of
/// [`UpdateParent`] to be used, depending on whether a particular
/// implementation needs the ability to move tables.
pub(in crate::vmem) trait TableMovability<Op: TableReadOps + ?Sized, TableMoveInfo> {
    type RootUpdateParent: UpdateParent<Op, TableMoveInfo = TableMoveInfo>;
    fn root_update_parent() -> Self::RootUpdateParent;
}
impl<Op: TableOps<TableMovability = crate::vmem::MayMoveTable>> TableMovability<Op, Op::TableAddr>
    for crate::vmem::MayMoveTable
{
    type RootUpdateParent = UpdateParentRoot;
    fn root_update_parent() -> Self::RootUpdateParent {
        UpdateParentRoot {}
    }
}
impl<Op: TableReadOps> TableMovability<Op, Void> for crate::vmem::MayNotMoveTable {
    type RootUpdateParent = UpdateParentNone;
    fn root_update_parent() -> Self::RootUpdateParent {
        UpdateParentNone {}
    }
}

#[allow(clippy::identity_op)]
#[allow(clippy::precedence)]
fn desc_for_table<Op: TableOps>(table_addr: Op::TableAddr) -> u64 {
    Op::to_phys(table_addr) |
        // Don't set APTable[1:0] - we don't use hierarchical permissions
        // Don't set {U,P,}XNTable - we don't use hierarchical permissions
        // Don't set set Protected - we don't use FEAT_THE
        // We don't need to set AF on a table descriptor to avoid AF
        // faults. Since we don't enable FEAT_HAFT, there is no AF on
        // table descriptors, only on page descriptors.
        0b11 // table descriptor
}

// We do not currently use hugepage mappings in the guest, and so we
// do not need to worry about block descriptors at intermediate
// levels.

#[allow(clippy::identity_op)]
#[allow(clippy::precedence)]
fn desc_for_page(
    page_addr: u64,
    _readable: bool,
    writable: bool,
    executable: bool,
    software_use: u8,
    user_accessible: bool,
) -> u64 {
    // todo: make use of the Contiguous bit to reduce tlb pressure
    let xn = match (executable, user_accessible) {
        (true, true) => 0,
        (true, false) => 0b10,
        (false, _) => 0b11,
    };
    let ap = match (writable, user_accessible) {
        (true, true) => 0b01,
        (true, false) => 0b00,
        (false, true) => 0b11,
        (false, false) => 0b10,
    };
    page_addr |
        ((software_use as u64 & 0xf) << 55) |
        (xn << 53) |
        // we do not use hardware management of the dirty state
        // If we support hugepage block descriptors in the future, we
        // will need to support setting the nT bit here when the
        // hardware supports FEAT_BBM Level 1
        (0b1 << 11) | // always set nG for now, since multi-space
                      // support is not properly reflected in the
                      // mapping API.
        (0b1 << 10) | // we don't need AF tracking, so set it always
        (0b11 << 8) | // Inner Shareable
        (ap << 6) |
        ((ATTR_INDEX_NORMAL as u64) << 2) |
        0b11
}

#[allow(clippy::identity_op)]
#[allow(clippy::precedence)]
// Produces only page descriptors valid at Level 3; there is presently
// no support for block descriptors valid at earlier levels
unsafe fn map_page<
    Op: TableOps,
    P: UpdateParent<
            Op,
            TableMoveInfo = <Op::TableMovability as TableMovabilityBase<Op>>::TableMoveInfo,
        >,
>(
    op: &Op,
    mapping: &Mapping,
    r: MapResponse<Op, P>,
) {
    let presumed_base = mapping.phys_base + (r.vmin - mapping.virt_base);
    let desc = match &mapping.kind {
        MappingKind::Basic(bm) => desc_for_page(
            presumed_base,
            bm.readable,
            bm.writable,
            bm.executable,
            0,
            false,
        ),
        MappingKind::Cow(cm) => desc_for_page(
            presumed_base,
            cm.readable,
            false,
            cm.executable,
            SOFTWARE_USE_COW,
            false,
        ),
        // Device mappings are x86-64 only: leave the page unmapped.
        MappingKind::Unmapped | MappingKind::Mmio(_) => 0,
        MappingKind::ZeroInit(bm) => {
            let mut desc = (INVALID_KIND_ZERO_INIT as u64) << INVALID_KIND_MIN_BIT;
            if bm.readable {
                desc |= 1 << INVALID_KIND_ZERO_INIT_PERM_READABLE_BIT
            }
            if bm.writable {
                desc |= 1 << INVALID_KIND_ZERO_INIT_PERM_WRITABLE_BIT
            }
            if bm.executable {
                desc |= 1 << INVALID_KIND_ZERO_INIT_PERM_EXECUTABLE_BIT
            }
            desc
        }
    };
    unsafe {
        write_entry_updating(op, r.update_parent, r.entry_ptr, desc);
    }
}

enum FinalLevelDescriptorKind {
    Page,
}
enum EarlyLevelDescriptorKind {
    Block,
    Table,
}
fn final_level_descriptor_kind(desc: u64) -> Option<FinalLevelDescriptorKind> {
    if desc & 3 == 3 {
        Some(FinalLevelDescriptorKind::Page)
    } else {
        None
    }
}
fn early_level_descriptor_kind(desc: u64) -> Option<EarlyLevelDescriptorKind> {
    match desc & 0b11 {
        0b01 => Some(EarlyLevelDescriptorKind::Block),
        0b11 => Some(EarlyLevelDescriptorKind::Table),
        _ => None,
    }
}

unsafe fn next_level_table_if_present<Op: TableReadOps>(
    op: &Op,
    addr: Op::TableAddr,
) -> Option<Op::TableAddr> {
    let desc: u64 = unsafe { op.read_entry(addr) };
    if let Some(EarlyLevelDescriptorKind::Table) = early_level_descriptor_kind(desc) {
        Some(Op::from_phys(bits::<47, 12>(desc) << 12))
    } else {
        None
    }
}

#[inline(always)]
fn decode_leaf_kind(desc: u64) -> MappingKind {
    // The division of flags in the mapping structure does not perfectly
    // capture separate EL0 and EL1 instruction permissions. Mark a leaf
    // executable whenever PXN (bit 53) is clear.
    let executable = bits::<53, 53>(desc) == 0;
    let _user_accessible = bits::<6, 6>(desc) != 0; // AP[1]
    if bits::<58, 55>(desc) == SOFTWARE_USE_COW as u64 {
        MappingKind::Cow(CowMapping {
            readable: true,
            executable,
        })
    } else {
        MappingKind::Basic(BasicMapping {
            readable: true,
            writable: bits::<7, 7>(desc) == 0, // AP[2]
            executable,
        })
    }
}

unsafe fn read_final_level_descriptor<Op: TableReadOps, P: UpdateParent<Op>>(
    op: &Op,
    rq: &MapResponse<Op, P>,
) -> Option<Mapping> {
    let desc = unsafe { op.read_entry(rq.entry_ptr) };
    if let Some(FinalLevelDescriptorKind::Page) = final_level_descriptor_kind(desc) {
        let phys_addr = bits::<47, 12>(desc) << 12;
        // Don't sign-extend to canonicalise, because we
        // only uses addresses in the lower half right
        // now---VA_BITS does not include the bit that
        // selects between the ttbr0 and ttbr1 spaces.
        let virt_addr = rq.vmin;
        Some(Mapping {
            phys_base: phys_addr,
            virt_base: virt_addr,
            len: PAGE_SIZE as u64,
            kind: decode_leaf_kind(desc),
        })
    } else {
        let ik = bits::<INVALID_KIND_MAX_BIT, INVALID_KIND_MIN_BIT>(desc);
        match ik as u8 {
            INVALID_KIND_ZERO_INIT => Some(Mapping {
                phys_base: 0,
                virt_base: rq.vmin,
                len: PAGE_SIZE as u64,
                kind: MappingKind::ZeroInit(BasicMapping {
                    readable: desc & (1 << INVALID_KIND_ZERO_INIT_PERM_READABLE_BIT) != 0,
                    writable: desc & (1 << INVALID_KIND_ZERO_INIT_PERM_WRITABLE_BIT) != 0,
                    executable: desc & (1 << INVALID_KIND_ZERO_INIT_PERM_EXECUTABLE_BIT) != 0,
                }),
            }),
            _ => None, // do nothing - there is no mapping to record here
        }
    }
}

/// Page-mapping callback to allocate a next-level page table if necessary.
///
/// Should only be called on a [`MapResponse`] representing an entry
/// at level < 3, since it allocates a next-level table.
/// # Safety
/// This function modifies page table data structures, and should not be called concurrently
/// with any other operations that modify the page tables.
unsafe fn alloc_table_if_needed<
    Op: TableOps,
    P: UpdateParent<
            Op,
            TableMoveInfo = <Op::TableMovability as TableMovabilityBase<Op>>::TableMoveInfo,
        >,
>(
    op: &Op,
    x: MapResponse<Op, P>,
) -> MapRequest<Op, P::ChildType>
where
    P::ChildType: UpdateParent<Op>,
{
    let new_update_parent = x.update_parent.for_child_at_entry(x.entry_ptr);
    if let Some(table_base) = unsafe { next_level_table_if_present(op, x.entry_ptr) } {
        return MapRequest {
            table_base,
            vmin: x.vmin,
            len: x.len,
            update_parent: new_update_parent,
        };
    }
    // If we eventually support huge pages, we will need to check if
    // there was a Block descriptor here and follow the
    // break-before-make sequence.

    let page_addr = unsafe { op.alloc_table() };

    let pte = desc_for_table::<Op>(page_addr);
    unsafe {
        write_entry_updating(op, x.update_parent, x.entry_ptr, pte);
    };
    MapRequest {
        table_base: page_addr,
        vmin: x.vmin,
        len: x.len,
        update_parent: new_update_parent,
    }
}

unsafe fn require_table_exist<Op: TableReadOps, P: UpdateParent<Op>>(
    op: &Op,
    x: MapResponse<Op, P>,
) -> Option<MapRequest<Op, P::ChildType>>
where
    P::ChildType: UpdateParent<Op>,
{
    unsafe {
        next_level_table_if_present(op, x.entry_ptr).map(|table_base| MapRequest {
            table_base,
            vmin: x.vmin,
            len: x.len,
            update_parent: x.update_parent.for_child_at_entry(x.entry_ptr),
        })
    }
}

enum WalkNextLevelResponse<Op: TableReadOps, P: UpdateParent<Op>> {
    WalkNextLevel(MapResponse<Op, P>),
    AlreadySeen(SpaceReferenceMapping),
    Block(Mapping),
}

enum WalkNextLevelRequest<Op: TableReadOps, P: UpdateParent<Op>> {
    WalkNextLevel(MapRequest<Op, P>),
    AlreadySeen(SpaceReferenceMapping),
    Block(Mapping),
}
fn walk_check_request_seen<Op: TableReadOps, P: UpdateParent<Op>>(
    seen_pts: &Option<Rc<RefCell<BTreeMap<u64, SpaceReferenceMapping>>>>,
    space: SpaceId,
    depth: usize,
    rq: MapRequest<Op, P>,
) -> WalkNextLevelRequest<Op, P> {
    let Some(seen_pts) = seen_pts else {
        return WalkNextLevelRequest::WalkNextLevel(rq);
    };
    match seen_pts.borrow_mut().entry(Op::to_phys(rq.table_base)) {
        Entry::Vacant(ve) => {
            ve.insert(SpaceReferenceMapping {
                depth,
                space,
                our_va: 0,
                their_va: rq.vmin,
            });
            WalkNextLevelRequest::WalkNextLevel(rq)
        }
        Entry::Occupied(oe) => {
            let mut sm = *oe.get();
            if sm.depth != depth {
                // Sharing a page table at different levels like this
                // is not supported in the Hyperlight memory
                // model. Ignore the "sharing".
                WalkNextLevelRequest::WalkNextLevel(rq)
            } else {
                sm.our_va = rq.vmin;
                WalkNextLevelRequest::AlreadySeen(sm)
            }
        }
    }
}
fn walk_l0_table<Op: TableReadOps, P: UpdateParent<Op>>(
    op: &Op,
    x: WalkNextLevelResponse<Op, P>,
    space: SpaceId,
    seen_pts: &Option<Rc<RefCell<BTreeMap<u64, SpaceReferenceMapping>>>>,
) -> Option<WalkNextLevelRequest<Op, P::ChildType>>
where
    P::ChildType: UpdateParent<Op>,
{
    let rq = match x {
        WalkNextLevelResponse::WalkNextLevel(rq) => rq,
        WalkNextLevelResponse::AlreadySeen(sm) => {
            return Some(WalkNextLevelRequest::AlreadySeen(sm));
        }
        WalkNextLevelResponse::Block(m) => {
            return Some(WalkNextLevelRequest::Block(m));
        }
    };
    let next_base = unsafe { require_table_exist(op, rq)? };
    Some(walk_check_request_seen(seen_pts, space, 1, next_base))
}

fn walk_block_or_table<const LOW_BIT: u8, Op: TableReadOps, P: UpdateParent<Op>>(
    op: &Op,
    x: WalkNextLevelResponse<Op, P>,
    next_depth: usize,
    space: SpaceId,
    seen_pts: &Option<Rc<RefCell<BTreeMap<u64, SpaceReferenceMapping>>>>,
    reserved_mask: u64,
) -> Option<WalkNextLevelRequest<Op, P::ChildType>>
where
    P::ChildType: UpdateParent<Op>,
{
    let rq = match x {
        WalkNextLevelResponse::WalkNextLevel(rq) => rq,
        WalkNextLevelResponse::AlreadySeen(sm) => {
            return Some(WalkNextLevelRequest::AlreadySeen(sm));
        }
        WalkNextLevelResponse::Block(m) => {
            return Some(WalkNextLevelRequest::Block(m));
        }
    };
    let desc: u64 = unsafe { op.read_entry(rq.entry_ptr) };
    match early_level_descriptor_kind(desc)? {
        EarlyLevelDescriptorKind::Table => {
            let next_base = MapRequest {
                table_base: Op::from_phys(bits::<47, 12>(desc) << 12),
                vmin: rq.vmin,
                len: rq.len,
                update_parent: rq.update_parent.for_child_at_entry(rq.entry_ptr),
            };
            Some(walk_check_request_seen(
                seen_pts, space, next_depth, next_base,
            ))
        }
        EarlyLevelDescriptorKind::Block => {
            if (desc & reserved_mask) != 0 {
                return None;
            }
            let low_mask = (1u64 << LOW_BIT) - 1;
            let block_phys = desc & PTE_ADDR_MASK & !low_mask;
            let sub_off = rq.vmin & low_mask;
            Some(WalkNextLevelRequest::Block(Mapping {
                phys_base: block_phys + sub_off,
                virt_base: rq.vmin,
                len: rq.len,
                kind: decode_leaf_kind(desc),
            }))
        }
    }
}

enum DoWalkNextLevelIter<
    const HIGH_BIT: u8,
    const LOW_BIT: u8,
    Op: TableReadOps,
    P: UpdateParent<Op>,
> {
    Table(crate::vmem::ModifyPteIterator<HIGH_BIT, LOW_BIT, Op, P>),
    Single(Option<WalkNextLevelResponse<Op, P>>),
}

impl<const HIGH_BIT: u8, const LOW_BIT: u8, Op: TableReadOps, P: UpdateParent<Op>> Iterator
    for DoWalkNextLevelIter<HIGH_BIT, LOW_BIT, Op, P>
{
    type Item = WalkNextLevelResponse<Op, P>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Table(iter) => iter.next().map(WalkNextLevelResponse::WalkNextLevel),
            Self::Single(slot) => slot.take(),
        }
    }
}

fn do_walk_next_level<
    const HIGH_BIT: u8,
    const LOW_BIT: u8,
    Op: TableReadOps,
    P: UpdateParent<Op>,
>(
    x: WalkNextLevelRequest<Op, P>,
) -> DoWalkNextLevelIter<HIGH_BIT, LOW_BIT, Op, P> {
    match x {
        WalkNextLevelRequest::WalkNextLevel(rq) => {
            DoWalkNextLevelIter::Table(modify_ptes::<HIGH_BIT, LOW_BIT, Op, P>(rq))
        }
        WalkNextLevelRequest::AlreadySeen(sm) => {
            DoWalkNextLevelIter::Single(Some(WalkNextLevelResponse::AlreadySeen(sm)))
        }
        WalkNextLevelRequest::Block(m) => {
            DoWalkNextLevelIter::Single(Some(WalkNextLevelResponse::Block(m)))
        }
    }
}

/// # Safety
/// See `TableOps` documentation.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn map<Op: TableOps>(op: &Op, mapping: Mapping) {
    modify_ptes::<47, 39, Op, _>(MapRequest {
        table_base: op.root_table(),
        vmin: mapping.virt_base,
        len: mapping.len,
        update_parent: Op::TableMovability::root_update_parent(),
    })
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<38, 30, Op, _>)
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<29, 21, Op, _>)
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<20, 12, Op, _>)
    .map(|r| unsafe { map_page(op, &mapping, r) })
    .for_each(drop);
}

/// # Safety
/// See `TableOps` documentation.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn modify_mapping<Op: TableOps>(
    op: &Op,
    vmin: VirtAddr,
    len: u64,
    mut f: impl FnMut(VirtAddr, Mapping) -> MappingKind,
) {
    modify_ptes::<47, 39, Op, _>(MapRequest {
        table_base: op.root_table(),
        vmin,
        len,
        update_parent: Op::TableMovability::root_update_parent(),
    })
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<38, 30, Op, _>)
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<29, 21, Op, _>)
    .map(|r| unsafe { alloc_table_if_needed(op, r) })
    .flat_map(modify_ptes::<20, 12, Op, _>)
    .map(|r| unsafe {
        let mut mapping = read_final_level_descriptor(op, &r).unwrap_or(Mapping {
            phys_base: 0,
            virt_base: r.vmin,
            len: PAGE_SIZE as u64,
            kind: MappingKind::Unmapped,
        });
        mapping.kind = f(r.vmin, mapping);
        map_page(op, &mapping, r);
    })
    .for_each(drop);
}

/// # Safety
/// See `TableReadOps` documentation.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn virt_to_phys<'a, Op: TableReadOps + 'a>(
    op: impl core::convert::AsRef<Op> + Copy + 'a,
    address: u64,
    len: u64,
) -> impl Iterator<Item = Mapping> + 'a {
    let roots = core::iter::once(op.as_ref().root_table());
    unsafe {
        internal_walk_va_spaces(op, roots, false, address, len)
            .flat_map(|(_, mappings)| mappings)
            .filter_map(|saw| match saw {
                SpaceAwareMapping::ThisSpace(m) => Some(m),
                // this is guaranteed to never actually happen, both since
                // we only passed one root and since we passed do_dedup =
                // false
                SpaceAwareMapping::AnotherSpace(_) => None,
            })
            .flat_map(crate::vmem::expand_mapping_pages)
    }
}

#[allow(clippy::missing_safety_doc)]
unsafe fn internal_walk_va_spaces<'a, Op: TableReadOps + 'a>(
    op: impl core::convert::AsRef<Op> + Copy + 'a,
    roots: impl Iterator<Item = Op::TableAddr> + 'a,
    // todo - type magic could unify virt_to_phys and walk_va_spaces
    do_dedup: bool,
    address: u64,
    len: u64,
) -> impl Iterator<
    Item = (
        SpaceId,
        impl Iterator<Item = crate::vmem::SpaceAwareMapping>,
    ),
> + 'a {
    let (vmin, span_len) = crate::vmem::clamp_va_range::<VA_BITS>(address, len);
    let seen_pts: Option<Rc<RefCell<BTreeMap<u64, SpaceReferenceMapping>>>> = if do_dedup {
        Some(Rc::new(RefCell::new(BTreeMap::new())))
    } else {
        None
    };
    roots.into_iter().map(move |root| {
        let root_id = Op::to_phys(root);
        let root_req = walk_check_request_seen(
            &seen_pts,
            root_id,
            0,
            MapRequest {
                table_base: root,
                vmin,
                len: span_len,
                update_parent: UpdateParentNone {},
            },
        );
        let seen_pts_1 = seen_pts.clone();
        let seen_pts_2 = seen_pts.clone();
        let seen_pts_3 = seen_pts.clone();
        let iter = do_walk_next_level::<47, 39, Op, _>(root_req)
            .filter_map(move |r| walk_l0_table(op.as_ref(), r, root_id, &seen_pts_1))
            .flat_map(do_walk_next_level::<38, 30, Op, _>)
            .filter_map(move |r| {
                walk_block_or_table::<30, Op, _>(
                    op.as_ref(),
                    r,
                    2,
                    root_id,
                    &seen_pts_2,
                    L1_BLOCK_RESERVED_MASK,
                )
            })
            .flat_map(do_walk_next_level::<29, 21, Op, _>)
            .filter_map(move |r| {
                walk_block_or_table::<21, Op, _>(
                    op.as_ref(),
                    r,
                    3,
                    root_id,
                    &seen_pts_3,
                    L2_BLOCK_RESERVED_MASK,
                )
            })
            .flat_map(do_walk_next_level::<20, 12, Op, _>)
            .filter_map(move |r| match r {
                WalkNextLevelResponse::AlreadySeen(sm) => Some(SpaceAwareMapping::AnotherSpace(sm)),
                WalkNextLevelResponse::Block(m) => Some(SpaceAwareMapping::ThisSpace(m)),
                WalkNextLevelResponse::WalkNextLevel(rq) => unsafe {
                    read_final_level_descriptor(op.as_ref(), &rq).map(SpaceAwareMapping::ThisSpace)
                },
            });
        (root_id, iter)
    })
}

#[allow(clippy::missing_safety_doc)]
pub unsafe fn walk_va_spaces<Op: TableReadOps>(
    op: impl core::convert::AsRef<Op> + Copy,
    roots: &[Op::TableAddr],
    address: u64,
    len: u64,
) -> Vec<(SpaceId, Vec<crate::vmem::SpaceAwareMapping>)> {
    unsafe {
        internal_walk_va_spaces(&op, roots.iter().cloned(), true, address, len)
            .map(|(id, mappings)| {
                let mut collected = Vec::new();
                for mapping in mappings {
                    crate::vmem::push_space_mapping(&mut collected, mapping);
                }
                (id, collected)
            })
            .collect::<Vec<_>>()
    }
}

/// Stub — see [`crate::vmem::space_aware_map`].
#[allow(clippy::missing_safety_doc)]
pub unsafe fn space_aware_map<Op: TableOps>(
    _op: &Op,
    _ref_map: crate::vmem::SpaceReferenceMapping,
    _built_roots: &::alloc::collections::BTreeMap<crate::vmem::SpaceId, Op::TableAddr>,
) {
    // in practice, we never construct page tables that would result
    // in reaching this right now. todo: implement this properly
    debug_assert!(false, "space_aware_map is not yet supported on aarch64");
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    use super::*;
    use crate::vmem::{
        BasicMapping, MapRequest, Mapping, MappingKind, MayNotMoveTable,
        PAGE_TABLE_ENTRIES_PER_TABLE, TableOps, TableReadOps, UpdateParentNone, Void, bits,
        modify_ptes,
    };

    const AP_READ_ONLY: u64 = 1 << 7;
    const XN_EL0_BIT: u64 = 1 << 53;

    /// A mock TableOps implementation that stores page tables in
    /// memory, so the mapping code can be tested without hardware
    /// page tables.
    struct MockTableOps {
        tables: RefCell<Vec<[u64; PAGE_TABLE_ENTRIES_PER_TABLE]>>,
    }

    impl core::convert::AsRef<MockTableOps> for MockTableOps {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    impl MockTableOps {
        fn new() -> Self {
            Self {
                tables: RefCell::new(vec![[0u64; PAGE_TABLE_ENTRIES_PER_TABLE]]),
            }
        }

        fn table_count(&self) -> usize {
            self.tables.borrow().len()
        }

        fn get_entry(&self, table_idx: usize, entry_idx: usize) -> u64 {
            self.tables.borrow()[table_idx][entry_idx]
        }

        fn leaf_entry(&self, virt_base: u64) -> u64 {
            let l3_index = bits::<20, 12>(virt_base) as usize;
            self.get_entry(3, l3_index)
        }
    }

    impl TableReadOps for MockTableOps {
        type TableAddr = (usize, usize);

        fn entry_addr(addr: Self::TableAddr, entry_offset: u64) -> Self::TableAddr {
            let phys = Self::to_phys(addr) + entry_offset;
            Self::from_phys(phys)
        }

        unsafe fn read_entry(&self, addr: Self::TableAddr) -> u64 {
            self.tables.borrow()[addr.0][addr.1]
        }

        fn to_phys(addr: Self::TableAddr) -> PhysAddr {
            (addr.0 as u64 * PAGE_TABLE_SIZE as u64) + (addr.1 as u64 * 8)
        }

        fn from_phys(addr: PhysAddr) -> Self::TableAddr {
            let table_idx = (addr / PAGE_TABLE_SIZE as u64) as usize;
            let entry_idx = ((addr % PAGE_TABLE_SIZE as u64) / 8) as usize;
            (table_idx, entry_idx)
        }

        fn root_table(&self) -> Self::TableAddr {
            (0, 0)
        }
    }

    impl TableOps for MockTableOps {
        type TableMovability = MayNotMoveTable;

        unsafe fn alloc_table(&self) -> Self::TableAddr {
            let mut tables = self.tables.borrow_mut();
            let idx = tables.len();
            tables.push([0u64; PAGE_TABLE_ENTRIES_PER_TABLE]);
            (idx, 0)
        }

        unsafe fn write_entry(&self, addr: Self::TableAddr, entry: u64) -> Option<Void> {
            self.tables.borrow_mut()[addr.0][addr.1] = entry;
            None
        }

        unsafe fn update_root(&self, impossible: Void) {
            match impossible {}
        }
    }

    fn basic_mapping(phys_base: u64, virt_base: u64, len: u64) -> Mapping {
        Mapping {
            phys_base,
            virt_base,
            len,
            kind: MappingKind::Basic(BasicMapping {
                readable: true,
                writable: true,
                executable: false,
            }),
        }
    }

    #[test]
    fn test_map_single_page() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64)) };

        assert_eq!(ops.table_count(), 4);

        let root_entry = ops.get_entry(0, 0);
        assert_ne!(root_entry & PAGE_PRESENT, 0);
        assert_eq!(root_entry & 0b11, 0b11, "root entry must be a table");

        let pte = ops.leaf_entry(0x1000);
        assert_ne!(pte & PAGE_PRESENT, 0);
        assert_eq!(pte & PTE_ADDR_MASK, 0x8000);
        assert_eq!(pte & AP_READ_ONLY, 0, "page should be writable");
        assert_ne!(pte & XN_EL0_BIT, 0, "page should not be executable");
        assert_ne!(pte & (1 << 10), 0, "AF should be set");
    }

    #[test]
    fn test_map_executable_read_only_page() {
        let ops = MockTableOps::new();
        let mapping = Mapping {
            phys_base: 0x8000,
            virt_base: 0x2000,
            len: PAGE_SIZE as u64,
            kind: MappingKind::Basic(BasicMapping {
                readable: true,
                writable: false,
                executable: true,
            }),
        };
        unsafe { map(&ops, mapping) };

        let pte = ops.leaf_entry(0x2000);
        assert_eq!(pte & PTE_ADDR_MASK, 0x8000);
        assert_ne!(pte & AP_READ_ONLY, 0, "page should be read-only");
        assert_eq!(pte & XN_EL0_BIT, 0, "page should be executable");
    }

    #[test]
    fn test_map_multiple_pages() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x80000, 0x10000, 4 * PAGE_SIZE as u64)) };

        for i in 0..4 {
            let virt = 0x10000 + i * PAGE_SIZE as u64;
            let phys = 0x80000 + i * PAGE_SIZE as u64;
            let pte = ops.leaf_entry(virt);
            assert_ne!(pte & PAGE_PRESENT, 0, "page {i} should be present");
            assert_eq!(pte & PTE_ADDR_MASK, phys, "page {i} phys address");
        }
    }

    #[test]
    fn test_map_spans_multiple_page_tables() {
        let ops = MockTableOps::new();
        unsafe {
            map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64));
            map(&ops, basic_mapping(0x9000, 0x20_0000, PAGE_SIZE as u64));
        }

        assert_eq!(ops.table_count(), 5, "a second level-3 table is allocated");

        let first = unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.unwrap();
        let second = unsafe { virt_to_phys(&ops, 0x20_0000, 1).next() }.unwrap();
        assert_eq!((first.virt_base, first.phys_base), (0x1000, 0x8000));
        assert_eq!((second.virt_base, second.phys_base), (0x20_0000, 0x9000));
    }

    #[test]
    fn test_map_reuses_existing_tables() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64)) };
        let tables_after_first = ops.table_count();

        unsafe { map(&ops, basic_mapping(0x9000, 0x5000, PAGE_SIZE as u64)) };

        assert_eq!(ops.table_count(), tables_after_first);
        assert_eq!(ops.leaf_entry(0x1000) & PTE_ADDR_MASK, 0x8000);
        assert_eq!(ops.leaf_entry(0x5000) & PTE_ADDR_MASK, 0x9000);
    }

    #[test]
    fn test_map_cow_page() {
        let ops = MockTableOps::new();
        let mapping = Mapping {
            phys_base: 0x8000,
            virt_base: 0x3000,
            len: PAGE_SIZE as u64,
            kind: MappingKind::Cow(CowMapping {
                readable: true,
                executable: false,
            }),
        };
        unsafe { map(&ops, mapping) };

        let pte = ops.leaf_entry(0x3000);
        assert_eq!(bits::<58, 55>(pte), SOFTWARE_USE_COW as u64);
        assert_ne!(pte & AP_READ_ONLY, 0, "COW pages are read-only");
    }

    #[test]
    fn test_map_zero_init_page() {
        let ops = MockTableOps::new();
        let kind = MappingKind::ZeroInit(BasicMapping {
            readable: true,
            writable: true,
            executable: true,
        });
        unsafe {
            map(
                &ops,
                Mapping {
                    phys_base: 0,
                    virt_base: 0x4000,
                    len: PAGE_SIZE as u64,
                    kind,
                },
            )
        };

        let pte = ops.leaf_entry(0x4000);
        assert_eq!(pte & PAGE_PRESENT, 0, "zero-init pages are not present");
        assert_eq!(
            bits::<INVALID_KIND_MAX_BIT, INVALID_KIND_MIN_BIT>(pte),
            INVALID_KIND_ZERO_INIT as u64
        );

        let mappings = unsafe { virt_to_phys(&ops, 0x4000, 1).collect::<Vec<_>>() };
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].kind, kind);
    }

    #[test]
    fn test_virt_to_phys_mapped_address() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64)) };

        let mapping = unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.unwrap();
        assert_eq!(mapping.phys_base, 0x8000);
        assert_eq!(mapping.virt_base, 0x1000);
        assert_eq!(mapping.len, PAGE_SIZE as u64);
    }

    #[test]
    fn test_virt_to_phys_unaligned_address() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64)) };

        let mapping = unsafe { virt_to_phys(&ops, 0x1234, 1).next() }.unwrap();
        assert_eq!(mapping.phys_base, 0x8000);
    }

    #[test]
    fn test_virt_to_phys_spanning_pages() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x8000, 0x1000, 3 * PAGE_SIZE as u64)) };

        let mappings = unsafe { virt_to_phys(&ops, 0x1F00, 0x300).collect::<Vec<_>>() };
        assert_eq!(mappings.len(), 2);
        assert_eq!(mappings[0].phys_base, 0x8000);
        assert_eq!(mappings[1].phys_base, 0x9000);

        let mappings =
            unsafe { virt_to_phys(&ops, 0x1234, 2 * PAGE_SIZE as u64 + 0x10).collect::<Vec<_>>() };
        assert_eq!(mappings.len(), 3);
        assert_eq!(mappings[2].phys_base, 0xA000);
    }

    #[test]
    fn test_virt_to_phys_perms() {
        for kind in [
            MappingKind::Basic(BasicMapping {
                readable: true,
                writable: false,
                executable: false,
            }),
            MappingKind::Basic(BasicMapping {
                readable: true,
                writable: false,
                executable: true,
            }),
            MappingKind::Basic(BasicMapping {
                readable: true,
                writable: true,
                executable: false,
            }),
            MappingKind::Basic(BasicMapping {
                readable: true,
                writable: true,
                executable: true,
            }),
            MappingKind::Cow(CowMapping {
                readable: true,
                executable: false,
            }),
            MappingKind::Cow(CowMapping {
                readable: true,
                executable: true,
            }),
        ] {
            let ops = MockTableOps::new();
            let mapping = Mapping {
                phys_base: 0x1000,
                virt_base: 0x1000,
                len: PAGE_SIZE as u64,
                kind,
            };
            unsafe { map(&ops, mapping) };
            let read_back = unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.unwrap();
            assert_eq!(read_back.kind, kind);
        }
    }

    #[test]
    fn test_virt_to_phys_unmapped_address() {
        let ops = MockTableOps::new();
        assert!(unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.is_none());
    }

    #[test]
    fn test_virt_to_phys_partially_mapped() {
        let ops = MockTableOps::new();
        unsafe {
            map(&ops, basic_mapping(0x8000, 0x1000, PAGE_SIZE as u64));
            map(&ops, basic_mapping(0xA000, 0x3000, PAGE_SIZE as u64));
        }

        let mappings =
            unsafe { virt_to_phys(&ops, 0x1000, 4 * PAGE_SIZE as u64).collect::<Vec<_>>() };
        assert_eq!(mappings.len(), 2);
        assert_eq!(
            (mappings[0].virt_base, mappings[0].phys_base),
            (0x1000, 0x8000)
        );
        assert_eq!(
            (mappings[1].virt_base, mappings[1].phys_base),
            (0x3000, 0xA000)
        );
    }

    #[test]
    fn test_modify_mapping_downgrades_page() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x1000, 0x1000, PAGE_SIZE as u64)) };
        assert_eq!(ops.leaf_entry(0x1000) & AP_READ_ONLY, 0);

        unsafe {
            modify_mapping(&ops, 0x1000, PAGE_SIZE as u64, |_, mapping| {
                match mapping.kind {
                    MappingKind::Basic(_) => MappingKind::Basic(BasicMapping {
                        readable: true,
                        writable: false,
                        executable: false,
                    }),
                    other => other,
                }
            })
        };

        let pte = ops.leaf_entry(0x1000);
        assert_ne!(pte & AP_READ_ONLY, 0, "page should now be read-only");
        assert_eq!(pte & PTE_ADDR_MASK, 0x1000, "phys address should be kept");
    }

    #[test]
    fn test_modify_mapping_unmaps_page() {
        let ops = MockTableOps::new();
        unsafe { map(&ops, basic_mapping(0x1000, 0x1000, PAGE_SIZE as u64)) };

        unsafe { modify_mapping(&ops, 0x1000, PAGE_SIZE as u64, |_, _| MappingKind::Unmapped) };

        assert_eq!(ops.leaf_entry(0x1000), 0);
        assert!(unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.is_none());
    }

    #[test]
    fn test_modify_ptes_single_page() {
        let ops = MockTableOps::new();
        let request = MapRequest {
            table_base: ops.root_table(),
            vmin: 0x1000,
            len: PAGE_SIZE as u64,
            update_parent: UpdateParentNone {},
        };

        let responses: Vec<_> = modify_ptes::<20, 12, MockTableOps, _>(request).collect();
        assert_eq!(responses.len(), 1);
        assert_eq!(responses[0].vmin, 0x1000);
        assert_eq!(responses[0].len, PAGE_SIZE as u64);
    }

    #[test]
    fn test_modify_ptes_unaligned_start() {
        let ops = MockTableOps::new();
        let request = MapRequest {
            table_base: ops.root_table(),
            vmin: 0x1800,
            len: 0x1000,
            update_parent: UpdateParentNone {},
        };

        let responses: Vec<_> = modify_ptes::<20, 12, MockTableOps, _>(request).collect();
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0].vmin, 0x1800);
        assert_eq!(responses[0].len, 0x800);
        assert_eq!(responses[1].vmin, 0x2000);
    }

    #[test]
    fn test_modify_ptes_zero_length() {
        let ops = MockTableOps::new();
        let request = MapRequest {
            table_base: ops.root_table(),
            vmin: 0x1000,
            len: 0,
            update_parent: UpdateParentNone {},
        };

        assert_eq!(modify_ptes::<20, 12, MockTableOps, _>(request).count(), 0);
    }

    #[test]
    fn test_entry_addr_from_table_base() {
        assert_eq!(MockTableOps::entry_addr((2, 0), 40), (2, 5));
    }

    #[test]
    fn test_to_phys_from_phys_roundtrip() {
        let addr = (3, 42);
        assert_eq!(MockTableOps::from_phys(MockTableOps::to_phys(addr)), addr);
    }

    // ==================== 2 MiB & 1 GiB Block descriptor tests ====================

    fn encode_block_desc(phys_base: u64, kind: MappingKind, extra_bits: u64) -> u64 {
        let (writable, executable, sw) = match kind {
            MappingKind::Basic(bm) => (bm.writable, bm.executable, 0u8),
            MappingKind::Cow(cm) => (false, cm.executable, SOFTWARE_USE_COW),
            MappingKind::Unmapped | MappingKind::Mmio(_) | MappingKind::ZeroInit(_) => {
                return 0;
            }
        };
        let page = desc_for_page(phys_base, true, writable, executable, sw, false);
        // Convert L3 page descriptor (`0b11`) into L1/L2 block descriptor (`0b01`).
        (page & !0b11) | 0b01 | extra_bits
    }

    fn install_l2_2m_block(
        ops: &MockTableOps,
        virt_base: u64,
        phys_base: u64,
        kind: MappingKind,
        extra_bits: u64,
    ) {
        assert_eq!(virt_base & ((1u64 << 21) - 1), 0);
        assert_eq!(phys_base & ((1u64 << 21) - 1), 0);
        let l0_entry = MockTableOps::entry_addr(ops.root_table(), bits::<47, 39>(virt_base) * 8);
        let l1 = unsafe {
            alloc_table_if_needed(
                ops,
                MapResponse {
                    entry_ptr: l0_entry,
                    vmin: virt_base,
                    len: 1 << 21,
                    update_parent: UpdateParentNone {},
                },
            )
        }
        .table_base;
        let l1_entry = MockTableOps::entry_addr(l1, bits::<38, 30>(virt_base) * 8);
        let l2 = unsafe {
            alloc_table_if_needed(
                ops,
                MapResponse {
                    entry_ptr: l1_entry,
                    vmin: virt_base,
                    len: 1 << 21,
                    update_parent: UpdateParentNone {},
                },
            )
        }
        .table_base;
        let l2_entry = MockTableOps::entry_addr(l2, bits::<29, 21>(virt_base) * 8);
        unsafe { ops.write_entry(l2_entry, encode_block_desc(phys_base, kind, extra_bits)) };
    }

    fn install_l1_1g_block(
        ops: &MockTableOps,
        virt_base: u64,
        phys_base: u64,
        kind: MappingKind,
        extra_bits: u64,
    ) {
        assert_eq!(virt_base & ((1u64 << 30) - 1), 0);
        assert_eq!(phys_base & ((1u64 << 30) - 1), 0);
        let l0_entry = MockTableOps::entry_addr(ops.root_table(), bits::<47, 39>(virt_base) * 8);
        let l1 = unsafe {
            alloc_table_if_needed(
                ops,
                MapResponse {
                    entry_ptr: l0_entry,
                    vmin: virt_base,
                    len: 1 << 30,
                    update_parent: UpdateParentNone {},
                },
            )
        }
        .table_base;
        let l1_entry = MockTableOps::entry_addr(l1, bits::<38, 30>(virt_base) * 8);
        unsafe { ops.write_entry(l1_entry, encode_block_desc(phys_base, kind, extra_bits)) };
    }

    #[test]
    fn test_block_descriptors_2m_and_1g_walk_dedup_and_virt_to_phys() {
        let ops = MockTableOps::new();
        let rx = MappingKind::Basic(BasicMapping {
            readable: true,
            writable: false,
            executable: true,
        });
        let cow = MappingKind::Cow(CowMapping {
            readable: true,
            executable: true,
        });

        // 4 KiB lead + 2 MiB L2 block (with `nT` bit 16 set!) + 4 KiB tail + 2 MiB CoW + 1 GiB L1 block.
        unsafe {
            map(
                &ops,
                Mapping {
                    phys_base: 0x0fff_f000,
                    virt_base: 0x001f_f000,
                    len: PAGE_SIZE as u64,
                    kind: rx,
                },
            );
        }
        install_l2_2m_block(&ops, 0x0020_0000, 0x1000_0000, rx, 1u64 << 16);
        unsafe {
            map(
                &ops,
                Mapping {
                    phys_base: 0x1020_0000,
                    virt_base: 0x0040_0000,
                    len: PAGE_SIZE as u64,
                    kind: rx,
                },
            );
        }
        install_l2_2m_block(&ops, 0x0060_0000, 0x2000_0000, cow, 0);
        install_l1_1g_block(&ops, 0x4000_0000, 0x8000_0000, rx, 1u64 << 16);

        // Second L0 root sharing L1 table (entry 0) with root 0.
        let root2 = unsafe { ops.alloc_table() };
        let l0_e0 = ops.get_entry(0, 0);
        unsafe { ops.write_entry(root2, l0_e0) };

        let walked = unsafe { walk_va_spaces(&ops, &[ops.root_table(), root2], 0, 0x8000_0000) };
        assert_eq!(walked.len(), 2);
        assert_eq!(walked[0].1.len(), 3);
        let SpaceAwareMapping::ThisSpace(m0) = walked[0].1[0] else {
            panic!("expected ThisSpace");
        };
        assert_eq!(
            (m0.virt_base, m0.phys_base, m0.len, m0.kind),
            (0x001f_f000, 0x0fff_f000, 0x20_2000, rx)
        );
        let SpaceAwareMapping::ThisSpace(m1) = walked[0].1[1] else {
            panic!("expected ThisSpace");
        };
        assert_eq!(
            (m1.virt_base, m1.phys_base, m1.len, m1.kind),
            (0x0060_0000, 0x2000_0000, 0x20_0000, cow)
        );
        let SpaceAwareMapping::ThisSpace(m2) = walked[0].1[2] else {
            panic!("expected ThisSpace");
        };
        assert_eq!(
            (m2.virt_base, m2.phys_base, m2.len, m2.kind),
            (0x4000_0000, 0x8000_0000, 0x4000_0000, rx)
        );
        assert!(matches!(walked[1].1[0], SpaceAwareMapping::AnotherSpace(_)));

        // Point query at non-zero page offset inside 2 MiB and 1 GiB blocks.
        let pt_2m = unsafe { virt_to_phys(&ops, 0x0021_7abc, 1).collect::<Vec<_>>() };
        assert_eq!(pt_2m.len(), 1);
        assert_eq!(pt_2m[0].virt_base, 0x0021_7000);
        assert_eq!(pt_2m[0].phys_base, 0x1001_7000);
        assert_eq!(pt_2m[0].len, PAGE_SIZE as u64);
        assert_eq!(pt_2m[0].kind, rx);

        let pt_1g = unsafe { virt_to_phys(&ops, 0x5234_5678, PAGE_SIZE as u64).next() }.unwrap();
        assert_eq!(pt_1g.virt_base, 0x5234_5000);
        assert_eq!(pt_1g.phys_base, 0x8000_0000 + 0x1234_5000);
        assert_eq!(pt_1g.len, PAGE_SIZE as u64);
        assert_eq!(pt_1g.kind, rx);
    }

    #[test]
    fn test_reserved_bits_and_l0_block_rejected() {
        let kind = MappingKind::Basic(BasicMapping {
            readable: true,
            writable: true,
            executable: false,
        });

        // L2 2 MiB block: bits [20:17] and [15:12] (`0x001e_f000`) must be rejected; `nT` (bit 16) allowed.
        for bit in (12..=15).chain(17..=20) {
            let ops = MockTableOps::new();
            install_l2_2m_block(&ops, 0x0020_0000, 0x1000_0000, kind, 1u64 << bit);
            assert!(
                unsafe { virt_to_phys(&ops, 0x0020_0000, 0x20_0000).next() }.is_none(),
                "L2 block reserved bit {bit} should be rejected"
            );
            let walked = unsafe { walk_va_spaces(&ops, &[ops.root_table()], 0, 0x0060_0000) };
            assert!(walked[0].1.is_empty());
        }

        // L1 1 GiB block: bits [29:17] and [15:12] (`0x3ffe_f000`) must be rejected; `nT` (bit 16) allowed.
        for bit in (12..=15).chain(17..=29) {
            let ops = MockTableOps::new();
            install_l1_1g_block(&ops, 0x4000_0000, 0x8000_0000, kind, 1u64 << bit);
            assert!(
                unsafe { virt_to_phys(&ops, 0x4000_0000, PAGE_SIZE as u64).next() }.is_none(),
                "L1 block reserved bit {bit} should be rejected"
            );
            let walked =
                unsafe { walk_va_spaces(&ops, &[ops.root_table()], 0x4000_0000, 0x4000_0000) };
            assert!(walked[0].1.is_empty());
        }

        // L0 block descriptor (`0b01`) is architecturally invalid with 4 KiB granule.
        let ops = MockTableOps::new();
        ops.tables.borrow_mut()[0][0] = encode_block_desc(0x8000_0000, kind, 0);
        assert!(unsafe { virt_to_phys(&ops, 0x1000, 1).next() }.is_none());
        let walked = unsafe { walk_va_spaces(&ops, &[ops.root_table()], 0, 0x10_0000) };
        assert!(walked[0].1.is_empty());
    }

    #[test]
    fn prop_walk_va_spaces_and_virt_to_phys_equivalence_across_mixed_blocks() {
        fn decode_slot_kind(code: u8) -> Option<MappingKind> {
            match code % 5 {
                0 => None,
                1 => Some(MappingKind::Basic(BasicMapping {
                    readable: true,
                    writable: false,
                    executable: true,
                })),
                2 => Some(MappingKind::Basic(BasicMapping {
                    readable: true,
                    writable: true,
                    executable: false,
                })),
                3 => Some(MappingKind::Cow(CowMapping {
                    readable: true,
                    executable: false,
                })),
                _ => Some(MappingKind::Cow(CowMapping {
                    readable: true,
                    executable: true,
                })),
            }
        }

        fn check(slots: Vec<u8>, use_1g: bool, q_start: u32, q_len: u32) -> bool {
            let ops = MockTableOps::new();
            for slot_idx in 0..4usize {
                let b = slots.get(slot_idx).copied().unwrap_or(0);
                let slot_va = (slot_idx as u64) << 21;
                let slot_pa = 0x1000_0000 + ((slot_idx as u64) << 21);
                if b & 0x80 != 0 {
                    if let Some(kind) = decode_slot_kind(b & 0x7f) {
                        let nt = if b & 0x40 != 0 { 1u64 << 16 } else { 0 };
                        install_l2_2m_block(&ops, slot_va, slot_pa, kind, nt);
                    }
                } else {
                    for p in [0usize, 1, 2, 255, 256, 510, 511] {
                        let pb = slots
                            .get(4 + slot_idx * 7 + p % 7)
                            .copied()
                            .unwrap_or(b.wrapping_add(p as u8));
                        if let Some(kind) = decode_slot_kind(pb) {
                            let off = (p as u64) * PAGE_SIZE as u64;
                            unsafe {
                                map(
                                    &ops,
                                    Mapping {
                                        phys_base: slot_pa + off,
                                        virt_base: slot_va + off,
                                        len: PAGE_SIZE as u64,
                                        kind,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            if use_1g {
                install_l1_1g_block(
                    &ops,
                    0x4000_0000,
                    0x8000_0000,
                    MappingKind::Basic(BasicMapping {
                        readable: true,
                        writable: false,
                        executable: true,
                    }),
                    0,
                );
            }

            let base_va = if use_1g && (q_start & 1 == 1) {
                0x4000_0000u64 + (u64::from(q_start) % 0x0040_0000)
            } else {
                u64::from(q_start) % 0x0088_0000
            };
            let len = u64::from(q_len) % 0x0048_0000;

            let v2p: Vec<Mapping> = unsafe { virt_to_phys(&ops, base_va, len).collect() };
            if v2p.iter().any(|m| m.len != PAGE_SIZE as u64) {
                return false;
            }

            let walked = unsafe { walk_va_spaces(&ops, &[ops.root_table()], base_va, len) };
            let expanded_walk: Vec<Mapping> = walked[0]
                .1
                .iter()
                .flat_map(|saw| match saw {
                    SpaceAwareMapping::ThisSpace(m) => crate::vmem::expand_mapping_pages(*m),
                    SpaceAwareMapping::AnotherSpace(_) => unreachable!(),
                })
                .collect();

            v2p.len() == expanded_walk.len()
                && v2p.iter().zip(&expanded_walk).all(|(a, b)| {
                    a.virt_base == b.virt_base
                        && a.phys_base == b.phys_base
                        && a.len == b.len
                        && a.kind == b.kind
                })
        }

        quickcheck::QuickCheck::new()
            .tests(100)
            .quickcheck(check as fn(Vec<u8>, bool, u32, u32) -> bool);
    }
}
