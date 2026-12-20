// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use std::ffi::c_void;
use std::io::Error;
use std::mem::{align_of, size_of};
use std::ops::Range;
#[cfg(unix)]
use std::ptr::null_mut;
#[cfg(not(loom))]
use std::sync::atomic::{AtomicIsize, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};

use bytemuck::Pod;
#[cfg(loom)]
use loom::sync::atomic::{AtomicIsize, AtomicU8, Ordering};
use thiserror::Error;
use tracing::{Span, instrument};
#[cfg(target_os = "windows")]
use windows_core::PCSTR;

use super::memory_region::{
    HostGuestMemoryRegion, MemoryRegion, MemoryRegionFlags, MemoryRegionKind, MemoryRegionType,
};
#[cfg(target_os = "windows")]
use crate::bindings::PAGE_READWRITE;
#[cfg(target_os = "windows")]
use crate::bindings::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
#[cfg(target_os = "windows")]
use crate::bindings::{
    CreateFileMappingA, FILE_MAP_ALL_ACCESS, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile, MapViewOfFile3,
    PAGE_NOACCESS, PAGE_READONLY, UnmapViewOfFile, VirtualAlloc2, VirtualFree, VirtualProtect,
};
use crate::log_then_return;

type Result<T> = core::result::Result<T, SharedMemoryError>;

/// KVM, MSHV, and Apple Silicon HVF map guest memory with 2 MiB pages or
/// contiguous Stage-2 blocks when host and guest addresses match modulo this
/// size.
#[cfg(unix)]
pub(crate) const GUEST_MEMORY_ALIGNMENT: usize = 0x20_0000;

/// Linux `<linux/mman.h>` `MADV_POPULATE_READ` (kernel 5.14+).
#[cfg(all(kvm, target_arch = "x86_64", not(miri), not(loom)))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
const LINUX_MADV_POPULATE_READ: libc::c_int = 22;
/// Linux `<linux/mman.h>` `MADV_POPULATE_WRITE` (kernel 5.14+).
#[cfg(all(kvm, target_arch = "x86_64", not(miri), not(loom)))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
const LINUX_MADV_POPULATE_WRITE: libc::c_int = 23;

#[cfg(all(target_os = "linux", not(miri), not(loom)))]
fn hint_hugepages(ptr: *mut u8, len: usize) {
    if len >= GUEST_MEMORY_ALIGNMENT {
        // SAFETY: `ptr..ptr + len` is a live page-aligned mapping owned by the caller,
        // and `MADV_HUGEPAGE` is an advisory kernel hint that preserves mapping contents.
        let _ = unsafe { libc::madvise(ptr.cast(), len, libc::MADV_HUGEPAGE) };
    }
}

/// Fault read-only host PTEs into `ptr..ptr + len` in one kernel pass on Linux 5.14+.
#[cfg(all(kvm, target_arch = "x86_64"))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
pub(crate) fn populate_read_pages(ptr: *mut u8, len: usize) {
    #[cfg(all(not(miri), not(loom)))]
    if len != 0 {
        // SAFETY: `ptr..ptr + len` is a live readable host mapping owned by the caller,
        // and `MADV_POPULATE_READ` preserves contents while gracefully failing with
        // `EINVAL` on pre-5.14 kernels.
        let _ = unsafe { libc::madvise(ptr.cast(), len, LINUX_MADV_POPULATE_READ) };
    }
    #[cfg(any(miri, loom))]
    let _ = (ptr, len);
}

#[cfg(all(kvm, target_arch = "x86_64", not(miri), not(loom)))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
fn populate_write_pages(ptr: *mut u8, len: usize) {
    if len != 0 {
        // SAFETY: `ptr..ptr + len` is a live private read-write mapping owned
        // exclusively by the caller before `freeze`, and `MADV_POPULATE_WRITE`
        // preserves initialized bytes while faulting unpopulated pages as writable
        // anonymous pages (or returning `EINVAL` on pre-5.14 kernels).
        let _ = unsafe { libc::madvise(ptr.cast(), len, LINUX_MADV_POPULATE_WRITE) };
    }
}

/// This is just an alias for std::backtrace::Backtrace that we
/// introduce to stop thiserror from using its backtrace
/// functionality, which depends on nightly APIs.
type ThisErrorHackBacktrace = std::backtrace::Backtrace;

/// An error encountered while setting up or manipulating a shared memory region
#[derive(Error, Debug)]
pub enum SharedMemoryError {
    /// Some operation on the shared memory attempted to read or write
    /// out of bounds
    #[error("Cannot access a value with size {0} at offset {1} in memory of size {2}")]
    Bounds(usize, usize, usize),

    /// An atomic access was not aligned for its atomic type.
    #[error("Atomic access at offset {0} is not aligned to {1} bytes")]
    AtomicAccessUnaligned(usize, usize),

    /// An atomic load used an unsupported ordering.
    #[error("Invalid atomic load ordering: {0:?}")]
    InvalidAtomicLoadOrdering(Ordering),

    /// An atomic store used an unsupported ordering.
    #[error("Invalid atomic store ordering: {0:?}")]
    InvalidAtomicStoreOrdering(Ordering),

    /// When creating a memory with contents from a file, metadata for
    /// that file could not be read
    #[error("Could not access metadata for file: {0}")]
    FileMetadata(std::io::Error),

    /// When creating a memory with contents from a file, that file
    /// was logically larger than the range of a usize.
    #[error("File size exceeded usize: {0}")]
    FileTooLarge(std::num::TryFromIntError),

    /// The locking discipline used to enforce temporary exclusive
    /// access by the host to a shared memory failed in some way
    #[error("Could not acquire memory lock: {0} at {1}")]
    LockError(String, ThisErrorHackBacktrace),

    /// A request to allocate a shared memory could not be fulfilled
    /// by the host operating system
    #[error("Memory Allocation Failed with OS Error {0:?}.")]
    MemoryAllocationFailed(Option<i32>),

    /// A ruqest to allocate a shared shared memory had an invalid
    /// size, due either to bounds or alignment.
    #[error(
        "Memory request does not satisfy constraints: 0x{1:x} < 0x{0:x} <= 0x{2:x} && 0x{0:x} % 0x{3:x} = 0"
    )]
    MemoryRequest(usize, usize, usize, usize),

    /// An request to mmap a file or create an anonymous memory could
    /// not be fulfilled by the host operating system
    #[error("mmap failed with os error {0:?}")]
    MmapFailed(Option<i32>),

    /// A request to change the host-side permissions on the guard
    /// pages of a shared memory region could not be fulfilled by the
    /// host operating system
    #[error("mprotect failed with os error {0:?}")]
    MprotectFailed(Option<i32>),

    /// A request to discard anonymous memory failed.
    #[cfg(kvm)]
    #[error("madvise failed: {0}")]
    MadviseFailed(std::io::Error),

    /// A Windows virtual memory API call failed
    #[cfg(target_os = "windows")]
    #[error("Windows API Error Result {0:?}")]
    WindowsAPIError(#[from] windows_result::Error),

    /// Calling code attempted to take exclusive (write) access to a
    /// [`ReadonlySharedMemory`].
    #[error("Cannot take exclusive access to a ReadonlySharedMemory")]
    ReadonlySharedMemoryExclusiveRequest,

    /// Calling code attempted to freeze memory that still has writable aliases.
    #[error("Cannot freeze shared memory that still has other owners")]
    SharedMemoryNotExclusive,

    /// The scratch of this mapping is already leased.
    #[error("Scratch is already leased")]
    ScratchLeaseHeld,

    /// Scratch access crosses a reserved window.
    #[error("Invalid scratch window")]
    InvalidScratchWindow,

    /// Guest execution and host window access cannot overlap.
    #[error("Guest execution conflicts with host scratch access")]
    ScratchAccessConflict,

    /// An error was encountered when trying to convert a slice of raw
    /// bytes into some logical data
    #[error("Error reading slice {0}")]
    TryFromSlice(#[from] std::array::TryFromSliceError),

    /// An error was encountered during a routine error conversion
    /// that should have been infallible
    #[error("Error reading int: {0}")]
    TryFromInt(#[from] std::num::TryFromIntError),
}
impl<T> From<std::sync::TryLockError<T>> for SharedMemoryError {
    fn from(e: std::sync::TryLockError<T>) -> SharedMemoryError {
        SharedMemoryError::LockError(format!("{:?}", e), std::backtrace::Backtrace::capture())
    }
}

/// Makes sure that the given `offset` and `size` are within the bounds of the memory with size `mem_size`.
macro_rules! bounds_check {
    ($offset:expr, $size:expr, $mem_size:expr) => {
        if $offset.checked_add($size).is_none_or(|end| end > $mem_size) {
            return Err(SharedMemoryError::Bounds($offset, $size, $mem_size));
        }
    };
}

mod atomic_access {
    pub trait Sealed {}
}

/// An integer atomic supported by [`HostSharedMemory`] atomic operations.
///
/// This trait is sealed and implemented for the standard signed and unsigned
/// integer atomic types.
#[allow(private_bounds)]
pub trait AtomicAccess: atomic_access::Sealed {
    /// The integer stored by this atomic type.
    type Value: Copy;

    /// Load the atomic value with `ordering`.
    #[doc(hidden)]
    fn load(&self, ordering: Ordering) -> Self::Value;

    /// Store `value` with `ordering`.
    #[doc(hidden)]
    fn store(&self, value: Self::Value, ordering: Ordering);

    /// Bitwise OR `value` into the atomic value with `ordering`, returning the previous value.
    #[doc(hidden)]
    fn fetch_or(&self, value: Self::Value, ordering: Ordering) -> Self::Value;

    /// Bitwise AND `value` into the atomic value with `ordering`, returning the previous value.
    #[doc(hidden)]
    fn fetch_and(&self, value: Self::Value, ordering: Ordering) -> Self::Value;

    /// Atomically swap `value` into the atomic value with `ordering`, returning the previous value.
    #[doc(hidden)]
    fn swap(&self, value: Self::Value, ordering: Ordering) -> Self::Value;

    /// Wrapping-add `value` into the atomic value with `ordering`, returning the previous value.
    #[doc(hidden)]
    fn fetch_add(&self, value: Self::Value, ordering: Ordering) -> Self::Value;

    /// Wrapping-subtract `value` from the atomic value with `ordering`, returning the previous value.
    #[doc(hidden)]
    fn fetch_sub(&self, value: Self::Value, ordering: Ordering) -> Self::Value;

    /// Atomically compare with `current` and replace with `new` on match.
    #[doc(hidden)]
    fn compare_exchange(
        &self,
        current: Self::Value,
        new: Self::Value,
        success: Ordering,
        failure: Ordering,
    ) -> std::result::Result<Self::Value, Self::Value>;
}

macro_rules! impl_atomic_access {
    ($atomic:ty, $value:ty) => {
        impl atomic_access::Sealed for $atomic {}

        impl AtomicAccess for $atomic {
            type Value = $value;

            fn load(&self, ordering: Ordering) -> Self::Value {
                <$atomic>::load(self, ordering)
            }

            fn store(&self, value: Self::Value, ordering: Ordering) {
                <$atomic>::store(self, value, ordering);
            }

            fn fetch_or(&self, value: Self::Value, ordering: Ordering) -> Self::Value {
                <$atomic>::fetch_or(self, value, ordering)
            }

            fn fetch_and(&self, value: Self::Value, ordering: Ordering) -> Self::Value {
                <$atomic>::fetch_and(self, value, ordering)
            }

            fn swap(&self, value: Self::Value, ordering: Ordering) -> Self::Value {
                <$atomic>::swap(self, value, ordering)
            }

            fn fetch_add(&self, value: Self::Value, ordering: Ordering) -> Self::Value {
                <$atomic>::fetch_add(self, value, ordering)
            }

            fn fetch_sub(&self, value: Self::Value, ordering: Ordering) -> Self::Value {
                <$atomic>::fetch_sub(self, value, ordering)
            }

            fn compare_exchange(
                &self,
                current: Self::Value,
                new: Self::Value,
                success: Ordering,
                failure: Ordering,
            ) -> std::result::Result<Self::Value, Self::Value> {
                <$atomic>::compare_exchange(self, current, new, success, failure)
            }
        }
    };
}

/// generates a reader function for the given type
macro_rules! generate_reader {
    ($fname:ident, $ty:ty) => {
        /// Read a value of type `$ty` from the memory at the given offset.
        #[allow(dead_code)]
        #[instrument(err(Debug), skip_all, parent = Span::current(), level= "Trace")]
        pub(crate) fn $fname(&self, offset: usize) -> Result<$ty> {
            let data = self.as_slice();
            bounds_check!(offset, std::mem::size_of::<$ty>(), data.len());
            Ok(<$ty>::from_le_bytes(
                data[offset..offset + std::mem::size_of::<$ty>()].try_into()?,
            ))
        }
    };
}

/// generates a writer function for the given type
macro_rules! generate_writer {
    ($fname:ident, $ty:ty) => {
        /// Write a value of type `$ty` to the memory at the given offset.
        #[allow(dead_code)]
        pub(crate) fn $fname(&mut self, offset: usize, value: $ty) -> Result<()> {
            let data = self.as_mut_slice();
            bounds_check!(offset, std::mem::size_of::<$ty>(), data.len());
            data[offset..offset + std::mem::size_of::<$ty>()].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
    };
}

impl_atomic_access!(std::sync::atomic::AtomicI8, i8);
impl_atomic_access!(std::sync::atomic::AtomicI16, i16);
impl_atomic_access!(std::sync::atomic::AtomicI32, i32);
impl_atomic_access!(std::sync::atomic::AtomicI64, i64);
impl_atomic_access!(std::sync::atomic::AtomicIsize, isize);
impl_atomic_access!(std::sync::atomic::AtomicU8, u8);
impl_atomic_access!(std::sync::atomic::AtomicU16, u16);
impl_atomic_access!(std::sync::atomic::AtomicU32, u32);
impl_atomic_access!(std::sync::atomic::AtomicU64, u64);
impl_atomic_access!(std::sync::atomic::AtomicUsize, usize);

/// A representation of a host mapping of a shared memory region,
/// which will be released when this structure is Drop'd. This is not
/// individually Clone (since it holds ownership of the mapping), or
/// Send or Sync, since it doesn't ensure any particular synchronization.
#[derive(Debug)]
pub struct HostMapping {
    /// Owns the whole reservation and unmaps it on drop.
    #[cfg(not(target_os = "windows"))]
    _reservation: Mmap,
    /// Start of the guarded range inside `_reservation`.
    #[cfg(not(target_os = "windows"))]
    base: *mut u8,
    /// Length of the guarded range, including both guard pages.
    #[cfg(not(target_os = "windows"))]
    len: usize,
    #[cfg(target_os = "windows")]
    mapping: WindowsMapping,
    /// Set while a scratch lease is live. Every handle to this mapping shares it.
    lease: Arc<AtomicU8>,
}

/// Windows-side flavors of a [`HostMapping`].
#[cfg(target_os = "windows")]
#[derive(Debug)]
enum WindowsMapping {
    /// `[guard][blob][guard]` carved from a single anonymous file
    /// mapping created via `CreateFileMappingA(INVALID_HANDLE_VALUE)`
    /// and mapped with `MapViewOfFile`.
    ///
    /// ```text
    /// |<------------------ view ------------------>|
    /// [   guard   ][         blob         ][   guard   ]
    /// ```
    Anonymous {
        view: MappedView,
        file_mapping: FileMapping,
    },
    /// File-backed: a `VirtualAlloc2` placeholder is split in three.
    /// The middle slot is replaced by a `MapViewOfFile3` view of the
    /// file. The flanking placeholder slots remain unmapped and act
    /// as the guard pages.
    ///
    /// ```text
    /// [ leading ][         view         ][ trailing ]
    /// ```
    FileBacked {
        leading: Placeholder,
        view: MappedView,
        trailing: Placeholder,
        file_mapping: FileMapping,
    },
}

impl HostMapping {
    fn allow_unrestricted_access(&self) -> Result<()> {
        if self.lease.load(Ordering::Acquire) == PARTITIONED {
            return Err(SharedMemoryError::ScratchLeaseHeld);
        }
        Ok(())
    }

    /// Base address of the host mapping, including the surrounding guard pages.
    pub(crate) fn ptr(&self) -> *mut u8 {
        #[cfg(not(target_os = "windows"))]
        {
            self.base
        }
        #[cfg(target_os = "windows")]
        match &self.mapping {
            WindowsMapping::Anonymous { view, .. } => view.addr as *mut u8,
            WindowsMapping::FileBacked { leading, .. } => leading.addr as *mut u8,
        }
    }

    /// Total size of the host mapping, including the surrounding guard pages.
    pub(crate) fn size(&self) -> usize {
        #[cfg(not(target_os = "windows"))]
        {
            self.len
        }
        #[cfg(target_os = "windows")]
        match &self.mapping {
            WindowsMapping::Anonymous { view, .. } => view.len,
            WindowsMapping::FileBacked {
                leading,
                view,
                trailing,
                ..
            } => leading.size + view.len + trailing.size,
        }
    }

    /// Win32 file-mapping handle backing this mapping.
    #[cfg(target_os = "windows")]
    pub(crate) fn file_mapping_handle(&self) -> HANDLE {
        match &self.mapping {
            WindowsMapping::Anonymous { file_mapping, .. }
            | WindowsMapping::FileBacked { file_mapping, .. } => file_mapping.0,
        }
    }
}

/// RAII guard for an `mmap` reservation. Calls `munmap` on drop.
#[cfg(unix)]
#[derive(Debug)]
struct Mmap {
    base: *mut c_void,
    len: usize,
}

#[cfg(unix)]
impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.len` are exactly what was
        // returned by the `mmap` that produced this `Mmap`, and that
        // mapping has not been unmapped (we own it).
        unsafe {
            if libc::munmap(self.base, self.len) != 0 {
                tracing::error!(
                    "Mmap::drop: munmap failed: {:?}",
                    std::io::Error::last_os_error()
                );
            }
        }
    }
}

/// RAII guard for a Win32 mapped view. Calls `UnmapViewOfFile` on drop.
#[cfg(target_os = "windows")]
#[derive(Debug)]
struct MappedView {
    addr: *mut c_void,
    len: usize,
}

#[cfg(target_os = "windows")]
impl Drop for MappedView {
    fn drop(&mut self) {
        // Plain `UnmapViewOfFile` fully releases the address range.
        // `UnmapViewOfFile2(MEM_PRESERVE_PLACEHOLDER)` would convert
        // it back into a placeholder for remapping, which is not
        // what we want: the surrounding guard `Placeholder`s release
        // their slots independently on drop.
        // SAFETY: `self.addr` is the base address returned by the
        // `MapViewOfFile` call that produced this `MappedView`, and
        // the view has not been unmapped (we own it).
        if let Err(e) = unsafe { UnmapViewOfFile(self.addr).ok() } {
            tracing::error!(
                "MappedView::drop(addr={:?}, len={}) UnmapViewOfFile failed: {:?}",
                self.addr,
                self.len,
                e
            );
        }
    }
}

/// Owns a Win32 file-mapping `HANDLE`. Calls `CloseHandle` on drop.
#[cfg(target_os = "windows")]
#[derive(Debug)]
struct FileMapping(HANDLE);

#[cfg(target_os = "windows")]
impl Drop for FileMapping {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid HANDLE returned by
        // `CreateFileMappingA` that has not been closed (we own it).
        unsafe {
            if let Err(e) = CloseHandle(self.0).ok() {
                tracing::error!(
                    "FileMapping::drop(handle={:?}) CloseHandle failed: {:?}",
                    self.0,
                    e
                );
            }
        }
    }
}

/// RAII guard for a `VirtualAlloc2` placeholder reservation. Owns
/// the `[addr, addr + size)` range until split into smaller
/// placeholders, replaced by a mapped view, or dropped (which calls
/// `VirtualFree(MEM_RELEASE)`).
#[cfg(target_os = "windows")]
#[derive(Debug)]
pub(crate) struct Placeholder {
    addr: *mut c_void,
    size: usize,
}

#[cfg(target_os = "windows")]
impl Placeholder {
    fn reserve(size: usize) -> Result<Self> {
        // SAFETY: `VirtualAlloc2` with `MEM_RESERVE |
        // MEM_RESERVE_PLACEHOLDER` and `PAGE_NOACCESS` only reserves
        // address space. No pages are committed and no access is
        // granted, so the call has no preconditions and the returned
        // reservation cannot be misused from safe code.
        let addr = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                size,
                (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER) as u32,
                PAGE_NOACCESS as u32,
                std::ptr::null_mut(),
                0,
            )
        };
        if addr.is_null() {
            log_then_return!(SharedMemoryError::MemoryAllocationFailed(
                Error::last_os_error().raw_os_error()
            ));
        }
        Ok(Placeholder { addr, size })
    }

    fn split_front(self, front_size: usize) -> Result<(Placeholder, Placeholder)> {
        debug_assert!(front_size > 0 && front_size < self.size);
        debug_assert!(front_size.is_multiple_of(page_size::get()));
        // SAFETY: `self` owns the placeholder reservation at
        // `[self.addr, self.addr + self.size)`. `MEM_RELEASE |
        // MEM_PRESERVE_PLACEHOLDER` is the Win32 idiom for splitting
        // a placeholder in two: no memory is released, the
        // reservation is just carved at `front_size`.
        if let Err(e) = unsafe {
            VirtualFree(
                self.addr,
                front_size,
                (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) as u32,
            )
            .ok()
        } {
            // `self` drops here, releasing the unsplit reservation.
            log_then_return!(SharedMemoryError::WindowsAPIError(e.clone()));
        }
        let addr = self.addr;
        let total = self.size;
        // Forget the parent so its `Drop` does not release the two
        // child slots as one.
        std::mem::forget(self);
        let front = Placeholder {
            addr,
            size: front_size,
        };
        let back = Placeholder {
            // SAFETY: `front_size < total`, so `addr + front_size`
            // is in-bounds of the original reservation.
            addr: unsafe { (addr as *mut u8).add(front_size) as *mut c_void },
            size: total - front_size,
        };
        Ok((front, back))
    }

    fn split_into_three(
        self,
        front_size: usize,
        middle_size: usize,
    ) -> Result<(Placeholder, Placeholder, Placeholder)> {
        let (front, rest) = self.split_front(front_size)?;
        let (middle, back) = rest.split_front(middle_size)?;
        Ok((front, middle, back))
    }

    fn map_file_view(self, file_mapping: HANDLE) -> Result<MappedView> {
        // SAFETY: `self` owns the placeholder slot at
        // `[self.addr, self.addr + self.size)`.
        // `MEM_REPLACE_PLACEHOLDER` requires the target range to be
        // an existing placeholder of exactly that size, which the
        // type system guarantees here. On success, ownership of the
        // range transfers to the returned `MappedView`; the caller
        // releases the file mapping handle via `FileMapping`.
        let mapped = unsafe {
            MapViewOfFile3(
                file_mapping,
                std::ptr::null_mut(),
                self.addr,
                0,
                self.size,
                MEM_REPLACE_PLACEHOLDER as u32,
                PAGE_READONLY as u32,
                std::ptr::null_mut(),
                0,
            )
        };
        if mapped.is_null() {
            // `self` drops here, releasing the placeholder.
            log_then_return!(SharedMemoryError::MemoryAllocationFailed(
                Error::last_os_error().raw_os_error()
            ));
        }
        let addr = self.addr;
        let len = self.size;
        std::mem::forget(self);
        Ok(MappedView { addr, len })
    }
}

#[cfg(target_os = "windows")]
impl Drop for Placeholder {
    fn drop(&mut self) {
        // SAFETY: `self.addr` is the base of a placeholder
        // reservation we own. `MEM_RELEASE` with size 0 releases the
        // entire reservation.
        if let Err(e) = unsafe { VirtualFree(self.addr, 0, MEM_RELEASE as u32).ok() } {
            tracing::error!(
                "Placeholder::drop(addr={:?}, size={}) VirtualFree failed: {:?}",
                self.addr,
                self.size,
                e
            );
        }
    }
}

/// A trait that abstracts over the particular kind of SharedMemory,
/// used when invoking operations from Rust that absolutely must have
/// exclusive control over the shared memory for correctness +
/// performance, like snapshotting.
pub trait SharedMemory {
    /// Return a readonly reference to the host mapping backing this SharedMemory
    fn region(&self) -> &HostMapping;

    /// Return the base address of the host mapping of this
    /// region. Following the general Rust philosophy, this does not
    /// need to be marked as `unsafe` because doing anything with this
    /// pointer itself requires `unsafe`.
    fn base_addr(&self) -> usize {
        self.region().ptr() as usize + page_size::get()
    }

    /// Return the base address of the host mapping of this region as
    /// a pointer. Following the general Rust philosophy, this does
    /// not need to be marked as `unsafe` because doing anything with
    /// this pointer itself requires `unsafe`.
    fn base_ptr(&self) -> *mut u8 {
        self.region().ptr().wrapping_add(page_size::get())
    }

    /// Return the length of usable memory contained in `self`.
    /// The returned size does not include the size of the surrounding
    /// guard pages.
    fn mem_size(&self) -> usize {
        self.region().size() - 2 * page_size::get()
    }

    /// Return the raw base address of the host mapping, including the
    /// guard pages.
    fn raw_ptr(&self) -> *mut u8 {
        self.region().ptr()
    }

    /// Return the raw size of the host mapping, including the guard
    /// pages.
    fn raw_mem_size(&self) -> usize {
        self.region().size()
    }

    /// Extract a base address that can be mapped into a VM for this
    /// SharedMemory.
    ///
    /// On Linux this returns a raw `usize` pointer. On Windows it
    /// returns a [`HostRegionBase`](super::memory_region::HostRegionBase)
    /// that carries the file-mapping handle metadata needed by WHP.
    fn host_region_base(&self) -> <HostGuestMemoryRegion as MemoryRegionKind>::HostBaseType {
        #[cfg(not(windows))]
        {
            self.base_addr()
        }
        #[cfg(windows)]
        {
            super::memory_region::HostRegionBase {
                from_handle: self.region().file_mapping_handle().into(),
                handle_base: self.region().ptr() as usize,
                handle_size: self.region().size(),
                offset: page_size::get(),
            }
        }
    }

    /// Return the end address of the host region (base + usable size).
    fn host_region_end(&self) -> <HostGuestMemoryRegion as MemoryRegionKind>::HostBaseType {
        <HostGuestMemoryRegion as MemoryRegionKind>::add(self.host_region_base(), self.mem_size())
    }

    /// Lend the usable bytes to `f`. Shared handles exclude other accesses
    /// for the duration of the callback and fail if the mapping is busy.
    fn with_exclusivity<T, F: FnOnce(&mut [u8]) -> T>(&mut self, f: F) -> Result<T>;

    /// Run some code that is allowed to access the contents of the
    /// SharedMemory as if it is a normal slice.  By default, this is
    /// implemented via [`SharedMemory::with_exclusivity`], which is
    /// the correct implementation for a memory that can be mutated,
    /// but a [`ReadonlySharedMemory`], can support this.
    fn with_contents<T, F: FnOnce(&[u8]) -> T>(&mut self, f: F) -> Result<T> {
        self.with_exclusivity(|bytes| f(bytes))
    }
}

/// Prepare host-written code in a guest-visible prefix for execution.
///
/// - Linux x86-64 relies on hardware instruction/data-cache coherence for KVM and MSHV.
/// - On ARM64, KVM cleans the data cache as needed when installing stage-2 mappings.
///   It invalidates the instruction cache before installing an executable mapping or
///   adding execute permission to an existing mapping.
///
/// See Linux:
/// -[stage-2 page-table code](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/arm64/kvm/hyp/pgtable.c)
/// -[cache helpers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/arm64/include/asm/kvm_mmu.h).
fn sync_instr_cache(memory: &impl SharedMemory, size: usize) -> Result<()> {
    bounds_check!(0usize, size, memory.mem_size());

    if size == 0 {
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *mut c_void, len: usize);
        }

        // SAFETY: The checked range is within a live host mapping.
        unsafe {
            sys_icache_invalidate(memory.base_ptr().cast(), size);
        }
    }

    #[cfg(target_os = "windows")]
    {
        use crate::bindings::{FlushInstructionCache, GetCurrentProcess};

        // SAFETY: The checked range belongs to the current process and its mapping is live.
        unsafe {
            FlushInstructionCache(GetCurrentProcess(), memory.base_ptr().cast(), size).ok()?;
        }
    }

    Ok(())
}

fn mapping_at(
    s: &impl SharedMemory,
    gpa: u64,
    size: usize,
    region_type: MemoryRegionType,
    flags: MemoryRegionFlags,
) -> MemoryRegion {
    let guest_base = gpa as usize;

    MemoryRegion {
        guest_region: guest_base..(guest_base + size),
        host_region: s.host_region_base()
            ..<HostGuestMemoryRegion as MemoryRegionKind>::add(s.host_region_base(), size),
        region_type,
        flags,
    }
}

/// These three structures represent various phases of the lifecycle of
/// a memory buffer that is shared with the guest. An
/// ExclusiveSharedMemory is used for certain operations that
/// unrestrictedly write to the shared memory, including setting it up
/// and taking snapshots.
#[derive(Debug)]
pub struct ExclusiveSharedMemory {
    region: Arc<HostMapping>,
}
unsafe impl Send for ExclusiveSharedMemory {}

impl ExclusiveSharedMemory {
    /// Helper function used to abstract common checks from Windows
    /// and Linux implementations of [`ExclusiveSharedMemory::new()`]
    fn total_size(min_size_bytes: usize) -> Result<usize> {
        if min_size_bytes > 0 &&
            // guard page around the memory
            let Some(total_size) = min_size_bytes.checked_add(2 * page_size::get()) &&
            total_size % page_size::get() == 0 &&
            // usize and isize are guaranteed to be the same size, and
            // isize::MAX should be positive, so this cast should be
            // safe.
            total_size <= isize::MAX as usize
        {
            Ok(total_size)
        } else {
            Err(SharedMemoryError::MemoryRequest(
                min_size_bytes,
                2,
                isize::MAX as usize - 2 * page_size::get(),
                page_size::get(),
            ))
        }
    }

    /// Create a new region of shared memory with the given minimum
    /// size in bytes. The region will be surrounded by guard pages.
    ///
    /// Return `Err` if shared memory could not be allocated.
    #[cfg(unix)]
    #[instrument(skip_all, parent = Span::current(), level= "Trace")]
    pub fn new(min_size_bytes: usize) -> Result<Self> {
        Self::new_with_offset(min_size_bytes, None)
    }

    /// Like [`Self::new`], but [`SharedMemory::base_addr`] equals `gpa` modulo
    /// [`GUEST_MEMORY_ALIGNMENT`] when `min_size_bytes` is at least that size
    /// and `gpa` is host-page aligned.
    #[cfg(all(unix, not(miri)))]
    #[instrument(skip_all, parent = Span::current(), level= "Trace")]
    pub(crate) fn new_for_gpa(min_size_bytes: usize, gpa: u64) -> Result<Self> {
        let gpa = gpa as usize;
        if min_size_bytes < GUEST_MEMORY_ALIGNMENT || !gpa.is_multiple_of(page_size::get()) {
            return Self::new(min_size_bytes);
        }
        Self::new_with_offset(min_size_bytes, Some(gpa % GUEST_MEMORY_ALIGNMENT))
    }

    /// Like [`Self::new`]. Windows and Miri allocate without Unix `mmap` padding.
    #[cfg(not(all(unix, not(miri))))]
    pub(crate) fn new_for_gpa(min_size_bytes: usize, _gpa: u64) -> Result<Self> {
        Self::new(min_size_bytes)
    }

    /// Allocates the region. With `offset`, the usable memory's address
    /// equals `offset` modulo [`GUEST_MEMORY_ALIGNMENT`].
    #[cfg(unix)]
    fn new_with_offset(min_size_bytes: usize, offset: Option<usize>) -> Result<Self> {
        use libc::{
            MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_READ, PROT_WRITE, c_int, mmap, off_t,
            size_t,
        };

        let total_size = Self::total_size(min_size_bytes)?;

        #[cfg(not(miri))]
        use libc::{MAP_NORESERVE, PROT_NONE, mprotect};

        // allocate the memory
        #[cfg(not(miri))]
        let flags = MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE;
        #[cfg(miri)]
        let flags = MAP_ANONYMOUS | MAP_PRIVATE;

        // Reserve one alignment unit more than needed. The unused ends become
        // part of the guard pages.
        let reserve_size = match offset {
            Some(_) => total_size + GUEST_MEMORY_ALIGNMENT,
            None => total_size,
        };

        // Keep guards and padding outside Linux's commit charge.
        #[cfg(not(miri))]
        let prot = PROT_NONE;
        #[cfg(miri)]
        let prot = PROT_READ | PROT_WRITE;

        let addr = unsafe {
            mmap(
                null_mut(),
                reserve_size as size_t,
                prot,
                flags,
                -1 as c_int,
                0 as off_t,
            )
        };
        if addr == MAP_FAILED {
            log_then_return!(SharedMemoryError::MmapFailed(
                Error::last_os_error().raw_os_error()
            ));
        }
        let mmap = Mmap {
            base: addr,
            len: reserve_size,
        };
        let head = match offset {
            Some(offset) => {
                let usable = addr as usize + page_size::get();
                (offset + GUEST_MEMORY_ALIGNMENT - usable % GUEST_MEMORY_ALIGNMENT)
                    % GUEST_MEMORY_ALIGNMENT
            }
            None => 0,
        };
        // SAFETY: `head <= reserve_size - total_size`, so the result is inside
        // the reservation.
        let base = unsafe { addr.byte_add(head) };

        #[cfg(not(miri))]
        {
            let page = page_size::get();
            // SAFETY: The usable range lies inside `mmap` and excludes both
            // guards. `head` is zero or a host-page-aligned offset.
            let usable = unsafe { base.byte_add(page) };
            let res = unsafe { mprotect(usable, min_size_bytes, PROT_READ | PROT_WRITE) };
            if res != 0 {
                return Err(SharedMemoryError::MprotectFailed(
                    Error::last_os_error().raw_os_error(),
                ));
            }
            #[cfg(all(target_os = "linux", not(loom)))]
            hint_hugepages(usable.cast(), min_size_bytes);
        }

        Ok(Self {
            // HostMapping is only non-Send/Sync because raw pointers
            // are not ("as a lint", as the Rust docs say). We don't
            // want to mark HostMapping Send/Sync immediately, because
            // that could socially imply that it's "safe" to use
            // unsafe accesses from multiple threads at once. Instead, we
            // directly impl Send and Sync on this type. Since this
            // type does have Send and Sync manually impl'd, the Arc
            // is not pointless as the lint suggests.
            #[allow(clippy::arc_with_non_send_sync)]
            region: Arc::new(HostMapping {
                _reservation: mmap,
                base: base as *mut u8,
                len: total_size,
                lease: Arc::new(AtomicU8::new(FREE)),
            }),
        })
    }

    /// Create a new region of shared memory with the given minimum
    /// size in bytes. The region will be surrounded by guard pages.
    ///
    /// Return `Err` if shared memory could not be allocated.
    #[cfg(target_os = "windows")]
    #[instrument(skip_all, parent = Span::current(), level= "Trace")]
    pub fn new(min_size_bytes: usize) -> Result<Self> {
        let total_size = Self::total_size(min_size_bytes)?;

        let mut dwmaximumsizehigh = 0;
        let mut dwmaximumsizelow = 0;

        if std::mem::size_of::<usize>() == 8 {
            dwmaximumsizehigh = (total_size >> 32) as u32;
            dwmaximumsizelow = (total_size & 0xFFFFFFFF) as u32;
        }

        // Allocate the memory use CreateFileMapping instead of VirtualAlloc
        // This allows us to map the memory into the surrogate process using MapViewOfFile2

        let flags = PAGE_READWRITE as u32;

        let handle = unsafe {
            CreateFileMappingA(
                INVALID_HANDLE_VALUE,
                std::ptr::null_mut(),
                flags,
                dwmaximumsizehigh,
                dwmaximumsizelow,
                PCSTR::null(),
            )
        };

        if handle.is_null() {
            return Err(windows_result::Error::from_thread().into());
        }
        let file_mapping = FileMapping(handle);

        let file_map = FILE_MAP_ALL_ACCESS as u32;
        let addr = unsafe { MapViewOfFile(file_mapping.0, file_map, 0, 0, 0) };

        if addr.is_null() {
            log_then_return!(SharedMemoryError::MemoryAllocationFailed(
                Error::last_os_error().raw_os_error()
            ));
        }
        let view = MappedView {
            addr,
            len: total_size,
        };

        // Set the first and last pages to be guard pages

        let mut unused_out_old_prot_flags = 0;

        // If the following calls to VirtualProtect are changed make sure to update the calls to VirtualProtectEx in surrogate_process_manager.rs

        let first_guard_page_start = view.addr;
        if let Err(e) = unsafe {
            VirtualProtect(
                first_guard_page_start,
                page_size::get(),
                PAGE_NOACCESS as u32,
                &mut unused_out_old_prot_flags,
            )
            .ok()
        } {
            log_then_return!(SharedMemoryError::WindowsAPIError(e.clone()));
        }

        let last_guard_page_start = unsafe { view.addr.add(total_size - page_size::get()) };
        if let Err(e) = unsafe {
            VirtualProtect(
                last_guard_page_start,
                page_size::get(),
                PAGE_NOACCESS as u32,
                &mut unused_out_old_prot_flags,
            )
            .ok()
        } {
            log_then_return!(SharedMemoryError::WindowsAPIError(e.clone()));
        }

        Ok(Self {
            // HostMapping is only non-Send/Sync because raw pointers
            // are not ("as a lint", as the Rust docs say). We don't
            // want to mark HostMapping Send/Sync immediately, because
            // that could socially imply that it's "safe" to use
            // unsafe accesses from multiple threads at once. Instead, we
            // directly impl Send and Sync on this type. Since this
            // type does have Send and Sync manually impl'd, the Arc
            // is not pointless as the lint suggests.
            #[allow(clippy::arc_with_non_send_sync)]
            region: Arc::new(HostMapping {
                mapping: WindowsMapping::Anonymous { view, file_mapping },
                lease: Arc::new(AtomicU8::new(FREE)),
            }),
        })
    }

    /// Internal helper method to get the backing memory as a mutable slice.
    ///
    /// # Safety
    /// As per std::slice::from_raw_parts_mut:
    /// - self.base_addr() must be valid for both reads and writes for
    ///   self.mem_size() * mem::size_of::<u8>() many bytes, and it
    ///   must be properly aligned.
    ///
    ///   The rules on validity are still somewhat unspecified, but we
    ///   assume that the result of our calls to mmap/CreateFileMappings may
    ///   be considered a single "allocated object". The use of
    ///   non-atomic accesses is alright from a Safe Rust standpoint,
    ///   because SharedMemoryBuilder is  not Sync.
    /// - self.base_addr() must point to self.mem_size() consecutive
    ///   properly initialized values of type u8
    ///
    ///   Again, the exact provenance restrictions on what is
    ///   considered to be initialized values are unclear, but we make
    ///   sure to use mmap(MAP_ANONYMOUS) and
    ///   CreateFileMapping(SEC_COMMIT), so the pages in question are
    ///   zero-initialized, which we hope counts for u8.
    /// - The memory referenced by the returned slice must not be
    ///   accessed through any other pointer (not derived from the
    ///   return value) for the duration of the lifetime 'a. Both read
    ///   and write accesses are forbidden.
    ///
    ///   Accesses from Safe Rust necessarily follow this rule,
    ///   because the returned slice's lifetime is the same as that of
    ///   a mutable borrow of self.
    /// - The total size self.mem_size() * mem::size_of::<u8>() of the
    ///   slice must be no larger than isize::MAX, and adding that
    ///   size to data must not "wrap around" the address space. See
    ///   the safety documentation of pointer::offset.
    ///
    ///   This is ensured by a check in ::new()
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.base_ptr(), self.mem_size()) }
    }

    /// Internal helper method to get the backing memory as a slice.
    ///
    /// # Safety
    /// See the discussion on as_mut_slice, with the third point
    /// replaced by:
    /// - The memory referenced by the returned slice must not be
    ///   mutated for the duration of lifetime 'a, except inside an
    ///   UnsafeCell.
    ///
    ///   Host accesses from Safe Rust necessarily follow this rule,
    ///   because the returned slice's lifetime is the same as that of
    ///   a borrow of self, preventing mutations via other methods.
    #[instrument(skip_all, parent = Span::current(), level= "Trace")]
    pub fn as_slice<'a>(&'a self) -> &'a [u8] {
        unsafe { std::slice::from_raw_parts(self.base_ptr(), self.mem_size()) }
    }

    /// Copy the entire contents of `self` into a `Vec<u8>`, then return it
    #[instrument(err(Debug), skip_all, parent = Span::current(), level= "Trace")]
    #[cfg(test)]
    pub(crate) fn copy_all_to_vec(&self) -> Result<Vec<u8>> {
        let data = self.as_slice();
        Ok(data.to_vec())
    }

    /// Copies all bytes from `src` to `self` starting at offset
    #[instrument(err(Debug), skip_all, parent = Span::current(), level= "Trace")]
    pub fn copy_from_slice(&mut self, src: &[u8], offset: usize) -> Result<()> {
        let data = self.as_mut_slice();
        bounds_check!(offset, src.len(), data.len());
        data[offset..offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    generate_reader!(read_u8, u8);
    generate_reader!(read_i8, i8);
    generate_reader!(read_u16, u16);
    generate_reader!(read_i16, i16);
    generate_reader!(read_u32, u32);
    generate_reader!(read_i32, i32);
    generate_reader!(read_u64, u64);
    generate_reader!(read_i64, i64);
    generate_reader!(read_usize, usize);
    generate_reader!(read_isize, isize);

    generate_writer!(write_u8, u8);
    generate_writer!(write_i8, i8);
    generate_writer!(write_u16, u16);
    generate_writer!(write_i16, i16);
    generate_writer!(write_u32, u32);
    generate_writer!(write_i32, i32);
    generate_writer!(write_u64, u64);
    generate_writer!(write_i64, i64);
    generate_writer!(write_usize, usize);
    generate_writer!(write_isize, isize);

    /// Convert the ExclusiveSharedMemory, which may be freely
    /// modified, into a GuestSharedMemory, which may be somewhat
    /// freely modified (mostly by the guest), and a HostSharedMemory,
    /// which may only make certain kinds of accesses that do not race
    /// in the presence of malicious code inside the guest mutating
    /// the GuestSharedMemory.
    pub fn build(self) -> (HostSharedMemory, GuestSharedMemory) {
        let lock = Arc::new(RwLock::new(()));
        let hshm = HostSharedMemory {
            region: self.region.clone(),
            lock: lock.clone(),
            window: None,
            bounds: None,
        };
        (
            hshm,
            GuestSharedMemory {
                region: self.region.clone(),
                lock,
            },
        )
    }

    /// Convert this allocation to immutable memory without copying it.
    pub(crate) fn freeze(mut self, guest_mapped_size: usize) -> Result<ReadonlySharedMemory> {
        if guest_mapped_size > self.mem_size()
            || !guest_mapped_size.is_multiple_of(page_size::get())
        {
            return Err(SharedMemoryError::MemoryRequest(
                guest_mapped_size,
                0,
                self.mem_size(),
                page_size::get(),
            ));
        }
        if Arc::get_mut(&mut self.region).is_none() {
            return Err(SharedMemoryError::SharedMemoryNotExclusive);
        }

        sync_instr_cache(&self, guest_mapped_size)?;

        // This is the only Arc left. To make another one you have to clone this
        // one, and it lives in `self`, which this function owns.
        Ok(ReadonlySharedMemory {
            region: self.region,
            guest_mapped_size,
        })
    }

    /// Gets the file handle of the shared memory region for this Sandbox
    #[cfg(target_os = "windows")]
    pub fn get_mmap_file_handle(&self) -> HANDLE {
        self.region.file_mapping_handle()
    }
}

impl SharedMemory for ExclusiveSharedMemory {
    fn region(&self) -> &HostMapping {
        &self.region
    }
    fn with_exclusivity<T, F: FnOnce(&mut [u8]) -> T>(&mut self, f: F) -> Result<T> {
        Ok(f(self.as_mut_slice()))
    }
}

/// A GuestSharedMemory is used to represent
/// the reference to all-of-memory that is taken by the virtual cpu.
/// Because of the memory model limitations that affect
/// HostSharedMemory, it is likely fairly important (to ensure that
/// our UB remains limited to interaction with an external compilation
/// unit that likely can't be discovered by the compiler) that _rust_
/// users do not perform racy accesses to the guest communication
/// buffers that are also accessed by HostSharedMemory.
#[derive(Debug)]
pub struct GuestSharedMemory {
    region: Arc<HostMapping>,
    /// The lock that indicates this shared memory is being used by non-Rust code
    ///
    /// This lock _must_ be held whenever the guest is executing,
    /// because it prevents the host from converting its
    /// HostSharedMemory to an ExclusiveSharedMemory. Since the guest
    /// may arbitrarily mutate the shared memory, only synchronized
    /// accesses from Rust should be allowed!
    ///
    /// We cannot enforce this in the type system, because the memory
    /// is mapped in to the VM at VM creation time.
    lock: Arc<RwLock<()>>,
}
unsafe impl Send for GuestSharedMemory {}

impl GuestSharedMemory {
    /// Hold a read guard during guest execution to exclude slice access.
    pub fn execution_lock(&self) -> &RwLock<()> {
        &self.lock
    }

    /// Create a [`super::memory_region::MemoryRegion`] structure
    /// suitable for mapping this region into a VM
    pub(crate) fn mapping_at(
        &self,
        guest_base: u64,
        region_type: MemoryRegionType,
    ) -> MemoryRegion {
        let flags = match region_type {
            MemoryRegionType::Scratch => {
                MemoryRegionFlags::READ | MemoryRegionFlags::WRITE | MemoryRegionFlags::EXECUTE
            }
            #[cfg(unshared_snapshot_mem)]
            MemoryRegionType::Snapshot => {
                MemoryRegionFlags::READ | MemoryRegionFlags::WRITE | MemoryRegionFlags::EXECUTE
            }
            #[allow(clippy::panic)]
            // This will not ever actually panic: the only places this
            // is called are SnapshotMemoryBacking::mappings and
            // HyperlightVm::update_scratch_mapping. The latter
            // statically uses the Scratch region type, and the former
            // does not use this at all when the unshared_snapshot_mem
            // feature is not set, since in that case the scratch
            // mapping type is ReadonlySharedMemory, not
            // GuestSharedMemory.
            _ => panic!(
                "GuestSharedMemory::mapping_at should only be used for Scratch or Snapshot regions"
            ),
        };
        mapping_at(self, guest_base, self.mem_size(), region_type, flags)
    }
}

impl SharedMemory for GuestSharedMemory {
    fn region(&self) -> &HostMapping {
        &self.region
    }
    fn with_exclusivity<T, F: FnOnce(&mut [u8]) -> T>(&mut self, f: F) -> Result<T> {
        let _guard = self.lock.try_write()?;
        self.region.allow_unrestricted_access()?;
        // SAFETY: The guard excludes guest execution and all shared accesses.
        Ok(f(unsafe {
            std::slice::from_raw_parts_mut(self.base_ptr(), self.mem_size())
        }))
    }
}

/// A HostSharedMemory allows synchronized accesses to guest
/// communication buffers, allowing it to be used concurrently with a
/// GuestSharedMemory.
///
/// # Concurrency model
///
/// Given future requirements for asynchronous I/O with a minimum
/// amount of copying (e.g. WASIp3 streams), we would like it to be
/// possible to safely access these buffers concurrently with the
/// guest, ensuring that (1) data is read appropriately if the guest
/// is well-behaved; and (2) the host's behaviour is defined
/// regardless of whether or not the guest is well-behaved.
///
/// The ideal (future) flow for a guest->host message is something like
///   - Guest writes (unordered) bytes describing a work item into a buffer
///   - Guest reveals buffer via a release-store of a pointer into an
///     MMIO ring-buffer
///   - Host acquire-loads the buffer pointer from the "MMIO" ring
///     buffer
///   - Host (unordered) reads the bytes from the buffer
///   - Host performs validation of those bytes and uses them
///
/// Unfortunately, there appears to be no way to do this with defined
/// behaviour in present Rust (see
/// e.g. <https://github.com/rust-lang/unsafe-code-guidelines/issues/152>).
/// Rust does not yet have its own defined memory model, but in the
/// interim, it is widely treated as inheriting the current C/C++
/// memory models.  The most immediate problem is that regardless of
/// anything else, under those memory models \[1, p. 17-18; 2, p. 88\],
///
///   > The execution of a program contains a _data race_ if it
///   > contains two [C++23: "potentially concurrent"] conflicting
///   > actions [C23: "in different threads"], at least one of which
///   > is not atomic, and neither happens before the other [C++23: ",
///   > except for the special case for signal handlers described
///   > below"].  Any such data race results in undefined behavior.
///
/// Consequently, if a misbehaving guest fails to correctly
/// synchronize its stores with the host, the host's innocent loads
/// will trigger undefined behaviour for the entire program, including
/// the host.  Note that this also applies if the guest makes an
/// unsynchronized read of a location that the host is writing!
///
/// Despite Rust's de jure inheritance of the C memory model at the
/// present time, the compiler in many cases de facto adheres to LLVM
/// semantics, so it is worthwhile to consider what LLVM does in this
/// case as well.  According to the the LangRef \[3\] memory model,
/// loads which are involved in a race that includes at least one
/// non-atomic access (whether the load or a store) return `undef`,
/// making them roughly equivalent to reading uninitialized
/// memory. While this is much better, it is still bad.
///
/// Considering a different direction, recent C++ papers have seemed
/// to lean towards using `volatile` for similar use cases. For
/// example, in P1152R0 \[4\], JF Bastien notes that
///
///   > We’ve shown that volatile is purposely defined to denote
///   > external modifications. This happens for:
///   >   - Shared memory with untrusted code, where volatile is the
///   >     right way to avoid time-of-check time-of-use (ToCToU)
///   >     races which lead to security bugs such as \[PWN2OWN\] and
///   >     \[XENXSA155\].
///
/// Unfortunately, although this paper was adopted for C++20 (and,
/// sadly, mostly un-adopted for C++23, although that does not concern
/// us), the paper did not actually redefine volatile accesses or data
/// races to prevent volatile accesses from racing with other accesses
/// and causing undefined behaviour.  P1382R1 \[5\] would have amended
/// the wording of the data race definition to specifically exclude
/// volatile, but, unfortunately, despite receiving a
/// generally-positive reception at its first WG21 meeting more than
/// five years ago, it has not progressed.
///
/// Separately from the data race issue, there is also a concern that
/// according to the various memory models in use, there may be ways
/// in which the guest can semantically obtain uninitialized memory
/// and write it into the shared buffer, which may also result in
/// undefined behaviour on reads.  The degree to which this is a
/// concern is unclear, however, since it is unclear to what degree
/// the Rust abstract machine's conception of uninitialized memory
/// applies to the sandbox.  Returning briefly to the LLVM level,
/// rather than the Rust level, this, combined with the fact that
/// racing loads in LLVM return `undef`, as discussed above, we would
/// ideally `llvm.freeze` the result of any load out of the sandbox.
///
/// It would furthermore be ideal if we could run the message
/// decoder directly on the guest memory, in order to avoid
/// unnecessary copies.  That is unfortunately probably not viable at
/// the present time: because the decoder doesn't use atomic or
/// volatile accesses, it is likely to introduce double-read
/// vulnerabilities.
///
/// In short, none of the Rust-level operations available to us do the
/// right thing, at the Rust spec level or the LLVM spec level. Our
/// major remaining options are therefore:
///   - Choose one of the options that is available to us, and accept
///     that we are doing something unsound according to the spec, but
///     hope that no reasonable compiler could possibly notice.
///   - Use inline assembly per architecture, for which we would only
///     need to worry about the _architecture_'s memory model (which
///     is far less demanding).
///
/// The leading candidate for the first option would seem to be to
/// simply use volatile accesses; there seems to be wide agreement
/// that this _should_ be a valid use case for them (even if it isn't
/// now), and projects like Linux and rust-vmm already use C11
/// `volatile` for this purpose.  It is also worth noting that because
/// we still do need to synchronize with the guest when it _is_ being
/// well-behaved, we would ideally use volatile acquire loads and
/// volatile release stores for interacting with the stack pointer in
/// the guest in this case.  Unfortunately, while those operations are
/// defined in LLVM, they are not presently exposed to Rust. While
/// atomic fences that are not associated with memory accesses
/// ([`std::sync::atomic::fence`]) might at first glance seem to help with
/// this problem, they unfortunately do not \[6\]:
///
///    > A fence ‘A’ which has (at least) Release ordering semantics,
///    > synchronizes with a fence ‘B’ with (at least) Acquire
///    > semantics, if and only if there exist operations X and Y,
///    > both operating on some atomic object ‘M’ such that A is
///    > sequenced before X, Y is sequenced before B and Y observes
///    > the change to M. This provides a happens-before dependence
///    > between A and B.
///
/// Note that the X and Y must be to an _atomic_ object.
///
/// We consequently assume that there has been a strong architectural
/// fence on a vmenter/vmexit between data being read and written.
/// This is unsafe (not guaranteed in the type system)!
///
/// \[1\] N3047 C23 Working Draft. <https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3047.pdf>
/// \[2\] N4950 C++23 Working Draft. <https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2023/n4950.pdf>
/// \[3\] LLVM Language Reference Manual, Memory Model for Concurrent Operations. <https://llvm.org/docs/LangRef.html#memmodel>
/// \[4\] P1152R0: Deprecating `volatile`. JF Bastien. <https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2018/p1152r0.html>
/// \[5\] P1382R1: `volatile_load<T>` and `volatile_store<T>`. JF Bastien, Paul McKenney, Jeffrey Yasskin, and the indefatigable TBD. <https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2019/p1382r1.pdf>
/// \[6\] Documentation for std::sync::atomic::fence. <https://doc.rust-lang.org/std/sync/atomic/fn.fence.html>
///
/// # Note \[Keeping mappings in sync between userspace and the guest\]
///
/// When using this structure with mshv on Linux, it is necessary to
/// be a little bit careful: since the hypervisor is not directly
/// integrated with the host kernel virtual memory subsystem, it is
/// easy for the memory region in userspace to get out of sync with
/// the memory region mapped into the guest.  Generally speaking, when
/// the [`SharedMemory`] is mapped into a partition, the MSHV kernel
/// module will call `pin_user_pages(FOLL_PIN|FOLL_WRITE)` on it,
/// which will eagerly do any CoW, etc needing to obtain backing pages
/// pinned in memory, and then map precisely those backing pages into
/// the virtual machine. After that, the backing pages mapped into the
/// VM will not change until the region is unmapped or remapped.  This
/// means that code in this module needs to be very careful to avoid
/// changing the backing pages of the region in the host userspace,
/// since that would result in hyperlight-host's view of the memory
/// becoming completely divorced from the view of the VM.
#[derive(Clone, Debug)]
pub struct HostSharedMemory {
    region: Arc<HostMapping>,
    lock: Arc<RwLock<()>>,
    window: Option<Arc<HostWindow>>,
    bounds: Option<Range<usize>>,
}
unsafe impl Send for HostSharedMemory {}

/// Proof that this mapping's scratch is leased. Dropping it ends the lease.
#[derive(Debug)]
pub(crate) struct ScratchLeaseToken(Arc<AtomicU8>);

/// Reservation authority without byte access to the mapping.
#[cfg(test)]
pub(crate) struct ScratchReservation(Arc<AtomicU8>);

#[cfg(test)]
impl ScratchReservation {
    pub(crate) fn acquire(&self) -> Result<ScratchLeaseToken> {
        ScratchLeaseToken::acquire(&self.0)
    }
}

impl ScratchLeaseToken {
    fn acquire(phase: &Arc<AtomicU8>) -> Result<Self> {
        phase
            .compare_exchange(FREE, RESERVED, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| SharedMemoryError::ScratchLeaseHeld)?;
        Ok(Self(phase.clone()))
    }
}

const FREE: u8 = 0;
const RESERVED: u8 = 1;
const PARTITIONED: u8 = 2;

#[derive(Debug)]
struct WindowMutex(
    #[cfg(loom)] loom::sync::Mutex<()>,
    #[cfg(not(loom))] parking_lot::Mutex<()>,
);

#[cfg(loom)]
type WindowMutexGuard<'a> = loom::sync::MutexGuard<'a, ()>;
#[cfg(not(loom))]
type WindowMutexGuard<'a> = parking_lot::MutexGuard<'a, ()>;

impl WindowMutex {
    fn new() -> Self {
        #[cfg(loom)]
        {
            Self(loom::sync::Mutex::new(()))
        }
        #[cfg(not(loom))]
        {
            Self(parking_lot::Mutex::new(()))
        }
    }

    fn lock(&self) -> WindowMutexGuard<'_> {
        #[cfg(loom)]
        {
            self.0.lock().unwrap()
        }
        #[cfg(not(loom))]
        {
            self.0.lock()
        }
    }

    #[cfg(all(test, not(loom)))]
    fn try_lock(&self) -> Option<WindowMutexGuard<'_>> {
        self.0.try_lock()
    }
}

#[derive(Debug)]
struct HostWindow {
    bytes: Range<usize>,
    access: WindowMutex,
    runs: Arc<ScratchRuns>,
    _reservation: Arc<ScratchLeaseToken>,
}

/// Active guest-run and disjoint host-window permits (`0..=isize::MAX`), or `FROZEN` (`isize::MIN`).
#[derive(Debug)]
struct ScratchRuns(AtomicIsize);

const FROZEN: isize = isize::MIN;

struct ScratchUse<'a>(&'a ScratchRuns);

impl Drop for ScratchUse<'_> {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ScratchRuns {
    fn new() -> Self {
        Self(AtomicIsize::new(0))
    }

    fn enter(&self) -> Result<ScratchUse<'_>> {
        let mut n = self.0.load(Ordering::Acquire);
        loop {
            if n == FROZEN {
                return Err(SharedMemoryError::ScratchAccessConflict);
            }
            debug_assert!(n >= 0);
            let next = n
                .checked_add(1)
                .ok_or(SharedMemoryError::ScratchAccessConflict)?;
            match self
                .0
                .compare_exchange_weak(n, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(current) => n = current,
            }
        }
        Ok(ScratchUse(self))
    }
}

/// Read authority over a stopped partition. Existing windows keep their reservation.
#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[allow(dead_code)]
pub(crate) struct FrozenScratch {
    owner: HostSharedMemory,
    window: Arc<HostWindow>,
    retired: bool,
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[allow(dead_code)]
impl FrozenScratch {
    #[cfg(test)]
    pub(crate) fn copy_to_slice(&self, dst: &mut [u8], offset: usize) -> Result<()> {
        bounds_check!(offset, dst.len(), self.owner.mem_size());
        // SAFETY: PARTITIONED excludes unrestricted access. FROZEN excludes
        // every window copy and guest run. The guard owns the mapping and lease.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.owner.base_ptr().add(offset),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Ok(())
    }

    /// Borrow the stopped scratch mapping as a read-only slice while `FROZEN` holds.
    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn with_slice<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        // SAFETY: `PARTITIONED` excludes unrestricted `HostSharedMemory` access, and
        // `FROZEN` excludes every window copy and guest run for the lifetime of `self`.
        let slice =
            unsafe { std::slice::from_raw_parts(self.owner.base_ptr(), self.owner.mem_size()) };
        f(slice)
    }

    /// Stale windows may outlive their VM but cannot access the retired partition.
    #[cfg(test)]
    pub(crate) fn retire(mut self) {
        self.retired = true;
    }
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
impl Drop for FrozenScratch {
    fn drop(&mut self) {
        if !self.retired {
            self.window.runs.0.store(0, Ordering::Release);
        }
    }
}

enum AccessGuard<'a> {
    Shared {
        _guard: std::sync::RwLockReadGuard<'a, ()>,
    },
    Window {
        _guard: WindowMutexGuard<'a>,
        _host: ScratchUse<'a>,
    },
}

impl ScratchLeaseToken {
    /// Whether this token reserves the scratch of `mem`.
    pub(crate) fn guards(&self, mem: &HostSharedMemory) -> bool {
        Arc::ptr_eq(&self.0, &mem.region.lease)
    }
}

impl Drop for ScratchLeaseToken {
    fn drop(&mut self) {
        self.0.store(FREE, Ordering::Release);
    }
}

impl HostSharedMemory {
    #[cfg(any(
        test,
        all(kvm, target_arch = "x86_64"),
        all(mshv3, target_arch = "x86_64"),
        all(hvf, target_arch = "aarch64")
    ))]
    #[allow(dead_code)]
    pub(crate) fn freeze_partition(&self, control: &Self) -> Result<FrozenScratch> {
        let window = control
            .window
            .as_ref()
            .ok_or(SharedMemoryError::InvalidScratchWindow)?;
        if self.window.is_some() || self.bounds.is_some() || !window._reservation.guards(self) {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        window
            .runs
            .0
            .compare_exchange(0, FROZEN, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| SharedMemoryError::ScratchAccessConflict)?;
        Ok(FrozenScratch {
            owner: self.clone(),
            window: window.clone(),
            retired: false,
        })
    }

    /// Return a clone whose checked accesses are restricted to `bytes`.
    #[allow(dead_code)]
    pub(crate) fn bounded(&self, bytes: Range<usize>) -> Result<Self> {
        if bytes.start > bytes.end || bytes.end > self.mem_size() {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        if let Some(existing) = &self.bounds
            && (bytes.start < existing.start || bytes.end > existing.end)
        {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        if let Some(window) = &self.window
            && (bytes.start < window.bytes.start || bytes.end > window.bytes.end)
        {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        Ok(Self {
            region: self.region.clone(),
            lock: self.lock.clone(),
            window: self.window.clone(),
            bounds: Some(bytes),
        })
    }

    /// Authorize VM entry on the mapping reserved by this window.
    #[cfg(any(test, smp_backend))]
    pub(crate) fn with_partition_run<T>(&self, f: impl FnOnce() -> T) -> Result<T> {
        let window = self
            .window
            .as_ref()
            .ok_or(SharedMemoryError::InvalidScratchWindow)?;
        let _guest = window.runs.enter()?;
        Ok(f())
    }

    /// Partition the mapping once. Each window and its clones share one lock.
    pub(crate) fn partition(
        &self,
        token: ScratchLeaseToken,
        windows: &[Range<usize>],
    ) -> Result<Vec<Self>> {
        if !token.guards(self) || self.window.is_some() || self.bounds.is_some() {
            return Err(SharedMemoryError::ScratchLeaseHeld);
        }
        if windows.is_empty() {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        let mut ordered: Vec<_> = windows.iter().collect();
        ordered.sort_unstable_by_key(|r| r.start);
        let mut previous_end = 0;
        for r in ordered {
            if r.start >= r.end || r.start < previous_end || r.end > self.mem_size() {
                return Err(SharedMemoryError::InvalidScratchWindow);
            }
            previous_end = r.end;
        }
        // Drain operations that observed RESERVED before publishing PARTITIONED.
        let _guard = self.lock.try_write()?;
        token.0.store(PARTITIONED, Ordering::Release);
        let token = Arc::new(token);
        let runs = Arc::new(ScratchRuns::new());
        Ok(windows
            .iter()
            .map(|bytes| Self {
                region: self.region.clone(),
                lock: self.lock.clone(),
                window: Some(Arc::new(HostWindow {
                    bytes: bytes.clone(),
                    access: WindowMutex::new(),
                    runs: runs.clone(),
                    _reservation: token.clone(),
                })),
                bounds: None,
            })
            .collect())
    }

    fn access(&self, offset: usize, len: usize) -> Result<AccessGuard<'_>> {
        if let Some(bounds) = &self.bounds
            && (offset < bounds.start || offset.checked_add(len).is_none_or(|end| end > bounds.end))
        {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        if let Some(window) = &self.window {
            if offset < window.bytes.start
                || offset
                    .checked_add(len)
                    .is_none_or(|end| end > window.bytes.end)
            {
                return Err(SharedMemoryError::InvalidScratchWindow);
            }
            return Ok(AccessGuard::Window {
                _guard: window.access.lock(),
                _host: window.runs.enter()?,
            });
        }
        let guard = self.lock.try_read()?;
        self.region.allow_unrestricted_access()?;
        Ok(AccessGuard::Shared { _guard: guard })
    }

    /// Read a [`Pod`] value of type `T`, whose representation is the same
    /// between the sandbox and the host.
    pub fn read<T: Pod>(&self, offset: usize) -> Result<T> {
        bounds_check!(offset, std::mem::size_of::<T>(), self.mem_size());
        let mut ret = T::zeroed();
        self.copy_to_slice(bytemuck::bytes_of_mut(&mut ret), offset)?;
        Ok(ret)
    }

    /// Write a [`Pod`] value of type `T`, whose representation is the same
    /// between the sandbox and the host.
    pub fn write<T: Pod>(&self, offset: usize, data: T) -> Result<()> {
        bounds_check!(offset, std::mem::size_of::<T>(), self.mem_size());
        self.copy_from_slice(bytemuck::bytes_of(&data), offset)
    }

    fn with_atomic<A: AtomicAccess, R>(&self, offset: usize, f: impl FnOnce(&A) -> R) -> Result<R> {
        bounds_check!(offset, size_of::<A>(), self.mem_size());
        let ptr = self.base_ptr().wrapping_add(offset);
        if !(ptr as usize).is_multiple_of(align_of::<A>()) {
            return Err(SharedMemoryError::AtomicAccessUnaligned(
                offset,
                align_of::<A>(),
            ));
        }

        let _guard = self.access(offset, size_of::<A>())?;

        // SAFETY: The bounds and alignment checks cover an A within the mapping.
        // AtomicAccess is sealed to integer atomics, whose bit patterns are valid.
        let atomic = unsafe { &*ptr.cast::<A>() };
        Ok(f(atomic))
    }

    /// Load an integer atomic at `offset` with `ordering`.
    pub fn load_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        ordering: Ordering,
    ) -> Result<A::Value> {
        if matches!(ordering, Ordering::Release | Ordering::AcqRel) {
            return Err(SharedMemoryError::InvalidAtomicLoadOrdering(ordering));
        }
        self.with_atomic::<A, _>(offset, |a| a.load(ordering))
    }

    /// Store an integer atomic at `offset` with `ordering`.
    pub fn store_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<()> {
        if matches!(ordering, Ordering::Acquire | Ordering::AcqRel) {
            return Err(SharedMemoryError::InvalidAtomicStoreOrdering(ordering));
        }
        self.with_atomic::<A, _>(offset, |a| a.store(value, ordering))
    }

    /// Atomically bitwise-OR `value` into an integer atomic at `offset` with `ordering`.
    pub fn fetch_or_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<A::Value> {
        self.with_atomic::<A, _>(offset, |a| a.fetch_or(value, ordering))
    }

    /// Atomically bitwise-AND `value` into an integer atomic at `offset` with `ordering`.
    pub fn fetch_and_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<A::Value> {
        self.with_atomic::<A, _>(offset, |a| a.fetch_and(value, ordering))
    }

    /// Atomically swap `value` into an integer atomic at `offset` with `ordering`.
    pub fn swap_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<A::Value> {
        self.with_atomic::<A, _>(offset, |a| a.swap(value, ordering))
    }

    /// Atomically wrapping-add `value` into an integer atomic at `offset` with `ordering`.
    pub fn fetch_add_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<A::Value> {
        self.with_atomic::<A, _>(offset, |a| a.fetch_add(value, ordering))
    }

    /// Atomically wrapping-subtract `value` from an integer atomic at `offset` with `ordering`.
    pub fn fetch_sub_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        value: A::Value,
        ordering: Ordering,
    ) -> Result<A::Value> {
        self.with_atomic::<A, _>(offset, |a| a.fetch_sub(value, ordering))
    }

    /// Atomically compare with `current` and replace with `new` on match at `offset`.
    pub fn compare_exchange_atomic<A: AtomicAccess>(
        &self,
        offset: usize,
        current: A::Value,
        new: A::Value,
        success: Ordering,
        failure: Ordering,
    ) -> Result<std::result::Result<A::Value, A::Value>> {
        if matches!(failure, Ordering::Release | Ordering::AcqRel) {
            return Err(SharedMemoryError::InvalidAtomicLoadOrdering(failure));
        }
        self.with_atomic::<A, _>(offset, |a| {
            a.compare_exchange(current, new, success, failure)
        })
    }

    /// Run `f` with the contents as a plain slice. The write lock keeps every
    /// other host access to this memory out until `f` returns.
    pub(crate) fn with_exclusive_contents<T>(&self, f: impl FnOnce(&[u8]) -> T) -> Result<T> {
        if self.window.is_some() || self.bounds.is_some() {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        let guard = self.lock.try_write()?;
        self.region.allow_unrestricted_access()?;
        let exclusive = ExclusiveSharedMemory {
            region: self.region.clone(),
        };
        let ret = f(exclusive.as_slice());
        drop(exclusive);
        drop(guard);
        Ok(ret)
    }

    /// Copy the contents of the slice into the sandbox at the
    /// specified offset
    pub fn copy_to_slice(&self, slice: &mut [u8], offset: usize) -> Result<()> {
        bounds_check!(offset, slice.len(), self.mem_size());
        let base = self.base_ptr().wrapping_add(offset);
        let guard = self.access(offset, slice.len())?;

        const CHUNK: usize = size_of::<u128>();
        let len = slice.len();
        let mut i = 0;

        // Handle unaligned head bytes until we reach u128 alignment.
        // Note: align_offset can return usize::MAX if alignment is impossible.
        // In that case, head_len = len via .min(), so we fall back to byte-by-byte
        // operations for the entire slice.
        let align_offset = base.align_offset(align_of::<u128>());
        let head_len = align_offset.min(len);
        while i < head_len {
            unsafe {
                slice[i] = base.add(i).read_volatile();
            }
            i += 1;
        }

        // Read aligned u128 chunks
        // SAFETY: After processing head_len bytes, base.add(i) is u128-aligned.
        // We use write_unaligned for the destination since the slice may not be u128-aligned.
        let dst = slice.as_mut_ptr();
        while i + CHUNK <= len {
            unsafe {
                let value = (base.add(i) as *const u128).read_volatile();
                std::ptr::write_unaligned(dst.add(i) as *mut u128, value);
            }
            i += CHUNK;
        }

        // Handle remaining tail bytes
        while i < len {
            unsafe {
                slice[i] = base.add(i).read_volatile();
            }
            i += 1;
        }

        drop(guard);
        Ok(())
    }

    /// Copy the contents of the sandbox at the specified offset into
    /// the slice
    pub fn copy_from_slice(&self, slice: &[u8], offset: usize) -> Result<()> {
        bounds_check!(offset, slice.len(), self.mem_size());
        let base = self.base_ptr().wrapping_add(offset);
        let guard = self.access(offset, slice.len())?;

        const CHUNK: usize = size_of::<u128>();
        let len = slice.len();
        let mut i = 0;

        // Handle unaligned head bytes until we reach u128 alignment.
        // Note: align_offset can return usize::MAX if alignment is impossible.
        // In that case, head_len = len via .min(), so we fall back to byte-by-byte
        // operations for the entire slice.
        let align_offset = base.align_offset(align_of::<u128>());
        let head_len = align_offset.min(len);
        while i < head_len {
            unsafe {
                base.add(i).write_volatile(slice[i]);
            }
            i += 1;
        }

        // Write aligned u128 chunks
        // SAFETY: After processing head_len bytes, base.add(i) is u128-aligned.
        // We use read_unaligned for the source since the slice may not be u128-aligned.
        let src = slice.as_ptr();
        while i + CHUNK <= len {
            unsafe {
                let value = std::ptr::read_unaligned(src.add(i) as *const u128);
                (base.add(i) as *mut u128).write_volatile(value);
            }
            i += CHUNK;
        }

        // Handle remaining tail bytes
        while i < len {
            unsafe {
                base.add(i).write_volatile(slice[i]);
            }
            i += 1;
        }

        drop(guard);
        Ok(())
    }

    /// Fill the memory in the range `[offset, offset + len)` with `value`
    #[instrument(err(Debug), skip_all, parent = Span::current(), level= "Trace")]
    pub fn fill(&mut self, value: u8, offset: usize, len: usize) -> Result<()> {
        bounds_check!(offset, len, self.mem_size());
        let base = self.base_ptr().wrapping_add(offset);
        let guard = self.access(offset, len)?;

        const CHUNK: usize = size_of::<u128>();
        let value_u128 = u128::from_ne_bytes([value; CHUNK]);
        let mut i = 0;

        // Handle unaligned head bytes until we reach u128 alignment.
        // Note: align_offset can return usize::MAX if alignment is impossible.
        // In that case, head_len = len via .min(), so we fall back to byte-by-byte
        // operations for the entire slice.
        let align_offset = base.align_offset(align_of::<u128>());
        let head_len = align_offset.min(len);
        while i < head_len {
            unsafe {
                base.add(i).write_volatile(value);
            }
            i += 1;
        }

        // Write aligned u128 chunks
        // SAFETY: After processing head_len bytes, base.add(i) is u128-aligned
        while i + CHUNK <= len {
            unsafe {
                (base.add(i) as *mut u128).write_volatile(value_u128);
            }
            i += CHUNK;
        }

        // Handle remaining tail bytes
        while i < len {
            unsafe {
                base.add(i).write_volatile(value);
            }
            i += 1;
        }

        drop(guard);
        Ok(())
    }
}

impl HostSharedMemory {
    /// Take the single scratch lease of this mapping and all its clones.
    pub(crate) fn acquire_scratch_lease(&self) -> Result<ScratchLeaseToken> {
        ScratchLeaseToken::acquire(&self.region.lease)
    }

    #[cfg(test)]
    pub(crate) fn scratch_reservation(&self) -> ScratchReservation {
        ScratchReservation(self.region.lease.clone())
    }

    pub(crate) fn zero_in_place(&mut self) -> Result<()> {
        self.with_exclusivity(|bytes| bytes.fill(0))
    }

    /// `MADV_DONTNEED` keeps the mapping and supplies zeroed pages on next access.
    /// The caller must use KVM, whose MMU notifiers invalidate guest mappings.
    #[cfg(kvm)]
    pub(crate) fn discard_pages(&mut self) -> Result<()> {
        let _guard = self.lock.try_write()?;
        self.region.allow_unrestricted_access()?;
        // SAFETY: The write lock covers this private anonymous mapping.
        let ret = unsafe {
            libc::madvise(
                self.region.ptr() as *mut libc::c_void,
                self.region.size(),
                libc::MADV_DONTNEED,
            )
        };
        if ret != 0 {
            return Err(SharedMemoryError::MadviseFailed(Error::last_os_error()));
        }
        Ok(())
    }
}

impl SharedMemory for HostSharedMemory {
    fn region(&self) -> &HostMapping {
        &self.region
    }
    fn with_exclusivity<T, F: FnOnce(&mut [u8]) -> T>(&mut self, f: F) -> Result<T> {
        if self.window.is_some() || self.bounds.is_some() {
            return Err(SharedMemoryError::InvalidScratchWindow);
        }
        let _guard = self.lock.try_write()?;
        self.region.allow_unrestricted_access()?;
        // SAFETY: The guard excludes guest execution and all shared accesses.
        Ok(f(unsafe {
            std::slice::from_raw_parts_mut(self.base_ptr(), self.mem_size())
        }))
    }
}

/// Map `len` bytes of `file` at `offset` between two guard pages.
#[cfg(unix)]
fn map_file_range(
    file: &std::fs::File,
    offset: usize,
    len: usize,
    prot: libc::c_int,
) -> Result<Arc<HostMapping>> {
    use std::os::unix::io::AsRawFd;

    use libc::{
        MAP_ANONYMOUS, MAP_FAILED, MAP_FIXED, MAP_NORESERVE, MAP_PRIVATE, PROT_NONE, mmap, off_t,
        size_t,
    };

    let offset = off_t::try_from(offset).map_err(|_| {
        SharedMemoryError::MemoryRequest(offset, 0, off_t::MAX as usize, page_size::get())
    })?;
    let total_size =
        len.checked_add(2 * page_size::get())
            .ok_or(SharedMemoryError::MemoryRequest(
                len,
                0,
                usize::MAX - 2 * page_size::get(),
                1,
            ))?;

    let fd = file.as_raw_fd();
    let page = page_size::get();
    #[cfg(all(unix, not(miri), not(loom)))]
    let align_offset =
        (len >= GUEST_MEMORY_ALIGNMENT).then_some((offset as usize) % GUEST_MEMORY_ALIGNMENT);
    #[cfg(not(all(unix, not(miri), not(loom))))]
    let align_offset: Option<usize> = None;

    let reserve_size = match align_offset {
        Some(_) => total_size.checked_add(GUEST_MEMORY_ALIGNMENT).ok_or(
            SharedMemoryError::MemoryRequest(
                len,
                0,
                usize::MAX - 2 * page - GUEST_MEMORY_ALIGNMENT,
                1,
            ),
        )?,
        None => total_size,
    };

    // 1. Reserve the full `[guard][blob][guard]` address range as
    //    one anonymous `PROT_NONE` mapping. This pins the layout
    //    and gives us a single RAII owner for the whole region.
    // SAFETY: anonymous `mmap` with a null address has no
    // preconditions; the kernel picks the address.
    let raw_base = unsafe {
        mmap(
            null_mut(),
            reserve_size as size_t,
            PROT_NONE,
            MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE,
            -1,
            0 as off_t,
        )
    };
    if raw_base == MAP_FAILED {
        return Err(SharedMemoryError::MmapFailed(
            std::io::Error::last_os_error().raw_os_error(),
        ));
    }
    let reservation = Mmap {
        base: raw_base,
        len: reserve_size,
    };
    let head = match align_offset {
        Some(target_mod) => {
            let usable = raw_base as usize + page;
            (target_mod + GUEST_MEMORY_ALIGNMENT - usable % GUEST_MEMORY_ALIGNMENT)
                % GUEST_MEMORY_ALIGNMENT
        }
        None => 0,
    };
    // SAFETY: `head <= reserve_size - total_size`, keeping `aligned_base..aligned_base + total_size` inside `reservation`.
    let aligned_base = unsafe { (raw_base as *mut u8).add(head) };

    // 2. Overlay the file content on the middle slot with
    //    `MAP_FIXED`. `MAP_PRIVATE` keeps the mapping detached
    //    from the underlying file.
    // SAFETY: `total_size = len + 2 * page`, so `aligned_base + page` is in-bounds.
    let usable_ptr = unsafe { aligned_base.add(page) };
    // SAFETY: `usable_ptr..usable_ptr + len` lies entirely within
    // the reservation owned by `reservation`. `MAP_FIXED`
    // replaces that sub-range in place; on failure the
    // surrounding anonymous mapping is unaffected and
    // `reservation` releases it on drop.
    let mapped = unsafe {
        mmap(
            usable_ptr as *mut c_void,
            len as size_t,
            prot,
            MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE,
            fd,
            offset,
        )
    };
    if mapped == MAP_FAILED {
        return Err(SharedMemoryError::MmapFailed(
            std::io::Error::last_os_error().raw_os_error(),
        ));
    }

    // 3. The first and last pages keep their `PROT_NONE` from the
    //    anonymous reservation, so no extra `mprotect` is needed.

    #[allow(clippy::arc_with_non_send_sync)]
    Ok(Arc::new(HostMapping {
        base: aligned_base,
        len: total_size,
        _reservation: reservation,
        lease: Arc::new(AtomicU8::new(FREE)),
    }))
}

/// A ReadonlySharedMemory is a different kind of shared memory,
/// separate from the exclusive/host/guest lifecycle, used to
/// represent read-only mappings of snapshot pages into the guest
/// efficiently.
#[derive(Clone, Debug)]
pub struct ReadonlySharedMemory {
    region: Arc<HostMapping>,
    /// Number of bytes from the start of the blob that `mapping_at`
    /// exposes to the guest. Production callers pass the size of the
    /// guest-visible prefix of the snapshot blob; the remainder of
    /// the blob is the page-table tail that lives only host-side.
    guest_mapped_size: usize,
}
// Safety: HostMapping is only non-Send/Sync (causing
// ReadonlySharedMemory to not be automatically Send/Sync) because raw
// pointers are not ("as a lint", as the Rust docs say). We don't want
// to mark HostMapping Send/Sync immediately, because that could
// socially imply that it's "safe" to use unsafe accesses from
// multiple threads at once in more cases, including ones that don't
// actually ensure immutability/synchronisation. Since
// ReadonlySharedMemory can only be accessed by reading, and reading
// concurrently from multiple threads is not racy,
// ReadonlySharedMemory can be Send and Sync.
unsafe impl Send for ReadonlySharedMemory {}
unsafe impl Sync for ReadonlySharedMemory {}

impl ReadonlySharedMemory {
    #[cfg(any(test, hvf))]
    pub(crate) fn from_bytes(contents: &[u8], guest_mapped_size: usize) -> Result<Self> {
        if guest_mapped_size > contents.len() || !guest_mapped_size.is_multiple_of(page_size::get())
        {
            return Err(SharedMemoryError::MemoryRequest(
                guest_mapped_size,
                0,
                contents.len(),
                page_size::get(),
            ));
        }
        let mut anon =
            ExclusiveSharedMemory::new(contents.len().next_multiple_of(page_size::get()))?;
        anon.copy_from_slice(contents, 0)?;
        anon.freeze(guest_mapped_size)
    }

    /// The number of bytes that should be mapped into guest PA space.
    pub(crate) fn guest_mapped_size(&self) -> usize {
        self.guest_mapped_size
    }

    /// Create a `ReadonlySharedMemory` backed by a file on disk.
    ///
    /// The file's length must be a non-zero multiple of `PAGE_SIZE`.
    /// `guest_mapped_size` must be a multiple of `PAGE_SIZE` no greater
    /// than the file's length.
    pub(crate) fn from_file(file: &std::fs::File, guest_mapped_size: usize) -> Result<Self> {
        let len: usize = file
            .metadata()
            .map_err(SharedMemoryError::FileMetadata)?
            .len()
            .try_into()
            .map_err(SharedMemoryError::FileTooLarge)?;

        if len == 0 || !len.is_multiple_of(page_size::get()) {
            return Err(SharedMemoryError::MemoryRequest(
                len,
                0,
                usize::MAX,
                page_size::get(),
            ));
        }

        if guest_mapped_size > len || !guest_mapped_size.is_multiple_of(page_size::get()) {
            return Err(SharedMemoryError::MemoryRequest(
                guest_mapped_size,
                0,
                len,
                page_size::get(),
            ));
        }

        let region = Self::map_file(file, len)?;
        let memory = Self {
            region,
            guest_mapped_size,
        };
        sync_instr_cache(&memory, guest_mapped_size)?;

        Ok(memory)
    }

    /// Linux: reserve `[guard][blob][guard]` as one anonymous
    /// `PROT_NONE` mapping, then `MAP_FIXED` the file over the
    /// middle slot.
    #[cfg(unix)]
    fn map_file(file: &std::fs::File, len: usize) -> Result<Arc<HostMapping>> {
        //    MSHV's map_user_memory requires host-writable pages
        //    (the kernel module calls `pin_user_pages(FOLL_PIN|FOLL_WRITE)`
        //    on the region when it is mapped into the partition).
        //    KVM accepts read-only host pages for read-only guest slots.
        #[cfg(mshv3)]
        let file_prot = libc::PROT_READ | libc::PROT_WRITE;
        #[cfg(not(mshv3))]
        let file_prot = libc::PROT_READ;
        map_file_range(file, 0, len, file_prot)
    }

    /// Windows: reserve `[guard][blob][guard]` as one
    /// `VirtualAlloc2` placeholder, split the middle slot out, and
    /// `MapViewOfFile3` the file over the middle slot.
    #[cfg(target_os = "windows")]
    fn map_file(file: &std::fs::File, len: usize) -> Result<Arc<HostMapping>> {
        use std::os::windows::io::AsRawHandle;

        let total_size =
            len.checked_add(2 * page_size::get())
                .ok_or(SharedMemoryError::MemoryRequest(
                    len,
                    0,
                    usize::MAX - 2 * page_size::get(),
                    1,
                ))?;

        let file_handle: HANDLE = file.as_raw_handle();

        // 1. Reserve the full `[guard][blob][guard]` address range
        //    as one `VirtualAlloc2` placeholder.
        let whole = Placeholder::reserve(total_size)?;

        // 2. Split the placeholder into three adjacent slots. The
        //    leading and trailing slots stay unmapped and act as
        //    guard pages. The middle slot will receive the file view.
        let (leading, middle, trailing) = whole.split_into_three(page_size::get(), len)?;

        // 3. Create a read-only file mapping section over the file.
        // SAFETY: `file_handle` is a valid file HANDLE borrowed from
        // `file` for the duration of this call. `CreateFileMappingA`
        // returns a new handle that we wrap in `FileMapping` below.
        let raw_handle = unsafe {
            CreateFileMappingA(
                file_handle,
                std::ptr::null_mut(),
                PAGE_READONLY as u32,
                0,
                0,
                PCSTR::null(),
            )
        };
        if raw_handle.is_null() {
            return Err(windows_result::Error::from_thread().into());
        }
        let file_mapping = FileMapping(raw_handle);

        // 4. Replace the middle placeholder slot with a view of the
        //    file mapping via `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`.
        let view = middle.map_file_view(raw_handle)?;

        #[allow(clippy::arc_with_non_send_sync)]
        Ok(Arc::new(HostMapping {
            mapping: WindowsMapping::FileBacked {
                leading,
                view,
                trailing,
                file_mapping,
            },
            lease: Arc::new(AtomicU8::new(FREE)),
        }))
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base_ptr(), self.mem_size()) }
    }

    #[cfg(unshared_snapshot_mem)]
    pub(crate) fn copy_to_writable(&self) -> Result<ExclusiveSharedMemory> {
        let mut writable = ExclusiveSharedMemory::new(self.guest_mapped_size)?;
        writable.copy_from_slice(&self.as_slice()[..self.guest_mapped_size], 0)?;
        sync_instr_cache(&writable, self.guest_mapped_size)?;

        Ok(writable)
    }

    #[cfg(not(unshared_snapshot_mem))]
    pub(crate) fn copy_to_slice(&self, slice: &mut [u8], offset: usize) -> Result<()> {
        bounds_check!(offset, slice.len(), self.mem_size());
        slice.copy_from_slice(&self.as_slice()[offset..offset + slice.len()]);
        Ok(())
    }

    #[cfg(any(not(unshared_snapshot_mem), hvf))]
    pub(crate) fn mapping_at(
        &self,
        guest_base: u64,
        region_type: MemoryRegionType,
    ) -> MemoryRegion {
        #[allow(clippy::panic)]
        // This will not ever actually panic: the only place this is
        // called is SnapshotMemoryBacking::mappings, which
        // always calls it with the Snapshot region type.
        if region_type != MemoryRegionType::Snapshot {
            panic!("ReadonlySharedMemory::mapping_at should only be used for Snapshot regions");
        }
        mapping_at(
            self,
            guest_base,
            self.guest_mapped_size(),
            region_type,
            MemoryRegionFlags::READ | MemoryRegionFlags::EXECUTE,
        )
    }
}

impl SharedMemory for ReadonlySharedMemory {
    fn region(&self) -> &HostMapping {
        &self.region
    }
    // Trait defaults work for `base_addr`, `base_ptr`, and
    // `mem_size`: each `ReadonlySharedMemory` has the
    // `[guard][blob][guard]` layout.
    //
    // `host_region_base` differs per Windows mapping flavour:
    //  * `WindowsMapping::Anonymous` (`from_bytes`): file mapping
    //    spans the whole region. Same as the trait default.
    //  * `WindowsMapping::FileBacked` (`from_file`): file mapping
    //    covers only the blob. Expose only the blob to the surrogate.
    #[cfg(windows)]
    fn host_region_base(&self) -> <HostGuestMemoryRegion as MemoryRegionKind>::HostBaseType {
        match &self.region().mapping {
            WindowsMapping::Anonymous { .. } => super::memory_region::HostRegionBase {
                from_handle: self.region().file_mapping_handle().into(),
                handle_base: self.region().ptr() as usize,
                handle_size: self.region().size(),
                offset: page_size::get(),
            },
            WindowsMapping::FileBacked { .. } => super::memory_region::HostRegionBase {
                from_handle: self.region().file_mapping_handle().into(),
                handle_base: self.base_ptr() as usize,
                handle_size: self.mem_size(),
                offset: 0,
            },
        }
    }
    // There's no way to get exclusive (and therefore writable) access
    // to a ReadonlySharedMemory.
    fn with_exclusivity<T, F: FnOnce(&mut [u8]) -> T>(&mut self, _: F) -> Result<T> {
        Err(SharedMemoryError::ReadonlySharedMemoryExclusiveRequest)
    }
    // However, just access to the contents as a slice is doable
    fn with_contents<T, F: FnOnce(&[u8]) -> T>(&mut self, f: F) -> Result<T> {
        Ok(f(self.as_slice()))
    }
}

impl<S: SharedMemory> PartialEq<S> for ReadonlySharedMemory {
    fn eq(&self, other: &S) -> bool {
        self.raw_ptr() == other.raw_ptr()
    }
}

#[cfg(all(kvm, target_arch = "x86_64"))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
impl ReadonlySharedMemory {
    /// Store `contents` in a sealed memfd and map it read-only. The seals
    /// forbid writes, resizing and further sealing, so every private view
    /// of the returned file faults in exactly these bytes.
    pub(crate) fn sealed(contents: &[u8]) -> crate::Result<(Self, std::fs::File)> {
        Self::sealed_padded(contents, contents.len())
    }

    /// Store `contents` zero-padded to page-aligned `padded_len` in a sealed memfd
    /// without allocating an intermediate full-size copy on the host heap.
    pub(crate) fn sealed_padded(
        contents: &[u8],
        padded_len: usize,
    ) -> crate::Result<(Self, std::fs::File)> {
        use std::os::unix::fs::FileExt;

        let page = page_size::get();
        if padded_len == 0 || contents.len() > padded_len || !padded_len.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(padded_len, 0, usize::MAX, page).into());
        }
        Self::sealed_with_writer(padded_len, |file| {
            let mut tail = [0u8; 4096];
            for (i, chunk) in contents.chunks(page).enumerate() {
                if !chunk.iter().any(|&b| b != 0) {
                    continue;
                }
                let off = (i * page) as u64;
                if chunk.len() == page {
                    file.write_all_at(chunk, off)?;
                } else if page <= tail.len() {
                    tail[..chunk.len()].copy_from_slice(chunk);
                    tail[chunk.len()..page].fill(0);
                    file.write_all_at(&tail[..page], off)?;
                } else {
                    let mut padded = vec![0u8; page];
                    padded[..chunk.len()].copy_from_slice(chunk);
                    file.write_all_at(&padded, off)?;
                }
            }
            Ok(())
        })
    }

    /// Create, populate via `populate`, seal, and map a `padded_len` read-only memfd.
    pub(crate) fn sealed_with_writer(
        padded_len: usize,
        populate: impl FnOnce(&std::fs::File) -> crate::Result<()>,
    ) -> crate::Result<(Self, std::fs::File)> {
        use std::os::fd::{AsRawFd, FromRawFd};

        let page = page_size::get();
        if padded_len == 0 || !padded_len.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(padded_len, 0, usize::MAX, page).into());
        }
        // SAFETY: The name is NUL-terminated and the flags are valid.
        let fd = unsafe {
            libc::memfd_create(
                c"hyperlight-baseline".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if fd < 0 {
            return Err(Error::last_os_error().into());
        }
        // SAFETY: memfd_create returned a fresh descriptor that nothing else owns.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        file.set_len(padded_len as u64)?;
        populate(&file)?;
        let seals =
            libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
        // SAFETY: The descriptor is a live memfd created with sealing allowed.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } != 0 {
            return Err(Error::last_os_error().into());
        }
        // Hosts may add seals such as F_SEAL_EXEC.
        // SAFETY: The descriptor is a live memfd.
        let got = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if got < 0 {
            return Err(Error::last_os_error().into());
        }
        if got & seals != seals {
            return Err(Error::other("memfd lacks required seals").into());
        }
        // Read-only even when mshv3 is compiled in. Siblings share this mapping.
        let memory = Self {
            region: map_file_range(&file, 0, padded_len, libc::PROT_READ)?,
            guest_mapped_size: padded_len,
        };
        #[cfg(all(target_os = "linux", not(miri), not(loom)))]
        hint_hugepages(memory.base_ptr(), padded_len);
        populate_read_pages(memory.base_ptr(), padded_len);
        sync_instr_cache(&memory, padded_len)?;
        Ok((memory, file))
    }

    /// Allocate a 2 MiB-aligned anonymous mapping surrounded by `PROT_NONE`
    /// guard pages, advise `MADV_HUGEPAGE`, initialize its bytes via
    /// `populate`, fault writable backing pages via `MADV_POPULATE_WRITE`, and
    /// mark the mapping `PROT_READ`.
    pub(crate) fn anon_hugepage_with_writer(
        padded_len: usize,
        populate: impl FnOnce(&mut [u8]) -> crate::Result<()>,
    ) -> crate::Result<Self> {
        let page = page_size::get();
        if padded_len == 0 || !padded_len.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(padded_len, 0, usize::MAX, page).into());
        }
        let mut anon = ExclusiveSharedMemory::new_for_gpa(padded_len, 0)?;
        populate(anon.as_mut_slice())?;
        #[cfg(all(not(miri), not(loom)))]
        {
            populate_write_pages(anon.base_ptr(), padded_len);
            // SAFETY: `anon.base_ptr()..anon.base_ptr() + padded_len` is a live
            // page-aligned mapping owned exclusively by `anon` between its
            // leading and trailing `PROT_NONE` guard pages.
            if unsafe { libc::mprotect(anon.base_ptr().cast(), padded_len, libc::PROT_READ) } != 0 {
                return Err(SharedMemoryError::MprotectFailed(
                    Error::last_os_error().raw_os_error(),
                )
                .into());
            }
        }
        Ok(anon.freeze(padded_len)?)
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
impl ReadonlySharedMemory {
    /// Store `contents` zero-padded to host-page-aligned `padded_len` in an unlinked
    /// backing file and map it read-only so `PrivateFileView` mappings share clean pages.
    pub(crate) fn unlinked_file_padded(
        contents: &[u8],
        padded_len: usize,
    ) -> crate::Result<(Self, std::fs::File)> {
        use std::os::unix::fs::FileExt;

        let page = page_size::get();
        if padded_len == 0 || contents.len() > padded_len || !padded_len.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(padded_len, 0, usize::MAX, page).into());
        }
        Self::unlinked_file_with_writer(padded_len, |file| {
            let mut padded = vec![0u8; page];
            for (i, chunk) in contents.chunks(page).enumerate() {
                if !chunk.iter().any(|&b| b != 0) {
                    continue;
                }
                let off = (i * page) as u64;
                if chunk.len() == page {
                    file.write_all_at(chunk, off)?;
                } else {
                    padded[..chunk.len()].copy_from_slice(chunk);
                    padded[chunk.len()..].fill(0);
                    file.write_all_at(&padded, off)?;
                }
            }
            Ok(())
        })
    }

    /// Create an unlinked backing file of `padded_len` bytes, populate it via `populate`,
    /// and map it read-only with invalidated instruction caches.
    pub(crate) fn unlinked_file_with_writer(
        padded_len: usize,
        populate: impl FnOnce(&std::fs::File) -> crate::Result<()>,
    ) -> crate::Result<(Self, std::fs::File)> {
        let page = page_size::get();
        if padded_len == 0 || !padded_len.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(padded_len, 0, usize::MAX, page).into());
        }
        let file = tempfile::tempfile()?;
        file.set_len(padded_len as u64)?;
        populate(&file)?;
        let memory = Self {
            region: map_file_range(&file, 0, padded_len, libc::PROT_READ)?,
            guest_mapped_size: padded_len,
        };
        sync_instr_cache(&memory, padded_len)?;
        Ok((memory, file))
    }
}

/// Writable copy-on-write view of a file range. The first write to a page
/// gives this view a private copy. The file never changes.
#[cfg(any(all(kvm, target_arch = "x86_64"), all(hvf, target_arch = "aarch64")))]
#[derive(Debug)]
pub(crate) struct PrivateFileView(Arc<HostMapping>);

// SAFETY: The view lends no references to its bytes. Only its addresses
// leave it, and dereferencing them requires `unsafe` code that upholds
// its own synchronization.
#[cfg(any(all(kvm, target_arch = "x86_64"), all(hvf, target_arch = "aarch64")))]
unsafe impl Send for PrivateFileView {}

// SAFETY: `PrivateFileView` exposes only address/size metadata in safe code;
// dereferencing its mapping requires caller-synchronized `unsafe` preconditions.
#[cfg(all(hvf, target_arch = "aarch64"))]
unsafe impl Sync for PrivateFileView {}

#[cfg(any(all(kvm, target_arch = "x86_64"), all(hvf, target_arch = "aarch64")))]
#[cfg_attr(not(smp_backend), allow(dead_code))]
impl PrivateFileView {
    pub(crate) fn new(file: &std::fs::File, offset: usize, len: usize) -> Result<Self> {
        let page = page_size::get();
        if len == 0 || !len.is_multiple_of(page) || !offset.is_multiple_of(page) {
            return Err(SharedMemoryError::MemoryRequest(len, 0, usize::MAX, page));
        }
        Ok(Self(map_file_range(
            file,
            offset,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
        )?))
    }

    pub(crate) fn base_addr(&self) -> usize {
        self.0.ptr() as usize + page_size::get()
    }

    #[cfg_attr(
        not(any(all(test, not(loom)), all(kvm, target_arch = "x86_64"))),
        allow(dead_code)
    )]
    pub(crate) fn mem_size(&self) -> usize {
        self.0.size() - 2 * page_size::get()
    }

    /// Drop private pages so the next access faults in file bytes.
    /// KVM MMU notifiers zap stage-2 entries for the dropped pages.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn discard(&mut self) -> Result<()> {
        // SAFETY: The range is this view's own private file mapping.
        let ret = unsafe {
            libc::madvise(
                self.base_addr() as *mut c_void,
                self.mem_size(),
                libc::MADV_DONTNEED,
            )
        };
        if ret != 0 {
            return Err(SharedMemoryError::MadviseFailed(Error::last_os_error()));
        }
        Ok(())
    }

    /// # Safety
    ///
    /// No vCPU may write the view while the slice lives.
    #[cfg_attr(
        not(any(all(test, not(loom)), all(kvm, target_arch = "x86_64"))),
        allow(dead_code)
    )]
    pub(crate) unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: The caller excludes concurrent writers. The range is mapped.
        unsafe { std::slice::from_raw_parts(self.base_addr() as *const u8, self.mem_size()) }
    }

    /// Copy `src` into this private file view at `offset` before any vCPU runs.
    ///
    /// # Safety
    ///
    /// The caller must hold exclusive ownership of this view with no vCPU running.
    #[cfg(any(all(kvm, target_arch = "x86_64"), all(hvf, target_arch = "aarch64")))]
    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) unsafe fn write_at(&mut self, offset: usize, src: &[u8]) -> Result<()> {
        bounds_check!(offset, src.len(), self.mem_size());
        // SAFETY: Bounds checked above. Caller guarantees no concurrent vCPU or host access.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (self.base_addr() as *mut u8).add(offset),
                src.len(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicI32, AtomicU16, Ordering};

    #[cfg(not(miri))]
    use proptest::prelude::*;

    #[cfg(not(miri))]
    use super::HostSharedMemory;
    use super::{ExclusiveSharedMemory, Result, SharedMemory, SharedMemoryError};
    #[cfg(not(miri))]
    use crate::mem::shared_mem_tests::read_write_test_suite;

    #[test]
    fn fill() {
        let mem_size: usize = page_size::get();
        let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
        let (mut hshm, _) = eshm.build();

        hshm.fill(1, 0, 1024).unwrap();
        hshm.fill(2, 1024, 1024).unwrap();
        hshm.fill(3, 2048, 1024).unwrap();
        hshm.fill(4, 3072, 1024).unwrap();

        let vec = hshm.with_contents(<[u8]>::to_vec).unwrap();

        assert!(vec[0..1024].iter().all(|&x| x == 1));
        assert!(vec[1024..2048].iter().all(|&x| x == 2));
        assert!(vec[2048..3072].iter().all(|&x| x == 3));
        assert!(vec[3072..4096].iter().all(|&x| x == 4));

        hshm.fill(5, 0, mem_size).unwrap();

        let vec2 = hshm.with_contents(<[u8]>::to_vec).unwrap();
        assert!(vec2.iter().all(|&x| x == 5));

        assert!(hshm.fill(0, 0, mem_size + 1).is_err());
        assert!(hshm.fill(0, mem_size, 1).is_err());
    }

    #[test]
    #[cfg(all(unix, not(miri)))]
    fn new_for_gpa_matches_gpa_offset() {
        use super::GUEST_MEMORY_ALIGNMENT;

        let page = page_size::get();
        #[cfg(target_os = "linux")]
        let pid = std::process::id().try_into().unwrap();
        for offset in [
            0,
            page,
            GUEST_MEMORY_ALIGNMENT - 4 * page,
            GUEST_MEMORY_ALIGNMENT - page,
        ] {
            for size in [
                GUEST_MEMORY_ALIGNMENT,
                3 * GUEST_MEMORY_ALIGNMENT + page,
                4 * GUEST_MEMORY_ALIGNMENT,
            ] {
                let gpa = (1u64 << 36) + offset as u64;
                let mut eshm = ExclusiveSharedMemory::new_for_gpa(size, gpa).unwrap();
                let base = eshm.base_addr();
                assert_eq!(base % GUEST_MEMORY_ALIGNMENT, offset, "size {size:#x}");
                assert_eq!(eshm.mem_size(), size);
                eshm.as_mut_slice()[0] = 1;
                eshm.as_mut_slice()[size - 1] = 2;
                #[cfg(target_os = "linux")]
                {
                    let maps = proc_maps::get_process_maps(pid).unwrap();
                    let guarded = |addr: usize| {
                        maps.iter().any(|m| {
                            (m.start()..m.start() + m.size()).contains(&addr)
                                && !m.is_read()
                                && !m.is_write()
                                && !m.is_exec()
                        })
                    };
                    let reservation = &eshm.region._reservation;
                    let start = reservation.base as usize;
                    let end = start + reservation.len;
                    for addr in (start..base)
                        .step_by(page)
                        .chain((base + size..end).step_by(page))
                    {
                        assert!(guarded(addr), "unguarded page at {addr:#x}");
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn in_place_resets_clear_full_region() {
        let resets: &[fn(&mut HostSharedMemory) -> Result<()>] = &[
            HostSharedMemory::zero_in_place,
            #[cfg(kvm)]
            HostSharedMemory::discard_pages,
        ];
        for reset in resets {
            for size in [page_size::get(), 100 * page_size::get()] {
                for pattern in [0x55, 0xaa] {
                    let memory = ExclusiveSharedMemory::new(size).unwrap();
                    let (mut host, mut guest) = memory.build();
                    host.with_exclusivity(|bytes| bytes.fill(pattern)).unwrap();
                    let base = host.base_addr();

                    reset(&mut host).unwrap();

                    assert!(
                        host.with_contents(|bytes| bytes.iter().all(|&b| b == 0))
                            .unwrap()
                    );
                    assert_eq!(host.base_addr(), base);
                    assert!(
                        guest
                            .with_contents(|bytes| bytes.iter().all(|&b| b == 0))
                            .unwrap()
                    );
                }
            }
        }
    }

    /// Verify that `bounds_check!` rejects offset + size combinations that
    /// would overflow `usize`.
    #[test]
    fn bounds_check_overflow() {
        let mem_size: usize = page_size::get();
        let mut eshm = ExclusiveSharedMemory::new(mem_size).unwrap();

        // ExclusiveSharedMemory methods
        assert!(eshm.read_i32(usize::MAX).is_err());
        assert!(eshm.write_i32(usize::MAX, 0).is_err());
        assert!(eshm.copy_from_slice(&[0u8; 1], usize::MAX).is_err());

        // HostSharedMemory methods
        let (mut hshm, _) = eshm.build();

        assert!(hshm.read::<u8>(usize::MAX).is_err());
        assert!(hshm.read::<u64>(usize::MAX - 3).is_err());
        assert!(hshm.write::<u8>(usize::MAX, 0).is_err());
        assert!(hshm.write::<u64>(usize::MAX - 3, 0).is_err());

        let mut buf = [0u8; 1];
        assert!(hshm.copy_to_slice(&mut buf, usize::MAX).is_err());
        assert!(hshm.copy_from_slice(&[0u8; 1], usize::MAX).is_err());

        assert!(hshm.fill(0, usize::MAX, 1).is_err());
        assert!(hshm.fill(0, 1, usize::MAX).is_err());
    }

    #[test]
    fn atomic_access() {
        let mem_size = page_size::get();
        let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
        let (hshm, _) = eshm.build();

        hshm.store_atomic::<AtomicU16>(0, 0x1234, Ordering::Release)
            .unwrap();
        assert_eq!(
            hshm.load_atomic::<AtomicU16>(0, Ordering::Acquire).unwrap(),
            0x1234
        );

        hshm.store_atomic::<AtomicI32>(4, -42, Ordering::SeqCst)
            .unwrap();
        assert_eq!(
            hshm.load_atomic::<AtomicI32>(4, Ordering::SeqCst).unwrap(),
            -42
        );

        assert!(hshm.load_atomic::<AtomicU16>(1, Ordering::Relaxed).is_err());
        assert!(
            hshm.load_atomic::<AtomicU16>(mem_size - 1, Ordering::Relaxed)
                .is_err()
        );
        assert!(hshm.load_atomic::<AtomicU16>(0, Ordering::Release).is_err());
        assert!(
            hshm.store_atomic::<AtomicU16>(0, 0, Ordering::Acquire)
                .is_err()
        );
    }

    #[test]
    fn retained_windows_freeze_thaw_and_retire_together() {
        let (host, _) = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build();
        let windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..8, 8..16])
            .unwrap();
        let retained = windows[1].clone();
        retained.write(8, 19u64).unwrap();
        let in_use = retained.access(8, 8).unwrap();
        assert!(host.freeze_partition(&windows[0]).is_err());
        drop(in_use);
        let frozen = host.freeze_partition(&windows[0]).unwrap();
        assert!(retained.write(8, 20u64).is_err());
        assert!(windows[0].with_partition_run(|| ()).is_err());
        assert!(host.write(0, 20u64).is_err());
        let mut bytes = [0; 8];
        frozen.copy_to_slice(&mut bytes, 8).unwrap();
        assert_eq!(u64::from_ne_bytes(bytes), 19);
        assert!(frozen.copy_to_slice(&mut bytes, usize::MAX).is_err());
        drop(frozen);
        retained.write(8, 20u64).unwrap();
        host.freeze_partition(&windows[0]).unwrap().retire();
        assert!(retained.read::<u64>(8).is_err());
        assert!(windows[0].with_partition_run(|| ()).is_err());
    }

    #[test]
    fn failed_partition_preserves_mapping_access() {
        let (host, mut guest) = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build();
        let other = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let ranges = [0..8, 8..16];
        assert!(
            host.partition(other.acquire_scratch_lease().unwrap(), &ranges)
                .is_err()
        );
        assert!(other.acquire_scratch_lease().is_ok());
        for invalid in [[0..8, 7..9], [0..8, 9..9], [0..8, 8..usize::MAX]] {
            assert!(matches!(
                host.partition(host.acquire_scratch_lease().unwrap(), &invalid),
                Err(SharedMemoryError::InvalidScratchWindow)
            ));
        }
        guest
            .with_exclusivity(|bytes| {
                assert!(
                    host.partition(host.acquire_scratch_lease().unwrap(), &ranges)
                        .is_err()
                );
                bytes[0] = 5;
            })
            .unwrap();
        let windows = host
            .partition(host.scratch_reservation().acquire().unwrap(), &ranges)
            .unwrap();
        assert_eq!(windows[0].read::<u8>(0).unwrap(), 5);
    }

    #[test]
    fn peer_guest_runs_allow_disjoint_windows_while_freeze_excludes_both() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..16, 16..32])
            .unwrap();
        windows[0]
            .with_partition_run(|| {
                windows[1]
                    .with_partition_run(|| {
                        windows[0].write(0, 0x1234u16).unwrap();
                        assert_eq!(windows[0].read::<u16>(0).unwrap(), 0x1234);
                        windows[1].write(16, 7u32).unwrap();
                        assert_eq!(windows[1].read::<u32>(16).unwrap(), 7);
                        assert!(matches!(
                            host.freeze_partition(&windows[0]),
                            Err(SharedMemoryError::ScratchAccessConflict)
                        ));
                    })
                    .unwrap();
            })
            .unwrap();
        let copy = windows[0].access(0, 4).unwrap();
        windows[1].with_partition_run(|| ()).unwrap();
        windows[1].write(16, 9u32).unwrap();
        assert!(matches!(
            host.freeze_partition(&windows[0]),
            Err(SharedMemoryError::ScratchAccessConflict)
        ));
        drop(copy);

        let frozen = host.freeze_partition(&windows[0]).unwrap();
        assert!(matches!(
            windows[0].read::<u16>(0),
            Err(SharedMemoryError::ScratchAccessConflict)
        ));
        assert!(matches!(
            windows[1].with_partition_run(|| ()),
            Err(SharedMemoryError::ScratchAccessConflict)
        ));
        drop(frozen);
        assert_eq!(windows[1].read::<u32>(16).unwrap(), 9);
    }

    #[test]
    fn partition_clones_copy_complete_messages() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..512, 512..1024])
            .unwrap();
        let start = std::sync::Barrier::new(4);
        let iters = if cfg!(miri) { 4 } else { 128 };
        std::thread::scope(|scope| {
            for byte in 1..=4 {
                let window = windows[0].clone();
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    for _ in 0..iters {
                        window.copy_from_slice(&[byte; 512], 0).unwrap();
                        let mut copy = [0; 512];
                        window.copy_to_slice(&mut copy, 0).unwrap();
                        assert!(copy.iter().all(|&b| b == copy[0]));
                    }
                });
            }
        });
    }

    #[cfg(not(loom))]
    #[test]
    fn partition_excludes_other_handles_until_last_window_drops() {
        let (mut host, mut guest) = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build();
        let raw = host.clone();
        let mut windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..16, 16..32])
            .unwrap();
        let first = windows.remove(0);
        let second = windows.remove(0);
        let mut retained = first.clone();
        let guard = first.access(0, 8).unwrap();
        assert!(
            retained
                .window
                .as_ref()
                .unwrap()
                .access
                .try_lock()
                .is_none()
        );
        second.write(16, 17u32).unwrap();
        drop(guard);
        assert!(second.write(15, 2u16).is_err());
        first.write(0, 23u32).unwrap();
        assert_eq!(retained.read::<u32>(0).unwrap(), 23);
        drop(first);
        drop(second);
        assert!(raw.read::<u32>(0).is_err());
        assert!(raw.write(0, 1u32).is_err());
        assert!(raw.load_atomic::<AtomicU16>(0, Ordering::Acquire).is_err());
        assert!(host.zero_in_place().is_err());
        assert!(guest.with_exclusivity(|_| ()).is_err());
        assert!(retained.with_contents(|_| ()).is_err());
        drop(retained);
        assert_eq!(raw.read::<u32>(0).unwrap(), 23);
        assert_eq!(raw.read::<u32>(16).unwrap(), 17);
    }

    #[test]
    fn atomic_access_observes_exclusivity() {
        let eshm = ExclusiveSharedMemory::new(page_size::get()).unwrap();
        let (mut hshm, _) = eshm.build();
        let other = hshm.clone();

        hshm.with_exclusivity(|_| {
            assert!(
                other
                    .load_atomic::<AtomicU16>(0, Ordering::Relaxed)
                    .is_err()
            );
        })
        .unwrap();
    }

    #[test]
    fn freeze_transfers_mapping_without_copying() {
        let page_size = page_size::get();
        let mut memory = ExclusiveSharedMemory::new(2 * page_size).unwrap();
        memory.copy_from_slice(&[1, 2, 3, 4], page_size).unwrap();
        let base_addr = memory.base_addr();

        let frozen = memory.freeze(page_size).unwrap();

        assert_eq!(frozen.base_addr(), base_addr);
        assert_eq!(frozen.guest_mapped_size(), page_size);
        assert_eq!(&frozen.as_slice()[page_size..page_size + 4], &[1, 2, 3, 4]);
    }

    #[test]
    fn freeze_rejects_writable_aliases() {
        let memory = ExclusiveSharedMemory::new(page_size::get()).unwrap();
        let alias = ExclusiveSharedMemory {
            region: memory.region.clone(),
        };

        assert!(matches!(
            memory.freeze(0),
            Err(SharedMemoryError::SharedMemoryNotExclusive)
        ));
        drop(alias);
    }

    #[test]
    fn freeze_rejects_invalid_guest_mapped_size() {
        let page_size = page_size::get();
        let freeze = |size| ExclusiveSharedMemory::new(page_size).unwrap().freeze(size);

        assert!(freeze(page_size + 1).is_err());
        assert!(freeze(2 * page_size).is_err());
    }

    #[test]
    fn copy_into_from() -> Result<()> {
        let mem_size: usize = page_size::get();
        let vec_len = 10;
        let eshm = ExclusiveSharedMemory::new(mem_size)?;
        let (hshm, _) = eshm.build();
        let vec = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        // write the value to the memory at the beginning.
        hshm.copy_from_slice(&vec, 0)?;

        let mut vec2 = vec![0; vec_len];
        // read the value back from the memory at the beginning.
        hshm.copy_to_slice(vec2.as_mut_slice(), 0)?;
        assert_eq!(vec, vec2);

        let offset = mem_size - vec.len();
        // write the value to the memory at the end.
        hshm.copy_from_slice(&vec, offset)?;

        let mut vec3 = vec![0; vec_len];
        // read the value back from the memory at the end.
        hshm.copy_to_slice(&mut vec3, offset)?;
        assert_eq!(vec, vec3);

        let offset = mem_size / 2;
        // write the value to the memory at the middle.
        hshm.copy_from_slice(&vec, offset)?;

        let mut vec4 = vec![0; vec_len];
        // read the value back from the memory at the middle.
        hshm.copy_to_slice(&mut vec4, offset)?;
        assert_eq!(vec, vec4);

        // try and read a value from an offset that is beyond the end of the memory.
        let mut vec5 = vec![0; vec_len];
        assert!(hshm.copy_to_slice(&mut vec5, mem_size).is_err());

        // try and write a value to an offset that is beyond the end of the memory.
        assert!(hshm.copy_from_slice(&vec5, mem_size).is_err());

        // try and read a value from an offset that is too large.
        let mut vec6 = vec![0; vec_len];
        assert!(hshm.copy_to_slice(&mut vec6, mem_size * 2).is_err());

        // try and write a value to an offset that is too large.
        assert!(hshm.copy_from_slice(&vec6, mem_size * 2).is_err());

        // try and read a value that is too large.
        let mut vec7 = vec![0; mem_size * 2];
        assert!(hshm.copy_to_slice(&mut vec7, 0).is_err());

        // try and write a value that is too large.
        assert!(hshm.copy_from_slice(&vec7, 0).is_err());

        Ok(())
    }

    // proptest uses file I/O (getcwd, open) which miri doesn't support
    #[cfg(not(miri))]
    proptest! {
        #[test]
        fn read_write_i32(val in -0x1000_i32..0x1000_i32) {
            read_write_test_suite(
                val,
                ExclusiveSharedMemory::new,
                Box::new(ExclusiveSharedMemory::read_i32),
                Box::new(ExclusiveSharedMemory::write_i32),
            )
            .unwrap();
            read_write_test_suite(
                val,
                |s| {
                    let e = ExclusiveSharedMemory::new(s)?;
                    let (h, _) = e.build();
                    Ok(h)
                },
                Box::new(HostSharedMemory::read::<i32>),
                Box::new(|h, o, v| h.write::<i32>(o, v)),
            )
            .unwrap();
        }
    }

    #[test]
    fn alloc_fail() {
        let gm = ExclusiveSharedMemory::new(0);
        assert!(gm.is_err());
        let gm = ExclusiveSharedMemory::new(usize::MAX);
        assert!(gm.is_err());
    }

    #[test]
    fn clone() {
        let eshm = ExclusiveSharedMemory::new(page_size::get()).unwrap();
        let (hshm1, _) = eshm.build();
        let hshm2 = hshm1.clone();

        // after hshm1 is cloned, hshm1 and hshm2 should have identical
        // memory sizes and pointers.
        assert_eq!(hshm1.mem_size(), hshm2.mem_size());
        assert_eq!(hshm1.base_addr(), hshm2.base_addr());

        // we should be able to copy a byte array into both hshm1 and hshm2,
        // and have both changes be reflected in all clones
        hshm1.copy_from_slice(b"a", 0).unwrap();
        hshm2.copy_from_slice(b"b", 1).unwrap();

        // at this point, both hshm1 and hshm2 should have
        // offset 0 = 'a', offset 1 = 'b'
        for (raw_offset, expected) in &[(0, b'a'), (1, b'b')] {
            assert_eq!(hshm1.read::<u8>(*raw_offset).unwrap(), *expected);
            assert_eq!(hshm2.read::<u8>(*raw_offset).unwrap(), *expected);
        }

        // after we drop hshm1, hshm2 should still exist, be valid,
        // and have all contents from before hshm1 was dropped
        drop(hshm1);

        // at this point, hshm2 should still have offset 0 = 'a', offset 1 = 'b'
        for (raw_offset, expected) in &[(0, b'a'), (1, b'b')] {
            assert_eq!(hshm2.read::<u8>(*raw_offset).unwrap(), *expected);
        }
        hshm2.copy_from_slice(b"c", 2).unwrap();
        assert_eq!(hshm2.read::<u8>(2).unwrap(), b'c');
        drop(hshm2);
    }

    #[test]
    fn copy_all_to_vec() {
        let mut data = vec![b'a', b'b', b'c'];
        data.resize(page_size::get(), 0);
        let mut eshm = ExclusiveSharedMemory::new(data.len()).unwrap();
        eshm.copy_from_slice(data.as_slice(), 0).unwrap();
        let ret_vec = eshm.copy_all_to_vec().unwrap();
        assert_eq!(data, ret_vec);
    }

    /// Test that verifies memory is properly unmapped when all SharedMemory
    /// references are dropped.
    #[test]
    #[cfg(all(target_os = "linux", not(miri)))]
    fn test_drop() {
        use proc_maps::get_process_maps;

        // Use a unique size that no other test uses to avoid false positives
        // from concurrent tests allocating at the same address.
        // The mprotect calls split the mapping into 3 regions (guard, usable, guard),
        // so we check for the usable region which has this exact size.
        //
        // NOTE: If this test fails intermittently, there may be a race condition
        // where another test allocates memory at the same address between our
        // drop and the mapping check. Ensure UNIQUE_SIZE is not used by any
        // other test in the codebase to avoid this.
        let unique_size: usize = page_size::get() * 17;

        let pid = std::process::id();

        let eshm = ExclusiveSharedMemory::new(unique_size).unwrap();
        let (hshm1, gshm) = eshm.build();
        let hshm2 = hshm1.clone();

        // Use the usable memory region (not raw), since mprotect splits the mapping
        let base_ptr = hshm1.base_ptr() as usize;
        let mem_size = hshm1.mem_size();

        // Helper to check if exact mapping exists (matching both address and size)
        let has_exact_mapping = |ptr: usize, size: usize| -> bool {
            get_process_maps(pid.try_into().unwrap())
                .unwrap()
                .iter()
                .any(|m| m.start() == ptr && m.size() == size)
        };

        // Verify mapping exists before drop
        assert!(
            has_exact_mapping(base_ptr, mem_size),
            "shared memory mapping not found at {:#x} with size {}",
            base_ptr,
            mem_size
        );

        // Drop all references
        drop(hshm1);
        drop(hshm2);
        drop(gshm);

        // Verify exact mapping is gone
        assert!(
            !has_exact_mapping(base_ptr, mem_size),
            "shared memory mapping still exists at {:#x} with size {} after drop",
            base_ptr,
            mem_size
        );
    }

    /// Tests for the optimized aligned memory operations.
    /// These tests verify that the u128 chunk optimization works correctly
    /// for various alignment scenarios and buffer sizes.
    mod alignment_tests {
        use super::*;

        const CHUNK_SIZE: usize = size_of::<u128>();

        /// Test copy operations with all possible starting alignment offsets (0-15)
        #[test]
        fn copy_with_various_alignments() {
            // Use a buffer large enough to test all alignment cases
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            // Test all 16 possible alignment offsets (0 through 15)
            for start_offset in 0..CHUNK_SIZE {
                let test_len = 64; // Enough to cover head, aligned chunks, and tail
                let test_data: Vec<u8> = (0..test_len).map(|i| (i + start_offset) as u8).collect();

                // Write data at the given offset
                hshm.copy_from_slice(&test_data, start_offset).unwrap();

                // Read it back
                let mut read_buf = vec![0u8; test_len];
                hshm.copy_to_slice(&mut read_buf, start_offset).unwrap();

                assert_eq!(
                    test_data, read_buf,
                    "Mismatch at alignment offset {}",
                    start_offset
                );
            }
        }

        /// Test copy operations with lengths smaller than chunk size (< 16 bytes)
        #[test]
        fn copy_small_lengths() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            for len in 0..CHUNK_SIZE {
                let test_data: Vec<u8> = (0..len).map(|i| i as u8).collect();

                hshm.copy_from_slice(&test_data, 0).unwrap();

                let mut read_buf = vec![0u8; len];
                hshm.copy_to_slice(&mut read_buf, 0).unwrap();

                assert_eq!(test_data, read_buf, "Mismatch for length {}", len);
            }
        }

        /// Test copy operations with lengths that don't align to chunk boundaries
        #[test]
        fn copy_non_aligned_lengths() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            // Test lengths like 17, 31, 33, 47, 63, 65, etc.
            let test_lengths = [17, 31, 33, 47, 63, 65, 100, 127, 129, 255, 257];

            for &len in &test_lengths {
                let test_data: Vec<u8> = (0..len).map(|i| (i % 256) as u8).collect();

                hshm.copy_from_slice(&test_data, 0).unwrap();

                let mut read_buf = vec![0u8; len];
                hshm.copy_to_slice(&mut read_buf, 0).unwrap();

                assert_eq!(test_data, read_buf, "Mismatch for length {}", len);
            }
        }

        /// Test copy with exactly one chunk (16 bytes)
        #[test]
        fn copy_exact_chunk_size() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            let test_data: Vec<u8> = (0..CHUNK_SIZE).map(|i| i as u8).collect();

            hshm.copy_from_slice(&test_data, 0).unwrap();

            let mut read_buf = vec![0u8; CHUNK_SIZE];
            hshm.copy_to_slice(&mut read_buf, 0).unwrap();

            assert_eq!(test_data, read_buf);
        }

        /// Test fill with various alignment offsets
        #[test]
        fn fill_with_various_alignments() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (mut hshm, _) = eshm.build();

            for start_offset in 0..CHUNK_SIZE {
                let fill_len = 64;
                let fill_value = (start_offset % 256) as u8;

                // Clear memory first
                hshm.fill(0, 0, mem_size).unwrap();

                // Fill at the given offset
                hshm.fill(fill_value, start_offset, fill_len).unwrap();

                // Read it back and verify
                let mut read_buf = vec![0u8; fill_len];
                hshm.copy_to_slice(&mut read_buf, start_offset).unwrap();

                assert!(
                    read_buf.iter().all(|&b| b == fill_value),
                    "Fill mismatch at alignment offset {}",
                    start_offset
                );
            }
        }

        /// Test fill with lengths smaller than chunk size
        #[test]
        fn fill_small_lengths() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (mut hshm, _) = eshm.build();

            for len in 0..CHUNK_SIZE {
                let fill_value = 0xAB;

                hshm.fill(0, 0, mem_size).unwrap(); // Clear
                hshm.fill(fill_value, 0, len).unwrap();

                let mut read_buf = vec![0u8; len];
                hshm.copy_to_slice(&mut read_buf, 0).unwrap();

                assert!(
                    read_buf.iter().all(|&b| b == fill_value),
                    "Fill mismatch for length {}",
                    len
                );
            }
        }

        /// Test fill with non-aligned lengths
        #[test]
        fn fill_non_aligned_lengths() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (mut hshm, _) = eshm.build();

            let test_lengths = [17, 31, 33, 47, 63, 65, 100, 127, 129, 255, 257];

            for &len in &test_lengths {
                let fill_value = 0xCD;

                hshm.fill(0, 0, mem_size).unwrap(); // Clear
                hshm.fill(fill_value, 0, len).unwrap();

                let mut read_buf = vec![0u8; len];
                hshm.copy_to_slice(&mut read_buf, 0).unwrap();

                assert!(
                    read_buf.iter().all(|&b| b == fill_value),
                    "Fill mismatch for length {}",
                    len
                );
            }
        }

        /// Test edge cases: length 0 and length 1
        #[test]
        fn copy_edge_cases() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            // Length 0
            let empty: Vec<u8> = vec![];
            hshm.copy_from_slice(&empty, 0).unwrap();
            let mut read_buf: Vec<u8> = vec![];
            hshm.copy_to_slice(&mut read_buf, 0).unwrap();
            assert!(read_buf.is_empty());

            // Length 1
            let single = vec![0x42u8];
            hshm.copy_from_slice(&single, 0).unwrap();
            let mut read_buf = vec![0u8; 1];
            hshm.copy_to_slice(&mut read_buf, 0).unwrap();
            assert_eq!(single, read_buf);
        }

        /// Test combined: unaligned start + non-aligned length
        #[test]
        fn copy_unaligned_start_and_length() {
            let mem_size: usize = page_size::get();
            let eshm = ExclusiveSharedMemory::new(mem_size).unwrap();
            let (hshm, _) = eshm.build();

            // Start at offset 7 (unaligned), length 37 (not a multiple of 16)
            let start_offset = 7;
            let len = 37;
            let test_data: Vec<u8> = (0..len).map(|i| (i * 3) as u8).collect();

            hshm.copy_from_slice(&test_data, start_offset).unwrap();

            let mut read_buf = vec![0u8; len];
            hshm.copy_to_slice(&mut read_buf, start_offset).unwrap();

            assert_eq!(test_data, read_buf);
        }
    }

    /// Shared by the guard page shims. The ignored tests crash on
    /// purpose, so each one runs in its own process.
    #[cfg(not(miri))]
    mod guard_page_subprocess {
        /// Derive a libtest filter path for a test function from its
        /// type name. Strips the leading crate-name segment that
        /// `type_name` includes but libtest does not.
        pub(super) fn test_path<F: Fn()>(_: F) -> &'static str {
            let full = std::any::type_name::<F>();
            let (_, rest) = full
                .split_once("::")
                .expect("type_name of a function item is always qualified by the crate name");
            rest
        }

        pub(super) fn run_guard_page_subprocess(exe: &std::path::Path, ignored_test_path: &str) {
            let output = std::process::Command::new(exe)
                .args([
                    "--ignored",
                    "--nocapture",
                    "--exact",
                    "--test-threads=1",
                    ignored_test_path,
                ])
                .stdin(std::process::Stdio::null())
                .output()
                .expect("Unable to launch subprocess test");

            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);

            // libtest with no matching filter exits 0, so verify the
            // test actually ran via the "running 1 test" banner.
            let ran_test = stdout.contains("running 1 test");
            let reached = stdout.contains("reached_guard");
            let survived = stdout.contains("survived_guard");
            let by_access_violation = killed_by_access_violation(&output.status);

            let ok = reached && !survived && by_access_violation && ran_test;
            if !ok {
                eprintln!("=== Guard page shim failed for {} ===", ignored_test_path);
                eprintln!(
                    "status={:?} ran_test={} reached={} survived={} by_access_violation={}",
                    output.status, ran_test, reached, survived, by_access_violation
                );
                eprintln!("=== STDOUT ===\n{}", stdout);
                eprintln!("=== STDERR ===\n{}", stderr);
                let hint = if !ran_test {
                    format!(
                        "\nHINT: ran_test=false (subprocess reported 'running 0 tests'). \
                         Most likely cause is a stale test path in the shim. Verify that \
                         `{}` still exists and matches the path passed via --exact above.",
                        ignored_test_path
                    )
                } else {
                    String::new()
                };
                panic!(
                    "Expected subprocess to run {}, print 'reached_guard', \
                     then die from a memory access fault. ran_test={}, reached={}, \
                     survived={}, by_access_violation={}, status={:?}{}",
                    ignored_test_path,
                    ran_test,
                    reached,
                    survived,
                    by_access_violation,
                    output.status,
                    hint
                );
            }

            println!(
                "guard page trap confirmed for {}: subprocess terminated with {:?}",
                ignored_test_path, output.status
            );
        }

        /// Returns true if `status` indicates the process died from a
        /// memory access fault (SIGBUS on macos, SIGSEGV on linux,
        /// STATUS_ACCESS_VIOLATION (or 0xDEAD) on Windows).
        fn killed_by_access_violation(status: &std::process::ExitStatus) -> bool {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                let expected_signal = if cfg!(target_os = "macos") {
                    libc::SIGBUS
                } else {
                    libc::SIGSEGV
                };
                status.signal() == Some(expected_signal)
            }
            #[cfg(windows)]
            {
                use crate::bindings::STATUS_ACCESS_VIOLATION;
                // See https://github.com/hyperlight-dev/hyperlight/issues/1507
                status.code() == Some(STATUS_ACCESS_VIOLATION.0) || status.code() == Some(0xDEAD)
            }
        }
    }

    #[cfg(all(not(miri), any(target_os = "linux", windows)))]
    mod guard_page_crash_test {
        use super::guard_page_subprocess::{run_guard_page_subprocess, test_path};
        use crate::mem::shared_mem::{ExclusiveSharedMemory, SharedMemory};

        #[test]
        #[ignore] // this test is ignored because it will crash the running process
        fn read() {
            let eshm = ExclusiveSharedMemory::new(page_size::get()).unwrap();
            let (hshm, _) = eshm.build();
            let guard_page_ptr = hshm.raw_ptr();
            println!("reached_guard");
            unsafe { std::ptr::read_volatile(guard_page_ptr) };
            println!("survived_guard");
        }

        #[test]
        #[ignore] // this test is ignored because it will crash the running process
        fn write() {
            let eshm = ExclusiveSharedMemory::new(page_size::get()).unwrap();
            let (hshm, _) = eshm.build();
            let guard_page_ptr = hshm.raw_ptr();
            println!("reached_guard");
            unsafe { std::ptr::write_volatile(guard_page_ptr, 0u8) };
            println!("survived_guard");
        }

        #[test]
        #[ignore] // this test is ignored because it will crash the running process
        fn exec() {
            let eshm = ExclusiveSharedMemory::new(page_size::get()).unwrap();
            let (hshm, _) = eshm.build();
            let guard_page_ptr = hshm.raw_ptr();
            let func: fn() = unsafe { std::mem::transmute(guard_page_ptr) };
            println!("reached_guard");
            func();
            println!("survived_guard");
        }

        // provides a way for running the above tests in a separate process since they expect to crash
        #[test]
        fn guard_page_testing_shim() {
            let exe = std::env::current_exe().expect("current_exe");
            for path in [test_path(read), test_path(write), test_path(exec)] {
                run_guard_page_subprocess(&exe, path);
            }
        }
    }

    #[cfg(not(miri))]
    mod from_file_tests {
        use std::io::Write;

        use tempfile::NamedTempFile;

        use crate::mem::shared_mem::{ReadonlySharedMemory, SharedMemory};

        pub(super) fn make_temp_file(len: usize) -> NamedTempFile {
            let mut f = NamedTempFile::new().expect("create temp file");
            if len > 0 {
                let mut buf = vec![0u8; len];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = (i & 0xff) as u8;
                }
                f.write_all(&buf).expect("write temp file");
                f.flush().expect("flush temp file");
            }
            f
        }

        #[test]
        fn from_file_success_single_page() {
            let tmp = make_temp_file(page_size::get());
            let mut rsm = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                .expect("from_file should succeed");
            assert_eq!(rsm.mem_size(), page_size::get());
            rsm.with_contents(|slice| {
                for (i, b) in slice.iter().enumerate() {
                    assert_eq!(*b, (i & 0xff) as u8);
                }
            })
            .expect("with_contents should succeed");
        }

        #[test]
        fn from_file_success_smaller_guest_mapped_size() {
            let tmp = make_temp_file(2 * page_size::get());
            let rsm = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                .expect("from_file should succeed");
            assert_eq!(rsm.mem_size(), 2 * page_size::get());
        }

        #[test]
        fn from_file_rejects_empty_file() {
            let tmp = make_temp_file(0);
            let err = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                .expect_err("empty file should be rejected");
            assert!(format!("{}", err).contains("0x0 < 0x0"));
        }

        #[test]
        fn from_file_rejects_unaligned_file_length() {
            let tmp = make_temp_file(page_size::get() + 1);
            let err = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                .expect_err("unaligned file length should be rejected");
            assert!(format!("{}", err).contains(&format!(
                "0x{:x} % 0x{:x} = 0",
                page_size::get() + 1,
                page_size::get()
            )));
        }

        #[test]
        fn from_file_rejects_unaligned_guest_mapped_size() {
            let tmp = make_temp_file(2 * page_size::get());
            let err = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get() + 1)
                .expect_err("unaligned guest_mapped_size should be rejected");
            assert!(format!("{}", err).contains(&format!(
                "0x{:x} % 0x{:x} = ",
                page_size::get() + 1,
                page_size::get()
            )));
        }

        #[test]
        fn from_file_rejects_guest_mapped_size_exceeding_file() {
            let tmp = make_temp_file(page_size::get());
            let err = ReadonlySharedMemory::from_file(tmp.as_file(), 2 * page_size::get())
                .expect_err("guest_mapped_size > file length should be rejected");
            assert!(format!("{}", err).contains(&format!(
                "0x{:x} <= 0x{:x}",
                2 * page_size::get(),
                page_size::get()
            )));
        }

        /// Tests in this submodule are `#[ignore]`'d because each one
        /// is expected to die from a memory access violation. They are
        /// not run by a plain `cargo test`. The `from_file_guard_page_shim`
        /// test in the parent module re-executes each one in a subprocess
        /// and asserts the trap occurred.
        mod guard_page_crash_tests {
            use super::make_temp_file;
            use crate::mem::shared_mem::{ReadonlySharedMemory, SharedMemory};

            /// Loads from the byte immediately before the mapping.
            #[test]
            #[ignore]
            pub(super) fn leading_guard_page_traps() {
                let tmp = make_temp_file(page_size::get());
                let rsm = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                    .expect("from_file should succeed");
                let guard_ptr = unsafe { rsm.base_ptr().sub(page_size::get()) };
                println!("reached_guard");
                let _ = unsafe { std::ptr::read_volatile(guard_ptr) };
                println!("survived_guard");
            }

            /// Loads from the byte immediately after the mapping.
            #[test]
            #[ignore]
            pub(super) fn trailing_guard_page_traps() {
                let tmp = make_temp_file(page_size::get());
                let rsm = ReadonlySharedMemory::from_file(tmp.as_file(), page_size::get())
                    .expect("from_file should succeed");
                let guard_ptr = unsafe { rsm.base_ptr().add(rsm.mem_size()) };
                println!("reached_guard");
                let _ = unsafe { std::ptr::read_volatile(guard_ptr) };
                println!("survived_guard");
            }
        }

        /// Spawn each ignored guard-page test as a subprocess and assert
        /// it terminated by an OS access violation. Re-executes the
        /// current test binary so no rebuild or `cargo` invocation is
        /// needed.
        #[test]
        #[cfg_attr(miri, ignore)] // miri can't spawn subprocesses
        fn from_file_guard_page_shim() {
            use guard_page_crash_tests::{leading_guard_page_traps, trailing_guard_page_traps};

            use super::guard_page_subprocess::{run_guard_page_subprocess, test_path};
            let ignored_test_paths = [
                test_path(leading_guard_page_traps),
                test_path(trailing_guard_page_traps),
            ];

            let exe = std::env::current_exe().expect("current_exe");
            for path in &ignored_test_paths {
                run_guard_page_subprocess(&exe, path);
            }
        }
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use std::sync::Arc;

    use loom::sync::atomic::{AtomicUsize, Ordering};
    use loom::thread;

    use super::ExclusiveSharedMemory;

    #[test]
    fn scratch_runs_exclusivity() {
        // 1. Without freeze, guest runs and disjoint host window copies succeed concurrently.
        loom::model(|| {
            let (host, _) = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build();
            let windows = host
                .partition(
                    host.scratch_reservation().acquire().unwrap(),
                    &[0..8, 8..16],
                )
                .unwrap();
            let w0 = windows[0].clone();
            let w1 = windows[1].clone();

            let t_guest = thread::spawn(move || {
                w0.with_partition_run(|| {
                    thread::yield_now();
                })
                .unwrap();
            });
            let t_host = thread::spawn(move || {
                w1.write(8, 0xfeed_face_cafe_beefu64).unwrap();
                assert_eq!(w1.read::<u64>(8).unwrap(), 0xfeed_face_cafe_beefu64);
            });
            t_guest.join().unwrap();
            t_host.join().unwrap();
        });

        // 2. `freeze_partition` strictly excludes both guest runs and host window accesses.
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let (host, _) = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build();
            let windows = host
                .partition(
                    host.scratch_reservation().acquire().unwrap(),
                    &[0..8, 8..16],
                )
                .unwrap();
            let w0 = windows[0].clone();
            let w1 = windows[1].clone();

            let active_guest = Arc::new(AtomicUsize::new(0));
            let active_host = Arc::new(AtomicUsize::new(0));
            let active_freeze = Arc::new(AtomicUsize::new(0));

            let (g_guest, g_freeze) = (active_guest.clone(), active_freeze.clone());
            let t_guest = thread::spawn(move || {
                let _ = w0.with_partition_run(|| {
                    g_guest.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(g_freeze.load(Ordering::SeqCst), 0);
                    thread::yield_now();
                    assert_eq!(g_freeze.load(Ordering::SeqCst), 0);
                    g_guest.fetch_sub(1, Ordering::SeqCst);
                });
            });

            let (h_host, h_freeze) = (active_host.clone(), active_freeze.clone());
            let t_host = thread::spawn(move || {
                if let Ok(_guard) = w1.access(8, 8) {
                    h_host.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(h_freeze.load(Ordering::SeqCst), 0);
                    thread::yield_now();
                    assert_eq!(h_freeze.load(Ordering::SeqCst), 0);
                    h_host.fetch_sub(1, Ordering::SeqCst);
                }
            });

            if let Ok(frozen) = host.freeze_partition(&windows[0]) {
                active_freeze.fetch_add(1, Ordering::SeqCst);
                assert_eq!(active_guest.load(Ordering::SeqCst), 0);
                assert_eq!(active_host.load(Ordering::SeqCst), 0);
                thread::yield_now();
                assert_eq!(active_guest.load(Ordering::SeqCst), 0);
                assert_eq!(active_host.load(Ordering::SeqCst), 0);
                active_freeze.fetch_sub(1, Ordering::SeqCst);
                drop(frozen);
            }

            t_guest.join().unwrap();
            t_host.join().unwrap();

            let frozen = host.freeze_partition(&windows[0]).unwrap();
            assert!(windows[1].write(8, 9u64).is_err());
            frozen.retire();
            assert!(windows[0].with_partition_run(|| ()).is_err());
        });
    }
}
