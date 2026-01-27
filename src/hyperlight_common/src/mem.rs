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

/// The page size used for virtual memory operations in the guest.
/// This is 4KB (0x1000) on all platforms to maintain guest binary compatibility.
pub const PAGE_SHIFT: u64 = 12;
pub const PAGE_SIZE: u64 = 1 << 12;
pub const PAGE_SIZE_USIZE: usize = 1 << 12;

/// The host page size used for memory mapping and alignment.
/// On macOS (especially Apple Silicon), the system page size is 16KB.
/// On other platforms, it's typically 4KB.
#[cfg(target_os = "macos")]
pub const HOST_PAGE_SIZE: usize = 16384; // 16KB on macOS
#[cfg(not(target_os = "macos"))]
pub const HOST_PAGE_SIZE: usize = PAGE_SIZE_USIZE;

/// A memory region in the guest address space
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GuestMemoryRegion {
    /// The size of the memory region
    pub size: u64,
    /// The address of the memory region
    pub ptr: u64,
}

/// A memory region in the guest address space that is used for the stack
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GuestStack {
    /// The top of the user stack
    pub min_user_stack_address: u64,
    /// The user stack pointer
    pub user_stack_address: u64,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct HyperlightPEB {
    pub security_cookie_seed: u64,
    pub guest_function_dispatch_ptr: u64,
    pub code_ptr: u64,
    pub input_stack: GuestMemoryRegion,
    pub output_stack: GuestMemoryRegion,
    pub init_data: GuestMemoryRegion,
    pub guest_heap: GuestMemoryRegion,
    pub guest_stack: GuestStack,
    pub host_function_definitions: GuestMemoryRegion,
}
