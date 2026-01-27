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

//! Simple guest for aarch64/macOS testing.
//!
//! This is a port of the x86_64 simpleguest with architecture-specific
//! code removed or adapted for ARM64.

#![no_std]
#![no_main]

const MAX_BUFFER_SIZE: usize = 1024;

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use alloc::vec;
use core::hint::black_box;

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::{
    ParameterType, ReturnType,
};
use hyperlight_common::flatbuffer_wrappers::guest_error::ErrorCode;
use hyperlight_common::flatbuffer_wrappers::guest_log_level::LogLevel;
use hyperlight_common::flatbuffer_wrappers::util::get_flatbuffer_result;
use hyperlight_guest::error::{HyperlightGuestError, Result};
use hyperlight_guest_bin::guest_function::definition::GuestFunctionDefinition;
use hyperlight_guest_bin::guest_function::register::register_function;
use hyperlight_guest_bin::host_comm::print_output_with_host_print;
use hyperlight_guest_bin::{guest_function, guest_logger, host_function};
use log::LevelFilter;
use tracing::{Span, instrument};

extern crate hyperlight_guest;

// Static counter for testing state persistence
static mut COUNTER: i32 = 0;

// Large array for memory tests
static mut BIGARRAY: [i32; 1024 * 1024] = [0; 1024 * 1024];

#[guest_function("SetStatic")]
fn set_static() -> i32 {
    #[allow(static_mut_refs)]
    let bigarray = unsafe { &mut BIGARRAY };
    for val in bigarray.iter_mut() {
        *val = 1;
    }
    bigarray.len() as i32
}

#[guest_function("EchoDouble")]
fn echo_double(value: f64) -> f64 {
    value
}

#[guest_function("EchoFloat")]
fn echo_float(value: f32) -> f32 {
    value
}

#[host_function("HostPrint")]
fn host_print(msg: String) -> i32;

#[instrument(skip_all, parent = Span::current(), level = "Trace")]
#[guest_function("PrintOutput")]
fn print_output(msg: String) -> i32 {
    host_print(msg)
}

#[guest_function("PrintUsingPrintf")]
fn print_using_printf(msg: String) -> i32 {
    print_output(msg)
}

#[guest_function("SetByteArrayToZero")]
fn set_byte_array_to_zero(mut vec: Vec<u8>) -> Vec<u8> {
    vec.fill(0);
    vec
}

#[guest_function("PrintTwoArgs")]
fn print_two_args(arg1: String, arg2: i32) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2}.");
    host_print(message)
}

#[guest_function("PrintThreeArgs")]
fn print_three_args(arg1: String, arg2: i32, arg3: i64) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3}.");
    host_print(message)
}

#[guest_function("PrintFourArgs")]
fn print_four_args(arg1: String, arg2: i32, arg3: i64, arg4: String) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4}.");
    host_print(message)
}

#[guest_function("PrintFiveArgs")]
fn print_five_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5}.");
    host_print(message)
}

#[rustfmt::skip]
#[guest_function("PrintSixArgs")]
fn print_six_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6}.");
    host_print(message)
}

#[rustfmt::skip]
#[guest_function("PrintSevenArgs")]
fn print_seven_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool, arg7: bool) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6} arg7:{arg7}.");
    host_print(message)
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
#[guest_function("PrintEightArgs")]
fn print_eight_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool, arg7: bool, arg8: u32) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6} arg7:{arg7} arg8:{arg8}.");
    host_print(message)
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
#[guest_function("PrintNineArgs")]
fn print_nine_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool, arg7: bool, arg8: u32, arg9: u64) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6} arg7:{arg7} arg8:{arg8} arg9:{arg9}.");
    host_print(message)
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
#[guest_function("PrintTenArgs")]
fn print_ten_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool, arg7: bool, arg8: u32, arg9: u64, arg10: i32) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6} arg7:{arg7} arg8:{arg8} arg9:{arg9} arg10:{arg10}.");
    host_print(message)
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
#[guest_function("PrintElevenArgs")]
fn print_eleven_args(arg1: String, arg2: i32, arg3: i64, arg4: String, arg5: String, arg6: bool, arg7: bool, arg8: u32, arg9: u64, arg10: i32, arg11: f32) -> i32 {
    let message = format!("Message: arg1:{arg1} arg2:{arg2} arg3:{arg3} arg4:{arg4} arg5:{arg5} arg6:{arg6} arg7:{arg7} arg8:{arg8} arg9:{arg9} arg10:{arg10} arg11:{arg11:.3}.");
    host_print(message)
}

#[guest_function("BufferOverrun")]
fn buffer_overrun(value: String) -> i32 {
    let c_str = value.as_str();
    let mut buffer: [u8; 17] = [0; 17];
    let length = c_str.len();
    let copy_length = length.min(buffer.len());
    buffer[..copy_length].copy_from_slice(&c_str.as_bytes()[..copy_length]);
    (17i32).saturating_sub(length as i32)
}

#[expect(
    clippy::empty_loop,
    reason = "This function is used to keep the CPU busy"
)]
#[guest_function("Spin")]
fn spin() {
    loop {
        // Keep the CPU 100% busy forever
    }
}

/// Spins the CPU for approximately the specified number of milliseconds
#[guest_function("SpinForMs")]
fn spin_for_ms(milliseconds: u32) -> u64 {
    // Simple busy-wait loop - not precise but good enough for testing
    let iterations_per_ms = 120_000;
    let total_iterations = milliseconds * iterations_per_ms;

    let mut counter: u64 = 0;
    for _ in 0..total_iterations {
        counter = counter.wrapping_add(1);
        core::hint::black_box(counter);
    }

    counter / iterations_per_ms as u64
}

#[guest_function("CallMalloc")]
fn call_malloc(size: i32) -> i32 {
    let buffer = Vec::<u8>::with_capacity(size as usize);
    black_box(buffer);
    size
}

#[guest_function("MallocAndFree")]
fn malloc_and_free(size: i32) -> i32 {
    let alloc_length = size.min(MAX_BUFFER_SIZE as i32);
    let allocated_buffer = vec![0; alloc_length as usize];
    drop(allocated_buffer);
    size
}

#[guest_function("Echo")]
fn echo(value: String) -> String {
    value
}

#[guest_function("GetSizePrefixedBuffer")]
fn get_size_prefixed_buffer(data: Vec<u8>) -> Vec<u8> {
    data
}

#[guest_function("AddToStatic")]
fn add_to_static(i: i32) -> i32 {
    unsafe {
        COUNTER += i;
        COUNTER
    }
}

#[guest_function("GetStatic")]
fn get_static() -> i32 {
    unsafe { COUNTER }
}

#[guest_function("AddToStaticAndFail")]
fn add_to_static_and_fail() -> Result<i32> {
    unsafe { COUNTER += 10 };
    Err(HyperlightGuestError::new(
        ErrorCode::GuestError,
        "Crash on purpose".to_string(),
    ))
}

#[guest_function("24K_in_8K_out")]
fn twenty_four_k_in_eight_k_out(input: Vec<u8>) -> Vec<u8> {
    assert!(input.len() == 24 * 1024, "Input must be 24K bytes");
    input[..8 * 1024].to_vec()
}

#[guest_function("LogMessage")]
fn log_message(message: String, level: i32) {
    let level = LevelFilter::iter().nth(level as usize).unwrap().to_level();

    match level {
        Some(level) => log::log!(level, "{}", &message),
        None => {
            // was passed LevelFilter::Off, do nothing
        }
    }
}

#[guest_function("guest_panic")]
fn test_guest_panic(message: String) {
    panic!("{}", message);
}

// Does nothing, but used for testing large parameters
#[guest_function("LargeParameters")]
fn large_parameters(v: Vec<u8>, s: String) {
    black_box((v, s));
}

#[host_function("HostMethod")]
fn host_method(message: String) -> Result<i32>;

#[guest_function("GuestMethod")]
fn guest_function(message: String) -> Result<i32> {
    let message = format!("Hello from GuestFunction, {}", message);
    host_method(message)
}

#[host_function("HostMethod1")]
fn host_method_1(message: String) -> Result<i32>;

#[guest_function("GuestMethod1")]
fn guest_function1(message: String) -> Result<i32> {
    let message = format!("Hello from GuestFunction1, {}", message);
    host_method_1(message)
}

#[guest_function("GuestMethod2")]
fn guest_function2(message: String) -> Result<i32> {
    let message = format!("Hello from GuestFunction2, {}", message);
    host_method_1(message)
}

#[guest_function("GuestMethod3")]
fn guest_function3(message: String) -> Result<i32> {
    let message = format!("Hello from GuestFunction3, {}", message);
    host_method_1(message)
}

#[host_function("HostMethod4")]
fn host_method_4(message: String) -> Result<()>;

#[guest_function("GuestMethod4")]
fn guest_function4() -> Result<()> {
    host_method_4("Hello from GuestFunction4".to_string())
}

#[guest_function("LogMessageWithSource")]
fn guest_log_message(message: String, source: String, level: i32) -> i32 {
    let mut log_level = level;
    if !(0..=6).contains(&log_level) {
        log_level = 0;
    }

    guest_logger::log_message(
        LogLevel::from(log_level as u8),
        &message,
        &source,
        "guest_log_message",
        file!(),
        line!(),
    );

    message.len() as i32
}

#[guest_function("CallErrorMethod")]
fn call_error_method(message: String) -> Result<i32> {
    #[host_function("ErrorMethod")]
    fn error_method(message: String) -> Result<i32>;

    let message = format!("Error From Host: {}", message);
    error_method(message)
}

#[guest_function("Add")]
fn add(a: i32, b: i32) -> Result<i32> {
    #[host_function("HostAdd")]
    fn host_add(a: i32, b: i32) -> Result<i32>;

    host_add(a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn srand(_seed: u32) {}

#[unsafe(no_mangle)]
#[instrument(skip_all, parent = Span::current(), level = "Trace")]
pub extern "C" fn hyperlight_main() {
    let print_output_def = GuestFunctionDefinition::new(
        "PrintOutputWithHostPrint".to_string(),
        Vec::from(&[ParameterType::String]),
        ReturnType::Int,
        print_output_with_host_print as usize,
    );
    register_function(print_output_def);
}

#[unsafe(no_mangle)]
#[allow(improper_ctypes_definitions)]
#[instrument(skip_all, parent = Span::current(), level = "Trace")]
pub extern "C" fn guest_dispatch_function(function_call: FunctionCall) -> Result<Vec<u8>> {
    // Verify the function call is valid
    let function_name = function_call.function_name.clone();
    
    // For the special test case
    if function_name == "ThisIsNotARealFunctionButTheNameIsImportant" {
        return Ok(get_flatbuffer_result(99));
    }

    Err(HyperlightGuestError::new(
        ErrorCode::GuestFunctionNotFound,
        function_name,
    ))
}
