// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCallType;
use hyperlight_common::flatbuffer_wrappers::function_types::{FunctionCallResult, Values};
use hyperlight_common::flatbuffer_wrappers::guest_error::{ErrorCode, GuestError};
use hyperlight_common::flatbuffer_wrappers::guest_log_data::GuestLogData;
use hyperlight_common::flatbuffer_wrappers::guest_log_level::LogLevel;
use hyperlight_common::outb::{Exception, OutBAction};
use hyperlight_common::transport::{MsgKind, PendingMessage};
use tracing::{Span, instrument};

use super::host_funcs::FunctionRegistry;
#[cfg(feature = "mem_profile")]
use crate::hypervisor::regs::CommonRegisters;
use crate::mem::mgr::SandboxMemoryManager;
use crate::mem::shared_mem::HostSharedMemory;
use crate::mem::virtq;
#[cfg(feature = "mem_profile")]
use crate::sandbox::trace::MemTraceInfo;

/// Errors that can occur when handling an outb operation from the guest.
#[derive(Debug, thiserror::Error)]
pub enum HandleOutbError {
    #[error("Execution was canceled by the host")]
    CanceledByHost,
    #[error("Guest aborted: error code {code}, message: {message}")]
    GuestAborted {
        /// The error code from the guest
        code: u8,
        /// The error message from the guest
        message: String,
    },
    #[error("Invalid outb port: {0}")]
    InvalidPort(String),
    #[error("Failed to read host function call: {0}")]
    ReadHostFunctionCall(String),
    #[error("Failed to acquire lock at {0}:{1} - {2}")]
    LockFailed(&'static str, u32, String),
    #[error("Failed to write host function response: {0}")]
    WriteHostFunctionResponse(String),
    #[error("Invalid character for debug print: {0}")]
    InvalidDebugPrintChar(u32),
    #[cfg(feature = "mem_profile")]
    #[error("Memory profiling error: {0}")]
    MemProfile(String),
}

pub(crate) fn emit_guest_log(log_data: &GuestLogData) {
    // Emit guest log data as a tracing event with structured fields.
    //
    // We match on the level at runtime because tracing macros determine their
    // level at compile time. Guest file/line/module are passed as structured
    // fields (rather than tracing metadata) because they originate from the
    // guest, not from this call site.
    //
    // Consumers using a `log` logger (without a tracing subscriber) still
    // receive these events thanks to the `tracing` crate's `log` feature,
    // which forwards tracing events to the `log` facade when no subscriber
    // is set.
    let source_file = log_data.source_file.as_str();
    let line = log_data.line;
    let source = log_data.source.as_str();
    let message = log_data.message.as_str();

    match &log_data.level {
        LogLevel::Error | LogLevel::Critical => {
            tracing::error!(
                target: "hyperlight_guest",
                guest_file = source_file,
                guest_line = line,
                guest_module = source,
                "{}",
                message
            );
        }
        LogLevel::Warning => {
            tracing::warn!(
                target: "hyperlight_guest",
                guest_file = source_file,
                guest_line = line,
                guest_module = source,
                "{}",
                message
            );
        }
        LogLevel::Information => {
            tracing::info!(
                target: "hyperlight_guest",
                guest_file = source_file,
                guest_line = line,
                guest_module = source,
                "{}",
                message
            );
        }
        LogLevel::Debug => {
            tracing::debug!(
                target: "hyperlight_guest",
                guest_file = source_file,
                guest_line = line,
                guest_module = source,
                "{}",
                message
            );
        }
        LogLevel::Trace | LogLevel::None => {
            tracing::trace!(
                target: "hyperlight_guest",
                guest_file = source_file,
                guest_line = line,
                guest_module = source,
                "{}",
                message
            );
        }
    }
}

const ABORT_TERMINATOR: u8 = 0xFF;
const MAX_ABORT_BUFFER_LEN: usize = 1024;

fn outb_abort(
    mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
    data: u32,
) -> Result<(), HandleOutbError> {
    let buffer = mem_mgr
        .get_abort_buffer_mut()
        .map_err(|e| HandleOutbError::ReadHostFunctionCall(e.to_string()))?;

    let bytes = data.to_le_bytes(); // [len, b1, b2, b3]
    let len = bytes[0].min(3);

    for &b in &bytes[1..=len as usize] {
        if b == ABORT_TERMINATOR {
            let guest_error_code = *buffer.first().unwrap_or(&0);

            let result = {
                let message = if let Some(&maybe_exception_code) = buffer.get(1) {
                    match Exception::try_from(maybe_exception_code) {
                        Ok(exception) => {
                            let extra_msg = String::from_utf8_lossy(&buffer[2..]);
                            format!("Exception: {:?} | {}", exception, extra_msg)
                        }
                        Err(_) => String::from_utf8_lossy(&buffer[1..]).into(),
                    }
                } else {
                    String::new()
                };

                Err(HandleOutbError::GuestAborted {
                    code: guest_error_code,
                    message,
                })
            };

            buffer.clear();
            return result;
        }

        if buffer.len() >= MAX_ABORT_BUFFER_LEN {
            buffer.clear();
            return Err(HandleOutbError::GuestAborted {
                code: 0,
                message: "Guest abort buffer overflowed".into(),
            });
        }

        buffer.push(b);
    }
    Ok(())
}

/// Handles OutB operations from the guest.
#[instrument(err(Debug), skip_all, parent = Span::current(), level= "Trace")]
pub(crate) fn handle_outb(
    mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
    host_funcs: &FunctionRegistry,
    port: u16,
    data: u32,
    #[cfg(feature = "mem_profile")] regs: &CommonRegisters,
    #[cfg(feature = "mem_profile")] trace_info: &mut MemTraceInfo,
) -> Result<(), HandleOutbError> {
    match port
        .try_into()
        .map_err(|e: anyhow::Error| HandleOutbError::InvalidPort(e.to_string()))?
    {
        OutBAction::VirtqNotify => outb_virtq_call(mem_mgr, host_funcs),
        OutBAction::Abort => outb_abort(mem_mgr, data),
        OutBAction::DebugPrint => {
            let ch: char = match char::from_u32(data) {
                Some(c) => c,
                None => {
                    return Err(HandleOutbError::InvalidDebugPrintChar(data));
                }
            };

            eprint!("{}", ch);
            Ok(())
        }
        #[cfg(feature = "trace_guest")]
        OutBAction::TraceBatch => Ok(()),
        #[cfg(feature = "mem_profile")]
        OutBAction::TraceMemoryAlloc => trace_info.handle_trace_mem_alloc(regs, mem_mgr),
        #[cfg(feature = "mem_profile")]
        OutBAction::TraceMemoryFree => trace_info.handle_trace_mem_free(regs, mem_mgr),
    }
}

/// Look up `name` and call it.
///
/// The registry is immutable for the duration of execution, so lookup takes no
/// lock and concurrent-safe functions called from several vCPUs run in
/// parallel. `FnMut` registrations serialize on their own mutex.
fn invoke_host_function(
    host_funcs: &FunctionRegistry,
    name: &str,
    args: Values,
) -> Result<crate::Result<Values>, HandleOutbError> {
    let function = host_funcs.host_function(name);
    Ok(function.and_then(|function| {
        crate::metrics::maybe_time_and_emit_host_call(name, || function.call(args))
    }))
}

/// Per-lane reusable G2H decode/encode scratch state for SMP vCPU slots.
#[cfg_attr(not(smp_backend), allow(dead_code))]
pub(crate) struct G2hBuffers {
    pub(crate) mux: hyperlight_common::stream::Mux,
    pub(crate) encode: Vec<u8>,
    pub(crate) rx_scratch: Vec<u8>,
}

impl Default for G2hBuffers {
    fn default() -> Self {
        Self {
            mux: hyperlight_common::stream::Mux::new(
                hyperlight_common::stream::Side::Host,
                hyperlight_common::stream::DEFAULT_WINDOW,
            ),
            encode: Vec::new(),
            rx_scratch: Vec::new(),
        }
    }
}

/// Drain G2H messages published before this notification.
fn outb_virtq_call(
    mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
    host_funcs: &FunctionRegistry,
) -> Result<(), HandleOutbError> {
    let dims = mem_mgr.layout.get_g2h_queue_dims();
    let SandboxMemoryManager {
        transports,
        mux,
        encode_buffer,
        rx_scratch,
        ..
    } = mem_mgr;
    let consumer = transports.first_mut().and_then(|t| t.g2h_consumer.as_mut());
    let Some(consumer) = consumer else {
        return Err(HandleOutbError::ReadHostFunctionCall(
            "G2H consumer is not attached".into(),
        ));
    };

    handle_g2h(
        consumer,
        dims,
        host_funcs,
        mux,
        encode_buffer,
        rx_scratch,
        true,
        || Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_g2h<G>(
    consumer: &mut virtq::G2hConsumer,
    dims: hyperlight_common::layout::QueueDims,
    host_funcs: &FunctionRegistry,
    mux: &mut hyperlight_common::stream::Mux,
    encode_buffer: &mut Vec<u8>,
    rx_scratch: &mut Vec<u8>,
    allow_streams: bool,
    mut access: impl FnMut() -> Result<G, HandleOutbError>,
) -> Result<(), HandleOutbError> {
    use hyperlight_common::flatbuffer_wrappers::function_types::{Value, ValueType};

    // Drain entries, processing logs (and stream messages on 1-vCPU), until we find one call.
    let mut budget = dims.size().get();
    let (mut message, reply, guard) = loop {
        if !allow_streams {
            if budget == 0 {
                return Ok(());
            }
            budget -= 1;
        }
        let guard = access()?;
        let maybe_next = consumer.poll(dims.pool_len()).map_err(|error| {
            HandleOutbError::ReadHostFunctionCall(format!("G2H poll failed: {error}"))
        })?;

        let Some((request, reply)) = maybe_next else {
            // No entry can be a backpressure or prefill notification.
            return Ok(());
        };

        let message = virtq::RecvMessage::new(request)
            .map_err(|error| HandleOutbError::ReadHostFunctionCall(error.to_string()))?;

        match message.kind() {
            MsgKind::Request => break (message, reply, guard),
            MsgKind::Stream if !allow_streams => {
                return Err(HandleOutbError::ReadHostFunctionCall(
                    "SMP G2H does not support stream messages".into(),
                ));
            }
            _ => {
                virtq::recv_one_way_with(consumer, mux, message, reply, rx_scratch)
                    .map_err(|error| HandleOutbError::ReadHostFunctionCall(format!("{error:#}")))?;
                drop(guard);
            }
        }
    };

    let cid = message.cid();
    if cid == 0 {
        return Err(HandleOutbError::ReadHostFunctionCall(
            "G2H request has correlation ID zero".into(),
        ));
    }

    let mut resp = reply.into_writable().map_err(|_| {
        HandleOutbError::WriteHostFunctionResponse(
            "G2H request has no writable response buffers".into(),
        )
    })?;

    let call = message
        .decode_call_with(mux, rx_scratch)
        .map_err(|error| HandleOutbError::ReadHostFunctionCall(error.to_string()))?;

    if call.function_call_type() != FunctionCallType::Host {
        return Err(HandleOutbError::ReadHostFunctionCall(
            "G2H request does not target a host function".into(),
        ));
    }

    if !allow_streams
        && (call
            .parameters
            .iter()
            .any(|v| matches!(v, Value::StreamReader(_)))
            || call.return_types.contains(&ValueType::StreamReader))
    {
        return Err(HandleOutbError::ReadHostFunctionCall(
            "SMP host function calls do not support byte streams".into(),
        ));
    }

    let name = call.function_name;
    let args = call.parameters;

    drop(guard);
    let result = invoke_host_function(host_funcs, &name, args)?
        .map_err(|err| GuestError::new(ErrorCode::HostFunctionError, err.to_string()));

    let mut result = FunctionCallResult::new(result);
    if !allow_streams && result.readers().next().is_some() {
        result = FunctionCallResult::new(Err(GuestError::new(
            ErrorCode::HostFunctionError,
            "SMP host functions do not support byte streams".into(),
        )));
    }
    let resp_capacity = resp.capacity();

    // A reader that cannot transfer fails the call like a host function error. Dropping the
    // result closes the reader. Only a failed Mux fails the error result too.
    let mut pending = match PendingMessage::new_result(result, cid, mux) {
        Ok(pending) => pending,
        Err(err) => {
            let inner = GuestError::new(ErrorCode::HostFunctionError, err.to_string());
            let error = FunctionCallResult::new(Err(inner));

            PendingMessage::new_result(error, cid, mux)
                .map_err(|err| HandleOutbError::WriteHostFunctionResponse(err.to_string()))?
        }
    };

    // Capacity is checked before writing, so an oversized result leaves the
    // chain untouched and can be replaced with a bounded transport error.
    let guard = {
        let encoded = pending
            .encode(encode_buffer)
            .map_err(|err| HandleOutbError::WriteHostFunctionResponse(err.to_string()))?;

        virtq::try_write_response(&mut resp, &encoded, dims.pool_len(), || Ok(access()?)).map_err(
            |err| match err.downcast::<HandleOutbError>() {
                Ok(outb_err) => outb_err,
                Err(other) => HandleOutbError::WriteHostFunctionResponse(other.to_string()),
            },
        )?
    };

    let _guard = if let Some(guard) = guard {
        guard
    } else {
        drop(pending);

        let fallback = FunctionCallResult::new(Err(GuestError::new(
            ErrorCode::HostFunctionError,
            "Host response exceeds virtqueue capacity".into(),
        )));

        pending = PendingMessage::new_result(fallback, cid, mux)
            .map_err(|err| HandleOutbError::WriteHostFunctionResponse(err.to_string()))?;

        let encoded = pending
            .encode(encode_buffer)
            .map_err(|err| HandleOutbError::WriteHostFunctionResponse(err.to_string()))?;

        // The guest must receive a response for this correlation id. Failure
        // to fit even this small error makes the transport unusable.
        virtq::try_write_response(&mut resp, &encoded, dims.pool_len(), || Ok(access()?))
            .map_err(|err| match err.downcast::<HandleOutbError>() {
                Ok(outb_err) => outb_err,
                Err(other) => HandleOutbError::WriteHostFunctionResponse(other.to_string()),
            })?
            .ok_or_else(|| {
                HandleOutbError::WriteHostFunctionResponse(format!(
                    "Writable response capacity {resp_capacity} cannot hold a transport error"
                ))
            })?
    };

    pending
        .settle(consumer.complete(message.into_chain(), resp))
        .map_err(|err| HandleOutbError::WriteHostFunctionResponse(err.to_string()))?;

    if encode_buffer.capacity() > virtq::MAX_RETAINED_G2H_SCRATCH {
        encode_buffer.clear();
        encode_buffer.shrink_to(virtq::MAX_RETAINED_G2H_SCRATCH);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use hyperlight_common::flatbuffer_wrappers::guest_log_level::LogLevel;
    use hyperlight_testing::logger::{LOGGER, Logger};
    use tracing_core::callsite::rebuild_interest_cache;

    use super::{GuestLogData, emit_guest_log};
    use crate::testing::log_values::test_value_as_str;

    fn new_guest_log_data(level: LogLevel) -> GuestLogData {
        GuestLogData::new(
            "test log".to_string(),
            "test source".to_string(),
            level,
            "test caller".to_string(),
            "test source file".to_string(),
            123,
        )
    }

    // Verifies that guest log events are forwarded to a `log` logger when no
    // tracing subscriber is set.
    #[test]
    #[ignore]
    fn test_log_emit_guest_log() {
        Logger::initialize_test_logger();
        LOGGER.set_max_level(log::LevelFilter::Off);

        emit_guest_log(&new_guest_log_data(LogLevel::Information));
        assert_eq!(0, LOGGER.num_log_calls());
        LOGGER.clear_log_calls();

        LOGGER.set_max_level(log::LevelFilter::Trace);
        let levels = vec![
            LogLevel::Trace,
            LogLevel::Debug,
            LogLevel::Information,
            LogLevel::Warning,
            LogLevel::Error,
            LogLevel::Critical,
            LogLevel::None,
        ];

        for level in levels {
            LOGGER.clear_log_calls();
            emit_guest_log(&new_guest_log_data(level));

            LOGGER.test_log_records(|log_calls| {
                let expected_level: tracing::Level = match level {
                    LogLevel::Trace => tracing::Level::TRACE,
                    LogLevel::Debug => tracing::Level::DEBUG,
                    LogLevel::Information => tracing::Level::INFO,
                    LogLevel::Warning => tracing::Level::WARN,
                    LogLevel::Error | LogLevel::Critical => tracing::Level::ERROR,
                    LogLevel::None => tracing::Level::TRACE,
                };

                assert_eq!(
                    log_calls
                        .iter()
                        .filter(|log_call| {
                            log_call.level.as_str() == expected_level.as_str()
                                && log_call.args.contains("test log")
                        })
                        .count(),
                    1,
                    "log call did not occur for level {level:?}"
                );
            });
        }
    }

    // Tests that guest logs emit traces when a trace subscriber is set
    // this test is ignored because it is incompatible with other tests , specifically those which require a logger for tracing
    // marking  this test as ignored means that running `cargo test` will not run this test but will allow a developer who runs that command
    // from their workstation to be successful without needed to know about test interdependencies
    // this test will be run explicitly as a part of the CI pipeline
    #[ignore]
    #[test]
    fn test_trace_emit_guest_log() {
        Logger::initialize_log_tracer();
        rebuild_interest_cache();
        let subscriber =
            hyperlight_testing::tracing_subscriber::TracingSubscriber::new(tracing::Level::TRACE);
        tracing::subscriber::with_default(subscriber.clone(), || {
            let levels = vec![
                LogLevel::Trace,
                LogLevel::Debug,
                LogLevel::Information,
                LogLevel::Warning,
                LogLevel::Error,
                LogLevel::Critical,
                LogLevel::None,
            ];
            for level in levels {
                let log_data: GuestLogData = new_guest_log_data(level);
                subscriber.clear();
                emit_guest_log(&log_data);

                subscriber.test_trace_records(|_, events| {
                    let expected_level = match level {
                        LogLevel::Trace => "TRACE",
                        LogLevel::Debug => "DEBUG",
                        LogLevel::Information => "INFO",
                        LogLevel::Warning => "WARN",
                        LogLevel::Error => "ERROR",
                        LogLevel::Critical => "ERROR",
                        LogLevel::None => "TRACE",
                    };

                    let mut count_matching_events = 0;

                    for json_value in events {
                        let event_values = json_value.as_object().unwrap().get("event").unwrap();
                        let metadata_values_map =
                            event_values.get("metadata").unwrap().as_object().unwrap();
                        let event_values_map = event_values.as_object().unwrap();
                        test_value_as_str(metadata_values_map, "level", expected_level);
                        test_value_as_str(event_values_map, "guest_file", "test source file");
                        test_value_as_str(event_values_map, "guest_module", "test source");
                        test_value_as_str(metadata_values_map, "target", "hyperlight_guest");
                        count_matching_events += 1;
                    }
                    assert!(
                        count_matching_events == 1,
                        "trace log call did not occur for level {:?}",
                        level.clone()
                    );
                });
            }
        });
    }

    mod host_calls {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};
        use std::thread;
        use std::time::Duration;

        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, Values};

        use super::super::invoke_host_function;
        use crate::HostFunctions;
        use crate::func::{Registerable, ValueTuple};
        use crate::sandbox::host_funcs::FunctionRegistry;

        const CALLERS: usize = 8;
        const WAIT: Duration = Duration::from_secs(10);

        fn registry(funcs: HostFunctions) -> Arc<FunctionRegistry> {
            Arc::new(funcs.into_inner())
        }

        fn call_from_threads(registry: &Arc<FunctionRegistry>) -> Vec<Values> {
            let handles: Vec<_> = (0..CALLERS)
                .map(|_| {
                    let registry = registry.clone();
                    thread::spawn(move || {
                        invoke_host_function(&registry, "f", Values::new())
                            .unwrap()
                            .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        }

        #[test]
        fn concurrent_function_runs_eight_calls_at_once() {
            // Every call blocks until all eight are inside the function. A bounded
            // wait turns a serialized implementation into a failure, not a hang.
            let arrived = Arc::new((Mutex::new(0usize), Condvar::new()));
            let mut funcs = HostFunctions::empty();
            let shared = arrived.clone();
            funcs
                .register_concurrent_host_function("f", move || {
                    let (count, all_here) = &*shared;
                    let mut count = count.lock().unwrap();
                    *count += 1;
                    all_here.notify_all();
                    let (count, timeout) = all_here
                        .wait_timeout_while(count, WAIT, |count| *count < CALLERS)
                        .unwrap();
                    assert!(!timeout.timed_out(), "only {} calls overlapped", *count);
                    Ok(1i32)
                })
                .unwrap();

            let results = call_from_threads(&registry(funcs));
            assert!(results.iter().all(|r| r.as_slice() == [Value::Int(1)]));
        }

        #[test]
        fn fn_mut_function_stays_serialized() {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let overlaps = Arc::new(AtomicUsize::new(0));
            let mut funcs = HostFunctions::empty();
            let (flight, overlap) = (in_flight.clone(), overlaps.clone());
            let mut calls = 0i32;
            funcs
                .register_host_function("f", move || {
                    if flight.fetch_add(1, Ordering::SeqCst) != 0 {
                        overlap.fetch_add(1, Ordering::SeqCst);
                    }
                    thread::sleep(Duration::from_millis(5));
                    calls += 1;
                    flight.fetch_sub(1, Ordering::SeqCst);
                    Ok(calls)
                })
                .unwrap();

            let results = call_from_threads(&registry(funcs));
            assert_eq!(overlaps.load(Ordering::SeqCst), 0);
            let mut seen: Vec<_> = results
                .into_iter()
                .map(|r| i32::from_value(r).unwrap())
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, (1..=CALLERS as i32).collect::<Vec<_>>());
        }

        #[test]
        fn unknown_function_is_an_error_result() {
            let registry = registry(HostFunctions::empty());
            assert!(
                invoke_host_function(&registry, "missing", Values::new())
                    .unwrap()
                    .is_err()
            );
        }

        #[test]
        fn canceled_by_host_survives_anyhow_downcast_without_stringification() {
            use super::super::HandleOutbError;

            let wrapped: anyhow::Result<()> = Err(HandleOutbError::CanceledByHost.into());
            let recovered = wrapped.map_err(|err| match err.downcast::<HandleOutbError>() {
                Ok(HandleOutbError::CanceledByHost) => HandleOutbError::CanceledByHost,
                Ok(other) => HandleOutbError::WriteHostFunctionResponse(other.to_string()),
                Err(err) => HandleOutbError::WriteHostFunctionResponse(err.to_string()),
            });
            assert!(matches!(recovered, Err(HandleOutbError::CanceledByHost)));
        }
    }
}
