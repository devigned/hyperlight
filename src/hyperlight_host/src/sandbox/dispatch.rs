// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! FIFO dispatch of guest-to-host messages.

use std::fmt::Display;

use anyhow::{Context, anyhow};
use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCallType;
use hyperlight_common::flatbuffer_wrappers::function_types::{
    FunctionCallResult, Value, ValueType, Values,
};
use hyperlight_common::flatbuffer_wrappers::guest_error::{ErrorCode, GuestError};
use hyperlight_common::layout::QueueDims;
use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
use hyperlight_common::transport::{MsgKind, PendingMessage};

use super::host_funcs::FunctionRegistry;
use super::outb::emit_guest_log;
use crate::mem::mgr::SandboxMemoryManager;
use crate::mem::shared_mem::HostSharedMemory;
use crate::mem::virtq::{
    G2hConsumer, G2hReply, MAX_RETAINED_G2H_SCRATCH, RecvMessage, try_write_response,
};

/// Tracks one outstanding guest call across queue polls.
pub(crate) struct PendingCall {
    cid: u32,
    pub(crate) result: Option<FunctionCallResult>,
}

impl PendingCall {
    /// Expect one result for the published call.
    pub(crate) fn new(cid: u32) -> Self {
        Self { cid, result: None }
    }
}

/// Per-lane reusable G2H decode/encode scratch state for SMP vCPU slots.
#[cfg_attr(not(smp_backend), allow(dead_code))]
pub(crate) struct G2hBuffers {
    pub(crate) mux: Mux,
    pub(crate) encode: Vec<u8>,
    pub(crate) rx_scratch: Vec<u8>,
}

impl Default for G2hBuffers {
    fn default() -> Self {
        Self {
            mux: Mux::new(Side::Host, DEFAULT_WINDOW),
            encode: Vec::new(),
            rx_scratch: Vec::new(),
        }
    }
}

/// Failures that prevent the host from replying to a guest request.
#[derive(Debug, thiserror::Error)]
pub enum GuestRequestError {
    #[error("Execution was canceled by the host")]
    CanceledByHost,
    #[error("Failed to read host function call: {0}")]
    ReadHostFunctionCall(String),
    #[error("Failed to write host function response: {0}")]
    WriteHostFunctionResponse(String),
}

impl GuestRequestError {
    /// Request validation and decoding both count as read failures.
    fn read(err: impl Display) -> Self {
        Self::ReadHostFunctionCall(err.to_string())
    }

    /// Encoding and publishing a reply can fail with different error types.
    fn write(err: impl Display) -> Self {
        Self::WriteHostFunctionResponse(err.to_string())
    }
}

/// Errors while receiving a G2H message or sending its reply.
#[derive(Debug, thiserror::Error)]
pub(crate) enum DispatchError {
    #[error("G2H consumer is not attached")]
    Detached,
    #[error("{0:#}")]
    Transport(#[from] anyhow::Error),
    #[error(transparent)]
    Request(#[from] GuestRequestError),
}

/// Look up `name` and invoke it without locking the registry.
///
/// Concurrent-safe host functions run in parallel across vCPUs, while `FnMut`
/// registrations serialize on their own per-function mutex.
fn invoke_host_function(
    host_funcs: &FunctionRegistry,
    name: &str,
    args: Values,
) -> crate::Result<Values> {
    let function = host_funcs.host_function(name);
    function.and_then(|function| {
        crate::metrics::maybe_time_and_emit_host_call(name, || function.call(args))
    })
}

/// Process messages in order until we reply to a request or the queue is empty.
/// `host_funcs` permits requests. `pending` accepts one matching response.
pub(crate) fn dispatch_guest_requests(
    mem_mgr: &mut SandboxMemoryManager<HostSharedMemory>,
    host_funcs: Option<&FunctionRegistry>,
    mut pending: Option<&mut PendingCall>,
) -> Result<(), DispatchError> {
    let max_recv_len = mem_mgr.layout.get_g2h_queue_dims().pool_len();
    let SandboxMemoryManager {
        transports,
        mux,
        encode_buffer,
        rx_scratch,
        ..
    } = mem_mgr;
    let consumer = transports
        .first_mut()
        .and_then(|t| t.g2h_consumer.as_mut())
        .ok_or(DispatchError::Detached)?;

    loop {
        let maybe_next = consumer.poll(max_recv_len).context("G2H poll failed")?;

        let Some((recv, reply)) = maybe_next else {
            break;
        };

        let message = RecvMessage::new(recv).context("Failed to read G2H message header")?;

        match message.kind() {
            MsgKind::Log | MsgKind::Stream => {
                recv_one_way(consumer, mux, message, reply, rx_scratch)?;
            }
            MsgKind::Request => {
                recv_request(
                    consumer,
                    mux,
                    message,
                    reply,
                    max_recv_len,
                    encode_buffer,
                    rx_scratch,
                    host_funcs,
                )?;
                break;
            }
            MsgKind::Response => {
                recv_result(consumer, mux, message, reply, pending.as_deref_mut())?;
            }
        }
    }

    Ok(())
}

/// Process one G2H `Log` or `Stream` message and complete its chain.
pub(crate) fn recv_one_way(
    consumer: &mut G2hConsumer,
    mux: &mut Mux,
    mut message: RecvMessage,
    reply: G2hReply,
    rx_scratch: &mut Vec<u8>,
) -> Result<(), DispatchError> {
    let kind = message.kind();

    if !matches!(kind, MsgKind::Log | MsgKind::Stream) {
        return Err(anyhow!("Unexpected G2H {kind:?} message").into());
    }

    if message.cid() != 0 {
        return Err(anyhow!("G2H {kind:?} message has a correlation ID").into());
    }

    if !matches!(reply, G2hReply::Ack(_)) {
        return Err(anyhow!("G2H {kind:?} message has writable buffers").into());
    }

    let log = if kind == MsgKind::Log {
        Some(
            message
                .decode_log_with(rx_scratch)
                .context("Invalid G2H log")?,
        )
    } else {
        message
            .recv_records_with(mux, rx_scratch)
            .context("Invalid G2H stream message")?;
        None
    };

    consumer
        .complete(message.into_chain(), reply)
        .context("Failed to complete G2H message")?;

    if let Some(log) = log {
        emit_guest_log(&log);
    }

    Ok(())
}

/// Validate the request, call the host and reply on the same chain.
/// Stream transfers commit only when the guest can see the reply.
#[allow(clippy::too_many_arguments)]
fn recv_request(
    consumer: &mut G2hConsumer,
    mux: &mut Mux,
    mut message: RecvMessage,
    reply: G2hReply,
    pool_limit: usize,
    encode_buffer: &mut Vec<u8>,
    rx_scratch: &mut Vec<u8>,
    host_funcs: Option<&FunctionRegistry>,
) -> Result<(), DispatchError> {
    let host_funcs = host_funcs.context("Unexpected G2H Request message")?;
    let cid = message.cid();

    if cid == 0 {
        return Err(GuestRequestError::read("G2H request has correlation ID zero").into());
    }

    let Ok(mut resp) = reply.into_writable() else {
        return Err(
            GuestRequestError::write("G2H request has no writable response buffers").into(),
        );
    };

    let call = message
        .decode_call_with(mux, rx_scratch)
        .map_err(GuestRequestError::read)?;

    if call.function_call_type() != FunctionCallType::Host {
        return Err(GuestRequestError::read("G2H request does not target a host function").into());
    }

    let result = invoke_host_function(host_funcs, &call.function_name, call.parameters)
        .map_err(|err| GuestError::new(ErrorCode::HostFunctionError, err.to_string()));

    let result = FunctionCallResult::new(result);
    let resp_capacity = resp.capacity();

    // A reader that cannot transfer fails the call. Dropping the result closes it.
    let mut pending = match PendingMessage::new_result(result, cid, mux) {
        Ok(pending) => pending,
        Err(err) => {
            let inner = GuestError::new(ErrorCode::HostFunctionError, err.to_string());
            let error = FunctionCallResult::new(Err(inner));

            PendingMessage::new_result(error, cid, mux).map_err(GuestRequestError::write)?
        }
    };

    // Capacity is checked before writing, so an oversized result leaves the chain untouched.
    let published = {
        let encoded = pending
            .encode(encode_buffer)
            .map_err(GuestRequestError::write)?;

        try_write_response(&mut resp, &encoded, pool_limit, || Ok(()))
            .map_err(GuestRequestError::write)?
            .is_some()
    };

    if !published {
        drop(pending);

        let fallback = FunctionCallResult::new(Err(GuestError::new(
            ErrorCode::HostFunctionError,
            "Host response exceeds virtqueue capacity".into(),
        )));

        pending =
            PendingMessage::new_result(fallback, cid, mux).map_err(GuestRequestError::write)?;

        let encoded = pending
            .encode(encode_buffer)
            .map_err(GuestRequestError::write)?;

        if try_write_response(&mut resp, &encoded, pool_limit, || Ok(()))
            .map_err(GuestRequestError::write)?
            .is_none()
        {
            return Err(GuestRequestError::write(format_args!(
                "Writable response capacity {resp_capacity} cannot hold a transport error"
            ))
            .into());
        }
    }

    pending
        .settle(consumer.complete(message.into_chain(), resp))
        .map_err(GuestRequestError::write)?;

    if encode_buffer.capacity() > MAX_RETAINED_G2H_SCRATCH {
        encode_buffer.clear();
        encode_buffer.shrink_to(MAX_RETAINED_G2H_SCRATCH);
    }

    Ok(())
}

/// Drain logs and serve up to one synchronous G2H host call on an SMP vCPU lane,
/// acquiring `access` only while reading or writing guest-shared virtqueue memory.
#[cfg_attr(not(smp_backend), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_smp_g2h<G>(
    consumer: &mut G2hConsumer,
    dims: QueueDims,
    host_funcs: &FunctionRegistry,
    mux: &mut Mux,
    encode_buffer: &mut Vec<u8>,
    rx_scratch: &mut Vec<u8>,
    mut access: impl FnMut() -> Result<G, GuestRequestError>,
) -> Result<(), GuestRequestError> {
    let mut budget = dims.size().get();
    let (mut message, reply, guard) = loop {
        if budget == 0 {
            return Ok(());
        }
        budget -= 1;

        let guard = access()?;
        let maybe_next = consumer
            .poll(dims.pool_len())
            .map_err(|error| GuestRequestError::read(format_args!("G2H poll failed: {error}")))?;

        let Some((request, reply)) = maybe_next else {
            return Ok(());
        };

        let message = RecvMessage::new(request).map_err(GuestRequestError::read)?;

        match message.kind() {
            MsgKind::Request => break (message, reply, guard),
            MsgKind::Stream => {
                return Err(GuestRequestError::read(
                    "SMP G2H does not support stream messages",
                ));
            }
            _ => {
                recv_one_way(consumer, mux, message, reply, rx_scratch)
                    .map_err(GuestRequestError::read)?;
                drop(guard);
            }
        }
    };

    let cid = message.cid();
    if cid == 0 {
        return Err(GuestRequestError::read(
            "G2H request has correlation ID zero",
        ));
    }

    let mut resp = reply
        .into_writable()
        .map_err(|_| GuestRequestError::write("G2H request has no writable response buffers"))?;

    let call = message
        .decode_call_with(mux, rx_scratch)
        .map_err(GuestRequestError::read)?;

    if call.function_call_type() != FunctionCallType::Host {
        return Err(GuestRequestError::read(
            "G2H request does not target a host function",
        ));
    }

    if call
        .parameters
        .iter()
        .any(|v| matches!(v, Value::StreamReader(_)))
        || call.return_types.contains(&ValueType::StreamReader)
    {
        return Err(GuestRequestError::read(
            "SMP host function calls do not support byte streams",
        ));
    }

    let name = call.function_name;
    let args = call.parameters;

    drop(guard);
    let result = invoke_host_function(host_funcs, &name, args)
        .map_err(|err| GuestError::new(ErrorCode::HostFunctionError, err.to_string()));

    let mut result = FunctionCallResult::new(result);
    if result.readers().next().is_some() {
        result = FunctionCallResult::new(Err(GuestError::new(
            ErrorCode::HostFunctionError,
            "SMP host functions do not support byte streams".into(),
        )));
    }
    let resp_capacity = resp.capacity();

    let mut pending = match PendingMessage::new_result(result, cid, mux) {
        Ok(pending) => pending,
        Err(err) => {
            let inner = GuestError::new(ErrorCode::HostFunctionError, err.to_string());
            let error = FunctionCallResult::new(Err(inner));
            PendingMessage::new_result(error, cid, mux).map_err(GuestRequestError::write)?
        }
    };

    let guard = {
        let encoded = pending
            .encode(encode_buffer)
            .map_err(GuestRequestError::write)?;

        try_write_response(&mut resp, &encoded, dims.pool_len(), || Ok(access()?)).map_err(
            |err| match err.downcast::<GuestRequestError>() {
                Ok(req_err) => req_err,
                Err(other) => GuestRequestError::write(other),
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

        pending =
            PendingMessage::new_result(fallback, cid, mux).map_err(GuestRequestError::write)?;

        let encoded = pending
            .encode(encode_buffer)
            .map_err(GuestRequestError::write)?;

        try_write_response(&mut resp, &encoded, dims.pool_len(), || Ok(access()?))
            .map_err(|err| match err.downcast::<GuestRequestError>() {
                Ok(req_err) => req_err,
                Err(other) => GuestRequestError::write(other),
            })?
            .ok_or_else(|| {
                GuestRequestError::write(format_args!(
                    "Writable response capacity {resp_capacity} cannot hold a transport error"
                ))
            })?
    };

    pending
        .settle(consumer.complete(message.into_chain(), resp))
        .map_err(GuestRequestError::write)?;

    if encode_buffer.capacity() > MAX_RETAINED_G2H_SCRATCH {
        encode_buffer.clear();
        encode_buffer.shrink_to(MAX_RETAINED_G2H_SCRATCH);
    }

    Ok(())
}

/// Record one matching result. Complete its chain even if decoding fails.
fn recv_result(
    consumer: &mut G2hConsumer,
    mux: &mut Mux,
    mut message: RecvMessage,
    reply: G2hReply,
    pending: Option<&mut PendingCall>,
) -> Result<(), DispatchError> {
    let call = pending.context("Unexpected G2H Response message")?;

    if call.result.is_some() {
        return Err(anyhow!("G2H has more than one guest function result").into());
    }

    if !matches!(reply, G2hReply::Ack(_)) {
        return Err(anyhow!("G2H result entry has writable buffers").into());
    }

    if message.cid() != call.cid {
        return Err(anyhow!("G2H guest function result correlation ID mismatch").into());
    }

    let decoded = message.decode_result(mux);

    consumer
        .complete(message.into_chain(), reply)
        .context("Failed to complete G2H guest function result")?;

    let result = decoded.context("Failed to decode G2H guest function result")?;

    call.result = Some(result);

    Ok(())
}

#[cfg(test)]
mod tests {
    use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
    use hyperlight_common::flatbuffer_wrappers::guest_log_data::GuestLogData;
    use hyperlight_common::flatbuffer_wrappers::guest_log_level::LogLevel;
    #[cfg(feature = "streams")]
    use hyperlight_common::stream::StatusFlags;
    use hyperlight_common::stream::{DEFAULT_WINDOW, Side};
    use hyperlight_common::transport::MsgHeader;
    use hyperlight_common::virtq::{BufferChainBuilder, MemOps, RingProducer};

    use super::*;
    use crate::func::{Registerable, ValueTuple};
    use crate::mem::mgr::tests::manager;
    use crate::mem::virtq::tests::TestCase;
    #[cfg(feature = "streams")]
    use crate::sandbox::initialized::drain_after_halt;
    use crate::sandbox::initialized::{on_call_halt, on_wait};
    use crate::{HostFunctions, HyperlightError};

    /// Publish each message with the given writable capacity. Zero means ack only.
    fn queued(messages: &[(Vec<u8>, u32)]) -> SandboxMemoryManager<HostSharedMemory> {
        let case = TestCase::new();
        let mgr = manager(&case);

        let mut producer = RingProducer::new(case.g2h_layout, case.mem.clone());
        let mut addr = case.g2h_pool_base;

        for (bytes, capacity) in messages {
            case.mem.write(addr, bytes).unwrap();
            let readable = BufferChainBuilder::new().readable(addr, bytes.len() as u32);
            addr += bytes.len() as u64;

            let chain = if *capacity == 0 {
                readable.build()
            } else {
                readable.writable(addr, *capacity).build()
            };

            producer.submit_available(&chain.unwrap()).unwrap();
            addr += u64::from(*capacity);
        }

        mgr
    }

    /// Pack a guest message into one readable buffer.
    fn encode(pending: PendingMessage<'_>) -> Vec<u8> {
        pending
            .encode(&mut Vec::new())
            .unwrap()
            .chunks()
            .flatten()
            .copied()
            .collect()
    }

    /// Pass the correlation ID to the callback so it can record call order.
    fn request(cid: u32) -> Vec<u8> {
        let mut guest = Mux::new(Side::Guest, DEFAULT_WINDOW);
        let call = FunctionCall::new(
            "record".into(),
            cid.into_value(),
            FunctionCallType::Host,
            &[],
        );
        encode(PendingMessage::new_call(call, cid, &mut guest).unwrap())
    }

    /// A successful guest function result.
    fn response(cid: u32) -> Vec<u8> {
        let mut guest = Mux::new(Side::Guest, DEFAULT_WINDOW);
        let result = FunctionCallResult::new(Ok(7i32.into_value()));
        encode(PendingMessage::new_result(result, cid, &mut guest).unwrap())
    }

    /// Check both the protocol violation and its effect on the sandbox.
    fn assert_transport_error<T>(result: crate::Result<T>, expected: &str) {
        let Err(error) = result else {
            panic!("expected {expected}");
        };

        assert!(matches!(error, HyperlightError::TransportError(_)));
        assert!(error.is_poison_error());
        assert!(error.to_string().contains(expected), "{error:#}");
    }

    /// A malformed one-way header or chain must fail before payload decoding.
    fn one_way_error(kind: MsgKind, cid: u32, capacity: u32) -> DispatchError {
        let header = MsgHeader::new(kind, cid, 0, 0);
        let mut mgr = queued(&[(header.as_bytes().to_vec(), capacity)]);
        let consumer = mgr.transports[0].g2h_consumer.as_mut().unwrap();
        let (recv, reply) = consumer.poll(MsgHeader::SIZE).unwrap().unwrap();
        let message = RecvMessage::new(recv).unwrap();

        recv_one_way(consumer, &mut mgr.mux, message, reply, &mut mgr.rx_scratch).unwrap_err()
    }

    #[test]
    fn one_way_rejects_a_request() {
        let error = one_way_error(MsgKind::Request, 0, 0);
        assert!(error.to_string().contains("Unexpected G2H Request"));
    }

    #[test]
    fn one_way_rejects_a_stream_with_a_correlation_id() {
        let error = one_way_error(MsgKind::Stream, 1, 0);
        assert!(error.to_string().contains("correlation ID"));
    }

    #[test]
    fn one_way_rejects_a_log_with_writable_buffers() {
        let error = one_way_error(MsgKind::Log, 0, MsgHeader::SIZE as u32);
        assert!(error.to_string().contains("writable buffers"));
    }

    #[test]
    fn empty_queue_leaves_a_call_pending() {
        let mut mgr = queued(&[]);
        let mut call = PendingCall::new(1);

        dispatch_guest_requests(&mut mgr, None, Some(&mut call)).unwrap();

        assert!(call.result.is_none());
    }

    #[test]
    fn dispatcher_matches_a_result_and_serves_a_host_request() {
        let mut mgr = queued(&[(response(1), 0), (request(2), 512)]);
        let mut call = PendingCall::new(1);
        let (sent, calls) = std::sync::mpsc::channel();
        let mut funcs = HostFunctions::empty();
        funcs
            .register_host_function("record", move |cid: u32| {
                sent.send(cid).unwrap();
                Ok(())
            })
            .unwrap();
        let funcs = funcs.into_inner();

        dispatch_guest_requests(&mut mgr, Some(&funcs), Some(&mut call)).unwrap();

        let values = call.result.unwrap().into_inner().unwrap();
        assert_eq!(i32::from_value(values).unwrap(), 7);
        assert_eq!(calls.try_recv().unwrap(), 2);
        assert_eq!(
            mgr.transports[0]
                .g2h_consumer
                .as_ref()
                .unwrap()
                .used_cursor()
                .head(),
            3
        );
    }

    #[test]
    fn empty_wait_succeeds() {
        on_wait(&mut queued(&[]), &FunctionRegistry::default()).unwrap();
    }

    #[test]
    fn wait_processes_logs_and_stops_after_one_request() {
        let log = GuestLogData::new(
            "before call".into(),
            "guest".into(),
            LogLevel::Debug,
            "record".into(),
            "guest.rs".into(),
            1,
        );
        let payload = Vec::try_from(log).unwrap();
        let len = payload.len() as u32;
        let header = MsgHeader::new(MsgKind::Log, 0, len, len);
        let log = [header.as_bytes(), &payload].concat();
        let mut mgr = queued(&[(log, 0), (request(1), 512), (request(2), 512)]);

        let (sent, calls) = std::sync::mpsc::channel();
        let mut funcs = HostFunctions::empty();
        funcs
            .register_host_function("record", move |cid: u32| {
                sent.send(cid).unwrap();
                Ok(())
            })
            .unwrap();
        let funcs = funcs.into_inner();

        on_wait(&mut mgr, &funcs).unwrap();
        assert_eq!(calls.try_iter().collect::<Vec<_>>(), [1]);
        assert_eq!(
            mgr.transports[0]
                .g2h_consumer
                .as_ref()
                .unwrap()
                .used_cursor()
                .head(),
            3
        );

        on_wait(&mut mgr, &funcs).unwrap();
        assert_eq!(calls.try_iter().collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn wait_rejects_a_response() {
        let mut mgr = queued(&[(response(1), 0)]);
        let error = on_wait(&mut mgr, &FunctionRegistry::default()).unwrap_err();

        assert!(matches!(error, GuestRequestError::ReadHostFunctionCall(_)));
        assert!(error.to_string().contains("Unexpected G2H Response"));
    }

    #[test]
    fn wait_requires_a_writable_reply() {
        let mut mgr = queued(&[(request(1), 0)]);
        let error = on_wait(&mut mgr, &FunctionRegistry::default()).unwrap_err();

        assert!(matches!(
            error,
            GuestRequestError::WriteHostFunctionResponse(_)
        ));
    }

    #[test]
    fn detached_consumer_fails_a_wait() {
        let mut mgr = manager(&TestCase::new());
        mgr.transports[0].g2h_consumer = None;
        let error = on_wait(&mut mgr, &FunctionRegistry::default()).unwrap_err();

        assert!(matches!(error, GuestRequestError::ReadHostFunctionCall(_)));
    }

    #[test]
    fn detached_consumer_at_halt_does_not_poison() {
        let mut mgr = manager(&TestCase::new());
        mgr.transports[0].g2h_consumer = None;
        let Err(error) = on_call_halt(&mut mgr, 1) else {
            panic!("expected a detached consumer");
        };

        assert!(matches!(error, HyperlightError::Error(_)));
        assert!(!error.is_poison_error());
    }

    #[test]
    fn call_halt_rejects_a_request() {
        let mut mgr = queued(&[(request(1), 512)]);
        assert_transport_error(on_call_halt(&mut mgr, 1), "Unexpected G2H Request");
    }

    #[test]
    fn missing_g2h_result_is_fatal() {
        let mut mgr = queued(&[]);
        assert_transport_error(
            on_call_halt(&mut mgr, 1),
            "G2H has no guest function result",
        );
    }

    #[test]
    fn call_halt_rejects_duplicate_results() {
        let mut mgr = queued(&[(response(1), 0), (response(1), 0)]);
        assert_transport_error(
            on_call_halt(&mut mgr, 1),
            "more than one guest function result",
        );
    }

    #[test]
    fn call_halt_rejects_a_mismatched_result() {
        let mut mgr = queued(&[(response(2), 0)]);
        assert_transport_error(on_call_halt(&mut mgr, 1), "correlation ID mismatch");
    }

    #[test]
    fn call_halt_rejects_a_writable_result() {
        let mut mgr = queued(&[(response(1), 512)]);
        assert_transport_error(
            on_call_halt(&mut mgr, 1),
            "result entry has writable buffers",
        );
    }

    #[test]
    fn malformed_g2h_stream_message_is_fatal() {
        let mut records = MsgHeader::new(MsgKind::Stream, 0, 1, 1).as_bytes().to_vec();
        records.push(5); // Unknown record tag.
        let mut mgr = queued(&[(response(1), 0), (records, 0)]);

        assert_transport_error(on_call_halt(&mut mgr, 1), "Invalid G2H stream message");
    }

    #[cfg(feature = "streams")]
    #[test]
    fn call_halt_applies_status_after_the_result() {
        let mut guest = Mux::new(Side::Guest, DEFAULT_WINDOW);
        let status = encode(PendingMessage::new_status(&mut guest, StatusFlags::READY).unwrap());
        let mut mgr = queued(&[(response(1), 0), (status, 0)]);

        let result = on_call_halt(&mut mgr, 1).unwrap().into_inner().unwrap();

        assert_eq!(i32::from_value(result).unwrap(), 7);
        assert_eq!(mgr.mux.status(), StatusFlags::READY);
    }

    #[cfg(feature = "streams")]
    #[test]
    fn progress_halt_rejects_a_request() {
        let mut mgr = queued(&[(request(1), 512)]);
        assert_transport_error(drain_after_halt(&mut mgr, None), "Unexpected G2H Request");
    }

    #[cfg(feature = "streams")]
    #[test]
    fn progress_halt_rejects_a_response() {
        let mut mgr = queued(&[(response(1), 0)]);
        assert_transport_error(drain_after_halt(&mut mgr, None), "Unexpected G2H Response");
    }

    mod host_calls {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};
        use std::thread;
        use std::time::Duration;

        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, Values};

        use super::super::{GuestRequestError, invoke_host_function};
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
                        invoke_host_function(&registry, "f", Values::new()).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        }

        #[test]
        fn concurrent_function_runs_eight_calls_at_once() {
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
            assert!(invoke_host_function(&registry, "missing", Values::new()).is_err());
        }

        #[test]
        fn canceled_by_host_survives_anyhow_downcast_without_stringification() {
            let wrapped: anyhow::Result<()> = Err(GuestRequestError::CanceledByHost.into());
            let recovered = wrapped.map_err(|err| match err.downcast::<GuestRequestError>() {
                Ok(GuestRequestError::CanceledByHost) => GuestRequestError::CanceledByHost,
                Ok(other) => GuestRequestError::WriteHostFunctionResponse(other.to_string()),
                Err(err) => GuestRequestError::WriteHostFunctionResponse(err.to_string()),
            });
            assert!(matches!(recovered, Err(GuestRequestError::CanceledByHost)));
        }
    }
}
