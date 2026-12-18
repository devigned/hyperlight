// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Host message encoding and decoding over virtqueue chains.

use anyhow::{Context, bail};
use hyperlight_common::flatbuffer_wrappers::ExternalValueSource;
use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::flatbuffer_wrappers::guest_log_data::GuestLogData;
use hyperlight_common::stream::Mux;
use hyperlight_common::transport::{EncodedMessage, MsgHeader, MsgKind};
use hyperlight_common::virtq::{MemOps, RecvChain, ReplyChain, WritableChain};

use super::G2hConsumer;
use super::mem::SubSliceMemOps;

/// One received G2H message with a validated header.
///
/// Control data and external values are copied out of guest-writable scratch.
/// Unconsumed trailing bytes are rejected.
pub(crate) struct RecvMessage {
    header: MsgHeader,
    chain: RecvChain<SubSliceMemOps>,
}

impl RecvMessage {
    /// Read the header and check its payload length against the chain.
    pub(crate) fn new(mut chain: RecvChain<SubSliceMemOps>) -> anyhow::Result<Self> {
        let mut bytes = [0u8; MsgHeader::SIZE];
        chain.read_exact(&mut bytes)?;

        let header = MsgHeader::from_bytes(&bytes).context("G2H message has an invalid header")?;
        if header.payload_len as usize != chain.remaining() {
            bail!(
                "G2H message declares {} payload bytes, received {}",
                header.payload_len,
                chain.remaining()
            );
        }

        Ok(Self { header, chain })
    }

    pub(crate) fn kind(&self) -> MsgKind {
        self.header.kind
    }

    pub(crate) fn cid(&self) -> u32 {
        self.header.cid
    }

    /// Decode a host function call using caller-supplied `scratch` storage,
    /// accepting the readers it moves through `mux`.
    pub(crate) fn decode_call_with(
        &mut self,
        mux: &mut Mux,
        scratch: &mut Vec<u8>,
    ) -> anyhow::Result<FunctionCall> {
        let length = self.header.control_len as usize;
        read_chain_into_scratch(&mut self.chain, scratch, length, "G2H control data")?;
        FunctionCall::decode(scratch, &mut self.chain, mux)
    }

    /// Decode a guest function result, accepting the reader it moves through `mux`.
    pub(crate) fn decode_result(&mut self, mux: &mut Mux) -> anyhow::Result<FunctionCallResult> {
        let control = self.read_control()?;
        FunctionCallResult::decode(&control, &mut self.chain, mux)
    }

    /// Logs carry no external values.
    pub(crate) fn decode_log(&mut self) -> anyhow::Result<GuestLogData> {
        let mut scratch = Vec::new();
        self.decode_log_with(&mut scratch)
    }

    /// Decode a guest log message using caller-supplied `scratch` storage.
    pub(crate) fn decode_log_with(
        &mut self,
        scratch: &mut Vec<u8>,
    ) -> anyhow::Result<GuestLogData> {
        let length = self.header.control_len as usize;
        read_chain_into_scratch(&mut self.chain, scratch, length, "G2H control data")?;
        self.chain.finish()?;
        GuestLogData::try_from(scratch.as_slice())
    }

    /// Apply a Stream message's records and DATA to `mux` using `scratch`.
    pub(crate) fn recv_records_with(
        &mut self,
        mux: &mut Mux,
        scratch: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let length = self.header.control_len as usize;
        read_chain_into_scratch(&mut self.chain, scratch, length, "G2H control data")?;
        mux.recv_records(scratch, &mut self.chain)?;
        Ok(())
    }

    /// Return the chain for completion.
    pub(crate) fn into_chain(self) -> RecvChain<SubSliceMemOps> {
        self.chain
    }

    /// Copy the control data and leave external values unread.
    fn read_control(&mut self) -> anyhow::Result<Vec<u8>> {
        let mut control = zeroed_vec(self.header.control_len as usize, "G2H control data")?;
        self.chain.read_exact(&mut control)?;
        Ok(control)
    }
}

/// Process one G2H `Log` or `Stream` message and complete its chain.
pub(crate) fn recv_one_way(
    consumer: &mut G2hConsumer,
    mux: &mut Mux,
    message: RecvMessage,
    reply: ReplyChain<SubSliceMemOps>,
) -> anyhow::Result<()> {
    let mut scratch = Vec::new();
    recv_one_way_with(consumer, mux, message, reply, &mut scratch)
}

/// Process one G2H `Log` or `Stream` message reusing `scratch` and complete its chain.
pub(crate) fn recv_one_way_with(
    consumer: &mut G2hConsumer,
    mux: &mut Mux,
    mut message: RecvMessage,
    reply: ReplyChain<SubSliceMemOps>,
    scratch: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let kind = message.kind();

    if !matches!(kind, MsgKind::Log | MsgKind::Stream) {
        bail!("Unexpected G2H {kind:?} message");
    }

    if message.cid() != 0 {
        bail!("G2H {kind:?} message has a correlation ID");
    }

    if !matches!(reply, ReplyChain::Ack(_)) {
        bail!("G2H {kind:?} message has writable buffers");
    }

    let log = if kind == MsgKind::Log {
        Some(
            message
                .decode_log_with(scratch)
                .context("Invalid G2H log")?,
        )
    } else {
        message
            .recv_records_with(mux, scratch)
            .context("Invalid G2H stream message")?;
        None
    };

    consumer
        .complete(message.into_chain(), reply)
        .context("Failed to complete G2H message")?;

    if let Some(log) = log {
        crate::sandbox::outb::emit_guest_log(&log);
    }

    Ok(())
}

/// Append a complete response when it fits `limit` and the remaining writable space.
///
/// `None` leaves the chain unchanged. The returned permit covers the write and
/// subsequent ring completion before the caller settles the message.
pub(crate) fn try_write_response<M: MemOps, G>(
    reply: &mut WritableChain<M>,
    message: &EncodedMessage<'_>,
    limit: usize,
    access: impl FnOnce() -> anyhow::Result<G>,
) -> anyhow::Result<Option<G>> {
    if message.total_len() > limit.min(reply.remaining()) {
        return Ok(None);
    }

    let guard = access()?;
    for chunk in message.chunks() {
        reply.write_all(chunk)?;
    }

    Ok(Some(guard))
}

/// Maximum reusable G2H scratch capacity retained across exits (`64 KiB`).
pub(crate) const MAX_RETAINED_G2H_SCRATCH: usize = 64 * 1024;

fn read_chain_into_scratch(
    chain: &mut RecvChain<SubSliceMemOps>,
    scratch: &mut Vec<u8>,
    length: usize,
    what: &str,
) -> anyhow::Result<()> {
    scratch.clear();
    if scratch.capacity() > MAX_RETAINED_G2H_SCRATCH && length <= MAX_RETAINED_G2H_SCRATCH {
        scratch.shrink_to(MAX_RETAINED_G2H_SCRATCH);
    }
    if scratch.capacity() < length {
        scratch
            .try_reserve(length - scratch.len())
            .with_context(|| format!("Failed to allocate {length} bytes for {what}"))?;
    }
    scratch.resize(length, 0);
    chain.read_exact(scratch)?;
    Ok(())
}

/// Allocate zeroed host-owned storage without panicking on reserve failure.
fn zeroed_vec(length: usize, what: &str) -> anyhow::Result<Vec<u8>> {
    let mut value = Vec::new();
    value
        .try_reserve_exact(length)
        .with_context(|| format!("Failed to allocate {length} bytes for {what}"))?;

    value.resize(length, 0);
    Ok(value)
}

#[cfg(test)]
mod tests {
    use hyperlight_common::stream::{DEFAULT_WINDOW, Side};
    use hyperlight_common::transport::PendingMessage;
    use hyperlight_common::virtq::{BufferChainBuilder, MemOps, RingProducer};

    use super::*;
    use crate::func::ValueTuple;
    use crate::mem::virtq::tests::TestCase;

    /// Submit `message` as readable descriptors of `lens` bytes and poll it.
    fn with_message(message: &[u8], lens: &[u32], test: impl FnOnce(RecvChain<SubSliceMemOps>)) {
        let case = TestCase::new();

        let mut producer = RingProducer::new(case.g2h_layout, case.mem.clone());
        case.mem.write(case.g2h_pool_base, message).unwrap();

        let mut builder = BufferChainBuilder::new();
        let mut addr = case.g2h_pool_base;
        for &len in lens {
            builder = builder.readable(addr, len);
            addr += u64::from(len);
        }
        producer
            .submit_available(&builder.build().unwrap())
            .unwrap();

        let mut consumer = case.g2h_consumer();
        let (request, _reply) = consumer.poll(message.len()).unwrap().unwrap();
        test(request);
    }

    #[test]
    fn oversized_allocation_fails_without_panicking() {
        assert!(zeroed_vec(usize::MAX, "test buffer").is_err());
    }

    fn message(payload_len: u32, control_len: u32, payload: &[u8]) -> Vec<u8> {
        let header = MsgHeader::new(MsgKind::Request, 1, payload_len, control_len);
        let mut message = header.as_bytes().to_vec();
        message.extend_from_slice(payload);
        message
    }

    #[test]
    fn rejects_payload_length_mismatch() {
        let message = message(4, 4, b"ctr");
        with_message(&message, &[message.len() as u32], |request| {
            let Err(error) = RecvMessage::new(request) else {
                panic!("expected an invalid message");
            };
            assert_eq!(
                error.to_string(),
                "G2H message declares 4 payload bytes, received 3"
            );
        });
    }

    #[test]
    fn rejects_control_longer_than_payload() {
        let message = message(3, 4, b"ext");
        with_message(&message, &[message.len() as u32], |request| {
            let Err(error) = RecvMessage::new(request) else {
                panic!("expected an invalid message");
            };
            assert_eq!(error.to_string(), "G2H message has an invalid header");
        });
    }

    #[test]
    fn rejects_invalid_one_way_messages() {
        let cases = [
            (MsgKind::Request, 0, false, "Unexpected"),
            (MsgKind::Stream, 1, false, "correlation ID"),
            (MsgKind::Log, 0, true, "writable buffers"),
        ];

        for (kind, cid, writable, expected) in cases {
            let case = TestCase::new();
            let addr = case.g2h_pool_base;
            let len = MsgHeader::SIZE as u32;

            case.mem
                .write(addr, MsgHeader::new(kind, cid, 0, 0).as_bytes())
                .unwrap();

            let readable = BufferChainBuilder::new().readable(addr, len);
            let chain = if writable {
                readable.writable(addr + u64::from(len), len).build()
            } else {
                readable.build()
            };

            let mut producer = RingProducer::new(case.g2h_layout, case.mem.clone());
            producer.submit_available(&chain.unwrap()).unwrap();

            let mut consumer = case.g2h_consumer();
            let (request, reply) = consumer.poll(MsgHeader::SIZE).unwrap().unwrap();
            let message = RecvMessage::new(request).unwrap();
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);

            let error = recv_one_way(&mut consumer, &mut mux, message, reply).unwrap_err();
            assert!(error.to_string().contains(expected), "{kind:?}: {error:#}");
        }
    }

    #[test]
    fn read_control_leaves_external_bytes_unread() {
        let message = message(7, 4, b"ctrlext");
        // Control and external bytes both cross descriptor boundaries.
        let lens = [MsgHeader::SIZE as u32 + 2, 3, 2];
        with_message(&message, &lens, |request| {
            let mut message = RecvMessage::new(request).unwrap();
            assert_eq!(message.read_control().unwrap(), b"ctrl");

            let mut chain = message.into_chain();
            assert_eq!(chain.remaining(), 3);

            let mut external = [0; 3];
            chain.read_exact(&mut external).unwrap();
            assert_eq!(&external, b"ext");
        });
    }

    #[test]
    fn scratch_reuse_preserves_allocation_and_bounds_retained_capacity() {
        let mut scratch = Vec::with_capacity(256);
        let initial_ptr = scratch.as_ptr();
        let initial_cap = scratch.capacity();

        let small = message(4, 4, b"ping");
        with_message(&small, &[small.len() as u32], |request| {
            let mut msg = RecvMessage::new(request).unwrap();
            read_chain_into_scratch(&mut msg.chain, &mut scratch, 4, "test").unwrap();
            assert_eq!(scratch.as_slice(), b"ping");
            assert_eq!(scratch.as_ptr(), initial_ptr);
            assert_eq!(scratch.capacity(), initial_cap);
        });

        // Simulate a transient >64 KiB burst followed by a normal small message:
        scratch.reserve(MAX_RETAINED_G2H_SCRATCH * 2);
        assert!(scratch.capacity() > MAX_RETAINED_G2H_SCRATCH);
        with_message(&small, &[small.len() as u32], |request| {
            let mut msg = RecvMessage::new(request).unwrap();
            read_chain_into_scratch(&mut msg.chain, &mut scratch, 4, "test").unwrap();
            assert_eq!(scratch.as_slice(), b"ping");
            assert!(scratch.capacity() <= MAX_RETAINED_G2H_SCRATCH);
        });
    }

    /// The message `try_write_response` writes for call 7 returning 17.
    fn response(mux: &mut Mux) -> Vec<u8> {
        let mut buffer = Vec::new();
        let pending = PendingMessage::new_result(result(), 7, mux).unwrap();
        let message = pending.encode(&mut buffer).unwrap();

        message.chunks().flatten().copied().collect()
    }

    fn result() -> FunctionCallResult {
        FunctionCallResult::new(Ok(17u32.into_value()))
    }

    #[test]
    fn response_preflight_leaves_short_reply_unchanged() {
        let queue = TestCase::new();
        let mut consumer = queue.h2g_consumer();
        let (request, reply) = consumer.poll(0).unwrap().unwrap();

        let Ok(mut reply) = reply.into_writable() else {
            panic!("expected writable reply");
        };

        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let message = response(&mut mux);
        let mut buffer = Vec::new();
        let pending = PendingMessage::new_result(result(), 7, &mut mux).unwrap();

        let prefix = vec![0xa5; reply.capacity() - message.len() + 1];
        reply.write_all(&prefix).unwrap();
        let addr = queue.h2g_desc(0).addr;
        let before = queue.h2g_buffer(0, addr);

        assert!(
            try_write_response::<_, ()>(
                &mut reply,
                &pending.encode(&mut buffer).unwrap(),
                usize::MAX,
                || unreachable!()
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(reply.written(), prefix.len());
        assert_eq!(queue.h2g_buffer(0, addr), before);

        consumer.complete(request, reply).unwrap();
    }

    #[test]
    fn response_fits_remaining_capacity_exactly() {
        let queue = TestCase::new();
        let mut consumer = queue.h2g_consumer();
        let (request, reply) = consumer.poll(0).unwrap().unwrap();
        let Ok(mut reply) = reply.into_writable() else {
            panic!("expected writable reply");
        };

        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let expected = response(&mut mux);
        let mut buffer = Vec::new();
        let pending = PendingMessage::new_result(result(), 7, &mut mux).unwrap();

        let prefix = vec![0xa5; reply.capacity() - expected.len()];
        reply.write_all(&prefix).unwrap();

        assert!(
            try_write_response(
                &mut reply,
                &pending.encode(&mut buffer).unwrap(),
                usize::MAX,
                || Ok(())
            )
            .unwrap()
            .is_some()
        );
        assert_eq!(reply.remaining(), 0);

        let actual = queue.h2g_buffer(0, queue.h2g_desc(0).addr);
        assert_eq!(&actual[..prefix.len()], prefix);
        assert_eq!(&actual[prefix.len()..], expected);

        pending.settle(consumer.complete(request, reply)).unwrap();
    }

    #[cfg(feature = "streams")]
    #[test]
    fn unpublished_response_closes_returned_reader() {
        use std::assert_matches;
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        use hyperlight_common::stream::{self, StreamError};

        let queue = TestCase::new();
        let mut consumer = queue.h2g_consumer();
        let (_request, reply) = consumer.poll(0).unwrap().unwrap();
        let Ok(mut reply) = reply.into_writable() else {
            panic!("expected writable reply");
        };

        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let mut buffer = Vec::new();
        let (reader, mut writer) = stream::new();
        let result = FunctionCallResult::new(Ok(reader.into_value()));
        let pending = PendingMessage::new_result(result, 7, &mut mux).unwrap();

        assert!(
            try_write_response(
                &mut reply,
                &pending.encode(&mut buffer).unwrap(),
                usize::MAX,
                || Ok(())
            )
            .unwrap()
            .is_some()
        );
        drop(pending);

        let mut cx = Context::from_waker(Waker::noop());
        assert_matches!(
            pin!(writer.write(b"x")).poll(&mut cx),
            Poll::Ready(Err(StreamError::ReaderClosed))
        );
    }
}
