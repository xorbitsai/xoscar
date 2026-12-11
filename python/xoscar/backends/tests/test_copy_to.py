# Copyright 2022-2025 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import logging

import numpy as np
import pytest

from ...core import BufferRef
from ...errors import ServerClosed
from ..context import (
    DEFAULT_TRANSFER_BLOCK_SIZE,
    IndigenActorContext,
    _block_payload_bytes,
    _buffer_itemsize,
    _iter_transfer_blocks,
    _resolve_transfer_timeout,
    _warn_no_deadline,
)
from ..core import ActorCallerThreadLocal
from ..message import CopyToBuffersMessage, DeserializeMessageFailed, new_message_id
from ..pool import AbstractActorPool

MB = 1024 * 1024


class _FakeRef:
    def __init__(self, address, uid):
        self.address = address
        self.uid = uid


def _collect(local_buffers, remote_buffer_refs, block_size):
    return list(_iter_transfer_blocks(local_buffers, remote_buffer_refs, block_size))


def test_iter_transfer_blocks_single_buffer():
    ref = _FakeRef("addr", b"uid")
    data = bytes(range(256)) * 4  # 1024 bytes
    blocks = _collect([data], [ref], 256)
    assert len(blocks) == 4
    for i, one_block in enumerate(blocks):
        assert len(one_block) == 1
        addr, uid, offset, length, chunk = one_block[0]
        assert (addr, uid) == ("addr", b"uid")
        assert offset == i * 256
        assert length == 256
        assert chunk == data[i * 256 : (i + 1) * 256]


def test_iter_transfer_blocks_partial_tail():
    ref = _FakeRef("addr", b"uid")
    data = b"x" * 1000
    blocks = _collect([data], [ref], 256)
    assert len(blocks) == 4
    assert [b[0][2] for b in blocks] == [0, 256, 512, 768]
    assert [b[0][3] for b in blocks] == [256, 256, 256, 232]
    assert b"".join(b[0][4] for b in blocks) == data


def test_iter_transfer_blocks_packs_small_buffers():
    refs = [_FakeRef("addr", b"u1"), _FakeRef("addr", b"u2")]
    blocks = _collect([b"a" * 100, b"b" * 100], refs, 256)
    assert len(blocks) == 1
    assert len(blocks[0]) == 2
    assert b"".join(b[4] for b in blocks[0]) == b"a" * 100 + b"b" * 100


def test_iter_transfer_blocks_multiple_buffers_boundary():
    refs = [_FakeRef("addr", b"u1"), _FakeRef("addr", b"u2")]
    blocks = _collect([b"a" * 200, b"b" * 200], refs, 256)
    assert len(blocks) == 2
    assert blocks[0][0][2:] == (0, 200, b"a" * 200)
    assert blocks[0][1][2:] == (0, 56, b"b" * 56)
    assert blocks[1][0][2:] == (56, 144, b"b" * 144)


def test_iter_transfer_blocks_numpy_views():
    ref = _FakeRef("addr", b"uid")
    arr = np.arange(1024, dtype=np.uint8)
    blocks = _collect([arr], [ref], 256)
    assert len(blocks) == 4
    for one_block in blocks:
        assert np.shares_memory(one_block[0][4], arr)


def test_iter_transfer_blocks_exact_block_multiple():
    ref = _FakeRef("addr", b"uid")
    data = b"z" * (DEFAULT_TRANSFER_BLOCK_SIZE * 2)
    blocks = _collect([data], [ref], DEFAULT_TRANSFER_BLOCK_SIZE)
    assert len(blocks) == 2
    assert all(b[0][3] == DEFAULT_TRANSFER_BLOCK_SIZE for b in blocks)


def test_transfer_window(monkeypatch):
    import xoscar.backends.context as ctx_module

    monkeypatch.setattr(ctx_module, "DEFAULT_TRANSFER_WINDOW", 16)
    monkeypatch.setattr(ctx_module, "DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES", 64 * MB)
    assert ctx_module._transfer_window(4 * MB) == 16
    assert ctx_module._transfer_window(5 * MB) == 12
    assert ctx_module._transfer_window(1 * MB) == 16
    # a block larger than the byte budget still has to make progress
    assert ctx_module._transfer_window(256 * MB) == 1
    # disabling the byte cap keeps the block-count window
    monkeypatch.setattr(ctx_module, "DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES", 0)
    assert ctx_module._transfer_window(256 * MB) == 16


def test_env_int_parsing():
    import os

    import xoscar.backends.context as ctx_module

    assert ctx_module._env_int("XOSCAR_TRANSFER_TEST_MISSING", 16) == 16
    os.environ["XOSCAR_TRANSFER_TEST_BAD"] = "not-a-number"
    try:
        # invalid values fall back to the default instead of crashing imports
        assert ctx_module._env_int("XOSCAR_TRANSFER_TEST_BAD", 16) == 16
    finally:
        os.environ.pop("XOSCAR_TRANSFER_TEST_BAD", None)


def test_resolve_transfer_timeout(monkeypatch):
    monkeypatch.delenv("XOSCAR_TRANSFER_TIMEOUT", raising=False)
    assert _resolve_transfer_timeout(None) is None
    monkeypatch.setenv("XOSCAR_TRANSFER_TIMEOUT", "2.5")
    assert _resolve_transfer_timeout(None) == 2.5
    monkeypatch.setenv("XOSCAR_TRANSFER_TIMEOUT", "not-a-number")
    assert _resolve_transfer_timeout(None) is None
    monkeypatch.setenv("XOSCAR_TRANSFER_TIMEOUT", "-1")
    assert _resolve_transfer_timeout(None) is None
    assert _resolve_transfer_timeout(3) == 3.0
    assert _resolve_transfer_timeout(0) is None


def test_iter_transfer_blocks_rejects_non_positive_block_size():
    ref = _FakeRef("addr", b"uid")
    with pytest.raises(ValueError):
        _collect([b"abc"], [ref], 0)
    with pytest.raises(ValueError):
        _collect([b"abc"], [ref], -1)


def test_resolve_transfer_timeout_non_finite():
    assert _resolve_transfer_timeout(float("nan")) is None
    assert _resolve_transfer_timeout(float("inf")) is None


async def test_handle_copy_to_buffers_message_bytes_into_numpy():
    buf = np.zeros(8, dtype=np.uint8)
    ref = BufferRef.create(buf, "addr", new_message_id())
    message = CopyToBuffersMessage(
        new_message_id(), [(ref.address, ref.uid, 0, 4, b"\x07" * 4)]
    )
    result = await AbstractActorPool.handle_copy_to_buffers_message(None, message)
    assert result.result is True
    assert buf[:4].tolist() == [7, 7, 7, 7]
    assert buf[4:].tolist() == [0, 0, 0, 0]


async def test_handle_copy_to_buffers_message_reports_type_mismatch():
    class _BadBuffer:
        def __setitem__(self, key, value):
            raise TypeError("not writable")

    buf = _BadBuffer()
    ref = BufferRef.create(buf, "addr", new_message_id())
    message = CopyToBuffersMessage(
        new_message_id(), [(ref.address, ref.uid, 0, 4, b"\x07" * 4)]
    )
    with pytest.raises(TypeError, match="cannot write"):
        await AbstractActorPool.handle_copy_to_buffers_message(None, message)


def test_iter_transfer_blocks_bytes_budget_for_multi_byte_items():
    ref = _FakeRef("addr", b"uid")
    block_size = 4 * MB
    rows = block_size // 8 + 1000  # (rows, 2) float32 -> 8 bytes per row
    arr = np.zeros((rows, 2), dtype=np.float32)
    blocks = _collect([arr], [ref], block_size)
    assert len(blocks) >= 2
    covered = 0
    for one_block in blocks:
        block_bytes = sum(
            chunk.nbytes
            for _, _, _, _, chunk in one_block
            if isinstance(chunk, np.ndarray)
        )
        # each block must stay within the byte budget (one unit of slack is
        # allowed for a unit larger than the remaining budget)
        assert block_bytes <= block_size + 8
        for _, _, offset, length, chunk in one_block:
            assert chunk.shape[0] == length
            assert offset == covered
            covered += length
    assert covered == rows


async def test_copy_to_buffers_sends_ordered_blocks(monkeypatch):
    import xoscar.backends.communication.socket as socket_module

    ctx = IndigenActorContext()
    ordered_flags = []

    # exact built-in types are what the copy_to gate accepts
    client = object.__new__(socket_module.SocketClient)
    client.channel = object.__new__(socket_module.SocketChannel)

    async def fake_get_client(self, address):
        return client

    async def fake_call_with_client(self, client, message, wait=True, ordered=False):
        ordered_flags.append(ordered)
        return object()

    async def fake_run_transfer(
        self, send, items, window, deadline, timeout, max_bytes=None, size_of=None
    ):
        for item in items:
            await send(item)

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    monkeypatch.setattr(IndigenActorContext, "_call_with_client", fake_call_with_client)
    monkeypatch.setattr(
        IndigenActorContext, "_process_result_message", staticmethod(lambda msg: None)
    )
    monkeypatch.setattr(IndigenActorContext, "_run_transfer", fake_run_transfer)
    ref = _FakeRef("addr", b"uid")
    await ctx.copy_to_buffers([b"abcd"], [ref], block_size=2)
    # every block frame must be submitted in order, regardless of UIDs
    assert ordered_flags == [True, True]


async def test_copy_to_buffers_serial_for_legacy_client(monkeypatch):
    ctx = IndigenActorContext()
    captured = {"ordered": [], "window": None}

    class _LegacyClient:
        # mimics a registered client that only implements send(message)
        dest_address = "fake"
        closed = False

    async def fake_get_client(self, address):
        return _LegacyClient()

    async def fake_call_with_client(self, client, message, wait=True, ordered=False):
        captured["ordered"].append(ordered)
        return object()

    async def fake_run_transfer(
        self, send, items, window, deadline, timeout, max_bytes=None, size_of=None
    ):
        captured["window"] = window
        for item in items:
            await send(item)

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    monkeypatch.setattr(IndigenActorContext, "_call_with_client", fake_call_with_client)
    monkeypatch.setattr(
        IndigenActorContext, "_process_result_message", staticmethod(lambda msg: None)
    )
    monkeypatch.setattr(IndigenActorContext, "_run_transfer", fake_run_transfer)
    ref = _FakeRef("addr", b"uid")
    await ctx.copy_to_buffers([b"abcd"], [ref], block_size=2)
    # legacy channels keep the serial path and never get the ordered keyword
    assert captured["window"] == 1
    assert captured["ordered"] == [False, False]


async def test_copy_to_serial_for_adapted_or_subclassed_socket_clients(monkeypatch):
    import xoscar.backends.communication.socket as socket_module

    ctx = IndigenActorContext()
    captured = {"ordered": [], "window": None}
    current = {}

    async def fake_get_client(self, address):
        return current["client"]

    async def fake_call_with_client(self, client, message, wait=True, ordered=False):
        captured["ordered"].append(ordered)
        return object()

    async def fake_run_transfer(
        self, send, items, window, deadline, timeout, max_bytes=None, size_of=None
    ):
        captured["window"] = window
        for item in items:
            await send(item)

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    monkeypatch.setattr(IndigenActorContext, "_call_with_client", fake_call_with_client)
    monkeypatch.setattr(
        IndigenActorContext, "_process_result_message", staticmethod(lambda msg: None)
    )
    monkeypatch.setattr(IndigenActorContext, "_run_transfer", fake_run_transfer)

    class _DelegatingChannel:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        async def send(self, message):
            # old signature even though the attribute access is delegated
            return await self._inner.send(message)

    adapter_client = object.__new__(socket_module.SocketClient)
    adapter_client.channel = _DelegatingChannel(
        object.__new__(socket_module.SocketChannel)
    )

    class _LegacySocketClient(socket_module.SocketClient):
        def __init__(self):
            self.channel = object.__new__(socket_module.SocketChannel)

        async def send(self, message):
            return await self.channel.send(message)

    ref = _FakeRef("addr", b"uid")
    for client in (adapter_client, _LegacySocketClient()):
        current["client"] = client
        captured["ordered"] = []
        await ctx.copy_to_buffers([b"abcd"], [ref], block_size=2)
        assert captured["window"] == 1
        assert captured["ordered"] == [False, False]


async def test_socket_channel_ordered_send_keeps_frame_order(monkeypatch):
    import xoscar.backends.communication.socket as socket_module

    writes = []

    class _FakeSerializer:
        def __init__(self, message, compress=0):
            self.message = message

        async def run(self):
            data, delay = self.message
            await asyncio.sleep(delay)
            return [data]

    class _FakeWriter:
        def is_closing(self):
            return False

        async def drain(self):
            pass

    def fake_write_buffers(writer, buffers):
        writes.extend(buffers)

    monkeypatch.setattr(socket_module, "AioSerializer", _FakeSerializer)
    monkeypatch.setattr(socket_module, "write_buffers", fake_write_buffers)
    channel = socket_module.SocketChannel(None, _FakeWriter())
    await asyncio.gather(
        channel.send((b"slow", 0.02), ordered=True),
        channel.send((b"fast", 0), ordered=True),
    )
    assert writes == [b"slow", b"fast"]

    # without the ordering flag a yielding serialization can be overtaken
    writes.clear()
    channel = socket_module.SocketChannel(None, _FakeWriter())
    await asyncio.gather(
        channel.send((b"slow", 0.02)),
        channel.send((b"fast", 0)),
    )
    assert writes == [b"fast", b"slow"]


async def test_copy_to_fileobjs_deadline_after_eof(monkeypatch):
    ctx = IndigenActorContext()

    async def fake_get_client(self, address):
        return object()

    class _SlowEofFile:
        async def read(self, size):
            await asyncio.sleep(0.05)
            return b""

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    ref = _FakeRef("addr", b"uid")
    with pytest.raises(asyncio.TimeoutError):
        await ctx.copy_to_fileobjs([_SlowEofFile()], [ref], timeout=0.01)


async def test_run_transfer_bounded_concurrency():
    ctx = IndigenActorContext()
    active = 0
    max_active = 0
    done = []

    async def send(item):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(item[0])
            done.append(item[1])
        finally:
            active -= 1

    items = [(0.01 if i % 2 else 0.02, i) for i in range(10)]
    await IndigenActorContext._run_transfer(ctx, send, items, 3, None, None)
    assert max_active <= 3
    assert max_active > 1
    assert sorted(done) == list(range(10))


async def test_run_transfer_failure_cancels_pending():
    ctx = IndigenActorContext()
    cancelled = []

    async def send(item):
        if item == 0:
            await asyncio.sleep(0.01)
            raise RuntimeError("boom")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(item)
            raise

    with pytest.raises(RuntimeError, match="boom"):
        await IndigenActorContext._run_transfer(
            ctx, send, [0, 1, 2, 3, 4, 5], 3, None, None
        )
    assert cancelled


async def test_run_transfer_timeout():
    ctx = IndigenActorContext()

    async def send(item):
        await asyncio.sleep(10)

    loop = asyncio.get_running_loop()
    with pytest.raises(asyncio.TimeoutError):
        await IndigenActorContext._run_transfer(
            ctx, send, [0, 1, 2, 3], 2, loop.time() + 0.05, 0.05
        )


async def test_wait_transfer_expired_deadline_task():
    ctx = IndigenActorContext()

    async def slow_step():
        await asyncio.sleep(10)

    loop = asyncio.get_running_loop()
    started = loop.time() - 1  # deadline already passed
    with pytest.raises(asyncio.TimeoutError):
        await IndigenActorContext._wait_transfer(ctx, slow_step(), started, 1.0)


async def test_call_with_client_cleans_future_on_cancel():
    from ..core import ActorCallerThreadLocal
    from ..message import SendMessage, new_message_id

    class _FakeClient:
        dest_address = "fake"
        closed = False

        async def send(self, message):
            await asyncio.sleep(10)

    caller = ActorCallerThreadLocal()
    client = _FakeClient()
    caller._client_to_message_futures[client] = {}
    pending = asyncio.create_task(
        caller.call_with_client(client, SendMessage(new_message_id(), content=None))
    )
    await asyncio.sleep(0.02)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert caller._client_to_message_futures[client] == {}


async def test_wait_transfer_cancels_step_on_outer_cancel():
    ctx = IndigenActorContext()
    cancelled = []

    async def slow_step():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    loop = asyncio.get_running_loop()
    pump = asyncio.create_task(
        IndigenActorContext._wait_transfer(ctx, slow_step(), loop.time() + 10, 10)
    )
    await asyncio.sleep(0.02)
    pump.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pump
    assert cancelled


async def test_wait_transfer_propagates_step_failure():
    ctx = IndigenActorContext()

    async def failing_step():
        raise RuntimeError("block failed")

    loop = asyncio.get_running_loop()
    with pytest.raises(RuntimeError, match="block failed"):
        await IndigenActorContext._wait_transfer(
            ctx, failing_step(), loop.time() + 10, 10
        )


def test_warn_no_deadline_only_once(monkeypatch, caplog):
    import xoscar.backends.context as context_module

    monkeypatch.setattr(context_module, "_no_deadline_warned", set())
    with caplog.at_level(logging.WARNING):
        _warn_no_deadline("TEST")
        _warn_no_deadline("TEST")
    messages = [record.getMessage() for record in caplog.records]
    assert sum("not enforced" in message for message in messages) == 1


def test_buffer_itemsize_fallbacks():
    class _NoBuffer:
        def __len__(self):
            return 3

    assert _buffer_itemsize(_NoBuffer()) == 1
    assert _buffer_itemsize(b"") == 1
    assert _buffer_itemsize(np.zeros((3, 2), dtype=np.float32)) == 8


def test_iter_transfer_blocks_flush_when_no_room():
    refs = [_FakeRef("addr", b"u1"), _FakeRef("addr", b"u2")]
    blocks = _collect([b"x" * 7, np.zeros(4, dtype=np.float32)], refs, 8)
    assert len(blocks) == 3
    assert blocks[0][0][3] == 7
    assert blocks[1][0][3] == 2
    assert blocks[2][0][3] == 2


async def test_run_transfer_deadline_before_next_item():
    ctx = IndigenActorContext()

    async def send(item):
        pass

    loop = asyncio.get_running_loop()
    with pytest.raises(asyncio.TimeoutError):
        await IndigenActorContext._run_transfer(ctx, send, [1], 1, loop.time() - 1, 1.0)


async def test_copy_to_buffers_nixl_timeout_warns(monkeypatch, caplog):
    import xoscar.backends.context as context_module

    monkeypatch.setattr(context_module, "_no_deadline_warned", set())

    class _DummyNixl:
        async def copy_buffers(self, local, remote, callback):
            return "nixl"

    monkeypatch.setattr(context_module, "NixlClient", _DummyNixl)
    ctx = IndigenActorContext()

    async def fake_get_client(self, address):
        return _DummyNixl()

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    with caplog.at_level(logging.WARNING):
        result = await ctx.copy_to_buffers(
            [b"x"], [_FakeRef("addr", b"uid")], timeout=1
        )
    assert result == "nixl"
    messages = [record.getMessage() for record in caplog.records]
    assert any("NIXL" in message for message in messages)


async def test_copy_to_buffers_ucx_timeout_warns(monkeypatch, caplog):
    import xoscar.backends.context as context_module

    monkeypatch.setattr(context_module, "_no_deadline_warned", set())

    class _DummyUcx:
        pass

    monkeypatch.setattr(context_module, "UCXClient", _DummyUcx)
    ctx = IndigenActorContext()

    async def fake_get_client(self, address):
        return _DummyUcx()

    async def fake_send_buffers(self, client, local, message):
        return object()

    monkeypatch.setattr(IndigenActorContext, "_get_client", fake_get_client)
    monkeypatch.setattr(IndigenActorContext, "_call_send_buffers", fake_send_buffers)
    monkeypatch.setattr(
        IndigenActorContext,
        "_process_result_message",
        staticmethod(lambda message: None),
    )
    with caplog.at_level(logging.WARNING):
        await ctx.copy_to_buffers([b"x"], [_FakeRef("addr", b"uid")], timeout=1)
    messages = [record.getMessage() for record in caplog.records]
    assert any("UCX" in message for message in messages)


async def test_call_with_client_connection_error():
    from ..message import SendMessage

    class _BadClient:
        dest_address = "fake"
        closed = False

        async def send(self, message):
            raise ConnectionError("boom")

        async def close(self):
            raise ConnectionError("close failed")

    caller = ActorCallerThreadLocal()
    client = _BadClient()
    caller._client_to_message_futures[client] = {}
    with pytest.raises(ServerClosed):
        await caller.call_with_client(
            client, SendMessage(new_message_id(), content=None)
        )


async def test_listen_deserialize_failure_sets_exception():
    caller = ActorCallerThreadLocal()
    message_id = new_message_id()
    future = asyncio.get_running_loop().create_future()

    class _DeserializeFailClient:
        dest_address = "fake"
        closed = False

        async def recv(self):
            self.closed = True
            try:
                raise ValueError("bad serialization")
            except ValueError as exc:
                error = DeserializeMessageFailed(message_id)
                error.__cause__ = exc
                raise error

        async def close(self):
            pass

    client = _DeserializeFailClient()
    caller._client_to_message_futures[client] = {message_id: future}
    await caller._listen(client)
    assert isinstance(future.exception(), ValueError)


def test_block_payload_bytes():
    ref = _FakeRef("addr", b"uid")
    arr = np.zeros((3, 2), dtype=np.float32)
    blocks = _collect([arr], [ref], 8)  # one float32 row (8 bytes) per block
    assert len(blocks) == 3
    assert _block_payload_bytes(blocks[0]) == 8
    blocks = _collect([b"abcd", b"ef"], [_FakeRef("addr", b"u2")], 2)
    assert _block_payload_bytes(blocks[0]) == 2


async def test_run_transfer_respects_actual_byte_budget():
    ctx = IndigenActorContext()
    release = asyncio.Event()
    started = []

    async def send(item):
        started.append(item)
        await release.wait()

    block_mb = 8
    items = [{"size": block_mb * MB} for _ in range(12)]
    task = asyncio.create_task(
        IndigenActorContext._run_transfer(
            ctx,
            send,
            items,
            16,
            None,
            None,
            max_bytes=64 * MB,
            size_of=lambda item: item["size"],
        )
    )
    # while every sender is blocked, exactly the blocks that fit into the
    # 64 MiB payload budget may be in flight (8 * 8 MiB)
    for _ in range(200):
        await asyncio.sleep(0.005)
        if len(started) == 8:
            break
    assert len(started) == 8
    release.set()
    await task
    assert len(started) == 12


async def test_run_transfer_oversized_block_runs_alone():
    ctx = IndigenActorContext()
    active = 0
    oversized_active = None

    async def send(item):
        nonlocal active, oversized_active
        active += 1
        if item["size"] > 64 * MB:
            oversized_active = active
        await asyncio.sleep(0.005)
        active -= 1

    items = [
        {"size": 1 * MB},
        {"size": 1 * MB},
        {"size": 128 * MB},
        {"size": 1 * MB},
    ]
    await IndigenActorContext._run_transfer(
        ctx,
        send,
        items,
        16,
        None,
        None,
        max_bytes=64 * MB,
        size_of=lambda item: item["size"],
    )
    assert oversized_active == 1
