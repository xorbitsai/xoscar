# Copyright 2022-2023 XProbe Inc.
# derived from copyright 1999-2021 Alibaba Group Holding Ltd.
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

from __future__ import annotations

import asyncio
import contextlib
import time
import types

import pytest

from .. import Actor, actor_ref, create_actor, create_actor_pool, create_actor_ref
from ..backends.allocate_strategy import ProcessIndex
from ..backends.communication.errors import ChannelClosed
from ..backends.context import IndigenActorContext
from ..backends.core import ActorCallerThreadLocal
from ..backends.message import ErrorMessage, ResultMessage, SendMessage, new_message_id
from ..context import get_context
from ..core import LocalActorRef
from ..errors import ActorTimeoutError, CannotCancelTask, ServerClosed
from ..utils import get_next_port


class _SlowActor(Actor):
    __test__ = False

    def __init__(self):
        self.cancelled = 0

    async def hang(self):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return "done"

    def ping(self):
        return 1

    def cancelled_count(self):
        return self.cancelled


async def _poll(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def _new_pool():
    return await create_actor_pool(
        "127.0.0.1:" + str(get_next_port()),
        n_process=1,
        auto_recover=False,
    )


@pytest.mark.asyncio
async def test_call_timeout_raises_and_cancels_server_task():
    pool = await _new_pool()
    async with pool:
        ref = await create_actor(
            _SlowActor,
            address=pool.external_address,
            allocate_strategy=ProcessIndex(1),
        )

        started = time.monotonic()
        with pytest.raises(ActorTimeoutError):
            await ref.hang.options(timeout=0.2)()
        elapsed = time.monotonic() - started
        # the caller must fail fast instead of waiting for the actor
        assert elapsed < 2

        # the best-effort cancel must reach the server and cancel the running
        # actor task, so the actor lock is released again
        async def _server_cancelled():
            return await ref.cancelled_count() > 0

        assert await _poll(_server_cancelled)


@pytest.mark.asyncio
async def test_caller_cancellation_propagates_to_server():
    pool = await _new_pool()
    async with pool:
        ref = await create_actor(
            _SlowActor,
            address=pool.external_address,
            allocate_strategy=ProcessIndex(1),
        )
        task = asyncio.create_task(ref.hang())
        # give the request a chance to reach the actor process
        await asyncio.sleep(0.3)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        async def _server_cancelled():
            return await ref.cancelled_count() > 0

        assert await _poll(_server_cancelled)


class _FakeClient:
    """Minimal client used to exercise the ActorCaller cleanup paths."""

    def __init__(self, error: BaseException | None = None):
        self.closed = False
        self.dest_address = "fake://dest"
        self._error = error
        self.close_called = 0

    async def close(self):
        self.close_called += 1
        self.closed = True

    async def send(self, message, ordered: bool = False):
        if self._error is not None:
            raise self._error

    async def send_buffers(self, local_buffers, message):
        if self._error is not None:
            raise self._error


def _new_caller_and_client(error=None):
    caller = ActorCallerThreadLocal()
    client = _FakeClient(error)
    caller._client_to_message_futures[client] = {}
    message = SendMessage(
        new_message_id(),
        create_actor_ref(client.dest_address, b"uid"),
        ("ping", 0, (), {}),
    )
    return caller, client, message


@pytest.mark.asyncio
async def test_call_with_client_cleans_future_on_send_failure():
    caller, client, message = _new_caller_and_client(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await caller.call_with_client(client, message)
    assert caller._client_to_message_futures[client] == {}


@pytest.mark.asyncio
async def test_call_with_client_cleans_future_on_cancellation():
    caller, client, message = _new_caller_and_client()
    task = asyncio.create_task(caller.call_with_client(client, message))
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert caller._client_to_message_futures[client] == {}


@pytest.mark.asyncio
async def test_call_send_buffers_cleans_future_on_failure():
    caller, client, message = _new_caller_and_client(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await caller.call_send_buffers(client, [], message)
    assert caller._client_to_message_futures[client] == {}


@pytest.mark.asyncio
async def test_invalid_timeout_is_rejected():
    ref = create_actor_ref("127.0.0.1:1", b"uid")
    bad_timeouts = (0, -1, -0.5, float("nan"), float("inf"), -float("inf"), "1", True)
    for bad_timeout in bad_timeouts:
        with pytest.raises(ValueError, match="positive finite"):
            await get_context().send(ref, ("ping", 0, (), {}), timeout=bad_timeout)


@pytest.mark.parametrize(
    "error",
    [
        CannotCancelTask("too late"),
        asyncio.TimeoutError(),
        RuntimeError("boom"),
    ],
)
@pytest.mark.asyncio
async def test_schedule_cancel_swallows_errors(monkeypatch, error):
    monkeypatch.setattr("xoscar.backends.context.CANCELLATION_RPC_TIMEOUT", 0.01)
    context = IndigenActorContext()

    async def failing_cancel(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(IndigenActorContext, "cancel", failing_cancel)
    context._schedule_cancel("fake://dest", new_message_id())

    for _ in range(50):
        if not context._background_tasks:
            break
        await asyncio.sleep(0.01)
    assert context._background_tasks == set()


@pytest.mark.asyncio
async def test_call_with_timeout_success_path():
    pool = await _new_pool()
    async with pool:
        ref = await create_actor(
            _SlowActor,
            address=pool.external_address,
            allocate_strategy=ProcessIndex(1),
        )
        assert await ref.ping.options(timeout=5)() == 1


@pytest.mark.asyncio
async def test_call_with_timeout_cancelled_path():
    pool = await _new_pool()
    async with pool:
        ref = await create_actor(
            _SlowActor,
            address=pool.external_address,
            allocate_strategy=ProcessIndex(1),
        )
        task = asyncio.create_task(ref.hang.options(timeout=30)())
        await asyncio.sleep(0.3)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        async def _server_cancelled():
            return await ref.cancelled_count() > 0

        assert await _poll(_server_cancelled)


@pytest.mark.asyncio
async def test_wait_with_timeout_and_failing_future():
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    future.set_exception(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await context._wait(future, "fake://dest", message, timeout=5)


@pytest.mark.asyncio
async def test_wait_without_timeout_and_failing_future():
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    future.set_exception(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await context._wait(future, "fake://dest", message)


@pytest.mark.asyncio
async def test_no_deadline_actor_error_is_not_masked(monkeypatch):
    async def fake_cancel(self, address, cancel_message_id, proxy_addresses=None):
        return None

    monkeypatch.setattr(IndigenActorContext, "cancel", fake_cancel)
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(context._wait(future, "fake://dest", message))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()

    # an error raised by the actor itself (even from its cancellation cleanup)
    # must still reach the caller after the cancellation request was accepted
    error = ValueError("cleanup failed")
    future.set_result(
        ErrorMessage(message.message_id, "fake://dest", 1, ValueError, error, None)
    )
    result = await task
    assert isinstance(result, ErrorMessage)
    with pytest.raises(ValueError, match="cleanup failed"):
        IndigenActorContext._process_result_message(result)


@pytest.mark.asyncio
async def test_cannot_cancel_raises_cancelled_without_waiting_reply(monkeypatch):
    async def fake_cancel(self, *args, **kwargs):
        raise CannotCancelTask("too late")

    monkeypatch.setattr(IndigenActorContext, "cancel", fake_cancel)
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(context._wait(future, "fake://dest", message))
    await asyncio.sleep(0)
    task.cancel()

    # the base contract: when the cancel is refused because the call already
    # finished, report cancellation immediately instead of waiting for a reply
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert not future.done()


@pytest.mark.asyncio
async def test_local_actor_ref_rejects_timeout():
    pool = await create_actor_pool("127.0.0.1:" + str(get_next_port()), n_process=0)
    async with pool:
        ref = await create_actor(_SlowActor, address=pool.external_address)
        local_ref = await actor_ref(ref.uid, address=pool.external_address)
        assert isinstance(local_ref, LocalActorRef)

        # a local reference cannot observe a caller-side deadline; reject the
        # option instead of silently ignoring it
        with pytest.raises(ValueError, match="not supported for local actor"):
            local_ref.ping.options(timeout=0.1)
        assert await local_ref.ping() == 1


@pytest.mark.asyncio
async def test_call_send_buffers_success_path():
    caller, client, message = _new_caller_and_client()
    task = asyncio.create_task(caller.call_send_buffers(client, [], message))
    await asyncio.sleep(0.05)
    future = caller._client_to_message_futures[client][message.message_id]
    future.set_result(ResultMessage(message.message_id, 1))
    result = await task
    assert result.result == 1


@pytest.mark.asyncio
async def test_call_send_buffers_cleans_future_on_cancellation():
    caller, client, message = _new_caller_and_client()
    task = asyncio.create_task(caller.call_send_buffers(client, [], message))
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert caller._client_to_message_futures[client] == {}


@pytest.mark.asyncio
async def test_channel_closed_maps_to_server_closed():
    caller, client, message = _new_caller_and_client(ChannelClosed("gone"))
    with pytest.raises(ServerClosed, match="closed"):
        await caller.call_with_client(client, message)
    # an ambiguous transport failure closes the client: its events can no
    # longer be trusted to belong to the calls we registered
    assert client.close_called == 1
    assert caller._client_to_message_futures[client] == {}


@pytest.mark.asyncio
async def test_cancelled_call_future_is_unregistered():
    caller, client, message = _new_caller_and_client()
    future = await caller.call_with_client(
        client, message, wait=False, cleanup_on_cancel=True
    )
    assert caller._client_to_message_futures[client][message.message_id] is future

    future.cancel()
    # done callbacks are scheduled on the event loop
    await asyncio.sleep(0)
    # without this the entry would live until a response that may never come
    assert message.message_id not in caller._client_to_message_futures[client]


@pytest.mark.asyncio
async def test_stale_cleanup_keeps_newer_registration():
    caller, client, message = _new_caller_and_client()
    old_future = await caller.call_with_client(
        client, message, wait=False, cleanup_on_cancel=True
    )
    newer_future = asyncio.get_running_loop().create_future()
    caller._client_to_message_futures[client][message.message_id] = newer_future

    old_future.cancel()
    await asyncio.sleep(0)
    # cleanup must be identity-guarded like any registry rollback
    assert caller._client_to_message_futures[client][message.message_id] is newer_future


@pytest.mark.asyncio
async def test_timeout_uses_result_that_raced_with_deadline(monkeypatch):
    async def fake_wait(aws, timeout):
        return set(), set()

    monkeypatch.setattr("xoscar.backends.context.asyncio.wait", fake_wait)
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    future.set_result(ResultMessage(message.message_id, 42))

    result = await context._wait(future, "fake://dest", message, timeout=1)
    # a completed outcome must be honored even if the deadline fired first
    assert result.result == 42


@pytest.mark.asyncio
async def test_timeout_on_message_without_content(monkeypatch):
    async def fake_wait(aws, timeout):
        return set(), set()

    monkeypatch.setattr("xoscar.backends.context.asyncio.wait", fake_wait)
    monkeypatch.setattr(IndigenActorContext, "_schedule_cancel", lambda *a, **k: None)
    context = IndigenActorContext()
    message = types.SimpleNamespace(message_id=b"message-id")
    future = asyncio.get_running_loop().create_future()

    with pytest.raises(ActorTimeoutError, match="timed out"):
        await context._wait(future, "fake://dest", message, timeout=1)
    assert future.cancelled()


@pytest.mark.asyncio
async def test_cancelled_wait_with_completed_future(monkeypatch):
    async def fake_wait(aws, timeout):
        raise asyncio.CancelledError

    monkeypatch.setattr("xoscar.backends.context.asyncio.wait", fake_wait)
    monkeypatch.setattr(IndigenActorContext, "_schedule_cancel", lambda *a, **k: None)
    context = IndigenActorContext()
    ref = create_actor_ref("fake://dest", b"uid")
    message = SendMessage(new_message_id(), ref, ("ping", 0, (), {}))
    future = asyncio.get_running_loop().create_future()
    future.set_result(ResultMessage(message.message_id, 1))

    # cancellation arrives but the outcome is already known: do not cancel
    # the completed future, just propagate the cancellation
    with pytest.raises(asyncio.CancelledError):
        await context._wait(future, "fake://dest", message, timeout=1)


@pytest.mark.asyncio
async def test_call_with_client_ordered_send_path():
    caller, client, message = _new_caller_and_client()
    future = await caller.call_with_client(client, message, ordered=True, wait=False)
    assert isinstance(future, asyncio.Future)
    future.cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_stale_buffer_call_cleanup_keeps_newer_registration():
    caller, client, message = _new_caller_and_client()
    old_future = await caller.call_send_buffers(
        client, [], message, wait=False, cleanup_on_cancel=True
    )
    newer_future = asyncio.get_running_loop().create_future()
    caller._client_to_message_futures[client][message.message_id] = newer_future

    old_future.cancel()
    await asyncio.sleep(0)
    assert caller._client_to_message_futures[client][message.message_id] is newer_future
