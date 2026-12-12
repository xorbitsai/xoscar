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
import logging
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Type, Union

from .._utils import create_actor_ref, to_binary
from ..aio import AioFileObject
from ..api import Actor
from ..context import BaseActorContext
from ..core import ActorRef, BufferRef, FileObjectRef, create_local_actor_ref
from ..debug import debug_async_timeout, detect_cycle_send
from ..errors import ActorTimeoutError, CannotCancelTask
from ..utils import dataslots, fix_all_zero_ip
from .allocate_strategy import AddressSpecified, AllocateStrategy
from .communication import Client, DummyClient, NixlClient, UCXClient
from .communication.socket import SocketChannel, SocketClient, UnixSocketClient
from .core import ActorCaller
from .message import (
    DEFAULT_PROTOCOL,
    ActorRefMessage,
    CancelMessage,
    ControlMessage,
    ControlMessageType,
    CopyToBuffersMessage,
    CopyToFileObjectsMessage,
    CreateActorMessage,
    DestroyActorMessage,
    ErrorMessage,
    HasActorMessage,
    ResultMessage,
    SendMessage,
    _MessageBase,
    new_message_id,
)
from .router import Router

logger = logging.getLogger(__name__)

DEFAULT_TRANSFER_BLOCK_SIZE = 4 * 1024**2

#: Upper bound of the best-effort cancel round trip. Cancelling happens in the
#: background so a hung target can never block the caller that timed out.
CANCELLATION_RPC_TIMEOUT = 1.0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r, using %s", name, raw, default)
        return default


# Maximum number of blocks kept in flight by a single ``copy_to`` call.
# A larger window amortizes the per-block RTT and per-message protocol cost
# over more blocks, at the price of a larger peak memory footprint. The value
# is clamped to [1, 64] so that a typo cannot create thousands of tasks.
DEFAULT_TRANSFER_WINDOW = min(max(_env_int("XOSCAR_TRANSFER_WINDOW", 16), 1), 64)
# Upper bound of in-flight bytes per ``copy_to`` call. It is combined with
# ``DEFAULT_TRANSFER_WINDOW`` to derive the effective window when the block
# size is large (e.g. window=4 for 16 MiB blocks). A non-positive value
# disables the byte cap.
DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES = _env_int(
    "XOSCAR_TRANSFER_MAX_INFLIGHT_BYTES", 64 * 1024**2
)


def _transfer_window(block_size: int) -> int:
    """Return how many blocks a single ``copy_to`` call sends concurrently."""
    window = max(1, DEFAULT_TRANSFER_WINDOW)
    if DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES > 0 and block_size > 0:
        window = min(window, max(1, DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES // block_size))
    return int(window)


def _resolve_transfer_timeout(timeout: Optional[float]) -> Optional[float]:
    """Resolve the overall deadline of a ``copy_to`` call, in seconds.

    ``None`` falls back to the ``XOSCAR_TRANSFER_TIMEOUT`` environment
    variable. A missing or non-positive value disables the deadline.
    """
    if timeout is None:
        raw = os.environ.get("XOSCAR_TRANSFER_TIMEOUT")
        if not raw:
            return None
        try:
            timeout = float(raw)
        except ValueError:
            logger.warning("Invalid XOSCAR_TRANSFER_TIMEOUT %r, ignoring", raw)
            return None
    if timeout <= 0 or not math.isfinite(timeout):
        return None
    return float(timeout)


_no_deadline_warned: set = set()


def _warn_no_deadline(channel: str) -> None:
    """Warn (once per channel type) that the deadline cannot be enforced."""
    if channel not in _no_deadline_warned:
        _no_deadline_warned.add(channel)
        logger.warning(
            "copy_to timeout is not enforced for %s channels: cancelling an "
            "in-flight buffer send could desynchronize the cached channel",
            channel,
        )


def _buffer_itemsize(l_buf) -> int:
    """Return the byte size of one ``len()`` unit of ``l_buf`` (1 if unknown).

    ``copy_to`` slices/serializes buffers in ``len()`` units (e.g. rows for a
    numpy array), while the transfer window is configured in bytes. Knowing the
    per-unit byte size is required to keep the in-flight byte budget honest.
    """
    try:
        nbytes = memoryview(l_buf).nbytes
    except TypeError:
        return 1
    size = len(l_buf)
    if size <= 0 or nbytes <= 0:
        return 1
    return max(1, nbytes // size)


def _block_payload_bytes(one_block) -> int:
    """Return the actual payload size of a block produced by
    :func:`_iter_transfer_blocks`.

    ``len()`` of a buffer slice is not the payload size for multi-byte items,
    so the in-flight byte budget must sum ``memoryview(...).nbytes`` (or
    ``len()`` for buffers that do not expose a memoryview).
    """
    total = 0
    for _, _, _, _, data in one_block:
        try:
            total += memoryview(data).nbytes
        except TypeError:
            total += len(data)
    return total


def _iter_transfer_blocks(local_buffers, remote_buffer_refs, block_size):
    """Yield blocks of ``(addr, uid, offset, length, data)`` tuples.

    Slicing is done by offset only. The previous implementation reassigned
    ``l_buf = l_buf[remain:]`` for every block, which copies the whole
    remaining payload each time and is therefore O(n^2) for non-view buffers
    such as ``bytes`` or ``bytearray``.

    ``block_size`` is a byte budget: the number of ``len()`` units per block
    is derived from the buffer's item size, so e.g. a contiguous
    ``float32`` array is split into blocks of roughly ``block_size`` bytes
    instead of ``block_size`` rows.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    one_block = []
    current_bytes = 0
    for l_buf, r_buf in zip(local_buffers, remote_buffer_refs):
        size = len(l_buf)
        itemsize = _buffer_itemsize(l_buf)
        offset = 0
        while offset < size:
            budget_units = max(1, (block_size - current_bytes) // itemsize)
            if one_block and current_bytes + itemsize > block_size:
                # no room left in the current block for even one unit
                yield one_block
                one_block = []
                current_bytes = 0
                budget_units = max(1, block_size // itemsize)
            take = min(budget_units, size - offset)
            one_block.append(
                (r_buf.address, r_buf.uid, offset, take, l_buf[offset : offset + take])
            )
            offset += take
            current_bytes += take * itemsize
            if current_bytes >= block_size:
                yield one_block
                one_block = []
                current_bytes = 0
    if one_block:
        yield one_block


@dataslots
@dataclass
class ProfilingContext:
    task_id: str


class IndigenActorContext(BaseActorContext):
    __slots__ = ("_caller", "_lock", "_background_tasks")

    support_allocate_strategy = True

    def __init__(self, address: str | None = None):
        BaseActorContext.__init__(self, address)
        self._caller = ActorCaller()
        self._lock = asyncio.Lock()
        # Strong references to background cancel tasks so they cannot be GC'ed
        # before they finish. Only mutated from event-loop callbacks (add and
        # discard are GIL-atomic) and never iterated, so a context shared by
        # multiple threads/loops does not need an extra lock for this set.
        self._background_tasks: set[asyncio.Task] = set()

    def __del__(self):
        self._caller.cancel_tasks()

    async def _call(
        self,
        address: str,
        message: _MessageBase,
        wait: bool = True,
        proxy_addresses: list[str] | None = None,
        cleanup_on_cancel: bool = False,
    ) -> Union[ResultMessage, ErrorMessage, asyncio.Future]:
        return await self._caller.call(
            Router.get_instance_or_empty(),
            address,
            message,
            wait=wait,
            proxy_addresses=proxy_addresses,
            cleanup_on_cancel=cleanup_on_cancel,
        )

    async def _call_with_client(
        self,
        client: Client,
        message: _MessageBase,
        wait: bool = True,
        ordered: bool = False,
    ) -> Union[ResultMessage, ErrorMessage, asyncio.Future]:
        # NOTE: used by copyto, cannot support proxy
        return await self._caller.call_with_client(
            client, message, wait, ordered=ordered
        )

    async def _call_send_buffers(
        self,
        client: UCXClient,
        local_buffers: list,
        meta_message: _MessageBase,
        wait: bool = True,
        cleanup_on_cancel: bool = False,
    ) -> Union[ResultMessage, ErrorMessage, asyncio.Future]:
        return await self._caller.call_send_buffers(
            client, local_buffers, meta_message, wait, cleanup_on_cancel
        )

    @staticmethod
    def _process_result_message(message: Union[ResultMessage, ErrorMessage]):
        if isinstance(message, ResultMessage):
            return message.result
        else:
            raise message.as_instanceof_cause()

    async def _wait(
        self,
        future: asyncio.Future,
        address: str,
        message: _MessageBase,
        proxy_addresses: list[str] | None = None,
        timeout: float | None = None,
    ):
        if timeout is not None and timeout > 0:
            # ``asyncio.wait`` is used instead of ``asyncio.wait_for`` on
            # purpose: it creates no extra inner task and is not affected by
            # the ``wait_for`` cancellation race on Python 3.10/3.11
            # (gh-86296). The future itself must survive the timeout so the
            # caller can decide to abandon the outcome.
            try:
                await asyncio.wait((future,), timeout=timeout)
            except asyncio.CancelledError:
                if not future.done():
                    future.cancel()
                self._schedule_cancel(address, message.message_id, proxy_addresses)
                raise
            if future.done():
                # Includes the race where the response completed just as the
                # deadline fired: never report a timeout for a known outcome.
                return future.result()
            # The local deadline expired: fail fast and try to cancel the
            # call on the server in the background. Never await the cancel
            # round trip here - the target may be exactly what is hanging.
            future.cancel()
            self._schedule_cancel(address, message.message_id, proxy_addresses)
            content = getattr(message, "content", None)
            target = repr(content[0]) if content else type(message).__name__
            raise ActorTimeoutError(
                f"Calling {target} on {address} timed out after {timeout}s"
            ) from None

        cancelled = False
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
            # Cancellation is a request: the actor may still catch it and
            # return a value, so keep waiting for the final outcome.  The
            # cancel round trip happens in the background so a hung target
            # cannot delay the caller.
            self._schedule_cancel(address, message.message_id, proxy_addresses)
        except Exception:
            # the outcome is an exception: re-raised by the await below
            pass
        try:
            result = await future
        except Exception:
            if cancelled:
                # The caller already cancelled and the cancel request was best
                # effort.  A later failure of the abandoned call (e.g. a
                # forwarding/serialization error when the cancel cannot overtake
                # the in-flight request) must not mask the cancellation.  A
                # successful actor result is still returned below.
                raise asyncio.CancelledError from None
            raise
        if cancelled and isinstance(result, ErrorMessage):
            # Same as above, but the call failed with an error message instead
            # of raising directly.  Surface the cancellation rather than the
            # late failure of the request the caller already abandoned.
            raise asyncio.CancelledError from None
        return result

    def _schedule_cancel(
        self,
        address: str,
        cancel_message_id: bytes,
        proxy_addresses: list[str] | None = None,
    ):
        """Cancel a call on the server without blocking the caller."""

        async def _cancel():
            try:
                await asyncio.wait_for(
                    self.cancel(
                        address,
                        cancel_message_id,
                        proxy_addresses=proxy_addresses,
                    ),
                    CANCELLATION_RPC_TIMEOUT,
                )
            except CannotCancelTask:
                # already finished / too late, nothing to do
                pass
            except asyncio.TimeoutError:
                logger.debug(
                    "Timeout while cancelling message %s on %s",
                    cancel_message_id.hex(),
                    address,
                )
            except Exception:  # pragma: no cover - best effort
                logger.debug(
                    "Failed to cancel message %s on %s",
                    cancel_message_id.hex(),
                    address,
                    exc_info=True,
                )

        try:
            task = asyncio.create_task(_cancel())
        except RuntimeError:  # pragma: no cover - no running loop
            return
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def create_actor(
        self,
        actor_cls: Type[Actor],
        *args,
        uid=None,
        address: str | None = None,
        **kwargs,
    ) -> ActorRef:
        router = Router.get_instance_or_empty()
        address = address or self._address or router.external_address
        allocate_strategy = kwargs.get("allocate_strategy", None)
        if isinstance(allocate_strategy, AllocateStrategy):
            allocate_strategy = kwargs.pop("allocate_strategy")
        else:
            allocate_strategy = AddressSpecified(address)
        create_actor_message = CreateActorMessage(
            new_message_id(),
            actor_cls,
            to_binary(uid),
            args,
            kwargs,
            allocate_strategy,
            protocol=DEFAULT_PROTOCOL,
        )
        future = await self._call(address, create_actor_message, wait=False)
        result = await self._wait(future, address, create_actor_message)  # type: ignore
        return self._process_result_message(result)

    async def has_actor(self, actor_ref: ActorRef) -> bool:
        message = HasActorMessage(
            new_message_id(), actor_ref, protocol=DEFAULT_PROTOCOL
        )
        future = await self._call(
            actor_ref.address,
            message,
            wait=False,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        result = await self._wait(
            future,  # type: ignore
            actor_ref.address,
            message,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        return self._process_result_message(result)

    async def destroy_actor(self, actor_ref: ActorRef):
        message = DestroyActorMessage(
            new_message_id(), actor_ref, protocol=DEFAULT_PROTOCOL
        )
        future = await self._call(
            actor_ref.address,
            message,
            wait=False,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        result = await self._wait(
            future,  # type: ignore
            actor_ref.address,
            message,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        return self._process_result_message(result)

    async def kill_actor(self, actor_ref: ActorRef, force: bool = True):
        # get main_pool_address
        control_message = ControlMessage(
            new_message_id(),
            actor_ref.address,
            ControlMessageType.get_config,
            "main_pool_address",
            protocol=DEFAULT_PROTOCOL,
        )
        main_address = self._process_result_message(
            await self._call(actor_ref.address, control_message, proxy_addresses=actor_ref.proxy_addresses)  # type: ignore
        )
        real_actor_ref = await self.actor_ref(actor_ref)
        if real_actor_ref.address == main_address:
            raise ValueError("Cannot kill actor on main pool")
        stop_message = ControlMessage(
            new_message_id(),
            real_actor_ref.address,
            ControlMessageType.stop,
            # default timeout (3 secs) and force
            (3.0, force),
            protocol=DEFAULT_PROTOCOL,
        )
        # stop server
        result = await self._call(
            main_address, stop_message, proxy_addresses=actor_ref.proxy_addresses
        )
        return self._process_result_message(result)  # type: ignore

    async def actor_ref(self, *args, **kwargs):
        actor_ref = create_actor_ref(*args, **kwargs)
        connect_addr = actor_ref.address
        local_actor_ref = create_local_actor_ref(actor_ref.address, actor_ref.uid)
        if local_actor_ref is not None:
            return local_actor_ref
        message = ActorRefMessage(
            new_message_id(), actor_ref, protocol=DEFAULT_PROTOCOL
        )
        future = await self._call(
            actor_ref.address,
            message,
            wait=False,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        result = await self._wait(
            future,
            actor_ref.address,
            message,
            proxy_addresses=actor_ref.proxy_addresses,
        )
        res = self._process_result_message(result)
        if res.address != connect_addr:
            res.address = fix_all_zero_ip(res.address, connect_addr)
        return res

    async def send(
        self,
        actor_ref: ActorRef,
        message: Tuple,
        wait_response: bool = True,
        profiling_context: ProfilingContext | None = None,
        timeout: float | None = None,
    ):
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                f"timeout must be a positive finite number or None, got {timeout!r}"
            )
        send_message = SendMessage(
            new_message_id(),
            actor_ref,
            message,
            protocol=DEFAULT_PROTOCOL,
            profiling_context=profiling_context,
        )

        # use `%.500` to avoid print too long messages
        with debug_async_timeout(
            "actor_call_timeout",
            "Calling %.500r on %s at %s timed out",
            send_message.content,
            actor_ref.uid,
            actor_ref.address,
        ):
            detect_cycle_send(send_message, wait_response)
            future = await self._call(
                actor_ref.address,
                send_message,
                wait=False,
                proxy_addresses=actor_ref.proxy_addresses,
                # only a caller-side deadline can cancel this future, so
                # pay for the cleanup callback only when a timeout is used
                cleanup_on_cancel=timeout is not None,
            )
            if wait_response:
                result = await self._wait(
                    future,  # type: ignore
                    actor_ref.address,
                    send_message,
                    proxy_addresses=actor_ref.proxy_addresses,
                    timeout=timeout,
                )
                return self._process_result_message(result)
            else:
                return future

    async def cancel(
        self,
        address: str,
        cancel_message_id: bytes,
        proxy_addresses: list[str] | None = None,
    ):
        message = CancelMessage(
            new_message_id(), address, cancel_message_id, protocol=DEFAULT_PROTOCOL
        )
        result = await self._call(address, message, proxy_addresses=proxy_addresses)
        return self._process_result_message(result)  # type: ignore

    async def wait_actor_pool_recovered(
        self, address: str, main_address: str | None = None
    ):
        if main_address is None:
            # get main_pool_address
            control_message = ControlMessage(
                new_message_id(),
                address,
                ControlMessageType.get_config,
                "main_pool_address",
                protocol=DEFAULT_PROTOCOL,
            )
            main_address = self._process_result_message(
                await self._call(address, control_message)  # type: ignore
            )

        # if address is main pool, it is never recovered
        if address == main_address:
            return

        control_message = ControlMessage(
            new_message_id(),
            address,
            ControlMessageType.wait_pool_recovered,
            None,
            protocol=DEFAULT_PROTOCOL,
        )
        self._process_result_message(await self._call(main_address, control_message))  # type: ignore

    async def get_pool_config(self, address: str):
        control_message = ControlMessage(
            new_message_id(),
            address,
            ControlMessageType.get_config,
            None,
            protocol=DEFAULT_PROTOCOL,
        )
        return self._process_result_message(await self._call(address, control_message))  # type: ignore

    @staticmethod
    def _gen_switch_to_copy_to_control_message(content: Any):
        return ControlMessage(
            message_id=new_message_id(),
            control_message_type=ControlMessageType.switch_to_copy_to,
            content=content,
        )

    @staticmethod
    def _gen_copy_to_buffers_message(content: Any):
        return CopyToBuffersMessage(message_id=new_message_id(), content=content)  # type: ignore

    @staticmethod
    def _gen_copy_to_fileobjs_message(content: Any):
        return CopyToFileObjectsMessage(message_id=new_message_id(), content=content)  # type: ignore

    async def _get_copy_to_client(self, router, address) -> Client:
        client = await self._caller.get_client(router, address)
        if (
            isinstance(client, DummyClient)
            or hasattr(client, "send_buffers")
            or hasattr(client, "copy_buffers")
        ):
            return client
        client_types = router.get_all_client_types(address)
        # For inter-process communication, the ``self._caller.get_client`` interface would not look for UCX Client,
        # we still try to find UCXClient for this case.
        try:
            client_type = next(
                client_type
                for client_type in client_types
                if hasattr(client_type, "send_buffers")
                or hasattr(client_type, "copy_buffers")
            )
        except StopIteration:
            return client
        else:
            return await self._caller.get_client_via_type(router, address, client_type)

    async def _get_client(self, address: str) -> Client:
        router = Router.get_instance_or_empty()
        if router.get_proxy(address):
            raise RuntimeError("Cannot run `copy_to` when enabling proxy")
        return await self._get_copy_to_client(router, address)

    async def _wait_transfer(self, waitable, deadline, timeout):
        """Await one transfer step, enforcing the optional overall deadline.

        ``asyncio.wait`` is used instead of ``asyncio.wait_for`` on purpose:
        it does not create an extra inner task and it is not affected by the
        ``wait_for`` cancellation race on Python 3.10/3.11 (gh-86296). The
        in-flight step is always cancelled and consumed when the deadline
        expires or the caller itself is cancelled.
        """
        if deadline is None:
            return await waitable
        loop = asyncio.get_running_loop()
        task = (
            waitable
            if isinstance(waitable, asyncio.Future)
            else asyncio.ensure_future(waitable)
        )
        remaining = deadline - loop.time()
        if remaining <= 0:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise asyncio.TimeoutError(f"copy_to timed out after {timeout}s")
        try:
            done, _ = await asyncio.wait((task,), timeout=remaining)
        except BaseException:
            # the surrounding copy_to coroutine is being cancelled
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if not done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise asyncio.TimeoutError(f"copy_to timed out after {timeout}s")
        return task.result()

    async def _run_transfer(
        self, send, items, window, deadline, timeout, max_bytes=None, size_of=None
    ):
        """Send ``items`` with a bounded window of blocks in flight.

        A bounded window amortizes the per-block RTT and per-message protocol
        cost over the window. The peak memory of a call is bounded by roughly
        two windows worth of payload: the blocks held by the pending tasks plus
        the frames already handed to the socket write buffer before ``drain()``.
        When ``max_bytes`` is given, ``size_of(item)`` (the actual payload size
        of a block) is summed over the pending blocks and a new block is only
        started when the total stays within the budget; a block that alone
        exceeds the budget waits until the sender is empty and then runs alone.
        If a block fails (or the deadline expires), the remaining blocks are
        cancelled.

        NOTE: concurrent sends on one channel are safe because
        ``SocketChannel.send`` serializes a message and writes the whole frame
        with synchronous ``write_buffers`` calls before awaiting ``drain()``;
        frames therefore cannot interleave. Keep that invariant (do not add
        awaits inside ``write_buffers``/frame writing).
        """
        loop = asyncio.get_running_loop()
        pending: deque = deque()
        pending_bytes = 0
        try:
            for item in items:
                if deadline is not None and loop.time() >= deadline:
                    raise asyncio.TimeoutError(f"copy_to timed out after {timeout}s")
                item_bytes = size_of(item) if size_of is not None else 0
                if max_bytes is not None and item_bytes > max_bytes:
                    # an oversized block can still make progress alone
                    while pending:
                        task, task_bytes = pending.popleft()
                        pending_bytes -= task_bytes
                        await self._wait_transfer(task, deadline, timeout)
                else:
                    while pending and (
                        len(pending) >= window
                        or (
                            max_bytes is not None
                            and pending_bytes + item_bytes > max_bytes
                        )
                    ):
                        task, task_bytes = pending.popleft()
                        pending_bytes -= task_bytes
                        await self._wait_transfer(task, deadline, timeout)
                pending.append((asyncio.create_task(send(item)), item_bytes))
                pending_bytes += item_bytes
                if len(pending) < window:
                    # slicing/serializing a block runs synchronously; yield so
                    # other tasks (including the response listener) can run
                    await asyncio.sleep(0)
            while pending:
                task, _ = pending.popleft()
                await self._wait_transfer(task, deadline, timeout)
        except BaseException:
            for task, _ in pending:
                task.cancel()
            if pending:
                await asyncio.gather(
                    *(task for task, _ in pending), return_exceptions=True
                )
            raise

    async def copy_to_buffers(
        self,
        local_buffers: list,
        remote_buffer_refs: List[BufferRef],
        block_size: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        timeout = _resolve_transfer_timeout(timeout)
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        address = remote_buffer_refs[0].address
        # the connection setup is part of the overall deadline
        client = await self._wait_transfer(self._get_client(address), deadline, timeout)
        if isinstance(client, NixlClient):
            if timeout is not None:
                # A stalled NIXL write is awaited behind a shielded task, so the
                # deadline cannot preempt it safely.
                _warn_no_deadline("NIXL")
            return await client.copy_buffers(
                local_buffers,
                remote_buffer_refs,
                lambda message: self._call_with_client(client, message),
            )
        elif isinstance(client, UCXClient):
            if timeout is not None:
                _warn_no_deadline("UCX")
            message = [(buf.address, buf.uid) for buf in remote_buffer_refs]
            result = await self._call_send_buffers(
                client,
                local_buffers,
                self._gen_switch_to_copy_to_control_message(message),
            )
            self._process_result_message(result)  # type: ignore
        else:
            block_size = block_size or DEFAULT_TRANSFER_BLOCK_SIZE
            # only the concrete built-in socket client/channel pairs may be
            # pipelined with ordered frame writes; adapters and subclasses
            # whose ``send()`` still has the old signature keep the serial
            # path, which preserves the write order for overlapping targets
            ordered = (
                type(client) in (SocketClient, UnixSocketClient)
                and type(getattr(client, "channel", None)) is SocketChannel
            )
            window = _transfer_window(block_size) if ordered else 1

            async def _send_block(one_block):
                # ordered=True keeps the frame write order equal to the block
                # order, so overlapping destinations (including distinct UIDs
                # aliasing the same backing memory) are written in the same
                # order as the serial implementation; replies still pipeline
                result = await self._call_with_client(
                    client,
                    self._gen_copy_to_buffers_message(one_block),
                    ordered=ordered,
                )
                self._process_result_message(result)  # type: ignore

            await self._run_transfer(
                _send_block,
                _iter_transfer_blocks(local_buffers, remote_buffer_refs, block_size),
                window,
                deadline,
                timeout,
                max_bytes=(
                    DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES
                    if DEFAULT_TRANSFER_MAX_INFLIGHT_BYTES > 0
                    else None
                ),
                size_of=_block_payload_bytes,
            )

    async def copy_to_fileobjs(
        self,
        local_fileobjs: List[AioFileObject],
        remote_fileobj_refs: List[FileObjectRef],
        block_size: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        # NOTE: the file-object protocol has no offset/sequence number, the
        # target actor appends each received chunk with ``AioFileObject.write``
        # from the order the messages are processed. Unlike buffer transfers
        # the blocks therefore must be sent strictly one at a time -- sending
        # them concurrently would allow out-of-order writes/corruption.
        address = remote_fileobj_refs[0].address
        block_size = block_size or DEFAULT_TRANSFER_BLOCK_SIZE
        timeout = _resolve_transfer_timeout(timeout)
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        # the connection setup is part of the overall deadline
        client = await self._wait_transfer(self._get_client(address), deadline, timeout)

        async def _send_file_block(one_block_data):
            result = await self._wait_transfer(
                self._call_with_client(
                    client, self._gen_copy_to_fileobjs_message(one_block_data)
                ),
                deadline,
                timeout,
            )
            self._process_result_message(result)  # type: ignore

        one_block_data = []
        current_file_size = 0
        for file_obj, remote_ref in zip(local_fileobjs, remote_fileobj_refs):
            while True:
                file_data = await file_obj.read(block_size)  # type: ignore
                if deadline is not None and loop.time() >= deadline:
                    # the read itself cannot be interrupted, but a slow read
                    # (including one returning EOF) must not report success
                    raise asyncio.TimeoutError(f"copy_to timed out after {timeout}s")
                if not file_data:
                    break
                one_block_data.append((remote_ref.address, remote_ref.uid, file_data))
                current_file_size += len(file_data)
                if current_file_size >= block_size:
                    await _send_file_block(one_block_data)
                    one_block_data = []
                    current_file_size = 0
        if current_file_size > 0:
            await _send_file_block(one_block_data)
