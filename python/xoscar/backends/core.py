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
import atexit
import copy
import logging
import os
import threading
import weakref
from typing import Type, Union

from .._utils import Timer
from ..errors import ServerClosed
from ..profiling import get_profiling_data
from .communication import ChannelType, Client, UCXClient
from .communication.errors import ChannelClosed
from .message import (
    DeserializeMessageFailed,
    ErrorMessage,
    ForwardMessage,
    MessageType,
    ResultMessage,
    _MessageBase,
)
from .router import Router

ResultMessageType = Union[ResultMessage, ErrorMessage]
logger = logging.getLogger(__name__)


class ActorCallerThreadLocal:
    __slots__ = ("_client_to_message_futures", "_clients", "_profiling_data")

    _client_to_message_futures: dict[Client, dict[bytes, asyncio.Future]]
    _clients: dict[Client, asyncio.Task]

    def __init__(self):
        self._client_to_message_futures = dict()
        self._clients = dict()
        self._profiling_data = get_profiling_data()

    def _listen_client(self, client: Client):
        if client not in self._clients:
            self._clients[client] = asyncio.create_task(self._listen(client))
            self._client_to_message_futures[client] = dict()
            client_count = len(self._clients)
            if client_count >= 100:  # pragma: no cover
                if (client_count - 100) % 10 == 0:  # pragma: no cover
                    logger.warning(
                        "Actor caller has created too many clients (%s >= 100), "
                        "the global router may not be set.",
                        client_count,
                    )

    async def get_client_via_type(
        self, router: Router, dest_address: str, client_type: Type[Client]
    ) -> Client:
        client = await router.get_client_via_type(
            dest_address, client_type, from_who=self
        )
        self._listen_client(client)
        return client

    async def get_client(
        self,
        router: Router,
        dest_address: str,
        proxy_addresses: list[str] | None = None,
    ) -> Client:
        client = await router.get_client(
            dest_address, from_who=self, proxy_addresses=proxy_addresses
        )
        self._listen_client(client)
        return client

    async def _listen(self, client: Client):
        try:
            while not client.closed:
                try:
                    try:
                        message: _MessageBase = await client.recv()
                    except (EOFError, ConnectionError, BrokenPipeError) as e:
                        # AssertionError is from get_header
                        # remote server closed, close client and raise ServerClosed
                        logger.debug(f"{client.dest_address} close due to {e}")
                        try:
                            await client.close()
                        except (ConnectionError, BrokenPipeError):
                            # close failed, ignore it
                            pass
                        raise ServerClosed(
                            f"Remote server {client.dest_address} closed: {e}"
                        ) from None
                    future = self._client_to_message_futures[client].pop(
                        message.message_id, None
                    )
                    if future is None:
                        # Response for a call that was cancelled/timed out (its
                        # future was removed); ignore it instead of treating it
                        # as a protocol error and failing the other calls.
                        logger.debug(
                            "Ignore response for unknown message id %s from %s",
                            message.message_id.hex(),
                            client.dest_address,
                        )
                    elif not future.done():
                        future.set_result(message)
                except DeserializeMessageFailed as e:
                    message_id = e.message_id
                    future = self._client_to_message_futures[client].pop(
                        message_id, None
                    )
                    if future is not None and not future.done():
                        future.set_exception(e.__cause__)  # type: ignore
                except Exception as e:  # noqa: E722  # pylint: disable=bare-except
                    message_futures = self._client_to_message_futures[client]
                    self._client_to_message_futures[client] = dict()
                    for future in message_futures.values():
                        # the caller may have been cancelled
                        if not future.done():
                            future.set_exception(copy.copy(e))
                finally:
                    # message may have Ray ObjectRef, delete it early in case next loop doesn't run
                    # as soon as expected.
                    try:
                        del message
                    except NameError:
                        pass
                    try:
                        del future
                    except NameError:
                        pass
                    await asyncio.sleep(0)
        finally:
            self._clients.pop(client, None)
            message_futures = self._client_to_message_futures.pop(client, {})
            if message_futures:
                error = ServerClosed(f"Remote server {client.dest_address} closed")
                for future in message_futures.values():
                    if not future.done():
                        future.set_exception(copy.copy(error))
            try:
                await client.close()
            except:  # noqa: E722  # nosec  # pylint: disable=bare-except
                # ignore all error if fail to close at last
                pass

    @staticmethod
    def _discard_response_future(
        message_futures: dict, message_id: bytes, wait_response: asyncio.Future
    ) -> None:
        # Only remove the registration created by this call. A late cleanup
        # race must never remove a newer registration for the same message id.
        if message_futures.get(message_id) is wait_response:
            message_futures.pop(message_id, None)

    async def call_with_client(
        self,
        client: Client,
        message: _MessageBase,
        wait: bool = True,
        ordered: bool = False,
        cleanup_on_cancel: bool = False,
    ) -> ResultMessage | ErrorMessage | asyncio.Future:
        message_futures = self._client_to_message_futures.get(client)
        if message_futures is None or client.closed:
            raise ServerClosed(f"Remote server {client.dest_address} closed")
        loop = asyncio.get_running_loop()
        wait_response = loop.create_future()
        message_id = message.message_id
        message_futures[message_id] = wait_response

        with Timer() as timer:
            try:
                try:
                    # copy_to only sets ordered=True for the built-in socket
                    # clients, where the channel accepts the keyword; every
                    # other client keeps the old single-argument call
                    if ordered:
                        await client.send(message, ordered=True)
                    else:
                        await client.send(message)
                except (ConnectionError, ChannelClosed):
                    try:
                        await client.close()
                    except (ConnectionError, ChannelClosed):
                        # close failed, ignore it
                        pass
                    raise ServerClosed(f"Remote server {client.dest_address} closed")

                if not wait:
                    if cleanup_on_cancel:
                        # A caller-side deadline may cancel this future before
                        # a response arrives (hung target); drop the
                        # registration so it cannot leak until a response that
                        # may never come.
                        wait_response.add_done_callback(
                            lambda _: self._discard_response_future(
                                message_futures, message_id, wait_response
                            )
                        )
                    r = wait_response
                else:
                    r = await wait_response
            except asyncio.CancelledError:
                # The caller was cancelled before the response arrived.
                # Remove the registered future so it cannot leak; a late
                # response is ignored by the listener above.
                self._discard_response_future(
                    message_futures, message_id, wait_response
                )
                raise
            except BaseException:
                # Never leak the response future when sending or waiting
                # fails for another reason (e.g. a transport error).
                self._discard_response_future(
                    message_futures, message_id, wait_response
                )
                raise

        self._profiling_data.collect_actor_call(message, timer.duration)
        return r

    async def call_send_buffers(
        self,
        client: UCXClient,
        local_buffers: list,
        meta_message: _MessageBase,
        wait: bool = True,
        cleanup_on_cancel: bool = False,
    ) -> ResultMessage | ErrorMessage | asyncio.Future:
        message_futures = self._client_to_message_futures.get(client)
        if message_futures is None or client.closed:
            raise ServerClosed(f"Remote server {client.dest_address} closed")
        loop = asyncio.get_running_loop()
        wait_response = loop.create_future()
        message_id = meta_message.message_id
        message_futures[message_id] = wait_response

        with Timer() as timer:
            try:
                try:
                    await client.send_buffers(local_buffers, meta_message)
                except (ConnectionError, ChannelClosed):  # pragma: no cover
                    try:
                        await client.close()
                    except (ConnectionError, ChannelClosed):
                        # close failed, ignore it
                        pass
                    raise ServerClosed(f"Remote server {client.dest_address} closed")

                if not wait:  # pragma: no cover
                    if cleanup_on_cancel:
                        wait_response.add_done_callback(
                            lambda _: self._discard_response_future(
                                message_futures, message_id, wait_response
                            )
                        )
                    r = wait_response
                else:
                    r = await wait_response
            except asyncio.CancelledError:
                self._discard_response_future(
                    message_futures, message_id, wait_response
                )
                raise
            except BaseException:
                # Never leak the response future when sending or waiting
                # fails for another reason (e.g. a transport error).
                self._discard_response_future(
                    message_futures, message_id, wait_response
                )
                raise

        self._profiling_data.collect_actor_call(meta_message, timer.duration)
        return r

    async def call(
        self,
        router: Router,
        dest_address: str,
        message: _MessageBase,
        wait: bool = True,
        proxy_addresses: list[str] | None = None,
        cleanup_on_cancel: bool = False,
    ) -> ResultMessage | ErrorMessage | asyncio.Future:
        client = await self.get_client(
            router, dest_address, proxy_addresses=proxy_addresses
        )
        if (
            client.channel_type == ChannelType.remote
            and client.dest_address != dest_address
            and message.message_type != MessageType.control
        ):
            # wrap message with forward message
            message = ForwardMessage(
                message_id=message.message_id, address=dest_address, raw_message=message
            )
        return await self.call_with_client(
            client, message, wait, cleanup_on_cancel=cleanup_on_cancel
        )

    async def stop(self):
        try:
            await asyncio.gather(*[client.close() for client in self._clients])
        except (ConnectionError, ServerClosed):
            pass
        try:
            self.cancel_tasks()
        except:
            pass

    def cancel_tasks(self):
        # cancel listening for all clients
        _ = [task.cancel() for task in self._clients.values()]


def _cancel_all_tasks(loop):
    to_cancel = asyncio.all_tasks(loop)
    if not to_cancel:
        return

    for task in to_cancel:
        task.cancel()

    # In Python 3.13+, we need to use a different approach to avoid deadlocks
    # when shutting down event loops in threads
    if hasattr(asyncio, "run"):
        # For Python 3.13+, use a more robust approach
        async def _gather_cancelled():
            await asyncio.gather(*to_cancel, return_exceptions=True)

        try:
            # Try to run the gather in the current loop context
            if loop.is_running():
                # If loop is running, schedule the gather
                asyncio.run_coroutine_threadsafe(_gather_cancelled(), loop)
            else:
                # If loop is not running, we can run it directly
                loop.run_until_complete(_gather_cancelled())
        except RuntimeError:
            # If we can't run the gather, just log and continue
            logger.debug("Could not gather cancelled tasks during shutdown")
    else:
        # For older Python versions, use the original approach
        loop.run_until_complete(asyncio.gather(*to_cancel, return_exceptions=True))

    for task in to_cancel:
        if task.cancelled():
            continue
        if task.exception() is not None:
            loop.call_exception_handler(
                {
                    "message": "unhandled exception during asyncio.run() shutdown",
                    "exception": task.exception(),
                    "task": task,
                }
            )


def _safe_run_forever(loop):
    try:
        loop.run_forever()
    finally:
        try:
            _cancel_all_tasks(loop)
        except Exception as e:
            logger.debug("Error during task cancellation: %s", e)
        finally:
            try:
                loop.stop()
            except Exception as e:
                logger.debug("Error stopping loop: %s", e)


class ActorCaller:
    __slots__ = "_thread_local"

    class _RefHolder:
        pass

    _close_loop = None
    _close_thread = None
    _initialized = False

    @classmethod
    def _ensure_initialized(cls):
        if not cls._initialized:
            cls._close_loop = asyncio.new_event_loop()
            cls._close_thread = threading.Thread(
                target=_safe_run_forever, args=(cls._close_loop,), daemon=True
            )
            cls._close_thread.start()
            atexit.register(cls._cleanup)
            cls._initialized = True

    @classmethod
    def _cleanup(cls):
        if cls._close_loop and cls._close_loop.is_running():
            try:
                cls._close_loop.call_soon_threadsafe(cls._close_loop.stop)
                # Give the loop a moment to stop
                if cls._close_thread:
                    cls._close_thread.join(timeout=0.5)  # Shorter timeout for tests
            except Exception as e:
                logger.debug("Error during cleanup: %s", e)

    def __init__(self):
        self._thread_local = threading.local()

    def __getattr__(self, item):
        try:
            actor_caller = self._thread_local.actor_caller
        except AttributeError:
            thread_info = str(threading.current_thread())
            logger.debug("Creating a new actor caller for thread: %s", thread_info)
            actor_caller = self._thread_local.actor_caller = ActorCallerThreadLocal()
            ref = self._thread_local.ref = ActorCaller._RefHolder()
            # If the thread exit, we clean the related actor callers and channels.
            owner_pid = os.getpid()

            def _cleanup():
                # A forked subprocess inherits the finalizer and the clients
                # of threads that no longer exist in the child. Closing those
                # clients there can remove their sockets from the parent's
                # shared epoll instance before the subprocess calls exec.
                if os.getpid() != owner_pid:
                    return
                ActorCaller._ensure_initialized()
                # Use the background thread for cleanup
                asyncio.run_coroutine_threadsafe(
                    actor_caller.stop(), ActorCaller._close_loop
                )
                logger.debug(
                    "Clean up the actor caller due to thread exit: %s", thread_info
                )

            weakref.finalize(ref, _cleanup)

        return getattr(actor_caller, item)
