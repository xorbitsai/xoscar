# Copyright 2022-2023 XProbe Inc.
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
import concurrent.futures as futures
import functools
import logging
import os
import weakref
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple, Type

import numpy as np

from ...nvutils import get_cuda_context, get_index_and_uuid
from ...serialization import AioDeserializer, deserialize
from ...serialization._security import (
    MAC_SIZE,
    byte_view,
    get_auth_key,
    sign_buffers,
    verify_buffers,
)
from ...serialization.aio import BUFFER_SIZES_NAME, AioSerializer
from ...utils import classproperty, implements, is_cuda_buffer, is_v6_ip, lazy_import
from ..message import _MessageBase
from .base import Channel, ChannelType, Client, Server
from .core import register_client, register_server
from .errors import ChannelClosed

ucp = lazy_import("ucxx")
numba_cuda = lazy_import("numba.cuda")
rmm = lazy_import("rmm")

_warning_suffix = (
    "This is often the result of a CUDA-enabled library calling a CUDA runtime function before "
    "spawning worker processes. Please make sure any such function calls don't happen "
    "at import time or in the global scope of a program."
)


logger = logging.getLogger(__name__)


def synchronize_stream(stream: int = 0):
    # Build the stream through the public numba.cuda API. The old approach
    # (numba.cuda.driver.Stream(ctx, drvapi.cu_stream(stream), None)) broke in
    # numba-cuda 0.28.0: driver.py no longer re-exports drvapi, and Stream
    # dropped its `context` argument.
    if stream == 0:
        numba_cuda.legacy_default_stream().synchronize()
    else:
        numba_cuda.external_stream(stream).synchronize()


class UCXInitializer:
    _inited = False

    @staticmethod
    def _get_options(ucx_config: dict) -> Tuple[dict, dict]:
        """
        Get options and envs from ucx options in oscar config
        """
        options = dict()
        envs = dict()

        # if any of the flags are set, as long as they are not Null/None,
        # we assume we should configure basic TLS settings for UCX, otherwise we
        # leave UCX to its default configuration
        if any(ucx_config.get(name) for name in ["tcp", "nvlink", "infiniband"]):
            if ucx_config.get("rdmacm"):  # pragma: no cover
                tls = "tcp"
                tls_priority = "rdmacm"
            else:
                tls = "tcp"
                tls_priority = "tcp"

            # CUDA COPY can optionally be used with ucx -- we rely on the user
            # to define when messages will include CUDA objects.  Note:
            # defining only the Infiniband flag will not enable cuda_copy
            if any(
                ucx_config.get(name) for name in ["nvlink", "cuda-copy"]
            ):  # pragma: no cover
                tls += ",cuda_copy"

            if ucx_config.get("infiniband"):  # pragma: no cover
                tls = "ib," + tls
            if ucx_config.get("nvlink"):  # pragma: no cover
                tls += ",cuda_ipc"

            options["TLS"] = tls
            options["SOCKADDR_TLS_PRIORITY"] = tls_priority
        elif "UCX_TLS" in os.environ:  # pragma: no cover
            options["TLS"] = os.environ["UCX_TLS"]

        for k, v in ucx_config.get("environment", dict()).items():  # pragma: no cover
            # {"some-name": value} is translated to {"UCX_SOME_NAME": value}
            key = f'UCX_{"_".join(s.upper() for s in k.split("-"))}'
            opt_key = key[4:]
            if opt_key in options:
                logger.warning(
                    f"Ignoring {k}={v} (key={key}) in ucx.environment, "
                    f"preferring {opt_key}={options[opt_key]} "
                    "from high level options"
                )
            elif key in os.environ:
                # This is only info because setting UCX configuration via
                # environment variables is a reasonably common approach
                logger.info(
                    f"Ignoring {k}={v} (key={key}) in ucx.environment, "
                    f"preferring {key}={os.environ[key]} from external environment"
                )
            else:
                envs[key] = v

        return options, envs

    @staticmethod
    def init(ucx_config: dict):
        if UCXInitializer._inited:
            return

        options, envs = UCXInitializer._get_options(ucx_config)

        # We ensure the CUDA context is created before initializing UCX. This can't
        # be safely handled externally because communications start before
        # preload scripts run.
        # Precedence:
        # 1. external environment
        # 2. ucx_config (high level settings passed to ucp.init)
        # 3. ucx_environment (low level settings equivalent to environment variables)
        ucx_tls = os.environ.get("UCX_TLS", options.get("TLS", envs.get("UCX_TLS", "")))
        if (
            ucx_config.get("create-cuda-contex") is True
            # This is not foolproof, if UCX_TLS=all we might require CUDA
            # depending on configuration of UCX, but this is better than
            # nothing
            or ("cuda" in ucx_tls and "^cuda" not in ucx_tls)
        ):
            if numba_cuda is None:  # pragma: no cover
                raise ImportError(
                    "CUDA support with UCX requires Numba for context management"
                )

            pre_existing_cuda_context = get_cuda_context()
            if pre_existing_cuda_context.has_context:
                dev = pre_existing_cuda_context.device_info
                assert dev is not None
                logger.warning(
                    f"A CUDA context for device {dev.device_index} ({str(dev.uuid)}) "
                    f"already exists on process ID {os.getpid()}. {_warning_suffix}"
                )

            numba_cuda.current_context()

            cuda_context_created = get_cuda_context()
            cuda_visible_device = get_index_and_uuid(
                os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            )
            if (
                cuda_context_created.has_context
                and cuda_context_created.device_info.uuid != cuda_visible_device.uuid  # type: ignore
            ):  # pragma: no cover
                cuda_context_created_dev = cuda_context_created.device_info
                assert cuda_context_created_dev is not None
                logger.warning(
                    f"Worker with process ID {os.getpid()} should have a CUDA context assigned to device "
                    f"{cuda_visible_device.device_index} ({str(cuda_visible_device.uuid)}), "  # type: ignore
                    f"but instead the CUDA context is on device {cuda_context_created_dev.device_index} "
                    f"({str(cuda_context_created_dev.uuid)}). {_warning_suffix}"
                )

        original_environ = os.environ
        new_environ = os.environ.copy()
        new_environ.update(envs)
        os.environ = new_environ  # type: ignore
        try:
            # let UCX determine the appropriate transports
            ucp.init()
        finally:
            os.environ = original_environ

        UCXInitializer._inited = True

    @staticmethod
    def reset():
        ucp.reset()
        UCXInitializer._inited = False


class _UCXReader:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    async def readexactly(self, size):
        buffer = np.empty(size, dtype="u1").data
        if size:
            await self.endpoint.recv(buffer)
        return buffer


async def _read_ucx_buffers(header, reader):
    buffers = []
    for is_cuda, size in zip(
        header[0]["is_cuda_buffers"], header[0].pop(BUFFER_SIZES_NAME)
    ):
        if is_cuda:
            buffer = rmm.DeviceBuffer(size=size)
        else:
            buffer = np.empty(size, dtype="u1").data
        if size:
            await reader.endpoint.recv(buffer)
        buffers.append(buffer)
    return buffers


class UCXChannel(Channel):
    __slots__ = (
        "ucp_endpoint",
        "_closed",
        "_has_close_callback",
        "_send_lock",
        "_recv_lock",
        "_last_frame_mac",
        "__weakref__",
    )

    name = "ucx"

    def __init__(
        self,
        ucp_endpoint: "ucp.Endpoint",  # type: ignore
        local_address: str | None = None,
        dest_address: str | None = None,
        compression: str | None = None,
    ):
        super().__init__(
            local_address=local_address,
            dest_address=dest_address,
            compression=compression,
        )
        self.ucp_endpoint = ucp_endpoint

        self._send_lock = asyncio.Lock()
        self._recv_lock = asyncio.Lock()
        self._last_frame_mac = None

        # When the UCX endpoint closes or errors the registered callback
        # is called.
        if hasattr(self.ucp_endpoint, "set_close_callback"):
            ref = weakref.ref(self)
            self.ucp_endpoint.set_close_callback(
                functools.partial(UCXChannel._close_channel, ref)
            )
            self._closed = False
            self._has_close_callback = True
        else:  # pragma: no cover
            self._has_close_callback = False

    @staticmethod
    def _close_channel(channel_ref: weakref.ReferenceType):
        channel = channel_ref()
        if channel is not None:
            channel._closed = True

    async def _serialize(self, message: Any) -> List[bytes]:
        compress = self.compression or 0
        serializer = AioSerializer(message, compress=compress)
        return await serializer.run()

    @property
    @implements(Channel.type)
    def type(self) -> int:
        return ChannelType.remote

    @implements(Channel.send)
    async def send(self, message: Any, ordered: bool = False):
        # UCX does not support copy_to block windowing, so ``ordered`` is a no-op
        if self.closed:
            raise ChannelClosed("UCX Endpoint is closed, unable to send message")

        buffers = await self._serialize(message)
        return await self.send_buffers(buffers)

    @implements(Channel.recv)
    async def recv(self):
        async with self._recv_lock:
            try:
                deserializer = AioDeserializer(
                    _UCXReader(self.ucp_endpoint), buffer_reader=_read_ucx_buffers
                )
                header = await deserializer.get_header()
                buffers = await deserializer.get_buffers(header)
                self._last_frame_mac = deserializer.frame_mac
            except BaseException as e:
                if not self._closed:
                    # In addition to UCX exceptions, may be CancelledError or another
                    # "low-level" exception. The only safe thing to do is to abort.
                    self.abort()
                    raise ChannelClosed(
                        f"Connection closed by writer.\nInner exception: {e!r}"
                    ) from e
                else:
                    raise EOFError("Server closed already")
        return deserialize(header, buffers)

    async def send_buffers(self, buffers: list, meta: Optional[_MessageBase] = None):
        try:
            # It is necessary to first synchronize the default stream before start
            # sending We synchronize the default stream because UCX is not
            # stream-ordered and syncing the default stream will wait for other
            # non-blocking CUDA streams. Note this is only sufficient if the memory
            # being sent is not currently in use on non-blocking CUDA streams.
            if any(is_cuda_buffer(buf) for buf in buffers):
                # has GPU buffer
                synchronize_stream(0)

            meta_buffers = None
            auth_key = get_auth_key()
            if meta:
                meta_buffers = await self._serialize(meta)
            raw_mac = None
            if meta_buffers and auth_key is not None:
                # Validate and hash before emitting any part of the transfer.
                raw_mac = sign_buffers(
                    auth_key, (b"xoscar-raw-buffers", meta_buffers[2], *buffers)
                )

            async with self._send_lock:
                if meta_buffers:
                    for buf in meta_buffers:
                        size = buf.nbytes if hasattr(buf, "nbytes") else len(buf)
                        if size:
                            await self.ucp_endpoint.send(buf)
                for buffer in buffers:
                    size = buffer.nbytes if hasattr(buffer, "nbytes") else len(buffer)
                    # Framed receivers and authenticated raw-copy receivers
                    # skip empty buffers. Do not emit an unmatched zero-byte
                    # tagged message; legacy raw copies still receive them.
                    if size or (meta_buffers is not None and auth_key is None):
                        await self.ucp_endpoint.send(buffer)
                if raw_mac is not None:
                    await self.ucp_endpoint.send(raw_mac)
        except ucp.exceptions.UCXError:  # pragma: no cover
            self.abort()
            raise ChannelClosed("While writing, the connection was closed")

    async def recv_buffers(self, buffers: list):
        async with self._recv_lock:
            try:
                auth_key = get_auth_key()
                if auth_key is None:
                    for buffer in buffers:
                        await self.ucp_endpoint.recv(buffer)
                else:
                    # Do not overwrite application-owned buffers with data that
                    # has not yet been authenticated. Bind it to the preceding
                    # authenticated control message as well as its contents.
                    frame_mac, self._last_frame_mac = self._last_frame_mac, None
                    if frame_mac is None:
                        raise EOFError("Raw buffers require authenticated metadata")
                    staging = [
                        np.empty(
                            buffer.nbytes if hasattr(buffer, "nbytes") else len(buffer),
                            dtype="u1",
                        )
                        for buffer in buffers
                    ]
                    for buffer in staging:
                        if buffer.nbytes:
                            await self.ucp_endpoint.recv(buffer.data)
                    mac = await _UCXReader(self.ucp_endpoint).readexactly(MAC_SIZE)
                    if not verify_buffers(
                        auth_key,
                        (b"xoscar-raw-buffers", frame_mac, *staging),
                        bytes(mac),
                    ):
                        raise EOFError("Raw buffer authentication failed")
                    for target, source in zip(buffers, staging):
                        if not source.nbytes:
                            continue
                        if is_cuda_buffer(target):
                            if hasattr(target, "copy_from_host"):
                                target.copy_from_host(source)
                            elif hasattr(target, "data") and hasattr(
                                target.data, "copy_from_host"
                            ):
                                target.data.copy_from_host(
                                    source.ctypes.data, source.nbytes
                                )
                            else:  # pragma: no cover
                                numba_cuda.as_cuda_array(target).copy_to_device(source)
                        else:
                            byte_view(target)[:] = source.data
            except BaseException as e:  # pragma: no cover
                if not self._closed:
                    # In addition to UCX exceptions, may be CancelledError or another
                    # "low-level" exception. The only safe thing to do is to abort.
                    self.abort()
                    raise ChannelClosed(
                        f"Connection closed by writer.\nInner exception: {e!r}"
                    ) from e
                else:
                    raise EOFError("Server closed already")

    def abort(self):
        self._closed = True
        if self.ucp_endpoint is not None:
            self.ucp_endpoint.abort()
            self.ucp_endpoint = None

    @implements(Channel.close)
    async def close(self):
        self._closed = True
        if self.ucp_endpoint is not None:
            await self.ucp_endpoint.close()
            # abort
            self.ucp_endpoint.abort()
            self.ucp_endpoint = None

    @property
    @implements(Channel.closed)
    def closed(self):
        if self._has_close_callback is None:  # pragma: no cover
            # The self._closed flag is separate from the endpoint's lifetime, even when
            # the endpoint has closed or errored, there may be messages on its buffer
            # still to be received, even though sending is not possible anymore.
            return self._closed
        else:
            return self.ucp_endpoint is None


@register_server
class UCXServer(Server):
    __slots__ = "host", "port", "_ucp_listener", "_channels", "_closed"

    scheme = "ucx"

    _ucp_listener: "ucp.Listener"  # type: ignore
    _channels: set[UCXChannel]

    def __init__(
        self,
        host: str,
        port: int,
        ucp_listener: "ucp.Listener",  # type: ignore
        channel_handler: Callable[[Channel], Coroutine] | None = None,
    ):
        super().__init__(f"{UCXServer.scheme}://{host}:{port}", channel_handler)
        self.host = host
        self.port = port
        self._ucp_listener = ucp_listener
        self._channels = set()
        self._closed = asyncio.Event()

    @classproperty
    @implements(Server.client_type)
    def client_type(self) -> Type["Client"]:
        return UCXClient

    @property
    @implements(Server.channel_type)
    def channel_type(self) -> int:
        return ChannelType.remote

    @staticmethod
    async def create(config: Dict) -> "Server":
        config = config.copy()
        if "address" in config:
            address = config.pop("address")
            prefix = f"{UCXServer.scheme}://"
            if address.startswith(prefix):
                address = address[len(prefix) :]
            host, port = address.rsplit(":", 1)
            port = int(port)
        else:
            host = config.pop("host")
            port = int(config.pop("port"))
        _host = host
        if config.pop("listen_elastic_ip", False):
            # The Actor.address will be announce to client, and is not on our host,
            # cannot actually listen on it,
            # so we have to keep SocketServer.host untouched to make sure Actor.address not changed
            if is_v6_ip(host):
                _host = "::"
            else:
                _host = "0.0.0.0"

        handle_channel = config.pop("handle_channel")

        # init
        UCXInitializer.init(config.get("ucx", dict()))

        async def serve_forever(client_ucp_endpoint: "ucp.Endpoint"):  # type: ignore
            try:
                await server.on_connected(
                    client_ucp_endpoint, local_address="%s:%d" % (_host, port)
                )
            except ChannelClosed:  # pragma: no cover
                logger.exception("Connection closed before handshake completed")
                return

        ucp_listener = ucp.create_listener(serve_forever, port=port)

        # get port of the ucp listener if not specified
        if not port:
            port = ucp_listener.port

        server = UCXServer(host, port, ucp_listener, channel_handler=handle_channel)
        return server

    @classmethod
    def parse_config(cls, config: dict) -> dict:
        return config

    @implements(Server.start)
    async def start(self):
        pass

    @implements(Server.join)
    async def join(self, timeout=None):
        wait_coro = self._closed.wait()
        try:
            await asyncio.wait_for(wait_coro, timeout=timeout)
        except (futures.TimeoutError, asyncio.TimeoutError):
            pass

    @implements(Server.on_connected)
    async def on_connected(self, *args, **kwargs):
        (ucp_endpoint,) = args
        local_address = kwargs.pop("local_address", None)
        dest_address = kwargs.pop("dest_address", None)
        if kwargs:  # pragma: no cover
            raise TypeError(
                f"{type(self).__name__} got unexpected "
                f'arguments: {",".join(kwargs)}'
            )
        channel = UCXChannel(
            ucp_endpoint, local_address=local_address, dest_address=dest_address
        )
        self._channels.add(channel)
        # handle over channel to some handlers
        try:
            await self.channel_handler(channel)
        finally:
            if not channel.closed:
                await channel.close()
            # Remove channel if channel exit
            self._channels.discard(channel)
            logger.debug("Channel exit: %s", channel.info)

    @implements(Server.stop)
    async def stop(self):
        self._ucp_listener.close()
        # close all channels
        await asyncio.gather(
            *(channel.close() for channel in self._channels if not channel.closed)
        )
        self._channels.clear()
        self._ucp_listener = None
        self._closed.set()

    @property
    @implements(Server.stopped)
    def stopped(self) -> bool:
        return self._ucp_listener is None


@register_client
class UCXClient(Client):
    __slots__ = ()

    scheme = UCXServer.scheme
    channel: UCXChannel

    @classmethod
    def parse_config(cls, config: dict) -> dict:
        return config

    @staticmethod
    @implements(Client.connect)
    async def connect(
        dest_address: str, local_address: str | None = None, **kwargs
    ) -> "Client":
        prefix = f"{UCXClient.scheme}://"
        if dest_address.startswith(prefix):
            dest_address = dest_address[len(prefix) :]
        host, port_str = dest_address.rsplit(":", 1)
        port = int(port_str)
        kwargs = kwargs.copy()
        ucx_config = kwargs.pop("config", dict()).get("ucx", dict())
        UCXInitializer.init(ucx_config)

        try:
            ucp_endpoint = await ucp.create_endpoint(host, port)
        except ucp.exceptions.UCXError as e:  # pragma: no cover
            raise ChannelClosed(
                f"Connection closed before handshake completed, "
                f"local address: {local_address}, dest address: {dest_address}"
            ) from e
        channel = UCXChannel(
            ucp_endpoint, local_address=local_address, dest_address=dest_address
        )
        return UCXClient(local_address, dest_address, channel)

    async def send_buffers(self, buffers: list, meta: _MessageBase):
        return await self.channel.send_buffers(buffers, meta)
