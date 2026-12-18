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
"""CPU-only test doubles for the NCCL data path, ID exchange and sessions.

Nothing in this module imports CuPy or NCCL.  It is used by
``test_nccl_mock.py`` so that the full NCCL process-group logic (validation,
pointer arithmetic, stream/device handling, grouping, ID exchange, lifecycle)
can run on a machine without CuPy/NCCL (e.g. native Windows).

Components
----------
* :class:`Recorder` — ordered event log (adapter/NCCL calls, aux CUDA ops).
* :func:`make_fake_cupy` — duck-typed fake ``cupy`` module: device arrays,
  ``cuda.Stream`` (with ``Stream.null``), ``cuda.Device``, ``cuda.runtime``.
  ``concatenate``/``empty``/``zeros`` deliberately raise so accidental
  allocations are caught.
* :func:`make_fake_nccl` — fake ``cupy.cuda.nccl`` module with
  ``NcclCommunicator``, ``get_unique_id``, ``groupStart``/``groupEnd`` and
  configurable capabilities (native alltoall, abort/destroy, grouping).
* :class:`RecordingAdapter` — duck-typed replacement for
  ``NCCLCommunicatorAdapter`` recording every data-path call and supporting
  configurable failure injection.
* :class:`FakeStore` / :class:`NativeBytesFakeStore` — in-memory stand-ins for
  the host TCPStore (``set``/``get``/``wait``, baseline 1-char-str codec).
* :class:`RecordingStore` — proxy around a real TCPStore recording store keys.
"""
from __future__ import annotations

import datetime
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.events: List[Dict[str, Any]] = []
        self.current_device: Optional[int] = None
        self.memcpy_calls: List[Dict[str, Any]] = []

    def add(self, kind: str, **kwargs: Any) -> Dict[str, Any]:
        event = {"kind": kind, **kwargs}
        self.events.append(event)
        return event

    def kinds(self) -> List[str]:
        return [e["kind"] for e in self.events]

    def of(self, kind: str) -> List[Dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]

    def clear(self) -> None:
        self.events.clear()
        self.memcpy_calls.clear()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Recorder({self.kinds()})"


# ---------------------------------------------------------------------------
# Fake CuPy
# ---------------------------------------------------------------------------
class FakeCupyArray:
    """Duck-typed CUDA array accepted by ``utils.resolve_buffer``.

    The buffer has an integer ``ptr``; no real memory is allocated.  Data
    movement is verified through pointer arithmetic in the mocks and through
    real CuPy arrays in the GPU tests.
    """

    def __init__(
        self,
        shape: Any,
        dtype: Any = np.float32,
        *,
        ptr: int = 0,
        device_id: int = 0,
        writeable: bool = True,
        c_contiguous: bool = True,
        strides: Optional[tuple] = None,
    ):
        if isinstance(shape, (int, np.integer)):
            shape = (int(shape),)
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self.itemsize = self.dtype.itemsize
        self.size = int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1
        self.nbytes = self.size * self.itemsize
        self.ndim = len(self.shape)
        self.ptr = int(ptr)
        self.device = SimpleNamespace(id=int(device_id), device_id=int(device_id))
        self.data = SimpleNamespace(ptr=self.ptr)
        self.flags = SimpleNamespace(
            c_contiguous=bool(c_contiguous), writeable=bool(writeable)
        )
        if strides is None:
            if c_contiguous:
                acc = self.itemsize
                rev = []
                for dim in reversed(self.shape):
                    rev.append(acc)
                    acc *= max(dim, 1)
                strides = tuple(reversed(rev))
            else:
                strides = tuple(self.itemsize * (2 ** i) for i in range(len(self.shape)))
        self.strides = tuple(int(s) for s in strides)
        self.__cuda_array_interface__ = {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.ptr, not bool(writeable)),
            "version": 3,
            "strides": None if c_contiguous else self.strides,
        }

    def __getitem__(self, item: Any) -> "FakeCupyArray":
        if isinstance(item, (int, np.integer)):
            if not self.shape:
                raise IndexError("scalar fake array is not subscriptable")
            chunk = self.size // max(self.shape[0], 1)
            return FakeCupyArray(
                self.shape[1:],
                self.dtype,
                ptr=self.ptr + int(item) * chunk * self.itemsize,
                device_id=self.device.id,
                writeable=self.flags.writeable,
                c_contiguous=self.flags.c_contiguous,
            )
        raise TypeError("FakeCupyArray only supports integer indexing")

    def __repr__(self) -> str:
        return (
            f"FakeCupyArray(shape={self.shape}, dtype={self.dtype}, ptr=0x{self.ptr:x}, "
            f"device={self.device.id})"
        )


def make_fake_cupy(
    recorder: Recorder,
    *,
    device_id: int = 0,
    events_complete: bool = True,
    event_query_raises: bool = False,
    events_available: bool = True,
):
    """Build a fake ``cupy`` module recording aux CUDA operations."""
    cuda = SimpleNamespace()

    class Device:
        def __init__(self, device_id: int = 0):
            self.id = int(device_id)
            self._prev: Optional[int] = None

        def use(self) -> None:
            recorder.current_device = self.id

        def __enter__(self):
            self._prev = recorder.current_device
            recorder.current_device = self.id
            recorder.add("device_enter", device=self.id)
            return self

        def __exit__(self, exc_type, exc, tb):
            recorder.current_device = self._prev
            recorder.add("device_exit", device=self.id)
            return False

    class Stream:
        null: "Stream"

        def __init__(
            self,
            ptr: int = 0,
            device_id: int = 0,
            non_blocking: bool = False,
            ptds: bool = False,
        ):
            self.ptr = int(ptr)
            self.device_id = int(device_id)
            self.device = SimpleNamespace(id=int(device_id))
            self.non_blocking = bool(non_blocking)
            self.sync_calls = 0

        def synchronize(self) -> None:
            self.sync_calls += 1
            recorder.add("stream_synchronize", ptr=self.ptr)

        def __repr__(self) -> str:
            return f"FakeStream(ptr=0x{self.ptr:x}, device={self.device_id})"

    # CuPy reports device_id == -1 for the null stream / PTDS (device
    # independent, follows the current device).
    Stream.null = Stream(ptr=0, device_id=-1)
    cuda.Stream = Stream
    cuda.Device = Device

    if events_available:

        class Event:
            """CuPy 14.3-style event: completion is queried through ``done``."""

            def __init__(self):
                self._done = False
                self.recorded_streams: List[Any] = []

            def record(self, stream=None):
                self.recorded_streams.append(stream)
                recorder.add(
                    "event_record",
                    stream=getattr(stream, "ptr", None),
                    device=recorder.current_device,
                )
                self._done = bool(events_complete)

            @property
            def done(self):
                if event_query_raises:
                    raise RuntimeError("simulated CUDA event query failure")
                return self._done

        cuda.Event = Event

    class Runtime:
        memcpyHostToHost = 0
        memcpyHostToDevice = 1
        memcpyDeviceToHost = 2
        memcpyDeviceToDevice = 3
        memcpyDefault = 4

        def memcpyAsync(self, dst, src, size, kind=3, stream=0):
            call = {
                "kind": "memcpy_async",
                "dst": int(dst),
                "src": int(src),
                "nbytes": int(size),
                "copy_kind": int(kind),
                "stream": int(stream),
                "device": recorder.current_device,
            }
            recorder.memcpy_calls.append(call)
            recorder.events.append(call)
            return None

        def deviceSynchronize(self):  # pragma: no cover - must never be called
            recorder.add("device_synchronize")
            raise AssertionError(
                "cupy.cuda.runtime.deviceSynchronize must not be called on the hot path"
            )

    cuda.runtime = Runtime()
    cuda.nccl = None

    def forbidden(name):
        def _raise(*args, **kwargs):
            recorder.add(f"forbidden:{name}")
            raise AssertionError(
                f"cupy.{name} must not be called by the NCCL data path "
                f"(no P x N temporary allocation / concatenation)"
            )

        return _raise

    module = SimpleNamespace(
        cuda=cuda,
        ndarray=FakeCupyArray,
        concatenate=forbidden("concatenate"),
        empty=forbidden("empty"),
        zeros=forbidden("zeros"),
        empty_like=forbidden("empty_like"),
        zeros_like=forbidden("zeros_like"),
        array=forbidden("array"),
    )
    module._recorder = recorder
    return module


# ---------------------------------------------------------------------------
# Fake NCCL module (used by the real NCCLCommunicatorAdapter)
# ---------------------------------------------------------------------------
def default_uid(seed: int = 0) -> bytes:
    """Deterministic 128-byte unique ID containing high (negative) and zero bytes."""
    head = bytearray(((i * 37 + 11 * seed) % 256) for i in range(24))
    head[0] = 0x80 | (seed % 128)  # >= 128 -> negative as a signed byte
    head[1] = 0xFF
    head[2] = 0x00
    return bytes(head) + bytes(128 - len(head))


def make_fake_nccl(
    recorder: Recorder,
    *,
    seed: int = 0,
    native_alltoall: bool = False,
    group: bool = True,
    abort: bool = True,
    destroy: bool = True,
    uid_text: str = "bytes",
    comm_doc: str = "NcclCommunicator(int ndev, bytes commId, int rank)",
):
    """Build a fake ``cupy.cuda.nccl`` module recording raw communicator calls."""
    state = {"uid_calls": 0}

    class Comm:
        __doc__ = comm_doc

        def __init__(self, ndev, comm_id, rank):
            self.ndev = int(ndev)
            self.comm_id = comm_id
            self.rank = int(rank)
            recorder.add("nccl_init", ndev=int(ndev), comm_id=comm_id, rank=int(rank))

        def _rec(self, name, *args):
            recorder.add(f"nccl.{name}", args=args)

        def allReduce(self, *args):
            self._rec("allReduce", *args)

        def reduce(self, *args):
            self._rec("reduce", *args)

        def broadcast(self, *args):
            self._rec("broadcast", *args)

        def bcast(self, *args):
            self._rec("bcast", *args)

        def allGather(self, *args):
            self._rec("allGather", *args)

        def reduceScatter(self, *args):
            self._rec("reduceScatter", *args)

        def send(self, *args):
            self._rec("send", *args)

        def recv(self, *args):
            self._rec("recv", *args)

    if native_alltoall:
        def allToAll(self, *args):
            self._rec("allToAll", *args)

        Comm.allToAll = allToAll
    if abort:
        def _abort(self):
            self._rec("abort")

        Comm.abort = _abort
    else:
        Comm.abort = None
    if destroy:
        def _destroy(self):
            self._rec("destroy")

        Comm.destroy = _destroy
    else:
        Comm.destroy = None

    def get_unique_id():
        state["uid_calls"] += 1
        value = default_uid(seed * 100 + state["uid_calls"])
        recorder.add("nccl.get_unique_id", uid=value)
        return value

    if uid_text == "bytes":
        get_unique_id.__doc__ = "Fetch the NCCL unique ID as a Python bytes object."
    else:
        get_unique_id.__doc__ = "Fetch the NCCL unique ID as a tuple of integers."

    module = SimpleNamespace(
        available=True,
        NCCL_INT8=0,
        NCCL_UINT8=1,
        NCCL_INT32=2,
        NCCL_UINT32=3,
        NCCL_INT64=4,
        NCCL_UINT64=5,
        NCCL_FLOAT16=6,
        NCCL_FLOAT32=7,
        NCCL_FLOAT64=8,
        NCCL_SUM=0,
        NCCL_PROD=1,
        NCCL_MAX=2,
        NCCL_MIN=3,
        NcclCommunicator=Comm,
        NcclError=RuntimeError,
        get_unique_id=get_unique_id,
        get_version=lambda: 23207,
        get_build_version=lambda: 23007,
    )
    if group:
        def groupStart():
            recorder.add("nccl.groupStart")

        def groupEnd():
            recorder.add("nccl.groupEnd")

        module.groupStart = groupStart
        module.groupEnd = groupEnd
    return module


# ---------------------------------------------------------------------------
# Recording adapter (duck-typed NCCLCommunicatorAdapter)
# ---------------------------------------------------------------------------
class RecordingAdapter:
    """Records every data-path call; supports failure injection.

    ``fail_on`` maps an adapter method name to ``(call_number, exception)``;
    the configured exception is raised on that 1-based call.
    """

    def __init__(
        self,
        *,
        size,
        rank,
        comm_id,
        cupy_module=None,
        nccl_module=None,
        recorder: Optional[Recorder] = None,
        supports_group: bool = True,
        supports_native_alltoall: bool = False,
        supports_abort: bool = True,
        supports_destroy: bool = True,
        fail_on: Optional[Dict[str, Any]] = None,
        init_error: Optional[BaseException] = None,
    ):
        self.init = {
            "size": int(size),
            "rank": int(rank),
            "comm_id": bytes(comm_id),
        }
        self.size = int(size)
        self.rank = int(rank)
        self.comm_id = bytes(comm_id)
        self.recorder = recorder if recorder is not None else Recorder()
        self.supports_group = bool(supports_group)
        self.supports_native_alltoall = bool(supports_native_alltoall)
        self.supports_abort = bool(supports_abort)
        self.supports_destroy = bool(supports_destroy)
        self.fail_on = dict(fail_on or {})
        self._counts: Dict[str, int] = {}
        self.abort_calls = 0
        self.close_calls = 0
        self.group_start_calls = 0
        self.group_end_calls = 0
        self.closed = False
        self.aborted = False
        if init_error is not None:
            raise init_error

    def _enter(self, method: str, **fields: Any) -> None:
        n = self._counts.get(method, 0) + 1
        self._counts[method] = n
        spec = self.fail_on.get(method)
        if spec is not None:
            at, exc = spec
            if n == at:
                raise exc
        self.recorder.add(method, **fields)

    def group_start(self):
        self.group_start_calls += 1
        self._enter("group_start")

    def group_end(self):
        self.group_end_calls += 1
        self._enter("group_end")

    def all_reduce(self, send_ptr, recv_ptr, count, dtype, op, stream_ptr):
        self._enter(
            "all_reduce",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            op=op,
            stream_ptr=int(stream_ptr),
        )

    def reduce(self, send_ptr, recv_ptr, count, dtype, op, root, stream_ptr):
        self._enter(
            "reduce",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            op=op,
            root=int(root),
            stream_ptr=int(stream_ptr),
        )

    def broadcast(self, send_ptr, recv_ptr, count, dtype, root, stream_ptr):
        self._enter(
            "broadcast",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            root=int(root),
            stream_ptr=int(stream_ptr),
        )

    def all_gather(self, send_ptr, recv_ptr, count, dtype, stream_ptr):
        self._enter(
            "all_gather",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            stream_ptr=int(stream_ptr),
        )

    def reduce_scatter(self, send_ptr, recv_ptr, count, dtype, op, stream_ptr):
        self._enter(
            "reduce_scatter",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            op=op,
            stream_ptr=int(stream_ptr),
        )

    def send(self, ptr, count, dtype, peer, stream_ptr):
        self._enter(
            "send",
            ptr=int(ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            peer=int(peer),
            stream_ptr=int(stream_ptr),
        )

    def recv(self, ptr, count, dtype, peer, stream_ptr):
        self._enter(
            "recv",
            ptr=int(ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            peer=int(peer),
            stream_ptr=int(stream_ptr),
        )

    def all_to_all(self, send_ptr, recv_ptr, count, dtype, stream_ptr):
        if not self.supports_native_alltoall:
            raise NotImplementedError("fake adapter has no native alltoall")
        self._enter(
            "all_to_all",
            send_ptr=int(send_ptr),
            recv_ptr=int(recv_ptr),
            count=int(count),
            dtype=np.dtype(dtype),
            stream_ptr=int(stream_ptr),
        )

    def abort(self):
        self.abort_calls += 1
        self.aborted = True
        self._enter("abort")
        return True

    def close(self):
        if self.closed:
            return
        self.close_calls += 1
        self.closed = True
        self._enter("close")


def make_adapter_factory(recorder: Recorder, **options: Any) -> Callable[..., RecordingAdapter]:
    """Return an ``adapter_factory`` closure recording into ``recorder``."""

    def factory(**kwargs: Any) -> RecordingAdapter:
        return RecordingAdapter(recorder=recorder, **kwargs, **options)

    factory.adapters = []  # type: ignore[attr-defined]

    def recording_factory(**kwargs: Any) -> RecordingAdapter:
        adapter = RecordingAdapter(recorder=recorder, **kwargs, **options)
        factory.adapters.append(adapter)  # type: ignore[attr-defined]
        return adapter

    recording_factory.adapters = factory.adapters  # type: ignore[attr-defined]
    return recording_factory


# ---------------------------------------------------------------------------
# In-memory host stores
# ---------------------------------------------------------------------------
def _normalise_store_value(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("latin1")
    out = bytearray()
    for item in value:
        if isinstance(item, str):
            if len(item) != 1:
                raise TypeError(f"expected 1-char str, got {item!r}")
            out.append(ord(item))
        else:
            out.append(int(item) & 0xFF)
    return bytes(out)


class FakeStore:
    """In-memory host store mimicking the **baseline** 08f5771 binding.

    ``set`` accepts a sequence of 1-char strings, ``get`` returns one, and
    ``wait`` accepts a ``datetime.timedelta`` timeout.
    """

    def __init__(self, initial: Optional[Dict[str, Any]] = None):
        self._data: Dict[str, bytes] = {}
        if initial:
            for k, v in initial.items():
                self._data[k] = _normalise_store_value(v)
        self._cv = threading.Condition()
        self.set_calls: List[tuple] = []
        self.get_calls: List[str] = []
        self.wait_calls: List[tuple] = []

    def set(self, key, value):
        payload = _normalise_store_value(value)
        with self._cv:
            self._data[key] = payload
            self.set_calls.append((key, payload))
            self._cv.notify_all()

    def get(self, key):
        self.get_calls.append(key)
        with self._cv:
            if key not in self._data:
                raise KeyError(key)
            return [chr(b) for b in self._data[key]]

    def wait(self, keys, timeout=None):
        seconds = None
        if timeout is not None:
            if isinstance(timeout, datetime.timedelta):
                seconds = timeout.total_seconds()
            else:
                seconds = float(timeout) / 1000.0
        self.wait_calls.append((list(keys), seconds))
        deadline = None if seconds is None else time.monotonic() + seconds
        with self._cv:
            while not all(k in self._data for k in keys):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RuntimeError(f"timed out waiting for store keys {list(keys)}")
                self._cv.wait(remaining if remaining is not None else 0.05)

    @property
    def data(self) -> Dict[str, bytes]:
        with self._cv:
            return dict(self._data)

    def check(self, keys, timeout_ms=None):
        with self._cv:
            return all(k in self._data for k in keys)

    def compare_set(self, key, expected, desired, timeout_ms=None):
        expected = bytes(expected)
        desired = bytes(desired)
        with self._cv:
            current = self._data.get(key)
            if current == expected:
                self._data[key] = desired
                self.set_calls.append((key, desired))
                self._cv.notify_all()
                return desired
            return current if current is not None else b""

    def delete_key(self, key):
        with self._cv:
            existed = self._data.pop(key, None) is not None
            if existed:
                self._cv.notify_all()
            return existed

    def delete_prefix(self, prefix):
        with self._cv:
            keys = [k for k in self._data if k.startswith(prefix)]
            for key in keys:
                del self._data[key]
            if keys:
                self._cv.notify_all()
            return len(keys)


class NativeBytesFakeStore(FakeStore):
    """Fake store exposing the branch-A native ``set_bytes``/``get_bytes`` API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_set_calls: List[tuple] = []
        self.native_get_calls: List[str] = []

    def set_bytes(self, key, payload, timeout_ms=None):
        payload = bytes(payload)
        with self._cv:
            self._data[key] = payload
            self.set_calls.append((key, payload))
            self.native_set_calls.append((key, payload))
            self._cv.notify_all()

    def get_bytes(self, key, timeout_ms=None):
        self.native_get_calls.append(key)
        with self._cv:
            if key not in self._data:
                raise KeyError(key)
            return self._data[key]


class RecordingStore:
    """Proxy around a real TCPStore recording which rank used which key."""

    def __init__(self, store):
        self._store = store
        self.set_calls: List[tuple] = []
        self.get_calls: List[str] = []
        self.wait_calls: List[tuple] = []
        self.check_calls: List[list] = []
        self.compare_set_calls: List[tuple] = []
        # Only expose the branch-A native bytes API when the wrapped store has
        # it, so the baseline shim path is exercised on 08f5771 bindings.
        if hasattr(store, "set_bytes"):
            def _set_bytes(key, payload, timeout_ms=None):
                if timeout_ms is not None:
                    try:
                        result = store.set_bytes(key, payload, timeout_ms)
                    except TypeError:
                        result = store.set_bytes(key, payload)
                else:
                    result = store.set_bytes(key, payload)
                self.set_calls.append((key, bytes(payload)))
                return result

            self.set_bytes = _set_bytes  # type: ignore[attr-defined]
        if hasattr(store, "get_bytes"):
            def _get_bytes(key, timeout_ms=None):
                self.get_calls.append(key)
                if timeout_ms is not None:
                    return store.get_bytes(key, timeout_ms)
                return store.get_bytes(key)

            self.get_bytes = _get_bytes  # type: ignore[attr-defined]
        if hasattr(store, "check"):
            def _check(keys, timeout_ms=None):
                self.check_calls.append(list(keys))
                if timeout_ms is not None:
                    return store.check(list(keys), timeout_ms)
                return store.check(list(keys))

            self.check = _check  # type: ignore[attr-defined]
        if hasattr(store, "compare_set"):
            def _compare_set(key, expected, desired, timeout_ms=None):
                if timeout_ms is not None:
                    try:
                        result = store.compare_set(
                            key, expected, desired, timeout_ms
                        )
                    except TypeError:
                        result = store.compare_set(key, expected, desired)
                else:
                    result = store.compare_set(key, expected, desired)
                self.compare_set_calls.append(
                    (key, bytes(expected), bytes(desired))
                )
                return result

            self.compare_set = _compare_set  # type: ignore[attr-defined]

    def __getattr__(self, name):
        return getattr(self._store, name)

    def _norm(self, value):
        return _normalise_store_value(value)

    def set(self, key, value):
        payload = self._norm(value)
        self.set_calls.append((key, payload))
        return self._store.set(key, value)

    def get(self, key):
        self.get_calls.append(key)
        return self._store.get(key)

    def wait(self, keys, timeout=None):
        self.wait_calls.append((list(keys), timeout))
        if timeout is None:
            return self._store.wait(list(keys))
        return self._store.wait(list(keys), timeout)

# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------
def free_tcp_port() -> int:
    """Return a currently-free localhost TCP port (best effort)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
