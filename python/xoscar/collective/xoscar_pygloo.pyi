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
"""Type stubs for the low-level Gloo bindings (``xoscar_pygloo``).

Conventions for every collective below:

* Buffer arguments are raw integer addresses (e.g. ``ndarray.ctypes.data``),
  not Python objects. The caller must keep the buffers and the context alive
  for the whole call and is responsible for their capacity: the binding only
  sees pointers and cannot infer allocation sizes, strides or dtypes.
* ``size`` is always an **element count**, never a byte count. The dtype is
  passed separately as a :class:`GlooDataType_t` and must match the buffer
  element size. Every supported dtype (int8, uint8, int32, uint32, int64,
  uint64, float16, float32, float64) is accepted by all collectives.
* ``root`` and ``peer`` are **group-local** ranks (``0 .. context.size - 1``).
* ``tag`` is a Gloo-only collective tag (``uint32``). Concurrent operations on
  the same context must use distinct tags; send/recv share their own slot
  namespace.
* Blocking collectives (allreduce, allgather, allgatherv, reduce, scatter,
  gather, broadcast, all_to_all, barrier and reduce_scatter on Linux) as well
  as send/recv release the GIL while they wait. All arguments are converted to
  C++ before the GIL is released and no Python object is touched in the
  released region.
* Invalid metadata (bad root/peer, wrong counts, overflow, null context,
  unknown datatype) raises ``ValueError`` / ``OverflowError`` / ``TypeError``
  before entering Gloo; Gloo runtime failures raise ``RuntimeError``.
  ``ReduceOp.BAND`` / ``BOR`` / ``BXOR`` are only valid for integral dtypes;
  ``ReduceOp.UNUSED`` is never valid.
* Zero-length calls (all-zero size / counts) are validated and return as a
  local no-op. Every rank must make the same zero-length decision.
* ``reduce_scatter`` is only available on Linux (Gloo's
  ``ReduceScatterHalvingDoubling`` is not built for the uv transport).
"""

import datetime
from ctypes import c_void_p
from enum import IntEnum
from typing import Callable, Dict, List, Optional, Sequence

import xoscar_pygloo

class ReduceOp(IntEnum):
    SUM = 0
    PRODUCT = 1
    MIN = 2
    MAX = 3
    BAND = 4
    BOR = 5
    BXOR = 6
    UNUSED = 7

class GlooDataType_t(IntEnum):
    glooInt8 = 0
    glooUint8 = 1
    glooInt32 = 2
    glooUint32 = 3
    glooInt64 = 4
    glooUint64 = 5
    glooFloat16 = 6
    glooFloat32 = 7
    glooFloat64 = 8

class AllreduceAlgorithm(IntEnum):
    """Gloo allreduce algorithm selector.

    ``UNSPECIFIED`` has value 0 and is treated by Gloo like ``RING``; it is
    not an adaptive/automatic choice. ``SUM`` is a legacy alias kept for
    compatibility and has the same value (0) as ``UNSPECIFIED``. Module-level
    ``SUM`` remains ``ReduceOp.SUM`` (this enum is not exported into the
    module namespace).
    """
    UNSPECIFIED = 0
    RING = 1
    BCUBE = 2
    SUM = 0

class Workspace:
    """Thread-safe scratch-space pool for Gloo collectives.

    Buffers are leased per call, reused by capacity (best fit), never
    zero-initialized, and retained after release only while within
    ``max_retain_bytes`` (default 64 MiB) and ``max_buffers`` (default 4).
    """
    def __init__(
        self,
        max_retain_bytes: int = 64 * 1024 * 1024,
        max_buffers: int = 4,
    ) -> None: ...
    @property
    def max_retain_bytes(self) -> int: ...
    @property
    def max_buffers(self) -> int: ...
    def clear(self) -> None:
        """Release all currently free (unleased) buffers; counters are kept."""
    def stats(self) -> Dict[str, int]:
        """Counter snapshot: ``allocs``, ``reuses``, ``releases``,
        ``retained_bytes`` (currently owned buffers, leased + free),
        ``peak_retained_bytes``, ``peak_allocated_bytes`` (high-water mark of
        simultaneously leased bytes) and ``buffers`` (currently retained)."""

def transport_tcp_available() -> bool: ...
def transport_uv_available() -> bool: ...

class Context:
    rank: Optional[int] = None
    size: Optional[int] = None
    base: Optional[int] = 2
    def getDevice(self) -> int: ...
    def createUnboundBuffer(self, ptr: c_void_p, size: int): ...
    def nextSlot(self, numToSkip: int) -> int: ...
    def closeConnections(self) -> None: ...
    def setTimeout(self, timeout: datetime.timedelta) -> None: ...
    def getTimeout(self) -> datetime.timedelta: ...

def allreduce(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    reduceop: Optional[ReduceOp] = ReduceOp.SUM,
    algorithm: Optional[AllreduceAlgorithm] = AllreduceAlgorithm.RING,
    tag: int = 0,
) -> None:
    """All-reduce ``size`` elements from ``sendbuf`` into ``recvbuf``.

    ``BAND``/``BOR``/``BXOR`` are supported for integral dtypes only.
    Releases the GIL while waiting.
    """

def allgather(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    tag: Optional[int] = 0,
) -> None:
    """Equal-count allgather: each rank sends ``size`` elements and receives
    ``context.size * size`` elements in group-rank order. GIL released."""

def all_to_all(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    tag: Optional[int] = 0,
) -> None:
    """All-to-all exchange of ``size`` elements; ``size`` must be divisible by
    ``context.size``. GIL released."""

def allgatherv(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    tag: Optional[int] = 0,
    counts: Optional[Sequence[int]] = None,
) -> None:
    """Allgather with optional unequal per-rank counts.

    * ``counts is None``: legacy equal-count mode. ``size`` is the element
      count sent by each rank; ``recvbuf`` receives ``size * context.size``
      elements in group-rank order.
    * ``counts`` given: must have exactly ``context.size`` non-negative
      entries. ``size`` is the **local send element count** and must equal
      ``counts[context.rank]``; ``recvbuf`` receives ``sum(counts)`` elements
      in group-rank order. Counts must be identical and ``size`` consistent
      on every rank.

    Zero total count is a validated no-op. GIL released.
    """

def reduce(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    reduceop: Optional[ReduceOp] = ReduceOp.SUM,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    workspace: Optional[Workspace] = None,
) -> None:
    """Reduce ``size`` elements to the group-local ``root`` rank.

    Only the root writes ``recvbuf``; non-root ranks never modify their
    ``recvbuf`` (it may be a dummy). Non-root scratch space is leased from
    ``workspace`` when given (capacity reused across calls) and otherwise a
    temporary array is allocated with automatic storage duration. The
    temporary is released on every exit path, including exceptions. GIL
    released.
    """

def scatter(
    context: Optional[Context] = None,
    sendbuf: Optional[Sequence[int]] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
) -> None:
    """Scatter one slice to each rank.

    ``size`` is the number of elements **per slice** (and the length of
    ``recvbuf``) on every rank. On the root rank ``sendbuf`` must be a list of
    exactly ``context.size`` pointers, one per group rank, each to ``size``
    elements; each slice is sent in its entirety to the matching rank. On
    non-root ranks ``sendbuf`` is ignored and may be empty or ``None``.
    GIL released.
    """

def gather(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
) -> None:
    """Gather ``size`` elements from every rank to the group-local ``root``;
    the root's ``recvbuf`` receives ``context.size * size`` elements in
    group-rank order. Non-root output buffers are not touched. GIL released."""

def send(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    peer: Optional[int] = None,
    tag: Optional[int] = 0,
) -> None:
    """Blocking point-to-point send to a group-local ``peer``. GIL released."""

def recv(
    context: Optional[Context] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    peer: Optional[int] = None,
    tag: Optional[int] = 0,
) -> None:
    """Blocking point-to-point receive from a group-local ``peer``. GIL
    released."""

def broadcast(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    datatype: Optional[GlooDataType_t] = None,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
) -> None:
    """Broadcast ``size`` elements from the group-local ``root`` to all ranks.

    All ranks pass the same ``size``; ``recvbuf`` receives the data. Only the
    root reads ``sendbuf``; a null (0) root ``sendbuf`` means broadcast in
    place from ``recvbuf``. GIL released.
    """

def reduce_scatter(
    context: Optional[Context] = None,
    sendbuf: Optional[int] = None,
    recvbuf: Optional[int] = None,
    size: Optional[int] = None,
    recvElems: Optional[List[int]] = None,
    datatype: Optional[GlooDataType_t] = None,
    reduceop: Optional[ReduceOp] = ReduceOp.SUM,
    workspace: Optional[Workspace] = None,
    inplace: bool = False,
) -> None:
    """Linux-only reduce-scatter with per-rank output counts.

    ``recvElems`` has exactly ``context.size`` non-negative entries whose sum
    is ``size`` (the total number of input elements); ``size`` must not exceed
    ``INT_MAX``. ``recvbuf`` receives ``recvElems[rank]`` elements. Counts
    must be identical on all ranks.

    * ``inplace=False`` (default): ``sendbuf`` is never modified. The
      algorithm runs on a private copy leased from ``workspace`` (or a RAII
      temporary when no workspace is given) and only ``recvElems[rank]``
      result elements are copied to ``recvbuf``.
    * ``inplace=True``: ``recvbuf`` must equal
      ``sendbuf + sum(recvElems[:rank]) * itemsize`` (the rank's contiguous
      slice of ``sendbuf``; ctypes must be the same dtype). The algorithm runs
      directly on ``sendbuf`` without a full-size input copy or workspace
      lease; the whole ``sendbuf`` may be overwritten. Gloo packs the reduced
      chunk at the start of the working buffer, so when the slice is not at
      offset 0 the binding moves only ``recvElems[rank]`` elements into
      ``recvbuf`` (overlap-safe). Invalid slice relation raises ``ValueError``
      before any mutation.

    GIL released. Not defined on Windows/uv.
    """

def barrier(context: Optional[Context] = None, tag: Optional[int] = 0) -> None:
    """Block until every rank in the group reaches the barrier. GIL
    released."""

class rendezvous:
    class Store:
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> str: ...

    class TCPStoreOptions:
        port: int
        isServer: bool
        numWorkers: Optional[int]
        waitWorkers: bool
        timeout: datetime.timedelta
        multiTenant: bool

    class TCPStore:
        def __init__(
            self,
            host: str,
            opts: rendezvous.TCPStoreOptions = rendezvous.TCPStoreOptions(),
        ) -> None:
            """Create a TCP store (releases the GIL: the constructor may wait
            for workers)."""
        def set(self, key: str, value: bytes): ...  # legacy list-of-char payload
        def get(self, key: str) -> bytes: ...  # legacy list-of-char payload
        def set_bytes(self, key: str, value: bytes) -> None:
            """Store raw bytes (may contain zero / non-ASCII bytes); releases
            the GIL while writing."""
        def get_bytes(self, key: str) -> bytes:
            """Blocking read of raw bytes; releases the GIL while waiting."""
        def delete_key(self, key: str) -> bool:
            """Delete a key; returns whether it existed. Releases the GIL."""
        def wait(self, keys: List[str], timeout: Optional[datetime.timedelta] = None) -> None:
            """Block until all keys exist; optional timeout. Releases the GIL."""

    class FileStore(Store):
        def __init__(self, path: str) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> str: ...

    class HashStore(Store):
        def __init__(self) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> str: ...

    class PrefixStore(Store):
        def __init__(self, prefix: str, store: rendezvous.Store) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> str: ...

    class CustomStore(Store):
        def __init__(self, real_store_py_object: object) -> None: ...
        def delKeys(self, keys: List[str]) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> str: ...

    class Context(xoscar_pygloo.Context):
        def connectFullMesh(
            self,
            store: rendezvous.Store,
            dev: transport.Device,
            *,
            release_gil: bool = False,
        ) -> None:
            """Exchange addresses and connect every pair in the group.

            ``release_gil=True`` releases the GIL around the native call; it is
            only safe for purely native stores (TCPStore / PrefixStore over
            TCPStore). ``CustomStore`` calls back into Python from set/get/wait
            and must keep the default ``release_gil=False``. The Python
            session layer passes ``True`` for its native TCPStore.
            """

class transport:
    class uv:
        pass

    class tcp:
        class Device(transport.Device):
            def __init__(self, attr: transport.tcp.attr) -> None: ...

        class Context(xoscar_pygloo.Context):
            def __init__(
                self, device: transport.tcp.Device, rank: int, size: int
            ) -> None: ...

        class attr:
            hostname: str
            iface: str
            ai_family: int
            ai_socktype: int
            ai_protocol: int
            ai_addr: object
            ai_addrlen: int
            def __init__(self, string: Optional[str] = None) -> None: ...

        def CreateDevice(self, src: transport.tcp.attr) -> transport.Device: ...

    class Device:
        def __str__(self) -> str: ...
        def getPCIBusID(self) -> Callable[[], str]: ...
        def getInterfaceSpeed(self) -> int: ...
        def hasGPUDirect(self) -> bool: ...
        def createContext(self, rank: int, size: int): ...
