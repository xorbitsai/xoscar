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
* ``rendezvous.CustomStore`` callbacks (``set_tcp`` / ``get_tcp`` / ``wait`` /
  ``del_keys``) always run with the GIL held: every native entry point
  reacquires it before calling into Python, including when a ``CustomStore``
  is passed directly to ``connectFullMesh(..., release_gil=True)`` or wrapped
  in a ``PrefixStore``, and releases it again before returning to Gloo.
  Python exceptions propagate out of the native call. The ``CustomStore``
  destructor also drops its reference to the Python object under the GIL.
  Purely native stores never touch Python.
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
from typing import Callable, Dict, List, Optional, Sequence, Union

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
    ``SUM`` remains ``ReduceOp.SUM``. Only ``RING`` and ``BCUBE`` are also
    exported at module level.
    """

    UNSPECIFIED = 0
    RING = 1
    BCUBE = 2
    SUM = 0

SUM: ReduceOp
RING: AllreduceAlgorithm
BCUBE: AllreduceAlgorithm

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

# Pure arithmetic helpers describing Gloo reduce_scatter's 32-bit limits.
# They exist on every platform (the collective itself is Linux-only) so the
# boundary can be checked without allocating huge buffers. Both validate that
# ``element_size`` is an integer in ``[1, 8]`` (the widest supported Gloo
# dtype is 8 bytes) and raise ``ValueError`` otherwise.

def gloo_reduce_scatter_max_elements(element_size: int) -> int:
    """Largest element count accepted by Gloo reduce_scatter for a dtype of
    ``element_size`` bytes: ``INT_MAX // element_size``.

    Gloo's ``ReduceScatterHalvingDoubling`` stores ``count * sizeof(T)`` in a
    32-bit ``int``, so the byte count (``size * element_size``) must not
    exceed ``INT_MAX``; the element count itself is also a 32-bit ``int``.
    """

def gloo_reduce_scatter_validate_size(size: int, element_size: int) -> None:
    """Validate ``size`` elements of ``element_size`` bytes against Gloo
    reduce_scatter's limits.

    Raises ``ValueError`` when the element count exceeds ``INT_MAX`` or when
    ``size * element_size`` exceeds ``INT_MAX`` (or ``size`` is negative).
    Does not allocate or touch any buffer.
    """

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
    ``INT_MAX`` and, because the pinned Gloo algorithm stores
    ``count * sizeof(T)`` in a 32-bit ``int``, ``size * sent_dtype.itemsize``
    must not exceed ``INT_MAX`` either. Use
    ``gloo_reduce_scatter_max_elements(itemsize)`` for the largest accepted
    element count of a dtype (for example 536870911 for float32, not
    536870912). Both limits are checked natively, after the dtype is known and
    before any workspace is leased or any input buffer is read.
    ``recvbuf`` receives ``recvElems[rank]`` elements. Counts must be identical
    on all ranks.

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
        def get(self, key: str) -> List[str]: ...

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

        def set(
            self,
            key: str,
            value: Sequence[str],
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> None:
            """Legacy list-of-char payload helper (``Sequence[str]``, e.g.
            ``['a', 'b']``; bytes are rejected by this legacy path). Holds the
            GIL for the whole call (unlike ``set_bytes``). Use ``set_bytes``
            for raw bytes payloads.

            ``timeout_ms`` (int/float milliseconds or ``datetime.timedelta``)
            is ONE total deadline covering the activeOpLock_ wait, the full
            SET frame send and a final ``now < deadline`` check; ``None`` uses
            the bounded default ``min(store timeout, 1000 ms)``. A lock-wait
            expiry does not touch another thread's connection; a send deadline
            expiry or transport error drops the (possibly partial) connection
            and raises a non-timeout ``RuntimeError``."""

        def get(
            self,
            key: str,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> List[str]:
            """Legacy list-of-char payload read (returns one 1-char string per
            byte, e.g. ``get("k") == ["a", "b"]``; use ``get_bytes`` for raw
            bytes). Releases the GIL.

            Bounds (same contract as ``get_bytes``):

            * **Key appearance** — without ``timeout_ms`` the wait for the key
              uses the full store timeout (not capped at 1 s).
            * **Response receive** — without ``timeout_ms`` the GET receive is
              bounded by ``min(store timeout, 1000 ms)``.
            * **Whole-call total deadline** — an explicit ``timeout_ms``
              (int/float milliseconds or ``datetime.timedelta``) is ONE
              ``steady_clock`` deadline covering the activeOpLock_ wait, the
              key wait, GET send and every length-header/payload recv, with a
              final ``now < deadline`` check. No success is returned after the
              deadline; a segmented header/body response that overruns it
              fails. On deadline expiry / incomplete response the connection
              is reset and a non-timeout ``RuntimeError`` (no lowercase
              "timed out") is raised; later calls raise "connection is
              unavailable".
            """

        def set_bytes(
            self,
            key: str,
            value: bytes,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> None:
            """Store raw bytes (may contain zero / non-ASCII bytes); releases
            the GIL while writing.

            ``timeout_ms`` (int/float milliseconds or ``datetime.timedelta``)
            is ONE total deadline covering the activeOpLock_ wait, the full
            SET frame send and the final ``now < deadline`` check; ``None``
            uses the bounded default ``min(store timeout, 1000 ms)``. The wait
            is bounded even while another thread is in a long/infinite
            ``wait(keys)``: ``doWait`` releases the connection lock between
            complete CHECK polls. A lock-wait expiry never touches the other
            thread's connection; a send deadline expiry (the frame may be
            partial) or a transport error drops the dirty connection and
            raises a non-timeout ``RuntimeError`` (no lowercase "timed out").
            """

        def get_bytes(
            self,
            key: str,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> bytes:
            """Read raw bytes; releases the GIL while waiting.

            Three distinct bounds:

            * **Key appearance** — without ``timeout_ms`` the wait for the key
              uses the full store timeout (not capped at 1 s).
            * **Response receive** — without ``timeout_ms`` the GET receive is
              bounded by ``min(store timeout, 1000 ms)``.
            * **Whole-call total deadline** — an explicit ``timeout_ms``
              (int/float milliseconds or ``datetime.timedelta``) is ONE
              ``steady_clock`` deadline covering the activeOpLock_ wait, the
              key wait, GET send and every length-header/payload recv, with a
              final ``now < deadline`` check. No success is returned after the
              deadline; a segmented header/body response that overruns it
              fails. On deadline expiry / incomplete response the connection
              is reset and a non-timeout ``RuntimeError`` is raised (e.g.
              ``"TCPStore GET deadline exceeded after <N> ms; the connection
              was reset and must not be reused"``); a late response is never
                read by a later RPC and later calls raise "connection is
                unavailable".
            """

        def get_recovered(
            self,
            key: str,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> bytes:
            """Read-only recovery query for a decision record after an earlier
            RPC lost its response. Releases the GIL.

            Sends one plain GET on a **fresh** control connection to the same
            host/port/store session. It never reads the old (possibly dirty)
            main connection (so a late or partial old response can never be
            consumed), never replays a write, never calls ``waitForWorkers``,
            never increments ``init/`` and never re-registers a worker. The
            key is read verbatim after the store's normal ``/`` key prefix;
            to target the original session it must include the session nonce
            and attempt token. C++ does not parse the value: callers must
            validate nonce/token/join map exactly as for a normal read.

            ``timeout_ms`` (int/float milliseconds or ``datetime.timedelta``)
            is ONE total deadline covering the activeOpLock_ wait, the fresh
            connect, GET send, length-header/payload receive and the final
            ``now < deadline`` check; ``None`` uses the bounded default
            ``min(store timeout, 1000 ms)``. A missing key is retried on fresh
            connections until the deadline and then fails boundedly. On
            success the fresh clean connection replaces the main connection
            (so later reads/aborts work) and the raw bytes are returned. On
            any post-lock failure the fresh connection is closed and the
            store is left unusable; a lock-wait expiry does not touch another
            thread's connection. Errors are non-timeout ``RuntimeError`` (no
            lowercase "timed out").
            """

        def delete_key(
            self,
            key: str,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> bool:
            """Delete a key; returns whether it existed. Releases the GIL.

            ONE total deadline covers the activeOpLock_ wait, frame send,
            response receive and a final ``now < deadline`` check:
            ``timeout_ms`` (int/float ms or ``datetime.timedelta``) when given,
            otherwise the bounded default ``min(store timeout, 1000 ms)``. A
            stalled response/deadline expiry resets the connection and raises
            a non-timeout ``RuntimeError`` rather than blocking forever; a
            lock-wait expiry does not touch another thread's connection.
            """

        def delete_prefix(
            self,
            prefix: str,
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> int:
            """Delete every server-side data key whose store-prefixed name
            starts with ``prefix``; returns the number of keys removed.
            Releases the GIL.

            Uses the new server ``DELETE_PREFIX`` command, so it also removes
            Gloo rendezvous keys stored under an attempt prefix. Custom test
            servers that only implement the older opcodes do not understand
            it (they close the connection; this raises a non-timeout
            ``RuntimeError``) -- pruning should therefore only run against
            servers that implement it. ONE total deadline covers the
            activeOpLock_ wait, request send, count response and final
            ``now < deadline`` check: ``timeout_ms`` (int/float ms or
            ``datetime.timedelta``) when given, otherwise the bounded default
            ``min(store timeout, 1000 ms)``. Deadline/transport errors reset
            the connection and raise a non-timeout ``RuntimeError``.
            """

        def compare_set(
            self,
            key: str,
            expected: Union[bytes, bytearray, memoryview, Sequence[int]],
            desired: Union[bytes, bytearray, memoryview, Sequence[int]],
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> bytes:
            """Atomic compare-and-set on the server daemon (serialized across
            threads, processes and connections). Releases the GIL.

            Inputs accept bytes-like objects (``bytes``/``bytearray``/
            ``memoryview``, any buffer-protocol object, or an iterable of ints).
            If the current value equals ``expected``, ``desired`` is stored
            atomically and returned (the caller won); otherwise the value is
            left unchanged and the current value is returned. Decide "won" by
            ``result == desired`` (for a racing OPEN -> A/B protocol, the loser
            receives the winner's terminal value).

            On a **missing** key legacy server behavior applies: an empty
            ``expected`` creates the key with ``desired``; a non-empty
            ``expected`` does not create the key and returns ``expected``
            unchanged. The attempt protocol always races on an existing OPEN
            decision key (missing/malformed state is treated as an
            inconsistency, never as a win).

            ONE total deadline covers the activeOpLock_ wait, COMPARE_SET send,
            response receive and a final ``now < deadline`` check:
            ``timeout_ms`` (int/float ms or ``datetime.timedelta``) when given,
            otherwise the bounded default ``min(store timeout, 1000 ms)``. A
            lock-wait expiry does not touch another thread's connection; a
            stalled/partial response resets the connection and raises a
            non-timeout ``RuntimeError``.
            """

        def wait(
            self, keys: List[str], timeout: Optional[datetime.timedelta] = None
        ) -> None:
            """Block until all keys exist; optional timeout. Releases the GIL.

            Implemented as bounded CHECK polling: a timed-out wait leaves no
            pending server-side waiter or late STOP_WAITING response on the
            connection. Each CHECK response wait is itself bounded by the
            remaining deadline (at most 100 ms); a stalled response closes the
            dirty connection and is retried after reconnect while budget
            remains. ``timeout`` is ONE total deadline for the whole call
            including waiting for the activeOpLock_ (omitted => the store
            timeout). Raises ``RuntimeError`` whose message contains
            ``"timed out"`` on deadline expiry; transport/protocol errors raise
            a non-timeout ``RuntimeError``. Never returns success after the
            deadline. The activeOpLock_ is released after each complete CHECK
            request/response and before the between-poll sleep (never
            mid-frame), so same-store writers can interleave with a long or
            infinite wait.
            """

        def check(
            self,
            keys: List[str],
            timeout_ms: Optional[Union[float, datetime.timedelta]] = None,
        ) -> bool:
            """Bounded existence query: True iff every key exists.

            Sends one synchronous CHECK request that never registers a server
            waiter and releases the GIL. ``timeout_ms`` (int/float milliseconds
            or ``datetime.timedelta``) is ONE total deadline covering the
            activeOpLock_ wait, CHECK send, response receive and final
            verification; ``None`` uses the default total bound
            ``min(store timeout, 1000 ms)``. If the deadline expires (including
            while waiting for another thread's in-progress operation) or no
            response arrives in time, a non-timeout ``RuntimeError`` is raised
            (never a false ``False``/``True``, never a late ``True``); a
            response timeout resets the connection, while a lock-wait expiry
            does not touch the other thread's connection.
            """

    class FileStore(Store):
        def __init__(self, path: str) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> List[str]: ...

    class HashStore(Store):
        def __init__(self) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> List[str]: ...

    class PrefixStore(Store):
        def __init__(self, prefix: str, store: rendezvous.Store) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> List[str]: ...

    class CustomStore(Store):
        """Adapter that forwards native store operations to Python callbacks
        (``set_tcp`` / ``get_tcp`` / ``wait`` / ``del_keys``).

        Every callback is entered with the GIL held even when the native caller
        released it (``connectFullMesh(release_gil=True)``, directly or through
        a ``PrefixStore``). Python exceptions raised by a callback propagate
        out of the native call. Destruction of the adapter drops its reference
        to the wrapped Python object under the GIL.
        """

        def __init__(self, real_store_py_object: object) -> None: ...
        def delKeys(self, keys: List[str]) -> None: ...
        def set(self, key: str, data: List[str]) -> None: ...
        def get(self, key: str) -> List[str]: ...

    class Context(xoscar_pygloo.Context):
        def connectFullMesh(
            self,
            store: rendezvous.Store,
            dev: transport.Device,
            *,
            release_gil: bool = False,
        ) -> None:
            """Exchange addresses and connect every pair in the group.

            ``release_gil=True`` releases the GIL around the native call. It
            is safe for every store: purely native stores (TCPStore /
            PrefixStore over TCPStore) never touch Python, and ``CustomStore``
            (directly or wrapped in any number of ``PrefixStore`` layers)
            reacquires the GIL in each Python-callback entry point
            (set/get/wait/delKeys) and releases it before returning to native
            Gloo code. Its destructor also decrefs the Python object under the
            GIL. Python exceptions raised by a callback propagate out of this
            call. The Python session layer passes ``True`` for its native
            TCPStore.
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

class _SmallTcpV3:
    """Private Linux TCP mesh. Copies take bytes, reductions take elements.

    With eager=True each call makes a bounded nonblocking step. Keep the
    input and output alive and unmodified until completion (-1). A nonnegative
    result is a borrowed fd to monitor for readability. Yield on -3, and
    transfer to a worker on -2. Only the worker or a synchronous caller may
    use eager=False, which waits for completion.
    """

    def __init__(
        self,
        rank: int,
        size: int,
        store: rendezvous.Store,
        device: transport.Device,
        timeout: datetime.timedelta,
        /,
    ) -> None: ...
    def close(self) -> None: ...
    def resume(self, eager: bool, /) -> int: ...
    def broadcast(
        self, src: int, dst: int, nbytes: int, root: int, eager: bool, /
    ) -> int: ...
    def alltoall(self, src: int, dst: int, nbytes: int, eager: bool, /) -> int: ...
    def allreduce(
        self,
        src: int,
        dst: int,
        count: int,
        dtype: GlooDataType_t,
        op: ReduceOp,
        eager: bool,
        /,
    ) -> int: ...
    def reduce_scatter(
        self,
        src: int,
        dst: int,
        count: int,
        dtype: GlooDataType_t,
        op: ReduceOp,
        workspace: Optional[Workspace],
        eager: bool,
        /,
    ) -> int: ...
