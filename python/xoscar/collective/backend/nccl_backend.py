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
"""NCCL backend: unique-ID codec and a thin communicator adapter.

This module replaces the old ``TCPStore``/``XoscarNCCLBackend`` implementation
(which depended on ``cupyx.distributed`` private store modules and a Python
threading TCP store).  It has **no import-time CuPy/NCCL dependency**: importing
``xoscar.collective`` works when CuPy is absent and when CuPy is installed
without a working NCCL binding.  All CuPy/NCCL access happens lazily from
:class:`NCCLCommunicatorAdapter` or from
:func:`xoscar.collective.common.load_cupy_nccl`.

Unique-ID wire format
---------------------
NCCL's unique ID is an opaque 128-byte blob.  CuPy < 14 returned it as a tuple of
signed ints and expected the same on input; CuPy >= 14 returns ``bytes`` and
expects ``bytes``.  To be independent of that we always store the raw 128 bytes
in the host store (:func:`encode_nccl_id`) and decode both representations:
:func:`decode_nccl_id` returns the signed-int tuple ([-128, 127]), while
:class:`NCCLCommunicatorAdapter` chooses what the installed CuPy version wants.
No GPU round trip, no numpy/cupy array, no fixed 128 placeholder values and no
independent random counters are involved in the ID exchange.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np

from ...utils import lazy_import
from ..common import CollectiveReduceOp, nccl_dtype_map, nccl_reduce_op_map

logger = logging.getLogger(__name__)

#: NCCL unique IDs are always 128 bytes.
NCCL_ID_BYTES = 128

#: Backwards-compatible module attribute: ``None`` when CuPy is not installed
#: (resolved lazily via :func:`_resolve_cupy_module` when CuPy is present).
cupy = lazy_import("cupy")

_NATIVE_ALLTOALL_METHODS = ("allToAll", "alltoall", "all_to_all")


# ---------------------------------------------------------------------------
# Unique-ID codec
# ---------------------------------------------------------------------------
def _coerce_id_bytes(uid: Any, *, what: str = "NCCL unique ID") -> bytes:
    """Normalise a unique-ID-like value to exactly 128 raw bytes.

    Accepts ``bytes``/``bytearray``/``memoryview`` or any iterable of ints where
    each element may be a signed byte (-128..127, as returned by old CuPy) or an
    unsigned byte (0..255, as produced by e.g. ``list(bytes_obj)``).
    """
    if isinstance(uid, (bytes, bytearray, memoryview)):
        payload = bytes(uid)
    elif isinstance(uid, str):
        raise TypeError(
            f"{what} must be bytes-like or an iterable of ints, got str "
            f"(length {len(uid)}); pass the raw 128-byte unique ID instead"
        )
    else:
        try:
            items = list(uid)
        except TypeError:
            raise TypeError(
                f"{what} must be bytes-like or an iterable of ints, got "
                f"{type(uid).__name__}"
            ) from None
        out = bytearray()
        for i, value in enumerate(items):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{what} element {i} must be an int in [-128, 255], got "
                    f"{type(value).__name__} ({value!r})"
                )
            value = int(value)
            if not -128 <= value <= 255:
                raise ValueError(
                    f"{what} element {i} = {value} is out of range; expected a "
                    f"signed byte in [-128, 127] or an unsigned byte in [0, 255]"
                )
            out.append(value & 0xFF)
        payload = bytes(out)
    if len(payload) != NCCL_ID_BYTES:
        raise ValueError(
            f"{what} must be exactly {NCCL_ID_BYTES} bytes, got {len(payload)}"
        )
    return payload


def encode_nccl_id(uid: Union[bytes, bytearray, memoryview, Iterable[int]]) -> bytes:
    """Encode an NCCL unique ID (128 bytes / signed ints) into 128 raw bytes."""
    return _coerce_id_bytes(uid)


def decode_nccl_id(
    payload: Union[bytes, bytearray, memoryview, Iterable[int]]
) -> Tuple[int, ...]:
    """Decode a 128-byte NCCL unique-ID payload into signed ints in [-128, 127].

    This is the representation CuPy < 14 expected for ``NcclCommunicator``'s
    ``commId`` argument.  CuPy >= 14 expects the raw :func:`encode_nccl_id`
    bytes; :class:`NCCLCommunicatorAdapter` picks the right one at runtime.
    """
    raw = _coerce_id_bytes(payload, what="NCCL unique ID payload")
    return tuple(b - 256 if b >= 128 else b for b in raw)


# ---------------------------------------------------------------------------
# Lazy CuPy / NCCL resolution
# ---------------------------------------------------------------------------
def _resolve_cupy_module(cupy_module: Any = None, *, required: bool = True) -> Any:
    """Return the CuPy module to use (injected, module-level, or lazily imported)."""
    if cupy_module is not None:
        return cupy_module
    mod = cupy
    if mod is None:
        mod = lazy_import("cupy")
    if mod is None:
        if required:
            raise RuntimeError(
                "CuPy is required for the NCCL backend, but the 'cupy' package "
                "is not installed in this Python environment"
            )
        return None
    return mod


def _validate_nccl_module(nccl_module: Any) -> Any:
    if nccl_module is None:
        raise RuntimeError(
            "NCCL support is unavailable: CuPy has no 'cupy.cuda.nccl' binding"
        )
    if getattr(nccl_module, "available", True) is False:
        raise RuntimeError(
            "NCCL support is unavailable: 'cupy.cuda.nccl' reports available=False "
            "(CuPy was built without NCCL, or libnccl could not be loaded)"
        )
    for attr in ("NcclCommunicator", "get_unique_id"):
        if not hasattr(nccl_module, attr):
            raise RuntimeError(
                f"NCCL support is unavailable: the installed CuPy NCCL binding "
                f"does not expose {attr!r}; upgrade CuPy or install a CUDA/NCCL build"
            )
    return nccl_module


def _resolve_nccl_module(cupy_module: Any = None) -> Any:
    """Return the ``cupy.cuda.nccl`` module, raising a clear RuntimeError if absent."""
    mod = _resolve_cupy_module(cupy_module)
    try:
        nccl_mod = mod.cuda.nccl
    except AttributeError:
        nccl_mod = None
    if nccl_mod is None:
        try:
            from cupy.cuda import nccl as nccl_mod  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "NCCL support is unavailable: importing 'cupy.cuda.nccl' failed "
                f"({type(e).__name__}: {e})"
            ) from e
    return _validate_nccl_module(nccl_mod)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class NCCLCommunicatorAdapter:
    """Thin adapter around ``cupy.cuda.nccl.NcclCommunicator`` + module helpers.

    The adapter isolates version differences (unique-ID representation, method
    names, module-level ``groupStart``/``groupEnd``, optional ``abort`` /
    ``destroy``, optional native alltoall) from the process group data path.
    Dtype and reduce-op mapping is lazy: the adapter takes numpy dtypes and
    :class:`CollectiveReduceOp` values and maps them to NCCL integer constants
    through the *installed* NCCL module on first use.

    Parameters
    ----------
    size, rank:
        Group size and **group-local** rank for the communicator.
    comm_id:
        The NCCL unique ID, either 128 raw bytes (what the host store carries)
        or an iterable of signed/unsigned ints.
    cupy_module, nccl_module:
        Optional injected modules (tests / embedding).  Resolved lazily
        otherwise.
    communicator:
        Optional pre-built communicator object (tests); when given no
        ``NcclCommunicator`` is constructed.
    """

    def __init__(
        self,
        *,
        size: int,
        rank: int,
        comm_id: Any,
        cupy_module: Any = None,
        nccl_module: Any = None,
        communicator: Any = None,
    ):
        if (
            isinstance(size, bool)
            or not isinstance(size, (int, np.integer))
            or int(size) < 1
        ):
            raise ValueError(
                f"NCCL communicator size must be an int >= 1; got {size!r}"
            )
        if (
            isinstance(rank, bool)
            or not isinstance(rank, (int, np.integer))
            or not 0 <= int(rank) < int(size)
        ):
            raise ValueError(
                f"NCCL communicator rank must be an int in [0, {int(size)}); got {rank!r}"
            )
        self.size = int(size)
        self.rank = int(rank)

        if nccl_module is not None:
            nccl_module = _validate_nccl_module(nccl_module)
            cupy_mod = _resolve_cupy_module(cupy_module, required=False)
        else:
            cupy_mod = _resolve_cupy_module(cupy_module)
            nccl_module = _resolve_nccl_module(cupy_mod)
        self.cupy = cupy_mod
        self.nccl = nccl_module

        self._closed = False
        self._aborted = False
        self._dtype_map: Optional[Dict[type, int]] = None
        self._op_map: Optional[Dict[CollectiveReduceOp, int]] = None

        payload = _coerce_id_bytes(comm_id)
        if communicator is None:
            communicator = self._create_communicator(payload)
        self.comm = communicator
        self.comm_id: bytes = payload

        self._supports_group = callable(
            getattr(self.nccl, "groupStart", None)
        ) and callable(getattr(self.nccl, "groupEnd", None))
        self._native_alltoall_name = self._detect_native_alltoall()
        self._supports_abort = callable(getattr(self.comm, "abort", None))
        self._supports_destroy = callable(getattr(self.comm, "destroy", None))

    # -- construction ------------------------------------------------------
    def _preferred_id_arg(self, payload: bytes, uid_tuple: Tuple[int, ...]) -> Any:
        """Pick the unique-ID representation the installed CuPy expects.

        CuPy >= 14 documents ``get_unique_id()`` as returning bytes and
        ``NcclCommunicator`` as taking ``bytes commId``; older CuPy used a tuple
        of signed ints.  Detect from the binding's own docstrings, not from the
        NCCL version (the binding version may lag the library).
        """
        uid_doc = getattr(self.nccl.get_unique_id, "__doc__", None) or ""
        comm_doc = getattr(self.nccl.NcclCommunicator, "__doc__", None) or ""
        text = (uid_doc + "\n" + comm_doc).lower()
        if "bytes" in text:
            return payload
        return uid_tuple

    def _create_communicator(self, comm_id: Any) -> Any:
        ctor = getattr(self.nccl, "NcclCommunicator", None)
        if not callable(ctor):
            raise RuntimeError(
                "NCCL support is unavailable: the installed CuPy binding does not "
                "expose NcclCommunicator"
            )
        payload = _coerce_id_bytes(comm_id)
        uid_tuple = decode_nccl_id(payload)
        preferred = self._preferred_id_arg(payload, uid_tuple)
        fallback = uid_tuple if isinstance(preferred, (bytes, bytearray)) else payload
        try:
            return ctor(self.size, preferred, self.rank)
        except TypeError as first_error:
            # Some CuPy versions accept either representation only via a
            # signature we could not detect from the docstring.
            try:
                return ctor(self.size, fallback, self.rank)
            except TypeError:
                raise first_error

    def _detect_native_alltoall(self) -> Optional[str]:
        for name in _NATIVE_ALLTOALL_METHODS:
            if callable(getattr(self.comm, name, None)):
                return name
        return None

    # -- capabilities ------------------------------------------------------
    @property
    def supports_group(self) -> bool:
        return self._supports_group

    @property
    def supports_native_alltoall(self) -> bool:
        return self._native_alltoall_name is not None

    @property
    def supports_abort(self) -> bool:
        return self._supports_abort

    @property
    def supports_destroy(self) -> bool:
        return self._supports_destroy

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def closed(self) -> bool:
        return self._closed

    def capabilities(self) -> Dict[str, Any]:
        """Runtime capability probe (never inferred from the NCCL version alone)."""
        caps: Dict[str, Any] = {
            "native_alltoall": self.supports_native_alltoall,
            "native_alltoall_method": self._native_alltoall_name,
            "group": self._supports_group,
            "abort": self._supports_abort,
            "destroy": self._supports_destroy,
        }
        for key, getter in (
            ("nccl_version", "get_version"),
            ("nccl_build_version", "get_build_version"),
        ):
            fn = getattr(self.nccl, getter, None)
            if callable(fn):
                try:
                    caps[key] = int(fn())
                except Exception:  # pragma: no cover - broken binding
                    pass
        return caps

    # -- lazy mappings -----------------------------------------------------
    def _dtype_id(self, dtype: Any) -> int:
        if self._dtype_map is None:
            self._dtype_map = nccl_dtype_map(self.nccl)
        dt = np.dtype(dtype)
        value = self._dtype_map.get(dt.type)
        if value is None:
            raise TypeError(
                f"NCCL does not support dtype {dt}; supported dtypes: "
                f"{', '.join(np.dtype(t).name for t in self._dtype_map)}"
            )
        return value

    def _op_id(self, op: Any) -> int:
        if self._op_map is None:
            self._op_map = nccl_reduce_op_map(self.nccl)
        if not isinstance(op, CollectiveReduceOp):
            if isinstance(op, bool) or not isinstance(op, (int, np.integer)):
                raise TypeError(
                    f"invalid reduce operation {op!r}; expected a CollectiveReduceOp "
                    f"or its integer value"
                )
            try:
                op = CollectiveReduceOp(int(op))
            except ValueError:
                raise ValueError(
                    f"invalid reduce operation value {int(op)}; expected one of "
                    f"{', '.join(str(int(m)) for m in CollectiveReduceOp)}"
                ) from None
        try:
            return self._op_map[op]
        except KeyError:
            raise NotImplementedError(
                f"the NCCL backend does not support reduce operation {op.name}; "
                f"supported: {', '.join(m.name for m in self._op_map)}"
            ) from None

    def _ensure_open(self, op: str) -> None:
        if self._closed or self.comm is None:
            raise RuntimeError(
                f"NCCL communicator for group rank {self.rank} is closed; cannot call {op}"
            )

    @staticmethod
    def _ptr(ptr: Any) -> int:
        return 0 if ptr is None else int(ptr)

    @staticmethod
    def _stream(stream_ptr: Any) -> int:
        return 0 if stream_ptr is None else int(stream_ptr)

    # -- collectives -------------------------------------------------------
    def all_reduce(self, send_ptr, recv_ptr, count, dtype, op, stream_ptr):
        self._ensure_open("all_reduce")
        self.comm.allReduce(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            self._op_id(op),
            self._stream(stream_ptr),
        )

    def reduce(self, send_ptr, recv_ptr, count, dtype, op, root, stream_ptr):
        self._ensure_open("reduce")
        self.comm.reduce(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            self._op_id(op),
            int(root),
            self._stream(stream_ptr),
        )

    def broadcast(self, send_ptr, recv_ptr, count, dtype, root, stream_ptr):
        self._ensure_open("broadcast")
        self.comm.broadcast(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            int(root),
            self._stream(stream_ptr),
        )

    def all_gather(self, send_ptr, recv_ptr, count, dtype, stream_ptr):
        self._ensure_open("all_gather")
        self.comm.allGather(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            self._stream(stream_ptr),
        )

    def reduce_scatter(self, send_ptr, recv_ptr, count, dtype, op, stream_ptr):
        self._ensure_open("reduce_scatter")
        self.comm.reduceScatter(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            self._op_id(op),
            self._stream(stream_ptr),
        )

    def send(self, ptr, count, dtype, peer, stream_ptr):
        self._ensure_open("send")
        self.comm.send(
            self._ptr(ptr),
            int(count),
            self._dtype_id(dtype),
            int(peer),
            self._stream(stream_ptr),
        )

    def recv(self, ptr, count, dtype, peer, stream_ptr):
        self._ensure_open("recv")
        self.comm.recv(
            self._ptr(ptr),
            int(count),
            self._dtype_id(dtype),
            int(peer),
            self._stream(stream_ptr),
        )

    def all_to_all(self, send_ptr, recv_ptr, count, dtype, stream_ptr):
        """Native alltoall, only when the runtime communicator exposes it.

        The assumed signature mirrors ``allGather``:
        ``(sendptr, recvptr, count, datatype, stream)`` with ``count`` being the
        per-peer element count.  No CuPy 14.3 communicator exposes such a
        method, so this path is capability-gated and mock-tested only.
        """
        self._ensure_open("all_to_all")
        name = self._native_alltoall_name
        if name is None:
            raise NotImplementedError(
                "native NCCL alltoall is not exposed by this CuPy/NCCL binding; "
                "the grouped send/recv fallback must be used"
            )
        fn = getattr(self.comm, name)
        fn(
            self._ptr(send_ptr),
            self._ptr(recv_ptr),
            int(count),
            self._dtype_id(dtype),
            self._stream(stream_ptr),
        )

    # -- grouping / teardown ----------------------------------------------
    def group_start(self) -> None:
        self._ensure_open("group_start")
        if not self._supports_group:
            raise NotImplementedError(
                "the installed CuPy NCCL binding does not expose groupStart/groupEnd"
            )
        self.nccl.groupStart()

    def group_end(self) -> None:
        if not self._supports_group or self.comm is None:
            raise RuntimeError(
                "NCCL groupEnd is unavailable or the communicator is closed"
            )
        self.nccl.groupEnd()

    def abort(self) -> bool:
        """Best-effort communicator abort; returns True when an abort was issued."""
        if (
            self._closed
            or self.comm is None
            or not self._supports_abort
            or self._aborted
        ):
            return False
        self.comm.abort()
        self._aborted = True
        return True

    def close(self) -> None:
        """Idempotently destroy (or abort) the communicator and drop the reference."""
        if self._closed:
            return
        self._closed = True
        comm = self.comm
        error: Optional[BaseException] = None
        if comm is not None:
            destroy = getattr(comm, "destroy", None)
            abort = getattr(comm, "abort", None)
            if callable(destroy):
                try:
                    destroy()
                except BaseException as e:  # noqa: BLE001 - reported after cleanup
                    error = e
                    if callable(abort) and not self._aborted:
                        try:
                            abort()
                            self._aborted = True
                        except BaseException:  # pragma: no cover - best effort
                            logger.exception(
                                "NCCL abort() after destroy() failure also failed"
                            )
            elif callable(abort) and not self._aborted:
                try:
                    abort()
                    self._aborted = True
                except BaseException as e:  # noqa: BLE001
                    error = e
        self.comm = None
        if error is not None:
            raise error
