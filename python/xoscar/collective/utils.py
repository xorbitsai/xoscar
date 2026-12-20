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
"""Shared input validation for the xoscar collective backends.

The helpers in this module are the single place where collective arguments are
validated before any native call is issued.  They are used by
:class:`xoscar.collective.process_group.ProcessGroupGloo` and by the NCCL
process group, and can be unit-tested without a running group.

Conventions
-----------
* ``op`` (keyword-only on most helpers) is the *operator name* used in error
  messages, e.g. ``"allreduce"``.  The reduce operation value itself is called
  ``reduce_op`` to avoid a name clash.
* ``backend`` is either ``"gloo"`` or ``"nccl"``.
* Buffers accepted by the gloo backend are numpy arrays and bytes-like objects
  (``bytes``/``bytearray``/``memoryview``/anything implementing the buffer
  protocol, treated as 1-D ``uint8``).  Buffers accepted by the nccl backend
  are CuPy device arrays only.  No implicit host<->device copy is performed.
* Supported dtypes are the nine Gloo/NCCL types: ``int8, uint8, int32,
  uint32, int64, uint64, float16, float32, float64``.  Arrays must be
  C-contiguous and use the native byte order.
* Error types: ``TypeError`` for bad types, bad/unsupported dtypes and
  unsupported dtype/op combinations; ``ValueError`` for layouts, shapes,
  sizes, roots, counts, overlaps, read-only outputs and invalid enum values;
  ``NotImplementedError`` for backend capability limits (e.g. NCCL BCUBE or
  Gloo-only in-place reduce_scatter).
* Validators never call native code.  After validation, callers must check
  :func:`is_noop` and return without a native call when every buffer is
  zero-length (all ranks must agree on that).
* Local validation cannot prove that the other ranks passed matching metadata.
  Callers are responsible for invoking the same collective on all ranks and
  for bounding waits with timeouts / cleaning up on failure.
"""
import numbers
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, overload

import numpy as np

from ..utils import lazy_import
from .common import AllReduceAlgorithm, CollectiveReduceOp

try:
    from ._buffer import describe as _describe_numpy
except Exception:  # optional fast path missing/unusable; use Python fallback
    _describe_numpy = None

cupy = lazy_import("cupy")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GLOO = "gloo"
NCCL = "nccl"
_BACKENDS = (GLOO, NCCL)

_SUPPORTED_DTYPE_TYPES = (
    np.int8,
    np.uint8,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)
_INTEGER_DTYPE_TYPES = (
    np.int8,
    np.uint8,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
)
SUPPORTED_DTYPES = tuple(np.dtype(t) for t in _SUPPORTED_DTYPE_TYPES)
_NUMPY_DTYPES = {dt.type: dt for dt in SUPPORTED_DTYPES}
_SUPPORTED_DTYPE_NAMES = ", ".join(t.__name__ for t in _SUPPORTED_DTYPE_TYPES)

# Q07: C-integer aliases are platform-dependent scalar classes (on Windows
# ``np.dtype("i").type`` is ``np.intc``, not ``np.int32``), even though their
# dtype is identical to an explicitly supported dtype.  Normalize strictly by
# (kind, itemsize) after the native-byte-order check so dispatch maps and
# bitwise qualification always see the canonical ``np.int32``/``np.uint32``...
# dtype class.
_CANONICAL_DTYPE_BY_KIND_SIZE = {
    ("i", 1): np.dtype(np.int8),
    ("u", 1): np.dtype(np.uint8),
    ("i", 4): np.dtype(np.int32),
    ("u", 4): np.dtype(np.uint32),
    ("i", 8): np.dtype(np.int64),
    ("u", 8): np.dtype(np.uint64),
    ("f", 2): np.dtype(np.float16),
    ("f", 4): np.dtype(np.float32),
    ("f", 8): np.dtype(np.float64),
}


def _canonical_supported_dtype(dt: np.dtype) -> Optional[np.dtype]:
    """Return the canonical supported dtype for ``dt`` or ``None`` (Q07)."""
    if not dt.isnative:
        return None
    # Integer aliases (np.intc/np.uintc and platform C-integer types) are
    # normalized by kind + itemsize.  Floats must be one of the actual
    # supported scalar classes: on Windows ``np.longdouble`` has the same
    # dtype/itemsize as float64 but remains an unsupported extended type.
    if dt.kind in ("i", "u"):
        return _CANONICAL_DTYPE_BY_KIND_SIZE.get((dt.kind, int(dt.itemsize)))
    if dt.type in (np.float16, np.float32, np.float64):
        return np.dtype(dt.type)
    return None


_NCCL_REDUCE_OPS = frozenset(
    {
        CollectiveReduceOp.SUM,
        CollectiveReduceOp.PRODUCT,
        CollectiveReduceOp.MIN,
        CollectiveReduceOp.MAX,
    }
)
_GLOO_BITWISE_OPS = frozenset(
    {
        CollectiveReduceOp.BAND,
        CollectiveReduceOp.BOR,
        CollectiveReduceOp.BXOR,
    }
)
_OPERATIONAL_REDUCE_OPS = (
    CollectiveReduceOp.SUM,
    CollectiveReduceOp.PRODUCT,
    CollectiveReduceOp.MIN,
    CollectiveReduceOp.MAX,
    CollectiveReduceOp.BAND,
    CollectiveReduceOp.BOR,
    CollectiveReduceOp.BXOR,
)
_GLOO_REDUCE_OPS = frozenset(_OPERATIONAL_REDUCE_OPS)

_INT32_MAX = 2**31 - 1
_INT64_MAX = 2**63 - 1
_TAG_MAX = 2**32 - 1
_ALGORITHM_NAMES = ", ".join(f"{m.name}={int(m)}" for m in AllReduceAlgorithm)

# ---------------------------------------------------------------------------
# BufferInfo / low-level validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferInfo:
    """Validated description of one collective buffer.

    The pointer is the pointer of the caller's storage on the normal path
    (zero-copy).  ``size`` is counted in elements of ``dtype``.
    """

    array: Any
    ptr: int
    size: int
    dtype: np.dtype
    nbytes: int
    shape: Tuple[int, ...]
    is_device: bool
    writable: bool

    @property
    def itemsize(self) -> int:
        return int(self.dtype.itemsize)


def _check_backend(backend: str, op: str) -> str:
    if backend not in _BACKENDS:
        raise ValueError(
            f"{op}: unsupported backend {backend!r}; expected 'gloo' or 'nccl'"
        )
    return backend


def _check_context(
    op: str,
    *,
    backend: str,
    rank: int,
    world_size: int,
    device_id: Optional[int] = None,
) -> Tuple[int, int]:
    _check_backend(backend, op)
    if (
        device_id is None
        and type(world_size) is int
        and type(rank) is int
        and 0 <= rank < world_size
    ):
        return rank, world_size
    if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
        raise ValueError(
            f"{op}: invalid group world_size {world_size!r}; expected an integer >= 1"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(
            f"{op}: invalid group world_size {world_size!r}; expected an integer >= 1"
        )
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise ValueError(
            f"{op}: invalid group rank {rank!r}; expected an integer in [0, {world_size})"
        )
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(
            f"{op}: invalid group rank {rank!r}; expected an integer in [0, {world_size})"
        )
    if device_id is not None:
        if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
            raise TypeError(
                f"{op}: argument 'device_id' must be None or a non-negative int; "
                f"got {type(device_id).__name__} ({device_id!r})"
            )
        if int(device_id) < 0:
            raise ValueError(
                f"{op}: argument 'device_id' must be a non-negative int; got {device_id!r}"
            )
    return rank, world_size


def _check_dtype_supported(
    dtype: Any, *, op: str, name: str = "dtype", buffer_name: Optional[str] = None
) -> np.dtype:
    try:
        dt = np.dtype(dtype)
    except TypeError:
        raise TypeError(
            f"{op}: argument '{buffer_name or name}' has invalid dtype {dtype!r}; "
            f"expected one of: {_SUPPORTED_DTYPE_NAMES}"
        ) from None
    original_dt = dt
    if not dt.isnative:
        raise TypeError(
            f"{op}: argument '{buffer_name or name}' has non-native byte order "
            f"dtype {original_dt.str}; expected native byte order "
            f"(convert with .astype({original_dt.newbyteorder('=')!r}))"
        )
    canonical = _canonical_supported_dtype(dt)
    if canonical is None or canonical.type not in _SUPPORTED_DTYPE_TYPES:
        raise TypeError(
            f"{op}: argument '{buffer_name or name}' has unsupported dtype "
            f"{original_dt}; "
            f"expected one of: {_SUPPORTED_DTYPE_NAMES}"
        )
    return canonical


def _is_device_array(data: Any) -> bool:
    """Return True for CuPy arrays and objects exposing a CUDA array interface."""
    if _is_cupy_ndarray(data):
        return True
    return isinstance(getattr(data, "__cuda_array_interface__", None), dict)


def _is_cupy_ndarray(data: Any) -> bool:
    if cupy is None:
        return False
    ndarray_cls = getattr(cupy, "ndarray", None)
    if not isinstance(ndarray_cls, type):
        return False
    try:
        return isinstance(data, ndarray_cls)
    except Exception:  # pragma: no cover - defensive for broken cupy installs
        return False


def _c_contiguous_strides(shape: Sequence[int], itemsize: int) -> Tuple[int, ...]:
    """Return the C-contiguous byte strides for ``shape``/``itemsize``."""
    expected = int(itemsize)
    out: List[int] = []
    for dim in reversed(tuple(int(d) for d in shape)):
        out.append(expected)
        expected *= dim if dim != 0 else 1
    return tuple(reversed(out))


def _validate_device_buffer(
    data: Any,
    *,
    op: str,
    name: str,
    device_id: Optional[int],
    writable: bool,
) -> Dict[str, Any]:
    """Strictly validate a CUDA-array-interface buffer (F07).

    A duck-typed CUDA array is accepted only when its interface can prove
    pointer, read-only bit, layout/strides, shape, dtype and device.  Missing
    ``strides``, a missing/read-only ``data`` entry, mismatched pointers or an
    unknown device are rejected instead of being assumed safe.
    """
    cai = getattr(data, "__cuda_array_interface__", None)
    is_cupy = _is_cupy_ndarray(data)
    if not isinstance(cai, dict):
        if not is_cupy:
            raise TypeError(
                f"{op}: argument '{name}' is not a cupy.ndarray and exposes no "
                f"CUDA array interface: {type(data).__name__}"
            )
        raise TypeError(
            f"{op}: argument '{name}' (cupy.ndarray) does not expose "
            f"__cuda_array_interface__; cannot verify pointer/read-only/layout"
        )
    version = cai.get("version")
    if version is None:
        raise ValueError(
            f"{op}: argument '{name}' __cuda_array_interface__ is missing 'version'"
        )
    if cai.get("mask") is not None:
        raise ValueError(
            f"{op}: argument '{name}' is a masked CUDA array; masked arrays are "
            f"not supported"
        )
    shape_raw = cai.get("shape")
    if not isinstance(shape_raw, (tuple, list)):
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface has no valid shape"
        )
    shape = tuple(int(d) for d in shape_raw)
    if any(d < 0 for d in shape):
        raise ValueError(
            f"{op}: argument '{name}' has a negative dimension in shape {shape}"
        )
    typestr = cai.get("typestr")
    if not isinstance(typestr, str) or not typestr:
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface has no valid typestr"
        )
    try:
        dtype = np.dtype(typestr)
    except TypeError:
        raise TypeError(
            f"{op}: argument '{name}' CUDA array interface has invalid typestr "
            f"{typestr!r}"
        ) from None
    cai_dtype = np.dtype(dtype)
    attr_dtype = getattr(data, "dtype", None)
    if attr_dtype is not None:
        try:
            if np.dtype(attr_dtype) != cai_dtype:
                raise ValueError(
                    f"{op}: argument '{name}' dtype {np.dtype(attr_dtype)} does "
                    f"not match its CUDA array interface typestr {typestr!r}"
                )
        except TypeError:
            raise TypeError(
                f"{op}: argument '{name}' has invalid dtype {attr_dtype!r}"
            ) from None
    attr_shape = getattr(data, "shape", None)
    if attr_shape is not None:
        try:
            if tuple(int(d) for d in attr_shape) != shape:
                raise ValueError(
                    f"{op}: argument '{name}' shape {tuple(attr_shape)} does not "
                    f"match its CUDA array interface shape {shape}"
                )
        except TypeError:
            raise TypeError(
                f"{op}: argument '{name}' has an invalid shape {attr_shape!r}"
            ) from None
    size = _shape_product(shape)
    attr_size = getattr(data, "size", None)
    if attr_size is not None:
        try:
            if int(attr_size) != size:
                raise ValueError(
                    f"{op}: argument '{name}' size {attr_size!r} does not match "
                    f"the CUDA array interface shape product {size}"
                )
        except (TypeError, ValueError):
            raise TypeError(
                f"{op}: argument '{name}' has an invalid size {attr_size!r}"
            ) from None

    # Pointer + read-only bit: both are mandatory for a reliable check.
    data_field = cai.get("data")
    if not isinstance(data_field, (tuple, list)) or len(data_field) != 2:
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface 'data' must be a "
            f"(pointer, read_only) pair; got {data_field!r} (cannot verify "
            f"pointer/read-only state)"
        )
    ptr_raw, ro_raw = data_field[0], data_field[1]
    if isinstance(ptr_raw, bool) or not isinstance(ptr_raw, numbers.Integral):
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface pointer must be an "
            f"int; got {ptr_raw!r}"
        )
    if not isinstance(ro_raw, (bool, np.bool_)):
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface read-only flag must "
            f"be a bool; got {ro_raw!r}"
        )
    ptr = int(ptr_raw)
    if ptr < 0 or ptr > _INT64_MAX:
        raise ValueError(
            f"{op}: argument '{name}' pointer {ptr} is outside the signed 64-bit range"
        )
    # R08: a non-empty buffer must never hand address 0 to native NCCL.  True
    # zero-length buffers may legitimately carry a null pointer (for example
    # a placeholder); non-participating arguments are never resolved at all
    # by the operators that ignore them.
    nbytes = size * int(cai_dtype.itemsize)
    if nbytes > 0 and ptr == 0:
        raise ValueError(
            f"{op}: argument '{name}' has a null pointer (ptr=0) for a non-empty "
            f"buffer (size={size}, dtype={cai_dtype}, nbytes={nbytes}); a "
            f"non-empty active buffer cannot use a null pointer"
        )
    # R08: the last addressed byte must remain inside the signed 64-bit
    # range.  ``ptr + nbytes`` may equal 2**63 (the exclusive end) but
    # ``ptr + nbytes - 1`` must not exceed INT64_MAX.
    if nbytes > 0 and ptr > _INT64_MAX - (nbytes - 1):
        raise ValueError(
            f"{op}: argument '{name}' pointer range overflow: ptr={ptr} + "
            f"nbytes={nbytes} (size={size}, dtype={cai_dtype}) ends at byte "
            f"address {ptr + nbytes - 1}, beyond the signed 64-bit pointer "
            f"range (max {_INT64_MAX})"
        )
    data_ref = getattr(data, "data", None)
    data_ptr = getattr(data_ref, "ptr", None)
    if data_ptr is not None and int(data_ptr) != ptr:
        raise ValueError(
            f"{op}: argument '{name}' data.ptr ({int(data_ptr)}) differs from "
            f"its CUDA array interface pointer ({ptr})"
        )

    # Read-only state: interface read-only bit AND flags.writeable (if present).
    read_only = bool(ro_raw)
    flags = getattr(data, "flags", None)
    flags_writeable = getattr(flags, "writeable", None) if flags is not None else None
    writable_flag = (not read_only) and (
        True if flags_writeable is None else bool(flags_writeable)
    )
    if writable and not writable_flag:
        raise ValueError(
            f"{op}: argument '{name}' must be writable; got a read-only device "
            f"buffer (CUDA array interface read_only={read_only}, "
            f"flags.writeable={flags_writeable!r})"
        )

    # Layout: the interface must expose ``strides``; ``None`` declares the
    # array C-contiguous (CuPy exports None for C-contiguous arrays).  Only
    # dimensions with more than one element define an element order: a
    # length-1 dimension may carry an arbitrary stride (R11) and a
    # zero-element array has no element order at all.  Check those
    # dimensions against the expected C strides instead of demanding an
    # exact match of every stride entry.
    if "strides" not in cai:
        raise ValueError(
            f"{op}: argument '{name}' CUDA array interface does not expose "
            f"'strides'; cannot verify a C-contiguous layout"
        )
    itemsize = int(cai_dtype.itemsize)
    expected_strides = _c_contiguous_strides(shape, itemsize)
    cai_strides = cai["strides"]
    if cai_strides is None:
        # The interface declares C-contiguity; any object strides are
        # checked below only for the dimensions that actually span elements.
        interface_strides: Optional[Tuple[int, ...]] = None
        strides = expected_strides
    else:
        try:
            interface_strides = tuple(int(s) for s in cai_strides)
        except (TypeError, ValueError):
            raise ValueError(
                f"{op}: argument '{name}' CUDA array interface has invalid "
                f"strides {cai_strides!r}"
            ) from None
        if len(interface_strides) != len(shape):
            raise ValueError(
                f"{op}: argument '{name}' strides {interface_strides} do not "
                f"match shape {shape}"
            )
        strides = interface_strides
    attr_strides = getattr(data, "strides", None)
    attr_strides_t: Optional[Tuple[int, ...]] = None
    if attr_strides is not None:
        try:
            attr_strides_t = tuple(int(s) for s in attr_strides)
        except (TypeError, ValueError):
            raise TypeError(
                f"{op}: argument '{name}' has invalid strides {attr_strides!r}"
            ) from None
        if len(attr_strides_t) != len(shape):
            raise ValueError(
                f"{op}: argument '{name}' strides {attr_strides_t} do not "
                f"match shape {shape}"
            )

    if size == 0:
        # With no elements there is no order to preserve.
        contiguous = True
    else:
        spanning_dims = tuple(i for i, dim in enumerate(shape) if dim > 1)
        if interface_strides is None:
            contiguous = True
        else:
            contiguous = all(
                interface_strides[i] == expected_strides[i] for i in spanning_dims
            )
        if contiguous and attr_strides_t is not None:
            contiguous = all(
                attr_strides_t[i] == expected_strides[i] for i in spanning_dims
            )
        # Object attributes and interface strides must agree for every
        # element-spanning dimension; differences on length <= 1 dimensions
        # are immaterial.
        if interface_strides is not None and attr_strides_t is not None:
            for i in spanning_dims:
                if attr_strides_t[i] != interface_strides[i]:
                    raise ValueError(
                        f"{op}: argument '{name}' strides {attr_strides_t} do "
                        f"not match its CUDA array interface strides "
                        f"{interface_strides}"
                    )
    # A zero-element array has no element order: arbitrary strides/flags are
    # immaterial and should not make an empty (local no-op) view fail layout
    # validation (R11).
    if size != 0 and flags is not None:
        flag_contig = getattr(flags, "c_contiguous", None)
        if flag_contig is not None and not bool(flag_contig):
            contiguous = False

    actual_device = _array_device_id(data)
    if device_id is not None:
        if actual_device is None:
            raise ValueError(
                f"{op}: argument '{name}' does not expose its device; cannot "
                f"verify that it lives on the group device {int(device_id)}"
            )
        if int(actual_device) != int(device_id):
            raise ValueError(
                f"{op}: argument '{name}' is on device {actual_device}, but the "
                f"process group is bound to device {int(device_id)}; expected a "
                f"buffer on device {int(device_id)}"
            )
    return {
        "shape": shape,
        "dtype": cai_dtype,
        "size": size,
        "ptr": ptr,
        "writable": writable_flag,
        "contiguous": contiguous,
        "strides": strides,
        "device": actual_device,
    }


def _is_c_contiguous(obj: Any, itemsize: int) -> bool:
    flags = getattr(obj, "flags", None)
    if flags is not None:
        value = getattr(flags, "c_contiguous", None)
        if value is not None:
            return bool(value)
    try:
        shape = tuple(int(d) for d in obj.shape)
        strides = tuple(int(s) for s in obj.strides)
    except Exception:  # pragma: no cover - duck-typed object without strides
        return True
    expected = int(itemsize)
    for dim, stride in zip(reversed(shape), reversed(strides)):
        if dim == 0:
            return True
        if dim != 1 and stride != expected:
            return False
        expected *= dim
    return True


def _shape_product(shape: Sequence[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def _array_device_id(array: Any) -> Optional[int]:
    device = getattr(array, "device", None)
    if device is None:
        return None
    if isinstance(device, numbers.Integral) and not isinstance(device, bool):
        return int(device)
    device_id = getattr(device, "id", None)
    if device_id is None:
        device_id = getattr(array, "device_id", None)
    if isinstance(device_id, numbers.Integral) and not isinstance(device_id, bool):
        return int(device_id)
    return None


def _stream_device_id(stream: Any) -> Optional[int]:
    for attr in ("device_id",):
        value = getattr(stream, attr, None)
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
    device = getattr(stream, "device", None)
    if device is not None:
        value = getattr(device, "id", device)
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
    return None


def _pointer_of(array: Any) -> Optional[int]:
    if isinstance(array, np.ndarray):
        return int(array.ctypes.data)
    data = getattr(array, "data", None)
    ptr = getattr(data, "ptr", None)
    if ptr is not None:
        try:
            return int(ptr)
        except (TypeError, ValueError):
            return None
    ctypes_data = getattr(array, "ctypes", None)
    ptr = getattr(ctypes_data, "data", None)
    if ptr is not None:
        try:
            return int(ptr)
        except (TypeError, ValueError):
            return None
    return None


def _short_repr(value: Any, limit: int = 60) -> str:
    try:
        text = repr(value)
    except Exception:  # pragma: no cover
        text = f"<{type(value).__name__}>"
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _describe_value(data: Any) -> str:
    if isinstance(data, np.ndarray):
        return f"numpy.ndarray(shape={data.shape}, dtype={data.dtype})"
    if _is_device_array(data):
        return (
            f"{type(data).__name__}(shape={tuple(data.shape)}, "
            f"dtype={getattr(data, 'dtype', '?')}, device={_array_device_id(data)})"
        )
    return f"{type(data).__name__} ({_short_repr(data)})"


@overload
def resolve_buffer(
    data: Any,
    *,
    op: str,
    name: str,
    backend: str,
    writable: bool = False,
    allow_none: Literal[False] = False,
    device_id: Optional[int] = None,
) -> BufferInfo: ...


@overload
def resolve_buffer(
    data: Optional[Any],
    *,
    op: str,
    name: str,
    backend: str,
    writable: bool = False,
    allow_none: Literal[True],
    device_id: Optional[int] = None,
) -> Optional[BufferInfo]: ...


@overload
def resolve_buffer(
    data: Any,
    *,
    op: str,
    name: str,
    backend: str,
    writable: bool = False,
    allow_none: bool = ...,
    device_id: Optional[int] = None,
) -> Optional[BufferInfo]: ...


def resolve_buffer(
    data: Any,
    *,
    op: str,
    name: str,
    backend: str,
    writable: bool = False,
    allow_none: bool = False,
    device_id: Optional[int] = None,
) -> Optional[BufferInfo]:
    """Validate one collective buffer and return its :class:`BufferInfo`.

    ``allow_none`` lets the caller pass ``None`` (returns ``None``).  When
    ``writable`` is True a read-only buffer is rejected.  ``device_id`` is
    checked only for device arrays; mismatches raise ``ValueError``.
    """
    _check_backend(backend, op)
    if device_id is not None:
        if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
            raise TypeError(
                f"{op}: argument 'device_id' must be None or a non-negative int; "
                f"got {type(device_id).__name__} ({device_id!r})"
            )
        if int(device_id) < 0:
            raise ValueError(
                f"{op}: argument 'device_id' must be a non-negative int; got {device_id!r}"
            )
    if data is None:
        if allow_none:
            return None
        expected = (
            "a numpy.ndarray or a bytes-like buffer object"
            if backend == GLOO
            else "a cupy.ndarray on the group device"
        )
        raise TypeError(
            f"{op}: argument '{name}' must not be None; expected {expected}"
        )

    # Subclasses may override shape, flags or ctypes. Keep their normal
    # Python semantics and never cache mutable metadata across submissions.
    if backend == GLOO and type(data) is np.ndarray and _describe_numpy is not None:
        result = _describe_numpy(data, writable, _NUMPY_DTYPES, BufferInfo)
        if result is not None:
            return result

    is_device = False
    host_flags_aligned: Optional[bool] = None
    is_numpy = isinstance(data, np.ndarray)

    if is_numpy:
        if backend == NCCL:
            raise TypeError(
                f"{op}: argument '{name}' is a numpy.ndarray, but the nccl backend "
                f"requires cupy.ndarray device arrays; host buffers are not "
                f"supported (no implicit host-to-device copy) for '{name}'"
            )
        arr = data
        dtype = arr.dtype
        shape = arr.shape
        size = int(arr.size)
        flags = arr.flags
        contiguous = flags.c_contiguous
        writable_flag = flags.writeable
        ptr = int(arr.ctypes.data)
        host_flags_aligned = bool(flags.aligned)
    elif _is_device_array(data):
        is_device = True
        if backend == GLOO:
            actual_device = _array_device_id(data)
            raise TypeError(
                f"{op}: argument '{name}' is a device array "
                f"(cupy.ndarray on device {actual_device}), but the gloo backend "
                f"only accepts host numpy arrays or bytes-like buffers; "
                f"copy it to host memory first or use the nccl backend"
            )
        arr = data
        info = _validate_device_buffer(
            arr, op=op, name=name, device_id=device_id, writable=writable
        )
        dtype = info["dtype"]
        shape = info["shape"]
        size = info["size"]
        contiguous = info["contiguous"]
        strides = info["strides"]
        writable_flag = info["writable"]
        ptr = info["ptr"]
    else:
        if backend == NCCL:
            raise TypeError(
                f"{op}: argument '{name}' is a {type(data).__name__} (host buffer), "
                f"but the nccl backend requires cupy.ndarray device arrays; host "
                f"buffers are not supported (no implicit host-to-device copy)"
            )
        try:
            arr = np.frombuffer(data, dtype=np.uint8)
        except (TypeError, ValueError):
            raise TypeError(
                f"{op}: argument '{name}' must be a numpy.ndarray, a bytes-like "
                f"buffer object, or (with backend='nccl') a cupy.ndarray; "
                f"got {type(data).__name__}: {_short_repr(data)}"
            ) from None
        dtype = arr.dtype
        shape = arr.shape
        size = int(arr.size)
        contiguous = True
        writable_flag = bool(arr.flags.writeable)
        ptr = int(arr.ctypes.data)
        host_flags_aligned = bool(arr.flags.aligned)

    dtype = _check_dtype_supported(dtype, op=op, buffer_name=name)
    itemsize = int(dtype.itemsize)
    if size < 0:
        raise ValueError(
            f"{op}: argument '{name}' has a negative element count ({size})"
        )
    if size > _INT64_MAX // itemsize:
        raise ValueError(
            f"{op}: argument '{name}' size overflow: size ({size}) * itemsize "
            f"({itemsize}) exceeds the signed 64-bit range "
            f"(max {_INT64_MAX} bytes)"
        )
    nbytes = size * itemsize

    # R08: never pass a null pointer for a non-empty buffer to native code.
    # Device buffers were already checked by ``_validate_device_buffer``;
    # this also covers host numpy and raw buffer paths.  Zero-length buffers
    # may legitimately expose a null pointer.
    if nbytes > 0 and ptr == 0:
        raise ValueError(
            f"{op}: argument '{name}' has a null pointer (ptr=0) for a non-empty "
            f"buffer (size={size}, dtype={dtype}, nbytes={nbytes}); a non-empty "
            f"active buffer cannot use a null pointer"
        )

    if not contiguous:
        if not is_device:
            strides = arr.strides
        raise ValueError(
            f"{op}: argument '{name}' must be C-contiguous; got a non-contiguous "
            f"layout with shape={shape}, strides={strides} "
            f"(pass a C-contiguous copy, e.g. np.ascontiguousarray(data))"
        )
    if ptr < 0 or ptr > _INT64_MAX:
        raise ValueError(
            f"{op}: argument '{name}' pointer {ptr} is outside the signed 64-bit range"
        )
    if nbytes > 0 and ptr > _INT64_MAX - (nbytes - 1):
        raise ValueError(
            f"{op}: argument '{name}' pointer range overflow: ptr={ptr} + "
            f"nbytes={nbytes} (size={size}, dtype={dtype}) ends at byte address "
            f"{ptr + nbytes - 1}, beyond the signed 64-bit pointer range "
            f"(max {_INT64_MAX})"
        )
    # F07: C-contiguous does not imply aligned.  A view such as
    # ``np.ndarray((4,), dtype=np.int64, buffer=bytearray(33), offset=1)`` is
    # C-contiguous but misaligned; Gloo's typed template kernels would
    # dereference an unaligned T*.  Reject before any native call.
    if host_flags_aligned is False:
        raise ValueError(
            f"{op}: argument '{name}' is not aligned (numpy flags.aligned is "
            f"False; pointer={ptr}, alignment={int(dtype.alignment)}); copy "
            f"into a naturally aligned array, e.g. np.array(data, copy=True)"
        )
    align = max(int(dtype.alignment), 1)
    if ptr % align != 0:
        raise ValueError(
            f"{op}: argument '{name}' pointer {ptr} is not aligned to the dtype "
            f"alignment {align} ({dtype}); create a naturally aligned C-contiguous "
            f"array/view (e.g. np.array(data, copy=True))"
        )
    if writable and not writable_flag:
        raise ValueError(
            f"{op}: argument '{name}' must be writable; got a read-only buffer "
            f"(copy the data into a writable array, e.g. np.array(data, copy=True))"
        )

    return BufferInfo(
        array=arr,
        ptr=ptr,
        size=size,
        dtype=dtype,
        nbytes=nbytes,
        shape=shape,
        is_device=is_device,
        writable=writable_flag,
    )


def _readonly_dtype(dtype: Any) -> np.dtype:
    if isinstance(dtype, BufferInfo):
        return dtype.dtype
    return np.dtype(dtype)


def _allowed_reduce_ops_text() -> str:
    return ", ".join(f"{m.name}={int(m)}" for m in _OPERATIONAL_REDUCE_OPS)


def validate_reduce_op(
    reduce_op: Any,
    dtype: Any,
    backend: str = GLOO,
    *,
    op: str = "reduce",
) -> CollectiveReduceOp:
    """Validate a reduction operation for ``backend`` and ``dtype``.

    ``op`` (keyword-only) is the operator label used in error messages; the
    value being validated is ``reduce_op``.
    """
    _check_backend(backend, op)
    try:
        dt = _readonly_dtype(dtype)
    except TypeError:
        raise TypeError(
            f"{op}: argument 'dtype' has invalid dtype {dtype!r}; "
            f"expected one of: {_SUPPORTED_DTYPE_NAMES}"
        ) from None
    if not isinstance(dtype, BufferInfo):
        dt = _check_dtype_supported(dt, op=op, name="dtype")
    elif dt.type not in _SUPPORTED_DTYPE_TYPES:
        canonical = _canonical_supported_dtype(dt)
        if canonical is None:
            raise TypeError(
                f"{op}: argument 'dtype' has unsupported dtype {dt}; "
                f"expected one of: {_SUPPORTED_DTYPE_NAMES}"
            )
        dt = canonical

    if isinstance(reduce_op, CollectiveReduceOp):
        member = reduce_op
    elif isinstance(reduce_op, bool):
        raise TypeError(
            f"{op}: argument 'op' must be a CollectiveReduceOp or int; got bool "
            f"({reduce_op!r}); expected one of: {_allowed_reduce_ops_text()}"
        )
    elif isinstance(reduce_op, numbers.Integral):
        try:
            member = CollectiveReduceOp(int(reduce_op))
        except ValueError:
            raise ValueError(
                f"{op}: argument 'op' has invalid value {int(reduce_op)}; expected "
                f"one of: {_allowed_reduce_ops_text()}"
            ) from None
    else:
        raise TypeError(
            f"{op}: argument 'op' must be a CollectiveReduceOp or int; got "
            f"{type(reduce_op).__name__} ({reduce_op!r}); expected one of: "
            f"{_allowed_reduce_ops_text()}"
        )
    if member is CollectiveReduceOp.UNUSED:
        raise ValueError(
            f"{op}: argument 'op' is CollectiveReduceOp.UNUSED, which is not a "
            f"valid reduction operation; expected one of: "
            f"{_allowed_reduce_ops_text()}"
        )

    if backend == NCCL:
        if member not in _NCCL_REDUCE_OPS:
            raise NotImplementedError(
                f"{op}: argument 'op': {member.name} is not supported by the nccl "
                f"backend; nccl supports SUM, PRODUCT, MIN, MAX; got {member.name}"
            )
    else:
        if member in _GLOO_BITWISE_OPS and dt.type not in _INTEGER_DTYPE_TYPES:
            raise TypeError(
                f"{op}: argument 'op': {member.name} is not supported for dtype "
                f"{dt}; bitwise reductions require an integer dtype "
                f"(int8, uint8, int32, uint32, int64, uint64); got {dt}"
            )
    return member


def validate_algorithm(
    algorithm: Any,
    backend: str,
    *,
    op: str = "allreduce",
) -> AllReduceAlgorithm:
    """Validate the allreduce algorithm for ``backend``.

    Gloo accepts all members (RING, BCUBE and UNSPECIFIED, which Gloo treats
    like RING).  NCCL accepts RING and UNSPECIFIED (the backend chooses its own
    algorithm and ignores the value) and rejects BCUBE.
    """
    _check_backend(backend, op)
    allowed = _ALGORITHM_NAMES
    if isinstance(algorithm, AllReduceAlgorithm):
        member = algorithm
    elif isinstance(algorithm, bool):
        raise TypeError(
            f"{op}: argument 'algorithm' must be an AllReduceAlgorithm or int; "
            f"got bool ({algorithm!r}); expected one of: {allowed}"
        )
    elif isinstance(algorithm, numbers.Integral):
        try:
            member = AllReduceAlgorithm(int(algorithm))
        except ValueError:
            raise ValueError(
                f"{op}: argument 'algorithm' has invalid value {int(algorithm)}; "
                f"expected one of: {allowed}"
            ) from None
    else:
        raise TypeError(
            f"{op}: argument 'algorithm' must be an AllReduceAlgorithm or int; "
            f"got {type(algorithm).__name__} ({algorithm!r}); expected one of: "
            f"{allowed}"
        )
    if backend == NCCL and member is AllReduceAlgorithm.BCUBE:
        raise NotImplementedError(
            f"{op}: argument 'algorithm': BCUBE is supported only by the gloo "
            f"backend; the nccl backend chooses its own allreduce algorithm "
            f"(pass RING or UNSPECIFIED), got {member.name}"
        )
    return member


def validate_root(root: Any, world_size: int, *, op: str) -> int:
    """Validate a group-local root rank and return it as a plain int."""
    if type(root) is int and type(world_size) is int and 0 <= root < world_size:
        return root
    if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
        raise ValueError(
            f"{op}: invalid group world_size {world_size!r}; expected an integer >= 1"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(
            f"{op}: invalid group world_size {world_size!r}; expected an integer >= 1"
        )
    if root is None:
        raise TypeError(
            f"{op}: argument 'root' must be a group-local integer rank in "
            f"[0, {world_size}); got None (the default is 0)"
        )
    if isinstance(root, bool) or not isinstance(root, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'root' must be a group-local integer rank in "
            f"[0, {world_size}); got {type(root).__name__} ({root!r})"
        )
    value = int(root)
    if not 0 <= value < world_size:
        raise ValueError(
            f"{op}: argument 'root' must be a group-local rank in "
            f"[0, {world_size}); got {value}"
        )
    return value


def validate_tag(tag: Any, *, op: str, backend: str = GLOO) -> int:
    """Validate the Gloo-only ``tag`` argument; NCCL ignores tags.

    ``None`` is treated as 0 for compatibility.  Nonzero tags with the nccl
    backend are rejected instead of being silently ignored.
    """
    _check_backend(backend, op)
    if type(tag) is int and tag == 0:
        return 0
    if tag is None:
        tag = 0
    if isinstance(tag, bool) or not isinstance(tag, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'tag' must be a non-negative integer in "
            f"[0, {_TAG_MAX}]; got {type(tag).__name__} ({tag!r})"
        )
    value = int(tag)
    if backend == NCCL:
        if value != 0:
            raise ValueError(
                f"{op}: argument 'tag': nonzero tags are only supported by the "
                f"gloo backend; the nccl backend ignores tags, expected tag in "
                f"(None, 0), got {value}"
            )
        return 0
    if not 0 <= value <= _TAG_MAX:
        raise ValueError(
            f"{op}: argument 'tag' must be in [0, {_TAG_MAX}] (Gloo uint32 tag); "
            f"got {value}"
        )
    return value


def validate_stream(
    stream: Any,
    *,
    op: str,
    backend: str = GLOO,
    device_id: Optional[int] = None,
) -> Any:
    """Validate the NCCL-only ``stream`` argument.

    The gloo backend is synchronous and rejects any non-None stream instead of
    silently ignoring it.  For nccl, ``None`` means the null stream and any
    other value must be a ``cupy.cuda.Stream`` bound to the group's device.
    """
    _check_backend(backend, op)
    if backend == GLOO:
        if stream is not None:
            raise ValueError(
                f"{op}: argument 'stream': a non-None stream is only supported "
                f"by the nccl backend; the gloo backend is synchronous and "
                f"requires stream=None, got {type(stream).__name__}"
            )
        return None
    if stream is None:
        return None
    stream_cls = None
    if cupy is not None:
        try:
            stream_cls = cupy.cuda.Stream
        except Exception:  # pragma: no cover - broken cupy install
            stream_cls = None
    if stream_cls is None or not isinstance(stream, stream_cls):
        raise TypeError(
            f"{op}: argument 'stream' must be None or a cupy.cuda.Stream on "
            f"device {device_id}; got {type(stream).__name__}"
        )
    if device_id is not None:
        actual = _stream_device_id(stream)
        # CuPy reports device_id == -1 for the null stream and per-thread
        # default stream (PTDS): those are "device-independent" — they belong
        # to whatever device is current when an operation is enqueued.  The
        # process group enters its own device context around every operation,
        # so such streams are valid for the group device.  Only a concrete
        # stream that is bound to a *different* device is rejected (F04).
        if actual is not None and int(actual) != -1 and int(actual) != int(device_id):
            raise ValueError(
                f"{op}: argument 'stream' is on device {actual}, but the process "
                f"group is bound to device {int(device_id)}; expected a stream on "
                f"device {int(device_id)} (or a device-independent stream such as "
                f"cupy.cuda.Stream.null / the current stream)"
            )
    return stream


def validate_inplace(
    inplace: Any,
    backend: str = GLOO,
    *,
    op: str = "reduce_scatter",
) -> bool:
    """Validate the Gloo-only ``inplace`` flag of reduce_scatter."""
    _check_backend(backend, op)
    if isinstance(inplace, (bool, np.bool_)):
        flag = bool(inplace)
    else:
        raise TypeError(
            f"{op}: argument 'inplace' must be a bool; got "
            f"{type(inplace).__name__} ({inplace!r})"
        )
    if flag and backend == NCCL:
        raise NotImplementedError(
            f"{op}: argument 'inplace': inplace=True is supported only by the "
            f"gloo backend; the nccl backend requires a separate recv buffer and "
            f"never modifies send_data"
        )
    return flag


def normalize_group_name(group_name: Any, *, op: str = "collective") -> str:
    """Normalize the public ``group_name`` argument (None -> "default")."""
    if group_name is None:
        return "default"
    if not isinstance(group_name, str):
        raise TypeError(
            f"{op}: argument 'group_name' must be a str or None (None is "
            f"normalized to 'default'); got {type(group_name).__name__} "
            f"({group_name!r})"
        )
    return group_name


def check_no_overlap(
    a: Optional[BufferInfo],
    b: Optional[BufferInfo],
    *,
    op: str,
    allow_exact: bool = False,
    a_name: str = "send_data",
    b_name: str = "recv_data",
) -> None:
    """Reject overlapping send/recv address ranges.

    Exact aliasing (same start and same byte length) is permitted only when
    ``allow_exact=True``; partial overlaps are always rejected.  Zero-length
    buffers never overlap.
    """
    if a is None or b is None or a.nbytes == 0 or b.nbytes == 0:
        return
    a_start, a_end = a.ptr, a.ptr + a.nbytes
    b_start, b_end = b.ptr, b.ptr + b.nbytes
    if a_end <= b_start or b_end <= a_start:
        return
    exact = a.ptr == b.ptr and a.nbytes == b.nbytes
    if exact and allow_exact:
        return
    if exact:
        raise ValueError(
            f"{op}: arguments '{a_name}' and '{b_name}' must not alias; they "
            f"refer to the same {a.nbytes}-byte buffer range starting at "
            f"{a.ptr}; expected separate buffers (this operation is not in-place)"
        )
    raise ValueError(
        f"{op}: arguments '{a_name}' and '{b_name}' overlap partially (byte "
        f"ranges [{a_start}, {a_end}) and [{b_start}, {b_end})); expected "
        f"disjoint buffers" + (" or the exact same range" if allow_exact else "")
    )


def is_noop(*buffers: Optional[BufferInfo]) -> bool:
    """Return True when every given buffer is None or zero-length.

    Call this only after all validation has passed.  A zero-length collective
    is a local no-op: no native call is made.  All ranks must agree on passing
    zero-length buffers; a mismatch would leave peers waiting.
    """
    for buf in buffers:
        if buf is not None and buf.nbytes != 0:
            return False
    return True


def _check_same_dtype(
    op: str,
    send_buf: BufferInfo,
    recv_buf: BufferInfo,
    *,
    a_name: str = "send_data",
    b_name: str = "recv_data",
) -> None:
    if send_buf.dtype != recv_buf.dtype:
        raise TypeError(
            f"{op}: arguments '{a_name}' and '{b_name}' must have the same "
            f"dtype; expected {b_name}.dtype == {a_name}.dtype "
            f"({send_buf.dtype}), got {recv_buf.dtype}"
        )


def _check_size(
    op: str,
    arg_name: str,
    info: BufferInfo,
    expected: int,
    expected_desc: str,
) -> None:
    if info.size != expected:
        raise ValueError(
            f"{op}: argument '{arg_name}' has wrong size; expected "
            f"{expected_desc} = {expected} elements, got {info.size} elements "
            f"(shape={info.shape}, dtype={info.dtype})"
        )


def _normalize_counts(counts: Any, *, world_size: int, op: str) -> Tuple[int, ...]:
    if counts is None or isinstance(counts, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"{op}: argument 'counts' must be a sequence of {world_size} "
            f"non-negative integers; got {type(counts).__name__} "
            f"({_short_repr(counts)})"
        )
    try:
        raw = list(counts)
    except TypeError:
        raise TypeError(
            f"{op}: argument 'counts' must be a sequence of {world_size} "
            f"non-negative integers; got {type(counts).__name__} "
            f"({_short_repr(counts)})"
        ) from None
    if len(raw) != world_size:
        raise ValueError(
            f"{op}: argument 'counts' must have length world_size = "
            f"{world_size}; got length {len(raw)} ({_short_repr(raw)})"
        )
    result: List[int] = []
    for i, value in enumerate(raw):
        if type(value) is int and 0 <= value <= _INT32_MAX:
            result.append(value)
            continue
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"{op}: argument 'counts[{i}]' must be an integer >= 0; got "
                f"bool ({value!r})"
            )
        if not isinstance(value, numbers.Integral):
            raise TypeError(
                f"{op}: argument 'counts[{i}]' must be an integer >= 0; got "
                f"{type(value).__name__} ({value!r})"
            )
        value = int(value)
        if value < 0:
            raise ValueError(
                f"{op}: argument 'counts[{i}]' must be >= 0; got {value} "
                f"(counts={result + [value] + [int(v) if isinstance(v, numbers.Integral) else v for v in raw[i + 1 :]]})"
            )
        if value > _INT32_MAX:
            raise ValueError(
                f"{op}: argument 'counts[{i}]' = {value} exceeds INT32_MAX "
                f"({_INT32_MAX}); counts must fit the native 32-bit count type"
            )
        result.append(value)
    return tuple(result)


def validate_counts(
    counts: Any,
    *,
    world_size: int,
    send_size: int,
    recv_size: int,
    backend: str,
    rank: int,
    op: str,
) -> Tuple[int, ...]:
    """Validate reduce_scatter counts for ``backend`` and return them as ints.

    Common rules: sequence of ``world_size`` non-negative ints (bools and
    non-integers rejected, each <= INT32_MAX), ``sum(counts) == send_size`` and
    ``recv_size == counts[rank]``.  With ``backend="nccl"`` all counts must be
    equal (equal-length reduce_scatter; Gloo allows unequal counts).
    """
    _check_backend(backend, op)
    rank, world_size = _check_context(
        op, backend=backend, rank=rank, world_size=world_size
    )
    normalized = _normalize_counts(counts, world_size=world_size, op=op)
    if backend == NCCL and len(set(normalized)) != 1:
        raise ValueError(
            f"{op}: argument 'counts': the nccl backend requires equal counts "
            f"on every rank (reduce_scatter is equal-length only); got "
            f"counts={list(normalized)}; use the gloo backend for unequal counts"
        )
    total = sum(normalized)
    if total != send_size:
        raise ValueError(
            f"{op}: argument 'counts' must sum to the send buffer size; "
            f"expected sum(counts) == {send_size} (send_data elements), got "
            f"sum(counts) == {total} (counts={list(normalized)})"
        )
    if normalized[rank] != recv_size:
        raise ValueError(
            f"{op}: argument 'recv_data' has wrong size for group rank {rank}; "
            f"expected recv_data.size == counts[{rank}] == {normalized[rank]} "
            f"elements, got {recv_size} elements"
        )
    return normalized


# ---------------------------------------------------------------------------
# High-level validators (one per collective)
# ---------------------------------------------------------------------------


def validate_reduce(
    send_data: Any,
    recv_data: Any,
    *,
    op: Any = CollectiveReduceOp.SUM,
    root: Any = 0,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``reduce``; returns ``(send, recv_or_None, reduce_op, root)``."""
    rank, world_size = _check_context(
        "reduce", backend=backend, rank=rank, world_size=world_size, device_id=device_id
    )
    root = validate_root(root, world_size, op="reduce")
    send_buf = resolve_buffer(
        send_data,
        op="reduce",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    reduce_op = validate_reduce_op(op, send_buf, backend, op="reduce")
    if rank != root:
        # Non-root output is ignored; recv_data may be None/read-only/short.
        return send_buf, None, reduce_op, root
    recv_buf = resolve_buffer(
        recv_data,
        op="reduce",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("reduce", send_buf, recv_buf)
    _check_size(
        "reduce",
        "recv_data",
        recv_buf,
        send_buf.size,
        "send_data size (N)",
    )
    check_no_overlap(send_buf, recv_buf, op="reduce", allow_exact=True)
    return send_buf, recv_buf, reduce_op, root


def validate_allreduce(
    send_data: Any,
    recv_data: Any,
    *,
    op: Any = CollectiveReduceOp.SUM,
    algorithm: Any = AllReduceAlgorithm.RING,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``allreduce``; returns ``(send, recv, reduce_op, algorithm)``."""
    _check_context(
        "allreduce",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    send_buf = resolve_buffer(
        send_data,
        op="allreduce",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    recv_buf = resolve_buffer(
        recv_data,
        op="allreduce",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    reduce_op = validate_reduce_op(op, send_buf, backend, op="allreduce")
    algorithm = validate_algorithm(algorithm, backend, op="allreduce")
    _check_same_dtype("allreduce", send_buf, recv_buf)
    _check_size(
        "allreduce",
        "recv_data",
        recv_buf,
        send_buf.size,
        "send_data size (N)",
    )
    check_no_overlap(send_buf, recv_buf, op="allreduce", allow_exact=True)
    return send_buf, recv_buf, reduce_op, algorithm


def validate_gather(
    send_data: Any,
    recv_data: Any,
    *,
    root: Any = 0,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``gather``; returns ``(send, recv_or_None, root)``."""
    rank, world_size = _check_context(
        "gather",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    root = validate_root(root, world_size, op="gather")
    send_buf = resolve_buffer(
        send_data,
        op="gather",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    if rank != root:
        # Non-root output is ignored; recv_data may be None/read-only/short.
        return send_buf, None, root
    recv_buf = resolve_buffer(
        recv_data,
        op="gather",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("gather", send_buf, recv_buf)
    expected = world_size * send_buf.size
    _check_size(
        "gather",
        "recv_data",
        recv_buf,
        expected,
        f"world_size * send_data.size = {world_size} * {send_buf.size} on root rank {root}",
    )
    check_no_overlap(send_buf, recv_buf, op="gather", allow_exact=False)
    return send_buf, recv_buf, root


def validate_allgather(
    send_data: Any,
    recv_data: Any,
    *,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``allgather``; returns ``(send, recv)``."""
    rank, world_size = _check_context(
        "allgather",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    send_buf = resolve_buffer(
        send_data,
        op="allgather",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    recv_buf = resolve_buffer(
        recv_data,
        op="allgather",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("allgather", send_buf, recv_buf)
    expected = world_size * send_buf.size
    _check_size(
        "allgather",
        "recv_data",
        recv_buf,
        expected,
        f"world_size * send_data.size = {world_size} * {send_buf.size}",
    )
    check_no_overlap(send_buf, recv_buf, op="allgather", allow_exact=False)
    return send_buf, recv_buf


def validate_scatter(
    send_data: Any,
    recv_data: Any,
    *,
    root: Any = 0,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``scatter``; returns ``(send_plan_or_None, recv, root)``.

    ``send_plan`` is a tuple of exactly ``world_size`` :class:`BufferInfo`
    slices on root (``ptr`` already offset to that peer's slice) or ``None`` on
    non-root ranks (where ``send_data`` is ignored entirely).  Gloo accepts a
    list/tuple of per-rank buffers only; NCCL additionally accepts one
    C-contiguous device block with ``shape[0] == world_size`` and
    ``size == world_size * recv.size``, returned as the same per-peer plan.
    """
    rank, world_size = _check_context(
        "scatter",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    root = validate_root(root, world_size, op="scatter")
    recv_buf = resolve_buffer(
        recv_data,
        op="scatter",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    if rank != root:
        # Non-root send_data is ignored entirely (None, [], placeholder list).
        return None, recv_buf, root

    n = recv_buf.size
    if isinstance(send_data, (list, tuple)):
        items = list(send_data)
        if len(items) != world_size:
            raise ValueError(
                f"scatter: argument 'send_data' on root rank {root} must contain "
                f"exactly world_size = {world_size} per-rank buffers; got "
                f"{len(items)} buffers"
            )
        plan = []
        for i, item in enumerate(items):
            item_name = f"send_data[{i}]"
            info = resolve_buffer(
                item,
                op="scatter",
                name=item_name,
                backend=backend,
                writable=False,
                device_id=device_id,
            )
            _check_same_dtype(
                "scatter", recv_buf, info, a_name="recv_data", b_name=item_name
            )
            _check_size(
                "scatter",
                item_name,
                info,
                n,
                "recv_data.size (N, elements per slice)",
            )
            check_no_overlap(
                info,
                recv_buf,
                op="scatter",
                allow_exact=False,
                a_name=item_name,
                b_name="recv_data",
            )
            plan.append(info)
        return tuple(plan), recv_buf, root

    if isinstance(send_data, np.ndarray) or _is_device_array(send_data):
        if backend == GLOO:
            raise TypeError(
                f"scatter: argument 'send_data' with the gloo backend must be a "
                f"list or tuple of {world_size} per-rank buffers; a single "
                f"contiguous block is only accepted by the nccl backend, got "
                f"{_describe_value(send_data)}"
            )
        block = resolve_buffer(
            send_data,
            op="scatter",
            name="send_data",
            backend=backend,
            writable=False,
            device_id=device_id,
        )
        _check_same_dtype(
            "scatter", recv_buf, block, a_name="recv_data", b_name="send_data"
        )
        if len(block.shape) < 1 or block.shape[0] != world_size:
            raise ValueError(
                f"scatter: argument 'send_data' block form requires "
                f"shape[0] == world_size = {world_size}; got shape="
                f"{block.shape} (dtype={block.dtype}); pass either a list of "
                f"{world_size} buffers or one block of shape ({world_size}, ...)"
            )
        expected = world_size * n
        _check_size(
            "scatter",
            "send_data",
            block,
            expected,
            f"world_size * recv_data.size = {world_size} * {n}",
        )
        check_no_overlap(block, recv_buf, op="scatter", allow_exact=False)
        chunk = block.size // world_size
        itemsize = block.itemsize
        slice_shape = tuple(int(d) for d in block.shape[1:])
        if _shape_product(slice_shape) != chunk:
            slice_shape = (chunk,)
        plan = []
        for i in range(world_size):
            ptr = block.ptr + i * chunk * itemsize
            array = block.array
            try:
                candidate = block.array[i]
                if _pointer_of(candidate) == ptr:
                    array = candidate
            except Exception:  # pragma: no cover - exotic duck-typed arrays
                pass
            plan.append(
                BufferInfo(
                    array=array,
                    ptr=ptr,
                    size=chunk,
                    dtype=block.dtype,
                    nbytes=chunk * itemsize,
                    shape=slice_shape,
                    is_device=block.is_device,
                    writable=block.writable,
                )
            )
        return tuple(plan), recv_buf, root

    expected_kind = (
        f"a list/tuple of {world_size} per-rank buffers or a C-contiguous block "
        f"with shape[0] == {world_size}"
        if backend == NCCL
        else f"a list/tuple of {world_size} per-rank buffers"
    )
    raise TypeError(
        f"scatter: argument 'send_data' on root rank {root} must be "
        f"{expected_kind}; got {type(send_data).__name__} "
        f"({_short_repr(send_data)})"
    )


def gloo_reduce_scatter_max_elements(itemsize: Any) -> int:
    """Maximum element count for Gloo ``reduce_scatter`` with ``itemsize``.

    Gloo's ``ReduceScatterHalvingDoubling`` stores the byte count
    ``count_ * sizeof(T)`` in a signed 32-bit ``int`` (and uses ``int``
    element counts).  The real limit is therefore
    ``min(INT_MAX, INT_MAX // itemsize) = INT_MAX // itemsize``.

    Exposed as a pure arithmetic helper so tests can check the boundary and
    boundary+1 for every dtype without allocating a huge native buffer (F06).
    """
    if isinstance(itemsize, bool) or not isinstance(itemsize, numbers.Integral):
        raise TypeError(
            f"gloo_reduce_scatter_max_elements: itemsize must be a positive int; "
            f"got {type(itemsize).__name__} ({itemsize!r})"
        )
    itemsize = int(itemsize)
    if itemsize <= 0:
        raise ValueError(
            f"gloo_reduce_scatter_max_elements: itemsize must be >= 1; got {itemsize}"
        )
    return _INT32_MAX // itemsize


def validate_gloo_reduce_scatter_size(
    size: Any, itemsize: Any, dtype: Any = None, *, op: str = "reduce_scatter"
) -> None:
    """Pure check of the Gloo reduce_scatter INT_MAX byte/element limits (F06).

    Kept separate from buffer resolution so boundary tests can exercise it for
    huge sizes without allocating huge buffers.
    """
    if isinstance(size, bool) or not isinstance(size, numbers.Integral):
        raise TypeError(
            f"{op}: size must be a non-negative int; got {type(size).__name__}"
        )
    size = int(size)
    if size < 0:
        raise ValueError(f"{op}: size must be >= 0; got {size}")
    if size > _INT32_MAX:
        raise ValueError(
            f"{op}: size {size} exceeds INT_MAX ({_INT32_MAX}); Gloo "
            f"reduce_scatter counts are signed 32-bit ints"
        )
    itemsize = int(itemsize)
    max_elements = gloo_reduce_scatter_max_elements(itemsize)
    if size > max_elements:
        dtype_text = f" of {dtype}" if dtype is not None else ""
        raise ValueError(
            f"{op}: {size} elements{dtype_text} ({size * itemsize} bytes) "
            f"exceed INT_MAX for Gloo reduce_scatter; count * sizeof(T) must "
            f"fit a signed 32-bit int, so at most {max_elements} elements "
            f"({max_elements * itemsize} bytes) are supported for this dtype"
        )


def validate_reduce_scatter(
    send_data: Any,
    recv_data: Any,
    counts: Any,
    *,
    op: Any = CollectiveReduceOp.SUM,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    inplace: Any = False,
    device_id: Optional[int] = None,
):
    """Validate ``reduce_scatter``; returns ``(send, recv, counts, reduce_op)``."""
    rank, world_size = _check_context(
        "reduce_scatter",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    inplace_flag = validate_inplace(inplace, backend, op="reduce_scatter")
    send_buf = resolve_buffer(
        send_data,
        op="reduce_scatter",
        name="send_data",
        backend=backend,
        writable=inplace_flag,
        device_id=device_id,
    )
    recv_buf = resolve_buffer(
        recv_data,
        op="reduce_scatter",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("reduce_scatter", send_buf, recv_buf)
    reduce_op = validate_reduce_op(op, send_buf, backend, op="reduce_scatter")
    normalized = validate_counts(
        counts,
        world_size=world_size,
        send_size=send_buf.size,
        recv_size=recv_buf.size,
        backend=backend,
        rank=rank,
        op="reduce_scatter",
    )
    if backend == GLOO:
        # F06: Gloo's ReduceScatterHalvingDoubling stores
        # ``bytes_(count_ * sizeof(T))`` in an ``int`` (and counts are ints).
        # The element count alone fitting INT_MAX is not enough: 2**29 float32
        # elements = 2 GiB passes that check but overflows the int byte count.
        try:
            validate_gloo_reduce_scatter_size(
                send_buf.size, send_buf.itemsize, send_buf.dtype
            )
        except ValueError as exc:
            raise ValueError(f"reduce_scatter: argument 'send_data': {exc}") from None
    if inplace_flag:
        offset = sum(normalized[:rank]) * send_buf.itemsize
        expected_ptr = send_buf.ptr + offset
        if (
            recv_buf.ptr != expected_ptr
            or recv_buf.size != normalized[rank]
            or recv_buf.dtype != send_buf.dtype
        ):
            raise ValueError(
                f"reduce_scatter: argument 'recv_data' with inplace=True must be "
                f"exactly the group rank's contiguous slice of send_data: "
                f"expected recv.ptr == send.ptr + sum(counts[:{rank}]) * "
                f"itemsize == {expected_ptr} and recv.size == counts[{rank}] == "
                f"{normalized[rank]}; got recv.ptr={recv_buf.ptr}, "
                f"recv.size={recv_buf.size}, recv.dtype={recv_buf.dtype}"
            )
    else:
        check_no_overlap(send_buf, recv_buf, op="reduce_scatter", allow_exact=False)
    return send_buf, recv_buf, normalized, reduce_op


def validate_alltoall(
    send_data: Any,
    recv_data: Any,
    *,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``alltoall``; returns ``(send, recv)``.

    The buffers are flat contiguous blocks; each buffer is split into
    ``world_size`` equal contiguous chunks of ``size // world_size`` elements
    in peer order 0..P-1.
    """
    rank, world_size = _check_context(
        "alltoall",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    send_buf = resolve_buffer(
        send_data,
        op="alltoall",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    recv_buf = resolve_buffer(
        recv_data,
        op="alltoall",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("alltoall", send_buf, recv_buf)
    _check_size(
        "alltoall",
        "recv_data",
        recv_buf,
        send_buf.size,
        "send_data size (N)",
    )
    if send_buf.size % world_size != 0:
        raise ValueError(
            f"alltoall: argument 'send_data' size must be divisible by "
            f"world_size = {world_size}; got {send_buf.size} elements "
            f"({send_buf.size} % {world_size} == {send_buf.size % world_size})"
        )
    check_no_overlap(send_buf, recv_buf, op="alltoall", allow_exact=False)
    return send_buf, recv_buf


def validate_broadcast(
    send_data: Any,
    recv_data: Any,
    *,
    root: Any = 0,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate ``broadcast``; returns ``(send_or_None, recv, root)``.

    Non-root ranks ignore ``send_data`` (returned as ``None``).  Root may pass
    ``send_data=None`` to use ``recv_data`` as the source, or a buffer of the
    same dtype and size; the exact same buffer is allowed for root.
    """
    rank, world_size = _check_context(
        "broadcast",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    root = validate_root(root, world_size, op="broadcast")
    recv_buf = resolve_buffer(
        recv_data,
        op="broadcast",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    if rank != root:
        # Non-root send_data is ignored entirely.
        return None, recv_buf, root
    send_buf = resolve_buffer(
        send_data,
        op="broadcast",
        name="send_data",
        backend=backend,
        writable=False,
        allow_none=True,
        device_id=device_id,
    )
    if send_buf is None:
        return None, recv_buf, root
    _check_same_dtype("broadcast", send_buf, recv_buf)
    _check_size(
        "broadcast",
        "send_data",
        send_buf,
        recv_buf.size,
        "recv_data size (N)",
    )
    check_no_overlap(send_buf, recv_buf, op="broadcast", allow_exact=True)
    return send_buf, recv_buf, root


def validate_allgatherv(
    send_data: Any,
    recv_data: Any,
    counts: Any,
    *,
    backend: str = GLOO,
    rank: int = 0,
    world_size: int = 1,
    device_id: Optional[int] = None,
):
    """Validate the low-level Gloo ``allgatherv`` helper.

    Returns ``(send, recv, counts)``.  ``counts`` has length ``world_size``,
    each entry is a non-negative int <= INT32_MAX, ``sum(counts) ==
    recv.size`` and ``send.size == counts[rank]``.  Only the gloo backend has
    an allgatherv implementation.
    """
    _check_backend(backend, "allgatherv")
    rank, world_size = _check_context(
        "allgatherv",
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    if backend == NCCL:
        raise NotImplementedError(
            "allgatherv: only available with the gloo backend; the nccl backend "
            "has no allgatherv binding"
        )
    send_buf = resolve_buffer(
        send_data,
        op="allgatherv",
        name="send_data",
        backend=backend,
        writable=False,
        device_id=device_id,
    )
    recv_buf = resolve_buffer(
        recv_data,
        op="allgatherv",
        name="recv_data",
        backend=backend,
        writable=True,
        device_id=device_id,
    )
    _check_same_dtype("allgatherv", send_buf, recv_buf)
    normalized = _normalize_counts(counts, world_size=world_size, op="allgatherv")
    total = sum(normalized)
    if total != recv_buf.size:
        raise ValueError(
            f"allgatherv: argument 'counts' must sum to the receive buffer size; "
            f"expected sum(counts) == {recv_buf.size} (recv_data elements), got "
            f"sum(counts) == {total} (counts={list(normalized)})"
        )
    if send_buf.size != normalized[rank]:
        raise ValueError(
            f"allgatherv: argument 'send_data' has wrong size for group rank "
            f"{rank}; expected send_data.size == counts[{rank}] == "
            f"{normalized[rank]} elements, got {send_buf.size} elements "
            f"(shape={send_buf.shape})"
        )
    check_no_overlap(send_buf, recv_buf, op="allgatherv", allow_exact=False)
    return send_buf, recv_buf, normalized


# ---------------------------------------------------------------------------
# Legacy helpers (kept for compatibility)
# ---------------------------------------------------------------------------


def convert_data_to_np_array(data):
    if isinstance(data, np.ndarray):
        return data
    else:
        return np.frombuffer(data, dtype="u1")


def convert_data_to_cp_array(data):
    if isinstance(data, cupy.ndarray):
        return data
    else:
        return cupy.frombuffer(data, dtype="u1")


def get_rank_address_via_env(env_key: str, err_message: str) -> str:
    address = os.environ.get(env_key, None)
    if address is None:
        raise RuntimeError(err_message)
    return address
