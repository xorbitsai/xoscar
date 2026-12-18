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
"""Regression tests for review-round-2 findings R08 and R11 (utils validation).

R08: a non-empty CUDA buffer with pointer 0 must be rejected before any
native/adapter call; the addressed byte range must fit the signed 64-bit
pointer range; true zero-length buffers may keep a null pointer and
non-participating placeholders are still ignored.

R11: CUDA-array-interface stride validation must ignore the stride of
dimensions with length <= 1 (and any stride values of zero-element arrays),
because those strides do not change element order.  CuPy 14 exports
``strides=None`` for C-contiguous arrays even when a length-1 dimension of a
view carries a non-standard stride.
"""
from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace
from typing import Any, Optional, Tuple

import numpy as np
import pytest

from .. import utils as collective_utils
from ..process_group import ProcessGroupNCCL

_INT64_MAX = 2**63 - 1


# ---------------------------------------------------------------------------
# Complete CUDA-array-interface fake (CuPy 14 shaped)
# ---------------------------------------------------------------------------
class _FakeData:
    def __init__(self, ptr: int) -> None:
        self.ptr = ptr


class _FakeDevice:
    def __init__(self, device_id: int) -> None:
        self.id = device_id


class _FakeFlags:
    def __init__(self, c_contiguous: bool = True, writeable: bool = True) -> None:
        self.c_contiguous = c_contiguous
        self.writeable = writeable


def _default_c_strides(shape: Tuple[int, ...], itemsize: int) -> Tuple[int, ...]:
    expected = int(itemsize)
    out = []
    for dim in reversed(tuple(shape)):
        out.append(expected)
        expected *= dim
    return tuple(reversed(out))


class FakeCupyArray:
    """Duck-typed CUDA array with an explicit interface/attr stride split.

    Mirrors CuPy 14: a C-contiguous array exports
    ``__cuda_array_interface__["strides"] = None`` while ``.strides`` still
    holds one byte stride per dimension (which may be arbitrary for a
    length-1 dimension of a view).
    """

    def __init__(
        self,
        shape: Tuple[int, ...] = (4,),
        dtype: Any = np.float32,
        *,
        ptr: int = 0x1000,
        device_id: int = 0,
        writeable: bool = True,
        c_contiguous: bool = True,
        cai_strides: Optional[Tuple[int, ...]] = None,
        attr_strides: Optional[Tuple[int, ...]] = None,
    ) -> None:
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self.size = int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1
        self.nbytes = self.size * int(self.dtype.itemsize)
        self.ndim = len(self.shape)
        self.ptr = int(ptr)
        self.strides = (
            tuple(int(s) for s in attr_strides)
            if attr_strides is not None
            else _default_c_strides(self.shape, int(self.dtype.itemsize))
        )
        self.data = _FakeData(self.ptr)
        self.device = _FakeDevice(int(device_id))
        self.device_id = int(device_id)
        self.flags = _FakeFlags(c_contiguous=c_contiguous, writeable=writeable)
        self.__cuda_array_interface__ = {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.ptr, not bool(writeable)),
            "version": 3,
            "strides": cai_strides,
        }


def _device(shape: Tuple[int, ...] = (4,), dtype: Any = np.float32, **kwargs: Any):
    return FakeCupyArray(shape, dtype, **kwargs)


def _check_null_pointer_message(excinfo: pytest.ExceptionInfo, *, name: str) -> None:
    message = str(excinfo.value)
    assert "allreduce" in message
    assert f"'{name}'" in message
    assert "null pointer" in message
    assert "size=4" in message
    assert "float32" in message
    assert "cannot use a null pointer" in message


# ---------------------------------------------------------------------------
# R08 — null pointer and 64-bit address range
# ---------------------------------------------------------------------------
def test_r08_nonempty_null_pointer_rejected_for_send_and_recv():
    null = _device((4,), ptr=0)
    good_send = _device((4,), ptr=0x1000)
    good_recv = _device((4,), ptr=0x2000)

    with pytest.raises(ValueError) as excinfo:
        collective_utils.validate_allreduce(
            null, good_recv, backend="nccl", device_id=0
        )
    _check_null_pointer_message(excinfo, name="send_data")

    with pytest.raises(ValueError) as excinfo:
        collective_utils.validate_allreduce(
            good_send, null, backend="nccl", device_id=0
        )
    _check_null_pointer_message(excinfo, name="recv_data")

    # The lower-level resolver reports the same error for both directions.
    for name, writable in (("send_data", False), ("recv_data", True)):
        with pytest.raises(ValueError) as excinfo:
            collective_utils.resolve_buffer(
                null,
                op="allreduce",
                name=name,
                backend="nccl",
                writable=writable,
                device_id=0,
            )
        _check_null_pointer_message(excinfo, name=name)


def test_r08_null_pointer_rejected_before_nccl_adapter_is_called():
    null = _device((4,), ptr=0, device_id=0)
    good = _device((4,), ptr=0x3000, device_id=0)
    adapter_calls = []

    class _SpyAdapter:
        def all_reduce(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover
            adapter_calls.append((args, kwargs))

    # Only the attributes consulted by ``_check_ready``/``allreduce`` are
    # needed; the null-pointer failure must happen before the adapter call.
    pg = object.__new__(ProcessGroupNCCL)
    pg._state = "open"
    pg._closed = False
    pg._failed = False
    pg._fail_reason = None
    pg._adapter = _SpyAdapter()
    pg._rank = 0
    pg._world_size = 1
    pg._device_id = 0
    pg._group_name = None
    # The op-lock/device-context decorator only needs to be enterable; the
    # null-pointer ValueError must be raised before the adapter is reached.
    pg._op_lock = threading.RLock()
    pg._device_context = contextlib.nullcontext

    with pytest.raises(ValueError, match="null pointer"):
        ProcessGroupNCCL.allreduce(pg, null, null)
    with pytest.raises(ValueError, match="null pointer"):
        ProcessGroupNCCL.allreduce(pg, good, null)
    with pytest.raises(ValueError, match="null pointer"):
        ProcessGroupNCCL.allreduce(pg, null, good)
    assert adapter_calls == []


def test_r08_pointer_plus_nbytes_must_fit_signed_64_bit_range():
    # shape (4,) float32 -> 16 bytes.  ptr + 16 == INT64_MAX + 1 is the
    # exclusive end of the last addressable byte and must remain valid.
    last_valid_ptr = _INT64_MAX - 15
    valid = _device((4,), np.float32, ptr=last_valid_ptr)
    good = _device((4,), np.float32, ptr=0x2000)
    sb, rb, *_ = collective_utils.validate_allreduce(
        valid, good, backend="nccl", device_id=0
    )
    assert sb.ptr == last_valid_ptr and sb.nbytes == 16
    assert rb.ptr == 0x2000

    # Four bytes past the top of the signed 64-bit address range.
    overflowing_ptr = _INT64_MAX - 11
    overflow = _device((4,), np.float32, ptr=overflowing_ptr)
    for send, recv, name in (
        (overflow, good, "send_data"),
        (good, overflow, "recv_data"),
    ):
        with pytest.raises(ValueError) as excinfo:
            collective_utils.validate_allreduce(
                send, recv, backend="nccl", device_id=0
            )
        message = str(excinfo.value)
        assert "overflow" in message and "pointer" in message
        assert f"'{name}'" in message
        assert "size=4" in message and "float32" in message
        assert str(overflowing_ptr + 16 - 1) in message

    # resolve_buffer rejects the same range at the lower level.
    with pytest.raises(ValueError, match="overflow"):
        collective_utils.resolve_buffer(
            overflow,
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=0,
        )


def test_r08_zero_length_null_pointer_is_allowed():
    empty_send = _device((0,), ptr=0)
    empty_recv = _device((0,), ptr=0)
    sb, rb, *_ = collective_utils.validate_allreduce(
        empty_send, empty_recv, backend="nccl", device_id=0
    )
    assert sb.size == 0 and rb.size == 0
    assert sb.ptr == 0 and rb.ptr == 0
    assert sb.nbytes == 0 and rb.nbytes == 0
    assert collective_utils.is_noop(sb, rb)

    info = collective_utils.resolve_buffer(
        empty_send,
        op="allreduce",
        name="send_data",
        backend="nccl",
        device_id=0,
    )
    assert info.size == 0 and info.ptr == 0 and info.nbytes == 0

    # Zero-length multi-dimensional buffers also have no elements to order.
    z = _device((0, 4), ptr=0)
    sb, rb, *_ = collective_utils.validate_allreduce(
        z, z, backend="nccl", device_id=0
    )
    assert sb.size == 0 and sb.shape == (0, 4)
    assert collective_utils.is_noop(sb, rb)

    # A zero-length buffer may also carry a non-null, in-range pointer,
    # including one at the top of the signed 64-bit address range.
    top_ptr = _INT64_MAX - 3  # naturally 4-byte aligned for float32
    top = _device((0,), ptr=top_ptr)
    info = collective_utils.resolve_buffer(
        top, op="allreduce", name="send_data", backend="nccl", device_id=0
    )
    assert info.size == 0 and info.ptr == top_ptr and info.nbytes == 0


def test_r08_host_numpy_path_also_rejects_null_and_overflowing_pointers():
    # ``resolve_buffer`` adds the same defence-in-depth checks for the host
    # numpy path (real ndarrays never have a null pointer for non-empty data,
    # so a subclass exposes a synthetic pointer).  A zero-length numpy array
    # is unaffected (see the zero-length test above).
    class _NullPtrArray(np.ndarray):
        @property
        def ctypes(self):
            return SimpleNamespace(data=0)

    class _OverflowPtrArray(np.ndarray):
        @property
        def ctypes(self):
            return SimpleNamespace(data=_INT64_MAX - 3)

    null = np.zeros(4, dtype=np.float32).view(_NullPtrArray)
    with pytest.raises(ValueError, match="null pointer"):
        collective_utils.resolve_buffer(
            null, op="allreduce", name="send_data", backend="gloo"
        )
    with pytest.raises(ValueError, match="null pointer"):
        collective_utils.validate_allreduce(
            null, np.zeros(4, dtype=np.float32), backend="gloo"
        )

    overflowing = np.zeros(4, dtype=np.float32).view(_OverflowPtrArray)
    with pytest.raises(ValueError, match="overflow"):
        collective_utils.resolve_buffer(
            overflowing, op="allreduce", name="send_data", backend="gloo"
        )


def test_r08_nonparticipating_null_pointer_placeholders_still_ignored():
    null = _device((4,), ptr=0)
    good = _device((4,), ptr=0x1000)
    recv_good = _device((4,), ptr=0x2000)

    # recv is ignored on non-root reduce/gather.
    send_buf, recv_buf, _op, root = collective_utils.validate_reduce(
        good, null, root=0, rank=1, world_size=2, backend="nccl", device_id=0
    )
    assert recv_buf is None and root == 0 and send_buf.ptr == 0x1000

    send_buf, recv_buf, root = collective_utils.validate_gather(
        good, null, root=0, rank=1, world_size=2, backend="nccl", device_id=0
    )
    assert recv_buf is None

    # send is ignored on non-root scatter/broadcast.
    plan, recv_buf, root = collective_utils.validate_scatter(
        null, recv_good, root=0, rank=1, world_size=2, backend="nccl", device_id=0
    )
    assert plan is None and recv_buf.ptr == 0x2000

    send_buf, recv_buf, root = collective_utils.validate_broadcast(
        null, recv_good, root=0, rank=1, world_size=2, backend="nccl", device_id=0
    )
    assert send_buf is None and recv_buf.ptr == 0x2000


# ---------------------------------------------------------------------------
# R11 — length-1 dimensions and zero-size layouts
# ---------------------------------------------------------------------------
def test_r11_length_one_dimension_arbitrary_stride_accepted():
    # CuPy 14 shape: C-contiguous array with interface strides=None while a
    # length-1 dimension carries an arbitrary object stride.
    send = _device((1, 4), np.float32, ptr=0x1000, attr_strides=(4096, 4))
    recv = _device((1, 4), np.float32, ptr=0x2000, attr_strides=(8192, 4))
    assert send.__cuda_array_interface__["strides"] is None
    assert send.flags.c_contiguous is True

    info = collective_utils._validate_device_buffer(
        send, op="allreduce", name="send_data", device_id=0, writable=False
    )
    assert info["contiguous"] is True
    assert info["size"] == 4
    assert info["ptr"] == 0x1000
    assert info["shape"] == (1, 4)

    buf = collective_utils.resolve_buffer(
        send, op="allreduce", name="send_data", backend="nccl", device_id=0
    )
    assert buf.size == 4 and buf.ptr == 0x1000 and buf.shape == (1, 4)

    sb, rb, *_ = collective_utils.validate_allreduce(
        send, recv, backend="nccl", device_id=0
    )
    assert sb.size == 4 and rb.size == 4 and sb.shape == (1, 4)

    # The arbitrary stride can sit at any length-1 dimension, including in
    # the middle of the shape or on a one-element 1-D buffer.
    for shape, attr_strides in (
        ((4, 1), (4, 4096)),
        ((2, 1, 3), (12, 4096, 4)),
        ((1, 1, 4), (4096, 8192, 4)),
        ((1,), (128,)),
    ):
        arr = _device(shape, ptr=0x3000, attr_strides=attr_strides)
        info = collective_utils._validate_device_buffer(
            arr, op="allreduce", name="send_data", device_id=0, writable=False
        )
        assert info["contiguous"] is True, (shape, attr_strides)
        assert info["size"] == int(np.prod(shape))


def test_r11_explicit_interface_strides_ignore_length_one_dimensions():
    # Non-None interface strides: dimensions with size > 1 still have to
    # match the expected C stride; length-1 dimensions (and attr/interface
    # differences on them) are ignored.
    for cai, attr in (
        ((4096, 4), (4096, 4)),
        ((4096, 4), (8192, 4)),
        ((16, 4), (4096, 4)),
    ):
        arr = _device((1, 4), ptr=0x1000, cai_strides=cai, attr_strides=attr)
        info = collective_utils._validate_device_buffer(
            arr, op="allreduce", name="send_data", device_id=0, writable=False
        )
        assert info["contiguous"] is True, (cai, attr)
        buf = collective_utils.resolve_buffer(
            arr, op="allreduce", name="send_data", backend="nccl", device_id=0
        )
        assert buf.size == 4

    # Ordinary explicit contiguous strides still work.
    arr = _device((2, 3), ptr=0x1000, cai_strides=(12, 4), attr_strides=(12, 4))
    info = collective_utils._validate_device_buffer(
        arr, op="allreduce", name="send_data", device_id=0, writable=False
    )
    assert info["contiguous"] is True


def test_r11_noncontiguous_stride_on_multi_element_dim_rejected():
    # attr strides (16, 8) for shape (1, 4) float32: the length-4 dimension
    # has stride 8 instead of the required 4 -> elements are not contiguous.
    bad_attr = _device((1, 4), ptr=0x1000, attr_strides=(16, 8))
    info = collective_utils._validate_device_buffer(
        bad_attr, op="allreduce", name="send_data", device_id=0, writable=False
    )
    assert info["contiguous"] is False
    with pytest.raises(ValueError, match="C-contiguous"):
        collective_utils.resolve_buffer(
            bad_attr, op="allreduce", name="send_data", backend="nccl", device_id=0
        )

    # The same layout declared through explicit interface strides.
    bad_cai = _device(
        (1, 4), ptr=0x1000, cai_strides=(16, 8), attr_strides=(16, 8)
    )
    with pytest.raises(ValueError, match="C-contiguous"):
        collective_utils.validate_allreduce(
            bad_cai, _device((1, 4), ptr=0x2000), backend="nccl", device_id=0
        )

    # A real non-contiguous (2, 3) layout: columns are 8 bytes apart.
    bad_2d = _device((2, 3), ptr=0x1000, attr_strides=(24, 8))
    with pytest.raises(ValueError, match="C-contiguous"):
        collective_utils.resolve_buffer(
            bad_2d, op="allreduce", name="send_data", backend="nccl", device_id=0
        )

    # Attr strides disagreeing with explicit interface strides on the
    # length-4 dimension are still rejected.
    mismatch = _device(
        (1, 4), ptr=0x1000, cai_strides=(16, 4), attr_strides=(16, 8)
    )
    with pytest.raises(ValueError, match="strides"):
        collective_utils.resolve_buffer(
            mismatch, op="allreduce", name="send_data", backend="nccl", device_id=0
        )

    # flags.c_contiguous=False still rejects an otherwise C-contiguous layout.
    flagged = _device(
        (1, 4), ptr=0x1000, attr_strides=(16, 4), c_contiguous=False
    )
    with pytest.raises(ValueError, match="C-contiguous"):
        collective_utils.resolve_buffer(
            flagged, op="allreduce", name="send_data", backend="nccl", device_id=0
        )


def test_r11_zero_size_has_no_stride_constraints():
    # Attr strides that would be non-contiguous for a non-empty array are
    # irrelevant when size == 0.
    zero = _device((0, 4), ptr=0, attr_strides=(999, 123), c_contiguous=True)
    info = collective_utils._validate_device_buffer(
        zero, op="allreduce", name="send_data", device_id=0, writable=False
    )
    assert info["contiguous"] is True and info["size"] == 0

    # Explicit interface strides, even disagreeing with attr strides on a
    # size>1 dimension, are accepted for a zero-size array.
    zero_explicit = _device(
        (0, 4),
        ptr=0x1000,
        cai_strides=(0, 8),
        attr_strides=(16, 8),
        c_contiguous=True,
    )
    assert zero_explicit.size == 0
    buf = collective_utils.resolve_buffer(
        zero_explicit,
        op="allreduce",
        name="send_data",
        backend="nccl",
        device_id=0,
    )
    assert buf.size == 0 and buf.nbytes == 0

    z1 = _device((0,), ptr=0)
    z2 = _device((0,), ptr=0)
    sb, rb, *_ = collective_utils.validate_allreduce(
        z1, z2, backend="nccl", device_id=0
    )
    assert sb.size == 0 and rb.size == 0
    assert collective_utils.is_noop(sb, rb)


def test_r11_zero_dim_and_stride_tuple_length_validation():
    scalar = _device((), np.float32, ptr=0x1000)
    info = collective_utils._validate_device_buffer(
        scalar, op="allreduce", name="send_data", device_id=0, writable=False
    )
    assert info["contiguous"] is True
    assert info["size"] == 1
    assert info["shape"] == ()
    sb, rb, *_ = collective_utils.validate_allreduce(
        scalar,
        _device((), np.float32, ptr=0x2000),
        backend="nccl",
        device_id=0,
    )
    assert sb.size == 1 and rb.size == 1

    scalar_explicit = _device(
        (), np.float32, ptr=0x1000, cai_strides=(), attr_strides=()
    )
    assert collective_utils.resolve_buffer(
        scalar_explicit,
        op="allreduce",
        name="send_data",
        backend="nccl",
        device_id=0,
    ).size == 1

    # Stride tuples must still have one entry per dimension.
    wrong_attr = _device((1, 4), ptr=0x1000, attr_strides=(4,))
    with pytest.raises(ValueError, match="match shape"):
        collective_utils.resolve_buffer(
            wrong_attr,
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=0,
        )
    wrong_cai = _device(
        (1, 4), ptr=0x1000, cai_strides=(4,), attr_strides=(4,)
    )
    with pytest.raises(ValueError, match="match shape"):
        collective_utils.resolve_buffer(
            wrong_cai,
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=0,
        )
