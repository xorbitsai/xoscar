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
"""T04: shared validation layer and Gloo ProcessGroup boundary tests.

These tests are pure Python: no Gloo store/context is created and no native
collective is issued.  A fake ``xp`` module records native calls so we can
assert both pointer/tag/algorithm pass-through on the normal path and **zero**
native calls for every invalid input.
"""
import array
import asyncio

import numpy as np
import pytest

from .. import process_group as pg_module
from .. import utils as collective_utils
from ..common import (
    AllReduceAlgorithm,
    AllReduceAlgorithmMappingGloo,
    CollectiveReduceOp,
    ReduceOpMappingGloo,
    TypeMappingGloo,
)
from ..process_group import ProcessGroup, ProcessGroupGloo
from ..utils import (
    BufferInfo,
    check_no_overlap,
    is_noop,
    normalize_group_name,
    resolve_buffer,
    validate_algorithm,
    validate_allgather,
    validate_allgatherv,
    validate_allreduce,
    validate_alltoall,
    validate_broadcast,
    validate_counts,
    validate_gather,
    validate_inplace,
    validate_reduce,
    validate_reduce_op,
    validate_reduce_scatter,
    validate_root,
    validate_scatter,
    validate_stream,
    validate_tag,
)

SUPPORTED_DTYPES = [
    np.int8,
    np.uint8,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
]
INTEGER_DTYPES = SUPPORTED_DTYPES[:6]
FLOAT_DTYPES = SUPPORTED_DTYPES[6:]


# ---------------------------------------------------------------------------
# Fake CUDA device arrays (duck-typed, no CuPy required)
# ---------------------------------------------------------------------------


class _FakeData:
    def __init__(self, ptr):
        self.ptr = ptr


class _FakeDevice:
    def __init__(self, device_id):
        self.id = device_id


class _FakeFlags:
    def __init__(self, c_contiguous=True, writeable=True):
        self.c_contiguous = c_contiguous
        self.writeable = writeable


class FakeDeviceArray:
    """Minimal duck-typed CUDA array with a real host pointer for validation."""

    def __init__(
        self,
        array,
        device_id=0,
        *,
        c_contiguous=True,
        writeable=True,
        size=None,
        ptr=None,
    ):
        self._array = np.asarray(array)
        self.data = _FakeData(self._array.ctypes.data if ptr is None else ptr)
        self.dtype = self._array.dtype
        self.shape = self._array.shape
        self.strides = self._array.strides
        self.size = self._array.size if size is None else size
        self.flags = _FakeFlags(c_contiguous=c_contiguous, writeable=writeable)
        self.device = _FakeDevice(device_id)
        self.__cuda_array_interface__ = {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.data.ptr, not bool(writeable)),
            "version": 3,
            "strides": None if c_contiguous else self.strides,
        }

    def __getitem__(self, index):
        return FakeDeviceArray(
            self._array[index],
            self.device.id,
            c_contiguous=self.flags.c_contiguous,
            writeable=self.flags.writeable,
        )


def fake_device(array, device_id=0, **kwargs):
    return FakeDeviceArray(array, device_id, **kwargs)


def _raises(exc_type, func, *fragments):
    with pytest.raises(exc_type) as excinfo:
        func()
    message = str(excinfo.value)
    for fragment in fragments:
        assert fragment in message, f"{fragment!r} not in {message!r}"
    return message


# ---------------------------------------------------------------------------
# BufferInfo / resolve_buffer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_numpy_metadata_matches_general_validator(dtype, monkeypatch):
    if collective_utils._describe_numpy is None:
        pytest.skip("optional buffer extension not built")
    data = np.arange(12, dtype=dtype).reshape(3, 4)
    kwargs = dict(op="broadcast", name="recv_data", backend="gloo")
    fast = resolve_buffer(data, writable=True, **kwargs)
    data.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        resolve_buffer(data, writable=True, **kwargs)
    assert not resolve_buffer(data, **kwargs).writable
    data.flags.writeable = True
    monkeypatch.setattr(collective_utils, "_describe_numpy", None)
    slow = resolve_buffer(data, writable=True, **kwargs)
    # Compare metadata explicitly instead of dataclass equality: the dataclass
    # contains the ndarray, and tuple equality on arrays raises "truth value
    # is ambiguous" on some Python builds (e.g. 3.14 free-threaded).
    assert (
        fast.ptr,
        fast.size,
        fast.dtype,
        fast.nbytes,
        fast.shape,
        fast.is_device,
        fast.writable,
    ) == (
        slow.ptr,
        slow.size,
        slow.dtype,
        slow.nbytes,
        slow.shape,
        slow.is_device,
        slow.writable,
    )
    assert fast.array is slow.array is data


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_allreduce_all_supported_dtypes_zero_copy(dtype):
    send = np.arange(8, dtype=dtype)
    recv = np.zeros(8, dtype=dtype)
    send_buf, recv_buf, reduce_op, algorithm = validate_allreduce(send, recv)
    assert isinstance(send_buf, BufferInfo)
    assert send_buf.ptr == send.ctypes.data
    assert recv_buf.ptr == recv.ctypes.data
    assert send_buf.array is send and recv_buf.array is recv  # zero-copy
    assert send_buf.size == 8 and recv_buf.size == 8
    assert send_buf.nbytes == send.nbytes == 8 * np.dtype(dtype).itemsize
    assert send_buf.dtype == np.dtype(dtype)
    assert send_buf.shape == (8,)
    assert send_buf.is_device is False and send_buf.writable is True
    assert send_buf.itemsize == np.dtype(dtype).itemsize
    assert reduce_op is CollectiveReduceOp.SUM
    assert algorithm is AllReduceAlgorithm.RING


def test_raw_buffers_are_uint8():
    send = bytearray(range(8))
    recv = bytearray(8)
    send_buf, recv_buf, *_ = validate_allreduce(send, recv)
    assert send_buf.dtype == np.dtype(np.uint8)
    assert send_buf.size == 8 and send_buf.nbytes == 8
    assert send_buf.ptr == np.frombuffer(send, dtype=np.uint8).ctypes.data
    assert send_buf.writable is True and recv_buf.writable is True

    # bytes input is read-only but allowed; bytes output is rejected.
    send_buf, recv_buf, *_ = validate_allreduce(b"\x00" * 8, memoryview(bytearray(8)))
    assert send_buf.dtype == np.dtype(np.uint8) and send_buf.writable is False
    assert recv_buf.writable is True
    _raises(
        ValueError,
        lambda: validate_allreduce(b"x" * 8, b"y" * 8),
        "read-only",
        "recv_data",
    )

    a = array.array("i", [1, 2, 3, 4])
    b = array.array("i", [0, 0, 0, 0])
    send_buf, recv_buf, *_ = validate_allreduce(a, b)
    assert send_buf.dtype == np.dtype(np.uint8) and send_buf.size == a.itemsize * 4

    # Invalid objects are rejected with an actionable TypeError.
    _raises(
        TypeError, lambda: validate_allreduce([1, 2, 3, 4], bytearray(8)), "send_data"
    )
    _raises(TypeError, lambda: validate_allreduce("abcd", bytearray(4)), "send_data")
    _raises(
        TypeError, lambda: validate_allreduce(None, bytearray(8)), "None", "send_data"
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.complex64,
        np.complex128,
        np.longdouble,
        np.dtype("S4"),
        np.dtype("U4"),
        object,
    ],
)
def test_unsupported_dtypes_rejected(dtype):
    try:
        send = np.zeros(4, dtype=dtype)
    except (TypeError, ValueError):  # pragma: no cover - platform dependent
        pytest.skip(f"numpy cannot create dtype {dtype}")
    recv = np.zeros(4, dtype=dtype)
    _raises(TypeError, lambda: validate_allreduce(send, recv), "unsupported dtype")


def test_unsupported_structured_and_bfloat16_like_dtypes():
    structured = np.zeros(4, dtype=[("a", np.int32), ("b", np.int32)])
    _raises(
        TypeError,
        lambda: resolve_buffer(
            structured, op="allreduce", name="send_data", backend="gloo"
        ),
        "unsupported dtype",
    )
    _raises(
        TypeError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.SUM, structured.dtype, "gloo", op="allreduce"
        ),
        "unsupported dtype",
    )
    # bfloat16 via a custom dtype if NumPy supports it (ml_dtypes may not be installed)
    try:
        import ml_dtypes

        bf16 = np.zeros(4, dtype=ml_dtypes.bfloat16)
    except Exception:
        pass
    else:  # pragma: no cover - optional dependency
        _raises(TypeError, lambda: validate_allreduce(bf16, bf16), "unsupported dtype")


def test_non_native_byte_order_rejected():
    native = np.arange(4, dtype=np.int32)
    swapped = native.astype(native.dtype.newbyteorder(">"))
    assert not swapped.dtype.isnative
    _raises(
        TypeError,
        lambda: validate_allreduce(swapped, np.empty(4, dtype=np.int32)),
        "non-native byte order",
    )
    _raises(
        TypeError, lambda: validate_allreduce(native, swapped), "non-native byte order"
    )
    _raises(
        TypeError,
        lambda: resolve_buffer(
            swapped, op="allreduce", name="send_data", backend="gloo"
        ),
        "non-native byte order",
    )


def test_strided_and_non_contiguous_layouts_rejected():
    base = np.arange(16, dtype=np.int32)
    out = np.zeros(16, dtype=np.int32)
    bad_views = [
        base[::2],  # step 2
        base[::-1],  # negative stride
        base.reshape(4, 4).T,  # transpose
        base.reshape(4, 4)[:, ::2],
        np.zeros((4, 4), dtype=np.int32, order="F"),  # Fortran order
    ]
    for view in bad_views:
        _raises(
            ValueError,
            lambda v=view: validate_allreduce(v, out),
            "C-contiguous",
            "allreduce",
        )
        _raises(
            ValueError,
            lambda v=view: validate_allreduce(out, v),
            "C-contiguous",
            "recv_data",
        )
    # Zero-copy pointer remains the caller's pointer for the normal path.
    send = base.reshape(4, 4)
    recv = np.zeros((4, 4), dtype=np.int32)
    send_buf, recv_buf, *_ = validate_allreduce(send, recv)
    assert send_buf.ptr == send.ctypes.data and recv_buf.ptr == recv.ctypes.data


def test_readonly_output_rejected_readonly_input_allowed():
    send = np.arange(4, dtype=np.int32)
    send.flags.writeable = False
    recv = np.zeros(4, dtype=np.int32)
    send_buf, recv_buf, *_ = validate_allreduce(send, recv)
    assert send_buf.writable is False and recv_buf.writable is True
    recv.flags.writeable = False
    _raises(ValueError, lambda: validate_allreduce(send, recv), "writable", "recv_data")
    # Read-only zero-length output is still rejected before the no-op decision.
    ro = np.empty(0, dtype=np.float32)
    ro.flags.writeable = False
    empty = np.empty(0, dtype=np.float32)
    _raises(ValueError, lambda: validate_allreduce(empty, ro), "read-only")


def test_overflow_and_pointer_range_checked():
    class HugeArray(FakeDeviceArray):
        def __init__(self, array):
            super().__init__(array)
            # Shape product 2**62 elements * 8 bytes overflows signed 64-bit.
            self.shape = (2**62,)
            self.size = 2**62
            self.__cuda_array_interface__ = {
                "shape": (2**62,),
                "typestr": self.dtype.str,
                "data": (self.data.ptr, False),
                "version": 3,
                "strides": (self.dtype.itemsize,),
            }

    big = np.zeros(1, dtype=np.int64)
    huge = HugeArray(big)
    _raises(
        ValueError,
        lambda: validate_allreduce(huge, fake_device(big), backend="nccl"),
        "overflow",
        "send_data",
    )
    bad_ptr = FakeDeviceArray(big, ptr=2**63)
    _raises(
        ValueError,
        lambda: validate_allreduce(bad_ptr, fake_device(big), backend="nccl"),
        "pointer",
        "send_data",
    )


def test_resolve_buffer_allow_none_and_device_mismatch():
    assert (
        resolve_buffer(
            None, op="broadcast", name="send_data", backend="gloo", allow_none=True
        )
        is None
    )
    _raises(
        TypeError,
        lambda: resolve_buffer(None, op="broadcast", name="send_data", backend="gloo"),
        "None",
    )
    dev = fake_device(np.arange(4, dtype=np.int32), device_id=1)
    _raises(
        ValueError,
        lambda: validate_allreduce(dev, dev, backend="nccl", device_id=0),
        "device 1",
        "device 0",
    )
    send_buf, recv_buf, *_ = validate_allreduce(dev, dev, backend="nccl", device_id=1)
    assert send_buf.is_device and send_buf.ptr == dev.data.ptr
    _raises(
        ValueError,
        lambda: validate_allreduce(dev, dev, backend="nccl", device_id=-1),
        "device_id",
    )
    _raises(
        TypeError,
        lambda: validate_allreduce(dev, dev, backend="nccl", device_id="0"),
        "device_id",
    )


# ---------------------------------------------------------------------------
# Per-op size / dtype / root rules and ignored arguments
# ---------------------------------------------------------------------------


def test_reduce_rules_and_nonroot_ignored_args():
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    send_buf, recv_buf, reduce_op, root = validate_reduce(
        send, recv, root=0, world_size=2
    )
    assert root == 0 and recv_buf is not None and reduce_op is CollectiveReduceOp.SUM
    _raises(
        ValueError,
        lambda: validate_reduce(
            send, np.zeros(3, dtype=np.int32), root=0, world_size=2
        ),
        "wrong size",
        "recv_data",
    )
    _raises(
        TypeError,
        lambda: validate_reduce(
            send, np.zeros(4, dtype=np.float32), root=0, world_size=2
        ),
        "same dtype",
    )
    # Non-root recv is ignored completely: None, read-only, short, wrong dtype.
    readonly = np.zeros(2, dtype=np.float32)
    readonly.flags.writeable = False
    for ignored in (
        None,
        readonly,
        np.zeros(1, dtype=np.int32),
        np.zeros(4, dtype=np.float32),
    ):
        sb, rb, rop, r = validate_reduce(send, ignored, root=1, rank=0, world_size=2)
        assert rb is None and r == 1 and rop is CollectiveReduceOp.SUM
    # Root recv exact alias allowed; partial overlap rejected.
    sb, rb, _, _ = validate_reduce(send, send, root=0, world_size=2)
    assert sb.ptr == rb.ptr
    base = np.arange(8, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_reduce(base[:4], base[2:6], root=0, world_size=2),
        "overlap",
    )


def test_allreduce_rules():
    send = np.arange(4, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_allreduce(send, np.zeros(2, dtype=np.int32)),
        "wrong size",
        "recv_data",
    )
    _raises(
        TypeError,
        lambda: validate_allreduce(send, np.zeros(4, dtype=np.int64)),
        "same dtype",
    )
    _raises(
        ValueError,
        lambda: validate_allreduce(send, np.zeros(4, dtype=np.int32)[::2]),
        "C-contiguous",
        "recv_data",
    )
    base = np.arange(8, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_allreduce(base[:4], base[2:6]),
        "overlap",
        "partially",
    )
    # exact alias allowed (in-place)
    sb, rb, _, _ = validate_allreduce(base[:4], base[:4])
    assert sb.ptr == rb.ptr


def test_gather_rules_and_nonroot_ignored_args():
    send = np.arange(2, dtype=np.int32)
    recv = np.zeros(6, dtype=np.int32)  # world_size=3
    sb, rb, root = validate_gather(send, recv, root=2, rank=2, world_size=3)
    assert root == 2 and rb is not None and rb.size == 6
    _raises(
        ValueError,
        lambda: validate_gather(
            send, np.zeros(5, dtype=np.int32), root=0, rank=0, world_size=3
        ),
        "wrong size",
        "recv_data",
        "world_size * send_data.size",
    )
    _raises(
        TypeError,
        lambda: validate_gather(
            send, np.zeros(6, dtype=np.float32), root=0, rank=0, world_size=3
        ),
        "same dtype",
    )
    # non-root ignores recv entirely
    sb, rb, root = validate_gather(send, None, root=2, rank=0, world_size=3)
    assert rb is None and root == 2
    sb, rb, root = validate_gather(
        send, np.zeros(1, dtype=np.float32), root=2, rank=1, world_size=3
    )
    assert rb is None
    # no aliasing allowed for gather, even exact / partial
    base = np.arange(12, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_gather(base[:2], base[:6], root=0, rank=0, world_size=3),
        "overlap",
    )
    _raises(
        ValueError,
        lambda: validate_gather(base[:2], base[1:7], root=0, rank=0, world_size=3),
        "overlap",
    )


def test_allgather_and_alltoall_rules():
    send = np.arange(3, dtype=np.int32)
    recv = np.zeros(9, dtype=np.int32)
    sb, rb = validate_allgather(send, recv, world_size=3)
    assert rb.size == 9
    _raises(
        ValueError,
        lambda: validate_allgather(send, np.zeros(8, dtype=np.int32), world_size=3),
        "world_size * send_data.size",
        "recv_data",
    )
    _raises(
        TypeError,
        lambda: validate_allgather(send, np.zeros(9, dtype=np.float32), world_size=3),
        "same dtype",
    )
    base = np.arange(20, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_allgather(base[:3], base[1:10], world_size=3),
        "overlap",
    )

    send6 = np.arange(6, dtype=np.int32)
    recv6 = np.zeros(6, dtype=np.int32)
    sb, rb = validate_alltoall(send6, recv6, world_size=3)
    assert sb.size == rb.size == 6
    _raises(
        ValueError,
        lambda: validate_alltoall(
            np.arange(5, dtype=np.int32), np.zeros(5, dtype=np.int32), world_size=3
        ),
        "divisible",
        "send_data",
        "world_size",
    )
    _raises(
        ValueError,
        lambda: validate_alltoall(send6, np.zeros(3, dtype=np.int32), world_size=3),
        "wrong size",
        "recv_data",
    )
    _raises(
        TypeError,
        lambda: validate_alltoall(send6, np.zeros(6, dtype=np.float64), world_size=3),
        "same dtype",
    )
    _raises(
        ValueError,
        lambda: validate_alltoall(send6, send6, world_size=3),
        "must not alias",
    )


def test_broadcast_rules():
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    sb, rb, root = validate_broadcast(send, recv, root=0, rank=0, world_size=2)
    assert sb is not None and root == 0
    _raises(
        ValueError,
        lambda: validate_broadcast(
            np.arange(3, dtype=np.int32), recv, root=0, rank=0, world_size=2
        ),
        "wrong size",
        "send_data",
    )
    _raises(
        TypeError,
        lambda: validate_broadcast(
            np.zeros(4, dtype=np.float32), recv, root=0, rank=0, world_size=2
        ),
        "same dtype",
    )
    # root send None -> use recv as source
    sb, rb, root = validate_broadcast(None, recv, root=0, rank=0, world_size=2)
    assert sb is None and rb.array is recv and rb.ptr == recv.ctypes.data and root == 0
    # root exact alias allowed; partial overlap rejected
    sb, rb, _ = validate_broadcast(recv, recv, root=0, rank=0, world_size=2)
    assert sb.ptr == rb.ptr == recv.ctypes.data
    base = np.arange(8, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_broadcast(base[0:4], base[2:6], root=0, rank=0, world_size=2),
        "overlap",
    )
    # non-root ignores send_data entirely, even invalid objects
    for ignored in (None, object(), np.arange(3, dtype=np.float32), "junk"):
        sb, rb, root = validate_broadcast(ignored, recv, root=1, rank=0, world_size=2)
        assert sb is None and rb.array is recv and root == 1
    # non-root still validates writable recv
    ro = np.zeros(4, dtype=np.int32)
    ro.flags.writeable = False
    _raises(
        ValueError,
        lambda: validate_broadcast(None, ro, root=1, rank=0, world_size=2),
        "writable",
    )


def test_scatter_list_rules_and_ignored_nonroot():
    slices = [np.arange(3, dtype=np.int32) + 10 * i for i in range(3)]
    recv = np.zeros(3, dtype=np.int32)
    plan, rb, root = validate_scatter(slices, recv, root=1, rank=1, world_size=3)
    assert root == 1 and rb.array is recv and len(plan) == 3
    assert [p.ptr for p in plan] == [s.ctypes.data for s in slices]
    assert [p.size for p in plan] == [3, 3, 3]
    # tuple accepted
    plan, _, _ = validate_scatter(tuple(slices), recv, root=1, rank=1, world_size=3)
    assert len(plan) == 3
    _raises(
        ValueError,
        lambda: validate_scatter(slices[:2], recv, root=0, rank=0, world_size=3),
        "exactly world_size = 3",
        "send_data",
    )
    _raises(
        ValueError,
        lambda: validate_scatter(
            [slices[0], slices[1], np.zeros(2, dtype=np.int32)],
            recv,
            root=0,
            rank=0,
            world_size=3,
        ),
        "send_data[2]",
        "wrong size",
    )
    _raises(
        TypeError,
        lambda: validate_scatter(
            [slices[0], slices[1], np.zeros(3, dtype=np.float32)],
            recv,
            root=0,
            rank=0,
            world_size=3,
        ),
        "same dtype",
        "send_data[2]",
    )
    _raises(
        TypeError,
        lambda: validate_scatter(
            slices[:2] + [None], recv, root=0, rank=0, world_size=3
        ),
        "send_data[2]",
        "None",
    )
    # Root rejects non-list non-block values and Gloo rejects a bare block.
    _raises(
        TypeError,
        lambda: validate_scatter(None, recv, root=0, rank=0, world_size=3),
        "send_data",
        "root rank 0",
        "None",
    )
    block = np.arange(9, dtype=np.int32).reshape(3, 3)
    _raises(
        TypeError,
        lambda: validate_scatter(block, recv, root=0, rank=0, world_size=3),
        "gloo",
        "list or tuple",
        "nccl",
    )
    # Root send slices overlapping recv are rejected.
    base = np.arange(9, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_scatter(
            [base[:3], base[3:6], base[6:9]], base[:3], root=0, rank=0, world_size=3
        ),
        "must not alias",
        "send_data[0]",
    )
    # Non-root ignores send_data entirely (None, [], legacy placeholder list, junk).
    for ignored in (None, [], [object(), object(), object()], "junk", block):
        plan, rb, root = validate_scatter(ignored, recv, root=1, rank=0, world_size=3)
        assert plan is None and rb.array is recv and root == 1
    # Non-root validates recv.
    ro = np.zeros(3, dtype=np.int32)
    ro.flags.writeable = False
    _raises(
        ValueError,
        lambda: validate_scatter(None, ro, root=1, rank=0, world_size=3),
        "writable",
        "recv_data",
    )
    # Transposed / strided slices are rejected like any other buffer.
    _raises(
        ValueError,
        lambda: validate_scatter(
            [np.zeros((3, 2), dtype=np.int32).T] * 3,
            np.zeros(2, dtype=np.int32),
            root=0,
            rank=0,
            world_size=3,
        ),
        "C-contiguous",
    )


def test_zero_length_policy():
    z32 = np.empty(0, dtype=np.float32)
    z32b = np.empty(0, dtype=np.float32)
    z32c = np.empty(0, dtype=np.float32)

    sb, rb, _, _ = validate_reduce(z32, z32b, root=0, world_size=2)
    assert is_noop(sb, rb)
    sb, rb, rop, root = validate_reduce(z32, None, root=1, rank=0, world_size=2)
    assert is_noop(sb, rb) and root == 1

    (
        sb,
        rb,
        _,
        _,
    ) = validate_allreduce(z32, z32b)
    assert is_noop(sb, rb)
    sb, rb, root = validate_gather(z32, z32b, root=0, world_size=2)
    assert is_noop(sb, rb)
    sb, rb = validate_allgather(z32, z32b, world_size=3)
    assert is_noop(sb, rb)
    plan, rb, root = validate_scatter([z32, z32c], z32b, world_size=2)
    assert is_noop(rb, *plan)
    sb, rb, counts, _ = validate_reduce_scatter(z32, z32b, [0, 0], world_size=2, rank=0)
    assert is_noop(sb, rb) and counts == (0, 0)
    sb, rb = validate_alltoall(z32, z32b, world_size=2)
    assert is_noop(sb, rb)
    sb, rb, root = validate_broadcast(None, z32b, root=0, world_size=2)
    assert is_noop(sb, rb)
    sb, rb, counts = validate_allgatherv(z32, z32b, [0, 0], world_size=2)
    assert is_noop(sb, rb) and counts == (0, 0)

    # allgatherv: local count 0 but total > 0 -> still a native call (not noop).
    sb, rb, counts = validate_allgatherv(
        np.empty(0, dtype=np.int32),
        np.zeros(3, dtype=np.int32),
        [0, 1, 2],
        rank=0,
        world_size=3,
    )
    assert counts == (0, 1, 2) and not is_noop(sb, rb)
    # reduce_scatter: some zero counts but non-empty send -> not noop.
    sb, rb, counts, _ = validate_reduce_scatter(
        np.arange(2, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        [0, 2, 0],
        rank=0,
        world_size=3,
    )
    assert counts == (0, 2, 0) and not is_noop(sb, rb)
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            np.arange(2, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            [0, 2, 0],
            rank=1,
            world_size=3,
        ),
        "recv_data",
        "counts[1]",
    )
    # Zero-length read-only output is still rejected by validation.
    ro = np.empty(0, dtype=np.float32)
    ro.flags.writeable = False
    _raises(ValueError, lambda: validate_allreduce(z32, ro), "read-only")


# ---------------------------------------------------------------------------
# Roots, ops, algorithms, tags, streams, inplace, group names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op_name", ["reduce", "gather", "scatter", "broadcast"])
def test_root_validation(op_name):
    funcs = {
        "reduce": lambda root, **kw: validate_reduce(
            np.arange(2, dtype=np.int32),
            np.zeros(2, dtype=np.int32),
            root=root,
            world_size=3,
            **kw,
        ),
        "gather": lambda root, **kw: validate_gather(
            np.arange(2, dtype=np.int32),
            np.zeros(6, dtype=np.int32),
            root=root,
            rank=0,
            world_size=3,
            **kw,
        ),
        "scatter": lambda root, **kw: validate_scatter(
            [np.arange(2, dtype=np.int32)] * 3,
            np.zeros(2, dtype=np.int32),
            root=root,
            rank=0,
            world_size=3,
            **kw,
        ),
        "broadcast": lambda root, **kw: validate_broadcast(
            np.arange(2, dtype=np.int32),
            np.zeros(2, dtype=np.int32),
            root=root,
            rank=0,
            world_size=3,
            **kw,
        ),
    }
    func = funcs[op_name]
    assert func(2) is not None
    _raises(ValueError, lambda: func(3), "root", "group-local", "[0, 3)", "got 3")
    _raises(ValueError, lambda: func(-1), "root", "group-local", "got -1")
    _raises(TypeError, lambda: func(True), "root", "bool")
    _raises(TypeError, lambda: func(1.0), "root", "float")
    _raises(TypeError, lambda: func("0"), "root", "str")
    _raises(TypeError, lambda: func(None), "root", "None")
    # Subgroup: root is local to the group, so root == group_size is invalid.
    if op_name == "gather":
        _raises(
            ValueError,
            lambda: validate_gather(
                np.arange(2, dtype=np.int32),
                np.zeros(4, dtype=np.int32),
                root=2,
                rank=0,
                world_size=2,
            ),
            "root",
            "[0, 2)",
        )


def test_validate_root_direct():
    assert validate_root(np.int64(1), 2, op="reduce") == 1
    assert validate_root(0, 1, op="reduce") == 0
    _raises(ValueError, lambda: validate_root(2, 2, op="reduce"), "root", "[0, 2)")
    _raises(
        TypeError, lambda: validate_root(np.bool_(True), 2, op="reduce"), "root", "bool"
    )
    _raises(TypeError, lambda: validate_root(None, 2, op="reduce"), "root", "None")


def test_validate_algorithm_matrix():
    for member in AllReduceAlgorithm:
        assert validate_algorithm(member, "gloo", op="allreduce") is member
        assert validate_algorithm(int(member), "gloo", op="allreduce") is member
    assert (
        validate_algorithm(AllReduceAlgorithm.UNSPECIFIED, "nccl")
        is AllReduceAlgorithm.UNSPECIFIED
    )
    assert (
        validate_algorithm(AllReduceAlgorithm.RING, "nccl") is AllReduceAlgorithm.RING
    )
    assert validate_algorithm(1, "nccl") is AllReduceAlgorithm.RING
    assert validate_algorithm(0, "nccl") is AllReduceAlgorithm.UNSPECIFIED
    _raises(
        NotImplementedError,
        lambda: validate_algorithm(AllReduceAlgorithm.BCUBE, "nccl"),
        "BCUBE",
        "gloo",
        "nccl",
    )
    _raises(ValueError, lambda: validate_algorithm(3, "gloo"), "invalid value", "3")
    _raises(ValueError, lambda: validate_algorithm(-1, "gloo"), "invalid value")
    _raises(ValueError, lambda: validate_algorithm(99, "nccl"), "invalid value")
    for bad in (True, False, "ring", 1.0, None, object()):
        _raises(TypeError, lambda b=bad: validate_algorithm(b, "gloo"), "algorithm")
        _raises(TypeError, lambda b=bad: validate_algorithm(b, "nccl"), "algorithm")
    _raises(
        ValueError,
        lambda: validate_algorithm(AllReduceAlgorithm.RING, "bogus"),
        "backend",
    )


def test_validate_reduce_op_matrix():
    all_ops = [
        CollectiveReduceOp.SUM,
        CollectiveReduceOp.PRODUCT,
        CollectiveReduceOp.MIN,
        CollectiveReduceOp.MAX,
    ]
    bitwise = [CollectiveReduceOp.BAND, CollectiveReduceOp.BOR, CollectiveReduceOp.BXOR]
    for dtype in SUPPORTED_DTYPES:
        dt = np.dtype(dtype)
        for op in all_ops:
            assert validate_reduce_op(op, dt, "gloo", op="allreduce") is op
            assert validate_reduce_op(op, dt, "nccl", op="allreduce") is op
            assert validate_reduce_op(int(op), dt, "gloo", op="allreduce") is op
        for op in bitwise:
            if dtype in INTEGER_DTYPES:
                assert validate_reduce_op(op, dt, "gloo", op="allreduce") is op
            else:
                _raises(
                    TypeError,
                    lambda o=op: validate_reduce_op(o, dt, "gloo", op="allreduce"),
                    "not supported for dtype",
                    "integer dtype",
                )
            _raises(
                NotImplementedError,
                lambda o=op: validate_reduce_op(o, dt, "nccl", op="allreduce"),
                "nccl",
                "SUM, PRODUCT, MIN, MAX",
            )
    # BufferInfo accepted as dtype.
    info = resolve_buffer(
        np.zeros(4, dtype=np.int32), op="allreduce", name="send_data", backend="gloo"
    )
    assert (
        validate_reduce_op(CollectiveReduceOp.SUM, info, "gloo", op="allreduce")
        is CollectiveReduceOp.SUM
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.UNUSED, np.dtype(np.int32), "gloo", op="allreduce"
        ),
        "UNUSED",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.UNUSED, np.dtype(np.int32), "nccl", op="allreduce"
        ),
        "UNUSED",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(7, np.dtype(np.int32), "gloo", op="allreduce"),
        "UNUSED",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(99, np.dtype(np.int32), "gloo", op="allreduce"),
        "invalid value",
        "99",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(-1, np.dtype(np.int32), "gloo", op="allreduce"),
        "invalid value",
    )
    for bad in (True, "sum", 1.0, None, object()):
        _raises(
            TypeError,
            lambda b=bad: validate_reduce_op(
                b, np.dtype(np.int32), "gloo", op="allreduce"
            ),
            "op",
        )
    _raises(
        TypeError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.SUM, np.dtype(np.bool_), "gloo", op="allreduce"
        ),
        "unsupported dtype",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.SUM, np.dtype(np.int32), "bogus", op="allreduce"
        ),
        "backend",
    )
    # Error message names the operator that was passed as the label.
    _raises(
        TypeError,
        lambda: validate_reduce_op(
            CollectiveReduceOp.BAND, np.dtype(np.float32), "gloo", op="reduce_scatter"
        ),
        "reduce_scatter: argument 'op'",
    )


def test_validate_tag_policy():
    assert validate_tag(None, op="reduce") == 0
    assert validate_tag(0, op="reduce") == 0
    assert validate_tag(7, op="reduce") == 7
    assert validate_tag(np.int64(7), op="reduce") == 7
    assert validate_tag(2**32 - 1, op="reduce") == 2**32 - 1
    _raises(
        ValueError,
        lambda: validate_tag(-1, op="reduce"),
        "tag",
        "[0, 4294967295]",
        "-1",
    )
    _raises(ValueError, lambda: validate_tag(2**32, op="reduce"), "tag", "4294967295")
    for bad in (True, False, 1.0, "1", object()):
        _raises(TypeError, lambda b=bad: validate_tag(b, op="reduce"), "tag")
    # NCCL: None/0 accepted (ignored); nonzero and invalid types rejected.
    assert validate_tag(None, op="reduce", backend="nccl") == 0
    assert validate_tag(0, op="reduce", backend="nccl") == 0
    _raises(
        ValueError,
        lambda: validate_tag(1, op="reduce", backend="nccl"),
        "nonzero",
        "gloo",
        "nccl",
    )
    _raises(TypeError, lambda: validate_tag(True, op="reduce", backend="nccl"), "tag")
    _raises(
        ValueError, lambda: validate_tag(1, op="reduce", backend="bogus"), "backend"
    )


def test_validate_stream_policy():
    assert validate_stream(None, op="allreduce", backend="gloo") is None
    s = object()
    _raises(
        ValueError,
        lambda: validate_stream(s, op="allreduce", backend="gloo"),
        "stream",
        "nccl",
        "stream=None",
    )
    assert validate_stream(None, op="allreduce", backend="nccl") is None
    _raises(
        TypeError,
        lambda: validate_stream(s, op="allreduce", backend="nccl"),
        "stream",
        "cupy.cuda.Stream",
    )
    _raises(
        TypeError,
        lambda: validate_stream(123, op="allreduce", backend="nccl"),
        "stream",
    )
    _raises(
        ValueError,
        lambda: validate_stream(None, op="allreduce", backend="bogus"),
        "backend",
    )


def test_validate_inplace_and_group_name():
    assert validate_inplace(False, "gloo", op="reduce_scatter") is False
    assert validate_inplace(True, "gloo", op="reduce_scatter") is True
    assert validate_inplace(np.bool_(True), "gloo", op="reduce_scatter") is True
    for bad in (1, 0, "yes", None, 1.0):
        _raises(
            TypeError,
            lambda b=bad: validate_inplace(b, "gloo", op="reduce_scatter"),
            "inplace",
        )
    _raises(
        NotImplementedError,
        lambda: validate_inplace(True, "nccl", op="reduce_scatter"),
        "inplace",
        "gloo",
        "nccl",
    )
    assert validate_inplace(False, "nccl", op="reduce_scatter") is False
    assert normalize_group_name(None) == "default"
    assert normalize_group_name("g") == "g"
    assert normalize_group_name("default", op="reduce") == "default"
    for bad in (1, b"default", ["default"]):
        _raises(
            TypeError,
            lambda b=bad: normalize_group_name(b, op="reduce"),
            "group_name",
            "str or None",
        )


def test_check_no_overlap_direct():
    base = np.arange(8, dtype=np.int32)
    a = resolve_buffer(base, op="allreduce", name="send_data", backend="gloo")
    other = np.arange(8, dtype=np.int32)
    tail = resolve_buffer(other, op="allreduce", name="send_data", backend="gloo")
    check_no_overlap(a, tail, op="allreduce")  # disjoint allocations
    check_no_overlap(a, a, op="allreduce", allow_exact=True)
    _raises(
        ValueError, lambda: check_no_overlap(a, a, op="allreduce"), "must not alias"
    )
    part = resolve_buffer(base[2:6], op="allreduce", name="send_data", backend="gloo")
    _raises(
        ValueError,
        lambda: check_no_overlap(
            a, part, op="allreduce", a_name="send_data", b_name="recv_data"
        ),
        "overlap partially",
        "send_data",
        "recv_data",
    )
    _raises(
        ValueError,
        lambda: check_no_overlap(a, part, op="allreduce", allow_exact=True),
        "overlap partially",
    )
    z = resolve_buffer(
        np.empty(0, dtype=np.int32), op="allreduce", name="send_data", backend="gloo"
    )
    check_no_overlap(a, z, op="allreduce")
    check_no_overlap(z, z, op="allreduce")
    check_no_overlap(None, a, op="allreduce")


# ---------------------------------------------------------------------------
# reduce_scatter counts, in-place and NCCL constraints
# ---------------------------------------------------------------------------


def _rs_args(send_size=6, recv_size=2, dtype=np.int32):
    return np.arange(send_size, dtype=dtype), np.zeros(recv_size, dtype=dtype)


def test_reduce_scatter_counts_validation():
    send, recv = _rs_args(6, 2)
    sb, rb, counts, rop = validate_reduce_scatter(
        send, recv, [1, 2, 3], rank=1, world_size=3
    )
    assert counts == (1, 2, 3) and rop is CollectiveReduceOp.SUM
    assert sb.size == 6 and rb.size == 2
    # tuple and numpy integer sequence accepted
    assert validate_reduce_scatter(send, recv, (1, 2, 3), rank=1, world_size=3)[2] == (
        1,
        2,
        3,
    )
    assert validate_reduce_scatter(
        send, recv, np.array([1, 2, 3]), rank=1, world_size=3
    )[2] == (1, 2, 3)
    # unequal counts allowed by Gloo
    assert validate_reduce_scatter(
        send, recv, [1, 2, 3], rank=1, world_size=3, backend="gloo"
    )[2] == (1, 2, 3)

    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [1, 2], rank=1, world_size=3),
        "counts",
        "length",
        "3",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [1, 2, 3, 0], rank=1, world_size=3),
        "counts",
        "length",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [1, 2, 2], rank=1, world_size=3),
        "sum",
        "send buffer size",
        "6",
        "5",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [1, 2, 4], rank=1, world_size=3),
        "sum",
        "7",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [-1, 2, 5], rank=1, world_size=3),
        "counts[0]",
        ">= 0",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(send, recv, [1, 2, 3], rank=0, world_size=3),
        "counts[0]",
        "recv_data",
        "1",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            send, np.zeros(3, dtype=np.int32), [1, 2, 3], rank=1, world_size=3
        ),
        "recv_data",
        "counts[1]",
        "2",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            send, recv, [1, 2, 2**31], rank=1, world_size=3
        ),
        "INT32_MAX",
        "2147483647",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            send, recv, [1, 2, 2**31 - 1], rank=1, world_size=3
        ),
        "sum",
    )
    # types
    for bad in ([1.0, 2, 3], [1, 2.0, 3], [1, "2", 3]):
        _raises(
            TypeError,
            lambda b=bad: validate_reduce_scatter(send, recv, b, rank=1, world_size=3),
            "counts[",
        )
    for bad in ([True, 2, 3], [1, False, 3]):
        _raises(
            TypeError,
            lambda b=bad: validate_reduce_scatter(send, recv, b, rank=1, world_size=3),
            "bool",
            "counts[",
        )
    for bad in (None, "123", b"123", 123, [1, 2.0, 3], [1, 2, 3.0]):
        _raises(
            TypeError,
            lambda b=bad: validate_reduce_scatter(send, recv, b, rank=1, world_size=3),
            "counts",
        )
    _raises(
        TypeError,
        lambda: validate_reduce_scatter(
            np.arange(6, dtype=np.int32),
            np.zeros(2, dtype=np.float64),
            [1, 2, 3],
            rank=1,
            world_size=3,
        ),
        "same dtype",
    )
    # direct validate_counts helper (same rules)
    assert validate_counts(
        [1, 2, 3],
        world_size=3,
        send_size=6,
        recv_size=2,
        backend="gloo",
        rank=1,
        op="reduce_scatter",
    ) == (1, 2, 3)
    _raises(
        ValueError,
        lambda: validate_counts(
            [1, 2, 3],
            world_size=3,
            send_size=6,
            recv_size=2,
            backend="nccl",
            rank=1,
            op="reduce_scatter",
        ),
        "nccl",
        "equal counts",
    )


def test_reduce_scatter_nccl_requires_equal_counts():
    send = fake_device(np.arange(6, dtype=np.int32))
    recv = fake_device(np.zeros(2, dtype=np.int32))
    # equal [2,2,2] valid on nccl
    sb, rb, counts, rop = validate_reduce_scatter(
        send, recv, [2, 2, 2], rank=1, world_size=3, backend="nccl", device_id=0
    )
    assert counts == (2, 2, 2) and sb.ptr == send.data.ptr and rb.ptr == recv.data.ptr
    # unequal counts rejected before any native call (T13)
    for bad_counts in ([1, 2, 3], [2, 3, 5], [0, 2, 4]):
        _raises(
            ValueError,
            lambda c=bad_counts: validate_reduce_scatter(
                send, recv, c, rank=1, world_size=3, backend="nccl"
            ),
            "nccl",
            "equal counts",
            "reduce_scatter is equal-length only",
        )
    # host buffers rejected for NCCL
    _raises(
        TypeError,
        lambda: validate_reduce_scatter(
            np.arange(6, dtype=np.int32),
            np.zeros(2, dtype=np.int32),
            [2, 2, 2],
            rank=1,
            world_size=3,
            backend="nccl",
        ),
        "host",
        "nccl",
    )
    # inplace=True on NCCL -> NotImplementedError (even with valid buffers/counts)
    _raises(
        NotImplementedError,
        lambda: validate_reduce_scatter(
            send, recv, [2, 2, 2], rank=1, world_size=3, backend="nccl", inplace=True
        ),
        "inplace",
        "gloo",
    )
    # wrong send/recv sizes with equal counts
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            fake_device(np.arange(4, dtype=np.int32)),
            recv,
            [2, 2, 2],
            rank=1,
            world_size=3,
            backend="nccl",
        ),
        "sum",
        "4",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            send,
            fake_device(np.zeros(3, dtype=np.int32)),
            [2, 2, 2],
            rank=1,
            world_size=3,
            backend="nccl",
        ),
        "recv_data",
        "counts[1]",
    )


def test_reduce_scatter_inplace_rules():
    base = np.arange(6, dtype=np.int32)
    # rank 1 owns base[1:3] for counts [1,2,3]
    view = base[1:3]
    sb, rb, counts, _ = validate_reduce_scatter(
        base, view, [1, 2, 3], rank=1, world_size=3, inplace=True
    )
    assert rb.ptr == sb.ptr + 1 * 4 and rb.size == 2
    # rank 2 owns base[3:6]
    sb, rb, _, _ = validate_reduce_scatter(
        base, base[3:6], [1, 2, 3], rank=2, world_size=3, inplace=True
    )
    assert rb.ptr == sb.ptr + 3 * 4 and rb.size == 3
    # wrong slice / wrong offset / wrong size / send alone
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            base, base[0:2], [1, 2, 3], rank=1, world_size=3, inplace=True
        ),
        "inplace=True",
        "contiguous slice",
        "recv.ptr",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            base, base[2:4], [1, 2, 3], rank=1, world_size=3, inplace=True
        ),
        "inplace=True",
        "recv.ptr",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(base, view, [1, 2, 3], rank=1, world_size=3),
        "overlap",
    )
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            base, base[:2], [2, 2, 2], rank=0, world_size=3
        ),
        "overlap",
    )
    # inplace=True requires a writable send buffer.
    readonly = base.copy()
    readonly.flags.writeable = False
    _raises(
        ValueError,
        lambda: validate_reduce_scatter(
            readonly, base[1:3], [1, 2, 3], rank=1, world_size=3, inplace=True
        ),
        "writable",
        "send_data",
    )
    # non-bool inplace
    _raises(
        TypeError,
        lambda: validate_reduce_scatter(
            base, view, [1, 2, 3], rank=1, world_size=3, inplace=1
        ),
        "inplace",
    )


# ---------------------------------------------------------------------------
# allgatherv validation
# ---------------------------------------------------------------------------


def test_allgatherv_validation():
    send = np.arange(2, dtype=np.int32)
    recv = np.zeros(6, dtype=np.int32)
    sb, rb, counts = validate_allgatherv(send, recv, [1, 2, 3], rank=1, world_size=3)
    assert counts == (1, 2, 3) and sb.size == 2 and rb.size == 6
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, 2, 2], rank=1, world_size=3),
        "sum",
        "receive buffer size",
        "6",
        "5",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [2, 1, 3], rank=1, world_size=3),
        "send_data",
        "counts[1]",
        "1",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, 2], rank=1, world_size=3),
        "length",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, 2, 3, 0], rank=1, world_size=3),
        "length",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, -1, 5], rank=1, world_size=3),
        "counts[1]",
        ">= 0",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, 2, 2**31], rank=1, world_size=3),
        "INT32_MAX",
    )
    _raises(
        TypeError,
        lambda: validate_allgatherv(send, recv, [1, True, 3], rank=1, world_size=3),
        "bool",
    )
    _raises(
        TypeError,
        lambda: validate_allgatherv(
            np.arange(2, dtype=np.int32),
            np.zeros(6, dtype=np.float32),
            [1, 2, 3],
            rank=1,
            world_size=3,
        ),
        "same dtype",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(
            np.arange(2, dtype=np.int32),
            np.zeros(6, dtype=np.int32),
            [1, 2, 3],
            rank=2,
            world_size=3,
        ),
        "send_data",
        "counts[2]",
    )
    _raises(
        NotImplementedError,
        lambda: validate_allgatherv(
            send, recv, [1, 2, 3], rank=1, world_size=3, backend="nccl"
        ),
        "allgatherv",
        "gloo",
    )
    base = np.arange(12, dtype=np.int32)
    _raises(
        ValueError,
        lambda: validate_allgatherv(
            base[:2], base[1:7], [2, 2, 2], rank=0, world_size=3
        ),
        "overlap",
    )
    _raises(
        ValueError,
        lambda: validate_allgatherv(send, recv, [1, 2, 3], rank=1, world_size=4),
        "length",
        "4",
    )


# ---------------------------------------------------------------------------
# NCCL fake-device paths: host rejection, block scatter, algorithm/op policy
# ---------------------------------------------------------------------------


def test_nccl_host_buffers_rejected_with_clear_error():
    arr = np.arange(4, dtype=np.int32)
    for data in (arr, bytearray(16), memoryview(bytearray(16)), b"\x00" * 16):
        _raises(
            TypeError,
            lambda d=data: validate_allreduce(
                d, fake_device(np.zeros(4, dtype=np.int32)), backend="nccl"
            ),
            "nccl",
            "send_data",
        )
        _raises(
            TypeError,
            lambda d=data: validate_allreduce(fake_device(arr), d, backend="nccl"),
            "nccl",
            "recv_data",
        )
        _raises(
            TypeError,
            lambda d=data: validate_reduce(d, d, backend="nccl"),
            "host",
        )
    # CuPy arrays passed to Gloo are rejected too.
    dev = fake_device(arr)
    _raises(
        TypeError,
        lambda: validate_allreduce(dev, dev, backend="gloo"),
        "gloo",
        "host",
        "cupy",
    )
    _raises(
        TypeError, lambda: validate_allreduce(dev, dev, backend="gloo"), "send_data"
    )


def test_nccl_fake_device_allreduce_and_ops():
    send = fake_device(np.arange(4, dtype=np.float32))
    recv = fake_device(np.zeros(4, dtype=np.float32))
    sb, rb, op, algo = validate_allreduce(
        send,
        recv,
        op=CollectiveReduceOp.PRODUCT,
        algorithm=AllReduceAlgorithm.RING,
        backend="nccl",
        device_id=0,
    )
    assert sb.ptr == send.data.ptr and rb.ptr == recv.data.ptr
    assert sb.size == 4 and sb.is_device and sb.dtype == np.dtype(np.float32)
    assert op is CollectiveReduceOp.PRODUCT and algo is AllReduceAlgorithm.RING
    # algorithms accepted by nccl: RING and UNSPECIFIED
    for algo in (AllReduceAlgorithm.RING, AllReduceAlgorithm.UNSPECIFIED, 1, 0):
        validate_allreduce(send, recv, algorithm=algo, backend="nccl")
    _raises(
        NotImplementedError,
        lambda: validate_allreduce(
            send, recv, algorithm=AllReduceAlgorithm.BCUBE, backend="nccl"
        ),
        "BCUBE",
        "nccl",
        "gloo",
    )
    _raises(
        ValueError,
        lambda: validate_allreduce(send, recv, algorithm=5, backend="nccl"),
        "invalid value",
    )
    _raises(
        TypeError,
        lambda: validate_allreduce(send, recv, algorithm="ring", backend="nccl"),
        "algorithm",
    )
    # ops limited to SUM/PRODUCT/MIN/MAX
    for op in (
        CollectiveReduceOp.BAND,
        CollectiveReduceOp.BOR,
        CollectiveReduceOp.BXOR,
    ):
        _raises(
            NotImplementedError,
            lambda o=op: validate_allreduce(send, recv, op=o, backend="nccl"),
            "nccl",
            "SUM, PRODUCT, MIN, MAX",
        )
    _raises(
        ValueError,
        lambda: validate_allreduce(
            send, recv, op=CollectiveReduceOp.UNUSED, backend="nccl"
        ),
        "UNUSED",
    )
    # unsupported dtype / readonly device array / non-contiguous device array
    _raises(
        TypeError,
        lambda: validate_allreduce(
            fake_device(np.zeros(4, dtype=np.int16)), recv, backend="nccl"
        ),
        "unsupported dtype",
    )
    ro = fake_device(np.zeros(4, dtype=np.float32), writeable=False)
    _raises(
        ValueError,
        lambda: validate_allreduce(send, ro, backend="nccl"),
        "writable",
        "recv_data",
    )
    noncontig = fake_device(np.zeros(4, dtype=np.float32), c_contiguous=False)
    _raises(
        ValueError,
        lambda: validate_allreduce(send, noncontig, backend="nccl"),
        "C-contiguous",
    )


def test_scatter_block_form_nccl_only():
    # world_size=3, recv N=2 int32; block shape (3, 2) -> per-peer pointers
    recv = np.zeros(2, dtype=np.int32)
    frecv = fake_device(recv)
    block_array = np.arange(6, dtype=np.int32).reshape(3, 2)
    block = fake_device(block_array)
    plan, rb, root = validate_scatter(
        block, frecv, root=1, rank=1, world_size=3, backend="nccl", device_id=0
    )
    assert root == 1 and rb.array is frecv and len(plan) == 3
    assert [p.ptr for p in plan] == [block.data.ptr + i * 2 * 4 for i in range(3)]
    assert [p.size for p in plan] == [2, 2, 2]
    assert [p.shape for p in plan] == [(2,), (2,), (2,)]
    assert all(p.dtype == np.dtype(np.int32) for p in plan)
    # 3-D block (3, 2, 2) with N=4 per slice
    recv4 = fake_device(np.zeros(4, dtype=np.int32))
    block3d = fake_device(np.arange(12, dtype=np.int32).reshape(3, 2, 2))
    plan, _, _ = validate_scatter(block3d, recv4, world_size=3, backend="nccl")
    assert [p.size for p in plan] == [4, 4, 4] and [p.shape for p in plan] == [
        (2, 2)
    ] * 3
    assert [p.ptr for p in plan] == [block3d.data.ptr + i * 16 for i in range(3)]
    # wrong shape[0], wrong total size
    _raises(
        ValueError,
        lambda: validate_scatter(
            fake_device(np.arange(8, dtype=np.int32).reshape(4, 2)),
            frecv,
            world_size=3,
            backend="nccl",
        ),
        "shape[0]",
        "world_size = 3",
        "got shape=(4, 2)",
    )
    # shape[0] == P but wrong total size: (3, 1) block has 3 elements vs 3*2.
    _raises(
        ValueError,
        lambda: validate_scatter(
            fake_device(np.arange(3, dtype=np.int32).reshape(3, 1)),
            frecv,
            world_size=3,
            backend="nccl",
        ),
        "wrong size",
        "send_data",
        "world_size * recv_data.size = 3 * 2",
        "3 elements",
    )
    _raises(
        ValueError,
        lambda: validate_scatter(
            fake_device(np.arange(6, dtype=np.int32).reshape(3, 2)),
            frecv,
            world_size=2,
            backend="nccl",
        ),
        "shape[0]",
        "world_size = 2",
    )
    _raises(
        TypeError,
        lambda: validate_scatter(
            fake_device(np.zeros((3, 2), dtype=np.float32)),
            frecv,
            world_size=3,
            backend="nccl",
        ),
        "same dtype",
    )
    _raises(
        ValueError,
        lambda: validate_scatter(
            fake_device(np.arange(6, dtype=np.int32)),
            frecv,
            world_size=3,
            backend="nccl",
        ),
        "shape[0]",
    )
    # wrong total for a correctly-shaped block: P=2, recv N=2, block (2,3) -> 6 != 4
    _raises(
        ValueError,
        lambda: validate_scatter(
            fake_device(np.arange(6, dtype=np.int32).reshape(2, 3)),
            frecv,
            world_size=2,
            backend="nccl",
        ),
        "wrong size",
        "send_data",
        "2 * 2",
        "6 elements",
    )
    # host block rejected for NCCL
    _raises(
        TypeError,
        lambda: validate_scatter(block_array, recv, world_size=3, backend="nccl"),
        "host",
        "nccl",
    )
    # root list on NCCL with device arrays is accepted and returns per-slice ptrs
    dev_slices = [fake_device(np.arange(2, dtype=np.int32) + i) for i in range(3)]
    plan, _, _ = validate_scatter(dev_slices, frecv, world_size=3, backend="nccl")
    assert [p.ptr for p in plan] == [s.data.ptr for s in dev_slices]
    # list containing a host array is rejected
    mixed = [dev_slices[0], dev_slices[1], np.zeros(2, dtype=np.int32)]
    _raises(
        TypeError,
        lambda: validate_scatter(mixed, frecv, world_size=3, backend="nccl"),
        "send_data[2]",
        "host",
    )
    # non-root with NCCL ignores send_data entirely
    for ignored in (None, [], "junk", block_array):
        plan, rb, root = validate_scatter(
            ignored, frecv, root=2, rank=0, world_size=3, backend="nccl"
        )
        assert plan is None and rb.array is frecv and root == 2


# ---------------------------------------------------------------------------
# Gloo ProcessGroup boundary: spy native calls, pointer pass-through, no calls
# ---------------------------------------------------------------------------


class _SpyXP:
    """Records calls to ``xp.*`` functions instead of invoking native code."""

    def __init__(self, *, allgatherv_counts=False):
        self.calls = []
        self._custom = {}
        if allgatherv_counts:

            def allgatherv(*args, **kwargs):
                self.calls.append(("allgatherv", args, kwargs))

            allgatherv.__doc__ = "allgatherv(context, sendbuf, recvbuf, size, datatype, tag=0, counts=None)"
            self._custom["allgatherv"] = allgatherv

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self._custom:
            return self._custom[name]

        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return record


def _make_gloo_pg(rank=0, world_size=2):
    pg = object.__new__(ProcessGroupGloo)
    ProcessGroup.__init__(pg, rank, world_size, "default", None)
    pg._context = object()
    return pg


@pytest.fixture
def spy_xp(monkeypatch):
    spy = _SpyXP()
    monkeypatch.setattr(pg_module, "xp", spy)
    return spy


def test_spy_allreduce_pass_through_and_inplace(spy_xp):
    pg = _make_gloo_pg(rank=0, world_size=2)
    send = np.arange(5, dtype=np.int32)
    recv = np.empty(5, dtype=np.int32)
    pg.allreduce(
        send, recv, op=CollectiveReduceOp.SUM, algorithm=AllReduceAlgorithm.BCUBE, tag=7
    )
    assert len(spy_xp.calls) == 1
    name, args, kwargs = spy_xp.calls[0]
    assert name == "allreduce" and kwargs == {}
    ctx, sendptr, recvptr, size, datatype, reduceop, algorithm, tag = args
    assert ctx is pg._context
    assert sendptr == send.ctypes.data and recvptr == recv.ctypes.data
    assert size == 5
    assert datatype == TypeMappingGloo[np.dtype(np.int32).type]
    assert reduceop == ReduceOpMappingGloo[CollectiveReduceOp.SUM]
    assert algorithm == AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.BCUBE]
    assert tag == 7
    assert isinstance(tag, int) and not isinstance(tag, bool)

    # default algorithm maps to RING; tag default 0; in-place pointer is same.
    spy_xp.calls.clear()
    pg.allreduce(send, send)
    name, args, _ = spy_xp.calls[0]
    assert args[1] == args[2] == send.ctypes.data
    assert args[6] == AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.RING]
    assert args[7] == 0

    # UNSPECIFIED passes through to the Gloo UNSPECIFIED enum, not BCUBE/auto.
    spy_xp.calls.clear()
    pg.allreduce(send, recv, algorithm=AllReduceAlgorithm.UNSPECIFIED)
    assert (
        spy_xp.calls[0][1][6]
        == AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.UNSPECIFIED]
    )
    assert (
        spy_xp.calls[0][1][6] != AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.BCUBE]
    )


def test_spy_legacy_positional_call_and_tag_passthrough(spy_xp):
    pg = _make_gloo_pg(rank=0, world_size=2)
    send = np.arange(4, dtype=np.float32)
    recv = np.zeros(4, dtype=np.float32)
    # Old positional order of ProcessGroupGloo.allreduce: send, recv, op, algorithm, tag.
    pg.allreduce(send, recv, CollectiveReduceOp.MAX, AllReduceAlgorithm.BCUBE, 11)
    args = spy_xp.calls[-1][1]
    assert args[3] == 4 and args[7] == 11
    assert args[6] == AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.BCUBE]
    assert args[5] == ReduceOpMappingGloo[CollectiveReduceOp.MAX]
    # Positional tag as int and None -> 0.
    spy_xp.calls.clear()
    pg.allreduce(send, recv, CollectiveReduceOp.SUM, AllReduceAlgorithm.RING, None)
    assert spy_xp.calls[-1][1][7] == 0 and isinstance(spy_xp.calls[-1][1][7], int)
    # reduce tag passthrough
    spy_xp.calls.clear()
    pg.reduce(send, recv, root=1, tag=23)
    assert (
        spy_xp.calls[-1][0] == "reduce"
        and spy_xp.calls[-1][1][7] == 23
        and spy_xp.calls[-1][1][6] == 1
    )
    # allgather/alltoall/broadcast/gather tag passthrough
    recv4 = np.zeros(8, dtype=np.float32)
    for method, receiver in (("allgather", recv4), ("broadcast", recv)):
        spy_xp.calls.clear()
        if method == "allgather":
            pg.allgather(send, receiver, tag=31)
            assert spy_xp.calls[-1][0] == "allgather" and spy_xp.calls[-1][1][5] == 31
        else:
            pg.broadcast(send, receiver, tag=31)
            assert spy_xp.calls[-1][0] == "broadcast" and spy_xp.calls[-1][1][6] == 31


def test_spy_scatter_per_slice_size_and_pointers(spy_xp):
    pg_root = _make_gloo_pg(rank=0, world_size=3)
    slices = [np.arange(4, dtype=np.int32) + 10 * i for i in range(3)]
    recv = np.full(4, -1, dtype=np.int32)
    pg_root.scatter(slices, recv, root=0, tag=5)
    assert len(spy_xp.calls) == 1
    name, args, _ = spy_xp.calls[0]
    assert name == "scatter"
    ctx, sendptrs, recvptr, size, datatype, root, tag = args
    assert sendptrs == [s.ctypes.data for s in slices]
    assert recvptr == recv.ctypes.data
    # T01: per-slice element count, NOT sum(slice sizes).
    assert size == 4 and size == recv.size and size != sum(s.size for s in slices)
    assert root == 0 and tag == 5
    assert datatype == TypeMappingGloo[np.dtype(np.int32).type]

    # Non-zero root: root rank 2, list of 3 slices; slice 2 goes to root.
    pg_root2 = _make_gloo_pg(rank=2, world_size=3)
    spy_xp.calls.clear()
    pg_root2.scatter(slices, recv, root=2, tag=6)
    args = spy_xp.calls[-1][1]
    assert args[1] == [s.ctypes.data for s in slices] and args[3] == 4 and args[5] == 2

    # Non-root ignores send_data entirely, passes an empty pointer list and
    # still sends the per-slice size (= recv.size).
    pg_nonroot = _make_gloo_pg(rank=1, world_size=3)
    for ignored in (None, [], [np.zeros(1, dtype=np.float32)] * 3, "junk"):
        spy_xp.calls.clear()
        recv2 = np.full(4, -1, dtype=np.int32)
        pg_nonroot.scatter(ignored, recv2, root=2, tag=9)
        name, args, _ = spy_xp.calls[-1]
        assert name == "scatter" and args[1] == [] and args[2] == recv2.ctypes.data
        assert args[3] == 4 and args[5] == 2 and args[6] == 9


def test_spy_nonroot_pointer_safety(spy_xp):
    # reduce non-root: recv_data ignored and native gets 0 (not a wild pointer)
    pg = _make_gloo_pg(rank=1, world_size=2)
    send = np.arange(4, dtype=np.int32)
    pg.reduce(send, None, root=0)
    name, args, _ = spy_xp.calls[-1]
    assert (
        name == "reduce"
        and args[1] == send.ctypes.data
        and args[2] == 0
        and args[3] == 4
        and args[6] == 0
    )
    spy_xp.calls.clear()
    readonly = np.zeros(2, dtype=np.float32)
    readonly.flags.writeable = False
    pg.reduce(send, readonly, root=0)
    assert spy_xp.calls[-1][1][2] == 0

    # gather non-root: recv_data ignored and native gets 0
    spy_xp.calls.clear()
    pg.gather(send, None, root=0)
    name, args, _ = spy_xp.calls[-1]
    assert (
        name == "gather"
        and args[1] == send.ctypes.data
        and args[2] == 0
        and args[3] == 4
        and args[5] == 0
    )
    spy_xp.calls.clear()
    pg.gather(send, np.zeros(1, dtype=np.float32), root=0)
    assert spy_xp.calls[-1][1][2] == 0

    # broadcast non-root: send ignored -> source pointer is recv pointer
    recv = np.zeros(4, dtype=np.int32)
    spy_xp.calls.clear()
    pg.broadcast(np.arange(3, dtype=np.float32), recv, root=0)
    name, args, _ = spy_xp.calls[-1]
    assert (
        name == "broadcast"
        and args[1] == recv.ctypes.data
        and args[2] == recv.ctypes.data
        and args[3] == 4
    )
    # broadcast root with send_data=None -> recv pointer used as source
    pg0 = _make_gloo_pg(rank=0, world_size=2)
    spy_xp.calls.clear()
    pg0.broadcast(None, recv, root=0)
    args = spy_xp.calls[-1][1]
    assert args[1] == recv.ctypes.data and args[2] == recv.ctypes.data

    # reduce root gets its real recv pointer
    spy_xp.calls.clear()
    out = np.zeros(4, dtype=np.int32)
    pg0.reduce(send, out, root=0)
    args = spy_xp.calls[-1][1]
    assert args[1] == send.ctypes.data and args[2] == out.ctypes.data


def test_spy_other_ops_pass_through(spy_xp):
    pg = _make_gloo_pg(rank=0, world_size=2)
    send = np.arange(4, dtype=np.int64)
    recv = np.zeros(8, dtype=np.int64)
    # allgather
    pg.allgather(send, recv, tag=2)
    name, args, _ = spy_xp.calls[-1]
    assert (
        name == "allgather"
        and args[1] == send.ctypes.data
        and args[2] == recv.ctypes.data
        and args[3] == 4
        and args[5] == 2
    )
    # alltoall
    spy_xp.calls.clear()
    pg.alltoall(send, recv[:4], tag=3)
    name, args, _ = spy_xp.calls[-1]
    assert (
        name == "all_to_all"
        and args[1] == send.ctypes.data
        and args[2] == recv.ctypes.data
        and args[3] == 4
        and args[5] == 3
    )
    # reduce_scatter: full send size and per-rank counts list.  Gloo
    # reduce_scatter is Linux-only: on other platforms the Python boundary
    # must raise a clear NotImplementedError before touching the binding
    # (F11); zero-length calls remain a documented local no-op.
    import sys

    spy_xp.calls.clear()
    rs_send = np.arange(6, dtype=np.int32)
    rs_recv = np.zeros(2, dtype=np.int32)
    # world_size=2 for this PG: counts [2, 4], rank 0 receives 2 elements.
    if sys.platform.startswith("linux"):
        pg.reduce_scatter(rs_send, rs_recv, [2, 4], op=CollectiveReduceOp.SUM)
        name, args, _ = spy_xp.calls[-1]
        assert name == "reduce_scatter"
        ctx, sendptr, recvptr, size, recv_elems, datatype, reduceop = args
        assert sendptr == rs_send.ctypes.data
        assert size == 6 and recv_elems == [2, 4] and recvptr == rs_recv.ctypes.data
        assert all(isinstance(c, int) and not isinstance(c, bool) for c in recv_elems)
        assert datatype == TypeMappingGloo[np.dtype(np.int32).type]
        assert reduceop == ReduceOpMappingGloo[CollectiveReduceOp.SUM]
    else:
        with pytest.raises(NotImplementedError, match="only supported on Linux"):
            pg.reduce_scatter(rs_send, rs_recv, [2, 4], op=CollectiveReduceOp.SUM)
        assert spy_xp.calls == []
        # Zero-length remains a local no-op before the platform check.
        z = np.empty(0, dtype=np.int32)
        pg.reduce_scatter(z, z.copy(), [0, 0], op=CollectiveReduceOp.SUM)
        assert spy_xp.calls == []


def test_spy_zero_length_makes_no_native_call(spy_xp, monkeypatch):
    pg = _make_gloo_pg(rank=0, world_size=2)
    z = np.empty(0, dtype=np.float32)
    z2 = np.empty(0, dtype=np.float32)
    pg.reduce(z, z2, root=0)
    pg.allreduce(z, z2)
    pg.gather(z, z2, root=0)
    pg.allgather(z, z2)
    pg.scatter([z, z], z2, root=0)
    pg.reduce_scatter(z, z2, [0, 0])
    pg.alltoall(z, z2)
    pg.broadcast(z, z2, root=0)
    pg.allgatherv(z, z2, [0, 0])
    assert spy_xp.calls == []
    # Non-root reduce with zero send, and broadcast root send None with zero recv
    pg_nonroot = _make_gloo_pg(rank=1, world_size=2)
    pg_nonroot.reduce(z, None, root=0)
    pg_nonroot.gather(z, None, root=0)
    pg_nonroot.scatter(None, z2, root=0)
    pg.broadcast(None, z2, root=0)
    assert spy_xp.calls == []
    # allgatherv local count 0 but total > 0 still calls native (world_size=3,
    # counts-aware binding simulated by the spy's docstring).
    spy_new = _SpyXP(allgatherv_counts=True)
    monkeypatch.setattr(pg_module, "xp", spy_new)
    pg3 = _make_gloo_pg(rank=0, world_size=3)
    pg3.allgatherv(np.empty(0, dtype=np.int32), np.zeros(3, dtype=np.int32), [0, 1, 2])
    assert len(spy_new.calls) == 1 and spy_new.calls[0][0] == "allgatherv"
    assert spy_new.calls[0][2]["counts"] == [0, 1, 2]


@pytest.mark.parametrize(
    "scenario",
    [
        "strided_send",
        "readonly_recv",
        "dtype_mismatch",
        "bad_root",
        "overlap",
        "short_recv",
        "bad_counts_sum",
        "bad_counts_type",
        "bad_counts_nccl_equal",
        "indivisible_alltoall",
        "bad_op",
        "bad_algorithm",
        "bad_tag",
        "scatter_wrong_slices",
        "scatter_wrong_slice_size",
        "scatter_block_gloo",
        "zero_readonly",
        "bad_dtype",
        "non_native",
        "mismatched_len",
    ],
)
def test_spy_invalid_inputs_make_zero_native_calls(spy_xp, scenario):
    pg = _make_gloo_pg(rank=0, world_size=3)
    send = np.arange(6, dtype=np.int32)
    recv = np.zeros(6, dtype=np.int32)

    def call():
        if scenario == "strided_send":
            pg.allreduce(send[::2], np.zeros(3, dtype=np.int32))
        elif scenario == "readonly_recv":
            ro = np.zeros(6, dtype=np.int32)
            ro.flags.writeable = False
            pg.allreduce(send, ro)
        elif scenario == "dtype_mismatch":
            pg.allreduce(send, np.zeros(6, dtype=np.float32))
        elif scenario == "bad_root":
            pg.reduce(send, recv, root=3)
        elif scenario == "overlap":
            pg.allreduce(send[:4], send[2:6])
        elif scenario == "short_recv":
            pg.allreduce(send, np.zeros(5, dtype=np.int32))
        elif scenario == "bad_counts_sum":
            pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [1, 2, 4])
        elif scenario == "bad_counts_type":
            pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [1, 2, 3.0])
        elif scenario == "bad_counts_nccl_equal":
            # Same helper path; Gloo allows unequal counts, so exercise a
            # negative that applies to both backends.
            pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [1, 2, 2])
        elif scenario == "indivisible_alltoall":
            pg.alltoall(np.arange(5, dtype=np.int32), np.zeros(5, dtype=np.int32))
        elif scenario == "bad_op":
            pg.allreduce(send, recv, op=CollectiveReduceOp.UNUSED)
        elif scenario == "bad_algorithm":
            pg.allreduce(send, recv, algorithm=7)
        elif scenario == "bad_tag":
            pg.allreduce(send, recv, tag=-5)
        elif scenario == "scatter_wrong_slices":
            pg.scatter([np.arange(6, dtype=np.int32)] * 2, np.zeros(6, dtype=np.int32))
        elif scenario == "scatter_wrong_slice_size":
            pg.scatter(
                [
                    np.arange(6, dtype=np.int32),
                    np.arange(5, dtype=np.int32),
                    np.arange(6, dtype=np.int32),
                ],
                np.zeros(6, dtype=np.int32),
            )
        elif scenario == "scatter_block_gloo":
            pg.scatter(
                np.arange(18, dtype=np.int32).reshape(3, 6), np.zeros(6, dtype=np.int32)
            )
        elif scenario == "zero_readonly":
            z = np.empty(0, dtype=np.float32)
            ro = np.empty(0, dtype=np.float32)
            ro.flags.writeable = False
            pg.allreduce(z, ro)
        elif scenario == "bad_dtype":
            pg.allreduce(
                np.arange(6, dtype=np.complex64), np.zeros(6, dtype=np.complex64)
            )
        elif scenario == "non_native":
            swapped = np.arange(6, dtype=np.int32).astype(
                np.dtype("<i4").newbyteorder(">")
            )
            pg.allreduce(swapped, recv)
        elif scenario == "mismatched_len":
            pg.gather(np.arange(2, dtype=np.int32), np.zeros(4, dtype=np.int32), root=0)
        else:  # pragma: no cover
            raise AssertionError(scenario)

    with pytest.raises((TypeError, ValueError)):
        call()
    assert spy_xp.calls == [], f"{scenario} reached native code: {spy_xp.calls}"


@pytest.mark.parametrize(
    "scenario",
    [
        "allreduce_bad_algorithm",
        "allreduce_bad_tag",
        "broadcast_bad_tag_type",
        "allgatherv_bad_counts",
        "allgatherv_unequal_without_binding",
        "reduce_scatter_bad_slice",
    ],
)
def test_spy_other_invalid_inputs_make_zero_native_calls(spy_xp, scenario):
    pg = _make_gloo_pg(rank=1, world_size=3)
    send2 = np.arange(2, dtype=np.int32)
    recv6 = np.zeros(6, dtype=np.int32)
    if scenario == "allreduce_bad_algorithm":
        with pytest.raises(ValueError):
            pg.allreduce(
                np.arange(3, dtype=np.int32), np.zeros(3, dtype=np.int32), algorithm=99
            )
    elif scenario == "allreduce_bad_tag":
        with pytest.raises(ValueError):
            pg.allreduce(
                np.arange(3, dtype=np.int32), np.zeros(3, dtype=np.int32), tag=2**32
            )
    elif scenario == "broadcast_bad_tag_type":
        with pytest.raises(TypeError):
            pg.broadcast(
                np.arange(3, dtype=np.int32), np.zeros(3, dtype=np.int32), tag="x"
            )
    elif scenario == "allgatherv_bad_counts":
        with pytest.raises(ValueError):
            pg.allgatherv(send2, recv6, [1, 2, 2])
    elif scenario == "allgatherv_unequal_without_binding":
        with pytest.raises(NotImplementedError):
            pg.allgatherv(send2, recv6, [0, 2, 4])
    elif scenario == "reduce_scatter_bad_slice":
        with pytest.raises(ValueError):
            pg.reduce_scatter(
                np.arange(6, dtype=np.int32),
                np.zeros(2, dtype=np.int32),
                [1, 2, 3],
                inplace=True,
            )
    assert spy_xp.calls == [], scenario


def test_spy_allgatherv_binding_compatibility(monkeypatch):
    # Old binding (no counts kw): equal counts use the legacy 6-arg call.
    spy = _SpyXP()
    monkeypatch.setattr(pg_module, "xp", spy)
    pg = _make_gloo_pg(rank=1, world_size=3)
    send = np.arange(2, dtype=np.int32)
    recv = np.zeros(6, dtype=np.int32)
    pg.allgatherv(send, recv, [2, 2, 2], tag=4)
    assert len(spy.calls) == 1
    name, args, kwargs = spy.calls[0]
    assert name == "allgatherv" and kwargs == {}
    assert args[1] == send.ctypes.data and args[2] == recv.ctypes.data
    assert args[3] == 2 and args[5] == 4

    # Unequal counts with old binding -> NotImplementedError, no native call.
    spy.calls.clear()
    with pytest.raises(NotImplementedError):
        pg.allgatherv(send, recv, [1, 2, 3])
    assert spy.calls == []

    # New binding (counts kw in docstring): unequal counts are passed through;
    # size is the local send count (== counts[rank]), and counts is the full list.
    spy_new = _SpyXP(allgatherv_counts=True)
    monkeypatch.setattr(pg_module, "xp", spy_new)
    pg.allgatherv(send, np.zeros(6, dtype=np.int32), [1, 2, 3], tag=4)
    assert len(spy_new.calls) == 1
    name, args, kwargs = spy_new.calls[0]
    assert name == "allgatherv"
    assert args[3] == 2  # counts[rank=1]
    assert kwargs["counts"] == [1, 2, 3]
    assert args[5] == 4
    # Local count 0, total > 0 -> native call with size 0.
    spy_new.calls.clear()
    pg0 = _make_gloo_pg(rank=0, world_size=3)
    pg0.allgatherv(np.empty(0, dtype=np.int32), np.zeros(3, dtype=np.int32), [0, 1, 2])
    name, args, kwargs = spy_new.calls[0]
    assert args[3] == 0 and kwargs["counts"] == [0, 1, 2]


# ---------------------------------------------------------------------------
# RankActor cross-cutting argument policy (fake PGs, no actor runtime)
# ---------------------------------------------------------------------------


class _FakePG:
    """Sync-only fake process group (models a PG without the T11 executor)."""

    def __init__(self):
        self.calls = []

    def _record(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return fn

    def __getattr__(self, name):
        # No T11 executor on the fake, so RankActor must fall back to a direct
        # synchronous PG call (this is what the baseline-style unit tests use).
        if name.startswith("__") or name in ("submit", "run_async"):
            raise AttributeError(name)
        return self._record(name)


def _make_rank_actor(backend, device_id=0):
    from ..core import RankActor

    # RankActor derives from the Cython _Actor base, so construct it through its
    # own __new__/__init__ without an actor runtime, then point it at a fake PG.
    actor = RankActor.__new__(RankActor)
    RankActor.__init__(actor, 0, 2, backend="gloo")
    actor._backend = backend
    actor._device_id = device_id
    actor._fake_pg = _FakePG()
    actor.name_to_pg = {backend: {"default": actor._fake_pg}}
    return actor


@pytest.mark.asyncio
async def test_rankactor_gloo_allreduce_algorithm_policy():
    actor = _make_rank_actor("gloo")
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    await actor.allreduce(send, recv, algorithm=AllReduceAlgorithm.BCUBE, tag=13)
    name, args, kwargs = actor._fake_pg.calls[-1]
    assert name == "allreduce" and kwargs["algorithm"] is AllReduceAlgorithm.BCUBE
    assert kwargs["tag"] == 13 and kwargs["op"] is CollectiveReduceOp.SUM
    # Gloo stream must be None: non-None raises before reaching the PG.
    actor._fake_pg.calls.clear()
    with pytest.raises(ValueError, match="stream"):
        await actor.allreduce(send, recv, stream=object())
    assert actor._fake_pg.calls == []
    # Invalid algorithm / tag rejected before the PG.
    with pytest.raises(ValueError):
        await actor.allreduce(send, recv, algorithm=42)
    with pytest.raises(TypeError):
        await actor.allreduce(send, recv, algorithm="bcube")
    with pytest.raises(ValueError):
        await actor.allreduce(send, recv, tag=-1)
    with pytest.raises(TypeError):
        await actor.allreduce(send, recv, tag="x")
    assert actor._fake_pg.calls == []
    # group_name None -> "default" (the fake PG is registered under "default";
    # a raw None lookup would raise KeyError).
    await actor.allreduce(send, recv, pg_name=None)
    assert actor._fake_pg.calls[-1][0] == "allreduce"


@pytest.mark.asyncio
async def test_rankactor_gloo_cross_cutting_args():
    actor = _make_rank_actor("gloo")
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    for method in (
        "reduce",
        "gather",
        "scatter",
        "allreduce",
        "allgather",
        "reduce_scatter",
        "alltoall",
        "broadcast",
    ):
        actor._fake_pg.calls.clear()
        fn = getattr(actor, method)
        with pytest.raises(ValueError, match="stream"):
            if method in ("reduce", "gather", "scatter", "broadcast"):
                await fn(send, recv, stream=object())
            elif method == "reduce_scatter":
                await fn(send, recv, [2, 2], stream=object())
            elif method == "scatter":
                await fn([send, send], recv, stream=object())
            else:
                await fn(send, recv, stream=object())
        assert actor._fake_pg.calls == [], method
    # Gloo tag range is validated for tagged ops.
    for method in ("reduce", "gather", "allgather", "alltoall", "broadcast"):
        actor._fake_pg.calls.clear()
        fn = getattr(actor, method)
        with pytest.raises(ValueError, match="tag"):
            if method == "reduce":
                await fn(send, recv, tag=2**32)
            elif method == "gather":
                await fn(send, recv, tag=2**32)
            else:
                await fn(send, recv, tag=2**32)
        assert actor._fake_pg.calls == [], method
    # reduce_scatter inplace validation on Gloo: non-bool rejected.
    actor._fake_pg.calls.clear()
    with pytest.raises(TypeError, match="inplace"):
        await actor.reduce_scatter(send, recv, [2, 2], inplace=1)
    assert actor._fake_pg.calls == []
    # valid inplace=True reaches the Gloo PG as keyword
    await actor.reduce_scatter(send, send[2:4], [2, 2], inplace=True)
    assert actor._fake_pg.calls[-1][2]["inplace"] is True


@pytest.mark.asyncio
async def test_rankactor_nccl_cross_cutting_args_without_cupy_gpu():
    actor = _make_rank_actor("nccl", device_id=0)
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    # RING/UNSPECIFIED accepted; BCUBE / invalid rejected.
    await actor.allreduce(
        send, recv, algorithm=AllReduceAlgorithm.RING, stream=None, tag=0
    )
    assert actor._fake_pg.calls[-1][0] == "allreduce"
    await actor.allreduce(send, recv, algorithm=AllReduceAlgorithm.UNSPECIFIED)
    assert actor._fake_pg.calls[-1][0] == "allreduce"
    actor._fake_pg.calls.clear()
    with pytest.raises(NotImplementedError, match="BCUBE"):
        await actor.allreduce(send, recv, algorithm=AllReduceAlgorithm.BCUBE)
    with pytest.raises(ValueError, match="tag"):
        await actor.allreduce(send, recv, tag=1)
    with pytest.raises(TypeError, match="stream"):
        await actor.allreduce(send, recv, stream=object())
    assert actor._fake_pg.calls == []
    # inplace=True on NCCL -> NotImplementedError before PG; inplace=False works.
    with pytest.raises(NotImplementedError, match="inplace"):
        await actor.reduce_scatter(send, recv, [2, 2], inplace=True)
    assert actor._fake_pg.calls == []
    await actor.reduce_scatter(send, recv, [2, 2], stream=None)
    assert actor._fake_pg.calls[-1][0] == "reduce_scatter"
    # tag=0/None accepted on tagged NCCL ops
    for method in ("reduce", "gather", "allgather", "scatter", "alltoall", "broadcast"):
        actor._fake_pg.calls.clear()
        fn = getattr(actor, method)
        if method == "scatter":
            await fn([send, send], recv, tag=None)
        elif method in ("reduce", "gather", "broadcast"):
            await fn(send, recv, tag=0)
        else:
            await fn(send, recv, tag=None)
        assert actor._fake_pg.calls[-1][0] == method
        with pytest.raises(ValueError, match="tag"):
            if method == "scatter":
                await fn([send, send], recv, tag=3)
            elif method in ("reduce", "gather", "broadcast"):
                await fn(send, recv, tag=3)
            else:
                await fn(send, recv, tag=3)


# ---------------------------------------------------------------------------
# Public API signature and forwarding (T07)
# ---------------------------------------------------------------------------


def test_public_allreduce_signature_and_forwarding(monkeypatch):
    import inspect

    from .. import core as core_mod
    from ..common import AllReduceAlgorithm, CollectiveReduceOp

    signature = inspect.signature(core_mod.allreduce)
    params = list(signature.parameters.values())
    assert [p.name for p in params] == [
        "send_data",
        "recv_data",
        "op",
        "tag",
        "group_name",
        "stream",
        "algorithm",
    ]
    for p in params[:6]:
        assert p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, p
    assert params[6].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[6].default is AllReduceAlgorithm.RING
    assert params[2].default is CollectiveReduceOp.SUM
    assert (
        params[3].default == 0
        and params[4].default == "default"
        and params[5].default is None
    )

    calls = []

    class FakeRef:
        async def allreduce(self, *args, **kwargs):
            calls.append((args, kwargs))

    async def fake_actor_ref(*args, **kwargs):
        return FakeRef()

    def fake_address(*args, **kwargs):
        return "tcp://127.0.0.1:1"

    monkeypatch.setattr(core_mod, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(core_mod, "get_rank_address_via_env", fake_address)
    send = np.arange(4, dtype=np.int32)
    recv = np.empty_like(send)

    # Old six-positional call still works and defaults to RING.
    asyncio.run(core_mod.allreduce(send, recv, CollectiveReduceOp.SUM, 5, "g", None))
    args, kwargs = calls[-1]
    assert args == (send, recv)
    assert kwargs["op"] is CollectiveReduceOp.SUM
    assert kwargs["tag"] == 5 and kwargs["pg_name"] == "g" and kwargs["stream"] is None
    assert kwargs["algorithm"] is AllReduceAlgorithm.RING

    # algorithm is forwarded; group_name=None normalizes to "default".
    asyncio.run(
        core_mod.allreduce(
            send,
            recv,
            op=CollectiveReduceOp.MAX,
            tag=7,
            group_name=None,
            algorithm=AllReduceAlgorithm.BCUBE,
        )
    )
    args, kwargs = calls[-1]
    assert args == (send, recv)
    assert kwargs["op"] is CollectiveReduceOp.MAX and kwargs["tag"] == 7
    assert kwargs["pg_name"] == "default"
    assert kwargs["algorithm"] is AllReduceAlgorithm.BCUBE

    # A bad group_name type is rejected before any actor call.
    with pytest.raises(TypeError, match="group_name"):
        asyncio.run(core_mod.allreduce(send, recv, group_name=123))
    assert len(calls) == 2


def test_public_group_name_none_normalized_and_inplace_forwarded(monkeypatch):
    from .. import core as core_mod

    calls = []

    class FakeRef:
        async def reduce(self, *args, **kwargs):
            calls.append(("reduce", args, kwargs))

        async def reduce_scatter(self, *args, **kwargs):
            calls.append(("reduce_scatter", args, kwargs))

        async def broadcast(self, *args, **kwargs):
            calls.append(("broadcast", args, kwargs))

    async def fake_actor_ref(*args, **kwargs):
        return FakeRef()

    monkeypatch.setattr(core_mod, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(
        core_mod, "get_rank_address_via_env", lambda *a, **k: "tcp://x:1"
    )
    send = np.arange(4, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    asyncio.run(core_mod.reduce(send, recv, group_name=None))
    assert calls[-1][0] == "reduce" and calls[-1][2]["pg_name"] == "default"
    asyncio.run(core_mod.broadcast(send, recv, group_name=None))
    assert calls[-1][0] == "broadcast" and calls[-1][2]["pg_name"] == "default"
    # reduce_scatter: keyword-only inplace forwarded; old positional call still works.
    asyncio.run(core_mod.reduce_scatter(send, recv, [2, 2]))
    assert calls[-1][0] == "reduce_scatter"
    assert calls[-1][2]["inplace"] is False and calls[-1][2]["pg_name"] == "default"
    asyncio.run(
        core_mod.reduce_scatter(
            send, recv, [2, 2], CollectiveReduceOp.SUM, None, None, inplace=True
        )
    )
    assert calls[-1][2]["inplace"] is True
    with pytest.raises(TypeError, match="group_name"):
        asyncio.run(
            core_mod.reduce_scatter(send, recv, [2, 2], group_name=bytearray(1))
        )


def test_enums_exported_from_package():
    import xoscar.collective as collective

    assert collective.AllReduceAlgorithm is AllReduceAlgorithm
    assert collective.CollectiveReduceOp is CollectiveReduceOp
    assert collective.ProcessGroupGloo is ProcessGroupGloo
    assert "AllReduceAlgorithm" in collective.__all__
    assert "CollectiveReduceOp" in collective.__all__
    # Enum values are the documented ones.
    assert int(AllReduceAlgorithm.UNSPECIFIED) == 0
    assert int(AllReduceAlgorithm.RING) == 1
    assert int(AllReduceAlgorithm.BCUBE) == 2
    assert int(CollectiveReduceOp.SUM) == 0
    assert int(CollectiveReduceOp.PRODUCT) == 1
    assert int(CollectiveReduceOp.MIN) == 2
    assert int(CollectiveReduceOp.MAX) == 3
