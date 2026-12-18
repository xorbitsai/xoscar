# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""Regression tests for the low-level Gloo binding fixes.

Covers T01 (scatter per-slice count / guard protection), T02 (reduce non-root
scratch), T08 (Workspace, reduce_scatter default/inplace), T16 (dtype dispatch
across all ops) and T17a/b/c (allgatherv counts, enum names, bitwise ops).

The GIL-release tests live in ``test_gloo_gil.py``.
"""

import multiprocessing as mp
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pytest

from .. import xoscar_pygloo as xp
from ..common import (
    AllReduceAlgorithm,
    AllReduceAlgorithmMappingGloo,
    CollectiveReduceOp,
    ReduceOpMappingGloo,
)
from ._gloo_raw import (
    FLOAT_DTYPES,
    GLOO_DTYPES,
    INTEGER_DTYPES,
    gloo_type,
    make_context,
    make_sentinel,
    run_ranks,
)

IS_LINUX = sys.platform == "linux"


# ---------------------------------------------------------------------------
# T17b: enum names and module-level symbols
# ---------------------------------------------------------------------------


def test_allreduce_algorithm_enum_and_module_symbols():
    assert xp.AllreduceAlgorithm.UNSPECIFIED.value == 0
    assert xp.AllreduceAlgorithm.RING.value == 1
    assert xp.AllreduceAlgorithm.BCUBE.value == 2
    # Legacy alias, same underlying value as UNSPECIFIED.
    assert xp.AllreduceAlgorithm.SUM == 0
    assert xp.AllreduceAlgorithm.SUM == xp.AllreduceAlgorithm.UNSPECIFIED
    assert xp.AllreduceAlgorithm(0) == xp.AllreduceAlgorithm.UNSPECIFIED
    assert xp.AllreduceAlgorithm(1) == xp.AllreduceAlgorithm.RING
    assert xp.AllreduceAlgorithm(2) == xp.AllreduceAlgorithm.BCUBE
    assert xp.AllreduceAlgorithm.UNSPECIFIED.name == "UNSPECIFIED"
    members = xp.AllreduceAlgorithm.__members__
    for name in ("UNSPECIFIED", "RING", "BCUBE", "SUM"):
        assert name in members

    # Module-level SUM / PRODUCT / ... must remain ReduceOp members; the
    # asymmetric enum must not have been exported on top of them.
    assert xp.SUM == xp.ReduceOp.SUM
    assert type(xp.SUM).__name__ == "ReduceOp"
    assert int(xp.SUM) == 0
    assert xp.ReduceOp.SUM.value == 0
    assert xp.PRODUCT == xp.ReduceOp.PRODUCT
    assert xp.MAX == xp.ReduceOp.MAX

    # Python-side mapping used by ProcessGroupGloo resolves every member.
    assert (
        AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.UNSPECIFIED]
        == xp.AllreduceAlgorithm.UNSPECIFIED
    )
    assert (
        AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.RING]
        == xp.AllreduceAlgorithm.RING
    )
    assert (
        AllReduceAlgorithmMappingGloo[AllReduceAlgorithm.BCUBE]
        == xp.AllreduceAlgorithm.BCUBE
    )
    for algo in AllReduceAlgorithm:
        assert int(AllReduceAlgorithmMappingGloo[algo]) == int(algo)
    assert ReduceOpMappingGloo[CollectiveReduceOp.SUM] == xp.ReduceOp.SUM
    for op in CollectiveReduceOp:
        assert int(ReduceOpMappingGloo[op]) == int(op)


# ---------------------------------------------------------------------------
# T16: dtype dispatch for every op
# ---------------------------------------------------------------------------


def _all_ops_all_dtypes_worker(rank, port):
    context, keepalive = make_context(rank, 3, port, prefix="all-dtypes")
    world = 3
    n = 4
    total_scale = world * (world + 1) // 2  # 6
    tag = 100
    base_f64 = np.arange(1, n + 1, dtype=np.float64)
    for dtype, name in GLOO_DTYPES:
        gt = gloo_type(name)
        base = base_f64.astype(dtype)
        send = (base * (rank + 1)).astype(dtype)
        expected_sum = (base * total_scale).astype(dtype)

        # allreduce
        recv = np.zeros(n, dtype=dtype)
        xp.allreduce(
            context,
            send.ctypes.data,
            recv.ctypes.data,
            n,
            gt,
            xp.ReduceOp.SUM,
            xp.AllreduceAlgorithm.RING,
            tag,
        )
        tag += 1
        np.testing.assert_array_equal(recv, expected_sum)
        # allreduce single-pointer API must not modify the input.
        np.testing.assert_array_equal(send, (base * (rank + 1)).astype(dtype))

        # reduce (non-zero root)
        root = 1
        sentinel = np.full(n, 37, dtype=dtype)
        recv = sentinel.copy()
        xp.reduce(
            context,
            send.ctypes.data,
            recv.ctypes.data,
            n,
            gt,
            xp.ReduceOp.SUM,
            root,
            tag,
        )
        tag += 1
        if rank == root:
            np.testing.assert_array_equal(recv, expected_sum)
        else:
            np.testing.assert_array_equal(recv, sentinel)

        # allgather
        expected_gather = np.concatenate(
            [(base * (r + 1)).astype(dtype) for r in range(world)]
        )
        recv = np.zeros(world * n, dtype=dtype)
        xp.allgather(context, send.ctypes.data, recv.ctypes.data, n, gt, tag)
        tag += 1
        np.testing.assert_array_equal(recv, expected_gather)

        # allgatherv, legacy equal-count mode (counts=None)
        recv = np.zeros(world * n, dtype=dtype)
        xp.allgatherv(context, send.ctypes.data, recv.ctypes.data, n, gt, tag)
        tag += 1
        np.testing.assert_array_equal(recv, expected_gather)

        # gather (non-zero root)
        root = 2
        sentinel = np.full(world * n, 37, dtype=dtype)
        recv = sentinel.copy()
        xp.gather(context, send.ctypes.data, recv.ctypes.data, n, gt, root, tag)
        tag += 1
        if rank == root:
            np.testing.assert_array_equal(recv, expected_gather)
        else:
            np.testing.assert_array_equal(recv, sentinel)

        # scatter (non-zero root); non-root passes None and must not be read
        root = 1
        slices = [(base * (r + 1)).astype(dtype) for r in range(world)]
        sendptrs = (
            [slices[r].ctypes.data for r in range(world)] if rank == root else None
        )
        recv = np.zeros(n, dtype=dtype)
        xp.scatter(context, sendptrs, recv.ctypes.data, n, gt, root, tag)
        tag += 1
        np.testing.assert_array_equal(recv, (base * (rank + 1)).astype(dtype))
        for r, s in enumerate(slices):
            np.testing.assert_array_equal(s, (base * (r + 1)).astype(dtype))

        # broadcast (non-zero root)
        root = 2
        src = (base * 10).astype(dtype)
        recv = np.zeros(n, dtype=dtype)
        xp.broadcast(
            context,
            src.ctypes.data if rank == root else 0,
            recv.ctypes.data,
            n,
            gt,
            root,
            tag,
        )
        tag += 1
        np.testing.assert_array_equal(recv, src)

        # all_to_all: size must be divisible by the group size.
        a2a_n = world * 2
        a2a_send = np.array(
            [
                (rank + 1) * 10 + (pair + 1) * 2 + j
                for pair in range(world)
                for j in range(2)
            ],
            dtype=np.float64,
        ).astype(dtype)
        a2a_expected = np.array(
            [
                (src_rank + 1) * 10 + (rank + 1) * 2 + j
                for src_rank in range(world)
                for j in range(2)
            ],
            dtype=np.float64,
        ).astype(dtype)
        recv = np.zeros(a2a_n, dtype=dtype)
        xp.all_to_all(context, a2a_send.ctypes.data, recv.ctypes.data, a2a_n, gt, tag)
        tag += 1
        np.testing.assert_array_equal(recv, a2a_expected)

        if IS_LINUX:
            # reduce_scatter with equal counts [2, 2, 2]
            base6 = np.arange(1, 7, dtype=np.float64).astype(dtype)
            rs_send = (base6 * (rank + 1)).astype(dtype)
            counts = [2, 2, 2]
            recv = np.zeros(2, dtype=dtype)
            xp.reduce_scatter(
                context,
                rs_send.ctypes.data,
                recv.ctypes.data,
                6,
                counts,
                gt,
                xp.ReduceOp.SUM,
            )
            expected = (base6 * total_scale)[2 * rank : 2 * rank + 2].astype(dtype)
            np.testing.assert_array_equal(recv, expected)
            np.testing.assert_array_equal(rs_send, (base6 * (rank + 1)).astype(dtype))

    # Point-to-point send/recv for every dtype (ring in three phases).
    for dtype, name in GLOO_DTYPES:
        gt = gloo_type(name)
        vals = (np.arange(1, 5, dtype=np.float64) * (rank + 1)).astype(dtype)
        recv = np.zeros(4, dtype=dtype)
        if rank == 0:
            xp.send(context, vals.ctypes.data, 4, gt, 1, 201)
            xp.recv(context, recv.ctypes.data, 4, gt, 2, 203)
            np.testing.assert_array_equal(
                recv, (np.arange(1, 5, dtype=np.float64) * 3).astype(dtype)
            )
        elif rank == 1:
            xp.recv(context, recv.ctypes.data, 4, gt, 0, 201)
            np.testing.assert_array_equal(
                recv, np.arange(1, 5, dtype=np.float64).astype(dtype)
            )
            xp.send(context, vals.ctypes.data, 4, gt, 2, 202)
        else:
            xp.recv(context, recv.ctypes.data, 4, gt, 1, 202)
            np.testing.assert_array_equal(
                recv, (np.arange(1, 5, dtype=np.float64) * 2).astype(dtype)
            )
            xp.send(context, vals.ctypes.data, 4, gt, 0, 203)
    xp.barrier(context, 999)


def test_all_ops_all_dtypes(unused_tcp_port):
    run_ranks(_all_ops_all_dtypes_worker, 3, unused_tcp_port, timeout=150)


def test_unknown_datatype_is_rejected_before_gloo():
    # An unconnected context is intentional: every call below must fail during
    # metadata/dispatch validation without entering Gloo.
    ctx = xp.rendezvous.Context(0, 2)
    bad = xp.GlooDataType_t(255)
    a = np.zeros(2, dtype=np.int32)
    b = np.zeros(2, dtype=np.int32)
    ap, bp = a.ctypes.data, b.ctypes.data
    calls = [
        (
            "allreduce",
            lambda: xp.allreduce(
                ctx, ap, bp, 2, bad, xp.ReduceOp.SUM, xp.AllreduceAlgorithm.RING, 0
            ),
        ),
        ("allgather", lambda: xp.allgather(ctx, ap, bp, 2, bad, 0)),
        ("allgatherv", lambda: xp.allgatherv(ctx, ap, bp, 2, bad, 0)),
        (
            "allgatherv-counts",
            lambda: xp.allgatherv(ctx, ap, bp, 1, bad, 0, [1, 1]),
        ),
        ("reduce", lambda: xp.reduce(ctx, ap, bp, 2, bad, xp.ReduceOp.SUM, 0, 0)),
        ("scatter", lambda: xp.scatter(ctx, [ap, bp], bp, 2, bad, 0, 0)),
        ("gather", lambda: xp.gather(ctx, ap, bp, 2, bad, 0, 0)),
        ("broadcast", lambda: xp.broadcast(ctx, ap, bp, 2, bad, 0, 0)),
        ("all_to_all", lambda: xp.all_to_all(ctx, ap, bp, 2, bad, 0)),
        ("send", lambda: xp.send(ctx, ap, 2, bad, 1, 0)),
        ("recv", lambda: xp.recv(ctx, bp, 2, bad, 1, 0)),
    ]
    if IS_LINUX:
        calls.append(
            (
                "reduce_scatter",
                lambda: xp.reduce_scatter(ctx, ap, bp, 2, [1, 1], bad, xp.ReduceOp.SUM),
            )
        )
    for name, call in calls:
        with pytest.raises(ValueError, match="Unsupported Gloo datatype 255"):
            call()


def test_invalid_context_and_rank_metadata():
    ctx = xp.rendezvous.Context(0, 2)
    a = np.zeros(2, dtype=np.int32)
    b = np.zeros(2, dtype=np.int32)
    ap, bp = a.ctypes.data, b.ctypes.data
    gt = xp.GlooDataType_t.glooInt32

    with pytest.raises(ValueError, match="allreduce: context must not be None"):
        xp.allreduce(
            None, ap, bp, 2, gt, xp.ReduceOp.SUM, xp.AllreduceAlgorithm.RING, 0
        )
    with pytest.raises(ValueError, match="barrier: context must not be None"):
        xp.barrier(None)

    for name, call in [
        (
            "reduce",
            lambda root: xp.reduce(ctx, ap, bp, 2, gt, xp.ReduceOp.SUM, root, 0),
        ),
        (
            "scatter",
            lambda root: xp.scatter(ctx, [ap, bp], bp, 2, gt, root, 0),
        ),
        ("gather", lambda root: xp.gather(ctx, ap, bp, 2, gt, root, 0)),
        ("broadcast", lambda root: xp.broadcast(ctx, ap, bp, 2, gt, root, 0)),
    ]:
        for root in (-1, 2, 100):
            with pytest.raises(
                ValueError, match=f"{name}: root must be a group-local rank"
            ):
                call(root)

    with pytest.raises(ValueError, match="send: peer must be a group-local rank"):
        xp.send(ctx, ap, 2, gt, 5, 0)
    with pytest.raises(ValueError, match="recv: peer must be a group-local rank"):
        xp.recv(ctx, bp, 2, gt, -1, 0)
    with pytest.raises(RuntimeError, match="peer equals to current rank"):
        xp.send(ctx, ap, 2, gt, 0, 0)

    # all_to_all requires the element count to be divisible by group size.
    with pytest.raises(ValueError, match="all_to_all: size must be divisible"):
        xp.all_to_all(ctx, ap, bp, 1, gt, 0)


# ---------------------------------------------------------------------------
# T17a: allgatherv with per-rank counts
# ---------------------------------------------------------------------------


def _allgatherv_counts_worker(rank, port):
    context, keepalive = make_context(rank, 3, port, prefix="allgatherv-counts")
    gt = gloo_type("glooInt32")

    # counts [1, 2, 3]: total 6, with two guard elements after the result.
    counts = [1, 2, 3]
    local = counts[rank]
    send = np.arange(rank * 10 + 1, rank * 10 + 1 + local, dtype=np.int32)
    recv = np.full(8, -7, dtype=np.int32)
    xp.allgatherv(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        local,
        gt,
        tag=7,
        counts=counts,
    )
    expected = np.array([1, 11, 12, 21, 22, 23], dtype=np.int32)
    np.testing.assert_array_equal(recv[:6], expected)
    np.testing.assert_array_equal(recv[6:], np.array([-7, -7], dtype=np.int32))

    # Unequal counts with a zero-length local slice. Total > 0, so the native
    # allgatherv must still run on every rank (including the zero-count rank).
    counts2 = [2, 1, 0]
    local2 = counts2[rank]
    if local2:
        send2 = np.arange(rank * 10 + 1, rank * 10 + 1 + local2, dtype=np.int32)
    else:
        send2 = np.zeros(1, dtype=np.int32)
    recv2 = np.full(5, -9, dtype=np.int32)
    xp.allgatherv(
        context,
        send2.ctypes.data,
        recv2.ctypes.data,
        local2,
        gt,
        tag=11,
        counts=counts2,
    )
    np.testing.assert_array_equal(recv2[:3], np.array([1, 2, 11], dtype=np.int32))
    np.testing.assert_array_equal(recv2[3:], np.array([-9, -9], dtype=np.int32))

    # All-zero counts: validated local no-op; the recv buffer stays untouched.
    counts3 = [0, 0, 0]
    zero_recv = np.full(4, 123, dtype=np.int32)
    dummy = np.zeros(1, dtype=np.int32)
    xp.allgatherv(
        context,
        dummy.ctypes.data,
        zero_recv.ctypes.data,
        0,
        gt,
        tag=12,
        counts=counts3,
    )
    np.testing.assert_array_equal(zero_recv, np.full(4, 123, dtype=np.int32))

    # Legacy equal-count call (counts=None; size is the per-rank count).
    eq_send = np.arange(rank * 10 + 1, rank * 10 + 3, dtype=np.int32)
    eq_recv = np.zeros(6, dtype=np.int32)
    xp.allgatherv(context, eq_send.ctypes.data, eq_recv.ctypes.data, 2, gt, tag=5)
    np.testing.assert_array_equal(
        eq_recv, np.array([1, 2, 11, 12, 21, 22], dtype=np.int32)
    )

    # Zero-length legacy call is a local no-op.
    zero_eq = np.full(3, 55, dtype=np.int32)
    xp.allgatherv(context, dummy.ctypes.data, zero_eq.ctypes.data, 0, gt, tag=6)
    np.testing.assert_array_equal(zero_eq, np.full(3, 55, dtype=np.int32))

    xp.barrier(context, 99)


def test_allgatherv_counts_order_boundaries_and_zero(unused_tcp_port):
    run_ranks(_allgatherv_counts_worker, 3, unused_tcp_port, timeout=90)


def test_allgatherv_validation_errors():
    # Group rank 1 of a size-3 group; no connection, validation only.
    ctx = xp.rendezvous.Context(1, 3)
    buf = np.zeros(16, dtype=np.int32)
    p = buf.ctypes.data
    gt = gloo_type("glooInt32")

    def call(counts, size=1, datatype=gt):
        xp.allgatherv(ctx, p, p, size, datatype, tag=0, counts=counts)

    with pytest.raises(ValueError, match="counts must have one entry per group rank"):
        call([1, 2], size=2)
    with pytest.raises(ValueError, match=r"counts\[1\] must be non-negative"):
        call([1, -1, 2], size=1)
    with pytest.raises(ValueError, match=r"must equal counts\[rank\]"):
        call([1, 2, 3], size=5)
    # total elements * element size overflows size_t (int64: 2**62 * 8)
    with pytest.raises(OverflowError, match="too large|overflows size_t"):
        call([2**61, 2**61, 0], size=2**61, datatype=gloo_type("glooInt64"))
    # sum of counts overflows size_t
    with pytest.raises(OverflowError, match="too large"):
        call([2**63 - 1, 2**63 - 1, 1], size=2**63 - 1)
    # Bad dtype is rejected after valid counts metadata.
    with pytest.raises(ValueError, match="Unsupported Gloo datatype 255"):
        call([1, 1, 1], size=1, datatype=xp.GlooDataType_t(255))


# ---------------------------------------------------------------------------
# T17c: bitwise reductions for integral dtypes
# ---------------------------------------------------------------------------


def _bitwise_worker(rank, port):
    context, keepalive = make_context(rank, 3, port, prefix="bitwise")
    world = 3
    n = 6
    ops = [("BAND", np.bitwise_and), ("BOR", np.bitwise_or), ("BXOR", np.bitwise_xor)]
    for di, (dtype, name) in enumerate(INTEGER_DTYPES):
        gt = gloo_type(name)
        signed = np.iinfo(dtype).min < 0
        arrays = []
        for r in range(world):
            vals = []
            for i in range(n):
                v = (i * 7 + r * 11 + 3) % 50
                if signed:
                    v -= 25
                vals.append(v)
            arrays.append(np.array(vals, dtype=dtype))
        rank_arr = arrays[rank]
        for oi, (opname, np_op) in enumerate(ops):
            xp_op = getattr(xp.ReduceOp, opname)
            expected = arrays[0]
            for r in range(1, world):
                expected = np_op(expected, arrays[r])
            expected = expected.astype(dtype)
            tag_base = 300 + di * 30 + oi * 5

            # allreduce
            recv = np.zeros(n, dtype=dtype)
            xp.allreduce(
                context,
                rank_arr.ctypes.data,
                recv.ctypes.data,
                n,
                gt,
                xp_op,
                xp.AllreduceAlgorithm.RING,
                tag_base + 1,
            )
            np.testing.assert_array_equal(recv, expected)
            np.testing.assert_array_equal(rank_arr, arrays[rank])

            # reduce on a non-zero root
            root = 1
            sentinel = np.full(n, 42, dtype=dtype)
            recv = sentinel.copy()
            xp.reduce(
                context,
                rank_arr.ctypes.data,
                recv.ctypes.data,
                n,
                gt,
                xp_op,
                root,
                tag_base + 2,
            )
            if rank == root:
                np.testing.assert_array_equal(recv, expected)
            else:
                np.testing.assert_array_equal(recv, sentinel)

            if IS_LINUX:
                counts = [1, 2, 3]
                offset = sum(counts[:rank])
                cnt = counts[rank]
                rs_recv = np.full(cnt, 42, dtype=dtype)
                xp.reduce_scatter(
                    context,
                    rank_arr.ctypes.data,
                    rs_recv.ctypes.data,
                    n,
                    counts,
                    gt,
                    xp_op,
                )
                np.testing.assert_array_equal(
                    rs_recv, expected[offset : offset + cnt].astype(dtype)
                )
                np.testing.assert_array_equal(rank_arr, arrays[rank])
    xp.barrier(context, 777)


def test_bitwise_reductions_integral(unused_tcp_port):
    run_ranks(_bitwise_worker, 3, unused_tcp_port, timeout=120)


def test_bitwise_and_unused_errors_are_clear():
    # Unconnected dummy context: every call below must be rejected during
    # validation before entering Gloo.
    ctx = xp.rendezvous.Context(0, 2)
    fbuf = np.zeros(2, dtype=np.float32)
    fp = fbuf.ctypes.data
    for dtype, name in FLOAT_DTYPES:
        gt = gloo_type(name)
        for opname in ("BAND", "BOR", "BXOR"):
            op = getattr(xp.ReduceOp, opname)
            pattern = f"ReduceOp.{opname}.*{dtype.__name__}"
            with pytest.raises(RuntimeError, match=pattern):
                xp.reduce(ctx, fp, fp, 2, gt, op, 0, 0)
            with pytest.raises(RuntimeError, match=pattern):
                xp.allreduce(ctx, fp, fp, 2, gt, op, xp.AllreduceAlgorithm.RING, 0)
            if IS_LINUX:
                with pytest.raises(RuntimeError, match=pattern):
                    xp.reduce_scatter(ctx, fp, fp, 2, [1, 1], gt, op)

    ibuf = np.zeros(2, dtype=np.int32)
    ip = ibuf.ctypes.data
    for _, gt in [
        ("glooInt32", gloo_type("glooInt32")),
        ("glooFloat32", gloo_type("glooFloat32")),
    ]:
        with pytest.raises(RuntimeError, match="ReduceOp.UNUSED"):
            xp.reduce(ctx, ip, ip, 2, gt, xp.ReduceOp.UNUSED, 0, 0)
        with pytest.raises(RuntimeError, match="ReduceOp.UNUSED"):
            xp.allreduce(
                ctx,
                ip,
                ip,
                2,
                gt,
                xp.ReduceOp.UNUSED,
                xp.AllreduceAlgorithm.RING,
                0,
            )
        if IS_LINUX:
            with pytest.raises(RuntimeError, match="ReduceOp.UNUSED"):
                xp.reduce_scatter(ctx, ip, ip, 2, [1, 1], gt, xp.ReduceOp.UNUSED)


# ---------------------------------------------------------------------------
# T02: reduce non-root output untouched + RAII scratch + exception path
# ---------------------------------------------------------------------------


def _reduce_nonroot_output_worker(rank, port, world, roots):
    context, keepalive = make_context(rank, world, port, prefix="reduce-output")
    dtype_specs = [
        (np.int32, "glooInt32"),
        (np.float16, "glooFloat16"),
        (np.float32, "glooFloat32"),
        (np.int64, "glooInt64"),
        (np.uint8, "glooUint8"),
    ]
    tag = 10
    total_scale = world * (world + 1) // 2
    for root in roots:
        for dtype, name in dtype_specs:
            gt = gloo_type(name)
            base = np.arange(1, 5, dtype=np.float64).astype(dtype)
            send = (base * (rank + 1)).astype(dtype)
            reduced = (base * total_scale).astype(dtype)
            sentinel = make_sentinel(dtype, 4, 37)
            for _ in range(3):
                tag += 1
                recv = sentinel.copy()
                xp.reduce(
                    context,
                    send.ctypes.data,
                    recv.ctypes.data,
                    4,
                    gt,
                    xp.ReduceOp.SUM,
                    root,
                    tag,
                )
                if rank == root:
                    np.testing.assert_array_equal(recv, reduced)
                else:
                    np.testing.assert_array_equal(recv, sentinel)
                np.testing.assert_array_equal(send, (base * (rank + 1)).astype(dtype))

    # Invalid reduction op: must raise before Gloo on every rank, must not
    # corrupt the output buffer, and the context must remain usable.
    fs = np.ones(4, dtype=np.float32)
    frecv = np.full(4, 37.0, dtype=np.float32)
    with pytest.raises(RuntimeError, match="ReduceOp.BAND"):
        xp.reduce(
            context,
            fs.ctypes.data,
            frecv.ctypes.data,
            4,
            gloo_type("glooFloat32"),
            xp.ReduceOp.BAND,
            roots[0],
            0,
        )
    np.testing.assert_array_equal(frecv, np.full(4, 37.0, dtype=np.float32))

    tag += 1
    send = (np.arange(1, 5, dtype=np.int32) * (rank + 1)).astype(np.int32)
    recv = np.zeros(4, dtype=np.int32)
    xp.reduce(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        4,
        gloo_type("glooInt32"),
        xp.ReduceOp.SUM,
        roots[0],
        tag,
    )
    if rank == roots[0]:
        np.testing.assert_array_equal(
            recv, np.arange(1, 5, dtype=np.int32) * total_scale
        )
    xp.barrier(context, 88)


def test_reduce_nonroot_output_untouched_2_ranks(unused_tcp_port):
    run_ranks(_reduce_nonroot_output_worker, 2, unused_tcp_port, 2, [0, 1])


def test_reduce_nonroot_output_untouched_3_ranks(unused_tcp_port):
    run_ranks(_reduce_nonroot_output_worker, 3, unused_tcp_port, 3, [0, 1, 2])


def _reduce_timeout_workspace_worker(rank, port, timed_out):
    from datetime import timedelta

    context, keepalive = make_context(rank, 2, port, prefix="reduce-timeout")
    xp.barrier(context, 5)
    if rank == 0:
        ws = xp.Workspace()
        send = np.arange(1, 9, dtype=np.int32)
        recv = np.full(8, -1, dtype=np.int32)
        context.setTimeout(timedelta(milliseconds=400))
        try:
            xp.reduce(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                8,
                gloo_type("glooInt32"),
                xp.ReduceOp.SUM,
                1,
                6,
                workspace=ws,
            )
        except RuntimeError as exc:
            text = str(exc).lower()
            assert "timed out" in text or "timeout" in text, text
        else:
            raise AssertionError("reduce did not time out without its root peer")
        stats = ws.stats()
        assert stats["allocs"] == 1, stats
        assert stats["releases"] == 1, stats
        assert stats["retained_bytes"] >= 8 * 4, stats
        assert stats["buffers"] == 1, stats
        assert stats["peak_allocated_bytes"] >= 8 * 4, stats
        # The non-root output must remain untouched even on the error path.
        np.testing.assert_array_equal(recv, np.full(8, -1, dtype=np.int32))
        ws.clear()
        cleared = ws.stats()
        assert cleared["retained_bytes"] == 0 and cleared["buffers"] == 0, cleared
        timed_out.set()
    else:
        assert timed_out.wait(20), "rank 0 did not finish its timed-out reduce"


def test_reduce_workspace_lease_released_on_timeout(unused_tcp_port):
    ctx = mp.get_context("spawn")
    timed_out = ctx.Event()
    run_ranks(
        _reduce_timeout_workspace_worker, 2, unused_tcp_port, timed_out, timeout=60
    )


# ---------------------------------------------------------------------------
# T08: Workspace reuse / stats / retention / exceptions
# ---------------------------------------------------------------------------


STAT_KEYS = {
    "allocs",
    "reuses",
    "releases",
    "retained_bytes",
    "peak_retained_bytes",
    "peak_allocated_bytes",
    "buffers",
}


def _assert_ws_tuple(stats, expected, *, rank):
    got = (
        stats["allocs"],
        stats["reuses"],
        stats["releases"],
        stats["buffers"],
    )
    assert got == expected, f"rank {rank}: {got} != {expected}: {stats}"


def _workspace_reduce_worker(rank, port):
    context, keepalive = make_context(rank, 2, port, prefix="workspace-reduce")
    ws = xp.Workspace()
    root = 1
    tag = 0
    total_scale = 3  # P=2: rank0*1 + rank1*2

    def do_reduce(send, recv, gt, ws_arg):
        nonlocal tag
        tag += 1
        xp.reduce(
            context,
            send.ctypes.data,
            recv.ctypes.data,
            send.size,
            gt,
            xp.ReduceOp.SUM,
            root,
            tag,
            workspace=ws_arg,
        )

    def check_root_and_stats(
        recv, expected, sentinel, expected_tuple=None, retained=None
    ):
        if rank == root:
            np.testing.assert_array_equal(recv, expected)
            if expected_tuple is not None:
                s = ws.stats()
                assert set(s) == STAT_KEYS, s
                _assert_ws_tuple(s, (0, 0, 0, 0), rank=rank)
                assert s["retained_bytes"] == 0 and s["peak_retained_bytes"] == 0
        else:
            np.testing.assert_array_equal(recv, sentinel)
            if expected_tuple is not None:
                s = ws.stats()
                assert set(s) == STAT_KEYS, s
                _assert_ws_tuple(s, expected_tuple, rank=rank)
                if retained is not None:
                    assert s["retained_bytes"] == retained, s

    # Call 1: int32, 16 elements = 64 bytes -> first allocation.
    base = np.arange(1, 17, dtype=np.float64).astype(np.int32)
    send = (base * (rank + 1)).astype(np.int32)
    expected = (base * total_scale).astype(np.int32)
    sentinel = make_sentinel(np.int32, 16, 42)
    recv = sentinel.copy()
    do_reduce(send, recv, gloo_type("glooInt32"), ws)
    check_root_and_stats(recv, expected, sentinel, (1, 0, 1, 1), 64)
    if rank == 0:
        s = ws.stats()
        assert s["peak_retained_bytes"] >= 64 and s["peak_allocated_bytes"] >= 64

    # Call 2: same shape -> reuse of the 64-byte buffer.
    recv = sentinel.copy()
    do_reduce(send, recv, gloo_type("glooInt32"), ws)
    check_root_and_stats(recv, expected, sentinel, (1, 1, 2, 1), 64)

    # Call 3: int64, 32 elements = 256 bytes -> new allocation.
    base64 = np.arange(1, 33, dtype=np.int64)
    send64 = base64 * (rank + 1)
    expected64 = base64 * total_scale
    sentinel64 = make_sentinel(np.int64, 32, 42)
    recv64 = sentinel64.copy()
    do_reduce(send64, recv64, gloo_type("glooInt64"), ws)
    check_root_and_stats(recv64, expected64, sentinel64, (2, 1, 3, 2), 64 + 256)
    if rank == 0:
        s = ws.stats()
        assert s["peak_retained_bytes"] >= 320, s
        assert s["peak_allocated_bytes"] >= 256, s

    # Call 4: same int64 shape -> reuse.
    recv64 = sentinel64.copy()
    do_reduce(send64, recv64, gloo_type("glooInt64"), ws)
    check_root_and_stats(recv64, expected64, sentinel64, (2, 2, 4, 2), 320)

    # Call 5: back to int32 64 bytes -> best-fit reuses the 64-byte buffer.
    recv = sentinel.copy()
    do_reduce(send, recv, gloo_type("glooInt32"), ws)
    check_root_and_stats(recv, expected, sentinel, (2, 3, 5, 2), 320)

    # Call 6: float32, 8 elements = 32 bytes -> fits in the 64-byte buffer.
    base8 = np.arange(1, 9, dtype=np.float32)
    send8 = base8 * (rank + 1)
    expected8 = base8 * total_scale
    sentinel8 = make_sentinel(np.float32, 8, 42.0)
    recv8 = sentinel8.copy()
    do_reduce(send8, recv8, gloo_type("glooFloat32"), ws)
    check_root_and_stats(recv8, expected8, sentinel8, (2, 4, 6, 2), 320)

    # clear() drops free buffers but keeps the counters.
    ws.clear()
    s = ws.stats()
    if rank == 0:
        assert s["retained_bytes"] == 0 and s["buffers"] == 0, s
        _assert_ws_tuple(s, (2, 4, 6, 0), rank=rank)
    else:
        assert s["retained_bytes"] == 0 and s["buffers"] == 0, s

    # Call 7: after clear() the next call allocates again.
    recv = sentinel.copy()
    do_reduce(send, recv, gloo_type("glooInt32"), ws)
    check_root_and_stats(recv, expected, sentinel, (3, 4, 7, 1), 64)

    xp.barrier(context, 61)


def test_workspace_reduce_stats_and_reuse(unused_tcp_port):
    run_ranks(_workspace_reduce_worker, 2, unused_tcp_port, timeout=90)


def _workspace_retention_worker(rank, port):
    context, keepalive = make_context(rank, 2, port, prefix="workspace-retain")
    root = 1
    tag = 0
    total_scale = 3

    def reduce_with(ws_arg, base, dtype, gloo_name):
        nonlocal tag
        gt = gloo_type(gloo_name)
        send = (base * (rank + 1)).astype(dtype)
        expected = (base * total_scale).astype(dtype)
        sentinel = make_sentinel(dtype, base.size, 42)
        recv = sentinel.copy()
        tag += 1
        xp.reduce(
            context,
            send.ctypes.data,
            recv.ctypes.data,
            send.size,
            gt,
            xp.ReduceOp.SUM,
            root,
            tag,
            workspace=ws_arg,
        )
        if rank == root:
            np.testing.assert_array_equal(recv, expected)
        else:
            np.testing.assert_array_equal(recv, sentinel)

    # max_buffers=1 + max_retain_bytes=128: a 256-byte buffer is dropped on
    # release, the 64-byte one is retained.
    ws = xp.Workspace(max_retain_bytes=128, max_buffers=1)
    assert ws.max_retain_bytes == 128 and ws.max_buffers == 1
    b16 = np.arange(1, 17, dtype=np.int32)
    b32_64 = np.arange(1, 33, dtype=np.int64)

    reduce_with(ws, b16, np.int32, "glooInt32")
    if rank == 0:
        s = ws.stats()
        _assert_ws_tuple(s, (1, 0, 1, 1), rank=rank)
        assert s["retained_bytes"] == 64, s
    reduce_with(ws, b32_64, np.int64, "glooInt64")
    if rank == 0:
        s = ws.stats()
        _assert_ws_tuple(s, (2, 0, 2, 1), rank=rank)
        assert s["retained_bytes"] == 64, s
        assert s["retained_bytes"] <= 128 and s["buffers"] <= 1, s
    reduce_with(ws, b16, np.int32, "glooInt32")  # reuses the 64-byte buffer
    if rank == 0:
        s = ws.stats()
        _assert_ws_tuple(s, (2, 1, 3, 1), rank=rank)
        assert s["retained_bytes"] == 64, s
    reduce_with(ws, b32_64, np.int64, "glooInt64")  # 256-byte dropped again
    if rank == 0:
        s = ws.stats()
        _assert_ws_tuple(s, (3, 1, 4, 1), rank=rank)
        assert s["retained_bytes"] == 64, s

    # max_retain_bytes=0: nothing is retained.
    ws_zero = xp.Workspace(max_retain_bytes=0, max_buffers=4)
    b4 = np.arange(1, 5, dtype=np.int32)
    reduce_with(ws_zero, b4, np.int32, "glooInt32")
    reduce_with(ws_zero, b4, np.int32, "glooInt32")
    if rank == 0:
        s = ws_zero.stats()
        _assert_ws_tuple(s, (2, 0, 2, 0), rank=rank)
        assert s["retained_bytes"] == 0, s

    # max_retain_bytes=32, max_buffers=4: only buffers <= 32 bytes are kept.
    ws_byte_cap = xp.Workspace(max_retain_bytes=32, max_buffers=4)
    reduce_with(ws_byte_cap, b16, np.int32, "glooInt32")  # 64 bytes -> dropped
    reduce_with(ws_byte_cap, b16, np.int32, "glooInt32")  # 64 bytes -> new alloc
    reduce_with(ws_byte_cap, b4, np.int32, "glooInt32")  # 16 bytes -> kept
    reduce_with(ws_byte_cap, b4, np.int32, "glooInt32")  # 16 bytes -> reused
    if rank == 0:
        s = ws_byte_cap.stats()
        _assert_ws_tuple(s, (3, 1, 4, 1), rank=rank)
        assert s["retained_bytes"] == 16, s

    xp.barrier(context, 62)


def test_workspace_retention_limits(unused_tcp_port):
    run_ranks(_workspace_retention_worker, 2, unused_tcp_port, timeout=90)


# ---------------------------------------------------------------------------
# T08: reduce_scatter default workspace path + explicit inplace path
# ---------------------------------------------------------------------------


def _reduce_scatter_workspace_worker(rank, port):
    context, keepalive = make_context(rank, 3, port, prefix="rs-workspace")
    counts = [1, 2, 3]
    size = 6
    offset = sum(counts[:rank])
    cnt = counts[rank]
    ws = xp.Workspace()
    gt32 = gloo_type("glooInt32")
    gt64 = gloo_type("glooInt64")
    sentinel_value = -5

    base6 = np.arange(1, 7, dtype=np.int32)
    send = (base6 * (rank + 1)).astype(np.int32)
    original = send.copy()
    expected = (base6 * 6)[offset : offset + cnt].astype(np.int32)

    # A: default path (int32, 24 bytes) -> first allocation on every rank.
    recv = np.full(cnt + 2, sentinel_value, dtype=np.int32)
    xp.reduce_scatter(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        size,
        counts,
        gt32,
        xp.ReduceOp.SUM,
        workspace=ws,
        inplace=False,
    )
    np.testing.assert_array_equal(send, original)
    np.testing.assert_array_equal(recv[:cnt], expected)
    np.testing.assert_array_equal(
        recv[cnt:], np.full(2, sentinel_value, dtype=np.int32)
    )
    s = ws.stats()
    _assert_ws_tuple(s, (1, 0, 1, 1), rank=rank)
    assert s["retained_bytes"] >= 24 and s["peak_allocated_bytes"] >= 24, s

    # B: same shape -> reuse.
    recv = np.full(cnt + 2, sentinel_value, dtype=np.int32)
    xp.reduce_scatter(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        size,
        counts,
        gt32,
        xp.ReduceOp.SUM,
        workspace=ws,
    )
    np.testing.assert_array_equal(recv[:cnt], expected)
    s = ws.stats()
    _assert_ws_tuple(s, (1, 1, 2, 1), rank=rank)

    # C: int64 (48 bytes) -> new allocation, does not fit the 24-byte buffer.
    base6_64 = np.arange(1, 7, dtype=np.int64)
    send64 = base6_64 * (rank + 1)
    orig64 = send64.copy()
    expected64 = (base6_64 * 6)[offset : offset + cnt]
    recv64 = np.full(cnt + 2, sentinel_value, dtype=np.int64)
    xp.reduce_scatter(
        context,
        send64.ctypes.data,
        recv64.ctypes.data,
        size,
        counts,
        gt64,
        xp.ReduceOp.SUM,
        workspace=ws,
    )
    np.testing.assert_array_equal(send64, orig64)
    np.testing.assert_array_equal(recv64[:cnt], expected64)
    np.testing.assert_array_equal(
        recv64[cnt:], np.full(2, sentinel_value, dtype=np.int64)
    )
    s = ws.stats()
    _assert_ws_tuple(s, (2, 1, 3, 2), rank=rank)

    # D: int32 again -> best-fit reuses the 24-byte buffer.
    recv = np.full(cnt + 2, sentinel_value, dtype=np.int32)
    xp.reduce_scatter(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        size,
        counts,
        gt32,
        xp.ReduceOp.SUM,
        workspace=ws,
    )
    np.testing.assert_array_equal(recv[:cnt], expected)
    s = ws.stats()
    _assert_ws_tuple(s, (2, 2, 4, 2), rank=rank)

    # E: explicit inplace path. recv is this rank's contiguous slice of send.
    send_ip = (base6 * (rank + 1)).astype(np.int32).copy()
    before_ip = send_ip.copy()
    recv_view = send_ip[offset : offset + cnt]
    stats_before = ws.stats()
    xp.reduce_scatter(
        context,
        send_ip.ctypes.data,
        recv_view.ctypes.data,
        size,
        counts,
        gt32,
        xp.ReduceOp.SUM,
        workspace=ws,
        inplace=True,
    )
    np.testing.assert_array_equal(recv_view, expected)
    assert not np.array_equal(send_ip, before_ip), "inplace must overwrite sendbuf"
    assert ws.stats() == stats_before, (rank, stats_before, ws.stats())

    # Default path still works after inplace and reuses the 24-byte buffer.
    recv = np.full(cnt + 2, sentinel_value, dtype=np.int32)
    xp.reduce_scatter(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        size,
        counts,
        gt32,
        xp.ReduceOp.SUM,
        workspace=ws,
    )
    np.testing.assert_array_equal(recv[:cnt], expected)
    s = ws.stats()
    _assert_ws_tuple(s, (2, 3, 5, 2), rank=rank)

    ws.clear()
    cleared = ws.stats()
    assert cleared["retained_bytes"] == 0 and cleared["buffers"] == 0, cleared
    xp.barrier(context, 321)


def test_reduce_scatter_workspace_and_inplace(unused_tcp_port):
    if not IS_LINUX:
        pytest.skip("Gloo reduce_scatter is only available on Linux")
    run_ranks(_reduce_scatter_workspace_worker, 3, unused_tcp_port, timeout=90)


def test_reduce_scatter_validation_errors():
    if not IS_LINUX:
        pytest.skip("Gloo reduce_scatter is only available on Linux")
    gt = gloo_type("glooInt32")

    # recvElems metadata checks.
    ctx = xp.rendezvous.Context(0, 2)
    buf = np.zeros(8, dtype=np.int32)
    p = buf.ctypes.data
    with pytest.raises(
        ValueError, match="recvElems must have one entry per group rank"
    ):
        xp.reduce_scatter(ctx, p, p, 2, [2], gt, xp.ReduceOp.SUM)
    with pytest.raises(ValueError, match=r"recvElems\[1\] must be non-negative"):
        xp.reduce_scatter(ctx, p, p, 1, [1, -1], gt, xp.ReduceOp.SUM)
    with pytest.raises(ValueError, match=r"sum\(recvElems\) must equal size"):
        xp.reduce_scatter(ctx, p, p, 2, [1, 2], gt, xp.ReduceOp.SUM)
    with pytest.raises(ValueError, match="exceeds INT_MAX"):
        xp.reduce_scatter(ctx, p, p, 2**31, [2**30, 2**30], gt, xp.ReduceOp.SUM)

    # inplace=True requires recvbuf to be the rank's slice of sendbuf.
    send = np.arange(3, dtype=np.int32)
    wrong_recv = np.zeros(2, dtype=np.int32)
    ctx_rank1 = xp.rendezvous.Context(1, 2)
    with pytest.raises(ValueError, match="inplace=True requires recvbuf"):
        xp.reduce_scatter(
            ctx_rank1,
            send.ctypes.data,
            wrong_recv.ctypes.data,
            3,
            [1, 2],
            gt,
            xp.ReduceOp.SUM,
            inplace=True,
        )
    # Rank 0's slice starts at offset 0: a separate output buffer is rejected.
    ctx_rank0 = xp.rendezvous.Context(0, 2)
    wrong_recv0 = np.zeros(1, dtype=np.int32)
    with pytest.raises(ValueError, match="inplace=True requires recvbuf"):
        xp.reduce_scatter(
            ctx_rank0,
            send.ctypes.data,
            wrong_recv0.ctypes.data,
            3,
            [1, 2],
            gt,
            xp.ReduceOp.SUM,
            inplace=True,
        )
    # A wrong offset inside sendbuf is rejected as well.
    wrong_slice = send[2:4]  # offset 2 -> must be offset 1 for rank 1
    with pytest.raises(ValueError, match="inplace=True requires recvbuf"):
        xp.reduce_scatter(
            ctx_rank1,
            send.ctypes.data,
            wrong_slice.ctypes.data,
            3,
            [1, 2],
            gt,
            xp.ReduceOp.SUM,
            inplace=True,
        )


def test_reduce_scatter_is_linux_only():
    if IS_LINUX:
        assert hasattr(xp, "reduce_scatter")
    else:
        assert not hasattr(xp, "reduce_scatter")


# ---------------------------------------------------------------------------
# T01: ProcessGroupGloo.scatter per-slice element count + guard protection
# ---------------------------------------------------------------------------


def _new_pg(rank, world_size, port, group_name):
    from ..process_group import ProcessGroupGloo

    opts = ProcessGroupGloo.Options()
    opts.master_ip = "127.0.0.1"
    opts.master_port = port
    return ProcessGroupGloo(
        "127.0.0.1", rank, world_size, group_name=group_name, pg_options=opts
    )


def _scatter_guarded_worker(rank, port):
    pg = _new_pg(rank, 2, port, "scatter-guard")

    def fresh():
        send0 = np.array([10, 11, 901, 902], dtype=np.int32)
        send1 = np.array([12, 13, 903, 904], dtype=np.int32)
        recv = np.full(4, -1, dtype=np.int32)
        return send0, send1, recv

    def check(send0, send1, recv):
        expected = (
            np.array([10, 11, -1, -1], dtype=np.int32)
            if rank == 0
            else np.array([12, 13, -1, -1], dtype=np.int32)
        )
        np.testing.assert_array_equal(recv, expected)
        # Guards after the 2-element views must not be overwritten.
        np.testing.assert_array_equal(send0[2:], np.array([901, 902], dtype=np.int32))
        np.testing.assert_array_equal(send1[2:], np.array([903, 904], dtype=np.int32))
        # The sent views themselves are read-only as far as the callee goes.
        np.testing.assert_array_equal(send0[:2], np.array([10, 11], dtype=np.int32))
        np.testing.assert_array_equal(send1[:2], np.array([12, 13], dtype=np.int32))

    # Round 1: root 0, non-root passes None.
    send0, send1, recv = fresh()
    if rank == 0:
        pg.scatter([send0[:2], send1[:2]], recv[:2], root=0)
    else:
        pg.scatter(None, recv[:2], root=0)
    check(send0, send1, recv)

    # Round 2: non-zero root=1; non-root passes a legacy placeholder list whose
    # dtype and length are deliberately wrong and must be ignored.
    send0, send1, recv = fresh()
    if rank == 1:
        pg.scatter([send0[:2], send1[:2]], recv[:2], root=1)
    else:
        pg.scatter([np.zeros(3, dtype=np.int64)], recv[:2], root=1)
    check(send0, send1, recv)

    # Round 3: root 1, non-root passes an empty list.
    send0, send1, recv = fresh()
    if rank == 1:
        pg.scatter([send0[:2], send1[:2]], recv[:2], root=1)
    else:
        pg.scatter([], recv[:2], root=1)
    check(send0, send1, recv)

    # Round 4: raw binding on the same context. Root 0 passes valid slices; the
    # non-root passes two bogus pointers that must never be dereferenced.
    send0, send1, recv = fresh()
    gt = xp.GlooDataType_t.glooInt32
    if rank == 0:
        xp.scatter(
            pg._context,
            [send0[:2].ctypes.data, send1[:2].ctypes.data],
            recv[:2].ctypes.data,
            2,
            gt,
            0,
            4,
        )
    else:
        xp.scatter(pg._context, [1, 2], recv[:2].ctypes.data, 2, gt, 0, 4)
    check(send0, send1, recv)


def test_scatter_guards_two_ranks(unused_tcp_port):
    run_ranks(_scatter_guarded_worker, 2, unused_tcp_port, timeout=90)


def _scatter_guarded_three_worker(rank, port):
    pg = _new_pg(rank, 3, port, "scatter-guard-3")
    slices = [
        np.array([10, 11, 901, 902], dtype=np.int32),
        np.array([12, 13, 903, 904], dtype=np.int32),
        np.array([14, 15, 905, 906], dtype=np.int32),
    ]
    recv = np.full(4, -1, dtype=np.int32)
    root = 1
    if rank == root:
        pg.scatter([s[:2] for s in slices], recv[:2], root=root)
    else:
        pg.scatter(None, recv[:2], root=root)
    np.testing.assert_array_equal(
        recv, np.array([10 + 2 * rank, 11 + 2 * rank, -1, -1], dtype=np.int32)
    )
    for i, s in enumerate(slices):
        np.testing.assert_array_equal(
            s,
            np.array(
                [10 + 2 * i, 11 + 2 * i, 901 + 2 * i, 902 + 2 * i], dtype=np.int32
            ),
        )
    xp.barrier(pg._context, 12)


def test_scatter_guards_three_ranks(unused_tcp_port):
    run_ranks(_scatter_guarded_three_worker, 3, unused_tcp_port, timeout=90)


def _scatter_subgroup_worker(global_rank, port, done):
    if global_rank == 0:
        # Not a member of the [1, 2] subgroup: never joins its communication.
        assert done.wait(30)
        return
    local_rank = global_rank - 1
    pg = _new_pg(local_rank, 2, port, "subgroup-1-2")
    assert pg.rank == local_rank and pg.world_size == 2
    send0 = np.array([10, 11, 901, 902], dtype=np.int32)
    send1 = np.array([12, 13, 903, 904], dtype=np.int32)
    recv = np.full(4, -1, dtype=np.int32)
    root = 1  # group-local root == global rank 2
    if local_rank == root:
        pg.scatter([send0[:2], send1[:2]], recv[:2], root=root)
    else:
        pg.scatter(None, recv[:2], root=root)
    expected = (
        np.array([10, 11, -1, -1], dtype=np.int32)
        if local_rank == 0
        else np.array([12, 13, -1, -1], dtype=np.int32)
    )
    np.testing.assert_array_equal(recv, expected)
    np.testing.assert_array_equal(send0[2:], np.array([901, 902], dtype=np.int32))
    np.testing.assert_array_equal(send1[2:], np.array([903, 904], dtype=np.int32))
    if local_rank == 1:
        done.set()


def test_scatter_guards_subgroup(unused_tcp_port):
    ctx = mp.get_context("spawn")
    done = ctx.Event()
    run_ranks(_scatter_subgroup_worker, 3, unused_tcp_port, done, timeout=90)


def _scatter_pg_validation_worker(rank, port, done):
    pg = _new_pg(rank, 2, port, "scatter-validation")
    if rank == 0:
        recv = np.zeros(2, dtype=np.int32)
        good = [np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32)]
        with pytest.raises((ValueError, TypeError)) as excinfo:
            pg.scatter(None, recv, root=0)
        assert "scatter" in str(excinfo.value).lower()
        with pytest.raises((ValueError, TypeError)) as excinfo:
            pg.scatter(good[:1], recv, root=0)
        assert "scatter" in str(excinfo.value).lower()
        with pytest.raises((ValueError, TypeError)) as excinfo:
            pg.scatter(
                [np.zeros(3, dtype=np.int32), np.zeros(2, dtype=np.int32)],
                recv,
                root=0,
            )
        assert "scatter" in str(excinfo.value).lower()
        with pytest.raises((TypeError, ValueError)) as excinfo:
            pg.scatter(
                [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)],
                recv,
                root=0,
            )
        assert "scatter" in str(excinfo.value).lower()
        done.set()
    else:
        assert done.wait(20)


def test_scatter_pg_validation_errors(unused_tcp_port):
    ctx = mp.get_context("spawn")
    done = ctx.Event()
    run_ranks(_scatter_pg_validation_worker, 2, unused_tcp_port, done, timeout=90)


def test_scatter_binding_validation_errors():
    ctx = xp.rendezvous.Context(0, 2)
    a = np.zeros(2, dtype=np.int32)
    b = np.zeros(2, dtype=np.int32)
    ap, bp = a.ctypes.data, b.ctypes.data
    gt = xp.GlooDataType_t.glooInt32

    with pytest.raises(
        ValueError,
        match="scatter: root rank 0 requires exactly one send buffer per group rank",
    ):
        xp.scatter(ctx, [ap], bp, 2, gt, 0, 0)
    with pytest.raises(ValueError, match="scatter: root must be a group-local rank"):
        xp.scatter(ctx, [ap, bp], bp, 2, gt, 2, 0)
    with pytest.raises(ValueError, match="scatter: root send slice 0 must not be null"):
        xp.scatter(ctx, [0, bp], bp, 2, gt, 0, 0)
    with pytest.raises(ValueError, match="scatter: recvbuf must not be null"):
        xp.scatter(ctx, [ap, bp], 0, 2, gt, 0, 0)
    with pytest.raises(OverflowError, match="overflows size_t"):
        xp.scatter(ctx, [ap, bp], bp, 1 << 62, gt, 0, 0)
    with pytest.raises(
        ValueError,
        match="scatter: root rank 0 requires exactly one send buffer per group rank",
    ):
        xp.scatter(ctx, None, bp, 2, gt, 0, 0)


# ---------------------------------------------------------------------------
# T03 / T17e: TCPStore raw bytes helpers and GIL release for blocking calls
# ---------------------------------------------------------------------------


def _tcp_store_options(port, *, server, num_workers, timeout=10):
    options = xp.rendezvous.TCPStoreOptions()
    options.port = port
    options.isServer = server
    options.numWorkers = num_workers
    options.timeout = timedelta(seconds=timeout)
    return options


def test_tcp_store_bytes_roundtrip_and_delete(unused_tcp_port):
    options = _tcp_store_options(unused_tcp_port, server=True, num_workers=1)
    store = xp.rendezvous.TCPStore("127.0.0.1", options)
    payload = b"\x00\x01\xffhello\x00world\x80"
    store.set_bytes("raw/key", payload)
    assert store.get_bytes("raw/key") == payload
    store.set_bytes("empty", b"")
    assert store.get_bytes("empty") == b""
    assert store.delete_key("raw/key") is True
    assert store.delete_key("raw/key") is False
    # Legacy list-of-char helpers still work next to the bytes API.
    store.set("legacy", list("value"))
    assert store.get("legacy") == list("value")


def _tcp_store_gil_worker(rank, port, operation, ready, go, done):
    if rank == 0:
        options = _tcp_store_options(port, server=True, num_workers=2)
        store = xp.rendezvous.TCPStore("127.0.0.1", options)
        assert ready.wait(10), "client did not connect"
        entered = threading.Event()
        result = {}

        def blocking_call():
            entered.set()
            if operation == "get_bytes":
                result["value"] = store.get_bytes("delayed")
            else:
                store.wait(["delayed"], timedelta(seconds=10))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(blocking_call)
            assert entered.wait(10), "worker thread did not start"
            assert not future.done()
            # Only reachable while the worker thread is blocked in the native
            # TCPStore call with the GIL released.
            go.set()
            future.result(timeout=20)
        if operation == "get_bytes":
            assert result["value"] == b"\x00payload\xff"
        done.set()
    else:
        options = _tcp_store_options(port, server=False, num_workers=2)
        store = xp.rendezvous.TCPStore("127.0.0.1", options)
        ready.set()
        assert go.wait(10), "rank 0 main thread did not signal while blocked"
        store.set_bytes("delayed", b"\x00payload\xff")
        assert done.wait(15), "rank 0 did not finish reading the delayed key"


@pytest.mark.parametrize("operation", ["get_bytes", "wait"])
def test_tcp_store_blocking_ops_release_gil(operation, unused_tcp_port):
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    go = ctx.Event()
    done = ctx.Event()
    processes = [
        ctx.Process(
            target=_tcp_store_gil_worker,
            args=(rank, unused_tcp_port, operation, ready, go, done),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 50
        for process in processes:
            process.join(max(0.05, deadline - time.monotonic()))
        codes = [process.exitcode for process in processes]
        assert codes == [0, 0], f"rank exit codes: {codes}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def _tcp_store_ctor_worker(rank, port, go, done, received):
    if rank == 0:
        started = threading.Event()

        def helper():
            assert started.wait(10)
            go.set()

        helper_thread = threading.Thread(target=helper, daemon=True)
        helper_thread.start()
        started.set()
        options = _tcp_store_options(port, server=True, num_workers=2)
        # The server constructor waits for the second worker; the helper thread
        # above can only release the worker if the GIL is released by the ctor.
        store = xp.rendezvous.TCPStore("127.0.0.1", options)
        assert go.is_set(), "helper thread could not run during TCPStore ctor"
        helper_thread.join(5)
        store.set_bytes("server-key", b"ok")
        assert store.get_bytes("server-key") == b"ok"
        # Keep the server alive until the client has read the key; otherwise
        # the server may exit and reset the client's CHECK connection (Linux
        # scheduler race).
        assert received.wait(15), "client did not read server-key before exit"
        done.set()
    else:
        assert go.wait(15), "server ctor blocked the GIL; worker never got go"
        options = _tcp_store_options(port, server=False, num_workers=2)
        store = xp.rendezvous.TCPStore("127.0.0.1", options)
        assert store.get_bytes("server-key") == b"ok"
        received.set()
        assert done.wait(15)


def test_tcp_store_ctor_releases_gil(unused_tcp_port):
    ctx = mp.get_context("spawn")
    go = ctx.Event()
    done = ctx.Event()
    received = ctx.Event()
    processes = [
        ctx.Process(
            target=_tcp_store_ctor_worker,
            args=(rank, unused_tcp_port, go, done, received),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 50
        for process in processes:
            process.join(max(0.05, deadline - time.monotonic()))
        codes = [process.exitcode for process in processes]
        assert codes == [0, 0], f"rank exit codes: {codes}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
