# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Cross-platform low-level Gloo coverage using TCPStore.

Every test here uses the C++ ``TCPStore`` + a dynamically allocated port and the
platform-appropriate Gloo transport (Linux TCP, Windows/macOS libuv).  The
historical ``test_pygloo.py`` relies on ``FileStore``, which is unsupported on
Windows, so before this file almost all Gloo operation coverage was skipped on
Windows.

The tests are written to run against both the pre-fix baseline and the fixed
implementation:

* Native binding calls keep the historical positional argument order (new
  parameters are keyword-only / appended, per the project compatibility rules).
* ``scatter`` at the binding level has always taken the per-slice element
  count, so the same buffers are safe and correct on both baseline and fixed
  builds.  The *ProcessGroup* scatter bug is exercised separately with
  guard-backed allocations as a hard regression gate: it fails safely on the
  pre-fix baseline and must pass once the fix lands.  It is not marked
  ``xfail``/``skip``, so a regression (wrong payload, overwritten guard, child
  process error or timeout) makes pytest fail; the baseline reproduction lives
  in the independent notes script, not in this test.
* ``allgatherv`` with explicit per-rank counts is feature-detected and
  skipped with a concrete reason on builds that do not expose the overload.
"""

from __future__ import annotations

import inspect
import sys
import sysconfig

import numpy as np
import pytest

from .. import xoscar_pygloo as xp
from ._helpers import GLOO_TRANSPORT, IS_LINUX, make_gloo_context, run_ranks

pytestmark = [
    pytest.mark.collective,
    pytest.mark.skipif(
        GLOO_TRANSPORT == "tcp" and not hasattr(xp.transport, "tcp"),
        reason="Gloo TCP transport is not available in this build",
    ),
]

_HAS_REDUCE_SCATTER = IS_LINUX and hasattr(xp, "reduce_scatter")
#: Whether the binding exposes the counts overload for allgatherv.
_HAS_ALLGATHERV_COUNTS = "counts" in (getattr(xp.allgatherv, "__doc__", "") or "")


def _dt():
    return xp.GlooDataType_t.glooInt32


# ---------------------------------------------------------------------------
# Rank workers (module-level so they can be pickled by the spawn context)
# ---------------------------------------------------------------------------


def worker_allreduce_and_barrier(rank, port):
    """2 ranks: RING, BCUBE and UNSPECIFIED allreduce + barrier."""
    r = make_gloo_context(rank, 2, port=port, timeout=40.0)
    n = 64
    base = np.arange(n, dtype=np.int32) + 1
    send = base * (rank + 1)
    expected = base * 3
    # ``UNSPECIFIED`` is absent from some versions of the bindings.
    algorithm_names = [
        name
        for name in ("RING", "BCUBE", "UNSPECIFIED")
        if hasattr(xp.AllreduceAlgorithm, name)
    ]
    for name in algorithm_names:
        algorithm = getattr(xp.AllreduceAlgorithm, name)
        recv = np.full(n, -1, dtype=np.int32)
        xp.allreduce(
            r.context,
            send.ctypes.data,
            recv.ctypes.data,
            n,
            _dt(),
            xp.ReduceOp.SUM,
            algorithm,
            11,
        )
        np.testing.assert_array_equal(recv, expected, err_msg=f"allreduce {name}")
        np.testing.assert_array_equal(send, base * (rank + 1))
    # Barrier must complete on every rank and keep the context usable.
    xp.barrier(r.context)
    recv = np.full(n, -1, dtype=np.int32)
    xp.allreduce(
        r.context,
        send.ctypes.data,
        recv.ctypes.data,
        n,
        _dt(),
        xp.ReduceOp.SUM,
        xp.AllreduceAlgorithm.RING,
        12,
    )
    np.testing.assert_array_equal(recv, expected)
    xp.barrier(r.context, 3)
    r.close()


def worker_reduce_gather_allgather(rank, port):
    """3 ranks: reduce / gather with non-zero root, allgather, non-root output kept."""
    r = make_gloo_context(rank, 3, port=port, timeout=40.0)
    n = 8

    # reduce with root=1 (group-local rank); non-root recv must stay untouched.
    send = (np.arange(n, dtype=np.int32) + 1) * (rank + 1)
    recv = np.full(n, -7, dtype=np.int32)
    xp.reduce(
        r.context, send.ctypes.data, recv.ctypes.data, n, _dt(), xp.ReduceOp.SUM, 1, 5
    )
    if rank == 1:
        np.testing.assert_array_equal(recv, (np.arange(n, dtype=np.int32) + 1) * 6)
    else:
        np.testing.assert_array_equal(recv, np.full(n, -7, dtype=np.int32))

    # gather with root=2 and a non-trivial send pattern.
    gsend = np.array([rank * 10 + 1, rank * 10 + 2], dtype=np.int32)
    grecv = np.full((3, 2), -5, dtype=np.int32)
    xp.gather(r.context, gsend.ctypes.data, grecv.ctypes.data, gsend.size, _dt(), 2, 3)
    if rank == 2:
        np.testing.assert_array_equal(
            grecv, np.array([[1, 2], [11, 12], [21, 22]], dtype=np.int32)
        )
    else:
        np.testing.assert_array_equal(grecv, np.full((3, 2), -5, dtype=np.int32))

    # allgather over all 3 ranks.
    asend = np.array([[rank + 1, rank + 2], [rank + 3, rank + 4]], dtype=np.int32)
    arecv = np.full((3, 2, 2), -1, dtype=np.int32)
    xp.allgather(r.context, asend.ctypes.data, arecv.ctypes.data, asend.size, _dt(), 9)
    expected = np.stack(
        [np.array([[i + 1, i + 2], [i + 3, i + 4]], dtype=np.int32) for i in range(3)]
    )
    np.testing.assert_array_equal(arecv, expected)
    r.close()


def worker_scatter_guards(rank, port):
    """3 ranks: binding-level scatter takes the per-slice count (safe on baseline).

    Root slices and the receive buffer are views inside oversized guard-backed
    allocations; the binding must transfer exactly ``n`` elements per slice and
    leave every guard element untouched.
    """
    r = make_gloo_context(rank, 3, port=port, timeout=40.0)
    p, n = 3, 4
    root = 1
    if rank == root:
        backings = []
        for i in range(p):
            backing = np.full(p * n, -900 - i, dtype=np.int32)
            backing[:n] = (i + 1) * 100 + np.arange(n, dtype=np.int32)
            backings.append(backing)
        sendptrs = [b.ctypes.data for b in backings]
    else:
        backings = []
        sendptrs = []
    recv_backing = np.full(p * n, -1, dtype=np.int32)
    recv = recv_backing[:n]
    xp.scatter(r.context, sendptrs, recv.ctypes.data, n, _dt(), root, 7)

    if rank == root:
        expected = (rank + 1) * 100 + np.arange(n, dtype=np.int32)
    else:
        expected = (rank + 1) * 100 + np.arange(n, dtype=np.int32)
    np.testing.assert_array_equal(recv, expected)
    np.testing.assert_array_equal(
        recv_backing[n:], np.full((p - 1) * n, -1, dtype=np.int32)
    )
    for i, b in enumerate(backings):
        np.testing.assert_array_equal(
            b[n:], np.full((p - 1) * n, -900 - i, dtype=np.int32)
        )
    r.close()


def worker_broadcast_send_recv(rank, port):
    """2 ranks: broadcast from non-zero root and point-to-point send/recv both ways."""
    r = make_gloo_context(rank, 2, port=port, timeout=40.0)
    n = 16
    root = 1
    if rank == root:
        send = (np.arange(n, dtype=np.int32) + 1) * 100
    else:
        send = np.full(n, -9, dtype=np.int32)
    recv = np.full(n, -1, dtype=np.int32)
    xp.broadcast(r.context, send.ctypes.data, recv.ctypes.data, n, _dt(), root, 21)
    np.testing.assert_array_equal(recv, (np.arange(n, dtype=np.int32) + 1) * 100)

    # Rank 0 -> rank 1.
    if rank == 0:
        out = (np.arange(n, dtype=np.int32) + 1) * 5
        xp.send(r.context, out.ctypes.data, n, _dt(), 1, 17)
    else:
        got = np.full(n, -2, dtype=np.int32)
        xp.recv(r.context, got.ctypes.data, n, _dt(), 0, 17)
        np.testing.assert_array_equal(got, (np.arange(n, dtype=np.int32) + 1) * 5)
        out = got

    # Rank 1 -> rank 0 on a different tag.
    if rank == 1:
        reply = (np.arange(n, dtype=np.int32) + 1) * 7
        xp.send(r.context, reply.ctypes.data, n, _dt(), 0, 18)
    else:
        got = np.full(n, -3, dtype=np.int32)
        xp.recv(r.context, got.ctypes.data, n, _dt(), 1, 18)
        np.testing.assert_array_equal(got, (np.arange(n, dtype=np.int32) + 1) * 7)
    r.close()


def worker_alltoall_allgatherv(rank, port):
    """3 ranks: all_to_all and equal-size allgatherv."""
    r = make_gloo_context(rank, 3, port=port, timeout=40.0)
    p, per = 3, 2
    total = p * per
    send = (rank + 1) * 100 + np.arange(total, dtype=np.int32)
    recv = np.full(total, -1, dtype=np.int32)
    xp.all_to_all(r.context, send.ctypes.data, recv.ctypes.data, total, _dt(), 5)
    expected_blocks = []
    for peer in range(p):
        expected_blocks.append(
            (peer + 1) * 100 + rank * per + np.arange(per, dtype=np.int32)
        )
    np.testing.assert_array_equal(recv, np.concatenate(expected_blocks))

    # Equal-size allgatherv (legacy 6-positional-argument form).
    vsend = (rank + 1) * 10 + np.arange(per, dtype=np.int32)
    vrecv = np.full(total, -1, dtype=np.int32)
    xp.allgatherv(r.context, vsend.ctypes.data, vrecv.ctypes.data, per, _dt(), 4)
    np.testing.assert_array_equal(
        vrecv,
        np.concatenate(
            [(i + 1) * 10 + np.arange(per, dtype=np.int32) for i in range(p)]
        ),
    )
    r.close()


def worker_allgatherv_counts(rank, port):
    """3 ranks: explicit per-rank counts [1, 2, 3]."""
    r = make_gloo_context(rank, 3, port=port, timeout=40.0)
    counts = [1, 2, 3]
    total = sum(counts)
    local = counts[rank]
    send = (rank + 1) * 10 + np.arange(local, dtype=np.int32)
    recv = np.full(total, -1, dtype=np.int32)
    # Binding contract: with explicit ``counts``, ``size`` is the local
    # send element count (== counts[rank]); recv receives sum(counts).
    xp.allgatherv(
        r.context, send.ctypes.data, recv.ctypes.data, local, _dt(), 0, counts
    )
    expected = np.concatenate(
        [(i + 1) * 10 + np.arange(counts[i], dtype=np.int32) for i in range(3)]
    )
    np.testing.assert_array_equal(recv, expected)
    r.close()


def worker_reduce_scatter(rank, port):
    """3 ranks: Gloo unequal reduce_scatter counts [1, 2, 3]; send input preserved."""
    r = make_gloo_context(rank, 3, port=port, timeout=40.0)
    counts = [1, 2, 3]
    total = sum(counts)
    send = (rank + 1) * 100 + np.arange(total, dtype=np.int32)
    send_before = send.copy()
    recv = np.full(counts[rank], -1, dtype=np.int32)
    xp.reduce_scatter(
        r.context,
        send.ctypes.data,
        recv.ctypes.data,
        total,
        counts,
        _dt(),
        xp.ReduceOp.SUM,
    )
    offset = sum(counts[:rank])
    idx = np.arange(offset, offset + counts[rank], dtype=np.int32)
    # sum over ranks of (rank+1)*100 + index
    expected = 6 * 100 + 3 * idx
    np.testing.assert_array_equal(recv, expected)
    np.testing.assert_array_equal(send, send_before)
    r.close()


def worker_process_group_scatter_guards(rank, port):
    """Verify ProcessGroupGloo scatter with guard-backed views.

    Every send slice and the receive buffer are views of larger allocations, so
    the pre-fix implementation (which forwards ``sum(slice sizes)`` as the
    per-slice element count) cannot touch memory outside our own buffers.  The
    guard regions then reveal the over-transfer without any unsafe input.
    """
    import os

    from ..common import RENDEZVOUS_MASTER_IP_ENV_KEY, RENDEZVOUS_MASTER_PORT_ENV_KEY
    from ..process_group import ProcessGroupGloo

    os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
    os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(port)
    pg = ProcessGroupGloo("127.0.0.1", rank, 2)
    p, n = 2, 2
    guard = -1
    if rank == 0:
        backings = [np.full(p * n, guard, dtype=np.int32) for _ in range(p)]
        backings[0][:n] = [10, 11]
        backings[1][:n] = [12, 13]
        for i, b in enumerate(backings):
            b[n:] = 900 + i * 10 + np.arange(p * n - n, dtype=np.int32)
        send = [b[:n] for b in backings]
    else:
        backings = []
        send = [np.zeros(n, dtype=np.int32) for _ in range(p)]
    recv_backing = np.full(p * n, guard, dtype=np.int32)
    recv = recv_backing[:n]
    pg.scatter(send, recv, root=0)

    expected = np.array([10, 11] if rank == 0 else [12, 13], dtype=np.int32)
    np.testing.assert_array_equal(recv, expected)
    np.testing.assert_array_equal(
        recv_backing[n:],
        np.full(p * n - n, guard, dtype=np.int32),
        err_msg="ProcessGroupGloo.scatter overwrote the receive-buffer guard region",
    )
    if rank == 0:
        for i, b in enumerate(backings):
            np.testing.assert_array_equal(
                b[n:],
                900 + i * 10 + np.arange(p * n - n, dtype=np.int32),
                err_msg="ProcessGroupGloo.scatter read past a send slice",
            )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_allreduce_algorithms_and_barrier():
    run_ranks(worker_allreduce_and_barrier, 2, timeout=60.0)


def test_reduce_gather_allgather():
    run_ranks(worker_reduce_gather_allgather, 3, timeout=60.0)


def test_scatter_binding_preserves_guards():
    run_ranks(worker_scatter_guards, 3, timeout=60.0)


def test_broadcast_and_send_recv():
    run_ranks(worker_broadcast_send_recv, 2, timeout=60.0)


def test_alltoall_and_allgatherv_equal():
    run_ranks(worker_alltoall_allgatherv, 3, timeout=60.0)


@pytest.mark.skipif(
    not _HAS_ALLGATHERV_COUNTS,
    reason="allgatherv counts overload not exposed by this build",
)
def test_allgatherv_with_counts():
    run_ranks(worker_allgatherv_counts, 3, timeout=60.0)


@pytest.mark.skipif(
    not _HAS_REDUCE_SCATTER,
    reason="gloo reduce_scatter is only built on Linux (libuv/Windows lacks it)",
)
def test_reduce_scatter_unequal_counts_linux():
    run_ranks(worker_reduce_scatter, 3, timeout=60.0)


def test_process_group_scatter_preserves_buffer_guards():
    """The ProcessGroup scatter must keep guards intact.

    Guard-backed views make the historical over-transfer memory-safe while the
    assertion still fails hard if the per-slice count regression returns.
    """
    run_ranks(worker_process_group_scatter_guards, 2, timeout=60.0)


def test_helpers_never_require_cupy():
    """Capability detection must work when cupy is absent (CPU-only CI)."""
    from ._helpers import capability_skip_reason, detect_capabilities

    caps = detect_capabilities()
    assert caps["gloo_transport"] in ("tcp", "uv")
    assert set(caps) >= {"cupy_installed", "gpu_count", "nccl_available"}
    # The skip reason is either None (capable machine) or a concrete string.
    reason = capability_skip_reason(min_gpus=1)
    assert reason is None or isinstance(reason, str) and reason


def test_helpers_detect_free_threaded_build():
    from ._helpers import detect_capabilities

    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert detect_capabilities()["free_threaded"] is free_threaded
    if free_threaded:
        assert not sys._is_gil_enabled()


def test_pygloo_has_expected_bindings():
    """Sanity check that every platform rebuilt the native extension."""
    for name in (
        "allreduce",
        "reduce",
        "gather",
        "allgather",
        "scatter",
        "broadcast",
        "send",
        "recv",
        "all_to_all",
        "barrier",
        "allgatherv",
    ):
        assert callable(getattr(xp, name)), f"missing binding xp.{name}"
    scatter_doc = inspect.getdoc(xp.scatter) or ""
    assert scatter_doc or getattr(xp.scatter, "__doc__", None) is not None
