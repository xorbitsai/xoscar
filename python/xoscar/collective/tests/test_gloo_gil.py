# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""T03: blocking Gloo collectives must release the GIL.

The handshake is event based (no fixed sleeps as evidence): process A starts a
blocking collective in a worker thread, process A's *main* thread must be able
to run and signal process B before the worker returns; process B only enters
the matching call after that signal. If the GIL were held inside the native
call, A's main thread could not run, B would never enter the matching call and
the handshake would time out.

Covers allreduce, barrier, reduce, allgather, allgatherv, gather, scatter,
broadcast, all_to_all and (Linux only) reduce_scatter. send/recv release is
covered by test_pygloo_threading.py.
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
from ._gloo_raw import gloo_type, make_context

IS_LINUX = sys.platform == "linux"

GIL_OPERATIONS = [
    "allreduce",
    "barrier",
    "reduce",
    "allgather",
    "allgatherv",
    "gather",
    "scatter",
    "broadcast",
    "all_to_all",
]
if IS_LINUX:
    GIL_OPERATIONS.append("reduce_scatter")


def _prepare(operation, rank, context):
    """Return ``(run, verify)`` closures for one operation on a 2-rank group."""
    world = 2
    int32 = gloo_type("glooInt32")

    if operation == "barrier":
        def run():
            xp.barrier(context, 41)

        def verify():
            pass

        return run, verify

    if operation == "allreduce":
        base = np.arange(1, 5, dtype=np.int32)
        send = base * (rank + 1)
        recv = np.zeros(4, dtype=np.int32)
        expected = base * 3  # 2 ranks: (0+1) + (1+1)

        def run():
            xp.allreduce(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                4,
                int32,
                xp.ReduceOp.SUM,
                xp.AllreduceAlgorithm.RING,
                21,
            )

        def verify():
            np.testing.assert_array_equal(recv, expected)

        return run, verify

    if operation == "reduce":
        root = 0
        base = np.arange(1, 5, dtype=np.int32)
        send = base * (rank + 1)
        recv = np.full(4, 37, dtype=np.int32)
        expected = base * 3  # 2 ranks: (0+1) + (1+1)

        def run():
            xp.reduce(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                4,
                int32,
                xp.ReduceOp.SUM,
                root,
                22,
            )

        def verify():
            if rank == root:
                np.testing.assert_array_equal(recv, expected)
            else:
                np.testing.assert_array_equal(recv, np.full(4, 37, dtype=np.int32))

        return run, verify

    if operation == "allgather":
        base = np.arange(1, 5, dtype=np.int32)
        send = base * (rank + 1)
        recv = np.zeros(8, dtype=np.int32)
        expected = np.array([1, 2, 3, 4, 2, 4, 6, 8], dtype=np.int32)

        def run():
            xp.allgather(
                context, send.ctypes.data, recv.ctypes.data, 4, int32, 23
            )

        def verify():
            np.testing.assert_array_equal(recv, expected)

        return run, verify

    if operation == "allgatherv":
        counts = [1, 3]
        local = counts[rank]
        send = (
            np.array([1], dtype=np.int32)
            if rank == 0
            else np.array([2, 4, 6], dtype=np.int32)
        )
        recv = np.zeros(4, dtype=np.int32)
        expected = np.array([1, 2, 4, 6], dtype=np.int32)

        def run():
            xp.allgatherv(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                local,
                int32,
                tag=24,
                counts=counts,
            )

        def verify():
            np.testing.assert_array_equal(recv, expected)

        return run, verify

    if operation == "gather":
        root = 0
        base = np.arange(1, 5, dtype=np.int32)
        send = base * (rank + 1)
        recv = np.full(8, 37, dtype=np.int32)
        expected = np.array([1, 2, 3, 4, 2, 4, 6, 8], dtype=np.int32)

        def run():
            xp.gather(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                4,
                int32,
                root,
                25,
            )

        def verify():
            if rank == root:
                np.testing.assert_array_equal(recv, expected)
            else:
                np.testing.assert_array_equal(recv, np.full(8, 37, dtype=np.int32))

        return run, verify

    if operation == "scatter":
        root = 1
        slices = [
            np.array([10, 11, 12, 13], dtype=np.int32),
            np.array([20, 21, 22, 23], dtype=np.int32),
        ]
        recv = np.zeros(4, dtype=np.int32)

        def run():
            if rank == root:
                xp.scatter(
                    context,
                    [slices[i].ctypes.data for i in range(world)],
                    recv.ctypes.data,
                    4,
                    int32,
                    root,
                    26,
                )
            else:
                xp.scatter(
                    context, None, recv.ctypes.data, 4, int32, root, 26
                )

        def verify():
            np.testing.assert_array_equal(recv, slices[rank])

        return run, verify

    if operation == "broadcast":
        root = 1
        src = np.array([10, 20, 30, 40], dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)

        def run():
            xp.broadcast(
                context,
                src.ctypes.data if rank == root else 0,
                recv.ctypes.data,
                4,
                int32,
                root,
                27,
            )

        def verify():
            np.testing.assert_array_equal(recv, src)

        return run, verify

    if operation == "all_to_all":
        if rank == 0:
            send = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
            expected = np.array([1, 2, 3, 4, 11, 12, 13, 14], dtype=np.int32)
        else:
            send = np.array([11, 12, 13, 14, 15, 16, 17, 18], dtype=np.int32)
            expected = np.array([5, 6, 7, 8, 15, 16, 17, 18], dtype=np.int32)
        recv = np.zeros(8, dtype=np.int32)

        def run():
            xp.all_to_all(
                context, send.ctypes.data, recv.ctypes.data, 8, int32, 28
            )

        def verify():
            np.testing.assert_array_equal(recv, expected)

        return run, verify

    if operation == "reduce_scatter":
        counts = [1, 3]
        base = np.arange(1, 5, dtype=np.int32)
        send = base * (rank + 1)
        recv = np.zeros(counts[rank], dtype=np.int32)
        expected = (base * 3)[sum(counts[:rank]) : sum(counts[: rank + 1])]
        send_before = send.copy()

        def run():
            xp.reduce_scatter(
                context,
                send.ctypes.data,
                recv.ctypes.data,
                4,
                counts,
                int32,
                xp.ReduceOp.SUM,
            )

        def verify():
            np.testing.assert_array_equal(recv, expected)
            np.testing.assert_array_equal(send, send_before)

        return run, verify

    raise AssertionError(f"unknown operation {operation}")


def _gil_worker(rank, port, operation, go, ack, progress):
    context, keepalive = make_context(rank, 2, port, prefix=f"gil-{operation}")
    xp.barrier(context, 7)
    run, verify = _prepare(operation, rank, context)

    if rank == 0:
        entered = threading.Event()

        def blocking_call():
            entered.set()
            run()

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(blocking_call)
            assert entered.wait(10), "worker thread did not start"
            # Nothing has matched on rank 1 yet, so the native call cannot
            # have completed.
            assert not future.done()
            # The next steps require rank 0's main Python thread to run while
            # the worker thread is blocked inside the native collective.
            go.set()
            assert ack.wait(10), (
                "rank 1 never acknowledged; rank 0's main thread could not run "
                "while the native call was blocking (GIL not released?)"
            )
            assert not future.done(), "op completed before rank 1 entered"
            progress.set()
            future.result(timeout=20)
        verify()
        xp.barrier(context, 8)
    else:
        assert go.wait(10), (
            "rank 0's main thread did not signal while its worker was blocked "
            "in the native collective (GIL not released?)"
        )
        ack.set()
        assert progress.wait(10), "rank 0 did not set the progress handshake"
        run()
        verify()
        xp.barrier(context, 8)


@pytest.mark.parametrize("operation", GIL_OPERATIONS)
def test_collective_releases_gil(operation, unused_tcp_port):
    ctx = mp.get_context("spawn")
    go = ctx.Event()
    ack = ctx.Event()
    progress = ctx.Event()
    processes = [
        ctx.Process(
            target=_gil_worker,
            args=(rank, unused_tcp_port, operation, go, ack, progress),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 45
        for process in processes:
            process.join(max(0.05, deadline - time.monotonic()))
        codes = [process.exitcode for process in processes]
        assert codes == [0, 0], f"rank exit codes: {codes}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def _timeout_worker(rank, port, operation, observed, finished):
    context, keepalive = make_context(rank, 2, port, prefix=f"gil-timeout-{operation}")
    xp.barrier(context, 9)
    if rank == 0:
        context.setTimeout(timedelta(milliseconds=500))
        send = np.arange(1, 5, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        entered = threading.Event()
        state = {}

        def blocking_call():
            entered.set()
            try:
                if operation == "allreduce":
                    xp.allreduce(
                        context,
                        send.ctypes.data,
                        recv.ctypes.data,
                        4,
                        gloo_type("glooInt32"),
                        xp.ReduceOp.SUM,
                        xp.AllreduceAlgorithm.RING,
                        31,
                    )
                elif operation == "barrier":
                    xp.barrier(context, 32)
                elif operation == "reduce":
                    xp.reduce(
                        context,
                        send.ctypes.data,
                        recv.ctypes.data,
                        4,
                        gloo_type("glooInt32"),
                        xp.ReduceOp.SUM,
                        0,
                        33,
                    )
                else:
                    raise AssertionError(operation)
            except BaseException as exc:
                state["exc"] = exc
                state["returned_at"] = time.monotonic()
                raise

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(blocking_call)
            assert entered.wait(10), "worker thread did not start"
            # The main thread can only reach this point while the worker is
            # still blocked in the native wait if the GIL was released.
            assert not future.done(), "native op finished before its timeout"
            state["progress_at"] = time.monotonic()
            observed.set()
            with pytest.raises(RuntimeError, match=r"[Tt]imed out|timeout"):
                future.result(timeout=15)
            assert isinstance(state.get("exc"), RuntimeError), state
            assert state["progress_at"] < state["returned_at"], (
                state["progress_at"],
                state["returned_at"],
            )
        # Python and the GIL state are healthy after the native exception.
        done = threading.Event()
        threading.Thread(target=done.set, daemon=True).start()
        assert done.wait(5)
        finished.set()
    else:
        assert observed.wait(20), (
            "rank 0's main thread did not run while its worker was blocked in "
            "the timing-out native call (GIL not released?)"
        )
        assert finished.wait(20), "rank 0 did not finish the timeout scenario"


@pytest.mark.parametrize("operation", ["allreduce", "barrier", "reduce"])
def test_collective_timeout_propagates_and_releases_gil(operation, unused_tcp_port):
    ctx = mp.get_context("spawn")
    observed = ctx.Event()
    finished = ctx.Event()
    processes = [
        ctx.Process(
            target=_timeout_worker,
            args=(rank, unused_tcp_port, operation, observed, finished),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 45
        for process in processes:
            process.join(max(0.05, deadline - time.monotonic()))
        codes = [process.exitcode for process in processes]
        assert codes == [0, 0], f"rank exit codes: {codes}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def test_worker_thread_native_error_propagates():
    # Unknown dtype is rejected by the shared dispatch before entering Gloo.
    context = xp.rendezvous.Context(0, 2)
    buf = np.zeros(2, dtype=np.int32)

    def failing_call():
        xp.allreduce(
            context,
            buf.ctypes.data,
            buf.ctypes.data,
            2,
            xp.GlooDataType_t(255),
            xp.ReduceOp.SUM,
            xp.AllreduceAlgorithm.RING,
            0,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(failing_call)
        with pytest.raises(ValueError, match="Unsupported Gloo datatype 255"):
            future.result(timeout=10)
    assert buf.sum() == 0
