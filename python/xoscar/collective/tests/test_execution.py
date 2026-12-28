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

"""Standalone tests for :mod:`xoscar.collective.execution`.

These tests only need the Python standard library plus pytest: the serial
executor is pure Python and does not touch Gloo, CUDA or the C++ extension.
They are written so the module can be loaded directly when the native
extension of a particular worktree has not been built yet.
"""

import asyncio
import gc
import importlib.util
import os
import socket
import threading
import time
import uuid
import weakref
from pathlib import Path

import pytest

try:  # normal case: the package is importable (extensions built)
    from xoscar.collective.execution import SerialExecutor, WorkState
except Exception:  # pragma: no cover - exercised only in unbuilt worktrees
    _MODULE_PATH = Path(__file__).resolve().parents[1] / "execution.py"
    _spec = importlib.util.spec_from_file_location(
        "_xoscar_execution_standalone", _MODULE_PATH
    )
    assert _spec is not None
    _mod = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_mod)
    SerialExecutor = _mod.SerialExecutor  # type: ignore[misc]
    WorkState = _mod.WorkState  # type: ignore[misc]


def _new_executor(factory=None, **kwargs):
    name = f"t-{uuid.uuid4().hex[:10]}"
    if factory is not None:
        return factory(name)
    return SerialExecutor(name=name, **kwargs)


@pytest.fixture
def executor_factory():
    """Create executors and always close them at the end of the test."""
    created = []

    def make(name=None, **kwargs):
        ex = SerialExecutor(name=name or f"t-{uuid.uuid4().hex[:10]}", **kwargs)
        created.append(ex)
        return ex

    yield make
    for ex in created:
        if not ex.closed:
            ex.close(timeout=10.0)


async def _wait_until(predicate, *, timeout=10.0, message="condition"):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {message}")
        await asyncio.sleep(0.002)


def _wait_until_sync(predicate, *, timeout=10.0, message="condition"):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {message}")
        time.sleep(0.002)


# ---------------------------------------------------------------------------
# Basic FIFO / result / exception behaviour
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_initial_state_and_worker_is_lazy(executor_factory):
    ex = _new_executor(executor_factory)
    stats = ex.stats()
    assert ex.pending_count == 0
    assert ex.closed is False
    assert ex.worker_alive is False
    assert stats["submitted"] == 0
    assert stats["completed"] == 0
    assert stats["failed"] == 0
    assert stats["cancelled"] == 0
    assert stats["pending"] == 0
    assert stats["states"] == {
        "queued": 0,
        "running": 0,
        "done": 0,
        "cancelled": 0,
    }
    assert stats["closed"] is False
    assert stats["worker_alive"] is False
    assert ex.current_state is None
    # WorkState exposes the four documented per-item states.
    assert {s.value for s in WorkState} == {"queued", "running", "done", "cancelled"}


@pytest.mark.asyncio
async def test_cancel_after_worker_exit_before_delivery(executor_factory):
    ex = _new_executor(executor_factory)
    future = ex.submit(lambda: 42)
    # Drain synchronously without letting the loop deliver the result yet.
    assert ex.close(timeout=5.0)
    assert not future.done()
    assert future.cancel()
    await asyncio.sleep(0)
    assert future.cancelled()
    stats = ex.stats()
    assert stats["late_cancelled"] == 1
    assert stats["completed"] == 1
    assert stats["cancelled"] == stats["pending"] == 0


@pytest.mark.asyncio
async def test_idle_worker_reused_and_user_callbacks_preserved(executor_factory):
    ex = _new_executor(executor_factory)
    seen = []
    for i in range(100):
        future = ex.submit(int, i)
        future.add_done_callback(lambda f: seen.append(f.result()))
        assert await asyncio.wait_for(future, timeout=5.0) == i
    assert seen == list(range(100))
    assert ex.stats()["completed"] == len(seen)
    assert ex.close(timeout=5.0)


@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux eventfd")
@pytest.mark.parametrize("failure", [None, "open", "write"])
def test_selector_completion_and_fallback(executor_factory, monkeypatch, failure):
    # A fresh loop isolates the reader and ensures we exercise registration.
    loop = asyncio.SelectorEventLoop()
    executors = [executor_factory(), executor_factory()]
    original = os.eventfd
    descriptors = []

    def create(*args):
        if failure == "open":
            raise OSError("file descriptor limit")
        fd = original(*args)
        descriptors.append(fd)
        return fd

    def fail_write(*args):
        raise OSError("cannot signal")

    monkeypatch.setattr(os, "eventfd", create)
    if failure == "write":
        monkeypatch.setattr(os, "eventfd_write", fail_write)

    async def exercise():
        pending = [executors[i % 2].submit(int, i) for i in range(100)]
        assert await asyncio.gather(*pending) == list(range(100))
        with pytest.raises(ValueError):
            await executors[0].run(int, "bad")
        assert await executors[1].run(int, "42") == 42

    try:
        loop.run_until_complete(asyncio.wait_for(exercise(), timeout=10))
        assert len(descriptors) == (0 if failure == "open" else 1)
    finally:
        for ex in executors:
            ex.close(timeout=5)
        loop.close()
    gc.collect()
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux TCP")
async def test_tcp_progress_and_worker_handoff(executor_factory):
    ex = _new_executor(executor_factory)
    ex._io_grace = 1.0  # Test loop scheduling independently of worker timing.
    owner = threading.get_ident()
    steps = []
    left, right = socket.socketpair()
    with left, right:

        def resume(eager):
            steps.append((eager, threading.get_ident() == owner))
            return -1

        # Retry once on the next turn without dispatching the worker.
        assert await ex.try_io(left.fileno, resume, (left,)) is None
        assert steps == [(True, True)]
        # Write backpressure must transfer ownership to the ordered worker.
        pending = ex.try_io(lambda: -2, resume, (left,))
        assert await pending is None
        assert steps[-1] == (False, False)
        # A synchronous close cannot wait on an event-loop callback.
        pending = ex.try_io(left.fileno, resume, (left,))
        assert ex.close(timeout=5)
        assert await pending is None
        assert steps == [(True, True), (False, False), (False, False)]
        assert ex.stats()["completed"] == 3


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux TCP")
@pytest.mark.parametrize("readable", [False, True])
async def test_tcp_takeover_without_loop_progress(executor_factory, readable):
    ex = _new_executor(executor_factory)
    finished = threading.Event()
    steps = []
    left, right = socket.socketpair()
    with left, right:
        status = left.fileno() if readable else -3

        def resume(eager):
            steps.append(eager)
            if eager:
                return status
            assert ex.is_worker_thread()
            finished.set()
            return -1

        pending = ex.try_io(lambda: status, resume, ())
        if readable:
            # Let the loop register its reader, then stop servicing it.
            await asyncio.sleep(0)
        # For -3, pause before the very first scheduled continuation.
        assert finished.wait(5)
        await asyncio.wait_for(pending, timeout=5)
        assert steps.count(False) == 1
        assert steps[-1] is False
        assert ex.stats()["completed"] == 1


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux TCP")
async def test_tcp_resume_error_then_synchronous_drain(executor_factory):
    ex = _new_executor(executor_factory)

    def fail(eager):
        raise ConnectionError("peer closed")

    with pytest.raises(ConnectionError, match="peer closed"):
        await ex.try_io(lambda: -3, fail, ())
    assert ex.pending_count == 0

    # A direct synchronous PG call must be able to take the next FIFO slot
    # without waiting for another event-loop turn.
    steps = []
    pending = ex.try_io(lambda: -3, steps.append, ())
    ex.drain_io()
    assert steps == [False]
    assert await pending is None
    assert ex.stats()["failed"] == ex.stats()["completed"] == 1


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux TCP")
async def test_short_read_yields_and_backs_off(executor_factory, monkeypatch):
    ex = _new_executor(executor_factory)
    loop = asyncio.get_running_loop()
    steps = []
    left, right = socket.socketpair()
    with left, right:

        def resume(eager):
            assert eager
            steps.append("read")
            if len(steps) == 1:
                loop.call_soon(steps.append, "tick")
                return left.fileno()
            return -1

        # Use a generous window so this tests scheduling, not host speed.
        monkeypatch.setattr(ex, "_READ_RETRY_NS", 10**9)
        await ex.try_io(left.fileno, resume, (), retry_reads=True)
        assert steps == ["read", "tick", "read"]

        def stalled(eager):
            steps.append(eager)
            return left.fileno() if eager else -1

        # Advance only the probe clock. The selector and worker still use
        # real time. A stalled peer must not hold up an unrelated loop task.
        now = 1_000_000_000
        monkeypatch.setattr(time, "monotonic_ns", lambda: now)
        monkeypatch.setattr(ex, "_READ_RETRY_NS", 0)
        for _ in range(ex._READ_MISS_LIMIT - 1):
            await ex.try_io(left.fileno, stalled, (), retry_reads=True)
            assert ex._retry_after_ns == 0

        for ms in (5, 10, 20, 40, 80, 160, 160):
            # Probe exactly at expiry, then verify that the very next
            # broadcast uses the selector even one nanosecond before expiry.
            await ex.try_io(left.fileno, stalled, (), retry_reads=True)
            now += ms * 1_000_000
            assert ex._retry_after_ns == now
            now -= 1
            misses = ex._read_misses
            await ex.try_io(left.fileno, stalled, (), retry_reads=True)
            assert ex._read_misses == misses
            assert steps[-4:] == [True, False, True, False]
            now += 1

        # A successful probe restores the short-read path and resets the
        # miss streak. The next miss must not immediately suppress retries.
        steps.clear()
        monkeypatch.setattr(ex, "_READ_RETRY_NS", 10**9)
        await ex.try_io(left.fileno, resume, (), retry_reads=True)
        assert steps == ["read", "tick", "read"]
        monkeypatch.setattr(ex, "_READ_RETRY_NS", 0)
        await ex.try_io(left.fileno, stalled, (), retry_reads=True)
        assert ex._retry_after_ns == 0
        assert ex._read_misses == 1


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="Linux TCP")
async def test_cancel_readable_tcp_preserves_fifo_and_buffers(executor_factory):
    ex = _new_executor(executor_factory)
    order = []
    released = threading.Event()

    class Payload:
        pass

    value = Payload()
    ref = weakref.ref(value)
    left, right = socket.socketpair()
    with left, right:

        def resume(eager):
            if eager:
                return left.fileno()
            assert released.wait(5)
            assert ref() is not None
            order.append("finished")
            return -1

        pending = ex.try_io(left.fileno, resume, (value,))
        del value
        await asyncio.sleep(0)
        assert pending.cancel()
        await asyncio.sleep(0)
        assert ex.try_io(left.fileno, resume, ()) is NotImplemented
        next_call = ex.submit(order.append, "next")
        released.set()
        await asyncio.wait_for(next_call, timeout=5)
    assert order == ["finished", "next"]
    assert ex.stats()["running_cancelled"] == 1
    assert ex.close(timeout=5)
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
async def test_fifo_order_and_results(executor_factory):
    ex = _new_executor(executor_factory)
    order = []

    def work(i):
        order.append(i)
        return i * 2

    futures = [ex.submit(work, i) for i in range(50)]
    # submit() returns asyncio futures bound to the running loop, not tasks.
    assert all(isinstance(f, asyncio.Future) for f in futures)
    assert all(f.get_loop() is asyncio.get_running_loop() for f in futures)
    results = await asyncio.gather(*futures)
    assert results == [i * 2 for i in range(50)]
    # Even though later items are cheap, the single worker runs them in the
    # exact submission order.
    assert order == list(range(50))

    stats = ex.stats()
    assert stats["submitted"] == 50
    assert stats["completed"] == 50
    assert stats["failed"] == 0
    assert stats["cancelled"] == 0
    assert stats["pending"] == 0
    assert stats["states"] == {
        "queued": 0,
        "running": 0,
        "done": 50,
        "cancelled": 0,
    }
    assert ex.pending_count == 0
    assert ex.worker_alive is True
    assert ex.current_state is None

    assert ex.close(timeout=5.0) is True
    assert ex.closed is True
    assert ex.worker_alive is False


@pytest.mark.asyncio
async def test_fifo_order_with_delays(executor_factory):
    """A slow first callable must not be overtaken by fast later ones."""
    ex = _new_executor(executor_factory)
    order = []

    def slow():
        time.sleep(0.05)
        order.append("slow")
        return "slow"

    def fast():
        order.append("fast")
        return "fast"

    f0 = ex.submit(slow)
    f1 = ex.submit(fast)
    f2 = ex.submit(fast)
    assert await asyncio.gather(f0, f1, f2) == ["slow", "fast", "fast"]
    assert order == ["slow", "fast", "fast"]


@pytest.mark.asyncio
async def test_run_returns_result(executor_factory):
    ex = _new_executor(executor_factory)
    assert await ex.run(lambda a, b=2: a + b, 40, b=2) == 42
    assert await ex.run(lambda: "ok") == "ok"
    assert ex.stats()["completed"] == 2


@pytest.mark.asyncio
async def test_exception_propagates_once_and_executor_survives(executor_factory):
    ex = _new_executor(executor_factory)
    calls = {"boom": 0}

    def boom():
        calls["boom"] += 1
        raise ValueError("boom from worker")

    fut = ex.submit(boom)
    with pytest.raises(ValueError, match="boom from worker"):
        await fut
    assert calls["boom"] == 1
    assert fut.done() and not fut.cancelled()
    stats = ex.stats()
    assert stats["failed"] == 1
    assert stats["completed"] == 0
    assert stats["pending"] == 0
    assert stats["states"] == {"queued": 0, "running": 0, "done": 1, "cancelled": 0}
    assert ex.worker_alive is True

    # The worker thread is still there and serves later items, including
    # further failures interleaved with successes.
    assert await ex.run(lambda: "after-error") == "after-error"
    with pytest.raises(ZeroDivisionError):
        await ex.run(lambda: 1 / 0)

    def custom_error():
        raise RuntimeError("second boom")

    with pytest.raises(RuntimeError, match="second boom"):
        await ex.run(custom_error)

    assert await ex.run(lambda: 7) == 7
    stats = ex.stats()
    assert stats["submitted"] == 5
    assert stats["completed"] == 2
    assert stats["failed"] == 3
    assert stats["pending"] == 0
    assert stats["states"]["done"] == 5
    assert ex.worker_alive is True
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_base_exception_from_task_is_delivered_and_worker_survives(
    executor_factory,
):
    ex = _new_executor(executor_factory)

    class OddError(BaseException):
        pass

    def raise_base():
        raise OddError("base")

    with pytest.raises(OddError):
        await ex.run(raise_base)
    assert ex.worker_alive is True
    assert ex.stats()["failed"] == 1
    assert await ex.run(lambda: "still alive") == "still alive"


def test_submit_without_running_loop_raises(executor_factory):
    ex = _new_executor(executor_factory)
    # Outside of a running event loop submit() cannot create a future.
    with pytest.raises(RuntimeError):
        ex.submit(lambda: 1)
    assert ex.worker_alive is False
    assert ex.stats()["submitted"] == 0
    assert ex.pending_count == 0
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_submit_rejects_non_callable(executor_factory):
    ex = _new_executor(executor_factory)
    with pytest.raises(TypeError, match="callable"):
        ex.submit(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        await ex.run(None)  # type: ignore[arg-type]
    assert ex.stats()["submitted"] == 0
    assert ex.worker_alive is False
    assert ex.close(timeout=5.0) is True


# ---------------------------------------------------------------------------
# Cancellation while QUEUED
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_cancel_queued_item_never_runs_and_does_not_block_following(
    executor_factory,
):
    ex = _new_executor(executor_factory)
    blocker = threading.Event()
    started = threading.Event()
    ran = []

    def first():
        started.set()
        assert blocker.wait(10.0), "test failed to release the blocker"
        return "first"

    def second():
        ran.append("second")
        return "second"

    def third():
        ran.append("third")
        return "third"

    f0 = ex.submit(first)
    await _wait_until(started.is_set, message="first item to start")
    await _wait_until(
        lambda: ex.stats()["states"]["running"] == 1, message="first item RUNNING"
    )

    # Second item is queued behind the blocked first item and cancelled there.
    task1 = asyncio.create_task(ex.run(second))
    f2 = ex.submit(third)
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 2, message="two queued items"
    )
    assert ex.pending_count == 3

    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1
    await _wait_until(
        lambda: ex.stats()["queued_cancelled"] == 1, message="queued cancellation"
    )
    stats = ex.stats()
    assert stats["cancelled"] == 1
    assert stats["queued_cancelled"] == 1
    assert stats["running_cancelled"] == 0
    assert stats["pending"] == 2  # first (running) + third (queued)
    assert stats["states"] == {"queued": 1, "running": 1, "done": 0, "cancelled": 1}
    assert ran == []
    assert ex.current_state is WorkState.RUNNING

    # Releasing the first item lets the third run immediately after it; the
    # cancelled second item never executes.
    blocker.set()
    assert await f0 == "first"
    assert await f2 == "third"
    assert ran == ["third"]
    stats = ex.stats()
    assert stats["submitted"] == 3
    assert stats["completed"] == 2
    assert stats["failed"] == 0
    assert stats["cancelled"] == 1
    assert stats["pending"] == 0
    assert stats["states"] == {"queued": 0, "running": 0, "done": 2, "cancelled": 1}
    assert await ex.run(lambda: "after") == "after"
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_cancel_queued_future_via_future_cancel(executor_factory):
    """Cancelling the returned future directly (not via Task.cancel) works."""
    ex = _new_executor(executor_factory)
    blocker = threading.Event()
    started = threading.Event()
    ran = []

    def first():
        started.set()
        assert blocker.wait(10.0)
        return 1

    def skipped():
        ran.append("skipped")
        return 2

    f0 = ex.submit(first)
    await _wait_until(started.is_set, message="first item to start")
    f1 = ex.submit(skipped)
    f2 = ex.submit(lambda: 3)
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 2, message="items queued"
    )

    assert f1.cancel() is True
    await _wait_until(
        lambda: ex.stats()["queued_cancelled"] == 1, message="queued cancel counted"
    )
    assert f1.cancelled() is True
    with pytest.raises(asyncio.CancelledError):
        await f1
    assert ex.stats()["pending"] == 2
    assert ex.stats()["states"]["queued"] == 1

    blocker.set()
    assert await f0 == 1
    assert await f2 == 3
    assert ran == []
    assert ex.close(timeout=5.0) is True


# ---------------------------------------------------------------------------
# Cancellation while RUNNING
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_cancel_running_waits_for_native_completion_and_keeps_fifo(
    executor_factory,
):
    ex = _new_executor(executor_factory)
    blocker = threading.Event()
    started = threading.Event()
    order = []

    def first():
        order.append("start0")
        started.set()
        assert blocker.wait(10.0), "test failed to release the running call"
        order.append("end0")
        return "zero"

    def second():
        order.append("start1")
        order.append("end1")
        return "one"

    # Cancel through the asyncio task awaiting run(), the way a user timeout
    # (asyncio.wait_for / task.cancel) would.
    task0 = asyncio.create_task(ex.run(first))
    await _wait_until(started.is_set, message="first item to start")
    await _wait_until(
        lambda: ex.stats()["states"]["running"] == 1, message="first item RUNNING"
    )
    f1 = ex.submit(second)
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 1, message="second item queued"
    )

    task0.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task0
    await _wait_until(
        lambda: ex.stats()["running_cancelled"] == 1,
        message="running cancellation counted",
    )

    stats = ex.stats()
    assert stats["cancelled"] == 1
    assert stats["running_cancelled"] == 1
    assert stats["queued_cancelled"] == 0
    assert stats["pending"] == 2  # the native call still runs and item 1 queued
    # The cancelled in-flight item is still RUNNING until its native call
    # actually returns; the queued item must not be allowed to overtake it.
    assert stats["states"] == {"queued": 1, "running": 1, "done": 0, "cancelled": 0}
    assert ex.current_state is WorkState.RUNNING
    assert order == ["start0"]

    # Give the loop/worker a chance to misbehave; item 1 must still not start.
    await asyncio.sleep(0.05)
    assert order == ["start0"], "later item overtook a running cancelled call"
    assert not f1.done()

    blocker.set()
    assert await f1 == "one"
    await _wait_until(lambda: ex.pending_count == 0, message="all items finished")
    assert order == ["start0", "end0", "start1", "end1"]

    stats = ex.stats()
    assert stats["submitted"] == 2
    assert stats["completed"] == 1
    assert stats["failed"] == 0
    assert stats["cancelled"] == 1
    assert stats["running_cancelled"] == 1
    assert stats["pending"] == 0
    assert stats["states"] == {"queued": 0, "running": 0, "done": 1, "cancelled": 1}
    # FIFO is intact for the rest of the group's work.
    assert await ex.run(lambda: "after") == "after"
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_cancel_running_future_directly(executor_factory):
    ex = _new_executor(executor_factory)
    release = threading.Event()
    started = threading.Event()
    marker = {"finished": False}

    def work():
        started.set()
        assert release.wait(10.0)
        marker["finished"] = True
        return "late-result"

    fut = ex.submit(work)
    await _wait_until(started.is_set, message="work to start")
    assert fut.cancel() is True
    await _wait_until(
        lambda: ex.stats()["running_cancelled"] == 1, message="running cancel counted"
    )
    assert fut.cancelled() is True
    with pytest.raises(asyncio.CancelledError):
        await fut
    # The callable is still blocked; the executor must not pretend it ended.
    assert ex.stats()["pending"] == 1
    assert ex.stats()["states"]["running"] == 1
    assert marker["finished"] is False

    release.set()
    await _wait_until(lambda: ex.pending_count == 0, message="work to finish")
    assert marker["finished"] is True
    stats = ex.stats()
    assert stats["completed"] == 0  # cancelled result is discarded
    assert stats["failed"] == 0
    assert stats["cancelled"] == 1
    assert stats["states"] == {"queued": 0, "running": 0, "done": 0, "cancelled": 1}
    # No exception was attached to the cancelled future.
    assert fut.cancelled() is True
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_running_cancel_holds_references_until_call_returns(executor_factory):
    ex = _new_executor(executor_factory)
    started = threading.Event()
    release = threading.Event()

    class Payload:
        pass

    payload = Payload()
    output = Payload()
    ref = weakref.ref(payload)
    out_ref = weakref.ref(output)

    def work(arg, *, out):
        started.set()
        assert release.wait(10.0)
        # While the native call runs, both the argument and the output buffer
        # must still be alive even though the caller has been cancelled.
        assert arg is not None and out is not None
        return "done"

    fut = ex.submit(work, payload, out=output)
    await _wait_until(started.is_set, message="work to start")
    fut.cancel()
    with pytest.raises(asyncio.CancelledError):
        await fut
    await _wait_until(
        lambda: ex.stats()["running_cancelled"] == 1, message="running cancel"
    )

    # Drop every reference the caller holds and force a collection.  The
    # work item must keep the argument/output references alive until the
    # blocked callable returns.
    del payload, output, work
    gc.collect()
    assert ref() is not None, "argument was released before the native call returned"
    assert out_ref() is not None, "output was released before the native call returned"

    release.set()
    await _wait_until(lambda: ex.pending_count == 0, message="work to finish")
    await asyncio.sleep(0)  # let completion callbacks run
    gc.collect()
    deadline = time.monotonic() + 5.0
    while (ref() is not None or out_ref() is not None) and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
        gc.collect()
    assert ref() is None, "argument reference leaked after completion"
    assert out_ref() is None, "output reference leaked after completion"
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_exception_after_running_cancel_is_discarded(executor_factory):
    ex = _new_executor(executor_factory)
    release = threading.Event()
    started = threading.Event()

    def failing_after_release():
        started.set()
        assert release.wait(10.0)
        raise RuntimeError("late failure")

    fut = ex.submit(failing_after_release)
    await _wait_until(started.is_set, message="work to start")
    fut.cancel()
    await _wait_until(
        lambda: ex.stats()["running_cancelled"] == 1, message="running cancel"
    )
    release.set()
    await _wait_until(lambda: ex.pending_count == 0, message="work to finish")
    stats = ex.stats()
    assert stats["failed"] == 0
    assert stats["completed"] == 0
    assert stats["cancelled"] == 1
    assert stats["states"] == {"queued": 0, "running": 0, "done": 0, "cancelled": 1}
    assert await ex.run(lambda: "recovered") == "recovered"
    assert ex.close(timeout=5.0) is True


# ---------------------------------------------------------------------------
# close(): drain, timeout, idempotency, thread exit
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_close_drains_queued_and_inflight_and_rejects_new(executor_factory):
    baseline_threads = threading.active_count()
    baseline_names = {t.name for t in threading.enumerate()}
    ex = _new_executor(executor_factory)
    blocker = threading.Event()
    started = threading.Event()
    order = []

    def first():
        order.append("start0")
        started.set()
        assert blocker.wait(10.0)
        order.append("end0")
        return 0

    def later(i):
        order.append(f"item{i}")
        return i

    f0 = ex.submit(first)
    await _wait_until(started.is_set, message="first item to start")
    f1 = ex.submit(later, 1)
    f2 = ex.submit(later, 2)
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 2, message="queued items"
    )
    assert ex.pending_count == 3

    # Closing with a short timeout must report "not stopped yet" and must
    # keep the executor draining in the background.
    assert ex.close(timeout=0.05) is False
    assert ex.closed is True
    assert ex.pending_count == 3
    assert ex.worker_alive is True

    # New submissions are rejected with a clear RuntimeError (both APIs).
    with pytest.raises(RuntimeError, match="closed"):
        ex.submit(lambda: 1)
    with pytest.raises(RuntimeError, match="closed"):
        await ex.run(lambda: 1)
    assert ex.stats()["submitted"] == 3

    # Release the in-flight call.  No loop iteration runs until we await
    # below, so this also checks close() does not need the event loop to
    # deliver the futures while it waits.
    blocker.set()
    assert ex.close(timeout=10.0) is True
    assert ex.pending_count == 0
    assert ex.worker_alive is False
    assert order == ["start0", "end0", "item1", "item2"]

    assert await asyncio.gather(f0, f1, f2) == [0, 1, 2]
    stats = ex.stats()
    assert stats["submitted"] == 3
    assert stats["completed"] == 3
    assert stats["pending"] == 0
    assert stats["states"] == {"queued": 0, "running": 0, "done": 3, "cancelled": 0}

    # Repeated close is idempotent and still reports success.
    assert ex.close() is True
    assert ex.close(timeout=1.0) is True

    # The worker thread is gone and the thread count is back to baseline.
    assert ex.thread_name not in {t.name for t in threading.enumerate()}
    assert threading.active_count() == baseline_threads
    assert {t.name for t in threading.enumerate()} == baseline_names


@pytest.mark.asyncio
async def test_close_waits_for_all_queued_items_when_called_before_any_run(
    executor_factory,
):
    ex = _new_executor(executor_factory)
    order = []
    futures = [
        ex.submit(lambda i=i: (time.sleep(0.002), order.append(i), i)[2])
        for i in range(20)
    ]
    # close immediately; it must drain everything that was already accepted.
    assert ex.close(timeout=10.0) is True
    assert order == list(range(20))
    assert await asyncio.gather(*futures) == list(range(20))
    assert ex.stats()["completed"] == 20
    assert ex.worker_alive is False


@pytest.mark.asyncio
async def test_close_without_submissions_never_starts_thread(executor_factory):
    baseline = threading.active_count()
    ex = _new_executor(executor_factory)
    assert ex.close() is True
    assert ex.closed is True
    assert ex.worker_alive is False
    assert ex.pending_count == 0
    assert threading.active_count() == baseline
    assert ex.close() is True
    with pytest.raises(RuntimeError, match="closed"):
        ex.submit(lambda: 1)
    with pytest.raises(RuntimeError, match="closed"):
        await ex.run(lambda: 1)


@pytest.mark.asyncio
async def test_close_timeout_validation_and_zero_timeout(executor_factory):
    ex = _new_executor(executor_factory)
    with pytest.raises(ValueError):
        ex.close(timeout=-1)
    with pytest.raises(TypeError):
        ex.close(timeout="1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ex.close(timeout=True)  # type: ignore[arg-type]

    # close(timeout=0) starts draining and reports False while work is pending.
    release = threading.Event()
    started = threading.Event()

    def blocked():
        started.set()
        assert release.wait(10.0)
        return 1

    fut = ex.submit(blocked)
    await _wait_until(started.is_set, message="blocked item to start")
    assert ex.close(timeout=0) is False
    assert ex.closed is True
    release.set()
    assert ex.close(timeout=10.0) is True
    assert await fut == 1


@pytest.mark.asyncio
async def test_close_from_worker_thread_does_not_deadlock(executor_factory):
    ex = _new_executor(executor_factory)
    started = threading.Event()
    proceed = threading.Event()
    order = []

    def close_inside():
        order.append("inside-start")
        started.set()
        assert proceed.wait(10.0)
        # Calling close() from the worker thread itself must not deadlock;
        # it marks the executor closed and reports that it is not stopped.
        result = ex.close(timeout=1.0)
        assert result is False
        order.append("inside-end")
        return "closed-inside"

    f0 = ex.submit(close_inside)
    await _wait_until(started.is_set, message="inside item to start")
    f1 = ex.submit(lambda: (order.append("after"), "after")[1])
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 1, message="second item queued"
    )
    proceed.set()
    assert await f0 == "closed-inside"
    assert await f1 == "after"
    await _wait_until(lambda: not ex.worker_alive, message="worker to exit")
    assert order == ["inside-start", "inside-end", "after"]
    assert ex.close(timeout=5.0) is True
    assert ex.pending_count == 0
    assert ex.stats()["completed"] == 2


# ---------------------------------------------------------------------------
# Event loop lifetime: closed loops and loop switching
# ---------------------------------------------------------------------------
def test_loop_closed_before_completion_is_handled(executor_factory):
    """Worker completing after its caller loop was closed must not raise."""
    ex = _new_executor(executor_factory)
    started = threading.Event()
    release = threading.Event()
    thread_errors = []
    old_hook = threading.excepthook

    def hook(args):
        thread_errors.append(args)

    threading.excepthook = hook
    loop = asyncio.new_event_loop()
    try:

        async def submit_and_return():
            f = ex.submit(blocked)
            return f

        def blocked():
            started.set()
            assert release.wait(10.0)
            return "nobody-is-listening"

        future = loop.run_until_complete(submit_and_return())
        assert future is not None and not future.done()
        assert future.get_loop() is loop
    finally:
        loop.close()

    try:
        assert started.wait(10.0), "worker did not start"
        release.set()
        assert ex.close(timeout=10.0) is True
        assert ex.stats()["completed"] == 1
        assert ex.stats()["pending"] == 0
        assert not ex.worker_alive
        assert future.cancelled() is False  # outcome was simply dropped
        assert thread_errors == [], f"worker thread raised: {thread_errors}"
    finally:
        threading.excepthook = old_hook


@pytest.mark.asyncio
async def test_loop_switch_while_previous_loop_is_closed(executor_factory):
    """An item submitted from loop A and one from loop B both run FIFO."""
    ex = _new_executor(executor_factory)
    started = threading.Event()
    release = threading.Event()
    order = []

    def first():
        order.append("first-start")
        started.set()
        assert release.wait(10.0)
        order.append("first-end")
        return "first"

    holder = {}
    loop_errors = []

    def run_loop_a():
        loop = asyncio.new_event_loop()
        try:

            async def submit_a():
                return ex.submit(first)

            holder["future"] = loop.run_until_complete(submit_a())
        except BaseException as exc:  # pragma: no cover - reported below
            loop_errors.append(exc)
        finally:
            loop.close()

    thread_a = threading.Thread(target=run_loop_a, name="loop-a-thread")
    thread_a.start()
    thread_a.join(timeout=10.0)
    assert not thread_a.is_alive()
    assert loop_errors == []
    fut_a = holder["future"]
    assert fut_a.get_loop().is_closed()

    await _wait_until(started.is_set, message="first item to start")
    assert ex.stats()["states"]["running"] == 1

    # Submit from a completely different (currently running) loop while the
    # previous loop is already closed; the second item queues behind the first.
    task = asyncio.create_task(ex.run(lambda: (order.append("second"), "second")[1]))
    await _wait_until(
        lambda: ex.stats()["states"]["queued"] == 1, message="second item queued"
    )
    assert order == ["first-start"]
    release.set()
    assert await task == "second"
    await _wait_until(lambda: ex.pending_count == 0, message="all items finished")
    assert order == ["first-start", "first-end", "second"]
    stats = ex.stats()
    assert stats["completed"] == 2
    assert stats["states"] == {"queued": 0, "running": 0, "done": 2, "cancelled": 0}
    assert ex.close(timeout=5.0) is True


@pytest.mark.asyncio
async def test_submit_from_multiple_threads_and_loops(executor_factory):
    ex = _new_executor(executor_factory)
    per_thread = 30
    threads = 2
    calls = []
    calls_lock = threading.Lock()
    active = {"now": 0, "max": 0}
    active_lock = threading.Lock()
    errors = []

    def work(tag, i):
        with active_lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            with calls_lock:
                calls.append((tag, i))
            time.sleep(0.0005)
            return (tag, i)
        finally:
            with active_lock:
                active["now"] -= 1

    def driver(tag):
        async def run():
            loop = asyncio.get_running_loop()
            futs = [ex.submit(work, tag, i) for i in range(per_thread)]
            assert all(f.get_loop() is loop for f in futs)
            return await asyncio.gather(*futs)

        try:
            asyncio.run(run())
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append((tag, exc))

    ts = [threading.Thread(target=driver, args=(f"t{n}",)) for n in range(threads)]
    for t in ts:
        t.start()

    # The main loop submits concurrently as well.
    main_results = await asyncio.gather(
        *[ex.run(work, "main", i) for i in range(per_thread)]
    )

    await _wait_until(
        lambda: all(not t.is_alive() for t in ts), timeout=20.0, message="drivers"
    )
    for t in ts:
        t.join(timeout=1.0)
    assert errors == []

    expected_main = [("main", i) for i in range(per_thread)]
    assert main_results == expected_main
    assert len(calls) == (threads + 1) * per_thread
    assert active["max"] == 1, "executor ran two callables concurrently"
    assert active["now"] == 0
    # Each submitter's own items kept their submission order (FIFO).
    for tag in ["main", "t0", "t1"]:
        assert [i for t, i in calls if t == tag] == list(range(per_thread))

    stats = ex.stats()
    assert stats["submitted"] == (threads + 1) * per_thread
    assert stats["completed"] == stats["submitted"]
    assert stats["pending"] == 0
    assert stats["states"]["done"] == stats["submitted"]
    assert ex.close(timeout=5.0) is True


# ---------------------------------------------------------------------------
# Stress: many items and mixed failures
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_many_items_and_exception_recovery(executor_factory):
    ex = _new_executor(executor_factory)
    count = 2000

    def work(i):
        if i % 100 == 0:
            raise ValueError(f"bad-{i}")
        return i + 1

    futures = [ex.submit(work, i) for i in range(count)]
    results = await asyncio.gather(*futures, return_exceptions=True)
    for i, result in enumerate(results):
        if i % 100 == 0:
            assert isinstance(result, ValueError) and str(result) == f"bad-{i}"
        else:
            assert result == i + 1

    stats = ex.stats()
    assert stats["submitted"] == count
    assert stats["failed"] == count // 100
    assert stats["completed"] == count - count // 100
    assert stats["pending"] == 0
    assert stats["states"] == {
        "queued": 0,
        "running": 0,
        "done": count,
        "cancelled": 0,
    }
    assert ex.worker_alive is True
    assert await ex.run(lambda: "still working") == "still working"
    assert ex.close(timeout=10.0) is True
    assert ex.worker_alive is False


@pytest.mark.asyncio
async def test_thread_count_returns_to_baseline_after_many_executors():
    baseline = threading.active_count()
    names = []
    for n in range(5):
        ex = SerialExecutor(name=f"baseline-{uuid.uuid4().hex[:8]}")
        names.append(ex.thread_name)
        assert await ex.run(lambda n=n: n) == n
        assert ex.worker_alive is True
        assert ex.close(timeout=5.0) is True
        assert ex.worker_alive is False
    deadline = time.monotonic() + 5.0
    while threading.active_count() != baseline and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.005)
    assert threading.active_count() == baseline
    alive_names = {t.name for t in threading.enumerate()}
    assert not (set(names) & alive_names)
