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

"""Serial off-loop execution for blocking collective calls (T11).

The Gloo collective bindings block the calling OS thread until the transfer
completes.  Running them directly inside an async method stalls the whole
event loop, so every other actor and every asyncio heartbeat in the process
stops making progress for the duration of the communication.

:class:`SerialExecutor` owns one dedicated worker thread and a FIFO queue.
Callers submit plain callables from the event loop, get an ``asyncio.Future``
back and never block the loop while the callable runs.  A single worker per
process group deliberately trades throughput for ordering: collectives of one
group carry tags/contexts that only make sense in submission order, and the
workspace buffers owned by the group may be reused by the next item only
after the previous native call has actually returned.

Cancellation semantics
----------------------

* **Cancelled while QUEUED**: the item is unlinked from the queue, its state
  becomes ``CANCELLED``, the callable is never invoked and later items are
  not delayed.  A cancellation that races with the worker dequeue is still
  honoured: the worker re-checks the future before invoking the callable.
* **Cancelled while RUNNING**: asyncio can only cancel the future; the native
  call cannot be interrupted.  The callable therefore runs to completion and
  the item keeps strong references to the callable, its arguments and its
  result until it returns.  The next item of the group starts strictly after
  it (FIFO, no overtaking). The raw future is cancelled immediately and the
  result/exception is discarded. Callers that own mutable buffers can await
  ``wait_for_cancelled_call`` before handing them back to their users.
* **Exceptions**: an exception raised by the callable is delivered exactly
  once to the awaiting caller.  The worker catches ``BaseException``, records
  it on the item and keeps serving later items, so a failing collective never
  kills the executor thread.

Event loops
-----------

``submit`` is meant to be called from a running event loop and uses
``asyncio.get_running_loop()`` to create the returned future.  Each work item
remembers the loop it was submitted from, so an executor may be shared by
several loops (in different threads) and keeps working when one of those
loops is closed before the item completes. Linux selector loops share one
nonblocking eventfd per loop to deliver results. Other loops use
``loop.call_soon_threadsafe``. If the loop is already closed the result is
simply dropped instead of raising from the worker thread.  The future is
created directly on the originating loop rather than through
``asyncio.wrap_future`` (which binds a future to one loop and relies on a
``concurrent.futures.Future`` being cancelled when the awaiting future is);
this is what makes loop switching and closed-loop completion safe, and lets
the executor distinguish queued from running cancellation.

``close(timeout)``
------------------

``close`` is idempotent and may be called from any thread.  It rejects all
later submissions with ``RuntimeError``, lets the worker drain the queued and
in-flight items (in FIFO order) and joins the worker thread.  It returns
``True`` when the thread has stopped and all submitted work has finished, and
``False`` when ``timeout`` expired first.  In the latter case the worker keeps
draining in the background (it is a daemon thread) and a later ``close()``
waits again.  A ``close()`` call made from inside a running task cannot join
its own thread: it marks the executor closed and returns ``False``; the
worker exits after the current callable returns and the queue is empty.

The executor has no dependency on the native extension, numpy or cupy; it is
plain Python so it can be unit-tested on any platform.

Thread safety
-------------

``submit``, ``stats``, ``close`` and the properties may be called from
multiple threads concurrently.  The queue order is the order in which calls
acquire the internal lock, which is the natural FIFO order for calls made
from a single event loop.  All state transitions happen under one
``threading.Condition``; callables always execute outside the lock.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import os
import threading
import time
import weakref
from collections import deque
from enum import Enum
from queue import SimpleQueue
from typing import Any, Callable, Deque, Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["SerialExecutor", "WorkState"]


class WorkState(str, Enum):
    """Lifecycle state of one submitted work item."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    CANCELLED = "cancelled"


class _CompletionPort:
    """One selector reader per Linux event loop, shared by its workers.

    The selector owns the reader. The thread-local cache and work items
    hold only weak references, so loop.close() also releases the descriptor.
    """

    _local = threading.local()

    def __init__(self, loop):
        self.ready = deque()
        self.fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
        close = weakref.finalize(self, os.close, self.fd)
        try:
            # Don't retain the submitting actor's context for the loop lifetime.
            contextvars.Context().run(loop.add_reader, self.fd, self._read)
        except BaseException:
            close()
            raise

    @classmethod
    def for_loop(cls, loop):
        if not hasattr(os, "eventfd") or type(loop) is not asyncio.SelectorEventLoop:
            return None
        ports = getattr(cls._local, "ports", None)
        if ports is None:
            ports = cls._local.ports = weakref.WeakKeyDictionary()
        try:
            return ports[loop]
        except KeyError:
            pass
        try:
            ref = weakref.ref(cls(loop))
        except (OSError, NotImplementedError):
            ref = None
        ports[loop] = ref
        return ref

    def _read(self):
        try:
            os.eventfd_read(self.fd)
        except BlockingIOError:
            return
        self.drain()

    def drain(self):
        # Only the owning loop consumes items. Limit each turn to its
        # initial backlog so continuous submissions can't starve other actors.
        for _ in range(len(self.ready)):
            item = self.ready.popleft()
            try:
                item.executor._deliver(item)
            except Exception:
                logger.exception("Failed to deliver a collective result")


class _WorkItem:
    """One submitted callable plus the future that observes its outcome."""

    __slots__ = (
        "executor",
        "port",
        "fn",
        "args",
        "kwargs",
        "future",
        "loop",
        "state",
        "cancel_requested",
        "cancel_accounted",
        "cancel_waiter",
        "result",
        "exception",
    )

    def __init__(
        self,
        executor: SerialExecutor,
        fn: Callable[..., Any],
        args,
        kwargs,
        future,
        loop,
    ):
        self.executor = executor
        self.port = _CompletionPort.for_loop(loop)
        self.fn: Optional[Callable[..., Any]] = fn
        self.args = args
        self.kwargs = kwargs
        self.future = future
        self.loop = loop
        self.state = WorkState.QUEUED
        # True once the caller's future was cancelled.
        self.cancel_requested = False
        # True once the cancellation was counted in the stats exactly once.
        self.cancel_accounted = False
        self.cancel_waiter: Optional[asyncio.Future] = None
        self.result: Any = None
        self.exception: Optional[BaseException] = None

    def on_done(self, future: asyncio.Future) -> None:
        if future.cancelled():
            self.executor._on_cancel(self)


class SerialExecutor:
    """A single ordered, closable worker thread for blocking callables.

    Parameters
    ----------
    name:
        Short label used to build the worker thread name
        (``xoscar-serial-<name>``); useful for debugging and tests.
    daemon:
        Whether the worker thread is a daemon thread.  ``True`` (the default)
        guarantees the process can still exit if a native call hangs forever;
        normal shutdown is still explicit through :meth:`close`.
    """

    def __init__(self, name: str = "serial", *, daemon: bool = True):
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        if not isinstance(daemon, bool):
            raise TypeError(f"daemon must be a bool, got {type(daemon).__name__}")
        self._name = name or "serial"
        self._thread_name = f"xoscar-serial-{self._name}"
        self._daemon = daemon
        self._cond = threading.Condition(threading.Lock())
        self._queue: Deque[_WorkItem] = deque()
        # The single consumer needs only one wakeup per idle period. Keep
        # cancellable work in the deque, never in the wakeup channel.
        self._wake: SimpleQueue = SimpleQueue()
        self._sleeping = True
        self._worker: Optional[threading.Thread] = None
        # True while no worker thread is running (including "never started").
        self._worker_exited = True
        self._closed = False
        self._current: Optional[_WorkItem] = None
        self._pending = 0
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        # Cancellation decisions: queued + running.  ``running_cancelled`` is
        # counted when the caller cancels; the item is only in the final
        # CANCELLED state once the native call returns.
        self._cancelled = 0
        self._queued_cancelled = 0
        self._running_cancelled = 0
        self._final_cancelled = 0
        # Future cancelled after the callable had already returned (race).
        self._late_cancelled = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def thread_name(self) -> str:
        return self._thread_name

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def pending_count(self) -> int:
        """Number of items queued or currently running."""
        with self._cond:
            return self._pending

    @property
    def worker_alive(self) -> bool:
        worker = self._worker
        return worker is not None and worker.is_alive()

    def is_worker_thread(self) -> bool:
        """Whether the calling thread is this executor's worker thread."""
        with self._cond:
            worker = self._worker
        return worker is not None and threading.current_thread() is worker

    @property
    def current_state(self) -> Optional[WorkState]:
        """State of the item the worker is executing, or ``None``."""
        with self._cond:
            item = self._current
            return None if item is None else item.state

    def stats(self) -> Dict[str, Any]:
        """Return a consistent snapshot of the executor counters.

        Keys
        ----
        ``submitted``
            Total number of accepted submissions.
        ``completed`` / ``failed``
            Callables that returned normally / raised, where the caller was
            not cancelled while the call was running.
        ``cancelled``
            Cancellation decisions: ``queued_cancelled + running_cancelled``.
            ``running_cancelled`` counts caller cancellation while the native
            call was already executing (the call still runs to completion).
        ``queued_cancelled`` / ``running_cancelled``
            Breakdown of ``cancelled`` by the state at cancellation time.
        ``late_cancelled``
            Future cancelled after the callable had already returned; the
            work is included in ``completed``/``failed``.
        ``pending``
            Items queued or running (``states['queued'] + states['running']``).
        ``states``
            Per-item state counts.  ``queued`` and ``running`` are current,
            ``done`` and ``cancelled`` are terminal: at any time
            ``submitted == queued + running + done + cancelled`` and
            ``pending == queued + running``.
        ``closed`` / ``worker_alive``
            Lifecycle flags.
        """
        with self._cond:
            worker = self._worker
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "failed": self._failed,
                "cancelled": self._cancelled,
                "queued_cancelled": self._queued_cancelled,
                "running_cancelled": self._running_cancelled,
                "late_cancelled": self._late_cancelled,
                "pending": self._pending,
                "states": {
                    "queued": len(self._queue),
                    "running": 1 if self._current is not None else 0,
                    "done": self._completed + self._failed,
                    "cancelled": self._final_cancelled,
                },
                "closed": self._closed,
                "worker_alive": worker is not None and worker.is_alive(),
            }

    def __repr__(self) -> str:
        return (
            f"<SerialExecutor name={self._name!r} pending={self.pending_count} "
            f"closed={self.closed} worker_alive={self.worker_alive}>"
        )

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------
    def submit(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> "asyncio.Future[Any]":
        """Queue ``fn(*args, **kwargs)`` and return an ``asyncio.Future``.

        Must be called from a running event loop (the future is created on
        ``asyncio.get_running_loop()``).  The callable runs on the dedicated
        worker thread in FIFO order.

        The returned future supports normal cancellation: awaiting the
        future raises ``asyncio.CancelledError`` after the caller cancels.
        See the module docstring for what happens to queued and running
        items.

        Raises
        ------
        RuntimeError
            If the executor is closed (or has been closed concurrently) or
            there is no running event loop.
        TypeError
            If ``fn`` is not callable.
        """
        if not callable(fn):
            raise TypeError(
                f"SerialExecutor.submit() expected a callable, got {type(fn).__name__}"
            )
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        item = _WorkItem(self, fn, args, kwargs, future, loop)
        with self._cond:
            if self._closed:
                raise RuntimeError(
                    f"SerialExecutor({self._name!r}) is closed; cannot submit new work"
                )
            # The worker clears _worker under this same lock on exit.
            if self._worker is None:
                worker = threading.Thread(
                    target=self._worker_main,
                    name=self._thread_name,
                    daemon=self._daemon,
                )
                worker.start()
                self._worker = worker
                self._worker_exited = False
            # Register before the worker can pick up the item.
            future.add_done_callback(item.on_done)
            self._queue.append(item)
            self._pending += 1
            self._submitted += 1
            self._wake_worker_locked()
        return future

    async def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Await ``submit(fn, *args, **kwargs)`` and return its result.

        Exceptions raised by ``fn`` propagate to the awaiting caller.
        """
        return await self.submit(fn, *args, **kwargs)

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def _wake_worker_locked(self) -> None:
        if self._sleeping:
            self._sleeping = False
            self._wake.put(None)

    def _worker_main(self) -> None:
        try:
            wait = True
            while True:
                if wait:
                    self._wake.get()
                with self._cond:
                    if not self._queue:
                        if self._closed:
                            return
                        # Publish the intent to sleep before unlocking. A
                        # concurrent submit/close leaves a token even if it
                        # wins the race with get(). Recheck after cancellation.
                        self._sleeping = wait = True
                        continue
                    wait = False
                    item = self._queue.popleft()
                    if item.state is not WorkState.QUEUED:
                        # Cancelled items are normally unlinked by the future
                        # callback; this is only a defensive skip.
                        continue
                    if item.future is not None and item.future.cancelled():
                        # The caller cancelled after submitting but before the
                        # done-callback got a chance to unlink the item: never
                        # invoke the callable.
                        self._cancel_queued_locked(item)
                        continue
                    item.state = WorkState.RUNNING
                    self._current = item
                    fn = item.fn
                    assert fn is not None
                    args = item.args
                    kwargs = item.kwargs
                result = None
                exc = None
                try:
                    result = fn(*args, **kwargs)
                except BaseException as error:  # noqa: BLE001 - delivered to caller
                    exc = error
                finally:
                    # Drop the worker's local references as soon as the call
                    # returns; the item keeps the result until delivery.
                    del fn, args, kwargs
                self._finish_item(item, result, exc)
                del result, exc
                self._post_completion(item)
        finally:
            orphaned = []
            with self._cond:
                current = self._current
                self._current = None
                self._worker_exited = True
                self._sleeping = True
                # Break the executor -> Thread -> bound-method -> executor
                # reference cycle as soon as the worker exits, so the OS
                # thread handle is released deterministically (not only when
                # the cyclic GC happens to run).  ``close()`` already holds a
                # local reference to the Thread it joins.
                self._worker = None
                queued = list(self._queue)
                self._queue.clear()
                # The loop only exits early on an internal error.  Fail any
                # remaining work instead of leaving callers waiting forever.
                if current is not None or queued:
                    orphan_error = RuntimeError(
                        f"SerialExecutor({self._name!r}): worker thread stopped unexpectedly"
                    )
                    pending_items = ([current] if current is not None else []) + queued
                    for pending_item in pending_items:
                        if pending_item.state in (WorkState.RUNNING, WorkState.QUEUED):
                            pending_item.state = WorkState.DONE
                            pending_item.exception = orphan_error
                            pending_item.result = None
                            pending_item.fn = None
                            pending_item.args = ()
                            pending_item.kwargs = None
                            self._pending -= 1
                            self._failed += 1
                            orphaned.append(pending_item)
                self._cond.notify_all()
            for orphan in orphaned:
                self._post_completion(orphan)

    def _finish_item(
        self, item: _WorkItem, result: Any, exc: Optional[BaseException]
    ) -> None:
        """Record the outcome of a running item and update the counters."""
        with self._cond:
            cancelled = item.cancel_requested or (
                item.future is not None and item.future.cancelled()
            )
            if cancelled:
                if not item.cancel_accounted:
                    # Cancelled while RUNNING (the callback may not have run
                    # yet); count the cancellation exactly once.
                    item.cancel_accounted = True
                    self._cancelled += 1
                    self._running_cancelled += 1
                item.state = WorkState.CANCELLED
                item.result = None
                item.exception = None
                self._final_cancelled += 1
            else:
                item.state = WorkState.DONE
                item.result = result
                item.exception = exc
                if exc is None:
                    self._completed += 1
                else:
                    self._failed += 1
            self._pending -= 1
            self._current = None
            # Strong references to the callable and its arguments are only
            # needed while the native call is running.
            item.fn = None
            item.args = ()
            item.kwargs = None
            # Drain waiters need worker exit, signalled by _worker_main.

    def _cancel_queued_locked(self, item: _WorkItem) -> None:
        """Mark a still-queued item cancelled.  Lock must be held."""
        item.state = WorkState.CANCELLED
        item.cancel_requested = True
        item.cancel_accounted = True
        self._cancelled += 1
        self._queued_cancelled += 1
        self._final_cancelled += 1
        self._pending -= 1
        item.fn = None
        item.args = ()
        item.kwargs = None
        item.future = None
        item.loop = None

    def _on_cancel(self, item: _WorkItem) -> None:
        """Done-callback of the caller's future; reacts to cancellation."""
        with self._cond:
            if item.state is WorkState.QUEUED:
                try:
                    self._queue.remove(item)
                except ValueError:  # pragma: no cover - defensive
                    pass
                self._cancel_queued_locked(item)
            elif item.state is WorkState.RUNNING:
                item.cancel_requested = True
                if not item.cancel_accounted:
                    item.cancel_accounted = True
                    self._cancelled += 1
                    self._running_cancelled += 1
            elif item.state is WorkState.DONE:
                # The callable already returned and the completion callback
                # had not been delivered yet.  The work is counted as
                # completed/failed; record that the caller still cancelled.
                self._late_cancelled += 1
            else:
                # CANCELLED: already accounted for by the worker.
                item.cancel_requested = True

    async def wait_for_cancelled_call(self, future: asyncio.Future) -> None:
        """Wait only if the cancelled future still owns the worker.

        The worker checks cancellation under this same lock before starting
        work and clears _current only after the callable returns. Allocate a
        completion signal only on the running cancellation path.
        """
        with self._cond:
            item = self._current
            if item is None or item.future is not future:
                return
            if item.cancel_waiter is None:
                item.cancel_waiter = future.get_loop().create_future()
            waiter = item.cancel_waiter
        while not waiter.done():
            try:
                await asyncio.shield(waiter)
            except asyncio.CancelledError:
                # Repeated Task.cancel() must not release caller buffers early.
                continue

    def _post_completion(self, item: _WorkItem) -> None:
        """Schedule delivery of an item's outcome on its originating loop."""
        loop = item.loop
        future = item.future
        if loop is None or future is None or loop.is_closed():
            self._drop_item_refs(item)
            return
        port = item.port() if item.port is not None else None
        try:
            if port is None or not hasattr(os, "eventfd_write"):
                loop.call_soon_threadsafe(self._deliver, item)
            else:
                port.ready.append(item)
                try:
                    os.eventfd_write(port.fd, 1)
                except OSError:
                    loop.call_soon_threadsafe(port.drain)
        except RuntimeError:
            # The loop was closed between the check and the call.
            self._drop_item_refs(item)

    @staticmethod
    def _drop_item_refs(item: _WorkItem) -> None:
        item.result = None
        item.exception = None
        item.future = None
        item.loop = None

    def _deliver(self, item: _WorkItem) -> None:
        """Resolve the caller's future; runs on the future's event loop."""
        future = item.future
        try:
            if item.cancel_waiter is not None:
                item.cancel_waiter.set_result(None)
            if future is not None and not future.done():
                # We are on the owning loop. Cancellation can no longer race
                # with set_result/set_exception here, so skip scheduling a
                # no-op callback for every successful or failed collective.
                future.remove_done_callback(item.on_done)
                if item.state is WorkState.CANCELLED:
                    future.cancel()
                elif item.exception is not None:
                    future.set_exception(item.exception)
                else:
                    future.set_result(item.result)
        finally:
            self._drop_item_refs(item)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def close(self, timeout: Optional[float] = None) -> bool:
        """Stop accepting work, drain queued/in-flight items and join.

        Parameters
        ----------
        timeout:
            Maximum number of seconds to wait for the drain and thread exit.
            ``None`` (the default) waits indefinitely; ``0`` only checks the
            current state without waiting.

        Returns
        -------
        bool
            ``True`` if the worker thread has stopped and no submitted item
            is left; ``False`` if ``timeout`` expired first.  In that case
            the worker keeps draining in the background and a later call to
            ``close`` waits again.  Calling ``close`` repeatedly is safe and
            returns ``True`` once the thread has stopped.

        Notes
        -----
        ``close`` called from inside a running task cannot join the worker
        (its own) thread: it marks the executor closed and returns ``False``.
        The worker then exits after the current callable returns, draining
        the items that were already queued.
        """
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise TypeError(
                    f"timeout must be a non-negative number or None, got {type(timeout).__name__}"
                )
            if math.isnan(timeout) or timeout < 0:
                raise ValueError(f"timeout must be non-negative, got {timeout!r}")
        deadline: Optional[float] = None
        if timeout is not None and not math.isinf(timeout):
            deadline = time.monotonic() + float(timeout)

        with self._cond:
            self._closed = True
            worker = self._worker
            if worker is None:
                return True
            self._wake_worker_locked()

        if threading.current_thread() is worker:
            logger.warning(
                "SerialExecutor(%r).close() called from its own worker thread; "
                "the thread will exit after the current call returns",
                self._name,
            )
            return False

        with self._cond:
            while not (self._pending == 0 and self._worker_exited):
                if self._worker_exited:
                    # Worker is gone but work is left: cannot drain any more.
                    break
                if deadline is None:
                    self._cond.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            drained = self._pending == 0 and self._worker_exited
            pending_now = self._pending
            running = self._current is not None

        if not drained:
            logger.warning(
                "SerialExecutor(%r).close() timed out after %ss with %d pending item(s) "
                "(running=%s); the daemon worker keeps draining",
                self._name,
                timeout,
                pending_now,
                running,
            )
            return False

        # ``_worker_exited`` is set in the worker's ``finally`` block just
        # before the thread returns; join so the OS thread is really gone
        # before the caller (e.g. a ProcessGroup about to free its native
        # context) releases resources.
        worker.join()
        return not worker.is_alive()
