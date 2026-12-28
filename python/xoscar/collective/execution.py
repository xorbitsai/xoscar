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

Blocking collectives run on the ordered worker. The private Linux TCP
transport may also start one bounded MSG_DONTWAIT step on an idle loop.
Such a transfer reserves the same FIFO slot until completion. The worker
takes over after a short grace period or immediately on backpressure,
cancellation, another submission or close. Blocking socket operations and
polling stay off the event loop.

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
        "reader",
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
        self.reader: Any = None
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

    def clear_watch(self):
        reader, self.reader = self.reader, None
        if reader is not None:
            try:
                if not self.loop.is_closed():
                    self.loop.remove_reader(reader.fileno())
            except (NotImplementedError, RuntimeError, OSError):
                logger.debug("selector no longer available", exc_info=True)
            finally:
                reader.close()

    def on_done(self, future: asyncio.Future) -> None:
        self.clear_watch()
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
    io_timeout:
        Group timeout in seconds, used to bound the TCP takeover delay.
    """

    # A selector round trip can dominate a small, nearly ready broadcast.
    # Limit the whole attempt, including validation and the first send.
    _READ_RETRY_NS = 64_000
    _READ_MISS_LIMIT = 4
    # Limit probes on slow links, but try again promptly after an idle gap.
    _READ_BACKOFF_NS = tuple(ms * 1_000_000 for ms in (5, 10, 20, 40, 80, 160))

    def __init__(
        self,
        name: str = "serial",
        *,
        daemon: bool = True,
        io_timeout: Optional[float] = None,
    ):
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        if not isinstance(daemon, bool):
            raise TypeError(f"daemon must be a bool, got {type(daemon).__name__}")
        self._name = name or "serial"
        self._thread_name = f"xoscar-serial-{self._name}"
        self._daemon = daemon
        self._cond = threading.Condition(threading.RLock())
        self._retry_after_ns = 0
        self._read_misses = 0
        self._io: Optional[_WorkItem] = None
        self._watching = False
        # Coalesce fast exchanges without spending a short group timeout
        # waiting for a stalled event loop.
        self._io_grace = min(0.1, io_timeout / 4) if io_timeout else 0.1
        self._takeover_at = 0.0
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
            self._ensure_worker_locked()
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
    def _ensure_worker_locked(self):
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

    def try_io(self, start, resume, buffers, *, retry_reads=False):
        """Run a bounded TCP step in an idle FIFO slot.

        The caller holds the PG operation and submission locks. The condition
        protects ownership of each subsequent step. While _watching is true
        the event loop may advance the transfer. Waking the worker lets it
        take ownership before consuming any queued item, even on close.
        Only the worker calls resume(False), outside the condition.
        """
        loop = asyncio.get_running_loop()
        with self._cond:
            if self._pending or self._closed:
                return NotImplemented
            self._ensure_worker_locked()
            future = loop.create_future()
            item = _WorkItem(self, resume, buffers, {}, future, loop)
            retry_until = 0
            if retry_reads:
                now = time.monotonic_ns()
                if now >= self._retry_after_ns:
                    retry_until = now + self._READ_RETRY_NS
            self._submitted += 1
            try:
                fd = start()
            except BaseException:
                self._failed += 1
                raise
            if fd is NotImplemented:
                self._submitted -= 1
                return NotImplemented
            if fd == -1:
                self._completed += 1
                return None
            item.state = WorkState.RUNNING
            self._pending = 1
            self._current = self._io = item
            self._watching = True
            future.add_done_callback(item.on_done)
            if fd >= 0 or fd == -3:
                # Arm the worker before yielding. The loop may stop before
                # even the first callback, or between any two TCP steps.
                self._takeover_at = time.monotonic() + self._io_grace
                if self._sleeping:
                    self._signal_worker_locked()
                try:
                    loop.call_soon(self._ready, item, retry_until)
                except RuntimeError:
                    self._wake_worker_locked()
            else:
                self._wake_worker_locked()
            return future

    def _watch(self, item, fd):
        try:
            if fd == -3:
                # Native code consumed a quantum or finished a tree stage.
                item.loop.call_soon(self._ready, item)
                return
            if fd < 0:
                self._wake_worker_locked()
                return
            # The worker can finish and close this PG before the loop next
            # runs. A duplicate protects a newly reused descriptor from
            # stale remove_reader calls.
            item.reader = os.fdopen(os.dup(fd), "rb", buffering=0)
            item.loop.add_reader(item.reader.fileno(), self._ready, item)
        except Exception:
            item.clear_watch()
            self._wake_worker_locked()

    def _ready(self, item, retry_until=0):
        item.clear_watch()
        with self._cond:
            if self._io is not item or not self._watching:
                return
            try:
                fd = item.fn(True)
            except BaseException as exc:
                self._finish_item(item, None, exc)
            else:
                if retry_until:
                    if fd >= 0:
                        now = time.monotonic_ns()
                        if now < retry_until:
                            # One step per turn. Never wait or spin on the actor.
                            item.loop.call_soon(self._ready, item, retry_until)
                            return
                        # This is a deadline for probing, not a delay on I/O.
                        # Ordinary selector completions do not restart the probe.
                        self._read_misses += 1
                        index = self._read_misses - self._READ_MISS_LIMIT
                        if index >= 0:
                            index = min(index, len(self._READ_BACKOFF_NS) - 1)
                            self._retry_after_ns = now + self._READ_BACKOFF_NS[index]
                    elif fd == -1:
                        self._read_misses = 0
                        self._retry_after_ns = 0
                if fd != -1:
                    self._watch(item, fd)
                    return
                self._finish_item(item, None, None)
        self._deliver(item)

    def drain_io(self):
        """A synchronous PG method must not overtake a pending TCP frame."""
        with self._cond:
            while self._io is not None:
                self._wake_worker_locked()
                self._cond.wait()

    def _wake_worker_locked(self) -> None:
        if self._takeover_at:
            self._takeover_at = 0.0
            self._cond.notify_all()
        if self._sleeping:
            self._signal_worker_locked()

    def _signal_worker_locked(self):
        self._sleeping = False
        self._wake.put(None)

    def _worker_main(self) -> None:
        try:
            wait = True
            while True:
                if wait:
                    self._wake.get()
                with self._cond:
                    # A new exchange may replace a completed one during
                    # this wait. Always check the current deadline under
                    # the same lock used by _ready to claim the next step.
                    while self._takeover_at:
                        remaining = self._takeover_at - time.monotonic()
                        if remaining <= 0:
                            self._takeover_at = 0.0
                            break
                        self._cond.wait(remaining)
                    if self._watching:
                        self._watching = False
                        wait = False
                        assert self._io is not None
                        item = self._io
                        assert item.fn is not None
                        fn, args, kwargs = item.fn, (False,), {}
                    else:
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
                        assert item.fn is not None
                        fn = item.fn
                        args = item.args
                        kwargs = item.kwargs
                result = None
                exc = None
                try:
                    result = fn(*args, **kwargs)
                    if item is self._io:
                        result = None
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
                self._current = self._io = None
                self._watching = False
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
            if self._io is item:
                self._io = None
                self._watching = False
                # Only drain_io waits for completion. Let the worker sleep
                # through successive fast exchanges until its next deadline.
                if not self._takeover_at:
                    self._cond.notify_all()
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
                if self._io is item:
                    self._wake_worker_locked()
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
        if item.loop is not None and item.loop.is_closed():
            item.clear_watch()
        item.result = None
        item.exception = None
        item.future = None
        item.loop = None

    def _deliver(self, item: _WorkItem) -> None:
        """Resolve the caller's future; runs on the future's event loop."""
        item.clear_watch()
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
