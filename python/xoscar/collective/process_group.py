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
import asyncio
import contextlib
import datetime
import functools
import json
import logging
import math
import numbers
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import xoscar_pygloo as xp
from .backend.nccl_backend import (
    NCCLCommunicatorAdapter,
    _resolve_cupy_module,
    _resolve_nccl_module,
    encode_nccl_id,
)
from .common import (
    AllReduceAlgorithm,
    AllReduceAlgorithmMappingGloo,
    CollectiveReduceOp,
    ReduceOpMappingGloo,
    TypeMappingGloo,
)
from .execution import SerialExecutor
from .session import (
    MIN_TIMEOUT_SECONDS,
    CollectiveSession,
    StoreTimeoutError,
    resolve_master_address,
    resolve_timeout,
    store_check,
    store_get_bytes,
    store_set_bytes,
)
from .utils import (
    is_noop,
    validate_allgather,
    validate_allgatherv,
    validate_allreduce,
    validate_alltoall,
    validate_broadcast,
    validate_gather,
    validate_reduce,
    validate_reduce_scatter,
    validate_scatter,
    validate_stream,
    validate_tag,
)

logger = logging.getLogger(__name__)

NCCL_ALLTOALL_MODE_ENV_KEY = "XOSCAR_NCCL_ALLTOALL"
_NCCL_ALLTOALL_MODES = ("auto", "native", "grouped")


def _xp_allgatherv_accepts_counts() -> bool:
    """Whether the loaded gloo binding exposes the T17a ``counts`` argument."""
    doc = getattr(xp.allgatherv, "__doc__", None) or ""
    return "counts" in doc


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


# Branch A (T08) capability probes: the integrated binding exposes ``Workspace``
# plus ``workspace=`` on reduce/reduce_scatter and ``inplace=`` on
# reduce_scatter; older bindings (baseline 08f5771) do not.  Feature-detect via
# the pybind docstrings so the Python layer also works against the old wheel.
_XP_HAS_WORKSPACE = hasattr(xp, "Workspace")
_XP_REDUCE_WORKSPACE = "workspace" in (getattr(xp.reduce, "__doc__", "") or "")
_XP_REDUCE_SCATTER = getattr(xp, "reduce_scatter", None)
_XP_REDUCE_SCATTER_WORKSPACE = "workspace" in (
    getattr(_XP_REDUCE_SCATTER, "__doc__", "") or ""
)
_XP_REDUCE_SCATTER_INPLACE = "inplace" in (
    getattr(_XP_REDUCE_SCATTER, "__doc__", "") or ""
)
_SMALL_TCP_BYTES = 1 << 20
# Broadcast can also progress larger payloads in bounded native slices.
_TCP_LOOP_BYTES = 64 << 10
_WORKSPACE_STATS_KEYS = (
    "allocs",
    "reuses",
    "releases",
    "retained_bytes",
    "peak_retained_bytes",
    "peak_allocated_bytes",
    "buffers",
)


def _check_group_context(
    rank: Any, world_size: Any, global_ranks: Any, *, op: str
) -> Tuple[int, int, Tuple[int, ...]]:
    if not _is_int(world_size):
        raise TypeError(
            f"{op}: world_size must be an int >= 1; got {type(world_size).__name__} "
            f"({world_size!r})"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"{op}: world_size must be >= 1; got {world_size}")
    if not _is_int(rank):
        raise TypeError(
            f"{op}: rank must be an int in [0, {world_size}); got "
            f"{type(rank).__name__} ({rank!r})"
        )
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(f"{op}: rank must be in [0, {world_size}); got {rank}")
    if global_ranks is None:
        ranks = tuple(range(world_size))
    else:
        try:
            ranks = tuple(global_ranks)
        except TypeError:
            raise TypeError(
                f"{op}: global_ranks must be a sequence of {world_size} ints; got "
                f"{type(global_ranks).__name__}"
            ) from None
        for i, r in enumerate(ranks):
            if not _is_int(r):
                raise TypeError(
                    f"{op}: global_ranks[{i}] must be an int >= 0; got {r!r}"
                )
            if int(r) < 0:
                raise ValueError(f"{op}: global_ranks[{i}] must be >= 0; got {r}")
        ranks = tuple(int(r) for r in ranks)
        if len(ranks) != world_size:
            raise ValueError(
                f"{op}: global_ranks must have length world_size = {world_size}; "
                f"got {len(ranks)}"
            )
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"{op}: global_ranks must not contain duplicates: {ranks}")
        if list(ranks) != sorted(ranks):
            raise ValueError(
                f"{op}: global_ranks must be sorted in ascending order; got {ranks}"
            )
    return rank, world_size, ranks


def _connect_full_mesh(context: Any, store: Any, dev: Any) -> None:
    """Call ``connectFullMesh``, using branch A's ``release_gil=True`` when present.

    The session store is always a native ``PrefixStore`` over a C++ TCPStore, so
    releasing the GIL around the full-mesh handshake is safe.  On baseline
    (08f5771) the binding has no ``release_gil`` keyword yet: the extra keyword
    is rejected by pybind before entering C++, so retrying without it is safe.
    """
    try:
        try:
            context.connectFullMesh(store, dev, release_gil=True)
        except TypeError as first_error:
            try:
                context.connectFullMesh(store, dev)
            except TypeError:
                raise first_error
    except BaseException:
        # A retained exception traceback must not pin the session's TCPStore
        # (and therefore the server port) through this frame's locals.
        store = None
        context = None
        dev = None
        raise


class ProcessGroup(ABC):
    class Options:
        """Per-group settings.

        ``gloo_workspace_max_retain_bytes`` bounds idle scratch storage per
        rank for reduce and non-inplace reduce_scatter. None uses the native
        default (64 MiB), zero disables retention. Larger operations still
        run but release oversized buffers on completion.

        ``gloo_small_tcp`` enables an extra TCP connection per peer on
        Linux for groups of two or four ranks. Set False on any member
        to keep the standard Gloo transport for the entire group. Untagged
        broadcasts up to 1 MiB can progress incrementally on the loop.
        All-to-all and two-rank ring/equal-split reductions can also do
        so for contiguous NumPy inputs up to 64 KiB. A worker takes over
        if a socket stalls. For four ranks, broadcasts from 16 through
        64 KiB send one payload per distinct remote IP. The lowest rank
        on each remote IP forwards it locally. Recreate the group after
        a transport failure.
        """

        master_ip: Optional[str] = None
        master_port: Optional[int] = None
        timeout: Optional[float] = None
        gloo_workspace_max_retain_bytes: Optional[int] = None
        gloo_small_tcp: bool = True

    def __init__(
        self,
        rank: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[Options] = None,
        *,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
    ):
        rank, world_size, ranks = _check_group_context(
            rank, world_size, global_ranks, op=type(self).__name__
        )
        if not _is_int(generation) or int(generation) < 0:
            raise ValueError(
                f"{type(self).__name__}: generation must be an int >= 0; got {generation!r}"
            )
        self._rank = rank
        self._world_size = world_size
        self._group_name = group_name
        self._option = pg_options
        self._pg_options = pg_options
        self._global_ranks = ranks
        self._generation = int(generation)
        # F02: OPEN -> DRAINING -> CLOSED.  ``closed`` means "not accepting
        # new work" (True while draining and after closing).  ``state`` lets
        # callers/tests distinguish a retryable draining group from a fully
        # closed one.
        self._state = "open"
        self._closed = False
        self._timeout: Optional[float] = None
        # Set only on this group's ordered executor worker thread while it is
        # executing an already-accepted queued operation (F02): public op
        # methods called from the worker must not reject the work that was
        # accepted before draining began.
        self._worker_local = threading.local()
        # Serializes a close/destroy with operations that are already inside
        # the synchronous enqueue/finish path (F02/F03): a closer sets the
        # draining state first, then waits for this gate so it never destroys
        # an adapter/context under an in-flight enqueue.
        self._op_lock = threading.RLock()
        # R06: linearizes "check open + create first executor + accept submit"
        # with close()'s snapshot of the executor.
        self._executor_lock = threading.Lock()
        # One closer owns the drain at a time; other concurrent close() callers
        # wait on the condition only up to their own timeout and then either
        # see "closed" or raise TimeoutError (bounded), never blocking behind an
        # unbounded closer for longer than their deadline.  If the owner fails/
        # times out, ownership is released so a waiter (or later caller) can
        # retry the idempotent teardown.
        self._close_lock = threading.RLock()
        self._close_cond = threading.Condition(self._close_lock)
        self._close_owner: Optional[int] = None

    @property
    def rank(self) -> int:
        """Group-local rank (0 .. world_size - 1)."""
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def group_size(self) -> int:
        return self._world_size

    @property
    def global_ranks(self) -> Tuple[int, ...]:
        """Sorted global ranks of the group's members."""
        return self._global_ranks

    @property
    def global_rank(self) -> int:
        """Global rank of this process inside the group."""
        return self._global_ranks[self._rank]

    @property
    def name(self) -> Optional[str]:
        return self._group_name

    @property
    def options(self) -> Optional[Options]:
        return self._option

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def closed(self) -> bool:
        return self._state != "open"

    @property
    def state(self) -> str:
        """``"open"``, ``"draining"`` (retryable close in progress) or ``"closed"``."""
        return self._state

    @property
    def timeout(self) -> Optional[float]:
        """Effective timeout (seconds) for this group's rendezvous/waits."""
        return self._timeout

    def _check_open(self, op: str = "collective") -> None:
        if self._state == "open":
            return
        if self._state == "draining" and getattr(self._worker_local, "accepted", False):
            # Already-accepted item draining from this group's ordered executor.
            return
        if self._state == "draining":
            raise RuntimeError(
                f"{op}: process group {self._group_name!r} is draining/closing; "
                f"new work is rejected until destroy completes"
            )
        raise RuntimeError(
            f"{op}: process group {self._group_name!r} is closed; create a new "
            f"group or re-initialize the collective session"
        )

    def _begin_close(self) -> None:
        with self._close_cond:
            if self._state == "open":
                self._state = "draining"
                self._closed = True
                self._close_cond.notify_all()

    def _finish_close(self) -> None:
        with self._close_cond:
            self._state = "closed"
            self._closed = True
            self._close_cond.notify_all()

    def close(self, timeout: Optional[float] = None) -> None:
        """Drain and close the group; idempotent and retryable.

        New work is rejected as soon as draining starts, while work already
        accepted by the group's executor is allowed to finish.  If the drain
        times out, the group stays in ``"draining"`` state with its native
        resources intact and a later ``close()`` retries; the owning session
        keeps it registered so it can be reached again.
        """
        if self._close_from_worker():
            raise RuntimeError(
                "close: cannot close a process group from inside its own "
                "executor worker thread (the drain would wait on itself); "
                "request destroy_process_group()/close() from the caller"
            )
        # Validate before mutating the state machine: an invalid timeout must
        # leave an open/draining group exactly as it was (F08/F02).
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise TypeError(
                    f"close: timeout must be None or a non-negative number of "
                    f"seconds; got {type(timeout).__name__} ({timeout!r})"
                )
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError(
                    f"close: timeout must be a finite non-negative number of "
                    f"seconds or None; got {timeout!r}"
                )
        deadline = None if timeout is None else time.monotonic() + timeout
        me = threading.get_ident()
        with self._close_cond:
            if self._state == "closed":
                return
            if self._close_owner == me:
                raise RuntimeError(
                    "close: reentrant close() from the thread already draining "
                    "this process group"
                )
            remaining = timeout
            if self._close_owner is not None:
                # Recheck the deadline after reacquiring the condition lock.
                # Even a timely notification can be followed by a late wakeup.
                wait_time = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                released = self._close_cond.wait_for(
                    lambda: self._close_owner is None, wait_time
                )
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                if not released or (remaining is not None and remaining <= 0):
                    raise TimeoutError(
                        f"close: timed out after {timeout}s waiting for another "
                        f"close() to finish draining process group "
                        f"{self._group_name!r}; retry later"
                    )
                if self._state == "closed":
                    return
            self._close_owner = me
            if self._state == "open":
                self._state = "draining"
                self._closed = True
                self._close_cond.notify_all()
        try:
            self._close_impl(remaining)
        except BaseException:
            with self._close_cond:
                if self._close_owner == me:
                    self._close_owner = None
                self._close_cond.notify_all()
            raise
        with self._close_cond:
            self._state = "closed"
            self._closed = True
            if self._close_owner == me:
                self._close_owner = None
            self._close_cond.notify_all()

    def _close_impl(self, timeout: Optional[float]) -> None:  # pragma: no cover
        raise NotImplementedError

    def _close_from_worker(self) -> bool:
        """Whether close() is being called on this group's executor worker."""
        return False

    @abstractmethod
    def allreduce(self, *args, **kwargs):
        """All reduce function"""

    @abstractmethod
    def reduce(self, *args, **kwargs):
        """Reduce function"""

    @abstractmethod
    def allgather(self, *args, **kwargs):
        """All gather function"""

    @abstractmethod
    def gather(self, *args, **kwargs):
        """Gather function"""

    @abstractmethod
    def scatter(self, *args, **kwargs):
        """Scatter function"""

    @abstractmethod
    def reduce_scatter(self, *args, **kwargs):
        """Reduce scatter function"""

    @abstractmethod
    def alltoall(self, *args, **kwargs):
        """All to all function"""

    @abstractmethod
    def broadcast(self, *args, **kwargs):
        """Broadcast function"""


def _gloo_op(method: Any) -> Any:
    """Serialize a Gloo operation with close/destroy (F02).

    The gate is independent of the per-group executor: it also covers direct
    synchronous ProcessGroupGloo calls from caller threads.  ``close()`` sets
    the draining state before acquiring the gate, so a racing new operation
    either finishes and is then drained, or acquires the gate after the state
    change and is rejected by ``_check_open``.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._op_lock:
            executor = getattr(self, "_executor", None)
            if executor is not None and getattr(self, "_small_tcp", None) is not None:
                executor.drain_io()
            return method(self, *args, **kwargs)

    return wrapper


class ProcessGroupGloo(ProcessGroup):
    def __init__(
        self,
        ip: str,
        rank: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        *,
        session: Optional[CollectiveSession] = None,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
        timeout: Optional[float] = None,
    ):
        own_session = session is None
        super().__init__(
            rank,
            world_size,
            group_name,
            pg_options,
            global_ranks=global_ranks,
            generation=generation,
        )
        self._own_session = own_session
        self._session = session
        self._context = None
        self._local_ip = ip
        self._small_tcp: Any = None
        use_small_tcp = getattr(pg_options, "gloo_small_tcp", True)
        if not isinstance(use_small_tcp, bool):
            raise TypeError("gloo_small_tcp must be a bool")
        # T11: ordered off-loop executor, created lazily on the first async submit.
        self._executor: Optional[SerialExecutor] = None
        self._executor_lock = threading.Lock()
        # T08: scratch-space pool for reduce / reduce_scatter, created lazily.
        limit = getattr(pg_options, "gloo_workspace_max_retain_bytes", None)
        if limit is not None:
            if not _is_int(limit):
                raise TypeError("gloo_workspace_max_retain_bytes must be an integer")
            limit = int(limit)
            if not 0 <= limit <= sys.maxsize:
                raise ValueError(
                    f"gloo_workspace_max_retain_bytes must be in [0, {sys.maxsize}]"
                )
            if not _XP_HAS_WORKSPACE:
                raise NotImplementedError("Gloo binding lacks Workspace support")
        self._workspace_limit = limit
        self._workspace: Any = None
        self._workspace_lock = threading.Lock()
        prefix_store = None
        context = None
        dev = None
        try:
            if own_session:
                master_ip, master_port = resolve_master_address(
                    pg_options, op="ProcessGroupGloo"
                )
                timeout_s = resolve_timeout(timeout, pg_options, op="ProcessGroupGloo")
                session = CollectiveSession(
                    master_ip=master_ip,
                    master_port=master_port,
                    rank=self._rank,
                    world_size=self._world_size,
                    backend="gloo",
                    device_id=None,
                    local_ip=ip,
                    timeout=timeout_s,
                    pg_options=pg_options,
                )
                self._session = session
            assert session is not None
            # F08: the default group always uses the already-resolved session
            # timeout (explicit init timeout > pg_options.timeout > env > 300 s).
            # A subgroup may explicitly override it with pg_options.timeout.
            if not own_session and self._group_name not in (None, "default"):
                opt_timeout = (
                    getattr(pg_options, "timeout", None)
                    if pg_options is not None
                    else None
                )
                group_timeout = (
                    session.timeout
                    if opt_timeout is None
                    else resolve_timeout(opt_timeout, op="ProcessGroupGloo")
                )
            else:
                group_timeout = session.timeout
            self._timeout = float(group_timeout)
            # F01/F05/R01/R02: attempt identity + readiness is governed by the
            # coordinator-arbitrated attempt protocol in the session.  For Gloo
            # a commit decision is only published once every member has joined
            # the attempt; the rendezvous prefix is token-scoped so a recreated
            # subgroup never reads a previous generation's connection addresses.
            token = session.run_attempt(
                "gloo",
                self._global_ranks,
                group_rank=self._rank,
                timeout=float(self._timeout),
                op=f"ProcessGroupGloo({self._group_name!r})",
            )
            prefix = session.attempt_key(
                "gloo", self._global_ranks, token, "rendezvous"
            )
            prefix_store = xp.rendezvous.PrefixStore(prefix, session.store)
            context = xp.rendezvous.Context(self._rank, self._world_size)
            # R04: the *operation* timeout of every rank must be the full group
            # timeout, not what remains after a skewed rendezvous.  Gloo's
            # connectFullMesh copies context.getTimeout() into the transport
            # context and every Pair at pair-creation time, so set the full
            # timeout *before* connecting (and re-assert it afterwards): pairs
            # and all later collectives then carry the same full timeout on
            # every rank regardless of how long joining the attempt took.
            set_timeout = getattr(context, "setTimeout", None)
            if callable(set_timeout):
                try:
                    set_timeout(datetime.timedelta(seconds=float(self._timeout)))
                except Exception:  # pragma: no cover - defensive for old bindings
                    logger.debug("could not set Gloo context timeout", exc_info=True)
            dev = session.get_device()
            small_tcp = getattr(xp, "_SmallTcpV3", None)
            keys = []
            if small_tcp is not None and self._world_size in (2, 4) and use_small_tcp:
                # Announce before publishing the regular mesh addresses. Once
                # connected, every rank can make the same decision even when
                # an older peer lacks the low-latency protocol.
                keys = [f"{prefix}/small-v3/{i}" for i in range(self._world_size)]
                store_set_bytes(
                    session.store, keys[self._rank], b"1", timeout=group_timeout
                )
            _connect_full_mesh(context, prefix_store, dev)
            if (
                small_tcp is not None
                and keys
                and store_check(session.store, keys, timeout=group_timeout)
            ):
                self._small_tcp = small_tcp(
                    self._rank,
                    self._world_size,
                    xp.rendezvous.PrefixStore(prefix + "/small-v3/data", session.store),
                    dev,
                    datetime.timedelta(seconds=self._timeout),
                )
                # No rank may transmit before all dedicated pairs have
                # detached from their asynchronous device loops.
                xp.barrier(context)
            if callable(set_timeout):
                try:
                    set_timeout(datetime.timedelta(seconds=float(self._timeout)))
                except Exception:  # pragma: no cover
                    logger.debug(
                        "could not restore Gloo context timeout", exc_info=True
                    )
            self._context = context
        except BaseException:
            self._small_tcp = None
            self._context = None
            # Drop locals that hold the store (PrefixStore/Context): a caller
            # keeping the exception/traceback alive must not pin the TCPStore
            # server socket after a failed group/init attempt.
            prefix_store = None
            context = None
            dev = None
            sess = self._session
            self._session = None
            self._closed = True
            self._state = "closed"
            if own_session and sess is not None:
                try:
                    sess.close()
                except Exception:  # pragma: no cover - best effort cleanup
                    logger.exception("failed to clean up standalone Gloo session")
            raise

    # -- T11: ordered off-loop executor ------------------------------------
    def _new_executor(self) -> SerialExecutor:
        suffix = format(id(self) & 0xFFFF, "04x")
        return SerialExecutor(
            name=f"gloo-{self._group_name or 'default'}-{suffix}",
            io_timeout=getattr(self, "_timeout", None),
        )

    def _get_executor(self) -> SerialExecutor:
        with self._executor_lock:
            executor = getattr(self, "_executor", None)
            if executor is None:
                self._check_open("executor")
                executor = self._new_executor()
                self._executor = executor
            return executor

    def _executor_snapshot(self, deadline: Optional[float]) -> Any:
        """Snapshot ``_executor`` under the same lock as submit's linearization.

        The lock is acquired only within ``deadline`` (R05/R06); if a
        submitter is still constructing the first executor, close waits for
        that finite construction (or times out with the group retryable) and
        then sees the published executor and drains it.
        """
        lock = self._executor_lock
        if deadline is None:
            acquired = lock.acquire()
        else:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                acquired = lock.acquire(timeout=remaining)
            else:
                acquired = lock.acquire(blocking=False)
        if not acquired:
            raise TimeoutError(
                f"close: timed out waiting for the first-executor/submit "
                f"linearization of Gloo group {self._group_name!r}; retry later"
            )
        try:
            return getattr(self, "_executor", None)
        finally:
            lock.release()

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Queue ``fn(*args, **kwargs)`` on this group's ordered Gloo worker.

        Returns the ``asyncio.Future`` created by the executor; await it for
        the result. Cancelling this raw future does not interrupt a running
        call. Use :meth:`run_async` to wait for safe buffer reuse even on
        cancellation. Callables execute on the
        dedicated worker thread in submission order, so the actor event loop
        stays responsive while Gloo blocks.  Raises ``RuntimeError`` after
        :meth:`close` and ``TypeError`` if ``fn`` is not callable.
        """
        # R06: check-open + first executor creation + accepting this submission
        # are one atomic step with respect to close()'s executor snapshot.  If
        # close won the lock first it has set state=draining, so _check_open
        # rejects here; if submit wins, close's snapshot must observe this
        # executor and drain it before freeing context.  The executor's own
        # closed flag is the second linearization point if close already
        # closed an existing executor before we call submit().
        with self._executor_lock:
            self._check_open("submit")
            executor = getattr(self, "_executor", None)
            if executor is None:
                executor = self._new_executor()
                self._executor = executor
            if not callable(fn):
                raise TypeError(f"submit expected a callable, got {type(fn).__name__}")
            return executor.submit(self._run_accepted, fn, *args, **kwargs)

    def _try_tcp(self, name, args, kwargs):
        """Start only built-in, bounded, nonblocking operations on the loop."""
        small = getattr(self, "_small_tcp", None)
        if (
            small is None
            or kwargs.get("tag")
            or name not in ("broadcast", "alltoall", "allreduce", "reduce_scatter")
        ):
            return NotImplemented
        x, y = args[:2]
        if type(y) is not np.ndarray or (x is not None and type(x) is not np.ndarray):
            return NotImplemented
        if name == "broadcast":
            if type(args[2]) is not int or y.nbytes > _SMALL_TCP_BYTES:
                return NotImplemented
        elif (
            x is None
            or x.nbytes > _TCP_LOOP_BYTES
            or (name != "alltoall" and self._world_size != 2)
        ):
            return NotImplemented
        if name == "allreduce" and kwargs["algorithm"] == AllReduceAlgorithm.BCUBE:
            return NotImplemented
        if name == "reduce_scatter":
            counts = args[2]
            if (
                type(counts) not in (tuple, list)
                or len(counts) != 2
                or type(counts[0]) is not int
                or type(counts[1]) is not int
                or counts[0] != counts[1]
            ):
                return NotImplemented
        if type(kwargs.get("op", 0)) not in (int, CollectiveReduceOp):
            return NotImplemented
        if not self._op_lock.acquire(False):
            return NotImplemented
        try:
            if not self._executor_lock.acquire(False):
                return NotImplemented
            try:
                self._check_open(name)
                if self._executor is None:
                    self._executor = self._new_executor()
                impl = getattr(self, "_" + name)
                return self._executor.try_io(
                    lambda: impl(*args, **kwargs, eager=True),
                    small.resume,
                    args,
                    retry_reads=name == "broadcast" and y.nbytes <= _TCP_LOOP_BYTES,
                )
            finally:
                self._executor_lock.release()
        finally:
            self._op_lock.release()

    def _run_accepted(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Let already accepted work finish while the group is draining."""
        self._worker_local.accepted = True
        try:
            return fn(*args, **kwargs)
        finally:
            self._worker_local.accepted = False

    async def run_async(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Await one ordered submission on the Gloo worker.

        For many small transfers, submit a synchronous function once to
        amortize the thread handoff. All ranks must agree on the sequence
        and arguments before submission. For example, given matching
        input/output buffers on each rank::

            def transfer(pairs):
                for source, destination in pairs:
                    pg.broadcast(source, destination, root=0)

            await pg.run_async(transfer, tuple(pairs))

        Each call is validated as it runs. An exception stops the sequence
        without rolling back earlier operations. Queued work can be cancelled
        immediately. Once started, the worker must release the buffers before
        this coroutine propagates cancellation.
        """
        return await self._await_submission(self.submit(fn, *args, **kwargs))

    async def _await_submission(self, future: asyncio.Future) -> Any:
        """Never return mutable buffers while a worker or TCP step owns them."""
        try:
            return await future
        except asyncio.CancelledError:
            assert self._executor is not None
            await self._executor.wait_for_cancelled_call(future)
            raise

    # -- T08: lazily-owned Gloo workspace ----------------------------------
    def _get_workspace(self) -> Any:
        """Return the group-owned ``xp.Workspace`` (created on first use).

        Returns ``None`` when the loaded binding has no T08 Workspace support
        or when ``xp`` is a test spy (a non-type ``Workspace`` attribute), so
        older wheels and the validation spies keep their baseline call shape.
        """
        if not _XP_HAS_WORKSPACE:
            return None
        workspace = getattr(self, "_workspace", None)
        if workspace is not None:
            return workspace
        workspace_cls = getattr(xp, "Workspace", None)
        if not isinstance(workspace_cls, type):
            return None
        lock = getattr(self, "_workspace_lock", None)
        if lock is None:  # pragma: no cover - PGs built through __init__ have one
            lock = threading.Lock()
            self._workspace_lock = lock
        with lock:
            workspace = getattr(self, "_workspace", None)
            if workspace is None:
                self._check_open("workspace")
                limit = getattr(self, "_workspace_limit", None)
                workspace = (
                    xp.Workspace()
                    if limit is None
                    else xp.Workspace(max_retain_bytes=limit)
                )
                self._workspace = workspace
            return workspace

    @property
    def workspace_stats(self) -> Dict[str, int]:
        """Snapshot of the group's scratch-space pool counters (T08).

        Keys: ``allocs``, ``reuses``, ``releases``, ``retained_bytes``,
        ``peak_retained_bytes``, ``peak_allocated_bytes`` and ``buffers``.
        All zeros before the first reduce / reduce_scatter that leases space.
        """
        workspace = getattr(self, "_workspace", None)
        if workspace is None:
            return {key: 0 for key in _WORKSPACE_STATS_KEYS}
        return dict(workspace.stats())

    def _close_from_worker(self) -> bool:
        executor = getattr(self, "_executor", None)
        return executor is not None and executor.is_worker_thread()

    def _close_impl(self, timeout: Optional[float]) -> None:
        errors: List[BaseException] = []
        deadline: Optional[float] = None
        if timeout is not None:
            deadline = time.monotonic() + float(timeout)
        # T11: drain queued + in-flight work and join the executor thread before
        # any native resource is released.
        # R06: snapshot under the same lock as submit's open-check/create/accept
        # linearization point; a submitter blocked constructing the first
        # executor is waited for within the shared deadline.
        executor = self._executor_snapshot(deadline)
        if executor is not None and hasattr(executor, "close"):
            try:
                exec_timeout = None
                if deadline is not None:
                    exec_timeout = max(0.0, deadline - time.monotonic())
                stopped = executor.close(exec_timeout)
            except BaseException:  # noqa: BLE001 - keep closing the rest
                logger.exception("failed to close Gloo executor cleanly")
                # Do not release native resources while the drain state is
                # unknown; keep the group retryable and report the error.
                raise
            else:
                if stopped is False:
                    # The worker thread is still inside a native call.  Do NOT
                    # clear the workspace or close the Gloo context underneath
                    # it (that would be a use-after-free); report the timeout so
                    # a later close() can retry once the call has returned.
                    raise TimeoutError(
                        f"close: process group {self._group_name!r} did not drain "
                        f"its executor within {timeout}s; the in-flight native "
                        f"call still holds the workspace/context"
                    )
        # After the executor drained, exclude direct synchronous callers and
        # any accepted item still waiting on the gate before freeing context.
        acquired = False
        if deadline is None:
            acquired = self._op_lock.acquire()
        else:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                acquired = self._op_lock.acquire(timeout=remaining)
            else:
                # Deadline already spent (e.g. a later group in a whole-session
                # close).  Still enter the finalization when no operation is in
                # flight so pending NCCL events are aborted/marked failed and a
                # retry can finish without waiting again.
                acquired = self._op_lock.acquire(blocking=False)
        if not acquired:
            raise TimeoutError(
                f"close: timed out waiting for an in-flight Gloo operation on "
                f"process group {self._group_name!r} to leave the operation gate; "
                f"the context/workspace are left intact for retry"
            )
        try:
            small = getattr(self, "_small_tcp", None)
            if small is not None:
                small.close()
                self._small_tcp = None
            workspace = getattr(self, "_workspace", None)
            if workspace is not None and hasattr(workspace, "clear"):
                try:
                    workspace.clear()
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
                    logger.exception("failed to clear Gloo workspace")
            context = getattr(self, "_context", None)
            self._context = None
            if context is not None:
                try:
                    context.closeConnections()
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
                    logger.exception("failed to close Gloo context connections")
            session = self._session
            if self._own_session and session is not None:
                try:
                    wait_remaining: Optional[float] = None
                    if deadline is not None:
                        # The standalone session owns no registered groups
                        # here; clamp an exhausted deadline to the supported
                        # 1 ms granularity so closing it cannot fail with
                        # ValueError or be orphaned by clearing _session early
                        # (self-review B1).
                        wait_remaining = max(
                            MIN_TIMEOUT_SECONDS, deadline - time.monotonic()
                        )
                    session.close(wait_remaining)
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
                    logger.exception("failed to close standalone Gloo session")
                else:
                    if self._session is session:
                        self._session = None
            else:
                self._session = None
            if errors:
                raise errors[0]
        finally:
            self._op_lock.release()

    @_gloo_op
    def reduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("reduce")
        send_buf, recv_buf, reduce_op, root = validate_reduce(
            send_data,
            recv_data,
            op=op,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="reduce", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        # T08: non-root scratch space is leased from the group's Workspace so
        # repeated calls reuse capacity instead of allocating a fresh temporary.
        workspace = self._get_workspace() if _XP_REDUCE_WORKSPACE else None
        reduce_kwargs: Dict[str, Any] = {}
        if workspace is not None:
            reduce_kwargs["workspace"] = workspace
        xp.reduce(
            self._context,
            send_buf.ptr,
            recv_buf.ptr if recv_buf is not None else 0,
            send_buf.size,
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            root,
            tag,
            **reduce_kwargs,
        )

    @_gloo_op
    def allreduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
    ):
        return self._allreduce(send_data, recv_data, op, algorithm, tag, eager=False)

    def _allreduce(self, send_data, recv_data, op, algorithm, tag, *, eager):
        self._check_open("allreduce")
        send_buf, recv_buf, reduce_op, algorithm = validate_allreduce(
            send_data,
            recv_data,
            op=op,
            algorithm=algorithm,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        validated_tag: int = validate_tag(tag, op="allreduce", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return -1 if eager else None
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        small = getattr(self, "_small_tcp", None)
        if (
            small is not None
            and not validated_tag
            and algorithm != AllReduceAlgorithm.BCUBE
            and send_buf.nbytes <= _SMALL_TCP_BYTES
        ):
            state = small.allreduce(
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                ReduceOpMappingGloo[reduce_op],
                eager,
            )
            return state if eager else None
        if eager:
            return NotImplemented
        xp.allreduce(
            self._context,
            send_buf.ptr,
            recv_buf.ptr,
            send_buf.size,
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            AllReduceAlgorithmMappingGloo[algorithm],
            validated_tag,
        )

    @_gloo_op
    def gather(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("gather")
        send_buf, recv_buf, root = validate_gather(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="gather", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.gather(
            self._context,
            send_buf.ptr,
            recv_buf.ptr if recv_buf is not None else 0,
            send_buf.size,
            gloo_type,
            root,
            tag,
        )

    @_gloo_op
    def allgather(self, send_data: Any, recv_data: Any, tag: Optional[int] = 0):
        self._check_open("allgather")
        send_buf, recv_buf = validate_allgather(
            send_data,
            recv_data,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="allgather", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        xp.allgather(
            self._context, send_buf.ptr, recv_buf.ptr, send_buf.size, gloo_type, tag
        )

    @_gloo_op
    def scatter(
        self,
        send_data: Optional[List[Any]],
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        self._check_open("scatter")
        send_plan, recv_buf, root = validate_scatter(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="scatter", backend="gloo")
        if is_noop(recv_buf, *(send_plan or ())):
            return
        sendptrs = [buf.ptr for buf in send_plan] if send_plan is not None else []
        gloo_type = TypeMappingGloo[recv_buf.dtype.type]
        # T01: Gloo scatter takes the number of elements per slice, not the
        # sum over all slices. Every slice on root has recv_buf.size elements.
        xp.scatter(
            self._context,
            sendptrs,
            recv_buf.ptr,
            recv_buf.size,
            gloo_type,
            root,
            tag,
        )

    @_gloo_op
    def reduce_scatter(
        self,
        send_data: Any,
        recv_data: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        *,
        inplace: bool = False,
    ):  # pragma: no cover
        return self._reduce_scatter(
            send_data, recv_data, recv_elems, op, inplace, eager=False
        )

    def _reduce_scatter(self, send_data, recv_data, recv_elems, op, inplace, *, eager):
        self._check_open("reduce_scatter")
        send_buf, recv_buf, counts, reduce_op = validate_reduce_scatter(
            send_data,
            recv_data,
            recv_elems,
            op=op,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
            inplace=inplace,
        )
        if is_noop(send_buf, recv_buf):
            return -1 if eager else None
        if not sys.platform.startswith("linux"):
            raise NotImplementedError(
                "reduce_scatter: Gloo reduce_scatter is only supported on Linux "
                "(the libuv/Windows Gloo build has no implementation); use the "
                "nccl backend or run on Linux, or pass zero-length buffers for "
                "the documented local no-op"
            )
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        # Non-inplace operations preserve send_data. The two-rank TCP path
        # receives the peer slice directly into the output, while the general
        # algorithm works on a private copy.
        # ``inplace=True`` (validated above: recv is this rank's contiguous
        # slice of send) runs directly on send_data without a full-size copy.
        if inplace and not _XP_REDUCE_SCATTER_INPLACE:
            raise NotImplementedError(
                "reduce_scatter: inplace=True requires a Gloo binding with T08 "
                "in-place support (the loaded binding predates it)"
            )
        rs_kwargs: Dict[str, Any] = {}
        workspace = (
            self._get_workspace()
            if not eager and _XP_REDUCE_SCATTER_WORKSPACE and not inplace
            else None
        )
        small = getattr(self, "_small_tcp", None)
        if (
            small is not None
            and send_buf.nbytes <= _SMALL_TCP_BYTES
            and len(set(counts)) == 1
        ):
            state = small.reduce_scatter(
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                ReduceOpMappingGloo[reduce_op],
                workspace,
                eager,
            )
            return state if eager else None
        if workspace is not None:
            rs_kwargs["workspace"] = workspace
        if _XP_REDUCE_SCATTER_INPLACE:
            rs_kwargs["inplace"] = bool(inplace)
        if eager:
            return NotImplemented
        xp.reduce_scatter(
            self._context,
            send_buf.ptr,
            recv_buf.ptr,
            send_buf.size,
            list(counts),
            gloo_type,
            ReduceOpMappingGloo[reduce_op],
            **rs_kwargs,
        )

    @_gloo_op
    def alltoall(self, send_data: Any, recv_data: Any, tag: Optional[int] = 0):
        return self._alltoall(send_data, recv_data, tag, eager=False)

    def _alltoall(self, send_data, recv_data, tag, *, eager):
        self._check_open("alltoall")
        send_buf, recv_buf = validate_alltoall(
            send_data,
            recv_data,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="alltoall", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return -1 if eager else None
        small = getattr(self, "_small_tcp", None)
        if small is not None and not tag and send_buf.nbytes <= _SMALL_TCP_BYTES:
            state = small.alltoall(send_buf.ptr, recv_buf.ptr, send_buf.nbytes, eager)
            return state if eager else None
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        if eager:
            return NotImplemented
        xp.all_to_all(
            self._context, send_buf.ptr, recv_buf.ptr, send_buf.size, gloo_type, tag
        )

    @_gloo_op
    def broadcast(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
    ):
        return self._broadcast(send_data, recv_data, root, tag, eager=False)

    def _broadcast(self, send_data, recv_data, root, tag, *, eager):
        self._check_open("broadcast")
        send_buf, recv_buf, root = validate_broadcast(
            send_data,
            recv_data,
            root=root,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="broadcast", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return -1 if eager else None
        gloo_type = TypeMappingGloo[recv_buf.dtype.type]
        sendptr = send_buf.ptr if send_buf is not None else recv_buf.ptr
        small = getattr(self, "_small_tcp", None)
        if small is not None and not tag and recv_buf.nbytes <= _SMALL_TCP_BYTES:
            state = small.broadcast(sendptr, recv_buf.ptr, recv_buf.nbytes, root, eager)
            return state if eager else None
        if eager:
            return NotImplemented
        xp.broadcast(
            self._context,
            sendptr,
            recv_buf.ptr,
            recv_buf.size,
            gloo_type,
            root,
            tag,
        )

    @_gloo_op
    def allgatherv(
        self,
        send_data: Any,
        recv_data: Any,
        counts: List[int],
        tag: Optional[int] = 0,
    ):
        """Low-level variable-length allgather (not a top-level public API).

        ``counts[i]`` is the number of elements contributed by group rank
        ``i``; the local send buffer holds ``counts[group_rank]`` elements and
        the receive buffer holds ``sum(counts)`` elements (concatenated in
        group-rank order).  All ranks must pass identical ``counts``.
        """
        self._check_open("allgatherv")
        send_buf, recv_buf, counts = validate_allgatherv(
            send_data,
            recv_data,
            counts,
            backend="gloo",
            rank=self.rank,
            world_size=self.world_size,
        )
        tag = validate_tag(tag, op="allgatherv", backend="gloo")
        if is_noop(send_buf, recv_buf):
            return
        gloo_type = TypeMappingGloo[send_buf.dtype.type]
        if _xp_allgatherv_accepts_counts():
            xp.allgatherv(
                self._context,
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                tag,
                counts=list(counts),
            )
        elif len(set(counts)) <= 1:
            # Compatibility with the pre-T17a binding, which only supports
            # equal per-rank counts through the scalar ``size`` argument.
            xp.allgatherv(
                self._context,
                send_buf.ptr,
                recv_buf.ptr,
                send_buf.size,
                gloo_type,
                tag,
            )
        else:
            raise NotImplementedError(
                "allgatherv: unequal counts require a gloo binding with counts "
                "support (T17a); the loaded binding only accepts equal per-rank "
                f"sizes (counts={list(counts)})"
            )


def _nccl_on_device(method: Any) -> Any:
    """Run one NCCL operation inside the group's CUDA device context (F04).

    Stream resolution, enqueueing, auxiliary copies, completion-event tracking
    and cleanup all need the group's device to be current; entering here also
    restores the previous device on exit.  ``Stream.null``/PTDS streams
    (``device_id == -1``) depend on this current device.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Hold the per-group operation gate for the whole synchronous enqueue
        # path; close() sets the draining state first and then waits for this
        # gate before polling completion/destroying the communicator (F02/F03).
        with self._op_lock:
            with self._device_context():
                return method(self, *args, **kwargs)

    return wrapper


class ProcessGroupNCCL(ProcessGroup):
    """Unified NCCL process group: one communicator per group, one data path.

    Default groups and subgroups are constructed identically; the only
    difference is the ordered ``global_ranks`` list and the per-group host-store
    key namespace.  All eight collectives go through the shared validation layer
    and :class:`NCCLCommunicatorAdapter`; there is no ``_is_world`` branch and
    no ``cupyx.distributed`` dependency.
    """

    def __init__(
        self,
        ip: str,
        rank: int,
        device_id: int,
        world_size: int,
        group_name: Optional[str] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        *,
        session: Optional[CollectiveSession] = None,
        global_ranks: Optional[Sequence[int]] = None,
        generation: int = 0,
        cupy_module: Any = None,
        adapter_factory: Any = None,
        alltoall_mode: Optional[str] = None,
    ):
        if isinstance(device_id, bool) or not _is_int(device_id):
            raise TypeError(
                f"ProcessGroupNCCL: device_id must be a non-negative int; got "
                f"{type(device_id).__name__} ({device_id!r})"
            )
        device_id = int(device_id)
        if device_id < 0:
            raise ValueError(
                f"ProcessGroupNCCL: device_id must be >= 0; got {device_id}"
            )
        super().__init__(
            rank,
            world_size,
            group_name,
            pg_options,
            global_ranks=global_ranks,
            generation=generation,
        )
        self._device_id = device_id
        self._session = session
        self._own_session = session is None
        self._cupy_module = cupy_module
        self._adapter_factory = adapter_factory
        self._alltoall_mode = self._resolve_alltoall_mode(alltoall_mode)
        self._adapter: Any = None
        self._cupy: Any = None
        # F03/F04: per-stream completion events instead of retaining every
        # stream object until close.  Entries are pruned as soon as their
        # recorded event reports completion; a finite-timeout close polls
        # ``Event.done`` (CuPy 14) and never falls back to an unbounded
        # ``stream.synchronize()``.
        self._pending_streams: Dict[Tuple[Any, Any], Tuple[Any, Any]] = {}
        self._untracked_streams: Dict[Tuple[Any, Any], Any] = {}
        # R10: per-host-thread unique token (threading.get_ident() can be
        # reused after a thread exits while its PTDS completion event is still
        # pending).  The token object is held as part of the pending key until
        # its event completes, so two threads can never collide.
        self._thread_token_local = threading.local()
        self._streams_lock = threading.Lock()
        self._close_aborted = False
        self._abort_thread: Optional[threading.Thread] = None
        self._failed = False
        self._fail_reason: Optional[str] = None
        self._local_ip = ip
        try:
            if self._own_session:
                master_ip, master_port = resolve_master_address(
                    pg_options, op="ProcessGroupNCCL"
                )
                timeout_s = resolve_timeout(None, pg_options, op="ProcessGroupNCCL")
                session = CollectiveSession(
                    master_ip=master_ip,
                    master_port=master_port,
                    rank=self._rank,
                    world_size=self._world_size,
                    backend="nccl",
                    device_id=device_id,
                    local_ip=ip,
                    timeout=timeout_s,
                    pg_options=pg_options,
                )
                self._session = session
            assert session is not None
            # F08: default group always uses the resolved session timeout;
            # subgroup pg_options.timeout is a separate explicit override.
            if not self._own_session and self._group_name not in (None, "default"):
                opt_timeout = (
                    getattr(pg_options, "timeout", None)
                    if pg_options is not None
                    else None
                )
                group_timeout = (
                    session.timeout
                    if opt_timeout is None
                    else resolve_timeout(opt_timeout, op="ProcessGroupNCCL")
                )
            else:
                group_timeout = session.timeout
            self._timeout = float(group_timeout)
            self._init_communicator()
        except BaseException:
            self._closed = True
            self._state = "closed"
            self._adapter = None
            sess = self._session
            self._session = None
            if self._own_session and sess is not None:
                try:
                    sess.close()
                except Exception:  # pragma: no cover - best effort cleanup
                    logger.exception("failed to clean up standalone NCCL session")
            raise

    # -- mode / properties -------------------------------------------------
    @staticmethod
    def _resolve_alltoall_mode(mode: Optional[str]) -> str:
        if mode is None:
            mode = os.environ.get(NCCL_ALLTOALL_MODE_ENV_KEY, "auto")
        if not isinstance(mode, str):
            raise TypeError(
                f"alltoall_mode must be a str in {_NCCL_ALLTOALL_MODES}; got "
                f"{type(mode).__name__} ({mode!r})"
            )
        value = mode.strip().lower()
        if value not in _NCCL_ALLTOALL_MODES:
            raise ValueError(
                f"alltoall_mode must be one of {_NCCL_ALLTOALL_MODES}; got {mode!r}"
            )
        return value

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def adapter(self) -> Any:
        return self._adapter

    # -- construction ------------------------------------------------------
    def _init_communicator(self) -> None:
        """Join a locally-timed, atomically-arbitrated NCCL attempt (S01/S02).

        The coordinator publishes the attempt token and waits for every
        arrival before preparing the unique ID. Each member validates and
        caches the ID before joining. After atomic commit, members acknowledge
        execute with their join ids. Only the coordinator's release after all
        acknowledgements have been checked permits native construction.

        Native construction remains a point of no return: the
        ``NcclCommunicator`` constructor has no portable timeout, so a process
        dying after commit can still leave peers blocked in native init.
        Missed/corrupt decisions or control-channel transport failures mark
        the whole session failed for explicit rebuild; GPU tests run workers
        in separate processes under an external watchdog (cancelling a Python
        future cannot terminate native NCCL init).
        """
        session = self._session
        if session is None or session.closed:
            raise RuntimeError(
                f"ProcessGroupNCCL: cannot initialize group {self.name!r}: the "
                f"collective session is closed"
            )
        cupy_mod = _resolve_cupy_module(self._cupy_module)
        nccl_mod = _resolve_nccl_module(cupy_mod)
        self._cupy = cupy_mod
        timeout_s = float(
            self._timeout if self._timeout is not None else session.timeout
        )
        op = f"ProcessGroupNCCL({self.name!r})"
        store = session.store
        if store is None:
            raise RuntimeError(
                f"{op}: cannot initialize the group: the session host store is "
                f"not available"
            )
        factory = self._adapter_factory or NCCLCommunicatorAdapter
        cuda = getattr(cupy_mod, "cuda", None)
        device_cls = getattr(cuda, "Device", None)
        payload_box: Dict[str, bytes] = {}

        def _create_adapter(payload: bytes) -> Any:
            try:
                if device_cls is not None:
                    with device_cls(self._device_id):
                        return factory(
                            size=self._world_size,
                            rank=self._rank,
                            comm_id=payload,
                            cupy_module=cupy_mod,
                            nccl_module=nccl_mod,
                        )
                return factory(
                    size=self._world_size,
                    rank=self._rank,
                    comm_id=payload,
                    cupy_module=cupy_mod,
                    nccl_module=nccl_mod,
                )
            except Exception as e:
                raise RuntimeError(
                    f"{op}: failed to initialize the NCCL communicator "
                    f"(global_ranks={self._global_ranks}, group_rank={self._rank}, "
                    f"device={self._device_id}): {type(e).__name__}: {e}"
                ) from e

        def _publish_unique_id(token: str, deadline: float) -> None:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{op}: attempt budget exhausted before preparing the NCCL "
                    f"unique ID (attempt {token!r})"
                )
            try:
                uid = nccl_mod.get_unique_id()
            except Exception as e:
                raise RuntimeError(
                    f"{op}: nccl.get_unique_id() failed: {type(e).__name__}: {e}"
                ) from e
            try:
                payload = encode_nccl_id(uid)
            except (TypeError, ValueError) as e:
                raise RuntimeError(
                    f"{op}: nccl.get_unique_id() returned an invalid unique ID "
                    f"({type(uid).__name__}, {e})"
                ) from e
            id_key = session.attempt_key("nccl", self._global_ranks, token, "nccl_id")
            try:
                store_set_bytes(
                    store,
                    id_key,
                    payload,
                    timeout=max(0.001, deadline - time.monotonic()),
                )
            except Exception as e:
                raise RuntimeError(
                    f"{op}: failed to publish the NCCL unique ID under store key "
                    f"{id_key!r}: {type(e).__name__}: {e}"
                ) from e
            payload_box["payload"] = payload

        def _prepare_unique_id(token: str, local_deadline: float) -> None:
            """S02: read, validate and cache the NCCL unique ID BEFORE joining.

            Q02: the member already confirmed participation (arrive/<rank>)
            for this attempt; the coordinator publishes the ID only after all
            such confirmations.  We poll boundedly (member-local deadline) and
            also watch the attempt decision: if coordinator preparation fails,
            its abort reason is propagated here immediately instead of letting
            the member wait for a timeout or silently join a later retry.
            Any missing/unreadable/malformed ID raises *before* join/<rank> is
            written; run_attempt then atomically aborts the attempt, so the
            coordinator can never commit with only some members prepared.
            """
            id_key = session.attempt_key("nccl", self._global_ranks, token, "nccl_id")
            decision_key = session.attempt_key(
                "nccl", self._global_ranks, token, "decision"
            )
            while True:
                remaining = local_deadline - time.monotonic()
                if remaining <= 0:
                    raise StoreTimeoutError(
                        f"{op}: timed out after {format(timeout_s, '.3f')}s waiting for the "
                        f"NCCL unique ID under store key {id_key!r} before "
                        f"joining attempt {token!r}; attempt aborted for all "
                        f"members"
                    )
                try:
                    present = store_check(
                        store, [id_key], timeout=max(0.001, min(1.0, remaining))
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"{op}: failed to check NCCL unique ID key {id_key!r} "
                        f"before joining attempt {token!r}: "
                        f"{type(e).__name__}: {e}"
                    ) from e
                if present:
                    break
                # ID not published yet: if the round was aborted (coordinator
                # preparation failure), surface that exact reason promptly.
                try:
                    decision_present = store_check(
                        store,
                        [decision_key],
                        timeout=max(
                            0.001,
                            min(0.05, local_deadline - time.monotonic()),
                        ),
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"{op}: failed to check the attempt decision before "
                        f"NCCL unique ID publication for attempt {token!r}: "
                        f"{type(e).__name__}: {e}"
                    ) from e
                if decision_present:
                    try:
                        decision = json.loads(
                            store_get_bytes(
                                store,
                                decision_key,
                                timeout=max(
                                    0.001,
                                    min(1.0, local_deadline - time.monotonic()),
                                ),
                            ).decode("utf-8")
                        )
                    except Exception as e:
                        raise RuntimeError(
                            f"{op}: failed to read the attempt decision while "
                            f"waiting for NCCL unique ID (attempt {token!r}): "
                            f"{type(e).__name__}: {e}"
                        ) from e
                    if decision.get("token") != token:
                        raise RuntimeError(
                            f"{op}: attempt decision token mismatch while "
                            f"waiting for NCCL unique ID (attempt {token!r})"
                        )
                    if decision.get("decision") == "abort":
                        raise StoreTimeoutError(
                            str(
                                decision.get("reason")
                                or "group attempt aborted before NCCL unique ID "
                                "publication"
                            )
                        )
                    if decision.get("decision") == "commit":
                        raise RuntimeError(
                            f"{op}: attempt {token!r} committed before this "
                            f"member prepared its NCCL unique ID; control "
                            f"channel inconsistency"
                        )
                time.sleep(min(0.005, max(0.0, local_deadline - time.monotonic())))
            remaining = local_deadline - time.monotonic()
            try:
                raw = store_get_bytes(
                    store, id_key, timeout=max(0.001, min(1.0, remaining))
                )
            except Exception as e:
                raise RuntimeError(
                    f"{op}: failed to read NCCL unique ID under store key "
                    f"{id_key!r} before joining attempt {token!r}: "
                    f"{type(e).__name__}: {e}"
                ) from e
            try:
                payload = encode_nccl_id(raw)
            except (TypeError, ValueError) as e:
                raise RuntimeError(
                    f"{op}: invalid NCCL unique ID payload under store key "
                    f"{id_key!r} before joining attempt {token!r}: {e}"
                ) from e
            payload_box["payload"] = payload

        token = session.run_attempt(
            "nccl",
            self._global_ranks,
            group_rank=self._rank,
            timeout=timeout_s,
            op=op,
            on_commit=_publish_unique_id if self._rank == 0 else None,
            on_before_join=_prepare_unique_id if self._rank != 0 else None,
        )
        payload = payload_box.get("payload")
        if payload is None:
            raise RuntimeError(
                f"{op}: no prepared NCCL unique ID is available after commit "
                f"(rank {self._rank}, attempt {token!r})"
            )
        self._adapter = _create_adapter(payload)

    # -- readiness / failure state ----------------------------------------
    def _check_ready(self, op: str) -> None:
        self._check_open(op)
        if self._failed:
            raise RuntimeError(
                f"{op}: process group {self.name!r} is unusable after an earlier "
                f"partial enqueue failure ({self._fail_reason}); destroy and recreate "
                f"the group"
            )
        if self._adapter is None:
            raise RuntimeError(
                f"{op}: process group {self.name!r} has no NCCL communicator"
            )

    def _mark_failed(self, op: str, reason: str, *, defer_abort: bool = False) -> None:
        if self._failed:
            return
        self._failed = True
        self._fail_reason = f"{op}: {reason}"
        adapter = self._adapter
        if adapter is None or not getattr(adapter, "supports_abort", False):
            return
        if not defer_abort:
            self._abort_communicator()
            return

        # ncclCommAbort can block on outstanding device work. The close
        # owner holds _op_lock, so no retry can race publication of the
        # worker. Its bound method keeps the group and CUDA resources alive.
        worker = threading.Thread(
            target=self._abort_communicator,
            name="xoscar-nccl-abort",
            daemon=True,
        )
        worker.start()
        self._abort_thread = worker

    def _abort_communicator(self) -> None:
        try:
            with self._device_context():
                self._adapter.abort()
        except Exception:  # noqa: BLE001 - best effort abort
            logger.exception("NCCL abort failed for group %r", self.name)

    def _wait_for_abort(self, deadline: Optional[float]) -> None:
        worker = self._abort_thread
        if worker is None:
            return
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        worker.join(remaining)
        if worker.is_alive():
            raise TimeoutError(
                f"close: NCCL abort still running for group {self.name!r}"
            )
        self._abort_thread = None

    @contextlib.contextmanager
    def _nccl_group(self, op: str):
        """groupStart/groupEnd context manager with exception safety.

        * ``groupEnd`` is called exactly once after a successful ``groupStart``.
        * If the body raises, ``groupEnd`` is still attempted once, the original
          exception is re-raised (a ``groupEnd`` failure is attached as a note),
          and the group is marked failed + aborted when possible.
        * If ``groupEnd`` fails on the success path the group is marked failed
          and the error is raised.
        """
        adapter = self._adapter
        if adapter is None or not getattr(adapter, "supports_group", False):
            yield
            return
        try:
            adapter.group_start()
        except BaseException as exc:
            self._mark_failed(op, f"groupStart failed: {exc!r}")
            raise
        try:
            yield
        except BaseException as body_exc:
            end_exc: Optional[BaseException] = None
            try:
                adapter.group_end()
            except BaseException as exc:  # noqa: BLE001 - reported via note/failure
                end_exc = exc
            reason = f"partial enqueue failure: {body_exc!r}"
            if end_exc is not None:
                reason += f"; groupEnd also failed: {end_exc!r}"
                try:
                    body_exc.add_note(
                        f"{op}: NCCL groupEnd also failed after an enqueue error: "
                        f"{type(end_exc).__name__}: {end_exc}"
                    )
                except Exception:  # pragma: no cover - exotic exception objects
                    pass
            self._mark_failed(op, reason)
            raise
        try:
            adapter.group_end()
        except BaseException as end_exc:
            self._mark_failed(op, f"groupEnd failed: {end_exc!r}")
            raise

    # -- stream / device helpers ------------------------------------------
    @contextlib.contextmanager
    def _device_context(self):
        """Make the group's CUDA device current for the duration of the block.

        Restores the previous device on exit.  All stream resolution,
        enqueueing, auxiliary copies, completion-event recording and close
        cleanup run inside this context (F04): ``Stream.null``/PTDS streams
        (``device_id == -1``) and events recorded on them depend on the
        current device.
        """
        cupy_mod = self._cupy
        if cupy_mod is None:
            try:
                cupy_mod = _resolve_cupy_module(self._cupy_module)
            except Exception:  # pragma: no cover - no CuPy / mock environments
                cupy_mod = None
        cuda = getattr(cupy_mod, "cuda", None) if cupy_mod is not None else None
        device_cls = getattr(cuda, "Device", None)
        if device_cls is None:
            yield
            return
        with device_cls(self._device_id):
            yield

    def _resolve_stream(self, stream: Any, op: str) -> Any:
        resolved = validate_stream(
            stream, op=op, backend="nccl", device_id=self._device_id
        )
        if resolved is None:
            cuda = getattr(self._cupy, "cuda", None)
            resolved = getattr(getattr(cuda, "Stream", None), "null", None)
            if resolved is None:
                raise RuntimeError(
                    f"{op}: CuPy Stream.null is unavailable; pass an explicit stream"
                )
        return resolved

    def _stream_ptr(self, stream: Any, op: str) -> int:
        ptr = getattr(stream, "ptr", None)
        if ptr is None:
            raise RuntimeError(
                f"{op}: resolved stream {stream!r} has no integer 'ptr' attribute"
            )
        return int(ptr)

    def _copy_async(
        self, dst_ptr: int, src_ptr: int, nbytes: int, stream: Any, op: str
    ) -> None:
        """Device-to-device copy on the selected stream (no host round trip).

        Wrapped in ``cupy.cuda.Device(self._device_id)`` so the auxiliary copy
        is always issued on the group device; the stream object itself is the
        one the caller selected (or ``Stream.null``).
        """
        cuda = getattr(self._cupy, "cuda", None)
        runtime = getattr(cuda, "runtime", None)
        memcpy = getattr(runtime, "memcpyAsync", None)
        if not callable(memcpy):
            raise RuntimeError(
                f"{op}: cupy.cuda.runtime.memcpyAsync is required for the local "
                f"self-slice copy on the selected stream"
            )
        kind = int(getattr(runtime, "memcpyDeviceToDevice", 3))
        stream_ptr = self._stream_ptr(stream, op)
        device_cls = getattr(cuda, "Device", None)
        if device_cls is not None:
            with device_cls(self._device_id):
                memcpy(int(dst_ptr), int(src_ptr), int(nbytes), kind, stream_ptr)
        else:
            memcpy(int(dst_ptr), int(src_ptr), int(nbytes), kind, stream_ptr)

    @staticmethod
    def _event_done(event: Any) -> bool:
        """Query completion of a CuPy-style event.

        CuPy 14.3 exposes ``Event.done`` (bool property); older CuPy exposed
        ``Event.query()``.  Both are supported; anything else is an error so
        close never silently falls back to an unbounded wait.
        """
        done = getattr(event, "done", None)
        if done is not None:
            try:
                return bool(done() if callable(done) else done)
            except Exception as e:
                raise RuntimeError(
                    f"CUDA event completion query (.done) failed: "
                    f"{type(e).__name__}: {e}"
                ) from e
        query = getattr(event, "query", None)
        if callable(query):
            try:
                return bool(query())
            except Exception as e:
                raise RuntimeError(
                    f"CUDA event completion query (.query()) failed: "
                    f"{type(e).__name__}: {e}"
                ) from e
        raise RuntimeError(
            "CUDA event exposes neither the CuPy 14 '.done' property nor '.query()'"
        )

    def _track_enqueue(self, stream: Any, op: str) -> None:
        """Record a completion event on ``stream`` after enqueueing ``op``.

        One event per stream is re-recorded at the current stream tail, so its
        completion covers every operation enqueued on that stream so far.
        Completed entries are pruned opportunistically, dropping the strong
        stream/event references instead of retaining every historical stream
        until close (F04).  The *user's* arrays still have to stay alive until
        the device work finishes; that responsibility is documented separately.
        """
        cuda = getattr(self._cupy, "cuda", None)
        event_cls = getattr(cuda, "Event", None)
        failure: Optional[BaseException] = None
        # R10: key by (stream identity, submitting host thread).  CuPy's
        # Stream.ptds is the shared per-thread default-stream Python object,
        # but each host thread has its own CUDA queue; a single event per
        # Python object would let a fast thread's re-record overwrite a slow
        # thread's outstanding completion.  Per-thread events cover every
        # distinct queue and are still pruned once completed.
        thread_token = getattr(self._thread_token_local, "token", None)
        if thread_token is None:
            thread_token = object()
            self._thread_token_local.token = thread_token
        stream_key = (id(stream), thread_token)
        with self._streams_lock:
            if event_cls is None:
                # Legacy/mock path without CUDA Event support: retain the
                # stream for a best-effort close.  close() refuses to do an
                # unbounded synchronize when a finite timeout was requested.
                # Keyed by the same (stream, per-thread token) identity so a
                # shared PTDS object used by two host threads is not merged.
                self._untracked_streams[stream_key] = stream
                return
            entry = self._pending_streams.get(stream_key)
            if entry is None or entry[0] is not stream:
                try:
                    event = event_cls()
                except Exception as e:
                    failure = RuntimeError(
                        f"{op}: failed to create a CUDA completion event after "
                        f"enqueueing (cannot track completion): "
                        f"{type(e).__name__}: {e}"
                    )
                    failure.__cause__ = e
                else:
                    entry = (stream, event)
                    self._pending_streams[stream_key] = entry
            if failure is None:
                assert entry is not None
                event = entry[1]
                try:
                    event.record(stream)
                except Exception as e:
                    self._pending_streams.pop(stream_key, None)
                    failure = RuntimeError(
                        f"{op}: failed to record a CUDA completion event on stream "
                        f"{getattr(stream, 'ptr', stream)!r} after enqueueing "
                        f"(cannot track completion): {type(e).__name__}: {e}"
                    )
                    failure.__cause__ = e
                else:
                    for sid, (_other_stream, other_event) in list(
                        self._pending_streams.items()
                    ):
                        if sid == stream_key:
                            continue
                        try:
                            if self._event_done(other_event):
                                self._pending_streams.pop(sid, None)
                        except Exception:
                            # Keep it for close() to surface; never treat an
                            # unknown completion state as "done".
                            pass
        if failure is not None:
            # The native enqueue has already happened but completion can no
            # longer be tracked.  There is no safe way to wait for it: mark the
            # group failed, abort when supported, drop the event references and
            # make close() skip the wait/destroy path (a later close() must
            # still be able to destroy the communicator).
            self._close_aborted = True
            try:
                self._mark_failed(op, str(failure))
            except Exception:  # noqa: BLE001 - preserve the original failure
                logger.exception("failed to mark NCCL group %r failed", self.name)
            self._clear_pending_streams()
            raise failure

    def _wait_pending_streams(self, deadline: Optional[float]) -> None:
        """Wait for recorded completion events with one shared deadline (F03).

        Raises ``TimeoutError`` when the deadline expires and ``RuntimeError``
        if an event query fails.  The caller marks the group failed and aborts
        it when supported; this method never falls back to an unbounded
        ``stream.synchronize()`` when ``deadline`` is not None.
        """
        if getattr(self, "_close_aborted", False):
            return
        with self._streams_lock:
            entries = list(self._pending_streams.items())
            untracked = list(self._untracked_streams.values())
        if untracked:
            if deadline is not None:
                raise TimeoutError(
                    f"close: cannot bound completion of {len(untracked)} "
                    f"untracked stream(s) for NCCL group {self.name!r}: no CUDA "
                    f"Event support is available (refusing unbounded synchronize)"
                )
            for stream in untracked:
                sync = getattr(stream, "synchronize", None)
                if callable(sync):
                    sync()
            with self._streams_lock:
                self._untracked_streams.clear()
        if not entries:
            return
        while True:
            pending = []
            for sid, (stream, event) in entries:
                done = self._event_done(event)
                if not done:
                    pending.append((sid, stream))
            if not pending:
                with self._streams_lock:
                    for sid, _ in entries:
                        self._pending_streams.pop(sid, None)
                return
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"close: {len(pending)} CUDA stream(s) of NCCL group "
                        f"{self.name!r} did not complete before the deadline"
                    )
                time.sleep(min(0.005, remaining))
            else:
                # Unbounded direct close (timeout=None): keep polling rather
                # than calling a blocking synchronize in the hot path.
                time.sleep(0.002)

    def _clear_pending_streams(self) -> None:
        """Drop completion-event and stream references (used after abort/close)."""
        with self._streams_lock:
            self._pending_streams.clear()
            self._untracked_streams.clear()

    def _use_native_alltoall(self) -> bool:
        if self._alltoall_mode == "native":
            return True
        if self._alltoall_mode == "grouped":
            return False
        return bool(getattr(self._adapter, "supports_native_alltoall", False))

    def _close_impl(self, timeout: Optional[float]) -> None:
        deadline: Optional[float] = None
        if timeout is not None:
            deadline = time.monotonic() + float(timeout)
        if deadline is None:
            acquired = self._op_lock.acquire()
        else:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                acquired = self._op_lock.acquire(timeout=remaining)
            else:
                acquired = self._op_lock.acquire(blocking=False)
        if not acquired:
            raise TimeoutError(
                f"close: timed out waiting for an in-flight NCCL operation on "
                f"group {self.name!r} to finish its enqueue path; the "
                f"communicator/stream events are left intact for retry"
            )
        try:
            self._close_impl_locked(timeout, deadline)
        finally:
            self._op_lock.release()

    def _close_impl_locked(
        self, timeout: Optional[float], deadline: Optional[float] = None
    ) -> None:
        """Bounded NCCL teardown (F02/F03/F04).

        One deadline covers every tracked stream and a standalone session.
        Completion is polled through CuPy 14 ``Event.done`` (or older
        ``query()``) inside the group device context; with a finite timeout
        there is **no** unbounded ``stream.synchronize()`` fallback.  On a
        drain timeout/query failure the group is marked failed and aborted
        when supported, remains in ``draining`` state with its communicator
        reference and stream events intact, and raises. A retry waits for
        abort to finish within its own budget before destroying the communicator.
        """
        errors: List[BaseException] = []
        if deadline is None and timeout is not None:
            deadline = time.monotonic() + float(timeout)
        self._wait_for_abort(deadline)
        with self._device_context():
            try:
                self._wait_pending_streams(deadline)
            except TimeoutError as e:
                self._mark_failed("close", str(e), defer_abort=True)
                self._close_aborted = True
                raise
            except BaseException as e:  # noqa: BLE001 - keep teardown explicit
                reason = f"stream synchronization failed: {type(e).__name__}: {e}"
                self._mark_failed("close", reason, defer_abort=True)
                self._close_aborted = True
                raise RuntimeError(
                    f"close: NCCL group {self.name!r} failed to synchronize its "
                    f"streams: {e}"
                ) from e
            adapter = self._adapter
            self._adapter = None
            self._clear_pending_streams()
            if adapter is not None:
                close = getattr(adapter, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException as e:  # noqa: BLE001
                        errors.append(e)
                        logger.exception(
                            "failed to destroy the NCCL communicator of group %r",
                            self.name,
                        )
        session = self._session
        if self._own_session and session is not None:
            remaining = None
            if deadline is not None:
                # Clamp an exhausted deadline to the supported 1 ms granularity
                # (self-review B1): a standalone session owns no registered
                # groups here and must still be releasable on retry.
                remaining = max(MIN_TIMEOUT_SECONDS, deadline - time.monotonic())
            try:
                session.close(remaining)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                logger.exception("failed to close standalone NCCL session")
            else:
                self._session = None
        else:
            self._session = None
        if errors:
            raise errors[0]

    # -- collectives -------------------------------------------------------
    @_nccl_on_device
    def reduce(
        self,
        send_buf: Any,
        recv_buf: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("reduce")
        validate_tag(tag, op="reduce", backend="nccl")
        send, recv, reduce_op, root = validate_reduce(
            send_buf,
            recv_buf,
            op=op,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "reduce")
        recv_ptr = recv.ptr if recv is not None else 0
        self._adapter.reduce(
            send.ptr,
            recv_ptr,
            send.size,
            send.dtype,
            reduce_op,
            root,
            self._stream_ptr(stream_obj, "reduce"),
        )
        self._track_enqueue(stream_obj, "reduce")

    @_nccl_on_device
    def allreduce(
        self,
        send_buf: Any,
        recv_buf: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        stream: Optional[Any] = None,
        *,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
    ):
        self._check_ready("allreduce")
        validate_tag(tag, op="allreduce", backend="nccl")
        send, recv, reduce_op, _algorithm = validate_allreduce(
            send_buf,
            recv_buf,
            op=op,
            algorithm=algorithm,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "allreduce")
        self._adapter.all_reduce(
            send.ptr,
            recv.ptr,
            send.size,
            send.dtype,
            reduce_op,
            self._stream_ptr(stream_obj, "allreduce"),
        )
        self._track_enqueue(stream_obj, "allreduce")

    @_nccl_on_device
    def gather(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("gather")
        validate_tag(tag, op="gather", backend="nccl")
        send, recv, root = validate_gather(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "gather")
        stream_ptr = self._stream_ptr(stream_obj, "gather")
        chunk_bytes = send.nbytes
        with self._nccl_group("gather"):
            if self._rank == root:
                assert recv is not None
                for peer in range(self._world_size):
                    dst = recv.ptr + peer * chunk_bytes
                    if peer == self._rank:
                        if chunk_bytes:
                            self._copy_async(
                                dst, send.ptr, chunk_bytes, stream_obj, "gather"
                            )
                    else:
                        self._adapter.recv(dst, send.size, send.dtype, peer, stream_ptr)
            else:
                self._adapter.send(send.ptr, send.size, send.dtype, root, stream_ptr)
        self._track_enqueue(stream_obj, "gather")

    @_nccl_on_device
    def allgather(
        self,
        send_buf: Any,
        recv_buf: Any,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("allgather")
        validate_tag(tag, op="allgather", backend="nccl")
        send, recv = validate_allgather(
            send_buf,
            recv_buf,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "allgather")
        self._adapter.all_gather(
            send.ptr,
            recv.ptr,
            send.size,
            send.dtype,
            self._stream_ptr(stream_obj, "allgather"),
        )
        self._track_enqueue(stream_obj, "allgather")

    @_nccl_on_device
    def scatter(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("scatter")
        validate_tag(tag, op="scatter", backend="nccl")
        plan, recv, root = validate_scatter(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        # Root plan is a tuple of P per-peer BufferInfos whose ptr is already the
        # peer's slice (list slices or block base + peer * chunk_bytes).
        if is_noop(recv, *(plan or ())):
            return
        stream_obj = self._resolve_stream(stream, "scatter")
        stream_ptr = self._stream_ptr(stream_obj, "scatter")
        chunk_bytes = recv.nbytes
        with self._nccl_group("scatter"):
            if self._rank == root:
                assert plan is not None
                for peer in range(self._world_size):
                    src = plan[peer].ptr
                    if peer == self._rank:
                        if chunk_bytes:
                            self._copy_async(
                                recv.ptr, src, chunk_bytes, stream_obj, "scatter"
                            )
                    else:
                        self._adapter.send(src, recv.size, recv.dtype, peer, stream_ptr)
            else:
                self._adapter.recv(recv.ptr, recv.size, recv.dtype, root, stream_ptr)
        self._track_enqueue(stream_obj, "scatter")

    @_nccl_on_device
    def reduce_scatter(
        self,
        send_buf: Any,
        recv_buf: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        stream: Optional[Any] = None,
        *,
        inplace: bool = False,
    ):
        self._check_ready("reduce_scatter")
        send, recv, counts, reduce_op = validate_reduce_scatter(
            send_buf,
            recv_buf,
            recv_elems,
            op=op,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            inplace=inplace,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        # validate_reduce_scatter(backend="nccl") guarantees all P counts are
        # equal, send.size == P * count and recv.size == count.
        count = counts[self._rank]
        stream_obj = self._resolve_stream(stream, "reduce_scatter")
        self._adapter.reduce_scatter(
            send.ptr,
            recv.ptr,
            count,
            send.dtype,
            reduce_op,
            self._stream_ptr(stream_obj, "reduce_scatter"),
        )
        self._track_enqueue(stream_obj, "reduce_scatter")

    @_nccl_on_device
    def alltoall(
        self,
        send_buf: Any,
        recv_buf: Any,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
        mode: Optional[str] = None,
    ):
        self._check_ready("alltoall")
        validate_tag(tag, op="alltoall", backend="nccl")
        send, recv = validate_alltoall(
            send_buf,
            recv_buf,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "alltoall")
        stream_ptr = self._stream_ptr(stream_obj, "alltoall")
        chunk = send.size // self._world_size
        chunk_bytes = chunk * send.dtype.itemsize

        use_native = self._use_native_alltoall()
        if mode is not None:
            mode_value = self._resolve_alltoall_mode(mode)
            if mode_value == "native":
                use_native = True
            elif mode_value == "grouped":
                use_native = False
        if use_native:
            if not getattr(self._adapter, "supports_native_alltoall", False):
                raise NotImplementedError(
                    "alltoall: native NCCL alltoall is not exposed by this "
                    "CuPy/NCCL binding; use mode='grouped' or 'auto'"
                )
            self._adapter.all_to_all(send.ptr, recv.ptr, chunk, send.dtype, stream_ptr)
            self._track_enqueue(stream_obj, "alltoall")
            return

        with self._nccl_group("alltoall"):
            # All sends first, then all receives (canonical NCCL grouped p2p
            # pattern; self slice copied directly on the selected stream).
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                self._adapter.send(
                    send.ptr + peer * chunk_bytes,
                    chunk,
                    send.dtype,
                    peer,
                    stream_ptr,
                )
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                self._adapter.recv(
                    recv.ptr + peer * chunk_bytes,
                    chunk,
                    send.dtype,
                    peer,
                    stream_ptr,
                )
            if chunk_bytes:
                self._copy_async(
                    recv.ptr + self._rank * chunk_bytes,
                    send.ptr + self._rank * chunk_bytes,
                    chunk_bytes,
                    stream_obj,
                    "alltoall",
                )
        self._track_enqueue(stream_obj, "alltoall")

    @_nccl_on_device
    def broadcast(
        self,
        send_buf: Any,
        recv_buf: Any,
        root: Optional[int] = 0,
        stream: Optional[Any] = None,
        *,
        tag: Optional[int] = 0,
    ):
        self._check_ready("broadcast")
        validate_tag(tag, op="broadcast", backend="nccl")
        send, recv, root = validate_broadcast(
            send_buf,
            recv_buf,
            root=root,
            backend="nccl",
            rank=self._rank,
            world_size=self._world_size,
            device_id=self._device_id,
        )
        if is_noop(send, recv):
            return
        stream_obj = self._resolve_stream(stream, "broadcast")
        # Single communicator call with separate send/recv pointers.  Root sends
        # from its real send buffer (or recv buffer when send_data is None);
        # non-root passes a valid recv pointer.  No content comparison, no copy,
        # so bit patterns (including -0.0/NaN) are preserved exactly.
        recv_ptr = recv.ptr
        send_ptr = send.ptr if send is not None else recv_ptr
        self._adapter.broadcast(
            send_ptr,
            recv_ptr,
            recv.size,
            recv.dtype,
            root,
            self._stream_ptr(stream_obj, "broadcast"),
        )
        self._track_enqueue(stream_obj, "broadcast")


__all__ = [
    "NCCL_ALLTOALL_MODE_ENV_KEY",
    "ProcessGroup",
    "ProcessGroupGloo",
    "ProcessGroupNCCL",
]
