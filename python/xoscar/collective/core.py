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
"""Public asynchronous collective communication API.

Capability matrix (T17d)
------------------------
Two backends are available:

``gloo`` (default, synchronous, CPU)
    Accepts NumPy arrays and raw bytes-like buffers (``bytes``, ``bytearray``,
    ``memoryview``; treated as 1-D ``uint8``) on the host.  Supports all nine
    dtypes ``int8, uint8, int32, uint32, int64, uint64, float16, float32,
    float64`` and the reduce operations ``SUM, PRODUCT, MIN, MAX`` for every
    dtype plus ``BAND, BOR, BXOR`` for integer dtypes.  All eight operators
    work with equal-sized buffers; ``scatter`` takes a list of one buffer per
    rank; ``reduce_scatter`` accepts unequal per-rank counts; ``alltoall``
    splits flat contiguous buffers into ``group_size`` equal chunks.  The
    low-level ``ProcessGroupGloo.allgatherv`` helper adds unequal counts.
    ``reduce_scatter`` is only available on Linux (Gloo's uv transport on
    other platforms does not implement it).

``nccl`` (CUDA)
    Accepts only CuPy device arrays on the group device (no host buffers, no
    implicit host<->device copies).  Supports the same nine dtypes and only
    ``SUM, PRODUCT, MIN, MAX``.  ``reduce_scatter`` requires equal counts on
    every rank (``counts=[n]*group_size`` with ``send.size == group_size*n``
    and ``recv.size == n``); unequal counts are rejected before enqueueing.
    ``scatter`` accepts a list of per-rank buffers or one C-contiguous device
    block with ``shape[0] == group_size``.  ``inplace=True`` reduce_scatter is
    not supported.  NCCL works on Linux with CuPy + NCCL; there is no native
    NCCL backend on Windows.

For both backends: buffers must be C-contiguous, use the native byte order
and one of the nine dtypes above.  Complex, bool, float128, bfloat16 and
other dtypes raise ``TypeError``; strided/transposed views, non-native byte
order, read-only outputs, wrong sizes/dtypes/roots/counts and unsupported
overlaps are rejected with ``TypeError``/``ValueError`` before any native
call.  A normal contiguous call is zero-copy.

Argument applicability across backends:

* ``root`` is always a **group-local** rank (``0 <= root < group_size``), not
  a global rank.
* ``group_name`` defaults to ``"default"``; ``None`` is normalized to
  ``"default"``.  Groups are created with :func:`new_group`.
* ``tag`` is Gloo-only (uint32, default 0).  NCCL ignores tags; pass 0 or
  ``None`` with NCCL, a nonzero tag raises ``ValueError``.
* ``stream`` is NCCL-only.  ``None`` means the null stream.  Passing a
  non-None stream to Gloo raises ``ValueError`` (Gloo is synchronous).
* ``algorithm`` is keyword-only on :func:`allreduce`; ``inplace`` is
  keyword-only on :func:`reduce_scatter` (Gloo only).

Completion and matching:

With Gloo, ``await`` returns once the blocking collective has completed.
Cancellation skips queued work. Once the operation starts, cancellation waits
for Gloo to release the buffers before raising ``CancelledError``. Consequently
``asyncio.wait_for`` may exceed its timeout while waiting for peers.
With NCCL, ``await`` returns once the operation has been enqueued on the
selected stream; it is not a device synchronization, so synchronize the
stream (or wait on an event) before reading results from the host.  Every
rank in the group must call the same collective with matching metadata
(group, operation, dtype, sizes, counts, root).  Local validation cannot
detect that another rank passed different metadata: a mismatch may leave
peers waiting.  Use timeouts and clean up the group on failure.  A call whose
buffers are all zero-length is validated and returns as a local no-op without
a native call; all ranks must agree on passing zero-length buffers.

See the public API docstrings in this module for the capability matrix and
usage notes.
"""
import asyncio
import functools
import logging
import numbers
import os
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .. import Actor, actor_ref, no_lock
from ..context import get_context
from ..core import LocalActorRef
from ..errors import ActorNotExist
from .common import (
    COLLECTIVE_DEVICE_ID_ENV_KEY,
    INVOKE_ERROR_MESSAGE,
    RANK_ADDRESS_ENV_KEY,
    AllReduceAlgorithm,
    CollectiveReduceOp,
)
from .process_group import ProcessGroup, ProcessGroupGloo
from .session import (
    MIN_TIMEOUT_SECONDS,
    CollectiveSession,
    resolve_master_address,
    resolve_timeout,
)
from .utils import (
    get_rank_address_via_env,
    normalize_group_name,
    validate_algorithm,
    validate_inplace,
    validate_stream,
    validate_tag,
)

logger = logging.getLogger(__name__)

_MISSING = object()


# ---------------------------------------------------------------------------
# T18: public-entry dedup + bounded local-only RankActor reference cache
# ---------------------------------------------------------------------------
# ``_get_rank_actor_ref`` performs the single env read + actor_ref lookup shared
# by every public collective.  On the realistic local path (public API called
# in the process that hosts the RankActor: ``COLLECTIVE_RANK_ADDRESS`` is only
# set there) each fresh ``LocalActorRef`` plus its first ``__getattr__`` method
# lookup costs more than the lookup itself.  A small bounded cache keyed by
# (pid, event loop, context, address, session generation) removes that
# per-call allocation.  The cache is only consulted while this process holds a
# live generation token registered by ``RankActor._initialize`` /
# ``reinitialize``; monkeypatched ``actor_ref`` tests and remote (RPC) refs
# bypass it.  See notes/evidence-async.md for measurements.
_RANK_ACTOR_UID = "RankActor"
_ACTOR_REF_CACHE_MAX = 8


class _ActorRefCacheEntry:
    __slots__ = ("pid", "loop", "context", "address", "generation", "ref")

    def __init__(self, pid, loop, context, address, generation, ref):
        self.pid = pid
        self.loop = loop
        self.context = context
        self.address = address
        self.generation = generation
        self.ref = ref


_actor_ref_cache_lock = threading.Lock()
# insertion id -> entry (OrderedDict used as a bounded LRU)
_actor_ref_cache: "OrderedDict[int, _ActorRefCacheEntry]" = OrderedDict()
_actor_ref_cache_seq = 0
# address -> opaque session generation token for a live local RankActor
_rank_actor_generations: Dict[str, object] = {}


def _register_rank_actor_generation(address: Optional[str]) -> Optional[object]:
    """Mark ``address`` as hosting a live local RankActor (new session)."""
    if not isinstance(address, str) or not address:
        return None
    token = object()
    with _actor_ref_cache_lock:
        _rank_actor_generations[address] = token
        # Entries from a previous session at this address can never match again.
        for key in [k for k, e in _actor_ref_cache.items() if e.address == address]:
            _actor_ref_cache.pop(key, None)
    return token


def _invalidate_rank_actor_ref_cache(address: Optional[str] = None) -> None:
    """Forget cached RankActor refs (one address, or all) and its generation.

    Called by ``RankActor._initialize`` (before building a new session) and by
    ``_full_teardown`` (destroy_process_group full teardown / actor destroy),
    so a destroyed or replaced actor can never be served from the cache.
    """
    with _actor_ref_cache_lock:
        if address is None:
            _actor_ref_cache.clear()
            _rank_actor_generations.clear()
            return
        _rank_actor_generations.pop(address, None)
        for key in [k for k, e in _actor_ref_cache.items() if e.address == address]:
            _actor_ref_cache.pop(key, None)


def _purge_stale_actor_ref_cache_locked(pid: int) -> None:
    """Drop entries that can never be valid again (other pid / closed loop)."""
    for key in [
        k for k, e in _actor_ref_cache.items() if e.pid != pid or e.loop.is_closed()
    ]:
        _actor_ref_cache.pop(key, None)


def _cache_lookup_rank_actor_ref(loop, context, address, generation):
    pid = os.getpid()
    with _actor_ref_cache_lock:
        # Avoid a separate stale-entry scan on the common single-loop path.
        if len(_actor_ref_cache) > 1:
            _purge_stale_actor_ref_cache_locked(pid)
        for key in reversed(_actor_ref_cache):
            entry = _actor_ref_cache[key]
            if entry.pid != pid or entry.loop.is_closed():
                _actor_ref_cache.pop(key)
                return None
            if (
                entry.loop is loop
                and entry.context is context
                and entry.address == address
                and entry.generation is generation
            ):
                _actor_ref_cache.move_to_end(key)
                return entry.ref
        return None


def _cache_store_rank_actor_ref(loop, context, address, generation, ref) -> None:
    global _actor_ref_cache_seq
    pid = os.getpid()
    with _actor_ref_cache_lock:
        if _rank_actor_generations.get(address) is not generation:
            # A teardown/reinit raced with the lookup: never cache a ref for a
            # session that is no longer current.
            return
        _purge_stale_actor_ref_cache_locked(pid)
        for key in [
            k
            for k, e in _actor_ref_cache.items()
            if e.pid == pid
            and e.loop is loop
            and e.context is context
            and e.address == address
            and e.generation is generation
        ]:
            _actor_ref_cache.pop(key, None)
        _actor_ref_cache_seq += 1
        _actor_ref_cache[_actor_ref_cache_seq] = _ActorRefCacheEntry(
            pid, loop, context, address, generation, ref
        )
        while len(_actor_ref_cache) > _ACTOR_REF_CACHE_MAX:
            _actor_ref_cache.popitem(last=False)


async def _get_rank_actor_ref():
    """Return this process's local RankActor reference (T18 entry helper).

    One ``COLLECTIVE_RANK_ADDRESS`` env read + one ``actor_ref`` lookup, shared
    by every public collective.  On the local path the ``LocalActorRef`` is
    cached (bounded, local-only); when no live local generation token is
    registered (monkeypatched tests, remote callers, after full teardown) the
    lookup is performed directly with no cache involvement.
    """
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    generation = _rank_actor_generations.get(address)
    if generation is None:
        return await actor_ref(address=address, uid=_RANK_ACTOR_UID)
    loop = asyncio.get_running_loop()
    context = get_context()
    cached = _cache_lookup_rank_actor_ref(loop, context, address, generation)
    if cached is not None:
        return cached
    ref = await actor_ref(address=address, uid=_RANK_ACTOR_UID)
    # Cache only local references: an RPC ActorRef may be invalidated in another
    # process without this process noticing (no cross-process invalidation).
    if isinstance(ref, LocalActorRef):
        _cache_store_rank_actor_ref(loop, context, address, generation, ref)
    return ref


_INIT_EXECUTOR: Optional[ThreadPoolExecutor] = None
_INIT_EXECUTOR_LOCK = threading.Lock()


def _get_init_executor() -> ThreadPoolExecutor:
    """One shared, bounded init-worker thread per process (F02/F15).

    Using the asyncio default ThreadPoolExecutor for the rapid sequence of
    init/new_group/teardown offloads can make that pool grow (it spawns a new
    thread if the previous worker has not marked itself idle yet), which shows
    up as unbounded thread/handle growth across init-destroy cycles.  A single
    dedicated worker serializes blocking rendezvous work and keeps the
    thread/handle count bounded and stable; it is process-wide (not per
    session), lazy, and reused for the process lifetime.
    """
    global _INIT_EXECUTOR
    with _INIT_EXECUTOR_LOCK:
        if _INIT_EXECUTOR is None:
            _INIT_EXECUTOR = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="xoscar-collective-init"
            )
        return _INIT_EXECUTOR


async def _to_thread(fn, *args, **kwargs):
    """Offload a blocking call and await it even if the task is cancelled.

    Used for the blocking store rendezvous / full-mesh handshake of init,
    reinitialize and new_group (C++ releases the GIL for native stores).  If the
    awaiting task is cancelled while the thread still runs, wait for the thread
    to finish before propagating ``CancelledError`` so the caller's rollback
    runs after the session/group has actually been built or failed (plain
    ``asyncio.to_thread`` cannot be interrupted and would leave the thread
    racing the rollback).
    """
    task = asyncio.get_running_loop().run_in_executor(
        _get_init_executor(), functools.partial(fn, *args, **kwargs)
    )
    result, exc, cancelled = await _await_task_even_if_cancelled(task)
    if cancelled:
        raise asyncio.CancelledError() from exc
    if exc is not None:
        raise exc
    return result


async def _await_task_even_if_cancelled(task: Any) -> Any:
    """Wait for an already-started asyncio task despite repeated cancellation.

    Returns ``(result, exception, was_cancelled)``.  Cancelling the caller
    (possibly more than once) never abandons the task: the caller needs its
    actual outcome to decide whether actor state must be finalized (success),
    kept for a retry (failure/timeout), or left untouched.  R07.
    """
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:  # noqa: BLE001 - inspected via task.exception()
            break
    if task.cancelled():
        return None, asyncio.CancelledError(), cancelled
    exc = task.exception()
    if exc is not None:
        return None, exc, cancelled
    return task.result(), None, cancelled


async def _await_dispatch_step(
    operation: Any, deadline: float, action: str, *, lock: Optional[asyncio.Lock] = None
) -> Any:
    """Bound a lookup or lock acquisition without losing caller cancellation."""
    # On Python 3.11 wait_for can return the child's result instead of
    # propagating cancellation when both become ready in one loop turn.
    task = asyncio.ensure_future(operation)
    try:
        done, _ = await asyncio.wait(
            {task}, timeout=max(0.0, deadline - time.monotonic())
        )
        if not done or time.monotonic() >= deadline:
            raise TimeoutError(f"collective teardown timed out {action} RankActor")
    except BaseException:
        task.cancel()
        result, _, _ = await _await_task_even_if_cancelled(task)
        # A completed acquisition already owns the lock, even if the caller
        # was cancelled before it could observe the result.
        if lock is not None and result:
            lock.release()
        raise
    return task.result()


async def _run_teardown(deadline: float, fn: Any, *args: Any) -> Any:
    """Use the same deadline for actor dispatch, worker queueing and close."""

    def invoke():
        remaining = deadline - time.monotonic()
        # The worker may win the dequeue race before the loop's timer fires.
        if remaining <= 0:
            raise TimeoutError("collective teardown deadline expired in the queue")
        # Session timeouts have millisecond granularity. Round up only a
        # positive sub-millisecond remainder, never an expired request.
        return fn(*args, timeout=max(MIN_TIMEOUT_SECONDS, remaining))

    work = _get_init_executor().submit(invoke)

    async def wait_for_worker():
        future = asyncio.wrap_future(work)
        done, _ = await asyncio.wait(
            {future}, timeout=max(0.0, deadline - time.monotonic())
        )
        # Cancel only work that has not started. Once running, its actual
        # outcome determines whether to release resources or keep them for retry.
        if not done and work.cancel():
            raise TimeoutError("collective teardown deadline expired in the queue")
        return await future

    return await _await_task_even_if_cancelled(asyncio.create_task(wait_for_worker()))


# ---------------------------------------------------------------------------
# Argument helpers
# ---------------------------------------------------------------------------
def _validate_rank_world(rank: Any, world_size: Any, *, op: str):
    if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'world_size' must be an int >= 1; got "
            f"{type(world_size).__name__} ({world_size!r})"
        )
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"{op}: argument 'world_size' must be >= 1; got {world_size}")
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'rank' must be an int in [0, {world_size}); got "
            f"{type(rank).__name__} ({rank!r})"
        )
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(
            f"{op}: argument 'rank' must be in [0, {world_size}); got {rank}"
        )
    return rank, world_size


def _validate_backend(backend: Any, *, op: str) -> str:
    if not isinstance(backend, str):
        raise TypeError(
            f"{op}: argument 'backend' must be a str ('gloo' or 'nccl'); got "
            f"{type(backend).__name__} ({backend!r})"
        )
    if backend not in ("gloo", "nccl"):
        raise NotImplementedError(
            f"{op}: unsupported backend {backend!r}; supported backends: 'gloo', 'nccl'"
        )
    return backend


def _resolve_device_id(backend: str, device_id: Any, *, op: str) -> Optional[int]:
    env_device_id = os.environ.get(COLLECTIVE_DEVICE_ID_ENV_KEY, None)
    if device_id is None and backend == "nccl" and env_device_id is not None:
        try:
            device_id = int(env_device_id)
        except (TypeError, ValueError):
            raise ValueError(
                f"{op}: environment variable {COLLECTIVE_DEVICE_ID_ENV_KEY} must be "
                f"a non-negative int; got {env_device_id!r}"
            ) from None
    if device_id is None:
        if backend == "nccl":
            raise ValueError(
                f"{op}: argument 'device_id' must be set (>= 0) when using the nccl "
                f"backend, or set {COLLECTIVE_DEVICE_ID_ENV_KEY} in the environment"
            )
        return None
    if isinstance(device_id, bool) or not isinstance(device_id, numbers.Integral):
        raise TypeError(
            f"{op}: argument 'device_id' must be None or a non-negative int; got "
            f"{type(device_id).__name__} ({device_id!r})"
        )
    device_id = int(device_id)
    if device_id < 0:
        raise ValueError(f"{op}: argument 'device_id' must be >= 0; got {device_id}")
    return device_id


def _validate_timeout_options(timeout: Any, pg_options: Any, *, op: str) -> None:
    # Validate eagerly so bad values fail before any actor/store work.
    resolve_timeout(timeout, pg_options, op=op)


def _check_nccl_available(op: str) -> None:
    """Fail early (before creating store/actor) when CuPy/NCCL is unusable."""
    try:
        from .backend.nccl_backend import _resolve_cupy_module, _resolve_nccl_module

        _resolve_nccl_module(_resolve_cupy_module(None))
    except Exception as e:
        raise RuntimeError(
            f"{op}: the nccl backend is unavailable in this environment: {e}"
        ) from e


class RankActor(Actor):
    _device_id: Optional[int]

    def _create_lock(self):
        # Retain the lock used by both local and RPC dispatch so teardown
        # can bound acquisition without changing other methods' locking.
        self._dispatch_lock = super()._create_lock()
        return self._dispatch_lock

    def __init__(
        self,
        rank: int,
        world: int,
        backend: str = "gloo",
        device_id: Optional[int] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        timeout: Optional[float] = None,
    ) -> None:
        _validate_rank_world(rank, world, op="RankActor")
        _validate_backend(backend, op="RankActor")
        if device_id is not None:
            if isinstance(device_id, bool) or not isinstance(
                device_id, numbers.Integral
            ):
                raise TypeError(
                    f"RankActor: argument 'device_id' must be None or a non-negative "
                    f"int; got {type(device_id).__name__} ({device_id!r})"
                )
            if int(device_id) < 0:
                raise ValueError(
                    f"RankActor: argument 'device_id' must be >= 0; got {device_id}"
                )
        _validate_timeout_options(timeout, pg_options, op="RankActor")
        self._rank = int(rank)
        self._device_id = None if device_id is None else int(device_id)  # type: ignore[arg-type,call-overload]
        self._world = int(world)
        self._backend = backend
        self.name_to_pg: Dict[str, Dict[str, "ProcessGroup"]] = defaultdict(dict)
        self._pg_options = pg_options
        self._timeout = timeout
        self._session: Optional[CollectiveSession] = None
        self._initializing = False
        self._destroying = False
        self._initialized = False

    @classmethod
    def default_uid(cls):
        return "RankActor"

    # -- lifecycle ---------------------------------------------------------
    def _get_ip(self) -> str:
        return self.address.rsplit(":", 1)[0]

    def _normalize_runtime_args(self) -> None:
        self._rank, self._world = _validate_rank_world(
            self._rank, self._world, op="RankActor"
        )
        self._backend = _validate_backend(self._backend, op="RankActor")
        _validate_timeout_options(self._timeout, self._pg_options, op="RankActor")
        self._device_id = _resolve_device_id(
            self._backend, self._device_id, op="RankActor"
        )
        if self._backend == "nccl":
            _check_nccl_available("RankActor")

    def _build_session(self) -> CollectiveSession:
        master_ip, master_port = resolve_master_address(
            self._pg_options, op="init_process_group"
        )
        timeout_s = resolve_timeout(
            self._timeout, self._pg_options, op="init_process_group"
        )
        return CollectiveSession(
            master_ip=master_ip,
            master_port=master_port,
            rank=self._rank,
            world_size=self._world,
            backend=self._backend,
            device_id=self._device_id,
            local_ip=self._get_ip(),
            timeout=timeout_s,
            pg_options=self._pg_options,
        )

    def _ensure_device_context(self) -> None:
        """Re-apply the CUDA device on the actor loop thread after offloaded init.

        Blocking NCCL session/communicator creation runs in a worker thread with
        its own CUDA device context; CuPy's current device is thread-local, so
        the event-loop thread is restored to the group's device afterwards.
        """
        if self._backend != "nccl" or self._device_id is None:
            return
        try:
            from .backend.nccl_backend import _resolve_cupy_module

            cupy_mod = _resolve_cupy_module(None)
            cuda = getattr(cupy_mod, "cuda", None)
            device_cls = getattr(cuda, "Device", None)
            if device_cls is not None:
                device_cls(self._device_id).use()
        except Exception:  # pragma: no cover - mock / no-GPU environments
            logger.debug(
                "could not re-apply the CUDA device on the actor loop thread",
                exc_info=True,
            )

    async def _initialize(self) -> None:
        self._normalize_runtime_args()

        address = getattr(self, "address", None)
        if isinstance(address, str):
            # A cached ref from a previous session at this address is stale.
            _invalidate_rank_actor_ref_cache(address)

        written = self.address
        previous = os.environ.get(RANK_ADDRESS_ENV_KEY, None)
        os.environ[RANK_ADDRESS_ENV_KEY] = written
        session: Optional[CollectiveSession] = None
        try:
            # T11: TCPStore rendezvous + connectFullMesh block (peers may still
            # be starting).  Run them on a thread; C++ releases the GIL for the
            # native store/full-mesh calls, so the actor event loop stays
            # responsive while waiting.
            build = asyncio.get_running_loop().run_in_executor(
                _get_init_executor(), self._build_session
            )
            # Keep a successfully constructed session even when cancelled:
            # rollback must close its store before releasing the init claim.
            session, exc, cancelled = await _await_task_even_if_cancelled(build)
            if session is not None:
                session.track_env(RANK_ADDRESS_ENV_KEY, written, previous)
            if cancelled:
                raise asyncio.CancelledError() from exc
            if exc is not None:
                raise exc
            assert session is not None
            default_pg = await _to_thread(
                session.create_default_group, pg_options=self._pg_options
            )
            groups: Dict[str, Dict[str, ProcessGroup]] = defaultdict(dict)
            groups[self._backend]["default"] = default_pg
            if isinstance(address, str):
                _register_rank_actor_generation(address)
            self._ensure_device_context()
        except BaseException:
            # Roll back partial initialization: close session/store, restore env,
            # leave the actor uninitialized so a retry can succeed.
            if session is not None:
                try:
                    await _to_thread(session.close)
                except Exception:  # pragma: no cover - best effort
                    logger.exception("failed to roll back collective session")
                finally:
                    session.restore_env()
            else:
                if os.environ.get(RANK_ADDRESS_ENV_KEY) == written:
                    if previous is _MISSING or previous is None:
                        os.environ.pop(RANK_ADDRESS_ENV_KEY, None)
                    else:
                        os.environ[RANK_ADDRESS_ENV_KEY] = previous
            raise

        # Publish only the completed attempt. Rollback above owns only its
        # local session and never clears a previously published group.
        self._session = session
        self.name_to_pg = groups
        self._initialized = True

    async def __post_create__(self):
        await self.reinitialize(
            self._rank,
            self._world,
            self._backend,
            self._device_id,
            self._pg_options,
            self._timeout,
        )

    def _check_lifecycle_idle(self) -> None:
        if self._initializing:
            raise RuntimeError(f"RankActor at {self.address} is already initializing")
        if self._destroying:
            raise RuntimeError(f"RankActor at {self.address} is being destroyed")

    async def __pre_destroy__(self):
        # A pending __post_create__ has no published session yet. Letting
        # destroy succeed would remove the actor before creation completes.
        self._check_lifecycle_idle()
        # Concurrent destroy_process_group() can clear _session while this
        # hook awaits close. Keep the claim through removal by the pool.
        self._destroying = True
        try:
            await self._full_teardown()
        except BaseException:
            # A failed or cancelled hook leaves the actor registered.
            self._destroying = False
            raise

    async def reinitialize(
        self,
        rank: int,
        world: int,
        backend: str = "gloo",
        device_id: Optional[int] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
        timeout: Optional[float] = None,
    ):
        """Initialize a new or fully torn down actor."""
        # actor_ref can already find us while __post_create__ awaits the
        # worker. Claim the attempt before changing any configuration.
        self._check_lifecycle_idle()
        if self._initialized or self._session is not None:
            raise RuntimeError(
                f"RankActor at {getattr(self, 'address', '?')} is already "
                f"initialized; call destroy_process_group() before initializing again"
            )
        self._initializing = True
        try:
            self._rank = rank
            self._world = world
            self._backend = backend
            self._device_id = device_id
            self._pg_options = pg_options
            self._timeout = timeout
            await self._initialize()
        finally:
            self._initializing = False

    def _finalize_full_teardown(self, session: CollectiveSession) -> None:
        """Clear actor state after ``session.close()`` fully succeeded."""
        # Only the first of two overlapping closes owns this session's cache.
        if self._session is not session:
            return
        address = getattr(self, "address", None)
        # T18: invalidate the entry cache and session generation token before
        # releasing the session, so no caller can keep using a cached reference
        # to a destroyed/replaced RankActor.
        _invalidate_rank_actor_ref_cache(
            address if isinstance(address, str) and address else None
        )
        self._session = None
        self._initialized = False
        self.name_to_pg = defaultdict(dict)

    async def _full_teardown(
        self, timeout: Optional[float] = None, *, deadline: Optional[float] = None
    ) -> None:
        """Drain/close the session off the actor event loop (F02).

        On a close timeout the session (and its draining groups/store/env
        bookkeeping) is deliberately kept on the actor so a later
        ``destroy_process_group()`` can retry; only a fully successful close
        clears the session reference.

        R07: cancellation of the awaiting actor method never abandons the
        already-started close thread.  We wait for its actual outcome:
        * background close succeeded -> finalize actor state/cache/groups even
          though cancellation is then propagated;
        * close failed / still needs retry -> keep the session references
          untouched so a later retry (or reinitialize after a successful
          retry) sees the true state; propagate CancelledError with the
          failure as its cause.
        """
        session = self._session
        if session is None:
            return
        if deadline is None:
            deadline = time.monotonic() + (
                session.timeout
                if timeout is None
                else resolve_timeout(timeout, op="destroy_process_group")
            )
        _result, exc, cancelled = await _run_teardown(deadline, session.close)
        if exc is not None:
            if cancelled:
                logger.error(
                    "collective session close failed while the destroy call was "
                    "cancelled; session state kept for retry: %r",
                    exc,
                )
                raise asyncio.CancelledError() from exc
            raise exc
        self._finalize_full_teardown(session)
        if cancelled:
            raise asyncio.CancelledError()

    def _require_session(self, op: str) -> CollectiveSession:
        if not self._initialized or self._session is None:
            raise RuntimeError(
                f"{op}: RankActor at {getattr(self, 'address', '?')} is not "
                f"initialized; call init_process_group() first"
            )
        return self._session

    # -- introspection -----------------------------------------------------
    def process_group(self, pg_name: str) -> ProcessGroup:
        name = normalize_group_name(pg_name, op="process_group")
        session = self._require_session("process_group")
        return session.get(name)

    def rank(self) -> int:
        return self._rank

    def world(self) -> int:
        return self._world

    def device_id(self):
        return self._device_id

    def backend(self) -> str:
        return self._backend

    def is_initialized(self) -> bool:
        return self._initialized

    def group_names(self) -> List[str]:
        session = self._session
        if session is None:
            return []
        return list(session.group_names())

    def session_nonce(self) -> Optional[str]:
        session = self._session
        return session.nonce if session is not None else None

    def group_info(self, pg_name: str = "default") -> Dict[str, Any]:
        """Introspection helper: plain-dict description of a live process group."""
        pg = self.process_group(pg_name)
        return {
            "name": pg.name,
            "type": type(pg).__name__,
            "rank": pg.rank,
            "world_size": pg.world_size,
            "group_size": pg.group_size,
            "global_ranks": list(pg.global_ranks),
            "generation": pg.generation,
            "closed": pg.closed,
        }

    # -- group management --------------------------------------------------
    def _normalize_group_ranks(self, ranks: Any) -> List[int]:
        world = self._world
        if ranks is None:
            # Backwards-compatible with the documented "None means all ranks".
            return list(range(world))
        if isinstance(ranks, (str, bytes, bytearray, memoryview)):
            raise TypeError(
                f"new_group: argument 'ranks' must be a sequence of global ranks "
                f"in [0, {world}); got {type(ranks).__name__} ({ranks!r})"
            )
        try:
            items = list(ranks)
        except TypeError:
            raise TypeError(
                f"new_group: argument 'ranks' must be a sequence of global ranks "
                f"in [0, {world}); got {type(ranks).__name__} ({ranks!r})"
            ) from None
        if not items:
            raise ValueError(
                f"new_group: argument 'ranks' must contain at least one global "
                f"rank in [0, {world}); got an empty sequence"
            )
        if len(items) > world:
            raise ValueError(
                f"new_group: argument 'ranks' cannot contain more ranks than "
                f"world_size = {world}; got {len(items)} ranks ({items!r})"
            )
        result: List[int] = []
        seen = set()
        for i, r in enumerate(items):
            if isinstance(r, bool) or not isinstance(r, numbers.Integral):
                raise TypeError(
                    f"new_group: argument 'ranks[{i}]' must be an int in [0, {world}); "
                    f"got {type(r).__name__} ({r!r})"
                )
            r = int(r)
            if not 0 <= r < world:
                raise ValueError(
                    f"new_group: argument 'ranks[{i}]' = {r} is illegal; expected a "
                    f"global rank in [0, {world})"
                )
            if r in seen:
                raise ValueError(
                    f"new_group: argument 'ranks' contains duplicate rank {r}; "
                    f"got {items!r}"
                )
            seen.add(r)
            result.append(r)
        return result

    def _new_group_blocking(
        self,
        session: CollectiveSession,
        global_ranks: List[int],
        pg_options: Optional[ProcessGroup.Options],
    ) -> Optional[str]:
        """Blocking part of new_group (store keys + connectFullMesh); runs on a thread."""
        if len(global_ranks) == self._world:
            # All ranks: reuse the default group.
            default_pg = session.create_default_group(pg_options=self._pg_options)
            self.name_to_pg[self._backend]["default"] = default_pg
            return "default"
        name = session.create_subgroup(global_ranks, pg_options=pg_options)
        if name is None:
            return None
        self.name_to_pg[self._backend][name] = session.get(name)
        return name

    async def new_group(
        self,
        ranks: List[int],
        pg_options: Optional[ProcessGroup.Options] = None,
    ) -> Optional[str]:
        session = self._require_session("new_group")
        if pg_options is not None and getattr(pg_options, "timeout", None) is not None:
            _validate_timeout_options(None, pg_options, op="new_group")
        global_ranks = sorted(self._normalize_group_ranks(ranks))
        if self._rank not in global_ranks:
            # Non-members never touch subgroup keys.
            return None
        # T11: subgroup store exchange + connectFullMesh block; offload so the
        # actor event loop (other actors, heartbeats) stays responsive.
        result = await _to_thread(
            self._new_group_blocking, session, global_ranks, pg_options
        )
        self._ensure_device_context()
        return result

    @no_lock
    async def destroy_process_group(
        self, group_name: Optional[str] = None, *, timeout: Optional[float] = None
    ) -> bool:
        """Destroy one subgroup or (``None``/``"default"``) the full session.

        Blocking drains run on a worker thread so the actor event loop keeps
        serving other actors while teardown waits for in-flight work.  A timed
        out close leaves the draining session/group registered for a retry.
        """
        name = normalize_group_name(group_name, op="destroy_process_group")
        session = self._session
        if session is None:
            return False
        budget = (
            session.timeout
            if timeout is None
            else resolve_timeout(timeout, op="destroy_process_group")
        )
        deadline = time.monotonic() + budget
        # Automatic dispatch would wait for new_group or a collective before
        # starting the timer. Acquire the very same lock with a deadline.
        await _await_dispatch_step(
            self._dispatch_lock.acquire(),
            deadline,
            "waiting for",
            lock=self._dispatch_lock,
        )
        try:
            if self._session is not session:
                return False
            if name == "default":
                await self._full_teardown(deadline=deadline)
                return True
            return await self._drop_subgroup(session, name, deadline)
        finally:
            self._dispatch_lock.release()

    async def _drop_subgroup(
        self, session: CollectiveSession, name: str, deadline: float
    ) -> bool:
        dropped, exc, cancelled = await _run_teardown(deadline, session.drop, name)
        if exc is not None:
            # Keep the actor's mapping while the group is draining so a retry
            # can find and finish it; pop it if the group fully closed anyway.
            pg = getattr(session, "_groups", {}).get(name)
            if pg is None:
                self.name_to_pg.get(self._backend, {}).pop(name, None)
            if cancelled:
                raise asyncio.CancelledError() from exc
            raise exc
        self.name_to_pg.get(self._backend, {}).pop(name, None)
        if cancelled:
            raise asyncio.CancelledError()
        return bool(dropped)

    # -- collectives -------------------------------------------------------
    async def _run_on_gloo_executor(
        self, pg: ProcessGroup, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Run one Gloo collective on the group's ordered executor (T11).

        An idle group can advance a small TCP exchange without blocking.
        Both paths defer cancellation until the running call releases its buffers.
        Lightweight fake groups in unit tests have no worker.
        """
        if type(pg) is ProcessGroupGloo:
            result = pg._try_tcp(method_name, args, kwargs)
            if result is not NotImplemented:
                if result is None:
                    # A run of immediately ready sockets must still yield to
                    # other actors, even if the peer is consistently ahead.
                    await asyncio.sleep(0)
                    return None
                return await pg._await_submission(result)
        method = getattr(pg, method_name)
        run_async = getattr(pg, "run_async", None)
        if callable(run_async):
            return await run_async(method, *args, **kwargs)
        return method(*args, **kwargs)

    def _pg_for(self, op: str, pg_name: str) -> ProcessGroup:
        name = normalize_group_name(pg_name, op=op)
        if self._session is not None:
            return self._session.get(name)
        # Lightweight construction (unit tests, or an actor that has not built
        # a session yet) may provide process groups directly in name_to_pg.
        groups = self.name_to_pg.get(self._backend) or {}
        if name in groups:
            return groups[name]
        # No session and no group: _require_session raises a clear RuntimeError
        # (for example after a full destroy_process_group()).
        return self._require_session(op).get(name)

    async def reduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="reduce", backend=self._backend)
        stream = validate_stream(
            stream, op="reduce", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("reduce", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "reduce", send_data, recv_data, op=op, root=root, tag=tag
            )
        pg.reduce(send_data, recv_data, op=op, root=root, stream=stream, tag=tag)

    async def allreduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allreduce", backend=self._backend)
        stream = validate_stream(
            stream, op="allreduce", backend=self._backend, device_id=self._device_id
        )
        algorithm = validate_algorithm(algorithm, self._backend, op="allreduce")
        pg = self._pg_for("allreduce", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg,
                "allreduce",
                send_data,
                recv_data,
                op=op,
                algorithm=algorithm,
                tag=tag,
            )
        pg.allreduce(
            send_data,
            recv_data,
            op=op,
            algorithm=algorithm,
            stream=stream,
            tag=tag,
        )

    async def gather(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="gather", backend=self._backend)
        stream = validate_stream(
            stream, op="gather", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("gather", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "gather", send_data, recv_data, root=root, tag=tag
            )
        pg.gather(send_data, recv_data, root=root, stream=stream, tag=tag)

    async def allgather(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allgather", backend=self._backend)
        stream = validate_stream(
            stream, op="allgather", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("allgather", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "allgather", send_data, recv_data, tag=tag
            )
        pg.allgather(send_data, recv_data, stream=stream, tag=tag)

    async def scatter(
        self,
        send_data: Optional[List[Any]],
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="scatter", backend=self._backend)
        stream = validate_stream(
            stream, op="scatter", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("scatter", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "scatter", send_data, recv_data, root=root, tag=tag
            )
        pg.scatter(send_data, recv_data, root=root, stream=stream, tag=tag)

    async def reduce_scatter(
        self,
        send_data: Any,
        recv_data: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        pg_name: str = "default",
        stream: Optional[Any] = None,
        *,
        inplace: bool = False,
    ):
        stream = validate_stream(
            stream,
            op="reduce_scatter",
            backend=self._backend,
            device_id=self._device_id,
        )
        inplace = validate_inplace(inplace, self._backend, op="reduce_scatter")
        pg = self._pg_for("reduce_scatter", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg,
                "reduce_scatter",
                send_data,
                recv_data,
                recv_elems,
                op=op,
                inplace=inplace,
            )
        pg.reduce_scatter(
            send_data,
            recv_data,
            recv_elems,
            op=op,
            stream=stream,
            inplace=inplace,
        )

    async def alltoall(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="alltoall", backend=self._backend)
        stream = validate_stream(
            stream, op="alltoall", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("alltoall", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "alltoall", send_data, recv_data, tag=tag
            )
        pg.alltoall(send_data, recv_data, stream=stream, tag=tag)

    async def broadcast(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="broadcast", backend=self._backend)
        stream = validate_stream(
            stream, op="broadcast", backend=self._backend, device_id=self._device_id
        )
        pg = self._pg_for("broadcast", pg_name)
        if self._backend == "gloo":
            return await self._run_on_gloo_executor(
                pg, "broadcast", send_data, recv_data, root, tag=tag
            )
        pg.broadcast(send_data, recv_data, root, stream=stream, tag=tag)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def init_process_group(
    rank: int,
    world_size: int,
    backend: str = "gloo",
    device_id: Optional[int] = None,
    address: Optional[str] = None,
    *,
    pg_options: Optional[ProcessGroup.Options] = None,
    timeout: Optional[float] = None,
):
    """
    Initializes the default distributed process group, and this will also
    initialize the distributed package.

    Args:
        rank (int): Global rank of the current process (0 <= rank < world_size).
        world_size (int): Number of processes participating in the job.
        backend (str): ``"gloo"`` (default) or ``"nccl"``.
        device_id (int, optional): GPU id for the NCCL backend.  When omitted,
            ``COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR`` is consulted for NCCL.
        address (str, optional): Actor address; defaults to
            ``COLLECTIVE_RANK_ADDRESS``.
        pg_options (ProcessGroup.Options, optional): master_ip/master_port/timeout
            overrides for the rendezvous host store. For Gloo, set
            ``gloo_workspace_max_retain_bytes`` to tune scratch retention
            per rank for this group (default 64 MiB, 0 disables reuse).
            Linux TCP groups of two or four ranks use an extra connection
            per peer for small messages when every member supports it.
            Set ``gloo_small_tcp=False`` to disable it for this group.
        timeout (float, optional): Timeout in seconds for store waits / teardown.
            Precedence: this argument > ``pg_options.timeout`` >
            ``COLLECTIVE_TIMEOUT`` env > 300 s.

    The call also publishes the actor address in ``COLLECTIVE_RANK_ADDRESS``;
    a full ``destroy_process_group()`` restores the previous value.
    """
    rank, world_size = _validate_rank_world(rank, world_size, op="init_process_group")
    backend = _validate_backend(backend, op="init_process_group")
    _validate_timeout_options(timeout, pg_options, op="init_process_group")
    device_id = _resolve_device_id(backend, device_id, op="init_process_group")
    if backend == "nccl":
        _check_nccl_available("init_process_group")
    address = address or os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(
            "Cannot decide which process to involve in the collective communication."
        )
    ctx = get_context()
    try:
        ref = await actor_ref(address=address, uid="RankActor")
    except ActorNotExist:
        ref = None
    if ref is None:
        await ctx.create_actor(
            RankActor,
            rank,
            world_size,
            backend=backend,
            device_id=device_id,
            pg_options=pg_options,
            timeout=timeout,
            address=address,
            uid="RankActor",
        )
    else:
        await ref.reinitialize(
            rank,
            world_size,
            backend=backend,
            device_id=device_id,
            pg_options=pg_options,
            timeout=timeout,
        )


async def destroy_process_group(
    group_name: Optional[str] = None,
    *,
    address: Optional[str] = None,
    timeout: Optional[float] = None,
) -> bool:
    """
    Destroys a process group or the whole collective session.

    Args:
        group_name (str, optional): ``None`` or ``"default"`` tears down the full
            session (all subgroups first, then the default group, the host store,
            and restores ``COLLECTIVE_RANK_ADDRESS``).  Any other group name closes
            only that subgroup; the default group remains usable.  Unknown group
            names are an idempotent no-op returning ``False``.
        address (str, optional): Actor address; defaults to
            ``COLLECTIVE_RANK_ADDRESS``.
        timeout (float, optional): Maximum seconds for one drain/teardown
            attempt, including waiting for the RankActor lock, queueing on
            the rendezvous worker and draining groups, executors and streams.
            Defaults to the session timeout. If the deadline expires while
            waiting for dispatch or in the queue, no teardown runs. Once
            draining starts, new work is rejected and a timeout leaves the
            session/group available for a retry.

    If an NCCL stream misses its deadline, communicator abort can continue
    in the background. Keep outstanding buffers alive and untouched until a
    retry succeeds. A retry waits for that abort within its own timeout.

    All participating ranks should call this in the same order for the same
    group.  After a full destroy the same process can call
    ``init_process_group`` again (same or different port).
    """
    name = normalize_group_name(group_name, op="destroy_process_group")
    if timeout is not None:
        timeout = resolve_timeout(timeout, op="destroy_process_group")
    lookup = (
        _get_rank_actor_ref()
        if address is None
        else actor_ref(address=address, uid=_RANK_ACTOR_UID)
    )
    if timeout is None:
        ref = await lookup
    else:
        # Bound lookup separately. Cancelling a dispatched teardown could
        # otherwise leave the caller unsure whether close already started.
        deadline = time.monotonic() + timeout
        ref = await _await_dispatch_step(lookup, deadline, "locating")
        timeout = max(MIN_TIMEOUT_SECONDS, deadline - time.monotonic())
    return await ref.destroy_process_group(name, timeout=timeout)


async def new_group(
    ranks: List[int],
    pg_options: Optional[ProcessGroup.Options] = None,
):
    """
    Creates a new distributed group.

    This function requires that all processes in the main group (i.e. all
    processes that are part of the distributed job) enter this function, even
    if they are not going to be members of the group. Additionally, groups
    should be created in the same order in all processes.

    Args:
        ranks (list[int]): Global ranks of group members.  Ranks are sorted and
            the group-local rank is the index in that sorted list.  ``None``
            means all ranks.  The full member set returns ``"default"``.
        pg_options (ProcessGroup.Options, optional): process group options,
            e.g. ``timeout`` for the subgroup's NCCL unique-ID wait or
            ``gloo_workspace_max_retain_bytes`` for this subgroup's scratch
            storage. Set ``gloo_small_tcp=False`` to avoid extra small-message
            connections for this subgroup. Existing groups retain their
            original settings.

    Returns:
        The group handle for members, or ``None`` for non-members.
    """
    ref = await _get_rank_actor_ref()
    return await ref.new_group(ranks, pg_options)


async def reduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Reduces the numpy or cupy data across all machines.

    Only the process with group-local rank ``root`` receives the final result.
    Non-root ``recv_data`` is ignored (may be ``None``/read-only).

    Args:
        send_data (Any): Input of the collective.
        recv_data (Any): Output of the collective (root only).
        root (int): Group-local root rank (0 .. group_size-1).
        op (CollectiveReduceOp): Reduction operation.  NCCL supports SUM,
            PRODUCT, MIN, MAX; Gloo also supports bitwise ops for integer dtypes.
        tag (int, optional): Gloo-only tag (default 0); nonzero tags raise
            ``ValueError`` on NCCL.
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream; ``None`` means the
            null stream.  Gloo rejects a non-None stream.

    Zero-length buffers are validated and returned as a local no-op.  All ranks
    must invoke matched collectives with consistent metadata.
    """
    group_name = normalize_group_name(group_name, op="reduce")
    ref = await _get_rank_actor_ref()
    await ref.reduce(
        send_data,
        recv_data,
        op=op,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allreduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
):
    """
    Reduces the numpy or cupy data across all machines so that all get the
    final result.

    Args:
        send_data (Any): Input of the collective.
        recv_data (Any): Output of the collective (may alias send_data exactly).
        op (CollectiveReduceOp): Reduction operation.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream; ``None`` means the
            null stream.
        algorithm (AllReduceAlgorithm, optional): Gloo algorithm selection
            (RING default, BCUBE supported).  NCCL accepts RING/UNSPECIFIED and
            chooses its own algorithm; BCUBE raises ``NotImplementedError``.
    """
    group_name = normalize_group_name(group_name, op="allreduce")
    ref = await _get_rank_actor_ref()
    await ref.allreduce(
        send_data,
        recv_data,
        op=op,
        algorithm=algorithm,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def gather(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gathers numpy or cupy data on the process with group-local rank ``root``.

    Args:
        send_data (Any): Input data.
        recv_data (Any): Output data (root only; ignored on non-root ranks).
        root (int, optional): Group-local destination rank. Default is 0.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="gather")
    ref = await _get_rank_actor_ref()
    await ref.gather(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allgather(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gathers numpy or cupy data from all ranks to all ranks.

    Args:
        send_data (Any): Input data (N elements per rank).
        recv_data (Any): Output data (P * N elements).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="allgather")
    ref = await _get_rank_actor_ref()
    await ref.allgather(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def scatter(
    send_data: List[Any],
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Scatters data from the process with group-local rank ``root`` to all ranks.

    Args:
        send_data (List[Any]): Root input: a list of P per-rank buffers, or (NCCL
            only) one C-contiguous block with ``shape[0] == P``.  Ignored on
            non-root ranks (may be ``None``/``[]``/a placeholder list).
        recv_data (Any): Output data (N elements per rank).
        root (int, optional): Group-local source rank (default 0).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="scatter")
    ref = await _get_rank_actor_ref()
    await ref.scatter(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def reduce_scatter(
    send_data: Any,
    recv_data: Any,
    recv_elems: List[int],
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    inplace: bool = False,
):
    """
    Reduces then scatters data to all processes in a group.

    Args:
        send_data (Any): Input data (sum(counts) elements).
        recv_data (Any): Output data (counts[rank] elements).
        recv_elems (List[int]): Per-rank counts (length P).  Gloo accepts unequal
            counts; NCCL requires all P counts to be equal (T13).
        op (CollectiveReduceOp): Reduction operation.
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
        inplace (bool, optional): Gloo-only explicit in-place mode (T08);
            ``True`` raises ``NotImplementedError`` on NCCL.
    """
    group_name = normalize_group_name(group_name, op="reduce_scatter")
    ref = await _get_rank_actor_ref()
    await ref.reduce_scatter(
        send_data,
        recv_data,
        recv_elems,
        op,
        pg_name=group_name,
        stream=stream,
        inplace=inplace,
    )


async def alltoall(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Each process scatters its data to all processes in a group.

    Buffers are flat contiguous blocks split into P equal chunks in group-rank
    order.  The nine Gloo/NCCL dtypes are supported; complex dtypes are not
    supported (the old "complex tensors are supported" claim was incorrect).

    Args:
        send_data (Any): Input data.
        recv_data (Any): Output data (same size/dtype as send_data).
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="alltoall")
    ref = await _get_rank_actor_ref()
    await ref.alltoall(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def broadcast(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Broadcasts data from the process with group-local rank ``root``.

    Args:
        send_data (Any): Root input.  On root, ``None`` uses ``recv_data`` as the
            source; non-root send_data is ignored.
        recv_data (Any): Output data (same element count on all ranks).
        root (int, optional): Group-local source rank. Default is 0.
        tag (int, optional): Gloo-only tag (default 0).
        group_name (str): Process group handle; ``None`` → ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL-only stream.
    """
    group_name = normalize_group_name(group_name, op="broadcast")
    ref = await _get_rank_actor_ref()
    await ref.broadcast(
        send_data,
        recv_data,
        root,
        tag,
        pg_name=group_name,
        stream=stream,
    )
