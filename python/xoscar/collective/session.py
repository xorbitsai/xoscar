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
"""Collective session: host store ownership, group registry and lifecycle.

The session replaces the old module-global ``_World`` object.  One
:class:`CollectiveSession` exists per initialized ``RankActor`` and owns:

* the host ``xp.rendezvous.TCPStore`` shared by all groups of the session
  (C++ TCPStore; global rank 0 is the server, ``numWorkers=world_size``),
* the per-session nonce used to namespace store keys,
* the group registry and per-group-name generation counters,
* the per-group attempt tokens (a coordinator-published token per member set
  attempt; local generation counters are diagnostics only, because failed
  attempts can make local counters diverge across members),
* env-var restore bookkeeping,
* an optional cached Gloo transport device,
* the closed flag and a lock guarding the registry.

Store key schema
----------------
* ``xoscar/session/nonce`` — session nonce (rank 0 writes, others wait + get).
* ``xoscar/{nonce}/attempt/{backend}/{fingerprint}/current_token`` — the
  attempt token published by the group coordinator (group rank 0) for the
  latest attempt.  Non-root members wait until the token differs from the one
  they last observed, so a failed/timed-out attempt followed by a retry (or a
  member that timed out while the coordinator was absent) always converges on
  the same attempt even when local generation counters diverged.
* ``xoscar/{nonce}/{backend}/{fingerprint}/t{token}/...`` — per-attempt keys:
  ``meta`` (timeout/token), ``decision`` (the single terminal state; initially
  ``{"decision":"open"}`` and atomically replaced via ``compare_set`` by
  either a ``commit`` map or an ``abort`` reason), ``join/{group_rank}``
  (unique per-attempt request id), ``arrive/{rank}``, NCCL ``nccl_id``,
  ``execute``, ``ack/{rank}``, ``release``, ``done/{rank}``, ``error`` and the
  Gloo rendezvous prefix (``/rendezvous``).
  Old-attempt keys are ignored by construction (token is part of the key).

Attempt cooperation (S01/S02)
-----------------------------
All attempt budgets are **local monotonic** deadlines: no member compares a
remote wall clock, so clock skew cannot split the participant set.  The
coordinator waits for every member's join and commits with an atomic
``compare_set(open -> commit)``; a member whose local timeout+grace expires
without a terminal decision attempts ``compare_set(open -> abort)``.  Exactly
one terminal state wins: if abort wins nobody constructs; if commit wins the
member must honour the commit (containing its own request id).  NCCL members
read/validate/cache the unique ID before writing their join, so a member that
cannot prepare never lets the coordinator commit. After commit the
coordinator requests acknowledgements via ``execute``. Only after verifying
every member's request id does it publish ``release``. No local ack alone
authorizes native construction. Process death or a permanent partition
during final release or native initialization requires a job-level watchdog
and explicit session rebuild.

``fingerprint`` is ``sha1(",".join(map(str, sorted(global_ranks)))).hexdigest()[:16]``.
Generation counters remain per group handle name for introspection and are
incremented for every creation attempt.  Only group members take part in a
subgroup's key exchange; non-members never touch subgroup keys.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import numbers
import os
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils import is_linux
from . import xoscar_pygloo as xp
from .common import (
    COLLECTIVE_TIMEOUT_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)

logger = logging.getLogger(__name__)

DEFAULT_GROUP_NAME = "default"
DEFAULT_TIMEOUT_SECONDS = 300.0
MIN_TIMEOUT_SECONDS = 0.001  # TCPStore timeout granularity is milliseconds
# Group-attempt protocol tuning (R01/R02): short existence-query polling;
# after the coordinator's canonical attempt deadline, members wait this long
# for the coordinator's single terminal decision before declaring a control
# channel failure (which fails the whole session; explicit rebuild required).
ATTEMPT_POLL_SECONDS = 0.01
ATTEMPT_DECISION_GRACE_MIN = 0.25
ATTEMPT_DECISION_GRACE_MAX = 2.0
# Q06: hard cap of terminal attempt records kept per member set (including
# the current attempt).  Older attempts are deleted even if some participant
# never wrote done/<rank>; at most this many rounds can accumulate.
MAX_RETAINED_ATTEMPTS = 8
SESSION_NONCE_KEY = "xoscar/session/nonce"

_MISSING = object()


class StoreTimeoutError(TimeoutError, RuntimeError):
    """Raised when a bounded host-store wait for a key (or nonce) times out."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _positive_timeout(value: Any, *, name: str, op: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if isinstance(value, datetime.timedelta):
            seconds = value.total_seconds()
        else:
            raise TypeError(
                f"{op}: argument '{name}' must be a positive number of seconds; "
                f"got {type(value).__name__} ({value!r})"
            )
    else:
        seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            f"{op}: argument '{name}' must be a positive finite number of seconds; "
            f"got {value!r}"
        )
    if seconds < MIN_TIMEOUT_SECONDS:
        raise ValueError(
            f"{op}: argument '{name}' = {value!r} is below the supported timeout "
            f"granularity of {format(MIN_TIMEOUT_SECONDS * 1000, '.0f')} ms (TCPStore timeouts "
            f"are millisecond based)"
        )
    return float(seconds)


def resolve_timeout(
    timeout: Any = None,
    pg_options: Any = None,
    *,
    default: float = DEFAULT_TIMEOUT_SECONDS,
    op: str = "collective",
) -> float:
    """Resolve the collective timeout (seconds).

    Precedence: explicit ``timeout`` argument > ``pg_options.timeout`` >
    env ``COLLECTIVE_TIMEOUT`` > 300 s.  ``pg_options.timeout`` may be a number
    of seconds or a ``datetime.timedelta``.
    """
    if timeout is not None:
        return _positive_timeout(timeout, name="timeout", op=op)
    if pg_options is not None:
        opt = getattr(pg_options, "timeout", None)
        if opt is not None:
            return _positive_timeout(opt, name="pg_options.timeout", op=op)
    env = os.environ.get(COLLECTIVE_TIMEOUT_ENV_KEY)
    if env is not None and env != "":
        try:
            seconds = float(env)
        except (TypeError, ValueError):
            raise ValueError(
                f"{op}: environment variable {COLLECTIVE_TIMEOUT_ENV_KEY} must be "
                f"a positive number of seconds; got {env!r}"
            ) from None
        return _positive_timeout(seconds, name=COLLECTIVE_TIMEOUT_ENV_KEY, op=op)
    return float(default)


def resolve_master_address(
    pg_options: Any = None, *, op: str = "collective"
) -> Tuple[str, int]:
    """Resolve the rendezvous master ip/port from options or the environment."""
    master_ip = (
        getattr(pg_options, "master_ip", None) if pg_options is not None else None
    )
    master_port = (
        getattr(pg_options, "master_port", None) if pg_options is not None else None
    )
    if master_ip is None:
        master_ip = os.environ.get(RENDEZVOUS_MASTER_IP_ENV_KEY, None)
    if master_port is None:
        master_port = os.environ.get(RENDEZVOUS_MASTER_PORT_ENV_KEY, None)
    if master_ip is None or master_port is None:
        raise ValueError(
            f"{op}: cannot find master ip or port for rendezvous; set "
            f"{RENDEZVOUS_MASTER_IP_ENV_KEY}/{RENDEZVOUS_MASTER_PORT_ENV_KEY} or "
            f"pass pg_options.master_ip/master_port"
        )
    if not isinstance(master_ip, str) or not master_ip:
        raise TypeError(f"{op}: master ip must be a non-empty str; got {master_ip!r}")
    if isinstance(master_port, bool):
        raise TypeError(f"{op}: master port must be an int in [0, 65535]; got bool")
    try:
        port = int(master_port)
    except (TypeError, ValueError):
        raise TypeError(
            f"{op}: master port must be an int in [0, 65535]; got {master_port!r}"
        ) from None
    if not 0 <= port <= 65535:
        raise ValueError(f"{op}: master port must be in [0, 65535]; got {port}")
    return master_ip, port


def member_fingerprint(global_ranks: Sequence[int]) -> str:
    """Stable 16-hex fingerprint of the sorted global member list."""
    joined = ",".join(str(int(r)) for r in sorted(global_ranks))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def group_name_for(backend: str, global_ranks: Sequence[int]) -> str:
    """Handle name for a subgroup (kept identical to the baseline formula)."""
    return hashlib.sha1(
        bytes(
            backend + "_".join(map(str, sorted(int(r) for r in global_ranks))), "utf-8"
        )
    ).hexdigest()


# ---------------------------------------------------------------------------
# Host store shim
# ---------------------------------------------------------------------------
# Branch A adds native ``TCPStore.set_bytes/get_bytes/delete_key`` with GIL
# release.  Until those are merged we use the baseline ``set``/``get``, which
# accept a sequence of 1-char strings for ``std::vector<char>`` and return a
# list of 1-char strings.  The shim transparently switches to the native methods
# once they are available.
def store_set_bytes(
    store: Any, key: str, payload: bytes, timeout: Optional[float] = None
) -> None:
    payload = bytes(payload)
    set_bytes = getattr(store, "set_bytes", None)
    if callable(set_bytes):
        if timeout is not None:
            try:
                set_bytes(key, payload, max(1.0, float(timeout) * 1000.0))
                return
            except TypeError:
                # Older binding/mock without the optional timeout parameter.
                pass
        set_bytes(key, payload)
        return
    # Baseline binding: Store::set(key, std::vector<char>) — a sequence of
    # 1-char str covers all byte values 0..255 (verified on 08f5771).
    store.set(key, [chr(b) for b in payload])


def store_get_bytes(store: Any, key: str, timeout: Optional[float] = None) -> bytes:
    """Read a byte-valued key from the host store.

    ``timeout`` (seconds, optional) bounds the response read on the native
    binding (R03-E): a stalled peer cannot block an attempt past its deadline;
    the native call resets the connection and raises a non-timeout control
    error if the GET response does not arrive in time.
    """
    get_bytes = getattr(store, "get_bytes", None)
    if callable(get_bytes):
        if timeout is not None:
            raw = get_bytes(key, max(1.0, float(timeout) * 1000.0))
        else:
            raw = get_bytes(key)
    else:
        raw = store.get(key)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str):
        return raw.encode("latin1")
    out = bytearray()
    for item in raw:
        if isinstance(item, str):
            if len(item) != 1:
                raise RuntimeError(
                    f"host store returned an unexpected string element for {key!r}: "
                    f"{item!r}"
                )
            out.append(ord(item))
        elif isinstance(item, (int,)):
            out.append(item & 0xFF)
        else:
            raise TypeError(
                f"host store returned an unexpected element for {key!r}: "
                f"{type(item).__name__} ({item!r})"
            )
    return bytes(out)


def store_wait(store: Any, keys: Sequence[str], timeout: float) -> None:
    """Bounded wait for ``keys``; raises :class:`StoreTimeoutError` on timeout.

    Non-timeout transport/protocol errors are re-raised as ``RuntimeError`` so
    callers can distinguish a real timeout from a broken control channel (R03).
    """
    keys = list(keys)
    td = datetime.timedelta(seconds=float(timeout))
    try:
        try:
            store.wait(keys, td)
        except TypeError:
            # Very old binding without the timeout overload: fall back to the
            # store-internal timeout (configured from the same session timeout).
            store.wait(keys)
    except Exception as e:
        text = str(e)
        if isinstance(e, TimeoutError) or "timed out" in text.lower():
            raise StoreTimeoutError(
                f"timed out after {format(float(timeout), '.3f')}s waiting for collective "
                f"store key(s) {keys}: {type(e).__name__}: {e}"
            ) from e
        raise RuntimeError(
            f"collective store wait failed (non-timeout) for key(s) {keys}: "
            f"{type(e).__name__}: {e}"
        ) from e


def store_check(
    store: Any, keys: Sequence[str], timeout: Optional[float] = None
) -> bool:
    """Non-blocking existence query: True iff **all** keys are present.

    Uses the C++ TCPStore ``check`` binding when available (a CHECK request
    that never registers a server-side waiter; R03); older bindings/mock stores
    fall back to a very short timed wait.  Transport/protocol errors propagate
    as exceptions and are not converted into "not present".

    ``timeout`` (seconds, optional) bounds the CHECK response wait on a live-
    but-stalled store peer (R03 boundedness): the native binding uses it as a
    socket receive timeout; a timed-out/stalled CHECK resets the connection
    and raises a non-timeout control error.  When omitted the binding uses its
    small default bound (<=1 s), never the multi-minute store timeout.
    """
    keys = list(keys)
    check = getattr(store, "check", None)
    if callable(check):
        if timeout is not None:
            remaining_ms = max(1.0, float(timeout) * 1000.0)
            return bool(check(keys, remaining_ms))
        return bool(check(keys))
    try:
        store_wait(
            store, keys, 0.005 if timeout is None else max(0.001, min(0.005, timeout))
        )
    except StoreTimeoutError:
        return False
    return True


def store_compare_set(
    store: Any,
    key: str,
    expected: bytes,
    desired: bytes,
    *,
    op: str = "attempt",
    timeout: Optional[float] = None,
) -> bytes:
    """Atomic compare-and-set on the host store (S01 single terminal state).

    Returns the value stored after the operation: ``desired`` iff this call
    won the arbitration (the previous value equalled ``expected``), otherwise
    the other terminal value written by a concurrent participant.
    """
    fn = getattr(store, "compare_set", None)
    if not callable(fn):
        raise RuntimeError(
            f"{op}: the host store does not expose atomic compare_set; the "
            f"collective attempt protocol requires it to arbitrate commit/abort"
        )
    if timeout is not None:
        try:
            result = fn(
                key,
                bytes(expected),
                bytes(desired),
                max(1.0, float(timeout) * 1000.0),
            )
        except TypeError:
            result = fn(key, bytes(expected), bytes(desired))
    else:
        result = fn(key, bytes(expected), bytes(desired))
    if isinstance(result, (bytes, bytearray, memoryview)):
        return bytes(result)
    if isinstance(result, str):
        return result.encode("latin1")
    if isinstance(result, (list, tuple)):
        out = bytearray()
        for item in result:
            if isinstance(item, str):
                if len(item) != 1:
                    raise RuntimeError(
                        f"host store compare_set returned an unexpected string "
                        f"element {item!r}"
                    )
                out.append(ord(item))
            else:
                out.append(int(item) & 0xFF)
        return bytes(out)
    raise RuntimeError(
        f"{op}: host store compare_set returned an unexpected type "
        f"{type(result).__name__}"
    )


def store_get_recovered(store: Any, key: str, timeout: Optional[float] = None) -> bytes:
    """Read-only GET over a fresh, bounded control connection (Q01).

    Used only after a normal decision/join read hit a transport exception that
    invalidated the Store's primary connection.  The native
    ``TCPStore.get_recovered`` opens a new connection to the same server for a
    read only, validates/bounds the transfer, and on success installs the
    clean connection for later RPCs.  It never replays a write or re-registers
    the worker. The caller validates the attempt record or session nonce.
    """
    fn = getattr(store, "get_recovered", None)
    if not callable(fn):
        # In-memory stores/tests have no dead socket: normal read is already
        # the best available recovery path.
        return store_get_bytes(store, key, timeout=timeout)
    if timeout is not None:
        raw = fn(key, max(1.0, float(timeout) * 1000.0))
    else:
        raw = fn(key)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str):
        return raw.encode("latin1")
    out = bytearray()
    for item in raw:
        if isinstance(item, str):
            if len(item) != 1:
                raise RuntimeError(
                    f"host store recovered read returned unexpected string "
                    f"element {item!r}"
                )
            out.append(ord(item))
        elif isinstance(item, int):
            out.append(item & 0xFF)
        else:
            raise TypeError(
                f"host store recovered read returned unexpected element "
                f"{type(item).__name__} ({item!r})"
            )
    return bytes(out)


def store_delete_key(store: Any, key: str, timeout: Optional[float] = None) -> bool:
    fn = getattr(store, "delete_key", None)
    if not callable(fn):
        return False
    if timeout is not None:
        try:
            return bool(fn(key, max(1.0, float(timeout) * 1000.0)))
        except TypeError:
            pass
    return bool(fn(key))


def store_delete_prefix(
    store: Any, prefix: str, timeout: Optional[float] = None
) -> int:
    fn = getattr(store, "delete_prefix", None)
    if not callable(fn):
        return 0
    if timeout is not None:
        try:
            return int(fn(prefix, max(1.0, float(timeout) * 1000.0)))
        except TypeError:
            pass
    return int(fn(prefix))


def create_host_store(
    master_ip: str,
    master_port: int,
    rank: int,
    world_size: int,
    timeout: float,
) -> Any:
    """Create the session's C++ TCPStore (global rank 0 is the server).

    Kept as a module-level factory so mock tests can substitute an in-memory
    store implementing ``set``/``get``/``wait``.
    """
    opt = xp.rendezvous.TCPStoreOptions()
    opt.port = int(master_port)
    opt.numWorkers = int(world_size)
    opt.isServer = int(rank) == 0
    opt.waitWorkers = True
    opt.timeout = datetime.timedelta(seconds=float(timeout))
    return xp.rendezvous.TCPStore(str(master_ip), opt)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class CollectiveSession:
    """Owns the host store, nonce, group registry and lifecycle of one job."""

    _lock: Any
    _close_lock: Any
    _close_cond: threading.Condition
    _cond: threading.Condition
    _closed: bool
    _close_complete: bool
    _rank: int
    _world_size: int
    _backend: str
    _device_id: Optional[int]
    _master_ip: str
    _master_port: int
    _local_ip: str
    _timeout: float
    _pg_options: Any
    _cupy_module: Any

    def __init__(
        self,
        *,
        master_ip: str,
        master_port: int,
        rank: int,
        world_size: int,
        backend: str,
        device_id: Optional[int] = None,
        local_ip: Optional[str] = None,
        timeout: Optional[float] = None,
        pg_options: Any = None,
        store: Any = None,
        cupy_module: Any = None,
    ) -> None:
        if backend not in ("gloo", "nccl"):
            raise NotImplementedError(
                f"unsupported backend {backend!r}; supported backends: 'gloo', 'nccl'"
            )
        if isinstance(world_size, bool) or not isinstance(world_size, numbers.Integral):
            raise TypeError(
                f"world_size must be an int >= 1; got {type(world_size).__name__} ({world_size!r})"
            )
        world_size = int(world_size)
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1; got {world_size}")
        if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
            raise TypeError(
                f"rank must be an int in [0, {world_size}); got {type(rank).__name__} ({rank!r})"
            )
        rank = int(rank)
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}); got {rank}")
        if device_id is not None:
            if isinstance(device_id, bool) or not isinstance(
                device_id, numbers.Integral
            ):
                raise TypeError(
                    f"device_id must be None or a non-negative int; got {device_id!r}"
                )
            device_id = int(device_id)
            if device_id < 0:
                raise ValueError(f"device_id must be >= 0; got {device_id}")

        timeout_s = resolve_timeout(timeout, pg_options, op="CollectiveSession")
        self._rank = rank
        self._world_size = world_size
        self._backend = backend
        self._device_id = device_id
        self._master_ip = master_ip
        self._master_port = int(master_port)
        self._local_ip = local_ip or master_ip
        self._timeout = timeout_s
        self._pg_options = pg_options
        # Optional CuPy module injection (used by CPU-only mock tests so each
        # simulated rank can carry its own fake CuPy module; None = lazy import
        # in production).
        self._cupy_module = cupy_module
        self._lock = threading.RLock()
        # Serialize concurrent full-teardown calls; a waiter retries after a
        # timeout of the first caller instead of racing store/env clearing.
        self._close_lock = threading.RLock()
        self._close_cond = threading.Condition(self._close_lock)
        self._close_owner: Optional[int] = None
        # Group-creation registry: blocking rendezvous/native init happens
        # outside self._lock, with the name marked in _building (R05).  Close
        # waits (bounded by its one absolute deadline) for builders to finish
        # and roll back instead of waiting on the registry lock.
        self._cond = threading.Condition(self._lock)
        self._building: Dict[str, int] = {}
        # S05: groups built while close/failure was already in progress are
        # never registered; they are parked here until close has actually
        # finished their rollback (bounded by the same absolute deadline).
        self._rolling_back: Dict[str, Tuple[int, Any]] = {}
        self._closed = False
        self._close_complete = False
        self._control_failure: Optional[str] = None
        self._groups: Dict[str, Any] = {}
        self._generations: Dict[str, int] = {}
        self._attempt_tokens: Dict[str, str] = {}
        # Q06: per member set list of tokens (oldest -> newest) coordinated by
        # this session; used for bounded old-attempt cleanup.
        self._attempt_history: Dict[str, List[str]] = {}
        self._env_records: Dict[str, Tuple[Any, str]] = {}
        self._device: Any = None
        self._nonce: Optional[str] = None
        self._store: Any = None

        try:
            if store is None:
                try:
                    store = create_host_store(
                        master_ip=self._master_ip,
                        master_port=self._master_port,
                        rank=rank,
                        world_size=world_size,
                        timeout=timeout_s,
                    )
                except Exception as e:
                    endpoint = "{}:{}".format(self._master_ip, self._master_port)
                    raise RuntimeError(
                        f"failed to create the collective host TCPStore at "
                        f"{endpoint} (rank {rank}, "
                        f"world_size {world_size}, timeout {format(timeout_s, '.3f')}s): "
                        f"{type(e).__name__}: {e}"
                    ) from e
            self._store = store
            self._nonce = self._exchange_nonce()
        except BaseException:
            with self._lock:
                self._closed = True
                self._store = None
                self._nonce = None
            # Drop local references too: a retained exception traceback must not
            # keep the TCPStore (and its server port) alive after a failed init.
            store = None
            raise

    # -- basic properties --------------------------------------------------
    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def device_id(self) -> Optional[int]:
        return self._device_id

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def master_ip(self) -> str:
        return self._master_ip

    @property
    def master_port(self) -> int:
        return self._master_port

    @property
    def local_ip(self) -> str:
        return self._local_ip

    @property
    def store(self) -> Any:
        return self._store

    @property
    def nonce(self) -> str:
        assert self._nonce is not None
        return self._nonce

    @property
    def closed(self) -> bool:
        return self._closed

    def group_names(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._groups)

    # -- nonce / keys ------------------------------------------------------
    def _exchange_nonce(self) -> str:
        store = self._store
        try:
            if self._rank == 0:
                nonce = secrets.token_hex(16)
                try:
                    store_set_bytes(store, SESSION_NONCE_KEY, nonce.encode("ascii"))
                except Exception as e:
                    raise RuntimeError(
                        f"failed to publish the collective session nonce under key "
                        f"{SESSION_NONCE_KEY!r}: {type(e).__name__}: {e}"
                    ) from e
                return nonce
            store_wait(store, [SESSION_NONCE_KEY], self._timeout)
            try:
                raw = store_get_bytes(store, SESSION_NONCE_KEY)
            except Exception as e:
                raise RuntimeError(
                    f"failed to read the collective session nonce from key "
                    f"{SESSION_NONCE_KEY!r}: {type(e).__name__}: {e}"
                ) from e
            try:
                nonce = raw.decode("ascii")
            except UnicodeDecodeError as e:
                raise RuntimeError(
                    f"collective session nonce under key {SESSION_NONCE_KEY!r} is not "
                    f"valid ASCII: {raw!r}"
                ) from e
            if not nonce:
                raise RuntimeError(
                    f"collective session nonce under key {SESSION_NONCE_KEY!r} is empty"
                )
            return nonce
        except BaseException:
            # Do not let a retained traceback pin the host store / server port.
            store = None
            raise

    def make_group_key(
        self,
        backend: str,
        global_ranks: Sequence[int],
        generation: int,
        suffix: Optional[str] = None,
    ) -> str:
        """Store key namespace for one group attempt."""
        key = (
            f"xoscar/{self.nonce}/{backend}/"
            f"{member_fingerprint(global_ranks)}/g{int(generation)}"
        )
        if suffix:
            key = f"{key}/{suffix}"
        return key

    def next_generation(self, group_name: str) -> int:
        """Consume and return the next generation counter for ``group_name``."""
        with self._lock:
            gen = self._generations.get(group_name, 0)
            self._generations[group_name] = gen + 1
            return gen

    def tracked_generation(self, group_name: str) -> int:
        with self._lock:
            return self._generations.get(group_name, 0)

    # -- attempt token coordination (F01/F05) ------------------------------
    def attempt_key(
        self,
        backend: str,
        global_ranks: Sequence[int],
        token: str,
        suffix: Optional[str] = None,
    ) -> str:
        """Key namespace for one *attempt* of a member set.

        Unlike :meth:`make_group_key`, this key contains the coordinator
        published attempt token rather than the process-local generation
        counter, so members that timed out at different attempts still agree
        on the same key once they retry together.
        """
        key = (
            f"xoscar/{self.nonce}/{backend}/"
            f"{member_fingerprint(global_ranks)}/t{token}"
        )
        if suffix:
            key = f"{key}/{suffix}"
        return key

    def _attempt_token_cache_key(
        self, backend: str, global_ranks: Sequence[int]
    ) -> str:
        return "{}:{}".format(backend, member_fingerprint(global_ranks))

    @staticmethod
    def _attempt_grace(timeout: float) -> float:
        return min(
            ATTEMPT_DECISION_GRACE_MAX,
            max(ATTEMPT_DECISION_GRACE_MIN, 0.5 * float(timeout)),
        )

    def _fail_control(self, message: str) -> None:
        """Mark the whole session unusable after a control-channel failure.

        The review requires that when a member cannot establish the single
        terminal decision of an attempt (broken store / no decision within the
        grace window / committed record that does not include its join request),
        the session as a whole fails and must be torn down and re-initialized
        explicitly instead of guessing or retrying a split attempt.
        """
        with self._lock:
            if self._control_failure is None:
                self._control_failure = str(message)
            self._closed = True
            # Q03: a control-channel failure is also a linearization point for
            # new work.  Existing group handles held by callers must not keep
            # accepting collectives after the session is failed; switch them to
            # "draining" while still under _lock (already-accepted executor
            # items may still finish/clean up).
            for pg in list(self._groups.values()):
                begin_close = getattr(pg, "_begin_close", None)
                if callable(begin_close):
                    try:
                        begin_close()
                    except Exception:  # noqa: BLE001 - best effort state fence
                        logger.exception(
                            "failed to fence process group after session control failure"
                        )
            self._cond.notify_all()

    def _control_error(self, op: str, what: str, exc: BaseException) -> RuntimeError:
        message = (
            f"{op}: collective control channel error while {what}: "
            f"{type(exc).__name__}: {exc}"
        )
        self._fail_control(message)
        return RuntimeError(message)

    def run_attempt(
        self,
        backend: str,
        global_ranks: Sequence[int],
        *,
        group_rank: int,
        timeout: float,
        op: str = "group attempt",
        on_commit: Any = None,
        on_before_join: Any = None,
    ) -> str:
        """Run one locally-timed, atomically-arbitrated group attempt.

        Wraps :meth:`_run_attempt_impl` and, when this rank actually
        participated in the round (coordinator published the token / member
        confirmed arrival), writes a best-effort ``done/<rank>`` marker on exit.
        Q06 pruning only deletes an old attempt after every rank wrote its done
        marker (or the bounded-retention cap is exceeded), so terminal records
        remain available for Q01 recovery reads until all consumers finished.
        """
        ranks = tuple(int(r) for r in global_ranks)
        group_rank_int = int(group_rank)
        state: Dict[str, Any] = {"token": None}
        try:
            return self._run_attempt_impl(
                backend,
                global_ranks,
                group_rank=group_rank,
                timeout=timeout,
                op=op,
                on_commit=on_commit,
                on_before_join=on_before_join,
                _state=state,
            )
        finally:
            token = state.get("token")
            if token and self._store is not None:
                try:
                    done_key = self.attempt_key(
                        backend, ranks, token, f"done/{group_rank_int}"
                    )
                    store_set_bytes(
                        self._store,
                        done_key,
                        b"1",
                        timeout=min(0.2, max(0.02, float(timeout) * 0.25)),
                    )
                except Exception:
                    self._recover_cleanup_connection(timeout, "writing done marker")
                if group_rank_int == 0 and self._control_failure is None:
                    try:
                        self._remember_attempt_and_prune(
                            backend,
                            ranks,
                            token,
                            keep_deadline=time.monotonic()
                            + max(0.02, min(0.15, float(timeout))),
                        )
                    except Exception:
                        self._recover_cleanup_connection(
                            timeout, "pruning old attempts"
                        )

    def _recover_cleanup_connection(self, timeout: float, operation: str) -> None:
        """A failed maintenance RPC may have discarded the shared socket.

        Never replay a delete or replace the Store (which owns the server
        on rank zero). Restore the native client by reading a stable key and
        reject a different job on the same port. Preserve the attempt's
        original outcome if it already raised.
        """
        logger.debug("Store error %s", operation, exc_info=True)
        store = self._store
        if self._control_failure is not None or not callable(
            getattr(store, "get_recovered", None)
        ):
            return
        try:
            nonce = store_get_recovered(
                store, SESSION_NONCE_KEY, timeout=min(0.2, max(0.02, timeout))
            )
            if nonce != self.nonce.encode("ascii"):
                raise RuntimeError("unexpected session nonce")
        except Exception as exc:
            self._fail_control(f"Store recovery failed after {operation}: {exc}")
            logger.warning(
                "Cannot restore collective Store after %s", operation, exc_info=True
            )

    def _run_attempt_impl(
        self,
        backend: str,
        global_ranks: Sequence[int],
        *,
        group_rank: int,
        timeout: float,
        op: str = "group attempt",
        on_commit: Any = None,
        on_before_join: Any = None,
        _state: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run one group-creation attempt with local-monotonic arbitration (S01).

        Publish OPEN and the token, wait for arrivals, prepare the payload,
        then collect unique join requests. Compare-and-set arbitrates commit
        vs abort. After commit every member must observe execute and acknowledge
        its own join id. The coordinator checks the full set before release.
        Deadlines are local monotonic budgets, independent of wall-clock skew.
        """
        if self._control_failure is not None:
            raise RuntimeError(
                f"{op}: the collective session control channel previously failed: "
                f"{self._control_failure}; tear down and re-initialize"
            )
        store = self._store
        if store is None:
            raise RuntimeError(
                f"{op}: the collective session host store is not available"
            )
        if self._closed:
            raise RuntimeError(f"{op}: the collective session is closed")
        ranks = tuple(int(r) for r in global_ranks)
        size = len(ranks)
        group_rank = int(group_rank)
        if size < 1 or not 0 <= group_rank < size:
            raise ValueError(
                f"{op}: invalid group_rank={group_rank} for group size {size}"
            )
        timeout = float(timeout)
        fp = member_fingerprint(ranks)
        base = f"xoscar/{self.nonce}/attempt/{backend}/{fp}"
        current_key = base + "/current_token"
        cache_key = self._attempt_token_cache_key(backend, ranks)
        # Short deadlines need proportionally shorter poll slices; do not use a
        # fixed 10 ms slice for 15-20 ms attempts (S03).
        poll = min(ATTEMPT_POLL_SECONDS, max(0.001, timeout / 8.0))
        grace = self._attempt_grace(timeout)
        ack_margin = max(0.05, min(grace, 0.25)) + 0.1

        def _check(keys, *, until_mono=None):
            """Existence check bounded by the caller's remaining local budget.

            Never pretend "absent" simply because little budget remains: when
            the deadline has not passed we issue the bounded CHECK with at
            least 1 ms (the store's representable granularity); only an
            already-expired budget returns False so the surrounding loop takes
            its normal deadline branch (S03).
            """
            if until_mono is None:
                return store_check(store, keys)
            remaining = until_mono - time.monotonic()
            if remaining <= 0:
                return False
            return store_check(store, keys, timeout=max(0.001, remaining))

        def _read(key, *, until_mono=None):
            """Bounded byte read for attempt records (R03-E/S04)."""
            if until_mono is None:
                return store_get_bytes(store, key)
            remaining = until_mono - time.monotonic()
            if remaining <= 0:
                remaining = 0.001
            return store_get_bytes(store, key, timeout=max(0.001, remaining))

        def _read_recovered(key, *, until_mono=None):
            """Bounded read-only decision/record read over a fresh connection.

            Q01: used only after a normal read/RPC failed and invalidated the
            primary TCPStore connection.  Reads the same key from the same
            server; never replays writes or re-registers the worker.  On
            success the native store installs the clean connection so later
            aborts/reads work again.  In-memory stores fall back to a normal
            read (they have no dead socket state).
            """
            if until_mono is None:
                return store_get_recovered(store, key)
            remaining = until_mono - time.monotonic()
            if remaining <= 0:
                remaining = 0.001
            return store_get_recovered(store, key, timeout=max(0.001, remaining))

        def _await_release(attempt, token, deadline):
            """Wait for the coordinator's token-scoped all-member barrier."""
            key = f"{attempt}/release"
            expected = token.encode("ascii")
            last_error = None
            while time.monotonic() < deadline:
                # Leave time for a clean connection if a reply is lost.
                probe_until = min(deadline, time.monotonic() + 0.25)
                try:
                    if not _check([key], until_mono=probe_until):
                        _sleep_until(deadline)
                        continue
                    value = _read(key, until_mono=probe_until)
                except Exception:
                    try:
                        value = _read_recovered(
                            key, until_mono=min(deadline, time.monotonic() + 0.25)
                        )
                    except Exception as exc:
                        last_error = exc
                        _sleep_until(deadline)
                        continue
                if value == expected:
                    return token
                raise _commit_inconsistency(
                    f"{op}: invalid release for attempt {token!r}"
                )
            raise _commit_inconsistency(
                f"{op}: no verified all-member release for attempt {token!r}; "
                "session failed, rebuild required"
            ) from last_error

        def _sleep_until(until_mono):
            remaining = until_mono - time.monotonic()
            if remaining > 0:
                time.sleep(min(poll, remaining))

        def _open_bytes(token):
            return json.dumps(
                {"decision": "open", "token": token},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")

        def _abort_bytes(token, reason):
            return json.dumps(
                {"decision": "abort", "token": token, "reason": str(reason)},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")

        def _commit_bytes(token, joins):
            return json.dumps(
                {
                    "decision": "commit",
                    "token": token,
                    "joins": {str(k): v for k, v in joins.items()},
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")

        def _parse_state(raw, what="decision", expected_token=None):
            try:
                record = json.loads(raw.decode("utf-8"))
            except Exception as e:
                raise ValueError(
                    f"{op}: invalid {what} record for attempt "
                    f"({type(e).__name__}: {e}; raw={raw[:120]!r})"
                ) from e
            if not isinstance(record, dict):
                raise ValueError(f"{op}: {what} record is not a JSON object")
            kind = record.get("decision")
            if kind not in ("open", "commit", "abort"):
                raise ValueError(f"{op}: malformed {what} record (decision={kind!r})")
            if expected_token is not None and record.get("token") != expected_token:
                raise ValueError(
                    f"{op}: {what} record token {record.get('token')!r} does "
                    f"not match the expected attempt token {expected_token!r}"
                )
            if kind == "commit":
                joins = record.get("joins")
                if not isinstance(joins, dict):
                    raise ValueError(f"{op}: commit record has no joins map")
            return record

        def _write_error(error_key, reason, timeout=None):
            try:
                store_set_bytes(
                    store, error_key, str(reason).encode("utf-8"), timeout=timeout
                )
            except Exception:  # noqa: BLE001 - diagnostic only
                pass

        def _terminal_error(record, token):
            kind = record.get("decision")
            if kind == "abort":
                reason = str(record.get("reason") or "group attempt aborted")
                return StoreTimeoutError(reason)
            return None

        def _commit_inconsistency(message):
            self._fail_control(message)
            return RuntimeError(message)

        if group_rank == 0:
            # ---- coordinator ------------------------------------------------
            # Q05: the attempt budget starts at entry and covers metadata /
            # token publication, the arrival handshake, ID preparation and the
            # final CAS.  Every control-plane write/CAS receives the remaining
            # budget (lock queue + send included by the native binding).
            coord_start = time.monotonic()
            coord_deadline = coord_start + timeout
            token_published_at = coord_start
            token = secrets.token_hex(16)
            req_id = secrets.token_hex(16)
            attempt = self.attempt_key(backend, ranks, token)
            meta_key = attempt + "/meta"
            decision_key = attempt + "/decision"
            execute_key = attempt + "/execute"
            error_key = attempt + "/error"
            open_bytes = _open_bytes(token)
            token_bytes = token.encode("ascii")
            meta = json.dumps(
                {"timeout": timeout, "token": token}, sort_keys=True
            ).encode("utf-8")
            join_keys = {r: f"{attempt}/join/{r}" for r in range(size)}
            arrive_keys = {r: f"{attempt}/arrive/{r}" for r in range(size)}
            joins: Dict[int, str] = {0: req_id}
            expected_joins: Dict[str, str] = {str(0): req_id}
            commit_bytes_ref: Dict[str, bytes] = {}

            def _remaining(deadline):
                return max(0.001, deadline - time.monotonic())

            def _set(key, payload, deadline):
                store_set_bytes(store, key, payload, timeout=_remaining(deadline))

            def _cas(key, expected, desired, deadline):
                return store_compare_set(
                    store,
                    key,
                    expected,
                    desired,
                    op=op,
                    timeout=_remaining(deadline),
                )

            def _abort_deadline():
                # Bounded best-effort control window after the attempt budget:
                # at most one grace period, capped to 250 ms, so a timeout
                # exits promptly (Q05 finite exit) while still letting peers
                # observe the abort decision.
                return time.monotonic() + max(0.03, min(grace, 0.25))

            def _abort_best_effort(reason: str):
                # Preparation failed. Preserve the original exception, but
                # resolve a lost CAS reply before declaring the session dead.
                deadline = _abort_deadline()
                desired = _abort_bytes(token, reason)
                try:
                    while True:
                        try:
                            raw = _cas(decision_key, open_bytes, desired, deadline)
                        except Exception:
                            raw = _read_recovered(decision_key, until_mono=deadline)
                        record = _parse_state(raw, expected_token=token)
                        if record["decision"] == "abort":
                            _write_error(
                                error_key, reason, timeout=_remaining(deadline)
                            )
                            return
                        if raw != open_bytes or time.monotonic() >= deadline:
                            raise RuntimeError("could not confirm preparation abort")
                        _sleep_until(deadline)
                except Exception as e:
                    self._fail_control(
                        f"{op}: failed to publish abort decision for attempt "
                        f"{token!r}: {type(e).__name__}: {e}"
                    )
                    logger.exception("failed to publish abort for attempt %s", token)

            def _handle_terminal_result(result, *, context):
                """Parse a terminal/compare_set result; return token only for a
                valid commit with exactly the expected join map."""
                try:
                    record = _parse_state(result, expected_token=token)
                except ValueError as e:
                    raise _commit_inconsistency(str(e)) from e
                err = _terminal_error(record, token)
                if err is not None:
                    _write_error(
                        error_key, str(err), timeout=_remaining(abort_verify_deadline)
                    )
                    raise err
                if record.get("decision") == "commit":
                    if (record.get("joins") or {}) == expected_joins:
                        return _execute_commit()
                    raise _commit_inconsistency(
                        f"{op}: commit decision for attempt {token!r} has an "
                        f"unexpected joins map; session marked failed for "
                        f"explicit rebuild"
                    )
                raise _commit_inconsistency(
                    f"{op}: {context} for attempt {token!r} returned "
                    f"inconsistent state {record!r}; session marked failed for "
                    f"explicit rebuild"
                )

            def _verify_after_rpc_failure(exc, *, context):
                """After an RPC error, read the terminal state before deciding.

                The server may have applied the compare_set even though its
                response was lost.  Q01: the transport error drops the store's
                primary client connection, so the decision read MUST fall back
                to a fresh, bounded, read-only recovery connection
                (``get_recovered``).  It never replays the commit and never
                re-registers the worker.  The Python side validates the record's
                attempt token + exact join map (the key path carries the
                session nonce); an unreadable/still-open state is a
                control-channel failure requiring a job-level watchdog/rebuild.
                """
                verify_deadline = time.monotonic() + grace
                last_ve: Optional[BaseException] = None
                while True:
                    try:
                        raw = _read(decision_key, until_mono=verify_deadline)
                        record = _parse_state(raw, expected_token=token)
                        last_ve = None
                        break
                    except Exception as normal_ve:
                        last_ve = normal_ve
                        # The normal read may have failed because the primary
                        # connection was dropped by the preceding RPC error.
                        # Try the independent read-only recovery connection.
                        try:
                            raw = _read_recovered(
                                decision_key, until_mono=verify_deadline
                            )
                            record = _parse_state(raw, expected_token=token)
                            last_ve = None
                            break
                        except Exception as recovered_ve:
                            last_ve = recovered_ve
                        now = time.monotonic()
                        if now >= verify_deadline:
                            break
                        time.sleep(min(0.01, max(0.0, verify_deadline - now)))
                if last_ve is not None:
                    raise self._control_error(
                        op,
                        f"{context} ({type(exc).__name__}: {exc}); verifying "
                        f"the terminal state failed "
                        f"({type(last_ve).__name__}: {last_ve})",
                        exc,
                    ) from exc
                if raw == commit_bytes_ref.get("bytes") or (
                    record.get("decision") == "commit"
                    and (record.get("joins") or {}) == expected_joins
                ):
                    return ("commit", record)
                err = _terminal_error(record, token)
                if err is not None:
                    try:
                        _write_error(
                            error_key, str(err), timeout=_remaining(verify_deadline)
                        )
                    except Exception:
                        pass
                    return ("abort", record)
                return ("open", record)

            abort_verify_deadline = time.monotonic() + grace

            def _execute_commit():
                """Publish execute, validate every ack and release the group."""
                exec_deadline = max(
                    time.monotonic() + ack_margin,
                    max(coord_start, token_published_at)
                    + timeout
                    + 2.0 * grace
                    + ack_margin,
                )
                # Attempt to publish execute.  A write failure is not fatal by
                # itself: if it actually landed, members will ack and those acks
                # prove visibility; if it did not land, no ack arrives.
                write_error: Optional[BaseException] = None
                try:
                    _set(
                        execute_key,
                        token_bytes,
                        min(
                            exec_deadline,
                            time.monotonic() + max(0.05, min(grace, 0.25)),
                        ),
                    )
                except Exception as e:
                    write_error = e

                missing_acks = set(range(1, size))
                if not missing_acks:
                    return token
                ack_keys = {r: f"{attempt}/ack/{r}" for r in range(1, size)}
                last_err: Optional[BaseException] = write_error
                while missing_acks and time.monotonic() < exec_deadline:
                    for r in list(missing_acks):
                        key = ack_keys[r]
                        raw_ack: Optional[bytes] = None
                        try:
                            try:
                                present = _check([key], until_mono=exec_deadline)
                                raw_ack = (
                                    _read(key, until_mono=exec_deadline)
                                    if present
                                    else None
                                )
                            except Exception as normal_e:
                                last_err = normal_e
                                # Primary connection may have been invalidated
                                # by the execute write failure: read acks over
                                # the independent recovery connection.
                                raw_ack = _read_recovered(
                                    key,
                                    until_mono=min(
                                        exec_deadline,
                                        time.monotonic() + max(0.05, min(grace, 0.25)),
                                    ),
                                )
                        except Exception as e:
                            last_err = e
                            raw_ack = None
                        if raw_ack is not None:
                            expected_ack = expected_joins.get(str(r))
                            if (
                                expected_ack is not None
                                and raw_ack == expected_ack.encode("ascii")
                            ):
                                missing_acks.discard(r)
                            else:
                                message = (
                                    f"{op}: control channel inconsistency: "
                                    f"ack for attempt {token!r} rank {r} does not "
                                    f"match its join request id; session marked "
                                    f"failed for explicit rebuild"
                                )
                                self._fail_control(message)
                                raise RuntimeError(message)
                    if not missing_acks:
                        break
                    now = time.monotonic()
                    if now >= exec_deadline:
                        break
                    _sleep_until(min(exec_deadline, now + max(poll, 0.005)))
                if not missing_acks and time.monotonic() < exec_deadline:
                    # SET is one-way. Confirm the release even when the send
                    # failed: the server may already have applied the write.
                    # Keep the same recovery window as the waiting members.
                    try:
                        _set(f"{attempt}/release", token_bytes, exec_deadline)
                    except Exception:
                        logger.debug("verifying uncertain group release", exc_info=True)
                    return _await_release(attempt, token, exec_deadline + grace)
                message = (
                    f"{op}: commit for attempt {token!r} was confirmed but not "
                    f"all acknowledgements were verified within the bounded "
                    f"window (missing acks from ranks "
                    f"{sorted(missing_acks)}; last error: "
                    f"{type(last_err).__name__ if last_err else 'none'}: "
                    f"{last_err}); coordinator did NOT enter native init; "
                    f"no release was issued; session marked failed for explicit rebuild"
                )
                self._fail_control(message)
                raise RuntimeError(message) from last_err

            def _coordinator_abort(reason):
                nonlocal abort_verify_deadline
                abort_deadline = _abort_deadline()
                abort_bytes = _abort_bytes(token, reason)
                try:
                    result = _cas(decision_key, open_bytes, abort_bytes, abort_deadline)
                except Exception as e:
                    abort_verify_deadline = time.monotonic() + grace
                    outcome = _verify_after_rpc_failure(
                        e, context="arbitrating abort after coordinator deadline"
                    )
                    if outcome[0] == "commit":
                        return _execute_commit()
                    if outcome[0] == "abort":
                        raise StoreTimeoutError(reason)
                    raise self._control_error(
                        op,
                        "arbitrating abort after coordinator deadline left the "
                        "decision open",
                        e,
                    ) from e
                abort_verify_deadline = time.monotonic() + grace
                if result == abort_bytes:
                    try:
                        _write_error(
                            error_key, reason, timeout=_remaining(abort_verify_deadline)
                        )
                    except Exception:
                        pass
                    raise StoreTimeoutError(reason)
                return _handle_terminal_result(
                    result, context="abort arbitration after coordinator deadline"
                )

            # Publish metadata + OPEN state + the attempt token FIRST.  Q02:
            # waiting members can now identify this round, including a
            # preparation failure that is about to be published as an abort.
            try:
                _set(meta_key, meta, coord_deadline)
                _set(decision_key, open_bytes, coord_deadline)
                _set(current_key, token.encode("ascii"), coord_deadline)
            except Exception as e:
                _abort_best_effort(f"{op}: failed to publish attempt initialization")
                raise self._control_error(
                    op, "publishing attempt metadata/token", e
                ) from e
            token_published_at = time.monotonic()
            with self._lock:
                self._attempt_tokens[cache_key] = token
            if _state is not None:
                _state["token"] = token

            # Q02: caller-confirmed participation for THIS token before any
            # risky preparation (NCCL get_unique_id).  A member that was
            # waiting for this round observes the live token and writes
            # arrive/<rank>; the coordinator cannot begin preparation until
            # every member has confirmed.  Members that never confirmed are
            # not part of this round.  A late member's first call after this
            # round failed sees a terminal old token and may join a newer
            # round; an already-waiting member fails with this round's reason
            # instead of silently joining the coordinator's next retry.
            missing_arrivals = list(range(1, size))
            while missing_arrivals:
                try:
                    for r in list(missing_arrivals):
                        if _check([arrive_keys[r]], until_mono=coord_deadline):
                            _read(arrive_keys[r], until_mono=coord_deadline)
                            missing_arrivals.remove(r)
                except Exception as e:
                    raise self._control_error(
                        op, "reading member participation confirmations", e
                    ) from e
                if not missing_arrivals:
                    break
                # Fast-fail if a member that already arrived aborted preparation.
                try:
                    if _check([error_key], until_mono=coord_deadline):
                        record = _parse_state(
                            _read(decision_key, until_mono=coord_deadline),
                            expected_token=token,
                        )
                        err = _terminal_error(record, token)
                        if err is not None:
                            raise err
                except StoreTimeoutError:
                    raise
                except Exception as e:
                    raise self._control_error(
                        op, "reading attempt abort state", e
                    ) from e
                now = time.monotonic()
                if now >= coord_deadline:
                    break
                _sleep_until(coord_deadline)
            if missing_arrivals:
                return _coordinator_abort(
                    f"{op}: timed out after {format(timeout, '.3f')}s waiting for member(s) "
                    f"{missing_arrivals} to confirm participation in group "
                    f"attempt (global_ranks={ranks}); the attempt is aborted "
                    f"for all members and no member entered native init"
                )
            if time.monotonic() >= coord_deadline:
                return _coordinator_abort(
                    f"{op}: timed out after {format(timeout, '.3f')}s before preparing "
                    f"the attempt after all members confirmed participation; "
                    f"the attempt is aborted for all members"
                )

            # Preparation (NCCL: publish the unique ID) runs only after every
            # member confirmed this round and is bounded by the attempt budget.
            if on_commit is not None:
                try:
                    on_commit(token, coord_deadline)
                except BaseException as e:
                    _abort_best_effort(
                        f"{op}: coordinator preparation failed before commit "
                        f"({type(e).__name__}: {e})"
                    )
                    raise
            if time.monotonic() >= coord_deadline:
                return _coordinator_abort(
                    f"{op}: timed out after {format(timeout, '.3f')}s during coordinator "
                    f"preparation; the attempt is aborted for all members"
                )
            try:
                _set(join_keys[0], req_id.encode("ascii"), coord_deadline)
            except Exception as e:
                _abort_best_effort(f"{op}: failed to publish coordinator join")
                raise self._control_error(
                    op, "publishing coordinator join request", e
                ) from e

            missing = list(range(1, size))
            while missing:
                try:
                    for r in list(missing):
                        if _check([join_keys[r]], until_mono=coord_deadline):
                            raw = _read(join_keys[r], until_mono=coord_deadline)
                            try:
                                joins[r] = raw.decode("ascii")
                            except UnicodeDecodeError as e:
                                raise RuntimeError(
                                    f"{op}: invalid join request id from rank "
                                    f"{r}: {raw!r}"
                                ) from e
                            missing.remove(r)
                except Exception as e:
                    raise self._control_error(
                        op, "reading member readiness/join requests", e
                    ) from e
                if not missing:
                    break
                # Fast-fail: a member that failed local preparation (S02) or
                # gave up writes an atomic abort + error marker.  Don't wait
                # for the full join budget (which may be the 300 s default)
                # when the attempt is already terminally aborted.
                try:
                    if _check([error_key], until_mono=coord_deadline):
                        record = _parse_state(
                            _read(decision_key, until_mono=coord_deadline),
                            expected_token=token,
                        )
                        err = _terminal_error(record, token)
                        if err is not None:
                            _write_error(
                                error_key, str(err), timeout=_remaining(coord_deadline)
                            )
                            raise err
                except StoreTimeoutError:
                    raise
                except Exception as e:
                    raise self._control_error(
                        op, "reading attempt abort state", e
                    ) from e
                now = time.monotonic()
                if now >= coord_deadline:
                    break
                _sleep_until(coord_deadline)

            expected_joins.clear()
            expected_joins.update({str(k): v for k, v in joins.items()})

            now = time.monotonic()
            # Re-check both state and local deadline just before publishing.
            if not missing and now <= coord_deadline:
                commit_bytes = _commit_bytes(token, joins)
                commit_bytes_ref["bytes"] = commit_bytes
                try:
                    result = _cas(
                        decision_key, open_bytes, commit_bytes, coord_deadline
                    )
                except Exception as e:
                    # The server may have applied the commit before the
                    # response was lost: verify via the recovery connection.
                    abort_verify_deadline = time.monotonic() + grace
                    outcome = _verify_after_rpc_failure(
                        e, context="publishing the commit decision"
                    )
                    if outcome[0] == "commit":
                        return _execute_commit()
                    if outcome[0] == "abort":
                        raise StoreTimeoutError(
                            str(outcome[1].get("reason") or "group attempt aborted")
                        )
                    return _coordinator_abort(
                        f"{op}: commit RPC failed ({type(e).__name__}: {e}) "
                        f"and the decision is still open; aborting the attempt"
                    )
                if result == commit_bytes:
                    return _execute_commit()
                abort_verify_deadline = time.monotonic() + grace
                return _handle_terminal_result(
                    result, context="lost commit arbitration"
                )

            reason = (
                f"{op}: timed out after {format(timeout, '.3f')}s waiting for member(s) "
                f"{missing} to join group attempt (global_ranks={ranks}); the "
                f"attempt is aborted for all members and no member entered "
                f"native init"
            )
            return _coordinator_abort(reason)

        # ---- member path ----------------------------------------------------
        start = time.monotonic()
        local_deadline = start + timeout
        while True:
            with self._lock:
                last = self._attempt_tokens.get(cache_key)
            token = None  # type: ignore[assignment]
            while True:
                try:
                    if _check([current_key], until_mono=local_deadline):
                        raw = _read(current_key, until_mono=local_deadline)
                        candidate = raw.decode("ascii")
                        if candidate and candidate != last:
                            token = candidate
                            break
                except StoreTimeoutError:
                    pass
                except Exception as e:
                    raise self._control_error(
                        op, "observing the current attempt token", e
                    ) from e
                now = time.monotonic()
                if now >= local_deadline:
                    raise StoreTimeoutError(
                        f"{op}: timed out after {format(timeout, '.3f')}s waiting for a live "
                        f"group attempt token under store key {current_key!r} "
                        f"(last observed token: {last!r})"
                    )
                _sleep_until(local_deadline)
            token_observed = time.monotonic()
            # The post-token budget is measured from when this member actually
            # observed the attempt token, mirroring the coordinator's join-wait
            # deadline (which starts after token publication).  Its give-up is
            # therefore never earlier than the coordinator's deadline + grace.
            member_deadline = max(local_deadline, token_observed + timeout)
            give_up_deadline = member_deadline + grace
            with self._lock:
                self._attempt_tokens[cache_key] = token
            attempt = self.attempt_key(backend, ranks, token)
            meta_key = attempt + "/meta"
            decision_key = attempt + "/decision"
            error_key = attempt + "/error"
            join_key = f"{attempt}/join/{group_rank}"
            arrive_key = f"{attempt}/arrive/{group_rank}"
            execute_key = f"{attempt}/execute"
            open_bytes = _open_bytes(token)
            token_bytes = token.encode("ascii")
            state_record: Optional[Dict[str, Any]] = None

            def _member_await_execute():
                """Q01: after reading a commit, wait for coordinator execute.

                The coordinator writes execute only after it CONFIRMED the
                commit (CAS success or verified recovery read).  If commit was
                applied but its response was lost and the coordinator cannot
                recover/confirm it, execute is never written: members must fail
                here instead of entering native init alone (all-zero
                constructors; job-level failure/rebuild required).
                """
                # Members' execute wait is shorter than the coordinator's
                # ack window (coord_start + timeout + 2*grace + margin): a
                # global store GET stall that members survive is also survived
                # by the coordinator; if members time out they never ack and
                # the coordinator therefore cannot enter alone.
                deadline = give_up_deadline + grace
                last_err: Optional[BaseException] = None
                while True:
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    slice_deadline = min(deadline, now + max(0.02, min(grace, 0.25)))
                    raw_exec: Optional[bytes] = None
                    try:
                        raw_exec = _read(execute_key, until_mono=slice_deadline)
                    except Exception as first_e:
                        last_err = first_e
                        try:
                            raw_exec = _read_recovered(
                                execute_key, until_mono=slice_deadline
                            )
                        except Exception as rec_e:
                            last_err = rec_e
                            raw_exec = None
                    if raw_exec == token_bytes:
                        # A verified local ack says nothing about the other
                        # members. The coordinator must validate the entire
                        # set before any of us can enter native construction.
                        try:
                            store_set_bytes(
                                store,
                                f"{attempt}/ack/{group_rank}",
                                req_id.encode("ascii"),
                                timeout=max(0.001, deadline - time.monotonic()),
                            )
                        except Exception:
                            # The ack may have been applied despite the error.
                            logger.debug("uncertain execute ack", exc_info=True)
                        return _await_release(
                            attempt, token, deadline + ack_margin + grace
                        )
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    _sleep_until(min(deadline, now + max(poll, 0.005)))
                message = (
                    f"{op}: commit decision for attempt {token!r} was observed "
                    f"but the coordinator's execute confirmation was not "
                    f"observed; refusing to enter native init alone. Session "
                    f"marked failed for explicit rebuild (job-level watchdog "
                    f"required if peer processes are stuck in native init)"
                )
                self._fail_control(message)
                raise RuntimeError(message) from last_err

            try:
                if not _check([meta_key], until_mono=member_deadline):
                    now = time.monotonic()
                    if now >= member_deadline:
                        raise StoreTimeoutError(
                            f"{op}: timed out after {format(timeout, '.3f')}s waiting for "
                            f"metadata of attempt {token!r}"
                        )
                    _sleep_until(member_deadline)
                    continue
                _read(meta_key, until_mono=member_deadline)
                state_record = _parse_state(
                    _read(decision_key, until_mono=member_deadline),
                    expected_token=token,
                )
            except StoreTimeoutError:
                raise
            except Exception as e:
                raise self._control_error(
                    op, f"reading metadata/decision of attempt {token!r}", e
                ) from e

            assert state_record is not None
            if state_record.get("decision") != "open":
                # R02: already-decided (failed/superseded) token: never join it;
                # wait for a newer attempt within our remaining local budget.
                now = time.monotonic()
                if now >= local_deadline:
                    raise StoreTimeoutError(
                        f"{op}: timed out after {format(timeout, '.3f')}s; latest group "
                        f"attempt token {token!r} is already decided "
                        f"({state_record.get('decision')!r}) and no newer "
                        f"attempt was published"
                    )
                _sleep_until(local_deadline)
                continue

            now = time.monotonic()
            if now >= member_deadline:
                raise StoreTimeoutError(
                    f"{op}: timed out after {format(timeout, '.3f')}s before joining group "
                    f"attempt {token!r} (local deadline expired)"
                )

            # Q02: confirm participation in THIS attempt before any preparation.
            # The coordinator waits for every member's arrive/<rank> before it
            # calls NCCL get_unique_id.  Therefore a member that observed this
            # live token is tied to this round: if preparation fails, the
            # coordinator's abort is visible to it and it fails with the same
            # reason instead of silently joining a later retry.  A late member
            # that starts after this round failed sees a terminal old token and
            # may join the coordinator's newer waiting round.
            try:
                store_set_bytes(
                    store,
                    arrive_key,
                    b"1",
                    timeout=max(0.001, member_deadline - time.monotonic()),
                )
            except Exception as e:
                # SET is write-only; if it failed, verify via the independent
                # read-only recovery connection whether the marker landed.
                try:
                    got_arrive = _read_recovered(
                        arrive_key,
                        until_mono=min(
                            give_up_deadline,
                            time.monotonic() + max(0.05, min(grace, 0.25)),
                        ),
                    )
                except Exception as ve:
                    raise self._control_error(
                        op,
                        f"confirming participation in attempt {token!r} "
                        f"({type(e).__name__}: {e}); verifying arrival via "
                        f"recovery read failed ({type(ve).__name__}: {ve})",
                        e,
                    ) from e
                if got_arrive != b"1":
                    raise self._control_error(
                        op,
                        f"confirming participation in attempt {token!r}",
                        e,
                    ) from e
            if _state is not None:
                _state["token"] = token

            if time.monotonic() >= member_deadline:
                reason = (
                    f"{op}: member rank {group_rank} timed out after "
                    f"{format(timeout, '.3f')}s before local preparation of attempt "
                    f"{token!r}; atomically aborting the attempt so no subset "
                    f"enters native init"
                )
                try:
                    store_compare_set(
                        store,
                        decision_key,
                        open_bytes,
                        _abort_bytes(token, reason),
                        op=op,
                        timeout=max(0.001, min(grace, 0.25)),
                    )
                except Exception:
                    pass
                raise StoreTimeoutError(reason)

            # S02: perform all local preparation (NCCL: read/validate/cache the
            # unique ID) BEFORE publishing our commit-readiness (join).  If this
            # fails the attempt is atomically aborted and nobody constructs.
            if on_before_join is not None:
                try:
                    on_before_join(token, member_deadline)
                except BaseException as e:
                    reason = (
                        f"{op}: member rank {group_rank} preparation failed "
                        f"before joining attempt {token!r}: "
                        f"{type(e).__name__}: {e}"
                    )
                    abort_deadline = time.monotonic() + max(0.03, min(grace, 0.25))
                    try:
                        store_compare_set(
                            store,
                            decision_key,
                            open_bytes,
                            _abort_bytes(token, reason),
                            op=op,
                            timeout=max(0.001, abort_deadline - time.monotonic()),
                        )
                        _write_error(
                            error_key,
                            reason,
                            timeout=max(0.001, abort_deadline - time.monotonic()),
                        )
                    except Exception as abort_exc:
                        self._fail_control(
                            f"{op}: failed to publish abort after member "
                            f"preparation failure for attempt {token!r}: "
                            f"{type(abort_exc).__name__}: {abort_exc}"
                        )
                        logger.exception(
                            "failed to publish abort after member preparation "
                            "failure for attempt %s",
                            token,
                        )
                    raise

            if time.monotonic() >= member_deadline:
                reason = (
                    f"{op}: member rank {group_rank} timed out after "
                    f"{format(timeout, '.3f')}s during local preparation of attempt "
                    f"{token!r}; atomically aborting the attempt"
                )
                try:
                    store_compare_set(
                        store,
                        decision_key,
                        open_bytes,
                        _abort_bytes(token, reason),
                        op=op,
                        timeout=max(0.001, min(grace, 0.25)),
                    )
                except Exception:
                    pass
                raise StoreTimeoutError(reason)

            req_id = secrets.token_hex(16)
            req_bytes = req_id.encode("ascii")
            try:
                store_set_bytes(
                    store,
                    join_key,
                    req_bytes,
                    timeout=max(0.001, member_deadline - time.monotonic()),
                )
            except Exception as e:
                # The SET may have been applied by the store before its
                # response was lost.  Verify before declaring a control
                # failure: if our join request is present, proceed to wait
                # for the decision (auditor S01 scenario 3 / Q01).  Use the
                # independent read-only recovery connection when the normal
                # one was invalidated by the transport error.
                try:
                    present = _check([join_key], until_mono=give_up_deadline)
                    got = (
                        _read(join_key, until_mono=give_up_deadline)
                        if present
                        else None
                    )
                except Exception:
                    try:
                        got = _read_recovered(
                            join_key,
                            until_mono=min(
                                give_up_deadline,
                                time.monotonic() + max(0.05, min(grace, 0.25)),
                            ),
                        )
                    except Exception as ve:
                        raise self._control_error(
                            op,
                            f"publishing join request for attempt {token!r} "
                            f"({type(e).__name__}: {e}); verifying whether the "
                            f"SET applied failed via recovery read "
                            f"({type(ve).__name__}: {ve})",
                            e,
                        ) from e
                if got != req_bytes:
                    raise self._control_error(
                        op, f"publishing join request for attempt {token!r}", e
                    ) from e
                # verified applied: continue as if SET succeeded

            # Wait for the single terminal state.  When our local timeout+grace
            # expires, attempt an atomic abort; if someone committed first, the
            # failed compare_set returns that commit and we MUST honour it
            # (including our request id) instead of splitting the member set.
            # If a read fails because the primary TCPStore connection was
            # invalidated, decision reads use the independent read-only
            # recovery connection (Q01) rather than declaring a split.
            abort_attempted = False
            resolution_deadline = give_up_deadline + grace
            arb_error: Optional[BaseException] = None
            abort_bytes = b""
            abort_reason_text = ""
            while True:
                read_until = (
                    resolution_deadline if abort_attempted else give_up_deadline
                )
                decision_raw: Optional[bytes] = None
                try:
                    decision_raw = _read(decision_key, until_mono=read_until)
                except StoreTimeoutError:
                    decision_raw = None
                except Exception as first_e:
                    try:
                        decision_raw = _read_recovered(
                            decision_key, until_mono=read_until
                        )
                    except Exception as rec_e:
                        raise self._control_error(
                            op,
                            f"reading the decision of attempt {token!r} "
                            f"({type(first_e).__name__}: {first_e}); recovery "
                            f"read failed ({type(rec_e).__name__}: {rec_e})",
                            first_e,
                        ) from first_e
                decision_record: Optional[Dict[str, Any]] = None
                if decision_raw is not None:
                    try:
                        decision_record = _parse_state(
                            decision_raw, expected_token=token
                        )
                    except ValueError as e:
                        message = str(e)
                        raise _commit_inconsistency(message) from e
                if decision_record is not None:
                    kind = decision_record.get("decision")
                    if kind == "commit":
                        commit_joins = decision_record.get("joins") or {}
                        if commit_joins.get(str(group_rank)) == req_id:
                            return _member_await_execute()
                        message = (
                            f"{op}: control channel inconsistency: commit "
                            f"decision for attempt {token!r} does not include "
                            f"this member's join request id (rank {group_rank}, "
                            f"request {req_id}); session marked failed for "
                            f"explicit rebuild"
                        )
                        raise _commit_inconsistency(message)
                    if kind == "abort":
                        raise StoreTimeoutError(
                            str(
                                decision_record.get("reason") or "group attempt aborted"
                            )
                        )
                now = time.monotonic()
                if not abort_attempted:
                    if now < give_up_deadline:
                        _sleep_until(give_up_deadline)
                        continue
                    abort_attempted = True
                    reason = (
                        f"{op}: member rank {group_rank} did not observe a "
                        f"terminal decision for attempt {token!r} within local "
                        f"timeout {format(timeout, '.3f')}s + grace {format(grace, '.3f')}s (joined "
                        f"as request {req_id}); atomically aborting the attempt "
                        f"so no subset enters native init"
                    )
                    abort_reason_text = reason
                    abort_bytes = _abort_bytes(token, reason)
                    try:
                        result = store_compare_set(
                            store,
                            decision_key,
                            open_bytes,
                            abort_bytes,
                            op=op,
                            timeout=max(0.001, resolution_deadline - time.monotonic()),
                        )
                    except Exception as e:
                        arb_error = e
                        result = None
                    if result is not None:
                        if result == abort_bytes:
                            _write_error(
                                error_key,
                                reason,
                                timeout=max(
                                    0.001,
                                    resolution_deadline - time.monotonic(),
                                ),
                            )
                            raise StoreTimeoutError(reason)
                        try:
                            result_record = _parse_state(result, expected_token=token)
                        except ValueError as e:
                            raise _commit_inconsistency(str(e)) from e
                        kind = result_record.get("decision")
                        if kind == "abort":
                            abort_reason = str(result_record.get("reason") or reason)
                            _write_error(
                                error_key,
                                abort_reason,
                                timeout=max(
                                    0.001,
                                    resolution_deadline - time.monotonic(),
                                ),
                            )
                            raise StoreTimeoutError(abort_reason)
                        if kind == "commit":
                            commit_joins = result_record.get("joins") or {}
                            if commit_joins.get(str(group_rank)) == req_id:
                                # Commit won the race: all participants enter.
                                return _member_await_execute()
                            message = (
                                f"{op}: control channel inconsistency: commit "
                                f"decision for attempt {token!r} does not include "
                                f"this member's join request id (rank "
                                f"{group_rank}, request {req_id}); session marked "
                                f"failed for explicit rebuild"
                            )
                            raise _commit_inconsistency(message)
                        arb_error = RuntimeError(
                            f"compare_set returned non-terminal state "
                            f"{result_record!r}"
                        )
                    # Abort RPC failed or was inconclusive: do not fail the
                    # control channel yet; verify/await the decision through
                    # the resolution grace (the abort may have been applied, or
                    # a late coordinator commit may win).
                    now = time.monotonic()
                    if now >= resolution_deadline:
                        err = arb_error or RuntimeError(
                            "decision remained open after abort arbitration"
                        )
                        raise self._control_error(
                            op,
                            f"arbitrating abort after local deadline of attempt "
                            f"{token!r}",
                            err,
                        ) from err
                    _sleep_until(min(resolution_deadline, now + poll))
                    continue
                # Abort already attempted and the decision is still open.
                if now >= resolution_deadline:
                    err = arb_error or RuntimeError(
                        "decision remained open after abort arbitration"
                    )
                    raise self._control_error(
                        op,
                        f"arbitrating abort after local deadline of attempt "
                        f"{token!r}",
                        err,
                    ) from err
                # R-2: retry the idempotent open->abort arbitration inside the
                # resolution window too.  If the first abort RPC was lost
                # before applying, a retry can still win and make a delayed
                # coordinator commit fail for everyone; if the commit wins
                # first, compare_set returns it and we honour it (all enter).
                try:
                    retry_result = store_compare_set(
                        store,
                        decision_key,
                        open_bytes,
                        abort_bytes,
                        op=op,
                        timeout=max(0.001, resolution_deadline - time.monotonic()),
                    )
                except Exception as e:
                    arb_error = e
                    retry_result = None
                if retry_result is not None:
                    if retry_result == abort_bytes:
                        _write_error(
                            error_key,
                            abort_reason_text,
                            timeout=max(0.001, resolution_deadline - time.monotonic()),
                        )
                        raise StoreTimeoutError(abort_reason_text)
                    try:
                        result_record = _parse_state(retry_result, expected_token=token)
                    except ValueError as e:
                        raise _commit_inconsistency(str(e)) from e
                    kind = result_record.get("decision")
                    if kind == "abort":
                        abort_reason = str(
                            result_record.get("reason") or abort_reason_text
                        )
                        _write_error(
                            error_key,
                            abort_reason,
                            timeout=max(0.001, resolution_deadline - time.monotonic()),
                        )
                        raise StoreTimeoutError(abort_reason)
                    if kind == "commit":
                        commit_joins = result_record.get("joins") or {}
                        if commit_joins.get(str(group_rank)) == req_id:
                            return _member_await_execute()
                        message = (
                            f"{op}: control channel inconsistency: commit "
                            f"decision for attempt {token!r} does not include "
                            f"this member's join request id (rank {group_rank}, "
                            f"request {req_id}); session marked failed for "
                            f"explicit rebuild"
                        )
                        raise _commit_inconsistency(message)
                    arb_error = RuntimeError(
                        f"compare_set returned non-terminal state " f"{result_record!r}"
                    )
                _sleep_until(min(resolution_deadline, time.monotonic() + poll))

    # -- env restore bookkeeping ------------------------------------------
    def track_env(self, key: str, written_value: str, previous_value: Any) -> None:
        """Remember a value this session wrote so ``close()`` can restore it."""
        with self._lock:
            if key in self._env_records:
                return
            self._env_records[key] = (previous_value, written_value)

    def restore_env(self) -> None:
        """Restore env vars written by this session if they still hold our value."""
        with self._lock:
            records = list(self._env_records.items())
            self._env_records.clear()
        for key, (previous, written) in records:
            if os.environ.get(key) != written:
                continue
            if previous is _MISSING or previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    # -- transport device (Gloo) ------------------------------------------
    def get_device(self) -> Any:
        """Return the session's shared Gloo transport device (built lazily)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("collective session is closed")
            if self._device is None:
                if is_linux():
                    attr = xp.transport.tcp.attr(self._local_ip)  # type: ignore[attr-defined]
                    self._device = xp.transport.tcp.CreateDevice(attr)  # type: ignore[call-arg,arg-type]
                else:
                    if (
                        hasattr(xp, "transport_uv_available")
                        and not xp.transport_uv_available()
                    ):
                        raise RuntimeError(
                            "the Gloo libuv transport is not available in this build"
                        )
                    attr = xp.transport.uv.attr(self._local_ip)  # type: ignore[attr-defined]
                    self._device = xp.transport.uv.CreateDevice(attr)  # type: ignore[attr-defined]
            return self._device

    # -- group registry ----------------------------------------------------
    def _check_open(self, op: str) -> None:
        if self._control_failure is not None:
            raise RuntimeError(
                f"{op}: the collective session control channel failed: "
                f"{self._control_failure}; destroy_process_group()/session.close() "
                f"and re-initialize to rebuild the session explicitly"
            )
        if self._closed:
            raise RuntimeError(
                f"{op}: the collective session is closed; call init_process_group() "
                f"again to start a new session"
            )

    def _known_groups(self) -> List[str]:
        return sorted(self._groups)

    def get(self, name: str) -> Any:
        """Return a live registered process group or raise a clear error."""
        with self._lock:
            pg = self._groups.get(name)
            known = sorted(self._groups) if pg is None else None
            closed = self._closed
            failure = self._control_failure
        if failure is not None:
            raise RuntimeError(
                f"the collective session control channel failed: {failure}; "
                f"destroy the session and re-initialize to rebuild it"
            )
        if closed:
            # Q03: closing is a linearization point.  Existing group handles
            # (even ones already returned to callers) must not accept new work
            # while close is waiting for builders/rollback or draining; they
            # were switched to "draining" at the start of close.
            raise RuntimeError(
                f"the collective session is closing/closed; process group "
                f"{name!r} no longer accepts new work"
            )
        if pg is None:
            raise ValueError(
                f"unknown process group {name!r}; available groups: "
                f"{known if known else '[] (none created)'}"
            )
        if getattr(pg, "closed", False):
            raise RuntimeError(
                f"process group {name!r} is closed; create a new group or re-initialize "
                f"the collective session"
            )
        return pg

    def has(self, name: str) -> bool:
        with self._lock:
            pg = self._groups.get(name)
            return (
                self._control_failure is None
                and not self._closed
                and pg is not None
                and not getattr(pg, "closed", False)
            )

    def _register(self, name: str, pg: Any) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    f"collective session is closed; cannot register {name!r}"
                )
            self._groups[name] = pg

    def _build_group(
        self,
        name: str,
        global_ranks: Sequence[int],
        group_rank: int,
        pg_options: Any,
        generation: int,
    ) -> Any:
        global_ranks = tuple(int(r) for r in global_ranks)
        group_size = len(global_ranks)
        if self._backend == "gloo":
            from .process_group import ProcessGroupGloo

            pg: Any = ProcessGroupGloo(
                self._local_ip,
                int(group_rank),
                group_size,
                group_name=name,
                pg_options=pg_options,
                session=self,
                global_ranks=global_ranks,
                generation=generation,
            )
        elif self._backend == "nccl":
            from .process_group import ProcessGroupNCCL

            pg = ProcessGroupNCCL(
                self._local_ip,
                int(group_rank),
                self._device_id,  # type: ignore[arg-type]
                group_size,
                group_name=name,
                pg_options=pg_options,
                session=self,
                global_ranks=global_ranks,
                generation=generation,
                cupy_module=self._cupy_module,
            )
        else:  # pragma: no cover - validated in __init__
            raise NotImplementedError(f"unsupported backend {self._backend!r}")
        return pg

    # -- Q06: bounded attempt-record retention -----------------------------
    def _delete_attempt_keys(
        self, attempt: str, ranks: Sequence[int], deadline: float
    ) -> bool:
        """Best-effort deletion of all control records under ``attempt/``.

        Prefers a single server-side prefix delete (covers Gloo rendezvous keys
        too); falls back to the known protocol keys for stores without it.
        Returns True when the cleanup call(s) completed without error.
        """
        store = self._store
        if store is None:
            return False
        remaining = max(0.001, deadline - time.monotonic())
        delete_prefix = getattr(store, "delete_prefix", None)
        if callable(delete_prefix):
            store_delete_prefix(store, attempt + "/", timeout=remaining)
            return True
        keys = [
            attempt + "/meta",
            attempt + "/decision",
            attempt + "/execute",
            attempt + "/release",
            attempt + "/error",
            attempt + "/nccl_id",
        ]
        for r in range(len(ranks)):
            keys.extend(
                [
                    f"{attempt}/join/{r}",
                    f"{attempt}/arrive/{r}",
                    f"{attempt}/ack/{r}",
                    f"{attempt}/done/{r}",
                ]
            )
        for key in keys:
            if time.monotonic() >= deadline:
                return False
            store_delete_key(
                store, key, timeout=max(0.001, deadline - time.monotonic())
            )
        return True

    def _remember_attempt_and_prune(
        self,
        backend: str,
        global_ranks: Sequence[int],
        token: str,
        *,
        keep_deadline: float,
    ) -> None:
        """Record a new attempt token and purge safely obsolete old attempts.

        Q06 policy: an old attempt is deleted when **every** member wrote its
        ``done/<rank>`` marker (it has consumed the terminal decision; Q01's
        recovery reads are finished) or when it falls outside the hard
        ``MAX_RETAINED_ATTEMPTS`` window.  The just-created token is never
        pruned.  Cleanup is best-effort and bounded by ``keep_deadline``.
        """
        ranks = tuple(int(r) for r in global_ranks)
        cache_key = self._attempt_token_cache_key(backend, ranks)
        with self._lock:
            history = self._attempt_history.setdefault(cache_key, [])
            if token not in history:
                history.append(token)
            old_tokens = list(history[:-1])
            total = len(history)
        if not old_tokens or self._store is None:
            return
        for idx, old_token in enumerate(old_tokens):
            if time.monotonic() >= keep_deadline:
                break
            attempt = self.attempt_key(backend, ranks, old_token)
            over_cap = idx < total - MAX_RETAINED_ATTEMPTS
            all_done = False
            if not over_cap:
                done_keys = [f"{attempt}/done/{r}" for r in range(len(ranks))]
                all_done = store_check(
                    self._store,
                    done_keys,
                    timeout=max(0.001, min(0.05, keep_deadline - time.monotonic())),
                )
            if not (all_done or over_cap):
                continue
            if not self._delete_attempt_keys(attempt, ranks, keep_deadline):
                continue
            with self._lock:
                history_after = self._attempt_history.get(cache_key)
                if history_after is not None and old_token in history_after:
                    history_after.remove(old_token)

    def _start_build(self, name: str, op: str, wait_deadline: float) -> Tuple[str, Any]:
        """Reserve a group name for building without holding the registry lock.

        Returns ``("existing", pg)`` or ``("build", generation)``.  A second
        caller for the same name waits (bounded) for the first build to finish,
        then re-checks registry/closed state.  The blocking rendezvous/native
        init of ``_build_group`` runs outside ``self._lock`` (R05).
        """
        while True:
            with self._cond:
                self._check_open(op)
                pg = self._groups.get(name)
                if pg is not None:
                    state = getattr(pg, "state", None)
                    if state == "open":
                        return ("existing", pg)
                    if state == "draining":
                        raise RuntimeError(
                            f"{op}: process group {name!r} is still "
                            f"draining/closing; retry destroy_process_group({name!r}) "
                            f"before recreating it"
                        )
                    self._groups.pop(name, None)
                if name in self._building or name in self._rolling_back:
                    remaining = wait_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"{op}: timed out after {format(self._timeout, '.3f')}s waiting for "
                            f"another caller's in-progress creation of group {name!r}"
                        )
                    self._cond.wait(min(remaining, 0.05))
                    continue
                generation = self.next_generation(name)
                self._building[name] = generation
                return ("build", generation)

    def _abort_build(self, name: str, generation: int) -> None:
        with self._cond:
            if self._building.get(name) == generation:
                self._building.pop(name, None)
            self._cond.notify_all()

    def _finish_build(self, name: str, generation: int, pg: Any, op: str) -> None:
        with self._cond:
            rollback = self._closed or self._control_failure is not None
            if self._building.get(name) == generation:
                self._building.pop(name, None)
            if rollback:
                # S05: keep the built-but-unregistered group visible as
                # "rolling back" until close has actually completed pg.close()
                # under its own absolute deadline.  Close must not report
                # success or clear the store while this cleanup is pending.
                self._rolling_back[name] = (generation, pg)
            else:
                self._groups[name] = pg
            self._cond.notify_all()
        if rollback:
            raise RuntimeError(
                f"{op}: the collective session was closed/failed while group "
                f"{name!r} was being created; the partially created group was "
                f"rolled back and not registered (close is finishing its "
                f"cleanup under the session deadline)"
            )

    def _build_and_finish(
        self,
        name: str,
        global_ranks: Sequence[int],
        group_rank: int,
        pg_options: Any,
        generation: int,
        op: str,
    ) -> Any:
        try:
            pg = self._build_group(
                name, global_ranks, group_rank, pg_options, generation
            )
        except BaseException as e:
            self._abort_build(name, generation)
            logger.debug("group %r build failed", name, exc_info=True)
            # Same-port retry: a failed attempt may have raised from deep in
            # the protocol where frames still referenced the TCPStore (or its
            # closures).  A retained exception/traceback would keep the store
            # server socket alive and make an immediate retry on the same port
            # fail to bind.  Keep the type/message, drop the inner frames and
            # exception chain.
            e.__traceback__ = None
            e.__context__ = None
            e.__cause__ = None
            # Before Python 3.11 a bare raise restores the original traceback,
            # including frames that can keep the failed TCPStore alive.
            raise e from None
        self._finish_build(name, generation, pg, op)
        return pg

    def create_default_group(self, pg_options: Any = None) -> Any:
        """Create (or return) the default group covering all world ranks."""
        op = "create_default_group"
        wait_deadline = time.monotonic() + self._timeout
        kind, value = self._start_build(DEFAULT_GROUP_NAME, op, wait_deadline)
        if kind == "existing":
            return value
        generation = value
        options = pg_options if pg_options is not None else self._pg_options
        return self._build_and_finish(
            DEFAULT_GROUP_NAME,
            tuple(range(self._world_size)),
            self._rank,
            options,
            generation,
            op,
        )

    def create_subgroup(
        self, ranks: Sequence[int], pg_options: Any = None
    ) -> Optional[str]:
        """Create a subgroup for ``ranks``; returns the handle or ``None`` if non-member.

        ``ranks`` are global ranks; members are sorted to derive group ranks.
        Repeating creation for the same live member set returns the same handle.
        """
        global_ranks = tuple(sorted(int(r) for r in ranks))
        op = "create_subgroup"
        with self._lock:
            self._check_open(op)
        if self._rank not in global_ranks:
            # Non-members never touch subgroup keys or consume generations.
            return None
        if len(global_ranks) == self._world_size:
            self.create_default_group(pg_options=pg_options)
            return DEFAULT_GROUP_NAME
        name = group_name_for(self._backend, global_ranks)
        wait_deadline = time.monotonic() + self._timeout
        kind, value = self._start_build(name, op, wait_deadline)
        if kind == "existing":
            return name
        generation = value
        group_rank = global_ranks.index(self._rank)
        self._build_and_finish(
            name, global_ranks, group_rank, pg_options, generation, op
        )
        return name

    def drop(self, name: str, timeout: Optional[float] = None) -> bool:
        """Drain, close and unregister one group (idempotent).

        The registry entry is kept until the group has fully closed, so a
        close timeout (the in-flight native call is still owning the
        workspace/context) can be retried with another ``drop(name)``.  The
        group stops accepting new work as soon as draining begins.  The
        deadline starts when ``drop`` is entered (R05: lock/build waits are
        included in the same budget).
        """
        effective_timeout = (
            self._timeout
            if timeout is None
            else _positive_timeout(timeout, name="timeout", op="session.drop")
        )
        deadline = time.monotonic() + effective_timeout
        with self._lock:
            if self._closed:
                return False
            pg = self._groups.get(name)
        if pg is None:
            return False
        remaining = max(0.0, deadline - time.monotonic())
        try:
            pg.close(timeout=remaining)
        except BaseException:
            if getattr(pg, "state", None) == "closed":
                with self._lock:
                    if self._groups.get(name) is pg:
                        self._groups.pop(name, None)
            raise
        with self._lock:
            if self._groups.get(name) is pg:
                self._groups.pop(name, None)
        return True

    # -- teardown ----------------------------------------------------------
    def close(self, timeout: Optional[float] = None) -> None:
        """Idempotent full teardown; one absolute deadline includes everything.

        The absolute deadline is established at entry and covers waiting for a
        concurrent closer (owner), the registry lock, in-progress group builds
        (which finish and roll back, R05), executor/NCCL drains and store/env
        cleanup.  Another concurrent ``close(timeout)`` waits only until its own
        deadline; if the current owner fails/times out, a waiter that still has
        budget takes over and continues with the *remaining* time (never a
        fresh full timeout).  A close that does not finish leaves the session
        draining/retryable.
        """
        effective_timeout = (
            self._timeout
            if timeout is None
            else _positive_timeout(timeout, name="timeout", op="session.close")
        )
        deadline = time.monotonic() + effective_timeout
        me = threading.get_ident()
        with self._close_cond:
            if self._close_complete:
                return
            if self._close_owner == me:
                raise RuntimeError(
                    "session.close: reentrant close() from the thread already "
                    "tearing down this session"
                )
            while True:
                # A notification can arrive in time but the waiter may not
                # reacquire the lock until after its deadline. Check before
                # accepting success or taking over from a failed owner.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"session.close: timed out after {format(effective_timeout, '.3f')}s "
                        f"waiting for another close() to finish; retry later"
                    )
                if self._close_complete:
                    return
                if self._close_owner is None:
                    break
                self._close_cond.wait(remaining)
            self._close_owner = me
        try:
            self._close_impl(deadline, effective_timeout)
        except BaseException:
            with self._close_cond:
                if self._close_owner == me:
                    self._close_owner = None
                self._close_cond.notify_all()
            raise
        with self._close_cond:
            if self._close_owner == me:
                self._close_owner = None
            self._close_cond.notify_all()

    def _close_impl(self, deadline: float, effective_timeout: float) -> None:
        """Full teardown using the absolute deadline established by ``close``."""
        with self._cond:
            if self._close_complete:
                return
            self._closed = True
            # Q03: immediately stop NEW work on every existing group at the
            # close linearization point.  Already-accepted executor items are
            # still allowed to drain via PG._check_open's worker-local accepted
            # flag; direct sync ops, new submits, get() and has() are rejected
            # while close waits for builders/rollback or drains in-flight work.
            # The fence is applied before releasing _cond so a caller that can
            # observe session.closed cannot race a held PG through _check_open.
            initial_groups = list(self._groups.values())
            for _pg in initial_groups:
                begin_close = getattr(_pg, "_begin_close", None)
                if callable(begin_close):
                    begin_close()
            self._cond.notify_all()
        # Let in-progress group creations finish and roll back (they observe
        # _closed in _finish_build), then finish rolling back every built-but-
        # unregistered group under this same absolute deadline (S05).  Close
        # never reports success while _building or _rolling_back is non-empty.
        rollback_errors: Dict[str, BaseException] = {}
        while True:
            with self._lock:
                building = sorted(self._building)
                rollback = list(self._rolling_back.items())
                if not building and not rollback:
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pending_names = sorted(set(building) | {n for n, _ in rollback})
                err = list(rollback_errors.values())[-1] if rollback_errors else None
                if err is not None:
                    raise TimeoutError(
                        f"session.close: timed out after {format(effective_timeout, '.3f')}s; "
                        f"rollback of group(s) {pending_names} is still pending: "
                        f"{err}"
                    ) from err
                raise TimeoutError(
                    f"session close: timed out after {format(effective_timeout, '.3f')}s "
                    f"waiting for in-progress group creation(s) {pending_names} to "
                    f"finish and roll back; retry later"
                )
            if rollback:
                for name, (generation, pg) in rollback:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        pg.close(timeout=remaining)
                    except BaseException as e:  # noqa: BLE001 - keep pending
                        rollback_errors[name] = e
                        logger.warning(
                            "rollback of group %r built during close did not "
                            "finish yet: %r",
                            name,
                            e,
                        )
                    else:
                        rollback_errors.pop(name, None)
                        with self._lock:
                            if self._rolling_back.get(name) == (generation, pg):
                                self._rolling_back.pop(name, None)
                        with self._cond:
                            self._cond.notify_all()
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    # Avoid a busy loop when pg.close() fails immediately; the
                    # same absolute deadline still bounds every retry.
                    with self._cond:
                        self._cond.wait(min(remaining, 0.01))
                continue
            # Only builders remain: wait for them to finish or register a
            # rolling-back object (they observe _closed in _finish_build).
            with self._cond:
                self._cond.wait(min(remaining, 0.05))
        with self._lock:
            groups = list(self._groups.items())

        # Close subgroups first (creation order), the default group last.
        ordered = [(n, g) for n, g in groups if n != DEFAULT_GROUP_NAME]
        ordered += [(n, g) for n, g in groups if n == DEFAULT_GROUP_NAME]
        errors: List[BaseException] = []
        for name, pg in ordered:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                pg.close(timeout=remaining)
            except BaseException as e:  # noqa: BLE001 - keep closing the rest
                errors.append(e)
                logger.exception("failed to close process group %r cleanly", name)
            if getattr(pg, "state", None) == "closed":
                with self._lock:
                    if self._groups.get(name) is pg:
                        self._groups.pop(name, None)
        with self._lock:
            remaining_groups = list(self._groups)
            building_left = sorted(self._building)
            rollback_left = sorted(self._rolling_back)
        if remaining_groups or building_left or rollback_left:
            if not errors:
                errors.append(
                    TimeoutError(
                        f"session close timed out after {format(effective_timeout, '.3f')}s; "
                        f"groups still draining: {remaining_groups}; building: "
                        f"{building_left}; rolling back: {rollback_left}"
                    )
                )
            raise errors[0]
        with self._lock:
            self._generations.clear()
            self._attempt_tokens.clear()
            self._attempt_history.clear()
            self._store = None
            self._device = None
        try:
            self.restore_env()
        finally:
            with self._close_cond:
                self._close_complete = True
                self._close_cond.notify_all()
        if errors:
            raise errors[0]


__all__ = [
    "CollectiveSession",
    "DEFAULT_GROUP_NAME",
    "DEFAULT_TIMEOUT_SECONDS",
    "StoreTimeoutError",
    "create_host_store",
    "group_name_for",
    "member_fingerprint",
    "resolve_master_address",
    "resolve_timeout",
    "store_get_bytes",
    "store_set_bytes",
    "store_wait",
]
