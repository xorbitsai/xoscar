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
"""Concurrent group creation, retries, cancellation and shutdown.

These tests use real Gloo groups or an in-memory NCCL mock."""
from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from .. import process_group as pg_mod
from .. import session as session_mod
from .. import utils as collective_utils
from ..core import RankActor
from ..process_group import ProcessGroup
from ..session import StoreTimeoutError
from ._helpers import find_free_port, run_ranks
from .test_nccl_mock import _run_concurrent as _run_threads
from .test_nccl_mock import group_name_for, make_cluster, member_fingerprint
from .test_process_group_resources import (
    _basic_nccl_buffers,
    _make_event_mock_cluster,
    _standalone_gloo_pg,
)


def _capture(fn):
    try:
        return ("ok", fn())
    except BaseException as e:  # noqa: BLE001 - assertions inspect outcome
        return ("err", type(e).__name__, str(e))


def _run_capture(functions, timeout=30.0):
    return _run_threads([lambda f=fn: _capture(f) for fn in functions], timeout=timeout)


# ---------------------------------------------------------------------------
# single terminal decision for an attempt (all enter or none)
# ---------------------------------------------------------------------------
def test_early_member_timeout_before_late_member_does_not_split_commit():
    """Rank 2 joins after rank 1's original deadline but before root's.

    Anchor both delays to the first token poll, so thread startup cannot
    change the ordering under load. All three constructors must run.
    """
    ranks, store = make_cluster(3, timeout=2.0)
    polling = threading.Event()
    member = ranks[1].session.store
    check = member.check

    def observe_poll(keys, *args):
        if any(key.endswith("/current_token") for key in keys):
            polling.set()
        return check(keys, *args)

    member.check = observe_poll

    def create(rank, delay):
        if delay:
            assert polling.wait(5.0)
            time.sleep(delay)
        return ranks[rank].session.create_default_group()

    results = _run_capture(
        [
            lambda: create(0, 1.0),
            lambda: create(1, 0.0),
            lambda: create(2, 2.25),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    assert all(pg is not None for pg in pgs)
    ids = {pg.adapter.comm_id for pg in pgs}
    assert len(ids) == 1 and next(iter(ids)) and len(next(iter(ids))) == 128
    for env in ranks:
        assert "default" in env.session._groups
        assert env.recorder.of("nccl_init"), "every member must construct once"
        assert len(env.recorder.of("nccl_init")) == 1
    # decision is commit and contains all three join request ids
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1, 2))
    token = bytes(store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]).decode(
        "ascii"
    )
    decision = json.loads(
        store.data[f"xoscar/{nonce}/nccl/{fp}/t{token}/decision"].decode()
    )
    assert decision["decision"] == "commit"
    assert set(decision["joins"]) == {"0", "1", "2"}
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_late_member_after_deadline_aborts_all_and_no_constructor():
    """Rank 2 arrives after the canonical deadline (.30s): root aborts, rank 1
    reads the abort, rank 2 sees stale/aborted attempt and does not construct.
    Constructors must be all zero (never just root+early member)."""
    ranks, store = make_cluster(3, timeout=0.25)

    def create(rank, delay):
        time.sleep(delay)
        return ranks[rank].session.create_default_group()

    results = _run_capture(
        [
            lambda: create(0, 0.05),
            lambda: create(1, 0.0),
            lambda: create(2, 0.45),
        ],
        timeout=20.0,
    )
    assert all(r[0] == "err" for r in results), results
    assert all("StoreTimeoutError" in r[1] for r in results), results
    for env in ranks:
        assert "default" not in env.session._groups
        assert env.recorder.of("nccl_init") == [], "nobody may enter NCCL init"
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1, 2))
    token0 = bytes(
        store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
    ).decode("ascii")
    t0 = f"xoscar/{nonce}/nccl/{fp}/t{token0}/"
    assert t0 + "error" in store.data
    decision = json.loads(store.data[t0 + "decision"].decode())
    assert decision["decision"] == "abort"
    # late member must never have written a join into the aborted attempt
    assert t0 + "join/2" not in store.data
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_commit_and_cancel_collision_is_all_or_none():
    """A member joining around the deadline must yield either all-commit or
    all-abort: constructors count is 0 or 3 and all members agree."""
    for join_delay in (0.18, 0.20, 0.21, 0.22, 0.23, 0.24):
        ranks, store = make_cluster(3, timeout=0.2)

        def create(rank, delay):
            time.sleep(delay)
            return ranks[rank].session.create_default_group()

        results = _run_capture(
            [
                lambda: create(0, 0.02),
                lambda: create(1, 0.0),
                lambda: create(2, join_delay),
            ],
            timeout=15.0,
        )
        oks = [r for r in results if r[0] == "ok"]
        errs = [r for r in results if r[0] == "err"]
        assert len(oks) in (0, 3), (join_delay, results)
        if oks:
            ids = {r[1].adapter.comm_id for r in oks}
            assert len(ids) == 1 and len(next(iter(ids))) == 128, join_delay
            for env in ranks:
                assert env.recorder.of("nccl_init"), (join_delay, env.rank)
        else:
            assert len(errs) == 3
            assert all("StoreTimeoutError" in r[1] for r in errs), (join_delay, errs)
            for env in ranks:
                assert env.recorder.of("nccl_init") == [], (join_delay, env.rank)
                assert "default" not in env.session._groups
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


def test_absent_member_first_retry_ignores_stale_failed_token():
    """Root's first solo attempt times out and leaves an abort decision
    under token T0.  The previously-absent member then calls for the first
    time; it must NOT accept T0/its stale error, but wait for root's retry
    token T1 (published 60 ms later) and both must succeed."""
    ranks, store = make_cluster(3, timeout=0.2)
    name = group_name_for("nccl", (1, 2))
    with pytest.raises(StoreTimeoutError):
        ranks[1].session.create_subgroup([1, 2])
    nonce = ranks[1].session.nonce
    fp = member_fingerprint((1, 2))
    token0 = bytes(
        store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
    ).decode("ascii")
    assert (
        json.loads(store.data[f"xoscar/{nonce}/nccl/{fp}/t{token0}/decision"].decode())[
            "decision"
        ]
        == "abort"
    )

    opts = ProcessGroup.Options()
    opts.timeout = 1.0

    def retry(rank, delay):
        time.sleep(delay)
        return ranks[rank].session.create_subgroup([1, 2], pg_options=opts)

    t0 = time.monotonic()
    results = _run_capture(
        [
            lambda: retry(1, 0.06),  # root retry 60 ms later
            lambda: retry(2, 0.0),  # previously-absent member, first-ever call
        ],
        timeout=15.0,
    )
    elapsed = time.monotonic() - t0
    assert all(r[0] == "ok" for r in results), results
    assert results[0][1] == name and results[1][1] == name
    assert elapsed < 3.0, elapsed
    pg1 = ranks[1].session.get(name)
    pg2 = ranks[2].session.get(name)
    assert pg1.adapter.comm_id == pg2.adapter.comm_id
    token1 = bytes(
        store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
    ).decode("ascii")
    assert token1 != token0
    assert (
        json.loads(store.data[f"xoscar/{nonce}/nccl/{fp}/t{token1}/decision"].decode())[
            "decision"
        ]
        == "commit"
    )
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# close deadline covers lock/build waits and owner handoff
# ---------------------------------------------------------------------------
def test_session_close_deadline_covers_in_progress_group_build():
    ranks, store = make_cluster(2, timeout=0.52)
    build_result = {}

    def builder():
        try:
            ranks[0].session.create_default_group()
            build_result["out"] = "ok"
        except BaseException as e:  # noqa: BLE001
            build_result["out"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=builder)
    t.start()
    time.sleep(0.06)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        ranks[0].session.close(timeout=0.05)
    elapsed = time.monotonic() - t0
    # Old code blocked on session._lock (held across the build) for ~0.48 s.
    assert 0.03 <= elapsed < 0.25, elapsed
    assert ranks[0].session._close_complete is False
    assert "default" in ranks[0].session._building
    assert ranks[0].session._close_owner is None
    t.join(10.0)
    assert not t.is_alive()
    assert build_result.get("out", "").startswith("StoreTimeoutError"), build_result
    # The finished builder rolled back; a retry now closes.
    ranks[0].session.close(timeout=1.0)
    assert ranks[0].session._close_complete is True
    assert ranks[0].session._groups == {}
    assert ranks[0].session._building == {}


@pytest.mark.parametrize("target", ["session", "group"])
@pytest.mark.parametrize("elapsed", [0.75, 1.25])
def test_close_handoff_rechecks_deadline(monkeypatch, target, elapsed):
    ranks, _ = _make_event_mock_cluster(1)
    session = ranks[0].session
    pg = session.create_default_group()
    obj, module = (session, session_mod) if target == "session" else (pg, pg_mod)
    now = 10.0
    budgets = []
    original = pg._close_impl

    def handoff(timeout):
        nonlocal now
        # The owner failed and notified this waiter, but reacquiring the
        # condition lock may take the waiter past its original deadline.
        obj._close_owner = None
        now += elapsed
        return True

    def record_close(timeout):
        budgets.append(timeout)
        original(timeout)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))
            patch.setattr(obj, "_close_owner", -1)
            patch.setattr(obj._close_cond, "wait", handoff)
            patch.setattr(pg, "_close_impl", record_close)
            if elapsed > 1:
                with pytest.raises(TimeoutError, match="waiting for another close"):
                    obj.close(timeout=1)
                assert budgets == []
                assert pg.state == "open" and session.store is not None
            else:
                obj.close(timeout=1)
                assert budgets == [pytest.approx(1 - elapsed)]
                assert pg.state == "closed"
    finally:
        session.close(timeout=2)


def test_session_close_waiter_and_owner_share_absolute_deadline():
    ranks, store = _make_event_mock_cluster(1, timeout=1.0, events_complete=False)
    env = ranks[0]
    try:
        pg = env.session.create_default_group()
        send, recv = _basic_nccl_buffers(env)
        pg.allreduce(send, recv)
        assert pg._pending_streams  # never-completing completion event

        owner_out = {}
        waiter_out = {}

        def owner():
            t0 = time.monotonic()
            try:
                env.session.close(timeout=0.4)
                owner_out["out"] = ("returned", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                owner_out["out"] = (type(e).__name__, time.monotonic() - t0)

        def waiter():
            with pg._close_cond:
                assert pg._close_cond.wait_for(lambda: pg._close_owner is not None, 5)
            t0 = time.monotonic()
            try:
                env.session.close(timeout=0.1)
                waiter_out["out"] = ("returned", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                waiter_out["out"] = (type(e).__name__, time.monotonic() - t0)

        ta = threading.Thread(target=owner)
        tb = threading.Thread(target=waiter)
        ta.start()
        tb.start()
        ta.join(10.0)
        tb.join(10.0)
        assert not ta.is_alive() and not tb.is_alive()
        # Waiter was bounded by its own 0.1 s deadline, not the owner's 0.4 s.
        assert waiter_out["out"][0] == "TimeoutError", waiter_out
        assert waiter_out["out"][1] < 0.25, waiter_out
        # Owner itself times out at ~0.4 s and leaves state retryable.
        assert owner_out["out"][0] == "TimeoutError", owner_out
        assert 0.3 <= owner_out["out"][1] < 1.5, owner_out
        assert env.session._close_complete is False
        # Retry succeeds quickly (NCCL abort happened during the first close).
        t0 = time.monotonic()
        env.session.close(timeout=1.0)
        assert time.monotonic() - t0 < 1.5
        assert env.session._close_complete is True
    finally:
        if not env.session._close_complete:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


def test_pg_close_waiter_and_owner_share_absolute_deadline():
    ranks, store = _make_event_mock_cluster(1, timeout=1.0, events_complete=False)
    env = ranks[0]
    try:
        pg = env.session.create_default_group()
        send, recv = _basic_nccl_buffers(env)
        pg.allreduce(send, recv)
        owner_out = {}
        waiter_out = {}

        def owner():
            t0 = time.monotonic()
            try:
                pg.close(timeout=1.5)
                owner_out["out"] = ("returned", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                owner_out["out"] = (type(e).__name__, time.monotonic() - t0)

        def waiter():
            with pg._close_cond:
                assert pg._close_cond.wait_for(lambda: pg._close_owner is not None, 5)
            t0 = time.monotonic()
            try:
                pg.close(timeout=0.1)
                waiter_out["out"] = ("returned", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                waiter_out["out"] = (type(e).__name__, time.monotonic() - t0)

        ta = threading.Thread(target=owner)
        tb = threading.Thread(target=waiter)
        ta.start()
        tb.start()
        ta.join(10.0)
        tb.join(10.0)
        assert waiter_out["out"][0] == "TimeoutError", waiter_out
        assert 0.08 <= waiter_out["out"][1] < 0.6, waiter_out
        assert owner_out["out"][0] == "TimeoutError", owner_out
        assert 1.4 <= owner_out["out"][1] < 3.0, owner_out
        assert pg.state == "draining"
        pg.close(timeout=1.0)
        assert pg.state == "closed"
    finally:
        if not env.session._close_complete:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# first submit vs close linearization
# ---------------------------------------------------------------------------
def test_first_submit_and_close_are_linearized(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    orig = pg_mod.SerialExecutor

    class SlowConstructExecutor(orig):
        def __init__(self, *args, **kwargs):
            entered.set()
            assert release.wait(10.0)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(pg_mod, "SerialExecutor", SlowConstructExecutor)
    port = find_free_port()
    pg = _standalone_gloo_pg(port, timeout=5.0)
    submit_out = {}
    close_out = {}

    def submitter():
        try:
            # SerialExecutor.submit requires a running asyncio loop in the
            # submitting thread; run one here so this genuinely exercises the
            # first-submit vs close race (not 'no running event loop').
            async def run_submit():
                fut = pg.submit(lambda: pg.state)
                return await asyncio.wait_for(fut, timeout=10.0)

            value = asyncio.run(run_submit())
            submit_out["out"] = ("ok", value)
        except BaseException as e:  # noqa: BLE001
            submit_out["out"] = ("err", f"{type(e).__name__}: {e}")

    def closer():
        t0 = time.monotonic()
        try:
            pg.close(timeout=3.0)
            close_out["out"] = ("returned", time.monotonic() - t0)
        except BaseException as e:  # noqa: BLE001
            close_out["out"] = (type(e).__name__, time.monotonic() - t0)

    ts = threading.Thread(target=submitter)
    tc = threading.Thread(target=closer)
    ts.start()
    assert entered.wait(3.0), "submitter did not reach executor construction"
    tc.start()
    time.sleep(0.15)
    # Close must wait for the in-progress first-executor construction; it must
    # not complete and free the context while submit is between check/create.
    assert tc.is_alive(), close_out
    assert pg.state == "draining"
    release.set()
    ts.join(15.0)
    tc.join(15.0)
    assert not ts.is_alive() and not tc.is_alive()
    # The submitter reached executor construction before close started, so
    # submit wins: the accepted task runs while the group is draining (never
    # "closed"), close drains it and only then finishes.  No worker leaks.
    assert submit_out["out"] == ("ok", "draining"), submit_out
    assert close_out["out"][0] == "returned", close_out
    assert pg.state == "closed"
    assert pg._executor is None or not pg._executor.worker_alive
    assert pg._context is None


# ---------------------------------------------------------------------------
# cancel during destroy finalizes actor state if close succeeded
# ---------------------------------------------------------------------------
class _FakeActor:
    _finalize_full_teardown = RankActor._finalize_full_teardown

    def __init__(self, session):
        self._session = session
        self._initialized = True
        self.name_to_pg = defaultdict(dict)
        self.address = None


class _SlowSession:
    timeout = 5.0

    def __init__(self, *, sleep=0.15, fail=False):
        self.sleep = sleep
        self.fail = fail
        self.closed = False
        self.calls = 0

    def close(self, timeout=None):
        self.calls += 1
        time.sleep(self.sleep)
        if self.fail:
            self._last_timeout = timeout
            raise TimeoutError("simulated close timeout")
        self.closed = True
        self.settled_after = timeout


def test_cancel_during_destroy_finalizes_state_after_background_close():
    async def scenario():
        session = _SlowSession(sleep=0.15)
        actor = _FakeActor(session)
        task = asyncio.create_task(RankActor._full_teardown(actor, 2.0))
        await asyncio.sleep(0.04)
        task.cancel()
        await asyncio.sleep(0.04)
        task.cancel()  # second cancel while the background close still runs
        with pytest.raises(asyncio.CancelledError):
            await task
        assert session.closed is True
        assert session.calls == 1
        # Even though cancellation was propagated, the successful background
        # close atomically finalized actor state/cache/group table.
        assert actor._session is None
        assert actor._initialized is False
        assert dict(actor.name_to_pg) == {}

    asyncio.run(scenario())


def test_cancel_during_failed_destroy_keeps_retryable_state():
    async def scenario():
        session = _SlowSession(sleep=0.1, fail=True)
        actor = _FakeActor(session)
        actor.name_to_pg["default"]["dummy"] = object()
        task = asyncio.create_task(RankActor._full_teardown(actor, 2.0))
        await asyncio.sleep(0.03)
        task.cancel()
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as ei:
            await task
        # On Python 3.11+ the cancellation cause survives Task.cancel();
        # older asyncio versions may drop __cause__ when propagating a
        # CancelledError from a task that was explicitly cancelled.
        if hasattr(ei.value, "add_note"):
            assert isinstance(ei.value.__cause__, TimeoutError)
        # Failed/retryable close: keep session references and mapping for retry.
        assert session.closed is False
        assert actor._session is session
        assert actor._initialized is True
        assert "default" in actor.name_to_pg
        # Retry after the background trouble clears finalizes normally.
        session.fail = False
        await RankActor._full_teardown(actor, 2.0)
        assert session.closed is True
        assert actor._session is None and actor._initialized is False

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# PTDS completion events must be per submitting host thread
# ---------------------------------------------------------------------------
def test_ptds_completion_events_are_per_thread_not_per_python_singleton(
    monkeypatch,
):
    ranks, store = _make_event_mock_cluster(1, timeout=2.0, events_complete=False)
    env = ranks[0]
    monkeypatch.setattr(collective_utils, "cupy", env.cupy)
    try:
        pg, adapter, _rec = env.pg()
        send, recv = _basic_nccl_buffers(env)
        # A shared PTDS-like stream object (device_id == -1), used from two
        # host threads: each thread has its own CUDA default-stream queue.
        ptds = env.cupy.cuda.Stream(ptr=0x777, device_id=-1)
        barrier = threading.Barrier(2)
        errors = []

        def submit():
            try:
                barrier.wait(5.0)
                pg.allreduce(send, recv, stream=ptds)
            except BaseException as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")

        threads = [threading.Thread(target=submit) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10.0)
        assert not errors, errors
        # Two distinct host threads -> two independent completion events even
        # though id(ptds) is identical (old code kept only one and let a fast
        # thread's re-record overwrite the slow thread's completion).
        assert len(pg._pending_streams) == 2, pg._pending_streams
        assert len({k[1] for k in pg._pending_streams}) == 2
        assert len({id(ev) for _st, ev in pg._pending_streams.values()}) == 2
        # Only one of the two events completes: close must not declare
        # everything done (the other thread's queue may still be running).
        entries = list(pg._pending_streams.values())
        entries[0][1]._done = True
        with pytest.raises(TimeoutError):
            pg.close(timeout=0.05)
        assert pg.state == "draining"
        # Once the remaining event completes (abort path already cleared the
        # refs), retry closes without waiting again.
        pg.close(timeout=1.0)
        assert pg.state == "closed"
        assert pg._pending_streams == {}
    finally:
        if not env.session._close_complete:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# Gloo retries and operation timeouts with staggered arrivals
# ---------------------------------------------------------------------------
def _stale_token_retry_worker(rank, port):
    from xoscar.collective.session import CollectiveSession, StoreTimeoutError

    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=rank,
        world_size=3,
        backend="gloo",
        timeout=3.0,
    )
    short_opts = ProcessGroup.Options()
    short_opts.timeout = 0.5
    retry_opts = ProcessGroup.Options()
    retry_opts.timeout = 1.0

    def allreduce(pg, value):
        send = np.array([value], dtype=np.int32)
        recv = np.zeros(1, dtype=np.int32)
        pg.allreduce(send, recv)
        return int(recv[0])

    try:
        default = session.create_default_group()
        assert allreduce(default, rank + 1) == 6
        name = group_name_for("gloo", (1, 2))
        if rank == 1:
            # Root's solo attempt: member 2 never joins -> bounded abort.
            try:
                session.create_subgroup([1, 2], pg_options=short_opts)
                raise AssertionError("solo root attempt unexpectedly succeeded")
            except StoreTimeoutError:
                pass
            # Leave a window in which the absent member's first call observes
            # the failed T0 attempt before our retry publishes T1.
            time.sleep(0.12)
            got = session.create_subgroup([1, 2], pg_options=retry_opts)
            assert got == name, got
        elif rank == 2:
            # Wakes just after T0 was aborted, before root's retry T1 exists;
            # must reject stale T0 and renegotiate onto T1 within its budget.
            time.sleep(0.56)
            got = session.create_subgroup([1, 2], pg_options=retry_opts)
            assert got == name, got
        else:
            got = session.create_subgroup([1, 2])
            assert got is None
        if rank in (1, 2):
            pg = session.get(name)
            assert allreduce(pg, rank + 1) == 5  # global ranks 1+2 -> 2+3
            assert session.drop(name, timeout=5.0) is True
        assert allreduce(default, rank + 1) == 6
    finally:
        session.close(timeout=5.0)


def test_gloo_absent_member_first_retry_renegotiates_stale_token():
    result = run_ranks(
        _stale_token_retry_worker, 3, timeout=90.0, label="gloo-stale-token-retry"
    )
    assert result.ok and result.exitcodes == [0, 0, 0]


def _delayed_join_worker(rank, port):
    from xoscar.collective.session import CollectiveSession

    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=rank,
        world_size=3,
        backend="gloo",
        timeout=1.5,
    )
    try:
        default = session.create_default_group()
        if rank == 0:
            time.sleep(1.02)  # skewed join for subgroup [0, 1]
        name = session.create_subgroup([0, 1])
        if name is not None:
            pg = session.get(name)
            td = pg._context.getTimeout().total_seconds()
            assert 1.4 <= td <= 1.55, (
                f"rank {rank} operation timeout was permanently truncated by "
                f"the rendezvous skew: {td}s (expected full 1.5s)"
            )
            if rank == 0:
                time.sleep(0.75)  # still inside the full group timeout
            send = np.array([rank + 1], dtype=np.int32)
            recv = np.zeros(1, dtype=np.int32)
            t0 = time.monotonic()
            pg.allreduce(send, recv)
            elapsed = time.monotonic() - t0
            assert int(recv[0]) == 3, (rank, recv)
            # Only the early rank actually waits for the delayed rank; the
            # delayed rank's own allreduce call returns immediately.  Without
            # the full timeout restored, rank 1 fails after ~0.47 s.
            if rank == 1:
                assert elapsed >= 0.5, (rank, elapsed)
            assert session.drop(name, timeout=5.0) is True
        if rank == 2:
            # The non-member must not enter the default-group allreduce before
            # the delayed [0,1] subgroup work (1.02 s skew + .75 s delay) ends;
            # otherwise its own 1.5 s operation timeout would expire first.
            time.sleep(2.5)
        s = np.array([rank + 1], dtype=np.int32)
        r = np.zeros(1, dtype=np.int32)
        default.allreduce(s, r)
        assert int(r[0]) == 6, (rank, r)
    finally:
        session.close(timeout=5.0)


def test_gloo_skewed_join_restores_full_operation_timeout_on_all_ranks():
    """3-process libuv Gloo: subgroup join skewed by 1.02 s, then rank 0 delays
    another .75 s before allreduce.  Both members must keep the full 1.5 s
    operation timeout (old code truncated rank 1's timeout to ~0.47 s and the
    collective failed)."""
    result = run_ranks(_delayed_join_worker, 3, timeout=90.0, label="gloo-delayed-join")
    assert result.ok and result.exitcodes == [0, 0, 0]


# ---------------------------------------------------------------------------
# control-channel failure: uncertain decision fails the whole session
# ---------------------------------------------------------------------------
def test_missing_decision_member_atomically_aborts_attempt():
    """If the coordinator never publishes a decision, a joined member
    atomically aborts the still-open attempt when its local timeout+grace
    expires.  This is a normal all-abort outcome (no session control failure,
    no constructor), not a unilateral exit leaving an open attempt behind."""
    from ..session import store_get_bytes, store_set_bytes

    ranks, store = make_cluster(2, timeout=0.2)
    env = ranks[1]  # non-coordinator member (group rank 1)
    token = "a" * 32
    fp = member_fingerprint((0, 1))
    nonce = env.session.nonce
    base = f"xoscar/{nonce}/attempt/nccl/{fp}"
    attempt = env.session.attempt_key("nccl", (0, 1), token)
    open_bytes = json.dumps(
        {"decision": "open", "token": token}, sort_keys=True, separators=(",", ":")
    ).encode()
    store_set_bytes(env.session.store, base + "/current_token", token.encode())
    store_set_bytes(
        env.session.store,
        attempt + "/meta",
        json.dumps({"timeout": 0.2, "token": token}, sort_keys=True).encode(),
    )
    store_set_bytes(env.session.store, attempt + "/decision", open_bytes)
    t0 = time.monotonic()
    with pytest.raises(StoreTimeoutError, match="atomically aborting|did not observe"):
        env.session.run_attempt(
            "nccl", (0, 1), group_rank=1, timeout=0.2, op="test-attempt"
        )
    elapsed = time.monotonic() - t0
    # local timeout .2 + grace .25 -> abort around .45 s
    assert 0.3 <= elapsed < 2.0, elapsed
    assert env.session._control_failure is None
    assert env.session.closed is False
    assert f"{attempt}/join/1" in store.data
    record = json.loads(
        store_get_bytes(env.session.store, attempt + "/decision").decode()
    )
    assert record["decision"] == "abort"
    assert attempt + "/error" in store.data
    assert env.recorder.of("nccl_init") == []
    env.session.close(timeout=1.0)
    assert env.session._close_complete is True
    with contextlib.suppress(Exception):
        ranks[0].session.close(timeout=1.0)


def test_store_transport_error_marks_control_failure_not_timeout():
    ranks, store = make_cluster(2, timeout=1.0)

    def boom(keys, timeout_ms=None):
        raise RuntimeError("simulated TCPStore transport failure")

    store.check = boom  # RecordingStore.check delegates to the shared FakeStore

    results = _run_capture(
        [lambda env=env: env.session.create_default_group() for env in ranks],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    assert all("simulated TCPStore transport failure" in r[2] for r in results), results
    for env in ranks:
        assert env.session._control_failure is not None
        assert env.session.closed is True
        with pytest.raises(RuntimeError, match="control channel failed"):
            env.session.create_default_group()
        env.session.close(timeout=1.0)
        assert env.session._close_complete is True


def test_zero_size_device_view_is_contiguous_despite_strides_and_flag():
    """A zero-element array has no element order; arbitrary
    strides and flags.c_contiguous=False must not reject a zero-length no-op."""
    from ._nccl_mock import FakeCupyArray

    empty = FakeCupyArray(
        (0,), np.float32, ptr=0, device_id=1, c_contiguous=False, strides=(123,)
    )
    assert empty.flags.c_contiguous is False
    info = collective_utils.resolve_buffer(
        empty, op="allreduce", name="send_data", backend="nccl", device_id=1
    )
    assert info.size == 0 and info.nbytes == 0
    assert info.ptr == 0
    # resolve_buffer only returns for an accepted (here zero-size) layout;
    # contiguous=False would have raised ValueError before this point.
