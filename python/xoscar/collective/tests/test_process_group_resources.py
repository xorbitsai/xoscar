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
"""Process group creation, resource ownership and teardown.

Cover Gloo subgroup recreation, NCCL readiness and stream lifetimes,
draining accepted work, retrying a timed-out close, buffer validation
and timeout propagation."""
from __future__ import annotations

import asyncio
import gc
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from .. import utils as collective_utils
from .. import xoscar_pygloo as xp
from ..process_group import ProcessGroup, ProcessGroupGloo
from ..session import CollectiveSession, StoreTimeoutError, resolve_timeout
from ._helpers import find_free_port, run_ranks
from ._nccl_mock import FakeCupyArray, FakeStore, RecordingStore, make_fake_cupy
from .test_nccl_mock import (
    MockRank,
    _run_concurrent,
    group_name_for,
    make_cluster,
    member_fingerprint,
    session_default,
    session_subgroup,
)


# ---------------------------------------------------------------------------
# Gloo subgroup re-creation (attempt-token rendezvous prefix)
# ---------------------------------------------------------------------------
def _subgroup_recreation_worker(rank, port):
    from xoscar.collective.session import CollectiveSession

    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=rank,
        world_size=3,
        backend="gloo",
        timeout=5.0,
    )
    try:
        default = session.create_default_group()
        fp = member_fingerprint((0, 1))
        cache = "gloo:" + fp
        seen_tokens = []
        for cycle in range(3):
            # cycle 1: coordinator (group rank 0 = global 0) is delayed;
            # cycle 2: non-coordinator (global 1) is delayed.
            if cycle == 1 and rank == 0:
                time.sleep(0.6)
            if cycle == 2 and rank == 1:
                time.sleep(0.6)
            name = session.create_subgroup([0, 1])
            if name is not None:
                token = session._attempt_tokens[cache]
                seen_tokens.append(token)
                assert name == group_name_for("gloo", (0, 1))
                pg = session.get(name)
                assert pg.timeout == pytest.approx(5.0)
                # Internal prefix is token-scoped (not the stable handle / g0).
                assert token in session._attempt_tokens[cache]
                send = np.array([rank + 1], dtype=np.int32)
                recv = np.zeros(1, dtype=np.int32)
                pg.allreduce(send, recv)
                assert int(recv[0]) == 3, (cycle, rank, recv)
            # All ranks execute the same number of default-group collectives:
            # one after subgroup creation and one after dropping the subgroup.
            s = np.array([rank + 1], dtype=np.int32)
            r = np.zeros(1, dtype=np.int32)
            default.allreduce(s, r)
            assert int(r[0]) == 6, (cycle, rank, r)
            if name is not None:
                assert session.drop(name, timeout=3.0) is True
                # default remains usable after the subgroup is dropped
            s = np.array([rank + 1], dtype=np.int32)
            r = np.zeros(1, dtype=np.int32)
            default.allreduce(s, r)
            assert int(r[0]) == 6, (cycle, rank, r)
        if rank in (0, 1):
            assert len(seen_tokens) == 3
            assert len(set(seen_tokens)) == 3, "each re-creation must use a fresh token"
    finally:
        session.close(timeout=5.0)


def test_gloo_subgroup_recreate_uses_fresh_attempt_token_both_delays():
    result = run_ranks(
        _subgroup_recreation_worker, 3, timeout=90.0, label="gloo-subgroup-recreation"
    )
    assert result.ok and result.exitcodes == [0, 0, 0]


# ---------------------------------------------------------------------------
# draining accepted work, timeout/retry, off-loop destroy
# ---------------------------------------------------------------------------
def test_gloo_drop_drains_queued_work_timeout_retry_and_port_reuse():
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    pg = session.create_default_group()
    assert pg.state == "open"

    async def scenario():
        started = threading.Event()
        release = threading.Event()

        def slow():
            started.set()
            assert release.wait(10.0), "test did not release the slow item"
            return "slow-done"

        f_slow = pg.submit(slow)
        assert await asyncio.to_thread(started.wait, 2.0)
        send = np.ones(4, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        # Accepted before draining starts: must not be rejected as "new work".
        f_op = pg.submit(lambda: pg.allreduce(send, recv))
        await asyncio.sleep(0.02)
        assert pg._executor is not None
        assert pg._executor.stats()["states"]["queued"] == 1

        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            session.drop("default", timeout=0.05)
        elapsed = time.monotonic() - t0
        assert 0.03 <= elapsed < 1.5, elapsed
        # Entry is kept (draining) for retry; new work is rejected from the
        # caller thread, while the queued accepted call still runs later.
        assert "default" in session._groups
        assert pg.state == "draining"
        assert pg.closed is True
        with pytest.raises(RuntimeError):
            pg.allreduce(np.ones(4, dtype=np.int32), np.zeros(4, dtype=np.int32))
        with pytest.raises(RuntimeError):
            session.get("default")
        assert not f_op.done()

        release.set()
        assert await asyncio.wait_for(f_slow, timeout=10.0) == "slow-done"
        await asyncio.wait_for(f_op, timeout=10.0)
        assert recv.tolist() == [1, 1, 1, 1]

        # Retry completes the teardown; the group is removed only now.
        assert session.drop("default", timeout=5.0) is True
        assert "default" not in session._groups
        assert pg.state == "closed"
        assert session.drop("default", timeout=1.0) is False
        return elapsed

    try:
        asyncio.run(scenario())
        session.close(timeout=2.0)
        # Port must be reusable after the timed-out-then-retried close.
        s2 = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=0,
            world_size=1,
            backend="gloo",
            timeout=2.0,
        )
        s2.close(timeout=2.0)
    finally:
        if not session.closed:
            session.close(timeout=2.0)


def test_full_session_close_timeout_keeps_retryable_state_and_ports():
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    pg = session.create_default_group()
    started = threading.Event()
    release = threading.Event()

    def slow():
        started.set()
        assert release.wait(10.0)
        return "done"

    async def scenario():
        fut = pg.submit(slow)
        assert await asyncio.to_thread(started.wait, 2.0)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(session.close, 0.05)
        elapsed = time.monotonic() - t0
        assert 0.03 <= elapsed < 1.5, elapsed
        # Session stays reachable/draining; store/env bookkeeping is retained.
        assert session._closed is True
        assert session._close_complete is False
        assert "default" in session._groups
        assert session.store is not None
        release.set()
        await asyncio.wait_for(fut, timeout=10.0)
        await asyncio.to_thread(session.close, 5.0)
        assert session._close_complete is True
        assert session.closed is True
        assert session.store is None
        assert session._groups == {}

    try:
        asyncio.run(scenario())
        # Same port can be reused immediately.
        s2 = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=0,
            world_size=1,
            backend="gloo",
            timeout=2.0,
        )
        s2.create_default_group()
        s2.close(timeout=2.0)
    finally:
        release.set()
        if not session._close_complete:
            try:
                session.close(timeout=2.0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# NCCL stream events, bounded close, null stream & device context
# ---------------------------------------------------------------------------
def _make_event_mock_cluster(count, *, timeout=1.0, **event_opts):
    ranks, store = make_cluster(count, timeout=timeout)
    for env in ranks:
        env.cupy = make_fake_cupy(env.recorder, device_id=env.device_id, **event_opts)
        env.cupy.cuda.nccl = env.nccl
        env.session._cupy_module = env.cupy
    return ranks, store


def _basic_nccl_buffers(env):
    send = env.arr((4,), np.float32, ptr=0x1000)
    recv = env.arr((4,), np.float32, ptr=0x2000)
    return send, recv


def test_slow_nccl_abort_stays_tracked_until_close_retry(monkeypatch):
    ranks, _ = _make_event_mock_cluster(1, events_complete=False)
    env = ranks[0]
    pg = env.session.create_default_group()
    adapter = pg.adapter
    entered = threading.Event()
    release = threading.Event()
    abort = adapter.abort

    def slow_abort():
        entered.set()
        assert release.wait(5)
        return abort()

    monkeypatch.setattr(adapter, "abort", slow_abort)
    try:
        pg.allreduce(*_basic_nccl_buffers(env))
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="CUDA stream"):
            env.session.close(timeout=0.05)
        assert time.monotonic() - start < 0.5
        assert entered.wait(2)
        assert pg.failed and pg.state == "draining"
        assert pg.adapter is adapter and pg._pending_streams
        assert env.session._groups["default"] is pg
        with pytest.raises(TimeoutError, match="abort"):
            env.session.close(timeout=0.05)
        assert not adapter.closed
        with pytest.raises(RuntimeError):
            env.session.create_default_group()
        assert env.session.store is not None
    finally:
        release.set()
        env.session.close(timeout=3)
    assert pg.state == "closed" and not pg._pending_streams
    assert adapter.aborted and adapter.closed
    assert len(env.recorder.of("nccl.abort")) == 1
    assert len(env.recorder.of("nccl.destroy")) == 1
    assert env.session.store is None


def test_close_timeout_polls_done_aborts_and_retries(monkeypatch):
    ranks, store = _make_event_mock_cluster(1, events_complete=False)
    env = ranks[0]
    monkeypatch.setattr(collective_utils, "cupy", env.cupy)
    try:
        pg, adapter, rec = env.pg()
        send, recv = _basic_nccl_buffers(env)
        stream = env.cupy.cuda.Stream(ptr=0xABC, device_id=0)
        pg.allreduce(send, recv, stream=stream)
        assert rec.events and rec.events[-1]["kind"] == "all_reduce"
        assert len(pg._pending_streams) == 1
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            pg.close(timeout=0.05)
        elapsed = time.monotonic() - t0
        # Event.done is False: bounded poll must give up (no stream.synchronize).
        assert 0.03 <= elapsed < 1.0, elapsed
        assert stream.sync_calls == 0
        assert "device_synchronize" not in env.recorder.kinds()
        assert adapter.close_calls == 0
        assert pg.failed is True
        assert pg.state == "draining"
        assert pg.closed is True and pg._adapter is adapter
        with pytest.raises(RuntimeError):
            pg.allreduce(send, recv, stream=stream)
        # Retry skips waiting for the already-aborted comm and destroys it.
        t1 = time.monotonic()
        pg.close(timeout=0.05)
        assert time.monotonic() - t1 < 0.5
        assert adapter.abort_calls == 1
        assert adapter.close_calls == 1
        assert pg.state == "closed"
        assert pg._pending_streams == {}
        pg.close(timeout=0.05)  # idempotent
        assert adapter.close_calls == 1
    finally:
        for r in ranks:
            try:
                r.session.close(timeout=1.0)
            except Exception:
                pass


def test_event_query_failure_marks_group_failed_and_bounds_close():
    ranks, store = _make_event_mock_cluster(1, event_query_raises=True)
    env = ranks[0]
    try:
        pg, adapter, _rec = env.pg()
        send, recv = _basic_nccl_buffers(env)
        pg.allreduce(send, recv)
        assert len(pg._pending_streams) == 1
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="failed to synchronize"):
            pg.close(timeout=0.2)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, elapsed
        assert adapter.close_calls == 0
        assert pg.failed is True and pg.state == "draining"
        pg.close(timeout=0.05)
        assert adapter.abort_calls == 1
        assert adapter.close_calls == 1 and pg.state == "closed"
    finally:
        for r in ranks:
            try:
                r.session.close(timeout=1.0)
            except Exception:
                pass


def test_stream_close_uses_one_shared_deadline_across_events_and_groups():
    ranks, store = _make_event_mock_cluster(3, timeout=2.0, events_complete=False)
    try:
        # default group for all 3 ranks + subgroup [0, 1] (events never complete)
        session_default(None, ranks)
        sub_names = session_subgroup(None, ranks, [0, 1])
        assert sub_names[0] == sub_names[1] and sub_names[2] is None
        for env in ranks:
            send, recv = _basic_nccl_buffers(env)
            dpg = env.session.get("default")
            dpg.allreduce(send, recv)
            dpg.allreduce(send, recv)
            if env.rank in (0, 1):
                spg = env.session.get(sub_names[0])
                spg.allreduce(send, recv)

        def close_one(env):
            t0 = time.monotonic()
            try:
                env.session.close(timeout=0.08)
                return ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                return (type(e).__name__, time.monotonic() - t0)

        t0 = time.monotonic()
        outcomes = _run_concurrent([lambda env=env: close_one(env) for env in ranks])
        wall = time.monotonic() - t0
        # One shared deadline: two groups + two streams must not add 3x0.08s.
        assert wall < 0.6, wall
        assert all(kind == "TimeoutError" for kind, _ in outcomes), outcomes
        # Timed-out session keeps draining groups and store for retry.
        for env in ranks:
            assert env.session._closed is True
            assert env.session._close_complete is False
            assert env.session.store is not None
            assert env.session._groups
        # Retry: aborted comms are destroyed without waiting again.
        retry = _run_concurrent(
            [lambda env=env: env.session.close(timeout=0.5) for env in ranks]
        )
        assert retry == [None, None, None]
        for env in ranks:
            assert env.session._close_complete is True
            assert env.session.store is None
            assert env.session._groups == {}
    finally:
        for env in ranks:
            if not env.session._close_complete:
                try:
                    env.session.close(timeout=1.0)
                except Exception:
                    pass


def test_null_ptds_stream_accepted_device_context_and_pruned_streams(monkeypatch):
    store = RecordingStore(FakeStore())
    env = MockRank(0, 1, store, device_id=1, timeout=5.0)
    monkeypatch.setattr(collective_utils, "cupy", env.cupy)
    try:
        pg, adapter, rec = env.pg()
        send, recv = _basic_nccl_buffers(env)

        # CuPy reports device_id == -1 for the null stream / PTDS: accepted for
        # any group device.  A concrete stream on another device is rejected.
        null_stream = env.cupy.cuda.Stream.null
        assert null_stream.device_id == -1
        assert (
            collective_utils.validate_stream(
                null_stream, op="allreduce", backend="nccl", device_id=1
            )
            is null_stream
        )
        ptds = env.cupy.cuda.Stream(ptr=0x777, device_id=-1)
        assert (
            collective_utils.validate_stream(
                ptds, op="allreduce", backend="nccl", device_id=1
            )
            is ptds
        )
        with pytest.raises(ValueError, match="device 2"):
            collective_utils.validate_stream(
                env.cupy.cuda.Stream(ptr=0x111, device_id=2),
                op="allreduce",
                backend="nccl",
                device_id=1,
            )

        # Caller switched current device to 0 *after* init; the operation must
        # still run on the group device (1) and restore device 0 afterwards.
        env.recorder.current_device = 0
        pg.allreduce(send, recv, stream=null_stream)
        assert rec.events[-1]["stream_ptr"] == 0
        assert env.recorder.current_device == 0
        assert any(
            e["kind"] == "device_enter" and e["device"] == 1
            for e in env.recorder.events
        )

        # Short-lived streams: completed events are pruned instead of retaining
        # every historical stream until close.
        for i in range(12):
            st = env.cupy.cuda.Stream(ptr=0x200 + i, device_id=1)
            pg.allreduce(send, recv, stream=st)
            gc.collect()
            assert len(pg._pending_streams) <= 1, len(pg._pending_streams)
            assert len(pg._untracked_streams) == 0
        assert len(pg._pending_streams) == 1

        # close() also enters the group device and restores the caller's.
        env.recorder.current_device = 0
        pg.close(timeout=2.0)
        assert env.recorder.current_device == 0
        assert pg._pending_streams == {}
        assert adapter.close_calls == 1
    finally:
        try:
            env.session.close(timeout=1.0)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# bounded member-readiness protocol / retries / stale messages
# ---------------------------------------------------------------------------
def test_nccl_group_creation_with_either_member_starting_first():
    for root_delay, nonroot_delay in ((0.25, 0.0), (0.0, 0.25)):
        ranks, store = make_cluster(2, timeout=2.0)
        try:

            def create(env, delay):
                time.sleep(delay)
                return env.session.create_default_group()

            results = _run_concurrent(
                [
                    lambda: create(ranks[0], root_delay),
                    lambda: create(ranks[1], nonroot_delay),
                ]
            )
            assert all(r is not None for r in results)
            pg0, pg1 = results
            assert pg0 is ranks[0].session.get("default")
            assert pg1 is ranks[1].session.get("default")
            assert pg0.adapter.comm_id == pg1.adapter.comm_id
            # every member has a unique join request; the single
            # decision is `commit` and includes both request ids.
            nonce = ranks[0].session.nonce
            fp = member_fingerprint((0, 1))
            prefix = f"xoscar/{nonce}/nccl/{fp}/t"
            token = bytes(
                store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
            ).decode("ascii")
            tprefix = f"{prefix}{token}/"
            assert tprefix + "join/0" in store.data
            assert tprefix + "join/1" in store.data
            assert tprefix + "meta" in store.data
            decision = __import__("json").loads(
                store.data[tprefix + "decision"].decode("utf-8")
            )
            assert decision["decision"] == "commit"
            assert set(decision["joins"]) == {"0", "1"}
            assert decision["joins"]["0"] == store.data[tprefix + "join/0"].decode()
            assert decision["joins"]["1"] == store.data[tprefix + "join/1"].decode()
            assert not any(
                k.endswith("/go") or k.endswith("/ready/1") for k in store.data
            )
        finally:
            for env in ranks:
                try:
                    env.session.close(timeout=1.0)
                except Exception:
                    pass


def test_missing_nonroot_fails_before_native_init_then_all_members_retry():
    ranks, store = make_cluster(3, timeout=0.3)
    name = group_name_for("nccl", (1, 2))
    try:
        # Only root (global rank 1 = group rank 0) attempts; member 2 is absent.
        t0 = time.monotonic()
        with pytest.raises(StoreTimeoutError) as ei:
            ranks[1].session.create_subgroup([1, 2])
        elapsed = time.monotonic() - t0
        assert 0.15 <= elapsed < 2.0, elapsed
        assert "readiness" in str(ei.value) or "timed out" in str(ei.value)
        # No NcclCommunicator was constructed for the failed attempt.
        assert ranks[1].pg_entries == []
        assert ranks[1].session.tracked_generation(name) == 1
        assert not ranks[1].session.has(name)
        nonce = ranks[1].session.nonce
        fp = member_fingerprint((1, 2))
        prefix = f"xoscar/{nonce}/nccl/{fp}/t"
        # Root published ID + error under the first (failed) attempt; no `go`.
        failed_tokens = {
            k.split("/t", 1)[1].split("/")[0]
            for k in store.data
            if k.startswith(prefix)
        }
        assert len(failed_tokens) == 1
        token0 = next(iter(failed_tokens))
        assert any(k == f"{prefix}{token0}/error" for k in store.data), sorted(
            k for k in store.data if k.startswith(prefix)
        )
        assert not any(
            k == f"{prefix}{token0}/go" for k in store.data
        ), "go must not be published for an incomplete member set"

        # All members retry together; a fresh token/ID is published and used.
        opts = ProcessGroup.Options()
        opts.timeout = 2.0
        results = _run_concurrent(
            [
                lambda: ranks[1].session.create_subgroup([1, 2], pg_options=opts),
                lambda: ranks[2].session.create_subgroup([1, 2], pg_options=opts),
            ]
        )
        assert results == [name, name]
        pg1 = ranks[1].session.get(name)
        pg2 = ranks[2].session.get(name)
        assert pg1.adapter.comm_id == pg2.adapter.comm_id
        # new attempt token differs from the failed one
        current = bytes(
            store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
        ).decode("ascii")
        assert current != token0
        assert ranks[1].session.tracked_generation(name) == 2  # failed + retry
        assert ranks[2].session.tracked_generation(name) == 1  # only retried
    finally:
        for env in ranks:
            try:
                env.session.close(timeout=1.0)
            except Exception:
                pass


def test_nonroot_first_timeout_then_retry_with_diverged_generations():
    ranks, store = make_cluster(3, timeout=0.3)
    name = group_name_for("nccl", (1, 2))
    try:
        # Only the non-root member (global 2) tries; group root (global 1) has
        # not called new_group yet -> bounded wait for the attempt token.
        t0 = time.monotonic()
        with pytest.raises(StoreTimeoutError):
            ranks[2].session.create_subgroup([1, 2])
        assert time.monotonic() - t0 < 2.0
        assert ranks[1].session.tracked_generation(name) == 0  # has not called yet
        assert ranks[2].session.tracked_generation(name) == 1
        assert ranks[2].pg_entries == []

        opts = ProcessGroup.Options()
        opts.timeout = 2.0
        results = _run_concurrent(
            [
                lambda: ranks[1].session.create_subgroup([1, 2], pg_options=opts),
                lambda: ranks[2].session.create_subgroup([1, 2], pg_options=opts),
            ]
        )
        assert results == [name, name]
        # Counters are still diverged locally, but both members agreed on the
        # same token and ended up in the same group/communicator.
        assert ranks[1].session.tracked_generation(name) == 1  # only retried
        assert ranks[2].session.tracked_generation(name) == 2  # failed + retry
        pg1 = ranks[1].session.get(name)
        pg2 = ranks[2].session.get(name)
        assert pg1.adapter.comm_id == pg2.adapter.comm_id
        assert pg1.generation != pg2.generation  # diagnostics only, not keys
        # A real data path call works on the retried group.
        send = ranks[1].arr((4,), np.float32, ptr=0x1000)
        recv = ranks[1].arr((4,), np.float32, ptr=0x2000)
        pg1.allreduce(send, recv)
        assert ranks[1].recorder.of(
            "nccl.allReduce"
        ), "fake communicator saw no allReduce"
    finally:
        for env in ranks:
            try:
                env.session.close(timeout=1.0)
            except Exception:
                pass


def test_recreated_nccl_group_ignores_stale_old_attempt_keys():
    ranks, store = make_cluster(2, timeout=2.0)
    try:
        session_default(None, ranks)
        old_pg = ranks[0].session.get("default")
        old_id = old_pg.adapter.comm_id
        nonce = ranks[0].session.nonce
        fp = member_fingerprint((0, 1))
        prefix = f"xoscar/{nonce}/nccl/{fp}/t"
        old_token = bytes(
            store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
        ).decode("ascii")
        old_keys = {k: v for k, v in store.data.items() if k.startswith(prefix)}
        assert old_keys
        for env in ranks:
            assert env.session.drop("default", timeout=1.0) is True
        assert "default" not in ranks[0].session._groups
        # old attempt records remain until every member consumed the
        # terminal decision; the new attempt starts by pruning them.  On
        # re-creation the non-root member must still wait for a NEW token; the
        # root is delayed so a buggy implementation would read stale old ID/go.
        results = _run_concurrent(
            [
                lambda: (
                    time.sleep(0.25),
                    ranks[0].session.create_default_group(),
                )[1],
                lambda: ranks[1].session.create_default_group(),
            ]
        )
        assert all(r is not None for r in results)
        new_pg = results[0]
        assert new_pg is ranks[0].session.get("default")
        assert results[1] is ranks[1].session.get("default")
        new_id = new_pg.adapter.comm_id
        new_token = bytes(
            store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
        ).decode("ascii")
        assert new_token != old_token
        assert new_id != old_id
        assert new_pg.adapter.comm_id == ranks[1].session.get("default").adapter.comm_id
        # All members wrote done/<rank> for the old
        # attempt, so starting the new attempt prunes the whole old attempt
        # prefix (old records may not be kept forever, and must never be
        # overwritten/reused as current records).
        assert not any(k in store.data for k in old_keys), (
            "old attempt records should have been pruned after all members "
            "consumed the terminal state and a new attempt started"
        )
        # new attempt lives under its own token
        assert any(
            k.startswith(f"{prefix}{new_token}/") and k.endswith("/nccl_id")
            for k in store.data
        )
    finally:
        for env in ranks:
            try:
                env.session.close(timeout=1.0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# reduce_scatter INT_MAX byte bound (pure arithmetic, no huge buffers)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dtype,itemsize",
    [
        (np.int8, 1),
        (np.uint8, 1),
        (np.int32, 4),
        (np.uint32, 4),
        (np.int64, 8),
        (np.uint64, 8),
        (np.float16, 2),
        (np.float32, 4),
        (np.float64, 8),
    ],
)
def test_reduce_scatter_byte_limit_boundary_arithmetic(dtype, itemsize):
    int_max = 2**31 - 1
    expected = int_max // itemsize
    assert expected * itemsize <= int_max
    assert (expected + 1) * itemsize > int_max
    assert collective_utils.gloo_reduce_scatter_max_elements(itemsize) == expected
    # C++ pure helpers (bound on all platforms; they never touch a buffer)
    assert xp.gloo_reduce_scatter_max_elements(itemsize) == expected
    xp.gloo_reduce_scatter_validate_size(expected, itemsize)
    with pytest.raises(ValueError, match="INT_MAX"):
        xp.gloo_reduce_scatter_validate_size(expected + 1, itemsize)
    # Python-side pure validator (used before any native call) agrees.
    collective_utils.validate_gloo_reduce_scatter_size(expected, itemsize, dtype)
    with pytest.raises(ValueError, match="INT_MAX"):
        collective_utils.validate_gloo_reduce_scatter_size(
            expected + 1, itemsize, dtype
        )
    with pytest.raises(ValueError, match="INT_MAX"):
        collective_utils.validate_gloo_reduce_scatter_size(2**31, itemsize, dtype)
    # Element count itself fits int32, but bytes overflow int32.
    with pytest.raises(ValueError, match="INT_MAX"):
        xp.gloo_reduce_scatter_validate_size(expected + 1, itemsize)
    # Zero size is valid.
    xp.gloo_reduce_scatter_validate_size(0, itemsize)


def test_reduce_scatter_float32_2pow29_is_rejected_by_limit():
    # 2**29 float32 elements = 2 GiB: element count fits int32, bytes do not.
    assert 2**29 <= 2**31 - 1
    assert 2**29 * 4 > 2**31 - 1
    assert collective_utils.gloo_reduce_scatter_max_elements(4) == 536870911
    with pytest.raises(ValueError, match="INT_MAX"):
        xp.gloo_reduce_scatter_validate_size(2**29, 4)
    # C++ pure helper rejects invalid element sizes / negative counts.
    with pytest.raises(ValueError):
        xp.gloo_reduce_scatter_max_elements(0)
    with pytest.raises(ValueError):
        xp.gloo_reduce_scatter_max_elements(9)
    with pytest.raises(ValueError):
        xp.gloo_reduce_scatter_validate_size(-1, 4)


# ---------------------------------------------------------------------------
# alignment and strict CUDA-array-interface validation
# ---------------------------------------------------------------------------
def _dev_array(**kwargs):
    base = dict(
        shape=(4,),
        dtype=np.float32,
        ptr=0x1000,
        device_id=1,
        writeable=True,
        c_contiguous=True,
    )
    base.update(kwargs)
    return FakeCupyArray(base.pop("shape"), base.pop("dtype"), **base)


def test_unaligned_numpy_view_rejected_before_native():
    buf = bytearray(33)
    unaligned = np.ndarray((4,), dtype=np.int64, buffer=buf, offset=1)
    assert unaligned.flags.c_contiguous is True
    assert unaligned.flags.aligned is False
    recv = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError, match="aligned"):
        collective_utils.validate_allreduce(
            unaligned, recv, backend="gloo", rank=0, world_size=1
        )
    # A naturally aligned copy of the same data is accepted.
    good = np.array(unaligned, copy=True)
    assert good.flags.aligned
    s, r, _op, _alg = collective_utils.validate_allreduce(
        good, recv, backend="gloo", rank=0, world_size=1
    )
    assert s.ptr == good.ctypes.data and r.ptr == recv.ctypes.data
    # A pointer that is not aligned to the dtype alignment (even if some
    # duck-typed wrapper claimed `flags.aligned`) is rejected by the explicit
    # pointer check.  Build a deterministic misaligned view.
    base = np.zeros(32, dtype=np.uint8)
    offset = ((8 - int(base.ctypes.data) % 8) % 8) + 1  # 1..8, never 8-aligned
    arr = np.ndarray((1,), dtype=np.int64, buffer=base, offset=offset)
    assert int(arr.ctypes.data) % 8 != 0
    with pytest.raises(ValueError, match="aligned"):
        collective_utils.validate_allreduce(
            arr, np.zeros(1, dtype=np.int64), backend="gloo", rank=0, world_size=1
        )


def test_device_interface_requires_readonly_pointer_strides_device():
    ok = _dev_array()
    info = collective_utils.resolve_buffer(
        ok, op="allreduce", name="send_data", backend="nccl", device_id=1
    )
    assert info.ptr == 0x1000 and info.size == 4 and info.is_device

    # Missing strides in the interface -> cannot verify layout.
    missing_strides = _dev_array()
    missing_strides.__cuda_array_interface__ = dict(
        missing_strides.__cuda_array_interface__
    )
    missing_strides.__cuda_array_interface__.pop("strides")
    with pytest.raises(ValueError, match="strides"):
        collective_utils.resolve_buffer(
            missing_strides,
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=1,
        )

    # Missing/invalid data pair -> cannot verify pointer/read-only.
    bad_data = _dev_array()
    bad_data.__cuda_array_interface__ = dict(bad_data.__cuda_array_interface__)
    bad_data.__cuda_array_interface__["data"] = 0x1000
    with pytest.raises(ValueError, match="data"):
        collective_utils.resolve_buffer(
            bad_data, op="allreduce", name="send_data", backend="nccl", device_id=1
        )

    # Pointer mismatch between interface and data.ptr.
    wrong_ptr = _dev_array()
    wrong_ptr.__cuda_array_interface__ = dict(wrong_ptr.__cuda_array_interface__)
    wrong_ptr.__cuda_array_interface__["data"] = (0x2000, False)
    with pytest.raises(ValueError, match="differs"):
        collective_utils.resolve_buffer(
            wrong_ptr, op="allreduce", name="send_data", backend="nccl", device_id=1
        )

    # Read-only output rejected (interface read-only bit + flags.writeable).
    ro = _dev_array(writeable=False)
    assert ro.__cuda_array_interface__["data"][1] is True
    with pytest.raises(ValueError, match="writable"):
        collective_utils.resolve_buffer(
            ro,
            op="allreduce",
            name="recv_data",
            backend="nccl",
            device_id=1,
            writable=True,
        )
    # A read-only send buffer is fine.
    s = collective_utils.resolve_buffer(
        ro, op="allreduce", name="send_data", backend="nccl", device_id=1
    )
    assert s.writable is False

    # Unknown device cannot be verified -> rejected.
    no_dev = _dev_array()
    no_dev.device = None
    with pytest.raises(ValueError, match="device"):
        collective_utils.resolve_buffer(
            no_dev, op="allreduce", name="send_data", backend="nccl", device_id=1
        )

    # Wrong device rejected.
    with pytest.raises(ValueError, match="device"):
        collective_utils.resolve_buffer(
            _dev_array(device_id=2),
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=1,
        )

    # Non-contiguous strides rejected as layout error before native.
    strided = _dev_array(c_contiguous=False, strides=(8,))
    with pytest.raises(ValueError, match="contiguous|strides"):
        collective_utils.resolve_buffer(
            strided,
            op="allreduce",
            name="send_data",
            backend="nccl",
            device_id=1,
        )

    # A duck object without a CUDA array interface is not silently accepted.
    plain = SimpleNamespace(
        data=SimpleNamespace(ptr=0x1000),
        dtype=np.dtype(np.float32),
        shape=(4,),
        strides=(4,),
        size=4,
        device=SimpleNamespace(id=1),
        flags=SimpleNamespace(c_contiguous=True, writeable=True),
    )
    with pytest.raises(TypeError):
        collective_utils.resolve_buffer(
            plain, op="allreduce", name="send_data", backend="nccl", device_id=1
        )


# ---------------------------------------------------------------------------
# timeout granularity and per-group timeout precedence
# ---------------------------------------------------------------------------
def test_submillisecond_rejected_and_tcpstore_uses_milliseconds():
    with pytest.raises(ValueError, match="granularity|1 ms"):
        resolve_timeout(0.0005)
    assert resolve_timeout(0.05) == 0.05

    port = find_free_port()
    t0 = time.monotonic()
    with pytest.raises(Exception) as ei:
        CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=1,
            world_size=2,
            backend="gloo",
            timeout=0.05,
        )
    elapsed = time.monotonic() - t0
    msg = str(ei.value)
    assert "timed out" in msg.lower()
    assert "after 0s" not in msg.lower(), msg
    assert "50ms" in msg or "0.05" in msg, msg
    assert elapsed < 1.5, elapsed


def test_default_group_uses_session_timeout_and_subgroup_can_override():
    # Gloo single-rank default group: explicit init timeout beats pg_options.
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=3.0,
    )
    try:
        opts = ProcessGroup.Options()
        opts.timeout = 0.2
        pg = session.create_default_group(pg_options=opts)
        assert pg.timeout == pytest.approx(3.0)
        ctx_timeout = pg._context.getTimeout().total_seconds()
        assert 2.0 <= ctx_timeout <= 3.0, ctx_timeout
    finally:
        session.close(timeout=2.0)

    # NCCL mock: default group ignores pg_options override; subgroup honors it.
    ranks, store = make_cluster(3, timeout=5.0)
    try:
        opts_default = ProcessGroup.Options()
        opts_default.timeout = 0.2
        default_names = _run_concurrent(
            [
                lambda env=env: env.session.create_default_group(
                    pg_options=opts_default
                )
                for env in ranks
            ]
        )
        assert all(pg is not None for pg in default_names)
        for env in ranks:
            assert env.session.get("default").timeout == pytest.approx(5.0)

        opts_short = ProcessGroup.Options()
        opts_short.timeout = 0.3
        opts_long = ProcessGroup.Options()
        opts_long.timeout = 1.5
        names_12 = session_subgroup(None, ranks, [1, 2])  # no override -> session 5.0
        assert names_12[1] == names_12[2]
        assert ranks[1].session.get(names_12[1]).timeout == pytest.approx(5.0)

        # New subgroup [0, 2] with an explicit 0.3s override.  Both members
        # are present so creation succeeds quickly; the effective timeout is
        # what the group will use for its store waits.
        def create_override(env):
            return env.session.create_subgroup([0, 2], pg_options=opts_short)

        names_02 = _run_concurrent(
            [lambda: create_override(ranks[0]), lambda: create_override(ranks[2])]
        )
        assert names_02 == [names_02[0], names_02[0]]
        assert ranks[0].session.get(names_02[0]).timeout == pytest.approx(0.3)
        assert ranks[2].session.get(names_02[0]).timeout == pytest.approx(0.3)

        # Missing-member wait actually uses the 0.3s subgroup override, not
        # the 5s session timeout: only root (global 0 = group rank 0) tries.
        t0 = time.monotonic()
        with pytest.raises(StoreTimeoutError) as ei:
            ranks[0].session.create_subgroup([0, 1], pg_options=opts_short)
        elapsed = time.monotonic() - t0
        assert 0.15 <= elapsed < 2.0, elapsed
        assert "0.300" in str(ei.value) or "0.3" in str(ei.value), str(ei.value)
    finally:
        for env in ranks:
            try:
                env.session.close(timeout=1.0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# non-Linux Gloo reduce_scatter error contract at ProcessGroup boundary
# ---------------------------------------------------------------------------
def test_reduce_scatter_non_linux_clear_error_zero_length_noop():
    if collective_utils.os.name == "posix" and __import__("sys").platform.startswith(
        "linux"
    ):
        pytest.skip("Linux actually has Gloo reduce_scatter")
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    try:
        pg = session.create_default_group()
        send = np.arange(4, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        with pytest.raises(NotImplementedError, match="only supported on Linux"):
            pg.reduce_scatter(send, recv, [4])
        # zero-length remains the documented local no-op on every platform
        z = np.empty(0, dtype=np.int32)
        pg.reduce_scatter(z, z.copy(), [0])
    finally:
        session.close(timeout=2.0)


def test_concurrent_close_calls_serialize_and_complete_once():
    """Two concurrent full-session closes must not race store/env clearing."""
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    pg = session.create_default_group()
    started = threading.Event()
    release = threading.Event()
    errors = []

    def slow():
        started.set()
        assert release.wait(10.0)
        return "ok"

    fut_holder = {}

    async def submit():
        fut_holder["f"] = pg.submit(slow)

    asyncio.run(submit())
    assert started.wait(2.0)

    def closer():
        try:
            session.close(timeout=5.0)
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    t1 = threading.Thread(target=closer)
    t2 = threading.Thread(target=closer)
    t1.start()
    t2.start()
    time.sleep(0.1)
    release.set()
    t1.join(10.0)
    t2.join(10.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert errors == [], errors
    assert session._close_complete is True
    assert session.closed is True
    assert session.store is None
    assert pg.state == "closed"
    # Same port reusable after concurrent close.
    s2 = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    s2.close(timeout=2.0)


def test_invalid_close_timeout_leaves_session_group_untouched():
    """Invalid timeout must be rejected before the close state machine changes."""
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=find_free_port(),
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    try:
        pg = session.create_default_group()
        for bad in (-1.0, 0.0, float("nan"), float("inf"), 0.0005, "1", True):
            with pytest.raises((ValueError, TypeError)):
                session.close(timeout=bad)
            assert session._closed is False
            assert session._close_complete is False
            assert session._close_owner is None
            assert session._groups
            assert pg.state == "open" and pg.closed is False
            # still fully usable
            a = np.ones(2, dtype=np.int32)
            b = np.zeros(2, dtype=np.int32)
            pg.allreduce(a, b)
            assert b.tolist() == [1, 1]
        for bad in (-1.0, float("nan"), float("inf"), "1", True):
            with pytest.raises((ValueError, TypeError)):
                pg.close(timeout=bad)
            assert pg.state == "open" and pg.closed is False
            pg.allreduce(np.ones(2, dtype=np.int32), np.zeros(2, dtype=np.int32))
        # Valid bounded close still works afterwards.
        session.close(timeout=2.0)
        assert session._close_complete is True
    finally:
        if session._close_complete is False:
            session.close(timeout=2.0)


# ---------------------------------------------------------------------------
# Standalone PG with exhausted/sub-ms remaining deadline
# ---------------------------------------------------------------------------
def _standalone_gloo_pg(port, timeout=5.0):
    opts = ProcessGroup.Options()
    opts.master_ip = "127.0.0.1"
    opts.master_port = port
    opts.timeout = timeout
    return ProcessGroupGloo("127.0.0.1", 0, 1, group_name="default", pg_options=opts)


def test_standalone_gloo_zero_timeout_closes_own_session_and_reuses_port():
    port = find_free_port()
    pg = _standalone_gloo_pg(port)
    assert pg._own_session is True and pg._session is not None
    # An idle standalone group can be closed with an already-exhausted
    # deadline: the internal remaining is clamped to the 1 ms granularity, the
    # own session is closed (not orphaned) and the port is released.
    pg.close(timeout=0.0)
    assert pg.state == "closed"
    assert pg._session is None
    s = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    s.close(timeout=2.0)


def test_standalone_gloo_drain_timeout_keeps_own_session_for_retry():
    port = find_free_port()
    pg = _standalone_gloo_pg(port)
    started = threading.Event()
    release = threading.Event()

    def slow():
        started.set()
        assert release.wait(10.0)
        return "done"

    async def scenario():
        fut = pg.submit(slow)
        assert await asyncio.to_thread(started.wait, 2.0)
        with pytest.raises(TimeoutError):
            pg.close(timeout=0.01)
        # Must not have orphaned the standalone store before its session closed.
        assert pg.state == "draining"
        assert pg._session is not None
        release.set()
        await asyncio.wait_for(fut, timeout=10.0)
        # a completed future does not mean the executor worker thread has
        # exited yet (future delivery happens before _worker_exited).  Wait on
        # a bounded condition for the worker to finish; then the zero-second
        # close is a deterministic probe that can complete immediately.
        deadline = time.monotonic() + 5.0
        while pg._executor is not None and pg._executor.worker_alive:
            assert (
                time.monotonic() < deadline
            ), "worker did not exit after future completion"
            await asyncio.sleep(0.002)
        # Retry with an exhausted deadline (0.0) after the worker has exited.
        pg.close(timeout=0.0)
        assert pg.state == "closed"
        assert pg._session is None

    try:
        asyncio.run(scenario())
        s = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=0,
            world_size=1,
            backend="gloo",
            timeout=2.0,
        )
        s.close(timeout=2.0)
    finally:
        release.set()
        if pg.state != "closed":
            try:
                pg.close(timeout=2.0)
            except Exception:
                pass


def test_zero_timeout_close_can_retry_while_worker_exits():
    """A zero-timeout probe can race with worker exit.

    A future may already be resolved while the executor's worker thread has
    not marked itself exited yet.  With a controlled executor stub that reports
    "not drained" for a zero timeout, close(timeout=0) must be a bounded probe:
    it raises TimeoutError, keeps the group draining/session retryable and does
    not free the context.  Once the worker reports exited, a positive retry
    completes and the port is reusable.
    """

    class _FinishingExecutor:
        def __init__(self):
            self.closed = False
            self.calls = []

        def close(self, timeout=None):
            self.calls.append(timeout)
            return self.closed

        def is_worker_thread(self):
            return False

    port = find_free_port()
    pg = _standalone_gloo_pg(port)
    stub = _FinishingExecutor()
    pg._executor = stub
    try:
        # Probe while the worker is still exiting: zero-second probe must not
        # free the context/workspace (a retry must be possible).
        with pytest.raises(TimeoutError):
            pg.close(timeout=0.0)
        assert pg.state == "draining" and pg.closed is True
        assert pg._session is not None
        assert pg._context is not None
        assert stub.calls == [0.0]

        # Worker exits; positive retry completes within its deadline.
        stub.closed = True
        pg.close(timeout=2.0)
        assert pg.state == "closed"
        assert pg._session is None
        assert pg._context is None
        assert stub.calls == [0.0, pytest.approx(2.0, abs=0.2)]
        # Same port reusable immediately after the closed standalone session.
        s = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=0,
            world_size=1,
            backend="gloo",
            timeout=2.0,
        )
        s.close(timeout=2.0)
    finally:
        if pg.state != "closed":
            try:
                pg.close(timeout=2.0)
            except Exception:
                pass


def test_tcpstore_server_wait_for_missing_workers_uses_ms_timeout():
    """The server's waitForWorkers loop must not truncate 50 ms to 1 s."""
    port = find_free_port()
    t0 = time.monotonic()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=2,
        backend="gloo",
        timeout=0.05,
    )
    elapsed = time.monotonic() - t0
    try:
        # Old duration_cast<seconds> truncation would wait ~1.0 s here.
        assert elapsed < 0.5, elapsed
    finally:
        session.close(timeout=1.0)
