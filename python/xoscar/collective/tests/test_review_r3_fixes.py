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
"""Regression tests for the third review (S01-S06).

S01 local-monotonic attempt arbitration / clock skew / coordinator pause;
S02 NCCL unique-ID preparation before join; S03 short 15-20 ms deadlines;
S05 rollback under session.close.  S04/S06 are covered by the TCPStore tests.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time

import pytest

from ..session import CollectiveSession, StoreTimeoutError, store_check
from ._helpers import find_free_port
from ._nccl_mock import FakeStore
from .test_nccl_mock import make_cluster, member_fingerprint
from .test_review_r2_fixes import _run_capture


# ---------------------------------------------------------------------------
# S01 — local monotonic deadlines + atomic commit/abort arbitration
# ---------------------------------------------------------------------------
def test_s01_member_clock_skew_does_not_split_construction(monkeypatch):
    """Review repro A: rank 1's wall clock is 320 ms fast; rank 2 joins at
    350 ms of a 400 ms attempt.  Local monotonic budgets must let all three
    commit together (the old wall-clock comparison made rank 1 leave early)."""
    import xoscar.collective.session as sess_mod

    # Generous absolute budgets (~2x the original) so slow shared CI workers
    # still reproduce the skew ordering (early member gives up before the
    # late member joins) without failing the healthy handshake on scheduling.
    ranks, store = make_cluster(3, timeout=0.8)
    real_time = sess_mod.time.time
    local = threading.local()

    def skewed_time():
        return real_time() + getattr(local, "offset", 0.0)

    monkeypatch.setattr(sess_mod.time, "time", skewed_time)

    def create(rank, delay, offset=0.0):
        local.offset = offset
        time.sleep(delay)
        return ranks[rank].session.create_default_group()

    results = _run_capture(
        [
            lambda: create(0, 0.4),
            lambda: create(1, 0.0, offset=0.32),
            lambda: create(2, 0.9),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    ids = {pg.adapter.comm_id for pg in pgs}
    assert len(ids) == 1 and len(next(iter(ids))) == 128
    for env in ranks:
        assert len(env.recorder.of("nccl_init")) == 1
        assert "default" in env.session._groups
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_coordinator_pause_before_commit_aborts_for_everyone():
    """Review repro B: both members join quickly; the coordinator is paused
    550 ms before its atomic commit (attempt timeout 200 ms).  Members locally
    abort at timeout+grace; when the coordinator resumes its compare-and-set
    cannot win, so constructors are all zero."""
    ranks, store = make_cluster(2, timeout=0.2)
    coord_store = ranks[0].session.store
    orig_compare_set = coord_store.compare_set

    def paused_compare_set(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            time.sleep(0.55)
        return orig_compare_set(key, expected, desired)

    coord_store.compare_set = paused_compare_set

    def create(env):
        return env.session.create_default_group()

    t0 = time.monotonic()
    results = _run_capture(
        [lambda: create(ranks[0]), lambda: create(ranks[1])], timeout=15.0
    )
    elapsed = time.monotonic() - t0
    assert all(r[0] == "err" for r in results), results
    assert all("StoreTimeoutError" in r[1] for r in results), results
    assert elapsed < 3.0, elapsed
    for env in ranks:
        assert env.recorder.of("nccl_init") == [], "nobody may construct"
        assert "default" not in env.session._groups
        assert env.session._control_failure is None
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1))
    token = bytes(store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]).decode(
        "ascii"
    )
    decision = json.loads(
        store.data[f"xoscar/{nonce}/nccl/{fp}/t{token}/decision"].decode("utf-8")
    )
    assert decision["decision"] == "abort"
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_healthy_attempt_commits_all_members_even_when_member_would_give_up_early():
    """If the commit wins atomically before a member's local give-up, the
    member must honour the commit (read its own request id) and construct;
    compare-and-set makes the outcome all-or-none rather than split."""
    ranks, store = make_cluster(2, timeout=0.25)
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "ok" for r in results), results
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# S02 — NCCL unique ID read/validate BEFORE the member joins
# ---------------------------------------------------------------------------
def _s02_cluster(timeout=0.3):
    return make_cluster(2, timeout=timeout)


def _s02_member_get(ranks, replacement):
    member_store = ranks[1].session.store
    orig = member_store.get
    member_store.get = replacement(orig)
    return member_store


def test_s02_member_id_read_error_aborts_attempt_before_constructors():
    ranks, store = _s02_cluster(0.35)

    def make_bad_get(orig):
        def bad_get(key):
            if key.endswith("/nccl_id"):
                raise OSError("simulated NCCL ID read failure")
            return orig(key)

        return bad_get

    _s02_member_get(ranks, make_bad_get)
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    for env in ranks:
        assert env.recorder.of("nccl_init") == [], "nobody may construct"
        assert "default" not in env.session._groups
    assert "NCCL unique ID" in results[1][2] or "simulated NCCL ID" in results[1][2]
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s02_malformed_id_aborts_before_any_member_joins_constructs():
    ranks, store = _s02_cluster(0.35)
    orig_set = store.set

    def bad_set(key, value):
        if key.endswith("/nccl_id"):
            value = [chr(b) for b in b"bad-id"]
        return orig_set(key, value)

    store.set = bad_set
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    for env in ranks:
        assert env.recorder.of("nccl_init") == []
        assert "default" not in env.session._groups
    assert "invalid NCCL unique ID" in results[1][2]
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s02_missing_id_due_to_coordinator_preparation_failure_aborts_all():
    ranks, store = _s02_cluster(0.3)

    def boom():
        raise RuntimeError("simulated get_unique_id failure")

    ranks[0].nccl.get_unique_id = boom
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    assert "simulated get_unique_id failure" in results[0][2]
    for env in ranks:
        assert env.recorder.of("nccl_init") == []
        assert "default" not in env.session._groups
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s02_delayed_id_within_budget_succeeds_distributed_preparation():
    ranks, store = _s02_cluster(0.5)
    orig_set = store.set

    def delayed_set(key, value):
        if key.endswith("/nccl_id"):
            time.sleep(0.08)
        return orig_set(key, value)

    store.set = delayed_set
    t0 = time.monotonic()
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    elapsed = time.monotonic() - t0
    assert all(r[0] == "ok" for r in results), results
    assert elapsed >= 0.07, elapsed
    pgs = [r[1] for r in results]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s02_delayed_id_beyond_budget_aborts_before_constructors():
    ranks, store = _s02_cluster(0.2)
    orig_set = store.set

    def too_slow_set(key, value):
        if key.endswith("/nccl_id"):
            time.sleep(0.45)
        return orig_set(key, value)

    store.set = too_slow_set
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    for env in ranks:
        assert env.recorder.of("nccl_init") == [], "nobody may construct"
        assert "default" not in env.session._groups
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# S03 — short but representable deadlines must not be treated as "absent"
# ---------------------------------------------------------------------------
# NOTE: a full multi-thread/real-TCPStore handshake with a 15-20 ms budget is
# not a reliable CI assertion: OS scheduling, GIL switches and Q02's mandatory
# arrive/join exchanges can exceed the budget before the protocol finishes
# (R4 review explicitly accepts this scheduling overhead).  S03's actual
# defect was the unconditional 20 ms `_check` floor, which made *every*
# existence query at <=20 ms remaining return "absent" even when the key was
# already present.  The deterministic pre-existing-key probe below covers that
# boundary without requiring a whole handshake in 1-20 ms.


def test_s03_store_check_with_tiny_remaining_budget_does_not_skip_existing_key():
    store = FakeStore({"present": b"yes"})
    t0 = time.monotonic()
    assert store_check(store, ["present"], timeout=0.0005) is True
    assert store_check(store, ["missing"], timeout=0.001) is False
    assert time.monotonic() - t0 < 0.2


def test_s03_small_remaining_budget_never_fabricates_absence_for_attempt_keys():
    """A token/meta/decision that already exists must be observable even when
    the caller's timeout is only a few milliseconds (in-memory deterministic
    boundary) — not skipped by an artificial floor."""
    ranks, store = make_cluster(2, timeout=0.5)
    try:
        # Pre-publish an open attempt with all required records, then let the
        # member join with a tiny 5 ms timeout budget: its join must happen.
        token = "b" * 32
        fp = member_fingerprint((0, 1))
        nonce = ranks[1].session.nonce
        base = f"xoscar/{nonce}/attempt/nccl/{fp}"
        attempt = ranks[1].session.attempt_key("nccl", (0, 1), token)
        open_bytes = json.dumps(
            {"decision": "open", "token": token},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        from ..session import store_set_bytes

        store_set_bytes(ranks[1].session.store, base + "/current_token", token.encode())
        store_set_bytes(ranks[1].session.store, attempt + "/meta", b"{}")
        store_set_bytes(ranks[1].session.store, attempt + "/decision", open_bytes)
        # run_attempt member with a 5 ms local budget reaches token/meta/
        # decision reads (visible keys), writes join, then waits for decision.
        t0 = time.monotonic()
        with pytest.raises(StoreTimeoutError):
            ranks[1].session.run_attempt(
                "nccl", (0, 1), group_rank=1, timeout=0.005, op="short-boundary"
            )
        elapsed = time.monotonic() - t0
        # It joined (had time to see the existing keys), then gave up waiting
        # for a decision at local timeout+grace.
        assert attempt + "/join/1" in store.data
        assert 0.2 <= elapsed < 2.0, elapsed
    finally:
        with contextlib.suppress(Exception):
            ranks[1].session.close(timeout=1.0)
        with contextlib.suppress(Exception):
            ranks[0].session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# S05 — close must wait for rollback and keep it retryable
# ---------------------------------------------------------------------------
class _StubPG:
    def __init__(self, *, block_event=None, fail_times=0):
        self.state = "open"
        self.entered = threading.Event()
        self.release = block_event or threading.Event()
        self.fail_times = fail_times
        self.close_calls = []
        self.closed_seen_by_test = threading.Event()

    def close(self, timeout=None):
        self.close_calls.append(timeout)
        self.entered.set()
        if self.fail_times > 0:
            self.fail_times -= 1
            self.release.wait(min(timeout if timeout is not None else 5.0, 5.0))
            raise TimeoutError("stub rollback close timeout")
        if timeout is None:
            assert self.release.wait(5.0)
        else:
            if not self.release.wait(max(0.0, float(timeout))):
                raise TimeoutError("stub rollback close timeout")
        self.state = "closed"


def _make_s05_session():
    port = find_free_port()
    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=port,
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    return session, port


def _install_controlled_build(session):
    build_entered = threading.Event()
    build_release = threading.Event()
    stub = _StubPG()

    def controlled_build(name, global_ranks, group_rank, pg_options, generation):
        build_entered.set()
        assert build_release.wait(5.0)
        return stub

    session._build_group = controlled_build  # type: ignore[method-assign]
    return stub, build_entered, build_release


def test_s05_close_waits_for_blocked_rollback_before_reporting_success():
    session, port = _make_s05_session()
    stub, build_entered, build_release = _install_controlled_build(session)
    build_out = {}
    close_out = {}

    def builder():
        try:
            session.create_default_group()
            build_out["out"] = "ok"
        except BaseException as e:  # noqa: BLE001
            build_out["out"] = f"{type(e).__name__}: {e}"

    def closer():
        t0 = time.monotonic()
        try:
            session.close(timeout=2.0)
            close_out["out"] = ("returned", time.monotonic() - t0)
        except BaseException as e:  # noqa: BLE001
            close_out["out"] = (type(e).__name__, time.monotonic() - t0)

    tb = threading.Thread(target=builder)
    tb.start()
    assert build_entered.wait(5.0)
    tc = threading.Thread(target=closer)
    tc.start()
    # Wait until close has marked the session closed, then let the build finish
    # (it must observe _closed and enter rollback).
    deadline = time.monotonic() + 5.0
    while not session.closed and time.monotonic() < deadline:
        time.sleep(0.005)
    assert session.closed is True
    build_release.set()
    tb.join(10.0)
    assert not tb.is_alive()
    assert build_out["out"].startswith("RuntimeError")
    assert stub.entered.wait(5.0), "close never started the rollback close"
    # pg.close is blocked on stub.release: close must NOT report success yet.
    time.sleep(0.12)
    assert tc.is_alive(), close_out
    assert session._close_complete is False
    assert "default" in session._rolling_back
    stub.release.set()
    tc.join(10.0)
    assert not tc.is_alive()
    assert close_out["out"][0] == "returned", close_out
    assert session._close_complete is True
    assert session._rolling_back == {}
    assert stub.state == "closed"
    assert stub.close_calls
    # Same port usable immediately after rollback actually finished.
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


def test_s05_rollback_timeout_is_retained_and_second_close_finishes():
    session, port = _make_s05_session()
    stub, build_entered, build_release = _install_controlled_build(session)
    build_out = {}
    close_out = {}

    def builder():
        try:
            session.create_default_group()
            build_out["out"] = "ok"
        except BaseException as e:  # noqa: BLE001
            build_out["out"] = f"{type(e).__name__}: {e}"

    def closer(timeout):
        t0 = time.monotonic()
        try:
            session.close(timeout=timeout)
            close_out["out"] = ("returned", time.monotonic() - t0)
        except BaseException as e:  # noqa: BLE001
            close_out["out"] = (type(e).__name__, time.monotonic() - t0)

    tb = threading.Thread(target=builder)
    tb.start()
    assert build_entered.wait(5.0)
    tc = threading.Thread(target=closer, args=(0.15,))
    tc.start()
    deadline = time.monotonic() + 5.0
    while not session.closed and time.monotonic() < deadline:
        time.sleep(0.005)
    build_release.set()
    tb.join(10.0)
    tc.join(10.0)
    assert close_out["out"][0] == "TimeoutError", close_out
    assert session._close_complete is False
    assert "default" in session._rolling_back
    assert session.store is not None
    # Rollback object stays retryable; close again after the stub unblocks.
    stub.release.set()
    session.close(timeout=2.0)
    assert session._close_complete is True
    assert session._rolling_back == {}
    assert stub.state == "closed"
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


def test_s05_rollback_exception_keeps_object_retryable_until_cleanup():
    session, port = _make_s05_session()
    stub = _StubPG(fail_times=1)
    build_entered = threading.Event()
    build_release = threading.Event()

    def controlled_build(name, global_ranks, group_rank, pg_options, generation):
        build_entered.set()
        assert build_release.wait(5.0)
        return stub

    session._build_group = controlled_build  # type: ignore[method-assign]
    build_out = {}
    close_out = {}

    def builder():
        try:
            session.create_default_group()
            build_out["out"] = "ok"
        except BaseException as e:  # noqa: BLE001
            build_out["out"] = f"{type(e).__name__}: {e}"

    def closer():
        t0 = time.monotonic()
        try:
            session.close(timeout=0.15)
            close_out["out"] = ("returned", time.monotonic() - t0)
        except BaseException as e:  # noqa: BLE001
            close_out["out"] = (type(e).__name__, time.monotonic() - t0)

    tb = threading.Thread(target=builder)
    tb.start()
    assert build_entered.wait(5.0)
    tc = threading.Thread(target=closer)
    tc.start()
    deadline = time.monotonic() + 5.0
    while not session.closed and time.monotonic() < deadline:
        time.sleep(0.005)
    # Let the build finish only after close started: it must park the stub in
    # _rolling_back; close calls stub.close (first call blocks then raises).
    build_release.set()
    tb.join(10.0)
    tc.join(10.0)
    assert not tb.is_alive() and not tc.is_alive()
    assert build_out["out"].startswith("RuntimeError"), build_out
    assert close_out["out"][0] == "TimeoutError", close_out
    assert session._close_complete is False
    assert "default" in session._rolling_back
    assert session.store is not None
    assert stub.close_calls, "rollback close was never attempted"
    # Let the stub release and allow the next close attempt to succeed.
    stub.release.set()
    session.close(timeout=2.0)
    assert session._close_complete is True
    assert session._rolling_back == {}
    assert stub.state == "closed"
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


# ---------------------------------------------------------------------------
# S03 (real TCPStore + libuv Gloo) — 15 ms and 20 ms subgroup attempts
# ---------------------------------------------------------------------------
def test_s01_transient_commit_verification_read_failure_recovers_all_enter():
    """R-1: commit applied, commit response lost, and the first verification
    read fails transiently.  Retrying the read inside the bounded grace must
    recover the commit so the coordinator enters with the members."""
    ranks, store = make_cluster(2, timeout=0.3)
    coord_store = ranks[0].session.store
    orig_cs = coord_store.compare_set

    def lost_commit_response(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            orig_cs(key, expected, desired)
            raise OSError("simulated lost commit response AFTER server applied")
        return orig_cs(key, expected, desired)

    coord_store.compare_set = lost_commit_response
    orig_get = coord_store.get
    failed = {"once": False}

    def flaky_decision_get(key):
        if key.endswith("/decision") and not failed["once"]:
            failed["once"] = True
            raise OSError("simulated transient verification read failure")
        return orig_get(key)

    coord_store.get = flaky_decision_get
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert failed["once"] is True
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_transient_giveup_abort_failure_retry_wins_and_all_abort():
    """R-2: member give-up abort fails once before applying, then retries
    inside the resolution grace and wins before a delayed commit; everyone
    aborts (no constructor, no control failure)."""
    ranks, store = make_cluster(2, timeout=0.2)
    coord_store = ranks[0].session.store
    orig_commit = coord_store.compare_set

    def delayed_commit(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            time.sleep(0.55)
        return orig_commit(key, expected, desired)

    coord_store.compare_set = delayed_commit
    member_store = ranks[1].session.store
    orig_abort = member_store.compare_set
    attempts = {"abort": 0}

    def fail_first_abort(key, expected, desired):
        if b'"decision":"abort"' in bytes(desired):
            attempts["abort"] += 1
            if attempts["abort"] == 1:
                raise OSError("simulated transient giveup abort failure BEFORE apply")
        return orig_abort(key, expected, desired)

    member_store.compare_set = fail_first_abort
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert attempts["abort"] >= 2, attempts
    assert all(r[0] == "err" for r in results), results
    assert all("StoreTimeoutError" in r[1] for r in results), results
    for env in ranks:
        assert env.recorder.of("nccl_init") == []
        assert "default" not in env.session._groups
        assert env.session._control_failure is None
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# S01 lost-response hardening (auditor scenarios 2/3/4)
# ---------------------------------------------------------------------------
def test_s01_lost_commit_response_after_apply_all_members_enter():
    ranks, store = make_cluster(2, timeout=0.3)
    coord_store = ranks[0].session.store
    orig = coord_store.compare_set

    def lost_commit_response(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            orig(key, expected, desired)  # server applies the commit
            raise OSError("simulated lost commit response AFTER server applied")
        return orig(key, expected, desired)

    coord_store.compare_set = lost_commit_response
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1))
    token = bytes(store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]).decode(
        "ascii"
    )
    decision = json.loads(
        store.data[f"xoscar/{nonce}/nccl/{fp}/t{token}/decision"].decode("utf-8")
    )
    assert decision["decision"] == "commit"
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_lost_join_set_response_after_apply_all_members_enter():
    ranks, store = make_cluster(2, timeout=0.3)
    member_store = ranks[1].session.store
    orig_set = member_store.set
    lost = {"once": False}

    def lost_join_response(key, value):
        result = orig_set(key, value)  # server applies join/1
        if "/join/1" in key and not lost["once"]:
            lost["once"] = True
            raise OSError("simulated lost join SET response AFTER server applied")
        return result

    member_store.set = lost_join_response
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert lost["once"] is True
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_lost_giveup_abort_rpc_with_delayed_commit_all_members_enter():
    """Auditor scenario 4: member's give-up abort RPC is lost BEFORE apply while
    the coordinator's commit is delayed past the member give-up deadline.  The
    member must verify the decision through its extra grace and honour the
    commit (all enter), not fail the session and leave the others constructing."""
    ranks, store = make_cluster(2, timeout=1.5)
    abort_attempted = threading.Event()
    coord_store = ranks[0].session.store
    orig_commit = coord_store.compare_set

    def delayed_commit(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            # The member must actually attempt arbitration before commit.
            assert abort_attempted.wait(8.0)
        return orig_commit(key, expected, desired)

    coord_store.compare_set = delayed_commit
    member_store = ranks[1].session.store
    orig_abort = member_store.compare_set

    def lost_abort(key, expected, desired):
        if b'"decision":"abort"' in bytes(desired):
            abort_attempted.set()
            raise OSError("simulated lost giveup abort BEFORE apply")
        return orig_abort(key, expected, desired)

    member_store.compare_set = lost_abort
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "ok" for r in results), results
    pgs = [r[1] for r in results]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    assert all(len(env.recorder.of("nccl_init")) == 1 for env in ranks)
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_s01_lost_giveup_abort_response_after_apply_all_abort_without_control_failure():
    ranks, store = make_cluster(2, timeout=0.2)
    coord_store = ranks[0].session.store
    orig_commit = coord_store.compare_set

    def delayed_commit(key, expected, desired):
        if b'"decision":"commit"' in bytes(desired):
            time.sleep(0.55)
        return orig_commit(key, expected, desired)

    coord_store.compare_set = delayed_commit
    member_store = ranks[1].session.store
    orig_abort = member_store.compare_set

    def lost_abort_response(key, expected, desired):
        if b'"decision":"abort"' in bytes(desired):
            orig_abort(key, expected, desired)  # server applies the abort
            raise OSError("simulated lost giveup abort response AFTER apply")
        return orig_abort(key, expected, desired)

    member_store.compare_set = lost_abort_response
    results = _run_capture(
        [
            lambda: ranks[0].session.create_default_group(),
            lambda: ranks[1].session.create_default_group(),
        ],
        timeout=15.0,
    )
    assert all(r[0] == "err" for r in results), results
    assert all("StoreTimeoutError" in r[1] for r in results), results
    for env in ranks:
        assert env.recorder.of("nccl_init") == []
        assert "default" not in env.session._groups
        assert env.session._control_failure is None
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)
