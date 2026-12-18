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
"""Regression tests for the fourth review (Q01-Q07).

* Q01: real C++ TCPStore clients + a local TCPStore wire server; a single lost
  commit response drops the client's primary connection, so the coordinator
  must recover the terminal decision over a fresh read-only connection
  (``get_recovered``) and publish an execute confirmation; when recovery is
  impossible nobody enters native init.
* Q02: participant-confirmed rounds (arrive/<rank>), token published before
  preparation, bounded same-reason propagation, no cross-round joining on an
  early coordinator retry.
* Q03: session.close linearization blocks new work on existing/held PGs,
  get()/has()/submit; queued executor work still drains.
* Q04: a connection-dropping short CHECK timeout marks the session failed
  rather than retryable; healthy NOT_READY stays retryable.
* Q05: wait releases the store lock between complete CHECK exchanges; control
  writes/CAS carry the remaining attempt budget.
* Q06: bounded attempt-record retention with done/<rank> markers + pruning.
* Q07: Windows/Linux C-integer dtype aliases (np.intc/np.uintc, dtype "i") are
  canonicalized before dispatch/bitwise checks.
"""
from __future__ import annotations

import contextlib
import json
import socket
import struct
import threading
import time
from datetime import timedelta

import numpy as np
import pytest

from .. import utils as collective_utils
from .. import xoscar_pygloo as xp
from ..common import CollectiveReduceOp
from ..session import (
    CollectiveSession,
    StoreTimeoutError,
    create_host_store,
    store_check,
    store_set_bytes,
)
from ._helpers import find_free_port
from ._nccl_mock import (
    FakeStore,
    NativeBytesFakeStore,
    RecordingStore,
)
from .test_nccl_mock import (
    MockRank,
    _run_concurrent,
    group_name_for,
    make_cluster,
    member_fingerprint,
)
from .test_review_r2_fixes import _run_capture


# ---------------------------------------------------------------------------
# Local TCPStore wire server (Q01)
# ---------------------------------------------------------------------------
class _WireStoreServer:
    """Minimal thread-per-connection TCPStore wire server for Q01.

    Supports SET, COMPARE_SET, GET, ADD, CHECK, GETNUMKEYS, DELETE_KEY and
    DELETE_PREFIX.  A commit COMPARE_SET can be armed to apply-then-drop,
    drop-without-apply, or apply-then-delay its response; it can also close
    its listener after applying to simulate an unrecoverable coordinator-only
    connection failure while member connections remain alive.
    """

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(64)
        self.listener.settimeout(0.2)
        self.port = self.listener.getsockname()[1]
        self.lock = threading.Lock()
        self.data = {}
        self.stop = threading.Event()
        self.accepting = True
        self.conns = []
        self.threads = []
        self.drop_mode = None  # None | "apply" | "noapply" | "delay"
        self.drop_delay = 0.0
        self.stop_accepting = False
        self.commit_drops = 0
        self.compare_set_calls = 0
        self.delete_prefix_calls = 0
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

    def arm_commit_drop(self, mode, *, delay=0.0, stop_accepting=False):
        with self.lock:
            self.drop_mode = mode
            self.drop_delay = delay
            self.stop_accepting = stop_accepting

    def _accept_loop(self):
        while not self.stop.is_set() and self.accepting:
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            with self.lock:
                self.conns.append(conn)
            t = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            self.threads.append(t)
            t.start()

    @staticmethod
    def _recv_exact(conn, size, stop):
        buf = bytearray()
        while len(buf) < size:
            try:
                chunk = conn.recv(size - len(buf))
            except socket.timeout:
                if stop.is_set():
                    return None
                continue
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    @classmethod
    def _recv_u64(cls, conn, stop):
        b = cls._recv_exact(conn, 8, stop)
        return None if b is None else struct.unpack("<Q", b)[0]

    @classmethod
    def _recv_bytes(cls, conn, stop):
        n = cls._recv_u64(conn, stop)
        if n is None or n > 64 * 1024 * 1024:
            return None
        return cls._recv_exact(conn, n, stop)

    @classmethod
    def _recv_string(cls, conn, stop):
        return cls._recv_bytes(conn, stop)

    @staticmethod
    def _send_bytes(conn, data):
        conn.sendall(struct.pack("<Q", len(data)) + data)

    @staticmethod
    def _send_i64(conn, value):
        conn.sendall(struct.pack("<q", value))

    def _handle(self, conn):
        try:
            while not self.stop.is_set():
                q = self._recv_exact(conn, 1, self.stop)
                if q is None:
                    break
                code = q[0]
                if code == 0:  # SET
                    key = self._recv_string(conn, self.stop)
                    payload = self._recv_bytes(conn, self.stop)
                    if key is None or payload is None:
                        break
                    with self.lock:
                        self.data[key] = payload
                elif code == 1:  # COMPARE_SET
                    key = self._recv_string(conn, self.stop)
                    expected = self._recv_bytes(conn, self.stop)
                    desired = self._recv_bytes(conn, self.stop)
                    if key is None or expected is None or desired is None:
                        break
                    mode = None
                    delay = 0.0
                    with self.lock:
                        self.compare_set_calls += 1
                        current = self.data.get(key, b"")
                        is_commit = b'"decision":"commit"' in desired
                        armed = bool(is_commit and self.drop_mode)
                        if armed:
                            mode = self.drop_mode
                            delay = self.drop_delay
                            self.drop_mode = None
                            self.commit_drops += 1
                            if self.stop_accepting:
                                self.accepting = False
                                try:
                                    self.listener.close()
                                except OSError:
                                    pass
                        if mode == "noapply":
                            result = current
                        else:
                            if current == expected:
                                self.data[key] = desired
                                result = desired
                            else:
                                result = current
                    if mode == "noapply":
                        break  # drop response, commit not applied
                    if mode == "apply":
                        break  # commit applied above; drop response
                    if mode == "delay":
                        time.sleep(delay)
                        with contextlib.suppress(OSError):
                            self._send_bytes(conn, result)
                        continue
                    self._send_bytes(conn, result)
                elif code == 2:  # GET
                    key = self._recv_string(conn, self.stop)
                    if key is None:
                        break
                    with self.lock:
                        payload = self.data.get(key)
                    self._send_bytes(conn, b"" if payload is None else payload)
                elif code == 3:  # ADD
                    key = self._recv_string(conn, self.stop)
                    _ = self._recv_exact(conn, 8, self.stop)
                    if key is None:
                        break
                    self._send_i64(conn, 1)
                elif code == 4:  # CHECK
                    n = self._recv_u64(conn, self.stop)
                    if n is None:
                        break
                    keys = []
                    for _ in range(n):
                        k = self._recv_string(conn, self.stop)
                        if k is None:
                            break
                        keys.append(k)
                    with self.lock:
                        ready = all(k in self.data for k in keys)
                    conn.sendall(b"\x00" if ready else b"\x01")
                elif code == 6:  # GETNUMKEYS
                    with self.lock:
                        n = len(self.data)
                    self._send_i64(conn, n)
                elif code == 8:  # DELETE_KEY
                    key = self._recv_string(conn, self.stop)
                    if key is None:
                        break
                    with self.lock:
                        existed = self.data.pop(key, None) is not None
                    self._send_i64(conn, 1 if existed else 0)
                elif code == 12:  # DELETE_PREFIX
                    prefix = self._recv_string(conn, self.stop)
                    if prefix is None:
                        break
                    with self.lock:
                        self.delete_prefix_calls += 1
                        keys = [k for k in self.data if k.startswith(prefix)]
                        for k in keys:
                            del self.data[k]
                    self._send_i64(conn, len(keys))
                else:
                    break
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                conn.close()

    def close(self):
        self.stop.set()
        self.accepting = False
        with contextlib.suppress(OSError):
            self.listener.close()
        with self.lock:
            conns = list(self.conns)
        for c in conns:
            with contextlib.suppress(OSError):
                c.close()
        self.thread.join(2.0)
        for t in self.threads:
            t.join(1.0)


def _wire_client(port, timeout=2.0):
    opts = xp.rendezvous.TCPStoreOptions()
    opts.port = port
    opts.isServer = False
    opts.numWorkers = None
    opts.waitWorkers = False
    opts.timeout = timedelta(seconds=timeout)
    return xp.rendezvous.TCPStore("127.0.0.1", opts)


def _wire_cluster(server, *, count=2, timeout=0.6):
    # Rank 0's constructor publishes the session nonce; then rank 1 waits for
    # it.  Each rank gets its own real TCPStore client connection to the same
    # wire server.
    ranks = []
    for r in range(count):
        ranks.append(MockRank(r, count, _wire_client(server.port), timeout=timeout))
    return ranks


# ---------------------------------------------------------------------------
# Q01 — one lost commit response over real TCPStore
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode,delay,stop,expect_ok,min_elapsed,max_elapsed",
    [
        (None, 0.0, False, True, 0.0, 2.0),
        ("apply", 0.0, False, True, 0.0, 2.0),
        ("noapply", 0.0, False, False, 0.0, 2.0),
        ("delay", 0.8, False, True, 0.5, 2.5),
        ("apply", 0.0, True, False, 0.2, 3.0),
    ],
)
def test_q01_lost_commit_response_real_tcpstore(
    mode, delay, stop, expect_ok, min_elapsed, max_elapsed
):
    server = _WireStoreServer()
    ranks = []
    try:
        if mode is not None:
            server.arm_commit_drop(mode, delay=delay, stop_accepting=stop)
        ranks = _wire_cluster(server, timeout=0.6)
        t0 = time.monotonic()
        results = _run_capture(
            [lambda env=env: env.session.create_default_group() for env in ranks],
            timeout=15.0,
        )
        elapsed = time.monotonic() - t0
        inits = [len(env.recorder.of("nccl_init")) for env in ranks]
        assert min_elapsed <= elapsed <= max_elapsed, (elapsed, results)
        if expect_ok:
            assert all(r[0] == "ok" for r in results), results
            assert inits == [1, 1], inits
            pgs = [r[1] for r in results]
            assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
        else:
            # all-or-none: recoverable commit-not-applied aborts everyone;
            # unrecoverable coordinator confirmation makes members refuse to
            # enter alone (all-zero constructors).
            assert all(r[0] == "err" for r in results), results
            assert inits == [0, 0], inits
            if mode == "noapply":
                assert server.compare_set_calls >= 2, server.compare_set_calls
        if mode in ("apply", "noapply", "delay"):
            assert server.commit_drops == 1, server.commit_drops
            assert server.compare_set_calls == 1 or (not expect_ok), server.compare_set_calls
        if stop:
            assert server.accepting is False
            # both failed; coordinator could not recover, members did NOT enter
            assert ranks[0].session._control_failure is not None
            assert ranks[1].session._control_failure is not None
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)
        server.close()


# ---------------------------------------------------------------------------
# Q02 — caller-confirmed rounds; preparation failure propagation/retry
# ---------------------------------------------------------------------------
def test_q02_preparation_failure_propagates_same_reason_boundedly():
    ranks, store = make_cluster(2, timeout=1.2)

    def boom():
        raise RuntimeError("simulated Q02 get_unique_id failure")

    ranks[0].nccl.get_unique_id = boom

    def member():
        time.sleep(0.05)
        return ranks[1].session.create_default_group()

    t0 = time.monotonic()
    results = _run_capture(
        [lambda: ranks[0].session.create_default_group(), member],
        timeout=10.0,
    )
    elapsed = time.monotonic() - t0
    assert all(r[0] == "err" for r in results), results
    assert "simulated Q02 get_unique_id failure" in results[0][2], results[0]
    assert "simulated Q02 get_unique_id failure" in results[1][2], results[1]
    # bounded by round preparation failure, not the 1.2 s token timeout
    assert elapsed < 0.8, elapsed
    for env in ranks:
        assert env.recorder.of("nccl_init") == []
        assert "default" not in env.session._groups
        assert env.session._control_failure is None
    # A terminal aborted attempt record exists under a PUBLISHED token.
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1))
    token = bytes(
        store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
    ).decode("ascii")
    decision = json.loads(
        store.data[f"xoscar/{nonce}/nccl/{fp}/t{token}/decision"].decode("utf-8")
    )
    assert decision["decision"] == "abort"
    assert "simulated Q02 get_unique_id failure" in decision["reason"]
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_q02_early_coordinator_retry_does_not_cross_rounds():
    """Review Q02: rank 1 is waiting in round A; coordinator A preparation
    fails; the coordinator alone starts retry B early.  Rank 1 must fail round
    A (same reason) and must NOT join B; B has no participant confirmation and
    must abort (no construction), because B is a different logical round."""
    ranks, store = make_cluster(2, timeout=0.55)
    orig_get_id = ranks[0].nccl.get_unique_id
    calls = {"n": 0}

    def fail_first():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated A-round preparation failure")
        return orig_get_id()

    ranks[0].nccl.get_unique_id = fail_first
    a0, a1, b_out = {}, {}, {}
    a0_done = threading.Event()

    def run_a0():
        try:
            ranks[0].session.create_default_group()
            a0["out"] = ("ok",)
        except BaseException as e:  # noqa: BLE001
            a0["out"] = (type(e).__name__, str(e))
        finally:
            a0_done.set()

    def run_a1():
        try:
            ranks[1].session.create_default_group()
            a1["out"] = ("ok",)
        except BaseException as e:  # noqa: BLE001
            a1["out"] = (type(e).__name__, str(e))

    t1 = threading.Thread(target=run_a1, daemon=True)
    t1.start()
    time.sleep(0.03)  # rank 1 is already waiting for a live token
    t0 = threading.Thread(target=run_a0, daemon=True)
    t0.start()
    assert a0_done.wait(8.0), "round A did not fail in time"
    t0.join(5.0)
    assert a0["out"][0] != "ok", a0
    assert "simulated A-round preparation failure" in a0["out"][1], a0
    # Coordinator alone starts B right away while rank 1 is still on A.
    tb0 = time.monotonic()
    try:
        ranks[0].session.create_default_group()
        b_out["out"] = ("ok",)
    except BaseException as e:  # noqa: BLE001
        b_out["out"] = (type(e).__name__, str(e))
    b_elapsed = time.monotonic() - tb0
    t1.join(8.0)
    assert not t1.is_alive()
    assert a1["out"][0] != "ok", a1
    assert "simulated A-round preparation failure" in a1["out"][1], a1
    assert b_out["out"][0] != "ok", b_out
    assert b_out["out"][0] == "StoreTimeoutError", b_out
    assert b_elapsed >= 0.25, b_elapsed
    assert b_elapsed < 3.0, b_elapsed
    for env in ranks:
        assert env.recorder.of("nccl_init") == [], "no cross-round construction"
        assert "default" not in env.session._groups
        assert env.session._control_failure is None
    # rank 1 did not confirm participation in round B
    nonce = ranks[0].session.nonce
    fp = member_fingerprint((0, 1))
    token_b = bytes(
        store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
    ).decode("ascii")
    assert not any(
        k.startswith(f"xoscar/{nonce}/nccl/{fp}/t{token_b}/")
        and k.endswith("/arrive/1")
        for k in store.data
    )
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_q02_late_member_first_call_can_join_waiting_retry():
    """A late member that was never waiting in round A (A times out without
    any arrival) may join the coordinator's newer waiting round B on its first
    call; both construct together in B."""
    ranks, store = make_cluster(2, timeout=0.25)
    outcome = {"a": None, "b": None}

    def coordinator_sequence():
        try:
            ranks[0].session.create_default_group()
            outcome["a"] = ("ok",)
        except BaseException as e:  # noqa: BLE001
            outcome["a"] = (type(e).__name__, str(e))
        try:
            outcome["b"] = ranks[0].session.create_default_group()
        except BaseException as e:  # noqa: BLE001
            outcome["b"] = (type(e).__name__, str(e))

    t0 = threading.Thread(target=coordinator_sequence, daemon=True)
    t0.start()
    time.sleep(0.33)  # A aborted at ~0.25 s; coordinator B is waiting arrivals
    r1 = {}
    try:
        r1["pg"] = ranks[1].session.create_default_group()
        r1["out"] = ("ok",)
    except BaseException as e:  # noqa: BLE001
        r1["out"] = (type(e).__name__, str(e))
    t0.join(8.0)
    assert not t0.is_alive()
    assert outcome["a"] is not None and outcome["a"][0] == "StoreTimeoutError", outcome
    assert r1["out"][0] == "ok", r1
    assert isinstance(outcome["b"], object) and not isinstance(outcome["b"], tuple), outcome["b"]
    assert outcome["b"].adapter.comm_id == r1["pg"].adapter.comm_id
    for env in ranks:
        assert len(env.recorder.of("nccl_init")) == 1
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


def test_q02_all_members_fail_round_a_then_retry_b_succeeds():
    ranks, store = make_cluster(2, timeout=0.5)
    orig = ranks[0].nccl.get_unique_id
    calls = {"n": 0}

    def fail_first():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated first-round failure")
        return orig()

    ranks[0].nccl.get_unique_id = fail_first
    first = _run_capture(
        [lambda e=e: e.session.create_default_group() for e in ranks],
        timeout=10.0,
    )
    assert all(r[0] == "err" for r in first), first
    second = _run_capture(
        [lambda e=e: e.session.create_default_group() for e in ranks],
        timeout=10.0,
    )
    assert all(r[0] == "ok" for r in second), second
    pgs = [r[1] for r in second]
    assert pgs[0].adapter.comm_id == pgs[1].adapter.comm_id
    for env in ranks:
        assert len(env.recorder.of("nccl_init")) == 1
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# Q03 — close linearization blocks new work on existing/held groups
# ---------------------------------------------------------------------------
def test_q03_close_timeout_still_blocks_existing_and_held_groups():
    from .test_nccl_mock import _run_concurrent as run_threads

    ranks, store = make_cluster(3, timeout=0.4)
    try:
        default_pgs = run_threads(
            [lambda e=e: e.session.create_default_group() for e in ranks]
        )
        pg0 = default_pgs[0]
        assert pg0 is ranks[0].session.get("default")

        build = {}

        def build_subgroup():
            try:
                ranks[0].session.create_subgroup([0, 2])
                build["out"] = ("ok",)
            except BaseException as e:  # noqa: BLE001
                build["out"] = (type(e).__name__, str(e))

        tb = threading.Thread(target=build_subgroup, daemon=True)
        tb.start()
        # non-member call returns immediately; member 2 is deliberately absent
        rank1_sub = ranks[1].session.create_subgroup([0, 2])
        assert rank1_sub is None
        time.sleep(0.08)
        assert ranks[0].session._building, "subgroup build should be in progress"

        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            ranks[0].session.close(timeout=0.03)
        close_elapsed = time.monotonic() - t0
        assert close_elapsed < 0.3, close_elapsed

        # close linearization point has already rejected new work, even though
        # the session is not fully closed yet and "default" is still registered.
        assert ranks[0].session.closed is True
        assert ranks[0].session.has("default") is False
        with pytest.raises(RuntimeError, match="closing/closed|no longer accepts"):
            ranks[0].session.get("default")
        assert pg0.state == "draining"
        assert pg0.closed is True

        before = len(ranks[0].recorder.of("nccl.allReduce"))
        send = ranks[0].arr((4,), np.float32, ptr=0x1000)
        recv = ranks[0].arr((4,), np.float32, ptr=0x2000)
        with pytest.raises(RuntimeError, match="draining|closed"):
            pg0.allreduce(send, recv)
        assert len(ranks[0].recorder.of("nccl.allReduce")) == before
        # ProcessGroupNCCL has direct ops only; Gloo submit is covered by the
        # accepted-executor-work test below.
        recv2 = ranks[0].arr((8,), np.float32, ptr=0x3000)
        with pytest.raises(RuntimeError, match="draining|closed"):
            pg0.allgather(send, recv2)

        # Let the in-progress build finish/abort, then retry close.
        tb.join(5.0)
        assert not tb.is_alive()
        assert build["out"][0] != "ok", build
        ranks[0].session.close(timeout=2.0)
        assert ranks[0].session._close_complete is True
        assert pg0.state == "closed"
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


def test_q03_accepted_executor_work_drains_while_new_work_is_rejected():
    """Gloo world-1: a task accepted by the executor before close must finish;
    a task submitted after close starts is rejected; close completes after drain."""
    import asyncio

    session = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=find_free_port(),
        rank=0,
        world_size=1,
        backend="gloo",
        timeout=2.0,
    )
    pg = session.create_default_group()
    try:
        started = threading.Event()

        def slow():
            started.set()
            time.sleep(0.12)
            return 42

        main_loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=main_loop.run_forever, daemon=True)
        loop_thread.start()
        try:
            fut = asyncio.run_coroutine_threadsafe(
                pg.run_async(slow), main_loop
            )
            assert started.wait(2.0)
            close_out = {}

            def closer():
                t0 = time.monotonic()
                try:
                    session.close(timeout=1.0)
                    close_out["out"] = ("ok", time.monotonic() - t0)
                except BaseException as e:  # noqa: BLE001
                    close_out["out"] = (type(e).__name__, time.monotonic() - t0)

            tc = threading.Thread(target=closer)
            tc.start()
            # Wait until close has marked the PG draining.
            deadline = time.monotonic() + 2.0
            while pg.state == "open" and time.monotonic() < deadline:
                time.sleep(0.002)
            assert pg.state == "draining"
            with pytest.raises(RuntimeError, match="draining|closed|closing"):
                pg.submit(lambda: 1)
            assert fut.result(timeout=3.0) == 42
            tc.join(5.0)
            assert not tc.is_alive()
            assert close_out["out"][0] == "ok", close_out
            assert session._close_complete is True
        finally:
            main_loop.call_soon_threadsafe(main_loop.stop)
            loop_thread.join(2.0)
    finally:
        with contextlib.suppress(Exception):
            session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# Q04 — short-budget connection loss is a control failure, not retryable
# ---------------------------------------------------------------------------
def test_q04_4ms_stalled_check_drops_connection_and_fails_session():
    from .test_review_r2_store import _FakeCheckServer, _gated_store

    server = _FakeCheckServer()
    gate_store = None
    ranks = []
    try:
        gate_store = _gated_store(server, timeout=5.0)
        ranks, _ = make_cluster(2, timeout=0.004)
        env = ranks[1]  # non-coordinator member
        inner = env.session._store

        class _StalledCheck:
            def __getattr__(self, name):
                return getattr(inner, name)

            def check(self, keys, timeout_ms=None):
                if any("current_token" in str(key) for key in keys):
                    if timeout_ms is None:
                        return gate_store.check(["gated"])
                    return gate_store.check(["gated"], timeout_ms=timeout_ms)
                return inner.check(keys)

        env.session._store = _StalledCheck()
        result = {}

        def member():
            t0 = time.monotonic()
            try:
                env.session.create_default_group()
                result["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=member, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0), "stalled CHECK never reached"
        thread.join(1.0)
        assert not thread.is_alive(), "4 ms CHECK budget did not bound the wait"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "control" in message.lower(), message
        assert "timed out" not in message.lower(), message
        assert elapsed < 0.3, elapsed
        # Q04: the connection was dropped by the native timeout, so the first
        # failure MUST mark the session closed/control-failed, not retryable.
        assert env.session._control_failure is not None
        assert env.session.closed is True
        with pytest.raises(RuntimeError, match="control channel failed|closed"):
            env.session.create_default_group()
        # no retryable "connection is unavailable, closed=False" state
        assert env.session._control_failure is not None
    finally:
        server.release_check.set()
        gate_store = None
        ranks = []
        import gc

        gc.collect()
        server.close()


def test_q04_healthy_not_ready_at_4ms_stays_retryable_and_reusable():
    server = _WireStoreServer()
    client = None
    try:
        client = _wire_client(server.port, timeout=2.0)
        t0 = time.monotonic()
        assert store_check(client, ["missing"], timeout=0.004) is False
        assert time.monotonic() - t0 < 0.2
        # same connection remains healthy: write then immediately observe it
        store_set_bytes(client, "present", b"yes", timeout=0.05)
        assert store_check(client, ["present"], timeout=0.004) is True
        assert client.get_bytes("present", timeout_ms=200) == b"yes"
    finally:
        client = None
        server.close()


# ---------------------------------------------------------------------------
# Q05 — wait releases the store lock; control writes/CAS bounded by budget
# ---------------------------------------------------------------------------
def test_q05_wait_releases_store_lock_for_same_store_writer():
    port = find_free_port()
    server = create_host_store("127.0.0.1", port, 0, 1, 2.0)
    client = None
    try:
        client = create_host_store("127.0.0.1", port, 1, 2, 2.0)
        out = {}

        def waiter():
            t0 = time.monotonic()
            try:
                client.wait(["hello"], timedelta(seconds=0.36))
                out["wait"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                out["wait"] = (type(e).__name__, time.monotonic() - t0)

        th = threading.Thread(target=waiter, daemon=True)
        th.start()
        time.sleep(0.04)
        t0 = time.monotonic()
        client.set_bytes("hello", b"written-during-wait", timeout_ms=200)
        set_elapsed = time.monotonic() - t0
        th.join(3.0)
        assert not th.is_alive()
        # Before Q05 this waited ~328 ms until the waiter timed out at 360 ms.
        assert set_elapsed < 0.15, set_elapsed
        assert out["wait"][0] == "ok", out
        assert out["wait"][1] < 0.30, out
        assert client.get_bytes("hello", timeout_ms=200) == b"written-during-wait"
    finally:
        client = None
        server = None
        import gc

        gc.collect()


def test_q05_infinite_wait_does_not_block_same_store_writer():
    port = find_free_port()
    server = create_host_store("127.0.0.1", port, 0, 1, 2.0)
    client = None
    try:
        client = create_host_store("127.0.0.1", port, 1, 2, 2.0)
        out = {}

        def waiter():
            t0 = time.monotonic()
            try:
                client.wait(["hello"], timedelta(seconds=0))  # infinite mode
                out["wait"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                out["wait"] = (type(e).__name__, time.monotonic() - t0)

        th = threading.Thread(target=waiter, daemon=True)
        th.start()
        time.sleep(0.06)
        t0 = time.monotonic()
        client.set_bytes("hello", b"x", timeout_ms=200)
        set_elapsed = time.monotonic() - t0
        th.join(3.0)
        assert not th.is_alive(), "infinite wait did not observe the write"
        assert set_elapsed < 0.15, set_elapsed
        assert out["wait"][0] == "ok", out
        assert out["wait"][1] < 0.5, out
    finally:
        client = None
        server = None
        import gc

        gc.collect()


def test_q05_control_write_lock_wait_is_bounded():
    from .test_review_r2_store import _GatedGetServer, _gated_store

    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        result_a = {}

        def getter():
            try:
                result_a["out"] = ("ok", store.get_bytes("gated", timeout_ms=500))
            except BaseException as e:  # noqa: BLE001
                result_a["out"] = (type(e).__name__, str(e))

        th = threading.Thread(target=getter, daemon=True)
        th.start()
        assert server.get_started.wait(3.0)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.set_bytes("other", b"v", timeout_ms=30)
        elapsed = time.monotonic() - t0
        msg = str(excinfo.value)
        assert "timed out" not in msg.lower(), msg
        assert "deadline" in msg.lower() and "SET" in msg, msg
        assert elapsed < 0.15, elapsed
        assert th.is_alive(), "lock-wait expiry must not poison the holder"
        server.release_get.set()
        th.join(3.0)
        assert result_a["out"] == ("ok", server.payload), result_a
        # writer can proceed once the holder finishes; the gated test server
        # does not persist SET data, so verify the call completes and the
        # connection remains healthy for CHECK.
        store.set_bytes("other", b"v", timeout_ms=500)
        assert store.check(["gated"], timeout_ms=500) is True
    finally:
        server.release_get.set()
        store = None
        import gc

        gc.collect()
        server.close()


def test_q05_attempt_deadline_covers_publication_writes_and_cas():
    """The coordinator budget starts at entry; its metadata SET gets the
    remaining ms budget (not an unbounded queue/send), and the commit CAS also
    receives a remaining timeout.  A SET that blocks for its received budget
    bounds the whole attempt."""
    base = NativeBytesFakeStore()
    proxies = [RecordingStore(base) for _ in range(2)]
    ranks = [MockRank(r, 2, proxies[r], timeout=0.3) for r in range(2)]
    try:
        coord_store = proxies[0]
        orig_set = coord_store.set_bytes
        seen_meta = []
        seen_cas = []

        def slow_meta(key, payload, timeout_ms=None):
            if key.endswith("/meta") and "/nccl/" in key:
                seen_meta.append(timeout_ms)
                # Emulate a SET that consumes its entire received budget and
                # times out (lock queue / slow send).
                time.sleep(
                    max(0.0, (float(timeout_ms) if timeout_ms else 1000.0) / 1000.0)
                )
                raise RuntimeError(
                    "TCPStore SET deadline exceeded after "
                    f"{timeout_ms} ms while waiting for an in-progress store "
                    "operation; the connection was not modified"
                )
            return orig_set(key, payload, timeout_ms)

        coord_store.set_bytes = slow_meta
        orig_cas = coord_store.compare_set

        def record_cas(key, expected, desired, timeout_ms=None):
            if b'"decision":"commit"' in bytes(desired):
                seen_cas.append(timeout_ms)
            return orig_cas(key, expected, desired, timeout_ms)

        coord_store.compare_set = record_cas
        t0 = time.monotonic()
        results = _run_capture(
            [lambda e=e: e.session.create_default_group() for e in ranks],
            timeout=10.0,
        )
        elapsed = time.monotonic() - t0
        assert all(r[0] == "err" for r in results), results
        assert seen_meta, "coordinator never attempted the bounded meta SET"
        assert seen_meta[0] is not None
        assert 200.0 <= seen_meta[0] <= 320.0, seen_meta
        # No commit CAS can occur because publication failed; ensure the
        # budget bounds the failure path promptly.
        assert elapsed < 1.2, elapsed
        for env in ranks:
            assert env.recorder.of("nccl_init") == []
            assert "default" not in env.session._groups
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# Q06 — bounded retention of attempt control records
# ---------------------------------------------------------------------------
def test_q06_repeated_group_creation_and_drop_keeps_records_bounded():
    # 3 ranks: [0,1] is a real subgroup distinct from the 3-rank default group.
    ranks, store = make_cluster(3, timeout=1.0)
    try:
        _run_concurrent(
            [lambda e=e: e.session.create_default_group() for e in ranks]
        )
        baseline = len(store.data)
        assert baseline > 0
        sub_name = group_name_for("nccl", (0, 1))
        for i in range(25):
            created = _run_concurrent(
                [
                    lambda e=e: e.session.create_subgroup([0, 1])
                    for e in ranks
                ]
            )
            assert created == [sub_name, sub_name, None], (i, created)
            res = _run_concurrent(
                [
                    lambda e=e: e.session.drop(sub_name, timeout=1.0)
                    for e in ranks[:2]
                ]
            )
            assert res == [True, True], (i, res)
        final = len(store.data)
        # Without Q06 pruning this grew to ~134 keys after 25 cycles.
        assert final < max(baseline * 3, 50), (baseline, final)
        nonce = ranks[0].session.nonce
        fp = member_fingerprint((0, 1))
        prefix = f"xoscar/{nonce}/nccl/{fp}/t"
        tokens = {
            k[len(prefix):].split("/", 1)[0]
            for k in store.data
            if k.startswith(prefix)
        }
        assert len(tokens) <= 2, tokens
        # latest attempt's done markers exist for all members
        current = bytes(
            store.data[f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"]
        ).decode("ascii")
        for r in range(2):
            assert f"{prefix}{current}/done/{r}" in store.data
        # latest attempt is still readable (not prematurely purged)
        assert f"{prefix}{current}/decision" in store.data
        assert f"{prefix}{current}/execute" in store.data
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


# ---------------------------------------------------------------------------
# Q07 — platform C-integer dtype aliases canonicalized
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "alias,expected",
    [("i", np.int32), ("I", np.uint32), ("intc", np.int32), ("uintc", np.uint32)],
)
def test_q07_c_integer_alias_dtypes_are_canonicalized(alias, expected):
    a = np.ones(2, dtype=alias)
    info = collective_utils.resolve_buffer(
        a, op="allreduce", name="send_data", backend="gloo"
    )
    assert info.dtype == np.dtype(expected)
    assert info.dtype.type is expected
    # bitwise qualification uses canonical dtype, not the platform alias class
    op = collective_utils.validate_reduce_op(
        CollectiveReduceOp.BXOR, info, "gloo", op="allreduce"
    )
    assert op is CollectiveReduceOp.BXOR
    # mapping lookup works for the canonical dtype.type
    from ..common import TypeMappingGloo

    assert info.dtype.type in TypeMappingGloo
    # explicit unsupported / non-native dtypes still rejected
    with pytest.raises(TypeError):
        collective_utils.resolve_buffer(
            np.ones(2, dtype="int16"),
            op="allreduce",
            name="send_data",
            backend="gloo",
        )
    with pytest.raises(TypeError):
        collective_utils.resolve_buffer(
            a.astype(">i4"), op="allreduce", name="send_data", backend="gloo"
        )


def test_q07_alias_dtype_end_to_end_real_gloo_and_bitwise():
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
        send = np.array([1, 2, 3], dtype="i")
        assert send.dtype.type is not np.int32 or np.dtype("i").type is np.intc
        recv = np.zeros(3, dtype="i")
        pg.allreduce(send, recv)
        assert recv.tolist() == [1, 2, 3]
        xored = np.zeros(3, dtype="i")
        pg.allreduce(send, xored, op=CollectiveReduceOp.BXOR)
        assert xored.tolist() == [1, 2, 3]
        usend = np.array([1, 2, 3], dtype="I")
        urecv = np.zeros(3, dtype="I")
        pg.allreduce(usend, urecv)
        assert urecv.tolist() == [1, 2, 3]
    finally:
        with contextlib.suppress(Exception):
            session.close(timeout=2.0)


def test_q05_commit_cas_receives_remaining_attempt_budget():
    base = NativeBytesFakeStore()
    proxies = [RecordingStore(base) for _ in range(2)]
    ranks = [MockRank(r, 2, proxies[r], timeout=0.5) for r in range(2)]
    try:
        seen = []
        coord_store = proxies[0]
        orig_cas = coord_store.compare_set

        def record_cas(key, expected, desired, timeout_ms=None):
            if b'"decision":"commit"' in bytes(desired):
                seen.append(timeout_ms)
            return orig_cas(key, expected, desired, timeout_ms)

        coord_store.compare_set = record_cas
        results = _run_capture(
            [lambda e=e: e.session.create_default_group() for e in ranks],
            timeout=10.0,
        )
        assert all(r[0] == "ok" for r in results), results
        assert seen, "commit CAS was not observed"
        assert seen[0] is not None
        # commit CAS gets the coordinator deadline's remaining budget (<=500ms)
        assert 0.0 < float(seen[0]) <= 500.0, seen
        for env in ranks:
            assert len(env.recorder.of("nccl_init")) == 1
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)


def test_q07_alias_dtype_flows_through_nccl_mock_data_path():
    from .test_nccl_mock import make_single

    env, pg, adapter, rec = make_single()
    send = env.arr((6,), np.dtype("i"), ptr=0x1000)
    recv = env.arr((6,), np.dtype("i"), ptr=0x2000)
    pg.allreduce(send, recv)
    call = rec.of("all_reduce")[-1]
    assert call["dtype"] == np.dtype(np.int32)
    assert call["count"] == 6
    assert call["send_ptr"] == 0x1000 and call["recv_ptr"] == 0x2000
    # uint32 canonical too
    u_send = env.arr((6,), np.dtype("I"), ptr=0x3000)
    u_recv = env.arr((6,), np.dtype("I"), ptr=0x4000)
    pg.allreduce(u_send, u_recv)
    call = rec.of("all_reduce")[-1]
    assert call["dtype"] == np.dtype(np.uint32)
