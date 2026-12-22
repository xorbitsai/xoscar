# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""TCPStore deadlines, lock contention and late replies.

``TCPStore::doWait`` used the WAIT request with a socket receive timeout.
WAIT registers a server-side waiter whose STOP_WAITING reply carries no request
id; after a client-side timeout the stale reply stayed on the connection and
the next wait consumed it as its own success.  ``doWait`` now polls the
synchronous, waiter-free CHECK request until its own deadline, so a timed-out
wait cannot poison the connection and a real deadline expiry is distinguishable
from a transport/protocol error.

All tests use real C++ TCPStore server/client instances on dynamically
allocated localhost ports (no WSL/GPU needed).
"""

import contextlib
import gc
import socket
import struct
import threading
import time
from datetime import timedelta

import pytest

from .. import xoscar_pygloo as xp
from ..session import (
    StoreTimeoutError,
    create_host_store,
    store_check,
    store_get_bytes,
    store_set_bytes,
    store_wait,
)
from ._helpers import assert_store_lock_deadline


@contextlib.contextmanager
def _host_store_pair(port, timeout=2.0):
    """Server (rank 0) and client (rank 1) connections to one real TCPStore."""
    server = create_host_store("127.0.0.1", port, 0, 1, timeout)
    client = None
    try:
        client = create_host_store("127.0.0.1", port, 1, 2, timeout)
        yield server, client
    finally:
        client = None
        server = None  # noqa: F841
        gc.collect()


def _raw_store(port, *, is_server, num_workers=1, timeout=2.0):
    options = xp.rendezvous.TCPStoreOptions()
    options.port = port
    options.isServer = is_server
    options.numWorkers = num_workers
    options.timeout = timedelta(seconds=timeout)
    return xp.rendezvous.TCPStore("127.0.0.1", options)


class _FakeCheckServer:
    """Minimal TCPStore wire server used to gate a CHECK response.

    It only understands what the test needs: the constructor's ADD handshake
    and a CHECK request for ``gated`` (which blocks until the test releases
    it).  CHECK for any other key answers NOT_READY immediately.
    """

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self.port = self.listener.getsockname()[1]
        self.check_started = threading.Event()
        self.release_check = threading.Event()
        self.gated_replies: list[threading.Event] = []
        self.stop = threading.Event()
        self.conns = []
        self.threads = []
        self.accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.accept_thread.start()

    @staticmethod
    def _recv_exact(conn, size, stop):
        data = bytearray()
        while len(data) < size:
            try:
                chunk = conn.recv(size - len(data))
            except socket.timeout:
                if stop.is_set():
                    return None
                continue
            except OSError:
                return None
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    @classmethod
    def _recv_u64(cls, conn, stop):
        raw = cls._recv_exact(conn, 8, stop)
        return None if raw is None else struct.unpack("<Q", raw)[0]

    @classmethod
    def _recv_i64(cls, conn, stop):
        raw = cls._recv_exact(conn, 8, stop)
        return None if raw is None else struct.unpack("<q", raw)[0]

    @classmethod
    def _recv_string(cls, conn, stop):
        size = cls._recv_u64(conn, stop)
        return None if size is None else cls._recv_exact(conn, size, stop)

    @staticmethod
    def _send_i64(conn, value):
        conn.sendall(struct.pack("<q", value))

    def _accept_loop(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            self.conns.append(conn)
            thread = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def _handle(self, conn):
        try:
            while not self.stop.is_set():
                query = self._recv_exact(conn, 1, self.stop)
                if query is None:
                    break
                if query[0] == 3:  # ADD
                    if self._recv_string(conn, self.stop) is None:
                        break
                    if self._recv_i64(conn, self.stop) is None:
                        break
                    self._send_i64(conn, 1)
                elif query[0] == 4:  # CHECK
                    nargs = self._recv_u64(conn, self.stop)
                    if nargs is None:
                        break
                    keys = []
                    complete = True
                    for _ in range(nargs):
                        key = self._recv_string(conn, self.stop)
                        if key is None:
                            complete = False
                            break
                        keys.append(key)
                    if not complete:
                        break
                    if keys == [b"/gated"]:
                        attempted = threading.Event()
                        self.gated_replies.append(attempted)
                        self.check_started.set()
                        self.release_check.wait(3.0)
                        try:
                            conn.sendall(b"\x00")  # READY
                        finally:
                            # The client may have already closed this socket.
                            attempted.set()
                    else:
                        conn.sendall(b"\x01")  # NOT_READY
                elif query[0] == 0:  # SET
                    if self._recv_string(conn, self.stop) is None:
                        break
                    size = self._recv_u64(conn, self.stop)
                    if size is None:
                        break
                    if self._recv_exact(conn, size, self.stop) is None:
                        break
                elif query[0] == 2:  # GET
                    if self._recv_string(conn, self.stop) is None:
                        break
                    conn.sendall(struct.pack("<Q", 0))
                elif query[0] == 6:  # GETNUMKEYS
                    self._send_i64(conn, 0)
                elif query[0] == 8:  # DELETE_KEY
                    if self._recv_string(conn, self.stop) is None:
                        break
                    self._send_i64(conn, 0)
                else:
                    break
        except OSError:
            pass

    def release_and_wait_for_replies(self):
        self.release_check.set()
        for attempted in self.gated_replies.copy():
            assert attempted.wait(3.0), "server never attempted the late READY"

    def close(self):
        self.stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        for conn in self.conns:
            try:
                conn.close()
            except OSError:
                pass
        self.accept_thread.join(2.0)
        for thread in self.threads:
            thread.join(2.0)


class _GatedGetServer(_FakeCheckServer):
    """CHECK for /gated answers READY immediately; GET /gated blocks until
    release_get is set, then returns ``payload``. Other keys answer NOT_READY
    to CHECK and an empty vector to GET."""

    payload = b"gated-payload"

    def __init__(self):
        super().__init__()
        self.get_started = threading.Event()
        self.release_get = threading.Event()
        # Optional split-response delays: header is sent after
        # header_delay, payload after body_delay. Default 0 preserves the
        # single-gate behavior used by the gated GET tests.
        self.header_delay = 0.0
        self.body_delay = 0.0

    def _handle(self, conn):
        try:
            while not self.stop.is_set():
                query = self._recv_exact(conn, 1, self.stop)
                if query is None:
                    break
                if query[0] == 3:  # ADD
                    if self._recv_string(conn, self.stop) is None:
                        break
                    if self._recv_i64(conn, self.stop) is None:
                        break
                    self._send_i64(conn, 1)
                elif query[0] == 4:  # CHECK
                    nargs = self._recv_u64(conn, self.stop)
                    if nargs is None:
                        break
                    keys = []
                    complete = True
                    for _ in range(nargs):
                        key = self._recv_string(conn, self.stop)
                        if key is None:
                            complete = False
                            break
                        keys.append(key)
                    if not complete:
                        break
                    conn.sendall(b"\x00" if keys == [b"/gated"] else b"\x01")
                elif query[0] == 2:  # GET
                    key = self._recv_string(conn, self.stop)
                    if key is None:
                        break
                    if key == b"/gated":
                        self.get_started.set()
                        self.release_get.wait(5.0)
                        payload = self.payload
                        if self.header_delay:
                            time.sleep(self.header_delay)
                        conn.sendall(struct.pack("<Q", len(payload)))
                        if self.body_delay:
                            time.sleep(self.body_delay)
                        conn.sendall(payload)
                    else:
                        conn.sendall(struct.pack("<Q", 0))
                elif query[0] == 0:  # SET
                    if self._recv_string(conn, self.stop) is None:
                        break
                    size = self._recv_u64(conn, self.stop)
                    if size is None:
                        break
                    if self._recv_exact(conn, size, self.stop) is None:
                        break
                elif query[0] == 6:  # GETNUMKEYS
                    self._send_i64(conn, 0)
                elif query[0] == 8:  # DELETE_KEY
                    if self._recv_string(conn, self.stop) is None:
                        break
                    self._send_i64(conn, 0)
                else:
                    break
        except OSError:
            pass


def _assert_times_out(store, keys, timeout, *, min_ratio=0.6):
    """Assert a bounded store wait really waits and raises StoreTimeoutError."""
    t0 = time.monotonic()
    with pytest.raises(StoreTimeoutError) as excinfo:
        store_wait(store, keys, timeout)
    elapsed = time.monotonic() - t0
    message = str(excinfo.value)
    assert "timed out" in message.lower(), message
    assert elapsed >= timeout * min_ratio, (elapsed, timeout)
    assert elapsed < max(2.0, timeout * 10), (elapsed, timeout)
    return elapsed, message


def test_late_key_after_wait_timeout_does_not_poison_either_connection(unused_tcp_port):
    """Late publication must not affect the next wait on either connection.

    wait(a) times out, a is published late, then wait(missing) must still time
    out (previously it returned success immediately); after missing is really
    written the next multi-key wait succeeds, and bytes get/set/delete work.
    """
    with _host_store_pair(unused_tcp_port) as (server, client):
        for tag, store in (("srv", server), ("cli", client)):
            a = f"{tag}/a"
            missing = f"{tag}/missing"

            elapsed, message = _assert_times_out(store, [a], 0.05)
            assert a in message or "first key" in message
            assert "50" in message or "0.05" in message

            # The timed-out key shows up late.  The next wait must not mistake
            # a stale STOP_WAITING reply for its own response.
            store_set_bytes(store, a, b"late")
            elapsed, message = _assert_times_out(store, [missing], 0.2)
            assert missing in message
            assert "0.200" in message or "200" in message
            assert elapsed >= 0.15, elapsed
            assert store_check(store, [missing]) is False
            assert store_check(store, [a]) is True

            # "A present while waiting B": one present key is not enough.
            elapsed, _ = _assert_times_out(store, [a, missing], 0.1)
            assert elapsed >= 0.06, elapsed

            # B is really written: the multi-key wait now succeeds promptly.
            store_set_bytes(store, missing, b"missing-value")
            t0 = time.monotonic()
            store_wait(store, [a, missing], 1.0)
            assert time.monotonic() - t0 < 0.5
            assert store_get_bytes(store, a) == b"late"
            assert store_get_bytes(store, missing) == b"missing-value"

            # Delete, check and wait again on the same connection.
            assert store.delete_key(a) is True
            assert store.delete_key(a) is False
            assert store_check(store, [a]) is False
            _assert_times_out(store, [a], 0.04)
            store_set_bytes(store, a, b"\x00again\xff")
            store_wait(store, [a], 1.0)
            assert store_get_bytes(store, a) == b"\x00again\xff"
            assert store.delete_key(missing) is True
            _assert_times_out(store, [missing], 0.04)


def test_three_rounds_of_late_keys_never_satisfy_the_next_wait(unused_tcp_port):
    """Three consecutive timeout -> late-publish -> absent-key rounds.

    Each round must time out for the never-published key and only succeed once it is
    actually written.
    """
    with _host_store_pair(unused_tcp_port) as (server, client):
        for round_no in range(3):
            for tag, store in (("srv", server), ("cli", client)):
                a = f"{tag}/round{round_no}/a"
                b = f"{tag}/round{round_no}/b"
                _assert_times_out(store, [a], 0.05)
                store_set_bytes(store, a, f"late-{round_no}".encode())
                # B was never published: this wait must time out even though
                # A arrived late (the old WAIT path would have woken it up).
                _assert_times_out(store, [b], 0.06)
                _assert_times_out(store, [a, b], 0.05)
                store_set_bytes(store, b, b"b-value")
                store_wait(store, [a, b], 1.0)
                assert store_get_bytes(store, a) == f"late-{round_no}".encode()
                assert store_get_bytes(store, b) == b"b-value"


def test_check_existence_query_semantics_and_repeated_calls(unused_tcp_port):
    """CHECK is a non-blocking existence query shared by both connections."""
    with _host_store_pair(unused_tcp_port) as (server, client):
        for tag, store in (("srv", server), ("cli", client)):
            key1 = f"check/{tag}/one"
            key2 = f"check/{tag}/two"
            assert store.check([key1]) is False
            assert store_check(store, [key1]) is False
            assert store_check(store, []) is True

            store_set_bytes(store, key1, b"1")
            assert store_check(store, [key1]) is True
            assert store_check(store, [key1, key2]) is False

            store_set_bytes(store, key2, b"2")
            assert store_check(store, [key1, key2]) is True
            assert store_check(store, [key2, key1]) is True

            store.delete_key(key1)
            assert store_check(store, [key1]) is False
            assert store_check(store, [key1, key2]) is False
            assert store_check(store, [key2]) is True

        # Repeated existence queries neither block nor leave server-side
        # waiters behind; both the missing and present paths are cheap.
        probe = "check/probe"
        t0 = time.monotonic()
        for _ in range(100):
            assert server.check([probe]) is False
        missing_elapsed = time.monotonic() - t0
        assert missing_elapsed < 2.0, missing_elapsed

        store_set_bytes(client, probe, b"ready")
        # SET is write-only and the client/server sockets are serviced by
        # independent daemon threads.  Make sure the daemon applied the SET
        # before timing server-side CHECK calls; otherwise a busy CI runner
        # can observe the key as still absent here (seen on ubuntu 3.13).
        assert store_check(client, [probe]) is True
        t0 = time.monotonic()
        for _ in range(100):
            assert server.check([probe]) is True
        present_elapsed = time.monotonic() - t0
        assert present_elapsed < 2.0, present_elapsed

        # A key checked many times while absent can still be awaited and read
        # normally afterwards (no stale protocol state).
        store_wait(server, [probe], 0.5)
        assert store_get_bytes(server, probe) == b"ready"
        assert server.delete_key(probe) is True
        assert server.check([probe]) is False
        _assert_times_out(server, [probe], 0.05)


def test_check_binding_releases_gil_while_waiting_for_response():
    """The pybind binding must release the GIL around the blocking CHECK
    receive: another Python thread has to run while the response is gated."""
    server = _FakeCheckServer()
    store = None
    try:
        options = xp.rendezvous.TCPStoreOptions()
        options.port = server.port
        options.isServer = False
        options.numWorkers = 1
        options.timeout = timedelta(seconds=5)
        store = xp.rendezvous.TCPStore("127.0.0.1", options)

        # Fast path: NOT_READY comes back without any gating.
        assert store.check(["missing"]) is False

        result = {}

        def do_check():
            result["value"] = store.check(["gated"])

        worker = threading.Thread(target=do_check, daemon=True)
        worker.start()
        try:
            assert server.check_started.wait(3.0), "server never saw CHECK"
            # If the binding held the GIL across the receive, this thread
            # could not run (and observe the worker as alive) until the
            # gated response arrived.
            assert worker.is_alive(), "check() held the GIL while waiting"
        finally:
            server.release_check.set()
            worker.join(5.0)
        assert not worker.is_alive()
        assert result.get("value") is True
    finally:
        store = None
        gc.collect()
        server.close()


def _gated_store(server, timeout=5.0):
    options = xp.rendezvous.TCPStoreOptions()
    options.port = server.port
    options.isServer = False
    options.numWorkers = 1
    options.timeout = timedelta(seconds=timeout)
    return xp.rendezvous.TCPStore("127.0.0.1", options)


def test_gated_wait_is_bounded_and_never_returns_late_success():
    """A stalled CHECK must time out at 50 ms. Its late READY must never be
    consumed by a later call on the reconnected store."""
    server = _FakeCheckServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        assert store.check(["missing"]) is False

        result = {}

        def waiter():
            t0 = time.monotonic()
            try:
                store.wait(["gated"], timedelta(seconds=0.05))
                result["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0), "server never saw the gated CHECK"
        # Do not release the gated response: wait(0.05) must still finish.
        thread.join(0.4)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_check.set()
            thread.join(5.0)
        assert not still_blocked, (
            f"wait(0.05) still blocked after 0.4 s with a stalled CHECK: "
            f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "wait timed out after 50 ms" in message.lower(), message
        assert 0.03 <= elapsed < 0.4, elapsed

        # Release the late CHECK response on the old (closed) connection. It
        # must not be consumed by later calls: the wait reset/reconnected the
        # store, so a clean existence query sees the real state.
        server.release_and_wait_for_replies()
        # The entire budget fits in one 100 ms slice. No retry is due.
        assert len(server.gated_replies) == 1
        assert store.check(["missing"], timeout_ms=500) is False
        assert store.check(["gated"], timeout_ms=500) is True
        t0 = time.monotonic()
        store.wait(["gated"], timedelta(seconds=0.5))
        assert time.monotonic() - t0 < 0.5
    finally:
        server.release_check.set()
        store = None
        gc.collect()
        server.close()


def test_gated_wait_retries_check_slices_until_overall_deadline():
    """A 250 ms wait retries stalled 100 ms CHECKs until its overall deadline."""
    server = _FakeCheckServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        assert store.check(["missing"]) is False

        result = {}

        def waiter():
            t0 = time.monotonic()
            try:
                store.wait(["gated"], timedelta(seconds=0.25))
                result["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0)
        thread.join(0.6)
        assert (
            not thread.is_alive()
        ), f"wait(0.25) exceeded its overall deadline: {result.get('out')!r}"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError" and "timed out" in message.lower(), result["out"]
        assert 0.2 <= elapsed < 0.6, elapsed
        # A fresh connection was re-established; the late response is not here.
        server.release_and_wait_for_replies()
        assert store.check(["missing"], timeout_ms=500) is False
    finally:
        server.release_check.set()
        store = None
        gc.collect()
        server.close()


def test_check_with_explicit_timeout_is_bounded_and_resets_connection():
    """check(keys, timeout_ms=...) must return within the bound on a stalled
    CHECK response, raise a non-timeout control error, and drop the dirty
    connection (so the late READY can never be read as a later result)."""
    server = _FakeCheckServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        # Both numeric milliseconds and timedelta are accepted.
        assert store.check(["missing"], timeout_ms=500) is False
        assert store.check(["missing"], timedelta(milliseconds=500)) is False

        result = {}

        def do_check():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store.check(["gated"], timeout_ms=80),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=do_check, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0)
        thread.join(0.4)
        assert not thread.is_alive(), (
            f"bounded check() blocked past timeout_ms=80: " f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "CHECK" in message, message
        assert "timed out" not in message.lower(), message
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.4, elapsed

        # The connection was dirty; after releasing the late READY a later
        # check must fail on the unusable connection, never return that READY.
        server.release_and_wait_for_replies()
        with pytest.raises(RuntimeError) as excinfo:
            store.check(["gated"], timeout_ms=500)
        assert "timed out" not in str(excinfo.value).lower()
    finally:
        server.release_check.set()
        store = None
        gc.collect()
        server.close()


def test_check_default_bound_uses_store_timeout_and_is_small():
    """Omitting timeout_ms must not inherit the 300 s default: the bound is
    min(store options.timeout, 1 s), here 200 ms."""
    server = _FakeCheckServer()
    store = None
    try:
        store = _gated_store(server, timeout=0.2)
        result = {}

        def do_check():
            t0 = time.monotonic()
            try:
                result["out"] = ("ok", store.check(["gated"]), time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=do_check, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0)
        thread.join(0.8)
        assert (
            not thread.is_alive()
        ), f"default check() bound is not small: {result.get('out')!r}"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "CHECK" in message and "timed out" not in message.lower(), message
        assert 0.1 <= elapsed < 0.8, elapsed
    finally:
        server.release_check.set()
        store = None
        gc.collect()
        server.close()


def test_session_store_check_passes_remaining_budget_to_bounded_check():
    """`session.store_check(store, keys, timeout=...)` forwards the caller's
    remaining budget (seconds -> milliseconds) to the bounded native check, so
    a stalled CHECK cannot bypass a local attempt/operation deadline."""
    from ..session import store_check

    server = _FakeCheckServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        assert store_check(store, ["missing"], timeout=0.5) is False

        result = {}

        def do_check():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store_check(store, ["gated"], timeout=0.08),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=do_check, daemon=True)
        thread.start()
        assert server.check_started.wait(3.0)
        thread.join(0.4)
        assert not thread.is_alive(), (
            f"store_check(timeout=0.08) blocked past its budget: "
            f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        # A stalled CHECK is a control/transport failure, not a "timed out"
        # StoreTimeoutError for an absent member.
        assert "timed out" not in message.lower(), message
        assert "CHECK" in message, message
        assert 0.05 <= elapsed < 0.4, elapsed
    finally:
        server.release_check.set()
        store = None
        gc.collect()
        server.close()


def test_run_attempt_is_bounded_when_its_native_check_stalls():
    """run_attempt local deadlines must survive a stalled peer: the
    attempt's `store_check` receives the remaining budget, the native CHECK
    times out, and the member reports a control error instead of hanging."""
    from .test_nccl_mock import make_cluster

    server = _FakeCheckServer()
    gate_store = None
    ranks = []
    try:
        gate_store = _gated_store(server, timeout=5.0)
        ranks, _ = make_cluster(2, timeout=0.2)
        env = ranks[1]  # non-coordinator member (group rank 1)
        inner = env.session._store

        class _StalledCheck:
            """Delegate to the in-memory store except for current_token checks,
            which go to the gated native TCPStore with the caller's budget."""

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
        assert server.check_started.wait(
            3.0
        ), "run_attempt never reached the stalled check"
        thread.join(0.7)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_check.set()
            thread.join(5.0)
        assert not still_blocked, (
            f"run_attempt(timeout=0.2) bypassed its deadline on a stalled CHECK: "
            f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "control" in message.lower(), message
        assert "timed out" not in message.lower(), message
        assert elapsed < 0.7, elapsed
        assert env.session._control_failure is not None
        assert env.session.closed is True
    finally:
        server.release_check.set()
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)
        gate_store = None
        ranks = []
        gc.collect()
        server.close()


def test_gated_get_explicit_timeout_is_bounded_and_resets_connection():
    """CHECK READY then a gated GET must still respect the read budget:
    get_bytes(timeout_ms=80) raises a non-timeout RuntimeError within <0.4 s,
    drops the dirty connection and the late payload is never consumed."""
    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        result = {}

        def getter():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store.get_bytes("gated", timeout_ms=80),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=getter, daemon=True)
        thread.start()
        assert server.get_started.wait(3.0), "GET never reached the server"
        thread.join(0.4)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_get.set()
            thread.join(5.0)
        assert (
            not still_blocked
        ), f"get_bytes(timeout_ms=80) blocked past 0.4 s: {result.get('out')!r}"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "GET" in message, message
        assert "timed out" not in message.lower(), message
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.4, elapsed

        # Release the late GET payload: the dirty connection was dropped and
        # must not be read by a later RPC (it raises instead of returning it).
        server.release_get.set()
        time.sleep(0.05)
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("gated", timeout_ms=500)
        message = str(excinfo.value)
        assert "timed out" not in message.lower(), message
        assert "unavailable" in message.lower() or "closed" in message.lower(), message
        with pytest.raises(RuntimeError):
            store.get("gated", timeout_ms=500)
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_gated_get_within_budget_succeeds_and_timeout_does_not_leak():
    """get_bytes(timeout_ms=500) succeeds when the gated GET is released in
    time; a short per-call SO_RCVTIMEO must be restored so the next call uses
    its own (default) bound."""
    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)

        # Explicit timeout_ms=500: the gated GET is released after ~50 ms, so
        # the call must return the payload well inside its budget.
        result500 = {}

        def getter500():
            t0 = time.monotonic()
            try:
                result500["out"] = (
                    "ok",
                    store.get_bytes("gated", timeout_ms=500),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result500["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread500 = threading.Thread(target=getter500, daemon=True)
        thread500.start()
        assert server.get_started.wait(3.0)
        time.sleep(0.05)
        server.release_get.set()
        thread500.join(2.0)
        assert not thread500.is_alive(), result500.get("out")
        kind500, value500, elapsed500 = result500["out"]
        assert kind500 == "ok" and value500 == server.payload, result500["out"]
        assert elapsed500 < 0.5, elapsed500

        server.get_started.clear()
        server.release_get.clear()
        result = {}

        def getter():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store.get_bytes("gated", timeout_ms=400),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=getter, daemon=True)
        thread.start()
        assert server.get_started.wait(3.0)
        time.sleep(0.02)
        server.release_get.set()
        thread.join(2.0)
        assert not thread.is_alive(), result.get("out")
        kind, value, elapsed = result["out"]
        assert kind == "ok" and value == server.payload, result["out"]
        assert elapsed < 0.6, elapsed

        # Second call has NO explicit timeout. If the 400 ms SO_RCVTIMEO had
        # leaked, a response released after 0.5 s would time out; the default
        # receive bound is min(store timeout, 1 s) = 1 s here.
        server.get_started.clear()
        server.release_get.clear()
        result2 = {}

        def getter2():
            t0 = time.monotonic()
            try:
                result2["out"] = (
                    "ok",
                    store.get_bytes("gated"),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result2["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread2 = threading.Thread(target=getter2, daemon=True)
        thread2.start()
        assert server.get_started.wait(3.0)
        time.sleep(0.5)
        server.release_get.set()
        thread2.join(2.0)
        assert not thread2.is_alive(), result2.get("out")
        kind2, value2, elapsed2 = result2["out"]
        assert kind2 == "ok" and value2 == server.payload, result2["out"]
        assert elapsed2 >= 0.4, elapsed2
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_gated_get_default_bound_uses_store_timeout():
    """Omitting timeout_ms for get_bytes must not inherit the 300 s default:
    the receive bound is min(store options.timeout, 1 s), here 300 ms."""
    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=0.3)
        result = {}

        def getter():
            t0 = time.monotonic()
            try:
                result["out"] = ("ok", store.get_bytes("gated"), time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=getter, daemon=True)
        thread.start()
        assert server.get_started.wait(3.0)
        thread.join(0.8)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_get.set()
            thread.join(5.0)
        assert (
            not still_blocked
        ), f"default GET bound is not finite/small: {result.get('out')!r}"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "GET" in message and "timed out" not in message.lower(), message
        assert "300" in message, message
        assert 0.2 <= elapsed < 0.8, elapsed
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_get_and_get_bytes_accept_optional_timeout(unused_tcp_port):
    """Normal real-store semantics stay intact with the new optional timeout
    argument: numeric milliseconds, datetime.timedelta and omission all work
    for both get_bytes and the legacy list-of-char get."""
    with _host_store_pair(unused_tcp_port) as (server, client):
        store_set_bytes(client, "k", b"payload")
        assert server.get_bytes("k") == b"payload"
        assert server.get_bytes("k", timeout_ms=500) == b"payload"
        assert server.get_bytes("k", 500) == b"payload"
        assert server.get_bytes("k", timedelta(seconds=1)) == b"payload"
        assert server.get("k") == list("payload")
        assert server.get("k", timeout_ms=500) == list("payload")
        assert server.get("k", timedelta(seconds=1)) == list("payload")
        assert server.delete_key("k") is True
        assert server.check(["k"]) is False


def test_session_store_get_bytes_passes_remaining_budget_to_get():
    """session.store_get_bytes(store, key, timeout=seconds) forwards the budget
    to the native get_bytes binding, so a stalled GET is a bounded control
    error instead of blocking an attempt past its deadline."""
    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        result = {}

        def getter():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store_get_bytes(store, "gated", timeout=0.08),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=getter, daemon=True)
        thread.start()
        assert server.get_started.wait(3.0)
        thread.join(0.4)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_get.set()
            thread.join(5.0)
        assert not still_blocked, (
            f"store_get_bytes(timeout=0.08) blocked past its budget: "
            f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "timed out" not in message.lower(), message
        assert "GET" in message, message
        assert 0.05 <= elapsed < 0.4, elapsed

        server.release_get.set()
        time.sleep(0.05)
        with pytest.raises(RuntimeError) as excinfo:
            store_get_bytes(store, "gated", timeout=0.5)
        assert "timed out" not in str(excinfo.value).lower()
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_run_attempt_is_bounded_when_its_native_get_stalls():
    """Attempt deadlines must also survive a peer that stalls AFTER the
    READY CHECK: the token read is a gated native GET bounded by the remaining
    attempt budget, so run_attempt reports a control error in time."""
    from .test_nccl_mock import make_cluster

    server = _GatedGetServer()
    gate_store = None
    ranks = []
    try:
        gate_store = _gated_store(server, timeout=5.0)
        ranks, _ = make_cluster(2, timeout=0.2)
        env = ranks[1]  # non-coordinator member (group rank 1)
        inner = env.session._store

        class _StalledGet:
            """current_token CHECK pretends READY; its byte read is routed to
            the gated native GET with the caller's remaining budget."""

            def __getattr__(self, name):
                return getattr(inner, name)

            def check(self, keys, timeout_ms=None):
                if any("current_token" in str(key) for key in keys):
                    return True
                return inner.check(keys)

            def get_bytes(self, key, timeout_ms=None):
                if "current_token" in str(key):
                    if timeout_ms is None:
                        return gate_store.get_bytes("gated")
                    return gate_store.get_bytes("gated", timeout_ms=timeout_ms)
                return store_get_bytes(inner, key)

        env.session._store = _StalledGet()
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
        assert server.get_started.wait(3.0), "run_attempt never reached the stalled GET"
        thread.join(0.7)
        still_blocked = thread.is_alive()
        if still_blocked:
            server.release_get.set()
            thread.join(5.0)
        assert not still_blocked, (
            f"run_attempt(timeout=0.2) bypassed its deadline on a stalled GET: "
            f"{result.get('out')!r}"
        )
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "control" in message.lower(), message
        assert "timed out" not in message.lower(), message
        assert elapsed < 0.7, elapsed
        assert env.session._control_failure is not None
        assert env.session.closed is True
    finally:
        server.release_get.set()
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)
        gate_store = None
        ranks = []
        gc.collect()
        server.close()


def test_segmented_gated_get_enforces_total_deadline():
    """A 65 ms header + 65 ms body GET must not succeed under an 80 ms
    total budget: get_bytes(timeout_ms=80) fails in <~0.2 s, drops the
    half-frame connection, and the late payload is never read. The same
    segmented response succeeds under timeout_ms=500."""
    server = _GatedGetServer()
    server.header_delay = 0.065
    server.body_delay = 0.065
    server.release_get.set()  # only the split delays gate this response
    store = None
    try:
        store = _gated_store(server, timeout=5.0)

        # Success within a 500 ms total deadline: 65 + 65 ms split is fine.
        t0 = time.monotonic()
        value = store.get_bytes("gated", timeout_ms=500)
        success_elapsed = time.monotonic() - t0
        assert value == server.payload
        assert 0.1 <= success_elapsed < 0.5, success_elapsed

        # Same split response, 80 ms total budget: the header is already read
        # when the deadline hits, so the payload recv only gets the remaining
        # budget and the whole call must fail near 80 ms.
        result = {}

        def getter():
            t0 = time.monotonic()
            try:
                result["out"] = (
                    "ok",
                    store.get_bytes("gated", timeout_ms=80),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=getter, daemon=True)
        thread.start()
        thread.join(0.5)
        still_blocked = thread.is_alive()
        if still_blocked:
            thread.join(5.0)
        assert (
            not still_blocked
        ), f"segmented GET overran timeout_ms=80: {result.get('out')!r}"
        kind, message, elapsed = result["out"]
        assert kind == "RuntimeError", result["out"]
        assert "GET" in message and "80" in message, message
        assert "timed out" not in message.lower(), message
        assert (
            "deadline exceeded" in message.lower()
            or "response timeout" in message.lower()
        ), message
        assert elapsed < 0.2, elapsed

        # Let the server finish sending the delayed payload on the closed old
        # connection; the store must stay unusable rather than read it.
        time.sleep(0.12)
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("gated", timeout_ms=500)
        message = str(excinfo.value)
        assert "unavailable" in message.lower() or "closed" in message.lower(), message
        assert "timed out" not in message.lower(), message
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_lock_contention_bounds_check_and_wait_by_total_deadline():
    """The three 30 ms operations must time out while A holds the lock."""
    server = _GatedGetServer()
    store = None
    try:
        store = _gated_store(server, timeout=5.0)
        result_a = {}

        def getter():
            t0 = time.monotonic()
            try:
                result_a["out"] = (
                    "ok",
                    store.get_bytes("gated", timeout_ms=3000),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result_a["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread_a = threading.Thread(target=getter, daemon=True)
        thread_a.start()
        assert server.get_started.wait(3.0), "gated GET never started"
        assert thread_a.is_alive()
        # A holds activeOpLock_ now, blocked in the gated GET response.

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError) as excinfo:
            store.check(["gated"], timeout_ms=30)
        check_elapsed = time.perf_counter() - t0
        check_msg = str(excinfo.value)
        assert "timed out" not in check_msg.lower(), check_msg
        assert "CHECK" in check_msg and "deadline" in check_msg.lower(), check_msg
        assert_store_lock_deadline(check_elapsed, 30)

        t0 = time.perf_counter()
        with pytest.raises(StoreTimeoutError) as excinfo:
            store_wait(store, ["gated"], 0.03)
        wait_elapsed = time.perf_counter() - t0
        wait_msg = str(excinfo.value)
        assert "timed out" in wait_msg.lower(), wait_msg
        assert_store_lock_deadline(wait_elapsed, 30)

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("gated", timeout_ms=30)
        get_elapsed = time.perf_counter() - t0
        get_msg = str(excinfo.value)
        assert "timed out" not in get_msg.lower(), get_msg
        assert "GET" in get_msg and "deadline" in get_msg.lower(), get_msg
        assert_store_lock_deadline(get_elapsed, 30)

        assert thread_a.is_alive(), "A should still be waiting for its gated response"
        server.release_get.set()
        thread_a.join(2.0)
        assert not thread_a.is_alive()
        kind, value, elapsed = result_a["out"]
        assert kind == "ok" and value == server.payload, result_a["out"]
        assert elapsed < 3.0, elapsed
        # B's lock-wait expiries must not have poisoned A's connection.
        assert store.check(["gated"], timeout_ms=500) is True
    finally:
        server.release_get.set()
        store = None
        gc.collect()
        server.close()


def test_compare_set_atomic_race_and_sequential_mismatch(unused_tcp_port):
    """compare_set is atomic on the server daemon across two
    connections/threads; exactly one OPEN->A/B racer wins and the loser sees
    the winner's value. Sequential mismatch leaves the value unchanged."""
    with _host_store_pair(unused_tcp_port) as (server, client):
        store_set_bytes(server, "race", b"OPEN")
        barrier = threading.Barrier(2)
        desires = (b"A", b"B")
        stores = (server, client)  # two connections, one server daemon
        results = [None, None]

        def racer(index):
            barrier.wait(timeout=5)
            results[index] = stores[index].compare_set("race", b"OPEN", desires[index])

        threads = [threading.Thread(target=racer, args=(index,)) for index in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10.0)
        assert all(not thread.is_alive() for thread in threads)

        wins = [index for index in range(2) if results[index] == desires[index]]
        assert len(wins) == 1, results
        winner_value = desires[wins[0]]
        loser = 1 - wins[0]
        assert results[loser] == winner_value, results
        assert server.get_bytes("race") == winner_value

        # Sequential mismatch: current != expected -> unchanged, returns current.
        assert server.compare_set("race", b"WRONG", b"C") == winner_value
        assert server.get_bytes("race") == winner_value

        # Matching swap wins and returns desired.
        assert server.compare_set("race", winner_value, b"DONE") == b"DONE"
        assert server.get_bytes("race") == b"DONE"

        # bytes-like inputs: bytearray / memoryview / iterable of ints.
        assert (
            client.compare_set("race", bytearray(b"DONE"), memoryview(b"FINAL"))
            == b"FINAL"
        )
        assert server.get_bytes("race") == b"FINAL"
        assert server.compare_set("race", list(b"FINAL"), b"LAST") == b"LAST"
        assert server.get_bytes("race") == b"LAST"


def test_legacy_get_returns_char_list_and_default_key_wait_is_store_timeout(
    unused_tcp_port,
):
    """The legacy get returns list[str] (one 1-char string per byte), and
    without timeout_ms the key-appearance wait uses the full store timeout
    (1.25 s here), not the 1 s response-receive cap."""
    with _host_store_pair(unused_tcp_port, timeout=1.25) as (server, client):
        store_set_bytes(client, "exists", b"ab")
        value = server.get("exists")
        assert isinstance(value, list) and value == ["a", "b"], value
        assert all(isinstance(item, str) and len(item) == 1 for item in value)
        assert server.get("exists", timeout_ms=500) == ["a", "b"]
        assert server.get_bytes("exists") == b"ab"

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            server.get_bytes("missing-default-bound")
        elapsed = time.monotonic() - t0
        assert "timed out" in str(excinfo.value).lower(), str(excinfo.value)
        assert elapsed >= 1.0, elapsed
        assert elapsed < 2.2, elapsed


def test_timeout_then_successful_wait_does_not_consume_a_stale_response(
    unused_tcp_port,
):
    """20 rounds of: bounded wait times out, then a wait on a *different* key
    that is published after 30 ms must really wait for it (a stale
    STOP_WAITING would make it return immediately)."""
    with _host_store_pair(unused_tcp_port, timeout=5.0) as (server, client):
        for i in range(20):
            if i % 2 == 0:
                tag, waiter, setter = "srv", server, client
            else:
                tag, waiter, setter = "cli", client, server
            missing = f"iter/{tag}/{i}/missing"
            late = f"iter/{tag}/{i}/late"
            payload = f"payload-{i}".encode()

            _assert_times_out(waiter, [missing], 0.02)

            def publish(key=late, value=payload, store=setter):
                time.sleep(0.03)
                store_set_bytes(store, key, value)

            helper = threading.Thread(target=publish, daemon=True)
            helper.start()
            try:
                t0 = time.monotonic()
                store_wait(waiter, [late], 5.0)
                elapsed = time.monotonic() - t0
            finally:
                helper.join(5.0)
                assert not helper.is_alive()

            # A stale STOP_WAITING from the timed-out wait would have made this
            # return immediately, before the helper published the key.
            assert elapsed >= 0.015, (i, elapsed)
            assert store_get_bytes(waiter, late) == payload
            # The timed-out key is still really absent.
            assert store_check(waiter, [missing]) is False


def test_direct_tcpstore_wait_and_check_bindings(unused_tcp_port):
    """Raw TCPStore bindings: message contract, default timeout, kNoTimeout
    polling, check and normal operations on the same connection."""
    server = None
    client = None
    try:
        server = _raw_store(unused_tcp_port, is_server=True, num_workers=1, timeout=0.3)
        client = _raw_store(
            unused_tcp_port, is_server=False, num_workers=1, timeout=2.0
        )

        # Bounded wait: RuntimeError (no pybind translator to TimeoutError)
        # whose message contains "timed out", the timeout in ms and the key.
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            server.wait(["x"], timedelta(seconds=0.05))
        elapsed = time.monotonic() - t0
        message = str(excinfo.value)
        assert not isinstance(excinfo.value, TimeoutError)
        assert "timed out" in message.lower(), message
        assert "50" in message, message
        assert "x" in message, message
        assert elapsed >= 0.03, elapsed

        # A second bounded wait on a different missing key still times out.
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out") as excinfo:
            server.wait(["y"], timedelta(seconds=0.04))
        assert time.monotonic() - t0 >= 0.02

        # No explicit timeout => options.timeout (300 ms) bounds the wait.
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out after 300 ms"):
            server.wait(["never-published"])
        elapsed = time.monotonic() - t0
        assert 0.2 <= elapsed < 2.0, elapsed

        # timeout == 0 (kNoTimeout): poll indefinitely until the key appears.
        def publish_later():
            time.sleep(0.05)
            server.set_bytes("no-timeout-key", b"eventually")

        helper = threading.Thread(target=publish_later, daemon=True)
        helper.start()
        try:
            t0 = time.monotonic()
            client.wait(["no-timeout-key"], timedelta(0))
            elapsed = time.monotonic() - t0
        finally:
            helper.join(5.0)
            assert not helper.is_alive()
        assert elapsed >= 0.03, elapsed
        assert client.get_bytes("no-timeout-key") == b"eventually"

        # set / wait / get / check / delete keep working on the connection
        # that just timed out.
        server.set_bytes("a", b"raw-bytes")
        t0 = time.monotonic()
        server.wait(["a"], timedelta(seconds=1.0))
        assert time.monotonic() - t0 < 0.5
        assert server.get_bytes("a") == b"raw-bytes"
        assert server.check(["a"]) is True
        assert server.check(["a", "missing"]) is False
        assert server.check(["missing"]) is False
        assert server.delete_key("a") is True
        assert server.check(["a"]) is False
        with pytest.raises(RuntimeError, match="timed out"):
            server.wait(["a"], timedelta(seconds=0.03))
    finally:
        client = None
        server = None  # noqa: F841
        gc.collect()


def test_transport_error_is_not_reported_as_timeout(unused_tcp_port):
    """A closed connection must surface as a protocol/transport error, never
    as a timeout or as a false ``False``/success result."""
    server = create_host_store("127.0.0.1", unused_tcp_port, 0, 1, 2.0)
    client = None
    try:
        client = create_host_store("127.0.0.1", unused_tcp_port, 1, 2, 2.0)
        assert client.check(["nothing"]) is False

        # Destroy the server side: its daemon thread, listener and accepted
        # sockets go away, so the client's connection is now closed.
        server = None  # noqa: F841
        gc.collect()

        with pytest.raises(RuntimeError) as excinfo:
            client.check(["nothing"])
        message = str(excinfo.value)
        assert "timed out" not in message.lower(), message
        assert "CHECK" in message, message

        # store_wait must surface this as a non-timeout RuntimeError, not as
        # StoreTimeoutError.
        with pytest.raises(RuntimeError) as excinfo:
            store_wait(client, ["nothing"], 0.3)
        assert not isinstance(excinfo.value, StoreTimeoutError)
        assert "timed out" not in str(excinfo.value).lower()

        # The raw binding must not pretend the wait expired either.
        with pytest.raises(RuntimeError) as excinfo:
            client.wait(["nothing"], timedelta(milliseconds=100))
        assert "timed out" not in str(excinfo.value).lower()
    finally:
        client = None
        server = None  # noqa: F841
        gc.collect()
