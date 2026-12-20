# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""Native TCPStore connection recovery, bounded writes and prefix cleanup.

All tests use real C++ TCPStore clients (and, where no fault injection is
needed, real C++ TCPStore servers) on dynamically allocated localhost ports;
no WSL/GPU is required.

* after an RPC lost its response the decision record is read through a
  fresh, bounded, read-only control connection (``get_recovered``) and the
  clean connection replaces the invalidated main one.
* explicit CHECK/GET deadline expiry drops/invalidates the connection;
  normal CHECK NOT_READY and a plain ``wait`` between-poll timeout keep the
  healthy connection; lock-wait expiry never touches another thread's socket.
* ``wait`` releases the connection lock between complete CHECK polls so
  same-store writers interleave; control writes/CAS/SET accept a total
  deadline and default to the bounded ``min(store timeout, 1000 ms)``.
* ``delete_prefix`` removes every server key under an attempt prefix
  (including Gloo rendezvous internal keys), bounded and GIL-released.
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
from ..session import create_host_store, store_check
from ._helpers import assert_store_lock_deadline

# QueryType opcodes on the TCPStore wire (see tcp_store.cpp).
QT_SET = 0
QT_COMPARE_SET = 1
QT_GET = 2
QT_ADD = 3
QT_CHECK = 4
QT_GETNUMKEYS = 6
QT_DELETE_KEY = 8
QT_DELETE_PREFIX = 12  # unsupported by legacy servers


def _raw_store(port, *, is_server, num_workers=1, timeout=2.0):
    options = xp.rendezvous.TCPStoreOptions()
    options.port = port
    options.isServer = is_server
    options.numWorkers = num_workers
    options.timeout = timedelta(seconds=timeout)
    return xp.rendezvous.TCPStore("127.0.0.1", options)


@contextlib.contextmanager
def _real_store_pair(port, timeout=2.0):
    """Real C++ TCPStore server (rank 0) + client (rank 1)."""
    server = create_host_store("127.0.0.1", port, 0, 1, timeout)
    client = None
    try:
        client = create_host_store("127.0.0.1", port, 1, 2, timeout)
        yield server, client
    finally:
        client = None
        server = None
        gc.collect()


class _WireStoreServer:
    """Local TCPStore wire server with one-shot fault injection.

    Supported opcodes: SET(0), COMPARE_SET(1), GET(2), ADD(3), CHECK(4),
    GETNUMKEYS(6), DELETE_KEY(8) and DELETE_PREFIX(12).  Any other opcode (or
    a GET for a missing key, like the real daemon) closes that connection.

    One-shot gates (each consumed by the first matching request):
      * ``gate_get_once``: snapshot the value, signal ``get_started``, wait for
        ``release_get``, then send the snapshot (may arrive late on a closed
        socket).
      * ``gate_compare_once``: apply the CAS, signal ``compare_started``, wait
        for ``release_compare``, then send the result.
      * ``gate_delete_key_once`` / ``gate_delete_prefix_once``: apply the
        deletion, signal ``*_started``, wait for ``release_*``, then reply.
      * ``stall_set_payload_once``: read the SET key but never read the value
        until ``release_set`` (the client's send blocks on the full socket).
      * ``lose_compare_once`` + ``lose_compare_apply``: apply the CAS (or not),
        signal ``lost_compare_event`` and close the connection without a reply.
        ``close_listener_after_lost_compare`` additionally closes the listener
        so a recovery connect is refused.
      * ``unsupported_delete_prefix``: behave like an older server and close
        the connection when DELETE_PREFIX(12) arrives.
    """

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Small receive window: makes the stalled-SET test fill the pipe with
        # a modest payload instead of buffering tens of MB in the kernel.
        try:
            self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
        except OSError:
            pass
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(16)
        self.listener.settimeout(0.1)
        self.port = self.listener.getsockname()[1]

        self.lock = threading.Lock()
        self.data = {}
        self.stop = threading.Event()

        # Gates / releases / observation events.
        self.release_check = threading.Event()
        self.release_get = threading.Event()
        self.release_compare = threading.Event()
        self.release_delete_key = threading.Event()
        self.release_delete_prefix = threading.Event()
        self.release_set = threading.Event()
        self.check_event = threading.Event()
        self.get_started = threading.Event()
        self.compare_started = threading.Event()
        self.delete_key_started = threading.Event()
        self.delete_prefix_started = threading.Event()
        self.set_started = threading.Event()
        self.lost_compare_event = threading.Event()

        self.gate_get_once = False
        self.gate_compare_once = False
        self.gate_delete_key_once = False
        self.gate_delete_prefix_once = False
        self.stall_set_payload_once = False
        self.stall_check_once = False
        self.lose_compare_once = False
        self.lose_compare_apply = True
        self.close_listener_after_lost_compare = False
        self.unsupported_delete_prefix = False
        self.last_compare = None
        self.counts = {
            "add": 0,
            "set": 0,
            "compare_set": 0,
            "get": 0,
            "check": 0,
            "delete_key": 0,
            "delete_prefix": 0,
            "connections": 0,
        }
        # (conn_id, opcode, key-or-None) for every request seen.
        self.queries = []
        self.conns = []
        self.threads = []
        self._next_conn_id = 0
        self.accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.accept_thread.start()

    # -- wire helpers -----------------------------------------------------
    @staticmethod
    def _recv_exact(conn, size):
        data = bytearray()
        while len(data) < size:
            try:
                chunk = conn.recv(size - len(data))
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    @classmethod
    def _recv_u64(cls, conn):
        raw = cls._recv_exact(conn, 8)
        return None if raw is None else struct.unpack("<Q", raw)[0]

    @classmethod
    def _recv_i64(cls, conn):
        raw = cls._recv_exact(conn, 8)
        return None if raw is None else struct.unpack("<q", raw)[0]

    @classmethod
    def _recv_string(cls, conn):
        size = cls._recv_u64(conn)
        if size is None:
            return None
        if size == 0:
            return b""
        return cls._recv_exact(conn, size)

    @classmethod
    def _recv_bytes(cls, conn):
        return cls._recv_string(conn)

    @staticmethod
    def _send_bytes(conn, value):
        conn.sendall(struct.pack("<Q", len(value)) + value)

    def _record(self, conn_id, opcode, key=None):
        self.queries.append((conn_id, opcode, key))

    def _accept_loop(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
            except OSError:
                pass
            with self.lock:
                conn_id = self._next_conn_id
                self._next_conn_id += 1
                self.counts["connections"] += 1
                self.conns.append(conn)
            self._record(conn_id, -1, None)  # connection marker
            thread = threading.Thread(
                target=self._handle, args=(conn, conn_id), daemon=True
            )
            self.threads.append(thread)
            thread.start()

    # -- request handling -------------------------------------------------
    def _handle(self, conn, conn_id):
        try:
            while not self.stop.is_set():
                raw = self._recv_exact(conn, 1)
                if raw is None:
                    break
                qt = raw[0]
                if qt == QT_SET:
                    key = self._recv_string(conn)
                    if key is None:
                        break
                    self._record(conn_id, qt, key)
                    if self.stall_set_payload_once:
                        self.stall_set_payload_once = False
                        self.set_started.set()
                        self.release_set.wait(10.0)
                        if self.stop.is_set():
                            break
                    value = self._recv_bytes(conn)
                    if value is None:
                        break
                    with self.lock:
                        self.data[key] = value
                        self.counts["set"] += 1
                elif qt == QT_COMPARE_SET:
                    key = self._recv_string(conn)
                    expected = self._recv_bytes(conn)
                    desired = self._recv_bytes(conn)
                    if key is None or expected is None or desired is None:
                        break
                    self._record(conn_id, qt, key)
                    lose = False
                    with self.lock:
                        current = self.data.get(key)
                        if current is None:
                            swapped = expected == b""
                            if swapped:
                                self.data[key] = desired
                            result = desired if swapped else expected
                        else:
                            swapped = current == expected
                            if swapped:
                                self.data[key] = desired
                            result = self.data[key]
                        self.counts["compare_set"] += 1
                        self.last_compare = (
                            key,
                            expected,
                            desired,
                            result,
                            swapped,
                        )
                        if self.lose_compare_once:
                            self.lose_compare_once = False
                            lose = True
                            if not self.lose_compare_apply:
                                # Undo whatever the CAS above applied to model
                                # a response lost BEFORE the server applied it.
                                if current is None:
                                    self.data.pop(key, None)
                                else:
                                    self.data[key] = current
                                result = current if current is not None else expected
                                self.last_compare = (
                                    key,
                                    expected,
                                    desired,
                                    result,
                                    False,
                                )
                    if lose:
                        self.lost_compare_event.set()
                        if self.close_listener_after_lost_compare:
                            try:
                                self.listener.close()
                            except OSError:
                                pass
                        break  # response lost: close without a reply
                    if self.gate_compare_once:
                        self.gate_compare_once = False
                        self.compare_started.set()
                        self.release_compare.wait(10.0)
                        if self.stop.is_set():
                            break
                    self._send_bytes(conn, result)
                elif qt == QT_GET:
                    key = self._recv_string(conn)
                    if key is None:
                        break
                    self._record(conn_id, qt, key)
                    with self.lock:
                        value = self.data.get(key)
                        if value is not None:
                            self.counts["get"] += 1
                    if value is None:
                        # Real daemon: std::out_of_range in getHandler -> the
                        # connection is closed without a reply.
                        break
                    if self.gate_get_once:
                        self.gate_get_once = False
                        self.get_started.set()
                        self.release_get.wait(10.0)
                        if self.stop.is_set():
                            break
                    self._send_bytes(conn, value)
                elif qt == QT_ADD:
                    key = self._recv_string(conn)
                    delta = self._recv_i64(conn)
                    if key is None or delta is None:
                        break
                    self._record(conn_id, qt, key)
                    with self.lock:
                        current = int(self.data.get(key) or b"0")
                        value = current + delta
                        self.data[key] = str(value).encode()
                        self.counts["add"] += 1
                    conn.sendall(struct.pack("<q", value))
                elif qt == QT_CHECK:
                    if self.stall_check_once:
                        self.stall_check_once = False
                        self.release_check.wait(10.0)
                        break
                    nargs = self._recv_u64(conn)
                    if nargs is None:
                        break
                    keys = []
                    complete = True
                    for _ in range(nargs):
                        key = self._recv_string(conn)
                        if key is None:
                            complete = False
                            break
                        keys.append(key)
                    if not complete:
                        break
                    self._record(conn_id, qt, tuple(keys))
                    with self.lock:
                        self.counts["check"] += 1
                        ready = all(key in self.data for key in keys)
                    self.check_event.set()
                    conn.sendall(b"\x00" if ready else b"\x01")
                elif qt == QT_GETNUMKEYS:
                    self._record(conn_id, qt, None)
                    with self.lock:
                        count = len(self.data)
                    conn.sendall(struct.pack("<q", count))
                elif qt == QT_DELETE_KEY:
                    key = self._recv_string(conn)
                    if key is None:
                        break
                    self._record(conn_id, qt, key)
                    with self.lock:
                        existed = 1 if self.data.pop(key, None) is not None else 0
                        self.counts["delete_key"] += 1
                    if self.gate_delete_key_once:
                        self.gate_delete_key_once = False
                        self.delete_key_started.set()
                        self.release_delete_key.wait(10.0)
                        if self.stop.is_set():
                            break
                    conn.sendall(struct.pack("<q", existed))
                elif qt == QT_DELETE_PREFIX:
                    prefix = self._recv_string(conn)
                    if prefix is None:
                        break
                    self._record(conn_id, qt, prefix)
                    if self.unsupported_delete_prefix:
                        break  # older server: unknown opcode closes the socket
                    with self.lock:
                        victims = [k for k in self.data if k.startswith(prefix)]
                        for key in victims:
                            del self.data[key]
                        count = len(victims)
                        self.counts["delete_prefix"] += 1
                    if self.gate_delete_prefix_once:
                        self.gate_delete_prefix_once = False
                        self.delete_prefix_started.set()
                        self.release_delete_prefix.wait(10.0)
                        if self.stop.is_set():
                            break
                    conn.sendall(struct.pack("<q", count))
                else:
                    break  # unknown opcode: close the connection
        except OSError:
            pass
        finally:
            # The real daemon closes the connection whenever a request handler
            # throws/returns without a reply (EOF / missing key / lost reply /
            # unsupported opcode). Mirror that so the client observes EOF now.
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        self.stop.set()
        for event in (
            self.release_check,
            self.release_get,
            self.release_compare,
            self.release_delete_key,
            self.release_delete_prefix,
            self.release_set,
        ):
            event.set()
        try:
            self.listener.close()
        except OSError:
            pass
        with self.lock:
            conns = list(self.conns)
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass
        self.accept_thread.join(2.0)
        for thread in list(self.threads):
            thread.join(2.0)


@contextlib.contextmanager
def _wire_pair(timeout=5.0):
    server = _WireStoreServer()
    store = None
    try:
        store = _raw_store(server.port, is_server=False, num_workers=1, timeout=timeout)
        yield server, store
    finally:
        store = None
        gc.collect()
        server.close()


def _assert_non_timeout_error(exc_info, *, mentions=()):
    message = str(exc_info.value)
    assert "timed out" not in message.lower(), message
    for word in mentions:
        assert word.lower() in message.lower(), message
    return message


DECISION = "xoscar/nonce-kv/attempt/gloo/fp0123456789abcdef/decision"
PREFIXED_DECISION = b"/" + DECISION.encode("ascii")
OPEN = b'{"decision":"open","token":"tok-1"}'
COMMIT = b'{"decision":"commit","joins":{"0":"req-0","1":"req-1"},' b'"token":"tok-1"}'


# ---------------------------------------------------------------------------
# recoverable read-only decision connection
# ---------------------------------------------------------------------------


def test_lost_compare_set_reply_after_apply_get_recovered_returns_commit():
    """The server applies OPEN->COMMIT then closes the
    request connection without replying. The main store connection is dropped;
    get_recovered opens a fresh read-only control connection, returns COMMIT,
    and installs that clean connection so later reads/writes work. No worker
    re-registration (ADD/init) and no write replay happens."""
    with _wire_pair() as (server, store):
        server.data[PREFIXED_DECISION] = OPEN
        assert server.counts["add"] == 1  # constructor's init/ increment only
        server.lose_compare_once = True
        server.lose_compare_apply = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.compare_set(DECISION, OPEN, COMMIT, timeout_ms=500)
        failed_in = time.monotonic() - t0
        _assert_non_timeout_error(excinfo, mentions=("COMPARE_SET",))
        assert failed_in < 0.5, failed_in
        assert server.lost_compare_event.is_set()
        assert server.data[PREFIXED_DECISION] == COMMIT

        recovered = store.get_recovered(DECISION, timeout_ms=1000)
        assert recovered == COMMIT

        # Fresh connection, not the old request connection, served the GET.
        compare_conns = [
            cid
            for cid, qt, key in server.queries
            if qt == QT_COMPARE_SET and key == PREFIXED_DECISION
        ]
        get_conns = [
            cid
            for cid, qt, key in server.queries
            if qt == QT_GET and key == PREFIXED_DECISION
        ]
        assert len(compare_conns) == 1, compare_conns
        assert len(get_conns) == 1, get_conns
        assert get_conns[0] != compare_conns[0]

        # No init/ re-registration and no blind write replay.
        assert server.counts["add"] == 1
        assert server.counts["compare_set"] == 1
        assert not [
            key
            for _, qt, key in server.queries
            if qt == QT_SET and key == PREFIXED_DECISION
        ]

        # The fresh clean connection replaced the main connection.
        assert store.get_bytes(DECISION, timeout_ms=500) == COMMIT
        store.set_bytes("error/kv", b"after-recovery", timeout_ms=500)
        assert store.get_bytes("error/kv", timeout_ms=500) == b"after-recovery"


def test_lost_compare_set_reply_without_apply_returns_open_and_can_commit():
    """The response is lost BEFORE the server applies the commit.
    get_recovered returns the still-OPEN decision, and the clean connection it
    installs lets the caller's next explicit commit succeed (no automatic
    blind replay)."""
    with _wire_pair() as (server, store):
        server.data[PREFIXED_DECISION] = OPEN
        server.lose_compare_once = True
        server.lose_compare_apply = False

        with pytest.raises(RuntimeError) as excinfo:
            store.compare_set(DECISION, OPEN, COMMIT, timeout_ms=500)
        _assert_non_timeout_error(excinfo, mentions=("COMPARE_SET",))
        assert server.lost_compare_event.is_set()
        assert server.data[PREFIXED_DECISION] == OPEN

        recovered = store.get_recovered(DECISION, timeout_ms=1000)
        assert recovered == OPEN
        # Only one automatic attempt: get_recovered is read-only, it did not
        # replay the compare_set.
        assert server.counts["compare_set"] == 1

        # Explicit retry on the recovered connection succeeds and is visible.
        assert store.compare_set(DECISION, OPEN, COMMIT, timeout_ms=500) == COMMIT
        assert server.counts["compare_set"] == 2
        assert store.get_bytes(DECISION, timeout_ms=500) == COMMIT
        assert server.counts["add"] == 1


def test_late_old_get_response_never_read_by_recovery():
    """The old GET response is gated and arrives only after the
    caller's RPC timed out and the old connection was dropped. Recovery must
    read the fresh server value on a new connection, never the stale payload
    still being sent on the old socket."""
    with _wire_pair() as (server, store):
        key = b"/late/value"
        server.data[key] = b"OLD-AT-REQUEST"
        server.gate_get_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("late/value", timeout_ms=80)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(excinfo, mentions=("GET", "deadline"))
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.5, elapsed
        assert server.get_started.is_set()

        # The server's newer state is what a fresh read must observe.
        with server.lock:
            server.data[key] = b"NEW-CURRENT"
        # Release the old gated GET: its late OLD-AT-REQUEST goes to the
        # closed old socket and can never be consumed by a later RPC.
        server.release_get.set()
        time.sleep(0.05)

        assert store.get_recovered("late/value", timeout_ms=500) == (b"NEW-CURRENT")
        assert store.get_bytes("late/value", timeout_ms=500) == b"NEW-CURRENT"


def test_gated_compare_set_response_timeout_then_recovery_reads_applied_commit():
    """The compare_set WAS applied but its response is
    stalled past the caller's deadline. The dirty connection is dropped; the
    late response is never read; get_recovered reads the applied COMMIT on a
    fresh connection."""
    with _wire_pair() as (server, store):
        server.data[PREFIXED_DECISION] = OPEN
        server.gate_compare_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.compare_set(DECISION, OPEN, COMMIT, timeout_ms=80)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("COMPARE_SET", "deadline")
        )
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.5, elapsed
        assert server.compare_started.is_set()
        assert server.data[PREFIXED_DECISION] == COMMIT

        # Release the late response on the dead old connection.
        server.release_compare.set()
        time.sleep(0.05)

        assert store.get_recovered(DECISION, timeout_ms=500) == COMMIT
        assert store.get_bytes(DECISION, timeout_ms=500) == COMMIT
        assert server.counts["compare_set"] == 1
        assert server.counts["add"] == 1


def test_unrecoverable_connection_refused_fails_bounded():
    """After the lost compare_set reply the server stops accepting new
    connections. get_recovered fails boundedly with a non-timeout RuntimeError
    and leaves the store unusable (never a fake success or an unbounded retry)."""
    with _wire_pair() as (server, store):
        server.data[PREFIXED_DECISION] = OPEN
        server.lose_compare_once = True
        server.lose_compare_apply = True
        server.close_listener_after_lost_compare = True

        with pytest.raises(RuntimeError) as excinfo:
            store.compare_set(DECISION, OPEN, COMMIT, timeout_ms=500)
        _assert_non_timeout_error(excinfo, mentions=("COMPARE_SET",))
        assert server.lost_compare_event.wait(2.0)
        time.sleep(0.05)  # let the accept loop observe the closed listener

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_recovered(DECISION, timeout_ms=150)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("GET_RECOVERED", "deadline")
        )
        assert "150" in message, message
        assert 0.1 <= elapsed < 1.2, elapsed

        # Failure keeps the main store unusable; no stale bytes are returned.
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes(DECISION, timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()
        assert "timed out" not in str(excinfo.value).lower()


def test_stalled_fresh_connection_is_bounded():
    """The server accepts the fresh control connection but never
    answers the recovery GET. get_recovered is bounded by its total deadline
    (connect + send + header/payload recv), not by the store's 300 s default."""
    with _wire_pair() as (server, store):
        server.data[PREFIXED_DECISION] = COMMIT
        server.gate_get_once = True  # held until cleanup / release below

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_recovered(DECISION, timeout_ms=120)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("GET_RECOVERED", "deadline")
        )
        assert "120" in message, message
        assert 0.08 <= elapsed < 0.8, elapsed
        assert server.get_started.is_set()

        # Let the late response hit the closed fresh connection; then confirm
        # the main store is unusable rather than pointing at the stale socket.
        server.release_get.set()
        time.sleep(0.05)
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes(DECISION, timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()


def test_get_recovered_existing_and_missing_key_on_real_tcpstore(
    unused_tcp_port,
):
    """Real C++ TCPStore server/client: get_recovered returns an existing key
    (accepting datetime.timedelta) and replaces the main connection; a missing
    key is bounded by the total deadline (the real server closes the connection
    for a missing GET) and leaves the store unusable."""
    with _real_store_pair(unused_tcp_port) as (server, _client):
        server.set_bytes("existing/kv", b"payload-kv")

        # Use a raw client too, so its store timeout is known and small.
        client = None
        try:
            client = _raw_store(
                unused_tcp_port,
                is_server=False,
                num_workers=1,
                timeout=2.0,
            )
            assert (
                client.get_recovered(
                    "existing/kv", timeout_ms=timedelta(milliseconds=500)
                )
                == b"payload-kv"
            )
            # Success installed the fresh connection for normal reads.
            assert client.get_bytes("existing/kv", timeout_ms=500) == (b"payload-kv")

            t0 = time.monotonic()
            with pytest.raises(RuntimeError) as excinfo:
                client.get_recovered("missing/kv", timeout_ms=120)
            elapsed = time.monotonic() - t0
            message = _assert_non_timeout_error(
                excinfo, mentions=("GET_RECOVERED", "deadline")
            )
            assert "120" in message, message
            assert 0.08 <= elapsed < 0.8, elapsed

            # Failed recovery leaves the store unusable.
            with pytest.raises(RuntimeError) as excinfo:
                client.get_bytes("existing/kv", timeout_ms=200)
            assert "unavailable" in str(excinfo.value).lower()
            assert "timed out" not in str(excinfo.value).lower()
        finally:
            client = None
            gc.collect()


def test_get_recovered_releases_gil_while_waiting():
    """get_recovered releases the GIL while its fresh GET is in flight."""
    with _wire_pair() as (server, store):
        server.data[b"/gil/kv"] = b"gil-ok"
        server.gate_get_once = True
        result = {}

        def recover():
            try:
                result["out"] = store.get_recovered("gil/kv", timeout_ms=1500)
            except BaseException as e:  # noqa: BLE001
                result["out"] = e

        thread = threading.Thread(target=recover, daemon=True)
        thread.start()
        assert server.get_started.wait(3.0), "fresh recovery GET never arrived"
        assert thread.is_alive()
        # Verify progress during the gated call, independent of how many
        # scheduler ticks fit in an 80 ms window on the host.
        try:
            for _ in range(5):
                time.sleep(0.002)
                assert thread.is_alive(), result
        finally:
            server.release_get.set()
        thread.join(3.0)
        assert not thread.is_alive()
        assert result["out"] == b"gil-ok"


# ---------------------------------------------------------------------------
# error classification for CHECK/GET/wait semantics
# ---------------------------------------------------------------------------


def test_explicit_get_timeout_drops_connection_while_wait_preserves_healthy(
    unused_tcp_port,
):
    """Normal NOT_READY CHECK and a plain wait between-poll expiry keep
    the healthy connection; an explicit GET deadline expiry (even without a
    stalled response, just a missing key) invalidates the connection."""
    with _real_store_pair(unused_tcp_port) as (server, client):
        server.set_bytes("present/kv", b"value-kv")
        assert client.get_bytes("present/kv", timeout_ms=500) == b"value-kv"

        # Normal wait between-poll timeout: healthy connection is preserved.
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            client.wait(["never/kv"], timedelta(seconds=0.06))
        wait_elapsed = time.monotonic() - t0
        assert "timed out" in str(excinfo.value).lower()
        assert 0.03 <= wait_elapsed < 0.5, wait_elapsed
        assert client.get_bytes("present/kv", timeout_ms=500) == b"value-kv"

        # CHECK NOT_READY returns False and leaves the connection healthy.
        assert client.check(["missing/kv"], timeout_ms=200) is False
        client.set_bytes("missing/kv", b"now-there", timeout_ms=500)
        assert client.get_bytes("missing/kv", timeout_ms=500) == b"now-there"
        assert client.check(["missing/kv"], timeout_ms=200) is True

        # Explicit GET timeout on a missing key: bounded, non-timeout, dirty
        # connection dropped (never a fake success or later stale read).
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            client.get_bytes("absent/kv", timeout_ms=80)
        get_elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(excinfo, mentions=("GET", "deadline"))
        assert "80" in message, message
        assert 0.05 <= get_elapsed < 0.5, get_elapsed
        with pytest.raises(RuntimeError) as excinfo:
            client.get_bytes("present/kv", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()
        assert "timed out" not in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# writes/CAS deadlines and non-blocking wait polling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("write_timeout", [None, 1000, timedelta(milliseconds=1000)])
def test_wait_does_not_block_same_store_writes(unused_tcp_port, write_timeout):
    """Thread A waits 360 ms for 'hello'; at ~40 ms thread B
    set_bytes('hello') on the SAME store. B must return quickly (well under
    the ~328 ms it used to wait for A's timeout), not after A gives up; A then
    observes the key and succeeds. Tested with the default and explicit
    per-call write timeouts."""
    with _real_store_pair(unused_tcp_port) as (server, client):
        result_a = {}
        result_b = {}

        def waiter():
            t0 = time.monotonic()
            try:
                client.wait(["hello"], timedelta(seconds=0.36))
                result_a["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result_a["out"] = (
                    type(e).__name__,
                    str(e),
                    time.monotonic() - t0,
                )

        thread_a = threading.Thread(target=waiter, daemon=True)
        thread_a.start()
        time.sleep(0.04)

        def writer():
            t0 = time.monotonic()
            try:
                if write_timeout is None:
                    client.set_bytes("hello", b"from-thread-b")
                else:
                    client.set_bytes("hello", b"from-thread-b", write_timeout)
                result_b["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result_b["out"] = (
                    type(e).__name__,
                    str(e),
                    time.monotonic() - t0,
                )

        thread_b = threading.Thread(target=writer, daemon=True)
        thread_b.start()
        thread_b.join(2.0)
        assert not thread_b.is_alive(), "set_bytes blocked behind wait()"
        kind_b, elapsed_b = result_b["out"]
        assert kind_b == "ok", result_b["out"]
        # Was ~328 ms before the fix (blocked until A's timeout).
        assert elapsed_b < 0.2, elapsed_b

        thread_a.join(2.0)
        assert not thread_a.is_alive(), "wait() did not finish after the write"
        kind_a, elapsed_a = result_a["out"][:2]
        assert kind_a == "ok", result_a["out"]
        assert elapsed_a < 0.33, elapsed_a
        assert client.get_bytes("hello", timeout_ms=500) == b"from-thread-b"
        assert store_check(client, ["hello"], timeout=0.5) is True
        assert server.get_bytes("hello", timeout_ms=500) == b"from-thread-b"


def test_infinite_wait_does_not_block_same_store_write():
    """A wait with timeout == 0 polls indefinitely; it must still release the
    connection lock between complete CHECK polls so a same-store writer can
    publish the awaited key (previously the writer blocked forever)."""
    with _wire_pair() as (server, store):
        result = {}

        def waiter():
            t0 = time.monotonic()
            try:
                store.wait(["hello"], timedelta(0))
                result["out"] = ("ok", time.monotonic() - t0)
            except BaseException as e:  # noqa: BLE001
                result["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        assert server.check_event.wait(3.0), "infinite wait never polled CHECK"
        assert thread.is_alive()

        t0 = time.monotonic()
        store.set_bytes("hello", b"from-b", timeout_ms=1000)
        write_elapsed = time.monotonic() - t0
        assert write_elapsed < 0.2, write_elapsed

        thread.join(3.0)
        assert not thread.is_alive(), "infinite wait never observed the write"
        assert result["out"][0] == "ok", result["out"]
        assert result["out"][1] < 1.0, result["out"]
        assert store.get_bytes("hello", timeout_ms=500) == b"from-b"


def test_write_lock_wait_timeout_does_not_touch_other_threads_connection():
    """A gated GET keeps activeOpLock_ while waiting for its response. Writes
    and CAS with timeout_ms=40 must fail near 40 ms (lock-wait deadline
    message), never touch A's connection, and A's gated GET must still succeed
    afterwards; the connection stays usable."""
    with _wire_pair() as (server, store):
        server.data[b"/gated/kv"] = b"gated-payload"
        server.gate_get_once = True
        result_a = {}

        def getter():
            t0 = time.monotonic()
            try:
                result_a["out"] = (
                    "ok",
                    store.get_bytes("gated/kv", timeout_ms=3000),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result_a["out"] = (type(e).__name__, str(e), time.monotonic() - t0)

        thread_a = threading.Thread(target=getter, daemon=True)
        thread_a.start()
        assert server.get_started.wait(3.0), "gated GET never started"
        assert thread_a.is_alive()

        calls = [
            ("SET", lambda: store.set_bytes("x/kv", b"y", timeout_ms=40)),
            (
                "COMPARE_SET",
                lambda: store.compare_set("x/kv", b"", b"y", timeout_ms=40),
            ),
            ("DELETE_KEY", lambda: store.delete_key("x/kv", timeout_ms=40)),
            (
                "DELETE_PREFIX",
                lambda: store.delete_prefix("x/kv", timeout_ms=40),
            ),
        ]
        for rpc, call in calls:
            # Older Windows Python uses coarse ticks for monotonic().
            t0 = time.perf_counter()
            with pytest.raises(RuntimeError) as excinfo:
                call()
            elapsed = time.perf_counter() - t0
            message = _assert_non_timeout_error(excinfo, mentions=(rpc, "deadline"))
            assert "40" in message, message
            assert "in-progress" in message.lower(), message
            assert_store_lock_deadline(elapsed, 40)

        # A is still waiting for its gated response; its connection is intact.
        assert thread_a.is_alive()
        server.release_get.set()
        thread_a.join(2.0)
        assert not thread_a.is_alive()
        kind, value, elapsed = result_a["out"]
        assert kind == "ok" and value == b"gated-payload", result_a["out"]
        assert elapsed < 3.0, elapsed

        # B's lock-wait expiries never poisoned A's connection.
        assert store.check(["gated/kv"], timeout_ms=500) is True
        store.set_bytes("x/kv", b"ok", timeout_ms=500)
        assert store.get_bytes("x/kv", timeout_ms=500) == b"ok"


@pytest.mark.parametrize("via_wait", [False, True])
def test_check_batch_write_timeout_discards_partial_frame(via_wait):
    with _wire_pair() as (server, store):
        store.set_bytes("ready", b"yes")
        assert store.check(["ready"])
        server.stall_check_once = True
        # Each key exceeds SendBuffer's watermark. The server stops reading
        # after the command byte so appendString must flush into a full socket.
        batch = ["x" * 4096] * 4096
        if via_wait:
            with pytest.raises(RuntimeError, match="timed out"):
                store.wait(batch, timedelta(milliseconds=100))
            # wait reconnects after a poll timeout.
        else:
            with pytest.raises(RuntimeError, match="CHECK"):
                store.check(batch, timeout_ms=100)
            # Direct CHECK fails closed until explicit recovery.
            with pytest.raises(RuntimeError, match="connection is unavailable"):
                store.check(["ready"], timeout_ms=500)
            assert store.get_recovered("ready", timeout_ms=2000) == b"yes"
        assert store.check(["ready"], timeout_ms=1000)
        assert not store.check(["missing"], timeout_ms=1000)


def test_slow_write_with_timeout_fails_bounded_and_drops_connection():
    """A server that stops reading the SET payload leaves the client's large
    frame unsent; set_bytes(timeout_ms=5) must fail near 5 ms with a
    non-timeout deadline error and drop the (possibly partial) connection so
    later RPCs raise 'connection is unavailable'."""
    with _wire_pair() as (server, store):
        server.stall_set_payload_once = True
        payload = b"x" * (64 * 1024 * 1024)

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.set_bytes("big/kv", payload, timeout_ms=5)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(excinfo, mentions=("SET", "deadline"))
        assert "5" in message, message
        assert elapsed < 1.5, elapsed

        # The send expired mid-frame: the dirty connection is dropped.
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("anything/kv", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()
        assert "timed out" not in str(excinfo.value).lower()


def test_compare_set_default_timeout_uses_min_store_timeout_and_is_bounded():
    """Omitted timeout_ms for compare_set is not unbounded: it uses
    min(store timeout, 1000 ms). Here the store timeout is 250 ms and the
    server stalls the response; the call fails near 250 ms."""
    with _wire_pair(timeout=0.25) as (server, store):
        server.data[b"/race/kv"] = b"OPEN"
        server.gate_compare_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.compare_set("race/kv", b"OPEN", b"COMMIT")
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("COMPARE_SET", "deadline")
        )
        assert "250" in message, message
        assert 0.15 <= elapsed < 1.0, elapsed
        assert server.compare_started.is_set()
        assert server.data[b"/race/kv"] == b"COMMIT"

        server.release_compare.set()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("race/kv", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()


def test_delete_key_default_and_explicit_timeout_are_bounded():
    """delete_key: omitted timeout uses min(store timeout, 1000 ms); an
    explicit timeout_ms shares the same total-deadline contract."""
    # Default bound: store timeout 250 ms, gated response.
    with _wire_pair(timeout=0.25) as (server, store):
        server.data[b"/gone/kv"] = b"value"
        server.gate_delete_key_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_key("gone/kv")
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("DELETE_KEY", "deadline")
        )
        assert "250" in message, message
        assert 0.15 <= elapsed < 1.0, elapsed
        assert server.delete_key_started.is_set()
        assert b"/gone/kv" not in server.data
        server.release_delete_key.set()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("gone/kv", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()

        # A fresh store on the same (now ungated) server sees the deletion.
        store2 = _raw_store(server.port, is_server=False, num_workers=1, timeout=5.0)
        try:
            assert store2.delete_key("gone/kv", timeout_ms=500) is False
        finally:
            store2 = None
            gc.collect()

    # Explicit timeout: store timeout 5 s, gated response, timeout_ms=80.
    with _wire_pair(timeout=5.0) as (server, store):
        server.data[b"/gone/kv"] = b"value"
        server.gate_delete_key_once = True
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_key("gone/kv", timedelta(milliseconds=80))
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("DELETE_KEY", "deadline")
        )
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.5, elapsed
        server.release_delete_key.set()


def test_delete_prefix_default_and_explicit_timeout_are_bounded():
    """delete_prefix follows the same bounded total-deadline contract (default
    min(store timeout, 1000 ms); explicit timeout_ms/timedelta)."""
    prefix = b"/xoscar/n/kv/attempt"

    with _wire_pair(timeout=0.25) as (server, store):
        server.data[prefix + b"/a"] = b"1"
        server.data[prefix + b"/b"] = b"2"
        server.gate_delete_prefix_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_prefix("xoscar/n/kv/attempt")
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("DELETE_PREFIX", "deadline")
        )
        assert "250" in message, message
        assert 0.15 <= elapsed < 1.0, elapsed
        assert server.delete_prefix_started.is_set()
        assert prefix + b"/a" not in server.data
        assert prefix + b"/b" not in server.data
        server.release_delete_prefix.set()
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("xoscar/n/kv/attempt/a", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()

    with _wire_pair(timeout=5.0) as (server, store):
        server.data[prefix + b"/a"] = b"1"
        server.gate_delete_prefix_once = True
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_prefix("xoscar/n/kv/attempt", timedelta(milliseconds=80))
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("DELETE_PREFIX", "deadline")
        )
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.5, elapsed
        server.release_delete_prefix.set()


def test_set_bytes_default_timeout_uses_min_store_timeout_and_is_bounded():
    """Omitted timeout_ms for set_bytes is bounded by min(store timeout,
    1000 ms) too (here 250 ms): while another thread holds the connection in
    a gated GET, set_bytes with no timeout fails near 250 ms with a lock-wait
    deadline error, without touching the other thread's connection."""
    with _wire_pair(timeout=0.25) as (server, store):
        server.data[b"/gated/kv"] = b"gated-payload"
        server.gate_get_once = True
        result_a = {}

        def getter():
            t0 = time.monotonic()
            try:
                result_a["out"] = (
                    "ok",
                    store.get_bytes("gated/kv", timeout_ms=1000),
                    time.monotonic() - t0,
                )
            except BaseException as e:  # noqa: BLE001
                result_a["out"] = (
                    type(e).__name__,
                    str(e),
                    time.monotonic() - t0,
                )

        thread_a = threading.Thread(target=getter, daemon=True)
        thread_a.start()
        assert server.get_started.wait(3.0), "gated GET never started"
        assert thread_a.is_alive()

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.set_bytes("blocked/kv", b"y")
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(excinfo, mentions=("SET", "deadline"))
        assert "250" in message, message
        assert "in-progress" in message.lower(), message
        assert 0.15 <= elapsed < 1.0, elapsed

        # A's connection was not touched and its gated GET still succeeds.
        server.release_get.set()
        thread_a.join(2.0)
        assert not thread_a.is_alive()
        assert result_a["out"][0] == "ok", result_a["out"]
        assert result_a["out"][1] == b"gated-payload"
        assert store.check(["gated/kv"], timeout_ms=500) is True


def test_new_write_binding_signatures_accept_timeout_forms(unused_tcp_port):
    """Binding surface: set/set_bytes/compare_set/delete_key/delete_prefix
    accept numeric ms or datetime.timedelta (and keyword timeout_ms); output
    types stay None/bytes/bool/int; a bad timeout type is a TypeError."""
    with _real_store_pair(unused_tcp_port) as (server, _client):
        store = None
        try:
            store = _raw_store(
                unused_tcp_port, is_server=False, num_workers=1, timeout=5.0
            )
            assert store.set_bytes("k/kv", b"v", timeout_ms=500) is None
            assert store.set_bytes("k/kv", b"w", timedelta(milliseconds=500)) is None
            assert store.get_bytes("k/kv") == b"w"
            assert store.compare_set("k/kv", b"w", b"z", timeout_ms=500.0) == b"z"
            assert (
                store.compare_set("k/kv", b"z", b"q", timedelta(milliseconds=500))
                == b"q"
            )
            assert store.delete_key("k/kv", timeout_ms=500) is True
            assert store.delete_key("k/kv", timedelta(milliseconds=500)) is False
            assert store.delete_prefix("no/such/kv", timeout_ms=500) == 0
            assert store.delete_prefix("no/such/kv", timedelta(milliseconds=500)) == 0
            assert store.set("legacy/kv", list("abc"), timeout_ms=500) is None
            assert store.get("legacy/kv") == list("abc")
            assert store.delete_key("legacy/kv", timeout_ms=500) is True

            for bad in (
                lambda: store.set_bytes("k", b"v", timeout_ms="nope"),
                lambda: store.compare_set("k", b"", b"v", timeout_ms="nope"),
                lambda: store.delete_key("k", timeout_ms="nope"),
                lambda: store.delete_prefix("k", timeout_ms="nope"),
                lambda: store.get_recovered("k", timeout_ms="nope"),
            ):
                with pytest.raises(TypeError):
                    bad()
        finally:
            store = None
            gc.collect()


# ---------------------------------------------------------------------------
# delete_prefix and bounded control-record retention
# ---------------------------------------------------------------------------


def test_delete_prefix_real_tcpstore_removes_attempt_tree_and_gloo_keys(
    unused_tcp_port,
):
    """Real C++ daemon: delete_prefix removes every key under the attempt
    prefix, including Gloo rendezvous internal keys written through a
    PrefixStore, while leaving a sibling prefix ('.../fp2') and unrelated keys
    intact. Returns the count; a second call returns 0."""
    base = "xoscar/nonce-cleanup/attempt/gloo/fp0123456789abcdef"
    with _real_store_pair(unused_tcp_port) as (server, _client):
        server.set_bytes(base + "/meta", b"meta")
        server.set_bytes(base + "/decision", b"decision")
        server.set_bytes(base + "/current_token", b"token")
        server.set_bytes(base + "/join/1", b"req-1")

        # Gloo rendezvous internal keys are written via a PrefixStore under the
        # attempt prefix; they are ordinary daemon data keys.
        gloo_prefix = base + "/gloo"
        gloo_store = xp.rendezvous.PrefixStore(gloo_prefix, server)
        gloo_store.set("rank0/addr", list("addr-zero"))
        gloo_store.set("rank1/addr", list("addr-one"))
        assert server.get_bytes(gloo_prefix + "/rank0/addr") == b"addr-zero"

        # Prefix boundary and unrelated keys must survive. (Changing a char
        # BEFORE the end of `base` gives a sibling that is not a prefix match.)
        sibling = base[:-2] + "q" + base[-1]
        assert not sibling.startswith(base)
        server.set_bytes(sibling + "/meta", b"keep-sibling")
        server.set_bytes("other/root", b"keep-other")

        removed = server.delete_prefix(base, timeout_ms=1000)
        assert isinstance(removed, int) and not isinstance(removed, bool)
        assert removed == 6, removed
        assert (
            server.check(
                [
                    base + "/meta",
                    base + "/decision",
                    base + "/current_token",
                    base + "/join/1",
                    gloo_prefix + "/rank0/addr",
                    gloo_prefix + "/rank1/addr",
                ]
            )
            is False
        )
        assert server.get_bytes(sibling + "/meta") == b"keep-sibling"
        assert server.get_bytes("other/root") == b"keep-other"

        # Idempotent: nothing left to delete.
        assert server.delete_prefix(base, timeout_ms=500) == 0
        assert server.delete_prefix(base, timeout_ms=timedelta(milliseconds=500)) == 0
        # Prefix that matches a key exactly is removed too.
        server.set_bytes("exact-prefix", b"x")
        assert server.delete_prefix("exact-prefix", timeout_ms=500) == 1
        assert server.check(["exact-prefix"]) is False


def test_delete_prefix_stalled_response_is_bounded_and_never_reads_late_reply():
    """A gated DELETE_PREFIX response: the server has already erased the keys,
    the client's total deadline expires, the dirty connection is dropped, and
    the late count reply is never consumed. A fresh store can prune again."""
    with _wire_pair() as (server, store):
        prefix = b"/xoscar/n/kv/attempt/gloo/fp"
        server.data[prefix + b"/a"] = b"1"
        server.data[prefix + b"/b"] = b"2"
        sibling = prefix[:-2] + b"q/keep"  # .../fq/keep: not a prefix match
        server.data[sibling] = b"3"
        server.gate_delete_prefix_once = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_prefix("xoscar/n/kv/attempt/gloo/fp", timeout_ms=80)
        elapsed = time.monotonic() - t0
        message = _assert_non_timeout_error(
            excinfo, mentions=("DELETE_PREFIX", "deadline")
        )
        assert "80" in message, message
        assert 0.05 <= elapsed < 0.5, elapsed
        assert server.delete_prefix_started.is_set()
        assert prefix + b"/a" not in server.data
        assert prefix + b"/b" not in server.data
        assert sibling in server.data

        server.release_delete_prefix.set()
        time.sleep(0.05)
        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes(sibling[1:].decode(), timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()

        store2 = _raw_store(server.port, is_server=False, num_workers=1, timeout=5.0)
        try:
            assert (
                store2.delete_prefix("xoscar/n/kv/attempt/gloo/fp", timeout_ms=500) == 0
            )
            assert store2.get_bytes(sibling[1:].decode(), timeout_ms=500) == b"3"
        finally:
            store2 = None
            gc.collect()


def test_delete_prefix_unsupported_server_is_non_timeout():
    """A legacy custom server that does not know DELETE_PREFIX (opcode 12)
    closes the connection; the client reports a non-timeout RuntimeError and
    leaves the store unusable. No keys are removed by such a server."""
    with _wire_pair() as (server, store):
        server.data[b"/xoscar/n/kv/attempt/a"] = b"1"
        server.unsupported_delete_prefix = True

        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as excinfo:
            store.delete_prefix("xoscar/n/kv/attempt", timeout_ms=500)
        elapsed = time.monotonic() - t0
        _assert_non_timeout_error(excinfo, mentions=("DELETE_PREFIX",))
        assert elapsed < 0.5, elapsed
        assert server.data[b"/xoscar/n/kv/attempt/a"] == b"1"

        with pytest.raises(RuntimeError) as excinfo:
            store.get_bytes("xoscar/n/kv/attempt/a", timeout_ms=200)
        assert "unavailable" in str(excinfo.value).lower()
