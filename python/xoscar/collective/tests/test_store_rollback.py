# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Regression tests for failed group and callback channel cleanup."""

import multiprocessing
import socket
import struct
import sys
import time
from types import SimpleNamespace

import pytest

from ..session import CollectiveSession
from .test_tcp_store_recovery import _wire_pair


def test_failed_build_traceback_does_not_keep_listener_alive():
    addresses = []

    def build(*args):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        addresses.append(listener.getsockname())
        raise TimeoutError("missing rank")

    fake = SimpleNamespace(_build_group=build, _abort_build=lambda *args: None)
    with pytest.raises(TimeoutError, match="missing rank") as failure:
        CollectiveSession._build_and_finish(
            fake, "default", (0, 1), 0, None, 0, "create_default_group"
        )
    # Keep the exception alive, just like an actor Future held by a caller.
    with socket.socket() as retry:
        retry.bind(addresses[0])
    assert failure.value.args == ("missing rank",)


def _reset_callback_peer():
    with _wire_pair() as (server, store):
        deadline = time.monotonic() + 5
        while len(server.conns) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        # First connection is the normal RPC channel. The second handles
        # watch registrations. Reset just that connection, keeping RPC alive.
        callback = server.conns[1]
        layout = "HH" if sys.platform == "win32" else "ii"
        callback.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(layout, 1, 0)
        )
        callback.close()
        # The server's recv has a 200 ms timeout and may still own the fd.
        time.sleep(0.5)
        server.data[b"/alive"] = b"yes"
        assert store.get_bytes("alive", timeout_ms=3000) == b"yes"


def test_callback_reset_cannot_abort_interpreter():
    # Contain a native abort so the rest of the suite can still report.
    child = multiprocessing.get_context("spawn").Process(target=_reset_callback_peer)
    child.start()
    try:
        child.join(30)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        child.close()
