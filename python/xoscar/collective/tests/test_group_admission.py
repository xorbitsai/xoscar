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
"""Regression tests for group admission and control-store recovery."""

import contextlib
import time

import pytest

from .test_group_concurrency import _run_capture
from .test_nccl_mock import make_cluster
from .test_session_coordination import _wire_cluster, _WireStoreServer


def _start(ranks):
    return _run_capture(
        [lambda env=env: env.session.create_default_group() for env in ranks],
        timeout=10.0,
    )


def _close(ranks):
    for env in ranks:
        with contextlib.suppress(Exception):
            env.session.close(timeout=1.0)


class _FilteredClient:
    """Keep the native transport, filtering one attempt operation only."""

    def __init__(self, client, fault):
        self.client = client
        self.fault = fault
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _filter_read(self, key):
        if self.fault == "execute" and key.endswith("/execute"):
            self.hits += 1
            raise OSError("one member cannot see execute")

    def get_bytes(self, key, timeout_ms=None):
        self._filter_read(key)
        return self.client.get_bytes(key, timeout_ms)

    def get_recovered(self, key, timeout_ms=None):
        self._filter_read(key)
        return self.client.get_recovered(key, timeout_ms)

    def set_bytes(self, key, value, timeout_ms=None):
        if self.fault == "release" and key.endswith("/release"):
            self.hits += 1
            return
        if self.fault == "ack" and key.endswith("/ack/2"):
            self.hits += 1
            return
        return self.client.set_bytes(key, value, timeout_ms)

    def check(self, keys, timeout_ms=None):
        if self.fault == "coordinator" and any(k.endswith("/ack/2") for k in keys):
            self.hits += 1
            return False
        return self.client.check(keys, timeout_ms)


@pytest.mark.parametrize("fault", ["execute", "ack", "coordinator", "release", None])
def test_three_members_wait_for_every_ack(fault):
    server = _WireStoreServer()
    ranks = []
    try:
        ranks = _wire_cluster(server, count=3, timeout=0.4)
        session = ranks[0 if fault in ("coordinator", "release") else 2].session
        client = _FilteredClient(session.store, fault)
        session._store = client
        results = _start(ranks)
        inits = [len(r.recorder.of("nccl_init")) for r in ranks]
        if fault:
            assert client.hits
            assert inits == [0, 0, 0], results
            assert all(r[0] == "err" for r in results)
            assert all(env.session._control_failure for env in ranks)
        else:
            assert inits == [1, 1, 1], results
            assert len({r[1].adapter.comm_id for r in results}) == 1
    finally:
        _close(ranks)
        server.close()


@pytest.mark.parametrize("applied", [False, True])
def test_prepare_abort_lost_response(applied):
    ranks, _ = make_cluster(2, timeout=1.5)
    store = ranks[0].session.store
    original = store.compare_set
    calls = []

    def lose_first(key, old, new, timeout_ms=None):
        calls.append(key)
        if len(calls) == 1:
            if applied:
                original(key, old, new, timeout_ms)
            raise OSError("lost abort response")
        return original(key, old, new, timeout_ms)

    def fail():
        raise RuntimeError("prepare failed")

    store.compare_set = lose_first
    ranks[0].nccl.get_unique_id = fail
    try:
        start = time.monotonic()
        results = _start(ranks)
        assert time.monotonic() - start < 1.2
        assert all(r[0] == "err" and "prepare failed" in r[2] for r in results)
        assert len(calls) == (1 if applied else 2)
        assert not any(r.session._control_failure for r in ranks)
        assert not any(r.recorder.of("nccl_init") for r in ranks)
    finally:
        _close(ranks)


@pytest.mark.parametrize("same_session", [True, False])
def test_cleanup_failure_checks_session_identity(same_session):
    server = _WireStoreServer()
    ranks = []
    try:
        ranks = _wire_cluster(server, count=2, timeout=1.0)
        assert all(r[0] == "ok" for r in _start(ranks))
        for env in ranks:
            env.session.drop("default")
        session = ranks[0].session
        client = _FilteredClient(session.store, None)

        def fail_delete(prefix, timeout_ms=None):
            client.hits += 1
            # A timed-out explicit GET discards the real client connection.
            client.client.get_bytes("absent", 5)
            raise OSError("cleanup disconnected")

        client.delete_prefix = fail_delete
        session._store = client
        if not same_session:
            client.get_recovered = lambda key, timeout_ms=None: b"different-job"
            results = _start(ranks)
            assert client.hits
            assert results[0][0] == "err"
            assert "unexpected session nonce" in session._control_failure
            assert session.closed
            return
        assert all(r[0] == "ok" for r in _start(ranks))
        assert client.hits
        assert session.store.get_bytes("xoscar/session/nonce") == session.nonce.encode()
        for env in ranks:
            env.session.drop("default")
        assert all(r[0] == "ok" for r in _start(ranks))
    finally:
        _close(ranks)
        server.close()
