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
"""CPU-only mock/contract tests for the NCCL unified data path and lifecycle.

These tests run **without CuPy or NCCL** (native Windows, CPU-only Linux):
a fake CuPy module + recording communicator adapter + in-memory host store are
injected, and real C++ TCPStore subprocesses cover the store/ID exchange
protocol.  No test in this file is skipped when CuPy is absent.

Covered: T05 (session nonce, store keys, ID codec, group identity, peers,
generation, missing-member timeout, default/subgroup IDs), T06 (single-call
broadcast, no compare/copy), T09 (scatter list/block pointers, no concatenate,
non-root recv only), T10 (all 8 ops through the same adapter path for default
and subgroups), T12 (stream resolution/device context/lifecycle), T13 (equal
counts for NCCL reduce_scatter), T14 (alltoall pointers/native-vs-grouped/
group exception safety), T15 (close/destroy/failure/reuse), NCCL parts of
T04/T17d, and NCCL allreduce algorithm behaviour (T07).
"""
from __future__ import annotations

import datetime
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pytest

from .. import utils as collective_utils
from ..backend import nccl_backend
from ..backend.nccl_backend import (
    NCCLCommunicatorAdapter,
    decode_nccl_id,
    encode_nccl_id,
)
from ..common import AllReduceAlgorithm, CollectiveReduceOp
from ..process_group import NCCL_ALLTOALL_MODE_ENV_KEY, ProcessGroupNCCL
from ..session import (
    CollectiveSession,
    StoreTimeoutError,
    group_name_for,
    member_fingerprint,
)
from ._nccl_mock import (
    FakeCupyArray,
    FakeStore,
    NativeBytesFakeStore,
    Recorder,
    RecordingStore,
    default_uid,
    free_tcp_port,
    make_adapter_factory,
    make_fake_cupy,
    make_fake_nccl,
)

DTYPES = [
    np.int8,
    np.uint8,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
]
DTYPE_IDS = {
    np.int8: 0,
    np.uint8: 1,
    np.int32: 2,
    np.uint32: 3,
    np.int64: 4,
    np.uint64: 5,
    np.float16: 6,
    np.float32: 7,
    np.float64: 8,
}
OP_IDS = {
    CollectiveReduceOp.SUM: 0,
    CollectiveReduceOp.PRODUCT: 1,
    CollectiveReduceOp.MAX: 2,
    CollectiveReduceOp.MIN: 3,
}


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
class MockRank:
    """One logical rank with fake CuPy, fake NCCL and a session on a fake store."""

    def __init__(self, rank, world, store, *, device_id=0, timeout=5.0):
        self.rank = rank
        self.world = world
        self.store = store
        self.device_id = device_id
        self.recorder = Recorder()  # aux CUDA / nccl module calls
        self.cupy = make_fake_cupy(self.recorder, device_id=device_id)
        self.nccl = make_fake_nccl(self.recorder, seed=rank + 1)
        self.cupy.cuda.nccl = self.nccl
        self.session = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=1,
            rank=rank,
            world_size=world,
            backend="nccl",
            device_id=device_id,
            timeout=timeout,
            store=store,
            cupy_module=self.cupy,
        )
        self.pg_entries = []

    def pg(
        self,
        *,
        group_name="default",
        global_ranks=None,
        group_rank=None,
        generation=0,
        **adapter_opts,
    ):
        """Create a ProcessGroupNCCL with a fresh RecordingAdapter."""
        global_ranks = (
            tuple(global_ranks)
            if global_ranks is not None
            else tuple(range(self.world))
        )
        if group_rank is None:
            group_rank = global_ranks.index(self.rank)
        adapter_recorder = Recorder()
        factory = make_adapter_factory(adapter_recorder, **adapter_opts)
        pg = ProcessGroupNCCL(
            "127.0.0.1",
            group_rank,
            self.device_id,
            len(global_ranks),
            group_name=group_name,
            session=self.session,
            global_ranks=global_ranks,
            generation=generation,
            cupy_module=self.cupy,
            adapter_factory=factory,
        )
        adapter = factory.adapters[-1]
        self.pg_entries.append((pg, adapter, adapter_recorder))
        return pg, adapter, adapter_recorder

    def arr(self, shape, dtype=np.float32, *, ptr, device_id=None, **kwargs):
        return FakeCupyArray(
            shape,
            dtype,
            ptr=ptr,
            device_id=self.device_id if device_id is None else device_id,
            **kwargs,
        )


def make_cluster(count, *, timeout=5.0):
    # Each rank gets its own recording proxy over the shared in-memory store so
    # that key set/get/wait attribution is per-rank (like the real subprocess
    # tests with RecordingStore around TCPStore).
    store = FakeStore()
    return [
        MockRank(r, count, RecordingStore(store), timeout=timeout) for r in range(count)
    ], store


def session_default(monkeypatch, ranks):
    """Create default groups through the session for all MockRanks (in rank order)."""
    # F05: group creation now has a blocking readiness handshake (rank 0 waits
    # for every member's ack before `go`), so members must be created
    # concurrently like real processes rather than one after another.
    ordered = sorted(ranks, key=lambda e: e.rank)
    results = _run_concurrent(
        [lambda env=env: env.session.create_default_group() for env in ordered]
    )
    if monkeypatch is not None and ordered:
        monkeypatch.setattr(nccl_backend, "cupy", ordered[0].cupy)
    return {env.rank: res for env, res in zip(ordered, results)}


def session_subgroup(monkeypatch, ranks, member_ranks):
    """Call session.create_subgroup on every rank in ascending order."""
    ordered = sorted(ranks, key=lambda e: e.rank)
    results = _run_concurrent(
        [lambda env=env: env.session.create_subgroup(member_ranks) for env in ordered]
    )
    if monkeypatch is not None and ordered:
        monkeypatch.setattr(nccl_backend, "cupy", ordered[0].cupy)
    return {env.rank: res for env, res in zip(ordered, results)}


def _run_concurrent(functions, timeout=30.0):
    """Run thunks on threads and return results in order (real processes are
    concurrent; the F05 readiness protocol requires members to run together)."""
    results = [None] * len(functions)
    errors = []

    def runner(index, fn):
        try:
            results[index] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append((index, exc, traceback.format_exc()))

    threads = [
        threading.Thread(target=runner, args=(i, fn), daemon=True)
        for i, fn in enumerate(functions)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    alive = [i for i, t in enumerate(threads) if t.is_alive()]
    if alive:
        raise AssertionError(
            f"mock group creation threads did not finish within {timeout}s: {alive}"
        )
    if errors:
        index, exc, tb = errors[0]
        raise AssertionError(
            f"mock group creation failed at index {index}:\n{tb}"
        ) from exc
    return results


def make_pgs(ranks, **adapter_opts):
    """Create one mock PG per rank concurrently; returns [(pg, adapter, rec), ...]."""
    return _run_concurrent([lambda env=env: env.pg(**adapter_opts) for env in ranks])


def adapter_kinds(recorder):
    return [e["kind"] for e in recorder.events]


def _collapse_runs(kinds):
    out = []
    for kind in kinds:
        if not out or out[-1] != kind:
            out.append(kind)
    return out


def nccl_events(recorder, name):
    return [e for e in recorder.events if e["kind"] == f"nccl.{name}"]


# ---------------------------------------------------------------------------
# T05 — unique-ID codec
# ---------------------------------------------------------------------------
def test_nccl_id_codec_roundtrip_negative_and_zero_bytes():
    raw = bytes([0, 1, 2, 127, 128, 129, 200, 254, 255] + [0] * 119)
    assert len(raw) == 128
    assert encode_nccl_id(raw) == raw

    decoded = decode_nccl_id(raw)
    assert len(decoded) == 128
    assert decoded[:9] == (0, 1, 2, 127, -128, -127, -56, -2, -1)
    assert all(-128 <= value <= 127 for value in decoded)
    assert encode_nccl_id(decoded) == raw

    # bytearray / memoryview and unsigned int lists are accepted
    assert encode_nccl_id(bytearray(raw)) == raw
    assert encode_nccl_id(memoryview(raw)) == raw
    assert decode_nccl_id(list(raw)) == decoded

    # signed-int tuple representation (CuPy < 14 input style) round-trips
    signed = tuple(b - 256 if b >= 128 else b for b in raw)
    assert decode_nccl_id(encode_nccl_id(signed)) == signed

    # A realistic zero-padded NCCL UID (as produced by CuPy 14.3) survives
    uid = default_uid(7)
    assert len(uid) == 128 and 0 in uid and any(b >= 128 for b in uid)
    assert decode_nccl_id(encode_nccl_id(uid)) == tuple(
        b - 256 if b >= 128 else b for b in uid
    )


@pytest.mark.parametrize(
    "bad,exc",
    [
        (b"", ValueError),
        (b"\x00" * 127, ValueError),
        (b"\x00" * 129, ValueError),
        (
            tuple(range(128)),
            ValueError,
        ),  # 0..127 is 128 entries actually valid -> see below
    ],
)
def test_nccl_id_codec_rejects_bad_lengths(bad, exc):
    if bad == tuple(range(128)):
        # 0..127 is a valid 128-element signed list; make it invalid instead
        bad = tuple(range(129))
    with pytest.raises(exc):
        encode_nccl_id(bad)


def test_nccl_id_codec_rejects_bad_types_and_ranges():
    with pytest.raises(TypeError):
        encode_nccl_id("a" * 128)  # str is not a raw byte payload
    with pytest.raises(TypeError):
        encode_nccl_id(bytes(128) + 1)  # non-iterable
    with pytest.raises(TypeError):
        encode_nccl_id([1.0] * 128)
    with pytest.raises(TypeError):
        encode_nccl_id([True] * 128)
    with pytest.raises(ValueError):
        encode_nccl_id([256] * 128)
    with pytest.raises(ValueError):
        encode_nccl_id([-129] * 128)
    with pytest.raises(ValueError):
        decode_nccl_id(b"\x00" * 64)


# ---------------------------------------------------------------------------
# T05/T10 — NCCLCommunicatorAdapter (fake NCCL module, real adapter code)
# ---------------------------------------------------------------------------
def test_adapter_uses_bytes_id_and_lazy_dtype_op_mapping():
    rec = Recorder()
    fake_cupy = make_fake_cupy(rec)
    fake_nccl = make_fake_nccl(rec, uid_text="bytes")
    raw = default_uid(5)
    adapter = NCCLCommunicatorAdapter(
        size=2, rank=1, comm_id=raw, cupy_module=fake_cupy, nccl_module=fake_nccl
    )
    init = rec.of("nccl_init")
    assert len(init) == 1
    assert init[0]["ndev"] == 2
    assert init[0]["rank"] == 1
    assert init[0]["comm_id"] == raw  # CuPy >= 14 form: bytes, not a placeholder tuple

    caps = adapter.capabilities()
    assert caps["native_alltoall"] is False
    assert caps["group"] is True
    assert caps["abort"] is True
    assert caps["destroy"] is True
    assert caps["nccl_version"] == 23207

    # laziness: no dtype/op mapping exists until the first call
    assert adapter._dtype_map is None and adapter._op_map is None
    for dtype, expected in DTYPE_IDS.items():
        adapter.all_reduce(0x10, 0x20, 7, np.dtype(dtype), CollectiveReduceOp.SUM, 0x30)
        call = rec.of("nccl.allReduce")[-1]
        assert call["args"] == (0x10, 0x20, 7, expected, 0, 0x30), dtype
    for op, expected in OP_IDS.items():
        adapter.reduce(0x10, 0x20, 3, np.dtype(np.int32), op, 0, 0x30)
        call = rec.of("nccl.reduce")[-1]
        assert call["args"] == (0x10, 0x20, 3, 2, expected, 0, 0x30), op
    assert adapter._dtype_map is not None and adapter._op_map is not None

    # call shapes for the remaining raw-pointer bindings
    adapter.broadcast(0x1, 0x2, 4, np.float32, 1, 0x9)
    assert rec.of("nccl.broadcast")[-1]["args"] == (0x1, 0x2, 4, 7, 1, 0x9)
    adapter.all_gather(0x1, 0x2, 4, np.float32, 0x9)
    assert rec.of("nccl.allGather")[-1]["args"] == (0x1, 0x2, 4, 7, 0x9)
    adapter.reduce_scatter(0x1, 0x2, 4, np.float32, CollectiveReduceOp.PRODUCT, 0x9)
    assert rec.of("nccl.reduceScatter")[-1]["args"] == (0x1, 0x2, 4, 7, 1, 0x9)
    adapter.send(0x1, 4, np.float32, 1, 0x9)
    assert rec.of("nccl.send")[-1]["args"] == (0x1, 4, 7, 1, 0x9)
    adapter.recv(0x1, 4, np.float32, 1, 0x9)
    assert rec.of("nccl.recv")[-1]["args"] == (0x1, 4, 7, 1, 0x9)

    before = len(rec.events)
    with pytest.raises(TypeError):
        adapter.all_reduce(0, 0, 1, np.complex64, CollectiveReduceOp.SUM, 0)
    with pytest.raises(NotImplementedError):
        adapter.all_reduce(0, 0, 1, np.float32, CollectiveReduceOp.BAND, 0)
    with pytest.raises(ValueError):
        adapter.all_reduce(0, 0, 1, np.float32, 99, 0)
    with pytest.raises(TypeError):
        adapter.all_reduce(0, 0, 1, np.float32, "sum", 0)
    assert len(rec.events) == before  # rejected before any native call


def test_adapter_accepts_legacy_tuple_id():
    rec = Recorder()
    fake_cupy = make_fake_cupy(rec)
    fake_nccl = make_fake_nccl(
        rec, uid_text="tuple", comm_doc="NcclCommunicator(int ndev, commId, int rank)"
    )
    raw = default_uid(3)
    adapter = NCCLCommunicatorAdapter(
        size=1, rank=0, comm_id=raw, cupy_module=fake_cupy, nccl_module=fake_nccl
    )
    init = rec.of("nccl_init")[0]
    assert isinstance(init["comm_id"], tuple)
    assert init["comm_id"] == decode_nccl_id(raw)
    assert encode_nccl_id(init["comm_id"]) == raw
    assert adapter.comm.comm_id == init["comm_id"]


def test_adapter_capabilities_native_alltoall_and_group_helpers():
    rec = Recorder()
    fake_cupy = make_fake_cupy(rec)
    fake_nccl = make_fake_nccl(rec, native_alltoall=True, group=False)
    adapter = NCCLCommunicatorAdapter(
        size=2,
        rank=0,
        comm_id=default_uid(1),
        cupy_module=fake_cupy,
        nccl_module=fake_nccl,
    )
    caps = adapter.capabilities()
    assert caps["native_alltoall"] is True
    assert caps["native_alltoall_method"] == "allToAll"
    assert caps["group"] is False
    assert adapter.supports_native_alltoall and adapter.supports_group is False
    adapter.all_to_all(0x11, 0x22, 5, np.int32, 0x33)
    assert rec.of("nccl.allToAll")[-1]["args"] == (0x11, 0x22, 5, 2, 0x33)
    with pytest.raises(NotImplementedError):
        adapter.group_start()

    rec2 = Recorder()
    fake2 = make_fake_nccl(rec2, native_alltoall=False, group=True)
    adapter2 = NCCLCommunicatorAdapter(
        size=2,
        rank=0,
        comm_id=default_uid(2),
        cupy_module=make_fake_cupy(rec2),
        nccl_module=fake2,
    )
    assert adapter2.supports_native_alltoall is False
    with pytest.raises(NotImplementedError):
        adapter2.all_to_all(0x11, 0x22, 5, np.int32, 0x33)
    adapter2.group_start()
    adapter2.group_end()
    assert [e["kind"] for e in rec2.events][-2:] == ["nccl.groupStart", "nccl.groupEnd"]


def test_adapter_close_abort_and_idempotence():
    rec = Recorder()
    adapter = NCCLCommunicatorAdapter(
        size=1,
        rank=0,
        comm_id=default_uid(1),
        cupy_module=make_fake_cupy(rec),
        nccl_module=make_fake_nccl(rec),
    )
    adapter.close()
    assert len(rec.of("nccl.destroy")) == 1
    adapter.close()
    assert len(rec.of("nccl.destroy")) == 1  # idempotent
    assert adapter.comm is None
    with pytest.raises(RuntimeError):
        adapter.all_reduce(0, 0, 1, np.float32, CollectiveReduceOp.SUM, 0)

    # destroy failure -> abort fallback, error reported, still closed
    rec2 = Recorder()
    fake_nccl2 = make_fake_nccl(rec2)

    class FailingComm(fake_nccl2.NcclCommunicator):
        def destroy(self):
            rec2.add("nccl.destroy_failed")
            raise RuntimeError("destroy boom")

        def abort(self):
            rec2.add("nccl.abort_fallback")

    fake_nccl2.NcclCommunicator = FailingComm
    adapter2 = NCCLCommunicatorAdapter(
        size=1,
        rank=0,
        comm_id=default_uid(2),
        cupy_module=make_fake_cupy(rec2),
        nccl_module=fake_nccl2,
    )
    with pytest.raises(RuntimeError, match="destroy boom"):
        adapter2.close()
    assert rec2.kinds()[-1] == "nccl.abort_fallback"
    assert adapter2.comm is None and adapter2.closed
    adapter2.close()  # idempotent after failure

    # destroy absent -> abort used directly
    rec3 = Recorder()
    fake_nccl3 = make_fake_nccl(rec3, destroy=False, abort=True)
    adapter3 = NCCLCommunicatorAdapter(
        size=1,
        rank=0,
        comm_id=default_uid(3),
        cupy_module=make_fake_cupy(rec3),
        nccl_module=fake_nccl3,
    )
    assert adapter3.supports_destroy is False and adapter3.supports_abort is True
    assert adapter3.abort() is True
    assert adapter3.abort() is False  # already aborted
    adapter3.close()
    assert len(rec3.of("nccl.abort")) == 1


# ---------------------------------------------------------------------------
# T05/T15 — session store shim, nonce, missing-member timeout
# ---------------------------------------------------------------------------
def test_session_store_shim_baseline_and_native_bytes():
    # baseline 08f5771 shim: set(list-of-1-char-str) / get -> 1-char strings
    store = FakeStore()
    s0 = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=1,
        rank=0,
        world_size=2,
        backend="nccl",
        device_id=0,
        timeout=2.0,
        store=store,
    )
    s1 = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=1,
        rank=1,
        world_size=2,
        backend="nccl",
        device_id=0,
        timeout=2.0,
        store=store,
    )
    assert s0.nonce and s1.nonce == s0.nonce
    assert len(s0.nonce) == 32
    assert store.data["xoscar/session/nonce"] == s0.nonce.encode("ascii")
    assert store.set_calls[0][0] == "xoscar/session/nonce"
    assert ("xoscar/session/nonce", 2.0) == (
        store.wait_calls[0][0][0],
        store.wait_calls[0][1],
    ) or store.wait_calls[0][0] == ["xoscar/session/nonce"]
    assert store.wait_calls and store.wait_calls[0][0] == ["xoscar/session/nonce"]

    # branch-A native bytes API is used when present
    native = NativeBytesFakeStore()
    n0 = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=1,
        rank=0,
        world_size=2,
        backend="nccl",
        device_id=0,
        timeout=2.0,
        store=native,
    )
    n1 = CollectiveSession(
        master_ip="127.0.0.1",
        master_port=1,
        rank=1,
        world_size=2,
        backend="nccl",
        device_id=0,
        timeout=2.0,
        store=native,
    )
    assert n0.nonce == n1.nonce
    assert [k for k, _ in native.native_set_calls] == ["xoscar/session/nonce"]
    assert native.native_get_calls == ["xoscar/session/nonce"]
    assert native.get_calls == []  # did not fall back to the 1-char-str codec


def test_session_missing_nonce_times_out_with_key_and_timeout():
    store = FakeStore()  # no nonce ever published
    start = time.monotonic()
    with pytest.raises(StoreTimeoutError) as excinfo:
        CollectiveSession(
            master_ip="127.0.0.1",
            master_port=1,
            rank=1,
            world_size=2,
            backend="nccl",
            device_id=0,
            timeout=0.25,
            store=store,
        )
    elapsed = time.monotonic() - start
    message = str(excinfo.value)
    assert "xoscar/session/nonce" in message
    assert "0.250s" in message or "0.25" in message
    assert elapsed < 2.0
    assert isinstance(excinfo.value, TimeoutError)
    assert isinstance(excinfo.value, RuntimeError)


# ---------------------------------------------------------------------------
# T05 — default & subgroup ID exchange over the host store
# ---------------------------------------------------------------------------
def test_default_group_id_exchange_and_store_keys():
    ranks, store = make_cluster(2)
    # Members must be created concurrently: F05's readiness handshake makes
    # group rank 0 wait for every other member's ack before publishing `go`.
    pg_map = session_default(None, ranks)
    for env in ranks:
        env.default = pg_map[env.rank]
    nonce = ranks[0].session.nonce
    assert ranks[1].session.nonce == nonce
    fp = member_fingerprint((0, 1))
    nonce_key = "xoscar/session/nonce"
    token_key = f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"
    prefix = f"xoscar/{nonce}/nccl/{fp}/t"
    id_keys = [
        k for k, _ in store.set_calls if k.startswith(prefix) and k.endswith("/nccl_id")
    ]
    assert len(id_keys) == 1
    id_key = id_keys[0]
    # token is a random 32-hex attempt identifier, not the old /g0/ generation.
    assert (
        id_key.startswith(prefix) and len(id_key.split("/t", 1)[1].split("/")[0]) == 32
    )

    assert store.set_calls[0][0] == nonce_key
    assert [k for k, _ in store.set_calls].count(id_key) == 1
    assert [k for k, _ in store.set_calls].count(nonce_key) == 1
    token = bytes(store.data[token_key]).decode("ascii")
    tprefix = f"xoscar/{nonce}/nccl/{fp}/t{token}/"
    assert id_key.startswith(tprefix)
    r0_keys = [k for k, _ in ranks[0].store.set_calls]
    r1_keys = [k for k, _ in ranks[1].store.set_calls]
    # Coordinator (global rank 0) publishes token, metadata, its own join
    # request, the NCCL ID and the single terminal commit decision.
    assert token_key in r0_keys
    assert tprefix + "meta" in r0_keys
    assert tprefix + "join/0" in r0_keys
    assert id_key in r0_keys
    assert tprefix + "decision" in r0_keys
    assert id_key not in r1_keys
    assert token_key not in r1_keys
    assert tprefix + "decision" not in r1_keys
    # Member publishes exactly its unique join request for this attempt.
    assert tprefix + "join/1" in r1_keys
    assert not any(k.endswith("/go") or "/ready/" in k for k in store.data)
    decision = __import__("json").loads(store.data[tprefix + "decision"].decode())
    assert decision["decision"] == "commit"
    assert set(decision["joins"]) == {"0", "1"}
    assert decision["joins"]["1"] == store.data[tprefix + "join/1"].decode()
    assert decision["joins"]["0"] == store.data[tprefix + "join/0"].decode()
    # Non-blocking existence checks are used (no timed wait on the attempt
    # protocol); bytes reads only for nonce/token/meta/decision/ID.
    assert ranks[0].store.get_calls  # reads member join request(s)
    assert nonce_key in ranks[1].store.get_calls
    assert token_key in ranks[1].store.get_calls
    assert tprefix + "meta" in ranks[1].store.get_calls
    assert id_key in ranks[1].store.get_calls
    assert tprefix + "decision" in ranks[1].store.get_calls
    assert any(tprefix + "join/1" in keys for keys in ranks[0].store.check_calls)
    assert any(token_key in keys for keys in ranks[1].store.check_calls)

    uid0 = ranks[0].default.adapter.comm_id
    uid1 = ranks[1].default.adapter.comm_id
    assert uid0 == uid1 and len(uid0) == 128
    assert store.data[id_key] == uid0
    # UID must come from nccl.get_unique_id(), not a fixed 0..127 placeholder
    assert uid0 != bytes(range(128))
    uid_events = [
        e for e in ranks[0].recorder.events if e["kind"] == "nccl.get_unique_id"
    ]
    assert len(uid_events) == 1 and uid_events[0]["uid"] == uid0
    assert not [
        e for e in ranks[1].recorder.events if e["kind"] == "nccl.get_unique_id"
    ]

    for env in ranks:
        pg = env.default
        adapter = pg.adapter
        assert pg.generation == 0
        assert pg.global_ranks == (0, 1)
        assert pg.rank == env.rank
        assert pg.global_rank == env.rank
        assert adapter.size == 2 and adapter.rank == env.rank
        assert adapter.comm.ndev == 2 and adapter.comm.rank == env.rank
        assert adapter.comm.comm_id == uid0

    # default group still works through the real adapter + fake communicator
    a = ranks[0].arr((4,), ptr=0x1000)
    b = ranks[0].arr((4,), ptr=0x2000)
    ranks[0].default.allreduce(a, b)
    calls = [e for e in ranks[0].recorder.events if e["kind"] == "nccl.allReduce"]
    assert calls and calls[-1]["args"] == (0x1000, 0x2000, 4, 7, 0, 0)
    for env in ranks:
        env.session.close()
    assert ranks[0].session.closed and ranks[0].session.store is None


def test_subgroup_nonprefix_identity_and_nonmembers(monkeypatch):
    ranks, store = make_cluster(3)
    pg_default = session_default(monkeypatch, ranks)
    nonce = ranks[0].session.nonce

    # [1, 2]: global 1 is group rank 0, global 2 is group rank 1; global 0 is a
    # non-member and must not touch subgroup keys.
    names_12 = session_subgroup(monkeypatch, ranks, [1, 2])
    name_12 = names_12[1]
    assert names_12[0] is None
    assert names_12[2] == name_12
    assert name_12 == group_name_for("nccl", (1, 2))
    fp_12 = member_fingerprint((1, 2))
    id_keys_12 = [
        k
        for k, _ in store.set_calls
        if k.startswith(f"xoscar/{nonce}/nccl/{fp_12}/t") and k.endswith("/nccl_id")
    ]
    assert len(id_keys_12) == 1
    key_12 = id_keys_12[0]
    assert [k for k, _ in store.set_calls].count(key_12) == 1
    prefix_12 = f"xoscar/{nonce}/nccl/{fp_12}"
    # rank 0 (non-member) never touched the subgroup's keys (checks, reads,
    # writes, waits); non-members do not participate in the attempt protocol.
    assert not any(prefix_12 in k for k in ranks[0].store.get_calls)
    assert all(
        prefix_12 not in keys for keys in ranks[0].store.check_calls for keys in keys
    )
    assert all(prefix_12 not in keys for keys, _ in ranks[0].store.wait_calls)
    assert not any(k.startswith(prefix_12) for k, _ in ranks[0].store.set_calls)
    # member rank 2 (group rank 1) reads the ID after the commit decision;
    # coordinator rank 1 writes the ID and never reads it back.
    assert key_12 in ranks[2].store.get_calls
    assert any(key_12 in keys for keys in ranks[2].store.check_calls)
    assert key_12 not in ranks[1].store.get_calls
    assert not any(key_12 in keys for keys in ranks[1].store.check_calls)

    pg1 = ranks[1].session.get(name_12)
    pg2 = ranks[2].session.get(name_12)
    assert isinstance(pg1, ProcessGroupNCCL) and isinstance(pg2, ProcessGroupNCCL)
    assert pg1.rank == 0 and pg1.global_rank == 1 and pg1.global_ranks == (1, 2)
    assert pg2.rank == 1 and pg2.global_rank == 2 and pg2.global_ranks == (1, 2)
    assert pg1.generation == 0 and pg2.generation == 0
    assert pg1.world_size == 2 and pg2.world_size == 2 and pg1.group_size == 2
    assert pg1.adapter.size == 2 and pg1.adapter.rank == 0
    assert pg2.adapter.size == 2 and pg2.adapter.rank == 1
    # communicator uses GROUP-local ranks (the baseline bug passed global/local
    # mixed peer ids); group rank 0 is global 1 here.
    assert pg1.adapter.comm.ndev == 2 and pg1.adapter.comm.rank == 0
    assert pg2.adapter.comm.ndev == 2 and pg2.adapter.comm.rank == 1
    assert pg1.adapter.comm_id == pg2.adapter.comm_id
    assert store.data[key_12] == pg1.adapter.comm_id
    # only global 1 (group rank 0 = the member with the smallest global rank)
    # called get_unique_id for this group
    assert pg1.adapter.comm_id != pg_default[0].adapter.comm_id
    assert pg1.adapter.comm_id != (pg_default[1].adapter.comm_id or b"")
    assert pg1.adapter.comm_id != pg_default[2].adapter.comm_id

    # Overlapping subgroup [0, 2]: global 0 -> group rank 0, global 2 -> group rank 1
    names_02 = session_subgroup(monkeypatch, ranks, [0, 2])
    name_02 = names_02[0]
    assert names_02[1] is None
    assert names_02[2] == name_02 and name_02 != name_12
    pg0_02 = ranks[0].session.get(name_02)
    pg2_02 = ranks[2].session.get(name_02)
    assert pg0_02.rank == 0 and pg2_02.rank == 1
    assert pg0_02.global_rank == 0 and pg2_02.global_rank == 2
    assert pg0_02.adapter.size == 2 and pg2_02.adapter.size == 2
    assert pg0_02.adapter.comm_id == pg2_02.adapter.comm_id
    assert pg0_02.adapter.comm_id not in (
        pg1.adapter.comm_id,
        pg2.adapter.comm_id,
        pg_default[0].adapter.comm_id,
    )
    fp_02 = member_fingerprint((0, 2))
    id_keys_02 = [
        k
        for k, _ in store.set_calls
        if k.startswith(f"xoscar/{nonce}/nccl/{fp_02}/t") and k.endswith("/nccl_id")
    ]
    assert len(id_keys_02) == 1
    key_02 = id_keys_02[0]
    assert store.data[key_02] == pg0_02.adapter.comm_id
    # global 1 is not a member of [0,2] and never touched its keys
    prefix_02 = f"xoscar/{nonce}/nccl/{fp_02}"
    assert all(prefix_02 not in keys for keys, _ in ranks[1].store.wait_calls)
    assert key_02 not in ranks[1].store.get_calls
    assert all(
        prefix_02 not in keys for keys in ranks[1].store.check_calls for keys in keys
    )
    assert not any(k.startswith(prefix_02) for k, _ in ranks[1].store.set_calls)

    # all ranks have separate communicators for default vs subgroup
    assert len({id(pg_default[0].adapter), id(pg0_02.adapter)}) == 2
    assert len({id(pg_default[2].adapter), id(pg2.adapter), id(pg2_02.adapter)}) == 3

    # non-members continue to use the default group; members use the subgroup
    default_arr = ranks[0].arr((4,), ptr=0x1000)
    default_arr2 = ranks[0].arr((4,), ptr=0x2000)
    pg_default[0].allreduce(default_arr, default_arr2)
    assert nccl_events(ranks[0].recorder, "allReduce")

    sub_send = ranks[2].arr((4,), ptr=0x5000)
    sub_recv = ranks[2].arr((4,), ptr=0x6000)
    pg2.allreduce(sub_send, sub_recv)
    sub_calls = nccl_events(ranks[2].recorder, "allReduce")
    assert sub_calls[-1]["args"] == (0x5000, 0x6000, 4, 7, 0, 0)
    # the subgroup call did not touch the default communicator
    assert len(nccl_events(ranks[2].recorder, "allReduce")) == len(sub_calls)

    # all-equal ranks through create_subgroup returns the default handle
    names_all = session_subgroup(monkeypatch, ranks, [0, 1, 2])
    assert names_all == {0: "default", 1: "default", 2: "default"}
    assert ranks[0].session.get("default") is pg_default[0]

    for env in ranks:
        env.session.close()


def test_failed_group_attempt_consumes_generation_and_retry_uses_new_uid():
    ranks, store = make_cluster(3)
    nonce = ranks[0].session.nonce
    name = group_name_for("nccl", (1, 2))
    fp = member_fingerprint((1, 2))
    prefix = f"xoscar/{nonce}/nccl/{fp}/t"
    token_key = f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"

    # Both members fail on their first NCCL communicator construction.  F05:
    # both must attempt concurrently so the readiness handshake completes
    # before the communicator is created.
    def make_flaky(env):
        orig = env.nccl.NcclCommunicator
        state = {"n": 0}

        class FlakyComm:
            __doc__ = "NcclCommunicator(int ndev, bytes commId, int rank)"

            def __init__(self, *args, **kwargs):
                state["n"] += 1
                if state["n"] == 1:
                    raise RuntimeError("fake NCCL init failure")
                self._impl = orig(*args, **kwargs)

            def __getattr__(self, item):
                return getattr(self._impl, item)

        env.nccl.NcclCommunicator = FlakyComm

    for env in (ranks[1], ranks[2]):
        make_flaky(env)

    def attempt(env):
        try:
            env.session.create_subgroup([1, 2])
            return ("ok", "")
        except BaseException as e:  # noqa: BLE001 - captured for assertions
            return ("error", f"{type(e).__name__}: {e}")

    first = _run_concurrent(
        [lambda env=env: attempt(env) for env in (ranks[1], ranks[2])]
    )
    assert all(kind == "error" for kind, _ in first), first
    assert all("failed to initialize the NCCL communicator" in msg for _, msg in first)
    # generation 0 was consumed and the failed group is not registered
    assert ranks[1].session.tracked_generation(name) == 1
    assert ranks[2].session.tracked_generation(name) == 1
    assert not ranks[1].session.has(name) and not ranks[2].session.has(name)

    # The failed attempt's keys are namespaced by its token and remain in the
    # store (stale): a retry must neither read nor reuse them.
    token_0 = bytes(store.data[token_key]).decode("ascii")
    id_keys_0 = [
        k for k in store.data if k.startswith(prefix) and k.endswith("/nccl_id")
    ]
    assert len(id_keys_0) == 1
    assert token_0 in id_keys_0[0]
    uid_0 = store.data[id_keys_0[0]]

    # Retry: both members attempt together; generation 1 is consumed and a new
    # attempt token / ID namespace is published (old keys are ignored).
    second = _run_concurrent(
        [
            lambda env=env: env.session.create_subgroup([1, 2])
            for env in (ranks[1], ranks[2])
        ]
    )
    assert second == [name, name]
    pg1 = ranks[1].session.get(name)
    pg2 = ranks[2].session.get(name)
    assert pg1.generation == 1 and pg2.generation == 1
    token_1 = bytes(store.data[token_key]).decode("ascii")
    assert token_1 != token_0
    id_keys_1 = [
        k
        for k in store.data
        if k.startswith(prefix) and k.endswith("/nccl_id") and token_1 in k
    ]
    assert len(id_keys_1) == 1
    assert store.data[id_keys_1[0]] == pg1.adapter.comm_id
    assert pg1.adapter.comm_id == pg2.adapter.comm_id
    assert pg1.adapter.comm_id != uid_0  # fresh unique ID, not the failed attempt's
    assert ranks[1].session.tracked_generation(name) == 2
    assert ranks[2].session.tracked_generation(name) == 2

    for env in ranks:
        env.session.close()


def test_import_works_with_cupy_present_but_nccl_missing(tmp_path):
    """T10: CuPy installed without a usable NCCL must not break import; error is clear."""
    stub = tmp_path / "cupy"
    stub.mkdir()
    (stub / "__init__.py").write_text(
        "class _Cuda:\n    pass\n\ncuda = _Cuda()\n", encoding="utf-8"
    )
    script = "\n".join(
        [
            "import xoscar.collective as c",
            "from xoscar.collective import common",
            "assert common.nccl_available() is False, 'NCCL reported available unexpectedly'",
            "import xoscar.collective.backend.nccl_backend as nb",
            "from types import SimpleNamespace",
            "fake = SimpleNamespace(cuda=SimpleNamespace())",
            "try:",
            "    nb._resolve_nccl_module(fake)",
            "except RuntimeError as e:",
            "    assert 'NCCL' in str(e), str(e)",
            "else:",
            "    raise AssertionError('expected RuntimeError for missing NCCL')",
            "# constructing an NCCL group must fail loudly with RuntimeError, not ImportError",
            "from xoscar.collective.process_group import ProcessGroup, ProcessGroupNCCL",
            "opts = ProcessGroup.Options()",
            "opts.master_ip = '127.0.0.1'",
            "opts.master_port = 0",
            "try:",
            "    ProcessGroupNCCL('127.0.0.1', 0, 0, 1, pg_options=opts).close()",
            "except RuntimeError as e:",
            "    assert 'NCCL' in str(e) or 'CuPy' in str(e) or 'cupy' in str(e), str(e)",
            "else:",
            "    raise AssertionError('expected RuntimeError when NCCL is unavailable')",
            "print('import-without-nccl-ok')",
        ]
    )
    env = os.environ.copy()
    python_root = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + python_root
    # Remove env vars that could make the child create a store before failing.
    for key in (
        "COLLECTIVE_MASTER_IP",
        "COLLECTIVE_MASTER_PORT",
        "COLLECTIVE_RANK_ADDRESS",
        "COLLECTIVE_TIMEOUT",
    ):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "import-without-nccl-ok" in proc.stdout


# ---------------------------------------------------------------------------
# T06/T10/T12/T13/T14 — unified NCCL data path (single rank recording)
# ---------------------------------------------------------------------------
def make_single(monkeypatch=None, **adapter_opts):
    ranks, store = make_cluster(1)
    env = ranks[0]
    pg, adapter, rec = env.pg(**adapter_opts)
    return env, pg, adapter, rec


def make_cluster_pg(world, target_rank, *, timeout=5.0, **adapter_opts):
    """Build the default PG for every member in rank order; return target rank's."""
    ranks, store = make_cluster(world, timeout=timeout)
    entries_list = make_pgs(ranks, **adapter_opts)
    entries = {r: entries_list[r] for r in range(world)}
    env = ranks[target_rank]
    pg, adapter, rec = entries[target_rank]
    return env, pg, adapter, rec, ranks, entries


@pytest.mark.parametrize("dtype", DTYPES)
def test_all_nine_dtypes_flow_through_nccl_data_path(dtype):
    """T17d: all nine supported dtypes are accepted by the NCCL path."""
    env, pg, adapter, rec = make_single()
    send = env.arr((6,), dtype, ptr=0x1000)
    recv = env.arr((6,), dtype, ptr=0x2000)
    pg.allreduce(send, recv)
    call = rec.of("all_reduce")[-1]
    assert call["dtype"] == np.dtype(dtype)
    assert call["count"] == 6
    assert call["send_ptr"] == 0x1000 and call["recv_ptr"] == 0x2000


def test_allreduce_records_operands_stream_and_null_stream(monkeypatch):
    env, pg, adapter, rec = make_single()
    assert not hasattr(pg, "_is_world")
    a = env.arr((4,), np.float32, ptr=0x1000)
    b = env.arr((4,), np.float32, ptr=0x2000)
    pg.allreduce(a, b)
    call = rec.of("all_reduce")[-1]
    assert call["send_ptr"] == 0x1000 and call["recv_ptr"] == 0x2000
    assert call["count"] == 4 and call["dtype"] == np.dtype(np.float32)
    assert call["op"] is CollectiveReduceOp.SUM
    assert call["stream_ptr"] == 0  # None -> cupy.cuda.Stream.null (ptr 0)

    # explicit non-blocking stream on the group device
    stream = env.cupy.cuda.Stream(ptr=0xABC, device_id=0, non_blocking=True)
    monkeypatch.setattr(collective_utils, "cupy", env.cupy)
    a2 = env.arr((2, 3), np.int64, ptr=0x3000)
    b2 = env.arr((2, 3), np.int64, ptr=0x4000)
    pg.allreduce(a2, b2, op=CollectiveReduceOp.MAX, stream=stream)
    call = rec.of("all_reduce")[-1]
    assert call["send_ptr"] == 0x3000 and call["recv_ptr"] == 0x4000
    assert call["count"] == 6 and call["dtype"] == np.dtype(np.int64)
    assert call["op"] is CollectiveReduceOp.MAX
    assert call["stream_ptr"] == 0xABC
    # async enqueue: no stream/device synchronize on the hot path
    assert stream.sync_calls == 0
    assert "device_synchronize" not in env.recorder.kinds()
    # F03/F04: tracked via a per-stream completion Event (not a permanent
    # strong reference to every historical Stream); close polls the event and
    # never calls stream.synchronize().
    assert any(s is stream for s, _ev in pg._pending_streams.values())
    events_before_close = len(env.recorder.of("event_record"))
    assert events_before_close >= 2  # once per enqueue (union stream)
    pg.close()
    assert stream.sync_calls == 0
    assert pg._pending_streams == {} and pg._untracked_streams == {}
    assert adapter.close_calls == 1
    pg.close()
    assert adapter.close_calls == 1 and stream.sync_calls == 0
    with pytest.raises(RuntimeError, match="closed"):
        pg.allreduce(a, b, stream=stream)
    assert len(rec.of("all_reduce")) == 2


def test_stream_resolution_rejects_wrong_type_device_and_does_not_fallback(monkeypatch):
    env, pg, adapter, rec = make_single()
    monkeypatch.setattr(collective_utils, "cupy", env.cupy)
    a = env.arr((4,), ptr=0x1000)
    b = env.arr((4,), ptr=0x2000)

    for bad in (object(), 123, "stream", b):
        with pytest.raises(TypeError, match="stream"):
            pg.allreduce(a, b, stream=bad)
    wrong_device = env.cupy.cuda.Stream(ptr=0xDEF, device_id=1)
    with pytest.raises(ValueError, match="stream"):
        pg.allreduce(a, b, stream=wrong_device)
    assert rec.of("all_reduce") == []

    # wrong array device is rejected by the shared validation layer
    other = env.arr((4,), ptr=0x9000, device_id=1)
    with pytest.raises(ValueError, match="device"):
        pg.allreduce(other, b)
    assert rec.of("all_reduce") == []

    # non-blocking stream from another device cannot be used either
    wrong_device_stream = env.cupy.cuda.Stream(ptr=0x111, device_id=2)
    with pytest.raises(ValueError):
        pg.scatter([a], b, stream=wrong_device_stream)
    assert rec.of("send") == [] and rec.of("recv") == []


def test_broadcast_single_call_no_compare_no_copy(monkeypatch):
    env, pg, adapter, rec = make_single()
    send = env.arr((8,), np.float32, ptr=0x1000)
    recv = env.arr((8,), np.float32, ptr=0x2000)
    pg.broadcast(send, recv, root=0)
    calls = rec.of("broadcast")
    assert len(calls) == 1
    assert calls[0]["send_ptr"] == 0x1000  # root's real send pointer
    assert calls[0]["recv_ptr"] == 0x2000
    assert calls[0]["count"] == 8 and calls[0]["root"] == 0
    assert calls[0]["stream_ptr"] == 0
    # T06: no element-wise comparison, no D2H bool scalar, no copy
    assert rec.of("memcpy") == []
    assert env.recorder.memcpy_calls == []
    assert env.recorder.of("device_synchronize") == []
    assert "forbidden:concatenate" not in env.recorder.kinds()

    # send_data=None on root uses the recv pointer as the source
    recv2 = env.arr((8,), np.float32, ptr=0x3000)
    pg.broadcast(None, recv2, root=0)
    call = rec.of("broadcast")[-1]
    assert call["send_ptr"] == 0x3000 and call["recv_ptr"] == 0x3000
    # exact in-place alias is allowed and still a single call, no copy
    pg.broadcast(recv2, recv2, root=0)
    call = rec.of("broadcast")[-1]
    assert call["send_ptr"] == 0x3000 and call["recv_ptr"] == 0x3000
    assert env.recorder.memcpy_calls == []

    # non-root ignores send_data (even an invalid/None one) and uses recv ptr
    env2, pg2, adapter2, rec2_ = make_single()
    recv3 = env2.arr((8,), np.float32, ptr=0x4000)
    pg2.broadcast(None, recv3, root=0)
    call = rec2_.of("broadcast")[-1]
    assert call["send_ptr"] == 0x4000 and call["recv_ptr"] == 0x4000


def test_reduce_root_and_nonroot_recv_handling(monkeypatch):
    ranks, store = make_cluster(2)
    (root_pg, root_ad, root_rec), (nr_pg, nr_ad, nr_rec) = make_pgs(ranks)

    # root (group rank 0) validates and uses its recv buffer
    send = ranks[0].arr((4,), np.int32, ptr=0x1000)
    recv = ranks[0].arr((4,), np.int32, ptr=0x2000)
    root_pg.reduce(send, recv, op=CollectiveReduceOp.SUM, root=0)
    call = root_rec.of("reduce")[-1]
    assert call["send_ptr"] == 0x1000 and call["recv_ptr"] == 0x2000
    assert call["count"] == 4 and call["op"] is CollectiveReduceOp.SUM
    assert call["root"] == 0 and call["stream_ptr"] == 0

    # non-root (group rank 1): recv_data may be None / read-only / short and
    # must not be validated or touched; recv pointer passed is 0.
    send2 = ranks[1].arr((4,), np.int32, ptr=0x3000)
    nr_pg.reduce(send2, None, op=CollectiveReduceOp.PRODUCT, root=0)
    call = nr_rec.of("reduce")[-1]
    assert call["send_ptr"] == 0x3000 and call["recv_ptr"] == 0
    assert call["root"] == 0 and call["op"] is CollectiveReduceOp.PRODUCT

    ro = ranks[1].arr((1,), np.int32, ptr=0x4000, writeable=False)
    nr_pg.reduce(send2, ro, op=CollectiveReduceOp.MIN, root=0)
    call = nr_rec.of("reduce")[-1]
    assert call["recv_ptr"] == 0 and call["op"] is CollectiveReduceOp.MIN

    # non-zero root: group rank 1 is root, group rank 0 is non-root
    send_r1 = ranks[1].arr((4,), np.int32, ptr=0x5000)
    recv_r1 = ranks[1].arr((4,), np.int32, ptr=0x6000)
    nr_pg.reduce(send_r1, recv_r1, op=CollectiveReduceOp.MAX, root=1)
    call = nr_rec.of("reduce")[-1]
    assert (
        call["root"] == 1
        and call["recv_ptr"] == 0x6000
        and call["op"] is CollectiveReduceOp.MAX
    )
    root_pg.reduce(send, None, op=CollectiveReduceOp.MAX, root=1)
    call = root_rec.of("reduce")[-1]
    assert call["root"] == 1 and call["recv_ptr"] == 0

    # root still validates recv strictly -> ValueError, zero enqueue
    before = len(root_rec.events)
    with pytest.raises(ValueError):
        root_pg.reduce(send, ranks[0].arr((3,), np.int32, ptr=0x7000), root=0)
    with pytest.raises(ValueError):
        root_pg.reduce(
            send, ranks[0].arr((4,), np.int32, ptr=0x7000, writeable=False), root=0
        )
    with pytest.raises(ValueError):
        root_pg.reduce(send, recv, root=2)  # root outside [0, world)
    assert len(root_rec.events) == before


def test_gather_grouped_pointers_and_stream(monkeypatch):
    # 3 ranks, root = group-local 1 (non-zero root); run each rank's view
    ranks, store = make_cluster(3)
    (pg0, ad0, rec0), (pg1, ad1, rec1), (pg2, ad2, rec2) = make_pgs(ranks)
    root = 1
    n = 4
    item = 4
    recv_ptrs = {0: 0x9000, 1: 0xA000, 2: 0xB000}
    send_ptrs = {0: 0x1000, 1: 0x2000, 2: 0x3000}
    # root (rank 1)
    send1 = ranks[1].arr((n,), np.float32, ptr=send_ptrs[1])
    recv1 = ranks[1].arr((3, n), np.float32, ptr=recv_ptrs[1])
    pg1.gather(send1, recv1, root=root)
    calls = rec1.events
    assert calls[0]["kind"] == "group_start" and calls[-1]["kind"] == "group_end"
    inner = calls[1:-1]
    recvs = [c for c in inner if c["kind"] == "recv"]
    assert [(c["ptr"], c["peer"], c["count"]) for c in recvs] == [
        (recv_ptrs[1] + 0 * n * item, 0, n),
        (recv_ptrs[1] + 2 * n * item, 2, n),
    ]
    copies = ranks[1].recorder.memcpy_calls
    assert len(copies) == 1
    assert copies[0]["dst"] == recv_ptrs[1] + 1 * n * item
    assert copies[0]["src"] == send_ptrs[1]
    assert copies[0]["nbytes"] == n * item and copies[0]["stream"] == 0
    assert copies[0]["device"] == 0
    assert copies[0]["copy_kind"] == 3

    # non-root ranks send exactly once to the group-local root
    for env, pg, rec, ptr in (
        (ranks[0], pg0, rec0, send_ptrs[0]),
        (ranks[2], pg2, rec2, send_ptrs[2]),
    ):
        send = env.arr((n,), np.float32, ptr=ptr)
        pg.gather(send, None, root=root)
        assert adapter_kinds(rec) == ["group_start", "send", "group_end"]
        call = rec.of("send")[0]
        assert call["ptr"] == ptr and call["peer"] == root and call["count"] == n
        assert env.recorder.memcpy_calls == []


def test_scatter_list_and_block_pointer_arithmetic_no_concatenate(monkeypatch):
    # P=3, root = group-local 1; list form and contiguous-block form
    root = 1
    n = 4
    item = 4
    base = 0x50000
    recv_ptr = 0x90000
    expect_slices = [base + i * n * item for i in range(3)]

    for mode in ("list", "block"):
        ranks, store = make_cluster(3)
        (pg0, ad0, rec0), (pg1, ad1, rec1), (pg2, ad2, rec2) = make_pgs(ranks)
        recv1 = ranks[1].arr((n,), np.float32, ptr=recv_ptr)
        if mode == "list":
            send_data = [
                ranks[1].arr((n,), np.float32, ptr=expect_slices[i]) for i in range(3)
            ]
        else:
            send_data = ranks[1].arr((3, n), np.float32, ptr=base)
        pg1.scatter(send_data, recv1, root=root)
        events = rec1.events
        assert events[0]["kind"] == "group_start" and events[-1]["kind"] == "group_end"
        sends = rec1.of("send")
        assert [(c["ptr"], c["peer"], c["count"]) for c in sends] == [
            (expect_slices[0], 0, n),
            (expect_slices[2], 2, n),
        ]
        copies = ranks[1].recorder.memcpy_calls
        assert len(copies) == 1
        assert copies[0]["dst"] == recv_ptr
        assert copies[0]["src"] == expect_slices[1]
        assert copies[0]["nbytes"] == n * item
        assert copies[0]["device"] == 0

        # non-root: recv only; send_data ignored (None, [], garbage all fine);
        # no concatenate and no P x N allocation on any rank.
        for env, pg, rec, ptr in (
            (ranks[0], pg0, rec0, 0x71000),
            (ranks[2], pg2, rec2, 0x72000),
        ):
            recv = env.arr((n,), np.float32, ptr=ptr)
            for ignored in (None, [], [env.arr((n,), ptr=0x1)]):
                rec.clear()
                pg.scatter(ignored, recv, root=root)
                assert adapter_kinds(rec) == ["group_start", "recv", "group_end"]
                call = rec.of("recv")[0]
                assert (
                    call["ptr"] == ptr and call["peer"] == root and call["count"] == n
                )
                assert rec.of("send") == []
                assert env.recorder.memcpy_calls == []
                assert "forbidden:concatenate" not in env.recorder.kinds()
                assert env.recorder.of("forbidden:concatenate") == []
        for env in ranks:
            env.session.close()

    # invalid shapes/forms fail before any enqueue (P=2 for meaningful list checks)
    env_i, pg_i, adapter_i, rec_i, _ri, _ei = make_cluster_pg(2, 0)
    recv = env_i.arr((n,), np.float32, ptr=0x1000)
    with pytest.raises(ValueError):
        pg_i.scatter([env_i.arr((n,), ptr=0x1)], recv)  # wrong list length (1 != 2)
    with pytest.raises(ValueError):
        pg_i.scatter(env_i.arr((3, n), ptr=0x100), recv)  # block shape[0] != 2
    with pytest.raises(TypeError):
        pg_i.scatter(12345, recv)
    assert rec_i.events == []


def test_reduce_scatter_requires_equal_counts_and_rejects_before_enqueue():
    env, pg, adapter, rec, ranks, _entries = make_cluster_pg(3, 0, timeout=1.0)
    send = env.arr((6,), np.int32, ptr=0x1000)
    recv = env.arr((2,), np.int32, ptr=0x2000)
    pg.reduce_scatter(send, recv, [2, 2, 2], op=CollectiveReduceOp.SUM)
    call = rec.of("reduce_scatter")[-1]
    assert call["send_ptr"] == 0x1000 and call["recv_ptr"] == 0x2000
    assert call["count"] == 2 and call["dtype"] == np.dtype(np.int32)
    assert call["op"] is CollectiveReduceOp.SUM and call["stream_ptr"] == 0

    rec.clear()
    bad_cases = [
        ("none", None, TypeError),
        ("empty", [], ValueError),
        ("wrong_len_2", [2, 2], ValueError),
        ("wrong_len_4", [2, 2, 2, 2], ValueError),
        ("unequal_235", [2, 3, 5], ValueError),
        ("negative", [-1, 1, 2], ValueError),
        ("non_int_float", [2.0, 2, 2], TypeError),
        ("bool", [True, 2, 2], TypeError),
        ("str", ["2", 2, 2], TypeError),
        ("total_mismatch", [2, 2, 3], ValueError),
    ]
    for label, counts, exc in bad_cases:
        with pytest.raises(exc):
            pg.reduce_scatter(send, recv, counts)
        assert rec.events == [], label

    # output too small/too large and send not P*count
    for recv_bad in (
        env.arr((1,), np.int32, ptr=0x3000),
        env.arr((3,), np.int32, ptr=0x3000),
    ):
        with pytest.raises(ValueError):
            pg.reduce_scatter(send, recv_bad, [2, 2, 2])
    with pytest.raises(ValueError):
        pg.reduce_scatter(env.arr((5,), np.int32, ptr=0x4000), recv, [2, 2, 2])
    # inplace=True is Gloo-only
    with pytest.raises(NotImplementedError):
        pg.reduce_scatter(send, recv, [2, 2, 2], inplace=True)
    assert rec.events == []

    # zero-length: validated then a local no-op (no native call)
    pg.reduce_scatter(
        env.arr((0,), np.int32, ptr=0x5000),
        env.arr((0,), np.int32, ptr=0x6000),
        [0, 0, 0],
    )
    assert rec.events == []


@pytest.mark.parametrize(
    "world,rank,root", [(2, 0, 0), (3, 1, 1), (4, 3, 1), (4, 0, 2)]
)
def test_alltoall_grouped_pointer_arithmetic(world, rank, root):
    env, pg, adapter, rec, ranks, _entries = make_cluster_pg(world, rank)
    chunk = 2
    size = world * chunk
    item = 4  # int32
    send_base = 0x100000
    recv_base = 0x200000
    send = env.arr((size,), np.int32, ptr=send_base)
    recv = env.arr((size,), np.int32, ptr=recv_base)
    stream = env.cupy.cuda.Stream(ptr=0x777, device_id=0)
    # validate_stream needs utils.cupy to be the same fake module class
    mp = pytest.MonkeyPatch()
    mp.setattr(collective_utils, "cupy", env.cupy)
    try:
        pg.alltoall(send, recv, stream=stream)
    finally:
        mp.undo()
    events = rec.events
    assert events[0]["kind"] == "group_start"
    assert events[-1]["kind"] == "group_end"
    inner = events[1:-1]
    sends = [e for e in inner if e["kind"] == "send"]
    recvs = [e for e in inner if e["kind"] == "recv"]
    peers = [p for p in range(world) if p != rank]
    assert [e["peer"] for e in sends] == peers
    assert [e["peer"] for e in recvs] == peers
    for peer in peers:
        offset = peer * chunk * item
        sent = next(e for e in sends if e["peer"] == peer)
        got = next(e for e in recvs if e["peer"] == peer)
        assert sent["ptr"] == send_base + offset and sent["count"] == chunk
        assert got["ptr"] == recv_base + offset and got["count"] == chunk
        assert sent["dtype"] == np.dtype(np.int32) and sent["stream_ptr"] == 0x777
        assert got["dtype"] == np.dtype(np.int32) and got["stream_ptr"] == 0x777
    # self slice copied on the selected stream, inside the group
    copies = env.recorder.memcpy_calls
    assert len(copies) == 1
    own = rank * chunk * item
    assert copies[0]["dst"] == recv_base + own and copies[0]["src"] == send_base + own
    assert copies[0]["nbytes"] == chunk * item
    assert copies[0]["stream"] == 0x777 and copies[0]["device"] == 0
    # the self copy happened before group_end
    assert rec.events[-1]["kind"] == "group_end"
    assert all(e["kind"] in ("send", "recv", "memcpy_async") for e in events[1:-1])
    assert len([e for e in rec.events if e["kind"] == "group_start"]) == 1
    assert len([e for e in rec.events if e["kind"] == "group_end"]) == 1


def test_alltoall_multi_dimensional_and_validation():
    env, pg, adapter, rec, ranks, _entries = make_cluster_pg(3, 1)
    # 2-D buffers: flat chunking in group-rank order, no per-peer slicing copies
    send = env.arr((2, 3), np.float32, ptr=0x1000)  # 6 elems, chunk=2
    recv = env.arr((3, 2), np.float32, ptr=0x2000)
    pg.alltoall(send, recv)
    sends = rec.of("send")
    assert [(e["peer"], e["ptr"], e["count"]) for e in sends] == [
        (0, 0x1000, 2),
        (2, 0x1000 + 2 * 2 * 4, 2),
    ]
    recvs = rec.of("recv")
    assert [(e["peer"], e["ptr"], e["count"]) for e in recvs] == [
        (0, 0x2000, 2),
        (2, 0x2000 + 2 * 2 * 4, 2),
    ]
    assert env.recorder.memcpy_calls[0]["src"] == 0x1000 + 1 * 2 * 4
    assert env.recorder.memcpy_calls[0]["dst"] == 0x2000 + 1 * 2 * 4

    rec.clear()
    with pytest.raises(ValueError):  # size not divisible by P
        pg.alltoall(
            env.arr((5,), np.float32, ptr=0x3000), env.arr((5,), np.float32, ptr=0x4000)
        )
    with pytest.raises(ValueError):  # mismatched sizes
        pg.alltoall(
            env.arr((6,), np.float32, ptr=0x3000), env.arr((3,), np.float32, ptr=0x4000)
        )
    with pytest.raises(TypeError):  # dtype mismatch
        pg.alltoall(
            env.arr((6,), np.float32, ptr=0x3000), env.arr((6,), np.int32, ptr=0x4000)
        )
    with pytest.raises(TypeError):  # complex not supported (T17d)
        pg.alltoall(
            env.arr((6,), np.complex64, ptr=0x3000),
            env.arr((6,), np.complex64, ptr=0x4000),
        )
    with pytest.raises(ValueError):  # exact alias rejected for alltoall
        same = env.arr((6,), np.float32, ptr=0x3000)
        pg.alltoall(same, same)
    assert rec.events == []


def test_alltoall_native_vs_grouped_mode_switch(monkeypatch):
    # adapter exposes native alltoall -> auto prefers native (3 ranks, chunk=2)
    env, pg_native, adapter_native, rec_native, _r, _e = make_cluster_pg(
        3, 1, supports_native_alltoall=True
    )
    s = env.arr((6,), np.float32, ptr=0x1000)
    r = env.arr((6,), np.float32, ptr=0x2000)
    pg_native.alltoall(s, r)
    assert adapter_kinds(rec_native) == ["all_to_all"]
    call = rec_native.of("all_to_all")[0]
    assert (call["send_ptr"], call["recv_ptr"], call["count"]) == (0x1000, 0x2000, 2)
    assert env.recorder.memcpy_calls == []

    # explicit grouped mode overrides native capability (same adapter)
    rec_native.clear()
    pg_native.alltoall(s, r, mode="grouped")
    kinds = adapter_kinds(rec_native)
    assert kinds[0] == "group_start" and kinds[-1] == "group_end"
    assert (
        "all_to_all" not in kinds
        and kinds.count("send") == 2
        and kinds.count("recv") == 2
    )

    # adapter WITHOUT native alltoall: auto -> grouped; native -> clear error
    env2, pg_plain, adapter_plain, rec_plain, _r2, _e2 = make_cluster_pg(3, 1)
    pg_plain.alltoall(s, r)
    assert adapter_kinds(rec_plain)[0] == "group_start"
    assert "all_to_all" not in adapter_kinds(rec_plain)
    rec_plain.clear()
    with pytest.raises(NotImplementedError, match="native"):
        pg_plain.alltoall(s, r, mode="native")
    assert rec_plain.events == []

    # env switch: XOSCAR_NCCL_ALLTOALL=grouped forces fallback at construction
    mp = pytest.MonkeyPatch()
    mp.setenv(NCCL_ALLTOALL_MODE_ENV_KEY, "grouped")
    try:
        env3, pg_env, adapter_env, rec_env, _r3, _e3 = make_cluster_pg(
            3, 1, supports_native_alltoall=True
        )
        pg_env.alltoall(
            env3.arr((6,), np.float32, ptr=0x1000),
            env3.arr((6,), np.float32, ptr=0x2000),
        )
        assert adapter_kinds(rec_env)[0] == "group_start"
        mp.setenv(NCCL_ALLTOALL_MODE_ENV_KEY, "bogus")
        with pytest.raises(ValueError, match="alltoall_mode"):
            make_single()
    finally:
        mp.undo()


def test_alltoall_grouped_exception_safety_and_failed_group_recovery():
    # 1) mid-enqueue failure: groupEnd still called once, original exception
    #    preserved, group marked failed, abort attempted, subsequent ops refuse.
    boom = RuntimeError("send enqueue boom")
    env, pg, adapter, rec, _r, _e = make_cluster_pg(3, 1, fail_on={"send": (2, boom)})
    s = env.arr((6,), np.float32, ptr=0x1000)
    r = env.arr((6,), np.float32, ptr=0x2000)
    with pytest.raises(RuntimeError) as excinfo:
        pg.alltoall(s, r)
    assert excinfo.value is boom  # original exception object preserved
    assert adapter.group_start_calls == 1 and adapter.group_end_calls == 1
    assert adapter.abort_calls == 1 and adapter.aborted
    assert pg.failed is True and "alltoall" in (pg._fail_reason or "")
    # first send succeeded, second raised before recording, then group_end+abort
    assert adapter_kinds(rec) == ["group_start", "send", "group_end", "abort"]
    before = len(rec.events)
    with pytest.raises(RuntimeError, match="unusable|failed|partial enqueue"):
        pg.alltoall(s, r)
    with pytest.raises(RuntimeError, match="unusable|failed|partial enqueue"):
        pg.allreduce(s, r)
    assert len(rec.events) == before
    # close still cleans up a failed group and is idempotent
    pg.close()
    assert adapter.close_calls == 1 and pg.closed
    pg.close()
    assert adapter.close_calls == 1

    # 2) groupEnd fails on the success path -> error raised, group failed
    end_boom = RuntimeError("groupEnd boom")
    env2, pg2, adapter2, rec2_, _r2, _e2 = make_cluster_pg(
        3, 1, fail_on={"group_end": (1, end_boom)}
    )
    with pytest.raises(RuntimeError) as excinfo:
        pg2.alltoall(env2.arr((6,), ptr=0x1000), env2.arr((6,), ptr=0x2000))
    assert excinfo.value is end_boom
    assert adapter2.group_start_calls == 1 and adapter2.group_end_calls == 1
    assert adapter2.abort_calls == 1 and pg2.failed
    assert adapter_kinds(rec2_)[-1] == "abort"

    # 3) body fails AND groupEnd fails -> original body exception preserved,
    #    groupEnd failure attached as a note, groupEnd called exactly once.
    body_boom = RuntimeError("body boom")
    end_boom2 = RuntimeError("end boom too")
    env3, pg3, adapter3, rec3, _r3, _e3 = make_cluster_pg(
        3, 1, fail_on={"send": (1, body_boom), "group_end": (1, end_boom2)}
    )
    with pytest.raises(RuntimeError) as excinfo:
        pg3.alltoall(env3.arr((6,), ptr=0x1000), env3.arr((6,), ptr=0x2000))
    assert excinfo.value is body_boom
    notes = getattr(excinfo.value, "__notes__", [])
    # BaseException.add_note is Python 3.11+; on 3.10 the optional note is
    # simply absent (the original body error is still preserved).
    if hasattr(excinfo.value, "add_note"):
        assert any(
            "groupEnd also failed" in note and "end boom too" in note for note in notes
        )
    assert adapter3.group_start_calls == 1 and adapter3.group_end_calls == 1
    assert adapter3.abort_calls == 1 and pg3.failed

    # 4) groupStart failure -> no groupEnd, group failed, abort attempted
    start_boom = RuntimeError("groupStart boom")
    env4, pg4, adapter4, rec4, _r4, _e4 = make_cluster_pg(
        3, 1, fail_on={"group_start": (1, start_boom)}
    )
    with pytest.raises(RuntimeError) as excinfo:
        pg4.alltoall(env4.arr((6,), ptr=0x1000), env4.arr((6,), ptr=0x2000))
    assert excinfo.value is start_boom
    assert adapter4.group_start_calls == 1 and adapter4.group_end_calls == 0
    assert adapter4.abort_calls == 1 and pg4.failed

    # 5) adapter without grouping support still executes p2p calls ungrouped
    env5, pg5, adapter5, rec5, _r5, _e5 = make_cluster_pg(3, 1, supports_group=False)
    pg5.alltoall(env5.arr((6,), ptr=0x1000), env5.arr((6,), ptr=0x2000))
    kinds = adapter_kinds(rec5)
    assert "group_start" not in kinds and "group_end" not in kinds
    assert kinds.count("send") == 2 and kinds.count("recv") == 2


def test_nccl_argument_policy_errors_before_enqueue():
    env, pg, adapter, rec = make_single()
    s = env.arr((4,), np.int32, ptr=0x1000)
    r = env.arr((4,), np.int32, ptr=0x2000)

    # nonzero tag on NCCL -> ValueError; 0/None accepted
    for call in (
        lambda: pg.reduce(s, r, tag=1),
        lambda: pg.allreduce(s, r, tag=1),
        lambda: pg.gather(s, env.arr((4,), ptr=0x3000), tag=1),
        lambda: pg.allgather(s, env.arr((8,), ptr=0x3000), tag=1),
        lambda: pg.scatter([s], r, tag=1),
        lambda: pg.broadcast(s, r, tag=1),
        lambda: pg.alltoall(s, r, tag=1),
    ):
        with pytest.raises(ValueError, match="tag"):
            call()
    assert rec.events == []
    pg.allreduce(s, r, tag=None)
    pg.allreduce(s, r, tag=0)
    assert len(rec.of("all_reduce")) == 2
    rec.clear()

    # allreduce algorithm policy (T07 for NCCL)
    with pytest.raises(NotImplementedError, match="BCUBE"):
        pg.allreduce(s, r, algorithm=AllReduceAlgorithm.BCUBE)
    with pytest.raises(TypeError):
        pg.allreduce(s, r, algorithm="ring")
    with pytest.raises(ValueError):
        pg.allreduce(s, r, algorithm=99)
    with pytest.raises(TypeError):
        pg.allreduce(s, r, algorithm=True)
    assert rec.events == []
    pg.allreduce(s, r, algorithm=AllReduceAlgorithm.UNSPECIFIED)
    pg.allreduce(s, r, algorithm=AllReduceAlgorithm.RING)
    assert len(rec.of("all_reduce")) == 2
    rec.clear()

    # unsupported dtype / op combos fail with zero enqueue
    with pytest.raises(TypeError):
        pg.allreduce(
            env.arr((4,), np.complex64, ptr=0x1000),
            env.arr((4,), np.complex64, ptr=0x2000),
        )
    with pytest.raises(TypeError):
        pg.allreduce(
            env.arr((4,), np.bool_, ptr=0x1000), env.arr((4,), np.bool_, ptr=0x2000)
        )
    with pytest.raises(NotImplementedError):
        pg.allreduce(s, r, op=CollectiveReduceOp.BAND)
    with pytest.raises(NotImplementedError):
        pg.allreduce(s, r, op=CollectiveReduceOp.BOR)
    with pytest.raises(NotImplementedError):
        pg.allreduce(s, r, op=CollectiveReduceOp.BXOR)
    with pytest.raises(ValueError):
        pg.allreduce(s, r, op=CollectiveReduceOp.UNUSED)
    with pytest.raises(TypeError):
        pg.allreduce(s, r, op="sum")
    assert rec.events == []

    # host buffers are rejected for NCCL (no implicit H2D)
    with pytest.raises(TypeError, match="numpy"):
        pg.allreduce(np.zeros(4, dtype=np.int32), np.zeros(4, dtype=np.int32))
    assert rec.events == []
    # non-contiguous / read-only / wrong shape
    strided = env.arr((4,), np.int32, ptr=0x1000, c_contiguous=False, strides=(8,))
    with pytest.raises(ValueError, match="C-contiguous"):
        pg.allreduce(strided, r)
    readonly = env.arr((4,), np.int32, ptr=0x2000, writeable=False)
    with pytest.raises(ValueError, match="writable"):
        pg.allreduce(s, readonly)
    with pytest.raises(ValueError):
        pg.allgather(s, env.arr((5,), np.int32, ptr=0x3000))
    with pytest.raises(ValueError):
        pg.broadcast(s, env.arr((3,), np.int32, ptr=0x3000))
    with pytest.raises(ValueError):
        pg.broadcast(s, env.arr((4,), ptr=0x3000), root=2)
    with pytest.raises(TypeError):
        pg.broadcast(s, env.arr((4,), np.float32, ptr=0x3000))
    assert rec.events == []


def test_eight_ops_default_and_subgroup_use_same_adapter_path():
    """T10/T05: same op implementations for default and non-prefix subgroup."""
    # world=4; default group ranks 0..3; subgroup global_ranks=[1,3] (2 ranks).
    ranks, store = make_cluster(4, timeout=2.0)
    # Build the two PGs per participant explicitly with RecordingAdapters.
    default_list = make_pgs(ranks, group_name="default", global_ranks=(0, 1, 2, 3))
    default_entries = {env.rank: entry for env, entry in zip(ranks, default_list)}
    sub_list = make_pgs(
        [ranks[1], ranks[3]],
        group_name=group_name_for("nccl", (1, 3)),
        global_ranks=(1, 3),
        generation=0,
    )
    sub_entries = {1: sub_list[0], 3: sub_list[1]}

    def run_all_ops(env, pg, *, world, is_member, sub=False):
        """Execute all 8 ops once, return mapping op -> adapter event kinds."""
        m = env
        n = 3
        out = {}
        if sub:
            # global rank 1 is group rank 0 (root), global 3 is group rank 1
            grank = pg.rank
            root = 0
        else:
            grank = env.rank
            root = 0
        is_root = grank == root
        rec = None
        for entry in env.pg_entries:
            if entry[0] is pg:
                rec = entry[2]

        send = m.arr((n,), np.float32, ptr=0x10000)
        recv = m.arr((n,), np.float32, ptr=0x20000)
        rec.clear()
        pg.allreduce(send, recv, op=CollectiveReduceOp.SUM)
        out["allreduce"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.reduce(send, recv if is_root else None, op=CollectiveReduceOp.SUM, root=root)
        out["reduce"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.broadcast(send, recv, root=root)
        out["broadcast"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.allgather(send, m.arr((world * n,), np.float32, ptr=0x30000))
        out["allgather"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.reduce_scatter(
            m.arr((world * n,), np.float32, ptr=0x40000),
            m.arr((n,), np.float32, ptr=0x50000),
            [n] * world,
        )
        out["reduce_scatter"] = [e["kind"] for e in rec.events]
        rec.clear()
        if is_root:
            plan = [
                m.arr((n,), np.float32, ptr=0x60000 + i * n * 4) for i in range(world)
            ]
        else:
            plan = None
        pg.scatter(plan, m.arr((n,), np.float32, ptr=0x70000), root=root)
        out["scatter"] = [e["kind"] for e in rec.events]
        rec.clear()
        if is_root:
            rbuf = m.arr((world * n,), np.float32, ptr=0x80000)
        else:
            rbuf = None
        pg.gather(m.arr((n,), np.float32, ptr=0x90000), rbuf, root=root)
        out["gather"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.alltoall(
            m.arr((world * n,), np.float32, ptr=0xA0000),
            m.arr((world * n,), np.float32, ptr=0xB0000),
        )
        out["alltoall"] = [e["kind"] for e in rec.events]
        return out

    # Pick a role that is root in both groups: global rank 1 (root in subgroup
    # [1,3], non-root in default with root=0; so compare as root in both by
    # using root=1 for default instead).  Run default with root=1 for all ranks.
    def run_all_ops_root(env, pg, *, world, root):
        """Same as above but with an explicit root; returns adapter kinds."""
        m = env
        n = 3
        rec = None
        for entry in env.pg_entries:
            if entry[0] is pg:
                rec = entry[2]
        grank = pg.rank
        is_root = grank == root
        out = {}
        send = m.arr((n,), np.float32, ptr=0x10000)
        recv = m.arr((n,), np.float32, ptr=0x20000)
        rec.clear()
        pg.allreduce(send, recv)
        out["allreduce"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.reduce(send, recv if is_root else None, root=root)
        out["reduce"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.broadcast(send, recv, root=root)
        out["broadcast"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.allgather(send, m.arr((world * n,), np.float32, ptr=0x30000))
        out["allgather"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.reduce_scatter(
            m.arr((world * n,), np.float32, ptr=0x40000),
            m.arr((n,), np.float32, ptr=0x50000),
            [n] * world,
        )
        out["reduce_scatter"] = [e["kind"] for e in rec.events]
        rec.clear()
        plan = (
            [m.arr((n,), np.float32, ptr=0x60000 + i * n * 4) for i in range(world)]
            if is_root
            else None
        )
        pg.scatter(plan, m.arr((n,), np.float32, ptr=0x70000), root=root)
        out["scatter"] = [e["kind"] for e in rec.events]
        rec.clear()
        rbuf = m.arr((world * n,), np.float32, ptr=0x80000) if is_root else None
        pg.gather(m.arr((n,), np.float32, ptr=0x90000), rbuf, root=root)
        out["gather"] = [e["kind"] for e in rec.events]
        rec.clear()
        pg.alltoall(
            m.arr((world * n,), np.float32, ptr=0xA0000),
            m.arr((world * n,), np.float32, ptr=0xB0000),
        )
        out["alltoall"] = [e["kind"] for e in rec.events]
        return out

    # global rank 1: root=1 in default (world=4), root=0 in subgroup (world=2)
    default_as_root = run_all_ops_root(ranks[1], default_entries[1][0], world=4, root=1)
    subgroup_as_root = run_all_ops_root(ranks[1], sub_entries[1][0], world=2, root=0)
    assert (
        set(default_as_root)
        == set(subgroup_as_root)
        == {
            "allreduce",
            "reduce",
            "broadcast",
            "allgather",
            "reduce_scatter",
            "scatter",
            "gather",
            "alltoall",
        }
    )
    for op in default_as_root:
        dk = default_as_root[op]
        sk = subgroup_as_root[op]
        assert dk, f"default {op} produced no adapter calls"
        assert sk, f"subgroup {op} produced no adapter calls"
        # same adapter methods in the same order for root role, independent of
        # default vs subgroup (only the number of peers/counts differs, so
        # consecutive identical p2p calls collapse to the same path shape).
        assert _collapse_runs(dk) == _collapse_runs(sk), (op, dk, sk)

    # global rank 3: non-root in both groups (root global 1; group rank 1 in
    # subgroup [1,3], global rank 3 in default).
    default_nonroot = run_all_ops_root(ranks[3], default_entries[3][0], world=4, root=1)
    subgroup_nonroot = run_all_ops_root(ranks[3], sub_entries[3][0], world=2, root=0)
    for op in default_nonroot:
        assert _collapse_runs(default_nonroot[op]) == _collapse_runs(
            subgroup_nonroot[op]
        ), (op, default_nonroot[op], subgroup_nonroot[op])
    assert default_nonroot["scatter"] == ["group_start", "recv", "group_end"]
    assert subgroup_nonroot["scatter"] == ["group_start", "recv", "group_end"]
    assert default_nonroot["gather"] == ["group_start", "send", "group_end"]
    assert subgroup_nonroot["gather"] == ["group_start", "send", "group_end"]

    # default and subgroup each have their own communicator; no shared/global state
    assert default_entries[1][1].init["size"] == 4
    assert sub_entries[1][1].init["size"] == 2
    assert default_entries[1][0].adapter is not sub_entries[1][0].adapter
    for env in ranks:
        env.session.close()


# ---------------------------------------------------------------------------
# T15 — standalone/direct PG ownership, close, reuse
# ---------------------------------------------------------------------------
def test_direct_nccl_pg_owns_standalone_session_and_close_releases_port(tmp_path):
    """A directly constructed ProcessGroupNCCL owns its session/store; close frees it."""
    env = os.environ
    old = {k: env.get(k) for k in ("COLLECTIVE_MASTER_IP", "COLLECTIVE_MASTER_PORT")}
    port = free_tcp_port()
    env["COLLECTIVE_MASTER_IP"] = "127.0.0.1"
    env["COLLECTIVE_MASTER_PORT"] = str(port)
    try:
        for attempt in range(2):
            rec = Recorder()
            fake = make_fake_cupy(rec)
            fake.cuda.nccl = make_fake_nccl(rec)
            factory = make_adapter_factory(rec)
            pg = ProcessGroupNCCL(
                "127.0.0.1",
                0,
                0,
                1,
                cupy_module=fake,
                adapter_factory=factory,
                pg_options=_options(timeout=5.0),
            )
            assert pg._own_session and pg._session is not None
            session = pg._session
            assert pg.rank == 0 and pg.world_size == 1 and pg.global_ranks == (0,)
            a = FakeCupyArray((4,), np.float32, ptr=0x1000)
            b = FakeCupyArray((4,), np.float32, ptr=0x2000)
            pg.allreduce(a, b)
            assert factory.adapters[-1].init["size"] == 1
            pg.close()
            assert pg.closed and session.closed and session.store is None
            assert factory.adapters[-1].close_calls == 1
    finally:
        for k, v in old.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v


def _options(**kwargs):
    from ..process_group import ProcessGroup

    opts = ProcessGroup.Options()
    for k, v in kwargs.items():
        setattr(opts, k, v)
    return opts


# ---------------------------------------------------------------------------
# Real C++ TCPStore subprocess tests: ID exchange, subgroup identity,
# non-member isolation, missing-member timeout
# ---------------------------------------------------------------------------
def _store_record(proxy):
    return {
        "set": [(k, len(v)) for k, v in proxy.set_calls],
        "set_keys": [k for k, _ in proxy.set_calls],
        "get": list(proxy.get_calls),
        "check": [list(keys) for keys in proxy.check_calls],
        "wait": [
            {
                "keys": list(keys),
                "timeout": (
                    t.total_seconds() if isinstance(t, datetime.timedelta) else t
                ),
            }
            for keys, t in proxy.wait_calls
        ],
    }


def _make_child_env(rank):
    """Fake CuPy/NCCL modules for a child process (no real CuPy/NCCL used)."""
    import xoscar.collective.backend.nccl_backend as nb
    import xoscar.collective.utils as cu
    from xoscar.collective.tests._nccl_mock import (
        Recorder,
        make_fake_cupy,
        make_fake_nccl,
    )

    rec = Recorder()
    fake = make_fake_cupy(rec)
    fake.cuda.nccl = make_fake_nccl(rec, seed=rank + 1)
    cu.cupy = fake
    nb.cupy = fake
    return rec, fake


def _exchange_worker(
    rank, world, port, scenario, out_q, ready_evt=None, done_evt=None, barrier=None
):
    """Subprocess entry point for real-TCPStore NCCL ID exchange tests."""
    import xoscar.collective.utils as cu  # noqa: F401
    from xoscar.collective.process_group import ProcessGroupNCCL  # noqa: F401
    from xoscar.collective.session import (
        CollectiveSession,
        StoreTimeoutError,
        create_host_store,
        group_name_for,
        member_fingerprint,
    )
    from xoscar.collective.tests._nccl_mock import FakeCupyArray, RecordingStore

    def sync(timeout=180.0):
        # Keep ranks in lockstep: WSL spawn/import can differ by many seconds
        # under load, and a fast rank closing the session early resets the
        # slow rank's store connection.
        if barrier is not None:
            barrier.wait(timeout=timeout)

    result = {"rank": rank, "ok": False}
    try:
        rec, fake = _make_child_env(rank)
        # 5 s (not 1.5 s): TCPStore's connect timeout is truncated to whole
        # seconds and WSL spawn/scheduling can delay startup noticeably under load.
        timeout = 20.0 if scenario != "missing_member" else 5.0
        real = create_host_store("127.0.0.1", port, rank, world, timeout)
        proxy = RecordingStore(real)
        result["store_class"] = type(proxy).__name__
        session = CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=rank,
            world_size=world,
            backend="nccl",
            device_id=0,
            timeout=timeout,
            store=proxy,
        )
        result["nonce"] = session.nonce
        result["nonce_key_written"] = any(
            k == "xoscar/session/nonce" for k, _ in proxy.set_calls
        )
        sync()  # all sessions + nonces established before any key exchange

        if scenario == "missing_member":
            if rank == 2:
                start = time.monotonic()
                try:
                    session.create_subgroup([1, 2])
                    result["missing"] = {"raised": None}
                except BaseException as e:
                    elapsed = time.monotonic() - start
                    result["missing"] = {
                        "raised": type(e).__name__,
                        "is_timeout": isinstance(e, StoreTimeoutError),
                        "message": str(e),
                        "elapsed": elapsed,
                    }
                result["group_registered"] = session.has(group_name_for("nccl", (1, 2)))
                result["generation"] = session.tracked_generation(
                    group_name_for("nccl", (1, 2))
                )
            if done_evt is not None:
                if rank == 2:
                    done_evt.set()
                else:
                    done_evt.wait(timeout=120.0)
            sync()
            result["store"] = _store_record(proxy)
            session.close()
            result["ok"] = True
            out_q.put(result)
            return

        # default group on every rank (real adapter + fake CuPy/NCCL)
        default_pg = session.create_default_group()
        default_info = {
            "pg_rank": default_pg.rank,
            "global_ranks": list(default_pg.global_ranks),
            "adapter_rank": default_pg.adapter.rank,
            "adapter_size": default_pg.adapter.size,
            "comm_id": default_pg.adapter.comm_id.hex(),
            "comm_rank": default_pg.adapter.comm.rank,
            "comm_ndev": default_pg.adapter.comm.ndev,
            "generation": default_pg.generation,
        }

        # run one default-group allreduce right after default creation
        import numpy as _np

        default_pg.allreduce(
            FakeCupyArray((4,), _np.float32, ptr=0x1000),
            FakeCupyArray((4,), _np.float32, ptr=0x2000),
        )
        sync()

        subgroups = {}
        if scenario == "subgroup3":
            for members in ([1, 2], [0, 2]):
                name = session.create_subgroup(members)
                entry = {"name": name}
                if name is not None:
                    pg = session.get(name)
                    entry.update(
                        {
                            "pg_rank": pg.rank,
                            "global_ranks": list(pg.global_ranks),
                            "adapter_rank": pg.adapter.rank,
                            "adapter_size": pg.adapter.size,
                            "comm_id": pg.adapter.comm_id.hex(),
                            "comm_rank": pg.adapter.comm.rank,
                            "comm_ndev": pg.adapter.comm.ndev,
                            "generation": pg.generation,
                            "group_name": name,
                        }
                    )
                    # run an op through the subgroup communicator
                    send = FakeCupyArray((4,), __import__("numpy").float32, ptr=0x5000)
                    recv = FakeCupyArray((4,), __import__("numpy").float32, ptr=0x6000)
                    pg.allreduce(send, recv)
                subgroups[str(members)] = entry
                sync()
            # non-members keep using the default group after subgroup creation
            a = FakeCupyArray((4,), __import__("numpy").float32, ptr=0x7000)
            b = FakeCupyArray((4,), __import__("numpy").float32, ptr=0x8000)
            default_pg.allreduce(a, b)
            sync()

        result.update(
            {
                "default": default_info,
                "subgroups": subgroups,
                "group_names": session.group_names(),
                "generation_12": (
                    session.tracked_generation(group_name_for("nccl", (1, 2)))
                    if scenario == "subgroup3"
                    else None
                ),
                "fingerprints": {
                    "default": member_fingerprint(tuple(range(world))),
                    "12": member_fingerprint((1, 2)),
                    "02": member_fingerprint((0, 2)),
                },
                "store": _store_record(proxy),
                "nccl_allreduce_count": len(
                    [e for e in rec.events if e["kind"] == "nccl.allReduce"]
                ),
            }
        )
        sync()
        session.close()
        result["closed"] = session.closed and session.store is None
        result["ok"] = True
    except BaseException:
        result["traceback"] = traceback.format_exc()
    out_q.put(result)


def _run_exchange_workers(world, scenario, timeout=240):
    ctx = mp.get_context("spawn")
    port = free_tcp_port()
    out_q = ctx.Queue()
    ready_evt = ctx.Event() if scenario == "missing_member" else None
    done_evt = ctx.Event() if scenario == "missing_member" else None
    barrier = ctx.Barrier(world)
    procs = [
        ctx.Process(
            target=_exchange_worker,
            args=(r, world, port, scenario, out_q, ready_evt, done_evt, barrier),
            daemon=False,
        )
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    deadline = time.monotonic() + timeout
    while len(results) < world and time.monotonic() < deadline:
        try:
            item = out_q.get(timeout=0.5)
        except Exception:
            continue
        results[item["rank"]] = item
    for p in procs:
        p.join(timeout=15)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
    assert len(results) == world, (
        f"missing results for scenario={scenario}: got {sorted(results)}; "
        f"exitcodes={[p.exitcode for p in procs]}"
    )
    for r, res in results.items():
        assert res.get("ok"), f"rank {r} failed:\n{res.get('traceback')}"
    return results


def test_real_tcpstore_2rank_default_id_exchange():
    results = _run_exchange_workers(2, "default2")
    r0, r1 = results[0], results[1]
    assert r0["nonce"] == r1["nonce"] and len(r0["nonce"]) == 32
    assert r0["nonce_key_written"] and not r1["nonce_key_written"]
    assert r0["default"]["comm_id"] == r1["default"]["comm_id"]
    assert len(bytes.fromhex(r0["default"]["comm_id"])) == 128
    uid = bytes.fromhex(r0["default"]["comm_id"])
    assert uid != bytes(range(128))  # not the old fixed 0..127 placeholder
    assert r0["default"]["adapter_rank"] == 0 and r1["default"]["adapter_rank"] == 1
    assert r0["default"]["comm_rank"] == 0 and r1["default"]["comm_rank"] == 1
    assert r0["default"]["adapter_size"] == 2 and r1["default"]["adapter_size"] == 2
    assert r0["default"]["global_ranks"] == [0, 1]
    assert r0["default"]["generation"] == 0 and r1["default"]["generation"] == 0
    nonce = r0["nonce"]
    fp = member_fingerprint((0, 1))
    id_keys = [
        k
        for k in r0["store"]["set_keys"]
        if k.startswith(f"xoscar/{nonce}/nccl/{fp}/t") and k.endswith("/nccl_id")
    ]
    assert len(id_keys) == 1
    id_key = id_keys[0]
    token_key = f"xoscar/{nonce}/attempt/nccl/{fp}/current_token"
    assert r0["store"]["set_keys"].count(id_key) == 1
    assert id_key not in r1["store"]["set_keys"]
    token_s = next(
        k.split("/t", 1)[1].split("/")[0]
        for k in r0["store"]["set_keys"]
        if k.startswith(f"xoscar/{nonce}/nccl/{fp}/t")
    )
    tprefix = f"xoscar/{nonce}/nccl/{fp}/t{token_s}/"
    # R01/R02: coordinator writes token/meta/join0/ID/decision; member writes
    # only its unique join request and reads token/meta/ID/decision via non-
    # blocking checks + byte reads (no ready/go keys, no timed wait on keys).
    for key in (
        token_key,
        tprefix + "meta",
        tprefix + "join/0",
        id_key,
        tprefix + "decision",
    ):
        assert key in r0["store"]["set_keys"], key
    assert tprefix + "join/1" in r1["store"]["set_keys"]
    for key in (token_key, tprefix + "meta", id_key, tprefix + "decision"):
        assert key in r1["store"]["get"], key
    assert any(tprefix + "join/1" in k for k in r0["store"]["get"])
    assert not any(
        k.endswith("/go") or "/ready/" in k
        for k in r0["store"]["set_keys"] + r1["store"]["set_keys"]
    )
    assert not any(
        k.endswith("/go") or "/ready/" in k
        for k in r0["store"]["get"] + r1["store"]["get"]
    )
    assert "xoscar/session/nonce" in r0["store"]["set_keys"]
    assert "xoscar/session/nonce" not in r1["store"]["set_keys"]
    assert r0["nccl_allreduce_count"] == 1 and r1["nccl_allreduce_count"] == 1
    assert r0["closed"] and r1["closed"]


def test_real_tcpstore_3rank_subgroup_identity_and_nonmember_isolation():
    results = _run_exchange_workers(3, "subgroup3")
    r0, r1, r2 = results[0], results[1], results[2]
    nonce = r0["nonce"]
    assert r0["nonce"] == r1["nonce"] == r2["nonce"]

    # default group: 3 ranks, distinct group ranks
    assert [
        r0["default"]["pg_rank"],
        r1["default"]["pg_rank"],
        r2["default"]["pg_rank"],
    ] == [0, 1, 2]
    assert (
        r0["default"]["comm_id"] == r1["default"]["comm_id"] == r2["default"]["comm_id"]
    )
    assert [
        r0["default"]["comm_rank"],
        r1["default"]["comm_rank"],
        r2["default"]["comm_rank"],
    ] == [0, 1, 2]
    assert all(r["default"]["adapter_size"] == 3 for r in (r0, r1, r2))
    default_prefix = f"xoscar/{nonce}/nccl/{member_fingerprint((0, 1, 2))}/t"
    default_key = next(
        k
        for k in r0["store"]["set_keys"]
        if k.startswith(default_prefix) and k.endswith("/nccl_id")
    )
    assert r0["store"]["set_keys"].count(default_key) == 1
    assert (
        default_key not in r1["store"]["set_keys"]
        and default_key not in r2["store"]["set_keys"]
    )

    # subgroup [1, 2]: global 1 -> group rank 0 (publisher), global 2 -> rank 1;
    # global 0 is a non-member: None and no key access.
    fp_12 = member_fingerprint((1, 2))
    fp_02 = member_fingerprint((0, 2))
    key_12 = next(
        k
        for k in r1["store"]["set_keys"]
        if k.startswith(f"xoscar/{nonce}/nccl/{fp_12}/t") and k.endswith("/nccl_id")
    )
    key_02 = next(
        k
        for k in r0["store"]["set_keys"]
        if k.startswith(f"xoscar/{nonce}/nccl/{fp_02}/t") and k.endswith("/nccl_id")
    )
    for r in (r0, r1, r2):
        sg = r["subgroups"]
        assert (
            sg["[1, 2]"]["name"] is None
            if r["rank"] == 0
            else sg["[1, 2]"]["name"] is not None
        )
        assert (
            sg["[0, 2]"]["name"] is None
            if r["rank"] == 1
            else sg["[0, 2]"]["name"] is not None
        )
    s12_1 = r1["subgroups"]["[1, 2]"]
    s12_2 = r2["subgroups"]["[1, 2]"]
    assert s12_1["name"] == s12_2["name"] and s12_1["name"] is not None
    assert s12_1["global_ranks"] == [1, 2] and s12_2["global_ranks"] == [1, 2]
    # group-local ranks for the communicator/adapter (the old bug used global 2
    # as rank 2 of a 2-rank communicator, or assigned wrong peers)
    assert s12_1["pg_rank"] == 0 and s12_2["pg_rank"] == 1
    assert s12_1["adapter_rank"] == 0 and s12_2["adapter_rank"] == 1
    assert s12_1["comm_rank"] == 0 and s12_2["comm_rank"] == 1
    assert s12_1["adapter_size"] == 2 and s12_2["adapter_size"] == 2
    assert s12_1["comm_ndev"] == 2 and s12_2["comm_ndev"] == 2
    assert s12_1["comm_id"] == s12_2["comm_id"]
    assert len(bytes.fromhex(s12_1["comm_id"])) == 128
    assert s12_1["comm_id"] not in (r0["default"]["comm_id"],)
    assert s12_1["comm_id"] != r1["default"]["comm_id"]

    # store records for [1,2]: coordinator writes the ID; the member reads it
    # after reading the commit decision; non-members touch no subgroup key.
    assert r1["store"]["set_keys"].count(key_12) == 1
    assert (
        key_12 not in r2["store"]["set_keys"] and key_12 not in r0["store"]["set_keys"]
    )
    assert key_12 in r2["store"]["get"]
    assert any(key_12 in keys for keys in r2["store"]["check"])
    assert key_12 not in r1["store"]["get"]
    assert all(key_12 not in keys for keys in r1["store"]["check"])
    assert all(key_12 not in keys for keys in r0["store"]["check"])
    assert key_12 not in r0["store"]["get"]
    for r in (r0, r1, r2):
        for key in r["store"]["set_keys"] + r["store"]["get"]:
            if key.endswith("/nccl_id") and key_12 == key:
                # only [1,2]'s coordinator (global 1) may write it; only its
                # member (global 2) may read it
                assert r["rank"] in (1, 2)
    # non-member global 0 never touches any [1,2] attempt key
    prefix_12 = f"xoscar/{nonce}/nccl/{fp_12}/t"
    assert not any(k.startswith(prefix_12) for k in r0["store"]["set_keys"])
    assert not any(k.startswith(prefix_12) for k in r0["store"]["get"])
    assert all(prefix_12 not in k for keys in r0["store"]["check"] for k in keys)
    assert all(prefix_12 not in k for w in r0["store"]["wait"] for k in w["keys"])

    # overlapping subgroup [0, 2]: global 0 -> group rank 0, global 2 -> rank 1
    s02_0 = r0["subgroups"]["[0, 2]"]
    s02_2 = r2["subgroups"]["[0, 2]"]
    assert s02_0["name"] == s02_2["name"] and s02_0["name"] != s12_1["name"]
    assert s02_0["pg_rank"] == 0 and s02_2["pg_rank"] == 1
    assert s02_0["adapter_rank"] == 0 and s02_2["adapter_rank"] == 1
    assert s02_0["comm_rank"] == 0 and s02_2["comm_rank"] == 1
    assert s02_0["global_ranks"] == [0, 2]
    assert s02_0["comm_id"] == s02_2["comm_id"]
    assert s02_0["comm_id"] not in (
        s12_1["comm_id"],
        r0["default"]["comm_id"],
        r2["default"]["comm_id"],
    )
    assert r0["store"]["set_keys"].count(key_02) == 1
    assert (
        key_02 not in r2["store"]["set_keys"] and key_02 not in r1["store"]["set_keys"]
    )
    assert key_02 in r2["store"]["get"]
    assert any(key_02 in keys for keys in r2["store"]["check"])
    # non-member global 1 never touches [0,2]
    prefix_02 = f"xoscar/{nonce}/nccl/{fp_02}/t"
    assert not any(k.startswith(prefix_02) for k in r1["store"]["set_keys"])
    assert not any(k.startswith(prefix_02) for k in r1["store"]["get"])
    assert all(prefix_02 not in k for keys in r1["store"]["check"] for k in keys)
    assert all(prefix_02 not in k for w in r1["store"]["wait"] for k in w["keys"])

    # default group continued to be usable after subgroup creation:
    # 3 default allreduce calls on rank 0 (1 default pre-subgroup + 1 after),
    # wait: rank 0 runs default allreduce once before subgroups and once after
    for r in (r0, r1, r2):
        # one default allreduce after the subgroups; subgroup ops only on members
        assert r["nccl_allreduce_count"] >= 2, r
    assert r0["group_names"].count("default") == 1
    assert r0["generation_12"] == 0 and r1["generation_12"] == 1
    assert r0["closed"] and r1["closed"] and r2["closed"]


def test_real_tcpstore_subgroup_missing_member_times_out_bounded():
    results = _run_exchange_workers(3, "missing_member")
    r2 = results[2]
    missing = r2["missing"]
    assert missing["raised"] is not None
    assert missing["is_timeout"]
    assert "timed out" in missing["message"].lower()
    # Root (group rank 0 = global rank 1) is absent in this scenario, so the
    # non-root member times out in the bounded attempt-token wait before any
    # communicator/ID exchange; the error names the attempt-token store key.
    assert "attempt token" in missing["message"] or "nccl_id" in missing["message"]
    assert "5.0" in missing["message"]
    assert missing["elapsed"] < 25.0
    assert missing["elapsed"] >= 3.0
    assert r2["group_registered"] is False
    assert r2["generation"] == 1  # failed attempt consumed generation 0
    # No member published a subgroup NCCL ID: the only participant was the
    # non-root member waiting for the absent coordinator.
    fp_12 = member_fingerprint((1, 2))
    prefix_12 = f"xoscar/{r2['nonce']}/nccl/{fp_12}/t"
    assert not any(
        k.startswith(prefix_12) and k.endswith("/nccl_id")
        for k in r2["store"]["set_keys"]
    )
    # rank 0 and rank 1 never touched the subgroup's keys either.
    for r in (0, 1):
        assert not any(
            k.startswith(f"xoscar/{results[r]['nonce']}/nccl/{fp_12}/")
            for k in results[r]["store"]["set_keys"]
        )
        assert not any(prefix_12 in k for k in results[r]["store"]["get"])
        assert all(
            prefix_12 not in k for w in results[r]["store"]["wait"] for k in w["keys"]
        )


def test_real_tcpstore_missing_server_fails_bounded():
    """Session creation against a port with no server must fail, not hang."""
    port = free_tcp_port()
    start = time.monotonic()
    with pytest.raises(RuntimeError) as excinfo:
        CollectiveSession(
            master_ip="127.0.0.1",
            master_port=port,
            rank=1,
            world_size=2,
            backend="nccl",
            device_id=0,
            timeout=1.0,
        )
    elapsed = time.monotonic() - start
    assert elapsed < 15.0
    message = str(excinfo.value)
    assert str(port) in message
    assert "TCPStore" in message or "host store" in message
