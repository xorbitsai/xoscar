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
"""CPU-only coverage for collective startup and cleanup contracts."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from .. import common, core, process_group, session
from ..backend import nccl_backend
from ..execution import SerialExecutor
from ._nccl_mock import Recorder, make_fake_nccl


def test_missing_cupy_fails_before_rendezvous(monkeypatch):
    monkeypatch.setattr(common, "lazy_import", lambda name: None)
    monkeypatch.setattr(nccl_backend, "cupy", None)
    monkeypatch.setattr(nccl_backend, "lazy_import", lambda name: None)
    assert not common.nccl_available()
    actor = core.RankActor(0, 1, "nccl", device_id=0)
    with pytest.raises(RuntimeError, match="CuPy is required"):
        actor._normalize_runtime_args()
    assert not actor.is_initialized()
    assert actor.group_names() == []
    assert actor.session_nonce() is None
    with pytest.raises(RuntimeError, match="not initialized"):
        actor.process_group("default")


def test_lazy_nccl_maps_and_actor_device(monkeypatch):
    nccl = make_fake_nccl(Recorder())
    used = []
    cuda = SimpleNamespace(
        nccl=nccl, Device=lambda idx: SimpleNamespace(use=lambda: used.append(idx))
    )
    cupy = SimpleNamespace(cuda=cuda)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    monkeypatch.setattr(common, "lazy_import", lambda name: cupy)
    monkeypatch.setattr(nccl_backend, "cupy", cupy)
    monkeypatch.setenv(common.COLLECTIVE_DEVICE_ID_ENV_KEY, "2")
    assert common.nccl_available()
    for key in ("TypeMappingNCCL", "ReduceOpMappingNCCL"):
        monkeypatch.setitem(vars(common), key, None)
        del vars(common)[key]
    assert getattr(common, "TypeMappingNCCL")[np.float32] == nccl.NCCL_FLOAT32
    assert (
        getattr(common, "ReduceOpMappingNCCL")[common.CollectiveReduceOp.SUM]
        == nccl.NCCL_SUM
    )
    actor = core.RankActor(0, 1, "nccl")
    actor._normalize_runtime_args()
    assert actor.device_id() == 2
    actor._ensure_device_context()
    assert used == [2]
    monkeypatch.setattr(nccl, "available", False, raising=False)
    assert not common.nccl_available()
    with pytest.raises(RuntimeError, match="available=False"):
        actor._normalize_runtime_args()


@pytest.mark.parametrize("value", [None, "-1", "invalid"])
def test_invalid_nccl_device_environment(monkeypatch, value):
    key = common.COLLECTIVE_DEVICE_ID_ENV_KEY
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="device_id|COLLECTIVE_DEVICE_ID"):
        core.RankActor(0, 1, "nccl")._normalize_runtime_args()
    assert core._resolve_device_id("nccl", 0, op="init") == 0


@pytest.mark.asyncio
async def test_subgroup_drop_failure_keeps_only_live_groups():
    actor = core.RankActor(0, 2)
    assert not await actor.destroy_process_group("sub")
    group = object()
    groups = {"sub": group}

    def drop(name, timeout):
        raise TimeoutError("draining")

    actor._session = SimpleNamespace(timeout=1, drop=drop, _groups=groups)
    actor.name_to_pg["gloo"]["sub"] = group
    with pytest.raises(TimeoutError, match="draining"):
        await actor.destroy_process_group("sub")
    assert actor.name_to_pg["gloo"]["sub"] is group
    groups.clear()
    with pytest.raises(TimeoutError, match="draining"):
        await actor.destroy_process_group("sub")
    assert "sub" not in actor.name_to_pg["gloo"]


def test_executor_configuration():
    with pytest.raises(TypeError, match="name"):
        SerialExecutor(name=123)
    with pytest.raises(TypeError, match="daemon"):
        SerialExecutor(daemon=1)
    executor = SerialExecutor(name="validation")
    assert executor.name == "validation"
    assert executor.close()


@pytest.mark.parametrize(
    "raw", [b"a\xff", bytearray(b"a\xff"), "a\xff", ["a", -1], (97, 255)]
)
def test_binary_store_result_compatibility(raw):
    # Older bindings do not accept a per-operation deadline and may
    # return strings or signed byte sequences.
    store = SimpleNamespace(
        compare_set=lambda k, old, new: raw, get_recovered=lambda k: raw
    )
    assert (
        session.store_compare_set(store, "decision", b"", b"a\xff", timeout=1)
        == b"a\xff"
    )
    assert session.store_get_recovered(store, "decision") == b"a\xff"


def test_invalid_store_response_is_not_a_commit():
    store = SimpleNamespace(get=lambda key: b"open")
    assert session.store_get_recovered(store, "key") == b"open"
    with pytest.raises(RuntimeError, match="atomic compare_set"):
        session.store_compare_set(store, "key", b"", b"commit")
    for value in (None, ["commit"]):
        store.compare_set = lambda *args: value
        with pytest.raises(RuntimeError, match="unexpected"):
            session.store_compare_set(store, "key", b"", b"commit")
    for value, error in ((["commit"], RuntimeError), ([object()], TypeError)):
        store.get_recovered = lambda key: value
        with pytest.raises(error, match="unexpected"):
            session.store_get_recovered(store, "key")


def test_legacy_store_cleanup_capabilities():
    store = SimpleNamespace()
    assert not session.store_delete_key(store, "key")
    assert session.store_delete_prefix(store, "prefix") == 0
    store.delete_key = lambda key: key == "key"
    store.delete_prefix = lambda prefix: 3 if prefix == "prefix" else 0
    assert session.store_delete_key(store, "key", timeout=1)
    assert session.store_delete_prefix(store, "prefix", timeout=1) == 3


@pytest.mark.parametrize(
    "rank,size,error",
    [
        (False, 2, TypeError),
        (2, 2, ValueError),
        (0, True, TypeError),
        (0, 0, ValueError),
    ],
)
def test_invalid_membership_fails_before_connect(rank, size, error):
    with pytest.raises(error, match="rank|world_size"):
        session.CollectiveSession(
            rank=rank,
            world_size=size,
            backend="gloo",
            master_ip="127.0.0.1",
            master_port=0,
        )
    with pytest.raises(error, match="rank|world_size"):
        process_group.ProcessGroupGloo("127.0.0.1", rank, size)


@pytest.mark.parametrize(
    "members,error",
    [
        (1, TypeError),
        ([1, True], TypeError),
        ([-1, 2], ValueError),
        ([0], ValueError),
        ([2, 2], ValueError),
        ([2, 1], ValueError),
    ],
)
def test_invalid_subgroup_fails_before_connect(members, error):
    with pytest.raises(error, match="global_ranks"):
        process_group.ProcessGroupGloo("127.0.0.1", 0, 2, global_ranks=members)


def test_nccl_abort_only_close_is_idempotent():
    calls = []
    comm = SimpleNamespace(abort=lambda: calls.append("abort"))
    adapter = nccl_backend.NCCLCommunicatorAdapter(
        size=1,
        rank=0,
        comm_id=bytes(128),
        nccl_module=make_fake_nccl(Recorder()),
        cupy_module=object(),
        communicator=comm,
    )
    adapter.close()
    adapter.close()
    assert adapter.closed and adapter.aborted and calls == ["abort"]


@pytest.mark.parametrize("size,rank", [(0, 0), (True, 0), (2, 2), (2, -1)])
def test_nccl_bad_rank_before_loading_runtime(size, rank):
    with pytest.raises(ValueError, match="rank|size"):
        nccl_backend.NCCLCommunicatorAdapter(size=size, rank=rank, comm_id=bytes(128))
