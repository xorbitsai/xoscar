# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""T17e regression tests: wrong arguments fail loudly; old positional calls work.

Two groups of tests:

* ``test_public_api_old_positional_calls`` runs on **both** baseline and fixed
  builds: it invokes the public async API using only the historical positional
  argument order for all eight operators and checks results.
* The argument-policy tests are feature-detected on the presence of the shared
  validation layer (T04, ``xoscar.collective.utils.resolve_buffer`` /
  ``validate_*``).  They are skipped with a concrete reason on baseline builds
  that predate it and run strictly on the integrated candidate:

  - ``group_name=None`` normalises to ``"default"``; unknown groups raise
    ``ValueError``; non-string group names raise ``TypeError``;
  - Gloo ``stream is not None`` raises ``ValueError`` (stream is NCCL-only);
  - invalid ``root`` / ``counts`` / ``algorithm`` raise before any native call;
  - ``new_group`` invalid inputs raise ``TypeError``/``ValueError`` (not assert);
  - NCCL: non-zero ``tag``, ``inplace=True`` for reduce_scatter and Gloo-only
    ``BCUBE`` raise; runtime-skipped with a concrete reason when the machine
    has neither 2 GPUs nor the multi-rank-on-one-GPU NCCL recipe.

The NCCL test is marked ``cuda`` (picked up by the GPU CI job selector
``pytest -m "cuda or nixl"``); the Gloo policy tests are CPU-only.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from typing import Mapping

import numpy as np
import pytest

from ... import Actor, create_actor_pool, get_pool_config
from ...context import get_context
from ...utils import is_linux
from ..common import (
    RANK_ADDRESS_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)
from ..core import (
    allgather,
    allreduce,
    alltoall,
    broadcast,
    gather,
    init_process_group,
    new_group,
    reduce,
    reduce_scatter,
    scatter,
)
from ._helpers import gpu_count, require_cuda

pytestmark = pytest.mark.collective

try:  # validation layer (T04) is absent on baseline
    from .. import utils as _collective_utils

    _HAS_VALIDATION = any(
        hasattr(_collective_utils, name)
        for name in ("resolve_buffer", "validate_reduce", "validate_allreduce")
    )
except Exception:  # pragma: no cover
    _HAS_VALIDATION = False

try:
    _ALLREDUCE_PARAMS: Mapping[str, inspect.Parameter] = inspect.signature(
        allreduce
    ).parameters
except (TypeError, ValueError):  # pragma: no cover
    _ALLREDUCE_PARAMS = {}
_HAS_ALGORITHM_KW = "algorithm" in _ALLREDUCE_PARAMS

try:
    from ..core import reduce_scatter as _public_reduce_scatter

    _HAS_INPLACE_KW = "inplace" in inspect.signature(_public_reduce_scatter).parameters
except Exception:  # pragma: no cover
    _HAS_INPLACE_KW = False


def _policy_reason() -> str:
    return (
        "T04/T17e validation layer not present in this build "
        "(skipped on baseline; runs on the integrated candidate)"
    )


class PositionalActor(Actor):
    """Call every public operator with the legacy positional arguments."""

    def __init__(self, rank, world, *args, **kwargs):
        self._rank = rank
        self._world = world

    async def init(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world, "gloo")

    async def run(self):
        from ..common import AllReduceAlgorithm, CollectiveReduceOp

        r = self._rank
        op = CollectiveReduceOp.SUM
        # allreduce(send, recv, op, tag, group_name, stream)
        send = np.array([r + 1, r + 2], dtype=np.int32)
        recv = np.zeros_like(send)
        await allreduce(send, recv, op, 0, "default", None)
        np.testing.assert_array_equal(recv, np.array([3, 5], dtype=np.int32))
        # allreduce with explicit algorithm keyword (new kw-only argument; old
        # positional call above must still work).
        if _HAS_ALGORITHM_KW:
            recv2 = np.zeros_like(send)
            await allreduce(
                send,
                recv2,
                op,
                0,
                "default",
                None,
                algorithm=AllReduceAlgorithm.BCUBE,
            )
            np.testing.assert_array_equal(recv2, recv)

        # reduce(send, recv, op, root, tag, group_name, stream)
        recv = np.full_like(send, -7)
        await reduce(send, recv, op, 0, 0, "default", None)
        if r == 0:
            np.testing.assert_array_equal(recv, np.array([3, 5], dtype=np.int32))
        else:
            np.testing.assert_array_equal(recv, np.full_like(send, -7))

        # gather(send, recv, root, tag, group_name, stream)
        recv = np.full(4, -5, dtype=np.int32)
        await gather(send, recv, 0, 0, "default", None)
        if r == 0:
            np.testing.assert_array_equal(recv, np.array([1, 2, 2, 3], dtype=np.int32))
        else:
            np.testing.assert_array_equal(recv, np.full(4, -5, dtype=np.int32))

        # allgather(send, recv, tag, group_name, stream)
        recv = np.full(4, -1, dtype=np.int32)
        await allgather(send, recv, 0, "default", None)
        np.testing.assert_array_equal(recv, np.array([1, 2, 2, 3], dtype=np.int32))

        # scatter(send_list, recv, root, tag, group_name, stream) — guard-backed
        # views keep the baseline T01 path memory-safe (see test_core.py).
        chunk = 2
        P = 2
        if r == 0:
            backings = []
            for i in range(P):
                backing = np.zeros(P * chunk, dtype=np.int32)
                backing[:chunk] = [10 + i * 2, 11 + i * 2]
                backings.append(backing)
            send_list = [b[:chunk] for b in backings]
        else:
            send_list = [np.zeros(chunk, dtype=np.int32) for _ in range(P)]
        recv_backing = np.zeros(P * chunk, dtype=np.int32)
        recv = recv_backing[:chunk]
        await scatter(send_list, recv, 0, 0, "default", None)
        expected = [10, 11] if r == 0 else [12, 13]
        np.testing.assert_array_equal(recv, np.array(expected, dtype=np.int32))

        # reduce_scatter(send, recv, recv_elems, op, group_name, stream)
        if is_linux():
            send_rs = np.array([r + 1, r + 2, r + 3, r + 4], dtype=np.int32)
            recv_rs = np.zeros(2, dtype=np.int32)
            await reduce_scatter(send_rs, recv_rs, [2, 2], op, "default", None)
            np.testing.assert_array_equal(
                recv_rs,
                np.array([3, 5] if r == 0 else [7, 9], dtype=np.int32),
            )

        # alltoall(send, recv, tag, group_name, stream)
        send_a2a = np.full(2, r + 1, dtype=np.float32)
        recv_a2a = np.zeros(2, dtype=np.float32)
        await alltoall(send_a2a, recv_a2a, 0, "default", None)
        np.testing.assert_array_equal(recv_a2a, np.array([1.0, 2.0], dtype=np.float32))

        # broadcast(send, recv, root, tag, group_name, stream)
        bsend = (
            np.array([9, 8], dtype=np.int32) if r == 0 else np.zeros(2, dtype=np.int32)
        )
        brecv = np.zeros(2, dtype=np.int32)
        await broadcast(bsend, brecv, 0, 0, "default", None)
        np.testing.assert_array_equal(brecv, np.array([9, 8], dtype=np.int32))
        return {"rank": r, "ok": True}


class PolicyActor(Actor):
    """Argument-policy checks that only run on builds with the validation layer."""

    def __init__(self, rank, world, *args, **kwargs):
        self._rank = rank
        self._world = world

    async def init(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world, "gloo")

    async def run(self):
        from ..common import AllReduceAlgorithm, CollectiveReduceOp

        r = self._rank
        op = CollectiveReduceOp.SUM
        send = np.array([r + 1, r + 2], dtype=np.int32)
        recv = np.zeros_like(send)

        # group_name=None normalises to the default group and still works.
        await allreduce(send, recv, group_name=None)
        np.testing.assert_array_equal(recv, np.array([3, 5], dtype=np.int32))

        # Gloo stream is NCCL-only: fail loudly instead of ignoring it.
        with pytest.raises(ValueError, match="(?i)stream"):
            await allreduce(send, recv, stream=object())

        # Unknown group -> ValueError naming the group (not a raw KeyError).
        with pytest.raises(ValueError):
            await allreduce(send, recv, group_name="no-such-group")

        # Invalid group name type -> TypeError.
        with pytest.raises(TypeError):
            await allreduce(send, recv, group_name=123)

        # Invalid root must be rejected before any native call.
        recv_reduce = np.zeros_like(send)
        for bad_root in (7, -1, "0"):
            with pytest.raises((ValueError, TypeError)):
                await reduce(send, recv_reduce, op=op, root=bad_root)

        # Invalid counts for reduce_scatter (Linux Gloo) rejected before native.
        if is_linux():
            rs_send = np.arange(4, dtype=np.int32)
            rs_recv = np.zeros(2, dtype=np.int32)
            for bad_counts in ([2, 1], [2, 3], [2, -1], [2]):
                with pytest.raises((ValueError, TypeError)):
                    await reduce_scatter(
                        rs_send, rs_recv, bad_counts, group_name="default"
                    )

        # Invalid algorithm values fail loudly; BCUBE is a valid Gloo choice.
        if _HAS_ALGORITHM_KW:
            for bad_algo in ("not-an-algorithm", 999, object()):
                with pytest.raises((ValueError, TypeError)):
                    await allreduce(send, recv, algorithm=bad_algo)
            await allreduce(
                send, recv, op, 0, "default", None, algorithm=AllReduceAlgorithm.BCUBE
            )
            np.testing.assert_array_equal(recv, np.array([3, 5], dtype=np.int32))

        # new_group validation uses typed errors, not assert.
        for bad_ranks in ([0, 0], [0, 99], "default", [-1, 0]):
            with pytest.raises((ValueError, TypeError)):
                await new_group(bad_ranks)
        return {"rank": r, "ok": True}


class NcclPolicyActor(Actor):
    def __init__(self, rank, world, *args, **kwargs):
        self._rank = rank
        self._world = world

    async def init(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world, "nccl", device_id=0)

    async def run(self):
        import cupy as cp

        from ..common import AllReduceAlgorithm

        send = cp.asarray([self._rank + 1, self._rank + 2], dtype=cp.int32)
        recv = cp.zeros(2, dtype=cp.int32)

        # NCCL ignores the Gloo tag: non-zero tag must fail loudly.
        for call in (
            lambda: allreduce(send, recv, tag=7, group_name="default"),
            lambda: reduce(send, recv, root=0, tag=7, group_name="default"),
            lambda: broadcast(send, recv, root=0, tag=7, group_name="default"),
            lambda: allgather(send, recv, tag=7, group_name="default"),
            lambda: gather(send, recv, root=0, tag=7, group_name="default"),
            lambda: scatter([send, send], recv, root=0, tag=7, group_name="default"),
            lambda: alltoall(send, recv, tag=7, group_name="default"),
        ):
            with pytest.raises((ValueError, TypeError)):
                await call()

        # Gloo-only BCUBE on NCCL -> clear capability error.
        with pytest.raises((NotImplementedError, ValueError)):
            await allreduce(
                send, recv, algorithm=AllReduceAlgorithm.BCUBE, group_name="default"
            )

        # reduce_scatter inplace is Gloo-only.
        if _HAS_INPLACE_KW:
            rs = cp.arange(4, dtype=cp.int32)
            rs_out = cp.zeros(2, dtype=cp.int32)
            with pytest.raises((NotImplementedError, ValueError)):
                await reduce_scatter(
                    rs, rs_out, [2, 2], inplace=True, group_name="default"
                )
        return {"rank": self._rank, "ok": True}


async def _run_two_rank_actor(actor_cls, unused_tcp_port, envs_extra=None, **kwargs):
    envs = []
    for _ in range(2):
        env = {
            RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
            RENDEZVOUS_MASTER_PORT_ENV_KEY: str(unused_tcp_port),
        }
        if envs_extra:
            env.update(envs_extra)
        envs.append(env)
    pool = await create_actor_pool("127.0.0.1", n_process=2, envs=envs)
    try:
        config = (await get_pool_config(pool.external_address)).as_dict()
        addrs = list(config["mapping"].keys())
        addrs.remove(pool.external_address)
        ctx = get_context()
        actors = [
            await ctx.create_actor(actor_cls, rank, 2, address=addrs[rank], **kwargs)
            for rank in range(2)
        ]
        await asyncio.gather(*[actor.init() for actor in actors])
        return await asyncio.gather(*[actor.run() for actor in actors])
    finally:
        await pool.stop()


@pytest.mark.asyncio
async def test_public_api_old_positional_calls(unused_tcp_port):
    """Historical positional argument order still works for all eight ops."""
    results = await _run_two_rank_actor(PositionalActor, unused_tcp_port)
    assert [r["rank"] for r in results] == [0, 1]
    assert all(r["ok"] for r in results)


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_VALIDATION, reason=_policy_reason())
async def test_gloo_public_argument_policy(unused_tcp_port):
    results = await _run_two_rank_actor(PolicyActor, unused_tcp_port)
    assert all(r["ok"] for r in results)


_NCCL_POLICY_SKIP = None
if not _HAS_VALIDATION:
    _NCCL_POLICY_SKIP = _policy_reason()
elif gpu_count() < 2 and os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE") != "1":
    _NCCL_POLICY_SKIP = (
        "NCCL argument-policy test needs 2 GPUs or the single-GPU multi-rank "
        "recipe (NCCL_MULTI_RANK_GPU_ENABLE=1 with all ranks on device 0)"
    )


@pytest.mark.asyncio
@require_cuda(1, require_nccl=True)
@pytest.mark.skipif(_NCCL_POLICY_SKIP is not None, reason=str(_NCCL_POLICY_SKIP))
async def test_nccl_public_argument_policy(unused_tcp_port):
    """NCCL ignores Gloo-only parameters; they must fail loudly instead."""
    envs_extra = {
        "COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR": "0",
        "NCCL_MULTI_RANK_GPU_ENABLE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    results = await _run_two_rank_actor(
        NcclPolicyActor, unused_tcp_port, envs_extra=envs_extra
    )
    assert all(r["ok"] for r in results)
