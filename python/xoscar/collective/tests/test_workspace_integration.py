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
"""T08: ProcessGroupGloo owns an ``xp.Workspace`` and reuses scratch capacity.

Real 2-rank Gloo actor pools.  ``reduce`` (non-root temporary) and
``reduce_scatter`` (default copy path) lease scratch space from the group's
workspace; steady-state calls must reuse it (no new allocations), the default
path must never modify ``send_data``, and ``inplace=True`` (Gloo only) runs on
``send_data`` and writes the rank's slice of the send buffer.
"""
from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest

from ... import Actor, actor_ref, create_actor_pool, get_pool_config
from ...context import get_context
from ...utils import is_linux
from ..common import RENDEZVOUS_MASTER_IP_ENV_KEY, RENDEZVOUS_MASTER_PORT_ENV_KEY
from ..core import init_process_group
from ..core import reduce as reduce_public
from ..core import reduce_scatter as reduce_scatter_public
from ..process_group import ProcessGroupGloo
from ._nccl_mock import free_tcp_port


class WorkspaceWorker(Actor):
    def __init__(self, rank, world, port):
        self._rank = rank
        self._world = world
        self._port = port

    async def init(self, timeout=20.0, limit=None):
        os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
        os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(self._port)
        options = ProcessGroupGloo.Options()
        options.gloo_workspace_max_retain_bytes = limit
        await init_process_group(
            self._rank,
            self._world,
            address=self.address,
            timeout=timeout,
            pg_options=options,
        )
        return "ok"

    async def teardown(self):
        from ..core import destroy_process_group

        return await destroy_process_group(address=self.address)

    async def _pg(self):
        ref = await actor_ref(address=self.address, uid="RankActor")
        return await ref.process_group("default")

    def _workspace_type(self):
        return type(getattr(self, "_pg_obj", None)).__name__

    async def pg_info(self):
        pg = await self._pg()
        return {
            "pg_type": type(pg).__name__,
            "is_gloo": isinstance(pg, ProcessGroupGloo),
            "closed": pg.closed,
            "stats": pg.workspace_stats,
        }

    # -- reduce: non-root scratch reuse, input preserved, root output ------
    async def reduce_flow(self, n=1024, warmup=1, repeat=5):
        pg = await self._pg()
        root = 0
        send = (np.arange(n, dtype=np.int32) + self._rank * 100).astype(np.int32)
        send_before = send.copy()
        recv = np.zeros(n, dtype=np.int32)
        expected = sum(
            np.arange(n, dtype=np.int32) + r * 100 for r in range(self._world)
        )

        for _ in range(warmup):
            await reduce_public(send, recv, root=root)
        s1 = dict(pg.workspace_stats)
        for _ in range(repeat):
            await reduce_public(send, recv, root=root)
        s2 = dict(pg.workspace_stats)

        out = {
            "rank": self._rank,
            "stats_after_warmup": s1,
            "stats_after_repeat": s2,
            "send_unchanged": bool(np.array_equal(send, send_before)),
            "recv_equals_expected": bool(np.array_equal(recv, expected)),
        }
        if self._rank != root:
            # non-root output is never touched by Gloo reduce
            out["nonroot_recv_untouched"] = bool(np.all(recv == 0))
        return out

    # -- alternating sizes / dtypes: reuse by byte capacity -----------------
    async def alternate_flow(self, pattern, warmup_rounds=1, rounds=3):
        pg = await self._pg()
        root = 0
        plan = [(np.dtype(dt), n) for dt, n in pattern]

        async def one_round():
            for dtype, n in plan:
                send = np.full(n, self._rank + 1, dtype=dtype)
                recv = np.zeros(n, dtype=dtype)
                await reduce_public(send, recv, root=root)
                if self._rank == root:
                    expected = sum(r + 1 for r in range(self._world))
                    assert bool(np.all(recv == expected)), (dtype, n, recv[:4])

        for _ in range(warmup_rounds):
            await one_round()
        s1 = dict(pg.workspace_stats)
        for _ in range(rounds):
            await one_round()
        s2 = dict(pg.workspace_stats)
        return {
            "rank": self._rank,
            "stats_after_warmup": s1,
            "stats_after_repeat": s2,
            "allocs_stable": s2["allocs"] == s1["allocs"],
            "reuses_grew": s2["reuses"] > s1["reuses"],
        }

    # -- reduce_scatter default (copy) path --------------------------------
    async def reduce_scatter_default(self, counts, warmup=1, repeat=3):
        pg = await self._pg()
        total = sum(counts)
        offset = sum(counts[: self._rank])
        base = np.arange(total, dtype=np.int32)
        send = (base * (self._rank + 1) + self._rank).astype(np.int32)
        expected = sum(base * (r + 1) + r for r in range(self._world))
        recv = np.zeros(counts[self._rank], dtype=np.int32)

        for _ in range(warmup):
            await reduce_scatter_public(send, recv, counts)
        s1 = dict(pg.workspace_stats)
        send_before = send.copy()
        for _ in range(repeat):
            await reduce_scatter_public(send, recv, counts)
        s2 = dict(pg.workspace_stats)
        return {
            "rank": self._rank,
            "stats_after_warmup": s1,
            "stats_after_repeat": s2,
            "send_unchanged": bool(np.array_equal(send, send_before)),
            "recv_ok": bool(
                np.array_equal(recv, expected[offset : offset + counts[self._rank]])
            ),
        }

    # -- reduce_scatter inplace=True (overwrites send; writes rank slice) --
    async def reduce_scatter_inplace(self, counts):
        pg = await self._pg()
        total = sum(counts)
        offset = sum(counts[: self._rank])
        base = np.arange(total, dtype=np.int32)
        send = (base * (self._rank + 1) + self._rank).astype(np.int32)
        original = send.copy()
        expected = sum(base * (r + 1) + r for r in range(self._world))
        recv_view = send[offset : offset + counts[self._rank]]

        before = dict(pg.workspace_stats)
        await reduce_scatter_public(send, recv_view, counts, inplace=True)
        after = dict(pg.workspace_stats)
        return {
            "rank": self._rank,
            "recv_ok": bool(
                np.array_equal(
                    recv_view, expected[offset : offset + counts[self._rank]]
                )
            ),
            "send_overwritten": bool(not np.array_equal(send, original)),
            "workspace_allocs_unchanged": after["allocs"] == before["allocs"],
            "workspace_reuses_unchanged": after["reuses"] == before["reuses"],
            "stats_before": before,
            "stats_after": after,
        }

    # -- close clears the owned workspace ----------------------------------
    async def close_and_report(self, n=1024):
        pg = await self._pg()
        send = np.full(n, self._rank + 1, dtype=np.int32)
        recv = np.zeros(n, dtype=np.int32)
        await reduce_public(send, recv, root=0)
        before = dict(pg.workspace_stats)
        pg.close(timeout=10.0)
        after = dict(pg.workspace_stats)
        return {
            "rank": self._rank,
            "before": before,
            "after": after,
            "closed": pg.closed,
            "rejects": self._rejects(pg, send, recv),
        }

    @staticmethod
    def _rejects(pg, send, recv):
        try:
            pg.allreduce(send, recv)
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"
        return None


async def _setup_pool(world, port):
    envs = [
        {
            RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
            RENDEZVOUS_MASTER_PORT_ENV_KEY: str(port),
        }
        for _ in range(world)
    ]
    pool = await create_actor_pool("127.0.0.1", n_process=world, envs=envs)
    main_addr = pool.external_address
    config = (await get_pool_config(pool.external_address)).as_dict()
    addrs = [a for a in config["mapping"].keys() if a != main_addr]
    assert len(addrs) >= world
    return pool, addrs[:world]


async def _make_workers(ctx, addrs, world, port):
    return [
        await ctx.create_actor(WorkspaceWorker, i, world, port, address=addrs[i])
        for i in range(world)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,allocs", [(0, 3), (4095, 3), (4096, 1)])
async def test_workspace_retention_boundary(limit, allocs):
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        workers = await _make_workers(get_context(), addrs, 2, port)
        await asyncio.gather(*(w.init(limit=limit) for w in workers))
        try:
            root, peer = await asyncio.gather(
                *(w.reduce_flow(n=1024, warmup=1, repeat=2) for w in workers)
            )
            assert root["recv_equals_expected"] and peer["send_unchanged"]
            stats = peer["stats_after_repeat"]
            assert stats["retained_bytes"] <= limit
            assert stats["allocs"] == allocs
            assert stats["reuses"] == 3 - allocs
        finally:
            await asyncio.gather(*(w.teardown() for w in workers))


@pytest.mark.parametrize(
    "limit,error",
    [(True, TypeError), (1.5, TypeError), (-1, ValueError), (2**64, ValueError)],
)
def test_invalid_workspace_limit_before_connect(limit, error):
    options = ProcessGroupGloo.Options()
    options.gloo_workspace_max_retain_bytes = limit
    with pytest.raises(error, match="gloo_workspace_max_retain_bytes"):
        ProcessGroupGloo("127.0.0.1", 0, 2, pg_options=options)


@pytest.mark.asyncio
async def test_reduce_uses_owned_workspace_steady_state_and_preserves_send():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        info = await w1.pg_info()
        assert info["is_gloo"] and info["pg_type"] == "ProcessGroupGloo"
        assert info["stats"] == {
            "allocs": 0,
            "reuses": 0,
            "releases": 0,
            "retained_bytes": 0,
            "peak_retained_bytes": 0,
            "peak_allocated_bytes": 0,
            "buffers": 0,
        }

        r0, r1 = await asyncio.gather(
            w0.reduce_flow(n=1024, warmup=1, repeat=5),
            w1.reduce_flow(n=1024, warmup=1, repeat=5),
        )
        # Both ranks keep send_data intact; the root gets the sum, the
        # non-root output buffer is never touched.
        assert r0["send_unchanged"] and r0["recv_equals_expected"]
        assert r1["send_unchanged"]
        assert r1["recv_equals_expected"] is False
        assert r1["nonroot_recv_untouched"] is True

        # Root reuses caller's recv: no workspace lease at all.
        assert r0["stats_after_repeat"]["allocs"] == 0
        assert r0["stats_after_repeat"]["reuses"] == 0
        # Non-root leases the workspace once and reuses it for every later call.
        s1, s2 = r1["stats_after_warmup"], r1["stats_after_repeat"]
        assert s2["allocs"] == s1["allocs"] == 1, (s1, s2)
        assert s2["reuses"] == s1["reuses"] + 5
        assert s2["retained_bytes"] >= 1024 * 4
        assert s2["peak_allocated_bytes"] >= 1024 * 4
        assert s2["buffers"] >= 1

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_reduce_alternating_sizes_and_dtypes_reuse_workspace_capacity():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        # 4 KiB and 16 KiB capacities, alternating int32/int64/float32/float64.
        pattern = [
            ("int32", 1024),
            ("float32", 1024),
            ("int64", 512),
            ("int32", 4096),
            ("float64", 2048),
        ]
        r0, r1 = await asyncio.gather(
            w0.alternate_flow(pattern, warmup_rounds=1, rounds=3),
            w1.alternate_flow(pattern, warmup_rounds=1, rounds=3),
        )
        # Root still never allocates; non-root reaches steady state after one
        # warmup round and allocates nothing in the following three rounds.
        assert r0["stats_after_repeat"]["allocs"] == 0
        assert r0["allocs_stable"] is True
        assert r1["allocs_stable"] is True, (
            r1["stats_after_warmup"],
            r1["stats_after_repeat"],
        )
        assert r1["reuses_grew"] is True
        assert r1["stats_after_repeat"]["allocs"] <= 2  # at most 4 KiB + 16 KiB buffers
        assert r1["stats_after_repeat"]["peak_allocated_bytes"] >= 16 * 1024

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_close_clears_workspace_and_rejects_new_work():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        r0, r1 = await asyncio.gather(w0.close_and_report(), w1.close_and_report())
        # rank1 (non-root) had retained scratch bytes; close() cleared them.
        assert r1["before"]["retained_bytes"] > 0
        assert r1["before"]["buffers"] >= 1
        assert r1["after"]["retained_bytes"] == 0
        assert r1["after"]["buffers"] == 0
        assert r1["after"]["releases"] >= 1
        assert r1["closed"] is True
        assert r1["rejects"] is not None and "closed" in r1["rejects"]
        assert r0["closed"] is True and r0["rejects"] is not None
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.skipif(
    not is_linux(), reason="Gloo reduce_scatter is only available on Linux"
)
@pytest.mark.asyncio
async def test_reduce_scatter_workspace_copy_path_and_inplace():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        # Unequal Gloo counts ([3, 5]): default copy path preserves send_data,
        # writes only counts[rank] output elements and reuses workspace.
        counts = [3, 5]
        r0, r1 = await asyncio.gather(
            w0.reduce_scatter_default(counts, warmup=1, repeat=3),
            w1.reduce_scatter_default(counts, warmup=1, repeat=3),
        )
        for r in (r0, r1):
            assert r["send_unchanged"] is True
            assert r["recv_ok"] is True
            s1, s2 = r["stats_after_warmup"], r["stats_after_repeat"]
            assert s2["allocs"] == s1["allocs"], (s1, s2)
            assert s2["reuses"] == s1["reuses"] + 3, (s1, s2)
            assert s2["allocs"] >= 1
            assert s2["retained_bytes"] >= sum(counts) * 4

        # Explicit inplace=True: recv is the rank's contiguous slice of send;
        # the result is written into that slice and the send buffer is
        # overwritten without leasing/copying through the workspace.
        i0, i1 = await asyncio.gather(
            w0.reduce_scatter_inplace(counts), w1.reduce_scatter_inplace(counts)
        )
        for r in (i0, i1):
            assert r["recv_ok"] is True
            assert r["send_overwritten"] is True
            assert r["workspace_allocs_unchanged"] is True
            assert r["workspace_reuses_unchanged"] is True

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]
