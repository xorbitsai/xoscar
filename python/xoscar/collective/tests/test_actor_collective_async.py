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
"""Gloo collectives must not block the actor event loop.

Real 2/3-rank Gloo actor pools.  Public collectives are issued from user actor
methods; the ordered executor handles nonblocking TCP and worker calls while
the event loop keeps serving an independent ``PingActor`` and asyncio
heartbeats.  Also covers queued vs running cancellation, timeouts, FIFO after
cancellation, error propagation, PG close during an in-flight call and full
destroy while a cancelled native call is still running on the executor.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import time

import numpy as np
import pytest

from ... import Actor, actor_ref, create_actor_pool, get_pool_config
from ...context import get_context
from .. import core as core_mod
from ..common import (
    RANK_ADDRESS_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)
from ..core import destroy_process_group, init_process_group, new_group
from ..process_group import ProcessGroup
from ._nccl_mock import free_tcp_port


class PingActor(Actor):
    """Independent actor living in the same process as rank 0's RankActor."""

    async def ping(self):
        return "pong"

    async def noop(self):
        return 1


def allreduce_public(*args, **kwargs):
    from ..core import allreduce as _allreduce

    return _allreduce(*args, **kwargs)


class AsyncProbeWorker(Actor):
    def __init__(self, rank, world, port):
        self._rank = rank
        self._world = world
        self._port = port

    async def init(self, timeout=20.0, port=None):
        if port is not None:
            self._port = port
        os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
        os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(self._port)
        await init_process_group(
            self._rank,
            self._world,
            address=self.address,
            timeout=timeout,
        )
        return "ok"

    async def teardown(self, group_name=None):
        return await destroy_process_group(group_name, address=self.address)

    async def _rank_ref(self):
        return await actor_ref(address=self.address, uid="RankActor")

    async def _pg(self):
        ref = await self._rank_ref()
        return await ref.process_group("default")

    # -- heartbeat while a public collective is blocked ---------------
    async def collective_heartbeat(self, n=4, heartbeat=0.01, root=None):
        send = np.full(n, self._rank + 1, dtype=np.int32)
        recv = np.zeros(n, dtype=np.int32)
        ticks = 0
        lags_ms = []
        stop = False

        async def beat():
            nonlocal ticks
            while not stop:
                t0 = time.perf_counter()
                await asyncio.sleep(heartbeat)
                if stop:
                    break
                ticks += 1
                lags_ms.append((time.perf_counter() - t0 - heartbeat) * 1000.0)

        task = asyncio.create_task(beat())
        t0 = time.perf_counter()
        try:
            if root is None:
                await allreduce_public(send, recv)
            else:
                await core_mod.broadcast(send, recv, root=root)
        finally:
            stop = True
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        return {
            "ticks": ticks,
            "elapsed": time.perf_counter() - t0,
            "value": int(recv[0]),
            "lags_ms": lags_ms,
        }

    async def delayed_collective(self, delay, n=4, root=None):
        send = np.full(n, self._rank + 1, dtype=np.int32)
        recv = np.zeros(n, dtype=np.int32)
        await asyncio.sleep(delay)
        if root is None:
            await allreduce_public(send, recv)
        else:
            await core_mod.broadcast(send, recv, root=root)
        return int(recv[0])

    # -- queued vs running cancellation through the public API --------
    async def cancel_flow_leader(self):
        pg = await self._pg()
        send = np.full(4, 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)

        async def call():
            output = np.zeros_like(recv)
            await allreduce_public(send, output)
            return int(output[0])

        async def wait_for(predicate, what):
            for _ in range(5000):
                if predicate():
                    return
                await asyncio.sleep(0.002)
            raise AssertionError(f"timed out waiting for {what}")

        # Submit directly so the RankActor lock stays available for the
        # queued public call while the first operation is being cancelled.
        first = asyncio.create_task(pg.run_async(pg.allreduce, send, recv))
        await wait_for(
            lambda: pg._executor is not None
            and pg._executor.stats()["states"]["running"] == 1,
            "first native call to start",
        )
        first.cancel()
        ex = pg._executor
        await wait_for(
            lambda: ex.stats()["running_cancelled"] == 1, "running cancel count"
        )

        assert not first.done()
        second = asyncio.create_task(call())
        await wait_for(
            lambda: ex.stats()["states"]["queued"] == 1, "second call to queue"
        )
        assert ex.stats()["states"]["running"] == 1
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        await wait_for(
            lambda: ex.stats()["queued_cancelled"] == 1, "queued cancel count"
        )
        assert ex.pending_count == 1  # only the still-running first native call

        # A third call queues behind the first native call and must execute
        # strictly after it; it is matched by rank 1's second collective.
        third = asyncio.create_task(call())
        await wait_for(lambda: ex.stats()["states"]["queued"] == 1, "third queued")
        with pytest.raises(asyncio.CancelledError):
            await first
        assert recv.tolist() == [3] * 4
        value = await asyncio.wait_for(third, timeout=20.0)
        await wait_for(lambda: ex.pending_count == 0, "executor to drain")
        stats = ex.stats()
        return {"value": value, "stats": stats}

    async def cancel_flow_follower(self, delay=1.0):
        send = np.full(4, 2, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await asyncio.sleep(delay)
        await allreduce_public(send, recv)
        first = int(recv[0])
        recv.fill(0)
        await allreduce_public(send, recv)
        return {"first": first, "second": int(recv[0])}

    # -- timeout cancellation (wait_for) + recovery --------------------
    async def timeout_leader(self, timeout=0.2):
        pg = await self._pg()
        send = np.full(4, 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(allreduce_public(send, recv), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
        else:
            timed_out = False
        waited = time.perf_counter() - t0
        # wait_for must wait for native completion before raising. Reuse
        # both buffers immediately, with a different input for the next call.
        cancelled_recv = recv.tolist()
        send.fill(5)
        recv.fill(777)
        await allreduce_public(send, recv)
        ex = pg._executor
        return {
            "timed_out": timed_out,
            "waited": waited,
            "value": int(recv[0]),
            "stats": ex.stats() if ex is not None else None,
            "cancelled_recv": cancelled_recv,
        }

    async def timeout_follower(self, delay=0.7):
        send = np.full(4, 2, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await asyncio.sleep(delay)
        await allreduce_public(send, recv)
        first = int(recv[0])
        recv.fill(0)
        await allreduce_public(send, recv)
        return {"first": first, "second": int(recv[0])}

    # -- error propagation through the executor + recovery -------------
    async def error_then_recover(self):
        pg = await self._pg()
        bad_send = np.arange(8, dtype=np.int32)[::2]
        recv = np.zeros(4, dtype=np.int32)
        error = None
        try:
            await allreduce_public(bad_send, recv)
        except Exception as e:  # noqa: BLE001 - reporting to the test
            error = f"{type(e).__name__}: {e}"
        send = np.full(4, self._rank + 1, dtype=np.int32)
        out = np.zeros(4, dtype=np.int32)
        await allreduce_public(send, out)
        ex = pg._executor
        return {
            "error": error,
            "value": int(out[0]),
            "stats": ex.stats() if ex is not None else None,
            "alive": ex.worker_alive if ex is not None else None,
        }

    # -- PG close while a native call is in flight -----------------
    async def close_during_inflight_leader(self):
        ref = await self._rank_ref()
        pg = await ref.process_group("default")
        send = np.full(4, 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        task = asyncio.create_task(allreduce_public(send, recv))
        for _ in range(5000):
            if (
                pg._executor is not None
                and pg._executor.stats()["states"]["running"] == 1
            ):
                break
            await asyncio.sleep(0.002)
        else:
            raise AssertionError("collective never started on the executor")
        ex = pg._executor
        t0 = time.perf_counter()
        pg.close(timeout=10.0)  # blocks until the in-flight call drains
        elapsed = time.perf_counter() - t0
        await asyncio.wait_for(task, timeout=10.0)
        value = int(recv[0])
        rejected = None
        try:
            await allreduce_public(send, recv)
        except Exception as e:  # noqa: BLE001
            rejected = f"{type(e).__name__}: {e}"
        return {
            "elapsed": elapsed,
            "value": value,
            "alive": ex.worker_alive,
            "closed": pg.closed,
            "rejected": rejected,
            "stats": ex.stats(),
        }

    async def close_during_inflight_follower(self, delay=0.4):
        send = np.full(4, 2, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await asyncio.sleep(delay)
        await allreduce_public(send, recv)
        return int(recv[0])

    # -- public destroy is offloaded and drains in-flight work ---------
    async def destroy_offloop_leader(self):
        ref = await self._rank_ref()
        pg = await ref.process_group("default")
        send = np.full(4, 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        task = asyncio.create_task(allreduce_public(send, recv))
        for _ in range(5000):
            if (
                pg._executor is not None
                and pg._executor.stats()["states"]["running"] == 1
            ):
                break
            await asyncio.sleep(0.002)
        else:
            raise AssertionError("collective never started on the executor")
        ticks = 0
        lags = []
        stop = False

        async def beat():
            nonlocal ticks
            while not stop:
                t0 = time.perf_counter()
                await asyncio.sleep(0.01)
                if stop:
                    break
                ticks += 1
                lags.append((time.perf_counter() - t0 - 0.01) * 1000.0)

        hb = asyncio.create_task(beat())
        t0 = time.perf_counter()
        destroyed = await destroy_process_group(address=self.address)
        elapsed = time.perf_counter() - t0
        stop = True
        hb.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb
        await asyncio.wait_for(task, timeout=10.0)
        return {
            "destroyed": destroyed,
            "elapsed": elapsed,
            "ticks": ticks,
            "lags_ms": lags,
            "value": int(recv[0]),
            "env": os.environ.get(RANK_ADDRESS_ENV_KEY),
        }

    async def destroy_offloop_follower(self, delay=0.5):
        send = np.full(4, 2, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await asyncio.sleep(delay)
        await allreduce_public(send, recv)
        return int(recv[0])

    # -- full destroy after cancelling a running native call -------
    async def cancel_then_destroy(self):
        ref = await self._rank_ref()
        pg = await ref.process_group("default")
        send = np.full(4, 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        task = asyncio.create_task(allreduce_public(send, recv))
        for _ in range(5000):
            if (
                pg._executor is not None
                and pg._executor.stats()["states"]["running"] == 1
            ):
                break
            await asyncio.sleep(0.002)
        else:
            raise AssertionError("collective never started on the executor")
        ex = pg._executor
        task.cancel()
        await asyncio.sleep(0)  # Let the first cancellation reach the worker wait.
        assert not task.done(), "the first cancellation released the buffers early"
        task.cancel()
        t0 = time.perf_counter()
        destroy = asyncio.create_task(destroy_process_group(address=self.address))
        with pytest.raises(asyncio.CancelledError):
            await task
        send.fill(555)
        recv.fill(777)
        destroyed = await destroy
        assert recv.tolist() == [777] * 4
        elapsed = time.perf_counter() - t0
        return {
            "destroyed": destroyed,
            "elapsed": elapsed,
            "alive": ex.worker_alive,
            "closed": pg.closed,
            "env": os.environ.get(RANK_ADDRESS_ENV_KEY),
            "cache_len": len(core_mod._actor_ref_cache),
            "generations": list(core_mod._rank_actor_generations),
            "stats": ex.stats(),
        }

    async def cancel_then_destroy_follower(self, delay=0.5):
        send = np.full(4, 2, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await asyncio.sleep(delay)
        await allreduce_public(send, recv)
        return int(recv[0])

    # -- new_group blocking wait is offloaded --------------------------
    async def new_group_with_timeout(self, ranks, timeout=3.0):
        opts = ProcessGroup.Options()
        opts.timeout = timeout
        try:
            return await new_group(ranks, opts)
        except Exception as e:  # noqa: BLE001 - reported to the test
            return f"{type(e).__name__}: {e}"

    async def group_names(self):
        ref = await self._rank_ref()
        return await ref.group_names()


# ---------------------------------------------------------------------------
# pool helpers
# ---------------------------------------------------------------------------
async def _setup_pool(world, port, timeout_env=None):
    envs = [
        {
            RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
            RENDEZVOUS_MASTER_PORT_ENV_KEY: str(port),
        }
        for _ in range(world)
    ]
    if timeout_env is not None:
        for e in envs:
            e["COLLECTIVE_TIMEOUT"] = str(timeout_env)
    pool = await create_actor_pool("127.0.0.1", n_process=world, envs=envs)
    main_addr = pool.external_address
    config = (await get_pool_config(pool.external_address)).as_dict()
    addrs = [a for a in config["mapping"].keys() if a != main_addr]
    assert len(addrs) >= world
    return pool, addrs[:world]


async def _make_workers(ctx, addrs, world, port):
    return [
        await ctx.create_actor(AsyncProbeWorker, i, world, port, address=addrs[i])
        for i in range(world)
    ]


# ---------------------------------------------------------------------------
# Async collective tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root", [None, 0, 1], ids=["allreduce", "broadcast-send", "broadcast-recv"]
)
async def test_public_collective_keeps_loop_and_other_actors_responsive(root):
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())
        # Independent actor in the same process as rank 0's RankActor.
        ping = await ctx.create_actor(PingActor, address=addrs[0])
        assert await ping.ping() == "pong"  # warm the RPC path

        hb_task = asyncio.create_task(w0.collective_heartbeat(root=root))
        delay_task = asyncio.create_task(w1.delayed_collective(1.2, root=root))
        await asyncio.sleep(0.2)

        # While rank 0 is blocked in Gloo waiting for the delayed rank 1, an
        # asyncio task in the main test loop and an independent Actor in rank
        # 0's process (same event loop as RankActor) must both respond.
        t0 = time.perf_counter()
        assert await asyncio.wait_for(ping.ping(), timeout=3.0) == "pong"
        ping_elapsed = time.perf_counter() - t0
        assert (
            ping_elapsed < 0.5
        ), f"independent Actor ping took {format(ping_elapsed, '.3f')}s"
        assert not hb_task.done(), "collective finished before the delayed peer"

        hb = await asyncio.wait_for(hb_task, timeout=20.0)
        v1 = await asyncio.wait_for(delay_task, timeout=20.0)
        expected = 3 if root is None else root + 1
        assert hb["value"] == expected and v1 == expected
        assert hb["elapsed"] >= 0.5, hb["elapsed"]
        # ~1.2s / 10ms = ~120 ticks if the event loop stayed free; a blocked
        # loop would yield 0-1 ticks and a huge lag sample.
        assert hb["ticks"] >= 20, f"heartbeat only ticked {hb['ticks']} times"
        lags = sorted(hb["lags_ms"])
        p95 = lags[min(len(lags) - 1, int(0.95 * (len(lags) - 1)))]
        assert p95 < 250.0, f"event-loop lag P95 {format(p95, '.1f')}ms while Gloo ran"

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_init_blocking_rendezvous_wait_does_not_block_event_loop():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        ping = await ctx.create_actor(PingActor, address=addrs[0])
        assert await ping.ping() == "pong"

        # Rank 0's TCPStore / nonce exchange blocks until rank 1 joins; that
        # waiting must happen off the actor event loop.
        init0 = asyncio.create_task(w0.init(timeout=20.0))
        await asyncio.sleep(0.25)
        assert not init0.done(), "rank 0 init finished without its peer"
        t0 = time.perf_counter()
        assert await asyncio.wait_for(ping.ping(), timeout=3.0) == "pong"
        elapsed = time.perf_counter() - t0
        assert (
            elapsed < 0.5
        ), f"ping during blocking init took {format(elapsed, '.3f')}s"
        assert not init0.done()

        assert await asyncio.wait_for(w1.init(timeout=20.0), timeout=20.0) == "ok"
        assert await asyncio.wait_for(init0, timeout=20.0) == "ok"
        check = await asyncio.gather(w0.error_then_recover(), w1.error_then_recover())
        assert [c["value"] for c in check] == [3, 3]

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_new_group_blocking_connect_does_not_block_event_loop():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(3, port, timeout_env=3.0)
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 3, port)
        await asyncio.gather(*[w.init(timeout=3.0) for w in workers])
        ping = await ctx.create_actor(PingActor, address=addrs[0])
        assert await ping.ping() == "pong"

        # Only rank 0 calls new_group([0, 2]); rank 2 never participates, so
        # connectFullMesh blocks until the 3s Gloo timeout.  The wait must be
        # off the event loop: the independent PingActor keeps answering.
        t0 = time.perf_counter()
        ng_task = asyncio.create_task(workers[0].new_group_with_timeout([0, 2], 3.0))
        await asyncio.sleep(0.3)
        assert not ng_task.done(), "new_group did not wait for the missing member"
        p0 = time.perf_counter()
        assert await asyncio.wait_for(ping.ping(), timeout=3.0) == "pong"
        ping_elapsed = time.perf_counter() - p0
        assert (
            ping_elapsed < 0.5
        ), f"ping during blocking new_group took {format(ping_elapsed, '.3f')}s"
        assert not ng_task.done()

        res = await asyncio.wait_for(ng_task, timeout=30.0)
        waited = time.perf_counter() - t0
        assert isinstance(res, str) and "Error" in res, res
        assert waited >= 1.5, f"new_group failed only after {format(waited, '.2f')}s"
        assert await workers[0].group_names() == ["default"]

        # default group still works after the failed subgroup attempt
        vals = await asyncio.gather(*[w.error_then_recover() for w in workers])
        assert [v["value"] for v in vals] == [6, 6, 6]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3


@pytest.mark.asyncio
async def test_public_cancellation_queued_vs_running_and_fifo_order():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        leader, follower = await asyncio.gather(
            w0.cancel_flow_leader(), w1.cancel_flow_follower(1.0)
        )
        assert leader["value"] == 3
        assert follower == {"first": 3, "second": 3}
        stats = leader["stats"]
        assert stats["submitted"] == 3
        assert stats["completed"] == 1
        assert stats["cancelled"] == 2
        assert stats["queued_cancelled"] == 1
        assert stats["running_cancelled"] == 1
        assert stats["pending"] == 0
        assert stats["states"] == {
            "queued": 0,
            "running": 0,
            "done": 1,
            "cancelled": 2,
        }
        # After the FIFO-ordered work drained, the group still serves calls.
        check = await asyncio.gather(w0.error_then_recover(), w1.error_then_recover())
        assert [c["value"] for c in check] == [3, 3]
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_public_wait_for_timeout_cancels_running_call_and_recovers():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        leader, follower = await asyncio.gather(
            w0.timeout_leader(0.2), w1.timeout_follower(0.7)
        )
        assert leader["timed_out"] is True
        assert leader["waited"] >= 0.15
        assert leader["value"] == 7
        assert leader["cancelled_recv"] == [3, 3, 3, 3]
        assert follower == {"first": 3, "second": 7}
        stats = leader["stats"]
        assert stats["running_cancelled"] == 1
        assert stats["completed"] == 1
        assert stats["pending"] == 0
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_gloo_validation_error_propagates_through_executor_and_recovers():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        r0, r1 = await asyncio.gather(w0.error_then_recover(), w1.error_then_recover())
        for res in (r0, r1):
            assert res["error"] is not None
            assert "ValueError" in res["error"], res["error"]
            assert res["value"] == 3
            assert res["alive"] is True
            assert res["stats"]["pending"] == 0
            assert res["stats"]["completed"] == 1
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_pg_close_waits_for_inflight_native_call_then_rejects_work():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        leader, follower = await asyncio.gather(
            w0.close_during_inflight_leader(),
            w1.close_during_inflight_follower(0.4),
        )
        assert follower == 3
        # close() blocked until the in-flight native call (delayed by rank 1)
        # returned; it did not free the context underneath the worker thread.
        assert leader["elapsed"] >= 0.15, leader["elapsed"]
        assert leader["value"] == 3
        assert leader["closed"] is True
        assert leader["alive"] is False
        assert leader["stats"]["pending"] == 0
        assert leader["stats"]["completed"] == 1
        assert leader["rejected"] is not None and "closed" in leader["rejected"]
        # The session-owned default group was closed directly: teardown must
        # stay idempotent and succeed on both ranks.
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_full_destroy_waits_for_cancelled_running_call_and_reinit_works():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        leader, follower = await asyncio.gather(
            w0.cancel_then_destroy(), w1.cancel_then_destroy_follower(0.5)
        )
        assert follower == 3
        assert leader["destroyed"] is True
        assert leader["elapsed"] >= 0.2, leader["elapsed"]
        assert leader["alive"] is False
        assert leader["closed"] is True
        assert leader["env"] is None
        assert leader["cache_len"] == 0
        assert leader["generations"] == []
        assert leader["stats"]["running_cancelled"] == 1
        assert leader["stats"]["pending"] == 0
        # rank 1 still has its session; tear it down normally.
        assert await w1.teardown() is True

        # Re-initialize both ranks (same port) and verify collectives + cache.
        assert await asyncio.gather(w0.init(), w1.init()) == ["ok", "ok"]
        r0, r1 = await asyncio.gather(w0.error_then_recover(), w1.error_then_recover())
        assert r0["value"] == 3 and r1["value"] == 3
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_destroy_process_group_offloads_drain_and_keeps_actor_responsive():
    """Public destroy drains in-flight Gloo work off the actor event loop.

    While rank 0 awaits destroy_process_group() (waiting for the delayed peer
    so its in-flight allreduce can finish), an independent PingActor in the
    same process as RankActor and an asyncio heartbeat must keep responding.
    The in-flight collective must complete successfully (not be rejected as a
    "new" request), and the session must be fully torn down afterwards.
    """
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())
        ping = await ctx.create_actor(PingActor, address=addrs[0])
        assert await ping.ping() == "pong"

        leader_task = asyncio.create_task(w0.destroy_offloop_leader())
        follower_task = asyncio.create_task(w1.destroy_offloop_follower(0.5))
        await asyncio.sleep(0.12)
        assert not leader_task.done(), "destroy returned before the peer matched"
        p0 = time.perf_counter()
        assert await asyncio.wait_for(ping.ping(), timeout=3.0) == "pong"
        ping_elapsed = time.perf_counter() - p0
        assert (
            ping_elapsed < 0.5
        ), f"ping during destroy took {format(ping_elapsed, '.3f')}s"
        assert not leader_task.done()

        leader = await asyncio.wait_for(leader_task, timeout=20.0)
        follower = await asyncio.wait_for(follower_task, timeout=20.0)
        assert follower == 3
        assert leader["destroyed"] is True
        assert leader["value"] == 3
        assert leader["elapsed"] >= 0.25, leader["elapsed"]
        assert leader["ticks"] >= 5, f"heartbeat only ticked {leader['ticks']} times"
        assert leader["env"] is None
        assert await w1.teardown() is True
        # Re-init on the same port after the offloaded teardown, then clean up.
        assert await asyncio.gather(w0.init(), w1.init()) == ["ok", "ok"]
        vals = await asyncio.gather(w0.error_then_recover(), w1.error_then_recover())
        assert [v["value"] for v in vals] == [3, 3]
        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]
