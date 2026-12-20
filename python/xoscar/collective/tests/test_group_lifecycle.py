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
"""Process-group / session lifecycle tests with real Gloo actors.

Runs on Windows (Gloo libuv + C++ TCPStore) and WSL/Linux (Gloo TCP): every
session owns a real C++ TCPStore, so these tests exercise the real store,
connectFullMesh, group registry, generation counters, env tracking, re-init on
the same and on a new port, failure rollback, missing-member timeouts, actor
destroy/recreate and thread/handle accounting.  No test here is skipped on
Windows; NCCL GPU coverage lives in ``test_nccl_gpu.py``.
"""
from __future__ import annotations

import asyncio
import os
import socket
import threading
import time

import numpy as np
import pytest

from ... import (
    Actor,
    actor_ref,
    create_actor_pool,
    destroy_actor,
    get_pool_config,
    has_actor,
)
from ...context import get_context
from .. import core as collective_core
from ..common import (
    RANK_ADDRESS_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
)
from ..core import RankActor, destroy_process_group, init_process_group, new_group
from ..process_group import ProcessGroup, ProcessGroupGloo, ProcessGroupNCCL
from ..session import CollectiveSession
from ._nccl_mock import free_tcp_port


# ---------------------------------------------------------------------------
# Worker actor
# ---------------------------------------------------------------------------
class GlooLifecycleWorker(Actor):
    """User actor that drives init/new_group/collectives/destroy from the tests."""

    def __init__(self, rank, world):
        self._rank = rank
        self._world = world

    async def _rank_ref(self):
        return await actor_ref(address=self.address, uid="RankActor")

    async def init(
        self,
        port=None,
        timeout=None,
        backend="gloo",
        device_id=None,
        via_options=False,
        rank=None,
        world=None,
        extra_env=None,
    ):
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = str(value)
        if port is not None and not via_options:
            os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(port)
        os.environ.setdefault(RENDEZVOUS_MASTER_IP_ENV_KEY, "127.0.0.1")
        opts = None
        if via_options and port is not None:
            opts = ProcessGroup.Options()
            opts.master_ip = "127.0.0.1"
            opts.master_port = int(port)
        await init_process_group(
            self._rank if rank is None else rank,
            self._world if world is None else world,
            backend,
            device_id=device_id,
            address=self.address,
            pg_options=opts,
            timeout=timeout,
        )
        return "ok"

    async def teardown(self, group_name=None, use_address_arg=True):
        return await destroy_process_group(
            group_name, address=self.address if use_address_arg else None
        )

    async def new_group(self, ranks, timeout=None):
        opts = None
        if timeout is not None:
            opts = ProcessGroup.Options()
            opts.timeout = timeout
        return await new_group(ranks, opts)

    async def pg_info(self, name="default"):
        ref = await self._rank_ref()
        return await ref.group_info(name)

    async def group_names(self):
        ref = await self._rank_ref()
        return await ref.group_names()

    async def is_initialized(self):
        ref = await self._rank_ref()
        return await ref.is_initialized()

    async def allreduce_group(self, group_name="default"):
        a = np.array([self._rank + 1], dtype=np.int32)
        b = np.zeros(1, dtype=np.int32)
        await allreduce_public(a, b, group_name=group_name)
        return int(b[0])

    async def allreduce_kwargs(self, **kwargs):
        a = np.array([self._rank + 1], dtype=np.int32)
        b = np.zeros(1, dtype=np.int32)
        await allreduce_public(a, b, **kwargs)
        return int(b[0])

    async def check_dispatch_timeout(self, peer, subgroup):
        ref = await self._rank_ref()
        name = subgroup or "default"
        pg = await ref.process_group(name)
        if subgroup:
            pending = asyncio.create_task(self.allreduce_group(subgroup))
        else:
            pending = asyncio.create_task(self.new_group([0, 1]))

        # Rank 1 only joins after we have observed the destroy outcome.
        # Wait for actual native work, not just scheduling of the user task.
        for _ in range(5000):
            if subgroup:
                if pg._executor is not None and pg._executor.pending_count:
                    break
            elif pg._session._building:
                break
            await asyncio.sleep(0.002)
        else:
            raise AssertionError("rank 0 never entered the pending operation")

        destroy = asyncio.create_task(
            destroy_process_group(
                name, address=self.address if subgroup else None, timeout=0.05
            )
        )
        done, _ = await asyncio.wait({destroy}, timeout=1)
        assert not pending.done()
        other = peer.allreduce_group(subgroup) if subgroup else peer.new_group([0, 1])
        local, remote = await asyncio.gather(pending, other)
        assert local == remote
        with pytest.raises(TimeoutError):
            await destroy
        assert destroy in done, "destroy waited for the peer instead of timing out"
        assert await ref.process_group(name) is pg
        assert pg.state == "open"

    async def check_queued_destroy(self, name):
        ref = await self._rank_ref()
        pg = await ref.process_group(name)
        executor = collective_core._get_init_executor()
        release = threading.Event()
        # Simulate a pending rendezvous on the shared init/teardown worker.
        blocker = executor.submit(release.wait, 10)
        try:
            task = asyncio.create_task(
                destroy_process_group(name, address=self.address, timeout=0.05)
            )
            done, _ = await asyncio.wait({task}, timeout=2)
        finally:
            release.set()
            await asyncio.wrap_future(blocker)
        with pytest.raises(TimeoutError, match="queue"):
            await task
        assert task in done, "destroy did not time out until the worker was released"
        # Drain the queue before checking for a late, destructive close.
        await asyncio.wrap_future(executor.submit(lambda: None))
        assert await ref.process_group(name) is pg
        assert pg.state == "open"

    async def env_snapshot(self):
        return {
            "rank_address": os.environ.get(RANK_ADDRESS_ENV_KEY),
            "master_ip": os.environ.get(RENDEZVOUS_MASTER_IP_ENV_KEY),
            "master_port": os.environ.get(RENDEZVOUS_MASTER_PORT_ENV_KEY),
        }

    async def set_rank_address_env(self, value):
        if value is None:
            os.environ.pop(RANK_ADDRESS_ENV_KEY, None)
        else:
            os.environ[RANK_ADDRESS_ENV_KEY] = value

    async def stats(self):
        return _process_stats()


def allreduce_public(*args, **kwargs):
    # Late import so the worker actor class references the same function object
    # as the test module while remaining easy to monkeypatch.
    from ..core import allreduce as _allreduce

    return _allreduce(*args, **kwargs)


def _process_stats():
    import gc

    import psutil

    # Collect cyclic garbage before sampling so the counters describe active
    # resources rather than reference cycles waiting for the GC (for example a
    # finished executor thread object).  Active leaks still show up.
    gc.collect()
    proc = psutil.Process()
    nthreads = threading.active_count()
    handles = None
    if os.name == "nt":
        try:
            handles = proc.num_handles()
        except Exception:  # pragma: no cover
            handles = None
    else:
        try:
            handles = len(os.listdir("/proc/self/fd"))
        except OSError:  # pragma: no cover
            handles = None
    return {
        "threads": nthreads,
        "handles": handles,
        "rss": int(proc.memory_info().rss),
        "thread_names": sorted(t.name for t in threading.enumerate()),
    }


async def _setup_workers(n, envs=None):
    pool = await create_actor_pool(
        "127.0.0.1",
        n_process=n,
        envs=envs if envs is not None else [{} for _ in range(n)],
    )
    main_addr = pool.external_address
    config = (await get_pool_config(pool.external_address)).as_dict()
    addrs = [a for a in config["mapping"].keys() if a != main_addr]
    assert len(addrs) >= n, f"expected >= {n} worker addresses, got {addrs}"
    return pool, addrs[:n]


def _local_options():
    opts = ProcessGroup.Options()
    opts.master_ip = "127.0.0.1"
    opts.master_port = free_tcp_port()
    return opts


def _base_env(port):
    return {
        RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
        RENDEZVOUS_MASTER_PORT_ENV_KEY: str(port),
    }


async def _make_workers(ctx, addrs, world):
    return [
        await ctx.create_actor(GlooLifecycleWorker, i, world, address=addrs[i])
        for i in range(world)
    ]


def _assert_all_raise(results, exc_type, match=None):
    for i, result in enumerate(results):
        assert isinstance(
            result, BaseException
        ), f"rank {i}: expected {exc_type.__name__}, got result {result!r}"
        assert isinstance(
            result, exc_type
        ), f"rank {i}: expected {exc_type.__name__}, got {type(result).__name__}: {result}"
        if match is not None:
            assert match in str(result), f"rank {i}: {match!r} not in {str(result)!r}"


# ---------------------------------------------------------------------------
# groups, destroy subgroup, default still works, full destroy, re-init
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_lifecycle_groups_destroy_reinit_same_and_new_port():
    port1 = free_tcp_port()
    port2 = free_tcp_port()
    assert port1 != port2
    env = _base_env(port1)
    pool, addrs = await _setup_workers(3, [env.copy() for _ in range(3)])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 3)

        assert (
            await asyncio.gather(*[w.init(port=port1, timeout=20) for w in workers])
            == ["ok"] * 3
        )

        # default group: sum(rank+1) = 1+2+3 = 6
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        infos = await asyncio.gather(*[w.pg_info("default") for w in workers])
        for r, info in enumerate(infos):
            assert info["type"] == "ProcessGroupGloo"
            assert info["name"] == "default"
            assert info["rank"] == r and info["world_size"] == 3
            assert info["global_ranks"] == [0, 1, 2]
            assert info["generation"] == 0 and info["closed"] is False

        # subgroup [0, 1]
        names = await asyncio.gather(*[w.new_group([0, 1]) for w in workers])
        sub_name = names[0]
        assert sub_name is not None and names[1] == sub_name and names[2] is None
        sub_info = await asyncio.gather(*[w.pg_info(sub_name) for w in workers[:2]])
        assert [d["rank"] for d in sub_info] == [0, 1]
        assert [d["world_size"] for d in sub_info] == [2, 2]
        assert [d["global_ranks"] for d in sub_info] == [[0, 1], [0, 1]]
        assert await asyncio.gather(
            *[w.allreduce_group(sub_name) for w in workers[:2]]
        ) == [3, 3]

        # non-prefix subgroup [1, 2]: group rank 0 is global rank 1
        names12 = await asyncio.gather(*[w.new_group([1, 2]) for w in workers])
        name12 = names12[1]
        assert names12[0] is None and names12[2] == name12 and name12 != sub_name
        info12 = await asyncio.gather(*[w.pg_info(name12) for w in workers[1:]])
        assert [d["rank"] for d in info12] == [0, 1]
        assert [d["global_ranks"] for d in info12] == [[1, 2], [1, 2]]
        assert await asyncio.gather(
            *[w.allreduce_group(name12) for w in workers[1:]]
        ) == [5, 5]
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]

        # repeating the same live member set returns the same handle; full set -> default
        again = await asyncio.gather(*[w.new_group([1, 2]) for w in workers])
        assert again == [None, name12, name12]
        assert (
            await asyncio.gather(*[w.new_group([2, 0, 1]) for w in workers])
            == ["default"] * 3
        )

        # destroy subgroup [1, 2] only; non-member returns False
        assert await asyncio.gather(*[w.teardown(name12) for w in workers]) == [
            False,
            True,
            True,
        ]
        assert await asyncio.gather(*[w.teardown(name12) for w in workers]) == [
            False,
            False,
            False,
        ]
        # default group and the other subgroup keep working
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        assert await asyncio.gather(
            *[w.allreduce_group(sub_name) for w in workers[:2]]
        ) == [3, 3]
        # destroyed group is unknown -> ValueError (not KeyError)
        _assert_all_raise(
            await asyncio.gather(
                *[w.allreduce_group(name12) for w in workers], return_exceptions=True
            ),
            ValueError,
            "unknown process group",
        )
        # destroy the other subgroup
        assert await asyncio.gather(*[w.teardown(sub_name) for w in workers]) == [
            True,
            True,
            False,
        ]
        assert (
            await asyncio.gather(*[w.group_names() for w in workers])
            == [["default"]] * 3
        )

        # full destroy (group_name=None -> default); idempotent
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [
            True,
            True,
            True,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [
            False,
            False,
            False,
        ]
        assert await asyncio.gather(*[w.teardown("default") for w in workers]) == [
            False,
            False,
            False,
        ]
        assert (
            await asyncio.gather(*[w.is_initialized() for w in workers]) == [False] * 3
        )

        # after full destroy: collectives/new_group raise RuntimeError (clear, not AttributeError)
        _assert_all_raise(
            await asyncio.gather(
                *[w.allreduce_group() for w in workers], return_exceptions=True
            ),
            RuntimeError,
        )
        _assert_all_raise(
            await asyncio.gather(
                *[w.new_group([0, 1]) for w in workers], return_exceptions=True
            ),
            RuntimeError,
        )

        # re-init on the SAME port
        assert (
            await asyncio.gather(*[w.init(port=port1, timeout=20) for w in workers])
            == ["ok"] * 3
        )
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3

        # re-init on a DIFFERENT port (env port changed)
        assert (
            await asyncio.gather(*[w.init(port=port2, timeout=20) for w in workers])
            == ["ok"] * 3
        )
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3

        # re-init with pg_options.master_port overriding the (still port2) env
        assert (
            await asyncio.gather(
                *[w.init(port=port1, timeout=20, via_options=True) for w in workers]
            )
            == ["ok"] * 3
        )
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3


# ---------------------------------------------------------------------------
# env restore semantics
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_lifecycle_env_preset_restored_and_only_if_unchanged():
    port = free_tcp_port()
    env = _base_env(port)
    env[RANK_ADDRESS_ENV_KEY] = "preset-user-address"
    env["COLLECTIVE_TIMEOUT"] = "20"
    pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 2)

        before = await asyncio.gather(*[w.env_snapshot() for w in workers])
        for snap in before:
            assert snap["rank_address"] == "preset-user-address"
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)

        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        during = await asyncio.gather(*[w.env_snapshot() for w in workers])
        for addr, snap in zip(addrs, during):
            assert snap["rank_address"] == addr  # session wrote the actor address
            # master ip/port are never modified by the session
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]

        # full destroy restores the preset value only (master ip/port untouched)
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]
        after = await asyncio.gather(*[w.env_snapshot() for w in workers])
        for snap in after:
            assert snap["rank_address"] == "preset-user-address"
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)

        # if the user changes the env after init, teardown must NOT clobber it
        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        await asyncio.gather(
            *[w.set_rank_address_env("user-override-value") for w in workers]
        )
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]
        overridden = await asyncio.gather(*[w.env_snapshot() for w in workers])
        for snap in overridden:
            assert snap["rank_address"] == "user-override-value"
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)


@pytest.mark.asyncio
async def test_lifecycle_env_absent_is_removed_after_full_destroy():
    port = free_tcp_port()
    env = _base_env(port)
    env["COLLECTIVE_TIMEOUT"] = "20"
    assert RANK_ADDRESS_ENV_KEY not in env
    pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 2)
        assert (await workers[0].env_snapshot())["rank_address"] is None
        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        during = await asyncio.gather(*[w.env_snapshot() for w in workers])
        assert [s["rank_address"] for s in during] == addrs
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]
        after = await asyncio.gather(*[w.env_snapshot() for w in workers])
        for snap in after:
            assert snap["rank_address"] is None  # removed because it was absent before
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)
        # can still initialize again with the env absent (address passed explicitly)
        assert await asyncio.gather(
            *[w.init(port=port, timeout=20) for w in workers]
        ) == ["ok", "ok"]
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


# ---------------------------------------------------------------------------
# init failure rollback & retry
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["init_process_group", "destroy_actor"])
async def test_overlapping_init_preserves_first_session(monkeypatch, operation):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    create_group = CollectiveSession.create_default_group

    def paused_create_group(self, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(20), "default group creation was not released"
        return create_group(self, **kwargs)

    monkeypatch.setattr(CollectiveSession, "create_default_group", paused_create_group)
    opts = _local_options()
    pool = await create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address

        async def initialize():
            await init_process_group(0, 1, address=address, pg_options=opts, timeout=10)

        first = asyncio.create_task(initialize())
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            ref = await actor_ref(address=address, uid="RankActor")
            second = asyncio.create_task(
                destroy_actor(ref) if operation == "destroy_actor" else initialize()
            )
            done, _ = await asyncio.wait({second}, timeout=5)
        finally:
            release.set()
            await first
        try:
            with pytest.raises(RuntimeError, match="already initializing"):
                await second
            assert second in done, f"{operation} waited for the first session"
            # The main pool tracks allocations separately from local instances.
            assert await has_actor(ref)
            assert ref.uid in pool._actors
            assert await ref.is_initialized()
            assert os.environ[RANK_ADDRESS_ENV_KEY] == address
            send = np.array([42], dtype=np.int32)
            recv = np.zeros_like(send)
            await allreduce_public(send, recv)
            np.testing.assert_array_equal(recv, send)
        finally:
            if ref.uid in pool._actors:
                await destroy_actor(ref)
        assert not await has_actor(ref)
        assert ref.uid not in pool._actors


@pytest.mark.asyncio
async def test_lifecycle_init_failure_missing_member_then_retry_same_port():
    port = free_tcp_port()
    env = _base_env(port)
    pool, addrs = await _setup_workers(3, [env.copy() for _ in range(3)])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 3)

        # Only ranks 0 and 1 call init: rank 2 is missing -> both must fail in a
        # bounded time (TCPStore waitForWorkers / nonce wait / connectFullMesh).
        start = time.monotonic()
        failed = await asyncio.gather(
            workers[0].init(port=port, timeout=2.0),
            workers[1].init(port=port, timeout=2.0),
            return_exceptions=True,
        )
        elapsed = time.monotonic() - start
        _assert_all_raise(failed, Exception)
        assert (
            elapsed < 30.0
        ), f"missing-member init failure took {format(elapsed, '.1f')}s"

        # rollout: failed __post_create__ must not leave an actor or env behind
        for w in workers[:2]:
            snap = await w.env_snapshot()
            assert snap["rank_address"] is None, snap
        # (actor ref lookup raises ActorNotExist because the actor was rolled back)
        for w in workers[:2]:
            res = await asyncio.gather(w.is_initialized(), return_exceptions=True)
            assert isinstance(res[0], BaseException), res

        # retry with all 3 ranks on the same port must succeed.  The failed
        # attempt's worker-side TCPStore listener can still be closing for a
        # short moment after its actor rollback returns; retry the bind for a
        # bounded window instead of treating that cleanup lag as a test
        # failure.  All ranks must succeed together.
        retry_deadline = time.monotonic() + 15.0
        while True:
            try:
                retried = await asyncio.gather(
                    *[w.init(port=port, timeout=20) for w in workers]
                )
            except Exception as exc:  # noqa: BLE001
                message = str(exc).lower()
                address_in_use = (
                    "address already in use" in message
                    or "only one usage of each socket address" in message
                    or "failed to bind" in message
                )
                if not address_in_use or time.monotonic() >= retry_deadline:
                    raise
                await asyncio.sleep(0.2)
                continue
            assert retried == ["ok"] * 3, retried
            break
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3


@pytest.mark.asyncio
async def test_lifecycle_occupied_port_server_failure_then_retry():
    port = free_tcp_port()
    env = _base_env(port)

    # Occupy the port with a bound socket (not listening): rank 0's server bind
    # fails immediately; rank 1's client connect is refused and retries only up
    # to the connect timeout.  (A listening squatter would accept rank 1's TCP
    # connect and then never answer its TCPStore handshake, blocking forever.)
    squatter = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    squatter.bind(("127.0.0.1", port))
    try:
        pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
        async with pool:
            ctx = get_context()
            workers = await _make_workers(ctx, addrs, 2)

            start = time.monotonic()
            failed = await asyncio.gather(
                workers[0].init(port=port, timeout=1.5),
                workers[1].init(port=port, timeout=1.5),
                return_exceptions=True,
            )
            elapsed = time.monotonic() - start
            _assert_all_raise(failed, Exception)
            assert (
                elapsed < 20.0
            ), f"occupied-port init failure took {format(elapsed, '.1f')}s"
            # rank 0 (server) must report the TCPStore/host-store start failure
            text = str(failed[0]) + " " + str(getattr(failed[0], "__cause__", ""))
            assert (
                "TCPStore" in text or "host store" in text or "failed to create" in text
            ), text
            for w in workers:
                assert (await w.env_snapshot())["rank_address"] is None
    finally:
        squatter.close()

    # Port is free again; retry on the same port with a fresh pool (the previous
    # pool's workers also had their failed actors rolled back).
    pool2, addrs2 = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool2:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs2, 2)
        assert await asyncio.gather(
            *[w.init(port=port, timeout=20) for w in workers]
        ) == ["ok", "ok"]
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


@pytest.mark.asyncio
async def test_lifecycle_subgroup_missing_member_times_out_bounded_and_default_survives():
    port = free_tcp_port()
    env = _base_env(port)
    pool, addrs = await _setup_workers(3, [env.copy() for _ in range(3)])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 3)
        await asyncio.gather(*[w.init(port=port, timeout=3.0) for w in workers])
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]

        # Only rank 0 calls new_group([0, 2]); rank 2 never participates.
        # connectFullMesh must time out (bounded by the session timeout) and fail
        # loudly instead of hanging forever; the failed group is not registered.
        start = time.monotonic()
        results = await asyncio.gather(
            workers[0].new_group([0, 2]), return_exceptions=True
        )
        elapsed = time.monotonic() - start
        assert isinstance(results[0], BaseException), results
        assert (
            elapsed < 45.0
        ), f"missing-member subgroup timed out only after {format(elapsed, '.1f')}s"
        assert await workers[0].group_names() == ["default"]

        # default group still works after the failed subgroup attempt
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
            6,
            6,
            6,
        ]
        # a fresh subgroup with all its members participating still works
        names = await asyncio.gather(*[w.new_group([0, 1]) for w in workers])
        sub = names[0]
        assert sub is not None and names[1] == sub and names[2] is None
        assert await asyncio.gather(*[w.allreduce_group(sub) for w in workers[:2]]) == [
            3,
            3,
        ]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True] * 3


# ---------------------------------------------------------------------------
# actor destroy/recreate, pool-level lifecycle
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["lookup", "lock"])
async def test_cancel_destroy_at_dispatch_handoff(monkeypatch, stage):
    pool = await create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address
        await init_process_group(
            0, 1, address=address, pg_options=_local_options(), timeout=10
        )
        ref = await actor_ref(address=address, uid="RankActor")
        actor = pool._actors[ref.uid]
        session = actor._session
        pg = session.get("default")
        lock = actor._dispatch_lock
        entered = asyncio.Event()
        gate = lock if stage == "lock" else asyncio.Lock()
        await gate.acquire()
        acquire = gate.acquire

        async def wait_at_gate():
            entered.set()
            return await acquire()

        async def lookup(**kwargs):
            await wait_at_gate()
            gate.release()
            return ref

        try:
            with monkeypatch.context() as patch:
                if stage == "lock":
                    patch.setattr(lock, "acquire", wait_at_gate)
                else:
                    patch.setattr(collective_core, "actor_ref", lookup)
                task = asyncio.create_task(
                    destroy_process_group(address=address, timeout=5)
                )
                await asyncio.wait_for(entered.wait(), timeout=3)
                # Wake the acquisition first, then cancel the caller before
                # it can consume the completed child task's result.
                gate.release()
                asyncio.get_running_loop().call_soon(task.cancel)
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert not lock.locked()
            assert actor._session is session and session.store is not None
            assert pg.state == "open"
            send = np.array([37], dtype=np.int32)
            recv = np.zeros_like(send)
            await allreduce_public(send, recv)
            np.testing.assert_array_equal(recv, send)
        finally:
            await destroy_actor(ref)


@pytest.mark.asyncio
async def test_destroy_timeout_during_rank_lookup(monkeypatch):
    cancelled = asyncio.Event()

    async def lookup(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(collective_core, "actor_ref", lookup)
    with pytest.raises(TimeoutError, match="locating RankActor"):
        await destroy_process_group(address="127.0.0.1:1234", timeout=0.05)
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("subgroup", [False, True], ids=["new_group", "allreduce"])
async def test_destroy_timeout_includes_actor_dispatch(subgroup):
    port = free_tcp_port()
    pool, addrs = await _setup_workers(3, [_base_env(port) for _ in range(3)])
    async with pool:
        workers = await _make_workers(get_context(), addrs, 3)
        await asyncio.gather(*[w.init(timeout=20) for w in workers])
        try:
            name = None
            if subgroup:
                name, _ = await asyncio.gather(
                    *[w.new_group([0, 1]) for w in workers[:2]]
                )
            await workers[0].check_dispatch_timeout(workers[1], name)
            # Exercise the group again after the lock and worker have drained.
            members = workers[:2] if subgroup else workers
            total = 3 if subgroup else 6
            assert await asyncio.gather(
                *[w.allreduce_group(name or "default") for w in members]
            ) == [total] * len(members)
        finally:
            await asyncio.gather(*[w.teardown() for w in workers])


@pytest.mark.asyncio
async def test_queued_destroy_does_not_close_live_groups_after_deadline():
    port = free_tcp_port()
    pool, addrs = await _setup_workers(2, [_base_env(port) for _ in range(2)])
    async with pool:
        workers = await _make_workers(get_context(), addrs, 2)
        await asyncio.gather(*[w.init(timeout=20) for w in workers])
        try:
            sub = await workers[0].new_group([0])
            await workers[0].check_queued_destroy(sub)
            assert await workers[0].allreduce_group(sub) == 1
            await workers[0].check_queued_destroy("default")
            assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
                3,
                3,
            ]
        finally:
            await asyncio.gather(*[w.teardown() for w in workers])


@pytest.mark.asyncio
async def test_actor_destroy_timeout_keeps_draining_session_for_retry():
    pool = await create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address
        await init_process_group(
            0, 1, address=address, pg_options=_local_options(), timeout=1
        )
        ref = await actor_ref(address=address, uid="RankActor")
        actor = pool._actors[ref.uid]
        session = actor._session
        pg = session.get("default")
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        recv = np.zeros(1, dtype=np.int32)

        def delayed_collective():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(15)
            pg.allreduce(np.array([42], dtype=np.int32), recv)

        work = pg.submit(delayed_collective)
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(TimeoutError):
                await destroy_actor(ref)
            assert await has_actor(ref)
            assert pool._actors[ref.uid] is actor
            assert actor._session is session and session.store is not None
            assert os.environ[RANK_ADDRESS_ENV_KEY] == address
            assert pg.state == "draining" and not work.done()
        finally:
            release.set()
            await work
        assert recv.tolist() == [42]
        await destroy_actor(ref)
        assert not await has_actor(ref)
        assert pg.state == "closed" and session.store is None


@pytest.mark.asyncio
async def test_repeated_init_cancellation_closes_unpublished_store(monkeypatch):
    opts = _local_options()
    pool = await create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address

        async def initialize():
            await init_process_group(0, 1, address=address, pg_options=opts, timeout=10)

        await initialize()
        await destroy_process_group(address=address)
        ref = await actor_ref(address=address, uid="RankActor")
        built = []
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        build = RankActor._build_session

        def pause_after_bind(self):
            session = build(self)
            built.append(session)  # Keep it alive to verify explicit rollback.
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(15)
            return session

        with monkeypatch.context() as patch:
            patch.setattr(RankActor, "_build_session", pause_after_bind)
            task = asyncio.create_task(initialize())
            try:
                await asyncio.wait_for(entered.wait(), timeout=10)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="already initializing"):
                    await destroy_actor(ref)
                assert not task.done()
                assert built[0].store is not None
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
        assert built[0].closed and built[0].store is None
        assert os.environ.get(RANK_ADDRESS_ENV_KEY) != address
        await destroy_actor(ref)
        assert not await has_actor(ref)
        await initialize()
        await destroy_actor(await actor_ref(address=address, uid="RankActor"))


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_destroy", [False, True])
async def test_reinit_rejected_during_actor_destroy(monkeypatch, cancel_destroy):
    loop = asyncio.get_running_loop()
    closing_group = asyncio.Event()
    closing_actor = asyncio.Event()
    actor_started = threading.Event()
    release_actor = threading.Event()
    pre_destroy = RankActor.__pre_destroy__

    async def signal_destroy(self):
        actor_started.set()
        await pre_destroy(self)

    monkeypatch.setattr(RankActor, "__pre_destroy__", signal_destroy)
    pool = await create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address

        async def initialize():
            await init_process_group(
                0, 1, address=address, pg_options=_local_options(), timeout=10
            )

        await initialize()
        ref = await actor_ref(address=address, uid="RankActor")
        actor = pool._actors[ref.uid]
        close = actor._session.close

        def paused_close(timeout):
            # Both closes run on the same worker. Let group teardown finish
            # only once the actor hook has started, then hold the second close.
            if not actor_started.is_set():
                loop.call_soon_threadsafe(closing_group.set)
                assert actor_started.wait(20)
            else:
                loop.call_soon_threadsafe(closing_actor.set)
                assert release_actor.wait(20)
            close(timeout=timeout)

        monkeypatch.setattr(actor._session, "close", paused_close)
        group = asyncio.create_task(destroy_process_group(address=address))
        await asyncio.wait_for(closing_group.wait(), timeout=10)
        # Cancel the hook directly to avoid racing delivery of RPC cancellation.
        destroy = asyncio.create_task(
            actor.__pre_destroy__() if cancel_destroy else destroy_actor(ref)
        )
        try:
            await asyncio.wait_for(closing_actor.wait(), timeout=10)
            assert await group
            assert not await ref.is_initialized()
            assert not destroy.done()
            retry = asyncio.create_task(initialize())
            done, _ = await asyncio.wait({retry}, timeout=5)
            if cancel_destroy:
                destroy.cancel()
        finally:
            release_actor.set()
            if cancel_destroy:
                with pytest.raises(asyncio.CancelledError):
                    await destroy
            else:
                await destroy

        with pytest.raises(RuntimeError, match="being destroyed"):
            await retry
        assert retry in done, "reinitialization waited for actor destruction"
        assert await has_actor(ref) is cancel_destroy
        assert (ref.uid in pool._actors) is cancel_destroy

        # A cancelled hook leaves the same actor available for reinitialization.
        # A successful destroy allows a replacement to claim the original uid.
        await initialize()
        replacement = await actor_ref(address=address, uid="RankActor")
        assert (pool._actors[ref.uid] is actor) is cancel_destroy
        assert await replacement.is_initialized()
        await destroy_actor(replacement)
        assert not await has_actor(replacement)


@pytest.mark.asyncio
async def test_lifecycle_rank_actor_destroy_and_recreate():
    port = free_tcp_port()
    env = _base_env(port)
    env["COLLECTIVE_TIMEOUT"] = "20"
    pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 2)
        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]

        # destroy the RankActor actors themselves: __pre_destroy__ must tear down
        # the session/store and restore the env, without touching the workers.
        rank_refs = [await actor_ref(address=a, uid="RankActor") for a in addrs]
        await asyncio.gather(*[ref.destroy() for ref in rank_refs])
        for w in workers:
            snap = await w.env_snapshot()
            assert snap["rank_address"] is None
            assert snap["master_ip"] == "127.0.0.1" and snap["master_port"] == str(port)

        # env absent again: public calls from the worker fail clearly (RuntimeError)
        res = await asyncio.gather(
            *[w.allreduce_group() for w in workers], return_exceptions=True
        )
        _assert_all_raise(res, RuntimeError)

        # recreate the RankActors through init_process_group (fresh actors + fresh session)
        assert await asyncio.gather(
            *[w.init(port=port, timeout=20) for w in workers]
        ) == ["ok", "ok"]
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        await asyncio.gather(*[w.new_group([0, 1]) for w in workers])
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


# ---------------------------------------------------------------------------
# repeated cycles, thread/handle/port accounting
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_lifecycle_repeated_cycles_resource_accounting():
    port = free_tcp_port()
    env = _base_env(port)
    env["COLLECTIVE_TIMEOUT"] = "20"
    pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 2)

        # warm-up cycle so lazily-created pools/threads are in the baseline
        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]
        baseline = await asyncio.gather(*[w.stats() for w in workers])
        history = []
        for cycle in range(4):
            assert await asyncio.gather(
                *[w.init(port=port, timeout=20) for w in workers]
            ) == ["ok", "ok"]
            assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
                3,
                3,
            ]
            assert await asyncio.gather(*[w.new_group([0, 1]) for w in workers]) == [
                "default",
                "default",
            ]
            assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [
                3,
                3,
            ]
            assert await asyncio.gather(*[w.teardown() for w in workers]) == [
                True,
                True,
            ]
            history.append(await asyncio.gather(*[w.stats() for w in workers]))

        for rank_i in range(2):
            base = baseline[rank_i]
            final = history[-1][rank_i]
            # threads: no per-cycle thread leak (C++ threads are not counted by
            # threading.active_count; Python-side executor threads are absent here)
            assert final["threads"] <= base["threads"] + 2, (base, history)
            if base["handles"] is not None:
                assert final["handles"] <= base["handles"] + 10, (
                    f"handle leak across 4 cycles for rank {rank_i}: "
                    f"baseline={base}, history={history}"
                )
            # RSS should not grow monotonically by huge amounts across cycles;
            # keep a generous bound (memory allocator caches are expected).
            assert final["rss"] <= base["rss"] + 64 * 1024 * 1024, (base, history)

        # after the last destroy, the port can be bound again by a plain socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        finally:
            probe.close()

        # and a final cycle still works on the same port
        assert await asyncio.gather(
            *[w.init(port=port, timeout=20) for w in workers]
        ) == ["ok", "ok"]
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


# ---------------------------------------------------------------------------
# Cross-cutting argument policy through the public API
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_group_api_argument_policy_and_unknown_groups():
    port = free_tcp_port()
    env = _base_env(port)
    env["COLLECTIVE_TIMEOUT"] = "20"
    pool, addrs = await _setup_workers(2, [env.copy(), env.copy()])
    async with pool:
        ctx = get_context()
        workers = await _make_workers(ctx, addrs, 2)

        # before init: new_group fails clearly (no address env -> RuntimeError)
        _assert_all_raise(
            await asyncio.gather(
                *[w.new_group([0]) for w in workers], return_exceptions=True
            ),
            RuntimeError,
        )
        await asyncio.gather(*[w.init(port=port, timeout=20) for w in workers])
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]

        bad_rank_cases = [
            ([0, 0], ValueError),
            ([0, 2], ValueError),
            ([-1], ValueError),
            (["0"], TypeError),
            ([True], TypeError),
            ([], ValueError),
            ("01", TypeError),
            (5, TypeError),
            ([0, 1, 2], ValueError),
            (None, "default"),  # None means all ranks -> default handle
        ]
        for ranks, expected in bad_rank_cases:
            results = await asyncio.gather(
                *[w.new_group(ranks) for w in workers], return_exceptions=True
            )
            if expected == "default":
                assert results == ["default", "default"], (ranks, results)
            else:
                _assert_all_raise(results, expected)
                assert await workers[0].group_names() == ["default"]

        # group_name: None -> default; non-str -> TypeError; unknown -> ValueError
        assert await asyncio.gather(
            *[w.allreduce_kwargs(group_name=None) for w in workers]
        ) == [3, 3]
        for kwargs, exc in (
            ({"group_name": "nope"}, ValueError),
            ({"group_name": 123}, TypeError),
        ):
            _assert_all_raise(
                await asyncio.gather(
                    *[w.allreduce_kwargs(**kwargs) for w in workers],
                    return_exceptions=True,
                ),
                exc,
            )
        # Gloo rejects a non-None stream with ValueError (never silently ignores)
        _assert_all_raise(
            await asyncio.gather(
                *[w.allreduce_kwargs(stream=object()) for w in workers],
                return_exceptions=True,
            ),
            ValueError,
            "stream",
        )
        # unknown subgroup destroy is an idempotent no-op (False); non-str -> TypeError
        assert await asyncio.gather(
            *[w.teardown("unknown-group") for w in workers]
        ) == [False, False]
        _assert_all_raise(
            await asyncio.gather(
                *[w.teardown(123) for w in workers], return_exceptions=True
            ),
            TypeError,
        )
        # double init while active raises a clear RuntimeError
        _assert_all_raise(
            await asyncio.gather(
                *[w.init(port=port, timeout=20) for w in workers],
                return_exceptions=True,
            ),
            RuntimeError,
            "already initialized",
        )
        # the failed double init left the session intact
        assert await asyncio.gather(*[w.allreduce_group() for w in workers]) == [3, 3]
        assert await asyncio.gather(*[w.teardown() for w in workers]) == [True, True]


@pytest.mark.asyncio
async def test_destroy_process_group_without_env_raises_clear_runtime_error(
    monkeypatch,
):
    monkeypatch.delenv(RANK_ADDRESS_ENV_KEY, raising=False)
    with pytest.raises(RuntimeError, match="Collective-related functions"):
        await destroy_process_group()
    with pytest.raises(RuntimeError, match="Collective-related functions"):
        await new_group([0])


def test_local_constructor_and_init_argument_validation(monkeypatch):
    monkeypatch.delenv(RANK_ADDRESS_ENV_KEY, raising=False)
    monkeypatch.delenv(RENDEZVOUS_MASTER_IP_ENV_KEY, raising=False)
    monkeypatch.delenv(RENDEZVOUS_MASTER_PORT_ENV_KEY, raising=False)

    # init_process_group validates before touching any actor/store
    with pytest.raises(ValueError):
        asyncio.run(init_process_group(0, 0))
    with pytest.raises(ValueError):
        asyncio.run(init_process_group(2, 2))
    with pytest.raises(TypeError):
        asyncio.run(init_process_group(True, 2))
    with pytest.raises(NotImplementedError):
        asyncio.run(init_process_group(0, 2, backend="bogus"))
    with pytest.raises(TypeError):
        asyncio.run(init_process_group(0, 2, backend=5))
    with pytest.raises(ValueError):
        asyncio.run(init_process_group(0, 2, timeout=0))
    with pytest.raises(ValueError):
        asyncio.run(init_process_group(0, 2, backend="nccl"))  # device_id missing
    with pytest.raises(RuntimeError):
        asyncio.run(init_process_group(0, 2))  # no address and no env

    # RankActor constructor: no user-input assertions left
    with pytest.raises(ValueError):
        RankActor(0, 0)
    with pytest.raises(ValueError):
        RankActor(-1, 2)
    with pytest.raises(TypeError):
        RankActor(0, 2, backend=5)
    with pytest.raises(NotImplementedError):
        RankActor(0, 2, backend="bogus")
    with pytest.raises(ValueError):
        RankActor(0, 2, device_id=-1)
    with pytest.raises(TypeError):
        RankActor(0, 2, device_id=True)
    with pytest.raises(ValueError):
        RankActor(0, 2, timeout=0)
    # invalid pg_options.timeout is rejected too
    bad_opts = ProcessGroup.Options()
    bad_opts.timeout = -1
    with pytest.raises(ValueError):
        RankActor(0, 2, pg_options=bad_opts)

    # ProcessGroup constructors validate (no store/socket is opened)
    with pytest.raises(ValueError):
        ProcessGroupGloo("127.0.0.1", 0, 0)
    with pytest.raises(ValueError):
        ProcessGroupGloo("127.0.0.1", 1, 1)
    with pytest.raises(ValueError, match="master ip or port"):
        ProcessGroupGloo("127.0.0.1", 0, 1)
    with pytest.raises(ValueError):
        ProcessGroupGloo("127.0.0.1", 0, 1, global_ranks=(0, 1))
    with pytest.raises(ValueError):
        ProcessGroupNCCL("127.0.0.1", 0, -1, 1)
    with pytest.raises(TypeError):
        ProcessGroupNCCL("127.0.0.1", 0, None, 1)
