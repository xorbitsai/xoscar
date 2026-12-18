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
"""T18: bounded local-only RankActor reference cache and invalidation.

Unit tests drive the cache helpers directly (loop identity, context identity,
pid/fork guard, closed-loop purge, generation change, LRU bound, bypass when no
generation token exists).  Integration tests use real 2-rank Gloo actor pools to
verify: public calls hit the cache (one ``actor_ref`` per loop/session), full
``destroy_process_group`` + re-init on the same and on a new port invalidates it,
and destroying/recreating the RankActor invalidates the generation token.
"""
from __future__ import annotations

import asyncio
import os
import types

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
from ..core import init_process_group
from ._nccl_mock import free_tcp_port


@pytest.fixture(autouse=True)
def _clean_cache_state():
    """The entry cache is process-global: keep main-process unit tests isolated."""
    yield
    core_mod._invalidate_rank_actor_ref_cache()
    core_mod._actor_ref_cache_seq = 0


# ---------------------------------------------------------------------------
# unit tests: cache helper semantics
# ---------------------------------------------------------------------------
def test_cache_hit_requires_same_loop_context_address_and_generation():
    addr = "tcp://127.0.0.1:4242"
    loop_a = asyncio.new_event_loop()
    loop_b = asyncio.new_event_loop()
    try:
        ctx = object()
        gen = core_mod._register_rank_actor_generation(addr)
        assert gen is not None
        ref = object()
        core_mod._cache_store_rank_actor_ref(loop_a, ctx, addr, gen, ref)

        assert core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, addr, gen) is ref
        # different loop -> miss (loop switch must never reuse the entry)
        assert core_mod._cache_lookup_rank_actor_ref(loop_b, ctx, addr, gen) is None
        # different context -> miss
        assert core_mod._cache_lookup_rank_actor_ref(loop_a, object(), addr, gen) is None
        # different address -> miss
        assert (
            core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, "tcp://other:1", gen)
            is None
        )
        # different (stale) generation -> miss
        assert (
            core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, addr, object()) is None
        )
        assert len(core_mod._actor_ref_cache) == 1
    finally:
        core_mod._invalidate_rank_actor_ref_cache()
        loop_a.close()
        loop_b.close()


def test_cache_rejects_a_second_loop_and_stale_generation_after_reinit():
    addr = "tcp://127.0.0.1:4243"
    loop_a = asyncio.new_event_loop()
    loop_b = asyncio.new_event_loop()
    try:
        ctx = object()
        gen1 = core_mod._register_rank_actor_generation(addr)
        ref1 = object()
        core_mod._cache_store_rank_actor_ref(loop_a, ctx, addr, gen1, ref1)
        assert core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, addr, gen1) is ref1

        # A new session generation (reinit) drops old entries and never matches.
        gen2 = core_mod._register_rank_actor_generation(addr)
        assert gen2 is not gen1
        assert len(core_mod._actor_ref_cache) == 0
        assert core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, addr, gen1) is None

        # Two loops may hold independent entries while the generation is live.
        ref_a = object()
        ref_b = object()
        core_mod._cache_store_rank_actor_ref(loop_a, ctx, addr, gen2, ref_a)
        core_mod._cache_store_rank_actor_ref(loop_b, ctx, addr, gen2, ref_b)
        assert core_mod._cache_lookup_rank_actor_ref(loop_a, ctx, addr, gen2) is ref_a
        assert core_mod._cache_lookup_rank_actor_ref(loop_b, ctx, addr, gen2) is ref_b
        assert len(core_mod._actor_ref_cache) == 2
    finally:
        core_mod._invalidate_rank_actor_ref_cache()
        loop_a.close()
        loop_b.close()


def test_cache_invalidate_address_clears_only_that_address():
    loop = asyncio.new_event_loop()
    try:
        ctx = object()
        gen_a = core_mod._register_rank_actor_generation("addr-a")
        gen_b = core_mod._register_rank_actor_generation("addr-b")
        core_mod._cache_store_rank_actor_ref(loop, ctx, "addr-a", gen_a, object())
        core_mod._cache_store_rank_actor_ref(loop, ctx, "addr-b", gen_b, object())
        assert len(core_mod._actor_ref_cache) == 2

        core_mod._invalidate_rank_actor_ref_cache("addr-a")
        assert "addr-a" not in core_mod._rank_actor_generations
        assert "addr-b" in core_mod._rank_actor_generations
        assert len(core_mod._actor_ref_cache) == 1
        assert (
            core_mod._cache_lookup_rank_actor_ref(loop, ctx, "addr-a", gen_a) is None
        )
        assert (
            core_mod._cache_lookup_rank_actor_ref(loop, ctx, "addr-b", gen_b)
            is not None
        )
        core_mod._invalidate_rank_actor_ref_cache()
        assert not core_mod._actor_ref_cache
        assert not core_mod._rank_actor_generations
    finally:
        loop.close()


def test_cache_closed_loop_entries_are_purged_on_next_lookup():
    addr = "tcp://127.0.0.1:4244"
    loop_closed = asyncio.new_event_loop()
    loop_live = asyncio.new_event_loop()
    try:
        ctx = object()
        gen = core_mod._register_rank_actor_generation(addr)
        core_mod._cache_store_rank_actor_ref(loop_closed, ctx, addr, gen, object())
        loop_closed.close()
        # A new loop (even if it happened to reuse the closed loop's id) misses
        # and the closed-loop entry is dropped.
        assert core_mod._cache_lookup_rank_actor_ref(loop_live, ctx, addr, gen) is None
        assert len(core_mod._actor_ref_cache) == 0
        # a fresh entry on the live loop works
        ref = object()
        core_mod._cache_store_rank_actor_ref(loop_live, ctx, addr, gen, ref)
        assert core_mod._cache_lookup_rank_actor_ref(loop_live, ctx, addr, gen) is ref
    finally:
        core_mod._invalidate_rank_actor_ref_cache()
        loop_live.close()


def test_cache_pid_guard_drops_entries_from_another_pid(monkeypatch):
    """Simulates a forked child: the inherited cache carries the parent pid."""
    addr = "tcp://127.0.0.1:4245"
    loop = asyncio.new_event_loop()
    try:
        ctx = object()
        gen = core_mod._register_rank_actor_generation(addr)
        core_mod._cache_store_rank_actor_ref(loop, ctx, addr, gen, object())
        assert len(core_mod._actor_ref_cache) == 1

        real_pid = os.getpid()
        fake_os = types.SimpleNamespace(getpid=lambda: real_pid + 1)
        monkeypatch.setattr(core_mod, "os", fake_os)
        # In the "child" (different pid) the inherited entry is not used and is
        # purged; a lookup under the parent pid would still work if restored.
        assert core_mod._cache_lookup_rank_actor_ref(loop, ctx, addr, gen) is None
        assert len(core_mod._actor_ref_cache) == 0
        ref = object()
        core_mod._cache_store_rank_actor_ref(loop, ctx, addr, gen, ref)
        assert len(core_mod._actor_ref_cache) == 1
        monkeypatch.undo()
        monkeypatch.setattr(core_mod, "os", os)
        assert core_mod._cache_lookup_rank_actor_ref(loop, ctx, addr, gen) is None
        assert len(core_mod._actor_ref_cache) == 0
    finally:
        core_mod._invalidate_rank_actor_ref_cache()
        loop.close()


def test_cache_is_bounded_lru():
    addr = "tcp://127.0.0.1:4246"
    loops = [asyncio.new_event_loop() for _ in range(core_mod._ACTOR_REF_CACHE_MAX + 3)]
    try:
        ctx = object()
        gen = core_mod._register_rank_actor_generation(addr)
        refs = []
        for loop in loops:
            ref = object()
            refs.append(ref)
            core_mod._cache_store_rank_actor_ref(loop, ctx, addr, gen, ref)
            assert len(core_mod._actor_ref_cache) <= core_mod._ACTOR_REF_CACHE_MAX
        assert len(core_mod._actor_ref_cache) == core_mod._ACTOR_REF_CACHE_MAX
        # the oldest entries were evicted; the newest remain
        assert core_mod._cache_lookup_rank_actor_ref(loops[0], ctx, addr, gen) is None
        assert (
            core_mod._cache_lookup_rank_actor_ref(loops[-1], ctx, addr, gen)
            is refs[-1]
        )
        # touching an existing entry counts as most-recently-used
        core_mod._cache_store_rank_actor_ref(loops[-2], ctx, addr, gen, refs[-2])
        assert len(core_mod._actor_ref_cache) == core_mod._ACTOR_REF_CACHE_MAX
    finally:
        core_mod._invalidate_rank_actor_ref_cache()
        for loop in loops:
            loop.close()


@pytest.mark.asyncio
async def test_get_rank_actor_ref_bypasses_cache_without_live_generation(monkeypatch):
    """Monkeypatched actor_ref tests (no initialized local RankActor) bypass cache."""
    calls = []

    class FakeRef:
        pass

    fake = FakeRef()

    async def fake_actor_ref(*args, **kwargs):
        calls.append((args, kwargs))
        return fake

    monkeypatch.setattr(core_mod, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(
        core_mod, "get_rank_address_via_env", lambda *a, **k: "tcp://fake:1"
    )
    assert "tcp://fake:1" not in core_mod._rank_actor_generations
    assert await core_mod._get_rank_actor_ref() is fake
    assert await core_mod._get_rank_actor_ref() is fake
    assert len(calls) == 2
    assert "tcp://fake:1" in calls[0][1].values()
    assert len(core_mod._actor_ref_cache) == 0


@pytest.mark.asyncio
async def test_get_rank_actor_ref_does_not_cache_non_local_refs(monkeypatch):
    """Only LocalActorRef is cached; a plain ActorRef (RPC) is returned uncached."""
    calls = []

    class FakeRemoteRef:
        pass

    fake = FakeRemoteRef()

    async def fake_actor_ref(*args, **kwargs):
        calls.append(1)
        return fake

    monkeypatch.setattr(core_mod, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(
        core_mod, "get_rank_address_via_env", lambda *a, **k: "tcp://remote:1"
    )
    gen = core_mod._register_rank_actor_generation("tcp://remote:1")
    assert gen is not None
    assert await core_mod._get_rank_actor_ref() is fake
    assert await core_mod._get_rank_actor_ref() is fake
    assert len(calls) == 2
    assert len(core_mod._actor_ref_cache) == 0


# ---------------------------------------------------------------------------
# integration tests: real 2-rank Gloo actors
# ---------------------------------------------------------------------------
class CacheWorker(Actor):
    def __init__(self, rank, world, port):
        self._rank = rank
        self._world = world
        self._port = port

    async def init(self, port=None, timeout=20.0):
        if port is not None:
            self._port = port
        os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
        os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(self._port)
        await init_process_group(
            self._rank, self._world, address=self.address, timeout=timeout
        )
        return "ok"

    async def teardown(self):
        return await core_mod.destroy_process_group(address=self.address)

    async def _allreduce_once(self):
        send = np.full(4, self._rank + 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await core_mod.allreduce(send, recv)
        return int(recv[0])

    async def warm(self):
        value = await self._allreduce_once()
        return {
            "value": value,
            "cache_len": len(core_mod._actor_ref_cache),
            "generations": list(core_mod._rank_actor_generations),
            "entry_addresses": [e.address for e in core_mod._actor_ref_cache.values()],
        }

    async def cache_hit_probe(self):
        """Count actor_ref lookups for two public calls on the same loop."""
        orig = core_mod.actor_ref
        calls = {"n": 0}

        async def counting(*args, **kwargs):
            calls["n"] += 1
            return await orig(*args, **kwargs)

        core_mod.actor_ref = counting
        try:
            # clear entries first so the first call is a guaranteed miss
            core_mod._actor_ref_cache.clear()
            first = await self._allreduce_once()
            second = await self._allreduce_once()
            cached_ref = await core_mod._get_rank_actor_ref()
            cached_obj = next(iter(core_mod._actor_ref_cache.values())).ref
        finally:
            core_mod.actor_ref = orig
        return {
            "first": first,
            "second": second,
            "actor_ref_calls": calls["n"],
            "cache_len": len(core_mod._actor_ref_cache),
            "same_ref": cached_ref is cached_obj,
        }

    async def destroy_probe(self):
        """Full session teardown; report the T18 cache state afterwards."""
        destroyed = await core_mod.destroy_process_group(address=self.address)
        return {
            "destroyed": destroyed,
            "cache_len": len(core_mod._actor_ref_cache),
            "cache_addresses": [e.address for e in core_mod._actor_ref_cache.values()],
            "generations": list(core_mod._rank_actor_generations),
            "env": os.environ.get(RANK_ADDRESS_ENV_KEY),
        }

    async def reinit_probe(self, port):
        """Re-init on ``port`` and count cache misses/hits for two public calls."""
        os.environ[RENDEZVOUS_MASTER_IP_ENV_KEY] = "127.0.0.1"
        os.environ[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(port)
        await core_mod.init_process_group(
            self._rank, self._world, address=self.address, timeout=20.0
        )
        after_init = {
            "cache_len": len(core_mod._actor_ref_cache),
            "generations": list(core_mod._rank_actor_generations),
        }
        orig = core_mod.actor_ref
        calls = {"n": 0}

        async def counting(*args, **kwargs):
            calls["n"] += 1
            return await orig(*args, **kwargs)

        core_mod.actor_ref = counting
        try:
            first = await self._allreduce_once()
            second = await self._allreduce_once()
        finally:
            core_mod.actor_ref = orig
        return {
            "after_init": after_init,
            "actor_ref_calls": calls["n"],
            "first": first,
            "second": second,
            "cache_len_after": len(core_mod._actor_ref_cache),
            "generations_after": list(core_mod._rank_actor_generations),
        }

    async def cache_state(self):
        return {
            "cache_len": len(core_mod._actor_ref_cache),
            "generations": list(core_mod._rank_actor_generations),
            "env": os.environ.get(RANK_ADDRESS_ENV_KEY),
            "gen_tokens": [id(t) for t in core_mod._rank_actor_generations.values()],
            "entry_tokens": [
                id(e.generation) for e in core_mod._actor_ref_cache.values()
            ],
        }

    async def public_error(self):
        try:
            await self._allreduce_once()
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
        await ctx.create_actor(CacheWorker, i, world, port, address=addrs[i])
        for i in range(world)
    ]


@pytest.mark.asyncio
async def test_public_calls_hit_the_local_actor_ref_cache():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())

        warmed = await asyncio.gather(w0.warm(), w1.warm())
        for res in warmed:
            assert res["value"] == 3
            assert res["cache_len"] == 1
            assert res["generations"] == [addrs[0] if res is warmed[0] else addrs[1]]
            assert res["entry_addresses"] == res["generations"]

        r0, r1 = await asyncio.gather(w0.cache_hit_probe(), w1.cache_hit_probe())
        for res in (r0, r1):
            assert res["first"] == 3 and res["second"] == 3
            # One miss (first call) + one hit (second call): actor_ref was only
            # looked up once for two public collectives.
            assert res["actor_ref_calls"] == 1, res
            assert res["cache_len"] == 1
            assert res["same_ref"] is True

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_cache_invalidated_by_full_destroy_and_reinit_same_and_new_port():
    port1 = free_tcp_port()
    port2 = free_tcp_port()
    assert port1 != port2
    pool, addrs = await _setup_pool(2, port1)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port1)
        await asyncio.gather(w0.init(), w1.init())
        warmed = await asyncio.gather(w0.warm(), w1.warm())
        assert all(r["cache_len"] == 1 for r in warmed)

        # Destroy on both ranks first (the supported teardown order), then
        # re-init on the same port; afterwards do the same with a new port.
        for port in (port1, port2):
            d0, d1 = await asyncio.gather(w0.destroy_probe(), w1.destroy_probe())
            for res in (d0, d1):
                assert res["destroyed"] is True
                assert res["cache_len"] == 0
                assert res["cache_addresses"] == []
                assert res["generations"] == []
                assert res["env"] is None

            r0, r1 = await asyncio.gather(
                w0.reinit_probe(port), w1.reinit_probe(port)
            )
            for res in (r0, r1):
                assert res["after_init"]["cache_len"] == 0
                assert len(res["after_init"]["generations"]) == 1
                # First public call after re-init is a miss, second one hits.
                assert res["actor_ref_calls"] == 1, res
                assert res["first"] == 3 and res["second"] == 3
                assert res["cache_len_after"] == 1
                assert res["generations_after"] == res["after_init"]["generations"]

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]


@pytest.mark.asyncio
async def test_cache_invalidated_when_rank_actor_destroyed_and_recreated():
    port = free_tcp_port()
    pool, addrs = await _setup_pool(2, port)
    async with pool:
        ctx = get_context()
        w0, w1 = await _make_workers(ctx, addrs, 2, port)
        await asyncio.gather(w0.init(), w1.init())
        warmed = await asyncio.gather(w0.warm(), w1.warm())
        assert all(r["cache_len"] == 1 for r in warmed)

        # Destroy the RankActor actors themselves (the main-process path, as in
        # the T15 lifecycle tests).  __pre_destroy__ -> _full_teardown must
        # invalidate the cache and the generation token inside the worker.
        rank_refs = [await actor_ref(address=a, uid="RankActor") for a in addrs]
        await asyncio.gather(*[ref.destroy() for ref in rank_refs])

        states = await asyncio.gather(w0.cache_state(), w1.cache_state())
        for s in states:
            assert s["cache_len"] == 0
            assert s["generations"] == []
            assert s["env"] is None
            assert s["gen_tokens"] == [] and s["entry_tokens"] == []

        # Public calls without env / actor fail clearly (never a stale cached ref).
        errors = await asyncio.gather(w0.public_error(), w1.public_error())
        for err in errors:
            assert err is not None
            assert "RuntimeError" in err or "Collective-related" in err

        # Recreate through init_process_group: new generation, fresh lookup,
        # then the second call hits the new cache entry.
        assert await asyncio.gather(w0.init(), w1.init()) == ["ok", "ok"]
        r0, r1 = await asyncio.gather(w0.cache_hit_probe(), w1.cache_hit_probe())
        for res in (r0, r1):
            assert res["first"] == 3 and res["second"] == 3
            assert res["actor_ref_calls"] == 1, res
            assert res["cache_len"] == 1
            assert res["same_ref"] is True

        assert await asyncio.gather(w0.teardown(), w1.teardown()) == [True, True]
