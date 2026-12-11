# Copyright 2022-2023 XProbe Inc.
# derived from copyright 1999-2021 Alibaba Group Holding Ltd.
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

from __future__ import annotations

import asyncio
from unittest import mock

import pytest

from .... import (
    Actor,
    actor_ref,
    create_actor,
    create_actor_ref,
    destroy_actor,
    has_actor,
)
from ....errors import ActorNotExist, NoIdleSlot
from ....utils import get_next_port
from ...allocate_strategy import AddressSpecified, IdleLabel, MainPool, ProcessIndex
from ...message import (
    CreateActorMessage,
    DestroyActorMessage,
    ErrorMessage,
    ResultMessage,
    new_message_id,
)
from ...pool import create_actor_pool
from ..pool import MainActorPool, SubActorPool


class _TestActor(Actor):
    __test__ = False

    def __init__(self):
        self.value = 0

    def add(self, val):
        self.value += val
        return self.value


class _FailInPostCreate(Actor):
    __test__ = False

    async def __post_create__(self):
        raise RuntimeError("boom in post create")


class _FailInInit(Actor):
    __test__ = False

    def __init__(self):
        raise ValueError("boom in init")


async def _new_pool(**kwargs):
    return await create_actor_pool(
        f"127.0.0.1:{get_next_port()}",
        pool_cls=MainActorPool,
        auto_recover=False,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_failed_post_create_is_not_registered():
    """A failing ``__post_create__`` must not leave a half-created actor behind.

    The actor used to stay in the pool registry, so a retry with the same uid
    failed with ``ActorAlreadyExist`` although the actor was never usable.
    """
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        with pytest.raises(RuntimeError, match="boom in post create"):
            await create_actor(
                _FailInPostCreate,
                address=address,
                uid="retry-me",
                allocate_strategy=ProcessIndex(1),
            )

        assert await has_actor(create_actor_ref(address, "retry-me")) is False
        with pytest.raises(ActorNotExist):
            await actor_ref(address=address, uid="retry-me")

        # a retry with the same uid must succeed
        ref = await create_actor(
            _TestActor,
            address=address,
            uid="retry-me",
            allocate_strategy=ProcessIndex(1),
        )
        assert await ref.add(1) == 1


@pytest.mark.asyncio
async def test_failed_create_on_sub_pool_is_not_registered_on_main():
    """A sub pool must not announce actors whose creation failed.

    The main pool used to learn about failed creations and reported
    ``has_actor() == True`` for actors that never existed.
    """
    pool = await _new_pool(n_process=1)
    async with pool:
        # create directly on the sub pool so that it is the sub pool that
        # notifies the main pool (``from_main=False``)
        sub_address = pool._config.get_external_addresses()[1]
        with pytest.raises(ValueError, match="boom in init"):
            await create_actor(_FailInInit, address=sub_address, uid="phantom")

        assert (
            await has_actor(create_actor_ref(pool.external_address, "phantom")) is False
        )
        with pytest.raises(ActorNotExist):
            await actor_ref(address=pool.external_address, uid="phantom")

        # a retry with the same uid must succeed and be visible on the main pool
        ref = await create_actor(_TestActor, address=sub_address, uid="phantom")
        assert await ref.add(1) == 1
        assert (
            await has_actor(create_actor_ref(pool.external_address, "phantom")) is True
        )


@pytest.mark.asyncio
async def test_idle_label_slot_released_when_forwarding_fails(monkeypatch):
    """A failed cross-pool create must release its ``IdleLabel`` slot.

    The in-flight placeholder used to be removed only on the success path, so
    a connection error while forwarding leaked the allocation slot and every
    later create raised ``NoIdleSlot``.
    """
    pool = await _new_pool(n_process=1, labels=[None, "label"])
    async with pool:
        address = pool.external_address
        strategy = IdleLabel("label", "slot")

        async def _fail_call(self, dest_address, message):
            raise ConnectionError("simulated forwarding failure")

        monkeypatch.setattr(MainActorPool, "call", _fail_call)
        try:
            with pytest.raises(ConnectionError, match="simulated forwarding failure"):
                await create_actor(
                    _TestActor,
                    address=address,
                    uid="slot-1",
                    allocate_strategy=strategy,
                )
        finally:
            monkeypatch.undo()

        # the slot must be free again
        ref = await create_actor(
            _TestActor,
            address=address,
            uid="slot-2",
            allocate_strategy=IdleLabel("label", "slot"),
        )
        assert await ref.add(1) == 1


@pytest.mark.asyncio
async def test_destroy_keeps_allocation_when_forwarding_fails(monkeypatch):
    """The main pool must keep the allocation entry until the sub pool confirms.

    The entry used to be dropped before the destroy request was forwarded, so
    a failed destroy orphaned the actor: the sub pool still owned it while the
    main pool could not resolve it any more.
    """
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        await create_actor(
            _TestActor,
            address=address,
            uid="destroy-me",
            allocate_strategy=ProcessIndex(1),
        )
        main_ref = create_actor_ref(address, "destroy-me")
        assert await has_actor(main_ref) is True

        async def _fail_call(self, dest_address, message):
            raise ConnectionError("simulated forwarding failure")

        monkeypatch.setattr(MainActorPool, "call", _fail_call)
        try:
            with pytest.raises(ConnectionError, match="simulated forwarding failure"):
                await destroy_actor(main_ref)
        finally:
            monkeypatch.undo()

        # the main pool must still be able to resolve the actor
        assert await has_actor(main_ref) is True
        await destroy_actor(main_ref)
        assert await has_actor(main_ref) is False


def _make_unit_sub_pool():
    """Build a SubActorPool without starting servers (unit-test helper)."""
    pool = object.__new__(SubActorPool)
    pool.external_address = "dummy://sub"
    pool._actors = {}
    pool._process_messages = {}
    pool._router = mock.Mock()
    pool._router.get_proxies = lambda address: None
    pool._main_address = "dummy://main"
    pool._stopped = asyncio.Event()
    pool._handoff = None
    pool._lifecycle_lock = asyncio.Lock()
    pool._lifecycle_active = 0
    pool._lifecycle_tasks = {}
    pool._lifecycle_idle = asyncio.Event()
    pool._lifecycle_idle.set()
    return pool


class _RollbackActor(Actor):
    __test__ = False

    destroyed = False
    pool_ref = None
    registered_during_cleanup = None

    async def __pre_destroy__(self):
        # the actor must still be registered while pre_destroy runs, like the
        # normal destroy path
        _RollbackActor.registered_during_cleanup = (
            _RollbackActor.pool_ref._actors.get(self.uid) is self
        )
        _RollbackActor.destroyed = True


@pytest.mark.asyncio
async def test_sub_pool_rolls_back_when_notification_fails(monkeypatch):
    """A sub pool must undo an actor when the main pool notification fails."""
    pool = _make_unit_sub_pool()
    _RollbackActor.destroyed = False
    _RollbackActor.pool_ref = pool
    _RollbackActor.registered_during_cleanup = None

    async def _fail_notify(self, message):
        raise ConnectionError("simulated main pool notification failure")

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _fail_notify)
    message = CreateActorMessage(
        new_message_id(),
        _RollbackActor,
        b"rollback-unit",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=False,
    )
    with pytest.raises(
        ConnectionError, match="simulated main pool notification failure"
    ):
        await pool.create_actor(message)

    # the actor has been removed from the local registry and destroyed
    assert b"rollback-unit" not in pool._actors
    assert _RollbackActor.destroyed is True
    assert _RollbackActor.registered_during_cleanup is True


class _FailInPostCreateActor(Actor):
    __test__ = False

    async def __post_create__(self):
        raise RuntimeError("boom in post create")


@pytest.mark.asyncio
async def test_post_create_failure_rolls_back_registry():
    """A failed ``__post_create__`` must not leave the actor registered."""
    pool = _make_unit_sub_pool()
    message = CreateActorMessage(
        new_message_id(),
        _FailInPostCreateActor,
        b"post-create-fail",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=True,
    )
    result = await pool.create_actor(message)
    assert isinstance(result, ErrorMessage)
    assert b"post-create-fail" not in pool._actors

    # a retry with the same uid must be accepted
    retry = CreateActorMessage(
        new_message_id(),
        _RollbackActor,
        b"post-create-fail",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=True,
    )
    result = await pool.create_actor(retry)
    assert isinstance(result, ResultMessage)
    assert b"post-create-fail" in pool._actors


@pytest.mark.asyncio
async def test_main_pool_actor_registry_roundtrip():
    """Actors created on the main pool can be destroyed again (registry bookkeeping)."""
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        ref = await create_actor(
            _TestActor,
            address=address,
            uid="main-pool-actor",
            allocate_strategy=MainPool(),
        )
        assert await ref.add(1) == 1

        main_ref = create_actor_ref(address, "main-pool-actor")
        assert await has_actor(main_ref) is True
        await destroy_actor(main_ref)
        assert await has_actor(main_ref) is False


def _make_unit_main_pool():
    """Build a MainActorPool without starting servers (unit-test helper)."""
    pool = object.__new__(MainActorPool)
    pool.external_address = "dummy://main"
    pool._allocated_actors = {}
    pool._actors = {}
    pool._router = mock.Mock()
    pool._router.get_proxies = lambda address: None
    pool._stopped = asyncio.Event()
    pool._handoff = None
    pool._lifecycle_lock = asyncio.Lock()
    pool._lifecycle_active = 0
    pool._lifecycle_tasks = {}
    pool._lifecycle_idle = asyncio.Event()
    pool._lifecycle_idle.set()
    return pool


@pytest.mark.asyncio
async def test_destroy_drops_stale_allocation_when_actor_already_gone(monkeypatch):
    """An ``ActorNotExist`` destroy reply means the entry is already stale."""
    pool = _make_unit_main_pool()
    sub_address = "dummy://stale-sub"
    actor_ref = create_actor_ref(sub_address, b"stale-actor")
    pool._allocated_actors[sub_address] = {actor_ref: (mock.Mock(), None)}

    async def fake_actor_ref(self, message):
        return ResultMessage(message.message_id, actor_ref)

    async def fake_call(self, address, message):
        return ErrorMessage(
            message.message_id,
            address,
            -1,
            ActorNotExist,
            ActorNotExist("actor does not exist"),
            None,
        )

    monkeypatch.setattr(MainActorPool, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(MainActorPool, "call", fake_call)

    main_ref = create_actor_ref(pool.external_address, b"stale-actor")
    result = await pool.destroy_actor(DestroyActorMessage(new_message_id(), main_ref))
    assert isinstance(result, ErrorMessage)
    assert actor_ref not in pool._allocated_actors[sub_address]


class _FailPreDestroyActor(Actor):
    __test__ = False

    async def __pre_destroy__(self):
        raise RuntimeError("cleanup failed")


@pytest.mark.asyncio
async def test_rollback_created_actor_survives_pre_destroy_failure(monkeypatch):
    """A failing ``__pre_destroy__`` must not prevent the registry rollback."""
    pool = _make_unit_sub_pool()

    async def _fail_notify(self, message):
        raise ConnectionError("simulated main pool notification failure")

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _fail_notify)
    message = CreateActorMessage(
        new_message_id(),
        _FailPreDestroyActor,
        b"cleanup-fail",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=False,
    )
    with pytest.raises(
        ConnectionError, match="simulated main pool notification failure"
    ):
        await pool.create_actor(message)

    assert b"cleanup-fail" not in pool._actors


class _CancelPreDestroyActor(Actor):
    __test__ = False

    async def __pre_destroy__(self):
        raise asyncio.CancelledError()


@pytest.mark.asyncio
async def test_rollback_created_actor_propagates_cancellation(monkeypatch):
    """Cancellation during the rollback clean up is propagated, not swallowed."""
    pool = _make_unit_sub_pool()

    async def _fail_notify(self, message):
        raise ConnectionError("simulated main pool notification failure")

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _fail_notify)
    message = CreateActorMessage(
        new_message_id(),
        _CancelPreDestroyActor,
        b"cancel-cleanup",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=False,
    )
    with pytest.raises(asyncio.CancelledError):
        await pool.create_actor(message)

    assert b"cancel-cleanup" not in pool._actors


@pytest.mark.asyncio
async def test_destroy_drops_allocation_when_sub_pool_lost_actor():
    """A real ``ActorNotExist`` reply from the sub pool clears the main entry."""
    pool = await _new_pool(n_process=1)
    async with pool:
        main_address = pool.external_address
        sub_address = pool._config.get_external_addresses()[1]
        await create_actor(_TestActor, address=sub_address, uid="stale-e2e")
        main_ref = create_actor_ref(main_address, "stale-e2e")
        assert await has_actor(main_ref) is True

        # destroy the actor on the sub pool directly (from_main=True skips the
        # notification), leaving the main pool with a stale allocation entry
        sub_ref = create_actor_ref(sub_address, "stale-e2e")
        result = await pool.call(
            sub_address,
            DestroyActorMessage(new_message_id(), sub_ref, from_main=True),
        )
        assert isinstance(result, ResultMessage)
        assert await has_actor(main_ref) is True

        with pytest.raises(ActorNotExist):
            await destroy_actor(main_ref)
        assert await has_actor(main_ref) is False


@pytest.mark.asyncio
async def test_concurrent_creates_keep_allocation_consistent():
    """Concurrent creates must not mix up placeholders/registries or leak slots."""
    pool = await _new_pool(n_process=1, labels=[None, "label"])
    async with pool:
        results = await asyncio.gather(
            *[
                create_actor(
                    _TestActor,
                    address=pool.external_address,
                    uid=f"slot-{i}",
                    allocate_strategy=IdleLabel("label", "slot"),
                )
                for i in range(20)
            ],
            return_exceptions=True,
        )
        winners = [r for r in results if not isinstance(r, BaseException)]
        assert len(winners) == 1
        assert all(isinstance(r, NoIdleSlot) for r in results if r not in winners)

        # the winning placeholder is not left behind: the slot can be reused
        await destroy_actor(winners[0])
        ref = await create_actor(
            _TestActor,
            address=pool.external_address,
            uid="slot-retry",
            allocate_strategy=IdleLabel("label", "slot"),
        )
        assert await ref.add(1) == 1
        await destroy_actor(ref)

        # concurrent main-pool creates share the same allocation dict without
        # stepping on each other's entries
        results = await asyncio.gather(
            *[
                create_actor(
                    _TestActor,
                    address=pool.external_address,
                    uid=f"main-{i}",
                    allocate_strategy=MainPool(),
                )
                for i in range(20)
            ],
            return_exceptions=True,
        )
        refs = [r for r in results if not isinstance(r, BaseException)]
        assert len(refs) == 20
        for actor in refs:
            await destroy_actor(actor)
        for i in range(20):
            assert (
                await has_actor(create_actor_ref(pool.external_address, f"main-{i}"))
                is False
            )
