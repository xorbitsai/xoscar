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
from pathlib import Path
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
from ....errors import ActorNotExist, NoIdleSlot, SendMessageFailed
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
async def test_idle_label_slot_released_on_known_create_failure(monkeypatch):
    """A create that failed with a returned error must release its slot.

    The in-flight placeholder used to be removed only on the success path, so
    a confirmed failure while forwarding leaked the allocation slot and every
    later create raised ``NoIdleSlot``.
    """
    pool = await _new_pool(n_process=1, labels=[None, "label"])
    async with pool:
        address = pool.external_address
        strategy = IdleLabel("label", "slot")

        async def _fail_call(self, dest_address, message):
            return ErrorMessage(
                message.message_id,
                dest_address,
                -1,
                ConnectionError,
                ConnectionError("simulated forwarding failure"),
                None,
            )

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

    async def _reject_notify(self, message):
        return ErrorMessage(
            new_message_id(),
            "dummy://main",
            -1,
            ConnectionError,
            ConnectionError("simulated main pool notification failure"),
            None,
        )

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _reject_notify)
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

    async def _reject_notify(self, message):
        return ErrorMessage(
            new_message_id(),
            "dummy://main",
            -1,
            ConnectionError,
            ConnectionError("simulated main pool notification failure"),
            None,
        )

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _reject_notify)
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

    async def _reject_notify(self, message):
        return ErrorMessage(
            new_message_id(),
            "dummy://main",
            -1,
            ConnectionError,
            ConnectionError("simulated main pool notification failure"),
            None,
        )

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _reject_notify)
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


class _SlowPostCreateActor(Actor):
    __test__ = False

    started: asyncio.Event
    release: asyncio.Event

    async def __post_create__(self):
        _SlowPostCreateActor.started.set()
        await _SlowPostCreateActor.release.wait()
        raise RuntimeError("late post create failure")


@pytest.mark.asyncio
async def test_late_post_create_failure_keeps_replacement():
    """An old post-create hook must not unregister a newer actor with the same uid."""
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        _SlowPostCreateActor.started = asyncio.Event()
        _SlowPostCreateActor.release = asyncio.Event()

        create_task = asyncio.create_task(
            create_actor(
                _SlowPostCreateActor,
                address=address,
                uid="reused",
                allocate_strategy=MainPool(),
            )
        )
        await asyncio.wait_for(_SlowPostCreateActor.started.wait(), 10)

        # destroy the half-created actor and reuse its uid
        old_ref = create_actor_ref(address, "reused")
        await destroy_actor(old_ref)
        replacement = await create_actor(
            _TestActor,
            address=address,
            uid="reused",
            allocate_strategy=MainPool(),
        )
        assert await replacement.add(1) == 1

        # the old post-create hook now fails; the replacement must stay intact
        _SlowPostCreateActor.release.set()
        with pytest.raises(RuntimeError, match="late post create failure"):
            await create_task
        assert await has_actor(old_ref) is True
        assert await replacement.add(1) == 2


@pytest.mark.asyncio
async def test_late_destroy_reply_keeps_replacement(monkeypatch):
    """A late destroy reply must not drop the allocation of a recreated actor."""
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        await create_actor(
            _TestActor,
            address=address,
            uid="late-destroy",
            allocate_strategy=ProcessIndex(1),
        )
        main_ref = create_actor_ref(address, "late-destroy")

        original_call = MainActorPool.call
        destroyed = asyncio.Event()
        release = asyncio.Event()

        async def _hold_destroy_reply(self, dest_address, message):
            result = await original_call(self, dest_address, message)
            if isinstance(message, DestroyActorMessage) and message.from_main:
                destroyed.set()
                await release.wait()
            return result

        monkeypatch.setattr(MainActorPool, "call", _hold_destroy_reply)
        try:
            destroy_task = asyncio.create_task(destroy_actor(main_ref))
            await asyncio.wait_for(destroyed.wait(), 10)

            # the sub pool has destroyed the old actor; recreate the same uid
            replacement = await create_actor(
                _TestActor,
                address=address,
                uid="late-destroy",
                allocate_strategy=ProcessIndex(1),
            )
            assert await replacement.add(1) == 1
            assert await has_actor(main_ref) is True

            # release the old reply: it must not remove the new allocation
            release.set()
            await destroy_task
            assert await has_actor(main_ref) is True
            assert await replacement.add(1) == 2
        finally:
            release.set()
            monkeypatch.undo()

        await destroy_actor(main_ref)
        assert await has_actor(main_ref) is False


@pytest.mark.asyncio
async def test_idle_label_reservation_kept_on_unknown_create_outcome(monkeypatch):
    """An ambiguous create outcome must keep the ``IdleLabel`` reservation.

    If the reply is lost, the sub pool may have created the actor; releasing the
    reservation would let a second create use the same label/slot while the
    first actor is still alive.
    """
    pool = await _new_pool(n_process=1, labels=[None, "label"])
    async with pool:
        address = pool.external_address
        sub_address = pool._config.get_external_addresses()[1]
        original_call = MainActorPool.call

        async def _lose_create_reply(self, dest_address, message):
            result = await original_call(self, dest_address, message)
            if isinstance(message, CreateActorMessage) and message.from_main:
                raise ConnectionError("simulated lost create reply")
            return result

        monkeypatch.setattr(MainActorPool, "call", _lose_create_reply)
        try:
            with pytest.raises(ConnectionError, match="simulated lost create reply"):
                await create_actor(
                    _TestActor,
                    address=address,
                    uid="lost-1",
                    allocate_strategy=IdleLabel("label", "slot"),
                )
        finally:
            monkeypatch.undo()

        # the actor was really created on the sub pool
        sub_ref = create_actor_ref(sub_address, "lost-1")
        assert await sub_ref.add(1) == 1

        # the reservation stays: the same slot must not be handed out again
        with pytest.raises(NoIdleSlot):
            await create_actor(
                _TestActor,
                address=address,
                uid="lost-2",
                allocate_strategy=IdleLabel("label", "slot"),
            )

        # clean up the actor and the test-only reservation
        await destroy_actor(sub_ref)
        pool._allocated_actors[sub_address].pop(None, None)


@pytest.mark.asyncio
async def test_sub_pool_keeps_actor_when_notification_outcome_unknown(monkeypatch):
    """An ambiguous notification failure must not destroy the local actor."""
    pool = _make_unit_sub_pool()
    _RollbackActor.destroyed = False
    _RollbackActor.pool_ref = pool
    _RollbackActor.registered_during_cleanup = None

    async def _fail_notify(self, message):
        raise ConnectionError("simulated notification transport failure")

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _fail_notify)
    message = CreateActorMessage(
        new_message_id(),
        _RollbackActor,
        b"ambiguous-unit",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=False,
    )
    with pytest.raises(
        ConnectionError, match="simulated notification transport failure"
    ):
        await pool.create_actor(message)

    # main may already have registered the actor; keep the local instance
    assert b"ambiguous-unit" in pool._actors
    assert _RollbackActor.destroyed is False
    pool._actors.clear()


class _SlowDestroyActor(Actor):
    __test__ = False

    post_started: asyncio.Event
    post_release: asyncio.Event
    destroy_started: asyncio.Event
    destroy_release: asyncio.Event

    async def __post_create__(self):
        type(self).post_started.set()
        await type(self).post_release.wait()
        raise RuntimeError("late post create failure")

    async def __pre_destroy__(self):
        type(self).destroy_started.set()
        await type(self).destroy_release.wait()


@pytest.mark.asyncio
async def test_late_destroy_does_not_remove_replacement():
    """A destroy parked in pre-destroy must not delete a replacement actor."""
    pool = await _new_pool(n_process=1)
    async with pool:
        address = pool.external_address
        uid = "reverse-order"
        _SlowDestroyActor.post_started = asyncio.Event()
        _SlowDestroyActor.post_release = asyncio.Event()
        _SlowDestroyActor.destroy_started = asyncio.Event()
        _SlowDestroyActor.destroy_release = asyncio.Event()

        create_task = asyncio.create_task(
            create_actor(
                _SlowDestroyActor,
                address=address,
                uid=uid,
                allocate_strategy=MainPool(),
            )
        )
        await asyncio.wait_for(_SlowDestroyActor.post_started.wait(), 10)
        old_ref = create_actor_ref(address, uid)
        destroy_task = asyncio.create_task(destroy_actor(old_ref))
        await asyncio.wait_for(_SlowDestroyActor.destroy_started.wait(), 10)

        # The old post-create fails while destroy is parked in pre-destroy;
        # the rollback frees the uid and a replacement is created.
        _SlowDestroyActor.post_release.set()
        with pytest.raises(RuntimeError, match="late post create failure"):
            await create_task
        replacement = await create_actor(
            _TestActor,
            address=address,
            uid=uid,
            allocate_strategy=MainPool(),
        )
        assert await replacement.add(1) == 1

        # The old destroy resumes; it must not delete the replacement.
        _SlowDestroyActor.destroy_release.set()
        await destroy_task
        assert await has_actor(old_ref) is True
        assert await replacement.add(1) == 2


@pytest.mark.asyncio
async def test_sub_pool_keeps_actor_when_reply_send_failed(monkeypatch):
    """``SendMessageFailed`` is an ambiguous outcome: keep the local actor."""
    pool = _make_unit_sub_pool()
    _RollbackActor.destroyed = False
    _RollbackActor.pool_ref = pool
    _RollbackActor.registered_during_cleanup = None

    async def _fallback_notify(self, message):
        # this is the fallback ErrorMessage produced by ``_send_channel`` when
        # sending the successful registration reply failed
        return ErrorMessage(
            new_message_id(),
            "dummy://main",
            -1,
            SendMessageFailed,
            SendMessageFailed("Error when sending message"),
            None,
        )

    monkeypatch.setattr(SubActorPool, "notify_main_pool_to_create", _fallback_notify)
    message = CreateActorMessage(
        new_message_id(),
        _RollbackActor,
        b"fallback-unit",
        (),
        {},
        allocate_strategy=AddressSpecified("dummy://sub"),
        from_main=False,
    )
    with pytest.raises(SendMessageFailed):
        await pool.create_actor(message)

    # main may already have applied the registration; keep the local actor
    assert b"fallback-unit" in pool._actors
    assert _RollbackActor.destroyed is False
    pool._actors.clear()


class _FileGatedActor(Actor):
    __test__ = False

    def __init__(self, gate_dir):
        self.gate_dir = gate_dir

    async def __post_create__(self):
        (Path(self.gate_dir) / "post_started").write_text("")
        while not (Path(self.gate_dir) / "post_release").exists():
            await asyncio.sleep(0.01)
        raise RuntimeError("late post create failure")

    async def __pre_destroy__(self):
        (Path(self.gate_dir) / "destroy_started").write_text("")
        while not (Path(self.gate_dir) / "destroy_release").exists():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_sub_pool_late_destroy_does_not_unregister_replacement(tmp_path):
    """A direct sub-pool destroy must not unregister a recreated replacement."""
    pool = await _new_pool(n_process=1)
    async with pool:
        main_address = pool.external_address
        sub_address = pool._config.get_external_addresses()[1]
        uid = "sub-reverse-order"

        create_task = asyncio.create_task(
            create_actor(
                _FileGatedActor,
                str(tmp_path),
                address=sub_address,
                uid=uid,
            )
        )
        for _ in range(1000):
            if (tmp_path / "post_started").exists():
                break
            await asyncio.sleep(0.01)
        assert (tmp_path / "post_started").exists()

        sub_ref = create_actor_ref(sub_address, uid)
        destroy_task = asyncio.create_task(destroy_actor(sub_ref))
        for _ in range(1000):
            if (tmp_path / "destroy_started").exists():
                break
            await asyncio.sleep(0.01)
        assert (tmp_path / "destroy_started").exists()

        # old post-create fails, freeing the uid; a replacement is created and
        # registered with the main pool while the old destroy is parked
        (tmp_path / "post_release").write_text("")
        with pytest.raises(RuntimeError, match="late post create failure"):
            await create_task
        replacement = await create_actor(_TestActor, address=sub_address, uid=uid)
        main_ref = create_actor_ref(main_address, uid)
        for _ in range(200):
            if await has_actor(main_ref):
                break
            await asyncio.sleep(0.01)
        assert await has_actor(main_ref) is True
        assert await replacement.add(1) == 1

        # releasing the old destroy must not unregister the replacement
        (tmp_path / "destroy_release").write_text("")
        await destroy_task
        assert await has_actor(main_ref) is True
        assert await replacement.add(1) == 2
