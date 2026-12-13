# Copyright 2026 Xorbits Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import xoscar as xo

from ...allocate_strategy import AddressSpecified, RandomSubPool
from ...config import ActorPoolConfig
from ...message import ControlMessage, ControlMessageType, new_message_id
from ...router import Router
from .. import handoff
from ..handoff import SubPoolProcess
from ..pool import MainActorPool

pytestmark = pytest.mark.asyncio


def shift_psutil_wall_clock(monkeypatch, seconds):
    create_time = psutil.Process.create_time
    boot_time = psutil.boot_time
    monkeypatch.setattr(
        psutil.Process, "create_time", lambda process: create_time(process) + seconds
    )
    monkeypatch.setattr(psutil, "boot_time", lambda: boot_time() + seconds)


class CounterActor(xo.StatelessActor):
    def __init__(self, delay=0):
        super().__init__()
        self.value = 0
        self.delay = delay

    async def __post_create__(self):
        await asyncio.sleep(self.delay)

    def add(self, value):
        self.value += value
        return self.value, os.getpid()

    async def check_after_clock_shift(self, seconds):
        with pytest.MonkeyPatch.context() as clock:
            shift_psutil_wall_clock(clock, seconds)
            # Leave time for more than one parent watcher poll.
            await asyncio.sleep(0.3)
            return os.getpid()

    @xo.generator
    async def stream(self):
        for i in range(5):
            yield i
            await asyncio.sleep(0.02)

    async def wait_file(self, path):
        while not Path(path).exists():
            await asyncio.sleep(0.02)
        return self.value, os.getpid()

    async def create_other(self, uid, delay=0):
        return await xo.create_actor(CounterActor, delay, uid=uid, address=self.address)

    async def destroy_other(self, ref):
        await xo.destroy_actor(ref)

    async def lookup(self, uid):
        return await xo.actor_ref(address=self.address, uid=uid)


@pytest.fixture(autouse=True)
def clear_router():
    yield
    Router.set_instance(None)


async def create_pool(n_process=0, **kwargs):
    return await xo.create_actor_pool("127.0.0.1", n_process=n_process, **kwargs)


async def actor(pool, uid="counter", address=None):
    return await xo.create_actor(
        CounterActor,
        uid=uid,
        address=pool.external_address,
        allocate_strategy=AddressSpecified(address) if address else RandomSubPool(),
    )


async def wait_until(predicate, timeout=10):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.02)

    await asyncio.wait_for(wait(), timeout)


def write_json(path, data):
    # File existence signals readiness. Publish only after closing the writer.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


async def read_json(path, *, timeout=30):
    # Windows cold starts with coverage and optional dependencies can exceed
    # 10s before a helper and its actor sub pools publish their ready file.
    await wait_until(path.exists, timeout=timeout)
    return json.loads(path.read_text())


@pytest.mark.parametrize("internal", ["127.0.0.1:0", "unixsocket:///1"])
async def test_bound_address_is_preserved_in_handoff_config(internal):
    config = ActorPoolConfig()
    config.add_pool_conf(1, None, internal, "127.0.0.1:0")
    config.reset_pool_external_address(1, "127.0.0.1:12345")
    expected = "127.0.0.1:12345" if internal == "127.0.0.1:0" else internal
    assert config.get_pool_config(1)["internal_address"] == expected
    assert config.external_to_internal_address_map == {"127.0.0.1:12345": expected}
    # Recovery may bind a different port after a later handoff.
    config.reset_pool_external_address(1, "127.0.0.1:23456")
    expected = "127.0.0.1:23456" if internal == "127.0.0.1:0" else internal
    assert config.get_pool_config(1)["internal_address"] == expected
    assert config.external_to_internal_address_map == {"127.0.0.1:23456": expected}


async def test_handoff_preserves_state_stream_and_main_actors():
    async with await create_pool(2) as old, await create_pool() as new:
        assert type(old) is MainActorPool and type(new) is MainActorPool
        assert not hasattr(xo, "take_over_actor_pool")
        main_old = await xo.create_actor(
            CounterActor, uid="control", address=old.external_address
        )
        main_new = await xo.create_actor(
            CounterActor, uid="control", address=new.external_address
        )
        refs = [
            await actor(old, f"counter{i}", addr)
            for i, addr in enumerate(old.sub_processes)
        ]
        ref = refs[0]
        assert (await ref.add(7))[0] == 7
        pid = (await ref.add(0))[1]
        stream = await ref.stream()
        assert await stream.__anext__() == 0
        try:
            addresses = await old.handoff_to(new.external_address)
            assert set(addresses) == {r.address for r in refs}
            assert not old.sub_processes
            assert new._monitor_task is not None
            assert main_old.uid in old._actors and main_new.uid in new._actors
            assert all(
                isinstance(p, SubPoolProcess) for p in new.sub_processes.values()
            )
            found = await xo.actor_ref(address=new.external_address, uid="counter0")
            assert await found.add(3) == (10, pid)
            assert (await refs[0].lookup("counter1")).address == refs[1].address
            assert [i async for i in stream] == [1, 2, 3, 4]
            assert await old.handoff_to(new.external_address) == addresses
            with pytest.raises(RuntimeError, match="handed off"):
                await old.append_sub_pool()
            for address, command in (
                (ref.address, ControlMessageType.stop),
                (ref.address, ControlMessageType.sync_config),
                (old.external_address, ControlMessageType.sync_config),
            ):
                with pytest.raises(RuntimeError, match="handoff"):
                    await old.handle_control_command(
                        ControlMessage(new_message_id(), address, command, old._config)
                    )
            await old.stop()
            assert await ref.add(1) == (11, pid)
        finally:
            await stream.destroy()
            stream._gc_destroy = False


async def test_adopted_pool_registration_scaling_and_recovery():
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        old_pid = (await ref.add(1))[1]
        await old.handoff_to(new.external_address)
        # Direct child lifecycle notifications must go to the new main.
        other = await ref.create_other("direct")
        assert (
            await xo.actor_ref(address=new.external_address, uid="direct")
        ).address == ref.address
        await ref.destroy_other(other)
        with pytest.raises(xo.ActorNotExist):
            await xo.actor_ref(address=new.external_address, uid="direct")
        addr = await new.append_sub_pool()
        another = await actor(new, "appended", addr)
        assert (await another.add(1))[0] == 1
        await new.remove_sub_pool(addr)
        new.sub_processes[ref.address].kill()
        await wait_until(lambda: new.sub_processes[ref.address].pid != old_pid)
        await xo.wait_actor_pool_recovered(ref.address, new.external_address)
        assert (await ref.add(1))[0] == 1


@pytest.mark.parametrize(
    "operation", ["reserve_main", "prepare_child", "stage_main", "switch_child"]
)
async def test_precommit_lost_response_rolls_back(monkeypatch, operation):
    async with await create_pool(2) as old, await create_pool() as new:
        refs = [
            await actor(old, f"counter{i}", addr)
            for i, addr in enumerate(old.sub_processes)
        ]
        await refs[0].add(5)
        request = handoff._rpc
        dropped = False

        async def drop_reply(pool, address, op, **content):
            nonlocal dropped
            result = await request(pool, address, op, **content)
            if pool is old and op == operation and not dropped:
                dropped = True
                raise ConnectionResetError("response lost")
            return result

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", drop_reply)
            with pytest.raises(ConnectionResetError, match="response lost"):
                await old.handoff_to(new.external_address)
        assert dropped and old._handoff is None and new._handoff is None
        assert old._monitor_task and not old._monitor_task.done()
        assert (await refs[0].add(2))[0] == 7
        # Both pools remain usable, and the complete transfer can be retried.
        await old.handoff_to(new.external_address)
        assert (await refs[0].add(1))[0] == 8


@pytest.mark.parametrize("execute", [False, True])
async def test_commit_response_loss_can_be_retried(monkeypatch, execute):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        pid = (await ref.add(9))[1]
        request = handoff._rpc

        async def drop_reply(pool, address, op, **content):
            if pool is old and op == "commit_main":
                if execute:
                    await request(pool, address, op, **content)
                raise ConnectionResetError("commit response lost")
            return await request(pool, address, op, **content)

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", drop_reply)
            with pytest.raises(ConnectionResetError):
                await old.handoff_to(new.external_address)
        assert not old.sub_processes
        await old.handoff_to(new.external_address)
        assert await ref.add(1) == (10, pid)


async def test_handoff_drains_lifecycle_without_blocking_calls(monkeypatch):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        # A direct child creation must finish registering before snapshotting.
        pending_create = asyncio.create_task(ref.create_other("slow", 0.3))
        await asyncio.sleep(0.05)
        request = handoff._rpc
        prepared, release = asyncio.Event(), asyncio.Event()

        async def pause(pool, address, op, **content):
            result = await request(pool, address, op, **content)
            if pool is old and op == "prepare_child":
                prepared.set()
                await release.wait()
            return result

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", pause)
            transfer = asyncio.create_task(old.handoff_to(new.external_address))
            await asyncio.wait_for(prepared.wait(), 5)
            assert (await ref.add(3))[0] == 3
            with pytest.raises(RuntimeError, match="Cannot stop"):
                await new.stop()
            with pytest.raises(RuntimeError, match="handoff"):
                await old.append_sub_pool()
            with pytest.raises(RuntimeError, match="handoff"):
                await ref.create_other("frozen")
            release.set()
            await transfer
        slow = await pending_create
        assert (
            await xo.actor_ref(address=new.external_address, uid="slow")
        ).address == slow.address


@pytest.mark.parametrize("cancellations", [1, 3])
async def test_cancellation_completes_the_transfer(monkeypatch, cancellations):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        request = handoff._rpc
        ready, release = asyncio.Event(), asyncio.Event()

        async def pause(pool, address, op, **content):
            result = await request(pool, address, op, **content)
            if pool is old and op == "stage_main":
                ready.set()
                await release.wait()
            return result

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", pause)
            transfer = asyncio.create_task(old.handoff_to(new.external_address))
            await ready.wait()
            for _ in range(cancellations):
                transfer.cancel()
                await asyncio.sleep(0)
            assert not transfer.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await transfer
        assert not old.sub_processes and ref.address in new.sub_processes
        assert (await ref.add(1))[0] == 1


@pytest.mark.parametrize("operation", ["abort_child", "abort_main"])
async def test_repeated_cancellation_completes_rollback(monkeypatch, operation):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        pid = (await ref.add(5))[1]
        request = handoff._rpc
        staged, fail_preparation = asyncio.Event(), asyncio.Event()
        rolling_back, finish_rollback = asyncio.Event(), asyncio.Event()

        async def pause(pool, address, op, **content):
            if pool is old and op == "stage_main":
                staged.set()
                await fail_preparation.wait()
                raise ConnectionResetError("preparation failed")
            if pool is old and op == operation:
                rolling_back.set()
                await finish_rollback.wait()
            return await request(pool, address, op, **content)

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", pause)
            transfer = asyncio.create_task(old.handoff_to(new.external_address))
            try:
                await asyncio.wait_for(staged.wait(), 5)
                transfer.cancel()
                fail_preparation.set()
                await asyncio.wait_for(rolling_back.wait(), 5)
                for _ in range(2):
                    transfer.cancel()
                    await asyncio.sleep(0)
                assert not transfer.done()
                finish_rollback.set()
                with pytest.raises(asyncio.CancelledError):
                    await transfer
            finally:
                fail_preparation.set()
                finish_rollback.set()
                await asyncio.gather(transfer, return_exceptions=True)
        assert old._handoff is None and new._handoff is None
        assert old._monitor_task and not old._monitor_task.done()
        assert await ref.add(1) == (6, pid)
        other = await actor(old, "after_rollback")
        await xo.destroy_actor(other)
        await old.handoff_to(new.external_address)
        assert await ref.add(1) == (7, pid)


async def test_preparation_timeout_rolls_back(monkeypatch):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        request = handoff._rpc

        async def pause(pool, address, op, **content):
            result = await request(pool, address, op, **content)
            if pool is old and op == "stage_main":
                await asyncio.sleep(2)
            return result

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", pause)
            with pytest.raises(asyncio.TimeoutError):
                await old.handoff_to(new.external_address, timeout=0.2)
        assert (await ref.add(1))[0] == 1
        assert old._handoff is None and new._handoff is None


async def test_repeated_handoff():
    async with await create_pool(
        1
    ) as first, await create_pool() as second, await create_pool() as third:
        ref = await actor(first)
        pid = (await ref.add(4))[1]
        await first.handoff_to(second.external_address)
        await second.handoff_to(third.external_address)
        await first.stop()
        await second.stop()
        assert await ref.add(3) == (7, pid)
        assert (
            await xo.actor_ref(address=third.external_address, uid="counter")
        ).address == ref.address


async def test_reject_busy_target_and_actor_conflicts():
    async with await create_pool(1) as old, await create_pool(
        1
    ) as busy, await create_pool() as new:
        ref = await actor(old)
        with pytest.raises(ValueError, match="no sub pools"):
            await old.handoff_to(busy.external_address)
        await xo.create_actor(CounterActor, uid="counter", address=new.external_address)
        with pytest.raises(ValueError, match="conflicting actor"):
            await old.handoff_to(new.external_address)
        assert old._handoff is None and new._handoff is None
        assert (await ref.add(1))[0] == 1


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True, "30"])
async def test_validate_timeout(timeout):
    async with await create_pool() as old:
        with pytest.raises(ValueError, match="timeout"):
            await old.handoff_to("127.0.0.1:1", timeout=timeout)


async def test_validate_target_and_process_identity():
    async with await create_pool() as old:
        with pytest.raises(ValueError, match="different"):
            await old.handoff_to(old.external_address)
        with pytest.raises(ValueError, match="no sub pools"):
            await old.handoff_to("127.0.0.1:1")
    identity = handoff._identity()
    with pytest.raises(ProcessLookupError, match="identity"):
        handoff._process({**identity, "start_time": identity["start_time"] - 1})
    for field in ("machine", "python", "protocol"):
        with pytest.raises(ValueError, match=field):
            handoff._check_identity({**identity, field: None})


async def test_handoff_rejects_legacy_identity_before_switching_children():
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        _, pid = await ref.add(1)
        legacy_source = {
            "address": old.external_address,
            "pid": os.getpid(),
            "create_time": psutil.Process().create_time(),
            "machine": (handoff._identity()["machine"][0], psutil.boot_time()),
            "python": sys.version_info[:2],
            "protocol": 1,
        }
        for address, operation in (
            (new.external_address, "reserve_main"),
            (ref.address, "prepare_child"),
        ):
            with pytest.raises(ValueError, match="matching protocol"):
                await handoff._rpc(
                    old, address, operation, ticket="legacy", source=legacy_source
                )
        assert new._handoff is None
        assert await ref.add(1) == (2, pid)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs identity")
async def test_linux_handoff_survives_wall_clock_change(monkeypatch):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        _, pid = await ref.add(1)
        assert await ref.check_after_clock_shift(-1) == pid

        with monkeypatch.context() as clock:
            shift_psutil_wall_clock(clock, 1)
            assert await old.handoff_to(new.external_address) == [ref.address]
            assert new.sub_processes[ref.address].returncode is None
            assert await ref.check_after_clock_shift(1) == pid
            assert await ref.add(1) == (2, pid)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs identity")
async def test_linux_process_identity_rejects_different_boot_and_zombie():
    identity = handoff._identity()
    with pytest.raises(ValueError, match="matching machine"):
        handoff._check_identity(
            {**identity, "machine": (identity["machine"][0], "different-boot")}
        )

    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
        process = SubPoolProcess(handoff._process_identity(child.pid))
        await asyncio.to_thread(os.waitid, os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        assert process.returncode == 0
        with pytest.raises(ProcessLookupError, match="has exited"):
            handoff._process(process.identity)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs identity")
async def test_linux_pool_cleanup_uses_process_identity(monkeypatch):
    async with await create_pool() as pool:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(60)"
        )
        try:
            identity = handoff._process_identity(child.pid)
            reused_pid = SubPoolProcess(
                {**identity, "start_time": identity["start_time"] + 1}
            )
            with monkeypatch.context() as clock:
                shift_psutil_wall_clock(clock, -1)
                await pool.kill_sub_pool(reused_pid, force=True)
                handoff._process(identity)
                await pool.kill_sub_pool(SubPoolProcess(identity), force=True)
            assert await asyncio.wait_for(child.wait(), 5) == -signal.SIGKILL
        finally:
            if child.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    child.kill()
                await child.wait()


_SOURCE = """
import asyncio, os, sys
from pathlib import Path
import xoscar as xo
from xoscar.backends.allocate_strategy import RandomSubPool
from xoscar.backends.indigen.tests.test_manager_handoff import CounterActor, write_json
root, target, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
async def main():
    pool = await xo.create_actor_pool("127.0.0.1", n_process=1)
    ref = await xo.create_actor(CounterActor, uid="counter", address=pool.external_address, allocate_strategy=RandomSubPool())
    value, pid = await ref.add(10)
    write_json(root / "ready", {"address": ref.address, "pid": pid})
    while not (root / "go").exists():
        await asyncio.sleep(.02)
    if mode == "lost_commit":
        from xoscar.backends.indigen import handoff
        request = handoff._rpc
        async def drop(pool, address, op, **content):
            if op == "commit_main":
                raise ConnectionResetError("commit not delivered")
            return await request(pool, address, op, **content)
        handoff._rpc = drop
        try:
            await pool.handoff_to(target, timeout=1)
        except ConnectionResetError:
            pass
    elif mode == "partial_commit":
        try:
            await pool.handoff_to(target, timeout=1)
        except ConnectionResetError:
            pass
    else:
        await pool.handoff_to(target)
    if mode in ("stop", "lost_commit", "partial_commit"):
        await pool.stop()
    (root / "done").write_text("done")
asyncio.run(main())
if mode == "abrupt":
    os._exit(0)
"""


@pytest.mark.parametrize(
    "mode", ["stop", "loop_exit", "abrupt", "lost_commit", "partial_commit"]
)
async def test_old_main_process_really_exits(tmp_path, mode, monkeypatch):
    async with await create_pool() as new:
        if mode == "partial_commit":
            request = handoff._rpc
            dropped = False

            async def lose_ack(pool, address, op, **content):
                nonlocal dropped
                result = await request(pool, address, op, **content)
                if pool is new and op == "finish_child" and not dropped:
                    dropped = True
                    raise ConnectionResetError("child acknowledgement lost")
                return result

            monkeypatch.setattr(handoff, "_rpc", lose_ack)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _SOURCE, str(tmp_path), new.external_address, mode
        )
        ref, stream, pending = None, None, None
        try:
            ready = await read_json(tmp_path / "ready")
            ref = await xo.actor_ref(address=ready["address"], uid="counter")
            stream = await ref.stream()
            assert await stream.__anext__() == 0
            pending = asyncio.create_task(ref.wait_file(str(tmp_path / "release")))
            (tmp_path / "go").touch()
            assert await asyncio.wait_for(proc.wait(), 15) == 0
            assert (tmp_path / "done").exists()
            await wait_until(lambda: ready["address"] in new.sub_processes)
            assert await ref.add(2) == (12, ready["pid"])
            assert [i async for i in stream] == [1, 2, 3, 4]
            (tmp_path / "release").touch()
            assert await pending == (12, ready["pid"])
            found = await xo.actor_ref(address=new.external_address, uid="counter")
            assert await found.add(1) == (13, ready["pid"])
        finally:
            (tmp_path / "release").touch()
            if pending:
                with contextlib.suppress(Exception):
                    await pending
            if stream:
                await stream.destroy()
                stream._gc_destroy = False
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


_TARGET = """
import asyncio, os, sys
from pathlib import Path
import xoscar as xo
from xoscar.backends.indigen.tests.test_manager_handoff import write_json
async def main():
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    write_json(Path(sys.argv[1]), {"address": pool.external_address})
    await pool.join()
asyncio.run(main())
"""


async def test_new_main_crash_cleans_adopted_children(tmp_path):
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _TARGET, str(tmp_path / "target")
    )
    try:
        target = await read_json(tmp_path / "target")
        async with await create_pool(1) as old:
            ref = await actor(old)
            process = old.sub_processes[ref.address]
            await old.handoff_to(target["address"])
            proc.kill()
            await proc.wait()
            await wait_until(lambda: process.returncode is not None, timeout=5)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_normal_main_crash_still_cleans_children(tmp_path):
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _SOURCE, str(tmp_path), "unused", "stop"
    )
    try:
        ready = await read_json(tmp_path / "ready")
        child = SubPoolProcess(handoff._process_identity(ready["pid"]))
        proc.kill()
        await proc.wait()
        await wait_until(lambda: child.returncode is not None, timeout=5)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_partial_commit_response_loss(monkeypatch):
    async with await create_pool(2) as old, await create_pool() as new:
        refs = [
            await actor(old, f"counter{i}", addr)
            for i, addr in enumerate(old.sub_processes)
        ]
        request = handoff._rpc
        dropped = False

        async def drop_reply(pool, address, op, **content):
            nonlocal dropped
            result = await request(pool, address, op, **content)
            if pool is new and op == "finish_child" and not dropped:
                dropped = True
                raise ConnectionResetError("partial commit response lost")
            return result

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", drop_reply)
            with pytest.raises(ConnectionResetError):
                await old.handoff_to(new.external_address)
        # A thawed child may register actors before the finish retry.
        direct = await refs[0].create_other("new_during_commit")
        await old.handoff_to(new.external_address)
        assert (
            await xo.actor_ref(address=new.external_address, uid="new_during_commit")
        ).address == direct.address
        assert (await refs[1].add(1))[0] == 1


async def test_concurrent_handoffs_have_one_winner():
    async with await create_pool(
        1
    ) as old, await create_pool() as first, await create_pool() as second:
        ref = await actor(old)
        results = await asyncio.gather(
            old.handoff_to(first.external_address),
            old.handoff_to(second.external_address),
            return_exceptions=True,
        )
        assert sum(isinstance(result, list) for result in results) == 1
        assert (ref.address in first.sub_processes) != (
            ref.address in second.sub_processes
        )
        assert (await ref.add(1))[0] == 1


async def test_unconfirmed_rollback_does_not_resume_old_owner(monkeypatch):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        request = handoff._rpc

        async def fail(pool, address, op, **content):
            if pool is old and op == "stage_main":
                raise ConnectionResetError("preparation failed")
            if op == "abort_child":
                raise ConnectionResetError("rollback not confirmed")
            return await request(pool, address, op, **content)

        with monkeypatch.context() as m:
            m.setattr(handoff, "_rpc", fail)
            with pytest.raises(RuntimeError, match="rollback was not confirmed"):
                await old.handoff_to(new.external_address)
        assert old._handoff["phase"] == "rollback_failed"
        assert new._handoff["phase"] == "aborting"
        with pytest.raises(RuntimeError, match="handoff"):
            await old.append_sub_pool()
        await old.handoff_to(new.external_address)
        assert (await ref.add(1))[0] == 1


async def test_handoff_cancels_monitor_before_its_first_run(monkeypatch):
    async with await create_pool(1) as old, await create_pool() as new:
        ref = await actor(old)
        old._monitor_task.cancel()
        await asyncio.gather(old._monitor_task, return_exceptions=True)
        old._monitor_task = None
        wait_idle = old._lifecycle_idle.wait

        async def install_unstarted_monitor():
            await wait_idle()
            # No yield between creating the task and handoff cancelling it.
            old._monitor_task = asyncio.create_task(old.monitor_sub_pools())

        monkeypatch.setattr(old._lifecycle_idle, "wait", install_unstarted_monitor)
        await old.handoff_to(new.external_address)
        assert (await ref.add(1))[0] == 1


async def test_incompatible_transport_does_not_change_ownership():
    async with await create_pool(1) as old, await create_pool(
        extra_conf={"socket": {"connect_timeout": 10}}
    ) as new:
        ref = await actor(old)
        with pytest.raises(ValueError, match="matching transport"):
            await old.handoff_to(new.external_address)
        assert old._handoff is None and new._handoff is None
        assert (await ref.add(1))[0] == 1


_ABANDON_SOURCE = r"""
import asyncio, os, sys
from pathlib import Path
import xoscar as xo
from xoscar.backends.indigen import handoff
from xoscar.backends.indigen.tests.test_manager_handoff import write_json
root, target, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
async def main():
    pool = await xo.create_actor_pool("127.0.0.1", n_process=2)
    write_json(root / "ready", [p.identity for p in pool.sub_processes.values()])
    request = handoff._rpc
    async def abandon(pool, address, operation, **content):
        result = await request(pool, address, operation, **content)
        if (mode == "reserved" and operation == "reserve_main") or (mode == "partial" and operation == "switch_child"):
            os._exit(0)
        return result
    handoff._rpc = abandon
    await pool.handoff_to(target, timeout=2)
asyncio.run(main())
"""


@pytest.mark.parametrize("mode", ["reserved", "partial"])
async def test_abandoned_preparation_reclaims_children(tmp_path, mode):
    async with await create_pool() as new:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _ABANDON_SOURCE,
            str(tmp_path),
            new.external_address,
            mode,
        )
        children = []
        try:
            identities = await read_json(tmp_path / "ready")
            children = [SubPoolProcess(identity) for identity in identities]
            assert await asyncio.wait_for(proc.wait(), 15) == 0
            # Allow expiry, the source probe and both child RPC rounds to time
            # out: Windows TCP connects can finish after the original 10s.
            await wait_until(lambda: new._handoff is None, timeout=20)
            await wait_until(lambda: all(p.returncode is not None for p in children))
            assert not new.sub_processes
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            for process in children:
                if process.returncode is None:
                    process.kill()


async def test_failed_adoption_releases_prepared_handles(monkeypatch):
    async with await create_pool(2) as old, await create_pool() as new:
        refs = [
            await actor(old, f"counter{i}", address)
            for i, address in enumerate(old.sub_processes)
        ]
        adopt = SubPoolProcess.adopted
        prepared = []
        jobs = []

        def fail_second(identity, owner):
            if prepared:
                raise OSError("Cannot duplicate job handle")
            process = adopt(identity, owner)
            prepared.append(process)
            jobs.append(process._job)
            return process

        with monkeypatch.context() as patch:
            patch.setattr(SubPoolProcess, "adopted", fail_second)
            with pytest.raises(OSError, match="duplicate job"):
                await old.handoff_to(new.external_address)
        assert old._handoff is None and new._handoff is None
        assert not new.sub_processes
        assert prepared[0]._job is None
        assert all(job is None or job.closed for job in jobs)
        for ref in refs:
            assert (await ref.add(1))[0] == 1
        await old.handoff_to(new.external_address)
        for ref in refs:
            assert (await ref.add(1))[0] == 2


@pytest.mark.parametrize(
    "platform,offset,allowed",
    [
        ("win32", 0.001, True),
        ("win32", 1, True),
        ("win32", 2, False),
        ("darwin", 0.001, False),
    ],
)
async def test_machine_identity_clock_precision(monkeypatch, platform, offset, allowed):
    local = handoff._identity()
    local["start_time"] = psutil.Process().create_time()
    local["machine"] = (local["machine"][0], psutil.boot_time())
    monkeypatch.setattr(handoff, "_identity", lambda: local)
    monkeypatch.setattr(handoff, "sys", SimpleNamespace(platform=platform))
    remote = {**local, "machine": (local["machine"][0], local["machine"][1] + offset)}
    if not allowed:
        with pytest.raises(ValueError, match="matching machine"):
            handoff._check_identity(remote)
        return
    handoff._check_identity(remote)
    for invalid in (None, (local["machine"][0],), (local["machine"][0], None)):
        with pytest.raises(ValueError, match="matching machine"):
            handoff._check_identity({**remote, "machine": invalid})
    with pytest.raises(ValueError, match="matching machine"):
        handoff._check_identity(
            {**remote, "machine": ("different-host", remote["machine"][1])}
        )
    with pytest.raises(ProcessLookupError, match="identity changed"):
        handoff._check_identity({**remote, "start_time": remote["start_time"] + 1})
