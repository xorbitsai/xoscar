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
"""T07 / T01 / T04 real Gloo multi-process tests (Windows libuv and Linux TCP).

Each test spawns ``world_size`` fresh processes with ``multiprocessing`` (spawn
context), picks a dynamic TCP port, builds a ``ProcessGroupGloo`` through the
public options (TCPStore backed) and checks exit codes, results and deadlines.
Runs on Windows (libuv) and WSL/Linux (tcp).
"""
import asyncio
import multiprocessing as mp
import os
import socket
import time
import traceback

import numpy as np
import pytest

from ... import Actor, create_actor_pool, get_pool_config
from ...context import get_context
from ...utils import is_linux
from ..common import (
    RANK_ADDRESS_ENV_KEY,
    RENDEZVOUS_MASTER_IP_ENV_KEY,
    RENDEZVOUS_MASTER_PORT_ENV_KEY,
    AllReduceAlgorithm,
    CollectiveReduceOp,
)
from ..core import allreduce, init_process_group

SUPPORTED_DTYPES = [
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


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _make_pg(
    rank, world_size, port, group_name=None, *, session=None, global_ranks=None
):
    from ..process_group import ProcessGroup, ProcessGroupGloo

    options = ProcessGroup.Options()
    options.master_ip = "127.0.0.1"
    options.master_port = port
    return ProcessGroupGloo(
        "127.0.0.1",
        rank,
        world_size,
        group_name=group_name,
        pg_options=options,
        session=session,
        global_ranks=global_ranks,
    )


def _run_workers(target, world_size, timeout=120):
    """Spawn ``world_size`` workers, enforce deadline/exit codes, collect logs."""
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=target, args=(rank, world_size, port, queue))
        for rank in range(world_size)
    ]
    for proc in processes:
        proc.start()
    deadline = time.monotonic() + timeout
    try:
        for proc in processes:
            proc.join(max(0.0, deadline - time.monotonic()))
        alive = [proc for proc in processes if proc.is_alive()]
        if alive:
            for proc in alive:
                proc.terminate()
            for proc in alive:
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(2)
        messages = []
        for _ in range(world_size):
            try:
                messages.append(queue.get(timeout=5))
            except Exception:
                break
    finally:
        for proc in processes:
            if proc.is_alive():  # pragma: no cover - defensive
                proc.kill()
                proc.join(2)
        queue.close()
        queue.cancel_join_thread()

    errors = [m for m in messages if m[0] == "error"]
    oks = sorted(m[1] for m in messages if m[0] == "ok")
    details = "\n".join(f"--- rank {m[1]} traceback ---\n{m[2]}" for m in errors)
    assert not alive, (
        f"Gloo workers timed out after {timeout}s (alive ranks: "
        f"{[i for i, p in enumerate(processes) if p in alive]}). {details}"
    )
    assert not errors, f"Gloo worker(s) failed:\n{details}"
    bad_codes = [
        (i, proc.exitcode) for i, proc in enumerate(processes) if proc.exitcode != 0
    ]
    assert not bad_codes, f"Gloo workers exited nonzero: {bad_codes}. {details}"
    assert oks == list(
        range(world_size)
    ), f"missing worker results: got {oks}, messages={messages}"


def _worker_entry(rank, world_size, port, queue, body):
    try:
        body(rank, world_size, port)
    except BaseException:
        queue.put(("error", rank, traceback.format_exc()))
        raise
    else:
        queue.put(("ok", rank))


# ---------------------------------------------------------------------------
# T07: allreduce RING / BCUBE / UNSPECIFIED across all dtypes and tags
# ---------------------------------------------------------------------------


def _allreduce_body(rank, world_size, port):
    from ..common import AllReduceAlgorithm, CollectiveReduceOp

    pg = _make_pg(rank, world_size, port)
    expected_sum = sum(range(1, world_size + 1))

    # Both explicit algorithms plus the UNSPECIFIED pass-through and raw ints.
    for algorithm in (
        AllReduceAlgorithm.RING,
        AllReduceAlgorithm.BCUBE,
        AllReduceAlgorithm.UNSPECIFIED,
        0,
        1,
        2,
    ):
        for dtype in SUPPORTED_DTYPES:
            send = np.full(8, rank + 1, dtype=dtype)
            recv = np.zeros(8, dtype=dtype)
            pg.allreduce(send, recv, algorithm=algorithm)
            if np.issubdtype(dtype, np.integer):
                np.testing.assert_array_equal(
                    recv, np.full(8, expected_sum, dtype=dtype)
                )
            else:
                np.testing.assert_allclose(
                    recv.astype(np.float64),
                    np.full(8, expected_sum, dtype=np.float64),
                    rtol=1e-3,
                    atol=1e-3,
                )

    # 2-D float32 with BCUBE and non-zero tag.
    send2 = np.arange(15, dtype=np.float32).reshape(3, 5) + rank
    recv2 = np.zeros_like(send2)
    pg.allreduce(
        send2,
        recv2,
        op=CollectiveReduceOp.SUM,
        algorithm=AllReduceAlgorithm.BCUBE,
        tag=5,
    )
    expected2 = np.arange(15, dtype=np.float32).reshape(3, 5) * world_size + sum(
        range(world_size)
    )
    np.testing.assert_allclose(recv2, expected2, rtol=1e-5, atol=1e-4)

    # Different tags with different payloads, back to back: correct matching.
    for tag, base in ((7, 100), (13, 1000)):
        send = np.full(8, base + rank, dtype=np.int32)
        recv = np.zeros(8, dtype=np.int32)
        pg.allreduce(send, recv, tag=tag, algorithm=AllReduceAlgorithm.RING)
        expected = world_size * base + sum(range(world_size))
        np.testing.assert_array_equal(recv, np.full(8, expected, dtype=np.int32))

    # In-place allreduce (same buffer) with both algorithms.
    for algorithm in (AllReduceAlgorithm.RING, AllReduceAlgorithm.BCUBE):
        buf = np.arange(7, dtype=np.float32) + rank
        expected_buf = np.arange(7, dtype=np.float32) * world_size + sum(
            range(world_size)
        )
        pg.allreduce(buf, buf, algorithm=algorithm)
        np.testing.assert_allclose(buf, expected_buf, rtol=1e-5, atol=1e-4)

    # Old positional ProcessGroupGloo.allreduce(send, recv, op, algorithm, tag).
    send = np.full(4, rank + 1, dtype=np.int32)
    recv = np.zeros(4, dtype=np.int32)
    pg.allreduce(send, recv, CollectiveReduceOp.SUM, AllReduceAlgorithm.BCUBE, 17)
    np.testing.assert_array_equal(recv, np.full(4, expected_sum, dtype=np.int32))

    # Non-zero root reduce still works with validation (root receives sum,
    # non-root output stays untouched).
    root = world_size - 1
    send = np.full(3, rank + 1, dtype=np.int32)
    recv = np.full(3, -7, dtype=np.int32)
    pg.reduce(send, recv, root=root, tag=3)
    if rank == root:
        np.testing.assert_array_equal(recv, np.full(3, expected_sum, dtype=np.int32))
    else:
        np.testing.assert_array_equal(recv, np.full(3, -7, dtype=np.int32))

    # Zero-length allreduce is a local no-op on every rank (no hang, no write).
    empty = np.empty(0, dtype=np.float32)
    pg.allreduce(empty, empty, algorithm=AllReduceAlgorithm.BCUBE)


def _allreduce_worker(rank, world_size, port, queue):
    _worker_entry(rank, world_size, port, queue, _allreduce_body)


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_gloo_allreduce_ring_bcube_unspecified(world_size):
    _run_workers(_allreduce_worker, world_size)


# ---------------------------------------------------------------------------
# T07: subgroup allreduce (group-local ranks) with RING / BCUBE
# ---------------------------------------------------------------------------


def _subgroup_body(rank, world_size, port):
    from ..common import AllReduceAlgorithm

    pg_default = _make_pg(rank, world_size, port)
    expected_default = sum(range(1, world_size + 1))

    def default_allreduce(algorithm):
        send = np.full(4, rank + 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        pg_default.allreduce(send, recv, algorithm=algorithm)
        np.testing.assert_array_equal(
            recv, np.full(4, expected_default, dtype=np.int32)
        )

    default_allreduce(AllReduceAlgorithm.RING)
    default_allreduce(AllReduceAlgorithm.BCUBE)

    # Subgroup of global ranks [0, 1] (group-local ranks 0 and 1), while rank 2
    # is not a member.  Both algorithms must work inside the subgroup.
    if rank < 2:
        # A directly constructed ProcessGroupGloo owns its store/session.  For
        # a second group in the same process, share the default group's
        # session (this is what RankActor does for new_group()).
        pg_sub = _make_pg(
            rank,
            2,
            port,
            group_name="sub01",
            session=pg_default._session,
        )
        # RING -> 1+2=3; BCUBE -> 10+20=30 (tagged).
        for algorithm, expected in (
            (AllReduceAlgorithm.RING, 3),
            (AllReduceAlgorithm.BCUBE, 30),
        ):
            value = (
                rank + 1 if algorithm is AllReduceAlgorithm.RING else 10 * (rank + 1)
            )
            send = np.full(3, value, dtype=np.int32)
            recv = np.zeros(3, dtype=np.int32)
            pg_sub.allreduce(send, recv, algorithm=algorithm, tag=9)
            np.testing.assert_array_equal(recv, np.full(3, expected, dtype=np.int32))

    # The default group still works after the subgroup traffic.
    default_allreduce(AllReduceAlgorithm.BCUBE)


def _subgroup_worker(rank, world_size, port, queue):
    _worker_entry(rank, world_size, port, queue, _subgroup_body)


def test_gloo_allreduce_subgroup_ring_bcubc():
    _run_workers(_subgroup_worker, 3)


# ---------------------------------------------------------------------------
# T01/T04: scatter boundary with guarded views through ProcessGroupGloo
# ---------------------------------------------------------------------------


def _scatter_bounds_body(rank, world_size, port):
    pg = _make_pg(rank, world_size, port)

    # Root 0: each rank's backing array has 4 elements; only views of the first
    # 2 elements are passed.  Guards at indices 2..3 must stay -1 (T01).
    recv_storage = np.full(4, -1, dtype=np.int32)
    recv_view = recv_storage[:2]
    if rank == 0:
        backing0 = np.array([10, 11, 901, 902], dtype=np.int32)
        backing1 = np.array([12, 13, 903, 904], dtype=np.int32)
        pg.scatter([backing0[:2], backing1[:2]], recv_view, root=0, tag=1)
    else:
        pg.scatter(None, recv_view, root=0, tag=1)
    expected = [10, 11] if rank == 0 else [12, 13]
    np.testing.assert_array_equal(recv_storage, expected + [-1, -1])

    # Non-zero root (rank 1), non-root passes an empty placeholder list.
    recv_storage2 = np.full(4, -1, dtype=np.int32)
    recv_view2 = recv_storage2[:2]
    if rank == 1:
        backing0 = np.array([20, 21, 920, 921], dtype=np.int32)
        backing1 = np.array([22, 23, 922, 923], dtype=np.int32)
        pg.scatter([backing0[:2], backing1[:2]], recv_view2, root=1, tag=2)
    else:
        pg.scatter([], recv_view2, root=1, tag=2)
    expected2 = [20, 21] if rank == 0 else [22, 23]
    np.testing.assert_array_equal(recv_storage2, expected2 + [-1, -1])

    # Root 0 with a 3-element slice on rank 0 and a 3-element slice on rank 1
    # (world_size=2; sizes per slice 3): guards of a length-5 storage stay -1.
    recv_storage3 = np.full(5, -1, dtype=np.int32)
    recv_view3 = recv_storage3[:3]
    if rank == 0:
        a = np.array([1, 2, 3, 991, 992], dtype=np.int32)
        b = np.array([4, 5, 6, 993, 994], dtype=np.int32)
        pg.scatter([a[:3], b[:3]], recv_view3, root=0)
    else:
        pg.scatter(None, recv_view3, root=0)
    expected3 = [1, 2, 3] if rank == 0 else [4, 5, 6]
    np.testing.assert_array_equal(recv_storage3, expected3 + [-1, -1])


def _scatter_bounds_worker(rank, world_size, port, queue):
    _worker_entry(rank, world_size, port, queue, _scatter_bounds_body)


def test_gloo_scatter_per_slice_bounds():
    _run_workers(_scatter_bounds_worker, 2)


# ---------------------------------------------------------------------------
# T04/T08: reduce_scatter unequal counts (Linux only) and in-place helper
# ---------------------------------------------------------------------------


def _reduce_scatter_body(rank, world_size, port):
    pg = _make_pg(rank, world_size, port)
    counts = [1, 2, 3]
    total = sum(range(1, world_size + 1))  # 6 for world_size=3
    send = np.full(6, rank + 1, dtype=np.int32)
    send_copy = send.copy()
    recv = np.full(counts[rank], -5, dtype=np.int32)
    pg.reduce_scatter(send, recv, counts)
    np.testing.assert_array_equal(recv, np.full(counts[rank], total, dtype=np.int32))
    # Default path never modifies send_data.
    np.testing.assert_array_equal(send, send_copy)

    # inplace=True: recv must be the rank's contiguous slice of send; result
    # overwrites that slice only.
    send2 = np.arange(6, dtype=np.int32) + 10 * rank
    total_vec = sum(np.arange(6, dtype=np.int32) + 10 * r for r in range(world_size))
    offset = sum(counts[:rank])
    recv_view = send2[offset : offset + counts[rank]]
    pg.reduce_scatter(send2, recv_view, counts, inplace=True)
    np.testing.assert_array_equal(
        send2[offset : offset + counts[rank]],
        total_vec[offset : offset + counts[rank]],
    )


def _reduce_scatter_worker(rank, world_size, port, queue):
    _worker_entry(rank, world_size, port, queue, _reduce_scatter_body)


@pytest.mark.skipif(
    not is_linux(), reason="Gloo reduce_scatter is Linux-only (uv lacks it)"
)
def test_gloo_reduce_scatter_unequal_and_inplace():
    _run_workers(_reduce_scatter_worker, 3)


# ---------------------------------------------------------------------------
# T04: invalid inputs fail locally before native calls, without hanging peers
# ---------------------------------------------------------------------------


def _local_validation_body(rank, world_size, port):
    from ..common import AllReduceAlgorithm

    pg = _make_pg(rank, world_size, port)
    send = np.arange(8, dtype=np.int32)

    def expect(exc_type, fn):
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"expected {exc_type.__name__}")

    # Every rank passes an invalid input of its own; all fail locally before
    # any native call, so no rank is left waiting for a peer.
    expect(ValueError, lambda: pg.allreduce(send[::2], np.zeros(4, dtype=np.int32)))
    readonly = np.zeros(8, dtype=np.int32)
    readonly.flags.writeable = False
    expect(ValueError, lambda: pg.allreduce(send, readonly))
    expect(TypeError, lambda: pg.allreduce(send, np.zeros(8, dtype=np.float32)))
    expect(
        ValueError,
        lambda: pg.allreduce(send, np.zeros(8, dtype=np.int32), algorithm=42),
    )
    expect(
        TypeError,
        lambda: pg.allreduce(send, np.zeros(8, dtype=np.int32), algorithm="ring"),
    )
    expect(ValueError, lambda: pg.allreduce(send, np.zeros(8, dtype=np.int32), tag=-1))
    expect(
        ValueError,
        lambda: pg.reduce(send, np.zeros(8, dtype=np.int32), root=world_size),
    )
    expect(
        ValueError, lambda: pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [1, 6])
    )
    expect(
        TypeError,
        lambda: pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [3, 5.0]),
    )
    expect(
        TypeError,
        lambda: pg.reduce_scatter(send, np.zeros(2, dtype=np.int32), [True, 7]),
    )
    expect(
        ValueError,
        lambda: pg.alltoall(np.arange(5, dtype=np.int32), np.zeros(5, dtype=np.int32)),
    )
    # Root-only send validation: non-root ranks pass an invalid (read-only)
    # receive buffer, so every rank fails locally without entering native code.
    if rank == 0:
        expect(
            ValueError,
            lambda: pg.scatter(
                [send[:4]] * (world_size - 1), np.zeros(4, dtype=np.int32)
            ),
        )
        expect(
            TypeError,
            lambda: pg.scatter(
                np.arange(16, dtype=np.int32).reshape(world_size, -1),
                np.zeros(4, dtype=np.int32),
            ),
        )
        expect(TypeError, lambda: pg.gather(send, np.zeros(8, dtype=np.float32)))
    else:
        ro = np.zeros(4, dtype=np.int32)
        ro.flags.writeable = False
        expect(ValueError, lambda: pg.scatter(None, ro))
        expect(ValueError, lambda: pg.scatter(ro, ro))
        expect(ValueError, lambda: pg.gather(send[::2], None, root=0))
    # A valid call afterwards proves the group is still healthy and that no
    # partial native state was left behind by the rejected calls.
    recv = np.zeros(8, dtype=np.int32)
    pg.allreduce(send, recv, algorithm=AllReduceAlgorithm.BCUBE, tag=0)


def _local_validation_worker(rank, world_size, port, queue):
    _worker_entry(rank, world_size, port, queue, _local_validation_body)


def test_gloo_invalid_inputs_do_not_reach_native_or_hang():
    _run_workers(_local_validation_worker, 2)


# ---------------------------------------------------------------------------
# T07: public async API end-to-end through RankActor (default RING / BCUBE)
# ---------------------------------------------------------------------------


class _AllreduceAlgorithmActor(Actor):
    """Worker actor that drives the public async allreduce API."""

    def __init__(self, rank, world):
        self._rank = rank
        self._world = world

    async def init_group(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        await init_process_group(self._rank, self._world)

    async def run_default(self, algorithm_value):
        send = np.full(4, self._rank + 1, dtype=np.int32)
        recv = np.zeros(4, dtype=np.int32)
        await allreduce(
            send,
            recv,
            algorithm=AllReduceAlgorithm(int(algorithm_value)),
            tag=7,
        )
        expected = self._world * (self._world + 1) // 2
        np.testing.assert_array_equal(recv, np.full(4, expected, dtype=np.int32))
        # Old six-positional call: (send, recv, op, tag, group_name, stream).
        send2 = np.full(3, self._rank + 1, dtype=np.int32)
        recv2 = np.zeros(3, dtype=np.int32)
        await allreduce(send2, recv2, CollectiveReduceOp.SUM, 11, "default", None)
        np.testing.assert_array_equal(recv2, np.full(3, expected, dtype=np.int32))
        return recv.tolist()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not is_linux(),
    reason="actor-pool public API test follows baseline @require_unix (test_core); "
    "Windows actor path is tests-bench T19",
)
async def test_public_allreduce_algorithm_through_rank_actors():
    port = _free_port()
    env = {
        RENDEZVOUS_MASTER_IP_ENV_KEY: "127.0.0.1",
        RENDEZVOUS_MASTER_PORT_ENV_KEY: str(port),
    }
    pool = await create_actor_pool(
        "127.0.0.1", n_process=2, envs=[dict(env), dict(env)]
    )
    async with pool:
        config = (await get_pool_config(pool.external_address)).as_dict()
        addrs = [a for a in config["mapping"].keys() if a != pool.external_address]
        ctx = get_context()
        r0 = await ctx.create_actor(_AllreduceAlgorithmActor, 0, 2, address=addrs[0])
        r1 = await ctx.create_actor(_AllreduceAlgorithmActor, 1, 2, address=addrs[1])
        await asyncio.gather(r0.init_group(), r1.init_group())
        for algorithm in (AllReduceAlgorithm.RING, AllReduceAlgorithm.BCUBE):
            results = await asyncio.wait_for(
                asyncio.gather(
                    r0.run_default(int(algorithm)),
                    r1.run_default(int(algorithm)),
                ),
                timeout=90,
            )
            assert results == [[3, 3, 3, 3], [3, 3, 3, 3]]
