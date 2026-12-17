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
"""Public asynchronous collective communication API.

Capability matrix (T17d)
------------------------
Two backends are available:

``gloo`` (default, synchronous, CPU)
    Accepts NumPy arrays and raw bytes-like buffers (``bytes``, ``bytearray``,
    ``memoryview``; treated as 1-D ``uint8``) on the host.  Supports all nine
    dtypes ``int8, uint8, int32, uint32, int64, uint64, float16, float32,
    float64`` and the reduce operations ``SUM, PRODUCT, MIN, MAX`` for every
    dtype plus ``BAND, BOR, BXOR`` for integer dtypes.  All eight operators
    work with equal-sized buffers; ``scatter`` takes a list of one buffer per
    rank; ``reduce_scatter`` accepts unequal per-rank counts; ``alltoall``
    splits flat contiguous buffers into ``group_size`` equal chunks.  The
    low-level ``ProcessGroupGloo.allgatherv`` helper adds unequal counts.
    ``reduce_scatter`` is only available on Linux (Gloo's uv transport on
    other platforms does not implement it).

``nccl`` (CUDA)
    Accepts only CuPy device arrays on the group device (no host buffers, no
    implicit host<->device copies).  Supports the same nine dtypes and only
    ``SUM, PRODUCT, MIN, MAX``.  ``reduce_scatter`` requires equal counts on
    every rank (``counts=[n]*group_size`` with ``send.size == group_size*n``
    and ``recv.size == n``); unequal counts are rejected before enqueueing.
    ``scatter`` accepts a list of per-rank buffers or one C-contiguous device
    block with ``shape[0] == group_size``.  ``inplace=True`` reduce_scatter is
    not supported.  NCCL works on Linux with CuPy + NCCL; there is no native
    NCCL backend on Windows.

For both backends: buffers must be C-contiguous, use the native byte order
and one of the nine dtypes above.  Complex, bool, float128, bfloat16 and
other dtypes raise ``TypeError``; strided/transposed views, non-native byte
order, read-only outputs, wrong sizes/dtypes/roots/counts and unsupported
overlaps are rejected with ``TypeError``/``ValueError`` before any native
call.  A normal contiguous call is zero-copy.

Argument applicability across backends:

* ``root`` is always a **group-local** rank (``0 <= root < group_size``), not
  a global rank.
* ``group_name`` defaults to ``"default"``; ``None`` is normalized to
  ``"default"``.  Groups are created with :func:`new_group`.
* ``tag`` is Gloo-only (uint32, default 0).  NCCL ignores tags; pass 0 or
  ``None`` with NCCL, a nonzero tag raises ``ValueError``.
* ``stream`` is NCCL-only.  ``None`` means the null stream.  Passing a
  non-None stream to Gloo raises ``ValueError`` (Gloo is synchronous).
* ``algorithm`` is keyword-only on :func:`allreduce`; ``inplace`` is
  keyword-only on :func:`reduce_scatter` (Gloo only).

Completion and matching:

With Gloo, ``await`` returns once the blocking collective has completed.
With NCCL, ``await`` returns once the operation has been enqueued on the
selected stream; it is not a device synchronization, so synchronize the
stream (or wait on an event) before reading results from the host.  Every
rank in the group must call the same collective with matching metadata
(group, operation, dtype, sizes, counts, root).  Local validation cannot
detect that another rank passed different metadata: a mismatch may leave
peers waiting.  Use timeouts and clean up the group on failure.  A call whose
buffers are all zero-length is validated and returns as a local no-op without
a native call; all ranks must agree on passing zero-length buffers.

See ``doc/source/user_guide/collective.rst`` for the full capability matrix
and usage notes.
"""
import hashlib
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .. import Actor, actor_ref
from ..context import get_context
from ..utils import lazy_import
from .common import (
    COLLECTIVE_DEVICE_ID_ENV_KEY,
    INVOKE_ERROR_MESSAGE,
    RANK_ADDRESS_ENV_KEY,
    AllReduceAlgorithm,
    CollectiveReduceOp,
)
from .process_group import ProcessGroup, ProcessGroupGloo, ProcessGroupNCCL
from .utils import (
    get_rank_address_via_env,
    normalize_group_name,
    validate_algorithm,
    validate_inplace,
    validate_stream,
    validate_tag,
)

cupy = lazy_import("cupy")


class RankActor(Actor):
    def __init__(
        self,
        rank: int,
        world: int,
        backend: str = "gloo",
        device_id: Optional[int] = None,
        pg_options: Optional[ProcessGroup.Options] = None,
    ):
        assert backend == "gloo" or (
            backend == "nccl" and cupy is not None
        ), "cupy is required when using nccl as backend."
        self._rank = rank
        self._device_id = device_id
        self._world = world
        self._backend = backend
        self.name_to_pg: Dict[str, Dict[str, "ProcessGroup"]] = defaultdict(dict)
        self._pg_options = pg_options

    @classmethod
    def default_uid(cls):
        return "RankActor"

    async def __post_create__(self):
        os.environ[RANK_ADDRESS_ENV_KEY] = self.address
        _ip = self._get_ip()
        if self._backend == "gloo":
            pg = ProcessGroupGloo(
                _ip,
                self._rank,
                self._world,
                group_name="default",
                pg_options=self._pg_options,
            )
            self.name_to_pg["gloo"]["default"] = pg
        elif self._backend == "nccl":
            pg = ProcessGroupNCCL(
                _ip,
                self._rank,
                self._device_id,
                self._world,
                pg_options=self._pg_options,
            )
            self.name_to_pg["nccl"]["default"] = pg
        else:
            raise NotImplementedError("Not impl other backends for now!")

    def process_group(self, pg_name: str) -> ProcessGroup:
        return self.name_to_pg[self._backend][pg_name]

    def rank(self) -> int:
        return self._rank

    def world(self) -> int:
        return self._world

    def device_id(self):
        return self._device_id

    def backend(self) -> str:
        return self._backend

    def _get_ip(self) -> str:
        return self.address.rsplit(":", 1)[0]

    def _process_group_name(self, ranks: List[int]) -> str:
        return hashlib.sha1(
            bytes(self._backend + "_".join(map(str, ranks)), "utf-8")
        ).hexdigest()

    def new_group(
        self,
        ranks: List[int],
        pg_options: Optional[ProcessGroup.Options] = None,
    ) -> Optional[str]:
        assert (
            len(ranks) <= self._world
        ), "``ranks`` in new_group cannot be larger than the world."
        assert all(
            [self._world > rank >= 0 for rank in ranks]
        ), "rank in ``ranks`` is illegal."
        assert len({rank for rank in ranks}) == len(
            ranks
        ), "there can be no duplicate ranks in the ``ranks``."
        if self._rank not in ranks:
            return None
        if len(ranks) == self._world:
            return "default"
        global_ranks = sorted(ranks)
        group_rank = global_ranks.index(self._rank)
        group_world = len(global_ranks)
        group_name = self._process_group_name(global_ranks)
        device_id = self._device_id
        if group_name in self.name_to_pg[self._backend]:
            return group_name
        _ip = self._get_ip()
        if self._backend == "gloo":
            pg_gloo = ProcessGroupGloo(
                _ip,
                group_rank,
                group_world,
                group_name=group_name,
                pg_options=pg_options,
            )
            self.name_to_pg[self._backend][group_name] = pg_gloo
        elif self._backend == "nccl":
            pg_nccl = ProcessGroupNCCL(
                _ip,
                group_rank,
                device_id,  # type: ignore
                group_world,
                group_name=group_name,
                pg_options=pg_options,
            )
            self.name_to_pg[self._backend][group_name] = pg_nccl
        else:
            raise NotImplementedError("Not impl other backends for now!")
        return group_name

    def reduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="reduce", backend=self._backend)
        stream = validate_stream(
            stream, op="reduce", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="reduce")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].reduce(
                send_data, recv_data, op=op, root=root, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].reduce(
                send_data,
                recv_data,
                op=op,
                root=root,
                stream=stream,
            )

    def allreduce(
        self,
        send_data: Any,
        recv_data: Any,
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allreduce", backend=self._backend)
        stream = validate_stream(
            stream, op="allreduce", backend=self._backend, device_id=self._device_id
        )
        algorithm = validate_algorithm(algorithm, self._backend, op="allreduce")
        pg_name = normalize_group_name(pg_name, op="allreduce")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].allreduce(
                send_data, recv_data, op=op, algorithm=algorithm, tag=tag
            )
        else:
            # RING and UNSPECIFIED are both accepted: the NCCL backend chooses
            # its own algorithm; BCUBE was rejected by validate_algorithm.
            self.name_to_pg[self._backend][pg_name].allreduce(
                send_data, recv_data, op=op, stream=stream
            )

    def gather(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="gather", backend=self._backend)
        stream = validate_stream(
            stream, op="gather", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="gather")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].gather(
                send_data, recv_data, root=root, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].gather(
                send_data, recv_data, root=root, stream=stream
            )

    def allgather(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="allgather", backend=self._backend)
        stream = validate_stream(
            stream, op="allgather", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="allgather")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].allgather(
                send_data, recv_data, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].allgather(
                send_data, recv_data, stream=stream
            )

    def scatter(
        self,
        send_data: List[Any],
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="scatter", backend=self._backend)
        stream = validate_stream(
            stream, op="scatter", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="scatter")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].scatter(
                send_data, recv_data, root=root, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].scatter(
                send_data, recv_data, root=root, stream=stream
            )

    def reduce_scatter(
        self,
        send_data: Any,
        recv_data: Any,
        recv_elems: List[int],
        op: CollectiveReduceOp = CollectiveReduceOp.SUM,
        pg_name: str = "default",
        stream: Optional[Any] = None,
        inplace: bool = False,
    ):
        stream = validate_stream(
            stream,
            op="reduce_scatter",
            backend=self._backend,
            device_id=self._device_id,
        )
        inplace = validate_inplace(inplace, self._backend, op="reduce_scatter")
        pg_name = normalize_group_name(pg_name, op="reduce_scatter")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].reduce_scatter(
                send_data, recv_data, recv_elems, op, inplace=inplace
            )
        else:
            self.name_to_pg[self._backend][pg_name].reduce_scatter(
                send_data, recv_data, recv_elems, op, stream=stream
            )

    def alltoall(
        self,
        send_data: Any,
        recv_data: Any,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="alltoall", backend=self._backend)
        stream = validate_stream(
            stream, op="alltoall", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="alltoall")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].alltoall(
                send_data, recv_data, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].alltoall(
                send_data, recv_data, stream=stream
            )

    def broadcast(
        self,
        send_data: Any,
        recv_data: Any,
        root: Optional[int] = 0,
        tag: Optional[int] = 0,
        pg_name: str = "default",
        stream: Optional[Any] = None,
    ):
        tag = validate_tag(tag, op="broadcast", backend=self._backend)
        stream = validate_stream(
            stream, op="broadcast", backend=self._backend, device_id=self._device_id
        )
        pg_name = normalize_group_name(pg_name, op="broadcast")
        if self._backend == "gloo":
            self.name_to_pg[self._backend][pg_name].broadcast(
                send_data, recv_data, root, tag=tag
            )
        else:
            self.name_to_pg[self._backend][pg_name].broadcast(
                send_data, recv_data, root, stream=stream
            )


async def init_process_group(
    rank: int,
    world_size: int,
    backend: str = "gloo",
    device_id: Optional[int] = None,
    address: Optional[str] = None,
):
    """
    Initializes the default distributed process group, and this will also
    initialize the distributed package.

    Args:
        rank (int): Rank of the current process (it should be a
                              number between 0 and ``world_size``-1).

        world_size (int): Number of processes participating in
                                    the job.

        backend (str optional): The backend to use. Depending on
                        build-time configurations, valid values include  ``gloo`` and
                        ``nccl``. If the backend is not provided, then  a ``gloo`` backend
                        will be created.

        device_id(int, optional): GPU ID the actor will bind, default ``None``
        If it is None and backend is gloo, it will try to get it from the environment variable COLLECTIVE_DEVICE_ID_ENV_KEY.
        If the environment variable is not set either, it will return an error.

        address(str, optional): actor address. default ``None``
    """
    env_device_id = os.environ.get(COLLECTIVE_DEVICE_ID_ENV_KEY, None)
    assert backend == "gloo" or (
        backend == "nccl"
        and (
            device_id is not None
            and device_id >= 0
            or env_device_id is not None
            and int(env_device_id) >= 0
        )
    ), "The device id should be set when using nccl as backend."
    assert backend == "gloo" or (
        backend == "nccl" and cupy is not None
    ), "cupy is required when using nccl as backend."
    address = address or os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(
            "Cannot decide which process to involve in the collective communication."
        )
    ctx = get_context()
    if backend == "nccl" and device_id is None and env_device_id is not None:
        device_id = int(env_device_id)
    await ctx.create_actor(
        RankActor,
        rank,
        world_size,
        backend=backend,
        device_id=device_id,
        address=address,
        uid="RankActor",
    )


async def new_group(
    ranks: List[int],
    pg_options: Optional[ProcessGroup.Options] = None,
):
    """
    Creates a new distributed group.

    This function requires that all processes in the main group (i.e. all
    processes that are part of the distributed job) enter this function, even
    if they are not going to be members of the group. Additionally, groups
    should be created in the same order in all processes.

    Args:
        ranks (list[int]): List of ranks of group members. If ``None``, will be
            set to all ranks. Default is ``None``.

        pg_options (ProcessGroupOptions, optional): process group options
            specifying what additional options need to be passed in during
            the construction of specific process groups.

    Returns:
        A handle of distributed group that can be given to collective calls.
    """
    address = os.environ.get(RANK_ADDRESS_ENV_KEY, None)
    if address is None:
        raise RuntimeError(INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    return await ref.new_group(ranks, pg_options)


async def reduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Reduce buffers across all ranks in a group; only the root rank receives the
    final result.

    Args:
        send_data (Any): Input buffer.  NumPy arrays and bytes-like buffers
            (treated as 1-D uint8) for the ``gloo`` backend; CuPy device arrays
            for ``nccl``.  Must be C-contiguous, native byte order and one of
            ``int8, uint8, int32, uint32, int64, uint64, float16, float32,
            float64``.
        recv_data (Any): Output buffer on the root rank only; must be writable
            with the same dtype and element count as ``send_data``.  Non-root
            ranks ignore this argument (it may be ``None``, read-only or
            short).  On the root, passing the same buffer as ``send_data`` is
            allowed (in-place); partial overlap is rejected.
        op (xoscar.collective.CollectiveReduceOp, optional): SUM (default),
            PRODUCT, MIN, MAX for all dtypes; BAND, BOR, BXOR require an
            integer dtype and are Gloo-only.
        root (int, optional): Group-local destination rank in
            ``[0, group_size)``; default 0.  This is not a global rank.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed.  With
    NCCL it only means the operation was enqueued on ``stream``: synchronize
    the stream or an event before reading results.  Every rank in the group
    must issue matching collectives with identical metadata (group, op, dtype,
    sizes, counts, root); local validation cannot detect a mismatch on another
    rank, so bound waits with timeouts and clean up on failure.  All-zero-length
    calls are validated and return as a local no-op without a native call; all
    ranks must agree on passing zero-length buffers.
    """
    group_name = normalize_group_name(group_name, op="reduce")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.reduce(
        send_data,
        recv_data,
        op=op,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allreduce(
    send_data: Any,
    recv_data: Any,
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    algorithm: AllReduceAlgorithm = AllReduceAlgorithm.RING,
):
    """
    All-reduce: reduce buffers across all ranks so every rank gets the result.

    Args:
        send_data (Any): Input buffer.  NumPy arrays and bytes-like buffers
            (treated as 1-D uint8) for the ``gloo`` backend; CuPy device arrays
            for ``nccl``.  Must be C-contiguous, native byte order and one of
            ``int8, uint8, int32, uint32, int64, uint64, float16, float32,
            float64``.
        recv_data (Any): Output buffer, writable, same dtype and element count
            as ``send_data``.  The same buffer as ``send_data`` is allowed
            (in-place); partial overlap is rejected.
        op (xoscar.collective.CollectiveReduceOp, optional): SUM (default),
            PRODUCT, MIN, MAX for all dtypes; BAND, BOR, BXOR require an
            integer dtype and are Gloo-only.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.
        algorithm (xoscar.collective.AllReduceAlgorithm, optional): Keyword-only
            algorithm selection, default ``AllReduceAlgorithm.RING``.

            * Gloo dispatches ``RING``, ``BCUBE`` and ``UNSPECIFIED``.
              ``UNSPECIFIED`` is treated like ``RING`` by Gloo; it is not an
              adaptive/automatic selection.
            * NCCL accepts ``RING`` and ``UNSPECIFIED`` and ignores the value
              (the NCCL backend chooses its own algorithm).  Explicitly asking
              for ``BCUBE`` raises ``NotImplementedError``; invalid values
              raise ``TypeError``/``ValueError``.

    Positional compatibility: the first six positional arguments remain
    ``send_data, recv_data, op, tag, group_name, stream``; ``algorithm`` is
    keyword-only.

    ``await`` returns after the blocking Gloo collective has completed.  With
    NCCL it only means the operation was enqueued on ``stream``: synchronize
    the stream or an event before reading results.  Every rank in the group
    must issue matching collectives with identical metadata (group, op, dtype,
    sizes, algorithm); local validation cannot detect a mismatch on another
    rank, so bound waits with timeouts and clean up on failure.  All-zero-length
    calls are validated and return as a local no-op without a native call; all
    ranks must agree on passing zero-length buffers.
    """
    group_name = normalize_group_name(group_name, op="allreduce")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid="RankActor")
    await ref.allreduce(
        send_data,
        recv_data,
        op=op,
        algorithm=algorithm,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def gather(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gather one buffer from every rank into the root rank's receive buffer.

    Args:
        send_data (Any): Input buffer of N elements on every rank (NumPy /
            bytes-like for ``gloo``, CuPy device array for ``nccl``;
            C-contiguous, native byte order, one of the nine supported dtypes).
        recv_data (Any): Output buffer on the root rank only; must be writable
            and hold ``group_size * N`` elements of the same dtype as
            ``send_data`` (rank slices in group-rank order).  Non-root ranks
            ignore this argument (it may be ``None``, read-only or short).  The
            send and receive buffers of the root must not overlap.
        root (int, optional): Group-local destination rank in
            ``[0, group_size)``; default 0.  This is not a global rank.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata; local validation cannot detect a remote mismatch, so
    use timeouts and clean up on failure.  Zero-length calls return as a local
    no-op with no native call (all ranks must agree).
    """
    group_name = normalize_group_name(group_name, op="gather")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.gather(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def allgather(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Gather one buffer from every rank into a receive buffer on every rank.

    Args:
        send_data (Any): Input buffer of N elements (NumPy / bytes-like for
            ``gloo``, CuPy device array for ``nccl``; C-contiguous, native byte
            order, one of the nine supported dtypes).
        recv_data (Any): Output buffer, writable, holding
            ``group_size * N`` elements of the same dtype as ``send_data``;
            rank slices are concatenated in group-rank order.  Must not overlap
            ``send_data``.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata; local validation cannot detect a remote mismatch, so
    use timeouts and clean up on failure.  Zero-length calls return as a local
    no-op with no native call (all ranks must agree).
    """
    group_name = normalize_group_name(group_name, op="allgather")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.allgather(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def scatter(
    send_data: List[Any],
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Scatter one buffer per rank from the root rank to every rank in the group.

    Args:
        send_data (List[Any]): On the root rank, a list/tuple of exactly
            ``group_size`` buffers, one per group rank (slice ``i`` goes to
            group rank ``i``); every slice must have the same dtype as
            ``recv_data`` and exactly ``recv_data.size`` elements (N).  With
            ``nccl`` the root may instead pass one C-contiguous device block
            with ``shape[0] == group_size`` and ``size == group_size * N``.
            A bare array/block is rejected by Gloo (list only).  Non-root ranks
            ignore ``send_data`` entirely: ``None``, ``[]`` or a legacy
            placeholder list are accepted.  The receive buffer must not
            overlap any root send slice.
        recv_data (Any): Output buffer of N elements on every rank, writable,
            C-contiguous, native byte order, one of the nine supported dtypes.
        root (int, optional): Group-local source rank in ``[0, group_size)``;
            default 0.  This is not a global rank.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata (including the per-slice size N); local validation cannot
    detect a remote mismatch, so use timeouts and clean up on failure.
    Zero-length calls return as a local no-op with no native call (all ranks
    must agree).
    """
    group_name = normalize_group_name(group_name, op="scatter")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.scatter(
        send_data,
        recv_data,
        root=root,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def reduce_scatter(
    send_data: Any,
    recv_data: Any,
    recv_elems: List[int],
    op: CollectiveReduceOp = CollectiveReduceOp.SUM,
    group_name: str = "default",
    stream: Optional[Any] = None,
    *,
    inplace: bool = False,
):
    """
    Reduce ``send_data`` across all ranks, then scatter the ``group_size``
    slices to the corresponding ranks.

    Args:
        send_data (Any): Input buffer of ``sum(recv_elems)`` elements (NumPy /
            bytes-like for ``gloo``, CuPy device array for ``nccl``;
            C-contiguous, native byte order, one of the nine supported dtypes).
            With ``inplace=False`` (the default) the input is never modified.
        recv_data (Any): Output buffer of ``recv_elems[group_rank]`` elements,
            writable, same dtype as ``send_data``.  For Gloo,
            ``recv_elems`` may have unequal entries (e.g. ``[1, 2, 3]``).
        recv_elems (List[int]): Per-rank element counts, length ``group_size``,
            each a non-negative int ``<= INT32_MAX``; ``sum(recv_elems)`` must
            equal ``send_data.size`` and ``recv_data.size`` must equal
            ``recv_elems[group_rank]``.  Booleans, floats, negatives, wrong
            lengths and wrong sums are rejected before any native call.
        op (xoscar.collective.CollectiveReduceOp, optional): SUM (default),
            PRODUCT, MIN, MAX for all dtypes; BAND, BOR, BXOR require an
            integer dtype and are Gloo-only.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.
        inplace (bool, optional): Keyword-only, default ``False``.  Gloo only.
            With ``inplace=True``, ``recv_data`` must be exactly the group
            rank's contiguous slice of ``send_data``:
            ``recv.ptr == send.ptr + sum(recv_elems[:group_rank])*itemsize`` and
            ``recv.size == recv_elems[group_rank]``; that slice of the input is
            overwritten with the result.  Partial overlaps and ``inplace=True``
            on NCCL raise an error (``NotImplementedError`` for NCCL).

    Backend constraint: the Gloo backend supports unequal counts and is
    available on Linux only.  The NCCL backend requires all ``recv_elems`` to
    be equal (``[n] * group_size``, with ``send_data.size == group_size * n``
    and ``recv_data.size == n``); unequal counts raise ``ValueError`` before
    enqueueing because NCCL's reduce_scatter is equal-length only.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata (counts in particular); local validation cannot detect a
    remote mismatch, so use timeouts and clean up on failure.  All-zero-length
    calls return as a local no-op with no native call (all ranks must agree).
    """
    group_name = normalize_group_name(group_name, op="reduce_scatter")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.reduce_scatter(
        send_data,
        recv_data,
        recv_elems,
        op,
        pg_name=group_name,
        stream=stream,
        inplace=inplace,
    )


async def alltoall(
    send_data: Any,
    recv_data: Any,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    All-to-all: every rank sends one chunk to every other rank.

    ``send_data`` and ``recv_data`` are flat contiguous buffers of the same
    dtype and the same size; the size must be divisible by ``group_size``.
    Chunk ``j`` of ``send_data`` (elements ``[j*N, (j+1)*N)`` where
    ``N = size // group_size``) is sent to group rank ``j`` and chunk ``i`` of
    ``recv_data`` receives the data from group rank ``i`` (peer order
    0..group_size-1).  Buffers must not overlap.

    Supported dtypes are the nine numeric types listed in the module docstring;
    complex tensors are **not** supported (they raise ``TypeError``).  Supported
    ops: this operation has no reduce op.

    Args:
        send_data (Any): Input buffer (NumPy / bytes-like for ``gloo``, CuPy
            device array for ``nccl``; C-contiguous, native byte order).
        recv_data (Any): Output buffer, writable, same dtype and size as
            ``send_data``; must not overlap ``send_data``.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata; local validation cannot detect a remote mismatch, so
    use timeouts and clean up on failure.  Zero-length calls return as a local
    no-op with no native call (all ranks must agree).
    """
    group_name = normalize_group_name(group_name, op="alltoall")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.alltoall(
        send_data,
        recv_data,
        tag=tag,
        pg_name=group_name,
        stream=stream,
    )


async def broadcast(
    send_data: Any,
    recv_data: Any,
    root: Optional[int] = 0,
    tag: Optional[int] = 0,
    group_name: str = "default",
    stream: Optional[Any] = None,
):
    """
    Broadcast the root rank's buffer to every rank in the group.

    Args:
        send_data (Any): Source buffer on the root rank; must have the same
            dtype and element count as ``recv_data``.  On the root, passing
            ``None`` uses ``recv_data`` itself as the source (legacy Gloo
            usage), and passing the same buffer as ``recv_data`` is allowed
            (in-place); partial overlap is rejected.  Non-root ranks ignore
            ``send_data`` entirely (it may be ``None`` or any value).
        recv_data (Any): Output buffer on every rank, writable, N elements;
            C-contiguous, native byte order, one of the nine supported dtypes.
        root (int, optional): Group-local source rank in ``[0, group_size)``;
            default 0.  This is not a global rank.
        tag (int, optional): Gloo-only uint32 tag, default 0.  NCCL ignores
            tags: pass 0/``None`` with NCCL, a nonzero tag raises ValueError.
        group_name (str, optional): Group name from :func:`new_group`; default
            ``"default"``.  ``None`` is normalized to ``"default"``.
        stream (cupy.cuda.Stream, optional): NCCL only.  ``None`` (default)
            selects the null stream; a non-None stream on the Gloo backend
            raises ValueError.

    ``await`` returns after the blocking Gloo collective has completed; with
    NCCL it only means the operation was enqueued on ``stream`` (synchronize
    the stream/event before reading results).  All ranks must call with
    matching metadata; local validation cannot detect a remote mismatch, so
    use timeouts and clean up on failure.  Zero-length calls return as a local
    no-op with no native call (all ranks must agree).
    """
    group_name = normalize_group_name(group_name, op="broadcast")
    address = get_rank_address_via_env(RANK_ADDRESS_ENV_KEY, INVOKE_ERROR_MESSAGE)
    ref = await actor_ref(address=address, uid=f"RankActor")
    await ref.broadcast(
        send_data,
        recv_data,
        root,
        tag,
        pg_name=group_name,
        stream=stream,
    )
