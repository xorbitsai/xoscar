Collective communication
========================

Xoscar exposes asynchronous collective operations in ``xoscar.collective``.
They are thin wrappers around a local ``RankActor`` which owns one process
group per backend/name.  The default backend is ``"gloo"`` (CPU); ``"nccl"``
(CUDA) is available on Linux when CuPy and NCCL are installed.

The eight public operators are ``reduce``, ``allreduce``, ``gather``,
``allgather``, ``scatter``, ``reduce_scatter``, ``alltoall`` and
``broadcast``; ``barrier``, ``send``, ``recv`` and ``allgatherv`` exist only at
the low-level binding / process-group layer (``ProcessGroupGloo.allgatherv``).

Initialization::

    import asyncio
    import numpy as np
    from xoscar.collective import (
        AllReduceAlgorithm,
        CollectiveReduceOp,
        allreduce,
        init_process_group,
    )

    async def main(rank, world_size, address, master_ip, master_port):
        await init_process_group(
            rank, world_size, backend="gloo", address=address
        )
        send = np.full(4, rank + 1, dtype=np.int32)
        recv = np.empty_like(send)
        await allreduce(
            send, recv,
            op=CollectiveReduceOp.SUM,
            algorithm=AllReduceAlgorithm.BCUBE,
        )

Arguments common to all operators
---------------------------------

* ``root`` is always a **group-local rank** (``0 <= root < group_size``), not
  a global rank.  ``new_group([1, 2])`` sorts the global ranks; global rank 1
  has group rank 0 and global rank 2 has group rank 1.
* ``group_name`` defaults to ``"default"``.  ``None`` is normalized to
  ``"default"``; any other non-str value raises ``TypeError``.  Unknown or
  destroyed groups raise an error naming the group (no raw ``KeyError``).
* ``tag`` is **Gloo only** (uint32, default 0; ``None`` is treated as 0).
  NCCL has no tag matching: pass 0/``None`` with NCCL; a nonzero tag raises
  ``ValueError`` instead of being silently ignored.
* ``stream`` is **NCCL only**.  ``None`` (the default) selects
  ``cupy.cuda.Stream.null``.  An explicit stream must be a
  ``cupy.cuda.Stream`` on the group's device.  Passing a non-None stream to
  Gloo raises ``ValueError`` (Gloo is synchronous).
* ``algorithm`` is keyword-only on ``allreduce``; ``inplace`` is keyword-only
  on ``reduce_scatter`` (Gloo only).
* Existing positional argument order and the asynchronous ``await`` style are
  unchanged.  For example ``allreduce(send, recv, op, tag, group_name, stream)``
  still works, with ``algorithm`` appended as keyword-only.

Capability matrix (T17d)
------------------------

Verified against the current dtype/op maps (``common.py``), the Gloo C++
wrappers and the NCCL communicator paths:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Capability
     - ``gloo``
     - ``nccl``
   * - Buffers
     - Host NumPy arrays; raw ``bytes``/``bytearray``/``memoryview``
       (treated as 1-D ``uint8``)
     - CuPy device arrays on the group device only.  Host buffers are rejected
       with a clear error; there is no implicit host<->device copy.
   * - Layout
     - C-contiguous, native byte order
     - C-contiguous, native byte order
   * - Dtypes
     - 9 types: ``int8, uint8, int32, uint32, int64, uint64, float16,
       float32, float64``
     - Same 9 types on device
   * - Reduce ops
     - ``SUM, PRODUCT, MIN, MAX`` for all 9 dtypes; ``BAND, BOR, BXOR`` for
       integer dtypes; ``UNUSED`` rejected
     - ``SUM, PRODUCT, MIN, MAX`` only; ``BAND/BOR/BXOR/UNUSED`` rejected with
       a backend capability error (``NotImplementedError``/``ValueError``)
   * - Complex / bool / float128 / bfloat16
     - Not supported (``TypeError``).  ``alltoall`` does **not** support
       complex tensors.
     - Not supported (``TypeError``)
   * - ``reduce``
     - Equal N, any root; non-root output untouched
     - Equal N, any root; non-root output untouched
   * - ``allreduce``
     - Equal N; ``RING``/``BCUBE``/``UNSPECIFIED`` algorithms
     - Equal N; backend chooses its algorithm (``RING``/``UNSPECIFIED``
       accepted and ignored; explicit ``BCUBE`` raises ``NotImplementedError``)
   * - ``gather`` / ``allgather``
     - Equal N; receive buffer ``group_size * N`` on root / every rank
     - Same
   * - ``scatter``
     - Root: list/tuple of ``group_size`` buffers, each N.  Non-root:
       ``send_data`` ignored (``None``/``[]``/placeholder list).
     - Same list form; root may also pass one C-contiguous device block with
       ``shape[0] == group_size`` and ``size == group_size * N``.  Non-root
       ignores ``send_data``.
   * - ``reduce_scatter``
     - ``counts`` length P, ``sum(counts) == send.size``,
       ``recv.size == counts[rank]``; unequal counts allowed (e.g.
       ``[1, 2, 3]``); Linux only (uv transport on other platforms does not
       implement it)
     - Counts must be **equal on every rank** (``[n] * P``,
       ``send.size == P*n``, ``recv.size == n``); unequal counts are rejected
       before enqueueing.  ``inplace=True`` is not supported.
   * - ``alltoall``
     - Flat contiguous buffers, equal size, size divisible by P; chunks in
       peer order 0..P-1
     - Same constraints (chunks in peer order 0..P-1)
   * - ``broadcast``
     - Root source N, every rank receives N; root may pass ``send_data=None``
       (use its ``recv_data`` as source) or the exact same buffer (in-place)
     - Root source N, every rank receives N; root passes the source buffer
       (``None`` uses the receive buffer); exact same buffer allowed
   * - ``tag``
     - Supported (uint32)
     - Ignored by the backend; nonzero tag raises ``ValueError``
   * - ``stream``
     - Not supported; non-None raises ``ValueError``
     - ``None`` = null stream; explicit ``cupy.cuda.Stream`` on group device
   * - ``allgatherv``
     - Low-level ``ProcessGroupGloo.allgatherv(send, recv, counts, tag=0)``
       with unequal counts
     - Not available (no binding)

Aliasing and in-place use:

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Operator
     - Legal aliasing
     - Rejected
   * - ``reduce``
     - Root: exact same buffer for send and recv
     - Root: partial overlap; non-root recv is ignored entirely
   * - ``allreduce``
     - Exact same buffer (in-place)
     - Partial overlap
   * - ``broadcast``
     - Root: ``send_data is recv_data``, or ``send_data=None``
     - Root: partial overlap
   * - ``reduce_scatter``
     - Gloo ``inplace=True``: ``recv_data`` is exactly the rank's contiguous
       slice of ``send_data`` (``recv.ptr == send.ptr +
       sum(counts[:rank])*itemsize``, ``recv.size == counts[rank]``); that
       slice of send is overwritten
     - Default ``inplace=False``: any overlap (send is never modified).
       ``inplace=True`` on NCCL: ``NotImplementedError``.  Wrong slice:
       ``ValueError``.
   * - ``gather``, ``allgather``, ``scatter``, ``alltoall``, ``allgatherv``
     - None; use separate buffers
     - Any overlap (including exact alias)

Buffer and size validation
--------------------------

Validation happens in Python **before** any native call or NCCL enqueue.  It
is shared by both backends (``xoscar.collective.utils``):

* Unsupported dtype (bool, complex, float128, bfloat16, object, ...) or
  non-native byte order: ``TypeError``.
* Strided view (step 2, negative stride, transpose), read-only output,
  wrong sizes, wrong counts, wrong root, partial overlap: ``ValueError``;
  dtype mismatches between send and recv: ``TypeError``.
* Matrices of shapes that imply the wrong element count (e.g. ``allgather``
  receive smaller than ``P*N``), indivisible ``alltoall`` sizes, wrong
  ``scatter`` slice count/length, negative/non-integer/bool counts, counts
  that do not sum to the send size, counts above ``INT32_MAX`` and
  ``size * itemsize`` overflow are all rejected before native code.
* A normal C-contiguous call is zero-copy: the pointer passed to the backend
  is the caller's array pointer (no packing, no temporary copies).
* ``reduce`` non-root and ``gather`` non-root ignore ``recv_data``: it may be
  ``None``, read-only or short and is never touched (no wild pointer is passed
  to native code).  ``broadcast`` non-root and ``scatter`` non-root ignore
  ``send_data`` completely.

Zero-length policy: after validation, a collective whose participating
buffers are all zero-length is a local no-op and makes **no** native call.
Every rank must pass zero-length consistently; a mismatch leaves peers
waiting.  For ``allgatherv`` with ``sum(counts) == 0`` and local count 0 the
call is a no-op; if the local count is 0 but the total is positive, the native
call is still made.

Completion semantics and matching responsibility
------------------------------------------------

* **Gloo**: ``await`` returns once the blocking collective has completed.
  Other Python threads can make progress while it runs, but the calling
  coroutine waits for the result.
* **NCCL**: the operation is enqueued on ``stream`` (the null stream by
  default).  ``await`` returns after enqueueing; it is **not** a device
  synchronization.  Call ``stream.synchronize()`` or wait on a CUDA event
  before reading results from the host.  The caller must keep the buffers and
  stream alive until the operation completes on the device.

Local validation cannot prove that other ranks passed the same metadata
(group, operator, dtype, sizes, counts, root, tag).  A mismatched call may
block peers until a timeout.  Issue the same collective in the same order on
every member, use timeouts and clean up the group on failure.

Allreduce algorithm selection (T07)
-----------------------------------

.. code-block:: python

    await allreduce(
        send, recv,
        algorithm=AllReduceAlgorithm.BCUBE,  # keyword-only; default RING
    )

* ``AllReduceAlgorithm.RING`` (default) and ``BCUBE`` dispatch to the
  corresponding Gloo algorithms on every group size (including non powers of
  two and subgroups).
* ``AllReduceAlgorithm.UNSPECIFIED`` is passed through to Gloo as
  ``UNSPECIFIED``, which Gloo treats like ``RING``.  It is **not** an adaptive
  or automatic algorithm choice.
* NCCL accepts ``RING``/``UNSPECIFIED`` (the NCCL backend chooses its own
  algorithm and ignores the value); an explicit ``BCUBE`` raises
  ``NotImplementedError``.
* Algorithm selection is explicit only; the library does not choose an
  algorithm based on message size.  Benchmarks (T20) report where BCUBE helps
  (small messages on Windows libuv) and where RING is preferable; keep the
  default ``RING`` unless the application selects otherwise.

Low-level allgatherv
--------------------

``ProcessGroupGloo.allgatherv(send_data, recv_data, counts, tag=0)`` is not a
top-level API.  ``counts[i]`` is the element count contributed by group rank
``i``; the local send buffer holds ``counts[group_rank]`` elements and the
receive buffer holds ``sum(counts)`` elements, concatenated in group-rank
order.  Counts must match on every rank, be non-negative ints <= ``INT32_MAX``
and satisfy ``sum(counts) == recv.size`` and ``send.size == counts[rank]``.
