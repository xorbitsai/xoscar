# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""Regression tests for the C++ code-review fixes F06, F10 and F13.

F06 -- Linux ``reduce_scatter`` used to check ``size <= INT_MAX`` and that
``size * sizeof(T)`` fit in ``size_t`` only.  The pinned Gloo
``ReduceScatterHalvingDoubling`` constructor stores ``count_ * sizeof(T)`` in
an ``int`` member, so e.g. 2**29 float32 elements (2 GiB) passed both old
checks while the byte count overflowed ``int``.  The native wrapper now
rejects this after the dtype is known (and before any workspace lease or
buffer access), and two pure arithmetic helpers are exposed to Python so the
boundary can be checked for all supported dtypes **without** passing huge or
fake buffers to native collectives.  A secondary Linux-only test passes a
small real buffer together with an over-limit ``size``; validation is purely
metadata before any pointer is dereferenced, so no memory access can happen.

F10 -- ``CustomStore`` callbacks can enter Python while the caller released
the GIL (``connectFullMesh(..., release_gil=True)``, directly or through a
``PrefixStore``).  Every callback entry point reacquires the GIL and the
destructor decrefs its Python object under the GIL.  These tests run in
isolated processes so a GIL violation crashes only the child (the parent
asserts exit codes and applies a timeout / cleanup).

F13 -- ``Workspace`` buffer storage is now owned by ``Buffer`` through a
``std::unique_ptr<unsigned char[]>``.  The allocation-failure proof is a
standalone C++ program under ``notes/review-fix-cpp/`` that overrides global
``operator new``; it is not part of pytest because production code must not
grow test-only allocation hooks.
"""

import gc
import multiprocessing as mp
import sys
import threading
import time
import weakref
from datetime import timedelta

import numpy as np
import pytest

from .. import xoscar_pygloo as xp
from ._gloo_raw import GLOO_DTYPES, gloo_type, run_ranks, transport_module

INT32_MAX = 2**31 - 1
IS_LINUX = sys.platform.startswith("linux")


# ---------------------------------------------------------------------------
# F06: reduce_scatter int byte-count limit (pure arithmetic)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("np_dtype,gloo_name", GLOO_DTYPES)
def test_reduce_scatter_limit_arithmetic_all_dtypes(np_dtype, gloo_name):
    """For every supported dtype: limit = INT_MAX // itemsize, limit passes
    the arithmetic validator and limit + 1 is rejected (no native buffers)."""
    itemsize = np.dtype(np_dtype).itemsize
    assert gloo_type(gloo_name) is not None  # the dtype is bound as well
    limit = INT32_MAX // itemsize

    assert xp.gloo_reduce_scatter_max_elements(itemsize) == limit
    # The last accepted element count still fits Gloo's signed 32-bit byte
    # count; one more element does not.
    assert limit * itemsize <= INT32_MAX
    assert (limit + 1) * itemsize > INT32_MAX

    # At the limit the pure validator accepts the size ...
    assert xp.gloo_reduce_scatter_validate_size(limit, itemsize) is None
    # ... and one element past the limit is rejected with a message naming
    # the actual limit.
    with pytest.raises(ValueError, match="exceeds INT_MAX") as excinfo:
        xp.gloo_reduce_scatter_validate_size(limit + 1, itemsize)
    message = str(excinfo.value)
    assert str(limit) in message, message
    assert "reduce_scatter" in message, message


def test_reduce_scatter_limit_by_itemsize():
    expected = {
        1: INT32_MAX,
        2: INT32_MAX // 2,
        3: INT32_MAX // 3,
        4: INT32_MAX // 4,
        5: INT32_MAX // 5,
        6: INT32_MAX // 6,
        7: INT32_MAX // 7,
        8: INT32_MAX // 8,
    }
    for itemsize, limit in expected.items():
        assert xp.gloo_reduce_scatter_max_elements(itemsize) == (INT32_MAX // itemsize)
        assert xp.gloo_reduce_scatter_validate_size(limit, itemsize) is None
        with pytest.raises(ValueError, match="exceeds INT_MAX"):
            xp.gloo_reduce_scatter_validate_size(limit + 1, itemsize)


def test_reduce_scatter_two_gib_float32_is_rejected():
    """The concrete F06 bypass: 2**29 float32 elements = 2 GiB.

    ``size <= INT_MAX`` and ``size * 4`` fits size_t, so the old checks let
    this through while Gloo's ``int bytes_`` overflowed.  The byte-count limit
    is now 536870911 float32 elements.
    """
    limit = xp.gloo_reduce_scatter_max_elements(4)
    assert limit == 536870911
    assert (2**29) > limit
    with pytest.raises(ValueError, match="exceeds INT_MAX") as excinfo:
        xp.gloo_reduce_scatter_validate_size(2**29, 4)
    message = str(excinfo.value)
    assert "536870911" in message, message
    assert "2147483648" in message, message

    # int8 is bounded by the element-count check: INT_MAX is accepted as a
    # count, INT_MAX + 1 is not.
    assert xp.gloo_reduce_scatter_max_elements(1) == INT32_MAX
    assert xp.gloo_reduce_scatter_validate_size(INT32_MAX, 1) is None
    with pytest.raises(ValueError, match="exceeds INT_MAX"):
        xp.gloo_reduce_scatter_validate_size(INT32_MAX + 1, 1)


@pytest.mark.parametrize("bad_itemsize", [0, -1, 9, 16, (1 << 40)])
def test_reduce_scatter_helpers_reject_bad_element_size(bad_itemsize):
    with pytest.raises(ValueError, match="element_size must be between 1 and 8"):
        xp.gloo_reduce_scatter_max_elements(bad_itemsize)
    with pytest.raises(ValueError, match="element_size must be between 1 and 8"):
        xp.gloo_reduce_scatter_validate_size(1, bad_itemsize)


def test_reduce_scatter_validate_size_rejects_negative_size():
    with pytest.raises(ValueError, match="size must be non-negative"):
        xp.gloo_reduce_scatter_validate_size(-1, 4)


@pytest.mark.skipif(
    not IS_LINUX,
    reason="Gloo reduce_scatter is only built for Linux (tcp transport)",
)
@pytest.mark.parametrize("np_dtype,gloo_name", GLOO_DTYPES)
def test_reduce_scatter_native_rejects_over_limit_before_buffer_access(
    np_dtype, gloo_name
):
    """Secondary, Linux-only native rejection check.

    A real but tiny buffer is passed with an over-limit ``size``.  The native
    wrapper validates the element count / byte count inside ``dispatchDataType``
    (before the reduce op is built, before any workspace lease, before the
    input copy and before the algorithm is constructed), so these pointers are
    never dereferenced.  This proves the Linux binding enforces the same
    boundary as the arithmetic helper without ever allocating a huge buffer.
    """
    itemsize = np.dtype(np_dtype).itemsize
    limit = INT32_MAX // itemsize
    over = limit + 1
    if over > INT32_MAX:
        pytest.skip(
            "native reduce_scatter recvElems is vector<int>; int8/uint8 "
            "over-limit counts cannot be represented through the direct "
            "binding (Python validation and the arithmetic helper cover it)"
        )
    ctx = xp.rendezvous.Context(0, 2)
    buf = np.zeros(2, dtype=np_dtype)  # only satisfies the pointer arguments
    with pytest.raises(ValueError, match="exceeds INT_MAX"):
        xp.reduce_scatter(
            ctx,
            buf.ctypes.data,
            buf.ctypes.data,
            over,
            [over, 0],
            gloo_type(gloo_name),
            xp.ReduceOp.SUM,
        )
    # The buffer was never touched or resized.
    np.testing.assert_array_equal(buf, np.zeros(2, dtype=np_dtype))


# ---------------------------------------------------------------------------
# F10: CustomStore callbacks must reacquire the GIL
# ---------------------------------------------------------------------------


class _MemoryStore:
    """Python-side store like ``test_rendezvous.MemoryStore`` but backed by a
    ``multiprocessing.Manager`` dict so both rank processes share keys.

    Methods and signatures mirror what ``rendezvous.CustomStore`` calls:
    ``set_tcp(key, value)``, ``get_tcp(key)``, ``wait(keys)`` and
    ``del_keys(keys)``.  ``access`` records every operation so the test can
    prove the callbacks were really entered (not bypassed by a native path).
    """

    def __init__(self, values, access):
        self.values = values
        self.access = access

    def set_tcp(self, key, value):
        self.access.append(("set", key))
        self.values[key] = bytes(value)

    def get_tcp(self, key):
        self.access.append(("get", key))
        return self.values[key]

    def wait(self, keys):
        self.access.append(("wait", tuple(keys)))
        deadline = time.monotonic() + 20
        while not all(key in self.values for key in keys):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CustomStore keys were not published: {list(keys)}")
            time.sleep(0.001)

    def del_keys(self, keys):
        self.access.append(("del", tuple(keys)))
        for key in keys:
            self.values.pop(key, None)


def _make_custom_store(mode, values, access, prefix):
    memory = _MemoryStore(values, access)
    custom = xp.rendezvous.CustomStore(memory)
    if mode == "prefix":
        store = xp.rendezvous.PrefixStore(prefix, custom)
    else:
        assert mode == "direct"
        store = custom
    return memory, custom, store


def _custom_store_connect_worker(rank, port, mode, release_gil, values, access):
    """Rank worker: connectFullMesh through a Python-callback store, then run
    a real collective and verify keys/callbacks were exercised."""
    assert port == 0  # in-process Manager store; no TCP port involved
    # PrefixStore joins its prefix and the key with "/", so pass the bare
    # prefix and check the prefixed keys explicitly.
    prefix = "py-store" if mode == "prefix" else ""
    key_prefix = prefix + "/" if prefix else ""
    device = transport_module().CreateDevice(transport_module().attr("127.0.0.1"))
    context = xp.rendezvous.Context(rank, 2)
    context.setTimeout(timedelta(seconds=20))
    memory, custom, store = _make_custom_store(mode, values, access, prefix)
    memory_ref = weakref.ref(memory)

    context.connectFullMesh(store, device, release_gil=release_gil)

    # The context is really connected: a small float32 allreduce succeeds.
    send = np.full(4, rank + 1, dtype=np.float32)
    recv = np.zeros_like(send)
    xp.allreduce(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        send.size,
        xp.GlooDataType_t.glooFloat32,
        xp.ReduceOp.SUM,
        xp.AllreduceAlgorithm.RING,
    )
    np.testing.assert_array_equal(recv, np.full(4, 3.0, dtype=np.float32))

    # Both per-rank address blobs reached the Python store through the prefix
    # (when any) and no unprefixed key leaked into it.
    for r in range(2):
        assert key_prefix + str(r) in values, (rank, prefix, list(values.keys()))
    if key_prefix:
        assert all(k.startswith(key_prefix) for k in values.keys()), list(values.keys())

    # The Python callbacks were really used: this rank wrote its address
    # blob, read and waited for the peer's key, all with the prefix applied.
    entries = list(access)
    set_keys = {entry[1] for entry in entries if entry[0] == "set"}
    get_keys = {entry[1] for entry in entries if entry[0] == "get"}
    wait_keys = [set(entry[1]) for entry in entries if entry[0] == "wait"]
    peer = 1 - rank
    assert key_prefix + str(rank) in set_keys, (rank, set_keys)
    assert key_prefix + str(peer) in get_keys, (rank, get_keys)
    assert any(key_prefix + str(peer) in keys for keys in wait_keys), (
        rank,
        wait_keys,
    )

    # Keep both ranks alive until both passed the checks, then drop all
    # references: the CustomStore destructor must DECREF its wrapped Python
    # object with the GIL held.
    xp.barrier(context, 17)
    del store, custom, memory, context, device
    gc.collect()
    assert memory_ref() is None, "CustomStore did not release its Python object"


def _custom_store_connect(mode, release_gil):
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        values = manager.dict()
        access = manager.list()
        run_ranks(
            _custom_store_connect_worker,
            2,
            0,
            mode,
            release_gil,
            values,
            access,
            timeout=90,
        )
        # After both ranks exited cleanly the shared store still holds the
        # rendezvous keys written from the Python callbacks.
        key_prefix = "py-store/" if mode == "prefix" else ""
        assert key_prefix + "0" in values and key_prefix + "1" in values, list(
            values.keys()
        )
        kinds = {entry[0] for entry in access}
        assert {"set", "get", "wait"} <= kinds, kinds


@pytest.mark.parametrize("mode", ["direct", "prefix"])
@pytest.mark.parametrize("release_gil", [False, True], ids=["default", "release"])
def test_custom_store_connect_fullmesh_is_gil_safe(mode, release_gil):
    """Direct CustomStore and PrefixStore(CustomStore), with the GIL held and
    released by connectFullMesh.  Before F10 the release_gil=True variants
    entered Python callbacks without the GIL; the child process would crash
    and run_ranks would fail on its non-zero exit code."""
    _custom_store_connect(mode, release_gil)


class _FailingStore:
    """Store whose first callback raises a Python exception."""

    def __init__(self):
        self.calls = []

    def set_tcp(self, key, value):
        self.calls.append(("set", key))
        raise RuntimeError("set_tcp failed on purpose: " + key)

    def get_tcp(self, key):
        self.calls.append(("get", key))
        raise AssertionError("get_tcp must not be reached after set raised")

    def wait(self, keys):
        self.calls.append(("wait", tuple(keys)))
        raise AssertionError("wait must not be reached after set raised")

    def del_keys(self, keys):
        self.calls.append(("del", tuple(keys)))
        raise AssertionError("del_keys must not be reached after set raised")


def _custom_store_exception_worker(rank, port):
    """Check Python exceptions from callbacks propagate through the released
    GIL region and that the GIL / interpreter is healthy afterwards."""
    assert rank == 0 and port == 0
    device = transport_module().CreateDevice(transport_module().attr("127.0.0.1"))
    results = []
    for mode in ("direct", "prefix"):
        for release_gil in (False, True):
            prefix = "fail" if mode == "prefix" else ""
            key_prefix = prefix + "/" if prefix else ""
            failing = _FailingStore()
            custom = xp.rendezvous.CustomStore(failing)
            store = (
                xp.rendezvous.PrefixStore(prefix, custom)
                if mode == "prefix"
                else custom
            )
            context = xp.rendezvous.Context(0, 2)
            context.setTimeout(timedelta(seconds=5))
            with pytest.raises(RuntimeError, match="set_tcp failed on purpose"):
                context.connectFullMesh(store, device, release_gil=release_gil)
            # The callback was reached with the prefix applied, and an
            # exception unwound through the virtual call + released-GIL scope
            # without corrupting the interpreter.
            # Gloo's TCP transport uses "0" as the first connectFullMesh key;
            # the libuv transport uses "rank_0".
            first_key = key_prefix + ("0" if IS_LINUX else "rank_0")
            assert failing.calls == [("set", first_key)], (
                mode,
                release_gil,
                failing.calls,
            )
            done = threading.Event()
            threading.Thread(target=done.set, daemon=True).start()
            assert done.wait(5), "GIL is not healthy after the callback raised"
            results.append((mode, release_gil, "ok"))
            del store, custom, context
            gc.collect()
    assert len(results) == 4, results


def test_custom_store_callback_exception_propagates():
    run_ranks(_custom_store_exception_worker, 1, 0, timeout=90)


class _LocalMemoryStore:
    """In-process store for direct CustomStore method tests."""

    def __init__(self):
        self.values = {}

    def set_tcp(self, key, value):
        self.values[key] = bytes(value)

    def get_tcp(self, key):
        return self.values[key]

    def wait(self, keys):
        for key in keys:
            if key not in self.values:
                raise TimeoutError(key)

    def del_keys(self, keys):
        for key in keys:
            self.values.pop(key, None)


def test_custom_store_direct_methods_and_del_keys_keep_gil():
    """The pybind-exposed methods are called while Python already holds the
    GIL; the reentrant GIL acquisition added for F10 must not deadlock."""
    memory = _LocalMemoryStore()
    memory_ref = weakref.ref(memory)
    store = xp.rendezvous.CustomStore(memory)
    store.set("alpha", list("payload"))
    assert memory.values["alpha"] == b"payload"
    assert store.get("alpha") == list("payload")
    store.delKeys(["alpha"])
    assert "alpha" not in memory.values
    del store, memory
    gc.collect()
    assert memory_ref() is None


# ---------------------------------------------------------------------------
# F10: the normal native-store path must still work
# ---------------------------------------------------------------------------


def _native_connect_worker(rank, port, release_gil):
    options = xp.rendezvous.TCPStoreOptions()
    options.port = port
    options.isServer = rank == 0
    options.numWorkers = 2
    options.timeout = timedelta(seconds=20)
    store = xp.rendezvous.TCPStore("127.0.0.1", options)
    prefix_store = xp.rendezvous.PrefixStore(f"native-review-{release_gil}", store)
    device = transport_module().CreateDevice(transport_module().attr("127.0.0.1"))
    context = xp.rendezvous.Context(rank, 2)
    context.setTimeout(timedelta(seconds=20))
    context.connectFullMesh(prefix_store, device, release_gil=release_gil)

    send = np.full(3, rank + 5, dtype=np.int64)
    recv = np.zeros_like(send)
    xp.allreduce(
        context,
        send.ctypes.data,
        recv.ctypes.data,
        send.size,
        xp.GlooDataType_t.glooInt64,
        xp.ReduceOp.SUM,
        xp.AllreduceAlgorithm.RING,
    )
    np.testing.assert_array_equal(recv, np.full(3, 11, dtype=np.int64))
    xp.barrier(context, 23)


@pytest.mark.parametrize("release_gil", [False, True], ids=["default", "release"])
def test_native_tcp_store_connect_fullmesh_still_works(release_gil, unused_tcp_port):
    run_ranks(_native_connect_worker, 2, unused_tcp_port, release_gil, timeout=90)


if __name__ == "__main__":
    # Allow running this module directly: pytest.main([__file__]) is simpler
    # for local debugging than a custom runner.
    pytest.main([__file__])
