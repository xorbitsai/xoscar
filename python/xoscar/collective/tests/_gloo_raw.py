# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.

"""Helpers for low-level Gloo binding regression tests.

These tests deliberately use the raw ``xoscar_pygloo`` bindings with a
TCPStore-based Gloo context so that they run on both Linux (TCP transport)
and Windows (libuv transport) without depending on the actor layer.
"""

import multiprocessing as mp
import sys
import time
from datetime import timedelta

import numpy as np

from .. import xoscar_pygloo as xp

# (numpy dtype, gloo enum name) for every dtype Gloo supports.
GLOO_DTYPES = [
    (np.int8, "glooInt8"),
    (np.uint8, "glooUint8"),
    (np.int32, "glooInt32"),
    (np.uint32, "glooUint32"),
    (np.int64, "glooInt64"),
    (np.uint64, "glooUint64"),
    (np.float16, "glooFloat16"),
    (np.float32, "glooFloat32"),
    (np.float64, "glooFloat64"),
]

INTEGER_DTYPES = [
    (np.int8, "glooInt8"),
    (np.uint8, "glooUint8"),
    (np.int32, "glooInt32"),
    (np.uint32, "glooUint32"),
    (np.int64, "glooInt64"),
    (np.uint64, "glooUint64"),
]

FLOAT_DTYPES = [
    (np.float16, "glooFloat16"),
    (np.float32, "glooFloat32"),
    (np.float64, "glooFloat64"),
]

ALLREDUCE_ALGORITHMS = ["RING", "BCUBE", "UNSPECIFIED"]


def gloo_type(name):
    return getattr(xp.GlooDataType_t, name)


def transport_module():
    return xp.transport.tcp if sys.platform == "linux" else xp.transport.uv


def make_context(rank, world_size, port, prefix="gloo-test", timeout=15.0):
    """Create a connected Gloo context using a native TCPStore.

    Returns ``(context, keepalive)``; callers must keep ``keepalive`` alive
    for at least as long as the context is used (the uv transport does not
    retain the store).
    """
    options = xp.rendezvous.TCPStoreOptions()
    options.port = port
    options.isServer = rank == 0
    options.numWorkers = world_size
    options.timeout = timedelta(seconds=timeout)
    store = xp.rendezvous.TCPStore("127.0.0.1", options)
    prefix_store = xp.rendezvous.PrefixStore(prefix, store)
    transport = transport_module()
    device = transport.CreateDevice(transport.attr("127.0.0.1"))
    context = xp.rendezvous.Context(rank, world_size)
    context.setTimeout(timedelta(seconds=timeout))
    # Native TCPStore is safe to use with the GIL released during rendezvous.
    context.connectFullMesh(prefix_store, device, release_gil=True)
    return context, (store, prefix_store, device)


def run_ranks(target, world_size, port, *args, timeout=90.0):
    """Spawn ``world_size`` processes running ``target(rank, port, *args)``.

    Fails if any rank exits non-zero or does not finish before ``timeout``.
    """
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=target, args=(rank, port) + tuple(args))
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + timeout
        for process in processes:
            process.join(max(0.05, deadline - time.monotonic()))
        codes = [process.exitcode for process in processes]
        assert codes == [0] * world_size, f"rank exit codes: {codes}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def make_sentinel(dtype, shape, value=37):
    return np.full(shape, value, dtype=dtype)
