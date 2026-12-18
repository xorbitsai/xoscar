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
from enum import IntEnum
from typing import Any, Dict, Type

import numpy as np

from ..utils import lazy_import
from . import xoscar_pygloo as xp

ReduceOpMappingGloo: Dict["CollectiveReduceOp", "xp.ReduceOp"] = {}
AllReduceAlgorithmMappingGloo: Dict["AllReduceAlgorithm", "xp.AllreduceAlgorithm"] = {}


def _register_reduce_op(reduce_op):
    for op_type in reduce_op:
        ReduceOpMappingGloo[op_type] = xp.ReduceOp(op_type)
    return reduce_op


def _register_allreduce_algo(algorithms):
    for algo in algorithms:
        AllReduceAlgorithmMappingGloo[algo] = xp.AllreduceAlgorithm(algo)
    return algorithms


@_register_reduce_op
class CollectiveReduceOp(IntEnum):
    SUM = 0
    PRODUCT = 1
    MIN = 2
    MAX = 3
    BAND = 4
    BOR = 5
    BXOR = 6
    UNUSED = 7


@_register_allreduce_algo
class AllReduceAlgorithm(IntEnum):
    UNSPECIFIED = 0
    RING = 1
    BCUBE = 2


TypeMappingGloo: Dict[Type[np.dtype], "xp.GlooDataType_t"] = {
    np.int8: xp.GlooDataType_t.glooInt8,  # type: ignore
    np.uint8: xp.GlooDataType_t.glooUint8,  # type: ignore
    np.int32: xp.GlooDataType_t.glooInt32,  # type: ignore
    np.uint32: xp.GlooDataType_t.glooUint32,  # type: ignore
    np.int64: xp.GlooDataType_t.glooInt64,  # type: ignore
    np.uint64: xp.GlooDataType_t.glooUint64,  # type: ignore
    np.float16: xp.GlooDataType_t.glooFloat16,  # type: ignore
    np.float32: xp.GlooDataType_t.glooFloat32,  # type: ignore
    np.float64: xp.GlooDataType_t.glooFloat64,  # type: ignore
}

# ---------------------------------------------------------------------------
# NCCL mappings (lazy)
# ---------------------------------------------------------------------------
# Importing ``xoscar.collective`` must work when CuPy is not installed and also
# when CuPy is installed without a usable NCCL (e.g. native Windows builds).
# Therefore no module-level ``from cupy.cuda import nccl`` is allowed here (or
# in process_group.py).  The mappings below are built on first use from the
# actual CuPy/NCCL module that is running.

_NCCL_DTYPE_ATTRS = {
    np.int8: "NCCL_INT8",
    np.uint8: "NCCL_UINT8",
    np.int32: "NCCL_INT32",
    np.uint32: "NCCL_UINT32",
    np.int64: "NCCL_INT64",
    np.uint64: "NCCL_UINT64",
    np.float16: "NCCL_FLOAT16",
    np.float32: "NCCL_FLOAT32",
    np.float64: "NCCL_FLOAT64",
}

_NCCL_REDUCE_OP_ATTRS = {
    CollectiveReduceOp.SUM: "NCCL_SUM",
    CollectiveReduceOp.PRODUCT: "NCCL_PROD",
    CollectiveReduceOp.MIN: "NCCL_MIN",
    CollectiveReduceOp.MAX: "NCCL_MAX",
}

ReduceOpMappingNCCLStr: Dict[CollectiveReduceOp, str] = {
    CollectiveReduceOp.SUM: "sum",
    CollectiveReduceOp.PRODUCT: "prod",
    CollectiveReduceOp.MAX: "max",
    CollectiveReduceOp.MIN: "min",
}


def nccl_dtype_map(nccl_module: Any) -> Dict[Type[np.dtype], int]:
    """Build the numpy-type -> NCCL datatype map from ``nccl_module``.

    Raises a clear ``RuntimeError`` if the module lacks one of the constants.
    """
    result: Dict[Type[np.dtype], int] = {}
    for np_type, attr in _NCCL_DTYPE_ATTRS.items():
        try:
            result[np_type] = int(getattr(nccl_module, attr))
        except AttributeError as e:  # pragma: no cover - broken NCCL binding
            raise RuntimeError(
                f"NCCL support is incomplete: {nccl_module!r} does not define "
                f"{attr} required for numpy dtype {np.dtype(np_type)}"
            ) from e
    return result


def nccl_reduce_op_map(nccl_module: Any) -> Dict[CollectiveReduceOp, int]:
    """Build the CollectiveReduceOp -> NCCL reduction op map from ``nccl_module``."""
    result: Dict[CollectiveReduceOp, int] = {}
    for op, attr in _NCCL_REDUCE_OP_ATTRS.items():
        try:
            result[op] = int(getattr(nccl_module, attr))
        except AttributeError as e:  # pragma: no cover - broken NCCL binding
            raise RuntimeError(
                f"NCCL support is incomplete: {nccl_module!r} does not define "
                f"{attr} required for reduce operation {op.name}"
            ) from e
    return result


def load_cupy_nccl():
    """Import and return ``(cupy, cupy.cuda.nccl)`` lazily.

    Raises ``RuntimeError`` with the original cause when CuPy or its NCCL
    binding is unavailable.  This function never runs at import time.
    """
    cupy = lazy_import("cupy")
    if cupy is None:
        raise RuntimeError(
            "CuPy is required for the NCCL backend, but the 'cupy' package is "
            "not installed in this Python environment"
        )
    try:
        from cupy.cuda import nccl
    except Exception as e:  # ImportError, OSError (missing libnccl), ...
        raise RuntimeError(
            "NCCL support is unavailable: importing 'cupy.cuda.nccl' failed "
            f"({type(e).__name__}: {e})"
        ) from e
    if getattr(nccl, "available", True) is False:
        raise RuntimeError(
            "NCCL support is unavailable: 'cupy.cuda.nccl' reports available=False "
            "(CuPy was built without NCCL or libnccl could not be loaded)"
        )
    return cupy, nccl


def nccl_available() -> bool:
    """Return True iff CuPy and its NCCL binding can be imported right now."""
    try:
        load_cupy_nccl()
    except Exception:
        return False
    return True


def __getattr__(name: str) -> Any:
    """Backwards-compatible lazy access to the legacy mapping names.

    ``TypeMappingNCCL`` / ``ReduceOpMappingNCCL`` used to be module-level dicts
    created only when CuPy was installed.  They are now resolved on first
    access so importing this module never requires CuPy/NCCL.
    """
    value: Any
    if name == "TypeMappingNCCL":
        _, nccl = load_cupy_nccl()
        value = nccl_dtype_map(nccl)
        globals()[name] = value
        return value
    if name == "ReduceOpMappingNCCL":
        _, nccl = load_cupy_nccl()
        value = nccl_reduce_op_map(nccl)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Some static variables
INVOKE_ERROR_MESSAGE = "Collective-related functions must be called in a process that is involved in collection communication."
RANK_ADDRESS_ENV_KEY = "COLLECTIVE_RANK_ADDRESS"
RENDEZVOUS_MASTER_IP_ENV_KEY = "COLLECTIVE_MASTER_IP"
RENDEZVOUS_MASTER_PORT_ENV_KEY = "COLLECTIVE_MASTER_PORT"
COLLECTIVE_DEVICE_ID_ENV_KEY = "COLLECTIVE_DEVICE_ID_FOR_AN_ACTOR"
COLLECTIVE_TIMEOUT_ENV_KEY = "COLLECTIVE_TIMEOUT"
