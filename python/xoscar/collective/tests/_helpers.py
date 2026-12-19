# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Cross-platform helpers for the ``xoscar.collective`` test-suite.

The helpers in this module are intentionally dependency-free (apart from
``pytest`` itself) and work on both supported Gloo transports:

* Linux: Gloo TCP transport + C++ ``TCPStore``
* Windows / macOS: Gloo libuv transport + C++ ``TCPStore``

Nothing in here imports CuPy eagerly: GPU capability detection is performed
lazily and never requires CuPy to be installed.  Tests for GPU-only code should
use :func:`require_cuda` so they are collected by the ``cuda`` marker (the GPU
CI job runs ``pytest -m "cuda or nixl"``) and skipped with a concrete reason on
CPU machines.
"""

from __future__ import annotations

import contextlib
import importlib.util
import multiprocessing as mp
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pytest

IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
IS_MACOS = sys.platform == "darwin"
# WSL reports Linux as sys.platform; keep the distinction for reporting only.
IS_WSL = IS_LINUX and (
    "microsoft" in platform.release().lower() or bool(os.environ.get("WSL_DISTRO_NAME"))
)

#: Gloo transport used by the native extension on this platform.
GLOO_TRANSPORT = "tcp" if IS_LINUX else "uv"

DEFAULT_RANK_TIMEOUT = 120.0


def assert_store_lock_deadline(elapsed: float, budget_ms: int) -> None:
    """Bound lock waits independently of the gated holder's longer timeout."""
    # Wall time includes rescheduling the waiting thread after the native
    # deadline. macOS runners can take >150 ms to resume a 30 ms timed wait.
    # Also reject immediate failures that did not actually wait for the lock.
    upper = 0.5 if IS_MACOS else 0.15
    assert 0.8 * budget_ms / 1000 <= elapsed < upper, (budget_ms, elapsed)


# ---------------------------------------------------------------------------
# Dynamic free ports
# ---------------------------------------------------------------------------


def find_free_port(host: str = "127.0.0.1") -> int:
    """Return a currently unused TCP port on *host*.

    There is an inherent race between closing the probe socket and the child
    process binding the port, so callers should still pass a bounded timeout to
    the store/context.  This is only used to avoid the fixed-port collisions the
    historical tests had (port ``25001``).
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def unused_tcp_port() -> int:
    """Dynamic TCP port fixture; overrides pytest-asyncio's identical fixture.

    Defining it locally keeps ``collective/tests`` independent from the
    pytest-asyncio version installed in the environment.
    """
    return find_free_port()


@pytest.fixture
def unused_tcp_port_factory() -> Callable[[], int]:
    """Factory yielding distinct free ports within one test."""
    allocated: set[int] = set()

    def factory() -> int:
        for _ in range(100):
            port = find_free_port()
            if port not in allocated:
                allocated.add(port)
                return port
        raise RuntimeError("could not allocate a distinct free TCP port")

    return factory


# ---------------------------------------------------------------------------
# Capability detection (CUDA / CuPy / NCCL), never requires CuPy
# ---------------------------------------------------------------------------

_CAPABILITY_CACHE: Optional[Dict[str, Any]] = None


def _probe_capabilities() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": sys.platform,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "is_windows": IS_WINDOWS,
        "is_linux": IS_LINUX,
        "is_macos": IS_MACOS,
        "is_wsl": IS_WSL,
        "gloo_transport": GLOO_TRANSPORT,
        "free_threaded": bool(sysconfig_gil_disabled()),
        "cupy_installed": False,
        "cupy_version": None,
        "cuda_available": False,
        "gpu_count": 0,
        "nccl_available": False,
        "nccl_version": None,
        "error": None,
    }
    if importlib.util.find_spec("cupy") is None:
        info["error"] = "cupy is not installed"
        return info
    try:
        import cupy  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        info["error"] = f"import cupy failed: {exc!r}"
        return info
    info["cupy_installed"] = True
    info["cupy_version"] = getattr(cupy, "__version__", None)
    try:
        count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as exc:  # pragma: no cover - environment dependent
        info["error"] = f"cupy.cuda.runtime.getDeviceCount() failed: {exc!r}"
        return info
    info["gpu_count"] = count
    info["cuda_available"] = count > 0
    if count > 0:
        try:
            from cupy.cuda import nccl  # type: ignore

            has_api = hasattr(nccl, "NcclCommunicator") and hasattr(
                nccl, "get_unique_id"
            )
            if has_api:
                info["nccl_available"] = True
                get_version = getattr(nccl, "get_version", None)
                if get_version is not None:
                    try:
                        info["nccl_version"] = int(get_version())
                    except Exception:  # pragma: no cover - environment dependent
                        info["nccl_version"] = None
        except Exception as exc:  # pragma: no cover - environment dependent
            info["error"] = f"cupy.cuda.nccl unavailable: {exc!r}"
    return info


def sysconfig_gil_disabled() -> bool:
    """True on a free-threaded CPython build (``Py_GIL_DISABLED``)."""
    try:
        import sysconfig

        return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    except Exception:  # pragma: no cover
        return False


def detect_capabilities(*, refresh: bool = False) -> Dict[str, Any]:
    """Return a cached capability dict (never raises when CuPy is absent)."""
    global _CAPABILITY_CACHE
    if _CAPABILITY_CACHE is None or refresh:
        _CAPABILITY_CACHE = _probe_capabilities()
    return dict(_CAPABILITY_CACHE)


def cupy_available() -> bool:
    return bool(detect_capabilities()["cupy_installed"])


def cuda_available() -> bool:
    return bool(detect_capabilities()["cuda_available"])


def gpu_count() -> int:
    return int(detect_capabilities()["gpu_count"])


def nccl_available() -> bool:
    return bool(detect_capabilities()["nccl_available"])


def capability_skip_reason(
    *, min_gpus: int = 0, require_nccl: bool = False
) -> Optional[str]:
    """Return a human-readable skip reason, or ``None`` when requirements hold."""
    caps = detect_capabilities()
    if min_gpus > 0:
        if not caps["cupy_installed"]:
            return (
                f"requires {min_gpus} GPU(s): CuPy is not installed ({caps['error']})"
            )
        if caps["gpu_count"] < min_gpus:
            return (
                f"requires {min_gpus} GPU(s), found {caps['gpu_count']} "
                f"(cupy {caps['cupy_version']})"
            )
    if require_nccl and not caps["nccl_available"]:
        return (
            f"requires NCCL via cupy.cuda.nccl: {caps['error'] or 'NCCL unavailable'}"
        )
    return None


def require_cuda(min_gpus: int = 1, *, require_nccl: bool = False):
    """Mark a test as ``cuda`` and skip with a runtime reason when unsupported.

    The ``cuda`` marker makes the test visible to the GPU CI job selector
    ``pytest -m "cuda or nixl"``.  The skip decision is evaluated when the test
    module is imported (collection time), matching the existing
    ``xoscar.tests.core.require_cupy`` convention.
    """

    def decorator(func):
        reason = capability_skip_reason(min_gpus=min_gpus, require_nccl=require_nccl)
        marked = pytest.mark.cuda(func)
        if reason is not None:
            marked = pytest.mark.skipif(True, reason=reason)(marked)
        return marked

    return decorator


# ---------------------------------------------------------------------------
# Gloo store / context helpers (TCPStore based, works on Linux TCP + Windows libuv)
# ---------------------------------------------------------------------------


def _pygloo():
    """Import the compiled Gloo binding lazily."""
    from .. import xoscar_pygloo as xp

    return xp


@dataclass
class GlooRendezvous:
    """Bundle returned by :func:`make_gloo_context`."""

    context: Any
    store: Any
    device: Any
    transport: str
    host: str
    port: int

    def close(self) -> None:
        close = getattr(self.context, "closeConnections", None)
        if close is not None:
            with contextlib.suppress(Exception):
                close()


def gloo_transport_module(xp: Any = None):
    """Return ``(transport_module, name)`` for this platform."""
    xp = xp or _pygloo()
    name = "tcp" if IS_LINUX else "uv"
    return getattr(xp.transport, name), name


def make_gloo_device(host: str = "127.0.0.1", xp: Any = None) -> Any:
    xp = xp or _pygloo()
    transport, _ = gloo_transport_module(xp)
    return transport.CreateDevice(transport.attr(host))


def tcp_store_options(
    *, port: int, rank: int, world_size: int, timeout: float = 30.0, xp: Any = None
) -> Any:
    """Build a ``TCPStoreOptions`` for a multi-rank rendezvous."""
    xp = xp or _pygloo()
    options = xp.rendezvous.TCPStoreOptions()
    options.port = int(port)
    options.isServer = rank == 0
    options.numWorkers = int(world_size)
    options.timeout = timedelta(seconds=float(timeout))
    return options


def make_tcp_store(
    *,
    port: int,
    rank: int,
    world_size: int,
    host: str = "127.0.0.1",
    timeout: float = 30.0,
    prefix: Optional[str] = None,
    xp: Any = None,
) -> Any:
    """Create a TCPStore for *rank* and optionally wrap it in a PrefixStore.

    Works with Gloo's native TCPStore on Linux and Windows (libuv transport).
    """
    xp = xp or _pygloo()
    options = tcp_store_options(
        port=port, rank=rank, world_size=world_size, timeout=timeout, xp=xp
    )
    store = xp.rendezvous.TCPStore(host, options)
    if prefix is not None:
        store = xp.rendezvous.PrefixStore(str(prefix), store)
    return store


def make_gloo_context(
    rank: int,
    world_size: int,
    *,
    port: int,
    host: str = "127.0.0.1",
    timeout: float = 30.0,
    prefix: Optional[str] = None,
    connect: bool = True,
    xp: Any = None,
    store: Any = None,
    device: Any = None,
) -> GlooRendezvous:
    """Create a TCPStore + Gloo context and connect the full mesh.

    The transport is selected automatically: Linux uses Gloo's TCP transport,
    Windows/macOS use libuv.  ``prefix`` defaults to ``str(world_size)`` to
    mirror the existing tests and ProcessGroupGloo.
    """
    xp = xp or _pygloo()
    if store is None:
        store = make_tcp_store(
            port=port,
            rank=rank,
            world_size=world_size,
            host=host,
            timeout=timeout,
            prefix=str(world_size) if prefix is None else prefix,
            xp=xp,
        )
    if device is None:
        device = make_gloo_device(host, xp)
    _, transport_name = gloo_transport_module(xp)
    context = xp.rendezvous.Context(rank, world_size)
    set_timeout = getattr(context, "setTimeout", None)
    if set_timeout is not None:
        with contextlib.suppress(Exception):
            set_timeout(timedelta(seconds=float(timeout)))
    if connect:
        context.connectFullMesh(store, device)
    return GlooRendezvous(
        context=context,
        store=store,
        device=device,
        transport=transport_name,
        host=host,
        port=int(port),
    )


# ---------------------------------------------------------------------------
# Environment builders
# ---------------------------------------------------------------------------


def collective_env(
    *,
    master_ip: str = "127.0.0.1",
    master_port: Optional[int] = None,
    rank_address: Optional[str] = None,
    device_id: Optional[int] = None,
    extra: Optional[Dict[str, str]] = None,
    base: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return a copy of *base* (default ``os.environ``) with collective env vars set."""
    from ..common import (
        COLLECTIVE_DEVICE_ID_ENV_KEY,
        RANK_ADDRESS_ENV_KEY,
        RENDEZVOUS_MASTER_IP_ENV_KEY,
        RENDEZVOUS_MASTER_PORT_ENV_KEY,
    )

    env = dict(os.environ if base is None else base)
    env[RENDEZVOUS_MASTER_IP_ENV_KEY] = str(master_ip)
    if master_port is not None:
        env[RENDEZVOUS_MASTER_PORT_ENV_KEY] = str(int(master_port))
    if rank_address is not None:
        env[RANK_ADDRESS_ENV_KEY] = str(rank_address)
    if device_id is not None:
        env[COLLECTIVE_DEVICE_ID_ENV_KEY] = str(int(device_id))
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


# ---------------------------------------------------------------------------
# Multi-rank spawn runner
# ---------------------------------------------------------------------------


@dataclass
class RankRunResult:
    """Result of :func:`run_ranks`."""

    exitcodes: List[int]
    logs: List[str]
    timed_out: List[bool]
    duration_s: float
    log_dir: Optional[str] = None

    @property
    def ok(self) -> bool:
        return all(code == 0 for code in self.exitcodes) and not any(self.timed_out)


class RankRunError(RuntimeError):
    """Raised by :func:`run_ranks` when a rank fails or times out."""

    def __init__(self, message: str, result: RankRunResult):
        super().__init__(message)
        self.result = result


def _child_entry(
    target: Callable[..., Any],
    rank: int,
    port: int,
    args: Sequence[Any],
    log_path: str,
    env_updates: Optional[Dict[str, str]],
) -> None:
    """Child-process bootstrap: redirect stdout/stderr to a log file, run target."""
    if env_updates:
        os.environ.update(env_updates)
    log_file = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    # Redirect both Python-level streams and the OS file descriptors so native
    # Gloo logging is captured together with tracebacks.
    sys.stdout = log_file
    sys.stderr = log_file
    with contextlib.suppress(Exception):
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
    code = 0
    try:
        if port is None:
            target(rank, *args)
        else:
            target(rank, port, *args)
    except SystemExit as exc:  # allow targets to request a specific exit code
        code = int(exc.code) if isinstance(exc.code, int) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        with contextlib.suppress(Exception):
            log_file.flush()
        with contextlib.suppress(Exception):
            os.fsync(log_file.fileno())
    if code:
        raise SystemExit(code)


def run_ranks(
    target: Callable[..., Any],
    world_size: int,
    *,
    port: Optional[int] = None,
    args: Sequence[Any] = (),
    pass_port: bool = True,
    timeout: float = DEFAULT_RANK_TIMEOUT,
    mp_context: str = "spawn",
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    keep_logs: bool = False,
    label: Optional[str] = None,
) -> RankRunResult:
    """Run *target* in ``world_size`` spawned processes with a shared deadline.

    Each child is invoked as ``target(rank, port, *args)`` (or
    ``target(rank, *args)`` when ``pass_port=False``).  A free port is chosen
    automatically when ``port`` is not given.  Child stdout/stderr/exception
    tracebacks are captured to per-rank log files.  On deadline expiration or
    any non-zero exit code the remaining processes are terminated (and killed
    if they ignore ``terminate``) before returning/raising.

    With ``check=True`` (default) a :class:`RankRunError` carrying per-rank logs
    is raised unless every rank exits with code 0 before the deadline.
    """
    if pass_port and port is None:
        port = find_free_port()
    if not pass_port:
        port = None
    ctx = mp.get_context(mp_context)
    log_dir = tempfile.mkdtemp(prefix="xoscar-ranks-")
    log_paths = [
        os.path.join(log_dir, f"rank-{rank}.log") for rank in range(world_size)
    ]
    processes = []
    start = time.monotonic()
    deadline = start + float(timeout)
    try:
        for rank in range(world_size):
            proc = ctx.Process(  # type: ignore[attr-defined]
                target=_child_entry,
                args=(target, rank, port, tuple(args), log_paths[rank], env),
                name=f"{label or getattr(target, '__name__', 'rank')}-rank{rank}",  # type: ignore[arg-type]
                daemon=True,
            )
            proc.start()
            processes.append(proc)

        timed_out = [False] * world_size
        for index, proc in enumerate(processes):
            remaining = max(0.0, deadline - time.monotonic())
            proc.join(remaining)
            if proc.is_alive():
                timed_out[index] = True

        if any(timed_out):
            # Terminate everything promptly: leaving a peer alive would keep
            # the others blocked in the collective.
            for proc in processes:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.terminate()
            for proc in processes:
                proc.join(5.0)
            for proc in processes:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.kill()
                    proc.join(2.0)

        duration = time.monotonic() - start
        exitcodes = [proc.exitcode for proc in processes]
        logs: List[str] = []
        for path in log_paths:
            try:
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    logs.append(
                        Path(path).read_text(encoding="utf-8", errors="replace")
                    )
                else:
                    logs.append("")
            except OSError:  # pragma: no cover - log disappeared
                logs.append("")

        failed = any(code != 0 for code in exitcodes) or any(timed_out)
        result = RankRunResult(
            exitcodes=[int(code) if code is not None else -999 for code in exitcodes],
            logs=logs,
            timed_out=timed_out,
            duration_s=duration,
            log_dir=log_dir if (failed or keep_logs) else None,
        )
        if failed and check:
            duration_text = round(duration, 2)
            lines = [
                f"multi-rank run {label or getattr(target, '__name__', target)!r} failed: "  # type: ignore[arg-type]
                f"exitcodes={result.exitcodes} timed_out={timed_out} "
                f"duration={duration_text}s timeout={timeout}s"
            ]
            for rank, (code, text) in enumerate(zip(result.exitcodes, logs)):
                tail = "\n".join(text.strip().splitlines()[-25:]) or "<no output>"
                lines.append(f"--- rank {rank} (exit {code}) ---\n{tail}")
            lines.append(f"logs kept at: {log_dir}")
            if not keep_logs:
                # Remove the temporary directory only after the message has
                # been rendered, to avoid leaving stale logs on failure.
                with contextlib.suppress(Exception):
                    shutil.rmtree(log_dir, ignore_errors=True)
                result.log_dir = None
            raise RankRunError("\n".join(lines), result)
        if not keep_logs:
            shutil.rmtree(log_dir, ignore_errors=True)
            result.log_dir = None
        return result
    finally:
        for proc in processes:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
                with contextlib.suppress(Exception):
                    proc.join(3.0)
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        proc.join(1.0)


def join_all(processes: Iterable[Any], timeout: float = 60.0) -> None:
    """Join multiprocessing processes with a shared deadline; terminate stragglers."""
    processes = list(processes)
    deadline = time.monotonic() + timeout
    timed_out = False
    for proc in processes:
        proc.join(max(0.0, deadline - time.monotonic()))
        if proc.is_alive():
            timed_out = True
    if timed_out:
        for proc in processes:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
        for proc in processes:
            proc.join(5.0)
        for proc in processes:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                proc.join(1.0)
    exitcodes = [proc.exitcode for proc in processes]
    assert not timed_out, f"ranks timed out after {timeout}s: exitcodes={exitcodes}"
    assert exitcodes == [0] * len(processes), f"rank exit codes: {exitcodes}"


def wait_until(
    predicate: Callable[[], bool], *, timeout: float = 10.0, interval: float = 0.01
) -> bool:
    """Poll *predicate* until it is true or *timeout* elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()
