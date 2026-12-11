"""Process-local C library for Arrow preprocessing."""

import ctypes
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from halo.env import env_str


@dataclass(frozen=True)
class NativeAvailability:
    state: Literal["uninitialized", "ready", "unavailable"]
    reason: str | None = None


class BackgroundBuild:
    """One process-local build shared by speculative startup and all its consumers."""

    def __init__(self, build):
        self._build = build
        self._lock = threading.Lock()
        self._future = None
        self._last_error = None

    def start(self, executor: ThreadPoolExecutor | None = None) -> Future:
        with self._lock:
            if self._future is None:
                self._last_error = None
                if executor is not None:
                    self._future = executor.submit(self._build)
                else:
                    pool = ThreadPoolExecutor(max_workers=1)
                    try:
                        self._future = pool.submit(self._build)
                    finally:
                        pool.shutdown(wait=False)
            return self._future

    def status(self):
        with self._lock:
            future = self._future
            if future is None or not future.done():
                return self._last_error or NativeAvailability("uninitialized")
            if future.cancelled():
                return NativeAvailability("uninitialized")
            if error := future.exception():
                return NativeAvailability("unavailable", str(error))
            return NativeAvailability("ready")

    def join(self) -> None:
        with self._lock:
            future = self._future
        if future is not None:
            # An ineligible caller only waits. The native consumer checks the build result.
            wait((future,))

    def result(self):
        future = self.start()
        try:
            return future.result()
        except BaseException as error:
            with self._lock:
                if self._future is future:
                    self._future = None
                    self._last_error = NativeAvailability("unavailable", str(error))
            raise


@cache
def _compiler():
    return shutil.which("gcc")


def native_library_status() -> NativeAvailability:
    """Report process-local availability without starting or waiting for compilation."""
    if _compiler() is None:
        return NativeAvailability("unavailable", "gcc was not found on PATH")
    return native_library_build.status()


def supports_native_library() -> bool:
    """Whether a C compiler is available for native preprocessing."""
    # A failed eligible build must reach result() so its error is raised or a retry succeeds.
    return _compiler() is not None


def _scratch_candidates():
    home = os.environ.get("HOME")
    yield os.environ.get("TMPDIR")
    yield env_str("HALO_DATA_ROOT")
    yield os.environ.get("XDG_CACHE_HOME")
    yield Path(home) / ".cache" if home else None
    yield home
    yield os.environ.get("HF_DATASETS_CACHE")
    with suppress(FileNotFoundError):
        yield tempfile.gettempdir()
    yield "/tmp"


def _build_directory():
    tried = []
    for base in _scratch_candidates():
        if not base or str(base) in tried:
            continue
        tried.append(str(base))
        try:
            directory = Path(base).absolute()
            directory.mkdir(parents=True, exist_ok=True)
            if not os.statvfs(directory).f_flag & os.ST_NOEXEC:
                return tempfile.TemporaryDirectory(dir=directory, prefix="halo-cpu-")
        except OSError:
            continue
    raise PermissionError(f"Native preprocessing needs writable executable scratch. Set TMPDIR. Tried {tried}.")


def _compile() -> ctypes.CDLL:
    compiler = _compiler()
    if compiler is None:
        raise FileNotFoundError("Native preprocessing requires gcc on PATH.")
    source = Path(__file__).with_name("fast_text_ops.c").resolve()
    with _build_directory() as directory:
        library = Path(directory) / "kernel.so"
        subprocess.run(
            [compiler, "-std=c11", "-O1", "-march=native", "-pthread", "-shared", "-fPIC", source, "-o", library],
            check=True,
            cwd=directory,
            env={**os.environ, "TMPDIR": directory},
        )
        return ctypes.CDLL(str(library))


native_library_build = BackgroundBuild(_compile)


def warm_native_library(executor: ThreadPoolExecutor | None = None) -> None:
    """Start the build once, optionally on a caller-owned executor."""
    native_library_build.start(executor)


def load_native_library() -> ctypes.CDLL:
    """Compile once for the host CPU, then unlink the mapped shared object."""
    return native_library_build.result()
