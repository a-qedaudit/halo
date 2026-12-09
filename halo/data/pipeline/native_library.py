"""Process-local C library for Arrow preprocessing."""

import ctypes
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from functools import cache
from pathlib import Path

from halo.env import env_str

_compile_lock = threading.Lock()
_pending_build: Future[ctypes.CDLL] | None = None


def supports_native_library() -> bool:
    """Whether a C compiler is available for native preprocessing."""
    return shutil.which("gcc") is not None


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


@cache
def _compile() -> ctypes.CDLL:
    source = Path(__file__).with_name("fast_text_ops.c").resolve()
    with _build_directory() as directory:
        library = Path(directory) / "kernel.so"
        subprocess.run(
            ["gcc", "-std=c11", "-O1", "-march=native", "-pthread", "-shared", "-fPIC", source, "-o", library],
            check=True,
            cwd=directory,
            env={**os.environ, "TMPDIR": directory},
        )
        return ctypes.CDLL(str(library))


def warm_native_library(executor: ThreadPoolExecutor) -> None:
    """Overlap compilation with tokenizer loading. An eligible caller observes the result or build error."""
    global _pending_build
    with _compile_lock:
        if _pending_build is None:
            _pending_build = executor.submit(_compile)


def load_native_library() -> ctypes.CDLL:
    """Compile once for the host CPU, then unlink the mapped shared object."""
    global _pending_build
    with _compile_lock:
        if _pending_build is None:
            return _compile()
        build, _pending_build = _pending_build, None
        return build.result()
