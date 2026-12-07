"""Provenance helper for the 2026-12-01 STT regeneration campaign.

Every record written by the run_*.py scripts carries prov(mm) so that the
source commit, the micromag version actually imported, the host / GPU /
driver / CUDA toolkit and the date are stored next to the numbers.

Source tree: `git archive` of the commit named in <src>/SOURCE_COMMIT (written
when the archive was unpacked; cross-checked against the tar's embedded
commit id via `git get-tar-commit-id`, see README).
"""
import datetime
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"ERR {e}"


def import_micromag(build_dir):
    """Import micromag from an explicit build directory (no path search)."""
    sys.path.insert(0, str(build_dir))
    import micromag as mm
    mf = Path(mm.__file__).resolve()
    if not str(mf).startswith(str(Path(build_dir).resolve())):
        raise RuntimeError(f"micromag imported from {mf}, expected under {build_dir}")
    return mm


def prov(mm, src_root, build_dir, extra=None):
    src_root = Path(src_root)
    commit = (src_root / "SOURCE_COMMIT").read_text().strip() \
        if (src_root / "SOURCE_COMMIT").exists() else "UNKNOWN"
    # version string as declared by the source tree (must equal mm.__version__)
    src_ver = "?"
    for line in (src_root / "python/micromag/__init__.py").read_text().splitlines():
        if line.startswith("__version__"):
            src_ver = line.split("=")[1].strip().strip('"')
    cmake_cache = Path(build_dir).parent / "CMakeCache.txt"
    cache = {}
    if cmake_cache.exists():
        for l in cmake_cache.read_text(errors="ignore").splitlines():
            for k in ("MICROMAG_FLOAT32", "MICROMAG_VKFFT", "MICROMAG_CUDA_ARCHS",
                      "CMAKE_CUDA_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER"):
                if l.startswith(k + ":"):
                    cache[k] = l.split("=", 1)[1]
    nvcc = cache.get("CMAKE_CUDA_COMPILER", "nvcc")
    p = dict(
        source_commit=commit,
        micromag_version=getattr(mm, "__version__", "?"),
        micromag_version_in_source=src_ver,
        micromag_file=str(Path(mm.__file__).resolve()),
        build_dir=str(Path(build_dir).resolve()),
        build_cache=cache,
        cuda_available=bool(mm.cuda_available()),
        host=socket.gethostname(),
        platform=platform.platform(),
        python=sys.version.split()[0],
        gpu=_sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
        gpu_util_at_start=_sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"),
        other_gpu_processes=_sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"),
        nvcc=_sh(f"{nvcc} --version | tail -1"),
        cuda_driver_version=_sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"),
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        argv=sys.argv,
    )
    if p["micromag_version"] != src_ver:
        raise RuntimeError(f"stale build: mm.__version__={p['micromag_version']} "
                           f"but source declares {src_ver}")
    if extra:
        p.update(extra)
    return p


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1))
