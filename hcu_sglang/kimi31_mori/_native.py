from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

_LOG = logging.getLogger(__name__)
_SEEN = set()
_HOOKS = {}

CSRC_DIR = Path(__file__).resolve().parents[1] / "jit_overlay" / "csrc" / "kimi31_mori"
EP4_CSRC_DIR = Path(__file__).resolve().parents[1] / "jit_overlay" / "csrc" / "kimi31_ep4"


def is_warming() -> bool:
    probe = _HOOKS.get("warmup")
    return probe is not None and bool(probe())


def trace_used(key: str) -> None:
    cb = _HOOKS.get("k31_mori." + key)
    if cb is not None:
        import torch
        if torch.cuda.is_current_stream_capturing():
            cb()
    if os.environ.get("HCU_KIMI31_MORI_DEBUG") == "1" and key not in _SEEN:
        _SEEN.add(key)
        _LOG.debug("K31 MORI path active: %s", key)


def hip3_config_path() -> Path:
    return CSRC_DIR / "hip3.config"


def _find_hipcc() -> str | None:
    override = os.environ.get("HIPCC")
    if override and os.access(override, os.X_OK):
        return override
    default = "/opt/dtk/bin/hipcc"
    if os.access(default, os.X_OK):
        return default
    return shutil.which("hipcc")


def _cache_dir() -> Path:
    explicit = os.environ.get("HCU_KIMI31_MORI_CACHE_DIR")
    if explicit:
        return Path(explicit)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "hcu_sglang" / "kimi31_mori"


def _source_digest(src_path: Path, include_dirs: tuple[Path, ...], arch: str) -> str:
    h = hashlib.sha256()
    h.update(arch.encode("utf-8"))
    h.update(b"\0")
    h.update(src_path.read_bytes())
    for inc in include_dirs:
        header = inc / "adaptive_topk.h"
        if header.is_file():
            h.update(b"\0")
            h.update(header.read_bytes())
    return h.hexdigest()[:16]


def _jit_compile(so_name: str, src_path: Path, include_dirs: tuple[Path, ...]) -> Path | None:
    if os.environ.get("HCU_KIMI31_MORI_JIT", "1") == "0":
        return None
    if not src_path.is_file():
        return None
    hipcc = _find_hipcc()
    if hipcc is None:
        return None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
    except Exception:
        pass
    arch = os.environ.get("HCU_KIMI31_HIP_ARCH", "gfx938")
    digest = _source_digest(src_path, include_dirs, arch)
    cache_root = _cache_dir() / f"{arch}_{digest}"
    target = cache_root / so_name
    if target.is_file():
        return target
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_root), prefix=f".{so_name}.", suffix=".tmp")
        os.close(fd)
        cmd = [
            hipcc, "-O3", "-std=c++17", "-fPIC", "-shared",
            f"--offload-arch={arch}",
        ]
        for inc in include_dirs:
            cmd.append(f"-I{inc}")
        if src_path.suffix == ".cu":
            cmd.extend(["-x", "hip"])
        cmd.extend([str(src_path), "-o", tmp_name])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            _LOG.warning("K31 MORI JIT build failed for %s: %s", so_name, (res.stderr or res.stdout).strip())
            return None
        os.replace(tmp_name, target)
        return target
    except OSError as exc:
        _LOG.warning("K31 MORI JIT cache error for %s: %s", so_name, exc)
        return None


def _resolve_lightop_library(so_name: str) -> Path | None:
    try:
        from lightop.moe.kimi31_mori_kernels import get_kimi31_mori_kernel_dir
    except Exception:
        return None
    kernel_dir = get_kimi31_mori_kernel_dir()
    if kernel_dir is None:
        return None
    candidate = kernel_dir / so_name
    if candidate.is_file():
        return candidate
    return None


def _resolve_from(
    so_name: str,
    src_dir: Path,
    src_name: str | None = None,
    include_dirs: tuple[Path, ...] = (),
) -> Path | None:
    lightop_so = _resolve_lightop_library(so_name)
    if lightop_so is not None:
        return lightop_so
    for env_name in ("HCU_KIMI31_MORI_NATIVE_DIR", "HCU_KIMI31_EP4_NATIVE_DIR"):
        directory = os.environ.get(env_name)
        if directory:
            candidate = Path(directory) / so_name
            if candidate.is_file():
                return candidate
    packaged = src_dir / so_name
    if packaged.is_file():
        return packaged
    if src_name is not None:
        return _jit_compile(so_name, src_dir / src_name, include_dirs)
    return None


@lru_cache(maxsize=32)
def resolve_library(
    so_name: str,
    src_name: str | None = None,
    include_dirs: tuple[Path, ...] = (),
) -> Path | None:
    return _resolve_from(so_name, CSRC_DIR, src_name, include_dirs)


@lru_cache(maxsize=16)
def resolve_ep4_library(so_name: str, src_name: str | None = None) -> Path | None:
    return _resolve_from(so_name, EP4_CSRC_DIR, src_name, ())


def resolve_kda24_scales_path() -> Path | None:
    explicit = os.environ.get("HCU_KIMI31_KDA24_SCALES_PATH")
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    for env_name in ("HCU_KIMI31_MORI_NATIVE_DIR", "HCU_KIMI31_EP4_NATIVE_DIR"):
        directory = os.environ.get(env_name)
        if directory:
            candidate = Path(directory) / "scale4.npy"
            if candidate.is_file():
                return candidate
    packaged = CSRC_DIR / "scale4.npy"
    if packaged.is_file():
        return packaged
    return None
