#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "usage: bash build_mori.sh output-directory" >&2
  exit 2
fi
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"
dst="$(cd "$1" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
HIPCC="${HIPCC:-/opt/dtk/bin/hipcc}"
if [[ ! -x "$HIPCC" ]]; then
  HIPCC="$(command -v hipcc)"
fi
ARCH="${HCU_KIMI31_HIP_ARCH:-gfx938}"
export PYTHONDONTWRITEBYTECODE=1
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/situ_rows_v2.hip" -o "$tmp/situ_rows_v2.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/route4_gate.hip" -o "$tmp/libgate4.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/router8_mapped.hip" -o "$tmp/libmapped.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/vector_router.hip" -o "$tmp/router.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/kda24.hip" -o "$tmp/libkda24b.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch="$ARCH" "$src/snap24_verify24b.hip" -o "$tmp/libsnap24b.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared -I"$src" --offload-arch="$ARCH" "$src/select12_compact.hip" -o "$tmp/libcompact12.so"
python3 - "$tmp" <<'PY'
from ctypes import CDLL
from pathlib import Path
import sys
for name, exports in (
    ("situ_rows_v2", ("situ_rows56",)),
    ("libgate4", ("score3",)),
    ("libmapped", ("map_top3",)),
    ("router", ("split3", "top3")),
    ("libkda24b", ("ep16_kda_q8", "ep16_kda_merged", "ep16_wide", "ep16_kda_out")),
    ("libsnap24b", ("h24_params_size", "h24_launch_t6")),
    ("libcompact12", ("top12",)),
):
    dll = CDLL(str(Path(sys.argv[1]) / (name + ".so")))
    for symbol in exports:
        if not callable(getattr(dll, symbol)):
            raise RuntimeError(f"{name} lacks {symbol}")
PY
install -m 755 "$tmp/"*.so "$dst/"
if [[ -n "${HCU_KIMI31_MODELSLIM_CHECKPOINT:-}" ]]; then
  python3 "$src/kda24_scales.py" "$HCU_KIMI31_MODELSLIM_CHECKPOINT" "$tmp/scale4.npy"
  install -m 644 "$tmp/scale4.npy" "$dst/scale4.npy"
fi
