#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "usage: bash build_ep4.sh output-directory" >&2
  exit 2
fi
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"
dst="$(cd "$1" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export HCU_ADAPTER_HOST=none PYTHONDONTWRITEBYTECODE=1
hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -x hip "$src/dsa_pair.hip" -o "$tmp/dsa_pair.so"
for kernel in kda_residual kda_mono align225 remap896 m24_v3 stage_sum remap_prepare; do
  hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 "$src/$kernel.hip" -o "$tmp/lib$kernel.so"
done
hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 "$src/decode_routes.hip" -o "$tmp/libep4_decode.so"
hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -x hip "$src/kda_verify_gfx938.cu" -o "$tmp/kda_verify_gfx938.so"
python3 - "$tmp" <<'PY'
from ctypes import CDLL
from pathlib import Path
import sys
for name, exports in (
    ("dsa_pair", ("score",)),
    ("libkda_residual", ("attn_res",)),
    ("libkda_mono", ("kda_merged", "kda_q8", "kda_out")),
    ("libep4_decode", ("prepare_decode", "situ_q_t6", "sum_local_t6", "stage_sum", "ep4_remap_896")),
    ("libalign225", ("align_ep4_225", "align_ep4_225_t6")),
    ("libremap896", ("ep4_remap_896",)),
    ("libm24_v3", ("prepare_t6", "situ_q_t6", "sum_local_t6")),
    ("libstage_sum", ("stage_sum",)),
    ("libremap_prepare", ("remap_prepare_t6",)),
    ("kda_verify_gfx938", ("kda_verify_launch", "kda_verify_launch_t6", "kda_verify_params_size")),
):
    dll = CDLL(str(Path(sys.argv[1]) / (name + ".so")))
    for symbol in exports:
        if not callable(getattr(dll, symbol)):
            raise RuntimeError(f"{name} lacks {symbol}")
PY
install -m 755 "$tmp/"*.so "$dst/"
if [[ -n "${HCU_KIMI31_MODELSLIM_CHECKPOINT:-}" ]]; then
  python3 "$src/pack_kda_scales.py" "$HCU_KIMI31_MODELSLIM_CHECKPOINT" "$tmp/kda_scales.npy"
  install -m 600 "$tmp/kda_scales.npy" "$dst/kda_scales.npy"
fi
