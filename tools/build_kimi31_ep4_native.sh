#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: $0 OUTPUT_DIR" >&2; exit 2; }
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
src="$root/hcu_sglang/jit_overlay/csrc/kimi31_ep4"
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
tmp=$(mktemp -d "$out/.kimi31-ep4.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
hipcc=${HIPCC:-hipcc}
for pair in "align225.hip libalign225.so" "remap896.hip libremap896.so" "kda_verify_gfx938.cu kda_verify_gfx938.so"; do
    read -r source library <<< "$pair"
    "$hipcc" -x hip -std=c++17 -O3 -fPIC -shared --offload-arch=gfx938 "$src/$source" -o "$tmp/$library"
done
mv -- "$tmp/"*.so "$out/"
