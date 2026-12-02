#!/bin/bash
# build.sh <exllamav3 checkout>: builds exl3_ref_hat (test only) next to this script for this machine's GPU (nvcc on
# PATH or in /usr/local/cuda/bin; FE_KARCH overrides the arch, default sm_121a). Needs no torch: exl3_ref_hat.cu includes
# exllamav3's ptx.cuh and quant/exl3_dq.cuh; the two unions it needs from util.cuh (which needs c10) are extracted here.
set -e
EV3=${1:?usage: build.sh <exllamav3 checkout>}
E=$EV3/exllamav3/exllamav3_ext
[ -f "$E/quant/exl3_dq.cuh" ] || { echo "no exllamav3_ext under $EV3"; exit 1; }
D=$(cd "$(dirname "$0")" && pwd)
O=$(mktemp -d)
sed -n "/^union half2_uint32/,/^};/p;/^union half_uint16/,/^};/p" "$E/util.cuh" > "$O/ev3_unions.cuh"
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
"$NVCC" -O2 -std=c++17 -arch="${FE_KARCH:-sm_121a}" -I"$E" -I"$O" -o "$D/exl3_ref_hat" "$D/exl3_ref_hat.cu"
rm -r "$O"
echo "built $D/exl3_ref_hat"
