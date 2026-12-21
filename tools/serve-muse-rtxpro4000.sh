#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4, the ModelOpt checkpoint) with Ferrite on ONE Blackwell
# card (sm_120: RTX PRO 4000 Blackwell 24 GB), everything on the card (weights, K/V of every lane, workspaces):
#
#   tools/serve-muse-rtxpro4000.sh [extra fe-server arguments]
#
# 4 lanes x 262144 positions (the 13 global layers share a page pool of MUSE_KV_POSITIONS positions; the 39 sliding
# layers keep 3072 cells a lane), prompt cache on (snapshots and the park pool in host RAM). It runs in the foreground
# and its process becomes the server.
#
# Environment (defaults in brackets):
#   MUSE_DIR          the checkpoint folder [$FERRITE_MODELS/Muse-Glimmer-1.5-30B-NVFP4]
#   MUSE_CARD         the card: nvidia-smi index or UUID [the first RTX PRO 4000 Blackwell with nothing on it]
#   FERRITE_BIN       the fe-server binary [bin/fe-server, else target/release/fe-server of this checkout]
#   FERRITE_HOST [0.0.0.0], FERRITE_PORT [8000], FERRITE_MODEL_ID [muse-glimmer-1.5-30b], FERRITE_CTX [262144]
#   MUSE_GLOBAL_KV [nvfp4] (bf16: the 13 global layers K / V in bf16, 3.5x the bytes), MUSE_VISION [1] (0: no vision encoder)
#   MUSE_LANES [4], MUSE_KV_POSITIONS [the context], and the scheduler's Q4_CACHE, Q4_PIECE, Q4_PARK_GB, ... (crates/fe-server/src/q4.rs)
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case ${1:-} in -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;; esac
die() { echo "serve-muse-rtxpro4000: $*" >&2; exit 1; }
models=${FERRITE_MODELS:-/var/tmp/models}
dir=${MUSE_DIR:-$models/Muse-Glimmer-1.5-30B-NVFP4}
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json model.safetensors.index.json; do
  [ -f "$dir/$f" ] || die "missing $dir/$f (set MUSE_DIR to the checkpoint folder)"
done
bin=${FERRITE_BIN:-}
if [ -z "$bin" ]; then
  if [ -x "$root/bin/fe-server" ]; then bin=$root/bin/fe-server; else bin=$root/target/release/fe-server; fi
fi
[ -x "$bin" ] || die "no fe-server at $bin (FE_KARCH=sm_120a cargo build --release -p fe-server --features muse)"
"$bin" --version 2>/dev/null | grep -q ' muse' || die "$bin was built without the Muse engine (cargo build --release -p fe-server --features muse)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver)"
# the card, by UUID (CUDA's own order is not nvidia-smi's)
q() { nvidia-smi --query-gpu=index,uuid,memory.total,memory.free,name,compute_cap --format=csv,noheader,nounits; }
if [ -n "${MUSE_CARD:-}" ]; then
  line=$(q | awk -F', ' -v c="$MUSE_CARD" '$1 == c || $2 == c' | head -1)
else
  line=$(q | awk -F', ' '$5 == "NVIDIA RTX PRO 4000 Blackwell" && $4 * 100 >= $3 * 90' | head -1)
fi
[ -n "$line" ] || die "no card (MUSE_CARD='${MUSE_CARD:-}'): $(q | cut -d, -f1,5 | tr '\n' ' ')"
IFS=, read -r idx uuid mib_total mib_free name cap <<< "$(echo "$line" | sed 's/, /,/g')"
[ "$cap" = 12.0 ] || die "card $idx ($name) has compute capability $cap: this launcher is for sm_120 cards"
[ $((mib_free * 100)) -ge $((mib_total * 90)) ] || die "card $idx ($name) has only $mib_free of $mib_total MiB free (another program on it?)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$uuid
export MUSE_LANES=${MUSE_LANES:-4}
ctx=${FERRITE_CTX:-262144}
echo "serve-muse-rtxpro4000: Muse-Glimmer-1.5-30B on card $idx ($name, $uuid), $MUSE_LANES lanes x $ctx positions, prompt cache ${Q4_CACHE:-1}, $bin"
exec "$bin" --engine muse --model-dir "$dir" --host "${FERRITE_HOST:-0.0.0.0}" --port "${FERRITE_PORT:-8000}" \
  --served-model-name "${FERRITE_MODEL_ID:-muse-glimmer-1.5-30b}" --max-model-len "$ctx" "$@"
