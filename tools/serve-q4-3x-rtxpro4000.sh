#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (the NVFP4 ModelOpt checkpoint) with Ferrite on several Blackwell cards (sm_120: RTX PRO 4000 /
# RTX 50-series) of one machine plus its host RAM:
#
#   tools/serve-q4-3x-rtxpro4000.sh [extra fe-server arguments]
#
# The 40 layers are split over the cards in order (Q4_GPUS / Q4_SPLIT of crates/fe-q4: each card computes the layers
# it holds, only the 4 x 2048 hidden streams of each row cross a cut, by peer copy where the cards allow it); the last
# card also holds the lm_head, the MTP block and the DFlash2 drafter. The PLE n-gram table (20.5 GB) and the token
# embedding stay in host RAM: the CPU gathers the rows a step needs (2 KB a token). Prompt-cache snapshots and the park
# pool are pinned host memory too, so the cards keep their memory for K/V. 4 lanes x 131072 positions, DFlash2 drafts,
# prompt cache on. It runs in the foreground and its process becomes the server.
#
# Environment (defaults in brackets; FERRITE_MODELS / FERRITE_GPU_LOCK come from tools/site.sh). Everything of
# tools/serve-q4.sh --help applies (FERRITE_HOST [0.0.0.0], FERRITE_PORT [8000], FERRITE_CTX [131072], Q4_LANES [4],
# Q4_DRAFT, Q4_DRAFTS, Q4_CACHE, Q4_PIECE, Q4_PARK_GB, ...); in addition:
#   Q4_CARDS          the cards, nvidia-smi indices or UUIDs in layer order [every RTX PRO 4000 Blackwell, by index]
#   Q4_SPLIT          the first layer of the 2nd, 3rd, .. card [even by weight, the last card ~5 layers lighter]
#   Q4_PLE_HOST       1 | 0: PLE table in host RAM [1]
#   Q4_DFLASH_DIR     the DFlash2 drafter: RadixArk/Qwen4-35B-A3B-Dflash2 at commit cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
#                     (huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7), downloaded
#                     beside the checkpoint [<checkpoint folder>-Dflash2 for -NVFP4]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fl_name=serve-q4-3x-rtxpro4000
case ${1:-} in -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;; esac
# shellcheck source=site.sh
. "$root/tools/site.sh"
# shellcheck source=launch-lib.sh
. "$root/tools/launch-lib.sh"
die() { fl_die "$@"; }

dir=${Q4_DIR:-$FERRITE_MODELS/Qwen4-35B-A3B-NVFP4}
for f in "$dir/config.json" "$dir/tiktoken.model" "$dir/tokenizer_config.json" "$dir/tokenizer-compat/tokenizer.json" "$dir/model.safetensors.index.json"; do
  [ -f "$f" ] || die "missing $f (set Q4_DIR to the checkpoint folder)"
done
bin=${FERRITE_BIN:-}
if [ -z "$bin" ]; then
  if [ -x "$root/bin/fe-server" ]; then bin=$root/bin/fe-server; else bin=$root/target/release/fe-server; fi
fi
[ -x "$bin" ] || die "no fe-server at $bin (FE_KARCH=sm_120a cargo build --release -p fe-server --features q4)"
"$bin" --version 2>/dev/null | grep -q ' q4' || die "$bin was built without the Qwen4 engine (FE_KARCH=sm_120a cargo build --release -p fe-server --features q4)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver)"

# the cards, in layer order
all=$(unset CUDA_VISIBLE_DEVICES; fl_nvidia_cards)
if [ -n "${Q4_CARDS:-}" ]; then
  sel=$(CUDA_VISIBLE_DEVICES=$Q4_CARDS fl_nvidia_cards)
else
  sel=$(printf '%s\n' "$all" | grep ',NVIDIA RTX PRO 4000 Blackwell$' || true)
fi
[ -n "$sel" ] || die "no card selected (Q4_CARDS='${Q4_CARDS:-}'; nvidia-smi: $(printf '%s\n' "$all" | cut -d, -f1,5 | tr '\n' ' '))"
uuids=() names=() n=0
while IFS=, read -r idx uuid mib_total mib_free name; do
  cap=$(nvidia-smi -i "$idx" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ "$cap" = 12.0 ] || die "card $idx ($name) has compute capability $cap: this launcher is for sm_120 cards (a DGX Spark: tools/serve-q4.sh)"
  fl_check_arch "$bin" "$cap"
  [ $((mib_free * 100)) -ge $((mib_total * 90)) ] || die "card $idx ($name) has only $mib_free of $mib_total MiB free (another program on it?)"
  uuids+=("$uuid"); names+=("$idx:$name"); n=$((n + 1))
done <<<"$sel"
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${uuids[*]}")
export Q4_GPUS=$(seq -s, 0 $((n - 1)))
[ -z "${Q4_SPLIT:-}" ] || export Q4_SPLIT
export Q4_PLE_HOST=${Q4_PLE_HOST:-1}

ctx=${FERRITE_CTX:-131072}
fl_int FERRITE_CTX "$ctx" 1024 262144
lanes=${Q4_LANES:-4}
fl_int Q4_LANES "$lanes" 1 8
export Q4_LANES=$lanes
draft=${Q4_DRAFT:-auto}
ddir=${Q4_DFLASH_DIR:-$(dirname "$dir")/$(basename "$dir" | sed 's/-NVFP4$/-Dflash2/')}
if [ "$draft" = auto ]; then
  if [ -f "$ddir/model.safetensors" ]; then draft=dflash; else draft=mtp; fi
fi
case $draft in mtp|dflash|both|off) export Q4_DRAFT=$draft ;; *) die "Q4_DRAFT is dflash, mtp, both or off, not '$draft'" ;; esac
if [ "$draft" = dflash ] || [ "$draft" = both ]; then
  [ -f "$ddir/model.safetensors" ] && [ -f "$ddir/config.json" ] || die "no DFlash2 drafter at $ddir (Q4_DFLASH_DIR; download RadixArk/Qwen4-35B-A3B-Dflash2 at cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)"
  export Q4_DFLASH_DIR=$ddir
fi
export Q4_DRAFT_VOCAB=${Q4_DRAFT_VOCAB:-32768}
# 0.12.0 release settings (each can be overridden from the environment): the engine's single-card memory layout
# (raw indexer key ring, DFlash2 window ring, one workspace arena, indexer scores in 256-row pieces) and its
# stream-ordered prompt uploads are not used on this machine yet; these are the settings this recipe was measured with
# Q4_TP_SKEW=1: the second half side (1.4 GiB a card) leaves rank 0 too little room for the drafter's K / V over every
# position (2.5 GiB at 4 x 131072): with it the drafter keeps its window ring (same tokens, same drafts)
if [ "${Q4_TP_SKEW:-0}" = 1 ]; then Q4_DFLASH_RING=${Q4_DFLASH_RING:-1}; fi
export Q4_RAW_RING=${Q4_RAW_RING:-0} Q4_DFLASH_RING=${Q4_DFLASH_RING:-0} Q4_WS_UNION=${Q4_WS_UNION:-0}
export Q4_ASYNC_UP=${Q4_ASYNC_UP:-0} Q4_SCORE_ROWS=${Q4_SCORE_ROWS:-65536}
# 0.12.0 release settings: the drafter-step graph, the one-launch drafter q / k / v, the two-pass argmax and the e4m3
# draft layers are not used on this machine yet (each can be turned on from the environment)
export Q4_ARGMAX2=${Q4_ARGMAX2:-0} Q4_DFLASH_GRAPH=${Q4_DFLASH_GRAPH:-0} Q4_DFLASH_QKV=${Q4_DFLASH_QKV:-0} Q4_DFLASH_F8L=${Q4_DFLASH_F8L:-0}
# 0.12.0 release settings: programmatic dependent launch, the one-launch MoE tail and the 131072-token DFlash2 draft vocabulary are not
# used on this machine yet
export Q4_PDL=${Q4_PDL:-0} Q4_DFLASH_VOCAB=${Q4_DFLASH_VOCAB:-248320} Q4F_MOE_TAIL=${Q4F_MOE_TAIL:-0}
# 0.12.1: the 1024-row prompt piece beside decoding lanes is measured on the DGX Spark only; this machine keeps 256
export Q4_PIECE_BUSY=${Q4_PIECE_BUSY:-256}
# the expert-run decode MoE kernels (q4f_moe_gur / q4f_moe_dnr and the forms built on them) are measured on the DGX Spark
# only; this machine keeps the 0.12.1 decode MoE path until they are timed here
export Q4F_MOE_GUR=${Q4F_MOE_GUR:-0} Q4F_MOE_DNR=${Q4F_MOE_DNR:-0}
case ${Q4_CACHE:-1} in 0|1) export Q4_CACHE=${Q4_CACHE:-1} ;; *) die "Q4_CACHE is 1 or 0, not '$Q4_CACHE'" ;; esac
[ -z "${Q4_DRAFTS:-}" ] || fl_int Q4_DRAFTS "$Q4_DRAFTS" 1 7

# host RAM: the PLE table (20.5 GB) and the embedding (1 GB), the park pool (Q4_PARK_GB, 16) and 16 GB of headroom
avail_gib=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
need=$(( 22 + ${Q4_PARK_GB:-16} + 16 ))
[ "$avail_gib" -ge "$need" ] || die "only ${avail_gib} GiB of host memory available: the PLE table, the embedding and the park pool need ~$need GiB with headroom (Q4_PARK_GB lowers it)"

fl_say "Qwen4-35B-A3B from $dir on $n card(s) (${names[*]}): $lanes lane(s) x $ctx, drafting $draft${Q4_DRAFTS:+ ($Q4_DRAFTS a step)}, prompt cache $([ "$Q4_CACHE" = 1 ] && echo on || echo off)"
fl_net
fl_take_locks "${uuids[@]}"
fl_banner "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" "loading takes about a minute"
exec "$bin" --engine q4 --model-dir "$dir" \
  --host "$FERRITE_HOST" --port "$FERRITE_PORT" --served-model-name "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" \
  --max-model-len "$ctx" "$@"
