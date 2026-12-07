#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (the NVFP4 ModelOpt checkpoint) with Ferrite on one DGX Spark:
#
#   tools/serve-q4.sh [extra fe-server arguments]
#
# 4 lanes (requests decoded together, each with its own prompt cache) x 131072 positions, prompt cache on, drafting
# with the DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, downloaded separately) when its folder is beside the
# checkpoint, else with the checkpoint's MTP block. It runs in the foreground and its process becomes the server: Ctrl-C or `kill <pid>` stops it.
#
# Environment (defaults in brackets; FERRITE_MODELS / FERRITE_GPU_LOCK come from tools/site.sh):
#   Q4_DIR            the checkpoint folder [$FERRITE_MODELS/Qwen4-35B-A3B-NVFP4]
#   FERRITE_HOST      listen address [0.0.0.0: every machine on your network can reach it, and there is no API key,
#                     so use it on a trusted network or firewall the port; 127.0.0.1 keeps it on this machine]
#   FERRITE_PORT      [8000]; checked before the model loads
#   FERRITE_MODEL_ID  model id reported by /v1/models [qwen4-35b-a3b]
#   FERRITE_CTX       context a lane holds, prompt plus answer [131072]
#   FERRITE_BIN       fe-server built with --features q4 [bin/fe-server, else target/release/fe-server]
#   FERRITE_LOCK_WAIT 1: wait for a busy card instead of failing [0]
#   Q4_LANES          requests decoded at once [4]
#   Q4_DRAFT          dflash | mtp | both | off: draft with the DFlash2 drafter or with the checkpoint's MTP block [dflash
#                     when the drafter folder is there, else mtp] (A B B A against mtp, one stream: code +68% short / +16%
#                     at 8K, prose -6% short / -3% at 8K)
#                     both: DFlash2 and MTP loaded, each request drafts with the one its recent acceptance favours
#                     (DFlash2 -> MTP below Q4_AUTO_DOWN accepted drafts a step, back at Q4_AUTO_UP, Q4_AUTO_DWELL steps
#                     at least between switches) [2.0, 2.6, 16]
#   Q4_DRAFTS         drafts a step [3 for mtp, 7 for dflash and both]; Q4_DRAFTS_MTP: the MTP drafts with both [3]
#   Q4_DRAFT_ADAPT    1 | 0: a request drafts its recent acceptance + 2 (up to Q4_DRAFTS) [1]
#   Q4_VERIFY_ROWS    rows a step verifies over all lanes, 0 = no cap [16]
#   Q4_DRAFT_VOCAB    MTP drafts score the first N tokens of the lm_head only (the verify keeps the full vocabulary) [32768]
#   Q4_DFLASH_VOCAB   DFlash2 draft candidates from the first N tokens of the lm_head (the verify keeps all; 248320 = all) [131072]
#   Q4_DFLASH_DIR     the DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) [the checkpoint folder's name with -Dflash2 for
#                     -NVFP4, beside it]
#   Q4_CACHE          1 | 0: prompt cache (snapshots at the end of the system prompt and at every reply start) [1]
#   Q4_PIECE          prompt rows a pass while no lane decodes, at most 4096 [4096]
#   Q4_PIECE_BUSY     prompt rows a pass beside decoding lanes [1024]
#   Q4_COPY           1 | 0: copy drafts (rows repeating an earlier stretch of prompt or reply) in place of MTP drafts when the match is
#                     Q4_COPY_MIN tokens or longer [1, 12]
#   Q4_PARK_GB        park pool: conversations a lane gives up keep their K/V here and resume on any lane [16; 0 = off;
#                     never more than MemAvailable after the load less Q4_PARK_RESERVE_GB, 16]
#   FE_DEFAULT_MAX_TOKENS / FE_DEFAULT_REASONING_EFFORT  request defaults [the model's generation_config.json:
#                     temperature 1.0, top_p 0.95, top_k 20]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fl_name=serve-q4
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
[ -x "$bin" ] || die "no fe-server at $bin (cargo build --release -p fe-server --features q4)"
"$bin" --version 2>/dev/null | grep -q ' q4' || die "$bin was built without the Qwen4 engine (cargo build --release -p fe-server --features q4)"

command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver)"
card=$(fl_nvidia_cards | head -n 1)
[ -n "$card" ] || die "no NVIDIA card visible (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}')"
IFS=, read -r idx uuid mib_total mib_free name <<<"$card"
cap=$(nvidia-smi -i "$idx" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ')
[ "$cap" = 12.1 ] || fl_warn "$name (compute capability $cap): this launcher is written for a DGX Spark (12.1)"
fl_check_arch "$bin" "$cap"
export CUDA_VISIBLE_DEVICES=$uuid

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
  [ -f "$ddir/model.safetensors" ] && [ -f "$ddir/config.json" ] || die "no DFlash2 drafter at $ddir (Q4_DFLASH_DIR)"
  export Q4_DFLASH_DIR=$ddir
fi
export Q4_DRAFT_VOCAB=${Q4_DRAFT_VOCAB:-32768}
# 0.12.0 release settings (each can be overridden from the environment): the engine's single-card memory layout
# (raw indexer key ring, DFlash2 window ring, one workspace arena, indexer scores in 256-row pieces) and its
# stream-ordered prompt uploads are not used on this machine yet; these are the settings this recipe was measured with
export Q4_RAW_RING=${Q4_RAW_RING:-0} Q4_DFLASH_RING=${Q4_DFLASH_RING:-0} Q4_WS_UNION=${Q4_WS_UNION:-0}
export Q4_ASYNC_UP=${Q4_ASYNC_UP:-0} Q4_SCORE_ROWS=${Q4_SCORE_ROWS:-65536}
case ${Q4_CACHE:-1} in 0|1) export Q4_CACHE=${Q4_CACHE:-1} ;; *) die "Q4_CACHE is 1 or 0, not '$Q4_CACHE'" ;; esac
[ -z "${Q4_DRAFTS:-}" ] || fl_int Q4_DRAFTS "$Q4_DRAFTS" 1 7

# the weights (~22 GB), the PLE table, 4 lanes of K/V and the workspace come to ~71 GB at 4 x 128K; the rest of the
# unified memory has to stay free for the system (a GPU out-of-memory on GB10 can take the machine down)
avail_gib=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
[ "$avail_gib" -ge 90 ] || die "only ${avail_gib} GiB of memory available: the model needs ~71 GiB at $lanes x $ctx plus 16 GiB headroom (stop the other model first)"

fl_say "Qwen4-35B-A3B from $dir on $name: $lanes lane(s) x $ctx, drafting $draft${Q4_DRAFTS:+ ($Q4_DRAFTS a step)}, prompt cache $([ "$Q4_CACHE" = 1 ] && echo on || echo off)"
fl_net
fl_take_locks "$uuid"
fl_banner "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" "loading takes one to two minutes"
exec "$bin" --engine q4 --model-dir "$dir" \
  --host "$FERRITE_HOST" --port "$FERRITE_PORT" --served-model-name "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" \
  --max-model-len "$ctx" "$@"
