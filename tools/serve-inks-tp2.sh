#!/bin/bash
# Serve Inkling-2-Small (the EXL3 2.55 bpw pack, crates/fe-inks) on two DGX Sparks (TP2): rank 0 and the
# OpenAI-compatible server on this host (node A), rank 1 (inks-follow) on the peer replaying rank 0's model calls.
# Holds the TP2 lock and both nodes' GPU locks for its whole life (tools/tp2.sh); its process forwards Ctrl-C /
# SIGTERM, so `kill <pid>` stops both ranks. Run on node A; target/release/{fe-server,inks-follow} (one build,
# `cargo build --release -p fe-server --features fe-server/inks -p fe-inks --bins`) and tools/ must be at the same path
# on both nodes, and the pack on both.
# usage: tools/serve-inks-tp2.sh [--help: the settings and the commands it would run]
# env (defaults in brackets):
#   INKS_DIR          the pack (config.json, tokenizer.json, chat_template.jinja, the safetensors files) on both nodes
#                     [$FERRITE_MODELS/Inkling-2-Small-E255]
#   INKS_SERVE_DIR    node A: chat_template.jinja, tokenizer.json, tokenizer_config.json, generation_config.json of the
#                     upstream repo (thinkingmachines/Inkling-2-Small main; its template is the one Mini uses). The pack
#                     ships an older template (before upstream added the generation markers): it is not used.
#                     [$(dirname INKS_DIR)/serve]
#   FERRITE_HOST      [0.0.0.0: every machine on your network can reach it, and there is no API key, so use it on a
#                     trusted network or firewall the port; 127.0.0.1 keeps it on node A], FERRITE_PORT / PORT [8000]
#   FERRITE_MODEL_ID  [inkling-2-small]
#   FERRITE_CTX / CTX context of a lane, prompt plus answer [131072]
#   INKS_LANES        requests decoded at once, each with its own caches and prompt cache [4]
#   INKS_KV           6bit | bf16 (also 6 | 16): the full-attention layers K / V [6bit, the served default]
#   FERRITE_PARK_GB   park pool: K / V of conversations a lane gave up, per node [4; 0 = off] (INKS_PARK_GB)
#   FERRITE_CACHE / CACHE  prompt cache [1; 0 = off] (INKS_PCACHE)
#   INKS_ATTN         tc | ref: prompt attention kernels (tensor-core form, or the reference kernels) [tc]
#   INKS_ATTN_DECODE  decode attention [tcg]: tcg = tensor-core on the 8 full-attention layers, reference kernels on the
#                     40 sliding-window layers; tc = tensor-core on all 48 (closest to the original by KL, slightly
#                     slower); empty = reference kernels everywhere (slow at long context)
#   INKS_DRAFT        1 | 0: the model draft head (a greedy request alone on the server drafts) [1]
#   INKS_DEC          1 | 0: decode-only passes through the decode path (captured graphs) [1]
#   INKS_CHUNK        prompt rows of one forward [2048]; INKS_LANE_PREFILL_ROWS beside decoding lanes [256]
#   INKS_PCACHE_GB    snapshot memory per node [1]; INKS_PCACHE_EVERY periodic marks [8192]
#   INKS_KV_GB        K / V budget per node (active + parked) [MemAvailable after load - snapshots - INKS_RESERVE_GB (4)]
#   FERRITE_MIN_FREE_GB  MemAvailable each node must have before the start [110]
#   FERRITE_PEER (node B's ssh host), FERRITE_LOCK_WAIT [0], FE_DEFAULT_* request defaults; site settings: tools/site.sh
# Memory: where sshd runs with oom_score_adj -1000, a process started over ssh inherits it and a GPU OOM can take the
# node down: both ranks run with
# oom_score_adj 500 (tools/tp2-exec.sh), and the start stops when another GPU process runs on either node or when a
# node has less than FERRITE_MIN_FREE_GB available (FERRITE_FORCE=1 skips both checks).
set -e
cd "$(dirname "$0")/.."
. tools/site.sh
fl_name=serve-inks-tp2
. tools/launch-lib.sh
for p in CTX PORT CACHE PARK_GB; do
  if [ -n "${!p:-}" ]; then export "FERRITE_$p=${!p}"; fi
done
CTXV=${FERRITE_CTX:-131072}
fl_int FERRITE_CTX "$CTXV" 4096 131072
LANES=${INKS_LANES:-4}
fl_int INKS_LANES "$LANES" 1 8
M=${INKS_DIR:-$FERRITE_MODELS/Inkling-2-Small-E255}
BIN=target/release/fe-server; FOLLOWER=target/release/inks-follow
[ -x $BIN ] && [ -x $FOLLOWER ] || fl_die "no $BIN / $FOLLOWER (cargo build --release -p fe-server --features fe-server/inks -p fe-inks --bins)"
for f in config.json tokenizer.json chat_template.jinja head.safetensors; do
  [ -f "$M/$f" ] || fl_die "missing $M/$f (INKS_DIR: the Inkling-2-Small EXL3 pack, on both nodes)"
done
S=${INKS_SERVE_DIR:-$(dirname "$M")/serve}
for f in chat_template.jinja tokenizer.json tokenizer_config.json generation_config.json; do
  [ -f "$S/$f" ] || fl_die "missing $S/$f (INKS_SERVE_DIR: the upstream repo files the server renders and tokenizes with; the pack template is older)"
done
KV=${INKS_KV:-6bit}
case $KV in 6bit|6) KV=6bit; KVN=6 ;; bf16|16) KV=bf16; KVN=16 ;; *) fl_die "INKS_KV is 6bit or bf16, not '$KV'" ;; esac
CACHEV=${FERRITE_CACHE:-1}
case $CACHEV in 0|1) ;; *) fl_die "FERRITE_CACHE is 1 or 0, not '$CACHEV'" ;; esac
PARK=${FERRITE_PARK_GB:-${INKS_PARK_GB:-4}}
ENVS="INKS_CTX=$CTXV INKS_LANES=$LANES INKS_KV=$KVN INKS_PCACHE=$CACHEV INKS_PARK_GB=$PARK"
for v in INKS_DRAFT INKS_COPY INKS_DRAFT_FP8 INKS_DRAFT_SW2 INKS_DEC_ROLLBACK INKS_DEC_PICK INKS_DEC_BARPRE INKS_EW INKS_DRAFT_GUARD INKS_DRAFT_PLAIN_MS INKS_SPEC_LOG INKS_STAGES INKS_DRAFT_FIXED INKS_DRAFT_SUSPEND INKS_DEC_TCP INKS_PICK INKS_PICK_CHECK INKS_DEC INKS_DEC_GRAPH INKS_CHUNK INKS_LANE_PREFILL_ROWS INKS_PCACHE_GB INKS_PCACHE_EVERY INKS_KV_GB INKS_RESERVE_GB FE_FOLLOW_SPIN_MS FE_FOLLOW_PIN FE_ROCE INKS_PCACHE_PLANT INKS_PARK_PLANT; do
  [ -z "${!v:-}" ] || ENVS="$ENVS $v=${!v}"
done
# attention kernels (both ranks): prompt rows on the tensor-core form; decode rows per INKS_ATTN_DECODE (above)
export INKS_ATTN=${INKS_ATTN:-tc} INKS_ATTN_DECODE=${INKS_ATTN_DECODE:-tcg}
ENVS="$ENVS INKS_ATTN=$INKS_ATTN INKS_ATTN_DECODE=$INKS_ATTN_DECODE"
DRY=0
if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
  sed -n '2,/^set -e/p' "$0" | sed '$d'
  echo; echo "site settings (tools/site.sh):"; tools/site.sh | sed 's/^/  /'
  echo; echo "would run:"; DRY=1
fi
: "${FERRITE_MIN_FREE_GB:=110}"
export FERRITE_MIN_FREE_GB
if [ $DRY = 0 ]; then
  ferrite_two_node || exit 1
  fl_net
  if [ "${FERRITE_FORCE:-0}" != 1 ]; then
    # never beside another model: any GPU process on either node stops the start
    for h in local "$FERRITE_PEER"; do
      if [ $h = local ]; then g=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
      else g=$(ssh -n "$h" "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null; true"); fi
      [ -z "$g" ] || fl_die "a GPU process runs on $([ $h = local ] && hostname -s || echo $h): $(echo $g | tr '\n' ' ') (stop it first; FERRITE_FORCE=1 starts anyway)"
    done
    [ -n "$(ssh -n "$FERRITE_PEER" "ls $PWD/$FOLLOWER $PWD/tools/tp2-exec.sh $M/head.safetensors 2>/dev/null | wc -l | grep -x 3")" ] ||
      fl_die "$FERRITE_PEER needs $PWD/$FOLLOWER, $PWD/tools/ and the pack at $M"
  fi
  fl_say "rank 0 here, rank 1 on $FERRITE_PEER; $LANES lanes x $CTXV positions, K/V $KV, prompt cache $([ "$CACHEV" = 1 ] && echo on || echo off), park pool $PARK GB a node; pack $M"
  fl_banner "${FERRITE_MODEL_ID:-inkling-2-small}" "two nodes, loading takes a few minutes"
else
  FERRITE_HOST=${FERRITE_HOST:-0.0.0.0}; FERRITE_PORT=${FERRITE_PORT:-8000}
fi
[ "${FERRITE_LOCK_WAIT:-0}" = 1 ] || export TP2_NOWAIT=1
export FE_BIN=$PWD/$FOLLOWER
TP2_DRY=$DRY TP2_TIMEOUT=0 TP_ENV="$ENVS ${TP_ENV:-}" FOLLOW=$M exec tools/tp2.sh $BIN --engine inks \
  --model-dir "$S" --weights-dir "$M" --max-model-len "$CTXV" \
  --host "$FERRITE_HOST" --port "$FERRITE_PORT" --served-model-name "${FERRITE_MODEL_ID:-inkling-2-small}"
