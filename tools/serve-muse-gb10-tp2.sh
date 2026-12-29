#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4) with Ferrite on TWO DGX Sparks, tensor parallel
# over the RoCE link (crates/fe-muse engine/tp.rs, crates/fe-musetp): rank 0 and the OpenAI-compatible server on this
# node (it also holds the vision encoder), rank 1 (muse-follow) on FERRITE_PEER replaying rank
# 0's model calls. Each rank holds half of every layer (one kv head and its 16 q heads, half of the MLP features, half of
# the vocabulary); two reductions a layer.
#
#   tools/serve-muse-gb10-tp2.sh [--help: the settings and the commands it would run]
#
# The checkout (target/release/{fe-server,muse-follow}: `FE_KARCH=sm_121a cargo build --release -p fe-server
# --features fe-server/muse-tp -p fe-musetp --bins`, tools/) and the checkpoint must be at the same paths on both nodes.
# Holds the TP2 lock and both nodes' GPU locks for its whole life (tools/tp2.sh); TERM / INT stop both ranks. While it
# runs, proactive compaction is off on both nodes (vm.compaction_proactiveness=0), restored when it stops.
#
# Environment (defaults in brackets):
#   MUSE_DIR          the checkpoint folder on both nodes [$FERRITE_MODELS/meta-models-Muse-Glimmer-1.5-30B-NVFP4]; the
#                     drafter (split over both nodes; MUSE_DF_TP=0: rank 0 only) is MUSE_DFLASH_DIR
#                     [<checkpoint>-assistant beside it, on both nodes], MUSE_DFLASH=0: none
#   FERRITE_HOST [0.0.0.0], FERRITE_PORT [8000], FERRITE_MODEL_ID [muse-glimmer-1.5-30b], FERRITE_CTX [262144]
#   MUSE_LANES [4], MUSE_KV_POSITIONS [the context], MUSE_VISION [1]; global K / V is bf16 (TP needs it)
#   FERRITE_MIN_FREE_GB [40] MemAvailable each node must have; FERRITE_PEER, FERRITE_TP_HOST, ...: tools/site.sh
#   (tools/site.local.sh); the scheduler's Q4_* settings (crates/fe-server/src/q4.rs) apply to rank 0
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. tools/site.sh
fl_name=serve-muse-gb10-tp2
. tools/launch-lib.sh
M=${MUSE_DIR:-$FERRITE_MODELS/meta-models-Muse-Glimmer-1.5-30B-NVFP4}
# FERRITE_BIN (the gate sets it): fe-server of another build; muse-follow is taken from beside it
BIN=${FERRITE_BIN:-target/release/fe-server}
FOLLOWER=$(cd "$(dirname "$BIN")" 2>/dev/null && pwd)/muse-follow
CTXV=${FERRITE_CTX:-262144}
fl_int FERRITE_CTX "$CTXV" 4096 262144
LANES=${MUSE_LANES:-4}
fl_int MUSE_LANES "$LANES" 1 8
[ "${MUSE_GLOBAL_KV:-bf16}" = bf16 ] || fl_die "MUSE_GLOBAL_KV must be bf16 under tensor parallel (not '${MUSE_GLOBAL_KV}')"
export MUSE_GLOBAL_KV=bf16 MUSE_LANES=$LANES
ENVS="MUSE_GLOBAL_KV=bf16"
for v in MUSE_SMG MUSE_DF_GEMVB MUSE_QKVG1 MUSE_GEMV_CTAS MUSE_TP_ROCE_ROWS FE_FOLLOW_SPIN_MS FE_FOLLOW_PIN FE_ROCE FE_ROCE_ALLREDUCE FE_ROCE_CHUNK_MIN FE_ROCE_CHUNK_BYTES; do
  [ -z "${!v:-}" ] || ENVS="$ENVS $v=${!v}"
done
DRY=0
if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
  sed -n '2,/^set -uo/p' "$0" | sed '$d'
  echo; echo "site settings (tools/site.sh):"; tools/site.sh | sed 's/^/  /'
  echo; echo "would run:"; DRY=1
fi
: "${FERRITE_MIN_FREE_GB:=40}"
export FERRITE_MIN_FREE_GB
FERRITE_HOST=${FERRITE_HOST:-0.0.0.0}; FERRITE_PORT=${FERRITE_PORT:-8000}
if [ $DRY = 0 ]; then
  [ -x $BIN ] && [ -x $FOLLOWER ] || fl_die "no $BIN / $FOLLOWER (FE_KARCH=sm_121a cargo build --release -p fe-server --features fe-server/muse-tp -p fe-musetp --bins)"
  $BIN --version 2>/dev/null | grep -q ' muse' || fl_die "$BIN was built without the Muse engine"
  for f in config.json tokenizer.json chat_template.jinja model.safetensors.index.json; do
    [ -f "$M/$f" ] || fl_die "missing $M/$f (MUSE_DIR: the checkpoint folder, on both nodes)"
  done
  ferrite_two_node || exit 1
  fl_net
  for h in local "$FERRITE_PEER"; do
    if [ $h = local ]; then g=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
    else g=$(ssh -n "$h" "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null; true"); fi
    [ -z "$g" ] || fl_die "a GPU process runs on $([ $h = local ] && hostname -s || echo $h): $(echo $g | tr '\n' ' ') (stop it first)"
  done
  [ -n "$(ssh -n "$FERRITE_PEER" "ls $FOLLOWER $PWD/tools/tp2-exec.sh $M/model.safetensors.index.json 2>/dev/null | wc -l | grep -x 3")" ] ||
    fl_die "$FERRITE_PEER needs $FOLLOWER, $PWD/tools/ and the checkpoint at $M"
  DD=${MUSE_DFLASH_DIR:-$M-assistant}
  if [ "${MUSE_DFLASH:-1}" != 0 ] && [ "${MUSE_DF_TP:-1}" != 0 ] && [ -f "$DD/config.json" ]; then
    ssh -n "$FERRITE_PEER" "test -f $DD/config.json" || fl_die "$FERRITE_PEER needs the drafter at $DD too (or MUSE_DF_TP=0: rank 0 only)"
  fi
  fl_say "rank 0 here, rank 1 on $FERRITE_PEER; $LANES lanes x $CTXV positions, global K/V bf16; checkpoint $M"
  fl_banner "${FERRITE_MODEL_ID:-muse-glimmer-1.5-30b}" "two nodes, loading takes about a minute"
fi
[ "${FERRITE_LOCK_WAIT:-0}" = 1 ] || export TP2_NOWAIT=1
export FE_BIN=$FOLLOWER
comp=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo 20); [ "$comp" = 0 ] && comp=20
pcomp=
if [ $DRY = 0 ]; then
  sudo -n sysctl -qw vm.compaction_proactiveness=0 2>/dev/null || fl_warn "could not set vm.compaction_proactiveness=0 here (sudo -n)"
  pcomp=$(ssh -n "$FERRITE_PEER" "cat /proc/sys/vm/compaction_proactiveness; sudo -n sysctl -qw vm.compaction_proactiveness=0" 2>/dev/null | head -1)
  [ "$pcomp" = 0 ] && pcomp=20
fi
restore() {
  [ $DRY = 1 ] && return
  sudo -n sysctl -qw vm.compaction_proactiveness="$comp" 2>/dev/null || true
  ssh -n "$FERRITE_PEER" "sudo -n sysctl -qw vm.compaction_proactiveness=${pcomp:-20}" 2>/dev/null || true
}
child=
stop() { [ -n "$child" ] && kill -TERM "$child" 2>/dev/null; }
trap stop TERM INT
trap restore EXIT
TP2_DRY=$DRY TP2_TIMEOUT=0 TP_ENV="$ENVS ${TP_ENV:-}" FOLLOW=$M tools/tp2.sh $BIN --engine muse \
  --model-dir "$M" --max-model-len "$CTXV" --host "$FERRITE_HOST" --port "$FERRITE_PORT" \
  --served-model-name "${FERRITE_MODEL_ID:-muse-glimmer-1.5-30b}" &
child=$!
rc=0
while kill -0 "$child" 2>/dev/null; do
  wait "$child"; rc=$?
done
exit $rc
