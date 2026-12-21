#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4) with Ferrite on ONE DGX Spark (GB10, sm_121, 128 GB
# unified memory), everything on the GPU (weights, the DFlash2 drafter, the vision encoder, K / V of every lane):
#
#   tools/serve-muse-gb10.sh [extra fe-server arguments]
#
# 4 lanes x 262144 positions, global layers' K / V in bf16 by default (GB10 has the memory: 3.6 GB a full lane, the
# oracle KL is at the 1-ulp floor; MUSE_GLOBAL_KV=nvfp4 takes 1.1 GB a lane), prompt cache on (snapshots and the park
# pool in host memory, which on GB10 is the same memory). While it runs, proactive compaction is off
# (vm.compaction_proactiveness=0: the GPU's pinned pages never migrate, so kcompactd would stall decode); it goes back to
# 20 when the server stops. The server runs as this script's child; TERM / INT stop it.
#
# Environment (defaults in brackets):
#   MUSE_DIR          the checkpoint folder [$FERRITE_MODELS/meta-models-Muse-Glimmer-1.5-30B-NVFP4]; the drafter is
#                     MUSE_DFLASH_DIR [<checkpoint>-assistant beside it], MUSE_DFLASH=0 leaves it out
#   FERRITE_BIN       the fe-server binary [bin/fe-server, else target/release/fe-server of this checkout]
#   FERRITE_HOST [0.0.0.0], FERRITE_PORT [8000], FERRITE_MODEL_ID [muse-glimmer-1.5-30b], FERRITE_CTX [262144]
#   MUSE_GLOBAL_KV [bf16], MUSE_VISION [1], MUSE_LANES [4], MUSE_KV_POSITIONS [the context], and the scheduler's
#   Q4_CACHE, Q4_PIECE, Q4_PARK_GB, ... (crates/fe-server/src/q4.rs)
#   MUSE_MIN_AVAIL_GB [40]: refuse to start below this much MemAvailable
set -uo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case ${1:-} in -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;; esac
die() { echo "serve-muse-gb10: $*" >&2; exit 1; }
cd /tmp
models=${FERRITE_MODELS:-/var/tmp/models}
dir=${MUSE_DIR:-$models/meta-models-Muse-Glimmer-1.5-30B-NVFP4}
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json model.safetensors.index.json; do
  [ -f "$dir/$f" ] || die "missing $dir/$f (set MUSE_DIR to the checkpoint folder)"
done
bin=${FERRITE_BIN:-}
if [ -z "$bin" ]; then
  if [ -x "$root/bin/fe-server" ]; then bin=$root/bin/fe-server; else bin=$root/target/release/fe-server; fi
fi
[ -x "$bin" ] || die "no fe-server at $bin (FE_KARCH=sm_121a cargo build --release -p fe-server --features muse)"
"$bin" --version 2>/dev/null | grep -q ' muse' || die "$bin was built without the Muse engine (cargo build --release -p fe-server --features muse)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver)"
line=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1)
case "$line" in *GB10*", 12.1") ;; *) die "this launcher is for a DGX Spark (GB10, compute capability 12.1), found: $line" ;; esac
others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | head -3)
[ -z "$others" ] || die "another GPU program runs here ($others): GB10 memory is shared with the host, stop it first"
avail=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
[ "$avail" -ge "${MUSE_MIN_AVAIL_GB:-40}" ] || die "only $avail GB MemAvailable (need ${MUSE_MIN_AVAIL_GB:-40})"
# an OOM must kill this server, not reboot the box (sshd may run at -1000, which children inherit)
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true
export MUSE_LANES=${MUSE_LANES:-4} MUSE_GLOBAL_KV=${MUSE_GLOBAL_KV:-bf16}
ctx=${FERRITE_CTX:-262144}
comp=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo 20)
[ "$comp" = 0 ] && comp=20
sudo -n sysctl -qw vm.compaction_proactiveness=0 2>/dev/null || echo "serve-muse-gb10: could not set vm.compaction_proactiveness=0 (sudo -n)" >&2
child=
restore() { sudo -n sysctl -qw vm.compaction_proactiveness="$comp" 2>/dev/null || true; }
stop() { [ -n "$child" ] && kill -TERM "$child" 2>/dev/null; }
trap stop TERM INT
trap restore EXIT
echo "serve-muse-gb10: Muse-Glimmer-1.5-30B on $(hostname) (GB10, $avail GB available), $MUSE_LANES lanes x $ctx positions, global K/V $MUSE_GLOBAL_KV, prompt cache ${Q4_CACHE:-1}, $bin"
"$bin" --engine muse --model-dir "$dir" --host "${FERRITE_HOST:-0.0.0.0}" --port "${FERRITE_PORT:-8000}" \
  --served-model-name "${FERRITE_MODEL_ID:-muse-glimmer-1.5-30b}" --max-model-len "$ctx" "$@" &
child=$!
rc=0
while kill -0 "$child" 2>/dev/null; do
  wait "$child"; rc=$?
done
exit $rc
