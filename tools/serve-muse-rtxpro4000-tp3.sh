#!/usr/bin/env bash
# Muse-Glimmer-1.5-30B (NVFP4) tensor parallel over two or three RTX PRO 4000 Blackwell cards of one machine (musev
# TP3, crates/fe-musetp local.rs): one fe-server process, rank 0 on the first card (the scheduler, the DFlash2 drafter
# and the vision encoder), the other ranks as threads on the other cards, collectives over P2P.
#
#   MUSE_DIR=<checkpoint> FERRITE_BIN=<fe-server built with --features muse-tp> tools/serve-muse-rtxpro4000-tp3.sh
#
# MUSE_CARDS: two or three nvidia-smi indexes or UUIDs, rank order (default: the first MUSE_TP_WORLD (3) RTX PRO
# 4000s with 90% free). The rank count is the number of cards.
# Each rank's thread is pinned to the CPUs of its card's NUMA node (MUSE_TP_CPUS, set here unless given).
# MUSE_TP_IDLE_FF: MLP feature blocks of the rank without attention in a layer (default 64 of 156).
# Other settings as tools/serve-muse-rtxpro4000.sh (MUSE_LANES, FERRITE_CTX, FERRITE_HOST / PORT / MODEL_ID).
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case ${1:-} in -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;; esac
die() { echo "serve-muse-rtxpro4000-tp3: $*" >&2; exit 1; }
models=${FERRITE_MODELS:-/var/tmp/models}
dir=${MUSE_DIR:-$models/Muse-Glimmer-1.5-30B-NVFP4}
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json model.safetensors.index.json; do
  [ -f "$dir/$f" ] || die "missing $dir/$f (set MUSE_DIR to the checkpoint folder)"
done
bin=${FERRITE_BIN:-$root/target/release/fe-server}
[ -x "$bin" ] || die "no fe-server at $bin (FE_KARCH=sm_120a cargo build --release -p fe-server --features muse-tp)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver)"
q() { nvidia-smi --query-gpu=index,uuid,memory.total,memory.free,name,compute_cap,pci.bus_id --format=csv,noheader,nounits; }
if [ -n "${MUSE_CARDS:-}" ]; then
  cards=$(echo "$MUSE_CARDS" | tr ',' ' ')
else
  cards=$(q | awk -F', ' '$5 == "NVIDIA RTX PRO 4000 Blackwell" && $4 * 100 >= $3 * 90 {print $1}' | head -"${MUSE_TP_WORLD:-3}" | tr '\n' ' ')
fi
uuids=(); cpus=(); names=()
for c in $cards; do
  line=$(q | awk -F', ' -v c="$c" '$1 == c || $2 == c' | head -1)
  [ -n "$line" ] || die "no card $c: $(q | cut -d, -f1,5 | tr '\n' ' ')"
  IFS=, read -r idx uuid mib_total mib_free name cap bus <<< "$(echo "$line" | sed 's/, /,/g')"
  [ "$cap" = 12.0 ] || die "card $idx ($name) has compute capability $cap: this launcher is for sm_120 cards"
  [ $((mib_free * 100)) -ge $((mib_total * 90)) ] || die "card $idx ($name) has only $mib_free of $mib_total MiB free (another program on it?)"
  b=$(echo "$bus" | tr 'A-Z' 'a-z' | sed 's/^0000\(....:\)/\1/')
  node=$(cat "/sys/bus/pci/devices/$b/numa_node" 2>/dev/null || echo -1)
  [ "$node" -ge 0 ] 2>/dev/null && cpus+=("$(cat /sys/devices/system/node/node$node/cpulist)") || cpus+=("")
  uuids+=("$uuid"); names+=("$idx")
done
world=${#uuids[@]}
[ "$world" -eq 2 ] || [ "$world" -eq 3 ] || die "need two or three RTX PRO 4000 cards, found $world (${cards:-none}; MUSE_CARDS picks them)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${uuids[*]}")
export MUSE_TP_LOCAL=$world
export MUSE_TP_CPUS=${MUSE_TP_CPUS:-$(IFS=';'; echo "${cpus[*]}")}
export MUSE_LANES=${MUSE_LANES:-4}
ctx=${FERRITE_CTX:-262144}
echo "serve-muse-rtxpro4000-tp3: Muse-Glimmer-1.5-30B over cards ${names[*]} (TP$world in one process; cpus $MUSE_TP_CPUS), $MUSE_LANES lanes x $ctx positions, prompt cache ${Q4_CACHE:-1}, $bin"
exec "$bin" --engine muse --model-dir "$dir" --host "${FERRITE_HOST:-0.0.0.0}" --port "${FERRITE_PORT:-8000}" \
  --served-model-name "${FERRITE_MODEL_ID:-muse-glimmer-1.5-30b}" --max-model-len "$ctx" "$@"
