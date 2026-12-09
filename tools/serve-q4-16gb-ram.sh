#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (the NVFP4 ModelOpt checkpoint) with Ferrite on ONE 16 GB Blackwell card (RTX 5060 Ti, sm_120)
# plus host RAM (Recipe B):
#
#   tools/serve-q4-16gb-ram.sh [extra fe-server arguments]
#
# The card holds the dense trunk, the DFlash2 drafter, the K/V and the most-used routed experts (a placement file
# made from measured routing heat); every other routed expert is stored once in host RAM on its NUMA node and
# computed there by pinned CPU workers (crates/fe-q4cpu) with the card kernels' exact arithmetic, so the tokens are
# the same as with every expert on the card. The card hands each layer's RAM-expert rows to the workers through a
# mapped host mailbox and adds their bf16 results in its combine; there is no host sync in the layer loop. The PLE
# n-gram table (20.5 GB) and the token embedding stay in host RAM too. DFlash2 drafts, prompt cache on. It runs in the
# foreground and its process becomes the server.
#
# Context: the engine gives every lane its own K/V, so a 16 GB card serves one of these modes (Q4_MODE):
#   1x128k  1 lane x 131072 positions (default: long agent sessions)
#   2x64k   2 lanes x 65536
#   4x32k   4 lanes x 32768
# Each mode has its own placement (more lanes = less room for experts). See docs/qwen4.md for the numbers.
#
# Environment (defaults in brackets; FERRITE_MODELS / FERRITE_GPU_LOCK come from tools/site.sh). Everything of
# tools/serve-q4.sh --help applies (FERRITE_HOST [0.0.0.0], FERRITE_PORT [8000], Q4_DRAFT, Q4_DRAFTS, Q4_CACHE,
# Q4_PARK_GB, ...); in addition:
#   Q4_MODE           1x128k | 2x64k | 4x32k [1x128k]
#   Q4_CARD           the card, nvidia-smi index or UUID [the first sm_120 card with <= 17 GB]
#   Q4_CPU_EXPERTS    placement json (fe-q4cpu Placement; tools/q4-place-experts.py) [tools/q4-placements/5060ti-<mode>.json]
#   Q4_CPU_CORES      CPU workers per NUMA node (physical cores) [4]
#   Q4_CPU_REPLICAS   copies of each RAM expert, on that many NUMA nodes (1, 2, 4 or 8; must divide the node count)
#                     [the largest of 8 / 4 / 2 / 1 that fits]: a decode step then spreads its RAM experts over more
#                     memory channels (same bits). Each copy is 1.77 MB an expert (13.2 GB for 1x128k). Fits = every
#                     node keeps 2 GiB free after its copies and its share of the rest, and the host total holds.
#                     Unset: the largest that fits (one line says when it is not 8). Set: refused when it does not fit
#   Q4_PIECE          prompt rows a step [2048: its workspace is sized for the mode's placement]
#   Q4_DFLASH_F8      1 = the DFlash2 e4m3 candidate head (485 MiB more on the card; staging may then switch off) [0]
#   Q4_DFLASH_DIR     the DFlash2 drafter: RadixArk/Qwen4-35B-A3B-Dflash2 at commit cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
#                     (huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7), downloaded
#                     beside the checkpoint [<checkpoint folder>-Dflash2 for -NVFP4]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fl_name=serve-q4-16gb-ram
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

mode=${Q4_MODE:-1x128k}
case $mode in
  1x128k) lanes=1; ctx=131072 ;;
  2x64k) lanes=2; ctx=65536 ;;
  4x32k) lanes=4; ctx=32768 ;;
  *) die "Q4_MODE is 1x128k, 2x64k or 4x32k, not '$mode'" ;;
esac
place=${Q4_CPU_EXPERTS:-$root/tools/q4-placements/5060ti-$mode.json}
[ -f "$place" ] || die "no placement file $place (Q4_CPU_EXPERTS; tools/q4-place-experts.py makes one from routing heat)"
# prompt pieces stage their RAM experts to the card (Q4_STAGE=1, the default; 0 = CPU path): hottest-first order per layer
ord=${Q4_STAGE_ORDER:-${place%.json}.order.json}
[ -f "$ord" ] && export Q4_STAGE_ORDER=$ord
case ${Q4_STAGE:-1} in 0|1) export Q4_STAGE=${Q4_STAGE:-1} ;; *) die "Q4_STAGE is 1 or 0, not '$Q4_STAGE'" ;; esac

# the card: given, or the first sm_120 card with at most 17 GB
all=$(unset CUDA_VISIBLE_DEVICES; fl_nvidia_cards)
if [ -n "${Q4_CARD:-}" ]; then
  sel=$(CUDA_VISIBLE_DEVICES=$Q4_CARD fl_nvidia_cards | head -1)
else
  sel=$(printf '%s\n' "$all" | awk -F, '$3 <= 17408' | head -1)
fi
[ -n "$sel" ] || die "no 16 GB card found (Q4_CARD; nvidia-smi: $(printf '%s\n' "$all" | cut -d, -f1,5 | tr '\n' ' '))"
IFS=, read -r idx uuid mib_total mib_free name <<<"$sel"
cap=$(nvidia-smi -i "$idx" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ')
[ "$cap" = 12.0 ] || die "card $idx ($name) has compute capability $cap: this launcher is for sm_120 cards"
fl_check_arch "$bin" "$cap"
[ $((mib_free * 100)) -ge $((mib_total * 97)) ] || die "card $idx ($name) has only $mib_free of $mib_total MiB free: the placement fills the card, nothing else may use it"
export CUDA_VISIBLE_DEVICES=$uuid
unset Q4_GPUS Q4_SPLIT

# the card's NUMA node keeps one core for the engine thread
bus=$(nvidia-smi -i "$idx" --query-gpu=pci.bus_id --format=csv,noheader | tr -d ' ' | tr 'A-F' 'a-f')
node=$(cat "/sys/bus/pci/devices/${bus: -12}/numa_node" 2>/dev/null || echo -1)
if [ "${node:--1}" -ge 0 ] && [ -z "${Q4_CPU_SKIP:-}" ]; then
  first=$(cut -d, -f1 "/sys/devices/system/node/node$node/cpulist" | cut -d- -f1)
  export Q4_CPU_SKIP=$first
fi
export Q4_CPU_EXPERTS=$place Q4_PLE_HOST=1 Q4_EMBED_HOST=1 Q4_MTP=0 Q4_LANES=$lanes Q4_PIECE=${Q4_PIECE:-2048}

draft=${Q4_DRAFT:-auto}
ddir=${Q4_DFLASH_DIR:-$(dirname "$dir")/$(basename "$dir" | sed 's/-NVFP4$/-Dflash2/')}
if [ "$draft" = auto ]; then
  if [ -f "$ddir/model.safetensors" ]; then draft=dflash; else draft=off; fl_warn "no DFlash2 drafter at $ddir: serving without drafts (about half the speed)"; fi
fi
case $draft in dflash|off) export Q4_DRAFT=$draft ;; *) die "Q4_DRAFT is dflash or off on this card, not '$draft' (the MTP block is not loaded)" ;; esac
if [ "$draft" = dflash ]; then
  [ -f "$ddir/model.safetensors" ] && [ -f "$ddir/config.json" ] || die "no DFlash2 drafter at $ddir (Q4_DFLASH_DIR; download RadixArk/Qwen4-35B-A3B-Dflash2 at cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)"
  export Q4_DFLASH_DIR=$ddir
fi
export Q4_DRAFT_VOCAB=${Q4_DRAFT_VOCAB:-32768}
# the DFlash2 e4m3 candidate head is a second copy of the lm_head (248,320 x 2,048 B = 485 MiB on the card): off here,
# where that memory holds experts and the prompt staging ring (Q4_DFLASH_F8=1 turns it on)
export Q4_DFLASH_F8=${Q4_DFLASH_F8:-0}
# 0.12.0 release settings: the decode-step CUDA graphs and the newer decode kernels (two-pass argmax, drafter-step
# graph, one-launch drafter q / k / v, e4m3 draft layers, tensor-core drafter head, GDN replay skip / overlap, hc
# front, one-row attention selection, bf16 hc streams) are not used with CPU experts yet (each can be turned on from
# the environment)
export Q4_GRAPH=${Q4_GRAPH:-0} Q4_GDN_PRE=${Q4_GDN_PRE:-0} Q4_GDN_OVL=${Q4_GDN_OVL:-0} Q4_RES_BF16=${Q4_RES_BF16:-0}
export Q4_ARGMAX2=${Q4_ARGMAX2:-0} Q4_DFLASH_GRAPH=${Q4_DFLASH_GRAPH:-0} Q4_DFLASH_QKV=${Q4_DFLASH_QKV:-0} Q4_DFLASH_F8L=${Q4_DFLASH_F8L:-0}
export Q4_DFLASH_HEAD=${Q4_DFLASH_HEAD:-lin} Q4_DFLASH_TOPK_PARTS=${Q4_DFLASH_TOPK_PARTS:-0} Q4F_HC_FRONT=${Q4F_HC_FRONT:-0} Q4F_ATTN_SEL1=${Q4F_ATTN_SEL1:-0}
# 0.12.0 release settings: programmatic dependent launch, the one-launch MoE tail and the 131072-token DFlash2 draft vocabulary are not
# used on this machine yet
export Q4_PDL=${Q4_PDL:-0} Q4_DFLASH_VOCAB=${Q4_DFLASH_VOCAB:-248320} Q4F_MOE_TAIL=${Q4F_MOE_TAIL:-0}
# 0.12.1: the 1024-row prompt piece beside decoding lanes is measured on the DGX Spark only; this machine keeps 256
export Q4_PIECE_BUSY=${Q4_PIECE_BUSY:-256}
# the expert-run decode MoE kernels (q4f_moe_gur / q4f_moe_dnr and the forms built on them) are measured on the DGX Spark
# only; this machine keeps the 0.12.1 decode MoE path until they are timed here
export Q4F_MOE_GUR=${Q4F_MOE_GUR:-0} Q4F_MOE_DNR=${Q4F_MOE_DNR:-0}
case ${Q4_CACHE:-1} in 0|1) export Q4_CACHE=${Q4_CACHE:-1} ;; *) die "Q4_CACHE is 1 or 0, not '$Q4_CACHE'" ;; esac

# host RAM: the PLE table (20.5 GB), the embedding (1 GB), the RAM experts (1.77 MB each), the park pool, headroom
ncpu=$(python3 -c "import json,sys;print(sum(1 for n in json.load(open(sys.argv[1]))['node'] if n >= 0))" "$place")
avail_gib=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
need=$(( 22 + ncpu * 177 / 100000 + ${Q4_PARK_GB:-8} + 8 ))
[ "$Q4_STAGE" = 1 ] && need=$(( need + ncpu * 177 / 100000 ))  # the pinned card-format copies of the RAM experts
[ "$avail_gib" -ge "$need" ] || die "only ${avail_gib} GiB of host memory available: PLE table, embedding, $ncpu RAM experts and the park pool need ~$need GiB with headroom (Q4_PARK_GB lowers it)"
export Q4_PARK_GB=${Q4_PARK_GB:-8}
# RAM-expert replicas: each copy sits on its own node, so check every node, not just the total
rep_fit() {  # prints why $1 copies do not fit (empty: they fit)
  python3 - "$place" "$1" "$avail_gib" "$need" "$ncpu" "${node:--1}" "${Q4_NUMA:-all}" "$Q4_STAGE" "${Q4_STAGE_NODES:-}" <<'PYR'
import json, os, sys
place = json.load(open(sys.argv[1]))["node"]
r, avail, need, ncpu, card = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
numa, stage, snodes = sys.argv[7], sys.argv[8] == "1", sys.argv[9]
rest = need - 8 - ncpu * 177 // 100000  # need less its 8 GiB headroom and the first expert copy
n = sum(1 for d in os.listdir("/sys/devices/system/node") if d.startswith("node") and d[4:].isdigit())
def nodelist(v):  # "0-3,5" -> [0, 1, 2, 3, 5]
    out = []
    for part in v.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out
sock = list(range(n))
if card >= 0:
    d = [int(x) for x in open(f"/sys/devices/system/node/node{card}/distance").read().split()]
    sock = [i for i, x in enumerate(d) if x <= 12]
# the PLE table, embedding and park pool go where Q4_NUMA puts them; the stage copies (Q4_STAGE=1, as large as the
# first expert copy) go to Q4_STAGE_NODES, by default the card's socket ("none": with the rest)
spread = {"all": list(range(n)), "socket": sock}.get(numa, [card if card >= 0 else 0])
sgib = ncpu * 1769472 / 2**30 if stage else 0
stage_on = spread if snodes == "none" else (nodelist(snodes) if snodes else sock)
rest -= ncpu * 177 // 100000 if stage else 0
if n % r:
    print(f"{r} copies must divide the {n} NUMA nodes"); sys.exit(0)
per = [0] * n
for p in place:
    if p >= 0:
        for k in range(r):
            per[(p + k * n // r) % n] += 1
bad = []
for i in range(n):
    m = {}
    for line in open(f"/sys/devices/system/node/node{i}/meminfo"):
        f = line.split()
        m[f[2].rstrip(":")] = int(f[3])
    # free + page cache the kernel can drop; the node must keep 2 GiB free after its expert copies and its share of
    # share of everything else (PLE table, embedding, park pool by Q4_NUMA; staging copies on their nodes)
    room = (m["MemFree"] + m.get("Active(file)", 0) + m.get("Inactive(file)", 0)) / 1048576
    want = per[i] * 1769472 / 2**30 + (rest / len(spread) if i in spread else 0) + (sgib / len(stage_on) if i in stage_on else 0) + 2
    if want > room:
        bad.append(f"node {i} needs {want:.1f} GiB (2 free after load), has {room:.1f}")
tot = need + (r - 1) * ncpu * 177 // 100000
if tot > avail:
    bad.append(f"the host needs ~{tot} GiB, has {avail} GiB available")
if bad:
    print("; ".join(bad))
PYR
  [ $? = 0 ] || echo "the room check failed"
}
if [ -n "${Q4_CPU_REPLICAS:-}" ]; then
  reps=$Q4_CPU_REPLICAS
  case $reps in 1|2|4|8) ;; *) die "Q4_CPU_REPLICAS is 1, 2, 4 or 8, not '$reps'" ;; esac
  if [ "$reps" -gt 1 ]; then
    msg=$(rep_fit "$reps")
    [ -z "$msg" ] || die "Q4_CPU_REPLICAS=$reps does not fit: $msg (lower Q4_CPU_REPLICAS)"
  fi
else
  reps=1
  for r in 8 4 2; do
    msg=$(rep_fit "$r")
    if [ -z "$msg" ]; then reps=$r; break; fi
    fl_warn "RAM experts: $r copies do not fit ($msg); trying fewer"
  done
  [ "$reps" = 8 ] || fl_say "RAM experts: $reps cop$([ "$reps" = 1 ] && echo y || echo ies) (8 do not fit this host's memory; decode is a little slower)"
fi
need=$(( need + (reps - 1) * ncpu * 177 / 100000 ))
export Q4_CPU_REPLICAS=$reps

fl_say "Qwen4-35B-A3B from $dir on card $idx ($name) + host RAM: $lanes lane(s) x $ctx, $ncpu routed experts on the CPU ($place), drafting $draft, prompt cache $([ "$Q4_CACHE" = 1 ] && echo on || echo off), staging $([ "$Q4_STAGE" = 1 ] && echo "on from ${Q4_STAGE_MIN_ROWS:-512} rows" || echo off), RAM experts x$reps"
fl_net
fl_take_locks "$uuid"
fl_banner "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" "loading takes about a minute"
# Q4_NUMA: where the PLE table, embedding and buffers go (the RAM-expert arenas are bound to their node by the engine
# and keep that): all = interleaved over every node, socket = over the card's socket (nodes at distance <= 12 from the
# card's node), off = first touch
ileave=()
if command -v numactl >/dev/null && [ "$(ls -d /sys/devices/system/node/node[0-9]* | wc -l)" -gt 1 ]; then
  case ${Q4_NUMA:-all} in
    all) ileave=(numactl --interleave=all) ;;
    socket) [ "${node:--1}" -ge 0 ] && ileave=(numactl --interleave="$(awk '{for (i = 1; i <= NF; i++) if ($i <= 12) printf "%s%d", (c++ ? "," : ""), i - 1}' "/sys/devices/system/node/node$node/distance")") ;;
    off) ;;
    *) die "Q4_NUMA must be all, socket or off, not '$Q4_NUMA'" ;;
  esac
fi
exec "${ileave[@]}" "$bin" --engine q4 --model-dir "$dir" \
  --host "$FERRITE_HOST" --port "$FERRITE_PORT" --served-model-name "${FERRITE_MODEL_ID:-qwen4-35b-a3b}" \
  --max-model-len "$ctx" "$@"
