#!/usr/bin/env bash
# Install Qwen4-35B-A3B on Ferrite and start it: one command from a fresh machine to a running server.
#
#   curl -fsSL https://raw.githubusercontent.com/BHCC2025/ferrite/main/scripts/install-qwen4.sh | bash
#   scripts/install-qwen4.sh [options]     (inside a checkout: installs and starts that one)
#
# It picks the setup for this machine (docs/qwen4.md, Which setup):
#   spark   one DGX Spark (GB10)                                      tools/serve-q4.sh
#   cards   two or more RTX PRO 4000 Blackwell 24 GB cards + host RAM tools/serve-q4-3x-rtxpro4000.sh
#   16gb    one 16 GB RTX 50 card (RTX 5060 Ti) + an x86_64 CPU with AVX2 and host RAM  tools/serve-q4-16gb-ram.sh
# Each step says what it does and is skipped when it is already done, so running it again continues where it stopped.
#   1. checks: the GPU(s), driver, memory, disk, the port
#   2. Ferrite: this checkout, else the latest published release cloned into $FERRITE_HOME and built from source
#      (rustup, the pinned toolchains through scripts/check-deps.sh --build --install, then only the Qwen4 engine:
#      cargo build --release -p fe-server --features q4, into target-q4/ so a Qwen3.8-27B build in the same folder
#      stays). Ferrite ships no prebuilt binaries: the first build takes several minutes.
#   3. the Hugging Face CLI, in ~/.venvs/hf
#   4. the model: RadixArk/Qwen4-35B-A3B-NVFP4 at the pinned revision (about 47 GB) into $FERRITE_MODELS, and the
#      DFlash2 drafter (about 0.75 GB) only if you say so: its licence is unstated (docs/qwen4.md, The drafter). It
#      asks when it can (a terminal), else it skips it unless --dflash2 is given. Without it the Spark and the cards
#      draft with the checkpoint's own MTP block; one 16 GB card then serves without drafting (about half the speed).
#   5. the server: scripts/ferritectl.sh start (log <ferrite folder>/logs/server-<port>.log), or with --service a
#      systemd user service (ferrite-qwen4) that starts at boot
#   6. a test request: OK, or what went wrong
# It needs no sudo: when a system package is missing it stops and prints the apt command to run first.
# The server listens on every interface (FERRITE_HOST=0.0.0.0, the default) with no API key: use it on a trusted
# network or firewall the port. FERRITE_HOST=127.0.0.1 keeps it on this machine.
#
# Options:
#   --setup S      spark | cards | 16gb instead of the detected one
#   --mode M       one 16 GB card: 1x128k (1 request x 131072 tokens, default) | 2x64k | 4x32k
#   --dflash2      download the DFlash2 drafter without asking (you accept its terms; read its model card first)
#   --no-dflash2   never download it
#   --service      run the server as a systemd user service (ferrite-qwen4) instead of ferritectl
#   --version V    install release V (e.g. 0.13.1) instead of the latest one
#   --no-serve     stop after the model download (step 4)
#   -h, --help     this text
# Environment:
#   FERRITE_HOME         where it installs when not run from a checkout [~/ferrite]
#   FERRITE_MODELS       the model folder [/var/tmp/models]
#   FERRITE_PORT         [8000]; FERRITE_HOST [0.0.0.0]; the other launcher settings apply (tools/serve-q4.sh --help)
#   FERRITE_VERSION      the release to install [the latest published release; 0.13.1 when GitHub cannot be asked]
#   FERRITE_REPO_URL     the repository to clone [https://github.com/BHCC2025/ferrite.git]
#   Q4_CARD / Q4_CARDS   the card(s) to use (nvidia-smi index or UUID), as the launchers take them
set -euo pipefail

REPO=BHCC2025/ferrite
DEFAULT_VERSION=0.13.1   # the release this installer comes with: used when GitHub cannot be asked for the latest one
REPO_URL=${FERRITE_REPO_URL:-https://github.com/$REPO.git}
CKPT=RadixArk/Qwen4-35B-A3B-NVFP4
CKPT_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7
DRAFT=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
MODEL_ID=${FERRITE_MODEL_ID:-qwen4-35b-a3b}
VERSION=${FERRITE_VERSION:-}
setup="" mode=${Q4_MODE:-1x128k} dfl=ask serve=1 service=0
while [ $# -gt 0 ]; do
  case $1 in
    --setup) setup=${2:-}; shift ;;
    --setup=*) setup=${1#--setup=} ;;
    --mode) mode=${2:-}; shift ;;
    --mode=*) mode=${1#--mode=} ;;
    --dflash2) dfl=yes ;;
    --no-dflash2) dfl=no ;;
    --service) service=1 ;;
    --no-serve) serve=0 ;;
    --version) VERSION=${2:-}; [ -n "$VERSION" ] || { echo "install-qwen4: --version needs a version (e.g. 0.13.1)" >&2; exit 1; }; shift ;;
    --version=*) VERSION=${1#--version=} ;;
    -h|--help)
      if [ -f "${BASH_SOURCE[0]:-}" ]; then sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'
      else echo "usage: install-qwen4.sh [--setup spark|cards|16gb] [--mode M] [--dflash2|--no-dflash2] [--service] [--version V] [--no-serve] (see the top of scripts/install-qwen4.sh)"; fi
      exit 0 ;;
    *) echo "install-qwen4: unknown argument '$1' (--help)" >&2; exit 1 ;;
  esac
  shift
done
VERSION=${VERSION#v}
case $mode in 1x128k|2x64k|4x32k) ;; *) echo "install-qwen4: --mode is 1x128k, 2x64k or 4x32k, not '$mode'" >&2; exit 1 ;; esac

n=0
step() { n=$((n + 1)); echo; echo "==> [$n/6] $*"; }
say() { echo "    $*"; }
die() { echo; echo "install-qwen4: ERROR: $*" >&2; exit 1; }
need_pkg() { die "$1 is missing. It needs a system package (the one step that needs sudo): sudo apt install -y $2, then run this again"; }
newer() { [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n 1)" = "$1" ]; }
# a yes / no question on the terminal, also under curl | bash (stdin is the script there); no terminal: $2
ask() {
  local a
  if [ -r /dev/tty ] && [ -w /dev/tty ] && { : < /dev/tty; } 2> /dev/null; then
    printf '    %s [y/N] ' "$1" > /dev/tty
    read -r a < /dev/tty || a=""
    case $a in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
  fi
  [ "$2" = yes ]
}

# ---------------------------------------------------------------------------------------------------- 1. checks
step "Checking this machine"
command -v nvidia-smi > /dev/null || die "nvidia-smi not found: the NVIDIA driver is missing"
for t in curl python3; do command -v $t > /dev/null || need_pkg "$t" "$t"; done
arch=$(uname -m)
gpus=$(nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null) \
  || die "nvidia-smi found no GPU"
[ -n "$gpus" ] || die "nvidia-smi found no GPU"
printf '%s\n' "$gpus" | while IFS=, read -r i nm cp mem drv; do say "GPU $i:$nm (compute capability${cp}, ${mem# } MiB), driver${drv}"; done
n_pro=$(printf '%s\n' "$gpus" | grep -c ', NVIDIA RTX PRO 4000 Blackwell,' || true)
n_16=$(printf '%s\n' "$gpus" | awk -F', ' '$3 == "12.0" && $4 + 0 <= 17408' | wc -l)
cap0=$(printf '%s\n' "$gpus" | head -n 1 | awk -F', ' '{ print $3 }')
if [ -z "$setup" ]; then
  if [ "$arch" = aarch64 ] && [ "$cap0" = 12.1 ]; then setup=spark
  elif [ "$arch" = x86_64 ] && [ "$n_pro" -ge 2 ]; then setup=cards
  elif [ "$arch" = x86_64 ] && [ "$n_16" -ge 1 ]; then setup=16gb
  else die "no tested setup found ($arch; GPUs above): Qwen4 runs on one DGX Spark, on two or more RTX PRO 4000 Blackwell cards, or on one 16 GB RTX 50 card with an x86_64 CPU. Other sm_120 cards may work with --setup cards (Q4_CARDS names them) or --setup 16gb: docs/qwen4.md"
  fi
  say "setup: $setup (detected; --setup picks another)"
else
  say "setup: $setup (--setup)"
fi
case $setup in
  spark) [ "$arch" = aarch64 ] || die "--setup spark needs a DGX Spark (aarch64); this machine is $arch"
         karch=sm_121a; launcher=tools/serve-q4.sh; target=q4-spark; min_gb=90 ;;
  cards) [ "$arch" = x86_64 ] || die "--setup cards is for x86_64 machines; this one is $arch"
         karch=sm_120a; launcher=tools/serve-q4-3x-rtxpro4000.sh; target=q4-cards; min_gb=32 ;;
  16gb)  [ "$arch" = x86_64 ] || die "--setup 16gb is for x86_64 machines; this one is $arch"
         grep -q -w avx2 /proc/cpuinfo || die "this CPU has no AVX2: the 16 GB setup computes the experts that miss the card on the CPU with AVX2"
         karch=sm_120a; launcher=tools/serve-q4-16gb-ram.sh; target=q4-16gb
         case $mode in 1x128k) min_gb=40 ;; 2x64k) min_gb=44 ;; 4x32k) min_gb=48 ;; esac
         command -v numactl > /dev/null || say "note: numactl is not installed (recommended: sudo apt install -y numactl; the launcher spreads host memory over the NUMA nodes with it)" ;;
  *) die "--setup is spark, cards or 16gb, not '$setup'" ;;
esac
port=${FERRITE_PORT:-8000}
running=0
if h=$(curl -sf -m 3 "http://127.0.0.1:$port/health" 2>/dev/null); then
  eng=$(printf '%s' "$h" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("engine", ""))' 2>/dev/null || true)
  case $eng in
    ferrite*|*q4*) running=1 ;;
    *) die "port $port is taken by another server (its /health says: $(printf '%s' "$h" | head -c 160)). Stop it, or pick another port with FERRITE_PORT" ;;
  esac
elif curl -s -m 3 -o /dev/null "http://127.0.0.1:$port/" 2>/dev/null; then
  die "port $port is taken by another program (it answers HTTP but is not Ferrite). Stop it, or pick another port with FERRITE_PORT"
fi
avail=$(awk '/MemAvailable/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
if [ $running = 1 ]; then
  say "a Ferrite server already answers on port $port"
elif [ $serve = 1 ] && [ "$avail" -lt "$min_gb" ]; then
  die "only $avail GB of memory is available; the $setup setup needs about $min_gb GB. Stop other GPU or memory-heavy jobs first"
else
  say "$avail GB of memory available (about $min_gb GB needed)"
fi

# ---------------------------------------------------------------------------------------------------- 2. Ferrite
step "Getting Ferrite"
latest() {
  local v
  v=$(curl -fsSL -m 20 -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null \
      | python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])' 2>/dev/null) \
    || v=$(curl -fsSI -m 20 "https://github.com/$REPO/releases/latest" 2>/dev/null | tr -d '\r' \
      | sed -n 's|^[Ll]ocation: .*/releases/tag/\(.*\)$|\1|p' | tail -n 1)
  [ -n "$v" ] && echo "${v#v}"
}
pinned=1
if [ -z "$VERSION" ]; then
  pinned=0
  VERSION=$(latest) || VERSION=""
  if [ -z "$VERSION" ]; then
    VERSION=$DEFAULT_VERSION
    say "could not ask GitHub for the latest release (network, or its API limit); installing $VERSION, the release this installer comes with"
  fi
fi
say "release $VERSION ($([ $pinned = 1 ] && echo "pinned by FERRITE_VERSION / --version" || echo "the latest published release"))"
fetch() {
  command -v git > /dev/null || need_pkg git git
  say "cloning $REPO_URL at tag v$VERSION into $1"
  git clone -q --branch "v$VERSION" "$REPO_URL" "$1" 2>/dev/null || die "git clone of $REPO_URL at v$VERSION failed (network, or no such release)"
}
installed_version() { [ -f "$1/Cargo.toml" ] && awk -F'"' '/^\[workspace.package\]/ { w = 1 } w && /^version/ { print $2; exit }' "$1/Cargo.toml"; }
root=""
if [ -f "${BASH_SOURCE[0]:-}" ]; then
  d=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  [ -f "$d/tools/serve-q4.sh" ] && [ -f "$d/Cargo.toml" ] && root=$d
fi
if [ -n "$root" ]; then
  say "using $root (Ferrite $(installed_version "$root"), the folder this script is in)"
else
  root=${FERRITE_HOME:-$HOME/ferrite}
  if [ -f "$root/Cargo.toml" ]; then
    have=$(installed_version "$root")
    if [ -n "$have" ] && newer "$VERSION" "$have"; then
      say "Ferrite $have is in $root; $VERSION is available: upgrading"
      [ $running = 0 ] || die "a Ferrite server is running on port $port. Stop it first ($root/scripts/ferritectl.sh stop, or systemctl --user stop ferrite-qwen4), then run this again"
      if [ -d "$root/.git" ]; then
        [ -z "$(git -C "$root" status --porcelain --untracked-files=no 2>/dev/null)" ] \
          || die "$root is a git checkout with local changes; not moving it to v$VERSION. Commit or stash them, then run this again"
        git -C "$root" fetch -q --tags || die "git fetch in $root failed (network?)"
        git -C "$root" checkout -q "v$VERSION" || die "no tag v$VERSION in $root's remote"
        say "checked out v$VERSION in $root (it is rebuilt below)"
      else
        die "$root holds Ferrite $have but is not a git checkout; move it away (or set FERRITE_HOME) and run this again"
      fi
    else
      say "using Ferrite ${have:-?} already in $root"
    fi
    [ -f "$root/tools/serve-q4.sh" ] || die "$root has no Qwen4 launchers (Ferrite ${have:-?} is older than 0.12.0): upgrade it (--version) or set FERRITE_HOME"
  elif [ -e "$root" ] && [ -n "$(ls -A "$root" 2> /dev/null)" ]; then
    die "$root exists and is not a Ferrite folder; move it away or set FERRITE_HOME"
  else
    fetch "$root"
  fi
fi
cd "$root"
bin=$root/target-q4/release/fe-server
say "building the Qwen4 engine from source for $karch (the first build takes several minutes; later runs only check it)"
command -v cc > /dev/null || need_pkg "a C compiler / linker (cc)" build-essential
if ! command -v rustup > /dev/null && [ ! -x "$HOME/.cargo/bin/rustup" ]; then
  say "installing rustup (Rust's installer) with a stable toolchain into ~/.cargo and ~/.rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path -q || die "the rustup installer failed (network?)"
  say "(rustup did not touch your shell profile; to use cargo yourself later: . \"\$HOME/.cargo/env\")"
fi
# shellcheck source=/dev/null
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
export FE_KARCH=$karch
say "the toolchains (scripts/check-deps.sh --build --install --features q4)"
scripts/check-deps.sh --build --install --features q4 | sed 's/^/    /' || die "the build toolchain is not complete (see above)"
mkdir -p "$root/logs"
say "cargo build --release -p fe-server --features q4 (FE_KARCH=$karch, CARGO_TARGET_DIR=target-q4; log logs/build-q4.log)"
if ! CARGO_TARGET_DIR=$root/target-q4 cargo build --release -p fe-server --features q4 > "$root/logs/build-q4.log" 2>&1; then
  tail -n 30 "$root/logs/build-q4.log" | sed 's/^/    | /'
  die "the build failed (the end of $root/logs/build-q4.log is above)"
fi
"$bin" --version 2>/dev/null | grep -q ' q4' || die "$bin does not have the Qwen4 engine"
say "built: $("$bin" --version)"

# ---------------------------------------------------------------------------------------------------- 3. hf
step "The Hugging Face CLI"
hf=$HOME/.venvs/hf/bin/hf
if [ -x "$hf" ]; then
  say "already in ~/.venvs/hf"
else
  say "python3 -m venv ~/.venvs/hf && ~/.venvs/hf/bin/pip install -U huggingface_hub"
  python3 -m venv "$HOME/.venvs/hf" > /dev/null 2>&1 || need_pkg "python3-venv" python3-venv
  "$HOME/.venvs/hf/bin/pip" install -q -U huggingface_hub || die "pip install huggingface_hub failed (network?)"
  say "installed: hf"
fi

# ---------------------------------------------------------------------------------------------------- 4. model
export FERRITE_MODELS=${FERRITE_MODELS:-/var/tmp/models}
dir=$FERRITE_MODELS/Qwen4-35B-A3B-NVFP4
ddir=$FERRITE_MODELS/Qwen4-35B-A3B-Dflash2
step "The model in $FERRITE_MODELS"
mkdir -p "$FERRITE_MODELS" || die "cannot create $FERRITE_MODELS (FERRITE_MODELS picks another folder)"
ok_ckpt() {
  local f
  for f in config.json tiktoken.model tokenizer_config.json tokenizer-compat/tokenizer.json model.safetensors.index.json; do
    [ -f "$dir/$f" ] || return 1
  done
  python3 - "$dir" <<'PY' || return 1
import json, os, sys
d = sys.argv[1]
for f in set(json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].values()):
    if not os.path.getsize(os.path.join(d, f)):
        sys.exit(1)
PY
}
if ok_ckpt 2> /dev/null && [ "$(cat "$dir/.ferrite-revision" 2>/dev/null)" = "$CKPT_REV" ]; then
  say "$CKPT is there (revision ${CKPT_REV:0:8})"
else
  free=$(df -Pk "$FERRITE_MODELS" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
  have=$(du -sk "$dir" 2>/dev/null | awk '{ printf "%d", $1 / 1048576 }' || true); have=${have:-0}
  [ $((free + have)) -ge 50 ] || die "$FERRITE_MODELS has $free GB free; the checkpoint needs about 47 GB (FERRITE_MODELS picks another disk)"
  say "downloading $CKPT at revision ${CKPT_REV:0:8} (about 47 GB; a rerun continues where it stopped)"
  "$hf" download "$CKPT" --revision "$CKPT_REV" --local-dir "$dir" > /dev/null || die "the download failed (see above); run this again to continue"
  ok_ckpt || die "the checkpoint in $dir is not complete after the download; run this again"
  echo "$CKPT_REV" > "$dir/.ferrite-revision"
  say "done: $(du -sh "$dir" | cut -f1) in $dir"
fi
if [ -f "$ddir/model.safetensors" ] && [ -f "$ddir/config.json" ]; then
  say "the DFlash2 drafter is there ($ddir)"
elif [ $dfl = no ]; then
  say "the DFlash2 drafter: not downloaded (--no-dflash2)"
else
  echo
  say "Optional: the DFlash2 drafter ($DRAFT, about 0.75 GB) makes replies much faster (code about 2.7x"
  say "on a short prompt). Its licence is unstated, so Ferrite does not download it for you unless you"
  say "say so: read https://huggingface.co/$DRAFT first. Without it the Spark and the cards draft with the"
  say "model's own MTP block, and one 16 GB card serves without drafting (about half the speed)."
  if [ $dfl = yes ] || ask "Download the DFlash2 drafter? (you accept its terms)" no; then
    say "downloading $DRAFT at revision ${DRAFT_REV:0:8}"
    "$hf" download "$DRAFT" --revision "$DRAFT_REV" --local-dir "$ddir" > /dev/null || die "the drafter download failed; run this again, or use --no-dflash2"
  else
    say "not downloaded (run this again with --dflash2 to add it later)"
  fi
fi
if [ $serve = 0 ]; then
  echo; echo "install-qwen4: done (--no-serve). Start the server with: cd $root && FERRITE_BIN=$bin FERRITE_MODELS=$FERRITE_MODELS scripts/ferritectl.sh start $target"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------- 5. server
step "The server on port $port"
envs=(FERRITE_BIN="$bin" FERRITE_MODELS="$FERRITE_MODELS" FERRITE_PORT="$port")
if [ "$setup" = 16gb ]; then envs+=(Q4_MODE="$mode"); fi
for v in FERRITE_HOST FERRITE_MODEL_ID FERRITE_CTX Q4_CARD Q4_CARDS Q4_LANES Q4_DRAFT; do
  if [ -n "${!v:-}" ]; then envs+=("$v=${!v}"); fi
done
if [ $running = 1 ]; then
  say "already running"
elif [ $service = 1 ]; then
  command -v systemctl > /dev/null || die "systemctl not found: run without --service"
  unit=$HOME/.config/systemd/user/ferrite-qwen4.service
  mkdir -p "$(dirname "$unit")"
  {
    echo "[Unit]"
    echo "Description=Ferrite: Qwen4-35B-A3B ($setup) on port $port"
    echo "After=network-online.target"
    echo
    echo "[Service]"
    echo "WorkingDirectory=$root"
    for e in "${envs[@]}"; do echo "Environment=\"$e\""; done
    echo "ExecStart=$root/$launcher"
    echo "Restart=on-failure"
    echo "RestartSec=10"
    echo "TimeoutStopSec=90"
    echo
    echo "[Install]"
    echo "WantedBy=default.target"
  } > "$unit"
  say "wrote $unit"
  systemctl --user daemon-reload && systemctl --user enable --now ferrite-qwen4.service \
    || die "systemctl --user could not start it (journalctl --user -u ferrite-qwen4)"
  t0=$SECONDS
  until curl -sf -m 3 "http://127.0.0.1:$port/health" | grep -q '"status"'; do
    systemctl --user is-active -q ferrite-qwen4.service || { journalctl --user -u ferrite-qwen4 -n 15 --no-pager | sed 's/^/    | /'; die "the service stopped while starting (journal above)"; }
    [ $((SECONDS - t0)) -lt 900 ] || die "no answer on port $port after 15 minutes (journalctl --user -u ferrite-qwen4)"
    sleep 5
  done
  say "ready after $((SECONDS - t0)) s"
  if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != yes ]; then
    say "note: user services stop when you log out and do not start at boot until lingering is on:"
    say "      sudo loginctl enable-linger $USER"
  fi
else
  say "scripts/ferritectl.sh start $target  (in the background; log: $root/logs/server-$port.log)"
  env "${envs[@]}" scripts/ferritectl.sh start "$target" 2>&1 | sed 's/^/    /' || die "the server did not start (see above)"
fi

# ---------------------------------------------------------------------------------------------------- 6. test
step "A test request"
body='{"model": "'$MODEL_ID'", "messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 16,
       "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
reply=$(curl -s -m 180 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body") \
  || die "no answer from http://127.0.0.1:$port/v1/chat/completions"
text=$(printf '%s' "$reply" | python3 -c 'import json, sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip())' 2>/dev/null) \
  || die "unexpected answer: $(printf '%s' "$reply" | head -c 300)"
[ -n "$text" ] || die "the server answered with an empty reply: $(printf '%s' "$reply" | head -c 300)"
say "the model answered: $text"
host=${FERRITE_HOST:-0.0.0.0}
stop=$([ $service = 1 ] && echo "systemctl --user stop ferrite-qwen4" || echo "$root/scripts/ferritectl.sh stop")
echo
if [ "$host" = 0.0.0.0 ]; then
  echo "OK: Qwen4-35B-A3B is serving http://$(hostname -s):$port/v1 (model id '$MODEL_ID'), and http://127.0.0.1:$port/v1 on this machine"
  echo "    It listens on every interface with no API key: use it on a trusted network or firewall port $port (FERRITE_HOST=127.0.0.1 keeps it local)."
else
  echo "OK: Qwen4-35B-A3B is serving http://$host:$port/v1 (model id '$MODEL_ID')"
fi
echo "    setup: $setup$([ "$setup" = 16gb ] && echo " ($mode)")    stop: $stop    docs: $root/docs/qwen4.md"
