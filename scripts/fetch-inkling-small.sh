#!/usr/bin/env bash
# Download and verify the Inkling-2-Small files Ferrite serves on two DGX Sparks (docs/inkling-2-small.md):
#
#   scripts/fetch-inkling-small.sh [--verify-only] [--pack-only | --serve-only] [--dir DIR] [--serve-dir DIR]
#
# Run it on both nodes (the pack has to be on each, at the same path); node A, which runs the server, also needs the
# serve files (the default does both).
#
# The pack, into --dir: Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark (Apache-2.0), pinned to revision
# 70442b516538ea1911cded1c796e876ff41334d5, the one Ferrite was tested with: the EXL3 experts (1.5 to 4 bits, one
# width per expert), attention, head, the other weights, the draft head and the vision tower (~199 GB, 132 files).
# Every file is checked against the pack's own SHA256SUMS, whose sha256 is pinned below.
#
# The serve files, into --serve-dir: chat_template.jinja, tokenizer.json, tokenizer_config.json and
# generation_config.json of thinkingmachines/Inkling-2-Small (Apache-2.0) at revision
# 885d78bfca61a7e9a498e33cfa7ad35850533b8c, checked against the sizes and sha256 below. The server renders and
# tokenizes with these; the pack ships an older chat template, which is not used.
#
# Downloads go through the Hugging Face CLI (`hf`) when it is installed, else through curl in INKS_FETCH_PARTS
# parallel ranges; both resume where they stopped and retry with a growing pause. A complete file whose sha256 differs
# is moved aside (NAME.bad) and fetched again.
# Options:
#   --dir DIR        the pack [$FERRITE_MODELS/Inkling-2-Small-E255, FERRITE_MODELS default /var/tmp/models]
#   --serve-dir DIR  the serve files [the folder `serve` next to the pack, which tools/serve-inks-tp2.sh reads]
#   --pack-only      only the pack (node B)
#   --serve-only     only the serve files
#   --verify-only    only check what is there
#   -h, --help       this text
# Environment:
#   HF_TOKEN           sent to Hugging Face when set (the repositories need none)
#   INKS_FETCH         hf | curl: force one downloader [hf when the `hf` (or `huggingface-cli`) command exists]
#   INKS_FETCH_PARTS   parallel ranges per file with curl [8]
#   INKS_FETCH_TRIES   attempts per range (or per hf download) before giving up [10]
# Needs curl, sha256sum and python3 (standard library only). Space: ~199 GB.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../tools/site.sh
. "$here/../tools/site.sh"
dir=$FERRITE_MODELS/Inkling-2-Small-E255
sdir=
mode=fetch
what=both
die() { echo "fetch-inkling-small: $*" >&2; exit 1; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case $1 in
    --dir) [ $# -ge 2 ] || die "--dir needs a folder"; dir=$2; shift ;;
    --serve-dir) [ $# -ge 2 ] || die "--serve-dir needs a folder"; sdir=$2; shift ;;
    --pack-only) what=pack ;;
    --serve-only) what=serve ;;
    --verify-only) mode=verify ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
  shift
done
[ -n "$sdir" ] || sdir=$(dirname "$dir")/serve
for c in curl sha256sum python3; do command -v $c >/dev/null || die "$c is not installed"; done

HF=https://huggingface.co
PACK_REPO=Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark
PACK_REV=70442b516538ea1911cded1c796e876ff41334d5
PACK_SUMS_SHA=5958a93370579a79585a13122847656a84cbba97fe015570bc73041ba002e58d
SRC="thinkingmachines/Inkling-2-Small 885d78bfca61a7e9a498e33cfa7ad35850533b8c"
# repo revision path-in-repo local-name bytes sha256
serve_files=(
  "$SRC chat_template.jinja chat_template.jinja 6868 53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
  "$SRC tokenizer.json tokenizer.json 26178678 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
  "$SRC tokenizer_config.json tokenizer_config.json 13235 bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636"
  "$SRC generation_config.json generation_config.json 55 16943d85e6306546d8b0844a67f9f198e6a157b8310374c1bdfe1b39a2d73e79"
)

auth=()
[ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
bad=0
tries=${INKS_FETCH_TRIES:-10}
parts=${INKS_FETCH_PARTS:-8}
case $tries$parts in *[!0-9]*) die "INKS_FETCH_TRIES / INKS_FETCH_PARTS must be numbers" ;; esac
[ "$parts" -ge 1 ] || parts=1
fetcher=${INKS_FETCH:-}
hfcli=
if command -v hf >/dev/null; then hfcli=hf; elif command -v huggingface-cli >/dev/null; then hfcli=huggingface-cli; fi
[ -z "$fetcher" ] && { [ -n "$hfcli" ] && fetcher=hf || fetcher=curl; }
case $fetcher in
  hf) [ -n "$hfcli" ] || die "INKS_FETCH=hf but neither hf nor huggingface-cli is installed" ;;
  curl) ;;
  *) die "INKS_FETCH=$fetcher: hf or curl" ;;
esac
pause() { local s=$((5 * 2 ** ($1 - 1))); [ $s -gt 120 ] && s=120; echo "  (attempt $1 failed, retrying in ${s}s)" >&2; sleep $s; }
size() { stat -c %s "$1" 2>/dev/null || echo 0; }
# one byte range [a, b] of url into part file f, appended from where it stopped, with retries
fetch_range() {  # url a b f
  local url=$1 a=$2 b=$3 f=$4 n=$(($3 - $2 + 1)) i have
  for i in $(seq 1 "$tries"); do
    have=$(size "$f")
    [ "$have" -ge "$n" ] && return 0
    curl -fsSL --http1.1 --connect-timeout 30 --speed-limit 100000 --speed-time 60 "${auth[@]}" \
      -r "$((a + have))-$b" "$url" >> "$f" && [ "$(size "$f")" -ge "$n" ] && return 0
    [ "$(size "$f")" -gt "$n" ] && { echo "  range $a-$b: server sent more than asked, starting it over" >&2; : > "$f"; }
    [ "$i" -lt "$tries" ] && pause "$i"
  done
  return 1
}
# curl: the file in $parts ranges at once (one range for small files), then joined
fetch_curl() {  # url out bytes
  local url=$1 out=$2 bytes=$3 np=$parts k a b step ok=1 pids=() pf=() alive p got
  [ "$bytes" -lt $((256 << 20)) ] && np=1
  if [ -f "$out.part" ] && [ ! -f "$out.part.0" ]; then np=1; mv "$out.part" "$out.part.0"; fi
  if [ -f "$out.part.0" ]; then np=0; while [ -f "$out.part.$np" ]; do np=$((np + 1)); done; fi
  step=$(((bytes + np - 1) / np))
  for k in $(seq 0 $((np - 1))); do
    a=$((k * step)); b=$(((k + 1) * step - 1)); [ $b -ge "$bytes" ] && b=$((bytes - 1))
    pf+=("$out.part.$k")
    fetch_range "$url" $a $b "$out.part.$k" & pids+=($!)
  done
  while [ $np -gt 1 ]; do
    alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ $alive = 1 ] || break
    sleep 15
    got=0; for p in "${pf[@]}"; do got=$((got + $(size "$p"))); done
    printf "  %s: %d of %d MB\n" "$(basename "$out")" $((got / 1000000)) $((bytes / 1000000))
  done
  for p in "${pids[@]}"; do wait "$p" || ok=0; done
  [ $ok = 1 ] || return 1
  cat "${pf[@]}" > "$out.joined" && mv "$out.joined" "$out" && rm -f "${pf[@]}"
}
# hf CLI: into a staging folder next to the file (it resumes there), then moved into place
fetch_hf() {  # repo rev path out
  local i stage
  stage=$(dirname "$4")/.hf-download
  for i in $(seq 1 "$tries"); do
    if $hfcli download "$1" "$3" --revision "$2" --local-dir "$stage" >/dev/null; then
      mv "$stage/$3" "$4" && return 0
    fi
    [ "$i" -lt "$tries" ] && pause "$i"
  done
  return 1
}
fetch() {  # repo rev path out bytes
  echo "download $(basename "$4") ($(($5 / 1000000)) MB) from $1 (with $fetcher)"
  if [ $fetcher = hf ]; then fetch_hf "$1" "$2" "$3" "$4"; else fetch_curl "$HF/$1/resolve/$2/$3" "$4" "$5"; fi \
    || die "download of $(basename "$4") failed after $tries attempts (rerun to resume)"
}
check() {  # file bytes sha
  local f=$1 n
  n=$(basename "$f")
  [ -f "$f" ] || { echo "missing  $n"; return 1; }
  [ "$(stat -c %s "$f")" = "$2" ] || { echo "SIZE     $n: $(stat -c %s "$f") bytes, expected $2"; return 1; }
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$3" ] || { echo "SHA256   $n differs"; return 2; }
  echo "ok       $n"
}
# one file: download unless it is there at its size, check, and fetch a right-size wrong-content file again
one() {  # repo rev path out bytes sha
  local repo=$1 rev=$2 path=$3 out=$4 bytes=$5 sha=$6 rc
  if [ $mode = fetch ] && ! { [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$bytes" ]; }; then
    [ -f "$out" ] && mv "$out" "$out.bad"  # a wrong-size file: not resumable, set aside
    fetch "$repo" "$rev" "$path" "$out" "$bytes"
  fi
  rc=0; check "$out" "$bytes" "$sha" || rc=$?
  if [ $rc = 2 ] && [ $mode = fetch ]; then
    echo "         moving it to $(basename "$out").bad and downloading it again"
    mv -f "$out" "$out.bad"
    fetch "$repo" "$rev" "$path" "$out" "$bytes"
    rc=0; check "$out" "$bytes" "$sha" || rc=$?
    [ $rc = 0 ] && rm -f "$out.bad"
  elif [ $rc = 2 ]; then
    echo "         run without --verify-only to download it again"
  fi
  [ $rc = 0 ] || bad=1
  return 0
}

if [ $what != serve ]; then
  mkdir -p "$dir"
  # the pack's file list and sizes at the pinned revision, and its own checksums (pinned)
  list=$dir/.inks-fetch-list
  if [ $mode = fetch ] || [ ! -s "$dir/SHA256SUMS" ]; then
    curl -fsSL --retry 5 "${auth[@]}" "$HF/$PACK_REPO/resolve/$PACK_REV/SHA256SUMS" -o "$dir/SHA256SUMS.new" ||
      die "could not download SHA256SUMS of $PACK_REPO"
    mv "$dir/SHA256SUMS.new" "$dir/SHA256SUMS"
  fi
  [ "$(sha256sum "$dir/SHA256SUMS" | cut -d' ' -f1)" = "$PACK_SUMS_SHA" ] || die "SHA256SUMS of the pack differs from the pinned one"
  curl -fsSL --retry 5 "${auth[@]}" "$HF/api/models/$PACK_REPO/tree/$PACK_REV?recursive=1" -o "$list.json" ||
    die "could not list $PACK_REPO at $PACK_REV"
  # name bytes sha256, for every file SHA256SUMS lists
  python3 -I - "$list.json" "$dir/SHA256SUMS" > "$list" <<'PY'
import json, sys
size = {x["path"]: x["size"] for x in json.load(open(sys.argv[1])) if x.get("type") == "file"}
for line in open(sys.argv[2]):
    if not line.strip():
        continue
    sha, name = line.split(None, 1)
    name = name.strip().lstrip("*")
    if name not in size:
        sys.exit(f"{name}: in SHA256SUMS but not in the repository listing")
    print(name, size[name], sha)
PY
  n=$(wc -l < "$list")
  echo "pack: $n files, $(awk '{s += $2} END {printf "%.1f", s / 1e9}' "$list") GB, into $dir"
  while read -r name bytes sha; do
    one "$PACK_REPO" "$PACK_REV" "$name" "$dir/$name" "$bytes" "$sha"
  done < "$list"
  rm -rf "$dir/.hf-download" "$list" "$list.json"
fi
if [ $what != pack ]; then
  mkdir -p "$sdir"
  echo "serve files into $sdir"
  for line in "${serve_files[@]}"; do
    read -r repo rev path name bytes sha <<<"$line"
    one "$repo" "$rev" "$path" "$sdir/$name" "$bytes" "$sha"
  done
  rm -rf "$sdir/.hf-download"
fi

[ $bad = 0 ] || die "some files are missing or differ (see above)"
case $what in pack) echo "Inkling-2-Small pack ready in $dir" ;; serve) echo "Inkling-2-Small serve files ready in $sdir" ;; *) echo "Inkling-2-Small files ready: pack $dir, serve files $sdir" ;; esac
echo "start it on node A with: INKS_DIR=$dir FERRITE_PEER=<node B> tools/serve-inks-tp2.sh"
