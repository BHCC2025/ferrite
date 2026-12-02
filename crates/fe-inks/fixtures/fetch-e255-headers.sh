#!/bin/bash
# Fetch the E255 pack's small files and every safetensors header (HTTP range reads, no weights) into $1
# (default: this folder, crates/fe-inks/fixtures, git-ignored): the fixtures of tests/e255.rs (INKS_E255_HEADERS=$1/e255).
set -euo pipefail
F=${1:-$(cd "$(dirname "$0")" && pwd)}
REPO=Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark
REV=70442b516538ea1911cded1c796e876ff41334d5
E=https://huggingface.co/$REPO/resolve/$REV
mkdir -p "$F/e255/headers"
curl -sfL "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=1" -o "$F/e255-tree.json"
for f in config.json quantization_details.json bits-2.55-measured.json expert_load.json model.safetensors.index.json; do
  curl -sfL "$E/$f" -o "$F/e255/$f"
done
python3 -I -c "import json,sys;[print(x[\"path\"]) for x in json.load(open(sys.argv[1])) if x[\"path\"].endswith(\".safetensors\")]" "$F/e255-tree.json" > "$F/e255/st-files.txt"
while read -r name; do
  out="$F/e255/headers/$name.json"
  [ -s "$out" ] && continue
  n=$(curl -sfL -r 0-7 "$E/$name" | python3 -I -c "import struct,sys;print(struct.unpack(\"<Q\",sys.stdin.buffer.read(8))[0])")
  [ "$n" -lt 100000000 ] || { echo "header of $name: $n bytes" >&2; exit 1; }
  curl -sfL -r 8-$((8 + n - 1)) "$E/$name" -o "$out.tmp"
  [ "$(stat -c %s "$out.tmp")" = "$n" ] || { echo "short header $name" >&2; exit 1; }
  mv "$out.tmp" "$out"
done < "$F/e255/st-files.txt"
echo "$(ls "$F/e255/headers" | wc -l) headers in $F/e255/headers"
