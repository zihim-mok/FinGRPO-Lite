#!/usr/bin/env bash
set -euo pipefail
: "${FIN_DATA_ROOT:?Set FIN_DATA_ROOT to the verified persistent data-disk mount}"
root="$(realpath -m "$FIN_DATA_ROOT")"
[[ "$(findmnt -n -o TARGET -T "$root")" != / ]] || { echo 'Refusing system disk' >&2; exit 1; }
dest="$root/finqa/raw"
mkdir -p "$dest"
# Pin an official upstream snapshot; train/dev/test are the public labeled splits.
revision=0f16e2867befa6840783e58be38c9efb9229d742
for split in train dev test; do
  curl --fail --location --retry 2 --connect-timeout 15 --max-time 600 \
    "https://raw.githubusercontent.com/czyssrs/FinQA/$revision/dataset/$split.json" \
    --output "$dest/$split.json.tmp"
  python -m json.tool "$dest/$split.json.tmp" >/dev/null
  mv "$dest/$split.json.tmp" "$dest/$split.json"
done
printf 'Official FinQA snapshot %s saved to %s\n' "$revision" "$dest"
