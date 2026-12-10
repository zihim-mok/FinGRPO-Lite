#!/usr/bin/env bash
set -euo pipefail
# Select the persistent mount explicitly; never guess the provider's mount path.
: "${FIN_DATA_ROOT:?Set FIN_DATA_ROOT to the verified persistent data-disk mount, e.g. export FIN_DATA_ROOT=/path/from/lsblk}"
root="$(realpath -m "$FIN_DATA_ROOT")"
mount="$(findmnt -n -o TARGET -T "$root")"
if [[ "$mount" == / ]]; then
  echo "Refusing to store model/cache/venv on the system disk: $root" >&2
  exit 1
fi
mkdir -p "$root"/{hf,finqa,venv,training,cache}
export HF_HOME="$root/hf"
export HF_DATASETS_CACHE="$root/cache/datasets"
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/cache"
python -m venv --system-site-packages "$root/venv"
"$root/venv/bin/python" -m pip install -r requirements.txt
"$root/venv/bin/python" -m pip freeze > "$root/training/installed_packages.txt"
"$root/venv/bin/python" - <<'PY'
import torch
print('torch:', torch.__version__, 'CUDA build:', torch.version.cuda,
      'CUDA available:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported())
PY
printf 'Set FIN_DATA_ROOT=%s and source %s/venv/bin/activate in each new shell.\n' "$root" "$root"
