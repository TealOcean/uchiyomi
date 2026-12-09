#!/usr/bin/env bash
set -euo pipefail
: "${VISION_BENCH_ROOT:?VISION_BENCH_ROOT is required}"
if [[ $# -eq 0 || ! "$1" =~ ^[a-z][a-z0-9_]*$ ]]; then
  echo 'usage: bench.sh <module> [args]' >&2
  exit 2
fi
kit=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
VISION_BENCH_ROOT=$(python3 -B -c '
import os, pathlib
p = pathlib.Path(os.environ["VISION_BENCH_ROOT"]).expanduser().resolve()
if p == pathlib.Path(p.anchor) or p == pathlib.Path.home().resolve():
    raise ValueError("VISION_BENCH_ROOT must be a dedicated directory")
p.mkdir(parents=True, exist_ok=True)
marker = p / ".vision-bench-root"
if marker.is_symlink() or (not marker.is_file() and any(p.iterdir())):
    raise ValueError("VISION_BENCH_ROOT must have a regular .vision-bench-root marker or be empty")
if not marker.is_file():
    marker.touch(exist_ok=False)
print(p)
')
export VISION_BENCH_ROOT
VISION_BENCH_ROOT=$(cd -P -- "$VISION_BENCH_ROOT" && pwd -P)
export VISION_BENCH_ROOT
export UV_PROJECT_ENVIRONMENT="$VISION_BENCH_ROOT/venv"
export UV_CACHE_DIR="$VISION_BENCH_ROOT/uv-cache"
export HF_HOME="$VISION_BENCH_ROOT/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TORCH_HOME="$VISION_BENCH_ROOT/torch"
export TMPDIR="$VISION_BENCH_ROOT/tmp"
export RAY_TMPDIR="/tmp/vbench-ray-$(python3 -B -c 'import os; print(os.getuid())')"
export RAY_USAGE_STATS_ENABLED=0
export RAY_AUTH_MODE=disabled
export RAY_USAGE_STATS_CONFIG_PATH="$RAY_TMPDIR/usage-config.json"
export XDG_CACHE_HOME="$VISION_BENCH_ROOT/cache"
export PYTHONDONTWRITEBYTECODE=1
# Refuse automatic interpreter installation outside the kit root.
export UV_PYTHON_INSTALL_DIR="$VISION_BENCH_ROOT/python"
export PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p -- "$UV_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$XDG_CACHE_HOME"
created_ray=0
if [[ ! -e "$HOME/.ray" && ! -L "$HOME/.ray" ]]; then
  created_ray=1
  touch "$VISION_BENCH_ROOT/.ray-created"
fi
restore_ray() {
  local status=$?
  trap - EXIT
  if [[ "$created_ray" == 1 ]]; then
    if ! python3 -B -c 'import pathlib, shutil; p = pathlib.Path.home()/".ray"; p.unlink() if p.is_symlink() else shutil.rmtree(p) if p.exists() else None'; then
      echo 'failed to restore .ray; cleanup marker retained' >&2
      exit 1
    fi
    rm -f -- "$VISION_BENCH_ROOT/.ray-created"
  fi
  exit "$status"
}
trap restore_ray EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
module=$1
shift
# Fetch is the explicit controller-only network command. All inference is offline.
if [[ "$module" == fetch ]]; then
  export HF_HUB_OFFLINE=0
fi
uv run --project "$kit" python -B -m "vbench.$module" "$@"
