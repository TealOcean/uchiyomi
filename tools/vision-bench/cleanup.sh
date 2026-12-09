#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 1 || ($# -eq 1 && "$1" != --yes) ]]; then
  echo 'usage: cleanup.sh [--yes]' >&2
  exit 2
fi
: "${VISION_BENCH_ROOT:?VISION_BENCH_ROOT is required}"
# Resolve symlinks before matching process command lines or deleting anything.
if [[ -d "$VISION_BENCH_ROOT" ]]; then
  VISION_BENCH_ROOT=$(cd -P -- "$VISION_BENCH_ROOT" && pwd -P)
fi
export VISION_BENCH_ROOT
kit=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 -B "$kit/vbench/cleanup.py" "$@"
