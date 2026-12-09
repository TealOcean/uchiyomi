#!/usr/bin/env bash
# Undo install.sh. Dry run by default; --yes acts. See vhelper/uninstall.py for what it removes and checks.
#
#   uninstall.sh [--root DIR] [--yes] [--python PYTHON]
#
# --root defaults to ~/Library/Application Support/uchiyomi-vision. The uninstaller runs from this checkout with a
# plain Python 3 (default `python3`), never from the environment it removes. launchctl comes from $LAUNCHCTL or PATH.
set -euo pipefail

here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=python3
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      [[ $# -ge 2 ]] || { echo 'uninstall: --python needs a value' >&2; exit 2; }
      python=$2
      shift 2
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

exec "$python" -I -B "$here/vhelper/uninstall.py" ${args[@]+"${args[@]}"}
