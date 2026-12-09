#!/usr/bin/env bash
# Install the page-vision helper for this user: a root folder, two login agents and a log folder, every path listed
# in <root>/install-manifest.txt so uninstall.sh can remove exactly what was made.
#
#   install.sh --host H --port P [--root DIR] [--label L] [--menu-label M] [--weights-from DIR]
#              [--uv UV] [--python PYTHON]
#
#   --root          install root; must not exist (default ~/Library/Application Support/uchiyomi-vision)
#   --label         front end's launchd label (default uchiyomi-vision); logs go to ~/Library/Logs/<label>/
#   --menu-label    menu bar app's launchd label (default uchiyomi-vision-menu)
#   --host, --port  the one address the front end listens on; wildcards (0.0.0.0, ::, ::ffff:0.0.0.0) and empty are refused
#   --weights-from  a kept kit models folder (<pin>/<file>); the needed files are copied and hash-checked against
#                   the kit's pins.toml. Without it, the kit's pinned fetch downloads them (needs the network).
#   --uv            uv command (default uv); --python is the interpreter request passed to uv (default 3.14)
#
# The key is VISION_KEY from the environment when set, else a new one; it is printed once, here, and kept only in
# <root>/helper.env (mode 0600). launchctl comes from $LAUNCHCTL or PATH.
set -euo pipefail
umask 077

die() {
  echo "install: $*" >&2
  exit 2
}

here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
tools=$(cd -P -- "$here/.." && pwd -P)

root="$HOME/Library/Application Support/uchiyomi-vision"
label=uchiyomi-vision
menu_label=uchiyomi-vision-menu
host=
port=
weights_from=
uv=uv
python=3.14
have_host=0

while [[ $# -gt 0 ]]; do
  [[ $# -ge 2 ]] || die "$1 needs a value"
  case "$1" in
    --root) root=$2 ;;
    --label) label=$2 ;;
    --menu-label) menu_label=$2 ;;
    --host) host=$2; have_host=1 ;;
    --port) port=$2 ;;
    --weights-from) weights_from=$2 ;;
    --uv) uv=$2 ;;
    --python) python=$2 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift 2
done

# Every check before anything is created.
label_re='^[A-Za-z0-9][A-Za-z0-9._-]*$'
[[ "$label" =~ $label_re ]] || die "--label must be letters, digits, dot, dash or underscore"
[[ "$menu_label" =~ $label_re ]] || die "--menu-label must be letters, digits, dot, dash or underscore"
[[ "$label" != "$menu_label" ]] || die "--label and --menu-label must differ"
[[ $have_host == 1 ]] || die "--host is required"
case "$host" in
  '' | 0.0.0.0 | :: | '[::]' | '*') die "--host must be one address, not empty or a wildcard" ;;
esac
[[ "$host" =~ ^[A-Za-z0-9.:%_-]+$ ]] || die "--host must be an address or host name"
# Other spellings of a wildcard: 0::0, ::ffff:0.0.0.0 (IPv4-mapped), 0.0 and the like. Once one "ffff" is taken out,
# an address made only of 0, dots and colons is refused. This errs toward refusing: it also refuses ::ffff itself,
# which is no address anyone would listen on.
unmapped=$(printf '%s' "$host" | tr 'A-F' 'a-f')
unmapped=${unmapped/ffff/}
[[ ! "$unmapped" =~ ^[0.:]*$ ]] || die "--host must be one address, not empty or a wildcard"
if ! [[ "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  die "--port must be 1 to 65535"
fi
port=$((10#$port))
[[ "$root" == /* ]] || die "--root must be an absolute path"
[[ "$root" != *$'\n'* ]] || die "--root must not contain a newline"
name=$(basename -- "$root")
[[ "$name" != . && "$name" != .. && "$name" != / ]] || die "--root must name a new folder"
parent=$(dirname -- "$root")
[[ -d "$parent" ]] || die "the folder that holds --root must exist"
parent=$(cd -P -- "$parent" && pwd -P)
root="${parent%/}/$name"
home=$(cd -P -- "$HOME" && pwd -P)
[[ "$root" != "$home" ]] || die "--root must not be HOME"
# macOS socket paths hold at most 103 bytes (vbench.helper.prepare_socket refuses longer, and the front end would
# crash-loop under launchd): both sockets, as the front end builds them from this resolved root, must fit.
for sock in control.sock worker.sock; do
  bytes=$(printf '%s' "$root/run/$sock" | wc -c)
  (( bytes <= 103 )) || die "$root/run/$sock would be $((bytes)) bytes; macOS allows 103. Choose a shorter --root"
done
[[ ! -e "$root" && ! -L "$root" ]] || die "$root already exists; uninstall first or pick another root"
manifest="$root/install-manifest.txt"
agents="$home/Library/LaunchAgents"
logs="$home/Library/Logs/$label"
for path in "$agents/$label.plist" "$agents/$menu_label.plist" "$logs"; do
  [[ ! -e "$path" && ! -L "$path" ]] || die "$path already exists; uninstall first or pick other labels"
done
if [[ -n "$weights_from" ]]; then
  [[ -d "$weights_from" ]] || die "--weights-from must be a folder"
  weights_from=$(cd -P -- "$weights_from" && pwd -P)
fi
command -v -- "$uv" >/dev/null || die "uv not found: $uv"
launchctl=${LAUNCHCTL:-launchctl}
uid=$(id -u)
# A label still disabled (a Stop never undone) would make bootstrap fail once everything is made. Same match as
# uninstall.py's _disabled: `"<label>" => disabled` (or `=> true` on older macOS).
disabled=$("$launchctl" print-disabled "gui/$uid") || die "launchctl print-disabled gui/$uid failed"
for each in "$label" "$menu_label"; do
  pattern="\"${each//./\\.}\"[[:space:]]*=>[[:space:]]*(disabled|true)([^A-Za-z0-9_]|\$)"
  if [[ "$disabled" =~ $pattern ]]; then
    die "launchd lists $each as disabled; run: launchctl enable gui/$uid/$each (or uninstall.sh for the old install)"
  fi
done

# From here on every path is written to the manifest before it is made.
mkdir -- "$root"
set -o noclobber
printf '# vision-helper install manifest: uninstall.sh removes the paths listed here.\n' > "$manifest"
set +o noclobber
printf 'label=%s\nmenu_label=%s\nhost=%s\nport=%s\n' "$label" "$menu_label" "$host" "$port" >> "$manifest"
record() {
  printf 'path=%s\n' "$1" >> "$manifest"
}
record "$root"
record "$manifest"
failed() {
  local status=$?
  if [[ $status -ne 0 ]]; then
    echo "install: failed; the paths made so far are listed in $manifest." >&2
    echo "install: remove them with: $here/uninstall.sh --root '$root' --yes" >&2
  fi
  exit "$status"
}
trap failed EXIT

# Code: the helper and the kit side by side, so the helper's path dependency (../vision-bench) resolves.
record "$root/code"
mkdir -p -- "$root/code/tools"
for project in vision-helper vision-bench; do
  rsync -a --exclude=.venv --exclude=__pycache__ --exclude=build --exclude='*.egg-info' --exclude=results \
    --exclude=.pytest_cache -- "$tools/$project/" "$root/code/tools/$project/"
done
helper="$root/code/tools/vision-helper"

# Environment: locked, with uv's cache and any interpreter it installs kept in the root.
record "$root/venv"
record "$root/uv-cache"
mkdir -- "$root/uv-cache"
UV_PROJECT_ENVIRONMENT="$root/venv" UV_CACHE_DIR="$root/uv-cache" UV_PYTHON_INSTALL_DIR="$root/python" \
  "$uv" sync --locked --no-dev --project "$helper" --python "$python"
venv_python="$root/venv/bin/python"
[[ -x "$venv_python" ]] || die "uv sync made no interpreter at $venv_python"

installer() {
  (cd -- "$helper" && PYTHONPATH="$helper:$root/code/tools/vision-bench" PYTHONDONTWRITEBYTECODE=1 \
    "$venv_python" -B -m vhelper.installer "$@")
}

# Weights: copied from a kept kit folder, or fetched by the kit; checked against the copied kit's pins either way.
record "$root/models"
if [[ -n "$weights_from" ]]; then
  installer weights --root "$root" --from "$weights_from"
else
  record "$root/hf"
  VISION_BENCH_ROOT="$root" HF_HOME="$root/hf" HF_HUB_CACHE="$root/hf/hub" HF_HUB_OFFLINE=0 \
    installer fetch --root "$root"
fi

# Settings: prints the key once.
record "$root/helper.env"
installer env --root "$root" --host "$host" --port "$port" --label "$label" --menu-label "$menu_label"

# Logs, then the two login agents.
mkdir -p -- "$home/Library/Logs" "$agents"
record "$logs"
mkdir -- "$logs"
record "$agents/$label.plist"
record "$agents/$menu_label.plist"
HOME="$home" installer plists --root "$root"

# A fresh label needs only bootstrap; `enable` would leave an override entry that launchctl can't delete.
"$launchctl" bootstrap "gui/$uid" "$agents/$label.plist"
if ! "$launchctl" bootstrap "gui/$uid" "$agents/$menu_label.plist"; then
  echo "install: the menu bar app did not load now (no desktop session?); it starts at the next login." >&2
fi

echo "Installed in $root; front end $label on $host:$port, menu $menu_label, logs in $logs."
echo "Uninstall with: $here/uninstall.sh --root '$root' (dry run), then add --yes."
