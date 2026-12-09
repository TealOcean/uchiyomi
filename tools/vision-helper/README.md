# Page-vision helper

Runs on the GPU host (a Mac) and gives uchiyomi, per page, the text regions (bubble, caption or sound effect) with
their masks and readings, and cleanup patches for captions on art. Design:
`docs/superpowers/specs/2026-12-09-vision-helper-design.md`.

## What runs

- **Front end** (launchd login agent, always on): a standard-library HTTP server on one LAN or loopback address.
  It checks the bearer key, answers health, tracks each page between its two steps, and starts the model worker on
  demand. It never imports Torch.
- **Model worker**: layout, reader and LaMa, reusing the benchmark kit's modules (`tools/vision-bench`, a path
  dependency). Reached over a private Unix socket in `$VISION_ROOT/run/`; it exits after `VISION_IDLE_S` without
  work, so its memory comes back.
- **Menu bar app** (second login agent, desktop sessions only): shows the state and offers Start, Stop and
  Unload models now.

HTTPS comes from a reverse proxy on another host; the helper itself speaks plain HTTP on the address it is given.

## Environment

The front end reads these from the environment file in its root (mode 0600):

| Variable | Meaning | Default |
|---|---|---|
| `VISION_ROOT` | Absolute install root (code, environment, weights, `run/`) | required |
| `VISION_LISTEN_HOST` | One address to listen on; `0.0.0.0`, `::` and empty are refused | required |
| `VISION_LISTEN_PORT` | Port, 1 to 65535 | required |
| `VISION_KEY` | Bearer key, at least 32 characters | required |
| `VISION_IDLE_S` | Seconds without work before the model worker exits | 300 |
| `VISION_RESTART_AFTER_PAGES` | Pages before the worker is restarted between pages | 100 |
| `VISION_MAX_GB` | Worker footprint that triggers a restart after the current page | 10 |
| `VISION_LABEL` | launchd label of the front end | `uchiyomi-vision` |
| `VISION_MENU_LABEL` | launchd label of the menu bar app | `uchiyomi-vision-menu` |

## Install and uninstall

`install.sh` creates the root, the uv environment, the weights (the kit's pinned fetch, or a copy from a kept kit
folder), the log folder and the two login agents, and writes a manifest of every path it made. `uninstall.sh`
dry-runs by default; with `--yes` it boots out both agents, stops processes proven to be the helper's, removes every
path in the manifest and checks that nothing remains.

```sh
tools/vision-helper/install.sh --host <address> --port <port> [--root DIR] [--label L] [--menu-label M] \
  [--weights-from <kit>/models]
tools/vision-helper/uninstall.sh [--root DIR]          # dry run
tools/vision-helper/uninstall.sh [--root DIR] --yes
```

The root defaults to `~/Library/Application Support/uchiyomi-vision` and must not exist, and must be short enough
that `<root>/run/control.sock` fits macOS's 103-byte socket path limit (`install.sh` refuses a longer one); the key is `VISION_KEY` from
the environment when set, else a new one, printed once by `install.sh` and kept only in `helper.env`. Logs go to
`~/Library/Logs/<label>/`. The uninstaller removes only manifest paths under the root, the install's own two plists
(`~/Library/LaunchAgents/<label>.plist` and `<menu label>.plist`) and its log folder, and stops only processes running
an executable from the root. After a Stop (which disables the agents), the uninstaller runs `launchctl enable` to
clear that `disabled` entry, only for a label launchd lists as disabled; launchd then keeps an `enabled` override entry
for that label, which launchctl can't delete and which is harmless. Without a Stop, no entry is left. On Stop the front end refuses new pages and lets step-2 work already taken finish for up to
12 s (Stop's worst case is 26.1 s, inside the `ExitTimeOut` of 30 s its plist sets), so a page translated across a Stop keeps its patches.

## Tests

The tests use synthetic arrays and fakes: no model loads, no network, no launchctl.

```sh
uv run --offline --project tools/vision-helper pytest tools/vision-helper/tests -q
```

## Public repository

This fork is public. No real host, address, domain, port, key or private path goes into code, tests, docs or commits;
every such value comes from the environment file, `install.sh` arguments or uchiyomi's own settings. Page images,
crops and readings are never logged or kept on disk.
