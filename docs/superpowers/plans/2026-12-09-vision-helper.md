# Page-Vision Helper (workstream D) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A helper on the GPU host that gives uchiyomi, per page, regions with masks, readings and caption cleanup
patches, and the uchiyomi changes that use them, so it can go live before workstream E.

**Architecture:** `tools/vision-helper/` (Python) holds an always-on front end (standard-library HTTP, no Torch), a
model worker started on demand (layout, Hayai, LaMa, reusing the kit's modules) behind a private Unix socket, and a
PyObjC menu bar app; launchd starts them. uchiyomi's `bff` calls it in two steps per page and draws from its regions
in a new renderer module; `web`'s admin page shows and overrides its settings.

**Tech Stack:** Python 3.14 (uv, `vision-bench[models]` as a path dependency, PyObjC), launchd; TypeScript (bff:
Fastify, Postgres, sharp; web: Next.js); `node --test`.

**Spec:** `docs/superpowers/specs/2026-12-09-vision-helper-design.md` (approved 2026-12-09). Also read
`docs/superpowers/research/2026-12-vision-benchmark-results.md`.

## Global Constraints

- The fork is public: no real host, address, domain, port, key or private path in code, tests, docs or commits.
  Every value comes from the helper's environment file, `install.sh` arguments, uchiyomi's container environment or
  its admin page. Label defaults: `uchiyomi-vision`, `uchiyomi-vision-menu`.
- Weights load from safetensors at the kit's pinned SHA-256 hashes, offline (`HF_HUB_OFFLINE=1`); never pickle;
  `trust_remote_code=False` (the kit's reviewed local copies only).
- Routes: layout `torch-mps-compiled` (fp32); reader `hayai`; LaMa as in the kit.
- The front end never imports `torch` (directly or through an import it makes).
- LAN listener: one address from config; refuse `0.0.0.0`, `::` and empty. Every LAN request needs
  `Authorization: Bearer <key>`, compared with `hmac.compare_digest`.
- Page input: JPEG, PNG or WebP; ≤ 16 MiB; ≤ 40,000,000 pixels; language in `ja`, `zh`, `ko`, `en`.
- Defaults: `idle_s` 300; `restart_after_pages` 100; `max_gb` 10; step-2 wait 30 s; patch retention 600 s, 16 pages;
  429 beyond 8 pages waiting for step 1; menu poll 5 s.
- Logs: method, path, status, duration, byte size, region counts. Never image bytes, text, keys or headers.
- New uchiyomi logic in new files; existing files change only where they must call it.
- Helper tests use fakes: no model loads, no network, no launchctl against the real domain. Live runs on the GPU host
  are controller steps that need The-Boss's go ("heavy:", and "live:" when oMLX or the proxy is involved).

## Review Focus

1. A page whose layout finds nothing (blank page, art only): step 1 returns `regions: []`, step 2 returns
   `patches: []` at once, uchiyomi stores and draws it unchanged (Task 2, Task 4, Task 8).
2. A step-2 call for a page ID that expired, was dropped from the 16-page store, or never existed: 404, and uchiyomi
   stores the page without patches rather than failing it (Task 4, Task 7).
3. Two `unload` or Stop presses while a page is mid-step-2: the patches of that page are still delivered (Task 4).
4. A corrupt or truncated image, or a huge-dimension PNG under 16 MiB: 400 before any model work, no worker start
   (Task 4).
5. The helper configured with a URL but the key empty, or the key wrong: uchiyomi shows "helper key rejected" on the
   admin page and keeps pages queued, never retrying in a tight loop (Task 7, Task 9).

---

## Part 1: the helper (`tools/vision-helper/`)

### Task 1: Project and configuration

**Files:**
- Create: `tools/vision-helper/pyproject.toml`, `tools/vision-helper/vhelper/__init__.py`,
  `tools/vision-helper/vhelper/config.py`, `tools/vision-helper/README.md`
- Test: `tools/vision-helper/tests/test_config.py`

**Interfaces:**
- Produces: `Config` (frozen dataclass: `root: Path, listen_host: str, listen_port: int, key: str, idle_s: float,
  restart_after_pages: int, max_gb: float, label: str, menu_label: str`); `load_config(env: Mapping[str, str]) ->
  Config` reading `VISION_ROOT, VISION_LISTEN_HOST, VISION_LISTEN_PORT, VISION_KEY, VISION_IDLE_S,
  VISION_RESTART_AFTER_PAGES, VISION_MAX_GB, VISION_LABEL, VISION_MENU_LABEL`; `run_dir(cfg) -> Path`
  (`root/run`).

- [ ] **Step 1: Tests.** `test_wildcard_refused` (`0.0.0.0`, `::`, `''` raise `ValueError`);
  `test_key_required` (empty or under 32 characters raises); `test_defaults` (idle 300, restart 100, max 10.0,
  labels `uchiyomi-vision` / `uchiyomi-vision-menu`); `test_port_range` (0 and 65536 raise);
  `test_no_torch_import` (in a subprocess, `import vhelper.config, vhelper.front` leaves `'torch' not in
  sys.modules`; this test grows with Task 4).
- [ ] **Step 2: Run, expect FAIL.** `uv run --offline --project tools/vision-helper pytest tools/vision-helper/tests -q`
- [ ] **Step 3: Implement.** `pyproject.toml`: `requires-python = "==3.14.*"`, dependency
  `vision-bench[models]` from `{ path = "../vision-bench" }`, `pyobjc-framework-Cocoa` pinned to a release at least
  7 days old, dev group `pytest`; `[tool.uv] no-build = true`; lock offline where the cache allows, else the
  controller locks. README: what runs, the environment variables, install and uninstall, the public-repo rule.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): project and configuration`.

### Task 2: Region assembly

**Files:**
- Create: `tools/vision-helper/vhelper/regions.py`
- Test: `tools/vision-helper/tests/test_regions.py`

**Interfaces:**
- Consumes: layout rows as `vbench.layout.postprocess` returns them (`cls` in `text|onomatopoeia|bubble|panel`,
  `box`, `mask_rle`); `vbench.rle.encode/decode`.
- Produces: `Region` (TypedDict: `id: str, cls: Literal['bubble','caption','sfx'], box: list[float],
  shape: dict | None, ink: dict, blocks: list[list[float]], fill: list[int] | None, outline: list[int] | None,
  tilt: float`), with masks RLE-encoded; `assemble(layout: list[dict], page: np.ndarray) -> list[Region]` (page is
  H×W×3 uint8); `reading_order(blocks: list[list[float]]) -> list[int]`.

- [ ] **Step 1: Tests (synthetic arrays only).**
  - `test_block_in_bubble_joins_bubble`: two text blocks whose centres are inside one bubble give one `bubble`
    region, `blocks` in reading order, `shape` = the bubble mask.
  - `test_caption_merges_overlapping_blocks`: two overlapping text blocks outside any bubble give one `caption`
    with `shape` = their union's box mask and `ink` ⊇ both block masks.
  - `test_sfx_has_no_shape`: an `onomatopoeia` block gives `cls='sfx'`, `shape is None`.
  - `test_ink_widened`: `ink` covers the block mask dilated by `round(0.007 * min(W, H))` px (the kit's
    `caption_mask` width), clipped to the panel.
  - `test_reading_order_vertical`: tall blocks order right to left; `test_reading_order_horizontal`: wide blocks
    top to bottom.
  - `test_colours`: black strokes with a 3 px white outline on grey give `fill ≈ [0,0,0]`, `outline ≈ [255,255,255]`
    (±8 per channel); strokes with no outline give `outline is None`.
  - `test_tilt`: a bar rotated 12° gives `tilt` within ±1.5 of 12; an upright block gives 0 ± 1.5.
  - `test_empty_page`: `assemble([], page) == []`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Membership: a text block belongs to the smallest bubble containing its centre (the
  kit's `captions()` rule). Captions: union-find over remaining text blocks whose boxes overlap or lie within one
  letter height (median block short side) of each other. Ink: reuse `vbench.inpaint.caption_mask` for captions and
  sfx, and the same union-dilate-clip for a bubble's blocks. Colours: fill = median of the darkest-or-lightest
  cluster (2-means on luminance) of pixels inside the undilated block masks that differ most from the shape's
  background median; outline = median of the ring (dilated ink minus undilated block) when it differs from both
  fill and background by more than 48 in luminance, else `None`. Tilt: `cv2.minAreaRect` of the ink mask,
  normalised to (−45°, 45°]. IDs `r0, r1, …` in reading order of region boxes.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): assemble regions from layout`.

### Task 3: Model worker

**Files:**
- Create: `tools/vision-helper/vhelper/worker.py`, `tools/vision-helper/vhelper/frames.py`
- Test: `tools/vision-helper/tests/test_worker.py`, `tools/vision-helper/tests/test_frames.py`

**Interfaces:**
- Consumes: `vbench.helper.ensure_run, prepare_socket, peer_uid` (socket guards), `vbench.layout.get_runner,
  preprocess, postprocess`, `vbench.readers.get('hayai')`, `vbench.lama.load`, `vbench.inpaint.clean_window,
  _window`, `regions.assemble`, `vbench.footprint.footprint`.
- Produces: frame codec `send_frame(sock, header: dict, body: bytes = b'')`, `recv_frame(sock) -> (dict, bytes)`
  (4-byte big-endian header length, JSON header with `size`, then `size` bytes; header ≤ 64 KiB, body ≤ 16 MiB);
  worker ops over `run/worker.sock`:
  - `{op:'read', page_id, lang}` + image bytes → `{regions: [Region + text: str]}` (sfx `text` is `''`);
  - `{op:'clean', page_id}` → `{patches: [{region_id, x, y, w, h}]}` + concatenated PNG bytes with per-patch
    `size` in the header list;
  - `{op:'drop', page_id}` → `{}`; `{op:'stats'}` → `{footprint_gb, pages}`;
  - errors → `{error: <ExceptionName>}`.
  - `python -m vhelper.worker --socket PATH --idle-s N` exits after N s with no op.

- [ ] **Step 1: Tests (fake runner, reader and LaMa injected through a `Models` protocol).**
  - Frames: round trip; oversize header or body raises before reading the body; truncated stream raises.
  - `test_read_then_clean`: `read` returns regions with text from the fake reader joined in `blocks` order; `clean`
    returns patches only for captions whose tier is not `none`.
  - `test_clean_unknown_page`: `{error:'KeyError'}`.
  - `test_page_held_in_memory_only`: no file is created under the root during `read`/`clean` (scan before/after).
  - `test_mps_cache_emptied`: after each op, the injected `empty_cache` was called.
  - `test_idle_exit_and_socket_removed`, `test_peer_uid_refused` (reuse the kit's guard tests' approach).
  - `test_no_subprocess` (the kit's brief-13 pattern: every process start patched to fail; a fake run completes).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** The kit's `prepare_socket` accepts only `VISION_BENCH_ROOT/run/helper.sock`: add an
  `expected` parameter (default unchanged, kit tests still pass) and pass `run_dir(cfg) / 'worker.sock'` or
  `'control.sock'`. Load order on first `read`: layout, reader, LaMa (as the kit's helper). Readings:
  crops of each region's blocks in reading order, batched by the reader's `batch_size`; a region's text is its
  blocks' readings joined with `''` for `ja`/`zh` and `' '` for `ko`/`en`. Clean: captions on art only (tier from
  `clean_window`), the patch is the cleaned window cut to the ink mask's bounding box, PNG with alpha = ink mask.
  Pages held in a dict until `drop`.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): model worker over a private socket`.

### Task 4: Front end

**Files:**
- Create: `tools/vision-helper/vhelper/front.py`, `tools/vision-helper/vhelper/pages.py`,
  `tools/vision-helper/vhelper/lifecycle.py`
- Test: `tools/vision-helper/tests/test_front.py`, `tools/vision-helper/tests/test_lifecycle.py`

**Interfaces:**
- Consumes: `Config`, frame codec, worker ops.
- Produces: `python -m vhelper.front` (reads the environment file `root/helper.env` via `load_config`);
  HTTP on `listen_host:listen_port`:
  - `POST /v1/pages?lang=xx` (body: image) → 200 `{page_id, width, height, regions}`; 400 bad image or lang; 401;
    413 too large; 429 queue full; 503 worker failed.
  - `GET /v1/pages/{id}/patches` → 200 `{patches: [{region_id, x, y, w, h, png}]}` (`png` base64); waits ≤ 30 s;
    404 unknown or expired; 504 still not done.
  - `GET /v1/health` → `{state: 'started'|'idle', loaded_at, pages_served, version}`.
  - Control socket `run/control.sock` (0600, same guards), JSON lines: `status` → `{state, pages_served,
    footprint_gb}`; `unload` → `{ok: true}` once pending work is done.
- `Lifecycle` (in `lifecycle.py`): `ensure_worker()`, `after_page()`, `unload()`, `state()`; restart after
  `restart_after_pages` pages or footprint over `max_gb`, only when no step-2 work is pending; worker launched by an
  injected `launch(argv) -> Popen`.

- [ ] **Step 1: Tests (fake worker over a real socketpair or temp Unix socket; fake launcher).**
  - Key: every LAN endpoint returns 401 without or with a wrong key; health included.
  - `test_health_never_starts_worker`.
  - Input: corrupt JPEG, 41-megapixel PNG under 16 MiB, `lang=fr` → 400 with no launch; 17 MiB → 413.
  - `test_two_steps`: step 1 returns regions; step 2 returns the fake's patches; patches retained 600 s then 404;
    17th page drops the oldest.
  - `test_ordering`: with step 2 of page A pending and step 1 of page B arriving, B's `read` reaches the worker
    before A's `clean`.
  - `test_queue_full`: ninth waiting step 1 → 429.
  - `test_restart_cap` and `test_memory_guard`: restart happens between pages, never with step 2 pending.
  - `test_unload_waits` and `test_double_unload_mid_clean`: the pending page's patches are delivered (Review
    Focus 3).
  - `test_worker_crash`: worker dies mid-`read` → 503; next page launches a fresh worker.
  - `test_empty_page`: no regions → step 2 returns `[]` immediately (Review Focus 1).
  - `test_logs_have_no_secrets`: captured log lines contain no key, no base64, no region text.
  - `test_no_torch_import` (extend Task 1's).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** with `http.server.ThreadingHTTPServer`; one worker connection used serially by a single
  dispatcher thread with a two-level priority queue (step 1 before step 2). Image check: Pillow
  `Image.open` + `verify()` under `Image.MAX_IMAGE_PIXELS = 40_000_000` (Pillow is a front-end dependency and does
  not import Torch).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): front end with two-step pages and lifecycle`.

### Task 5: Menu bar app

**Files:**
- Create: `tools/vision-helper/vhelper/menu.py`, `tools/vision-helper/vhelper/agents.py`
- Test: `tools/vision-helper/tests/test_menu.py`, `tools/vision-helper/tests/test_agents.py`

**Interfaces:**
- Produces: `agents.start(label, plist, run=subprocess.run)` (`launchctl enable gui/<uid>/<label>` then
  `bootstrap gui/<uid> <plist>`), `agents.stop(label, run=...)` (`disable` then `bootout`), `agents.loaded(label,
  run=...) -> bool`; `menu.state(loaded: bool, status: dict | None) -> Literal['Started','Idle','Not Started']`;
  `menu.items(state) -> list[(title, enabled)]`; `python -m vhelper.menu` runs the PyObjC status item.

- [ ] **Step 1: Tests.** `agents`: exact argv for start/stop with a fake `run`, uid from `os.getuid()`; never runs
  without a label. `menu.state`: not loaded → Not Started; loaded with `state:'started'` → Started; loaded with
  `idle` or no answer yet → Idle. `menu.items`: Start enabled only when Not Started; Stop and Unload only when not
  Not Started; Unload disabled when Idle.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** PyObjC `NSStatusBar` item, timer every 5 s reading the control socket; three icon
  variants (SF Symbols names in a constant); menu titles exactly `Status: <state>`, `Start`, `Stop`,
  `Unload models now`, `Quit Uchi-Translate`. The PyObjC part is imported only in `main()`.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): menu bar status and control`.

### Task 6: Install and uninstall

**Files:**
- Create: `tools/vision-helper/install.sh`, `tools/vision-helper/uninstall.sh`,
  `tools/vision-helper/vhelper/plists.py`
- Test: `tools/vision-helper/tests/test_install.py`

**Interfaces:**
- `install.sh --root DIR --label L --menu-label M --host H --port P [--weights-from DIR]`: creates the root (code
  copy, `uv sync --offline` environment, weights fetched by the kit's pinned fetch or copied from `--weights-from`
  and hash-checked), `helper.env` (0600, key generated with `secrets.token_urlsafe(32)` unless `VISION_KEY` is set),
  two plists in `~/Library/LaunchAgents/` (menu agent `LimitLoadToSessionType = Aqua`), logs in
  `~/Library/Logs/<label>/`, `install-manifest.txt`; prints the key once to the terminal and nowhere else.
- `uninstall.sh [--yes]`: dry run by default; `--yes` stops both agents (`bootout`, then `enable` to clear the
  disabled entry), stops processes whose command line contains the root, removes plists, root and logs, then checks:
  no such process, nothing listening on the port, `launchctl print` finds neither label, the disabled entry is gone
  (`launchctl print-disabled gui/<uid>`), no listed path exists. Exit non-zero on any failed check.
- `plists.render(cfg, kind) -> bytes`.

- [ ] **Step 1: Tests.** `plists.render`: labels, program arguments, `KeepAlive` for the front end only,
  `LimitLoadToSessionType` for the menu only, log paths, no key in the plist. `install.sh`/`uninstall.sh` with
  `HOME`, root and LaunchAgents under `tmp_path` and a fake `launchctl` on `PATH` that records calls: the manifest
  lists every created path; dry run changes nothing; `--yes` removes everything listed and the recorded calls
  include `bootout` and `enable` for both labels.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(vision-helper): reversible install and uninstall`.

## Part 2: uchiyomi

Run bff tests with `cd bff && npm test -- test/<file>.test.ts` (or the file's `node --import tsx --test` form) and
web tests with `cd web && npm test`. Integration tests (`*.int.test.ts`) need the test database as the repo's
CONTRIBUTING describes.

### Task 7: Helper client, settings and the two-step page

**Files:**
- Create: `bff/src/lib/translate/vision.ts`, `bff/src/lib/translate/visionSettings.ts`
- Modify: `bff/src/lib/translate/pages.ts` (`translatePage` branches to the helper path), `bff/src/lib/translate/queue.ts`
  (`engineKey` suffix, retry while the helper is down), `bff/src/lib/migrate.ts` (one migration),
  `bff/src/routes/translate.ts` (admin status and settings)
- Test: `bff/test/translateVisionClient.test.ts`, `bff/test/translateVisionPage.int.test.ts`

**Interfaces:**
- Migration: `server_settings.translate_vision_url text`, `server_settings.translate_vision_key text`; table
  `page_translation_patches (book_id, page, lang, engine, region_id text, x int, y int, w int, h int, png bytea,
  PRIMARY KEY (book_id, page, lang, engine, region_id))`, rows deleted with their translation.
- `visionSettings(): Promise<{url: string, key: string} | null>`: the admin override when set, else
  `TRANSLATE_VISION_URL`/`TRANSLATE_VISION_KEY`, else null.
- `vision.ts`: `VisionRegion` (the helper's region fields plus `text`), `readPage(cfg, bytes, lang) ->
  {pageId, width, height, regions}`, `fetchPatches(cfg, pageId) -> Patch[] | null` (null on 404/504/timeout),
  `health(cfg)`; errors typed as `VisionDown` (network, 5xx) or `VisionRejected` (401).
- `engineKey()` returns `${size ?? 'ext'}-v${PIPELINE_VERSION}-vision` when `visionSettings()` is non-null and the
  source language is one of `ja zh ko en`; `PIPELINE_VERSION` unchanged.
- Stored region: `Region` gains optional `vision?: {cls, shape?, ink, blocks, fill?, outline?, tilt}`; `box`,
  `text`, `source` (the reading), `lines` (= `blocks`) and `letter` (median block short side) filled from it, so old
  code paths still read it.

- [ ] **Step 1: Tests.**
  - Client (fake fetch): bearer header sent; 401 → `VisionRejected`; network error and 503 → `VisionDown`; 404 on
    patches → `null`.
  - Page (int): with settings and a fake helper server, a `ja` page stores helper regions, sound effects excluded
    from the translation request, patches stored; patches `null` → page done without patches (Review Focus 2);
    `VisionDown` → page stays queued and is retried with backoff 5 s, 10 s, 20 s … capped at 5 min;
    `VisionRejected` → queue problem "helper key rejected", no retry until settings change (Review Focus 5); a
    `fr` page with the helper set takes today's path; no settings → today's path and key unchanged.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(translate): page-vision helper client and two-step pages`.

### Task 8: Renderer for helper regions

**Files:**
- Create: `bff/src/lib/translate/renderVision.ts`
- Modify: `bff/src/lib/translate/pages.ts` (`drawPage` uses `renderVision` when any region has `vision`)
- Test: `bff/test/translateRenderVision.test.ts`

**Interfaces:**
- `renderVisionPage(bytes, regions, patches, lang, fontDir) -> {buffer, contentType}`.

- [ ] **Step 1: Tests (synthetic pages, the bundled test font as `translateRender.test.ts` uses).**
  - Dialogue: ink pixels erased to the shape's background; drawn text ink lies inside `shape` only; no flood fill
    call.
  - Caption with a patch: the patch's pixels appear at `x, y`; the English sits in today's caption box.
  - Caption without a patch: drawn exactly as `render.ts` draws a caption today.
  - Sound effect: pixels unchanged.
  - A page with `regions: []` returns the original bytes' image unchanged (Review Focus 1).
  - An old stored page (no `vision`) still goes through `render.ts` (byte-equal to before).
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement**, reusing `render.ts`'s text fitting and size floor for the
  text inside `shape`. **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(translate): draw pages from helper regions`.

### Task 9: Admin page

**Files:**
- Modify: `bff/src/routes/translate.ts` (GET returns `vision: {configured, source: 'admin'|'env'|null, health,
  problem}`; PUT `vision: {url, key}`; the key is never returned, only `keySet: boolean`),
  `web/components/TranslateSettings.tsx`
- Test: `bff/test/translateVisionAdmin.int.test.ts`, `web/test/translateVisionSettings.test.ts`

- [ ] **Step 1: Tests.** GET never contains the key; PUT with an empty URL clears the override; a non-admin gets
  403. Web: the row shows the helper's state (`Started`, `Idle`, `Down`, `Key rejected`), URL field, key field
  (write-only, shows "set"), and the strings go through the app's translation function as the file's other strings
  do.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(translate): helper settings and status on the admin page`.

## Part 3: on the GPU host (controller)

### Task 10: Live proof

- [ ] **Step 1 (heavy):** `install.sh` then `uninstall.sh --yes` with a test label, port and root under a temporary
  folder; every check passes and the manifest's paths are gone.
- [ ] **Step 2 (heavy):** install for real with weights copied from the kit's kept models (if kept) and the listen
  address the owner gives; health from the GPU host answers `idle`; the menu shows Idle; Unload, Stop and Start
  behave as Task 5 says, and Stop survives a logout.
- [ ] **Step 3 (live, private config):** the reverse proxy's LAN-only site for the helper, in the owner's homelab
  repository, through its own PR; uchiyomi's `TRANSLATE_VISION_URL` and key set in its private deployment config.
- [ ] **Step 4 (heavy + live):** the benchmark's 20 Black Jack pages through uchiyomi with oMLX translating: warm
  step 1 ≤ 3 s, cold ≤ 30 s, patches ready when translation returns on at least 18 of 20, peak ≤ 10 GB, footprint
  back to the front end's alone after the idle time. Look at five drawn pages by eye against today's.
- [ ] **Step 5:** results appended to the benchmark results doc's "What D inherits"; PR to `homebase-nightly`;
  "ready: PR <n>" to The-Boss.
