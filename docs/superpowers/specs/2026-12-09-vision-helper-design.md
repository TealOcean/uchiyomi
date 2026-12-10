# Page-vision helper (workstream D): design

Status: draft for the owner's review, 2026-12-09.
Background: `docs/superpowers/plans/2026-12-08-translated-page-rendering.md` (the assessment; its D section is
superseded where this document differs) and `docs/superpowers/research/2026-12-vision-benchmark-results.md` (the
measurements this design rests on).

## Why

Translated pages show empty bubbles, text too small to read and untranslated stylized captions, because the app
server finds text with PaddleOCR and finds bubbles with a flood fill. The benchmark showed that a layout model, a
manga reader and LaMa on the GPU host fix the parts that matter: Hayai reads stylized captions at a character error
rate of 0.086 against PaddleOCR's 0.681, the layout model matches the original exactly on fp32, and LaMa removes
caption lettering from art cleanly on 11 of 12 test captions. D turns the benchmark's helper into a service uchiyomi
calls for every page it translates.

## Goals

- uchiyomi gets, per page, the regions (bubble, caption or sound effect), each with box, mask and the reader's text,
  and cleanup patches for captions on art.
- Memory comes back when the helper is idle (owner, 2026-12-08): models load on demand and the process holding them
  exits after an idle time.
- Cleanup never delays a page: it runs while the page's translation request is in flight (owner, 2026-12-09).
- The owner can see and control the helper from a menu bar icon on the GPU host (owner, 2026-12-09).
- Installing and uninstalling are fully reversible (owner, 2026-12-08).

## Non-goals

- Sound effects stay as drawn (owner, 2026-12-08); the helper reports them so the renderer can leave them alone.
  Inside a bubble, the bubble's text wins (owner, 2026-12-09): the layout model can report a bubble's lettering a
  second time as onomatopoeia, and an onomatopoeia block with at least half its box inside a text block of a bubble is
  dropped as that duplicate, so the lettering is erased under its English. One that only clips a bubble's text stays.
- Cover and back-cover pages are out of scope (owner, 2026-12-09): nothing is tuned for them.
- Outlined caption lettering on art (workstream E) is a separate design. D includes only the renderer changes that
  let it go live on its own (owner, 2026-12-09): see "uchiyomi side".
- No fallback to today's path when the helper is configured but down (owner, 2026-12-08): pages wait.

- Measuring Chinese, Korean and English reading. All four go through the helper from the start (owner, 2026-12-09),
  but only Japanese was measured; a small labelled check per language should follow D.

## Anti-goals (failure even if it works)

- Anything in the public fork that names a real host, address, domain, port or key.
- A model process that stays loaded while nothing is being read.
- A listener on all addresses, or any request served without the key.
- Page images, crops or readings written to logs or kept on disk by the helper.

## Constraints

- The GPU host is a Mac; the models need Metal, so the helper runs natively (Docker on a Mac can't reach the GPU),
  started at login by launchd, like oMLX.
- Routes from the benchmark: layout through PyTorch MPS compiled, fp32 (owner's default route); reader Hayai v2.7;
  LaMa (manga fine-tune). Weights load from safetensors at pinned SHA-256 hashes, offline (`HF_HUB_OFFLINE=1`), never
  pickle, never remote code.
- Memory, measured with oMLX translating: models loaded 4.2 GB, peak 8.7 GB over 20 pages; the footprint grows with
  Torch's MPS cache on caption-heavy pages.
- HTTPS comes from the owner's existing reverse proxy, which runs on another host; it reaches the helper over the
  LAN. Every request also carries a bearer API key (owner).
- Every address, port, key, path and label comes from the helper's environment file or `install.sh` arguments, and
  uchiyomi's side from its container environment or admin page; no default names a real host.
- The code lives in the uchiyomi fork, next to the benchmark kit (owner, 2026-12-09), and reuses the kit's tested
  modules rather than copying them.

## Approaches

The owner's rule is that only ending the process that holds the models gives all the memory back.

- **A. Always-on front end plus a model process (chosen).** A small Python server that never loads a model listens,
  checks the key, answers health, tracks each page between its two steps, and starts the model process (the
  benchmark's helper) on demand; the model process exits after an idle time. About 40 MB always on, plus lifecycle
  code we own; testable with fakes; health checks never wake the models.
- **B. One process started on demand by launchd's socket activation.** Zero idle memory and the least code, but
  macOS-only and hard to test, a health check starts the process, and a restart between a page's two steps loses its
  patches unless guarded.
- **C. One process that keeps its models loaded.** Breaks the idle-memory rule.
- Ray Serve was dropped after the benchmark: three replicas each carried their own Torch runtime and passed 12 GB on
  the first page.

## Design

### Processes

```
uchiyomi ──HTTPS──▶ reverse proxy (other host) ──LAN──▶ front end (always on)
                                                          │ private Unix socket
                                                          ▼
                                                     model process (layout + Hayai + LaMa)

menu bar app ──private control socket──▶ front end;  launchctl ──▶ front end's login agent
```

- **Front end** (launchd login agent, kept alive): standard-library HTTP server plus the page bookkeeping. Never
  imports Torch. Listens on one TCP address and port from its environment: the GPU host's LAN address, or loopback
  if the proxy can reach it there; it refuses to start when the address is a wildcard (`0.0.0.0`, `::`). It also
  opens a control socket, `run/control.sock`, 0600 in a 0700 folder, for the menu bar app.
- **Model process:** the kit's helper (`vbench.helper`), extended to return regions, text and patches. Reached over
  its private Unix socket with the guards it has today (0700 folder, 0600 socket, peer uid check, stale-socket rule).
  Started by the front end on the first page; exits after `idle_s` (default 300 s) without work. After each page it
  empties Torch's MPS cache.
- **Menu bar app** (separate login agent, only in a desktop session): PyObjC, in the helper's environment.

### The two steps of a page

1. `POST /v1/pages` with the page image (JPEG, PNG or WebP; at most 16 MB and 40 megapixels) and the page's language.
   The front end passes the bytes to the model process over its socket (never through a file), which runs layout and
   the reader and returns at once: `{page_id, width, height, regions: [...]}`. Warm: about 1.5 s; cold: about 15 s.

   **A region is one translation unit** (my call): a bubble with every text block inside it, or a caption made of
   overlapping text blocks outside any bubble, or a sound effect. Its text is its blocks' readings joined in reading
   order (vertical lines right to left, horizontal lines top to bottom). Fields: `id`, `class`
   (`bubble|caption|sfx`), `box`, `shape` (the bubble's or caption area's mask, where English goes), `ink` (the
   lettering's mask, widened to cover outlines, what gets erased), `text`, `fill` and `outline` (the lettering's
   colours) and `tilt` (degrees), measured by the helper on the full-size page. Masks are run-length encoded (the
   kit's `rle`). Sound effects carry `box` and `ink` only and no text.
2. The model process then cleans the captions on art in the background. uchiyomi, after its translation request
   returns, calls `GET /v1/pages/{page_id}/patches`: `{patches: [{region_id, x, y, w, h, png}]}`, waiting up to a
   timeout (default 30 s) if cleanup isn't done. A page with no captions on art returns an empty list at once.

uchiyomi's queue stays one page at a time (my call), so one client has at most one page in the helper; the overlap
the owner chose is within a page. As a safeguard for other clients: step 1 of a waiting page goes before step 2 of an
earlier page, since readings gate translation, and one page's GPU work runs at a time. The front end keeps a finished page's patches for 10 minutes, at most
16 pages (oldest dropped); beyond 8 pages waiting for step 1 it answers 429.

### Endpoints

All need `Authorization: Bearer <key>` (constant-time compare), over the LAN listener:

| Endpoint | Purpose |
|---|---|
| `POST /v1/pages` | Step 1 |
| `GET /v1/pages/{id}/patches` | Step 2 |
| `GET /v1/health` | `{state: started|idle, loaded_at, pages_served, version}`; never starts the model process |

Control socket only (the menu bar app; no key, local owner only): `status`, `unload` (end the model process once no
page is in step 1 or 2; new pages start it again).

### Lifecycle and memory

- **Started / Idle / Not Started:** model process running / front end up with no model process / front end not
  running.
- **Idle exit:** the model process exits after `idle_s` without work.
- **Restart cap:** after `restart_after_pages` (default 100) the front end ends the model process between pages, never
  with step-2 work pending; the next page starts a fresh one.
- **Memory guard:** if the model process's physical footprint passes `max_gb` (default 10), the front end lets the
  current page finish and restarts it.
- **Crash:** a model process that dies mid-page fails that page with 503 and is started fresh on the next.
- **Refused page:** only an error that comes from the page itself (image data that will not decode, over the pixel
  limit, an unsupported language or format, or readings too big to send back) is answered 422, so uchiyomi records the
  page as failed instead of waiting for the helper; it is found only after the models load, since they load first. Any
  other error in the model process (a model that fails to load, a Torch/MPS runtime error, anything unexpected) is
  answered 503 like a crash, and the model process is ended so the next page starts a fresh one; 503 also covers a
  model process that crashed, could not be reached or timed out (review rounds 1 and 2, 2026-12-09). The models are
  loaded first, before the page is handed over: a load that fails (an error, a crash, a timeout, a model process that
  can't start) is always 503 and never counts against the page, so a broken helper leaves pages waiting rather than
  failing them one by one. Only a failure after the models are ready (an error that isn't the page's, a crash such as
  running out of memory on a huge image, or a timeout) counts, and only the same request (image and language, matched
  by sha256) failing that way twice in a row is answered 422, so a page that always fails is not retried forever. Any
  other outcome in between (a success, a page refusal, a different request failing, a load failure) resets it (review
  rounds 3 and 4). A read broken by a Stop is 503 and never counts (review round 5).

### Menu bar app

```
 [icon] ▾
 ─────────────────────
 Status: Idle
 ─────────────────────
 Start
 Stop
 Unload models now
 ─────────────────────
 Quit Uchi-Translate
```

- Status from the control socket every 5 s; the icon differs for each state: a speech bubble with あ, filled when
  started, outlined when idle, and an empty grey bubble when not started (owner, 2026-12-09).
- **Start / Stop** turn the front end's login agent on and off. Stop ends the front end and the model process;
  uchiyomi then shows pages as waiting for the helper (owner, 2026-12-09). Before it exits, the front end refuses
  reads still queued and gives cleanup already under way up to 12 s to finish and be fetched (Stop's worst case, every
  wait at its coded bound, is 26.1 s: 12 s of drain, up to 2 x 5 s to stop the model process, and about 4 s of polls
  and joins, inside launchd's ExitTimeOut of 30 s; review round 4), so a Stop seldom costs a page its patches (review round 1). Stop lasts until Start, across logins
  and reboots (my call): it uses `launchctl disable` plus `bootout`, Start `enable` plus `bootstrap`, and
  `uninstall.sh` clears the disabled entry and checks it is gone. A fresh install needs only `bootstrap`.
- **Unload models now** sends `unload`; the front end stays up.
- Disabled items follow the state (Start only when Not Started, and so on).

### Configuration

Helper (environment file in its root, 0600): listen address and port, key, idle time, restart cap, memory guard,
launchd labels (defaults `uchiyomi-vision` and `uchiyomi-vision-menu`), install root. uchiyomi: `TRANSLATE_VISION_URL`
and `TRANSLATE_VISION_KEY`, container environment, shown and overridable on the admin page. The proxy's site entry
lives in the owner's private configuration.

### Install and uninstall

As in the assessment's D section, without Ray: one root
(`~/Library/Application Support/uchiyomi-vision/`: code, uv environment, weights, run folder), logs in
`~/Library/Logs/uchiyomi-vision/`, two plists in `~/Library/LaunchAgents/`; `install.sh` writes a manifest;
`uninstall.sh` dry-runs by default, `--yes` boots out both agents, stops processes proven ours, removes every listed
path, and checks nothing remains. `install.sh` refuses a root whose `run/control.sock` or
`run/worker.sock` path would be over macOS's 103-byte socket limit. After a Stop, uninstall runs `launchctl enable`
(which clears the `disabled` entry) only for a label launchd lists as disabled; that leaves an `enabled` override entry
for the label in launchd's per-user database; launchctl can't delete one, and it is harmless (it only says the label
may load). Without a Stop, uninstall leaves no entry. Weights are fetched with the kit's pinned fetch, or copied from a kept kit folder.

### Logs

Request method, path, status, duration, page size and region counts; never image bytes, text, the key or headers.

### uchiyomi side (bff)

As in the assessment's fork-changes table, with the two steps:

- **Routing:** with `TRANSLATE_VISION_URL` set, pages in Japanese, Chinese, Korean or English go to the helper; any
  other source language keeps today's path.
- **`translatePage`:** calls step 1, builds the translation request from the helper's regions (bubbles and captions;
  sound effects are not translated), sends it, then calls step 2 and stores regions and patches with the
  translation.
- **Patches missing** (step 2 times out, or the model process restarted between the steps; my call): the page is
  stored as done without them, and those captions are drawn as today. It is not failed and not retranslated.
- **Cache key** (my call): pages made with the helper are stored under their own key (`<size>-v<PIPELINE_VERSION>-vision`)
  rather than bumping `PIPELINE_VERSION` for every installation. Turning the helper on retranslates pages as they are
  read; turning it off serves the old ones again.
- **Renderer, the minimum to go live before E** (owner, 2026-12-09), in a new module beside `render.ts`, used when a
  stored page has helper regions (old pages keep today's drawing):
  - dialogue drawn into the region's `shape`, after erasing its `ink`, with no flood fill; line boxes and letter
    height come from the masks instead of OCR lines;
  - captions on art: the patch pasted in, then the English in today's plain caption box; captions not on art as
    today;
  - sound effects left as drawn.
- **Helper down:** the page stays queued and is retried with backoff; the admin page shows the helper's health.
- **No `TRANSLATE_VISION_URL`:** today's path.

## Left to the builder

- HTTP server library within the standard library or one small pinned dependency; JSON shapes beyond the fields above.
- How the helper package depends on the kit's modules (path dependency, or moving shared modules into one package),
  as long as nothing is copied.
- Icons, poll timing details, log format.
- Patch storage in uchiyomi (a table or files under `/data`), per the assessment's open item.
- Keeping Torch out of the front end's imports (the kit's modules may need splitting so it never loads them).

## Acceptance

- Unit tests with fakes: key required on every LAN endpoint; wildcard address refused; health never starts the
  model process; step ordering; patch retention and 429; idle exit, restart cap and memory guard; unload waits for
  pending work; menu state mapping.
- Renderer tests: a page with helper regions draws dialogue inside `shape` with no flood fill; a caption patch is
  pasted; a page without patches draws its captions as today; an old page draws exactly as today.
- On the GPU host: the benchmark's 20 pages through the HTTPS proxy with oMLX translating, warm step 1 ≤ 3 s, cold
  ≤ 30 s, patches ready by the time translation returns on at least 18 of 20 pages, peak ≤ 10 GB; footprint back to
  the front end's alone after the idle time.
- `install.sh` then `uninstall.sh --yes` with a test label, port and root under a temporary folder leaves nothing.
- The fork's history holds no private host, address, domain or key.

### Live acceptance result (2026-12-09)

Accepted by the owner on 2026-12-09, with one known limit. The run read a 20-page chapter in the reader, with
oMLX translating, after the chapter's stored translations had been cleared. The helper was at the build that
includes the decimal-box and sound-effect fixes. Timings come from the helper's log, and memory from a sampler of
the model process.

| Mark | Target | Result |
|------|--------|--------|
| Cold step 1 (model load) | ≤ 30 s | 8.85 s, met |
| Warm step 1 | ≤ 3 s | 1.14–1.53 s, median 1.25 s, over 77 pages with read-ahead; met |
| Patches | ready on ≥ 18 of 20 | every patch request answered 200, none timed out; met (the reader asks only for pages with captions) |
| Peak footprint | ≤ 10 GB | 5.83 GiB, met |
| After idle | front end alone | the model process exited 5 min after the last page; front end 51 MiB; met |
| Server errors | none | 0 HTTP 500s in uchiyomi |
| By eye | English on every page | 20 of 20 pages |

**Known limit.** Now and then a speech bubble keeps part of its Japanese under the English. The owner saw it
in a burst bubble holding vertical text. Three synthetic pages did not reproduce it: a burst with one column,
one with three columns, and three centred columns at two large sizes. In each, the columns were found, assigned to
their bubble and erased. The cause is still unknown. The next step is to run the helper on a clean original of an
affected page.
