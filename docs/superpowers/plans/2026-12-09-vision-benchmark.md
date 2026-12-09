# Vision benchmark on the GPU host (workstream C) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on the GPU host, whether the layout model, a manga reader and LaMa are accurate and fast enough to
build the page-vision helper (D), and which reader it uses.

**Architecture:** A small Python benchmark kit in `tools/vision-bench/` (uv project, lockfile, pytest). Every input
(page folders, the private caption set, the model root, the oMLX address and key) comes from arguments or the
environment, so the public repo holds code only. Each benchmark writes JSON Lines of per-item results; a report script
turns them into the tables that end up in the assessment doc. Timing of the whole chain runs through a Ray Serve app
shaped like D's, so its numbers match the service.

**Tech Stack:** Python 3.12 under `uv`; onnxruntime 1.32 (CoreML EP); PyTorch 2.15 (MPS); transformers (Hayai);
OpenCV (Telea, dilation); Ray Serve 2.61.0; pytest.

**Spec:** `docs/superpowers/plans/2026-12-08-translated-page-rendering.md`: "Is the OCR pack good enough?", "What
koharu offers", "Target design for stylized captions", workstreams C and F, "D: helper design" (the measurements
already made, and the install rules), "Acceptance".

## What is already measured (not repeated)

From the 2026-12-08 assessment: layout model through CoreML, warm 1.59 s a page and 4.7 GB at peak; manga-ocr-ar
about 10 ms a crop batched; LaMa 0.25–0.45 s a 0.5-megapixel window, and a 10 px mask widening on 1414×2000 pages;
a Ray Serve trial with cold-start and idle-release numbers (0.84 GB idle, 12.2 GB loaded, 0.76 GB after release).
C adds what is missing: **accuracy** (bubble masks, caption recall, caption/sound-effect separation, reading),
the **PyTorch-on-Metal** layout timing, LaMa on **every** stylized caption, and the chain's time **while oMLX is
translating**.

## Settings the assessment's numbers depended on

The kit must use these exactly; a review diffs the kit's settings against this list before any run on the GPU host
(added 2026-12-09, after a layout run without `ModelFormat` peaked at 48.7 GB instead of 4.7 GB and was killed).

| Model | Settings |
|---|---|
| Layout, CoreML | onnxruntime provider `CoreMLExecutionProvider` with `ModelFormat=MLProgram`, `MLComputeUnits=ALL`, `ModelCacheDirectory=$VISION_BENCH_ROOT/coreml-cache`; input 1920x1920, page scaled so its longest side is 1920, pasted top-left on white, ImageNet mean/std; thresholds 0.25/0.3/0.5/0.4. Measured: 1.59 s a page warm, 4.7 GB peak |
| Layout, PyTorch | `rfdetr` 1.7.0 `RFDETRSeg2XLarge`, MPS, float32, strict safetensors load. Measured 2026-12-09: 0.98 s a page warm on 20 pages |
| manga-ocr-ar | the pinned `infer.py`'s `MangaOCR(model_dir, device="mps")`, called with `batch_size=32` (one warm-up call of 8 crops first); its own `preprocess` (patch grid, bicubic, median border). Measured: about 10 ms a crop batched |
| LaMa | the assessment's FFC network (`lama_model.py`, ported into the kit), strict safetensors load, MPS, float32, `torch.no_grad()`; one window per text box: the box plus 256 px of context each side, clipped to the page, at the page's own scale; image and mask padded to a multiple of 8 (image `reflect`, mask zeros); mask widened with `max_pool2d(2r+1, stride 1, padding r)`; only masked pixels kept. Measured: 0.25-0.45 s a 0.5-megapixel window |

Every first run of a model on the GPU host goes under a watchdog that kills it above 3x its measured peak (12 GB
for the layout model) and starts with one page.

## Global Constraints

- The repository is public: no private hosts, addresses, domains, keys or local paths in code, tests, docs or
  committed results; no copyrighted pages or crops. Results committed to the repo are numbers and repo-free IDs
  (`bj1/p-034`, `c031`) only. Contact sheets stay in the private results folder.
- Configuration, not constants: `VISION_BENCH_ROOT` (models, uv environment, caches, Ray temp, results), and for
  oMLX `BENCH_LLM_URL`, `BENCH_LLM_KEY`, `BENCH_LLM_MODEL`. No defaults name a real host; the URL has no default.
- Reversible: everything the kit creates lives under `VISION_BENCH_ROOT`. `UV_CACHE_DIR`, `HF_HOME`, `TMPDIR`,
  `TORCH_HOME` and Ray's `_temp_dir` point inside it. If Ray still creates `~/.ray`, the run wrapper records whether it
  existed before and removes it afterwards only if the run created it. `rm -rf "$VISION_BENCH_ROOT"` undoes the kit.
- Every downloaded model is pinned by repository, revision and SHA-256, and checked before use.
- **Native third-party code (owner, 2026-12-09):** the pinned PyPI packages and the models run natively on the GPU
  host for C only, inside `VISION_BENCH_ROOT`. Before any model repository's own code (such as manga-ocr-ar's
  `infer.py`) runs, the controller reads it. Weights load from safetensors or ONNX only, never from pickle
  (`torch.load` with `weights_only=True` if a format leaves no choice).
- **Cleanup script (owner, 2026-12-09):** `cleanup.sh` undoes everything the kit created; see Task 1.
- Licences: personal use only, so non-commercial and share-alike licences are acceptable (spec). JMangaBench's terms
  are checked before download; if they forbid local evaluation, skip it and record why.
- Runs on the GPU host need a "heavy:" slot from The-Boss, at most 30 minutes each, naming the model, peak memory and
  whether oMLX or Hermes is affected. Runs that call oMLX also need the "live:" slot.
- Codex writes the code and the unit tests; the controller runs downloads and every benchmark.

## Review Focus

1. A pinned file whose hash differs (a re-uploaded checkpoint) must stop the run, not warn: test in Task 1.
2. Japanese normalisation: full-width and half-width forms, `…` against `...`, and spaces must not count as reading
   errors, while a different kana must: tests in Task 2.
3. A page with no detections, or a crop of a few pixels, must give an empty result row, not a crash or a dropped row
   (dropped rows inflate accuracy): tests in Tasks 3 and 4.
4. oMLX unreachable or refusing images during the Qwen4 reader run: the row records the error and the run continues;
   the report counts errors separately from wrong readings: test in Task 4.
5. A Ray replica that never scales to zero would make "cold start" numbers warm ones: Task 6 checks that the replica's
   process is gone before each cold measurement.

---

### Task 1: Kit skeleton, pins and model fetch

**Files:**
- Create: `tools/vision-bench/pyproject.toml`, `uv.lock`, `README.md`, `bench.sh`, `cleanup.sh`
- Create: `tools/vision-bench/vbench/pins.toml`, `vbench/pins.py`, `vbench/fetch.py`
- Test: `tools/vision-bench/tests/test_pins.py`

**Interfaces:**
- Produces: `vbench.pins.load_pins(path) -> dict[str, Pin]`; `Pin(name, repo, revision, files: dict[str, str])`
  (file → SHA-256); `vbench.pins.verify(pin, root: Path) -> None` raising `PinMismatch(file, expected, actual)`;
  `vbench.fetch.model_dir(name: str) -> Path` (= `$VISION_BENCH_ROOT/models/<name>`, after `verify`).
- Produces: `bench.sh <module> [args]`: sets the environment from Global Constraints, records `~/.ray`'s prior
  existence, runs `uv run --project tools/vision-bench python -m vbench.<module>`, restores `~/.ray`'s state.

Pins (revisions are resolved to commit hashes by `fetch.py --resolve` once, then frozen in `pins.toml`):

| name | repository | files |
|---|---|---|
| `layout-onnx` | `erdeneetemp/koharu-layout-highres-onnx` | `model.onnx` (174,648,069 bytes; SHA-256 must start `b2f8807d` and end `52ea`) |
| `layout-torch` | `mayocream/koharu-layout-highres` at `68077eb` | its safetensors and config |
| `mocr-ar` | `muscgab/manga-ocr-ar-experimental` | weights, `config.json`, `vocab.json`, `infer.py` |
| `baberu` | `genshiai-daichi/baberu-ocr` (v1.2) | its ONNX files and vocabulary |
| `hayai` | `JustANormalTinkerer/hayai-ocr-v2.7-supernova` | the reader only, not its bundled YOLO |
| `lama` | `mayocream/lama-manga` | `lama-manga.safetensors`, `config.json` |
| `paddle-pack` | uchiyomi's `translate-v1` pack, the `bff/src/lib/translate/pin.ts` URL and SHA-256 for linux-arm64 | the recogniser ONNX and its dictionary |

- Produces: `cleanup.sh [--yes]`: dry run by default (prints what it would do); with `--yes`: (1) stops processes
  whose command line contains `VISION_BENCH_ROOT` (SIGTERM, 10 s, then SIGKILL; never by name alone), (2) deletes
  `VISION_BENCH_ROOT`, and `~/.ray` only if the run marker in the root says a kit run created it, (3) checks and
  reports failure if any check fails: no such process, nothing listening on the Ray or Serve ports the kit used,
  the root gone. It refuses an unset or empty `VISION_BENCH_ROOT`, `/`, or `$HOME` itself. Always run it without
  `--yes` first and read the process list and paths it prints; only then run `--yes`. Both modes refuse to kill or
  delete anything unless `.vision-bench-root` is a regular file (not a symlink) in the root itself. `bench.sh`
  writes that marker when it creates the root or adopts an existing empty directory; it refuses an existing
  nonempty unmarked directory, naming `VISION_BENCH_ROOT`.

- [ ] **Step 1: Write the failing tests**: `test_verify_accepts_matching_hash` (a temp file and its real hash),
  `test_verify_rejects_changed_file` (`PinMismatch` names the file and both hashes),
  `test_model_dir_requires_root` (`VISION_BENCH_ROOT` unset raises, with a message naming the variable),
  `test_pins_file_names_no_private_host` (every URL in `pins.toml` is `huggingface.co` or `github.com`);
  `cleanup.sh` tests run it against a temp root with `HOME` set to a temp folder: the dry run deletes nothing; `--yes`
  deletes the root, removes a temp `~/.ray` only when the marker says the kit made it, and refuses `/`, `$HOME` and
  an unset root.
- [ ] **Step 2: Run** `uv run --project tools/vision-bench pytest tools/vision-bench/tests/test_pins.py`: FAIL (no module).
- [ ] **Step 3: Implement** `pins.py`, `fetch.py` (`huggingface_hub.snapshot_download` with `revision` and
  `allow_patterns`, then `verify`), `bench.sh`, and the README (what the kit is, the environment variables, the
  undo command). Dependencies are pinned in `pyproject.toml`: onnxruntime 1.32.0, torch 2.15.0, ray[serve] 2.61.0.
- [ ] **Step 4: Run the tests**: PASS.
- [ ] **Step 5 (controller):** `VISION_BENCH_ROOT=<private root> bench.sh fetch --resolve`, then `bench.sh fetch`:
  every pin verified. Models already in the earlier scratch folder are copied in first and verified, not re-downloaded.
- [ ] **Step 6: Commit** `feat(vision-bench): kit skeleton, pinned model fetch`.

### Task 2: Evaluation sets and reading metrics

**Files:**
- Create: `tools/vision-bench/vbench/sets.py`, `vbench/metrics.py`
- Test: `tools/vision-bench/tests/test_metrics.py`, `tests/test_sets.py`

**Interfaces:**
- Produces: `Crop(id: str, set: str, kind: str, style: str, truth: str, page: str | None, box: tuple[int,int,int,int] | None, image: Path)`.
  `set` is one of `f-bj1`, `jmb-handwritten`, `jmb-stylized`; `kind` is the F label (`caption`, `speech`, `sfx`,
  `sign`); `style` is `stylized` for the F set's 12 stylized captions, else `plain`.
- Produces: `sets.build(caption_dir: Path, pages_dir: Path, out: Path) -> list[Crop]` writes `out/crops.jsonl` and the
  crop images. F crops come from `candidates.json` boxes and `labels.tsv` truths, only kinds caption, speech, sfx and
  sign (noise, mixed and fragment are excluded from reading). `sets.load(out) -> list[Crop]`.
- Produces: `metrics.norm(s: str) -> str` (NFKC, then drop whitespace and the punctuation class `\p{P}`, and map
  `ー`-like dashes to `ー`); `metrics.exact(pred, truth) -> bool` on normalised strings; `metrics.cer(pred, truth) -> float`
  (Levenshtein over normalised characters ÷ truth length, 1.0 when the truth is empty and the prediction is not).

- [ ] **Step 1: Write the failing tests**:
  - `norm('！！') == norm('!!')`, `norm('いてーよー!!') == 'いてーよー'`, `norm('ガ チャ') == 'ガチャ'`,
    `norm('……') == norm('...') == ''`;
  - `exact('エスカレータ', 'エスカレーター') is False`; `cer('エスカレータ', 'エスカレーター') == 1/7`;
  - `cer('', '') == 0.0`, `cer('あ', '') == 1.0`;
  - `test_build_skips_noise_and_keeps_ids`: a two-row fake caption set (one caption, one noise) and a 100×100 page
    gives one crop with id `c000`, `style == 'plain'`;
  - `test_build_marks_stylized`: an id from the stylized list gives `style == 'stylized'`.
- [ ] **Step 2: Run** them: FAIL.
- [ ] **Step 3: Implement.** The stylized list is read from a `stylized.txt` in the caption folder (one id a line),
  written by the controller from the set's README, so no copyrighted content enters the repo. JMangaBench: Step 5.
- [ ] **Step 4: Run** them: PASS.
- [x] **Step 5 (controller): JMangaBench checked 2026-12-09.** `muscgab/JMangaBench_Hard` (revision
  `66ddc4c212779cbe5138252c2bdd83990d72a864`), CC BY-NC-SA 4.0, not gated, "for evaluation only": fine for this
  personal benchmark. 3,015 crops with `crops/metadata.jsonl` (`text`, `visual_style`, `sol_role`, `rating`, ...).
  Sound effects are out of scope, so the kit uses only boxes with `sol_role != "sfx"` and `visual_style != "printed"`,
  and leaves out pages rated `e` or `q`: **`jmb-handwritten`** (`visual_style == "handwritten"`, 410 crops) and
  **`jmb-stylized`** (`decorative_font` or `sfx_lettering` style, 141 crops). Add `sets.add_jmb(root, out)` (pin it in
  `pins.toml` as a dataset: `metadata.jsonl` plus the selected crops), with a test of the row filter on a fixture of
  rows written in the test. `Crop.set` gains `jmb-handwritten` and `jmb-stylized` (replacing the names above).
- [ ] **Step 6 (controller, heavy, Docker on the CPU, ~20 min, oMLX not used):** run the repo's
  `bff/scripts/translate-harness.ts` at `homebase-nightly`'s tip on both page sets, into the private results folder.
  Its logs give the 136 boxed groups (Task 3) and its `.en.jpg` pages give "today's render" (Task 5); the earlier
  `d5784c6b` run was not kept. Check its summary matches PR 5's numbers (boxed 62 and 74) before using it.
- [ ] **Step 7: Commit** `feat(vision-bench): evaluation sets and reading metrics`.

### Task 3: Layout model: speed, bubble masks, captions and sound effects

**Files:**
- Create: `tools/vision-bench/vbench/layout.py`, `vbench/layout_eval.py`, `vbench/rle.py`
- Test: `tools/vision-bench/tests/test_layout_eval.py`, `tests/test_rle.py`

**Interfaces:**
- Produces: `layout.run(model: Literal['onnx-coreml','onnx-cpu','torch-mps'], pages: list[Path], out: Path)` writes
  `out/layout-<model>.jsonl`, one row per page: `{page, W, H, load_s, infer_s, regions: [{cls, score, box, mask_rle}]}`
  in page pixels. Classes `text`, `onomatopoeia`, `bubble`, `panel`; thresholds 0.25, 0.3, 0.5, 0.4 (as in the
  earlier probe). A page with no region gives `regions: []`.
- Produces: `rle.encode(mask: np.ndarray) -> dict` / `rle.decode(d) -> np.ndarray` (COCO-style counts, row-major).
- Produces: `layout_eval.bubbles(rows, groups) -> list[dict]`: for each harness group, the bubble mask with the most
  overlap with the group's source boxes, and `covered` = share of source-box area inside it. `groups` come from a
  harness log folder (`bff/scripts/translate-harness.ts` JSON per page).
- Produces: `layout_eval.captions(rows, crops) -> dict`: per F crop, `found` (a text or onomatopoeia region overlaps the
  crop box by IoU ≥ 0.3, or covers ≥ 50% of it), `as_sfx` (the best match is onomatopoeia), `in_bubble` (its centre is
  inside a bubble mask). Noise candidates (`kind == 'noise'`) are scored for false finds.

- [ ] **Step 1: Write the failing tests**: RLE round trip on a random 37×53 mask; `bubbles` on a synthetic bubble mask
  that covers one group fully and another half (`covered == 1.0` and `0.5`); `captions` on a synthetic row where a crop
  is matched by an onomatopoeia region (`found and as_sfx`), and on an empty `regions` (`found is False`, row kept).
- [ ] **Step 2: Run** them: FAIL.
- [ ] **Step 3: Implement.** ONNX preprocessing as in the earlier probe (longest side 1920, pad white, ImageNet
  mean/std); masks `[300,480,480]` are cropped to the page area and scaled to page size before encoding. `torch-mps`
  loads the original checkpoint through the `rfdetr` package pinned in `pyproject.toml`; if it does not load the
  checkpoint, record that and skip it, don't port it. CoreML's compiled-model cache goes under
  `$VISION_BENCH_ROOT/coreml-cache`.
- [ ] **Step 4: Run** them: PASS.
- [ ] **Step 5 (controller, heavy, ~20 min, oMLX idle):** `layout` on all 209 Black Jack and 214 OpenMantra pages with
  `onnx-coreml`, then 20 Black Jack pages with `torch-mps`. Then `layout_eval` against the baseline harness logs (the
  102 dialogue failures) and the tip run from Task 2 Step 6 (the 136 boxed groups), and against the F set.
- [ ] **Step 6: Commit** `feat(vision-bench): layout model runs and scoring`.

Output for the results: per-page time per back end (first, warm mean, p95, peak memory); share of the 102 failures and
of the 136 boxed groups that get a bubble covering ≥ 90% of their source; caption recall on F (all captions, the 12
stylized, the 3 PaddleOCR missed); share of F sound effects classed onomatopoeia and of F captions wrongly classed
onomatopoeia; noise false finds.

**Results and decision (2026-12-09).** Step 5 ran (CoreML 1.72 s/page, 8.8 GB; PyTorch MPS 0.95 s/page, 5.5 GB on
all 423 pages, identical scores). A retest on the 20-page set (Python 3.14, rfdetr 1.13.1, coremltools 9.1.dev1)
added compiled PyTorch and direct Core ML exports: fp32 routes match the rfdetr 1.7.0 detections exactly
(compiled PyTorch 0.88 s/page, 4.4 GB; Core ML on CPU and GPU 0.90 s/page, 5.0 GB), fp16 routes are ~15% faster but
change detections, and allowing the Neural Engine is slower (1.25 s/page). **Owner's decision:** the layout model runs
as compiled PyTorch fp32 (`torch-mps-compiled`) by default, with direct Core ML fp32 (`coreml-gpu-fp32`) as a
Mac-only option behind a setting. No fp16 route and no ONNX route. Task 6 times both fp32 routes, idle and with oMLX
busy; numbers are in the private results.

### Task 4: Readers

**Files:**
- Create: `tools/vision-bench/vbench/readers/__init__.py`, `readers/paddle.py`, `readers/mocr.py`,
  `readers/baberu.py`, `readers/hayai.py`, `readers/qwen.py`, `vbench/read.py`
- Test: `tools/vision-bench/tests/test_read.py`

**Interfaces:**
- Consumes: `Crop`, `sets.load`, `metrics.exact`, `metrics.cer`, `fetch.model_dir`.
- Produces: `Reader` protocol: `name: str`, `load() -> None`, `read(images: list[PIL.Image.Image]) -> list[str]`.
  `readers.get(name) -> Reader` for `paddle`, `mocr-ar`, `baberu`, `hayai`, `qwen`.
- Produces: `read.run(reader, crops, out, batch: int)` writes `out/read-<name>.jsonl`:
  `{id, set, kind, style, pred, error, exact, cer}` plus one summary row `{load_s, ms_per_crop_batched,
  ms_per_crop_single, peak_gb}`. A reader exception on a batch retries that batch one crop at a time; a crop that
  still fails gets `pred: ''`, `error: <type>`.
- `qwen` reads `BENCH_LLM_URL`, `BENCH_LLM_KEY`, `BENCH_LLM_MODEL` (OpenAI-compatible chat API, one crop per request,
  prompt "Transcribe the Japanese text in this image exactly. Reply with the text only.", thinking off, temperature 0).

- [ ] **Step 1: Write the failing tests** with a fake reader: `test_run_scores_rows` (two crops, one right one wrong:
  `exact` True/False, CER as in Task 2); `test_failed_batch_falls_back_to_single` (the fake raises on batches of 2,
  works on 1: two rows, no error); `test_failing_crop_keeps_row` (raises on one crop: its row has `error` and
  `pred == ''`, the other row is scored); `test_qwen_requires_url` (unset `BENCH_LLM_URL` raises naming it);
  `test_qwen_records_http_error` (a local stub server returning 400 gives rows with `error == 'HTTPError'`).
- [ ] **Step 2: Run** them: FAIL.
- [ ] **Step 3: Implement** the five adapters: `paddle` runs the pack's recogniser through onnxruntime CPU (as on the
  app server); `mocr-ar` uses the pinned `infer.py` on `mps`; `baberu` onnxruntime CoreML; `hayai` transformers on
  `mps`, without its YOLO; `qwen` as above.
- [ ] **Step 4: Run** them: PASS.
- [ ] **Step 5 (controller, heavy, ~25 min, oMLX idle):** before it, read every model's own code
  (`infer.py`, `*_hayai.py`). Load them from the pinned, already-read local files (`model_dir(...)` plus an explicit
  import of the read module), never `trust_remote_code` against the Hub, and run with `HF_HUB_OFFLINE=1` so nothing is
  fetched at load time. Then the four local readers on every crop. Then **(heavy + live,
  ~10 min)** `qwen` on the F crops only.
- [ ] **Step 6 (controller):** for every crop where the two best readers agree with each other but not with the F
  label, look at the crop and fix the label if the label is wrong (the labels were made from single crops by Claude),
  record the fixes in the private set's `label-fixes.tsv`, and rescore.
- [ ] **Step 7: Commit** `feat(vision-bench): reader adapters and scoring`.

Output: per reader and per set (F stylized, F captions, F speech, F sound effects, JMangaBench subsets): exact share,
mean CER, errors; ms per crop batched and single; load time; peak memory.

### Task 5: LaMa on every stylized caption

**Files:**
- Create: `tools/vision-bench/vbench/inpaint.py`
- Test: `tools/vision-bench/tests/test_inpaint.py`

**Interfaces:**
- Consumes: `layout-onnx-coreml.jsonl` rows (Task 3), `rle.decode`, `Crop`.
- Produces: `inpaint.caption_mask(row, box, W, H) -> np.ndarray`: the union of every kept text-class mask overlapping
  `box`, dilated by `round(0.007 * min(W, H))` px (10 px on 1414×2000, as measured), clipped to the panel that holds
  the box's centre when one is found.
- Produces: `inpaint.tier(img, mask) -> Literal['flat','gradient','lama']`: ring of 6 px just outside the mask; `flat`
  if every ring pixel is within 16 levels of the ring's median, `gradient` if that holds after subtracting a fitted
  plane, else `lama`.
- Produces: `inpaint.run(crops, rows, pages_dir, out)` writes `out/inpaint.jsonl` (`{id, tier, window_px, ms}`) and,
  per crop, `out/sheets/<id>.png`: source | today's render (the tip run's `.en.jpg`, Task 2 Step 6) | cleaned.

- [ ] **Step 1: Write the failing tests**: `tier` on a flat grey image (`flat`), a linear ramp (`gradient`), random
  noise (`lama`); `caption_mask` unions two overlapping text masks and dilates by 10 on a 1414×2000 frame (a 1-px dot
  becomes a 21-px square); a crop with no overlapping text mask returns an empty mask and `run` records `tier: 'none'`.
- [ ] **Step 2: Run** them: FAIL.
- [ ] **Step 3: Implement.** `flat` fills with the median; `gradient` uses `cv2.inpaint(..., cv2.INPAINT_TELEA)`;
  `lama` runs the pinned model on `mps` over the window (mask bounds plus 256 px, within the panel), keeping only
  masked pixels.
- [ ] **Step 4: Run** them: PASS.
- [ ] **Step 5 (controller, heavy, ~10 min, oMLX idle):** on the 12 stylized captions and every other F caption on art.
  Judge each sheet by eye: clean, ghost strokes, or damaged art, with one line each in the private results. Confirm
  each judgement on the cleaned image alone, never on the side-by-side only (lesson from p. 34).
- [ ] **Step 6: Commit** `feat(vision-bench): caption cleanup tiers and sheets`.

### Task 6: The chain through Ray Serve, idle and with oMLX busy

> **Owner's ruling (2026-12-09): Ray is dropped.** Three Serve replicas, each with its own Torch/MPS runtime, came to
> about 13–15 GB and tripped the 12 GB cap on the first page; one process is how D's helper would run anyway. With
> one process Ray only adds about 1.5 GB, 27 loopback ports and the `~/.ray` token path. The chain now runs one
> helper process that loads layout, reader and LaMa on its first request and exits after `idle_s` without requests,
> reached over a Unix socket in a 0700 folder under the kit root (no TCP port). The interfaces below are superseded
> by `brief-12.md`; the measurements (cold, warm, idle, translating) are unchanged.
> **Requirement for D's helper:** served over HTTPS on the LAN, every request authenticated with a bearer API key
> (constant-time compare); key, host, port and certificate come from the container's environment or the UI, never
> the repo. The results doc records this and the single-process finding.
> **How (owner, 2026-12-09):** HTTPS comes from the owner's existing reverse proxy, with a LAN-only site in front of
> the helper. The proxy runs on another host, so D's helper listens on a TCP port on the GPU host, bound to its LAN
> address only (or loopback if the proxy can reach it there), never all addresses; address and port come from its
> environment. The API key check is required on every request, not a second guard. The helper needs MPS, so it runs
> natively on the GPU host like oMLX (not a container); how it is kept running (launchd or similar) is D's design.

**Files:**
- Create: `tools/vision-bench/vbench/serve_app.py`, `vbench/chain.py`
- Test: `tools/vision-bench/tests/test_chain.py`

**Interfaces:**
- Consumes: Task 3's layout runner (both owner-chosen fp32 routes: `torch-mps-compiled`, default, and `coreml-gpu-fp32`, Mac-only setting), Task 4's `readers.get(name)`, Task 5's `caption_mask`/`tier` and LaMa.
- Produces: `serve_app.build(reader: str, idle_s: int) -> ray.serve.Application`: deployments `layout`, `reader`,
  `lama`, each `min_replicas=0`, `max_replicas=1`, `initial_replicas=0`, `downscale_to_zero_delay_s=idle_s`, and a
  `page` ingress that runs layout → reader on every text region outside sound effects → cleanup on captions on art.
  Ray dashboard off, `_temp_dir` under `VISION_BENCH_ROOT`, bound to `127.0.0.1`.
- Produces: `chain.run(pages, out, reader, idle_s, load: Literal['idle','translating'])` writes `out/chain-<load>.jsonl`:
  per page `{page, cold, total_s, layout_s, read_s, clean_s}` and footprint samples (sum of RSS of processes whose
  command line contains `VISION_BENCH_ROOT`) at: Ray up, all loaded, idle + 10 s.
- `load='translating'` runs a background client that sends uchiyomi-sized translation requests (a page of OCR text,
  1024-px image attached) to `BENCH_LLM_URL` back to back for the run's length, and records their latency too.
- `chain.wait_cold(handle)` blocks until no replica process of the app exists (checked by command line), timing out
  after `idle_s + 60` s with an error.

- [ ] **Step 1: Write the failing tests**: `wait_cold` with a fake process list that empties after two polls returns;
  with one that never empties raises `TimeoutError`; footprint sums only processes whose command line contains the
  root (a fake list with one foreign `ray` process).
- [ ] **Step 2: Run** them: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them: PASS.
- [ ] **Step 5 (controller, heavy, ~15 min, oMLX idle):** 20 Black Jack pages, reader = Task 4's winner, idle 60 s:
  one cold page after `wait_cold`, then 19 warm; repeat the cold page 3 times.
- [ ] **Step 6 (controller, heavy + live, ~15 min, oMLX translating):** the same with `load='translating'`.
- The `translating` run loads oMLX, part of the live stack: its request is "live:" as well as "heavy:" and names the
  oMLX model, the number of requests, their concurrency and how long the load lasts, and confirms that no real
  translation is in flight (The-Boss, 2026-12-09).
- [ ] **Step 7: Commit** `feat(vision-bench): Ray Serve chain timing`.

### Task 7: Results and verdict

**Files:**
- Create: `tools/vision-bench/vbench/report.py`, `docs/superpowers/research/2026-12-vision-benchmark-results.md`
- Modify: `docs/superpowers/plans/2026-12-08-translated-page-rendering.md` (workstream C: results and verdict; reader
  table: measured columns)
- Test: `tools/vision-bench/tests/test_report.py`

**Interfaces:**
- Consumes: every `*.jsonl` above.
- Produces: `report.render(results_dir) -> str` (Markdown tables: layout, readers, cleanup, chain), with no file
  paths, page images or Japanese source text beyond the ID.

- [ ] **Step 1: Write the failing test**: `render` on a fixture folder holding one row of each kind gives all four
  table headings, and its output contains no `/` path segment matching `^/(Users|private|home|volume)`.
- [ ] **Step 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5 (controller):** write the results doc from `report.render`, add the verdict against the spec's bar:
  D goes ahead if (a) the layout model finds every stylized F caption, (b) a reader reads the stylized captions at
  least as well as PaddleOCR and with mean CER ≤ 0.1, (c) LaMa leaves no ghost strokes on at least 11 of the 12, and
  (d) the warm chain stays under the owner's per-page budget while oMLX translates. Name the reader. If any fails, say
  which, and what would fix it.
  **Owner's ruling (2026-12-09), reader choice:** the readers stay Hayai v2.7 and manga-ocr-ar; no further reader is
  added. The results doc compares the two side by side (per set, exact share, mean CER, ms per crop batched and single,
  load time, peak memory; F is the clean comparison because JMangaBench and manga-ocr-ar share an author) and names
  one, with the other as the runner-up and why. It also records manga-ocr-nar-small (54M) as the fallback if reading
  speed ever becomes the bottleneck, with its published JMangaBench_Hard score (89.95, CER 11.15%) against the two.
  **Owner's rulings (2026-12-09), budget and scope:** (d) passes when, with oMLX translating, a warm page takes
  ≤ 3 s and a cold first page (every replica scaled to zero) ≤ 30 s, on each fp32 layout route. The translating load
  keeps oMLX's server default, thinking on, like real translation. baberu is dropped (Core ML refuses its int8
  decoder; not tried on CPU), with one line in the report.
  **Requirement if Ray goes into the app (The-Boss, 2026-12-09):** token auth on, with `RAY_AUTH_TOKEN_PATH` inside
  a private folder, never `~/.ray`. The benchmark runs with auth off: every Ray port is loopback and runs last
  minutes.
- [ ] **Step 6: Commit** `docs(vision-bench): results and verdict`, open a PR to `homebase-nightly`, and send The-Boss
  "ready: PR <n>".

## Open for the owner (not blocking Tasks 1–5)

- ~~**The speed budget per page**~~ settled 2026-12-09: warm ≤ 3 s, cold ≤ 30 s (Task 7 Step 5).
- **Where the kit lives.** This plan puts it in the fork as `tools/vision-bench/`, because D's helper would grow out of
  it; the helper's home is still an open decision in the assessment.
