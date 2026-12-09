# Translated pages: empty bubbles, microscopic text, untranslated lettering — assessment and plan

> **Status (2026-12-09): partly decided and partly done.** This captures the 2026-12-08 assessment of
> `homebase-nightly` at `7710d517`. `homebase-nightly` was rebased onto upstream v0.111.1 on 2026-12-09 (`0d457865`),
> with no change to the translation code. The owner's decisions are under [Decisions](#decisions-for-the-owner).
> Done: C0 (PR 4, `75f37945`), and A and B (PR 5, `d5784c6b`; plan
> `2026-12-09-translate-harness-and-renderer-fixes.md`). F's caption set is labelled and kept outside the repo
> (copyrighted pages). Next: C, the benchmark.

## The problem

Translated pages (Japanese to English) still show three faults after PR #3:

1. **Empty bubbles:** the Japanese is painted over and no English is drawn.
2. **Microscopic English:** the English is drawn but too small to read, sometimes under 1 px.
3. **Untranslated stylized lettering:** outlined, curved or hand-drawn captions (and sound effects, now out of scope)
   stay in Japanese, or are wrecked.

## Where it runs today, and the speed constraint

**This repository is public** (owner, 2026-12-08). Nothing in it, this plan included, names private hosts, addresses,
domains, keys or network layout. Every address, hostname, port, key and model name the work adds is set through the
container's environment or the admin page, with empty or `localhost` defaults; examples use reserved names and
addresses (`example.com`, `192.0.2.0/24`). The deployment's own values live in the owner's private deployment
configuration.

- **Uchiyomi runs on the app server** (a home server without a GPU) in a 2 GB container. OCR (PaddleOCR in
  onnxruntime-web) and drawing run there, on its CPU.
- **Translation runs on oMLX on the GPU host** (an Apple silicon Mac; the measurements below are from an M4 Max)
  through a small proxy that adds only the model name (`main`) and the key. `main` is
  `Qwen4-35B-A3B-oQ8e-mtp`, a vision-language model (`Qwen4MoeForConditionalGeneration` with a `vision_config`).
  With `TRANSLATE_ENGINE_URL` set, uchiyomi turns vision off (`vision` is true only with a local `mmproj`), so the
  model never sees the page.
- **Qwen4 translation is already fast enough** (owner, 2026-12-08). It is not a focus of this plan. (In oMLX, `main`
  has thinking on at reasoning effort `high`. That is noted here only in case translation ever slows down.)
- **The owner's constraint: translation must be super fast.** Docker on a Mac has no GPU, and the app server has neither a
  GPU nor the memory. Heavy vision models therefore run natively on the GPU host, beside oMLX, not in the uchiyomi
  container. oMLX is shared with the live stack (earlier runs slowed about 3× when they competed for it), so its load
  is part of every timing.
- **Licences:** uchiyomi is for personal use only, so non-commercial and share-alike model and dataset licences are
  acceptable.

## How it was measured

- **Harness.** The live `bff/src/lib/translate` code, run in `node:26-alpine3.25` (the production base image, no extra
  fonts), with the pinned `translate-v1` linux-arm64 pack (SHA-256 checked against `pin.ts`). For each page it runs
  OCR (`readPage`), groups the lines into bubbles (`bubblesOf`) and draws them (`renderPage`). A logging copy of
  `render.ts` records, for every bubble group: whether a shape was found, the shape's bounds and centroid, the three
  text spaces tried, the size chosen, the size drawn after any scaling, and whether a later group's paint covers the
  text. The OCR worker also records lines dropped for scoring under `MIN_SCORE`. The harness lives outside the repo
  for now (see workstream A).
- **No translation model is run.** For Black Jack the English is stand-in text, 2.6 times the Japanese length. For
  OpenMantra it is the dataset's own human English for the bubble.
- **Counting rule.** Only real dialogue counts as a failure: a source of 4 or more kana or kanji. The live model
  returns `""` for pure OCR noise, which `prepareTranslation` then skips before painting.

### Test pages

| Set | Pages | Why | Terms |
|---|---|---|---|
| *Give My Regards to Black Jack* vol. 1 (densho810.com/free, `001bj.zip`, a PDF of 1414×2000 JPEGs) | 209 | Real ja scans at high resolution, with outlined captions and sound effects. Official English is also published (`enbj001.zip`) | Free reuse. Credit "Give My Regards to Black Jack / SHUHO SATO". Publishing needs a report to info@densho810.com within a month. Pages stay out of the repo |
| OpenMantra (`github.com/mantra-inc/open-mantra-dataset`) | 214 (5 series, 830×1170) | Bubble boxes with human `text_ja` and `text_en`: measures missed bubbles and OCR accuracy, and gives English of real length | CC BY-NC 4.0. Cite the AAAI 2021 paper. Pages stay out of the repo |
| Manga109-s plus COO plus Manga-Text-Segmentation masks | n/a | Sound-effect polygons and true text masks: the only real test for stylized lettering | Application needed (it asks for personal details: the owner decides). No redistribution |

## Baseline (`7710d517`)

| | Black Jack | OpenMantra |
|---|---|---|
| Bubble groups drawn | 1,142 | 1,438 |
| Dialogue left **blank** or drawn **under 12 px** | 28 (about 2.5%, one every 7 pages) | 74 (about 5%, one every 3 pages) |
| Size drawn, p10 / median (page px) | 21 / 29 | 14 / 21 |
| Groups painted with no text (all sources) | 23 | 29 |
| Groups drawn under 12 px (all sources) | 29 | 62 |
| Shape centroid outside the shape | 7 | 8 |
| Short text outside a bubble left as drawn (`sfx-skip`) | 64 | 50 |
| OCR lines dropped for scoring under 0.5 (2 or more characters) | 58 | 35 |
| Ground-truth texts with no OCR bubble | n/a | 54 of 1,592 (37 are bare `…`, `!` or `あ`) |
| OCR reading equal to `text_ja` (punctuation ignored) | n/a | 951 of 1,119 exact, median similarity 1.0 |

## Root causes

Each is confirmed on real pages in the harness logs. Page numbers are in Black Jack vol. 1 unless marked OM
(OpenMantra).

1. **A "bubble" shape that is not a bubble** (`maskIn`). The flood fill accepts anything of the bubble's colour
   that it can enclose, and the art checks (2% stray pixels, 20 times the text area) miss four cases:
   - **Panel space.** This covers bubbles without a closed outline (at the panel edge) and bubbles inside a white
     panel. Both bubbles and their outlines are wiped (p. 197; OM *balloon_dream* p. 4).
   - **Art reached through a stretched search box.** The fill is seeded from every bubble-coloured pixel in the
     group's whole box, so a box stretched by noise starts the fill inside a face. The face's features are erased
     (p. 18).
   - **Letter insides.** On white lettering with a black outline, the "bubble colour" is the letters' own white, so
     each letter becomes the shape and is filled into a blob (p. 10, p. 34). This is one cause of stylized text
     "not translated".
   - **Tiny shapes.** Areas 1–3 px across are accepted and painted.
2. **Text spaces anchored on the shape's centroid** (`innerRect`, `centredRect`). All three text spaces grow from
   the centroid. On an irregular shape they come out 0–30 px, or zero when the centroid lies outside the shape
   (p. 20: a 29×18 px space, while the source column alone is 58×236 px; p. 17: a finger of art next to the
   centroid).
3. **Paint before placement** (`renderPage`). The shape is painted before any text space is chosen, and
   `if (!chosen) continue` then leaves an empty bubble.
4. **No size floor on scaled text** (`fitText`). Text that does not fit at size 9 is resized to fit the space
   (`fit: 'inside'`) with no lower limit. Drawn sizes reach 0.5–4 px.
5. **Wrong grouping going in** (`bubblesOf` and the OCR score cutoff). Latin noise on a Japanese page (hatching read
   as `MIM` at 0.51) passes `MIN_SCORE = 0.5` and joins a real bubble. Separate bubbles closer than 0.9 times the line
   thickness become one group: this explains most OM cases where the OCR reading differs from `text_ja`. A group
   is also drawn from its first member's shape only (`overlap()` divides by the smaller box, so a small shape inside
   a large one's bounds counts as the same bubble).

The coordinate unit adds to all of these. Sizes are in page pixels, so the 9 px fallback is about 3–4 px on a phone
showing a 2000 px page.

## Is the OCR pack good enough?

Stylized captions are a key goal; sound effects are out of scope (owner, 2026-12-08: they stay as drawn). Today's
model choice does not solve stylized captions.


- **Dialogue: yes.** PaddleOCR PP-OCRv6 small finds about 99% of it and reads 85% exactly. Its errors on dialogue
  are mostly grouping (cause 5), not misreading.
- **Stylized lettering: no, but it is only part of the problem.** Untranslated stylized text comes from four
  places:
  - the deliberate skip of 3 characters or fewer outside a bubble (`render.ts`),
  - lines dropped for scoring under 0.5,
  - cause 1's letter-inside failure,
  - lettering the detector never finds.

  The last cannot be measured without sound-effect ground truth (Manga109-s plus COO). The vision fallback
  (`ocrLooksUnreliable`) only runs with a local model that has vision, so in the live setup it never runs.
- **A dedicated manga OCR is likely needed for stylized text; Qwen4 alone is unproven.**
  manga-ocr-ar-experimental reports, on JMangaBench_Hard, 90.4% exact on sound-effect lettering (1,835 crops) and
  89.8% on handwriting. The checkpoint was picked on that set, so those numbers are optimistic. Qwen4 has no such
  number. General vision models also tend to normalize text, and reading and translating in one step loses the
  source text that keeps names and context consistent. Keep a dedicated reader; choose it by benchmark (workstream C).

| Reader candidate | Runs as | Published result |
|---|---|---|
| PaddleOCR PP-OCRv6 small (current) | ONNX, app server CPU | n/a (OM dialogue: 85% exact) |
| manga-ocr-ar-experimental (koharu's default; CC BY-NC-SA; pin a revision, it is marked experimental) | PyTorch | Hard: SFX 90.4% EM, handwritten 89.8% EM |
| Baberu v1.2 (Apache-2.0) | ONNX | Trained with SFX and handwriting labels; level with a 0.9B manga VLM on JMangaBench_Read |
| Hayai v2.7 (Apache-2.0; leave out its bundled YOLO) | transformers | Read: 95.7% EM; Hard: 96.36 score |
| Qwen4 vision (already on oMLX) | oMLX | None |

## What koharu (`github.com/koharu-rs/koharu`, MIT or Apache-2.0) offers

| Part | Fit for us | Cost and risk |
|---|---|---|
| **Koharu Layout HighRes** (`mayocream/koharu-layout-highres`, Apache-2.0, RF-DETR Seg 2XL at 1920 px). Boxes and masks for text, onomatopoeia, bubble and panel. Bubble mask AP 0.92–0.97, text box AP 0.85, SFX box AP 0.56 | Replaces the guessing behind causes 1–3 with real bubble shapes. Finds sound effects | Published as safetensors only. A third-party ONNX export exists (below). Heavy on CPU. Needs our own pack (the upstream pack holds only PaddleOCR) |
| ONNX export `erdeneetemp/koharu-layout-highres-onnx` (`model.onnx`, 174,648,069 bytes, SHA-256 `b2f8807d…52ea`, opset 17) | Saves us the export. Chunked attention brings peak CPU memory from about 20 GB to about 2.8 GB per page | **Not quantized** (fp32, weights claimed unchanged from original revision `68077eb`, which is still the original's current revision). New account (created 2026-11-19, 0 downloads). Verified only on one random input. Input `[1,3,1920,1920]`; outputs include `masks [1,300,480,480]` (about 276 MB). Likely too big for onnxruntime-web's 4 GB WASM heap, so it probably needs onnxruntime-node. Speed unknown |
| **Text fitting** (`crates/koharu-renderer/src/text/room.rs`, `fit.rs`) | Lines laid in bands inside the real outline, centred on one shared axis. Shrinks no lower than half size, whole words before hyphens, one size held across a page. Fixes causes 2 and 4 without a model | Rust on a GPU (vello). We port the algorithm to TypeScript, not the code |
| **Crop readers** (manga-ocr-ar, Baberu, Hayai) | Read stylized crops; see the reader table above | Need crops from a detector, so they come after the layout model |
| **LaMa manga** (MIT) | Removes lettering from art, screentone and bubble borders, where a flat fill or box looks wrong | Runs in the GPU host's helper on sound-effect crops only |
| **Lettering rules** (`crates/koharu-pipeline/README.md`, `packages/docs/how-it-works/lettering.mdx`) | Measured rules: source fill and outline colours, an outline for text on art, tilt, sizes taken from the source, sound effects shrunk at most to half and kept clear of dialogue, one size for a page's dialogue | Port the rules to TypeScript. Needs a bold display font in the pack |
| Koharu's runtime (libtorch, GPU renderer) | No | Needs a GPU |

## Scope: stylized captions in, sound effects out

- **In scope:** stylized captions. That means text set on the art rather than in a bubble: narration and titles,
  white lettering with a black outline, lettering on screentone or photos, handwritten asides. These must be found,
  read, removed cleanly and replaced with English that is readable and fits the look. Black Jack examples: p. 10 and
  p. 34 (outlined vertical captions on photos), where today's renderer turns the letters into white blobs.
- **Out of scope:** sound effects. They stay as drawn, with no inpainting and no English label. What matters is
  telling them apart from captions: today's rule ("3 characters or fewer outside a bubble stays as drawn") skips
  short captions too, and puts a box over long sound effects. The layout model's `onomatopoeia` class replaces the
  rule.

## Target design for stylized captions (proposed)

All OCR moves off the app server (owner, 2026-12-08). Every page goes through a page-vision helper that runs natively on
the GPU host next to oMLX, and the app server keeps only drawing. **No automatic fallback** (owner, 2026-12-08): when the
helper is configured but unreachable, pages wait in the queue and are translated once it is back, never the old way.
Today's path (PaddleOCR on the app server, the flood fill) stays in the code only as the mode used when no helper is
configured, so removing the helper returns uchiyomi to it.

1. **Find:** the layout model (Koharu Layout HighRes, through onnxruntime CoreML or PyTorch on Metal) gives text,
   sound-effect, bubble and panel masks for the page. Text outside every bubble is a caption. Sound effects are
   dropped. Bubble masks also replace the flood fill in B.
2. **Read:** manga-ocr-ar-experimental (owner's choice, 2026-12-08; pin a revision) reads every text crop, dialogue
   and captions alike, on the GPU. The benchmark confirms its speed and accuracy on our pages; Baberu is the fallback
   if it falls short.
3. **Translate:** Qwen4 through oMLX, as today, with the page as vision context.
4. **Remove:** koharu's three tiers, judged on a ring of untouched pixels just outside the lettering's mask, inside
   its bubble or panel:
   1. one colour (every ring pixel within 16 levels of the ring's median): fill with the median;
   2. a smooth gradient (the same test after removing a fitted gradient): Telea's fast-marching fill (OpenCV);
   3. anything else (art, screentone, lettering crossing an outline): LaMa on the GPU.

   LaMa works on windows at the page's own scale: the lettering plus 256 px of context, windows merged up to about a
   megapixel, never across two panels. Only masked pixels are kept. The mask covers the whole lettering, outline
   included, widened in proportion to the measured outline, not by a fixed 3 px (see the LaMa measurement in D).
   Generative editors (FLUX.3 Klein, Qwen-Image 2.1 Turbo) are koharu's options for hard cases and are not planned.
5. **Draw:** in uchiyomi, with koharu's lettering rules for text on art. Fill and outline colours come from the
   source (white with a black outline stays white with a black outline), with the outline's width in proportion to
   the size. Text without an outline gets one on art. Size comes from the source caption, the source's tilt is kept,
   and vertical captions are widened into horizontal English within their panel, kept off faces and other text.

Uchiyomi on the app server sends the page and gets back regions, masks and cleanup patches. Asking Qwen4 for boxes
(grounding) is tested only as a fallback to the layout model: it is likely slower, and gives boxes, not masks.

## Workstreams (proposed, not decided)

- **A. Bring the harness into the repo.** Add a script under `bff/scripts/` that runs OCR, grouping and drawing over a
  folder of pages and writes the per-group log and a summary. Add `bff/test` regression fixtures built from synthetic
  shapes that copy each root cause, with no copyrighted pages in the repo. This gives the baseline numbers above as
  a before-and-after gate for B to D.
- **B. Renderer fixes, no new model.**
  - Choose the text space before painting, and skip both if none fits (cause 3).
  - Anchor text spaces on the group's own OCR boxes and lay lines in bands inside the shape, using koharu's approach
    (cause 2).
  - Reject shapes that are not bubbles: letter insides (low fill-to-box ratio, colour equal to the strokes),
    panel-sized areas, shapes of a few pixels, and seeds outside the source lines' content boxes (cause 1).
  - Set a readable size floor relative to the page size; below it, use a caption box over the source text instead
    of scaling (cause 4).
  - Keep low-score Latin lines out of `ja` bubbles, and tighten bubble merging (cause 5).
  - Bump `RENDER_VERSION`.
  - **Make `translateRender.test.ts` font-independent.** Two of its tests ("padded large lettering does not force
    English into a scaled strip", "ordinary words stay whole when they fit at a readable size") measure drawn ink
    with no font pack (`NO_FONTS`), so they depend on the system's fallback font. In `node:26-alpine3.25`, which
    installs no fonts (nor do uchiyomi's images), they fail on `7710d517` and after the 2026-12-09 rebase alike
    (ink 12 px against the expected 25; `word-char` against `word`). Give the tests a fixed bundled font so they
    measure the same everywhere, and re-derive the expected values with it.
- **C0. Vision for the external model (cheap, first).** Uses the live oMLX, so each run needs the owner's go.
  - **Change.** Today `vision` is true only with a local `mmproj` (`llm.ts`), so through
    `TRANSLATE_ENGINE_URL` the page is never sent. Let the external engine declare vision (for example a
    `TRANSLATE_ENGINE_VISION` setting), so pages that `ocrLooksUnreliable` flags are sent at 640 px wide, as for a
    local large model. In the baseline runs that is 26 of 204 Black Jack pages and 12 of 210 OpenMantra pages.
    Expected gain: better translations of garbled OCR and more context. It does not fix empty or tiny bubbles, or
    lettering the OCR missed. Before keeping it, compare the translations on a handful of those 26 Black Jack pages
    with and without the page, and check that the proxy passes requests of that size.
  - **Done 2026-12-09:** uchiyomi PR 4 (merge `75f37945`): `TRANSLATE_ENGINE_VISION`, 1024 px, text-only retry.
    Homelab PR 77 sets it and raises the proxy limit to 4m.
  - **Measured 2026-12-09** (8 of the 26 pages, uchiyomi's own prompt code against the live `main`, no thinking):
    - The page helps where OCR garbled a caption: on p. 110 (金子敏夫(75歳)の容体が急変), text only invents a name and
      an age ("Yanagisawa (Bansui)"); with the page at 640 px the age is right but the name is not ("Kanai Tsutomu");
      **at 1024 px it reads "Kaneko Toshio (age 75)", which is right.** On p. 147 a misread sound effect (パチ, a
      clap) stops being a line of dialogue ("T-thank you..." becomes a sound).
    - It does not fix every misread: p. 16's いてーよー!! ("it hurts!!", OCR'd as いてよー) is wrong both ways.
    - Cost on flagged pages only: +0.3–0.6 s at 640 px, about +1.5 s at 1024 px, +4 s at full size.
    - **Use 1024 px.** Full size read the name wrong again and is twice as slow.
    - **The proxy's `client_max_body_size` is 1m** (homelab `translate-proxy/nginx.conf`): a 1024 px page is about
      0.3–0.5 MB of JPEG, 0.4–0.65 MB as base64, so it fits, but a dense page could come close. Raise the limit
      (and `client_body_buffer_size`) to 4m with the change.
    - **Guard:** if the request with the page fails, retry the page as text only. On 2026-12-08 the live model
      refused every image (400 "Could not process image", from an outdated Splash process that a model reload
      fixed); without the guard every flagged page would have failed.
- **C. Speed and accuracy benchmark on the GPU host (assessment only; each run needs the owner's go, since it shares the
  machine with the live stack).**
  - Layout model: check the ONNX export's SHA-256, then time it per page on the GPU (onnxruntime CoreML, and PyTorch
    on Metal). Compare its bubble masks with the flood fill on the 102 baseline failures. Measure caption recall
    against PaddleOCR on the caption test set (F), and how well it separates captions from sound effects. Optionally,
    compare against the original PyTorch model on 3–4 pages.
  - Readers: the five candidates in the reader table, on caption crops. That means JMangaBench's non-printed and
    handwritten subsets and the F set. Measure accuracy and time per crop on the GPU host.
  - LaMa: quality and time per caption crop on art, against the rounded box used today.
  - Optionally, Qwen4 grounding against the layout model.
  - Run the timing through the Ray Serve helper on the GPU host, natively, so the numbers match the service. Include a
    cold start after an idle stop.
  - Output: one table of per-page time for the whole chain against the owner's budget, plus confirmation of the
    reader.
  - **Results 2026-12-09** ([results](../research/2026-12-vision-benchmark-results.md)): (b) and (c) pass, with
    Hayai v2.7 as the reader (stylized captions CER 0.086) and manga-ocr-ar as runner-up. (a) finds 10 of 12 stylized
    captions; both misses are the back-cover title. (d): cold 15 s, warm median 1.5 s with oMLX translating, but 3 of
    19 caption-heavy pages take 3.2–8.6 s, all in cleanup. Recommended: go ahead with D after the owner rules on
    those two misses. Ray Serve was dropped for one helper process.
- **D. Page-vision helper on the GPU host (only if C passes).** Design below.

#### D: helper design (Ray Serve, native on the GPU host)

> **Superseded in part (2026-12-09):** Ray Serve is dropped; the helper is one process holding all three models, with
> Hayai v2.7 as the reader, served over HTTPS through the existing reverse proxy with a required API key. See the
> benchmark results' "What D inherits".

- **Why native:** Docker on a Mac runs Linux VMs, which can't reach Metal (Docker Desktop and OrbStack have no GPU passthrough, and
  Podman's Vulkan route doesn't serve PyTorch or onnxruntime models). In Docker on the CPU, the layout model is the
  slow case. So the helper runs natively, like oMLX.
- **Owner's requirement (2026-12-08):** memory may rise while pages are being processed, but the helper must give it
  back when idle, not hold it permanently. Measured: dropping the models inside a running Python process gives back
  only about two-thirds of it (9.2 GB working, 3.4 GB still held), so **only ending the model's process frees it all**.
- **Service: Ray Serve** (Apache-2.0, 2.61.0) in a `uv`-managed Python environment with a lockfile, started by
  launchd. Three deployments, each its own process on the GPU:
  - the layout model (Koharu Layout HighRes, onnxruntime CoreML, with CoreML's compiled-model cache on disk),
  - manga-ocr-ar-experimental (PyTorch MPS),
  - LaMa (manga fine-tune, PyTorch MPS; captions on art only).

  Each deployment has `min_replicas=0`, `max_replicas=1`, `initial_replicas=0`, and `downscale_to_zero_delay_s`
  of 5 minutes (to tune). A request that finds no replica starts one at once (Ray's cold-start path skips the
  upscale delay); after the idle delay Ray shuts the replica down and kills its process. Ray's dashboard is off.
  One page endpoint calls the three in order, with a key check like the translation proxy's, and a LAN hostname
  like oMLX's.
- **Request and response:** the app server sends the page JPEG (0.8–2.5 MB, 10–30 ms on gigabit). It gets back regions
  (bubble, caption or sound effect; box; compressed mask; reader text; fill and outline colours; tilt) and PNG cleanup
  patches for captions on art, tens of KB in all.
- **Alternatives considered (2026-12-08):**
  - *Our own helper with a model child process* (the helper starts a process that loads the models and lets it exit
    after N idle minutes): the leanest (tens of MB when idle, no framework), at the cost of about 50–80 lines of
    lifecycle code we own. **Kept as the fallback** if Ray's idle footprint or behaviour is unwelcome.
  - *LocalAI* (idle watchdog kills each backend's process): works, but needs three custom gRPC backends, OCR squeezed
    into the chat API, a dummy prompt for inpainting, results only as URLs, and output files it never deletes.
  - *LitServe* (the first prototype): no idle unload; models stay loaded until the process exits.
  - *llama.cpp / ggml*: no support for these models without hand-porting each (an RF-DETR port, `rf-detr.cpp`,
    exists but is unbenchmarked at our size; LaMa needs FFT, which ggml lacks).
  - Also ruled out: TorchServe (archived), Triton (no macOS), BentoML (scale-to-zero only in its cloud), Xinference
    and GPUStack (no arbitrary models). Koharu's own Rust/libtorch ports of all three models are noted for later.
- **Measured on the GPU host, 2026-12-08:**

  *Ray Serve trial* (three deployments as above, idle delay 20 s for the test; p. 10 for layout and OCR, a
  560×1350 window of p. 34 for LaMa; footprints include GPU memory):

  | Moment | Footprint of all Ray processes |
  |---|---|
  | Ray running, no model loaded | **0.84 GB** (Ray's own processes, always on) |
  | All three loaded and working | **12.2 GB** (layout 7.0, OCR 2.3, LaMa 2.1) |
  | 23 s after the last request | **0.76 GB**; all three model processes had exited |

  | Step | First start ever | After an idle stop | Warm |
  |---|---|---|---|
  | Layout, per page (CoreML) | 39 s (36 s one-off compile) | **10.2 s** (7.3 s load, 2 s page) | **1.7 s** |
  | OCR, 7 crops (`mps:0`) | 2.6 s | **1.9 s** | **0.13 s** |
  | LaMa, one 560×1350 window (MPS) | 3.3 s | **1.9 s** | **0.25 s** |

  So the first page after an idle stop takes about 14 s, then about 2 s a page plus LaMa where needed. Translation is
  a background queue with prefetch, so only the first page of a reading session waits. CoreML's compiled model must
  be cached in the helper's own folder, or every cold start pays the 36 s compile.

  *Earlier single-process prototype* (LitServe, 20 Black Jack pages over HTTP on loopback, oMLX loaded but idle):

  | Step | Result |
  |---|---|
  | Layout model, onnxruntime CoreML (GPU and Neural Engine) | **1.59 s per page** warm (1.53–1.63). 4.7 GB at peak |
  | Layout model, CPU only (for comparison) | 7.8 s per page, 6.2 GB at peak. Docker on the CPU would be at least this slow |
  | manga-ocr-ar, PyTorch MPS | **~10 ms per crop** batched (20 ms one at a time). 0.1–0.4 s per page for the layout model's 6–12 text blocks. 1.2 GB |
  | Layout and OCR round trip | **1.79 s per page on average, 1.98 s at most** |

  manga-ocr-ar against PaddleOCR on 466 Black Jack line crops: 298 identical. Most differences are full- versus
  half-width punctuation (`！！` against `!!`). The real ones favour manga-ocr-ar: sound effects (`EHA` → `ガチャ`,
  `n-` → `シャコーン`), furigana (`えじ3` → `さいとうえいじろう`), `80が` → `80%が`, `エスカレータ` → `エスカレーター`.

  *LaMa* (manga fine-tune, `mayocream/lama-manga`, PyTorch MPS): the whole network runs on the GPU (it ran with CPU
  fallback disabled, so the FFT operations are supported). About 0.25–0.45 s per 0.5-megapixel window, up to 0.9 s
  for 1.9-megapixel windows. Quality on p. 10 and p. 34, with masks from the layout model's text class:
  - Where the mask covers the lettering, LaMa rebuilds screentone and buildings convincingly, far better than today's
    white blobs.
  - **The mask must cover the outline.** Widened by 3 px or 6 px, outlined lettering leaves ghost strokes; **at 10 px
    (on these 1414×2000 pages) they are gone** apart from one speck. Time does not change with the width. The service
    widens in proportion to the measured outline instead of by a fixed amount.
  - On p. 34 all three caption columns, outlined ones included, were masked and removed. (An earlier reading of a
    side-by-side crop said one column was missed; a crop of the LaMa output alone showed it was not.) The layout model
    covers those columns with overlapping text blocks (one at 0.60 spanning two columns, one at 0.26), so caption
    masks are built from every kept text block's mask, not one block per caption.

  Not yet measured: the layout model through PyTorch on Metal (might beat CoreML), fp16 or lower-resolution
  variants, and timing while oMLX is busy translating.
- **Earlier estimates (kept for reference):**
  - layout model: about 0.5–3 s,
  - reader: about 10–50 ms per crop,
  - LaMa: about 0.1–0.3 s per caption on art (0–2 per page),
  - translation: unchanged.

  Taking OCR off the app server saves about 1 s or more per page there. The helper and Qwen4 take turns on the GPU host, and
  translation is already a background queue, so the cost shows as pages arriving later. Prefetching the next pages
  hides it. The helper's output is stored with the translation, so redrawing a page never calls the GPU host again.
- **When the helper is down:** no fallback (owner, 2026-12-08). With `TRANSLATE_VISION_URL` set, a page whose helper
  call fails stays queued and is retried with backoff; the reader shows it as pending, and the admin page shows the
  helper's status. Without `TRANSLATE_VISION_URL`, uchiyomi uses today's path, so the helper can be removed.
- **Fork changes (uchiyomi `bff`):**

  | File | Change |
  |---|---|
  | `translate/vision.ts` (new) | Helper client: types, timeouts, health check, retry while down |
  | `translate/pages.ts` | Regions from the helper (sound effects dropped). New fields in `page_translations.regions` (JSONB). Bump `PIPELINE_VERSION` |
  | Patch storage (new) | Cleanup patches persist like translations (`/cache` is deletable): a bytea table with a migration, or files under `/data` (to decide) |
  | `translate/render.ts` | Use stored masks when present (the flood fill stays for old pages). Paste in the patches. Caption drawing in a new module (E). Pango has no text outline, so the outline is made by thickening the text's shape, or captions are drawn as SVG text with an outline |
  | `translate/engine.ts`, settings | `TRANSLATE_VISION_URL`; helper status on the admin page |
  | `translate/llm.ts` | C0: the external model can declare vision |
  | Tests | Client parsing, drawing with masks, helper down (page stays queued, no old-path translation), no helper configured (today's path), the A harness |

  New logic goes in new files, to keep rebases of `homebase-nightly` onto upstream small.
- **Configuration, not constants:** uchiyomi reads the helper's address and key from `TRANSLATE_VISION_URL` and
  `TRANSLATE_VISION_KEY` (container environment), shown and overridable on the admin page like the translation
  engine's settings. The helper reads its listen address, port, key, launchd label and install root from its own
  environment or `install.sh` arguments; no default names a real host or domain (the label defaults to
  `uchiyomi-vision`).
- **Outside the fork:** where the helper's code lives is open (a folder in this repo, or a separate repo); if it is
  here, the same public-repository rule applies. The deployment's private configuration sets `TRANSLATE_VISION_URL`
  and the key and gives the helper a hostname. The helper is updated with `uv sync` and a launchd restart.
- **Install and uninstall (owner's requirement, 2026-12-08: trying it out must be fully reversible).** The helper
  ships `install.sh` and `uninstall.sh`, and nothing it creates lives outside the places below.
  - **One root for everything:** `~/Library/Application Support/uchiyomi-vision/` holds the code, the `uv`
    environment, the model weights, CoreML's compiled-model cache, and Ray's temporary folder. `install.sh` points
    `UV_CACHE_DIR`, `HF_HOME` and Ray's `_temp_dir` there, so nothing lands in `~/.cache`, `/tmp/ray` or another
    shared cache. Logs go to `~/Library/Logs/uchiyomi-vision/`. The only other file is the launchd plist,
    `~/Library/LaunchAgents/<label>.plist` (label configurable). No Homebrew packages, no system Python changes,
    nothing under `/usr/local` or `/Library`.
  - **Ray writes outside its temp folder too:** in the trial, Ray 2.61 also created `~/.ray/auth_token`. Prefer a
    setting that moves it into the root; if there is none, `install.sh` records whether `~/.ray` existed before, and
    `uninstall.sh` removes it only if the install created it.
  - `install.sh` writes `install-manifest.txt` in the root: every path it created, the launchd label and the port.
  - `uninstall.sh` reads the manifest and, by default, only prints what it would do; `--yes` does it:
    1. `launchctl bootout gui/$UID/<label>` and wait up to 30 s for its processes to end;
    2. stop any process left whose command line contains the root path (proven ours: never by name alone, since
       other Ray or Python processes may run on the GPU host), first with SIGTERM, then SIGKILL;
    3. delete the plist, the root and the log folder;
    4. check, and report failure if any check fails: no process with the root in its command line, nothing
       listening on the port, `launchctl print` no longer finds the label, none of the paths exist. It also prints the
       memory footprint before and after.
  - **Undoing the rest by hand** (listed in the helper's README, since they live elsewhere): the deployment's
    `TRANSLATE_VISION_URL` setting and hostname entry (removing them sends uchiyomi back to today's path, which is the mode
    with no helper configured), and, optionally, uchiyomi's stored helper regions and patches (harmless if left; translations made
    with them stay valid).
  - **Proof:** before first use on the GPU host, run `install.sh` then `uninstall.sh --yes` with a test label, port and root
    under a temporary folder, and confirm every check in step 4 passes and the listed paths are gone.
- **E. Caption lettering in the renderer.** Port koharu's rules for text on art (source fill and outline, outline on
  art, size from the source, tilt, widening vertical captions within the panel, staying clear of faces and other
  text). Add a display font. Replace the "3 characters or fewer" rule with the layout model's sound-effect class.
  - **Renderer: switch text drawing from sharp/Pango to `@napi-rs/canvas` (Skia)** (owner, 2026-12-08). Pango through
    sharp has no outlines and wraps only into rectangles with its own line breaks, so it can't fit text to a bubble's
    shape or draw outlined captions. Sharp stays for decoding, resizing, compositing and JPEG output. Dialogue moves
    to the new renderer too, so there is one text engine.
  - **Layout is ours, with koharu's rules** (`koharu-renderer`'s README): text fills the bubble's or caption area's
    mask, every line count it holds is tried and the cheapest fit wins, lines are balanced and centred on one axis,
    the size shrinks to at most half the starting size and grows to the largest that fits, a word is hyphenated
    only if that makes the text at least a tenth larger, and the outline is drawn under the fill. B's size floor
    still applies.
  - **Why this library** (compared 2026-12-08): prebuilt Alpine (musl) builds for x64 and ARM, no install script, no
    system libraries; 1.2.1 released 2026-11-25. Its runner-up, skia-canvas, adds built-in wrapping and letters as
    vector paths, which our own layout doesn't need. node-canvas is Cairo with the same Pango; canvaskit-wasm is
    slower; satori/resvg is built for social cards. Koharu's own renderer needs a GPU, which the app server lacks.
  - **Measured on the GPU host (scratch probe, 2026-12-08):** 30.7 MB installed (Alpine x64; sharp's libvips is 17.4 MB);
    50 page draws with 8 outlined, tilted lines each took 26 ms a page and left the process at 79 MB, against
    67 ms and 105 MB for today's Pango drawing without outlines. Kerning is applied (`AV` measures 103.5 px at
    100 px, against 109.0 for the letters apart), `measureText` gives ink bounds, and font fallback works.
  - **First step: check it in the real uchiyomi container** (Alpine, the app server's CPU): install the package, register
    the pack fonts (Comic Neue and the Noto fallbacks), draw one outlined caption and one dialogue bubble, and compare
    time and memory with today's renderer. Stop and report if the package doesn't load there.
- **F. Caption test set (needed to measure C to E).** Hand-label the stylized captions in Black Jack vol. 1 (boxes,
  Japanese, and whether they are outlined, on art, or handwritten), and add JMangaBench's non-printed and handwritten
  subsets (public; terms to check). Manga109-s is optional.

## Acceptance (to be confirmed)

Measured by A on both sets:
- No dialogue group painted without text.
- No drawn text under the size floor.
- No art outside a bubble painted (checked by eye on the 102 baseline failures).
- Every stylized caption in the F set is found, read (accuracy target set after C), removed without a box over the art,
  and drawn in its source's colours at a readable size. Sound effects are untouched.
- The p10 drawn size does not drop.
- `fit` outcomes do not drop by more than 1%.

## Decisions for the owner

**Decided (2026-12-08):**
- **Order of work:** C0, then A and B, with F alongside them; then C; then D and E.
- **Scope:** sound effects are out of scope and stay as drawn; stylized captions are in scope and must come out right.
- **Helper:** Ray Serve with scale-to-zero, on the GPU host; our own helper with a model child process is the fallback
  design. Installing it must be fully reversible (`uninstall.sh`).
- **No automatic fallback** to today's path while the helper is configured; today's path remains the mode with no
  helper configured.
- **Renderer:** `@napi-rs/canvas` (Skia) with koharu's lettering rules, in E.
- **Public repository:** no private hosts, addresses, domains or keys; all of them configurable through the container
  environment or the admin page.

**Still open:**
1. Go for C0 (a handful of pages with and without vision, through the live oMLX), and for C on the GPU host: its
   length and slot, whether to include the PyTorch check, and whether to include Qwen4 grounding.
2. For F: hand-labelling the Black Jack captions is the proposal. Manga109-s is optional (the application asks for
   the owner's personal details).
3. The speed budget: extra time per page that is acceptable, or "the next page is always ready when it's turned to"
   (prefetch).
4. The size floor for B, in display terms (for example, at least N px on a phone showing the page at fit width).
5. Where the helper's code lives, its idle delay (5 minutes proposed), and where cleanup patches are stored (a bytea
   table or files under `/data`).
