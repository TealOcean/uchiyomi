# Vision benchmark results (workstream C), 2026-12-09

Plan: `docs/superpowers/plans/2026-12-09-vision-benchmark.md`. Assessment:
`docs/superpowers/plans/2026-12-08-translated-page-rendering.md` (workstreams C and D). Kit: `tools/vision-bench/`.
All runs are on the GPU host (Apple silicon, Metal), natively, under a physical-footprint watchdog. The full tables
come from `python -m vbench.report RESULTS_DIR` (`bench.sh report`); this page holds numbers, crop IDs and page
names only. Page images, crops, readings and cleaned windows stay in the private results.

## Verdict

**The bar as written is not fully met: (b) and (c) pass, (a) and (d) miss narrowly. Recommended: go ahead with D,
once the owner rules on the two misses below.**

| Bar | Result | |
|---|---|---|
| (a) The layout model finds every stylized F caption | 10 of 12 | **Miss.** Both misses (c206, c207) are the volume's back-cover title on p-208, not story pages. |
| (b) A reader reads the stylized captions at least as well as PaddleOCR, mean CER ≤ 0.1 | Hayai: CER 0.086 (PaddleOCR 0.681) | **Pass.** manga-ocr-ar: 0.116, over the bar. |
| (c) LaMa leaves no ghost strokes on at least 11 of 12 | 11 of 12 clean | **Pass**, with no margin. The failure comes from the caption mask, not LaMa. |
| (d) With oMLX translating: warm page ≤ 3 s, cold first page ≤ 30 s | Cold 14.5–15.1 s; warm median 1.47 s, 16 of 19 pages under 3 s | **Cold passes. Warm misses on 3 caption-heavy pages** (3.2, 6.5 and 8.6 s). |

What would close each miss:

- **(a)** Treat cover and back-cover pages as out of scope (they are not story pages), or accept the two misses. The
  layout model found every stylized caption on story pages (10 of 10).
- **(d)** Cleanup runs LaMa once per caption window, so a page's time grows with its captions: p-033 has 9 and spends
  7.2 s in cleanup. Options for D, none measured yet: batch a page's caption windows into one LaMa call; run cleanup
  while the page's translation request is in flight (oMLX took a median 4.9 s per request in the same run, so the
  page is ready no sooner anyway); or measure the budget per page from the reader's point of view, translation
  included. The old pipeline took 1.06 s per page (mean of the harness timings) and did no cleanup.

**Reader: Hayai v2.7.** Runner-up: manga-ocr-ar. Fallback if reading speed ever becomes the bottleneck:
manga-ocr-nar-small (see Readers).

## Layout

20 Black Jack pages (p-009 to p-028), compared region by region with the original PyTorch model (424 regions).

| Route | Load (s) | Compile (s) | Warm (s/page) | p95 (s) | Peak at 20 pages (GB) | Regions differing |
|---|---|---|---|---|---|---|
| torch-mps | 4.6 | — | 0.921 | 0.959 | 4.24 | 0 |
| **torch-mps-compiled (fp32)** | 9.4 | 4.8 | 0.880 | 0.925 | 4.40 | 0 |
| torch-mps-compiled-fp16 | 9.2 | 4.6 | 0.750 | 0.799 | 4.01 | 9 |
| **coreml-gpu-fp32** | 4.8 | 0.5 | 0.895 | 0.945 | 5.02 | 0 |
| coreml-gpu-fp16 | 4.7 | 0.4 | 0.736 | 0.778 | 3.44 | 11 |
| coreml-all-fp16 (Neural Engine) | 9.4 | 5.1 | 1.253 | 1.301 | 3.65 | 15 |
| onnx-coreml (first export) | 8.2 | — | 1.781 | 1.825 | 8.74 | 2 |

Both fp32 routes match the original exactly. fp16 changes detections near the threshold (compiled fp16 drops four
text regions), so it is not used without caption scoring. Owner's decision: fp32.

Caption set F (Black Jack, 40 captions): 35 of 40 captions found; stylized 10 of 12; none classed as onomatopoeia.

## Readers

Set F (151 crops from Black Jack, the clean comparison: JMangaBench and manga-ocr-ar share an author), by kind:

| Kind / style | n | Hayai exact | Hayai CER | manga-ocr-ar exact | manga-ocr-ar CER | PaddleOCR exact | PaddleOCR CER |
|---|---|---|---|---|---|---|---|
| caption / stylized | 12 | 8 | **0.086** | 7 | 0.116 | 3 | 0.681 |
| caption / plain | 28 | 21 | 0.223 | 22 | 0.230 | 10 | 0.491 |
| speech | 60 | 54 | 0.021 | 55 | 0.032 | 10 | 0.765 |
| sign | 17 | 12 | 0.261 | 11 | 0.237 | 9 | 0.415 |
| sound effect | 34 | 22 | 0.159 | 20 | 0.182 | 1 | 0.966 |

All sets:

| Set | Crops | Hayai exact / CER | manga-ocr-ar exact / CER | PaddleOCR exact / CER |
|---|---|---|---|---|
| F (Black Jack) | 151 | 0.775 / 0.121 | 0.762 / 0.132 | 0.219 / 0.713 |
| JMangaBench handwritten | 410 | 0.851 / 0.052 | 0.873 / 0.049 | 0.317 / 0.492 |
| JMangaBench stylized | 141 | 0.837 / 0.055 | 0.837 / 0.066 | 0.362 / 0.495 |

| | Hayai v2.7 | manga-ocr-ar |
|---|---|---|
| ms per crop, batched | 15.4 | 10.5 |
| ms per crop, single | 62.0 | 27.8 |
| Load (s) | 6.3 | 2.1 |
| Peak footprint alone (GB) | 4.35 | 3.55 |
| In the chain, beside the layout model | +0 GB (shares Torch/MPS) | not run |

**Why Hayai:** it is the only reader under the bar on stylized captions (0.086 against 0.116) and better on F overall;
the JMangaBench sets are close to a tie, and they favour manga-ocr-ar, whose checkpoint was picked on that benchmark.
manga-ocr-ar is faster and lighter, but reading is about 0.2 s of a warm page, so speed doesn't decide it. Licence also
favours Hayai (Apache-2.0, against manga-ocr-ar's CC BY-NC-SA).

**Fallback:** manga-ocr-nar-small (54M parameters), if reading speed ever becomes the bottleneck. Published
JMangaBench_Hard score 89.95 (CER 11.15%), against Hayai's 96.36 and manga-ocr-ar's 90.4% (sound effects) / 89.8%
(handwriting) exact. Not run here.

Qwen4 through oMLX read stylized captions best (10 of 12, CER 0.042) but at 0.2–0.4 s per crop and with runaway
output on sound effects (mean CER 15 from repeated text), on F only; it stays a vision fallback, not the reader.
baberu was dropped: Core ML refuses its int8 decoder, and it was not tried on the CPU.

## Cleanup

287 caption rows: 30 cleaned by LaMa, 10 by a flat fill, 0 by a gradient, 247 with no fill (tier `none`); mean 47 ms per caption,
peak 7.2 GB. On the 12 stylized captions on art, by eye: 11 clean, 1 with ghost strokes, from a mask that missed part
of the lettering.

## Chain

One helper process loads layout, Hayai and LaMa on its first page and exits after 60 s without requests; 20 Black
Jack pages, then 3 cold repeats after an idle exit. p90 interpolates between ranks.

| Route, load | Cold (s, 4 runs) | Warm mean / median / p90 / max (s) | Warm layout / read / clean (s) | Peak (GB) |
|---|---|---|---|---|
| torch-mps-compiled, idle | 13.1 | 1.90 / 1.24 / 3.31 / 7.16 | 0.88 / 0.21 / 0.81 | 9.13 |
| coreml-gpu-fp32, idle | 8.8–8.9 | 1.80 / 1.17 / 3.15 / 6.97 | 0.90 / 0.15 / 0.76 | 11.94 |
| **torch-mps-compiled, translating** | 14.5–15.1 | 2.23 / 1.47 / 3.87 / 8.58 | 1.05 / 0.25 / 0.94 | 8.69 (cap 10) |

Translating load: oMLX `main`, server default (thinking on), one request at a time, 53 requests, all OK, latency
median 4.9 s (2.1–18.3 s). Each request sends a 1024 px page and the page's caption-set lines, which is less text than
a real page. No other client used oMLX during the run.

Cold start, compiled PyTorch: layout 9.3–10.8 s (most of it compiling), Hayai 1.2–1.4 s, LaMa 0.3 s. Core ML loads
the layout model in 4.7 s.

**Memory grows while pages are processed, not at load.** Helper footprint, compiled PyTorch with translation: 5.9 GB
after the first page, 7.3 GB by page 18, 8.1 GB after the two caption-heavy pages. Torch's MPS driver memory follows
it (4.6 to 6.0 GB, rising in steps on large pages: the caching allocator), and MPS allocated memory creeps about 10 MB
a page (1.25 to 1.45 GB). Core ML went from 2.3 GB after loads to 11.4 GB and came within 60 MB of the 12 GB cap, so
it was not run under translation. For D: empty the MPS cache between pages or cap it
(`PYTORCH_MPS_HIGH_WATERMARK_RATIO`), and restart the helper after a set number of pages; not measured yet.

## What D inherits

- **One process, no Ray.** Three Ray Serve replicas each carried their own Torch/MPS runtime (about 13–15 GB
  together) and tripped the 12 GB cap on the first page; one process holding all three models peaks at 6–9 GB. The
  owner dropped Ray.
- **Served over HTTPS with a required API key** (owner). HTTPS comes from the existing reverse proxy, with a LAN-only
  site in front of the helper. The proxy runs on another host, so the helper listens on a TCP port on the GPU host,
  bound to its LAN address only (or loopback if the proxy can reach it there), never all addresses; the key is
  checked on every request. Address, port and key come from the helper's environment, never this repository. The
  helper needs Metal, so it runs natively, like oMLX, not in a container.
- **Memory limits** from the Chain section, and the warm-budget fix from the Verdict.

### Measured on the installed helper (2026-12-09)

Installed with `install.sh` on the GPU host, listening on its LAN address; measured over the LAN with oMLX idle,
three Black Jack pages, then SIGTERM to the front end (the path a menu Stop takes).

| Measure | Result | Live-run target |
|---|---|---|
| Step 1, warm | 1.59 s, 1.80 s, 1.71 s | ≤ 3 s |
| Cold load, first after install | 33.2 s | ≤ 30 s: missed once |
| Cold load, after a restart | 8.0 s | ≤ 30 s |
| Peak worker footprint | 5.91 GiB | ≤ 10 GB |
| SIGTERM to exit, models loaded, idle | 12.20 s | ExitTimeOut 30 s |
| SIGTERM to exit, mid-read | 12.19 s; the read in flight still answered 200 | ExitTimeOut 30 s |

- The first cold load after install misses the 30 s target once: the 8.0 s second load, with the same models after a
  restart, shows the extra time is the first read of the weights and compile caches, not the steady state.
- Both SIGTERM times are the full 12 s drain, because the test never fetched its pages' patches; uchiyomi fetches
  them, so a Stop with nothing pending ends sooner.
- The 20-page run through uchiyomi (patches ready on at least 18 of 20, five pages by eye) runs after the PR lands.
