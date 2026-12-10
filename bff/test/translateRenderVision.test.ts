// Translated pages drawn from the page-vision helper's regions (lib/translate/renderVision.ts, workstream D): dialogue
// is set inside the bubble's own shape after its lettering is erased (no flood fill), a caption's cleanup patch is
// pasted before its English is lettered on the art; a caption without a patch gets a canvas box,
// and sound effects are left as drawn. Synthetic pages only (sharp); the bundled test font, as translateRender uses.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import sharp from 'sharp';
import { renderPage, type GroupReport, type Region } from '../src/lib/translate/render';
import { BLOCK_PAD, drawTranslated, renderVisionPage } from '../src/lib/translate/renderVision';
import type { Patch, Rle, VisionData } from '../src/lib/translate/vision';

const W = 400, H = 300;
const FONTS = path.join(__dirname, 'fixtures', 'fonts');
type Box = [number, number, number, number];

/** A mask as the helper sends it: row-major alternating counts, starting with a run of zeros. */
function rle(inside: (x: number, y: number) => boolean): Rle {
  const counts: number[] = [];
  let run = 0, cur = false;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = inside(x, y);
    if (v !== cur) { counts.push(run); run = 0; cur = v; }
    run++;
  }
  counts.push(run);
  return { size: [H, W], counts };
}

const BARS: Box[] = [[135, 125, 265, 140], [145, 160, 255, 175]];
const inBox = (x: number, y: number, b: Box, pad = 0) => x >= b[0] - pad && x < b[2] + pad && y >= b[1] - pad && y < b[3] + pad;
const onBars = (x: number, y: number, pad = 0) => BARS.some((b) => inBox(x, y, b, pad));
/** The ellipse around the bars: e < 1 inside, the outline drawn where 0.94 < e < 1.06. */
const ell = (x: number, y: number) => ((x - 200) / 120) ** 2 + ((y - 150) / 70) ** 2;
const inShape = (x: number, y: number) => ell(x, y) < 0.92;
const inInk = (x: number, y: number) => onBars(x, y, 3);

/**
 * The page as raw RGB: white, or a horizontal grey ramp for art; with `bubble`, an ellipse outline with a gap on its
 * left (a flood fill from the text leaks out through it) and faint dots inside it (a painted shape would wipe them).
 */
function pageRaw(opts: { bubble?: boolean; art?: boolean }): Buffer {
  const d = Buffer.alloc(W * H * 3, 255);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    let v = opts.art ? 120 + Math.round(x / 4) : 255;
    if (opts.bubble) {
      const e = ell(x, y);
      if (e > 0.94 && e < 1.06 && x > 100) v = 0;
      else if (e < 0.9 && x % 8 === 0 && y % 8 === 0) v = 210;
    }
    if (onBars(x, y)) v = 0;
    d[i] = d[i + 1] = d[i + 2] = v;
  }
  return d;
}
const encode = (raw: Buffer, format: 'png' | 'jpeg' = 'png') => {
  const img = sharp(raw, { raw: { width: W, height: H, channels: 3 } });
  return format === 'jpeg' ? img.jpeg({ quality: 95 }).toBuffer() : img.png().toBuffer();
};
const rawOf = async (bytes: Buffer) => sharp(bytes).removeAlpha().raw().toBuffer();
/** Bytes that differ (a count, so a failure doesn't print two whole pages). */
const differing = (a: Buffer, b: Buffer) => { let n = Math.abs(a.length - b.length); for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) n++; return n; };

function vision(cls: VisionData['cls'], o: Partial<VisionData> = {}): VisionData {
  return { id: 'r0', cls, ...(cls === 'sfx' ? {} : { shape: rle(inShape) }), ink: rle(inInk), blocks: BARS,
    fill: [0, 0, 0], outline: null, tilt: 0, ...o };
}
const region = (o: Partial<Region> = {}): Region => ({ box: [135, 125, 265, 175], lines: BARS, text: 'Hello there', source: 'こんにちは世界です', letter: 15, ...o });

test('dialogue: its lettering is erased to the bubble\'s background and the English is set inside its shape, with no flood fill', async () => {
  const beforeRaw = pageRaw({ bubble: true });
  const before = await encode(beforeRaw);
  const report: GroupReport[] = [];
  const out = await renderVisionPage(before, [region({ vision: vision('bubble') })], [], 'en', FONTS, report);
  assert.equal(out.contentType, 'image/png');
  const after = await rawOf(out.buffer);
  assert.equal(report.length, 1);
  const rect = report[0].textRect;
  assert.ok(rect, 'the English was drawn');
  assert.equal(report[0].outcome, 'fit');
  let textInk = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    const changed = after[i] !== beforeRaw[i] || after[i + 1] !== beforeRaw[i + 1] || after[i + 2] !== beforeRaw[i + 2];
    if (!inShape(x, y)) { assert.ok(!changed, `pixel ${x},${y} outside the shape changed`); continue; }
    const underText = inBox(x, y, rect!);
    if (underText) { if (after[i] < 100) textInk++; continue; }
    // Not under the English: lettering is now the bubble's white; everything else (the dots) is as drawn.
    if (inInk(x, y)) assert.equal(after[i], 255, `ink pixel ${x},${y} not erased`);
    else if (!onBars(x, y, BLOCK_PAD)) assert.ok(!changed, `pixel ${x},${y} in the shape but not the ink or a text block was painted (a flood fill or box)`);
  }
  assert.ok(textInk > 20, `text ink ${textInk}`);
  assert.ok(inShape(rect![0], rect![1]) && inShape(rect![2] - 1, rect![3] - 1), 'the text sits inside the shape');
});

test('lettering the ink mask missed inside a text block is erased too (a clipped column comes out the same)', async () => {
  // The helper's ink covers only the first bar, as when a sound-effect box elsewhere clips a column out of it.
  const before = await encode(pageRaw({ bubble: true }));
  const whole = await renderVisionPage(before, [region({ vision: vision('bubble') })], [], 'en', FONTS);
  const clipped = await renderVisionPage(before, [region({ vision: vision('bubble', { ink: rle((x, y) => inBox(x, y, BARS[0], 3)) }) })], [], 'en', FONTS);
  assert.equal(differing(await rawOf(clipped.buffer), await rawOf(whole.buffer)), 0, 'the page with the clipped ink differs from the whole one');
});

test('art in the bubble beside the text survives the text-block erase', async () => {
  // A small drawn mark (a heart, sweat drops) inside the shape, just clear of the padded text blocks.
  const mark = (x: number, y: number) => x >= 272 && x < 284 && y >= 140 && y < 152;
  const raw = pageRaw({ bubble: true });
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mark(x, y)) { const i = (y * W + x) * 3; raw[i] = 40; raw[i + 1] = 40; raw[i + 2] = 40; }
  assert.ok(inShape(272, 140) && inShape(283, 151) && !onBars(272, 140, BLOCK_PAD), 'the mark is in the shape and clear of the blocks');
  const report: GroupReport[] = [];
  const out = await rawOf((await renderVisionPage(await encode(raw), [region({ text: 'Hi', vision: vision('bubble') })], [], 'en', FONTS, report)).buffer);
  const rect = report[0].textRect!;
  let kept = 0, total = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mark(x, y) && !inBox(x, y, rect)) { total++; if (out[(y * W + x) * 3] === 40) kept++; }
  assert.ok(total > 50, `the mark is mostly clear of the English (${total} px)`);
  assert.equal(kept, total, 'pixels of the mark were erased');
});

test('a bubble without a translation is left as drawn', async () => {
  const beforeRaw = pageRaw({ bubble: true });
  const out = await renderVisionPage(await encode(beforeRaw), [region({ text: '', vision: vision('bubble') })], [], 'en', FONTS);
  assert.equal(differing(await rawOf(out.buffer), beforeRaw), 0);
});

test('a JPEG page drawn from helper regions stays a JPEG of the same size', async () => {
  const before = await encode(pageRaw({ bubble: true }), 'jpeg');
  const out = await renderVisionPage(before, [region({ vision: vision('bubble') })], [], 'en', FONTS);
  assert.equal(out.contentType, 'image/jpeg');
  const meta = await sharp(out.buffer).metadata();
  assert.deepEqual([meta.format, meta.width, meta.height], ['jpeg', W, H]);
});

/** A solid green, fully opaque patch covering more than the caption's box. */
const PATCH_AT = { x: 100, y: 100, w: 200, h: 100 };
const greenPatch = async (regionId = 'r0'): Promise<Patch> => ({
  regionId, ...PATCH_AT,
  png: await sharp({ create: { width: PATCH_AT.w, height: PATCH_AT.h, channels: 4, background: { r: 0, g: 200, b: 0, alpha: 1 } } }).png().toBuffer(),
});
const isGreen = (d: Buffer, x: number, y: number) => { const i = (y * W + x) * 3; return d[i] < 30 && d[i + 1] > 170 && d[i + 2] < 30; };

test('caption with a patch: the patch is pasted at x, y and the English sits on the art', async () => {
  const before = await encode(pageRaw({ art: true }));
  const report: GroupReport[] = [];
  const out = await renderVisionPage(before, [region({ text: 'This is a caption', vision: vision('caption') })], [await greenPatch()], 'en', FONTS, report);
  const after = await rawOf(out.buffer);
  // Away from the English the patch shows; there is no caption-box fill.
  for (const [x, y] of [[100, 100], [299, 100], [100, 199], [299, 199], [110, 150], [290, 150]] as const)
    assert.ok(isGreen(after, x, y), `patch pixel ${x},${y}`);
  assert.ok(!isGreen(after, 99, 99) && !isGreen(after, 300, 200), 'nothing green outside the patch');
  assert.equal(report.length, 1);
  assert.equal(report[0].outcome, 'art');
  const box: Box = [80, 80, 320, 220];
  assert.equal(report[0].paint, null, 'no box is painted');
  const t = report[0].textRect!;
  assert.ok(t[0] >= box[0] && t[1] >= box[1] && t[2] <= box[2] && t[3] <= box[3], `text ${t} inside ${box}`);
});

test('a patched caption with a short reading is still drawn (the sound-effect rule is for unread art only)', async () => {
  const before = await encode(pageRaw({ art: true }));
  const report: GroupReport[] = [];
  await renderVisionPage(before, [region({ text: 'Huh?', source: 'え？', vision: vision('caption') })], [await greenPatch()], 'en', FONTS, report);
  assert.equal(report.length, 1);
  assert.notEqual(report[0].outcome, 'sfx-skip');
  assert.ok(report[0].textRect);
});

test('a patch for another region is not pasted here', async () => {
  const beforeRaw = pageRaw({ art: true });
  const before = await encode(beforeRaw);
  const caption = region({ text: 'This is a caption', vision: vision('caption') });
  const want = await renderVisionPage(before, [caption], [], 'en', FONTS);
  const got = await renderVisionPage(before, [caption], [await greenPatch('r9')], 'en', FONTS);
  assert.equal(differing(got.buffer, want.buffer), 0);
});

test('caption without a patch: drawn in a plain canvas box', async () => {
  const before = await encode(pageRaw({ art: true }));
  const old = region({ text: 'This is a caption' });
  const report: GroupReport[] = [];
  const got = await renderVisionPage(before, [{ ...old, vision: vision('caption') }], [], 'en', FONTS, report);
  assert.equal(report[0].outcome, 'boxed');
  assert.deepEqual(report[0].paint, [125, 115, 275, 185]);
  assert.ok(report[0].size! >= 12 && report[0].textRect);
  assert.equal(got.contentType, 'image/png');
});

test('sound effect: its pixels are unchanged, whatever text it carries', async () => {
  const beforeRaw = pageRaw({ art: true });
  const out = await renderVisionPage(await encode(beforeRaw),
    [region({ text: 'BOOM', source: 'ドドドドドドドド', vision: vision('sfx') })], [], 'en', FONTS);
  assert.equal(differing(await rawOf(out.buffer), beforeRaw), 0);
});

test('a page with no regions returns the original image unchanged', async () => {
  const beforeRaw = pageRaw({ bubble: true });
  const out = await renderVisionPage(await encode(beforeRaw), [], [], 'en', FONTS);
  assert.equal(differing(await rawOf(out.buffer), beforeRaw), 0);
  const routed = await drawTranslated(await encode(beforeRaw), [], [], 'en', FONTS);
  assert.equal(differing(await rawOf(routed.buffer), beforeRaw), 0);
});

test('an old stored page (no vision) still goes through render.ts, byte for byte', async () => {
  for (const bubble of [true, false]) {
    const before = await encode(pageRaw({ bubble, art: !bubble }));
    const old = [region({ text: 'This is a caption' })];
    const want = await renderPage(before, old, 'en', FONTS);
    const got = await drawTranslated(before, old, [], 'en', FONTS);
    assert.equal(differing(got.buffer, want.buffer), 0);
  }
});

test('a page with helper regions goes through the helper renderer', async () => {
  const beforeRaw = pageRaw({ art: true });
  const out = await drawTranslated(await encode(beforeRaw),
    [region({ text: 'BOOM', source: 'ドドドドドドドド', vision: vision('sfx') })], [], 'en', FONTS);
  assert.equal(differing(await rawOf(out.buffer), beforeRaw), 0, 'render.ts would have boxed this long reading');
});

test('helper regions with decimal boxes (as the helper gives them) are drawn, not refused', async () => {
  // Live, 2026-12-09: render.ts passed a caption's decimal box to sharp, which takes only integers, so the page was a 500.
  const before = await encode(pageRaw({ art: true }));
  const report: GroupReport[] = [];
  const out = await renderVisionPage(before, [region({ box: [135.4, 125.6, 264.7, 174.2],
    lines: BARS.map(([a, b, c, d]) => [a + 0.3, b + 0.6, c + 0.2, d + 0.7] as Box), text: 'This is a caption',
    vision: vision('caption') })], [await greenPatch()], 'en', FONTS, report);
  assert.equal(report.length, 1);
  assert.equal(report[0].outcome, 'art');
  assert.equal(report[0].paint, null);
  for (const v of report[0].textRect!) assert.ok(Number.isFinite(v));
  const boxed: GroupReport[] = [];
  await renderVisionPage(before, [region({ box: [135.4, 125.6, 264.7, 174.2], text: 'This is a caption', vision: vision('caption') })], [], 'en', FONTS, boxed);
  for (const v of boxed[0].paint!) assert.ok(Number.isInteger(v));
  assert.ok(isGreen(await rawOf(out.buffer), 100, 100), 'the patch is still pasted');
});

for (const [width, height] of [[1080, 16000], [4000, 6000]]) {
  test(`oversized ${width}x${height} helper page renders lettering across a tile boundary`, async () => {
    const bytes = await sharp({ create: { width, height, channels: 3, background: 'white' } }).png().toBuffer();
    const y = Math.floor(16 * 1024 * 1024 / width);
    const box: Box = [100, y - 50, width - 100, y + 50];
    const r = region({ box, text: 'HELLO OVERSIZED PAGE', letter: 40,
      vision: { id: 'large', cls: 'caption', blocks: [box], ink: { size: [height, width], counts: [width * height] },
        tilt: 0, fill: [0, 0, 0], outline: null } });
    const report: GroupReport[] = [];
    const out = await renderVisionPage(bytes, [r], [], 'en', FONTS, report);
    const meta = await sharp(out.buffer).metadata();
    assert.equal(meta.width, width); assert.equal(meta.height, height); assert.equal(out.contentType, 'image/png');
    assert.equal(report.length, 1); assert.ok(report[0].textRect);
    const [l, top, right, bottom] = report[0].textRect!;
    assert.ok(top < y && bottom > y, 'lettering crosses the tile boundary');
    const strip = async (a: number, b: number) => sharp(out.buffer).extract({ left: Math.floor(l), top: a,
      width: Math.ceil(right) - Math.floor(l), height: b - a }).removeAlpha().raw().toBuffer();
    assert.ok((await strip(Math.floor(top), y)).some((v) => v < 100), 'lettering above boundary');
    assert.ok((await strip(y, Math.ceil(bottom))).some((v) => v < 100), 'lettering below boundary');
    const corner = await sharp(out.buffer).extract({ left: 0, top: 0, width: 20, height: 20 }).raw().toBuffer();
    assert.ok(corner.every((v) => v === 255), 'unclaimed art survives');
  });
}

test('concurrent helper renders stay byte-identical while region layout yields', async () => {
  const bytes = await encode(pageRaw({ bubble: true, art: true }));
  const pages = [
    [region({ vision: vision('bubble') })],
    [region({ text: 'This is a caption', vision: vision('caption') })],
  ];
  const expected = [];
  for (const regions of pages) expected.push((await renderVisionPage(bytes, regions, [], 'en', FONTS)).buffer);
  const actual = await Promise.all(Array.from({ length: 6 }, (_, i) => renderVisionPage(bytes, pages[i % 2], [], 'en', FONTS)));
  for (let i = 0; i < actual.length; i++) assert.equal(differing(actual[i].buffer, expected[i % 2]), 0);
});

// I3 end to end: a caption whose letters Takezo lacks is lettered wholly in Comic Neue; an English one keeps Takezo.
test('Spanish captions letter in Comic Neue and an English caption in Takezo, through the page renderer', async () => {
  const before = await encode(pageRaw({ art: true }));
  const accented: GroupReport[] = [], english: GroupReport[] = [];
  await renderVisionPage(before, [region({ text: 'Señor, qué pasó', vision: vision('caption') })], [await greenPatch()], 'es', FONTS, accented);
  await renderVisionPage(before, [region({ text: 'This is a caption', vision: vision('caption') })], [await greenPatch()], 'en', FONTS, english);
  assert.equal(accented[0].font, 'Comic Neue');
  assert.equal(english[0].font, 'Takezo Condensed');
  // Per language (owner, 2026-12-10): an accent-free Spanish caption letters in Comic Neue too.
  const plain: GroupReport[] = [];
  await renderVisionPage(before, [region({ text: 'VAMOS', vision: vision('caption') })], [await greenPatch()], 'es', FONTS, plain);
  assert.equal(plain[0].font, 'Comic Neue');
});
