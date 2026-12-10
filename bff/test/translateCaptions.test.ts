import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import sharp from 'sharp';
import { renderVisionPage } from '../src/lib/translate/renderVision';
import { renderPage, sizeFloor, type Region, type GroupReport } from '../src/lib/translate/render';
import type { Patch, Rle } from '../src/lib/translate/vision';

const W = 640, H = 400, FONT_DIR = path.join(__dirname, 'fixtures/fonts');
type Box = Region['box'];
const intersects = (a: Box, b: Box) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
function mask(predicate: (x: number, y: number) => boolean): Rle {
  const counts: number[] = []; let run = 0, previous = false;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const current = predicate(x, y);
    if (current !== previous) { counts.push(run); run = 0; previous = current; }
    run++;
  }
  counts.push(run); return { size: [H, W], counts };
}
function caption(box: Box = [100, 100, 540, 230], text = 'IIIIIIIIIIIIIIII', id = 'a'): Region {
  return { box, text, source: 'source caption', letter: 40,
    vision: { id, cls: 'caption', ink: { size: [H, W], counts: [W * H] }, blocks: [[box[0], box[1], box[2], box[1] + 40]],
      fill: [255, 255, 255], outline: [0, 0, 0], tilt: 0 } };
}
async function patch(r: Region, shade: number, pattern = false): Promise<Patch> {
  const [x, y, right, bottom] = r.box, w = right - x, h = bottom - y;
  const raw = Buffer.alloc(w * h * 3);
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const value = shade + (pattern && (xx + yy) % 6 < 3 ? 16 : 0), k = (yy * w + xx) * 3;
    raw[k] = raw[k + 1] = raw[k + 2] = value;
  }
  return { regionId: r.vision!.id, x, y, w, h,
    png: await sharp(raw, { raw: { width: w, height: h, channels: 3 } }).png().toBuffer() };
}
async function draw(regions: Region[], patches: Patch[], shade = 128) {
  const bytes = await sharp({ create: { width: W, height: H, channels: 3, background: { r: shade, g: shade, b: shade } } }).png().toBuffer();
  const report: GroupReport[] = [];
  const output = await renderVisionPage(bytes, regions, patches, 'en', FONT_DIR, report);
  const pixels = await sharp(output.buffer).removeAlpha().raw().toBuffer();
  return { report, pixels, bytes, output };
}
function points(data: Buffer, predicate: (value: number) => boolean, box: Box = [0, 0, W, H]) {
  const out: [number, number][] = [];
  for (let y = Math.max(0, Math.floor(box[1])); y < Math.min(H, Math.ceil(box[3])); y++)
    for (let x = Math.max(0, Math.floor(box[0])); x < Math.min(W, Math.ceil(box[2])); x++)
      if (predicate(data[(y * W + x) * 3])) out.push([x, y]);
  return out;
}
// Flood from the patch's boundary through everything except the outer stroke. The fill must be enclosed by it.
function assertRing(data: Buffer, fill: (v: number) => boolean, stroke: (v: number) => boolean, box: Box) {
  const seen = new Uint8Array(W * H), queue: number[] = [];
  const visit = (x: number, y: number) => {
    if (x < box[0] || y < box[1] || x >= box[2] || y >= box[3]) return;
    const k = y * W + x;
    if (seen[k] || stroke(data[k * 3])) return;
    seen[k] = 1; queue.push(k);
  };
  for (let x = box[0]; x < box[2]; x++) { visit(x, box[1]); visit(x, box[3] - 1); }
  for (let y = box[1]; y < box[3]; y++) { visit(box[0], y); visit(box[2] - 1, y); }
  for (let i = 0; i < queue.length; i++) {
    const k = queue[i], x = k % W, y = Math.floor(k / W);
    visit(x - 1, y); visit(x + 1, y); visit(x, y - 1); visit(x, y + 1);
  }
  const glyphs = points(data, fill, box); assert.ok(glyphs.length > 100);
  assert.ok(points(data, stroke, box).length > 100);
  for (const [x, y] of glyphs) assert.equal(seen[y * W + x], 0, `fill has no enclosing stroke at ${x},${y}`);
}

test('caption on art keeps its source colours', async () => {
  const r = caption(), { report, pixels } = await draw([r], [await patch(r, 128, true)]);
  assert.equal(report[0].outcome, 'art'); assert.equal(report[0].paint, null);
  assertRing(pixels, (v) => v > 245, (v) => v < 30, r.box);
  const rect = report[0].textRect!;
  assert.ok(points(pixels, (v) => v === 128, rect).length > 20 && points(pixels, (v) => v === 144, rect).length > 20,
    'both tones of the patch survive between glyphs; no solid box');
  assert.ok(report[0].size! >= sizeFloor(W, H) && report[0].size! <= 60);
  assert.ok(report[0].room![0] > 0 && report[0].room![1] > 0);
});

test('caption with no source outline gets one', async () => {
  const r = caption(); r.vision!.fill = [0, 0, 0]; r.vision!.outline = null;
  const { report, pixels } = await draw([r], [await patch(r, 210)], 210);
  assert.equal(report[0].outcome, 'art');
  assertRing(pixels, (v) => v < 10, (v) => v > 240, r.box);
});

test('tilt is kept', async () => {
  const r = caption(); r.vision!.tilt = 15;
  const { report, pixels } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'art');
  const ink = points(pixels, (v) => v < 50 || v > 220), n = ink.length;
  const mx = ink.reduce((sum, p) => sum + p[0], 0) / n, my = ink.reduce((sum, p) => sum + p[1], 0) / n;
  let xx = 0, yy = 0, xy = 0;
  for (const [x, y] of ink) { xx += (x - mx) ** 2; yy += (y - my) ** 2; xy += (x - mx) * (y - my); }
  const axis = Math.atan2(2 * xy, xx - yy) * 90 / Math.PI;
  assert.ok(Math.abs(axis - 15) < 2, `principal axis ${axis}`);
  for (const [x, y] of ink) assert.ok(x >= report[0].textRect![0] && x < report[0].textRect![2] && y >= report[0].textRect![1] && y < report[0].textRect![3], 'rotated bounds contain every ink pixel');
});

test('vertical caption widens into horizontal English', async () => {
  const r = caption([280, 100, 310, 240], 'WWWWWWWWWW'); r.vision!.blocks = [r.box];
  r.vision!.shape = mask((x, y) => x >= 280 && x < 310 && y >= 100 && y < 240);
  const neighbour = caption([530, 80, 580, 260], '', 'b'); neighbour.vision!.cls = 'sfx';
  const { report } = await draw([r, neighbour], [await patch(r, 128)]);
  const rect = report[0].textRect!;
  assert.equal(report[0].outcome, 'art');
  assert.ok(rect[2] - rect[0] > 30 && rect[2] - rect[0] > rect[3] - rect[1]);
  // With no ink, 30×140 / 13 source characters estimates below the floor: start 12, growth cap 18.
  assert.ok(!intersects(rect, neighbour.box)); assert.ok(report[0].size! >= sizeFloor(W, H) && report[0].size! <= 18);
});

test('a one-block caption of vertical columns widens', async () => {
  const r = caption([290, 50, 350, 350], 'WWWWWWWWWWWWWWWWWWWW');
  r.source = '字'.repeat(30); r.vision!.blocks = [r.box];
  r.vision!.shape = mask((x, y) => x >= 290 && x < 350 && y >= 50 && y < 350);
  r.vision!.ink = mask((x, y) => (x >= 294 && x < 312 || x >= 328 && x < 346)
    && y >= 50 && y < 348 && (y - 50) % 20 < 18);
  const { report } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'art');
  assert.ok(report[0].room![0] > 60, 'vertical source widens its free area');
  assert.ok(report[0].textRect![2] - report[0].textRect![0] > 60);
});

test('two captions do not overlap', async () => {
  const a = caption([200, 90, 230, 200], 'WWWWW', 'a'), b = caption([300, 90, 330, 200], 'WWWW', 'b');
  for (const r of [a, b]) { r.vision!.blocks = [r.box]; r.vision!.tilt = 15; }
  const { report } = await draw([b, a], [await patch(a, 128), await patch(b, 128)]);
  assert.equal(report.length, 2);
  assert.ok(report.every((r) => r.outcome === 'art'));
  assert.ok(!intersects(report[0].textRect!, report[1].textRect!));
  assert.equal(report[0].text, b.text); // The input carries the helper's reading order.
});

test('captions keep the helper panel reading order rather than sorting page coordinates', async () => {
  const first = caption([100, 220, 500, 350], 'FIRST'), second = caption([100, 40, 500, 170], 'SECOND', 'b');
  const { report } = await draw([first, second], [await patch(first, 128), await patch(second, 128)]);
  assert.deepEqual(report.map((r) => r.text), ['FIRST', 'SECOND']);
});

test('too long for the art falls back to a box', async () => {
  const r = caption([220, 150, 270, 180], 'This English caption needs a much larger area than its source');
  r.vision!.blocks = [[220, 150, 270, 170]];
  const { report, pixels } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'boxed'); assert.ok(report[0].paint);
  assert.ok(report[0].paint![2] - report[0].paint![0] > 50);
  assert.ok(report[0].size! >= sizeFloor(W, H));
  const paint = report[0].paint!, x = paint[0] + 1, y = Math.floor((paint[1] + paint[3]) / 2);
  assert.ok(x < r.box[0]); assert.equal(pixels[(y * W + x) * 3], 128, 'the background-colour box grows beyond the pasted patch');
  assert.ok(points(pixels, (v) => v < 10, report[0].textRect!).length > 50);
});

test('caption without a patch is boxed by canvas', async () => {
  const r = caption([220, 150, 420, 200], 'A plain caption'); r.vision!.fill = [255, 0, 0];
  const { report, pixels, bytes } = await draw([r], [], 210);
  assert.equal(report[0].outcome, 'boxed'); assert.ok(report[0].paint);
  assert.ok(points(pixels, (v) => v < 10, report[0].textRect!).length > 50, 'box text follows background luminance');
  const old = await renderPage(bytes, [{ ...r, vision: undefined }], 'en', FONT_DIR);
  assert.notDeepEqual(old.buffer, (await draw([r], [], 210)).output.buffer, 'canvas lettering replaces Pango');
});

test('caption ink respects its own curved shape including tilt', async () => {
  const r = caption([100, 80, 540, 280], 'SHAPED LETTERING'); r.vision!.tilt = 15;
  const inside = (x: number, y: number) => ((x + 0.5 - 320) / 220) ** 2 + ((y + 0.5 - 180) / 100) ** 2 < 1;
  r.vision!.shape = mask(inside);
  const { pixels, report } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'art');
  for (const [x, y] of points(pixels, (v) => v !== 128)) assert.ok(inside(x, y), `caption ink outside shape at ${x},${y}`);
});

test('default caption fill follows the median luminance after patch pasting', async () => {
  const r = caption(); r.vision!.fill = null; r.vision!.outline = null;
  const { pixels, report } = await draw([r], [await patch(r, 40)], 230);
  assert.equal(report[0].outcome, 'art'); assert.equal(report[0].dark, true);
  assertRing(pixels, (v) => v > 245, (v) => v < 20, r.box);
});

test('unpatched short readings still get a canvas box with light text on a dark background', async () => {
  const r = caption([220, 150, 420, 200], 'Huh?'); r.source = 'え？';
  const { report, pixels } = await draw([r], [], 40);
  assert.equal(report[0].outcome, 'boxed'); assert.equal(report[0].dark, true);
  assert.ok(points(pixels, (v) => v > 245, report[0].textRect!).length > 20);
  assert.equal(points(pixels, (v) => v < 20, report[0].paint!).length, 0, 'plain box has no outline');
});

test('caption canvas may shrink from the source estimate down to the page floor', async () => {
  const r = caption([150, 150, 490, 168], 'Readable English');
  r.vision!.blocks = [[150, 150, 490, 250]];
  const { report } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'art');
  assert.ok(report[0].size! < 50 && report[0].size! >= sizeFloor(W, H));
  assert.equal(report[0].size, 12);
});

test('caption needing less than half its estimated source size is boxed', async () => {
  const r = caption([150, 150, 490, 168], 'Readable English');
  r.source = '字字'; r.vision!.blocks = [[220, 80, 420, 300]];
  r.vision!.ink = mask((x, y) => x >= 270 && x < 370 && y >= 80 && y < 300);
  const { report } = await draw([r], [await patch(r, 128)]);
  assert.equal(report[0].outcome, 'boxed');
  assert.ok(report[0].size! >= sizeFloor(W, H));
});

test('caption reports follow drawing order with fallback boxes last', async () => {
  const boxed = caption([80, 250, 320, 300], 'BOXED', 'a'), art = caption([100, 60, 540, 190], 'ART', 'b');
  const { report } = await draw([boxed, art], [await patch(art, 128)]);
  assert.deepEqual(report.map((r) => [r.text, r.outcome]), [['ART', 'art'], ['BOXED', 'boxed']]);
});

test('a bubble fallback is boxed after the caption on art', async () => {
  const bubble = caption([30, 30, 50, 50], 'A bubble needing fallback', 'bubble');
  bubble.vision!.cls = 'bubble';
  bubble.vision!.shape = mask((x, y) => x >= 30 && x < 34 && y >= 30 && y < 34);
  const art = caption([170, 200, 600, 330], 'CANVAS', 'art');
  const { report } = await draw([bubble, art], [await patch(art, 128)]);
  assert.equal(report.length, 2);
  const boxed = report.find((r) => r.text === bubble.text)!, canvas = report.find((r) => r.text === art.text)!;
  assert.equal(boxed.outcome, 'boxed'); assert.equal(canvas.outcome, 'art');
  assert.deepEqual(report.map((r) => r.text), [art.text, bubble.text]);
  assert.ok(!intersects(canvas.textRect!, boxed.paint!));
});

test('canvas captions keep JPEG and WebP page formats and dimensions', async () => {
  for (const format of ['jpeg', 'webp'] as const) {
    const r = caption(), source = sharp({ create: { width: W, height: H, channels: 3, background: '#808080' } });
    const input = await (format === 'jpeg' ? source.jpeg() : source.webp()).toBuffer();
    const out = await renderVisionPage(input, [r], [await patch(r, 128)], 'en', FONT_DIR);
    const meta = await sharp(out.buffer).metadata();
    assert.equal(out.contentType, `image/${format}`);
    assert.deepEqual([meta.format, meta.width, meta.height], [format, W, H]);
  }
});

// I5 (review-1): a caption's own source area is always available to it. Neighbours count only against growth, and boxes
// that merely touch (at a decimal edge, which normalizeBox rounds outward) are not an overlap.
async function patchFor(r: Region, shade = 128): Promise<Patch> {
  const x = Math.floor(r.box[0]), y = Math.floor(r.box[1]), w = Math.ceil(r.box[2]) - x, h = Math.ceil(r.box[3]) - y;
  const png = await sharp({ create: { width: w, height: h, channels: 3, background: { r: shade, g: shade, b: shade } } }).png().toBuffer();
  return { regionId: r.vision!.id, x, y, w, h, png };
}
test('stacked captions touching at a decimal edge are both lettered on the art', async () => {
  const a = caption([100, 100, 500, 150.5], 'THE NEXT DAY', 'a'), b = caption([100, 150.5, 500, 201], 'AT THE SCHOOL', 'b');
  const { report } = await draw([a, b], [await patchFor(a), await patchFor(b)]);
  assert.deepEqual(report.map((r) => [r.text, r.outcome]), [['THE NEXT DAY', 'art'], ['AT THE SCHOOL', 'art']]);
  assert.ok(!intersects(report[0].textRect!, report[1].textRect!));
});
test('stacked captions with integer edges and a 2 px gap are both lettered on the art', async () => {
  const a = caption([100, 100, 500, 150], 'THE NEXT DAY', 'a'), b = caption([100, 152, 500, 202], 'AT THE SCHOOL', 'b');
  const { report } = await draw([a, b], [await patchFor(a), await patchFor(b)]);
  assert.deepEqual(report.map((r) => r.outcome), ['art', 'art']);
});
test('a caption overlapped at one corner by a sound effect is lettered on the art inside its own area', async () => {
  const r = caption([100, 100, 500, 200], 'THE NEXT DAY', 'a');
  const sfx: Region = { ...caption([480, 180, 560, 260], 'BAM', 's'), source: 'ドン' };
  sfx.vision!.cls = 'sfx';
  const { report } = await draw([r, sfx], [await patchFor(r)]);
  assert.deepEqual(report.map((e) => [e.text, e.outcome]), [['THE NEXT DAY', 'art']]);
  const rect = report[0].textRect!;
  assert.ok(rect[0] >= 100 - 1e-6 && rect[2] <= 500 + 1e-6 && rect[1] >= 100 - 1e-6 && rect[3] <= 200 + 1e-6, `${rect} inside its own area`);
});
// review-2 N3: the 1 px obstacle inset itself. A vertical caption must widen past its narrow source area; the caption
// touching it below at a decimal edge must not block that growth (rounded outward, the two would overlap by 1 px).
test('a narrow vertical caption touching a caption below at a decimal edge still widens onto the art', async () => {
  const a = caption([300, 60, 340, 250.5], 'LATER THAT DAY', 'a'), b = caption([150, 250.5, 490, 300], 'LATER', 'b');
  a.vision!.blocks = [a.box]; // one tall block: vertical source lettering
  const { report } = await draw([a, b], [await patchFor(a), await patchFor(b)]);
  const outcome = new Map(report.map((r) => [r.text, r.outcome]));
  assert.equal(outcome.get('LATER THAT DAY'), 'art');
  assert.equal(outcome.get('LATER'), 'art');
});
