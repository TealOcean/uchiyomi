import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { setImmediate as immediate } from 'node:timers/promises';
import v8 from 'node:v8';
import vm from 'node:vm';
import sharp from 'sharp';
import { layout, registerCanvasFonts, type Area } from '../src/lib/translate/letter';
import { renderVisionPage } from '../src/lib/translate/renderVision';
import type { GroupReport, Region } from '../src/lib/translate/render';

const W = 1400, H = 2000, FONT_DIR = path.join(__dirname, 'fixtures/fonts');
const WORDS = 'celebration wonderful adventure tomorrow together discover beautiful different remember something everyone amazing another journey forever';
function bubbles(): Region[] {
  return Array.from({ length: 6 }, (_, i) => {
    const cx = 360 + i % 2 * 680, cy = 350 + Math.floor(i / 2) * 650;
    const counts: number[] = []; let run = 0, previous = false;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const current = ((x - cx) / 250) ** 2 + ((y - cy) / 280) ** 2 <= 1;
      if (current !== previous) { counts.push(run); run = 0; previous = current; }
      run++;
    }
    counts.push(run);
    return { box: [cx - 170, cy - 30, cx + 170, cy + 30], text: WORDS, source: 'synthetic', letter: 40,
      vision: { id: `${i}`, cls: 'bubble', blocks: [[cx - 100, cy - 20, cx + 100, cy + 20]],
        shape: { size: [H, W], counts }, ink: { size: [H, W], counts: [W * H] }, tilt: 0, fill: null, outline: null } };
  });
}
const page = () => sharp({ create: { width: W, height: H, channels: 3, background: 'white' } }).jpeg().toBuffer();

// Fixed acceptance limits already allow headroom. Retry the entire timing sample once on a busy host.
async function timing(check: () => Promise<void>) {
  try { await check(); } catch (error) {
    if (!(error instanceof assert.AssertionError)) throw error;
    await immediate(); await check();
  }
}

test('six 15-word bubbles render within 650 ms and yield within 200 ms', async (t) => {
  const bytes = await page(), regions = bubbles();
  await timing(async () => {
    let previous = performance.now(), lag = 0;
    const sample = () => { const now = performance.now(); lag = Math.max(lag, now - previous); previous = now; };
    const timer = setInterval(sample, 1);
    try {
      const report: GroupReport[] = [], begin = performance.now();
      const output = await renderVisionPage(bytes, regions, [], 'en', FONT_DIR, report);
      const ms = performance.now() - begin;
      await immediate(); sample();
      t.diagnostic(`six bubbles: ${ms.toFixed(1)} ms; maximum timer gap: ${lag.toFixed(1)} ms`);
      assert.equal(report.length, 6); assert.ok(report.every((r) => r.outcome === 'fit' || r.outcome === 'scaled'));
      assert.equal((await sharp(output.buffer).metadata()).width, W);
      assert.ok(ms <= 650, `six bubbles took ${ms} ms`);
      assert.ok(lag <= 200, `synchronous stretch ${lag} ms`);
    } finally { clearInterval(timer); }
  });
});

test('a 30-word bubble lays out within 150 ms', async (t) => {
  registerCanvasFonts(FONT_DIR);
  const inside = new Uint8Array(400 * 520);
  for (let y = 0; y < 520; y++) for (let x = 0; x < 400; x++) {
    if (((x - 200) / 180) ** 2 + ((y - 260) / 240) ** 2 <= 1) inside[y * 400 + x] = 1;
  }
  const areas: Area[] = [{ kind: 'rect', box: [0, 0, 400, 520] },
    { kind: 'mask', x0: 0, y0: 0, w: 400, h: 520, inside }];
  for (const area of areas) await timing(async () => {
    const begin = performance.now();
    const laid = layout(`${WORDS} ${WORDS}`, area,
      { font: '"Comic Neue", "Noto Sans"', start: 40, max: 60, floor: 12, cjk: false, outline: 0 });
    const ms = performance.now() - begin;
    t.diagnostic(`30-word ${area.kind} layout: ${ms.toFixed(1)} ms`);
    assert.ok(laid.fits); assert.equal(laid.lines.join(' ').replace(/- /g, ''), `${WORDS} ${WORDS}`);
    assert.ok(ms <= 150, `30-word layout took ${ms} ms`);
  });
});

test('100 six-bubble pages retain at most 50 MiB beyond render 20', async (t) => {
  // npm test and test:ci pass no --expose-gc (review-2 N1): obtain gc here, and fail loud if that ever stops working,
  // so the memory check can never be skipped silently.
  if (!global.gc) { v8.setFlagsFromString('--expose-gc'); global.gc = vm.runInNewContext('gc'); }
  assert.ok(typeof global.gc === 'function', 'could not obtain gc (neither --expose-gc nor v8.setFlagsFromString); the RSS check cannot run');
  const bytes = await page(), regions = bubbles();
  let twentieth = 0, last = 0;
  for (let i = 1; i <= 100; i++) {
    await renderVisionPage(bytes, regions, [], 'en', FONT_DIR);
    global.gc();
    const rss = process.memoryUsage().rss;
    if (i === 20) twentieth = rss;
    if (i === 100) last = rss;
  }
  t.diagnostic(`RSS at 20: ${twentieth}; at 100: ${last}; growth: ${last - twentieth}`);
  assert.ok(last <= twentieth + 50 * 1024 * 1024, `RSS grew by ${last - twentieth} bytes`);
});
