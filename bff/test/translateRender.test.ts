// Translated pages (v0.85.0), the picture: lib/translate/render.ts paints over each translated bubble in its own colour
// and shape and sets the translation inside; a sound effect drawn on the art is left alone, and a longer caption on the
// art gets a box. The copy keeps the page's size and format. Pure sharp; no model, no database. Tests that measure
// lettering use the bundled font so their ink, size and wrapping assertions do not depend on system fonts.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import sharp from 'sharp';
import { prepareTranslation, renderPage, type GroupReport, type Region } from '../src/lib/translate/render';
import * as renderer from '../src/lib/translate/render';

const W = 400, H = 300;
const NO_FONTS = '/nonexistent-fonts';
// Comic Neue Bold, pinned by scripts/translate-pack/pack.mjs (OFL.txt alongside the fixture).
// SHA-256: 3e7e5fccfd7e0788f317b43312151c1bd5cf058c9697a8d83eac3939050bd61e
const FIXTURE_FONTS = path.join(__dirname, 'fixtures', 'fonts');

/** A white page with black "lettering" blocks, and a closed speech bubble (an ellipse's outline) around them when asked. */
async function page(opts: { bubble: boolean; format?: 'png' | 'jpeg' }): Promise<Buffer> {
  const svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg">
    <rect width="${W}" height="${H}" fill="white"/>
    ${opts.bubble ? '<ellipse cx="200" cy="150" rx="120" ry="70" fill="white" stroke="black" stroke-width="4"/>' : ''}
    <rect x="135" y="125" width="130" height="15" fill="black"/>
    <rect x="145" y="160" width="110" height="15" fill="black"/>
  </svg>`;
  const img = sharp(Buffer.from(svg));
  return opts.format === 'jpeg' ? img.jpeg({ quality: 95 }).toBuffer() : img.png().toBuffer();
}

/** Dark pixels inside a rectangle of a page. */
async function ink(bytes: Buffer, [x0, y0, x1, y1]: [number, number, number, number]): Promise<number> {
  const { data, info } = await sharp(bytes).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let n = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = (y * info.width + x) * info.channels;
    if (data[i] + data[i + 1] + data[i + 2] < 180) n++;
  }
  return n;
}

const TEXT_BOX: Region['box'] = [130, 120, 270, 180];
const region = (o: Partial<Region> = {}): Region => ({ box: TEXT_BOX, text: 'Hi', source: 'こんにちは世界', letter: 15, ...o });

test('the report says what happened to each group', async () => {
  const before = await page({ bubble: true });
  const report: GroupReport[] = [];
  const out = await renderPage(before, [region()], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.n, 1);
  assert.deepEqual(entry.boxes, [TEXT_BOX], 'the group carries its source boxes');
  assert.equal(entry.source, region().source);
  assert.equal(entry.text, 'Hi');
  assert.equal(entry.letter, 15);
  assert.equal(entry.dark, false);
  assert.equal(entry.outcome, 'fit');
  assert.equal(entry.mask?.centroidInside, true);
  assert.deepEqual(entry.paint, entry.mask?.bounds);
  assert.ok(entry.paint);
  assert.ok(entry.room && entry.room.every((side) => side >= 8));
  assert.ok(entry.size && entry.size >= 9);
  assert.equal(entry.glyphPx, entry.size);
  assert.equal(entry.wrap, 'word');
  assert.ok(entry.textRect);
  const withoutReport = await renderPage(before, [region()], 'en', FIXTURE_FONTS);
  assert.deepEqual(out.buffer, withoutReport.buffer, 'reporting leaves the drawing unchanged');
});

test('the report records a skipped sound effect', async () => {
  const before = await page({ bubble: false });
  const report: GroupReport[] = [];
  const out = await renderPage(before, [region({ source: 'ドン!', text: 'Boom!' })], 'en', NO_FONTS, report);
  assert.equal(report.length, 1);
  assert.deepEqual(report[0], {
    n: 1, boxes: [TEXT_BOX], source: 'ドン!', text: 'Boom!', letter: 15, dark: false, outcome: 'sfx-skip',
    mask: null, paint: null, room: null, size: null, glyphPx: null, textRect: null, wrap: null,
  });
  assert.equal(await ink(out.buffer, TEXT_BOX), await ink(before, TEXT_BOX));
});

test('no report entries for regions with nothing to say', async () => {
  const before = await page({ bubble: true });
  for (const regions of [[], [region({ text: '  ' })]]) {
    const report: GroupReport[] = [];
    await renderPage(before, regions, 'en', NO_FONTS, report);
    assert.deepEqual(report, []);
  }
});

test('the report records a readable glyph size instead of scaling below the floor', async () => {
  const before = await page({ bubble: true });
  const report: GroupReport[] = [];
  await renderPage(before, [region({ text: 'A very long translation. '.repeat(100) })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.ok(entry.size !== null && entry.size >= 12);
  assert.ok(entry.glyphPx !== null && entry.glyphPx >= 12);
  assert.ok(entry.textRect && entry.room);
  assert.ok(entry.textRect[2] - entry.textRect[0] <= entry.room[0]);
  // At the area cap, vertical overflow is accepted instead of shrinking the glyphs.
});

test('sizeFloor follows the short page side and has a twelve pixel minimum', () => {
  assert.equal(typeof renderer.sizeFloor, 'function');
  for (const [w, h, want] of [[1414, 2000, 21], [400, 300, 12], [800, 20000, 12]]) {
    assert.equal(renderer.sizeFloor(w, h), want, `${w} × ${h}`);
  }
});

test('chooseTextFit never measures below an explicit minimum size', async () => {
  for (const cjk of [false, true]) {
    const sizes: number[] = [];
    const fit = await renderer.chooseTextFit(30, 30, 5, cjk, async (size) => {
      sizes.push(size);
      return { width: 40, height: 40 };
    }, 21);
    assert.ok(sizes.length > 0);
    assert.ok(sizes.every((size) => size >= 21), `measured sizes: ${sizes}`);
    assert.equal(fit.size, 21);
    assert.equal(fit.fits, false);
  }
});

test('text is never drawn under the size floor', async () => {
  const report: GroupReport[] = [];
  await renderPage(await page({ bubble: true }), [region({ text: 'A very long translation. '.repeat(100) })],
    'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  assert.ok(report[0].glyphPx !== null && report[0].glyphPx >= 12, `glyph size: ${report[0].glyphPx}`);
});

test('text that cannot fit at the floor gets a box over its source', async () => {
  const report: GroupReport[] = [];
  await renderPage(await page({ bubble: true }), [region({ text: 'A very long translation. '.repeat(100) })],
    'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.size, 12);
  assert.equal(entry.glyphPx, 12);
  assert.ok(entry.mask && entry.paint && entry.room && entry.textRect);
  assert.notDeepEqual(entry.paint, entry.mask.bounds, 'the bubble mask is not painted');
  const [x0, y0, x1, y1] = entry.paint;
  assert.ok(x0 <= 119 && y0 <= 109 && x1 >= 281 && y1 >= 191, 'covers the caption-style padded source box');
  assert.ok(x0 >= 0 && y0 >= 0 && x1 <= W && y1 <= H);
  assert.ok((x1 - x0) * (y1 - y0) <= 30000, 'box covers at most a quarter of the page');
  assert.ok((x1 - x0 + 2) * (y1 - y0 + 2) > 30000, 'growth reaches the cap when text still overflows');
  assert.ok(entry.textRect[3] - entry.textRect[1] > entry.room[1], 'overflow is accepted at the cap');
});

test('a boxed caption grows from an edge while staying on the page', async () => {
  const report: GroupReport[] = [];
  const before = await svgPage('<rect x="0" y="0" width="45" height="25" fill="black"/>');
  const out = await renderPage(before, [region({ box: [0, 0, 50, 30], text: 'A long caption. '.repeat(100) })],
    'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.mask, null);
  assert.equal(entry.glyphPx, 12);
  assert.ok(entry.paint && entry.room);
  const [x0, y0, x1, y1] = entry.paint;
  assert.deepEqual([x0, y0], [0, 0]);
  assert.ok(x1 >= 58 && y1 >= 38 && x1 <= W && y1 <= H);
  assert.ok(x1 * y1 <= 30000);
  assert.ok((x1 + 1) * (y1 + 1) > 30000);
  assert.deepEqual([(await sharp(out.buffer).metadata()).width, (await sharp(out.buffer).metadata()).height], [W, H]);
});

test('a standard page boxes a caption at the twenty-one pixel floor', async () => {
  const report: GroupReport[] = [];
  const before = await svgPage('<rect x="90" y="90" width="40" height="20" fill="black"/>', 1414, 2000);
  await renderPage(before, [region({ box: [80, 80, 140, 120], text: 'A long caption. '.repeat(10), letter: 5 })],
    'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.size, 21);
  assert.equal(entry.glyphPx, 21);
  assert.ok(entry.paint && entry.room && entry.textRect);
  assert.ok(entry.textRect[2] - entry.textRect[0] <= entry.room[0]);
  assert.ok(entry.textRect[3] - entry.textRect[1] <= entry.room[1], 'growth stops with a fitting box before the cap');
  assert.ok((entry.paint[2] - entry.paint[0]) * (entry.paint[3] - entry.paint[1]) < 707000);
});

test('the box cap also limits caption padding that starts above a quarter of the page', async () => {
  const report: GroupReport[] = [];
  await renderPage(await page({ bubble: false }), [region({ box: [100, 80, 300, 220],
    text: 'A very long translation. '.repeat(100) })], 'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.glyphPx, 12);
  assert.ok(entry.paint);
  const [x0, y0, x1, y1] = entry.paint;
  assert.ok((x1 - x0) * (y1 - y0) <= 30000, `paint box: ${entry.paint}`);
  assert.ok(x0 <= 100 && y0 <= 80 && x1 >= 300 && y1 >= 220, 'the source still fits below the cap');
});

test('a bubble too small for readable text gets a box over its source, never a blank bubble', async () => {
  // Before the room was chosen first, this bubble was painted blank; then it kept its Japanese. With the size floor,
  // text that can't fit is set at the floor in a box over the source, and the bubble's own shape is not painted.
  const before = await sharp(Buffer.from(`<svg width="400" height="300" xmlns="http://www.w3.org/2000/svg">
    <rect width="400" height="300" fill="white"/>
    <rect x="160" y="143" width="80" height="14" fill="white" stroke="black" stroke-width="2"/>
    <rect x="180" y="147" width="20" height="4" fill="black"/>
  </svg>`)).png().toBuffer();
  const report: GroupReport[] = [];
  const out = await renderPage(before, [region({ box: [165, 145, 235, 155], letter: 3 })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.ok(entry.mask, 'the bubble was found');
  assert.ok(entry.paint, 'a box was painted');
  const [x0, y0, x1, y1] = entry.paint;
  assert.ok(x0 <= 165 && y0 <= 145 && x1 >= 235 && y1 >= 155, `the box covers the source: ${entry.paint}`);
  assert.ok((entry.size ?? 0) >= renderer.sizeFloor(400, 300) && (entry.glyphPx ?? 0) >= renderer.sizeFloor(400, 300));
  assert.ok(entry.textRect);
  assert.ok(await ink(out.buffer, entry.paint) > 0, 'the box holds the translation, not a blank');
});

const intersects = (a: Region['box'], b: Region['box']) =>
  a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

test('a box does not grow over a neighbouring bubble', async () => {
  const before = await svgPage([
    '<ellipse cx="100" cy="150" rx="30" ry="30" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="92" y="144" width="16" height="12" fill="black"/>',
    '<rect x="130" y="80" width="100" height="140" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="170" y="135" width="20" height="30" fill="black"/>',
  ].join(''));
  const source: Region['box'] = [85, 140, 115, 160];
  const neighbour: Region['box'] = [165, 130, 195, 170];
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: source, text: 'We need to help him now. '.repeat(100), letter: 12 }),
    region({ box: neighbour, text: 'Hi', letter: 12 })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 2);
  const [boxed, other] = report;
  assert.equal(boxed.outcome, 'boxed');
  assert.ok(boxed.mask && boxed.paint && other.mask);
  assert.equal(intersects(boxed.paint, other.mask.bounds), false,
    `paint ${boxed.paint} must stop at mask ${other.mask.bounds}`);
  assert.equal(intersects(boxed.paint, neighbour), false);
  assert.ok(source[0] - boxed.paint[0] > boxed.paint[2] - source[2], 'the unblocked left side keeps growing');
});

test('a box blocked on one side keeps growing on the others', async () => {
  const source: Region['box'] = [180, 130, 200, 170];
  const neighbour: Region['box'] = [230, 0, 250, H];
  const before = await svgPage('<rect x="184" y="134" width="12" height="32" fill="black"/>');
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: source, text: 'We need to help him now. '.repeat(100), letter: 15 }),
    region({ box: neighbour, text: '' })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.size, 12);
  assert.ok(entry.paint && entry.textRect && entry.room);
  const [x0, y0, x1, y1] = entry.paint;
  assert.equal(intersects(entry.paint, neighbour), false, `paint ${entry.paint} stays left of ${neighbour}`);
  assert.equal(x1, neighbour[0], 'the right side refines its step to reach the neighbour');
  assert.ok(x0 < 169 && y0 < 119 && y1 > 181, 'the other three sides keep growing beyond caption padding');
  assert.ok(x0 >= 0 && y0 >= 0 && y1 <= H);
  const width = x1 - x0, height = y1 - y0;
  assert.ok(width * height <= 30000, `paint ${entry.paint} stays within the cap`);
  assert.ok(x0 === 0 || (width + 1) * height > 30000, `left reaches the page or cap: ${entry.paint}`);
  assert.ok(y0 === 0 || width * (height + 1) > 30000, `top reaches the page or cap: ${entry.paint}`);
  assert.ok(y1 === H || width * (height + 1) > 30000, `bottom reaches the page or cap: ${entry.paint}`);
  assert.ok(entry.textRect[3] - entry.textRect[1] > entry.room[1], 'overflow is accepted at the stopping point');
});

test('a later box does not paint over text already drawn', async () => {
  // Below the first box's paint, its overflowing text protects the next group (p-201).
  const before = await svgPage('<rect x="154" y="104" width="12" height="12" fill="black"/>' +
    '<rect x="474" y="424" width="12" height="12" fill="black"/>', 800, 600);
  const report: GroupReport[] = [];
  const regions = [
    region({ box: [150, 100, 170, 120], text: 'We need to help him now. '.repeat(100), letter: 10 }),
    region({ box: [470, 420, 490, 440], text: 'We need to help him now. '.repeat(100), letter: 10 }),
  ];
  const out = await renderPage(before, regions, 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 2);
  const [first, second] = report;
  assert.ok(first.paint && first.textRect && second.paint);
  assert.ok(first.textRect[3] > first.paint[3], 'first text overflows beyond its paint');
  assert.equal(second.outcome, 'boxed');
  assert.equal(intersects(second.paint, first.textRect), false,
    `later paint ${second.paint} must stop at prior text ${first.textRect}`);
  const withoutReport = await renderPage(before, regions, 'en', FIXTURE_FONTS);
  assert.deepEqual(out.buffer, withoutReport.buffer, 'prior drawing is protected even without a report');
});

test('boxed text keeps short words whole', async () => {
  const before = await svgPage('<rect x="184" y="120" width="6" height="60" fill="black"/>');
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [180, 115, 194, 185], letter: 8,
    text: 'He needs surgery right now.' })], 'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.equal(entry.wrap, 'word');
  assert.ok(entry.room && entry.textRect);
  assert.ok(entry.textRect[2] - entry.textRect[0] <= entry.room[0]);
  assert.ok(entry.textRect[3] - entry.textRect[1] <= entry.room[1]);
});

test('boxed text with room to spare is set above the floor', async () => {
  // Growth doubles its steps, so the box it settles on can hold larger lettering than the floor it was tested at.
  const before = await svgPage('<rect x="194" y="144" width="12" height="12" fill="black"/>');
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [190, 140, 210, 160], letter: 30,
    text: 'We need to get him to the hospital right now.' })], 'en', FIXTURE_FONTS, report);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed');
  assert.ok((entry.size ?? 0) > renderer.sizeFloor(400, 300), `size ${entry.size}`);
  assert.equal(entry.wrap, 'word');
  assert.ok(entry.room && entry.textRect);
  assert.ok(entry.textRect[2] - entry.textRect[0] <= entry.room[0] && entry.textRect[3] - entry.textRect[1] <= entry.room[1]);
});

test('a box hemmed in by neighbours still covers its source and draws at the floor', async () => {
  const source: Region['box'] = [690, 980, 730, 1020];
  // Empty translations still obstruct growth, without becoming drawn groups or masks.
  const neighbours: Region['box'][] = [[600, 960, 820, 980], [600, 1020, 820, 1040],
    [670, 960, 690, 1040], [730, 960, 750, 1040]];
  const before = await svgPage('<rect x="700" y="990" width="20" height="20" fill="black"/>', 1414, 2000);
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: source, text: 'We need to help him now. '.repeat(100), letter: 10 }),
    ...neighbours.map((box) => region({ box, text: '' }))], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.outcome, 'boxed', 'a blocked translation is drawn, never left untranslated');
  assert.equal(entry.size, 21);
  assert.equal(entry.wrap, 'word-char');
  assert.ok(entry.paint && entry.textRect && entry.room);
  assert.ok(entry.paint[0] <= source[0] && entry.paint[1] <= source[1] &&
    entry.paint[2] >= source[2] && entry.paint[3] >= source[3], 'the source is covered');
  assert.ok(entry.textRect[3] - entry.textRect[1] > entry.room[1], 'overflow is accepted at the floor');
  for (const neighbour of neighbours) {
    assert.equal(intersects(entry.paint, neighbour), false, `paint ${entry.paint} must stop at source ${neighbour}`);
  }
  assert.deepEqual(entry.paint, source, 'only padding is removed when all four sides are blocked');
});

test('an open region returns when the page cap is fractional and rounds down', async () => {
  const before = await sharp(Buffer.from(`<svg width="800" height="1122" xmlns="http://www.w3.org/2000/svg">
    <rect width="800" height="1122" fill="white"/>
    <rect x="663" y="394" width="70" height="20" fill="black"/>
  </svg>`)).png().toBuffer();
  const box: Region['box'] = [643, 374, 754, 518];
  // Cap here is 1122 * 0.6 = 673.2; the window rounds to 673, so comparing it with the unrounded cap looped forever.
  // A child-process timeout can interrupt that synchronous loop; an in-process test timeout cannot.
  const rendered = spawnSync(process.execPath, ['--import', 'tsx', '--eval', `
    const { readFileSync } = require('node:fs');
    const { renderPage } = require(${JSON.stringify(require.resolve('../src/lib/translate/render'))});
    renderPage(readFileSync(0), ${JSON.stringify([region({ box, source: 'ドン!', text: 'Boom!' })])}, 'en', ${JSON.stringify(NO_FONTS)})
      .then(out => process.stdout.write(out.buffer))
      .catch(err => { console.error(err); process.exitCode = 1; });
  `], { input: before, timeout: 5000, killSignal: 'SIGKILL' });
  assert.ifError(rendered.error);
  assert.equal(rendered.status, 0, rendered.stderr.toString());
  const meta = await sharp(rendered.stdout).metadata();
  assert.deepEqual([meta.width, meta.height, meta.format], [800, 1122, 'png']);
  assert.ok(await ink(before, box) > 1000, 'the original sound effect has ink');
  assert.equal(await ink(rendered.stdout, box), await ink(before, box), 'an open sound effect is left as drawn');
});

test('a closed bubble is painted over in its own shape, its outline kept, and the translation set inside', async () => {
  const before = await page({ bubble: true });
  const out = await renderPage(before, [region()], 'en', FIXTURE_FONTS);
  const meta = await sharp(out.buffer).metadata();
  assert.deepEqual([meta.width, meta.height, out.contentType], [W, H, 'image/png'], 'the page\'s size and format');
  const was = await ink(before, TEXT_BOX);
  const now = await ink(out.buffer, TEXT_BOX);
  assert.ok(was > 3000, `the old lettering: ${was}`);
  // Reintroduce by skipping the fill (text drawn over the original): the old lettering is all still there.
  assert.ok(now < was / 4, `the old lettering is painted over: ${was} -> ${now}`);
  assert.ok(now > 0, 'and the translation is written in it');
  // The outline stays: at its top (x 200, y 78-82), and where it curves at the top left (through 138,90 and 116,100).
  // Reintroduce by painting the bubble's bounding box rather than its shape: the curve is painted over.
  assert.ok(await ink(out.buffer, [190, 77, 210, 83]) > 40, 'the outline is still there');
  assert.ok(await ink(out.buffer, [112, 88, 142, 102]) > 50, 'all the way round');
  assert.equal(await ink(out.buffer, [0, 0, 60, 60]), 0, 'nothing outside the bubble changed');
});

test('a sound effect on the art is left as drawn; a longer caption on the art gets a box', async () => {
  const before = await page({ bubble: false });
  const was = await ink(before, TEXT_BOX);
  // Reintroduce by boxing every region: "ドン" gets a white box over the art.
  const sfx = await renderPage(before, [region({ source: 'ドン!', text: 'Boom!' })], 'en', NO_FONTS);
  assert.equal(await ink(sfx.buffer, TEXT_BOX), was, 'the sound effect is untouched');
  const caption = await renderPage(before, [region({ source: 'その頃、東京では', text: 'Meanwhile, in Tokyo' })], 'en', FIXTURE_FONTS);
  assert.ok(await ink(caption.buffer, TEXT_BOX) < was / 2, 'the caption is boxed and rewritten');
});

test('#519: a short text outside a bubble is set too when its region is marked keep (the opt-in mode)', async () => {
  const before = await page({ bubble: false });
  const was = await ink(before, TEXT_BOX);
  // An artbook's two-character name under an illustration: by default it reads as a sound effect and is left alone.
  assert.equal(await ink((await renderPage(before, [region({ source: '笛子', text: 'Fueko' })], 'en', NO_FONTS)).buffer, TEXT_BOX), was);
  // Reintroduce by dropping the `keep` check in renderPage: the name stays untranslated in the opt-in mode.
  const kept = await renderPage(before, [region({ source: '笛子', text: 'Fueko', keep: true })], 'en', NO_FONTS);
  assert.ok(await ink(kept.buffer, TEXT_BOX) < was / 2, 'boxed and rewritten');
});

test('a page keeps its format, and a region with nothing to say changes nothing', async () => {
  const jpg = await page({ bubble: true, format: 'jpeg' });
  const out = await renderPage(jpg, [region()], 'en', NO_FONTS);
  assert.equal(out.contentType, 'image/jpeg');
  assert.equal((await sharp(out.buffer).metadata()).format, 'jpeg');
  // An empty translation (OCR noise, per the prompt) leaves the bubble as it was.
  const png = await page({ bubble: true });
  const same = await renderPage(png, [region({ text: '  ' })], 'en', NO_FONTS);
  assert.equal(await ink(same.buffer, TEXT_BOX), await ink(png, TEXT_BOX));
});

/** A white page drawn from SVG shapes, and ink counted in rectangles of it. */
const svgPage = async (shapes: string, width = W, height = H) => sharp(Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="${width}" height="${height}" fill="white"/>${shapes}</svg>`)).png().toBuffer();

test('a crescent-shaped bubble gets a room over its text', async () => {
  // A closed C: its area centroid is in the open middle, to the right of the left arm holding the text.
  const before = await svgPage([
    '<rect width="400" height="300" fill="#888"/>',
    '<path d="M80 40 H260 V85 H130 V215 H260 V260 H80 Z" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="96" y="100" width="16" height="100" fill="black"/>',
  ].join(''));
  const column: Region['box'] = [88, 90, 120, 210];
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: column, text: 'Hi', letter: 16 })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.mask?.centroidInside, false);
  assert.equal(entry.outcome, 'fit');
  assert.ok(entry.room && entry.room[1] >= 0.6 * (column[3] - column[1]), `room height: ${entry.room?.[1]}`);
  assert.ok(entry.textRect && entry.textRect[0] >= 83 && entry.textRect[2] <= 128,
    'the translation stays in the arm containing the source');
});

test('a separate bubble inside another masks bounds stays its own group', async () => {
  // The small rectangle sits in the C's open middle: its bounds are contained, but the white shapes never touch.
  const before = await svgPage([
    '<rect width="400" height="300" fill="#888"/>',
    '<path d="M80 40 H260 V85 H130 V215 H260 V260 H80 Z" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="96" y="100" width="16" height="100" fill="black"/>',
    '<rect x="170" y="115" width="60" height="70" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="190" y="135" width="20" height="30" fill="black"/>',
  ].join(''));
  const regions = [
    region({ box: [88, 90, 120, 210], text: 'First', source: 'こんにちは', letter: 16 }),
    region({ box: [184, 130, 216, 170], text: 'Second', source: 'さようなら', letter: 16 }),
  ];
  // Exercise both input orders so grouping does not depend on which mask is smaller or which window starts first.
  for (const ordered of [regions, [...regions].reverse()]) {
    const report: GroupReport[] = [];
    await renderPage(before, ordered, 'en', FIXTURE_FONTS, report);
    assert.equal(report.length, 2, 'disjoint mask pixels must not merge on contained bounds');
    assert.deepEqual(report.map((g) => [g.n, g.source, g.text]), ordered.map((r) => [1, r.source, r.text]));
    assert.ok(report.every((g) => g.mask && g.paint), 'both shapes are accepted and painted independently');
    const big = report.find((g) => g.text === 'First')!.mask!.bounds;
    const small = report.find((g) => g.text === 'Second')!.mask!.bounds;
    assert.ok(small[0] > big[0] && small[1] > big[1] && small[2] < big[2] && small[3] < big[3],
      'the small mask bounds lie inside the C mask bounds');
  }
});

test('a padded text box crossing a tight arm still gets a room over its text', async () => {
  const before = await svgPage([
    '<rect width="400" height="300" fill="#888"/>',
    '<path d="M80 40 H260 V85 H130 V215 H260 V260 H80 Z" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="96" y="100" width="16" height="100" fill="black"/>',
  ].join(''));
  const column: Region['box'] = [88, 90, 124, 210];
  const letter = 16, pad = Math.round(0.3 * letter);
  // The detector's 5 px padding reaches x=129, crossing the tight arm's right outline at x=128.
  const box: Region['box'] = [column[0] - pad, column[1] - pad, column[2] + pad, column[3] + pad];
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box, text: 'Hi', letter })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  const entry = report[0];
  assert.equal(entry.mask?.centroidInside, false);
  assert.equal(entry.outcome, 'fit');
  assert.ok(entry.room && entry.room[1] >= 0.6 * (column[3] - column[1]), `room height: ${entry.room?.[1]}`);
  assert.ok(entry.textRect && entry.textRect[0] >= 83 && entry.textRect[2] <= 128,
    'the translation stays in the arm containing the source');
});

test('letters with a dark outline are not bubbles', async () => {
  const before = await svgPage('<rect width="400" height="300" fill="#888"/>' +
    [160, 190, 220].map((x) => `<rect x="${x}" y="115" width="24" height="24" fill="white" stroke="black" stroke-width="4"/>`).join(''));
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [154, 109, 250, 145], letter: 24 })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  assert.equal(report[0].mask, null, 'outlined letter interiors must use the caption path');
});

test('a seed outside the text does not start the fill', async () => {
  const before = await svgPage([
    '<rect width="400" height="300" fill="#888"/>',
    '<rect x="95" y="95" width="70" height="110" fill="white" stroke="black" stroke-width="4"/>',
    '<rect x="120" y="110" width="20" height="80" fill="black"/>',
    '<ellipse cx="235" cy="150" rx="60" ry="85" fill="white" stroke="black" stroke-width="4"/>',
    '<circle cx="220" cy="130" r="5" fill="black"/><circle cx="250" cy="130" r="5" fill="black"/>',
    '<path d="M215 170 Q235 190 255 170" fill="none" stroke="black" stroke-width="4"/>',
  ].join(''));
  // The group box stretches to three times the line's width and reaches into the face.
  const r = { ...region({ box: [100, 100, 280, 200], letter: 20, source: '敵か', text: 'An enemy?' }),
    lines: [[100, 100, 160, 200]] as Region['box'][] };
  const report: GroupReport[] = [];
  const out = await renderPage(before, [r], 'en', FIXTURE_FONTS, report);
  const face = { left: 180, top: 80, width: 110, height: 140 };
  const pixels = (bytes: Buffer) => sharp(bytes).extract(face).removeAlpha().raw().toBuffer();
  assert.deepEqual(await pixels(out.buffer), await pixels(before), 'the face and its features are untouched');
  assert.equal(report.length, 1);
});

test('a white panel with no outline is not a bubble', async () => {
  // A 300 × 160 white panel occupies 40% of this 400 × 300 page, without an outline or stray art.
  const before = await svgPage([
    '<rect width="400" height="300" fill="#888"/>',
    '<rect x="40" y="30" width="300" height="160" fill="white"/>',
    '<rect x="140" y="80" width="120" height="15" fill="black"/>',
    '<rect x="150" y="120" width="100" height="15" fill="black"/>',
  ].join(''));
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [130, 70, 270, 150] })], 'en', FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  assert.equal(report[0].mask, null, 'a panel must use the caption path');
});

test('a narrow column of vertical text is found in its wide bubble', async () => {
  // One column, 20 px wide, in a bubble 320 px wide: a search window the size of the column runs out of the bubble on
  // both sides. Reintroduce the fixed window (the box grown by its own size): the bubble reads as open, the line is
  // short (a sound effect, by that rule), and the Japanese is left as it was.
  const before = await svgPage('<ellipse cx="200" cy="150" rx="160" ry="70" fill="white" stroke="black" stroke-width="4"/><rect x="270" y="105" width="20" height="90" fill="black"/>', 800, 600);
  const column: Region['box'] = [266, 101, 294, 199];
  const out = await renderPage(before, [{ box: column, text: 'An enemy?', source: '敵か', letter: 20 }], 'en', FIXTURE_FONTS);
  assert.ok(await ink(before, [270, 105, 290, 195]) > 1500);
  assert.ok(await ink(out.buffer, [270, 105, 290, 195]) < 200, 'the column is painted over');
  assert.ok(await ink(out.buffer, [195, 77, 205, 83]) > 10, 'and the outline kept');
});

test('two lines in one bubble with two lobes are both painted over, and drawn as one', async () => {
  // Two circles joined into one shape, a column in each lobe, read right to left.
  const before = await svgPage([
    '<circle cx="250" cy="150" r="70" fill="white" stroke="black" stroke-width="4"/>',
    '<circle cx="150" cy="150" r="70" fill="white" stroke="black" stroke-width="4"/>',
    '<circle cx="250" cy="150" r="67" fill="white"/><circle cx="150" cy="150" r="67" fill="white"/>',
    '<rect x="240" y="110" width="20" height="80" fill="black"/><rect x="140" y="120" width="20" height="60" fill="black"/>',
  ].join(''));
  const out = await renderPage(before, [
    { box: [236, 106, 264, 194], text: "You're still breathing.", source: '息はあるな', letter: 20 },
    { box: [136, 116, 164, 184], text: 'An enemy?', source: '敵か？', letter: 20 },
  ], 'en', FIXTURE_FONTS);
  // Reintroduce the fixed window: the left lobe's line is read as open and short, and stays in Japanese.
  assert.ok(await ink(out.buffer, [240, 110, 260, 190]) < 400, 'the right lobe');
  assert.ok(await ink(out.buffer, [140, 120, 160, 180]) < 400, 'the left lobe');
});

test('a light panel closed off by the art is not a bubble: its art stays', async () => {
  // A caption in an empty-looking panel with a figure in it. The fill from the caption covers the whole panel and closes;
  // painted as a bubble, the figure went with it. Reintroduce by dropping the "holds its text and nothing else" check:
  // the circle is painted white.
  const before = await svgPage('<rect x="20" y="20" width="360" height="260" fill="white" stroke="black" stroke-width="4"/><circle cx="100" cy="150" r="40" fill="black"/><rect x="220" y="120" width="120" height="25" fill="black"/><rect x="220" y="155" width="100" height="25" fill="black"/>');
  const figure: [number, number, number, number] = [70, 120, 130, 180];
  const out = await renderPage(before, [{ box: [216, 116, 344, 184], text: 'Meanwhile, at the castle', source: 'その頃、城では', letter: 22 }], 'en', FIXTURE_FONTS);
  assert.equal(await ink(out.buffer, figure), await ink(before, figure), 'the figure is untouched');
  assert.ok(await ink(out.buffer, [220, 120, 340, 180]) < 2000, 'and the caption is boxed and rewritten');
});

test('drawing prepares full-width forms and Japanese punctuation for English', () => {
  assert.equal(prepareTranslation('Ａｚ０９！？，。　「Hi」『yes』〜～', 'en-US'), 'Az09!?,. “Hi”‘yes’~~');
});

test('drawing keeps CJK forms for Japanese and Chinese', () => {
  for (const lang of ['ja', 'zh-TW']) assert.equal(prepareTranslation('Ａ！　「愛」、。〜', lang), 'Ａ！　「愛」、。〜');
});

test('drawing keeps CJK Extension B ideographs, which sit above the emoji blocks', () => {
  // 𠮟 (U+20B9F) is the standard Japanese 叱; a filter of everything from U+1F000 up dropped it.
  for (const lang of ['ja', 'zh']) assert.equal(prepareTranslation('𠮟る𩸽', lang), '𠮟る𩸽');
});

test('drawing drops unsupported emoji and joiners but keeps supported hearts and music', () => {
  for (const lang of ['en', 'ja', 'zh']) assert.equal(prepareTranslation('♥♡♪☆★❤️👩‍👩‍👧‍👦🀀', lang), '♥♡♪☆★❤');
});

test('a tight bubble keeps its outline when the OCR box crosses it', async () => {
  const cols = [530, 485, 440].map((x, i) => `<rect x="${x}" y="${470 + i * 10}" width="34" height="${300 - i * 40}" fill="black"/>`).join('');
  const before = await sharp(Buffer.from(`<svg width="1000" height="1400" xmlns="http://www.w3.org/2000/svg">
    <rect width="1000" height="1400" fill="white"/>
    <ellipse cx="502" cy="620" rx="100" ry="230" fill="white" stroke="black" stroke-width="5"/>${cols}</svg>`)).png().toBuffer();
  // Letter is the padded line thickness: a 34 px column with about 24 px of unclip padding on each side.
  const out = await renderPage(before, [region({ box: [416, 446, 588, 794], letter: 82,
    text: "I don't understand what you're saying, Kirishima-senpai!" })], 'en', FIXTURE_FONTS);
  const sides: Region['box'][] = [[398, 580, 407, 660], [597, 580, 606, 660]];
  for (const side of sides) assert.equal(await ink(out.buffer, side), await ink(before, side), 'the sides of the outline survive');
  const { data, info } = await sharp(out.buffer).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let textInk = 0, escaped = 0;
  for (let y = 350; y < 890; y++) for (let x = 370; x < 635; x++) {
    const i = (y * info.width + x) * info.channels;
    if (data[i] + data[i + 1] + data[i + 2] >= 180) continue;
    const radius = ((x - 502) / 100) ** 2 + ((y - 620) / 230) ** 2;
    if (radius < 0.85) textInk++;
    if (radius > 1.12) escaped++;
  }
  assert.ok(textInk > 100, `translation inside the ellipse: ${textInk}`);
  assert.equal(escaped, 0, 'no translation ink outside the ellipse');
});

test('closed counters in Japanese lettering do not become the whole bubble', async () => {
  // A seed nearest the middle lands inside the middle square's white counter and leaves all five strokes behind.
  const squares = [420, 470, 520, 570, 620].map((y) =>
    `<rect x="483" y="${y}" width="40" height="40" fill="white" stroke="black" stroke-width="7"/>`).join('');
  const before = await sharp(Buffer.from(`<svg width="1000" height="1100" xmlns="http://www.w3.org/2000/svg">
    <rect width="1000" height="1100" fill="#bbb"/>
    <ellipse cx="503" cy="540" rx="110" ry="200" fill="white" stroke="black" stroke-width="5"/>${squares}</svg>`)).png().toBuffer();
  const out = await renderPage(before, [region({ box: [441, 378, 565, 702], letter: 124,
    source: '口日田ロ口', text: 'Hi' })], 'en', FIXTURE_FONTS);
  const column: Region['box'] = [479, 416, 527, 664];
  const was = await ink(before, column), now = await ink(out.buffer, column);
  assert.ok(was > 4000, `the hollow squares have ink: ${was}`);
  assert.ok(now < was / 2, `the squares are painted over with the bubble: ${was} -> ${now}`);
});

test('a small bubble holding a short line keeps its bubble and is translated', async () => {
  // Proportions of a real one (OpenMantra tojime_no_siora p. 2): a 55 x 103 bubble, padded letter 38, two characters.
  // A minimum of four letter squares refused it, and a short line with no bubble is left as a sound effect.
  const before = await svgPage(`<rect width="800" height="600" fill="#888"/>
    <ellipse cx="472" cy="300" rx="27" ry="51" fill="white" stroke="black" stroke-width="3"/>
    <rect x="466" y="278" width="12" height="14" fill="black"/><rect x="468" y="302" width="8" height="18" fill="black"/>`, 800, 600);
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [460, 272, 484, 326], letter: 38, source: 'あ？', text: 'Huh?' })], 'en',
    FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  assert.ok(report[0].mask, 'the bubble is found');
  assert.notEqual(report[0].outcome, 'sfx-skip');
  assert.ok(report[0].textRect, 'the translation is drawn');
});

test('the counter of a letter drawn on the art is still not a bubble', async () => {
  // 回 on grey art, no bubble: its white counters are closed shapes inside the text box. They must not be taken for a
  // bubble at the one-letter-square floor; the text goes the caption way instead.
  const before = await svgPage(`<rect width="800" height="600" fill="#888"/>
    <rect x="380" y="260" width="64" height="64" fill="white" stroke="black" stroke-width="6"/>
    <rect x="398" y="278" width="28" height="28" fill="#888" stroke="black" stroke-width="6"/>`, 800, 600);
  const report: GroupReport[] = [];
  await renderPage(before, [region({ box: [374, 254, 450, 330], letter: 76, source: '回回回回', text: 'Turn around' })], 'en',
    FIXTURE_FONTS, report);
  assert.equal(report.length, 1);
  assert.equal(report[0].mask, null, `a letter counter became a bubble: ${JSON.stringify(report[0].mask)}`);
});

/** A high-resolution scan with one column in a tall speech bubble. */
async function tallPage(rx: number, ry: number, colW: number): Promise<Buffer> {
  const letters = Array.from({ length: Math.floor(ry * 1.4 / 30) }, (_, i) =>
    `<rect x="${800 - colW / 2}" y="${1200 - ry * 0.7 + i * 30}" width="${colW}" height="12" fill="black"/>`).join('');
  return sharp(Buffer.from(`<svg width="1600" height="2400" xmlns="http://www.w3.org/2000/svg">
    <rect width="1600" height="2400" fill="#999"/>
    <ellipse cx="800" cy="1200" rx="${rx}" ry="${ry}" fill="white" stroke="black" stroke-width="6"/>
    ${letters}</svg>`)).png().toBuffer();
}

test('large original lettering still gets a translation when ten shrinking steps would stop too soon', async () => {
  const before = await tallPage(110, 330, 70);
  const out = await renderPage(before, [region({ box: [761, 965, 839, 1435], letter: 80,
    text: 'Kirishimasenpai'.repeat(4) })], 'en', FIXTURE_FONTS);
  assert.ok(await ink(out.buffer, [760, 1050, 840, 1350]) > 100, 'the painted bubble has translation ink');
});

test('a narrow one-column bubble uses its available width for English', async () => {
  const before = await tallPage(70, 260, 50);
  const report: GroupReport[] = [];
  const out = await renderPage(before, [region({ box: [771, 1014, 829, 1386], letter: 50,
    text: 'Kirishima-senpai, please explain what happened!' })], 'en', FIXTURE_FONTS, report);
  const { data, info } = await sharp(out.buffer).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let left = 850, right = 750;
  for (let y = 1040; y < 1360; y++) for (let x = 750; x < 850; x++) {
    const i = (y * info.width + x) * info.channels;
    if (data[i] + data[i + 1] + data[i + 2] < 180) { left = Math.min(left, x); right = Math.max(right, x); }
  }
  assert.ok(right - left >= 60, `translation uses at least 60 px of the 140 px bubble: ${right - left}`);
  // The old renderer shrank this into a thin scaled strip. Whole words now fit at a readable size (the owner chose whole
  // words over a larger hyphenated size). Checked through the report, not an ink count: on macOS Pango draws one fallback
  // face whatever font it is given, so ink counts measured there don't hold for Comic Neue (19 px, 1055 dark px in Alpine).
  assert.equal(report[0]?.outcome, 'fit', 'readable lettering fills that width rather than a thin scaled strip');
  assert.ok((report[0]?.glyphPx ?? 0) >= 17, `glyph size ${report[0]?.glyphPx}`);
});

test('padded large lettering does not force English into a scaled strip', async () => {
  const blocks = [710, 830].flatMap((x) => Array.from({ length: 15 }, (_, i) =>
    `<rect x="${x}" y="${950 + i * 32}" width="70" height="16" fill="black"/>`)).join('');
  const before = await sharp(Buffer.from(`<svg width="1600" height="2400" xmlns="http://www.w3.org/2000/svg">
    <rect width="1600" height="2400" fill="#bbb"/>
    <ellipse cx="800" cy="1200" rx="150" ry="340" fill="white" stroke="black" stroke-width="1"/>${blocks}</svg>`)).png().toBuffer();
  const out = await renderPage(before, [region({ box: [674, 904, 936, 1496], letter: 180,
    text: 'I absolutely refuse to accept this nonsense!' })], 'en', FIXTURE_FONTS);
  const { data, info } = await sharp(out.buffer).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const bands: number[] = [];
  let height = 0;
  // This rectangle lies wholly inside the ellipse, so only translation ink contributes to the line heights.
  for (let y = 1000; y < 1400; y++) {
    let count = 0;
    for (let x = 690; x < 910; x++) {
      const i = (y * info.width + x) * info.channels;
      if (data[i] + data[i + 1] + data[i + 2] < 180) count++;
    }
    if (count) height++;
    else if (height) { bands.push(height); height = 0; }
  }
  if (height) bands.push(height);
  // HEAD's unscaled English has line ink heights [25, 32, 25, 32, 25]; the old relative floor reduces the median to 13.
  const median = bands.sort((a, b) => a - b)[bands.length >> 1] ?? 0;
  assert.ok(median >= 25, `English line ink is at least as tall as HEAD's 25 px median: ${median} (${bands})`);
});

test('ordinary words stay whole when they fit at a readable size', async () => {
  assert.equal(typeof renderer.chooseTextFit, 'function', 'the renderer exposes its measured wrap and size choice');
  // These are the padded rooms from the tight ellipse above, with its actual padded line thickness.
  const sentence = 'I do not understand what you are saying, but I will try to help you if you give me a little more time.';
  for (const [w, h] of [[119, 301], [153, 153], [169, 108]]) {
    const fit = await renderer.chooseTextFit(w, h, 82, false, async (size, wrap) => {
      const { info } = await sharp({ text: { text: sentence, font: `Comic Neue, Noto Sans, Noto Sans SC Bold ${size}`,
        fontfile: path.join(FIXTURE_FONTS, 'ComicNeue-Bold.ttf'), width: w, dpi: 72, align: 'centre', wrap, rgba: true } }).png().toBuffer({ resolveWithObject: true });
      return { width: info.width, height: info.height };
    });
    assert.equal(fit.wrap, 'word', `ordinary words stay whole in the tight bubble's ${w} × ${h} room`);
  }
  const charSizes: number[] = [];
  const choice = await renderer.chooseTextFit(100, 100, 50, false, async (size, wrap) => {
    if (wrap === 'word-char') charSizes.push(size);
    return { width: 100, height: size <= (wrap === 'word' ? 30 : 38) ? 100 : 101 };
  });
  assert.equal(choice.wrap, 'word', 'a small size gain must not hyphenate ordinary words');
  assert.equal(choice.size, 30, 'keep the largest whole-word setting');
  assert.deepEqual(charSizes, [], 'a readable whole-word fit never measures character breaks');
});

test('Doctors stays whole in a narrow room when it fits at a readable size', async () => {
  const charSizes: number[] = [];
  const choice = await renderer.chooseTextFit(80, 100, 49, false, async (size, wrap) => {
    if (wrap === 'word-char') charSizes.push(size);
    return { width: 80, height: size <= (wrap === 'word' ? 18 : 26) ? 100 : 101 };
  });
  assert.equal(choice.wrap, 'word', 'Doctors… must not break just to gain more size');
  assert.equal(choice.size, 18);
  assert.equal(choice.fits, true);
  assert.deepEqual(charSizes, [], 'whole words at or above R = 15 stop the search');
});

test('an overlong word breaks only when the broken setting is readable', async () => {
  for (const charLimit of [20, 14]) {
    const choice = await renderer.chooseTextFit(80, 100, 49, false, async (size, wrap) => ({
      width: 80, height: size <= (wrap === 'word' ? 10 : charLimit) ? 100 : 101,
    }));
    assert.equal(choice.wrap, charLimit === 20 ? 'word-char' : 'word', `broken size limit ${charLimit}, R = 15`);
    assert.equal(choice.size, charLimit === 20 ? 20 : 10);
    assert.equal(choice.fits, true);
  }
});

test('unreadable character breaks use the size-nine fallback when no whole word fits', async () => {
  const choice = await renderer.chooseTextFit(80, 100, 49, false, async (size, wrap) => ({
    width: wrap === 'word' ? 81 : 80, height: size <= 14 ? 100 : 101, mode: wrap, size,
  }));
  assert.equal(choice.fits, false, 'no whole-word fit or readable broken setting exists');
  assert.equal(choice.wrap, 'word-char');
  assert.equal(choice.size, 9);
  assert.equal(choice.measured.mode, 'word-char', 'the fallback bitmap uses its reported wrapping');
  assert.equal(choice.measured.size, 9);
});

test('a padded letter size does not prevent an unscaled fit at nine pixels', async () => {
  const choice = await renderer.chooseTextFit(100, 100, 180, false, async (size) => ({
    width: 100, height: size <= 9 ? 100 : 101,
  }));
  assert.equal(choice.size, 9);
  assert.equal(choice.fits, true, 'size nine fits without scaling, regardless of the padded original letter size');
});


test('decimal boxes, as the page-vision helper gives them, draw without error and grow outward', async () => {
  // render.ts hands boxes to sharp, which only takes whole pixels; the helper's boxes are decimals (live, 2026-12-09).
  const report: GroupReport[] = [];
  const out = await renderPage(await page({ bubble: true }), [
    region({ box: [130.4, 120.6, 269.3, 179.2], lines: [[135.7, 125.2, 264.9, 139.8]] }),
    region({ box: [0.6, 0.4, 50.5, 30.5], text: 'A long caption. '.repeat(100) }),
    region({ box: [349.2, 269.9, 399.7, 299.6], text: 'Edge' }),
  ], 'en', FIXTURE_FONTS, report);
  assert.deepEqual([(await sharp(out.buffer).metadata()).width, (await sharp(out.buffer).metadata()).height], [W, H]);
  for (const e of report) for (const r of [e.paint, e.room, e.textRect]) {
    if (Array.isArray(r)) for (const v of r) assert.ok(Number.isInteger(v), `${e.text}: ${r}`);
  }
});

test('normalizeBox floors the start, ceils the end and clamps to the page', () => {
  assert.deepEqual(renderer.normalizeBox([130.4, 120.6, 269.3, 179.2], W, H), [130, 120, 270, 180]);
  assert.deepEqual(renderer.normalizeBox([-0.5, -3, 400.2, 300.9], W, H), [0, 0, W, H]);
  assert.deepEqual(renderer.normalizeBox([10, 20, 30, 40], W, H), [10, 20, 30, 40]);
});
