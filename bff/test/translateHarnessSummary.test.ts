import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { spawnSync } from 'node:child_process';
import sharp from 'sharp';
import type { GroupReport } from '../src/lib/translate/render';
import { summarize, summaryTable, type PageRecord } from '../scripts/translateHarnessSummary';

const group = (outcome: GroupReport['outcome'], glyphPx: number | null, outside = false): GroupReport => ({
  n: 1, boxes: [], source: 'こんにちは', text: 'Hello there.', letter: 20, dark: false, outcome,
  mask: outside ? { bounds: [0, 0, 100, 100], centroidInside: false } : null,
  paint: outcome === 'sfx-skip' || outcome === 'no-room' ? null : [0, 0, 100, 100],
  room: glyphPx === null ? null : [80, 80], size: glyphPx, glyphPx,
  textRect: glyphPx === null ? null : [10, 10, 50, 50],
  wrap: glyphPx === null ? null : 'word',
});
const page = (groups: GroupReport[], dropped: PageRecord['dropped'] = []): PageRecord => ({
  page: 'synthetic.png', width: 400, height: 300, ms: 10, groups, dropped,
});

test('summarize counts every outcome and measures only drawn glyphs', () => {
  const records = [
    page([group('fit', 20), group('scaled', 6, true)], [{ text: 'MIM', score: 0.4 }, { text: 'a', score: 0.3 }]),
    page([group('no-room', null), group('sfx-skip', null)]),
  ];
  assert.deepEqual(summarize(records), {
    pages: 2, groups: 4, blankOrTiny: 1, glyphP10: 6, glyphMedian: 20,
    noRoom: 1, boxed: 0, under12: 1, centroidOutside: 1, sfxSkip: 1, droppedLong: 1,
  });
  assert.equal(records[0].groups[0].glyphPx, 20, 'summarizing does not reorder the input');
});

test('summarize has zero counts and null percentiles without drawn groups', () => {
  const empty = {
    pages: 0, groups: 0, blankOrTiny: 0, glyphP10: null, glyphMedian: null,
    noRoom: 0, boxed: 0, under12: 0, centroidOutside: 0, sfxSkip: 0, droppedLong: 0,
  };
  assert.deepEqual(summarize([]), empty);
  assert.deepEqual(summarize([page([group('sfx-skip', null)])]), { ...empty, pages: 1, groups: 1, sfxSkip: 1 });
});

test('summary uses sorted index percentiles, a strict 12 px cutoff and Unicode characters', () => {
  const glyphs = [20, 19, 18, 17, 16, 15, 14, 13, 12, 11];
  const result = summarize([page(glyphs.map((px) => group('fit', px)), [
    { text: '𠮟', score: 0.4 }, { text: '𠮟あ', score: 0.3 },
  ])]);
  assert.equal(result.glyphP10, 12);
  assert.equal(result.glyphMedian, 16);
  assert.equal(result.under12, 1);
  assert.equal(result.blankOrTiny, 1);
  assert.equal(result.droppedLong, 1);
});

test('summaryTable prints the assessment measurement rows as Markdown', () => {
  const summary = summarize([page([group('fit', 20), group('scaled', 6), group('no-room', null)])]);
  assert.equal(summaryTable(summary), [
    '| Measurement | Value |',
    '|---|---|',
    '| Pages | 1 |',
    '| Bubble groups drawn | 3 |',
    '| Dialogue left **blank** or drawn **under 12 px** | 1 |',
    '| Size drawn, p10 / median (page px) | 6 / 20 |',
    '| Groups left as drawn, no room for text (all sources) | 1 |',
    '| Groups set in a box at the size floor (all sources) | 0 |',
    '| Groups drawn under 12 px (all sources) | 1 |',
    '| Shape centroid outside the shape | 0 |',
    '| Short text outside a bubble left as drawn (`sfx-skip`) | 0 |',
    '| OCR lines dropped for scoring under 0.5 (2 or more characters) | 0 |',
  ].join('\n'));
  assert.ok(summaryTable(summarize([])).includes('| Size drawn, p10 / median (page px) | n/a / n/a |'));
});

test('summary counts boxed groups and includes their glyph sizes in measurements', () => {
  const summary = summarize([page([group('fit', 30), group('scaled', 24), group('boxed', 12), group('boxed', 21)])]);
  assert.equal(summary.boxed, 2);
  assert.equal(summary.groups, 4);
  assert.equal(summary.glyphP10, 12);
  assert.equal(summary.glyphMedian, 24);
  assert.equal(summary.under12, 0);
  assert.equal(summary.blankOrTiny, 0);
  assert.ok(summaryTable(summary).includes('| Groups set in a box at the size floor (all sources) | 2 |'));
});

const cli = (...args: string[]) => spawnSync(process.execPath, ['--import', 'tsx', 'scripts/translate-harness.ts', ...args], {
  encoding: 'utf8', timeout: 10000,
});

test('harness --help exits successfully without an engine pack', () => {
  const result = cli('--help');
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /Usage:.*translate-harness/);
  for (const option of ['--pack', '--pages', '--out', '--lang', '--from', '--to']) assert.ok(result.stdout.includes(option));
});

test('harness rejects missing arguments, unknown flags and invalid page ranges', () => {
  for (const args of [[], ['--unknown'], ['--pack', 'pack', '--pages', 'pages', '--out', 'out', '--from', '-1'],
    ['--pack', 'pack', '--pages', 'pages', '--out', 'out', '--to', '1.5'],
    ['--pack', 'pack', '--pages', 'pages', '--out', 'out', '--from', '2', '--to', '1']]) {
    const result = cli(...args);
    assert.ifError(result.error);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /Usage:/);
  }
});

test('harness refuses output in the pages directory, including symlink aliases', (t) => {
  const root = fs.mkdtempSync(path.join(tmpdir(), 'translate-harness-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const pages = path.join(root, 'pages');
  fs.mkdirSync(pages);
  const alias = path.join(root, 'alias');
  fs.symlinkSync(pages, alias, 'dir');
  for (const out of [pages, path.join(pages, 'new', 'nested'), alias, path.join(alias, 'nested')]) {
    const result = cli('--pack', path.join(root, 'absent-pack'), '--pages', pages, '--out', out);
    assert.ifError(result.error);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /inside --pages/);
  }
  assert.deepEqual(fs.readdirSync(pages), [], 'refused paths are not created');
});

test('an empty folder produces a zero summary without loading the pack', (t) => {
  const root = fs.mkdtempSync(path.join(tmpdir(), 'translate-harness-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const pages = path.join(root, 'pages'), out = path.join(root, 'pages-output');
  fs.mkdirSync(pages);
  fs.writeFileSync(path.join(pages, 'ignore.txt'), 'not an image');
  const result = cli('--pack', path.join(root, 'absent-pack'), '--pages', pages, '--out', out);
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(out, 'summary.json'), 'utf8')), summarize([]));
  assert.equal(result.stdout.trim(), summaryTable(summarize([])));
  assert.deepEqual(fs.readdirSync(out), ['summary.json']);
});

test('harness rejects a page report that would collide with summary.json', async (t) => {
  const root = fs.mkdtempSync(path.join(tmpdir(), 'translate-harness-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const pages = path.join(root, 'pages'), out = path.join(root, 'out');
  fs.mkdirSync(pages);
  const image = await sharp(Buffer.from('<svg width="20" height="20" xmlns="http://www.w3.org/2000/svg"><rect width="20" height="20" fill="white"/></svg>')).png().toBuffer();
  fs.writeFileSync(path.join(pages, 'summary.png'), image);
  const result = cli('--pack', path.join(root, 'absent-pack'), '--pages', pages, '--out', out);
  assert.ifError(result.error);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /collide with summary.json/);
  assert.equal(fs.existsSync(out), false, 'collision is detected before any output is written');
  assert.deepEqual(fs.readFileSync(path.join(pages, 'summary.png')), image);
});
