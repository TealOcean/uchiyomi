// Fail safe when the download pack lacks Comic Neue (I3). This file runs in its own process, so Comic Neue is never
// registered here: accented text keeps the bundled face, its letters fall back per character, nothing throws, and one
// warning (never the text) says so.
import { mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import sharp from 'sharp';
import { letteringFamilies, resetLetteringFontsForTest } from '../src/lib/translate/fonts';
import { renderVisionPage } from '../src/lib/translate/renderVision';
import type { GroupReport } from '../src/lib/translate/render';

test('without Comic Neue in the pack, accented text keeps Takezo, warns once without the text, and renders', async (t) => {
  const empty = mkdtempSync(path.join(process.env.TMPDIR ?? os.tmpdir(), 'no-pack-'));
  t.after(() => rmSync(empty, { recursive: true, force: true }));
  resetLetteringFontsForTest();
  const warnings: string[] = [];
  t.mock.method(console, 'warn', (...args: unknown[]) => { warnings.push(args.join(' ')); });
  assert.equal(letteringFamilies('caption', 'es', empty, 'Café déjà vu')[0], 'Takezo Condensed');
  assert.equal(letteringFamilies('dialogue', 'fr', empty, 'Ça va très bien')[0], 'Takezo Condensed');
  const notice = warnings.filter((w) => w.includes('Comic Neue is not available'));
  assert.equal(notice.length, 1, `one Comic Neue warning: ${JSON.stringify(warnings)}`);
  assert.ok(!notice[0].includes('Café') && !notice[0].includes('déjà'), 'the warning never includes the text');
  const W = 300, H = 200;
  const page = await sharp({ create: { width: W, height: H, channels: 3, background: 'white' } }).png().toBuffer();
  const report: GroupReport[] = [];
  const out = await renderVisionPage(page, [{ box: [50, 50, 250, 150], lines: [[50, 50, 250, 150]], text: 'Café déjà vu',
    source: 'こんにちは', letter: 15 }], [], 'es', empty, report);
  assert.ok(out.buffer.length > 0);
  assert.equal(report[0].font, 'Takezo Condensed');
});
