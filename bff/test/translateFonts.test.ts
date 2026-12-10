import { afterEach, beforeEach, test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { GlobalFonts } from '@napi-rs/canvas';
import { letteringFamilies, resetLetteringFontsForTest } from '../src/lib/translate/fonts';
import { canvasFor, drawLettering, layout, runs } from '../src/lib/translate/letter';

const FONT_DIR = path.join(__dirname, 'fixtures', 'fonts');
const BANGERS = path.join(FONT_DIR, 'Bangers-Regular.ttf');
const SETTINGS = ['TRANSLATE_FONT_DIALOGUE', 'TRANSLATE_FONT_CAPTION'] as const;
let saved: (string | undefined)[];

beforeEach(() => {
  saved = SETTINGS.map((key) => process.env[key]);
  for (const key of SETTINGS) delete process.env[key];
  resetLetteringFontsForTest();
});
afterEach(() => {
  SETTINGS.forEach((key, i) => {
    if (saved[i] === undefined) delete process.env[key];
    else process.env[key] = saved[i];
  });
  resetLetteringFontsForTest();
});

function draw(families: string[]): number {
  const font = families.map((family) => JSON.stringify(family)).join(', ');
  const c = canvasFor(600, 180), ctx = c.getContext('2d');
  const laid = layout('LETTERING', { kind: 'rect', box: [0, 0, 600, 180] },
    { font, start: 48, floor: 48, max: 48, cjk: false, outline: 0 });
  drawLettering(ctx, laid, { fill: [0, 0, 0], outline: null, outlineWidth: 0 }, font, 0);
  assert.ok(ctx.getImageData(0, 0, 600, 180).data.some((v, i) => i % 4 === 3 && v > 0));
  return laid.width;
}

test('font override is used and a bad one falls back', (t) => {
  const warnings: unknown[][] = [];
  t.mock.method(console, 'warn', (...args: unknown[]) => { warnings.push(args); });
  const normal = letteringFamilies('caption', 'en', FONT_DIR);
  assert.equal(normal[0], 'Takezo Condensed');
  assert.ok(GlobalFonts.has(normal[0]));
  const normalWidth = draw(normal);

  process.env.TRANSLATE_FONT_CAPTION = BANGERS;
  resetLetteringFontsForTest();
  const overridden = letteringFamilies('caption', 'en', FONT_DIR);
  assert.equal(overridden[0], 'Bangers');
  assert.deepEqual(runs('LETTERING', overridden), [{ text: 'LETTERING', family: 'Bangers' }]);
  assert.notEqual(draw(overridden), normalWidth);
  assert.equal(letteringFamilies('dialogue', 'en', FONT_DIR)[0], 'Takezo Condensed');
  assert.equal(warnings.length, 0);

  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'translate-fonts-'));
  try {
    const text = path.join(temp, 'private-font.otf');
    const contents = 'private non-font contents';
    fs.writeFileSync(text, contents);
    for (const bad of [path.join(temp, 'missing.ttf'), text]) {
      process.env.TRANSLATE_FONT_CAPTION = bad;
      resetLetteringFontsForTest();
      warnings.length = 0;
      for (let i = 0; i < 3; i++) {
        const fallback = letteringFamilies('caption', 'en', FONT_DIR);
        assert.equal(fallback[0], 'Takezo Condensed');
        assert.equal(draw(fallback), normalWidth);
      }
      assert.equal(warnings.length, 1);
      const warning = JSON.stringify(warnings);
      assert.ok(warning.includes('TRANSLATE_FONT_CAPTION'));
      assert.ok(!warning.includes(bad));
      assert.ok(!warning.includes(temp));
      assert.ok(!warning.includes(contents));
    }
  } finally { fs.rmSync(temp, { recursive: true, force: true }); }
});

test('default family is Takezo Condensed for Latin targets and the script font for ja/zh/ar', () => {
  for (const kind of ['dialogue', 'caption'] as const) {
    for (const lang of ['en', 'fr', 'EN-us', 'ru']) {
      assert.deepEqual(letteringFamilies(kind, lang, FONT_DIR), ['Takezo Condensed', 'Noto Sans', 'Noto Sans SC']);
    }
    for (const lang of ['ja', 'zh', 'ZH_tw', 'ja-JP']) {
      assert.deepEqual(letteringFamilies(kind, lang, FONT_DIR), ['Noto Sans SC', 'Noto Sans']);
    }
    assert.deepEqual(letteringFamilies(kind, 'ar', FONT_DIR), ['Noto Sans Arabic', 'Noto Sans', 'Noto Sans SC']);
  }
  assert.deepEqual(runs('Hi Ω!', letteringFamilies('caption', 'en', FONT_DIR)), [
    { text: 'Hi ', family: 'Takezo Condensed' }, { text: 'Ω', family: 'Noto Sans' }, { text: '!', family: 'Takezo Condensed' },
  ]);
});

test('both settings are read once and select their own declared family', () => {
  process.env.TRANSLATE_FONT_DIALOGUE = BANGERS;
  assert.equal(letteringFamilies('dialogue', 'en', FONT_DIR)[0], 'Bangers');
  process.env.TRANSLATE_FONT_CAPTION = BANGERS;
  delete process.env.TRANSLATE_FONT_DIALOGUE;
  assert.equal(letteringFamilies('caption', 'en', FONT_DIR)[0], 'Takezo Condensed');
  assert.equal(letteringFamilies('dialogue', 'en', FONT_DIR)[0], 'Bangers');
  resetLetteringFontsForTest();
  assert.equal(letteringFamilies('caption', 'en', FONT_DIR)[0], 'Bangers');
  assert.equal(letteringFamilies('dialogue', 'en', FONT_DIR)[0], 'Takezo Condensed');
  for (const lang of ['ja', 'zh', 'ar']) {
    assert.notEqual(letteringFamilies('caption', lang, FONT_DIR)[0], 'Bangers');
  }
});

test('relative and unreadable overrides warn once per setting without disclosing details', (t) => {
  const warnings: unknown[][] = [];
  t.mock.method(console, 'warn', (...args: unknown[]) => { warnings.push(args); });
  const read = fs.readFileSync;
  t.mock.method(fs, 'readFileSync', (...args: Parameters<typeof read>) => {
    if (args[0] === BANGERS) throw new Error(`EACCES: private details ${BANGERS}`);
    return read(...args);
  });
  process.env.TRANSLATE_FONT_DIALOGUE = BANGERS;
  process.env.TRANSLATE_FONT_CAPTION = 'relative-private-font.ttf';
  for (let i = 0; i < 3; i++) for (const kind of ['dialogue', 'caption'] as const) {
    const families = letteringFamilies(kind, 'en', FONT_DIR);
    assert.equal(families[0], 'Takezo Condensed');
    assert.doesNotThrow(() => draw(families));
  }
  assert.equal(warnings.length, 2);
  for (const setting of SETTINGS) assert.equal(warnings.filter((args) => JSON.stringify(args).includes(setting)).length, 1);
  const logged = JSON.stringify(warnings);
  assert.ok(!logged.includes('private'));
  assert.ok(!logged.includes(BANGERS));
  assert.ok(!logged.includes('EACCES'));
});

// I3: Takezo has no accented Latin, so per-letter fallback drew "Caf|é|" with a lowercase sans é between capitals.
test('a text with letters Takezo lacks letters wholly in Comic Neue; a text Takezo covers keeps Takezo', () => {
  for (const [lang, text] of [['es', '¿Señor, qué pasó?'], ['fr', 'Déjà vu, ça! Café'], ['de', 'Straße über']]) {
    for (const kind of ['dialogue', 'caption'] as const) {
      const families = letteringFamilies(kind, lang, FONT_DIR, text);
      assert.equal(families[0], 'Comic Neue');
      assert.deepEqual(runs(text, families), [{ text, family: 'Comic Neue' }], `${kind} ${lang} draws in one family`);
    }
  }
  // Punctuation Takezo lacks (’ ¿ °) doesn't move a text off it; only letters decide.
  const english = 'HELLO there, DON’T go! 30°, ¿OK?';
  const families = letteringFamilies('caption', 'fr', FONT_DIR, english);
  assert.equal(families[0], 'Takezo Condensed');
  assert.ok(runs(english, families).filter((run) => run.family === 'Takezo Condensed').map((run) => run.text).join('').includes('HELLO there, DON'));
  // A letter neither Latin face has (Greek) doesn't move the text off Takezo; that letter alone falls back.
  assert.equal(letteringFamilies('caption', 'en', FONT_DIR, 'Hi Ω!')[0], 'Takezo Condensed');
});

test('a user font setting still wins over the accented-text fallback', () => {
  // The user's font lacks the accents too (Takezo's own file, under its declared family): it is still used.
  const takezo = path.join(FONT_DIR, 'TakezoCondensed.otf'), text = 'Café déjà vu';
  process.env.TRANSLATE_FONT_CAPTION = takezo;
  const caption = letteringFamilies('caption', 'fr', FONT_DIR, text);
  assert.equal(caption[0], 'Takezo');
  assert.ok(runs(text, caption).some((run) => run.family === 'Takezo'));
  assert.equal(letteringFamilies('dialogue', 'fr', FONT_DIR, text)[0], 'Comic Neue');
  resetLetteringFontsForTest();
  process.env.TRANSLATE_FONT_DIALOGUE = takezo;
  assert.equal(letteringFamilies('dialogue', 'es', FONT_DIR, '¿Señor?')[0], 'Takezo');
  process.env.TRANSLATE_FONT_CAPTION = BANGERS;
  resetLetteringFontsForTest();
  assert.equal(letteringFamilies('caption', 'es', FONT_DIR, '¿Señor?')[0], 'Bangers');
});
