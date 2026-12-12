import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'fs';
import { join } from 'path';
const read = (p: string) => readFileSync(join(__dirname, '..', p), 'utf8');

test('the translating overlay never takes taps, speaks its label and follows the accent', () => {
  const c = read('components/TranslatingOverlay.tsx');
  assert.match(c, /pointer-events-none|pointerEvents: 'none'/);
  assert.match(c, /tr\('Translating this page'\)/);
  assert.match(c, /data-translating-page/);
  const css = read('app/globals.css');
  assert.match(css, /@keyframes tl-sweep/);
  assert.match(css, /@keyframes tl-pen/);
  assert.match(css, /@keyframes tl-ink/);
  assert.match(css, /rgb\(var\(--accent\)/);
  // Reduced motion: no sweep, no moving pen.
  assert.match(css, /prefers-reduced-motion: reduce\)[^}]*\.tl-sweep[^}]*display: none/s);
  // Inline animation would beat the reduced-motion rule, so the classes carry every animation.
  assert.doesNotMatch(c, /animation\s*:|animation[A-Z]/);
  assert.match(css, /\.tl-sweep\s*\{[^}]*animation: tl-sweep/);
  assert.match(css, /\.tl-pen\s*\{[^}]*animation: tl-pen/);
  assert.match(css, /\.tl-ink\s*\{[^}]*animation: tl-ink/);
  assert.match(css, /prefers-reduced-motion: reduce\)[\s\S]*?\.tl-pen, \.tl-ink \{ animation: none/);
});

const body = (src: string, name: string, len = 6000) => src.slice(src.indexOf(`function ${name}`)).slice(0, len);

test('I1: the sweep and pill are mounted only while the sign shows, and for its 0.4 s fade-out', () => {
  const c = read('components/TranslatingOverlay.tsx');
  // Reintroduce the always-mounted children and tl-sweep, tl-pen and tl-ink tick on every row of the column for ever.
  assert.match(c, /\{animate && \([\s\S]*className="tl-sweep"[\s\S]*className="tl-ink"[\s\S]*className="tl-pen"/);
  assert.match(c, /const animate = on \|\| fading;/);
  assert.match(c, /const t = setTimeout\(\(\) => setFading\(false\), 400\);\s*return \(\) => clearTimeout\(t\);/);
});

test('I2: in the column the sign shows only over a drawn page image, never a placeholder, strip or missing page', () => {
  const row = body(read('components/ReaderPage.tsx'), 'ReaderPageRow', 12000);
  // Reintroduce show={!!translating} and the sign lands on rows outside the render window and on missing pages.
  assert.match(row, /<TranslatingOverlay show=\{!!translating && !!src && !collapsed && !item\.missing\} \/>/);
});

test('M1: the sign stays while the page still holds its original for the translated image to load', () => {
  const rp = read('components/ReaderPage.tsx');
  const img = body(rp, 'ReaderImg');
  // Reintroduce no marker and the original sits unmarked between "done" and the translated image decoding.
  assert.match(img, /data-tl-wait=\{waiting \? '' : undefined\}/);
  const c = read('components/TranslatingOverlay.tsx');
  assert.match(c, /querySelector\('img\[data-tl-wait\]'\)/);
  assert.match(c, /new MutationObserver\(/);
  assert.match(c, /attributeFilter: \['data-tl-wait'\]/);
  assert.match(c, /const on = show \|\| hold;/);
  assert.match(c, /opacity: on \? 1 : 0/);
});

test('M3: a turned pair keys its images by position, so a translation swap keeps the image and fades', () => {
  const pair = body(read('components/ReaderPage.tsx'), 'SlideTurnedPair', 3000);
  assert.doesNotMatch(pair, /key=\{p\.src\}/);
  assert.equal((pair.match(/key=\{k\}/g) ?? []).length, 2);
});

test('M5: a superseded preload is stopped', () => {
  const img = body(read('components/ReaderPage.tsx'), 'ReaderImg');
  assert.match(img, /return \(\) => \{ live = false; if \(!next\.complete\) next\.src = ''; \};/);
});

test('SlidePending takes no box style', () => {
  assert.doesNotMatch(read('components/ReaderPage.tsx'), /boxStyle/);
});
