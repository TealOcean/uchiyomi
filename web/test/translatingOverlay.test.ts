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
