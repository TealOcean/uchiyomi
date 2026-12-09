// Admin → Settings → Translate pages, the page-vision helper (workstream D, components/TranslateVisionSettings.tsx):
// the helper's state as the server found it, its address, and a write-only key box that says only whether one is set.
// "Check helper" asks this server, which asks the helper; the browser never calls the helper itself.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'fs';
import { join } from 'path';
import * as React from 'react';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { setActiveLocale } from '../lib/format';
import { setActiveDict } from '../lib/i18n';
import { TranslateRow, type TranslateEngine } from '../components/TranslateSettings';
import { keepHealth, visionSaveBody, type VisionAdmin } from '../lib/translateVision';

(globalThis as { React?: unknown }).React = React;
setActiveLocale('en');

const ROOT = join(__dirname, '..');
const read = (p: string) => readFileSync(join(ROOT, p), 'utf8');

const vision = (o: Partial<VisionAdmin> = {}): VisionAdmin => ({
  configured: true, source: 'admin', url: 'http://127.0.0.1:8765', keySet: true, health: 'idle', problem: null, ...o,
});
const engine = (v: VisionAdmin | undefined): TranslateEngine => ({
  enabled: true, state: 'ready', size: 'small', pick: 'small', done: 0, total: 0, need: 0, free: 0, ram: 0,
  running: false, external: false, problem: null, ...(v ? { vision: v } : {}),
});
const render = (v: VisionAdmin | undefined, problem: string | null = null) => {
  const qc = new QueryClient();
  qc.setQueryData(['admin-translate'], { ...engine(v), problem });
  return renderToStaticMarkup(createElement(QueryClientProvider, { client: qc }, createElement(TranslateRow)));
};

test('the row shows the helper\'s state: Started, Idle, Down, Key rejected, or not set up', () => {
  setActiveDict({});
  assert.match(render(vision({ health: 'started' })), /data-vision-health="started"[^>]*>[^<]*Started/);
  assert.match(render(vision({ health: 'idle' })), /data-vision-health="idle"[^>]*>[^<]*Idle/);
  assert.match(render(vision({ health: 'down' })), /data-vision-health="down"[^>]*>[^<]*Down/);
  assert.match(render(vision({ health: 'rejected', problem: 'helper key rejected' })), /data-vision-health="rejected"[^>]*>[^<]*Key rejected/);
  assert.match(render(vision({ configured: false, source: null, url: null, keySet: false, health: null })),
    /data-vision-health="none"[^>]*>[^<]*Not set up/);
  // An answer from a server before the helper: no helper part at all, and nothing breaks.
  assert.doesNotMatch(render(undefined), /data-translate-vision/);
});

test('the address field holds the admin\'s address; the environment\'s is shown as where it comes from', () => {
  setActiveDict({});
  const admin = render(vision());
  assert.match(admin, /<input[^>]*data-vision-url="true"[^>]*value="http:\/\/127\.0\.0\.1:8765"/);
  const env = render(vision({ source: 'env', url: 'http://127.0.0.1:9000' }));
  assert.match(env, /data-vision-source="env"/);
  assert.match(env, /http:\/\/127\.0\.0\.1:9000/);
  assert.match(env, /<input[^>]*data-vision-url="true"[^>]*value=""/, 'the override field starts empty');
});

test('the key box is write-only: a password box, always empty, that says whether a key is set', () => {
  setActiveDict({});
  const set = render(vision({ keySet: true }));
  const box = set.match(/<input[^>]*data-vision-key="true"[^>]*>/)?.[0] ?? '';
  assert.match(box, /type="password"/);
  assert.match(box, /autoComplete="new-password"|autocomplete="new-password"/i);
  assert.match(box, /value=""/);
  assert.match(set, /data-vision-key-set="true"[^>]*>[^<]*set/);
  assert.match(render(vision({ keySet: false })), /data-vision-key-set="false"[^>]*>[^<]*not set/);
});

test('the helper\'s words go through the app\'s translation function', () => {
  setActiveDict({
    'Page-vision helper': 'Assistant de vision', Started: 'Démarré', Idle: 'Inactif', Down: 'Injoignable',
    'Key rejected': 'Clé refusée', 'Not set up': 'Non configuré', 'Check helper': 'Vérifier', set: 'définie',
    'not set': 'non définie', 'Helper address': 'Adresse', 'Helper key': 'Clé', Save: 'Enregistrer',
  });
  try {
    const html = render(vision({ health: 'idle' }));
    for (const w of ['Assistant de vision', 'Inactif', 'Vérifier', 'définie', 'Adresse', 'Clé', 'Enregistrer']) assert.match(html, new RegExp(w), w);
    assert.match(render(vision({ health: 'rejected' })), /Clé refusée/);
    assert.match(render(vision({ health: 'down' })), /Injoignable/);
    assert.match(render(vision({ health: 'started' })), /Démarré/);
  } finally { setActiveDict({}); }
});

test('Check helper asks this server again; the browser never calls the helper', () => {
  const src = read('components/TranslateVisionSettings.tsx');
  assert.doesNotMatch(src, /\bfetch\(/, 'a direct request from the browser');
  assert.doesNotMatch(src, /vision\.url\s*[,)]/, 'the helper\'s address handed to a request');
  assert.match(src, /refetchQueries\(\{ queryKey: KEY \}\)/);
  assert.match(src, /api<TranslateEngine>\('\/api\/admin\/translate', \{ method: 'PUT', json: \{ vision: /);
});

test('the save body: the address trimmed, a blank key left out (kept), Clear sends an empty address', () => {
  assert.deepEqual(visionSaveBody(' http://127.0.0.1:8765 ', ''), { url: 'http://127.0.0.1:8765' });
  assert.deepEqual(visionSaveBody('http://127.0.0.1:8765', 'k-123'), { url: 'http://127.0.0.1:8765', key: 'k-123' });
  assert.deepEqual(visionSaveBody('', 'k-123'), { url: '' });
});

test('an answer with no health (PUT, DELETE, download, or the engine not ready) reads "Not checked", never "Down"', () => {
  setActiveDict({});
  const html = render(vision({ health: null }));
  assert.match(html, /data-vision-health="unknown"[^>]*>[^<]*Not checked/);
  assert.match(html, /Check helper/);
  const { health: _gone, ...noHealth } = vision();
  assert.match(render(noHealth as VisionAdmin), /data-vision-health="unknown"/, 'health missing altogether');
  setActiveDict({ 'Not checked': 'Non vérifié' });
  try { assert.match(render(vision({ health: null })), /Non vérifié/); } finally { setActiveDict({}); }
});

test('a PUT answer for the same helper settings keeps the health the last GET found', () => {
  const prev = engine(vision({ health: 'started' }));
  const next = engine(vision({ health: null }));
  assert.equal(keepHealth(prev, next).vision?.health, 'started', 'the switch flipped: the helper is the same');
  // Settings that changed (address, key, source): what was found no longer applies.
  for (const o of [{ url: 'http://127.0.0.1:9000' }, { keySet: false }, { source: 'env' as const }, { configured: false }]) {
    assert.equal(keepHealth(prev, engine(vision({ ...o, health: null }))).vision?.health, null, JSON.stringify(o));
  }
  // A GET's own health always wins; an answer with no vision is kept as is.
  assert.equal(keepHealth(prev, engine(vision({ health: 'down' }))).vision?.health, 'down');
  assert.equal(keepHealth(prev, engine(undefined)).vision, undefined);
  assert.equal(keepHealth(undefined, next).vision?.health, null);
  assert.match(read('components/TranslateSettings.tsx'), /qc\.setQueryData\(KEY, \(prev: TranslateEngine \| undefined\) => keepHealth\(prev, next\)\)/);
});

test('with the helper configured, the row no longer says pages never leave this server: it says where they go', () => {
  setActiveDict({});
  const helper = render(vision());
  assert.ok(!helper.includes('pages never leave it'), 'the helper reads pages on another computer');
  assert.match(helper, /Japanese, Chinese, Korean and English pages are read by the page-vision helper on another computer/);
  for (const off of [undefined, vision({ configured: false, source: null, url: null, keySet: false, health: null })]) {
    assert.match(render(off), /Runs on this server: pages never leave it\./);
  }
});

test('a helper problem shows once, on the helper\'s row, never as "Translation stopped."', () => {
  setActiveDict({});
  const waiting = 'waiting for the page-vision helper';
  const html = render(vision({ health: 'down', problem: waiting }), waiting);
  assert.doesNotMatch(html, /Translation stopped\./);
  assert.equal(html.split(waiting).length - 1, 1, 'the problem appears once');
  // Any other problem still stops translation and says so.
  assert.match(render(vision(), 'not enough free memory'), /Translation stopped\./);
  assert.match(render(undefined, 'not enough free memory'), /Translation stopped\./);
});
