// The page-vision helper's client (lib/translate/vision.ts), its settings choice (visionSettings.ts) and its retry
// pacing (visionRetry.ts), against an in-process fake helper on 127.0.0.1 (port 0). No database, no network.
import test, { after, before, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  VisionDown, VisionRefused, VisionRejected, fetchPatches, health, readPage, storedRegions, visionLang,
  type VisionRegion,
} from '../src/lib/translate/vision';
import { pickVisionSettings } from '../src/lib/translate/visionSettings';
import { _resetVisionRetry, backoffMs, visionBlocked } from '../src/lib/translate/visionRetry';

const KEY = 'test-key-0123456789-abcdefghijklmnopqrstuvwxyz';
const PNG = Buffer.from('89504e470d0a1a0a0000000d49484452', 'hex');

interface Seen { method: string; url: string; auth: string | undefined; body: Buffer }
const seen: Seen[] = [];
/** What the fake answers next, by route; a function may also hang or destroy the socket. */
let answer: (req: Seen, res: http.ServerResponse) => void = () => {};

const region = (over: Partial<VisionRegion> = {}): VisionRegion => ({
  id: 'r0', cls: 'bubble', box: [10, 20, 110, 220],
  shape: { size: [400, 300], counts: [120000] }, ink: { size: [400, 300], counts: [120000] },
  blocks: [[60, 30, 90, 200], [20, 30, 50, 120]], fill: [0, 0, 0], outline: null, tilt: 0, text: 'こんにちは', ...over,
});

let server: http.Server;
let base = '';
const sockets = new Set<import('node:net').Socket>();

before(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const s = { method: req.method!, url: req.url!, auth: req.headers.authorization, body: Buffer.concat(chunks) };
      seen.push(s);
      answer(s, res);
    });
  });
  server.on('connection', (s) => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(async () => {
  for (const s of sockets) s.destroy();
  await new Promise<void>((r) => server.close(() => r()));
});

beforeEach(() => { seen.length = 0; answer = () => {}; });

const json = (res: http.ServerResponse, status: number, body: unknown) => {
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(JSON.stringify(body));
};
const cfg = () => ({ url: base, key: KEY });

test('step 1 sends the key as a bearer token, the language and the page bytes, and reads the regions', async () => {
  answer = (_s, res) => json(res, 200, { page_id: 'p1', width: 300, height: 400, regions: [region()] });
  const page = await readPage(cfg(), PNG, 'ja');
  assert.equal(seen.length, 1);
  assert.equal(seen[0].method, 'POST');
  assert.equal(seen[0].url, '/v1/pages?lang=ja');
  assert.equal(seen[0].auth, `Bearer ${KEY}`);
  assert.deepEqual(seen[0].body, PNG);
  assert.equal(page.pageId, 'p1');
  assert.deepEqual([page.width, page.height], [300, 400]);
  assert.equal(page.regions[0].text, 'こんにちは');
});

test('a URL with a path prefix and a trailing slash keeps its prefix', async () => {
  answer = (_s, res) => json(res, 200, { state: 'idle', loaded_at: null, pages_served: 0, version: '0' });
  await health({ url: `${base}/helper/`, key: KEY });
  assert.equal(seen[0].url, '/helper/v1/health');
  assert.equal(seen[0].auth, `Bearer ${KEY}`);
});

test('401 is VisionRejected on every call, and no error message carries the key', async () => {
  answer = (_s, res) => json(res, 401, { error: 'unauthorized' });
  for (const call of [() => readPage(cfg(), PNG, 'ja'), () => fetchPatches(cfg(), 'p1'), () => health(cfg())]) {
    await assert.rejects(call(), (e: Error) => {
      assert.ok(e instanceof VisionRejected, `${e.constructor.name}: ${e.message}`);
      assert.ok(!e.message.includes(KEY));
      return true;
    });
  }
});

test('503 and 429 on step 1 are VisionDown: the helper is there but cannot take the page now', async () => {
  for (const status of [503, 429, 500]) {
    answer = (_s, res) => json(res, status, { error: 'x' });
    await assert.rejects(readPage(cfg(), PNG, 'ja'), (e: Error) => e instanceof VisionDown && !e.message.includes(KEY), `status ${status}`);
  }
});

test('a refused connection and a dropped one are VisionDown, with no address or key in the message', async () => {
  const closed = http.createServer();
  await new Promise<void>((r) => closed.listen(0, '127.0.0.1', r));
  const port = (closed.address() as AddressInfo).port;
  await new Promise<void>((r) => closed.close(() => r()));
  await assert.rejects(readPage({ url: `http://127.0.0.1:${port}`, key: KEY }, PNG, 'ja'), (e: Error) => {
    assert.ok(e instanceof VisionDown, `${e.constructor.name}: ${e.message}`);
    assert.ok(!e.message.includes(KEY) && !e.message.includes(String(port)), e.message);
    return true;
  });
  answer = (s, res) => { res.socket?.destroy(); };
  await assert.rejects(readPage(cfg(), PNG, 'ja'), (e: Error) => e instanceof VisionDown);
});

test('a page the helper will not take (400, 413, 422) is VisionRefused, not a reason to wait', async () => {
  // 422: the helper's worker ran and refused this page; retrying it would hold the queue forever.
  for (const status of [400, 413, 422]) {
    answer = (_s, res) => json(res, status, { error: 'bad page' });
    await assert.rejects(readPage(cfg(), PNG, 'ja'), (e: Error) => e instanceof VisionRefused && !(e instanceof VisionDown), `status ${status}`);
  }
});

test('step 1 with an unexpected shape is refused rather than stored', async () => {
  answer = (_s, res) => json(res, 200, { page_id: 'p1', width: 300, height: 400, regions: [{ id: 'r0', cls: 'blob' }] });
  await assert.rejects(readPage(cfg(), PNG, 'ja'), (e: Error) => e instanceof VisionRefused);
});

test('step 2 decodes the patches', async () => {
  answer = (_s, res) => json(res, 200, { patches: [{ region_id: 'r1', x: 5, y: 6, w: 7, h: 8, png: PNG.toString('base64') }] });
  const patches = await fetchPatches(cfg(), 'p-1_x');
  assert.equal(seen[0].method, 'GET');
  assert.equal(seen[0].url, '/v1/pages/p-1_x/patches');
  assert.equal(seen[0].auth, `Bearer ${KEY}`);
  assert.deepEqual(patches, [{ regionId: 'r1', x: 5, y: 6, w: 7, h: 8, png: PNG }]);
});

test('step 2: 404 (expired, dropped, never there), 504 and a timeout are null, so the page is stored without patches', async () => {
  for (const status of [404, 504]) {
    answer = (_s, res) => json(res, status, { error: 'x' });
    assert.equal(await fetchPatches(cfg(), 'p1'), null, `status ${status}`);
  }
  answer = () => { /* never answers */ };
  assert.equal(await fetchPatches(cfg(), 'p1', { timeoutMs: 200 }), null);
});

test('step 2 with a helper that answers 503 is VisionDown, not null: the caller decides', async () => {
  answer = (_s, res) => json(res, 503, { error: 'x' });
  await assert.rejects(fetchPatches(cfg(), 'p1'), (e: Error) => e instanceof VisionDown);
});

test('a page id the client would have to escape is never sent', async () => {
  assert.equal(await fetchPatches(cfg(), '../health'), null);
  assert.equal(seen.length, 0);
});

test('health returns what the helper says', async () => {
  const said = { state: 'started', loaded_at: '2026-12-09T10:00:00+00:00', pages_served: 3, version: '0.1.0' };
  answer = (_s, res) => json(res, 200, said);
  assert.deepEqual(await health(cfg()), said);
});

test('the helper reads Japanese, Chinese, Korean and English; everything else keeps today\'s path', () => {
  for (const l of ['ja', 'zh', 'ko', 'en', 'ja-JP', 'zh-Hant', 'EN']) assert.equal(visionLang(l), true, l);
  for (const l of ['fr', 'es', 'pt-BR', '', 'unknown']) assert.equal(visionLang(l), false, l);
});

test('settings: the admin override when its URL is set, else the environment, else not configured', () => {
  const env = { TRANSLATE_VISION_URL: 'http://env.invalid/', TRANSLATE_VISION_KEY: 'env-key' };
  assert.deepEqual(pickVisionSettings({ url: 'http://admin.invalid', key: 'admin-key' }, env),
    { url: 'http://admin.invalid', key: 'admin-key', source: 'admin' });
  // An admin URL with no key is configured, and the helper will say the key is wrong (never the env key paired with it).
  assert.deepEqual(pickVisionSettings({ url: 'http://admin.invalid', key: null }, env), { url: 'http://admin.invalid', key: '', source: 'admin' });
  assert.deepEqual(pickVisionSettings({ url: '  ', key: 'admin-key' }, env), { url: 'http://env.invalid/', key: 'env-key', source: 'env' });
  assert.deepEqual(pickVisionSettings(null, env), { url: 'http://env.invalid/', key: 'env-key', source: 'env' });
  assert.deepEqual(pickVisionSettings(null, { TRANSLATE_VISION_URL: 'http://env.invalid' }), { url: 'http://env.invalid', key: '', source: 'env' });
  assert.equal(pickVisionSettings(null, {}), null);
  assert.equal(pickVisionSettings({ url: null, key: null }, { TRANSLATE_VISION_URL: ' ' }), null);
});

test('backoff while the helper is down: 5 s, 10 s, 20 s ... capped at 5 min', () => {
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7, 8, 50].map(backoffMs), [5000, 10000, 20000, 40000, 80000, 160000, 300000, 300000, 300000]);
});

test('stored regions: box, lines from blocks, letter from the blocks\' short side, the reading as source, the helper\'s fields kept', () => {
  const regions = storedRegions([region(), region({ id: 'r1', cls: 'sfx', shape: null, text: '', blocks: [[0, 0, 10, 40]] })], ['Hello']);
  assert.equal(regions.length, 2);
  const [bubble, sfx] = regions;
  assert.deepEqual(bubble.box, [10, 20, 110, 220]);
  assert.deepEqual(bubble.lines, [[60, 30, 90, 200], [20, 30, 50, 120]]);
  assert.equal(bubble.letter, 30);
  assert.equal(bubble.source, 'こんにちは');
  assert.equal(bubble.text, 'Hello');
  assert.deepEqual(bubble.vision, { id: 'r0', cls: 'bubble', shape: region().shape, ink: region().ink, blocks: region().blocks, fill: [0, 0, 0], outline: null, tilt: 0 });
  // A sound effect is never translated: no text, kept only so the renderer can leave it alone.
  assert.equal(sfx.text, '');
  assert.equal(sfx.source, '');
  assert.equal(sfx.vision?.cls, 'sfx');
  assert.equal(sfx.vision?.shape, undefined);
});

test('a 401 at step 2 keeps the paid-for page: stored without patches, and the rejection is noted for the next page', async () => {
  // pagesVision.ts imports the database module (checked when loaded); nothing here queries it.
  process.env.DATABASE_URL ||= 'postgres://unused/unused';
  process.env.JWT_SECRET ||= 'test-secret-for-vision-client-tests';
  const { translateWithHelper } = await import('../src/lib/translate/pagesVision');
  const sharp = (await import('sharp')).default;
  const page = await sharp({ create: { width: 300, height: 400, channels: 3, background: '#ffffff' } }).png().toBuffer();
  answer = (s, res) => s.method === 'POST'
    ? json(res, 200, { page_id: 'p1', width: 300, height: 400, regions: [region({ id: 'r1', cls: 'caption', text: '東京' })] })
    : json(res, 401, { error: 'unauthorized' });
  let chats = 0;
  const model = { chat: async () => { chats += 1; return { text: JSON.stringify({ lines: ['Tokyo'], names: [] }), timings: {} }; } };
  _resetVisionRetry();
  try {
    const out = await translateWithHelper(cfg(), page, 'ja', 'en', model as any, async () => ({ sourceLang: 'ja', names: [], previous: [] }));
    assert.equal(out.patches, null);
    assert.deepEqual(out.regions.map((r) => r.text), ['Tokyo']);
    assert.equal(chats, 1);
    assert.deepEqual(visionBlocked(cfg()), { why: 'rejected' }, 'the queue holds the next page as "helper key rejected"');
  } finally {
    _resetVisionRetry();
  }
});
