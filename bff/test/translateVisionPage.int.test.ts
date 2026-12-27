// Translated pages through the page-vision helper (lib/translate/vision.ts, workstream D): the real queue, routes and
// database, an engine of fakes (no OCR process, no model) and a fake helper on 127.0.0.1 (port 0). What is checked: which
// pages go to the helper, what the model is told, what is stored (regions, patches, the engine key), and how the queue
// waits when the helper is down or turns the key down.
//
// Skipped unless TEST_DATABASE_URL is set.
import test, { before, after, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const DSN = process.env.TEST_DATABASE_URL;
let ROOT = '';
if (DSN) {
  ROOT = mkdtempSync(join(tmpdir(), 'yomi-translate-vision-'));
  process.env.DATABASE_URL = DSN;
  process.env.JWT_SECRET = process.env.JWT_SECRET || 'test-secret-at-least-16-chars';
  process.env.CONFIG_DIR = process.env.CONFIG_DIR || '/tmp/uchiyomi-test-config';
  process.env.CACHE_DIR = join(ROOT, 'cache');
  process.env.LIBRARY_BACKEND = 'owned';
  process.env.LIBRARY_ROOT = join(ROOT, 'lib');
  process.env.DL_ROOT = join(ROOT, 'dl');
  process.env.TRANSLATE_DIR = join(ROOT, 'translate');
  delete process.env.TRANSLATE_VISION_URL;
  delete process.env.TRANSLATE_VISION_KEY;
}
const skip = DSN ? false : 'set TEST_DATABASE_URL to run';

// eslint-disable-next-line @typescript-eslint/no-var-requires
const AdmZip = require('adm-zip');

const JA = 's_tv_ja', FR = 's_tv_fr';
const A = 'b_tv_ja1', F = 'b_tv_fr1';
const USER = 'tv-member', ADMIN = 'tv-admin';
const KEY = 'test-helper-key-0123456789abcdefghijklmnop';
const OTHER_KEY = 'test-helper-key-zyxwvutsrqponmlkjihgfedcba';
const PNG_PATCH = Buffer.from('89504e470d0a1a0a0000000d4948445200000001', 'hex');

let q: any, app: any, sharp: any;
let engine: typeof import('../src/lib/translate/engine');
let queue: typeof import('../src/lib/translate/queue');
let retry: typeof import('../src/lib/translate/visionRetry');
let userId = '', adminId = '';
const as = () => ({ authorization: `Bearer ${app.jwt.sign({ sub: userId, role: 'user' })}` });
const asAdmin = () => ({ authorization: `Bearer ${app.jwt.sign({ sub: adminId, role: 'admin' })}` });

/** What happened, in order: 'ocr', 'chat', 'helper:<method> <url>'. */
const events: string[] = [];
const told: { system: string; content: any }[] = [];
const helperAuth: (string | undefined)[] = [];
/** The fake helper's next answers to step 1 and step 2 (status and body); shifted per request, the last one repeats. */
let step1: { status: number; body?: unknown }[] = [];
let step2: { status: number; body?: unknown }[] = [];

const rle = { size: [400, 300], counts: [120000] };
const helperRegions = [
  { id: 'r0', cls: 'bubble', box: [200, 20, 280, 200], shape: rle, ink: rle, blocks: [[240, 30, 270, 190], [205, 30, 235, 120]], fill: [0, 0, 0], outline: null, tilt: 0, text: 'こんにちは' },
  { id: 'r1', cls: 'caption', box: [20, 300, 120, 340], shape: rle, ink: rle, blocks: [[20, 300, 120, 340]], fill: [255, 255, 255], outline: [0, 0, 0], tilt: 3, text: '東京' },
  { id: 'r2', cls: 'sfx', box: [150, 220, 260, 290], shape: null, ink: rle, blocks: [[150, 220, 260, 290]], fill: null, outline: null, tilt: -10, text: '' },
];
const readOk = { status: 200, body: { page_id: 'page-1', width: 300, height: 400, regions: helperRegions } };
const patchesOk = { status: 200, body: { patches: [{ region_id: 'r1', x: 20, y: 300, w: 100, h: 40, png: PNG_PATCH.toString('base64') }] } };

let helper: http.Server;
let helperUrl = '';
const sockets = new Set<Socket>();

const fakeEngine = () => ({
  ocr: {
    async read() {
      events.push('ocr');
      return { lines: [{ box: [20, 20, 200, 44] as [number, number, number, number], text: 'Bonjour', score: 0.97, tall: false }], width: 300, height: 400, ms: 1 };
    },
    stop() {},
    running: true,
  },
  model: {
    async chat(system: string, content: unknown, schema: any) {
      events.push('chat');
      told.push({ system, content });
      const n = schema.properties.lines.minItems as number;
      return { text: JSON.stringify({ lines: Array.from({ length: n }, (_, i) => `Line ${i + 1}`), names: [] }), timings: {} };
    },
    stop() {},
    running: true,
    vision: true,
  },
  fontDir: '/nonexistent-fonts',
});

async function cbz(id: string, folder: string) {
  const z = new AdmZip();
  z.addFile('001.png', await sharp({ create: { width: 300, height: 400, channels: 3, background: '#ffffff' } }).png().toBuffer());
  mkdirSync(join(ROOT, 'dl', folder), { recursive: true });
  writeFileSync(join(ROOT, 'dl', folder, `${id}.cbz`), z.toBuffer());
}

function installed() {
  const dir = process.env.TRANSLATE_DIR!;
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const { PACK_TAG, platformKey } = require('../src/lib/translate/pin') as typeof import('../src/lib/translate/pin');
  writeFileSync(join(dir, 'installed.json'), JSON.stringify({ tag: PACK_TAG, platform: platformKey(), size: 'small', at: new Date().toISOString() }));
}
/** The admin's helper settings, the key sealed as the admin route stores it (visionSettings.ts sealVisionKey). */
const setHelper = (url: string | null, key: string | null) => {
  const { sealVisionKey } = require('../src/lib/translate/visionSettings') as typeof import('../src/lib/translate/visionSettings');
  return q('UPDATE server_settings SET translate_vision_url = $1, translate_vision_key = $2 WHERE id = 1', [url, key === null ? null : sealVisionKey(key)]);
};

/** The fake clock the queue's waits run on: a wait moves it on at once and is recorded. */
let clock = 1_000_000;
const waits: number[] = [];

before(async () => {
  if (!DSN) return;
  // The engine is offered only where a pack is published (Linux); borrow one so this also runs on a development Mac,
  // as translateVision.test.ts does. Nothing is downloaded or started: the engine here is fakes.
  const pin = require('../src/lib/translate/pin') as typeof import('../src/lib/translate/pin');
  if (!pin.PACKS[pin.platformKey()]) pin.PACKS[pin.platformKey()] = pin.PACKS['linux-arm64'];
  sharp = (await import('sharp')).default;
  helper = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      events.push(`helper:${req.method} ${req.url}`);
      helperAuth.push(req.headers.authorization);
      const list = req.method === 'POST' ? step1 : step2;
      const next = list.length > 1 ? list.shift()! : list[0] ?? { status: 500 };
      res.writeHead(next.status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(next.body ?? { error: 'x' }));
    });
  });
  helper.on('connection', (s) => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  await new Promise<void>((r) => helper.listen(0, '127.0.0.1', r));
  helperUrl = `http://127.0.0.1:${(helper.address() as AddressInfo).port}`;

  const { migrate } = await import('../src/lib/migrate');
  ({ q } = (await import('../src/lib/db')) as any);
  await migrate();
  engine = await import('../src/lib/translate/engine');
  queue = await import('../src/lib/translate/queue');
  retry = await import('../src/lib/translate/visionRetry');
  engine._setEngineForTests(fakeEngine() as any);
  retry._setVisionClockForTests({ now: () => clock, sleep: async (ms) => { waits.push(ms); clock += ms; } });

  await q('DELETE FROM lib_series WHERE id = ANY($1)', [[JA, FR]]);
  await q('DELETE FROM users WHERE username = ANY($1)', [[USER, ADMIN]]);
  for (const [series, book, lang, folder] of [[JA, A, 'ja', 'T!tv/Ribbon'], [FR, F, 'fr', 'T!tv/Ruban']] as const) {
    await cbz(book, folder);
    await q(`INSERT INTO lib_series (id, source, title, folder, books_count, lang) VALUES ($1,'T!tv',$2,$3,1,$4)`, [series, folder, folder, lang]);
    await q(`INSERT INTO lib_books (id, series_id, source, file, number, title, pages, root) VALUES ($1,$2,'T!tv',$3,1,'Chapter 1',1,$4)`,
      [book, series, `${folder}/${book}.cbz`, join(ROOT, 'dl')]);
  }
  userId = (await q(`INSERT INTO users (display_name, username, role, password_hash, auth_kind) VALUES ($1,$1,'user','x','password') RETURNING id`, [USER]))[0].id;
  adminId = (await q(`INSERT INTO users (display_name, username, role, password_hash, auth_kind) VALUES ($1,$1,'admin','x','password') RETURNING id`, [ADMIN]))[0].id;

  const Fastify = (await import('fastify')).default;
  const jwt = (await import('@fastify/jwt')).default;
  app = Fastify();
  await app.register(jwt, { secret: process.env.JWT_SECRET! });
  await app.register((await import('../src/routes/translate')).default);
  await app.ready();
});

beforeEach(async () => {
  if (!DSN) return;
  await queue._queueSettled();
  queue.clearQueue();
  retry._resetVisionRetry();
  events.length = 0; told.length = 0; helperAuth.length = 0; waits.length = 0;
  step1 = [readOk];
  step2 = [patchesOk];
  delete process.env.TRANSLATE_VISION_URL;
  delete process.env.TRANSLATE_VISION_KEY;
  await q('DELETE FROM page_translations WHERE book_id = ANY($1)', [[A, F]]);
  await q('DELETE FROM translate_names WHERE series_id = ANY($1)', [[JA, FR]]);
  installed();
  await q('UPDATE server_settings SET translate_pages = true WHERE id = 1');
  await setHelper(helperUrl, KEY);
});

after(async () => {
  if (!DSN) return;
  await queue?._queueSettled();
  queue?.clearQueue();
  retry?._setVisionClockForTests(null);
  retry?._resetVisionRetry();
  engine?._setEngineForTests(null);
  await q('UPDATE server_settings SET translate_pages = false, translate_vision_url = NULL, translate_vision_key = NULL WHERE id = 1').catch(() => {});
  await app?.close();
  for (const s of sockets) s.destroy();
  await new Promise<void>((r) => helper.close(() => r()));
  await q('DELETE FROM lib_series WHERE id = ANY($1)', [[JA, FR]]).catch(() => {});
  await q('DELETE FROM users WHERE username = ANY($1)', [[USER, ADMIN]]).catch(() => {});
  rmSync(ROOT, { recursive: true, force: true });
});

const ask = (book: string) =>
  app.inject({ method: 'POST', url: `/api/books/${book}/translations`, headers: as(), payload: { lang: 'en', from: 1 } });
const status = async (book: string) => (await app.inject({ method: 'GET', url: `/api/books/${book}/translations?lang=en`, headers: as() })).json();
const rows = (book: string) => q(`SELECT engine, status, regions, error FROM page_translations WHERE book_id = $1`, [book]);
const patchRows = (book: string) => q(`SELECT engine, region_id, x, y, w, h, png FROM page_translation_patches WHERE book_id = $1`, [book]);

test('a Japanese page goes to the helper: its regions are stored, sound effects are not translated, patches are kept', { skip }, async () => {
  assert.equal((await ask(A)).statusCode, 202);
  await queue._queueSettled();
  // Reintroduce OCR on this path: 'ocr' appears. Reintroduce step 2 before the model: 'helper:GET' comes before 'chat'.
  assert.deepEqual(events, ['helper:POST /v1/pages?lang=ja', 'chat', 'helper:GET /v1/pages/page-1/patches']);
  assert.ok(helperAuth.every((a) => a === `Bearer ${KEY}`));
  // The bubble and the caption are translated; the sound effect is not sent.
  assert.match(told[0].content, /read 2 bubbles/);
  assert.match(told[0].content, /1\. こんにちは\n2\. 東京/);
  const [row] = await rows(A);
  assert.equal(row.engine, 'small-v1-vision');
  assert.equal(row.status, 'done');
  assert.equal(row.regions.length, 3);
  assert.deepEqual(row.regions.map((r: any) => [r.vision.cls, r.source, r.text]), [['bubble', 'こんにちは', 'Line 1'], ['caption', '東京', 'Line 2'], ['sfx', '', '']]);
  assert.deepEqual(row.regions[0].lines, helperRegions[0].blocks);
  assert.equal(row.regions[0].letter, 30);
  const [patch] = await patchRows(A);
  assert.deepEqual([patch.engine, patch.region_id, patch.x, patch.y, patch.w, patch.h], ['small-v1-vision', 'r1', 20, 300, 100, 40]);
  assert.deepEqual(Buffer.from(patch.png), PNG_PATCH);
  // The reader is told the page is done, under the helper's key.
  assert.deepEqual(Object.keys((await status(A)).pages), ['1']);
  // The picture is drawn with them: the done translation brings its patches along (pages.ts drawPage).
  const { doneTranslation } = await import('../src/lib/translate/pages');
  const done = await doneTranslation(A, 1, 'en', 'small-v1-vision');
  assert.deepEqual(done?.patches.map((p) => [p.regionId, p.x, p.y, p.w, p.h, Buffer.from(p.png).equals(PNG_PATCH)]), [['r1', 20, 300, 100, 40, true]]);
  // Patches go with their translation.
  await q('DELETE FROM page_translations WHERE book_id = $1', [A]);
  assert.equal((await patchRows(A)).length, 0);
});

test('the environment configures the helper when the admin has not', { skip }, async () => {
  await setHelper(null, null);
  process.env.TRANSLATE_VISION_URL = helperUrl;
  process.env.TRANSLATE_VISION_KEY = OTHER_KEY;
  await ask(A);
  await queue._queueSettled();
  assert.deepEqual(helperAuth, [`Bearer ${OTHER_KEY}`, `Bearer ${OTHER_KEY}`]);
  assert.equal((await rows(A))[0].engine, 'small-v1-vision');
});

test('patches that are not coming (404, 504, the helper gone between the steps): the page is stored as done without them', { skip }, async () => {
  for (const s of [404, 504, 503]) {
    await q('DELETE FROM page_translations WHERE book_id = $1', [A]);
    step2 = [{ status: s }];
    await ask(A);
    await queue._queueSettled();
    const [row] = await rows(A);
    assert.equal(row?.status, 'done', `step 2 answered ${s}`);
    assert.equal(row.regions.length, 3);
    assert.equal((await patchRows(A)).length, 0);
  }
});

test('a page the helper finds nothing on is stored as done with no regions and no model call', { skip }, async () => {
  step1 = [{ status: 200, body: { page_id: 'page-2', width: 300, height: 400, regions: [] } }];
  step2 = [{ status: 200, body: { patches: [] } }];
  await ask(A);
  await queue._queueSettled();
  const [row] = await rows(A);
  assert.equal(row.status, 'done');
  assert.deepEqual(row.regions, []);
  assert.ok(!events.includes('chat'));
});

test('a page translated again replaces its patches', { skip }, async () => {
  await ask(A);
  await queue._queueSettled();
  await q(`UPDATE page_translations SET status = 'failed' WHERE book_id = $1`, [A]);
  step2 = [{ status: 200, body: { patches: [{ region_id: 'r0', x: 1, y: 2, w: 3, h: 4, png: PNG_PATCH.toString('base64') }] } }];
  await ask(A);
  await queue._queueSettled();
  assert.deepEqual((await patchRows(A)).map((p: any) => p.region_id), ['r0']);
});

test('the helper down: the page stays queued and is tried again after 5 s, 10 s, 20 s, and nothing is recorded as failed', { skip }, async () => {
  step1 = [{ status: 503 }, { status: 503 }, { status: 503 }, readOk];
  await ask(A);
  await queue._queueSettled();
  // Reintroduce a fixed delay or no delay: the waits differ. Reintroduce a fallback to OCR: 'ocr' appears.
  assert.deepEqual(waits, [5000, 10000, 20000]);
  assert.ok(!events.includes('ocr'));
  assert.equal(events.filter((e) => e.startsWith('helper:POST')).length, 4);
  const [row] = await rows(A);
  assert.equal(row.status, 'done');
  assert.equal(queue.queueProblem(), null, 'the problem clears once the helper answers');
});

test('the helper down: the reader is told why its page waits, and the page is not failed', { skip }, async () => {
  // Down for good: the fake sleep stops the queue at the fourth wait by clearing it, as turning the switch off would.
  step1 = [{ status: 503 }];
  let seen: { problem: string | null; pending: number; rows: unknown[] } | null = null;
  retry._setVisionClockForTests({ now: () => clock, sleep: async (ms) => {
    waits.push(ms); clock += ms;
    if (waits.length === 3) {
      const st = await status(A);
      seen = { problem: st.problem, pending: st.pending, rows: await rows(A) };
      queue.clearQueue();
    }
  } });
  try {
    await ask(A);
    await queue._queueSettled();
  } finally {
    retry._setVisionClockForTests({ now: () => clock, sleep: async (ms) => { waits.push(ms); clock += ms; } });
  }
  assert.deepEqual(waits, [5000, 10000, 20000]);
  assert.deepEqual(seen, { problem: 'waiting for the page-vision helper', pending: 1, rows: [] }, 'still queued, told why, not failed');
});

test('the key turned down: "helper key rejected", the page stays queued, and nothing is retried until the settings change', { skip }, async () => {
  step1 = [{ status: 401 }];
  await ask(A);
  await queue._queueSettled();
  assert.equal(queue.queueProblem(), 'helper key rejected');
  assert.equal(events.length, 1, 'one request, then none');
  assert.deepEqual(await rows(A), [], 'not recorded as failed');
  assert.equal((await status(A)).pending, 1);
  // The reader keeps asking: no request goes out and the problem stays.
  await ask(A);
  await queue._queueSettled();
  assert.equal(events.length, 1, 'no retry while the settings are the same');
  assert.equal(queue.queueProblem(), 'helper key rejected');
  assert.deepEqual(waits, [], 'not paced as down either');
  // A new key saved on the admin page: the page goes from the save alone, with no reader asking again.
  step1 = [readOk];
  const saved = await app.inject({ method: 'PUT', url: '/api/admin/translate', headers: asAdmin(), payload: { vision: { url: helperUrl, key: OTHER_KEY } } });
  assert.equal(saved.statusCode, 200);
  await queue._queueSettled();
  assert.equal((await rows(A))[0]?.status, 'done');
  assert.equal(helperAuth.at(-1), `Bearer ${OTHER_KEY}`);
  assert.equal(queue.queueProblem(), null);
});

test('a page the helper refuses (400) is recorded as failed, not retried', { skip }, async () => {
  step1 = [{ status: 400 }];
  await ask(A);
  await queue._queueSettled();
  const [row] = await rows(A);
  assert.equal(row.status, 'failed');
  assert.match(row.error, /refused the page \(400\)/);
  assert.ok(!row.error.includes(KEY));
  assert.equal(events.length, 1);
});

test('a French page with the helper set takes today\'s path and key', { skip }, async () => {
  await ask(F);
  await queue._queueSettled();
  assert.deepEqual(events, ['ocr', 'chat']);
  assert.equal((await rows(F))[0].engine, 'small-v1');
});

test('no helper configured: today\'s path and today\'s key', { skip }, async () => {
  await setHelper(null, null);
  await ask(A);
  await queue._queueSettled();
  assert.deepEqual(events, ['ocr', 'chat']);
  const [row] = await rows(A);
  assert.equal(row.engine, 'small-v1');
  assert.equal(row.regions[0].vision, undefined);
});

// ---- #519 (upstream's translate ahead and "text outside speech bubbles") through the helper ----

const askAhead = (series: string, books: string[], extra: Record<string, unknown> = {}) =>
  app.inject({ method: 'POST', url: `/api/series/${series}/translations`, headers: as(), payload: { lang: 'en', books, ...extra } });

test('#519: text outside bubbles goes to the helper too, into its own translations', { skip }, async () => {
  const r = await app.inject({ method: 'POST', url: `/api/books/${A}/translations`, headers: as(), payload: { lang: 'en', from: 1, text: 'all' } });
  assert.equal(r.statusCode, 202, r.body);
  await queue._queueSettled();
  assert.deepEqual(events, ['helper:POST /v1/pages?lang=ja', 'chat', 'helper:GET /v1/pages/page-1/patches']);
  // Reintroduce by not handing `all` to translateWithHelper: a contents page's numbers are blanked as noise.
  assert.match(told[0].system, /tables of contents are translated too/);
  const [row] = await rows(A);
  // Reintroduce by putting `-all` last: the page is not taken for a helper's, and OCR reads it.
  assert.equal(row.engine, 'small-v1-all-vision');
  assert.deepEqual((await status(A)).pages, {}, 'the default mode has none of it');
  const all = (await app.inject({ method: 'GET', url: `/api/books/${A}/translations?lang=en&text=all`, headers: as() })).json();
  assert.deepEqual(Object.keys(all.pages), ['1']);
});

test('#519: a chapter translated ahead is stored where its reader looks, and is known to be done', { skip }, async () => {
  const r = await askAhead(JA, [A]);
  assert.equal(r.statusCode, 202, r.body);
  await queue._queueSettled();
  assert.equal((await rows(A))[0].engine, 'small-v1-vision');
  assert.deepEqual(Object.keys((await status(A)).pages), ['1']);
  // Reintroduce by reading one key for the whole series: the helper's page counts as not done, and is queued again.
  const again = await askAhead(JA, [A]);
  assert.deepEqual([again.json().queued, again.json().already], [0, 1]);
});

test('#519: with text outside bubbles on, a page the helper was down for is kept and tried again', { skip }, async () => {
  step1 = [{ status: 503 }, readOk];
  await askAhead(JA, [A], { text: 'all' });
  await queue._queueSettled();
  // Reintroduce by looking the ask up as `book:lang`: it is not found, and the page is dropped.
  assert.deepEqual((await rows(A)).map((x: any) => [x.engine, x.status]), [['small-v1-all-vision', 'done']]);
  assert.equal(waits.length, 1);
});

test('#519: a chapter the helper does not read, translated ahead, is not held up by one waiting for it', { skip }, async () => {
  step1 = [{ status: 503 }, { status: 503 }, readOk];
  await askAhead(JA, [A]);
  await askAhead(FR, [F]);
  await queue._queueSettled();
  assert.ok(events.indexOf('ocr') < events.lastIndexOf('helper:POST /v1/pages?lang=ja'), events.join(', '));
  assert.equal((await rows(F))[0].engine, 'small-v1');
  assert.equal((await rows(A))[0].status, 'done');
});

test('#519: cancelling the last chapter waiting for the helper ends the wait, and nothing says it is waiting', { skip }, async () => {
  retry._setVisionClockForTests(null);
  try {
    step1 = [{ status: 503 }];
    await askAhead(JA, [A]);
    while (queue.queueProblem() !== retry.DOWN_PROBLEM) await new Promise((r) => setTimeout(r, 5));
    const t0 = Date.now();
    const r = await app.inject({ method: 'DELETE', url: `/api/series/${JA}/translations?lang=en`, headers: as() });
    assert.equal(r.json().cancelled, 1);
    await queue._queueSettled();
    // Reintroduce by not waking the wait: the worker sleeps out its 5 s, and the problem stays on every status.
    assert.ok(Date.now() - t0 < 3000);
    assert.equal(queue.queueProblem(), null);
    assert.deepEqual(await rows(A), []);
  } finally {
    retry._setVisionClockForTests({ now: () => clock, sleep: async (ms) => { waits.push(ms); clock += ms; } });
  }
});

test('#519: an ask made while the worker decides to wait for the helper is not left waiting with it', { skip }, async () => {
  retry._setVisionClockForTests(null);
  try {
    step1 = [{ status: 503 }];
    await askAhead(JA, [A]);
    while (queue.queueProblem() !== retry.DOWN_PROBLEM) await new Promise((r) => setImmediate(r));
    // The problem is set before the wait starts: this ask lands in between, or just after.
    const t0 = Date.now();
    queue.requestPages(F, 'en', [1]);
    while (!(await rows(F)).length) await new Promise((r) => setTimeout(r, 5));
    // Reintroduce by waiting without looking again: the French page sits out the helper's 5 s.
    assert.ok(Date.now() - t0 < 3000);
  } finally {
    queue.clearQueue();
    await queue._queueSettled();
    retry._setVisionClockForTests({ now: () => clock, sleep: async (ms) => { waits.push(ms); clock += ms; } });
  }
});
