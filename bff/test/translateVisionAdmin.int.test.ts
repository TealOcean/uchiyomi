// Admin → Settings → Translate pages, the page-vision helper's settings (routes/translate.ts with translateVision.ts):
// the real route and database, and a fake helper on 127.0.0.1 (port 0) for the health check. What is checked: the GET
// never carries the key (saved here or in the environment), the column holds the key sealed (never plain), a save writes
// the address and key together, an empty address clears the override, a bad address is a 400 that saves nothing, a
// member gets 403, and the helper is asked for its health only on GET with the engine ready (never by a download's poll
// or by the PUT, DELETE and download answers).
//
// The engine counts as installed (its installed.json written; nothing downloaded or started): it is offered only where a
// pack is published (Linux), so the linux-arm64 pack is borrowed on a development Mac, as translateVisionPage.int does.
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
  ROOT = mkdtempSync(join(tmpdir(), 'yomi-translate-vision-admin-'));
  process.env.DATABASE_URL = DSN;
  process.env.JWT_SECRET = process.env.JWT_SECRET || 'test-secret-at-least-16-chars';
  process.env.CONFIG_DIR = process.env.CONFIG_DIR || '/tmp/uchiyomi-test-config';
  process.env.CACHE_DIR = join(ROOT, 'cache');
  process.env.TRANSLATE_DIR = join(ROOT, 'translate');
  delete process.env.TRANSLATE_VISION_URL;
  delete process.env.TRANSLATE_VISION_KEY;
}
const skip = DSN ? false : 'set TEST_DATABASE_URL to run';

const ADMIN = 'tva-admin', MEMBER = 'tva-member';
const KEY = 'test-helper-key-0123456789abcdefghijklmnop';
const ENV_KEY = 'test-env-key-zyxwvutsrqponmlkjihgfedcba';

let q: any, app: any;
const ids: Record<string, string> = {};
const as = (who: string) => ({ authorization: `Bearer ${app.jwt.sign({ sub: ids[who], role: who === ADMIN ? 'admin' : 'user' })}` });

let helper: http.Server;
let helperUrl = '';
const sockets = new Set<Socket>();
const helperAuth: (string | undefined)[] = [];
/** The fake helper's answer to GET /v1/health: 401 unless the key is KEY. */
let healthState = 'idle';

/** The row as stored: the key column must never hold the plain key. */
const raw = async () =>
  (await q('SELECT translate_vision_url AS url, translate_vision_key AS key FROM server_settings WHERE id = 1'))[0] as { url: string | null; key: string | null };
/** The row with its key opened, as visionSettings() reads it. */
const stored = async () => {
  const r = await raw();
  for (const k of [KEY, ENV_KEY]) assert.ok(!(r.key ?? '').includes(k), 'a plain key in translate_vision_key');
  const { openVisionRow } = require('../src/lib/translate/visionSettings') as typeof import('../src/lib/translate/visionSettings');
  return r.key === null ? r : openVisionRow(r);
};
function installed(on: boolean) {
  const dir = process.env.TRANSLATE_DIR!;
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  if (!on) return;
  const { PACK_TAG, platformKey } = require('../src/lib/translate/pin') as typeof import('../src/lib/translate/pin');
  writeFileSync(join(dir, 'installed.json'), JSON.stringify({ tag: PACK_TAG, platform: platformKey(), size: 'small', at: new Date().toISOString() }));
}
const get = () => app.inject({ method: 'GET', url: '/api/admin/translate', headers: as(ADMIN) });
const put = (payload: unknown, who = ADMIN) => app.inject({ method: 'PUT', url: '/api/admin/translate', headers: as(who), payload });

before(async () => {
  if (!DSN) return;
  const pin = require('../src/lib/translate/pin') as typeof import('../src/lib/translate/pin');
  if (!pin.PACKS[pin.platformKey()]) pin.PACKS[pin.platformKey()] = pin.PACKS['linux-arm64'];
  helper = http.createServer((req, res) => {
    req.resume();
    req.on('end', () => {
      helperAuth.push(req.headers.authorization);
      const ok = req.headers.authorization === `Bearer ${KEY}`;
      res.writeHead(ok ? 200 : 401, { 'content-type': 'application/json' });
      res.end(JSON.stringify(ok ? { state: healthState, loaded_at: null, pages_served: 0, version: 't' } : { error: 'unauthorized' }));
    });
  });
  helper.on('connection', (s) => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  await new Promise<void>((r) => helper.listen(0, '127.0.0.1', r));
  helperUrl = `http://127.0.0.1:${(helper.address() as AddressInfo).port}`;

  const { migrate } = await import('../src/lib/migrate');
  ({ q } = (await import('../src/lib/db')) as any);
  await migrate();
  await q('DELETE FROM users WHERE username = ANY($1)', [[ADMIN, MEMBER]]);
  for (const u of [ADMIN, MEMBER]) {
    ids[u] = (await q(`INSERT INTO users (display_name, username, role, password_hash, auth_kind) VALUES ($1,$1,$2,'x','password') RETURNING id`,
      [u, u === ADMIN ? 'admin' : 'user']))[0].id;
  }
  const Fastify = (await import('fastify')).default;
  const jwt = (await import('@fastify/jwt')).default;
  app = Fastify();
  await app.register(jwt, { secret: process.env.JWT_SECRET! });
  await app.register((await import('../src/routes/translate')).default);
  await app.ready();
});

beforeEach(async () => {
  if (!DSN) return;
  delete process.env.TRANSLATE_VISION_URL;
  delete process.env.TRANSLATE_VISION_KEY;
  healthState = 'idle';
  helperAuth.length = 0;
  installed(true);
  await q('UPDATE server_settings SET translate_vision_url = NULL, translate_vision_key = NULL WHERE id = 1');
});

after(async () => {
  if (!DSN) return;
  delete process.env.TRANSLATE_VISION_URL;
  delete process.env.TRANSLATE_VISION_KEY;
  await q('UPDATE server_settings SET translate_vision_url = NULL, translate_vision_key = NULL WHERE id = 1').catch(() => {});
  await q('DELETE FROM users WHERE username = ANY($1)', [[ADMIN, MEMBER]]).catch(() => {});
  await app?.close();
  for (const s of sockets) s.destroy();
  await new Promise<void>((r) => helper.close(() => r()));
  rmSync(ROOT, { recursive: true, force: true });
});

test('not configured: the GET says so and asks no helper', { skip }, async () => {
  const res = await get();
  assert.equal(res.statusCode, 200);
  assert.deepEqual(res.json().vision, { configured: false, source: null, url: null, keySet: false, health: null, problem: null });
  assert.equal(helperAuth.length, 0);
});

test('a save writes the address and key together; the GET shows "set" and the health, never the key', { skip }, async () => {
  const saved = await put({ vision: { url: helperUrl, key: KEY } });
  assert.equal(saved.statusCode, 200);
  assert.deepEqual(await stored(), { url: helperUrl, key: KEY });
  assert.ok(!saved.body.includes(KEY), 'the PUT answer carries the key');
  const res = await get();
  assert.ok(!res.body.includes(KEY), 'the GET answer carries the key');
  assert.deepEqual(res.json().vision, { configured: true, source: 'admin', url: helperUrl, keySet: true, health: 'idle', problem: null });
  assert.equal(helperAuth.at(-1), `Bearer ${KEY}`, 'checked by the server with the saved key');
  healthState = 'started';
  assert.equal((await get()).json().vision.health, 'started');
});

test('the environment\'s key is never shown either, and a wrong key reads "rejected"', { skip }, async () => {
  process.env.TRANSLATE_VISION_URL = helperUrl;
  process.env.TRANSLATE_VISION_KEY = ENV_KEY;
  const res = await get();
  assert.ok(!res.body.includes(ENV_KEY));
  assert.deepEqual(res.json().vision, { configured: true, source: 'env', url: helperUrl, keySet: true, health: 'rejected', problem: null });
});

test('an empty address (or an empty key) clears the override, both columns', { skip }, async () => {
  await put({ vision: { url: helperUrl, key: KEY } });
  assert.equal((await put({ vision: { url: '' } })).statusCode, 200);
  assert.deepEqual(await stored(), { url: null, key: null });
  await put({ vision: { url: helperUrl, key: KEY } });
  assert.equal((await put({ vision: { url: helperUrl, key: '' } })).statusCode, 200);
  assert.deepEqual(await stored(), { url: null, key: null });
  // The container's settings apply again.
  process.env.TRANSLATE_VISION_URL = helperUrl;
  assert.equal((await get()).json().vision.source, 'env');
});

test('no key keeps the stored one for the same origin only', { skip }, async () => {
  await put({ vision: { url: helperUrl, key: KEY } });
  assert.equal((await put({ vision: { url: `${helperUrl}/` } })).statusCode, 200);
  assert.deepEqual(await stored(), { url: `${helperUrl}/`, key: KEY });
  const moved = await put({ vision: { url: 'http://127.0.0.2:8765' } });
  assert.equal(moved.statusCode, 400);
  assert.equal(moved.json().error, 'reenter_vision_key');
  assert.deepEqual(await stored(), { url: `${helperUrl}/`, key: KEY }, 'nothing saved');
});

test('a bad address or key is a 400 that saves nothing and echoes neither', { skip }, async () => {
  await put({ vision: { url: helperUrl, key: KEY } });
  for (const url of ['ftp://127.0.0.1/', 'http://user:pw@127.0.0.1:8765', 'http://127.0.0.1:8765/?k=v', 'nonsense']) {
    const res = await put({ vision: { url, key: 'other-key-1234' } });
    assert.equal(res.statusCode, 400, url);
    assert.equal(res.json().error, 'bad_vision_url');
    assert.ok(!res.body.includes('pw') && !res.body.includes('other-key-1234'));
  }
  const badKey = await put({ vision: { url: helperUrl, key: 'a key with spaces' } });
  assert.equal(badKey.statusCode, 400);
  assert.equal(badKey.json().error, 'bad_vision_key');
  assert.ok(!badKey.body.includes('a key with spaces'));
  // A bad helper part refuses the whole PUT: the switch beside it is not changed either.
  const before = (await q('SELECT translate_pages AS enabled FROM server_settings WHERE id = 1'))[0].enabled;
  assert.equal((await put({ enabled: !before, vision: { url: 'ftp://127.0.0.1/' } })).statusCode, 400);
  assert.equal((await q('SELECT translate_pages AS enabled FROM server_settings WHERE id = 1'))[0].enabled, before);
  assert.equal((await put({})).statusCode, 400, 'neither switch nor helper');
  assert.deepEqual(await stored(), { url: helperUrl, key: KEY });
});

test('a member gets 403 for the helper\'s settings, and nothing is saved', { skip }, async () => {
  const res = await put({ vision: { url: helperUrl, key: KEY } }, MEMBER);
  assert.equal(res.statusCode, 403);
  assert.deepEqual(await stored(), { url: null, key: null });
  assert.equal((await app.inject({ method: 'GET', url: '/api/admin/translate', headers: as(MEMBER) })).statusCode, 403);
});

test('the column holds the key sealed; one that does not open is no admin override', { skip }, async () => {
  await put({ vision: { url: helperUrl, key: KEY } });
  const r = await raw();
  assert.equal(r.url, helperUrl);
  assert.ok(r.key && r.key.startsWith('v1:') && !r.key.includes(KEY), 'sealed');
  // A plain key (from before sealing) or a damaged one: not configured from here, and the answer says nothing of it.
  for (const bad of [KEY, `${r.key!.slice(0, -2)}xx`]) {
    await q('UPDATE server_settings SET translate_vision_key = $1 WHERE id = 1', [bad]);
    const res = await get();
    assert.equal(res.statusCode, 200);
    assert.deepEqual(res.json().vision, { configured: false, source: null, url: null, keySet: false, health: null, problem: null });
    assert.ok(!res.body.includes(bad) && !res.body.includes(KEY));
  }
  // …and a save keeping "the stored key" has none to keep.
  assert.equal((await put({ vision: { url: helperUrl } })).json().error, 'reenter_vision_key');
});

test('health only on GET with the engine ready: never the PUT, DELETE or download answers, nor a download\'s poll', { skip }, async () => {
  const saved = await put({ vision: { url: helperUrl, key: KEY } });
  assert.equal(saved.json().vision.health, null, 'PUT');
  assert.equal(saved.json().vision.configured, true);
  assert.equal((await put({ enabled: false })).json().vision.health, null, 'PUT enabled');
  assert.equal(helperAuth.length, 0, 'a PUT asked the helper');
  assert.equal((await get()).json().vision.health, 'idle');
  assert.equal(helperAuth.length, 1, 'the GET asks it');
  helperAuth.length = 0;
  // The engine not ready (missing, or downloading: Settings polls the GET every 2 s): the helper is not asked.
  installed(false);
  const missing = await get();
  assert.notEqual(missing.json().state, 'ready');
  assert.equal(missing.json().vision.health, null);
  const bad = await app.inject({ method: 'POST', url: '/api/admin/translate/download', headers: as(ADMIN), payload: { size: 'huge' } });
  assert.equal(bad.statusCode, 400);
  const gone = await app.inject({ method: 'DELETE', url: '/api/admin/translate', headers: as(ADMIN) });
  assert.equal(gone.json().vision.health, null, 'DELETE');
  assert.equal(helperAuth.length, 0, 'the helper was asked with the engine not ready');
});
