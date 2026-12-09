// Admin → Settings → Translate pages, the page-vision helper's part (routes/translateVision.ts): what the admin answer
// says about the helper (never its key), which addresses and keys a save accepts, and how the helper's health is told
// apart, against an in-process fake helper on 127.0.0.1 (port 0). No database, no network.
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import { healthClearsRejection, helperHealth, healthOnGet, planVisionSave, shownUrl, visionUrlError, visionView } from '../src/routes/translateVision';
import { _resetVisionRetry, noteVisionRejected, visionBlocked, visionRejectedKnown } from '../src/lib/translate/visionRetry';
import { openVisionRow, sealVisionKey } from '../src/lib/translate/visionSettings';

// The key is sealed under a key derived from JWT_SECRET (lib/secretbox.ts), loaded when first used.
process.env.JWT_SECRET ||= 'test-secret-for-vision-key-tests-only';
process.env.DATABASE_URL ||= 'postgres://unused/unused';

const KEY = 'test-helper-key-0123456789abcdefghijklmnop';
const ENV_KEY = 'test-env-key-zyxwvutsrqponmlkjihgfedcba';

let server: http.Server;
let base = '';
let answer: (res: http.ServerResponse) => void = () => {};
const sockets = new Set<Socket>();

before(async () => {
  server = http.createServer((req, res) => { req.resume(); req.on('end', () => answer(res)); });
  server.on('connection', (s) => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
after(async () => {
  for (const s of sockets) s.destroy();
  await new Promise<void>((r) => server.close(() => r()));
});

const json = (status: number, body: unknown) => (res: http.ServerResponse) => {
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(JSON.stringify(body));
};

test('only an http or https address with no credentials, query or fragment is accepted', () => {
  for (const ok of ['http://127.0.0.1:8765', 'https://vision.example.invalid', 'http://127.0.0.1:8765/helper/'])
    assert.equal(visionUrlError(ok), null, ok);
  for (const bad of [
    'ftp://127.0.0.1/', 'file:///etc/passwd', 'javascript:alert(1)', 'not a url', '127.0.0.1:8765',
    'http://user:pass@127.0.0.1:8765', 'http://user@127.0.0.1:8765', 'http://127.0.0.1:8765/?k=v', 'http://127.0.0.1/#x',
    `http://127.0.0.1/${'a'.repeat(2100)}`,
  ]) assert.equal(visionUrlError(bad), 'bad_vision_url', bad);
});

test('the address shown drops credentials, query and fragment (the container may hold any)', () => {
  assert.equal(shownUrl('http://u:secret@127.0.0.1:8765/h?token=abc#f'), 'http://127.0.0.1:8765/h');
  assert.equal(shownUrl('http://127.0.0.1:8765'), 'http://127.0.0.1:8765');
  assert.equal(shownUrl('not a url'), null);
});

test('the admin view says where the settings come from and whether a key is set, never the key', () => {
  const admin = visionView({ url: 'http://127.0.0.1:8765', key: KEY, source: 'admin' }, 'idle', null);
  assert.deepEqual(admin, { configured: true, source: 'admin', url: 'http://127.0.0.1:8765', keySet: true, health: 'idle', problem: null });
  const env = visionView({ url: 'http://u:p@127.0.0.1:8765', key: ENV_KEY, source: 'env' }, 'started', null);
  assert.equal(env.source, 'env');
  assert.equal(env.url, 'http://127.0.0.1:8765');
  assert.equal(env.keySet, true);
  // An override with no key is configured; the helper turns it down.
  assert.equal(visionView({ url: 'http://127.0.0.1:8765', key: '', source: 'admin' }, 'rejected', 'helper key rejected').keySet, false);
  assert.deepEqual(visionView(null, null, null), { configured: false, source: null, url: null, keySet: false, health: null, problem: null });
  for (const v of [admin, env]) {
    const s = JSON.stringify(v);
    assert.ok(!s.includes(KEY) && !s.includes(ENV_KEY), 'a key in the answer');
  }
});

test('the queue\'s helper problems show on the helper; any other problem does not', () => {
  const cfg = { url: 'http://127.0.0.1:8765', key: KEY, source: 'admin' as const };
  assert.equal(visionView(cfg, 'down', 'waiting for the page-vision helper').problem, 'waiting for the page-vision helper');
  assert.equal(visionView(cfg, 'rejected', 'helper key rejected').problem, 'helper key rejected');
  assert.equal(visionView(cfg, 'idle', 'not enough free memory').problem, null);
});

test('a save: an empty address or an empty key clears the override, both together', () => {
  const stored = { url: 'http://127.0.0.1:8765', key: KEY };
  assert.deepEqual(planVisionSave({ url: '' }, stored), { url: null, key: null });
  assert.deepEqual(planVisionSave({ url: '   ', key: 'x' }, stored), { url: null, key: null });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765', key: '' }, stored), { url: null, key: null });
  assert.deepEqual(planVisionSave({ url: ' http://127.0.0.1:9000 ', key: KEY }, null), { url: 'http://127.0.0.1:9000', key: KEY });
});

test('a save with no key keeps the stored one only for the same origin', () => {
  const stored = { url: 'http://127.0.0.1:8765', key: KEY };
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765/v2' }, stored), { url: 'http://127.0.0.1:8765/v2', key: KEY });
  // Reintroduce by keeping it always: an admin's typo, or anyone at the keyboard, hands the key to another host.
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.2:8765' }, stored), { error: 'reenter_vision_key' });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765' }, null), { error: 'reenter_vision_key' });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765' }, { url: null, key: null }), { error: 'reenter_vision_key' });
});

test('a save refuses a bad address, a bad key, or a body of the wrong shape, and never echoes either', () => {
  assert.deepEqual(planVisionSave({ url: 'http://u:p@127.0.0.1:8765', key: KEY }, null), { error: 'bad_vision_url' });
  assert.deepEqual(planVisionSave({ url: 'ftp://127.0.0.1', key: KEY }, null), { error: 'bad_vision_url' });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765', key: 'has space' }, null), { error: 'bad_vision_key' });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765', key: 'line\nbreak' }, null), { error: 'bad_vision_key' });
  assert.deepEqual(planVisionSave({ url: 'http://127.0.0.1:8765', key: 'k'.repeat(4097) }, null), { error: 'bad_vision_key' });
  for (const body of [null, 'x', 7, {}, { url: 3 }, { url: 'http://127.0.0.1', key: 4 }])
    assert.deepEqual(planVisionSave(body, null), { error: 'bad_request' }, JSON.stringify(body));
});

test('health: started and idle as the helper says, 401 is key rejected, anything else is down', async () => {
  const cfg = { url: base, key: KEY };
  answer = json(200, { state: 'started', loaded_at: 1, pages_served: 3, version: '1' });
  assert.equal(await helperHealth(cfg), 'started');
  answer = json(200, { state: 'idle', loaded_at: null, pages_served: 0, version: '1' });
  assert.equal(await helperHealth(cfg), 'idle');
  answer = json(401, { error: 'unauthorized' });
  assert.equal(await helperHealth(cfg), 'rejected');
  answer = json(503, { error: 'x' });
  assert.equal(await helperHealth(cfg), 'down');
  answer = json(200, { state: 'something new' });
  assert.equal(await helperHealth(cfg), 'down');
  answer = (res) => { res.writeHead(200); res.end('not json'); };
  assert.equal(await helperHealth(cfg), 'down');
  answer = () => {}; // never answers
  assert.equal(await helperHealth(cfg, { timeoutMs: 100 }), 'down');
  assert.equal(await helperHealth({ url: 'http://127.0.0.1:1', key: KEY }), 'down', 'nothing listening');
});

test('a helper that answers started or idle clears a key rejection learnt for the same settings, and only then', () => {
  const cfg = { url: 'http://127.0.0.1:8765', key: KEY };
  const other = { url: 'http://127.0.0.1:8765', key: ENV_KEY };
  try {
    _resetVisionRetry();
    assert.equal(healthClearsRejection(cfg, 'started'), false, 'nothing learnt: nothing to resume');
    noteVisionRejected(cfg);
    for (const h of ['down', 'rejected'] as const) assert.equal(healthClearsRejection(cfg, h), false, h);
    assert.equal(healthClearsRejection(other, 'idle'), false, 'another key says nothing about this one');
    assert.deepEqual(visionBlocked(cfg), { why: 'rejected' });
    assert.equal(healthClearsRejection(cfg, 'idle'), true);
    assert.equal(visionRejectedKnown(), false);
    assert.equal(visionBlocked(cfg), null);
    noteVisionRejected(cfg);
    assert.equal(healthClearsRejection(cfg, 'started'), true);
    assert.equal(visionRejectedKnown(), false);
  } finally {
    _resetVisionRetry();
  }
});

test('the stored key is sealed: no plain key in the column, and it opens back to the key', () => {
  const sealed = sealVisionKey(KEY);
  assert.ok(!sealed.includes(KEY), 'the plain key in the column');
  assert.notEqual(sealVisionKey(KEY), sealed, 'a fresh IV each time');
  assert.deepEqual(openVisionRow({ url: 'http://127.0.0.1:8765', key: sealed }), { url: 'http://127.0.0.1:8765', key: KEY });
  assert.deepEqual(openVisionRow({ url: null, key: null }), { url: null, key: null });
  assert.equal(openVisionRow(null), null);
});

test('a stored key that does not open counts as no admin override, and says nothing of the value', () => {
  const sealed = sealVisionKey(KEY);
  const tampered = sealed.slice(0, -2) + (sealed.endsWith('AA') ? 'BB' : 'AA');
  // A plain key left from before sealing, a damaged row, or a rotated JWT_SECRET: the container's settings apply.
  for (const key of [KEY, tampered, 'v1:x:y:z', '']) {
    assert.equal(openVisionRow({ url: 'http://127.0.0.1:8765', key }), null, key);
  }
  // A notify secret sealed under the same purpose is not a helper key.
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { seal } = require('../src/lib/secretbox') as typeof import('../src/lib/secretbox');
  assert.equal(openVisionRow({ url: 'http://127.0.0.1:8765', key: seal(JSON.stringify({ url: 'http://127.0.0.1', token: KEY }), 'notify') }), null);
  assert.equal(openVisionRow({ url: 'http://127.0.0.1:8765', key: seal(KEY, 'notify') }), null);
});

test('health is asked only when the engine is ready: never during a download\'s 2 s poll', () => {
  assert.equal(healthOnGet('ready'), true);
  for (const st of ['downloading', 'missing', 'failed', 'unsupported']) assert.equal(healthOnGet(st), false, st);
});
