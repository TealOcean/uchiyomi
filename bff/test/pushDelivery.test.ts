// Exercise the app's delivery boundary without a database or an external push service.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('operator push keeps its recipient envelope and prunes only expired subscriptions', async (t) => {
  const root = mkdtempSync(join(tmpdir(), 'uchi-push-delivery-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  process.env.CONFIG_DIR = root;
  process.env.JWT_SECRET = 'push-delivery-test-secret-at-least-16';
  process.env.DATABASE_URL = 'postgres://unused:unused@127.0.0.1:1/unused';
  delete process.env.UCHIYOMI_DESKTOP;
  delete process.env.VAPID_PUBLIC_KEY;
  delete process.env.VAPID_PRIVATE_KEY;

  const webpush = require('web-push');
  const { pool } = require('../src/lib/db');
  t.after(() => pool.end());
  const keys = webpush.generateVAPIDKeys();
  const endpoints = ['ok', 'gone', 'missing', 'temporary'].map((id) => `https://93.184.216.34/${id}`);
  endpoints.push('https://127.0.0.1/internal', 'https://2130706433/internal');
  const removed: string[] = [];
  t.mock.method(pool, 'query', async (sql: string, params: string[]) => {
    if (sql === "SELECT id FROM users WHERE role = 'admin'") return { rows: [{ id: 'operator' }] };
    if (sql.startsWith('SELECT endpoint, p256dh, auth FROM push_subscriptions')) {
      assert.deepEqual(params, ['operator']);
      return { rows: endpoints.map((endpoint) => ({ endpoint, p256dh: keys.publicKey, auth: Buffer.alloc(16).toString('base64url') })) };
    }
    if (sql.startsWith('DELETE FROM push_subscriptions')) removed.push(params[0]);
    return { rows: [] };
  });
  // A failed adapter must never fall through to the network during this test.
  t.mock.method(require('node:https'), 'request', () => { throw new Error('unexpected transport'); });
  const push = require('../src/lib/push');
  const sent: Array<{ endpoint: string; body: any }> = [];
  // web-push 4's namespace is frozen; push.ts dials through its mutable `transport` seam.
  t.mock.method(push.transport, 'sendNotification', async (sub: { endpoint: string }, body: string) => {
    sent.push({ endpoint: sub.endpoint, body: JSON.parse(body) });
    const statusCode = sub.endpoint.endsWith('/gone') ? 410 : sub.endpoint.endsWith('/missing') ? 404 : sub.endpoint.endsWith('/temporary') ? 503 : 201;
    if (statusCode !== 201) throw Object.assign(new Error('push service refused'), { statusCode });
    return { statusCode, body: '', headers: {} };
  });
  assert.equal(push.pushEnabled(), true, 'server-generated VAPID keys must enable push');
  await push.notifyAdmins('Operator notice', 'Check this source');
  assert.deepEqual(sent.map((item) => item.endpoint).sort(), endpoints.slice(0, 4).sort(), 'private and ambiguous endpoints must not reach the sender');
  for (const { body } of sent) {
    assert.deepEqual(body, {
      title: 'Uchiyomi', body: 'Open Uchiyomi to check your updates.', url: '/', tag: 'uchiyomi-update',
      recipientContent: { title: 'Operator notice', body: 'Check this source', url: '/admin/', tag: 'sources' },
      recipientId: 'operator',
    });
  }
  assert.deepEqual(removed.sort(), [endpoints[1], endpoints[2]].sort(), 'temporary failures and blocked endpoints must retain their subscriptions');
});
