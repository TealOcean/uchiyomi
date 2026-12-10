import test, { before, beforeEach, after } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const DSN = process.env.TEST_DATABASE_URL;
const ROOT = DSN ? mkdtempSync(join(tmpdir(), 'uchiyomi-clear-tl-')) : '';
if (DSN) Object.assign(process.env, { DATABASE_URL: DSN, JWT_SECRET: 'clear-translations-tests-secret-sixteen',
  CONFIG_DIR: join(ROOT, 'config'), CACHE_DIR: join(ROOT, 'cache'), LIBRARY_ROOT: join(ROOT, 'library'),
  DL_ROOT: join(ROOT, 'downloads'), LIBRARY_BACKEND: 'owned' });
const skip = DSN ? false : 'set TEST_DATABASE_URL to run';
const S = 's_clear_tl_series', A = 'b_clear_tl_book', B = 'b_clear_tl_other_book', MISSING = 'b_clear_tl_missing';
let q: typeof import('../src/lib/db').q, pool: typeof import('../src/lib/db').pool;
let app: any, admin: Record<string, string>, member: Record<string, string>;
const clear = (id = A, payload: unknown = { confirm: true }, headers = admin) =>
  app.inject({ method: 'POST', url: `/api/admin/books/${id}/translations/clear`, headers, payload });
const count = async (table: string, id: string) =>
  (await q<{ n: number }>(`SELECT count(*)::int AS n FROM ${table} WHERE book_id = $1`, [id]))[0].n;

before(async () => {
  if (!DSN) return;
  await Promise.all(['config', 'cache', 'library', 'downloads'].map((p) => mkdir(join(ROOT, p), { recursive: true })));
  ({ q, pool } = await import('../src/lib/db'));
  await (await import('../src/lib/migrate')).migrate();
  const Fastify = (await import('fastify')).default;
  app = Fastify();
  await app.register((await import('@fastify/jwt')).default, { secret: process.env.JWT_SECRET! });
  await app.register((await import('@fastify/cookie')).default);
  await app.register((await import('../src/routes/admin')).default);
  await app.ready();
  const roles: Record<string, Record<string, string>> = {};
  for (const role of ['admin', 'user']) {
    const [u] = await q<{ id: string }>(`INSERT INTO users (username, display_name, password_hash, role, auth_kind) VALUES ($1,$1,'x',$2,'password') RETURNING id`, [`clear-tl-${role}`, role]);
    roles[role] = { authorization: `Bearer ${app.jwt.sign({ sub: u.id, role })}` };
  }
  admin = roles.admin; member = roles.user;
});
beforeEach(async () => {
  if (!DSN) return;
  await q('DELETE FROM lib_series WHERE id = $1', [S]);
  await q(`INSERT INTO lib_series (id, source, title, folder) VALUES ($1,'Clear Test',$1,'Clear Test/Series')`, [S]);
  for (const [id, n] of [[A, 1], [B, 2]] as const) {
    await q(`INSERT INTO lib_books (id, series_id, source, file, root, number, pages) VALUES ($1,$2,'Clear Test',$3,$4,$5,3)`,
      [id, S, `Clear Test/Series/Chapter ${n}.cbz`, join(ROOT, 'library'), n]);
    for (const page of [1, 2]) for (const lang of ['en', 'fr']) for (const engine of ['x', 'x-vision']) {
      await q(`INSERT INTO page_translations (book_id, page, lang, engine, status, regions, created_at) VALUES ($1,$2,$3,$4,'done','[]',now())`,
        [id, page, lang, engine]);
    }
    await q(`INSERT INTO page_translation_patches (book_id, page, lang, engine, region_id, x, y, w, h, png) VALUES ($1,1,'en','x-vision','r0',0,0,1,1,$2)`,
      [id, Buffer.from('png')]);
  }
});
after(async () => {
  if (!DSN) return;
  await app?.close();
  await q('DELETE FROM users WHERE username LIKE $1', ['clear-tl-%']);
  await q('DELETE FROM lib_series WHERE id = $1', [S]);
  await pool.end();
  await rm(ROOT, { recursive: true, force: true });
});

test('clears every language and engine of the chapter and its patches', { skip }, async () => {
  const r = await clear();
  assert.equal(r.statusCode, 200);
  assert.equal(r.json().cleared, 8);
  assert.equal(await count('page_translations', A), 0);
  assert.equal(await count('page_translation_patches', A), 0);
  assert.equal(await count('page_translations', B), 8, 'the other chapter of the series keeps its translations');
  assert.equal(await count('page_translation_patches', B), 1);
});

test('nothing to clear is not an error', { skip }, async () => {
  await clear();
  const r = await clear();
  assert.equal(r.statusCode, 200);
  assert.equal(r.json().cleared, 0);
});

test('needs confirmation', { skip }, async () => {
  for (const payload of [{}, { confirm: false }]) {
    const r = await clear(A, payload);
    assert.equal(r.statusCode, 400);
    assert.equal(r.json().error, 'bad_clear');
  }
  assert.equal(await count('page_translations', A), 8);
});

test('admins only', { skip }, async () => {
  assert.equal((await clear(A, { confirm: true }, member)).statusCode, 403);
  assert.equal(await count('page_translations', A), 8);
});

test('an unknown chapter is not found', { skip }, async () => {
  assert.equal((await clear(MISSING)).statusCode, 404);
});
