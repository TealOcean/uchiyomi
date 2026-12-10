# Clear a Chapter's Translations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An admin can clear every stored translation of the chapter open in the reader, with one confirmation.

**Architecture:** A new admin route beside page cleanup's deletes the chapter's `page_translations` rows; the helper's
`page_translation_patches` go with them through their `ON DELETE CASCADE` foreign key (`bff/src/lib/migrate.ts:2296`).
The reader's settings panel shows a "Clear translations" button under the translation switch for admins; after a clear
the reader forgets that chapter's translation status and asks again, as on a first read.

**Tech Stack:** bff: Fastify, zod, Postgres (`node:test` integration tests). web: Next.js/React, `node:test` unit tests
of `web/lib` logic.

**Spec:** `docs/superpowers/specs/2026-12-09-clear-chapter-translations-design.md`

## Global Constraints

- Admins only: the route is registered inside `adminRoutes` (inherits authentication and `requireAdmin`, as
  `pageCleanupRoutes` does); the button is shown only when `user?.role === 'admin'`.
- One confirmation before anything is deleted; the server also requires `confirm: true` in the body.
- Clears every language and every engine of that chapter; nothing is retranslated by the clear itself.
- UI strings are English `tr()` keys; locale files are not edited (a missing key renders in English, `web/lib/i18n.ts`).
- The fork is public: no hosts, addresses or keys anywhere.

## Review Focus

1. A chapter the admin can't see (hidden by visibility rules) or that doesn't exist: 404, nothing deleted. (Task 1 test)
2. A clear on a chapter with no translations: succeeds with `cleared: 0`, not an error. (Task 1 test)
3. Other chapters' translations, including another chapter of the same series: untouched. (Task 1 test)
4. A clear while translation is off in the reader: the status is forgotten but no new translation is requested. (Task 2 Step 5 wiring; checked by hand in the reader, since the web tests cover `web/lib` only)
5. The confirmation declined: no request is sent. (Task 2 test)

---

### Task 1: Admin route that clears a chapter's translations

**Files:**
- Modify: `bff/src/routes/pageCleanup.ts` (add the route inside `pageCleanupRoutes`, reusing `visibleBook`)
- Test: `bff/test/clearTranslations.int.test.ts` (set up like `bff/test/pageCleanup.int.test.ts`: same `skip`, app
  registration, `admin`/`member` headers)
- Modify: `docs/api.md` (one entry beside page cleanup's)

**Interfaces:**
- Produces: `POST /api/admin/books/:id/translations/clear`, body `{ confirm: true }` →
  `200 { cleared: number }` (page_translations rows deleted); `400 { error: 'bad_clear' }` without `confirm: true`;
  `404` for a chapter not visible to the caller; `403` for a non-admin (inherited).

- [ ] **Step 1: Write the failing tests** in `bff/test/clearTranslations.int.test.ts`:
  - `clears every language and engine of the chapter and its patches`: insert `page_translations` rows for book A
    (pages 1 and 2, langs `en` and `fr`, engines `x` and `x-vision`) and one `page_translation_patches` row for
    A/1/en/x-vision; also rows for book B of the same series. POST with `{ confirm: true }` as admin →
    `statusCode === 200`, `json().cleared === 4`; `SELECT count(*) FROM page_translations WHERE book_id = A` is 0;
    patches for A are 0; B's rows are all still there.
  - `nothing to clear is not an error`: POST on a chapter without rows → 200, `cleared === 0`.
  - `needs confirmation`: body `{}` and `{ confirm: false }` → 400 `bad_clear`; A's rows unchanged.
  - `admins only`: as `member` → 403; rows unchanged.
  - `unknown or hidden chapter`: an id that doesn't exist → 404.
- [ ] **Step 2: Run them and see them fail**
  Run (from `bff/`, with the test Postgres up as for the other `*.int.test.ts`):
  `TZ=UTC node --import tsx --test test/clearTranslations.int.test.ts`
  Expected: FAIL, 404 from the missing route.
- [ ] **Step 3: Implement the route** in `pageCleanupRoutes`: parse the body with
  `z.object({ confirm: z.literal(true) })` (400 `{ error: 'bad_clear', message: 'Confirm clearing this chapter's translations.' }`),
  `await visibleBook(req, id)`, then
  `DELETE FROM page_translations WHERE book_id = $1` and return its row count as `cleared`.
- [ ] **Step 4: Run the tests and see them pass** (same command). Then the neighbours:
  `TZ=UTC node --import tsx --test test/pageCleanup.int.test.ts` passes; `npx tsc -p tsconfig.json --noEmit` is clean.
- [ ] **Step 5: Add the `docs/api.md` entry and commit**
  ```bash
  git add bff/src/routes/pageCleanup.ts bff/test/clearTranslations.int.test.ts docs/api.md
  git commit -m "feat(translate): admin route to clear a chapter's translations"
  ```

### Task 2: Reader button

**Files:**
- Modify: `web/lib/readerTranslate.ts` (the logic, testable without React)
- Modify: `web/components/ReaderSettings.tsx` (button under the translation switch)
- Modify: `web/app/reader/page.tsx` (wiring)
- Test: `web/test/readerTranslate.test.ts`

**Interfaces:**
- Consumes: Task 1's `POST /api/admin/books/:id/translations/clear` with `{ confirm: true }`.
- Produces in `web/lib/readerTranslate.ts`:
  - `canClearTranslations(role: string | undefined, online: boolean, chapterId: string | undefined): boolean` —
    true only for `role === 'admin'`, online, with a chapter.
  - `clearChapterTranslations(post: (url: string, body: { confirm: true }) => Promise<{ cleared: number }>, bookId: string, confirm: () => boolean): Promise<number | null>` —
    `null` when `confirm()` is false (no call made); otherwise posts to
    `/api/admin/books/${encodeURIComponent(bookId)}/translations/clear` and returns `cleared`.
- `ReaderSettings` gets `onClearTranslations?: () => void`; the button renders only when it and `onTranslate` are set.

- [ ] **Step 1: Write the failing tests** in `web/test/readerTranslate.test.ts`:
  - `only an online admin with a chapter may clear`: `canClearTranslations('admin', true, 'b1') === true`;
    `('user', true, 'b1')`, `(undefined, true, 'b1')`, `('admin', false, 'b1')`, `('admin', true, undefined)` are false.
  - `a declined confirmation sends nothing`: a `post` spy; `confirm = () => false` → resolves `null`, spy not called.
  - `a confirmed clear posts once to the chapter's route`: `confirm = () => true`, spy resolves `{ cleared: 7 }` →
    resolves `7`; one call with `('/api/admin/books/b%2F1/translations/clear', { confirm: true })` for `bookId 'b/1'`.
- [ ] **Step 2: Run them and see them fail**
  Run (from `web/`): `node --import tsx --test test/readerTranslate.test.ts` — FAIL, the functions don't exist.
- [ ] **Step 3: Implement the two functions** in `web/lib/readerTranslate.ts`.
- [ ] **Step 4: Run the test and see it pass** (same command).
- [ ] **Step 5: Wire the UI.**
  - `ReaderSettings.tsx`: under the switch inside `data-reader-translate`, when `onClearTranslations` is set, a small
    secondary button `tr('Clear translations')` with the hint
    `tr('Deletes this chapter's stored translations; pages are translated again as they are read.')`.
  - `reader/page.tsx`: pass `onClearTranslations` when
    `canClearTranslations(user?.role, pageActionsOnline, activeChapter?.id)`. The handler calls
    `clearChapterTranslations` with the existing `api` helper (POST, `json`) and
    `() => window.confirm(tr('Clear this chapter's translations? They are made again as the pages are read.'))`;
    on a number it removes the chapter from `trAsked.current` and from `trStatus`, and, only when `trOn`, calls
    `askTranslation(activeChapter.id, Math.max(1, pageInChapter))` so the open page is translated again. On an error it
    shows the reader's usual error toast.
- [ ] **Step 6: Checks** (from `web/`): `npx tsc --noEmit` clean; `npm test` passes.
- [ ] **Step 7: Commit**
  ```bash
  git add web/lib/readerTranslate.ts web/components/ReaderSettings.tsx web/app/reader/page.tsx web/test/readerTranslate.test.ts
  git commit -m "feat(reader): clear a chapter's translations from the reader settings (admins)"
  ```
