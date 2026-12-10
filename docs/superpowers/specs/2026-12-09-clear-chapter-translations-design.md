# Clear a chapter's translations (short design)

Approved by the owner, 2026-12-09.

## Why
After a fix to translation (for example the page-vision helper's sound-effect duplicate fix, PR 10), pages already
translated keep their stored result. Today the only ways to drop them are deleting the chapter or removing pages with
page cleanup. The owner wants to redo one chapter's translations without either.

## What
- A "Clear translations" action in the reader's settings, beside the translation switch, shown to admins only.
- One confirmation ("Are you sure?") before anything is deleted.
- It deletes every stored translation of that chapter (`page_translations`, every language and engine, the OCR path
  and the helper's) and the helper's caption patches (`page_translation_patches`).
- Nothing is retranslated at that moment (owner: "Just clear"). Afterwards the reader asks again which pages are
  translated; cleared pages show the original until each is translated again as it is read, as on a first read.

## Not included
Clearing per page or per language, retranslating at once, a library-wide clear, a control outside the reader.

## Approaches
- **Reader settings action plus an admin route (chosen).** The owner wants it while looking at a bad page, which is in
  the reader; the server side mirrors page cleanup's delete behind the same admin check.
- A button on the library or chapter list: further from where the problem is seen; not chosen.
- Clear and retranslate at once: readies the chapter sooner but spends model time on pages that may not be read;
  the owner chose clear only.

## Calls left to the builder (mine, stated)
- A page being translated while the chapter is cleared may be stored after the clear. That is a fresh translation,
  so it is accepted, not prevented.
- Route shape, following page cleanup's admin routes; the reader refreshes its translation status after the clear.

## Proof
- Server test: after the clear, the chapter's translation and patch rows are gone; other chapters' rows are untouched;
  a non-admin is refused.
- Reader test: the action is hidden for a non-admin and asks for confirmation before calling the server.
