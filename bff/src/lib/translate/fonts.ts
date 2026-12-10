import path from 'node:path';
import { drawsMissing, hasFamily, missingFrom, registerCanvasFont, registerCanvasFonts } from './letter';
import { FONTS, fontFor } from './render';

type Kind = 'dialogue' | 'caption';
const SETTINGS = { dialogue: 'TRANSLATE_FONT_DIALOGUE', caption: 'TRANSLATE_FONT_CAPTION' } as const;
// Both src/lib/translate and dist/lib/translate have fonts/ three levels above them.
const DEFAULT_FONT = path.resolve(__dirname, '../../../fonts/TakezoCondensed.otf');
const DEFAULT_FAMILY = 'Takezo Condensed';
let primary: Record<Kind, string> | undefined;
// Kinds whose face came from a loaded user setting; those faces are never swapped for the Latin fallback.
const custom = new Set<Kind>();
const packDirectories = new Set<string>();
let warnedNoLatinFallback = false;

function settings(): Record<Kind, string> {
  if (primary) return primary;
  let bundled = DEFAULT_FAMILY;
  // The file's typographic family is Takezo, subfamily Condensed; expose the chosen face explicitly.
  try { bundled = registerCanvasFont(DEFAULT_FONT, DEFAULT_FAMILY); }
  catch { console.warn('[translate] Bundled lettering font could not be loaded; using pack fallbacks'); }
  const selected = { dialogue: bundled, caption: bundled };
  for (const kind of ['dialogue', 'caption'] as const) {
    const setting = SETTINGS[kind], filename = process.env[setting];
    if (filename === undefined) continue;
    try {
      if (!path.isAbsolute(filename) || !/\.(ttf|otf)$/i.test(filename)) throw new Error('Invalid font path');
      selected[kind] = registerCanvasFont(filename);
      custom.add(kind);
    } catch {
      // Never include the filename, file contents or native/filesystem exception in logs.
      console.warn(`[translate] ${setting} could not be loaded; using ${DEFAULT_FAMILY}`);
    }
  }
  primary = selected;
  return selected;
}

const LATIN_FALLBACK = 'Comic Neue';

/**
 * Select lettering faces; runs() handles per-character fallback in this order. With `text`, the bundled face is kept
 * only when it has every letter of that text that Comic Neue has (real cmap and ink, I3): Takezo lacks accented
 * Latin, so "Café" letters in Comic Neue as a whole rather than mixing faces mid-word. Only letters and marks decide:
 * Takezo also lacks ’ ¿ ° and the like, and an English "DON’T" must stay in Takezo (those fall back one by one, as
 * before). A user font setting always wins.
 */
export function letteringFamilies(kind: Kind, lang: string, fontDir: string, text?: string): string[] {
  const selected = settings(), dir = path.resolve(fontDir);
  if (!packDirectories.has(dir)) {
    try { registerCanvasFonts(dir); }
    catch { console.warn('[translate] Lettering pack fonts could not be loaded; using available fallbacks'); }
    packDirectories.add(dir);
  }
  const script = fontFor(lang);
  // FONTS contains Pango descriptions; canvas needs the family without the weight suffix.
  const pack = script[1].split(',').map((family) => family.trim().replace(/ Bold$/, ''));
  const scriptPrimary = script === FONTS.arabic || script === FONTS.cjk;
  const rest = pack.filter((family) => family !== LATIN_FALLBACK);
  if (scriptPrimary) return [...new Set([pack[0], ...rest])];
  const letters = text?.replace(/[^\p{L}\p{M}]/gu, '') ?? '';
  if (!custom.has(kind) && pack.includes(LATIN_FALLBACK) && drawsMissing(letters, selected[kind], LATIN_FALLBACK)) {
    return [...new Set([LATIN_FALLBACK, ...rest])];
  }
  // Fail safe when the pack lacks Comic Neue: keep the selected face, letters fall back per character. Say so once,
  // never with the text.
  if (!custom.has(kind) && pack.includes(LATIN_FALLBACK) && !warnedNoLatinFallback && !hasFamily(LATIN_FALLBACK)
    && [...new Set(letters)].some((char) => missingFrom(char, selected[kind]))) {
    warnedNoLatinFallback = true;
    console.warn(`[translate] ${LATIN_FALLBACK} is not available; accented letters fall back per character`);
  }
  return [...new Set([selected[kind], ...rest])];
}

/** Test-only: reread environment settings and retry registration after each isolated case. */
export function resetLetteringFontsForTest(): void {
  primary = undefined;
  custom.clear();
  packDirectories.clear();
  warnedNoLatinFallback = false;
}
