import path from 'node:path';
import { hasFamily, registerCanvasFont, registerCanvasFonts } from './letter';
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
 * Lettering face by target language (owner, 2026-12-10: "per language"): accented Latin languages always letter in
 * Comic Neue, which has their letters (Takezo has no accented Latin, review-1 I3); English letters in Takezo, and so
 * does Russian (Takezo covers Cyrillic; its pack has no Comic Neue). Arabic and CJK use their script's pack font.
 * Every target in prompt.ts's TARGETS has an entry (a test checks), so a new target can't fall to the wrong side
 * silently. A language not listed letters as English does, matching targetName's English default.
 */
export const LETTERING_BY_LANG: Record<string, 'takezo' | 'comic-neue' | 'script'> = {
  en: 'takezo', ru: 'takezo',
  es: 'comic-neue', fr: 'comic-neue', de: 'comic-neue', pt: 'comic-neue', 'pt-br': 'comic-neue',
  ja: 'script', zh: 'script', ar: 'script',
};
export function letteringFor(lang: string): 'takezo' | 'comic-neue' | 'script' {
  const l = lang.toLowerCase().replace('_', '-');
  return LETTERING_BY_LANG[l] ?? LETTERING_BY_LANG[l.split('-')[0]] ?? 'takezo';
}

/**
 * Select lettering faces; runs() handles per-character fallback in this order. A user font setting always wins.
 * Comic Neue comes from the download pack: when it isn't there, the selected face is kept, its missing letters fall
 * back per character, and one warning (never the text) says so.
 */
export function letteringFamilies(kind: Kind, lang: string, fontDir: string): string[] {
  const selected = settings(), dir = path.resolve(fontDir);
  if (!packDirectories.has(dir)) {
    try { registerCanvasFonts(dir); }
    catch { console.warn('[translate] Lettering pack fonts could not be loaded; using available fallbacks'); }
    packDirectories.add(dir);
  }
  const script = fontFor(lang);
  // FONTS contains Pango descriptions; canvas needs the family without the weight suffix.
  const pack = script[1].split(',').map((family) => family.trim().replace(/ Bold$/, ''));
  const rest = pack.filter((family) => family !== LATIN_FALLBACK);
  const rule = letteringFor(lang);
  if (rule === 'script' || script === FONTS.arabic || script === FONTS.cjk) return [...new Set([pack[0], ...rest])];
  if (rule === 'comic-neue' && !custom.has(kind)) {
    if (pack.includes(LATIN_FALLBACK) && hasFamily(LATIN_FALLBACK)) return [...new Set([LATIN_FALLBACK, ...rest])];
    if (!warnedNoLatinFallback) {
      warnedNoLatinFallback = true;
      console.warn(`[translate] ${LATIN_FALLBACK} is not available; accented letters fall back per character`);
    }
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
