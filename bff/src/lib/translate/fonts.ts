import path from 'node:path';
import { registerCanvasFont, registerCanvasFonts } from './letter';
import { FONTS, fontFor } from './render';

type Kind = 'dialogue' | 'caption';
const SETTINGS = { dialogue: 'TRANSLATE_FONT_DIALOGUE', caption: 'TRANSLATE_FONT_CAPTION' } as const;
// Both src/lib/translate and dist/lib/translate have fonts/ three levels above them.
const DEFAULT_FONT = path.resolve(__dirname, '../../../fonts/TakezoCondensed.otf');
const DEFAULT_FAMILY = 'Takezo Condensed';
let primary: Record<Kind, string> | undefined;
const packDirectories = new Set<string>();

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
    } catch {
      // Never include the filename, file contents or native/filesystem exception in logs.
      console.warn(`[translate] ${setting} could not be loaded; using ${DEFAULT_FAMILY}`);
    }
  }
  primary = selected;
  return selected;
}

/** Select lettering faces; runs() handles per-character fallback in this order. */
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
  const scriptPrimary = script === FONTS.arabic || script === FONTS.cjk;
  return [...new Set([scriptPrimary ? pack[0] : selected[kind], ...pack.filter((family) => family !== 'Comic Neue')])];
}

/** Test-only: reread environment settings and retry registration after each isolated case. */
export function resetLetteringFontsForTest(): void {
  primary = undefined;
  packDirectories.clear();
}
