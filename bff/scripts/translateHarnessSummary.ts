import type { GroupReport } from '../src/lib/translate/render';

export interface PageRecord {
  page: string;
  width: number;
  height: number;
  ms: number;
  dropped: { text: string; score: number }[];
  groups: GroupReport[];
}

export interface Summary {
  pages: number;
  groups: number;
  blankOrTiny: number;
  glyphP10: number | null;
  glyphMedian: number | null;
  noRoom: number;
  boxed: number;
  under12: number;
  centroidOutside: number;
  sfxSkip: number;
  droppedLong: number;
}

/** Counts groups, not OCR regions; sizes come only from groups that actually drew text. */
export function summarize(records: PageRecord[]): Summary {
  const groups = records.flatMap((r) => r.groups);
  const glyphs = groups.filter((g) => g.outcome === 'fit' || g.outcome === 'scaled' || g.outcome === 'boxed')
    .flatMap((g) => g.glyphPx === null ? [] : [g.glyphPx]).sort((a, b) => a - b);
  const noRoom = groups.filter((g) => g.outcome === 'no-room').length;
  const under12 = glyphs.filter((px) => px < 12).length;
  return {
    pages: records.length,
    groups: groups.length,
    blankOrTiny: under12,
    glyphP10: glyphs[Math.floor(glyphs.length / 10)] ?? null,
    glyphMedian: glyphs[Math.floor(glyphs.length / 2)] ?? null,
    noRoom,
    boxed: groups.filter((g) => g.outcome === 'boxed').length,
    under12,
    centroidOutside: groups.filter((g) => g.mask?.centroidInside === false).length,
    sfxSkip: groups.filter((g) => g.outcome === 'sfx-skip').length,
    droppedLong: records.reduce((n, r) => n + r.dropped.filter((l) => [...l.text].length >= 2).length, 0),
  };
}

/** The assessment's baseline rows that can be measured without ground-truth annotations. */
export function summaryTable(s: Summary): string {
  return [
    '| Measurement | Value |',
    '|---|---|',
    `| Pages | ${s.pages} |`,
    `| Bubble groups drawn | ${s.groups} |`,
    `| Dialogue left **blank** or drawn **under 12 px** | ${s.blankOrTiny} |`,
    `| Size drawn, p10 / median (page px) | ${s.glyphP10 ?? 'n/a'} / ${s.glyphMedian ?? 'n/a'} |`,
    `| Groups left as drawn, no room for text (all sources) | ${s.noRoom} |`,
    `| Groups set in a box at the size floor (all sources) | ${s.boxed} |`,
    `| Groups drawn under 12 px (all sources) | ${s.under12} |`,
    `| Shape centroid outside the shape | ${s.centroidOutside} |`,
    `| Short text outside a bubble left as drawn (\`sfx-skip\`) | ${s.sfxSkip} |`,
    `| OCR lines dropped for scoring under 0.5 (2 or more characters) | ${s.droppedLong} |`,
  ].join('\n');
}
