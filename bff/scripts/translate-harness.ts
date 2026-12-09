/** Offline drawing measurements with the local engine pack; no translation service is used. */
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { summarize, summaryTable, type PageRecord } from './translateHarnessSummary';
import type { GroupReport, Region } from '../src/lib/translate/render';

const USAGE = `Usage: node --import tsx scripts/translate-harness.ts --pack <dir> --pages <dir> --out <dir>
  [--lang ja] [--from N] [--to N]

Reads JPEG, PNG, WebP, AVIF and TIFF files in sorted filename order (no recursion).
--from is a zero-based inclusive index (default 0); --to is exclusive (default all).
Writes <page stem>.en.jpg, <page stem>.json and summary.json to --out.
Selected page stems must be distinct (ignoring case) and must not be "summary".
--out must be outside --pages. English is a deterministic placeholder, not a translation.
--help prints this usage without loading the pack.`;

const WORDS = 'what are you doing here doctor the patient needs surgery right now I can not believe this is happening we have to hurry please listen to me'.split(' ');
/** The assessment's word list, length target and seed (the bubble's index on its page). */
function english(source: string, seed: number): string {
  const want = Math.max(4, Math.round([...source].length * 2.6));
  let text = '', i = seed;
  while (text.length < want) text += (text ? ' ' : '') + WORDS[i++ % WORDS.length];
  return text[0].toUpperCase() + text.slice(1) + (seed % 3 ? '.' : '!');
}
const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? 12;
};

/** Resolve symlinked ancestors even when the output directory does not yet exist. */
function outputPath(dir: string): string {
  const absolute = path.resolve(dir);
  try { return fs.realpathSync(absolute); }
  catch (e) {
    if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e;
    return path.join(outputPath(path.dirname(absolute)), path.basename(absolute));
  }
}

async function main(): Promise<void> {
  const { values } = parseArgs({ options: {
    help: { type: 'boolean' },
    pack: { type: 'string' }, pages: { type: 'string' }, out: { type: 'string' },
    lang: { type: 'string', default: 'ja' }, from: { type: 'string', default: '0' }, to: { type: 'string' },
  } });
  if (values.help) { console.log(USAGE); return; }
  if (!values.pack || !values.pages || !values.out || !values.lang?.trim()) throw new Error('--pack, --pages and --out are required; --lang must not be empty');
  const index = (value: string, name: string) => {
    if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) throw new Error(`${name} must be a nonnegative integer`);
    return Number(value);
  };
  const from = index(values.from!, '--from'), to = values.to === undefined ? undefined : index(values.to, '--to');
  if (to !== undefined && to < from) throw new Error('--to must be at least --from');
  const pages = fs.realpathSync(values.pages), out = outputPath(values.out), pack = path.resolve(values.pack);
  const relative = path.relative(pages, out);
  if (!relative || (!path.isAbsolute(relative) && relative !== '..' && !relative.startsWith(`..${path.sep}`))) {
    throw new Error('Refusing to write inside --pages; choose a separate --out directory');
  }
  const files = fs.readdirSync(pages, { withFileTypes: true })
    .filter((f) => f.isFile() && /\.(jpe?g|png|webp|avif|tiff?)$/i.test(f.name))
    .map((f) => f.name).sort().slice(from, to);
  const stems = files.map((f) => path.parse(f).name);
  const names = stems.map((stem) => stem.toLowerCase());
  if (new Set(names).size !== names.length) throw new Error('Selected page filenames must have distinct stems (ignoring case)');
  if (names.includes('summary')) throw new Error('A page stem "summary" would collide with summary.json; rename that input page');
  fs.mkdirSync(out, { recursive: true });
  // Replace completed files by rename, rather than following existing output symlinks or hard links into the inputs.
  const staging = fs.mkdtempSync(path.join(out, '.translate-harness-'));
  const write = (name: string, data: string | Buffer) => {
    const temporary = path.join(staging, name);
    fs.writeFileSync(temporary, data);
    fs.renameSync(temporary, path.join(out, name));
  };
  const records: PageRecord[] = [];
  try {
    if (files.length) {
      const { init, readPage } = await import('../src/lib/translate/ocrWorker.js');
      const { bubblesOf } = await import('../src/lib/translate/bubbles.js');
      const { renderPage } = await import('../src/lib/translate/render.js');
      const { default: sharp } = await import('sharp');
      await init(pack, 8);
      for (const [i, file] of files.entries()) {
        const start = performance.now();
        const bytes = fs.readFileSync(path.join(pages, file));
        const text = await readPage(bytes, values.lang);
        const regions: Region[] = bubblesOf(text.lines, values.lang).map((bubble, seed) => ({
          box: bubble.box, source: bubble.text, text: english(bubble.text, seed),
          letter: median(bubble.lines.map((line) => Math.min(line[2] - line[0], line[3] - line[1]))),
        }));
        const groups: GroupReport[] = [];
        const rendered = await renderPage(bytes, regions, 'en', path.join(pack, 'fonts'), groups);
        const jpeg = await sharp(rendered.buffer).jpeg({ quality: 90 }).toBuffer();
        const record: PageRecord = {
          page: file, width: text.width, height: text.height, ms: Math.round(performance.now() - start),
          dropped: text.dropped, groups,
        };
        write(`${stems[i]}.en.jpg`, jpeg);
        write(`${stems[i]}.json`, JSON.stringify(record, null, 2) + '\n');
        records.push(record);
      }
    }
    const summary = summarize(records);
    write('summary.json', JSON.stringify(summary, null, 2) + '\n');
    console.log(summaryTable(summary));
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

void main().then(() => process.exit(0)).catch((error: unknown) => {
  console.error((error as Error).message);
  console.error(USAGE);
  // The pack's WASM worker threads may otherwise keep a completed or failed run alive.
  process.exit(1);
});
