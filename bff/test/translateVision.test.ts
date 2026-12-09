// External vision is an explicit opt-in; acquiring an engine starts no processes and makes no network requests.
import test, { before, after, mock } from 'node:test';
import assert from 'node:assert/strict';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { acquireEngine, stopEngine } from '../src/lib/translate/engine';
import { TranslationModel } from '../src/lib/translate/llm';
import { PACKS, PACK_TAG, platformKey, type EngineSize } from '../src/lib/translate/pin';

let tmp = '';
const platform = platformKey();
const originalPack = PACKS[platform];

before(async () => {
  tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'uchi-vision-'));
  // Exercise acquisition on development platforms too, without downloading or running the pack.
  if (!originalPack) PACKS[platform] = PACKS['linux-arm64'];
});

after(async () => {
  stopEngine();
  if (originalPack) PACKS[platform] = originalPack;
  else delete PACKS[platform];
  await fs.rm(tmp, { recursive: true, force: true });
});

async function modelVision(value: string | undefined, external = true, size: EngineSize = 'small'): Promise<boolean> {
  const saved = {
    TRANSLATE_DIR: process.env.TRANSLATE_DIR,
    TRANSLATE_ENGINE_URL: process.env.TRANSLATE_ENGINE_URL,
    TRANSLATE_ENGINE_VISION: process.env.TRANSLATE_ENGINE_VISION,
    TRANSLATE_THREADS: process.env.TRANSLATE_THREADS,
  };
  const readFileSync = fsSync.readFileSync;
  // Acquisition only inspects metadata: keep the memory guard independent of this machine's free RAM.
  const memory = mock.method(fsSync, 'readFileSync', (...args: Parameters<typeof fsSync.readFileSync>) =>
    args[0] === '/proc/meminfo' ? 'MemAvailable: 67108864 kB' : readFileSync(...args));
  stopEngine();
  try {
    process.env.TRANSLATE_DIR = tmp;
    process.env.TRANSLATE_THREADS = '2';
    if (external) process.env.TRANSLATE_ENGINE_URL = 'https://example.com';
    else delete process.env.TRANSLATE_ENGINE_URL;
    if (value === undefined) delete process.env.TRANSLATE_ENGINE_VISION;
    else process.env.TRANSLATE_ENGINE_VISION = value;
    await fs.writeFile(path.join(tmp, 'installed.json'), JSON.stringify({ tag: PACK_TAG, platform, size, at: new Date().toISOString() }));
    return (await acquireEngine()).model.vision;
  } finally {
    stopEngine();
    memory.mock.restore();
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

for (const value of [undefined, 'false', '0', '', 'no', 'off', 'anything', ' true-ish ']) {
  test(`an external model has no vision with ${JSON.stringify(value) ?? 'unset'}`, async () => {
    assert.equal(await modelVision(value), false);
  });
}

for (const value of ['true', '1', 'yes', 'on', 'TRUE', 'YeS', 'ON', ' \tTrUe\n ']) {
  test(`an external model opts into vision with ${JSON.stringify(value)}`, async () => {
    assert.equal(await modelVision(value), true);
  });
}

for (const size of ['small', 'large'] as const) {
  for (const value of [undefined, 'true', 'false']) {
    test(`without an external URL, ${size} keeps its projector-based vision with ${JSON.stringify(value) ?? 'unset'}`, async () => {
      assert.equal(await modelVision(value, false, size), size === 'large');
    });
  }
}

test('a model can see with a projector or the explicit vision flag', () => {
  assert.equal(new TranslationModel({ threads: 2, vision: true }).vision, true);
  assert.equal(new TranslationModel({ threads: 2, mmproj: 'mmproj.gguf', vision: false }).vision, true);
  assert.equal(new TranslationModel({ threads: 2, vision: false }).vision, false);
  assert.equal(new TranslationModel({ threads: 2 }).vision, false);
});
