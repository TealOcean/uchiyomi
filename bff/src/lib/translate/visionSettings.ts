import type { VisionConfig } from './vision';

/**
 * Where the page-vision helper is, and its key: the admin's override (server_settings.translate_vision_url and
 * translate_vision_key) when its URL is set, else the container's TRANSLATE_VISION_URL and TRANSLATE_VISION_KEY, else
 * not configured (pages keep today's OCR path). The override is taken whole: an admin URL is never paired with the
 * environment's key, so an override with no key is configured and the helper turns it down ("helper key rejected").
 */

export interface VisionSettings extends VisionConfig { source: 'admin' | 'env' }

export function pickVisionSettings(
  row: { url: string | null; key: string | null } | null,
  env: Record<string, string | undefined>,
): VisionSettings | null {
  const adminUrl = row?.url?.trim();
  if (adminUrl) return { url: adminUrl, key: row?.key ?? '', source: 'admin' };
  const url = env.TRANSLATE_VISION_URL?.trim();
  if (url) return { url, key: env.TRANSLATE_VISION_KEY ?? '', source: 'env' };
  return null;
}

type Row = { url: string | null; key: string | null };

// Loaded when used, not at the top: the pure choice above and its tests need no secret (or the env it reads).
// eslint-disable-next-line @typescript-eslint/no-var-requires
const box = () => require('../secretbox') as typeof import('../secretbox');

/**
 * The admin's key as stored in translate_vision_key: sealed (lib/secretbox.ts, as notify's secrets are), so a database
 * dump alone holds no usable key. It shares notify's purpose (secretbox's purposes are a closed list), wrapped as
 * `{"visionKey": …}` so a notify secret is never read as a helper key.
 */
export const sealVisionKey = (key: string): string => box().seal(JSON.stringify({ visionKey: key }), 'vision');

/**
 * The row with its key opened, for pickVisionSettings. A key that does not open (a rotated JWT_SECRET, a damaged row,
 * a plain key from before sealing) means no admin override: null, so the container's settings apply. Nothing about the
 * stored value is thrown or logged.
 */
export function openVisionRow(row: Row | null): Row | null {
  if (!row) return null;
  if (row.key === null) return { url: row.url, key: null };
  const plain = row.key ? box().open(row.key, 'vision') : null;
  if (plain === null) return null;
  try {
    const j = JSON.parse(plain) as { visionKey?: unknown };
    return j && typeof j === 'object' && typeof j.visionKey === 'string' ? { url: row.url, key: j.visionKey } : null;
  } catch { return null; }
}

/** The admin row as stored (key sealed), for a save that keeps the stored key. */
export async function storedVisionRow(): Promise<Row | null> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { one } = require('../db') as typeof import('../db');
  return one<Row>('SELECT translate_vision_url AS url, translate_vision_key AS key FROM server_settings WHERE id = 1');
}

export async function visionSettings(): Promise<VisionSettings | null> {
  return pickVisionSettings(openVisionRow(await storedVisionRow()), process.env);
}

/** The suffix of a stored translation's engine key when the helper read the page (`<size>-v<PIPELINE_VERSION>-vision`). */
export const VISION_SUFFIX = '-vision';
