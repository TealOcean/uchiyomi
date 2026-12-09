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

export async function visionSettings(): Promise<VisionSettings | null> {
  // Loaded here, not at the top: the pure choice above and its tests need no database (or the env it reads).
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { one } = require('../db') as typeof import('../db');
  const row = await one<{ url: string | null; key: string | null }>(
    'SELECT translate_vision_url AS url, translate_vision_key AS key FROM server_settings WHERE id = 1');
  return pickVisionSettings(row, process.env);
}

/** The suffix of a stored translation's engine key when the helper read the page (`<size>-v<PIPELINE_VERSION>-vision`). */
export const VISION_SUFFIX = '-vision';
