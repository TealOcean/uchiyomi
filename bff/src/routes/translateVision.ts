import { health, type VisionConfig } from '../lib/translate/vision';
import { DOWN_PROBLEM, REJECTED_PROBLEM, clearVisionRejected } from '../lib/translate/visionRetry';
import type { VisionSettings } from '../lib/translate/visionSettings';

/**
 * Admin → Settings → Translate pages, the page-vision helper's part (workstream D; routes/translate.ts calls these):
 * where the helper is, whether a key is set, and how it is doing. The pure parts live here so they are tested without a
 * database.
 *
 * ⚠️ THE KEY GOES IN AND NEVER COMES OUT. The answer says only whether one is set and where the settings come from;
 * a refusal is a fixed code that never echoes the address or the key. The health check is made by the server from what
 * is saved (or in the container's environment), never with an address from the request.
 */

/** The helper as the admin page shows it: its own state, or why it can't say. */
export type HelperHealth = 'started' | 'idle' | 'down' | 'rejected';

export interface VisionAdminView {
  configured: boolean;
  source: 'admin' | 'env' | null;
  /** Where it is, without credentials, query or fragment. */
  url: string | null;
  keySet: boolean;
  /** null when not configured (nothing is asked). */
  health: HelperHealth | null;
  /** The queue's problem when it is the helper's ("waiting for …", "helper key rejected"). */
  problem: string | null;
}

const MAX_URL = 2048;
const MAX_KEY = 4096;
/** Printable ASCII with no space: it goes into an Authorization header as is. */
const KEY_CHARS = /^[\x21-\x7e]+$/;
const HEALTH_TIMEOUT_MS = 3_000;

/**
 * Why an address can't be saved, or null. http or https only, and none of credentials, query or fragment: the client
 * appends its paths to the address, and a password in it would be shown back on this page.
 */
export function visionUrlError(raw: string): 'bad_vision_url' | null {
  if (raw.length > MAX_URL) return 'bad_vision_url';
  let u: URL;
  try { u = new URL(raw); } catch { return 'bad_vision_url'; }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return 'bad_vision_url';
  if (u.username || u.password || u.search || u.hash || raw.includes('?') || raw.includes('#') || raw.includes('@'))
    return 'bad_vision_url';
  return null;
}

/** An address as shown: credentials, query and fragment dropped (the container's may hold any); null if it won't parse. */
export function shownUrl(raw: string): string | null {
  try {
    const u = new URL(raw);
    return `${u.origin}${u.pathname === '/' ? '' : u.pathname}`;
  } catch { return null; }
}

export function visionView(cfg: VisionSettings | null, healthNow: HelperHealth | null, problem: string | null): VisionAdminView {
  if (!cfg) return { configured: false, source: null, url: null, keySet: false, health: null, problem: null };
  return {
    configured: true,
    source: cfg.source,
    url: shownUrl(cfg.url),
    keySet: cfg.key !== '',
    health: healthNow,
    problem: problem === DOWN_PROBLEM || problem === REJECTED_PROBLEM ? problem : null,
  };
}

/** The helper's state, asked of the helper (it never starts its models for this). Any failure but a 401 is "down". */
export async function helperHealth(cfg: VisionConfig, opts: { timeoutMs?: number } = {}): Promise<HelperHealth> {
  try {
    const h = await health(cfg, { timeoutMs: opts.timeoutMs ?? HEALTH_TIMEOUT_MS });
    return h?.state === 'started' || h?.state === 'idle' ? h.state : 'down';
  } catch (error) {
    return (error as Error)?.name === 'VisionRejected' ? 'rejected' : 'down';
  }
}

/**
 * A health check that found the helper started or idle with the current settings took their key: a 401 learnt for
 * them (the key fixed on the helper's side) is over. True when one was, so the queue's waiting pages can go again.
 */
export function healthClearsRejection(cfg: VisionConfig, h: HelperHealth): boolean {
  return (h === 'started' || h === 'idle') && clearVisionRejected(cfg);
}

/**
 * Whether GET /api/admin/translate asks the helper for its health: only with the engine ready, where the helper's row
 * shows. Settings polls the GET every 2 s during a download; that never reaches the helper.
 */
export const healthOnGet = (engineState: string) => engineState === 'ready';

const originOf = (raw: string | null | undefined) => { try { return raw ? new URL(raw).origin : null; } catch { return null; } };

/**
 * What a save writes to server_settings (translate_vision_url, translate_vision_key), or why it is refused. The two are
 * written together, as pickVisionSettings reads them: an empty address or an empty key clears the override (the
 * container's settings apply again). No key keeps the stored one, but only for an address at the same origin: a stored
 * key never follows the address to another host.
 */
export function planVisionSave(
  body: unknown,
  stored: { url: string | null; key: string | null } | null,
): { url: string | null; key: string | null } | { error: 'bad_request' | 'bad_vision_url' | 'bad_vision_key' | 'reenter_vision_key' } {
  if (!body || typeof body !== 'object') return { error: 'bad_request' };
  const { url, key } = body as { url?: unknown; key?: unknown };
  if (typeof url !== 'string' || (key !== undefined && typeof key !== 'string')) return { error: 'bad_request' };
  const u = url.trim();
  if (!u || key === '') return { url: null, key: null };
  if (visionUrlError(u)) return { error: 'bad_vision_url' };
  if (key !== undefined) {
    if (key.length > MAX_KEY || !KEY_CHARS.test(key)) return { error: 'bad_vision_key' };
    return { url: u, key };
  }
  const old = originOf(stored?.url);
  if (!old || !stored?.key || old !== originOf(u)) return { error: 'reenter_vision_key' };
  return { url: u, key: stored.key };
}
