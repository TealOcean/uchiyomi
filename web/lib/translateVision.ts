/**
 * The page-vision helper's settings as GET /api/admin/translate answers them (`vision`, bff routes/translateVision.ts).
 * The key never comes back: only whether one is set.
 */
export interface VisionAdmin {
  configured: boolean;
  /** Set on the admin page, or the container's TRANSLATE_VISION_URL / TRANSLATE_VISION_KEY. */
  source: 'admin' | 'env' | null;
  url: string | null;
  keySet: boolean;
  /**
   * As the server found it just now: only a GET with the engine ready asks the helper. null (or absent) when not
   * configured, or not asked (the PUT, DELETE and download answers, a download's poll).
   */
  health?: 'started' | 'idle' | 'down' | 'rejected' | null;
  problem: string | null;
}

/**
 * The PUT body's `vision`. A blank key is left out, which keeps the stored one (the server allows that only for the same
 * origin); an empty address clears the override, key and all.
 */
export function visionSaveBody(url: string, key: string): { url: string; key?: string } {
  const u = url.trim();
  if (!u) return { url: '' };
  return key ? { url: u, key } : { url: u };
}

/** The refusal code in a failed save's answer (`bad_vision_url`, …), or null. */
export function refusalCode(error: unknown): string | null {
  try {
    const j = JSON.parse((error as { body?: string })?.body || '{}') as { error?: unknown };
    return typeof j.error === 'string' ? j.error : null;
  } catch { return null; }
}

/**
 * The admin answer to show after a PUT, DELETE or download: those don't ask the helper, so when the helper's settings
 * are the same as before, the health the last GET found is kept (flipping the switch doesn't turn it into "Not checked").
 * Settings that changed keep nothing: what was found was about other settings.
 */
export function keepHealth<T extends { vision?: VisionAdmin }>(prev: T | undefined, next: T): T {
  const a = prev?.vision, b = next.vision;
  if (!a || !b || b.health != null || a.health == null) return next;
  const same = a.configured === b.configured && a.source === b.source && a.url === b.url && a.keySet === b.keySet;
  return same ? { ...next, vision: { ...b, health: a.health } } : next;
}
