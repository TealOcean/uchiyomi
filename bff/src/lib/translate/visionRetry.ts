import crypto from 'node:crypto';
import type { VisionConfig } from './vision';

/**
 * How the queue (queue.ts) waits for the page-vision helper. No fallback to OCR while it is configured (owner,
 * 2026-12-08): its pages stay queued.
 *
 * - Down (no connection, 5xx, 429): its pages are tried again after 5 s, 10 s, 20 s … at most 5 minutes apart; a page
 *   the helper takes resets the pace.
 * - Key rejected (401): its pages wait, without a request, until the helper's settings change or the admin page's
 *   health check finds the helper taking the same settings again. Only a fingerprint of the settings is held, never
 *   the key.
 * Pages that don't go to the helper are never held up by either.
 */

const FIRST_MS = 5_000;
const MAX_MS = 5 * 60_000;
/** The delay before try `attempt + 1`, after `attempt` failures in a row (1-based). */
export const backoffMs = (attempt: number) => Math.min(MAX_MS, FIRST_MS * 2 ** Math.max(0, Math.min(attempt - 1, 20)));

export const DOWN_PROBLEM = 'waiting for the page-vision helper';
export const REJECTED_PROBLEM = 'helper key rejected';

const fingerprint = (cfg: VisionConfig) => crypto.createHash('sha256').update(`${cfg.url}\0${cfg.key}`).digest('hex');

let rejectedFor: string | null = null;
let downFor: string | null = null;
let failures = 0;
let downUntil = 0;

let now = () => Date.now();
const realSleep = (ms: number, wake: Promise<void>) => new Promise<void>((resolve) => {
  const t = setTimeout(resolve, ms);
  t.unref?.();
  void wake.then(() => { clearTimeout(t); resolve(); });
});
let sleeper = realSleep;
let wakeUp: () => void = () => {};

/** Tests: a clock and a sleep that need not wait (the sleep is told how long it would have been). */
export function _setVisionClockForTests(c: { now: () => number; sleep: (ms: number) => Promise<void> } | null): void {
  now = c?.now ?? (() => Date.now());
  sleeper = c ? (ms) => c.sleep(ms) : realSleep;
}
/** Tests: forget what the helper did before. */
export function _resetVisionRetry(): void { rejectedFor = null; downFor = null; failures = 0; downUntil = 0; }

/** Why a page for this helper must wait now, or null. Settings that changed since clear what was learnt. */
export function visionBlocked(cfg: VisionConfig): { why: 'rejected' } | { why: 'down'; ms: number } | null {
  const f = fingerprint(cfg);
  if (rejectedFor && rejectedFor !== f) rejectedFor = null;
  if (downFor && downFor !== f) { downFor = null; failures = 0; downUntil = 0; }
  if (rejectedFor) return { why: 'rejected' };
  const wait = downUntil - now();
  return wait > 0 ? { why: 'down', ms: wait } : null;
}

/** True once a 401 is known for settings that may still be current: the reader's next ask doesn't clear the problem. */
export const visionRejectedKnown = () => rejectedFor !== null;

export function noteVisionDown(cfg: VisionConfig): number {
  downFor = fingerprint(cfg);
  failures += 1;
  const ms = backoffMs(failures);
  downUntil = now() + ms;
  return ms;
}
export function noteVisionRejected(cfg: VisionConfig): void { rejectedFor = fingerprint(cfg); }
/** The helper took these settings after all: forget a 401 learnt for them. True when there was one. */
export function clearVisionRejected(cfg: VisionConfig): boolean {
  if (rejectedFor !== fingerprint(cfg)) return false;
  rejectedFor = null;
  return true;
}
export function noteVisionOk(): void { downFor = null; failures = 0; downUntil = 0; }

/** Waits `ms` (or until `wakeVisionWait`). */
export function visionWait(ms: number): Promise<void> {
  let wake!: () => void;
  const woken = new Promise<void>((r) => { wake = r; });
  wakeUp = wake;
  return sleeper(ms, woken).finally(() => { if (wakeUp === wake) wakeUp = () => {}; });
}
/** Ends a wait early (the queue was cleared, or a page was asked for that may not need the helper). */
export const wakeVisionWait = () => wakeUp();
