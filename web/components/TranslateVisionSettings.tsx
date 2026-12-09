'use client';
import { useState } from 'react';
import { useIsFetching, useQueryClient } from '@tanstack/react-query';
import { api } from '@/lib/api';
import { t as tr } from '@/lib/i18n';
import { refusalCode, visionSaveBody, type VisionAdmin } from '@/lib/translateVision';
import type { TranslateEngine } from '@/components/TranslateSettings';

const KEY = ['admin-translate'];

/**
 * The page-vision helper (workstream D), under the Translate pages switch: its state as this server found it, where it
 * is, and its key. The key box is write-only: it starts empty and says only whether a key is set; blank keeps the
 * stored one. "Check helper" asks this server again (GET /api/admin/translate), which asks the helper: the browser never
 * talks to the helper, and never holds its key.
 */
export function VisionHelperRow({ vision }: { vision: VisionAdmin }) {
  const qc = useQueryClient();
  const checking = useIsFetching({ queryKey: KEY }) > 0;
  const [url, setUrl] = useState(vision.source === 'admin' ? vision.url ?? '' : '');
  const [key, setKey] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Not configured; configured but not asked this time (only a GET with the engine ready asks); or what it said.
  const health = !vision.configured ? 'none' : vision.health ?? 'unknown';
  const state = health === 'started' ? tr('Started')
    : health === 'idle' ? tr('Idle')
    : health === 'down' ? tr('Down')
    : health === 'rejected' ? tr('Key rejected')
    : health === 'unknown' ? tr('Not checked')
    : tr('Not set up');
  const tone = health === 'started' || health === 'idle' ? 'text-emerald-300'
    : health === 'none' || health === 'unknown' ? 'text-fog-400' : 'text-red-300';

  const refused = (code: string | null) =>
    code === 'bad_vision_url' ? tr('Enter an http or https address, with no name, password or query in it.')
    : code === 'bad_vision_key' ? tr('The key can’t contain spaces.')
    : code === 'reenter_vision_key' ? tr('A new address needs the key typed again.')
    : tr('Could not save');

  const save = async (body: { url: string; key?: string }) => {
    setSaving(true);
    setError(null);
    try {
      qc.setQueryData(KEY, await api<TranslateEngine>('/api/admin/translate', { method: 'PUT', json: { vision: body } }));
      setKey('');
      // A save doesn't ask the helper; the GET does, with the new settings.
      void qc.refetchQueries({ queryKey: KEY });
    } catch (e) {
      setError(refused(refusalCode(e)));
    } finally { setSaving(false); }
  };

  return (
    <div data-translate-vision className="mt-3 border-t border-white/5 pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-fog-100">{tr('Page-vision helper')}</p>
        <span role="status" aria-live="polite" data-vision-health={health} className={`text-[11px] ${tone}`}>{state}</span>
      </div>
      <p className="mt-0.5 max-w-prose text-[11px] leading-relaxed text-fog-500">
        {tr('Reads Japanese, Chinese, Korean and English pages on another computer with a GPU. Pages wait while it is down.')}
      </p>
      {vision.source === 'env' && vision.url && (
        <p data-vision-source="env" className="mt-1 text-[11px] text-fog-400">
          {tr('From the container’s settings: {url}', { url: vision.url })}
        </p>
      )}
      {vision.problem && (
        <p role="alert" className="mt-1 font-mono text-[10px] text-red-300/80">{vision.problem}</p>
      )}
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <label className="block">
          <span className="mb-1 block text-xs font-semibold text-fog-400">{tr('Helper address')}</span>
          <input data-vision-url value={url} onChange={(e) => setUrl(e.target.value)} type="url" inputMode="url"
            autoComplete="off" autoCapitalize="none" spellCheck={false} placeholder="http://…" className="field" dir="ltr" />
        </label>
        <label className="block">
          <span className="mb-1 block text-xs font-semibold text-fog-400">
            {tr('Helper key')}{' '}
            <span data-vision-key-set={vision.keySet ? 'true' : 'false'} className="font-normal text-fog-500">
              {vision.keySet ? tr('set') : tr('not set')}
            </span>
          </span>
          <input data-vision-key value={key} onChange={(e) => setKey(e.target.value)} type="password"
            autoComplete="new-password" autoCapitalize="none" spellCheck={false} className="field" dir="ltr" />
        </label>
      </div>
      {error && <p role="alert" className="mt-1 text-[11px] text-red-300">{error}</p>}
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <button type="button" disabled={saving} onClick={() => void save(visionSaveBody(url, key))}
          className="btn-accent px-3 py-1.5 text-xs disabled:opacity-50">
          {tr('Save')}
        </button>
        {vision.source === 'admin' && (
          <button type="button" disabled={saving} onClick={() => { setUrl(''); void save(visionSaveBody('', '')); }}
            className="text-[11px] text-fog-500 underline-offset-2 hover:text-fog-300 hover:underline disabled:opacity-50">
            {tr('Use the container’s settings')}
          </button>
        )}
        {vision.configured && (
          <button type="button" disabled={checking} onClick={() => void qc.refetchQueries({ queryKey: KEY })}
            className="text-[11px] text-fog-500 underline-offset-2 hover:text-fog-300 hover:underline disabled:opacity-50">
            {tr('Check helper')}
          </button>
        )}
      </div>
    </div>
  );
}
