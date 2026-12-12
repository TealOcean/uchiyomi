'use client';

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { t as tr } from '@/lib/i18n';

/** A page being translated: a light sweeps down it and a small pen draws a line in a pill at the top right. Put it
 *  inside the page's positioned box. The layer is always mounted and fades with opacity, so it can fade out when `show`
 *  turns false, and it never takes a tap. The sweep and pill, whose animations never end, are mounted only while the
 *  sign shows and for its 0.4 s fade-out, so a page with no sign runs no animation. Motion is cut under reduced motion
 *  in app/globals.css.
 *
 *  The sign also stays while an image in the box still holds the original for a translated page that is loading
 *  (ReaderImg marks it `data-tl-wait`), so the sign and the original go together as the translation fades in. */
export function TranslatingOverlay({ show }: { show: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const [hold, setHold] = useState(false);
  // Read before paint, so a sign whose page is still loading its translation never starts to fade for a frame.
  useLayoutEffect(() => {
    const box = ref.current?.parentElement;
    const waits = () => !!box?.querySelector('img[data-tl-wait]');
    if (show || !box || !waits()) { setHold(false); return; }
    setHold(true);
    // The marker goes when the image takes the translated address, or the image goes: either ends the hold.
    const watch = new MutationObserver(() => { if (!waits()) setHold(false); });
    watch.observe(box, { subtree: true, childList: true, attributes: true, attributeFilter: ['data-tl-wait'] });
    return () => watch.disconnect();
  }, [show]);
  const on = show || hold;
  const [fading, setFading] = useState(false);
  useEffect(() => {
    if (on) { setFading(true); return; }
    const t = setTimeout(() => setFading(false), 400);
    return () => clearTimeout(t);
  }, [on]);
  const animate = on || fading;
  return (
    <div
      ref={ref}
      data-translating-page
      aria-hidden={!on}
      className="pointer-events-none"
      style={{ position: 'absolute', inset: 0, overflow: 'hidden', opacity: on ? 1 : 0, transition: 'opacity 0.4s ease' }}
    >
      {animate && (<>
        <div
          className="tl-sweep"
          aria-hidden
          style={{
            position: 'absolute',
            left: 0,
            right: 0,
            top: 0,
            height: '40%',
            background:
              'linear-gradient(to bottom, transparent, rgb(var(--accent) / 0.22) 80%, rgb(var(--accent) / 0.9) 98%, transparent)',
          }}
        />
        <div
          style={{
            position: 'absolute',
            top: 8,
            right: 8,
            width: 52,
            height: 26,
            borderRadius: 9999,
            background: 'rgba(13,13,18,.88)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          <svg
            role="img"
            aria-label={tr('Translating this page')}
            width="44"
            height="16"
            viewBox="0 0 44 16"
            fill="none"
            style={{ overflow: 'visible' }}
          >
            <path
              className="tl-ink"
              d="M3 12 C 9 4, 13 14, 19 8 S 31 6, 41 11"
              stroke="rgb(var(--accent))"
              strokeOpacity={0.85}
              strokeWidth={2}
              strokeLinecap="round"
              strokeDasharray={60}
            />
            <g className="tl-pen">
              <path d="M2 14 L4 9 L12 1 L15 4 L7 12 Z" fill="#fff" fillOpacity={0.92} transform="scale(0.9)" />
            </g>
          </svg>
        </div>
      </>)}
    </div>
  );
}
