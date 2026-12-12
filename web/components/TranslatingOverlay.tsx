'use client';

import { t as tr } from '@/lib/i18n';

/** A page being translated: a light sweeps down it and a small pen draws a line in a pill at the top right. Put it
 *  inside the page's positioned box. It is always mounted and fades with opacity, so it can fade out when `show` turns
 *  false, and it never takes a tap. Motion is cut under reduced motion in app/globals.css. */
export function TranslatingOverlay({ show }: { show: boolean }) {
  return (
    <div
      data-translating-page
      aria-hidden={!show}
      className="pointer-events-none"
      style={{ position: 'absolute', inset: 0, overflow: 'hidden', opacity: show ? 1 : 0, transition: 'opacity 0.4s ease' }}
    >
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
          animation: 'tl-sweep 3.2s linear infinite',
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
            style={{ animation: 'tl-ink 2.6s ease-in-out infinite' }}
          />
          <g className="tl-pen" style={{ animation: 'tl-pen 2.6s ease-in-out infinite', transformBox: 'fill-box' }}>
            <path d="M2 14 L4 9 L12 1 L15 4 L7 12 Z" fill="#fff" fillOpacity={0.92} transform="scale(0.9)" />
          </g>
        </svg>
      </div>
    </div>
  );
}
