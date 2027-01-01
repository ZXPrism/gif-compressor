const paths = {
  globe:
    '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  moon: '<path d="M20.8 13.1A9 9 0 0 1 10.9 3.2a9 9 0 1 0 9.9 9.9Z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  upload: '<path d="M12 15V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  play: '<circle cx="12" cy="12" r="9"/><path d="m10 8.5 5.5 3.5-5.5 3.5z" stroke-width="1.2" fill="currentColor"/>',
  close: '<path d="M6 6l12 12M6 18 18 6"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  swap: '<path d="M3 8h17m-4-4 4 4-4 4m5 4H4m4-4-4 4 4 4"/>',
  expand: '<path d="M8.5 4H4v4.5M15.5 4H20v4.5M8.5 20H4v-4.5m11.5 4.5H20v-4.5"/>',
  file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9zm0 0v6h6"/><path d="m9.5 11 5 3-5 3z" fill="currentColor" stroke-width="1.1"/>',
  compress: '<path d="m7 3 5 5 5-5M7 21l5-5 5 5M3 12h18"/>',
  resolution: '<rect x="3" y="5" width="18" height="14" rx="2.5"/><path d="M7 11V9h3m7 4v2h-3"/>',
  fps: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  colors:
    '<circle cx="12" cy="8" r="5.3"/><circle cx="7.8" cy="15" r="5.3"/><circle cx="16.2" cy="15" r="5.3"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  auto: '<path d="M3 8h3m4 0h11M3 16h11m4 0h3"/><circle cx="8" cy="8" r="2.3"/><circle cx="16" cy="16" r="2.3"/>',
  sharp:
    '<path d="M8 4H6a2 2 0 0 0-2 2v2m12-4h2a2 2 0 0 1 2 2v2M4 16v2a2 2 0 0 0 2 2h2m8 0h2a2 2 0 0 0 2-2v-2"/><circle cx="12" cy="12" r="3.3"/>',
  smooth: '<path d="M3 7h4m-6 5h6m-4 5h4m4-12 11 7-11 7z"/>',
};

export function icon(name: keyof typeof paths): string {
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${paths[name]}</svg>`;
}

export const logo = `
  <svg class="logo" viewBox="0 0 36 36" aria-hidden="true">
    <path d="M3 23.2 16.6 16a3 3 0 0 1 2.8 0L33 23.2q2.3 1.25 0 2.6L19.4 33a3 3 0 0 1-2.8 0L3 25.8q-2.3-1.35 0-2.6Z" fill="currentColor"/>
    <path d="M3 16.5 16.6 9.3a3 3 0 0 1 2.8 0L33 16.5q2.3 1.25 0 2.6l-13.6 7.2a3 3 0 0 1-2.8 0L3 19.1q-2.3-1.35 0-2.6Z" fill="currentColor" stroke="var(--paper)" stroke-width="2"/>
    <path d="M3 9.6 16.6 2.4a3 3 0 0 1 2.8 0L33 9.6q2.3 1.25 0 2.6l-13.6 7.2a3 3 0 0 1-2.8 0L3 12.2q-2.3-1.35 0-2.6Z" fill="currentColor" stroke="var(--paper)" stroke-width="2"/>
  </svg>`;

export const frames = `
  <svg class="frames" aria-hidden="true" viewBox="0 0 124 92" fill="none">
    <rect class="frame-left" x="25" y="17" width="74" height="58" rx="9"/>
    <rect class="frame-right" x="25" y="17" width="74" height="58" rx="9"/>
    <g class="frame-front">
      <rect x="25" y="17" width="74" height="58" rx="9"/>
      <rect x="31" y="23" width="62" height="46" rx="5" fill="currentColor" fill-opacity=".09" stroke="none"/>
      <circle cx="47" cy="37" r="5" fill="currentColor" opacity=".6"/>
      <path d="M31 59 44 47Q47 44 50 47L72 69H36Q31 69 31 64Z" fill="currentColor" opacity=".28"/>
      <path d="M45 69 72 40Q75 37 78 40L93 56V64Q93 69 88 69Z" fill="currentColor" opacity=".55"/>
    </g>
  </svg>`;
