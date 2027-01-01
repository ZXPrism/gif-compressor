import type { Translator } from '../i18n';
import type { CompressionResult, GifScanInfo, PredictedSpec, QualityPriority } from '../types/gif';
import { frames, icon } from './graphics';
import { SLIDER_STEPS } from './size-slider';

export const KB = 1024;
export const MB = KB * KB;
export const modes: readonly QualityPriority[] = ['auto', 'sharp', 'smooth'];

export function formatBytes(bytes: number): string {
  if (bytes >= MB) return `${(bytes / MB).toFixed(2)} MB`;
  if (bytes >= KB) return `${(bytes / KB).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function renderImport(t: Translator): string {
  const shortcut = /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘ O' : 'Ctrl O';
  return `<section class="welcome" data-dropzone>
    <button type="button" class="file-illustration" data-art aria-label="${t('drop.choose')}" tabindex="-1">${frames}</button>
    <h1>${t('drop.heading')}</h1>
    <button type="button" data-pick-btn class="primary choose" aria-keyshortcuts="Control+o Meta+o">
      ${icon('upload')}${t('drop.choose')}<kbd>${shortcut}</kbd>
    </button>
    <button type="button" data-sample class="link sample">${icon('play')}${t('drop.sample')}</button>
  </section>`;
}

export function renderBench(t: Translator, sourceUrl: string, scan: GifScanInfo): string {
  return `<section class="bench">
    <div class="viewer">
      <div class="file-head">
        ${icon('file')}<strong data-filename></strong>
        <button class="link" data-pick-btn aria-keyshortcuts="Control+o Meta+o">${icon('swap')}${t('workspace.openAnother')}</button>
      </div>
      <div class="viewport" style="--ratio: ${scan.width / scan.height}">
        <img class="preview original" src="${sourceUrl}" alt="${t('workspace.altOriginal')}">
        <img class="preview output" hidden alt="${t('workspace.altCompressed')}">
        <button class="round expand" data-expand aria-label="${t('workspace.expand')}" title="${t('workspace.expand')}">${icon('expand')}</button>
      </div>
      <div class="viewer-foot">
        <div class="switch compare" role="group" aria-label="${t('workspace.compare')}" hidden>
          <button data-show="original">${t('workspace.original')}</button>
          <button data-show="output">${t('workspace.compressed')}</button>
        </div>
        <span data-original-label>${t('workspace.original')}</span>
        <span class="image-info"><span data-image-size></span><span data-image-specs></span></span>
      </div>
    </div>
    <div class="controls">
      <div class="setting">
        <label class="heading" for="size">${t('workspace.targetMaxSize')}</label>
        <div class="amount">
          <div class="number"><span data-measure aria-hidden="true"></span><input id="size" data-size-input inputmode="decimal" autocomplete="off" spellcheck="false" maxlength="10" type="text" /></div>
          <label class="unit"><span data-unit></span>${icon('down')}
            <select data-unit-select aria-label="${t('workspace.unit')}"><option>MB</option><option>KB</option></select>
          </label>
        </div>
        <div class="ruler">
          <div class="ticks" aria-hidden="true">${Array.from({ length: 65 }, (_, i) => `<i style="--tick:${i / 64}"></i>`).join('')}</div>
          <div class="rail"><span class="thumb"></span></div>
          <input data-size-slider type="range" min="0" max="${SLIDER_STEPS}" step="1" aria-label="${t('workspace.targetSliderAria')}"/>
        </div>
        <div class="bounds"><span data-min></span><span data-max></span></div>
      </div>
      <div class="priorities">
        <h2 class="heading">${t('workspace.preset')}</h2>
        <div class="switch presets" role="group" aria-label="${t('workspace.preset')}">
          ${modes.map((mode) => `<button data-mode="${mode}">${icon(mode)}${t(`workspace.preset.${mode}`)}</button>`).join('')}
        </div>
      </div>
      <div class="metrics">
        <div class="metric-head">
          <h2 class="heading" data-metric-title></h2>
          <span class="saving" data-savings aria-live="polite"></span>
        </div>
        ${metric('resolution', `${scan.width} × ${scan.height}`, t)}
        ${metric('fps', `${scan.avgFps} fps`, t)}
        ${metric('colors', String(scan.frames.reduce((n, f) => Math.max(n, f.lctSize), scan.gctSize) || 256), t)}
      </div>
      <button class="primary action" data-action aria-live="polite"></button>
    </div>
  </section>`;
}

function metric(id: 'resolution' | 'colors' | 'fps', value: string, t: Translator): string {
  return `<div class="metric">
    <span>${icon(id)}${t(`workspace.metric.${id}`)}</span>
    <span>${value}</span>${icon('arrow')}<strong data-value="${id}"></strong>
  </div>`;
}

export function metricValues(spec: CompressionResult | PredictedSpec): Record<string, string> {
  return {
    resolution: `${spec.outWidth} × ${spec.outHeight}`,
    fps: `${spec.outFps} fps`,
    colors: String('params' in spec ? spec.params.tableSize : spec.colors),
  };
}
