import { type CompatibilityViewModel, runCompatibilityCheck } from '../engine/compatibility';
import type { GifCompressorEngine, ProgressEvent } from '../engine/compressor';
import {
  createTranslator,
  isLocaleId,
  type LocaleId,
  type MessageKey,
  type Translator,
} from '../i18n';
import type { CompressionResult, GifScanInfo, ProbeReport, QualityPriority } from '../types/gif';
import { renderCompatibilityView } from './compatibility-view';
import { renderLanguageView } from './language-view';
import {
  bytesToLogFraction,
  bytesToSliderPosition,
  SLIDER_STEPS,
  sliderPositionToBytes,
} from './size-slider';

interface EstimateMetricBar {
  readonly id: 'size' | 'resolution' | 'fps' | 'colors';
  readonly label: string;
  readonly valueText: string;
  readonly keepPct: number;
  readonly deltaText: string;
  readonly tone: 'saving' | 'tradeoff' | 'unchanged';
}

const PROGRESS_PHASE_KEYS: Readonly<Record<ProgressEvent['phase'], MessageKey>> = {
  scan: 'progress.scan',
  decode: 'progress.decode',
  probe: 'progress.probe',
  compress: 'progress.compress',
  'overshoot-fix': 'progress.overshootFix',
  mux: 'progress.mux',
};

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${bytes} B`;
}

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export class GifCompressorApp {
  private readonly root: HTMLElement;
  private screen: 'language' | 'compatibility' | 'workspace' = 'language';
  private locale: LocaleId = 'zh-CN';
  private t: Translator = createTranslator('zh-CN');
  private compatModel: CompatibilityViewModel = {
    overallStatus: 'checking',
    checkpoints: [],
  };
  private engine: GifCompressorEngine | null = null;
  private engineError: string | null = null;

  private fileName = '';
  private originalUrl: string | null = null;
  private outputUrl: string | null = null;

  private scan: GifScanInfo | null = null;
  private probe: ProbeReport | null = null;
  private result: CompressionResult | null = null;

  private targetBytes = 5 * 1024 * 1024;
  private priority: QualityPriority = 'auto';
  private resultCurrent = false;
  private busyMessage: string | null = null;
  private progressFraction = 0;

  public constructor(root: HTMLElement) {
    this.root = root;
    this.render();
  }

  private selectLocale(locale: LocaleId): void {
    this.locale = locale;
    this.t = createTranslator(locale);
    document.documentElement.lang = locale;
    document.title = this.t('app.title');
    void this.runStartupCheck();
  }

  private async runStartupCheck(): Promise<void> {
    this.engine?.dispose();
    this.engine = null;
    this.engineError = null;
    this.screen = 'compatibility';

    const result = await runCompatibilityCheck('./codec.wasm', (model) => {
      this.compatModel = model;
      if (this.screen === 'compatibility') {
        this.render();
      }
    });

    this.compatModel = {
      overallStatus: result.overallStatus,
      checkpoints: result.checkpoints,
    };
    this.engine = result.engine;
    this.render();
  }

  private async loadGifBytes(fileName: string, bytes: Uint8Array): Promise<void> {
    if (!this.engine) {
      return;
    }

    if (this.originalUrl) {
      URL.revokeObjectURL(this.originalUrl);
    }
    if (this.outputUrl) {
      URL.revokeObjectURL(this.outputUrl);
      this.outputUrl = null;
    }

    this.fileName = fileName;
    this.originalUrl = URL.createObjectURL(
      new Blob(
        [bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer],
        {
          type: 'image/gif',
        },
      ),
    );
    this.result = null;
    this.resultCurrent = false;
    this.busyMessage = this.t('progress.analyzing');
    this.progressFraction = 0.08;
    this.render();

    try {
      const { scan, probe } = await this.engine.loadAndProbe(
        bytes,
        this.priority,
        (ev: ProgressEvent) => {
          this.busyMessage = this.t(PROGRESS_PHASE_KEYS[ev.phase]);
          this.progressFraction = ev.fraction;
          this.updateProgressDom();
        },
      );
      this.scan = scan;
      this.probe = probe;
      // Default target: 10MB if input > 12MB, else 50% of input (clamped to achievable floor)
      const defaultTarget =
        scan.fileBytes > 12 * 1024 * 1024 ? 10 * 1024 * 1024 : Math.round(scan.fileBytes * 0.5);
      this.targetBytes = this.clampTargetBytes(defaultTarget);
      this.busyMessage = null;
      this.engineError = null;
    } catch (err: unknown) {
      this.busyMessage = null;
      this.engineError = err instanceof Error ? err.message : String(err);
      this.scan = null;
      this.probe = null;
    }

    this.render();
  }

  private clampTargetBytes(desired: number): number {
    if (!this.scan) {
      return Math.max(10_240, desired);
    }
    const maxAllowed = Math.max(10_240, Math.round(this.scan.fileBytes * 0.98));
    const minFloor = Math.max(
      10_240,
      Math.min(maxAllowed, Math.round((this.probe?.minEstimatedBytes ?? 20_480) * 0.7)),
    );
    return Math.max(minFloor, Math.min(maxAllowed, Math.round(desired)));
  }

  private async runCompression(): Promise<void> {
    if (!this.engine || !this.scan || this.busyMessage) {
      return;
    }

    this.busyMessage = this.t('progress.compressing');
    this.progressFraction = 0.05;
    this.render();

    try {
      const res = await this.engine.compressToTarget(
        this.targetBytes,
        this.priority,
        (ev: ProgressEvent) => {
          this.busyMessage = this.t(PROGRESS_PHASE_KEYS[ev.phase]);
          this.progressFraction = ev.fraction;
          this.updateProgressDom();
        },
      );

      if (this.outputUrl) {
        URL.revokeObjectURL(this.outputUrl);
      }
      this.outputUrl = URL.createObjectURL(res.blob);
      this.result = res;
      this.resultCurrent = true;
      this.busyMessage = null;
      this.engineError = null;
    } catch (err: unknown) {
      this.busyMessage = null;
      this.engineError = err instanceof Error ? err.message : String(err);
    }

    this.render();
  }

  private async handlePriorityChange(next: QualityPriority): Promise<void> {
    if (next === this.priority || !this.engine || !this.scan) {
      return;
    }
    this.priority = next;
    this.resultCurrent = false;
    await this.engine.ensurePriorityCurve(next);
    this.updateLivePredictionDom();
    this.syncActionFocusDom();
  }

  private handleDownload(): void {
    if (!this.outputUrl || !this.result) {
      return;
    }
    const baseName = this.fileName.replace(/\.gif$/i, '') || 'compressed';
    const mbTag = (this.result.outputBytes / (1024 * 1024)).toFixed(1);
    const a = document.createElement('a');
    a.href = this.outputUrl;
    a.download = `${baseName}-${mbTag}mb.gif`;
    a.click();
  }

  private resetFile(): void {
    if (this.originalUrl) {
      URL.revokeObjectURL(this.originalUrl);
      this.originalUrl = null;
    }
    if (this.outputUrl) {
      URL.revokeObjectURL(this.outputUrl);
      this.outputUrl = null;
    }
    this.scan = null;
    this.probe = null;
    this.result = null;
    this.resultCurrent = false;
    this.fileName = '';
    this.engineError = null;
    this.render();
  }

  private updateProgressDom(): void {
    const pct = Math.max(0, Math.min(100, Math.round(this.progressFraction * 100)));
    const fill = this.root.querySelector<HTMLElement>('[data-progress-fill]');
    const label = this.root.querySelector<HTMLElement>('[data-progress-label]');
    const pctEl = this.root.querySelector<HTMLElement>('[data-progress-pct]');
    if (fill) {
      fill.style.width = `${pct}%`;
    }
    if (label && this.busyMessage) {
      label.textContent = this.busyMessage;
    }
    if (pctEl) {
      pctEl.textContent = `${pct}%`;
    }
  }

  private renderProgressHtml(extraClass = ''): string {
    if (!this.busyMessage) {
      return '';
    }
    const pct = Math.max(0, Math.min(100, Math.round(this.progressFraction * 100)));
    const cls = extraClass ? `progress-wrap ${extraClass}` : 'progress-wrap';
    return `
      <div class="${cls}" role="status" aria-live="polite">
        <div class="progress-head">
          <span class="progress-status">
            <span class="progress-spinner" aria-hidden="true"></span>
            <span class="progress-label" data-progress-label>${escapeHtml(this.busyMessage)}</span>
          </span>
          <span class="progress-pct" data-progress-pct>${pct}%</span>
        </div>
        <div class="progress-bar">
          <div class="progress-fill" data-progress-fill style="width: ${pct}%"></div>
        </div>
      </div>
    `;
  }

  private getOriginalColorCount(scan: GifScanInfo): number {
    let maxColors = scan.gctSize;
    for (const f of scan.frames) {
      if (f.lctSize > maxColors) {
        maxColors = f.lctSize;
      }
    }
    return Math.max(2, maxColors || 256);
  }

  private getSliderBounds(scan: GifScanInfo): { minBytes: number; maxBytes: number } {
    const minBytes = this.clampTargetBytes(0);
    const maxBytes = Math.max(minBytes + 1024, Math.round(scan.fileBytes * 0.98));
    return { minBytes, maxBytes };
  }

  private buildEstimateBars(scan: GifScanInfo): readonly EstimateMetricBar[] {
    const pred = this.engine?.predictForTarget(this.targetBytes, this.priority) ?? null;
    const unchangedText = this.t('workspace.unchanged');

    const sizeKeepPct = Math.max(
      0,
      Math.min(100, Math.round((this.targetBytes / Math.max(1, scan.fileBytes)) * 100)),
    );
    const sizeDeltaBytes = Math.max(0, scan.fileBytes - this.targetBytes);
    const sizeDropPct = Math.max(0, 100 - sizeKeepPct);

    const bars: EstimateMetricBar[] = [
      {
        id: 'size',
        label: this.t('workspace.metric.size'),
        valueText: `${formatBytes(scan.fileBytes)} → ${formatBytes(this.targetBytes)}`,
        keepPct: sizeKeepPct,
        deltaText:
          sizeDropPct > 0 ? `−${sizeDropPct}% (−${formatBytes(sizeDeltaBytes)})` : unchangedText,
        tone: sizeDropPct > 0 ? 'saving' : 'unchanged',
      },
    ];

    if (!pred) {
      return bars;
    }

    const resUnchanged = pred.outWidth === scan.width && pred.outHeight === scan.height;
    const resKeepPct = resUnchanged
      ? 100
      : Math.max(1, Math.min(100, Math.round((pred.outWidth / Math.max(1, scan.width)) * 100)));
    const resDropPct = Math.max(0, 100 - resKeepPct);
    bars.push({
      id: 'resolution',
      label: this.t('workspace.metric.resolution'),
      valueText: `${scan.width}×${scan.height} → ${pred.outWidth}×${pred.outHeight}`,
      keepPct: resKeepPct,
      deltaText: resUnchanged ? unchangedText : `−${resDropPct}%`,
      tone: resUnchanged ? 'unchanged' : 'tradeoff',
    });

    const origFps = Math.max(0.1, scan.avgFps);
    const fpsDelta = Math.max(0, Math.round((origFps - pred.outFps) * 10) / 10);
    const fpsUnchanged = fpsDelta < 0.1;
    const fpsKeepPct = fpsUnchanged
      ? 100
      : Math.max(1, Math.min(100, Math.round((pred.outFps / origFps) * 100)));
    const fpsDropPct = Math.max(0, 100 - fpsKeepPct);
    bars.push({
      id: 'fps',
      label: this.t('workspace.metric.fps'),
      valueText: `${scan.avgFps} → ${pred.outFps} fps`,
      keepPct: fpsKeepPct,
      deltaText: fpsUnchanged ? unchangedText : `−${fpsDropPct}% (−${fpsDelta.toFixed(1)} fps)`,
      tone: fpsUnchanged ? 'unchanged' : 'tradeoff',
    });

    const origColors = this.getOriginalColorCount(scan);
    const outColors = pred.params.tableSize;
    const colorDelta = Math.max(0, origColors - outColors);
    const colorUnchanged = colorDelta === 0;
    const colorKeepPct = colorUnchanged
      ? 100
      : Math.max(1, Math.min(100, Math.round((outColors / origColors) * 100)));
    const colorDropPct = Math.max(0, 100 - colorKeepPct);
    bars.push({
      id: 'colors',
      label: this.t('workspace.metric.colors'),
      valueText: `${origColors} → ${outColors}`,
      keepPct: colorKeepPct,
      deltaText: colorUnchanged ? unchangedText : `−${colorDropPct}% (−${colorDelta})`,
      tone: colorUnchanged ? 'unchanged' : 'tradeoff',
    });

    return bars;
  }

  private renderEstimateBarsHtml(bars: readonly EstimateMetricBar[]): string {
    const itemsHtml = bars
      .map(
        (bar) => `
          <div class="est-row est-tone-${bar.tone}" data-est-row="${bar.id}">
            <div class="est-row-head">
              <span class="est-label">${escapeHtml(bar.label)}</span>
              <span class="est-value" data-est-value="${bar.id}">${escapeHtml(bar.valueText)}</span>
            </div>
            <div class="est-bar-track" role="meter" aria-label="${escapeHtml(bar.label)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${bar.keepPct}" data-est-track="${bar.id}">
              <div class="est-bar-fills">
                <div class="est-bar-keep" data-est-keep="${bar.id}" style="width: ${bar.keepPct}%"></div>
              </div>
              <div class="est-bar-overlay">
                <span class="est-bar-delta" data-est-delta="${bar.id}">${escapeHtml(bar.deltaText)}</span>
              </div>
            </div>
          </div>
        `,
      )
      .join('');

    return `
      <div class="estimate-section">
        <div class="estimate-card">
          <div class="estimate-card-head">
            <span class="section-heading">${escapeHtml(this.t('workspace.estimatedOutput'))}</span>
          </div>
          <div class="estimate-bars">${itemsHtml}</div>
        </div>
      </div>
    `;
  }

  private updateLivePredictionDom(): void {
    if (!this.engine || !this.scan) {
      return;
    }
    const bars = this.buildEstimateBars(this.scan);
    for (const bar of bars) {
      const rowEl = this.root.querySelector<HTMLElement>(`[data-est-row="${bar.id}"]`);
      if (rowEl) {
        rowEl.className = `est-row est-tone-${bar.tone}`;
      }
      const valEl = this.root.querySelector<HTMLElement>(`[data-est-value="${bar.id}"]`);
      if (valEl) {
        valEl.textContent = bar.valueText;
      }
      const trackEl = this.root.querySelector<HTMLElement>(`[data-est-track="${bar.id}"]`);
      if (trackEl) {
        trackEl.setAttribute('aria-valuenow', String(bar.keepPct));
      }
      const keepEl = this.root.querySelector<HTMLElement>(`[data-est-keep="${bar.id}"]`);
      if (keepEl) {
        keepEl.style.width = `${bar.keepPct}%`;
      }
      const deltaEl = this.root.querySelector<HTMLElement>(`[data-est-delta="${bar.id}"]`);
      if (deltaEl) {
        deltaEl.textContent = bar.deltaText;
      }
    }
  }

  private syncActionFocusDom(): void {
    const compressBtn = this.root.querySelector<HTMLButtonElement>('[data-compress-btn]');
    const downloadBtn = this.root.querySelector<HTMLButtonElement>('[data-download-btn]');
    if (compressBtn) {
      compressBtn.className = this.resultCurrent ? 'btn' : 'btn btn-primary';
    }
    if (downloadBtn) {
      downloadBtn.className = this.resultCurrent ? 'btn btn-primary' : 'btn';
    }
  }

  private render(): void {
    if (this.screen === 'language') {
      this.root.innerHTML = `<main class="shell">${renderLanguageView(this.t)}</main>`;
      this.bindLanguageEvents();
      return;
    }

    if (this.screen === 'compatibility') {
      this.root.innerHTML = `<main class="shell">${renderCompatibilityView(this.compatModel, this.t)}</main>`;
      this.bindCompatibilityEvents();
      return;
    }

    const scan = this.scan;
    const errorHtml = this.engineError
      ? `<div class="banner-error">${escapeHtml(this.engineError)}</div>`
      : '';

    const shellClass = scan ? 'workbench workbench-loaded' : 'workbench workbench-empty';
    const bodyHtml = scan ? this.renderWorkbenchBody(scan) : this.renderDropzone();

    this.root.innerHTML = `
      <main class="page-center" data-locale="${escapeHtml(this.locale)}">
        <div class="${shellClass}">
          ${errorHtml}
          ${bodyHtml}
        </div>
      </main>
    `;

    this.bindEvents();
  }

  private renderDropzone(): string {
    const disabled = !this.engine || this.busyMessage !== null;
    const progressHtml = this.renderProgressHtml('dropzone-progress');

    return `
      <section class="drop-stage">
        <div class="dropzone" data-dropzone>
          <input type="file" accept="image/gif,.gif" class="hidden" data-file-input />
          <div class="dropzone-glyph" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 16V4" />
              <path d="M7 9l5-5 5 5" />
              <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
            </svg>
          </div>
          <h2>${escapeHtml(this.t('drop.heading'))}</h2>
          <div class="dropzone-or" aria-hidden="true"><span>${escapeHtml(this.t('drop.or'))}</span></div>
          <button type="button" class="btn btn-primary" data-pick-btn ${disabled ? 'disabled' : ''}>
            ${escapeHtml(this.t('drop.choose'))}
          </button>
          ${progressHtml}
        </div>
      </section>
    `;
  }

  private renderPreviewStage(scan: GifScanInfo): string {
    const res = this.result;

    if (!res || !this.outputUrl) {
      return `
        <div class="preview-block preview-block-single">
          <div class="preview-meta-row">
            <span class="preview-name">${escapeHtml(this.t('workspace.original'))}</span>
            <span class="preview-specs">${formatBytes(scan.fileBytes)} · ${scan.width}×${scan.height} · ${scan.avgFps} fps</span>
          </div>
          <div class="preview-canvas">
            ${this.originalUrl ? `<img class="preview-img" src="${this.originalUrl}" alt="${escapeHtml(this.t('workspace.altOriginal'))}" />` : ''}
          </div>
        </div>
      `;
    }

    const downloadBtnClass = this.resultCurrent ? 'btn btn-primary' : 'btn';

    return `
      <div class="preview-stack">
        <div class="preview-block">
          <div class="preview-meta-row">
            <span class="preview-name">${escapeHtml(this.t('workspace.original'))}</span>
            <span class="preview-specs">${formatBytes(res.inputBytes)} · ${scan.width}×${scan.height} · ${scan.avgFps} fps</span>
          </div>
          <div class="preview-canvas preview-canvas-compact">
            ${this.originalUrl ? `<img class="preview-img preview-img-compact" src="${this.originalUrl}" alt="${escapeHtml(this.t('workspace.altOriginal'))}" />` : ''}
          </div>
        </div>

        <div class="preview-block preview-block-output">
          <div class="preview-meta-row">
            <span class="preview-name">${escapeHtml(this.t('workspace.compressed'))}</span>
            <span class="preview-specs">${formatBytes(res.outputBytes)} · ${res.outWidth}×${res.outHeight} · ${res.outFps} fps</span>
          </div>
          <div class="preview-canvas preview-canvas-compact">
            <img class="preview-img preview-img-compact" src="${this.outputUrl}" alt="${escapeHtml(this.t('workspace.altCompressed'))}" />
          </div>
        </div>
      </div>
      <div class="preview-footer">
        <span class="size-jump">${formatBytes(res.inputBytes)} → <strong>${formatBytes(res.outputBytes)}</strong></span>
        <button type="button" class="${downloadBtnClass}" data-download-btn>
          ${escapeHtml(this.t('workspace.download'))}
        </button>
      </div>
    `;
  }

  private renderWorkbenchBody(scan: GifScanInfo): string {
    const { minBytes, maxBytes } = this.getSliderBounds(scan);
    const useMbUnit = scan.fileBytes >= 2 * 1024 * 1024;
    const displayValue = useMbUnit
      ? (this.targetBytes / (1024 * 1024)).toFixed(2)
      : Math.round(this.targetBytes / 1024).toString();
    const unitLabel = useMbUnit ? 'MB' : 'KB';
    const sliderFrac = bytesToLogFraction(this.targetBytes, minBytes, maxBytes);
    const sliderPos = bytesToSliderPosition(this.targetBytes, minBytes, maxBytes);
    const estimateBarsHtml = this.renderEstimateBarsHtml(this.buildEstimateBars(scan));
    const progressHtml = this.renderProgressHtml();

    return `
      <div class="workbench-columns">
        <section class="controls-col">
          <div class="target-block">
            <div class="target-row">
              <span class="field-label">${escapeHtml(this.t('workspace.targetMaxSize'))}</span>
              <label class="size-input-group">
                <input
                  type="number"
                  class="size-input"
                  data-size-input
                  step="${useMbUnit ? '0.1' : '10'}"
                  min="${useMbUnit ? (minBytes / (1024 * 1024)).toFixed(2) : Math.round(minBytes / 1024)}"
                  max="${useMbUnit ? (maxBytes / (1024 * 1024)).toFixed(2) : Math.round(maxBytes / 1024)}"
                  value="${displayValue}"
                  ${this.busyMessage ? 'disabled' : ''}
                />
                <span class="size-unit">${unitLabel}</span>
              </label>
            </div>

            <div class="slider-wrap">
              <div class="slider-track" aria-hidden="true">
                <div class="slider-track-fill" data-slider-fill style="--slider-frac: ${sliderFrac.toFixed(6)}"></div>
              </div>
              <input
                type="range"
                class="slider"
                data-size-slider
                min="0"
                max="${SLIDER_STEPS}"
                step="1"
                value="${sliderPos}"
                aria-label="${escapeHtml(this.t('workspace.targetSliderAria'))}"
                ${this.busyMessage ? 'disabled' : ''}
              />
            </div>
            <div class="slider-range-labels">
              <span>${formatBytes(minBytes)}</span>
              <span>${formatBytes(maxBytes)}</span>
            </div>
          </div>

          ${estimateBarsHtml}

          <div class="controls-actions">
            <label class="preset-control">
              <span class="field-label">${escapeHtml(this.t('workspace.preset'))}</span>
              <select
                class="preset-select"
                data-priority-select
                ${this.busyMessage ? 'disabled' : ''}
              >
                <option value="auto" ${this.priority === 'auto' ? 'selected' : ''}>${escapeHtml(this.t('workspace.preset.auto'))}</option>
                <option value="sharp" ${this.priority === 'sharp' ? 'selected' : ''}>${escapeHtml(this.t('workspace.preset.sharp'))}</option>
                <option value="smooth" ${this.priority === 'smooth' ? 'selected' : ''}>${escapeHtml(this.t('workspace.preset.smooth'))}</option>
              </select>
            </label>

            <div class="controls-action-buttons">
              <button type="button" class="btn" data-change-file ${this.busyMessage ? 'disabled' : ''}>
                ${escapeHtml(this.t('workspace.openAnother'))}
              </button>
              <button type="button" class="${this.resultCurrent ? 'btn' : 'btn btn-primary'}" data-compress-btn ${this.busyMessage ? 'disabled' : ''}>
                ${escapeHtml(this.t('workspace.compress'))}
              </button>
            </div>
          </div>
          ${progressHtml}
        </section>

        <section class="preview-col">
          ${this.renderPreviewStage(scan)}
        </section>
      </div>
    `;
  }

  private bindEvents(): void {
    const dropzone = this.root.querySelector<HTMLElement>('[data-dropzone]');
    const fileInput = this.root.querySelector<HTMLInputElement>('[data-file-input]');
    const pickBtn = this.root.querySelector<HTMLButtonElement>('[data-pick-btn]');

    const handleFile = (file: File | undefined): void => {
      if (!file) {
        return;
      }
      void file.arrayBuffer().then((buf) => this.loadGifBytes(file.name, new Uint8Array(buf)));
    };

    if (pickBtn && fileInput) {
      pickBtn.addEventListener('click', () => {
        if (this.engine && !this.busyMessage) {
          fileInput.click();
        }
      });
    }

    if (fileInput) {
      fileInput.addEventListener('change', () => {
        handleFile(fileInput.files?.[0]);
      });
    }

    if (dropzone) {
      dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragging');
      });
      dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragging');
      });
      dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragging');
        handleFile(e.dataTransfer?.files[0]);
      });
    }

    const changeFileBtn = this.root.querySelector<HTMLButtonElement>('[data-change-file]');
    changeFileBtn?.addEventListener('click', () => {
      this.resetFile();
    });

    const slider = this.root.querySelector<HTMLInputElement>('[data-size-slider]');
    const sliderFill = this.root.querySelector<HTMLElement>('[data-slider-fill]');
    const sizeInput = this.root.querySelector<HTMLInputElement>('[data-size-input]');
    const compressBtn = this.root.querySelector<HTMLButtonElement>('[data-compress-btn]');
    const scan = this.scan;
    const useMbUnit = (scan?.fileBytes ?? 0) >= 2 * 1024 * 1024;

    if (slider && scan) {
      const { minBytes, maxBytes } = this.getSliderBounds(scan);

      const syncTargetToDom = (nextBytes: number, sliderPos?: number): void => {
        this.targetBytes = this.clampTargetBytes(nextBytes);
        this.resultCurrent = false;
        const frac =
          sliderPos !== undefined
            ? sliderPos / SLIDER_STEPS
            : bytesToLogFraction(this.targetBytes, minBytes, maxBytes);
        if (sliderPos === undefined) {
          slider.value = String(bytesToSliderPosition(this.targetBytes, minBytes, maxBytes));
        }
        if (sliderFill) {
          sliderFill.style.setProperty('--slider-frac', frac.toFixed(6));
        }
        if (sizeInput) {
          sizeInput.value = useMbUnit
            ? (this.targetBytes / (1024 * 1024)).toFixed(2)
            : Math.round(this.targetBytes / 1024).toString();
        }
        this.updateLivePredictionDom();
        this.syncActionFocusDom();
      };

      slider.addEventListener('input', () => {
        const pos = Number(slider.value);
        const nextBytes = sliderPositionToBytes(pos, minBytes, maxBytes);
        syncTargetToDom(nextBytes, pos);
      });

      sizeInput?.addEventListener('change', () => {
        const raw = Number(sizeInput.value);
        if (Number.isFinite(raw) && raw > 0) {
          const bytes = useMbUnit ? raw * 1024 * 1024 : raw * 1024;
          syncTargetToDom(bytes);
        }
      });
    }

    const prioritySelect = this.root.querySelector<HTMLSelectElement>('[data-priority-select]');
    prioritySelect?.addEventListener('change', () => {
      const next = prioritySelect.value;
      if (next === 'auto' || next === 'sharp' || next === 'smooth') {
        void this.handlePriorityChange(next);
      }
    });

    compressBtn?.addEventListener('click', () => {
      void this.runCompression();
    });

    const downloadBtn = this.root.querySelector<HTMLButtonElement>('[data-download-btn]');
    downloadBtn?.addEventListener('click', () => {
      this.handleDownload();
    });
  }

  private bindLanguageEvents(): void {
    const buttons = this.root.querySelectorAll<HTMLButtonElement>('[data-select-locale]');
    for (const btn of buttons) {
      btn.addEventListener('click', () => {
        const id = btn.dataset['selectLocale'];
        if (id && isLocaleId(id)) {
          this.selectLocale(id);
        }
      });
    }
  }

  private bindCompatibilityEvents(): void {
    const continueBtn = this.root.querySelector<HTMLButtonElement>('[data-compat-continue]');
    continueBtn?.addEventListener('click', () => {
      if (this.compatModel.overallStatus === 'passed' && this.engine) {
        this.screen = 'workspace';
        this.render();
      }
    });
  }
}
