import { type CompatibilityViewModel, runCompatibilityCheck } from '../engine/compatibility';
import type { GifCompressorEngine, ProgressEvent } from '../engine/compressor';
import type { CompressionResult, GifScanInfo, ProbeReport, QualityPriority } from '../types/gif';
import { renderCompatibilityView } from './compatibility-view';
import { generateSyntheticGif, SYNTHETIC_PRESETS } from './synthetic-gif';

interface PresetTarget {
  readonly label: string;
  readonly getBytes: (inputBytes: number) => number;
}

const TARGET_PRESETS: readonly PresetTarget[] = [
  { label: '1 MB', getBytes: () => 1 * 1024 * 1024 },
  { label: '2 MB', getBytes: () => 2 * 1024 * 1024 },
  { label: '5 MB', getBytes: () => 5 * 1024 * 1024 },
  { label: '8 MB', getBytes: () => 8 * 1024 * 1024 },
  { label: '10 MB', getBytes: () => 10 * 1024 * 1024 },
  { label: '50%', getBytes: (inBytes) => Math.round(inBytes * 0.5) },
  { label: '25%', getBytes: (inBytes) => Math.round(inBytes * 0.25) },
];

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${bytes} B`;
}

function formatMs(ms: number): string {
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${Math.round(ms)} ms`;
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
  private screen: 'compatibility' | 'workspace' = 'compatibility';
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
  private busyMessage: string | null = null;
  private progressFraction = 0;

  public constructor(root: HTMLElement) {
    this.root = root;
    this.render();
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
    this.busyMessage = 'Analyzing GIF…';
    this.progressFraction = 0.08;
    this.render();

    try {
      const { scan, probe } = await this.engine.loadAndProbe(
        bytes,
        this.priority,
        (ev: ProgressEvent) => {
          this.busyMessage = ev.detail;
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

    this.busyMessage = 'Compressing…';
    this.progressFraction = 0.05;
    this.render();

    try {
      const res = await this.engine.compressToTarget(
        this.targetBytes,
        this.priority,
        (ev: ProgressEvent) => {
          this.busyMessage = ev.detail;
          this.progressFraction = ev.fraction;
          this.updateProgressDom();
        },
      );

      if (this.outputUrl) {
        URL.revokeObjectURL(this.outputUrl);
      }
      this.outputUrl = URL.createObjectURL(res.blob);
      this.result = res;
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
    await this.engine.ensurePriorityCurve(next);
    this.render();
  }

  private async handleGenerateSample(kind: 'demo' | 'heavy'): Promise<void> {
    if (!this.engine || this.busyMessage) {
      return;
    }
    const preset = SYNTHETIC_PRESETS[kind];
    this.busyMessage = `Generating ${preset.width}×${preset.height} (${preset.frames} frames) test GIF…`;
    this.progressFraction = 0.25;
    this.render();

    try {
      const { fileName, bytes } = await generateSyntheticGif(this.engine, preset);
      await this.loadGifBytes(fileName, bytes);
    } catch (err: unknown) {
      this.busyMessage = null;
      this.engineError = err instanceof Error ? err.message : String(err);
      this.render();
    }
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
    this.fileName = '';
    this.engineError = null;
    this.render();
  }

  private updateProgressDom(): void {
    const fill = this.root.querySelector<HTMLElement>('[data-progress-fill]');
    const label = this.root.querySelector<HTMLElement>('[data-progress-label]');
    if (fill) {
      fill.style.width = `${Math.round(this.progressFraction * 100)}%`;
    }
    if (label && this.busyMessage) {
      label.textContent = this.busyMessage;
    }
  }

  private updateLivePredictionDom(): void {
    if (!this.engine || !this.scan) {
      return;
    }
    const pred = this.engine.predictForTarget(this.targetBytes, this.priority);
    const specsEl = this.root.querySelector<HTMLElement>('[data-prediction-specs]');
    if (specsEl && pred) {
      const reductionPct = Math.max(
        0,
        Math.round((1 - this.targetBytes / Math.max(1, this.scan.fileBytes)) * 100),
      );
      specsEl.textContent = `${pred.outWidth}×${pred.outHeight} · ${pred.outFps} fps · ${pred.params.tableSize} colors · −${reductionPct}%`;
    }
  }

  private render(): void {
    if (this.screen === 'compatibility') {
      this.root.innerHTML = `<main class="shell">${renderCompatibilityView(this.compatModel)}</main>`;
      this.bindCompatibilityEvents();
      return;
    }

    const runtimeDot = this.engine ? 'ready' : this.engineError ? 'error' : '';
    const runtimeText = this.engine
      ? `WebGPU · ${this.engine.workerCount} WASM workers`
      : this.engineError
        ? 'Runtime unavailable'
        : 'Warming WebGPU + WASM…';

    const errorHtml = this.engineError
      ? `<div class="banner-error">${escapeHtml(this.engineError)}</div>`
      : '';

    const mainBody = this.scan ? this.renderWorkspace() : this.renderDropzone();

    this.root.innerHTML = `
      <main class="shell">
        <header class="topbar">
          <div class="brand">
            <h1>GIF Squeeze</h1>
          </div>
          <div class="runtime-pill" title="${escapeHtml(this.engine?.gpuSummary.label ?? '')}">
            <span class="dot ${runtimeDot}"></span>
            <span>${escapeHtml(runtimeText)}</span>
          </div>
        </header>
        ${errorHtml}
        ${mainBody}
      </main>
    `;

    this.bindEvents();
  }

  private renderDropzone(): string {
    const disabled = !this.engine || this.busyMessage !== null;
    const progressHtml = this.busyMessage
      ? `
        <div class="progress-wrap" style="width: 100%; max-width: 420px;">
          <div class="progress-bar">
            <div class="progress-fill" data-progress-fill style="width: ${Math.round(this.progressFraction * 100)}%"></div>
          </div>
          <div class="progress-label" data-progress-label>${escapeHtml(this.busyMessage)}</div>
        </div>
      `
      : '';

    return `
      <section class="dropzone" data-dropzone>
        <input type="file" accept="image/gif,.gif" class="hidden" data-file-input />
        <h2>Drop a GIF here</h2>
        <p>Select or drop a .gif file to set a target size.</p>
        <div class="dropzone-actions">
          <button type="button" class="btn btn-primary" data-pick-btn ${disabled ? 'disabled' : ''}>
            Choose GIF
          </button>
          <button type="button" class="btn" data-sample-demo ${disabled ? 'disabled' : ''}>
            Test GIF (640p · 60f)
          </button>
          <button type="button" class="btn" data-sample-heavy ${disabled ? 'disabled' : ''}>
            Stress Test (800p · 180f)
          </button>
        </div>
        ${progressHtml}
      </section>
    `;
  }

  private renderWorkspace(): string {
    const scan = this.scan;
    if (!scan) {
      return '';
    }

    const pred = this.engine?.predictForTarget(this.targetBytes, this.priority) ?? null;
    const minBytes = this.clampTargetBytes(0);
    const maxBytes = Math.max(minBytes + 1024, Math.round(scan.fileBytes * 0.98));
    const useMbUnit = scan.fileBytes >= 2 * 1024 * 1024;
    const displayValue = useMbUnit
      ? (this.targetBytes / (1024 * 1024)).toFixed(2)
      : Math.round(this.targetBytes / 1024).toString();
    const unitLabel = useMbUnit ? 'MB' : 'KB';
    const reductionPct = Math.max(
      0,
      Math.round((1 - this.targetBytes / Math.max(1, scan.fileBytes)) * 100),
    );

    const presetsHtml = TARGET_PRESETS.map((p, idx) => {
      const val = p.getBytes(scan.fileBytes);
      const outOfRange = val >= scan.fileBytes * 0.98 || val < minBytes * 0.8;
      const isActive = Math.abs(val - this.targetBytes) / Math.max(1, this.targetBytes) < 0.03;
      return `<button type="button" class="chip ${isActive ? 'active' : ''}" data-preset-idx="${idx}" ${outOfRange || this.busyMessage ? 'disabled' : ''}>${escapeHtml(p.label)}</button>`;
    }).join('');

    const predictionSpecs = pred
      ? `${pred.outWidth}×${pred.outHeight} · ${pred.outFps} fps · ${pred.params.tableSize} colors · −${reductionPct}%`
      : 'Estimating…';

    const probeSpeedNote = this.probe
      ? `Analyzed in ${formatMs(this.probe.scanMs + this.probe.decodeMs + this.probe.paletteMs + this.probe.probeMs)}`
      : '';

    const progressHtml = this.busyMessage
      ? `
        <div class="progress-wrap">
          <div class="progress-bar">
            <div class="progress-fill" data-progress-fill style="width: ${Math.round(this.progressFraction * 100)}%"></div>
          </div>
          <div class="progress-label" data-progress-label>${escapeHtml(this.busyMessage)}</div>
        </div>
      `
      : '';

    const controlCard = `
      <section class="card">
        <div class="file-header">
          <div class="file-title">
            <span class="file-name">${escapeHtml(this.fileName)}</span>
            <span class="file-meta">${formatBytes(scan.fileBytes)} · ${scan.width}×${scan.height} · ${scan.frameCount} frames · ${scan.avgFps} fps · ${(scan.totalDurationMs / 1000).toFixed(1)}s</span>
          </div>
          <button type="button" class="btn btn-ghost" data-change-file ${this.busyMessage ? 'disabled' : ''}>
            Open another GIF
          </button>
        </div>

        <div class="control-grid">
          <div>
            <div class="target-row">
              <span class="label-strong">Target Maximum Size</span>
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

            <input
              type="range"
              class="slider"
              data-size-slider
              min="${minBytes}"
              max="${maxBytes}"
              step="1024"
              value="${this.targetBytes}"
              ${this.busyMessage ? 'disabled' : ''}
            />

            <div class="preset-row">${presetsHtml}</div>

            <div class="prediction-line">
              <span>Estimated output: <strong class="prediction-specs" data-prediction-specs>${escapeHtml(predictionSpecs)}</strong></span>
              <span style="font-family: var(--mono); font-size: 12px;">${escapeHtml(probeSpeedNote)}</span>
            </div>
          </div>

          <div class="bottom-controls">
            <div class="segmented" role="group" aria-label="Quality preference">
              <button type="button" class="seg-btn ${this.priority === 'auto' ? 'active' : ''}" data-priority="auto" ${this.busyMessage ? 'disabled' : ''}>Balanced</button>
              <button type="button" class="seg-btn ${this.priority === 'sharp' ? 'active' : ''}" data-priority="sharp" ${this.busyMessage ? 'disabled' : ''}>Keep Sharpness</button>
              <button type="button" class="seg-btn ${this.priority === 'smooth' ? 'active' : ''}" data-priority="smooth" ${this.busyMessage ? 'disabled' : ''}>Keep Motion</button>
            </div>

            <button type="button" class="btn btn-primary" data-compress-btn ${this.busyMessage ? 'disabled' : ''}>
              Compress to ≤ ${formatBytes(this.targetBytes)}
            </button>
          </div>
        </div>
        ${progressHtml}
      </section>
    `;

    const resultCard = this.result ? this.renderResultCard(this.result) : '';
    return controlCard + resultCard;
  }

  private renderResultCard(res: CompressionResult): string {
    const savedPct = Math.round((1 - res.outputBytes / Math.max(1, res.inputBytes)) * 100);
    const hitBadge = res.hitTarget
      ? `<span class="badge badge-success">≤ ${formatBytes(res.targetBytes)} target met</span>`
      : `<span class="badge badge-warn">Floor reached (${formatBytes(res.outputBytes)})</span>`;

    const t = res.timings;
    return `
      <section class="card">
        <div class="result-headline">
          <div class="result-stats">
            <span class="size-jump">${formatBytes(res.inputBytes)} → ${formatBytes(res.outputBytes)}</span>
            <span class="badge badge-success">${savedPct >= 0 ? `−${savedPct}%` : `+${Math.abs(savedPct)}%`}</span>
            ${hitBadge}
            <span class="badge badge-speed">${formatMs(t.totalMs)}</span>
          </div>
          <button type="button" class="btn btn-success" data-download-btn>
            Download GIF
          </button>
        </div>

        <div class="preview-grid">
          <div class="preview-pane">
            <div class="preview-pane-head">
              <span>Original</span>
              <span>${formatBytes(res.inputBytes)} · ${this.scan?.width ?? 0}×${this.scan?.height ?? 0}</span>
            </div>
            <div class="preview-stage">
              ${this.originalUrl ? `<img src="${this.originalUrl}" alt="Original GIF" />` : ''}
            </div>
          </div>

          <div class="preview-pane">
            <div class="preview-pane-head">
              <span>Compressed</span>
              <span>${formatBytes(res.outputBytes)} · ${res.outWidth}×${res.outHeight} · ${res.outFps} fps</span>
            </div>
            <div class="preview-stage">
              ${this.outputUrl ? `<img src="${this.outputUrl}" alt="Compressed GIF" />` : ''}
            </div>
          </div>
        </div>

        <details class="timing-details">
          <summary>Performance breakdown (${formatMs(t.totalMs)} compress · ${escapeHtml(this.engine?.gpuSummary.label ?? 'WebGPU')})</summary>
          <div class="timing-grid">
            <div class="timing-cell"><div class="k">Scan</div><div class="v">${formatMs(t.scanMs)}</div></div>
            <div class="timing-cell"><div class="k">Parallel Decode</div><div class="v">${formatMs(t.decodeMs)}</div></div>
            <div class="timing-cell"><div class="k">Curve Probe</div><div class="v">${formatMs(t.probeMs)}</div></div>
            <div class="timing-cell"><div class="k">WebGPU Pass</div><div class="v">${formatMs(t.gpuMs)}</div></div>
            <div class="timing-cell"><div class="k">WASM LZW Encode</div><div class="v">${formatMs(t.encodeMs)}</div></div>
            <div class="timing-cell"><div class="k">Overshoot Fix (${res.overshootFixes})</div><div class="v">${formatMs(t.overshootFixMs)}</div></div>
            <div class="timing-cell"><div class="k">Mux</div><div class="v">${formatMs(t.muxMs)}</div></div>
            <div class="timing-cell"><div class="k">Output Palette</div><div class="v">${res.colors} colors</div></div>
          </div>
        </details>
      </section>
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
      pickBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
      });
    }

    if (fileInput) {
      fileInput.addEventListener('change', () => {
        handleFile(fileInput.files?.[0]);
      });
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener('click', () => {
        if (this.engine && !this.busyMessage) {
          fileInput.click();
        }
      });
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

    const demoBtn = this.root.querySelector<HTMLButtonElement>('[data-sample-demo]');
    demoBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      void this.handleGenerateSample('demo');
    });

    const heavyBtn = this.root.querySelector<HTMLButtonElement>('[data-sample-heavy]');
    heavyBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      void this.handleGenerateSample('heavy');
    });

    const changeFileBtn = this.root.querySelector<HTMLButtonElement>('[data-change-file]');
    changeFileBtn?.addEventListener('click', () => {
      this.resetFile();
    });

    const slider = this.root.querySelector<HTMLInputElement>('[data-size-slider]');
    const sizeInput = this.root.querySelector<HTMLInputElement>('[data-size-input]');
    const compressBtn = this.root.querySelector<HTMLButtonElement>('[data-compress-btn]');
    const useMbUnit = (this.scan?.fileBytes ?? 0) >= 2 * 1024 * 1024;

    slider?.addEventListener('input', () => {
      this.targetBytes = this.clampTargetBytes(Number(slider.value));
      if (sizeInput) {
        sizeInput.value = useMbUnit
          ? (this.targetBytes / (1024 * 1024)).toFixed(2)
          : Math.round(this.targetBytes / 1024).toString();
      }
      if (compressBtn) {
        compressBtn.textContent = `Compress to ≤ ${formatBytes(this.targetBytes)}`;
      }
      this.updateLivePredictionDom();
    });

    sizeInput?.addEventListener('change', () => {
      const raw = Number(sizeInput.value);
      if (Number.isFinite(raw) && raw > 0) {
        const bytes = useMbUnit ? raw * 1024 * 1024 : raw * 1024;
        this.targetBytes = this.clampTargetBytes(bytes);
        this.render();
      }
    });

    const presetButtons = this.root.querySelectorAll<HTMLButtonElement>('[data-preset-idx]');
    for (const btn of presetButtons) {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset['presetIdx']);
        const preset = TARGET_PRESETS[idx];
        if (preset && this.scan) {
          this.targetBytes = this.clampTargetBytes(preset.getBytes(this.scan.fileBytes));
          this.render();
        }
      });
    }

    const priorityButtons = this.root.querySelectorAll<HTMLButtonElement>('[data-priority]');
    for (const btn of priorityButtons) {
      btn.addEventListener('click', () => {
        const next = btn.dataset['priority'];
        if (next === 'auto' || next === 'sharp' || next === 'smooth') {
          void this.handlePriorityChange(next);
        }
      });
    }

    compressBtn?.addEventListener('click', () => {
      void this.runCompression();
    });

    const downloadBtn = this.root.querySelector<HTMLButtonElement>('[data-download-btn]');
    downloadBtn?.addEventListener('click', () => {
      this.handleDownload();
    });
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
