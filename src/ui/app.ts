import { runCompatibilityCheck, type CompatibilityViewModel } from '../engine/compatibility';
import type { GifCompressorEngine, ProgressEvent } from '../engine/compressor';
import { createTranslator, isLocaleId, type LocaleId, type MessageKey } from '../i18n';
import type { CompressionResult, GifScanInfo, ProbeReport, QualityPriority } from '../types/gif';
import { renderCompatibilityView } from './compatibility-view';
import { icon, logo } from './graphics';
import { renderLanguageView } from './language-view';
import { bytesToSliderPosition, SLIDER_STEPS, sliderPositionToBytes } from './size-slider';
import { formatBytes, KB, MB, metricValues, modes, renderBench, renderImport } from './workbench';

const phases: Record<ProgressEvent['phase'], MessageKey> = {
  scan: 'progress.scan',
  decode: 'progress.decode',
  probe: 'progress.probe',
  compress: 'progress.compress',
  'overshoot-fix': 'progress.overshootFix',
  mux: 'progress.mux',
};

function initialLocale(): LocaleId {
  try {
    const saved = localStorage.getItem('gif-language');
    if (saved && isLocaleId(saved)) return saved;
  } catch {
    /* Preferences can be disabled. */
  }
  return navigator.language.startsWith('zh') ? 'zh-CN' : 'en';
}

function savePreference(name: string, value: string): void {
  try {
    localStorage.setItem(name, value);
  } catch {
    /* Private browsing. */
  }
}

interface Output {
  result: CompressionResult;
  url: string;
  target: number;
  priority: QualityPriority;
}

interface Session {
  file: File;
  url: string;
  scan: GifScanInfo;
  min: number;
  max: number;
  target: number;
  unit: number;
  output?: Output;
}

export class GifCompressorApp {
  private locale = initialLocale();
  private t = createTranslator(this.locale);
  private compatibility: CompatibilityViewModel = { overallStatus: 'checking', checkpoints: [] };
  private engine: GifCompressorEngine | null = null;
  private startup: Promise<void>;
  private session: Session | null = null;
  private priority: QualityPriority = 'auto';
  private busy: 'load' | 'probe' | 'compress' | null = null;
  private showOutput = false;
  private progress = 0;
  private dragDepth = 0;
  private readonly reduced = matchMedia('(prefers-reduced-motion: reduce)');

  public constructor(private readonly root: HTMLElement) {
    try {
      document.documentElement.dataset['theme'] = localStorage.getItem('gif-theme') ?? 'light';
    } catch {
      document.documentElement.dataset['theme'] = 'light';
    }
    this.render();
    this.listen();
    this.startup = this.start();
  }

  private find<T extends HTMLElement = HTMLElement>(selector: string, type?: new () => T): T {
    const el = this.root.querySelector<T>(selector);
    if (!el || (type && !(el instanceof type))) throw new Error(`Missing element ${selector}`);
    return el;
  }

  private async start(): Promise<void> {
    const retrying = this.compatibility.overallStatus === 'failed';
    const result = await runCompatibilityCheck('./codec.wasm', (model) => {
      this.compatibility = model;
    });
    this.engine = result.engine;
    if (retrying || !this.engine) this.renderMain();
    this.lockControls();
  }

  private render(): void {
    const t = this.t;
    document.documentElement.lang = this.locale;
    document.title = t('app.title');
    this.root.innerHTML = `
      <header class="top">
        <button class="brand" data-home aria-label="${t('app.home')}">${logo}GIF Squeeze</button>
        <div class="preferences">${renderLanguageView(this.locale, t)}
          <button type="button" data-theme-switch class="round" title="${t('app.theme')}" aria-label="${t('app.theme')}">${icon('moon')}${icon('sun')}</button>
        </div>
      </header>
      <input type="file" accept="image/gif,.gif" hidden data-file-input>
      <main></main>
      <div class="drop-overlay" aria-hidden="true">${icon('upload')}${t('drop.replace')}</div>
      <div role="alert" class="error" hidden><span></span><button class="round" data-clear aria-label="${t('app.close')}">${icon('close')}</button></div>
      <dialog class="zoom" aria-label="${t('workspace.expand')}"></dialog>`;
    this.renderMain();
    this.lockControls();
  }

  private renderMain(): void {
    const s = this.session;
    const main = this.find('main');
    if (this.compatibility.overallStatus === 'failed') {
      main.innerHTML = renderCompatibilityView(this.compatibility, this.t);
      return;
    }
    main.innerHTML = s ? renderBench(this.t, s.url, s.scan) : renderImport(this.t);
    this.root.classList.toggle('loaded', !!s);
    this.find('[data-home]', HTMLButtonElement).disabled = !s;
    if (!s) return;
    this.find('[data-filename]').textContent = s.file.name;
    this.find('[data-min]').textContent = formatBytes(s.min);
    this.find('[data-max]').textContent = formatBytes(s.max);
    this.find('[data-unit-select]', HTMLSelectElement).value = s.unit === MB ? 'MB' : 'KB';
    this.find('#size', HTMLInputElement).addEventListener('focus', (e) => {
      if (e.target instanceof HTMLInputElement) e.target.select();
    });
    if (s.output) this.find('.output', HTMLImageElement).src = s.output.url;
    this.syncSettings();
    this.updatePreview();
    this.updateAction();
  }

  private lockControls(): void {
    const locked = this.busy !== null;
    this.root
      .querySelectorAll<HTMLButtonElement | HTMLSelectElement | HTMLInputElement>(
        'main button:not([data-expand], [data-show]), main select, main input, [data-language]',
      )
      .forEach((el) => {
        el.disabled = el.hasAttribute('data-language') ? !!this.busy : locked;
      });
    this.find('[data-home]', HTMLButtonElement).disabled = locked || !this.session;
    this.root.dataset['busy'] = this.busy ?? '';
    this.find('main').setAttribute('aria-busy', String(!!this.busy));
  }

  private error(key?: MessageKey): void {
    this.find('.error').hidden = !key;
    this.find('.error span').textContent = key ? this.t(key) : '';
  }

  private async load(file?: File): Promise<void> {
    // A drop during the initial browser check should still open once the engine is ready.
    await this.startup;
    const engine = this.engine;
    if (!engine || this.busy) return;
    const previous = this.session;
    this.error();
    this.busy = 'load';
    this.lockControls();
    this.progress = 0;
    this.markProgress('progress.analyzing', 0);
    try {
      if (!file) {
        const response = await fetch('./Orbit.gif');
        if (!response.ok) throw new Error('Sample unavailable');
        file = new File([await response.blob()], 'Orbit.gif', { type: 'image/gif' });
      }
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (String.fromCharCode(...bytes.subarray(0, 3)) !== 'GIF') {
        this.error('drop.invalid');
        return;
      }

      // Once probing starts, the engine owns the new file and the old session is invalid.
      this.session = null;
      const { scan, probe } = await engine.loadAndProbe(bytes, this.priority, (ev) => {
        this.markProgress(phases[ev.phase], ev.fraction);
      });
      this.session = this.newSession(file, scan, probe);
      this.showOutput = false;
    } catch {
      this.error('drop.error');
    } finally {
      if (previous && this.session !== previous) this.releaseUrls(previous);
      this.busy = null;
      if (this.session && previous === this.session) this.updateAction();
      else this.renderMain();
      this.lockControls();
    }
  }

  private releaseUrls(s: Session): void {
    URL.revokeObjectURL(s.url);
    if (s.output) URL.revokeObjectURL(s.output.url);
  }

  private newSession(file: File, scan: GifScanInfo, probe: ProbeReport): Session {
    const max = Math.max(KB, Math.round(scan.fileBytes * 0.98));
    const min = Math.min(
      max,
      Math.max(
        Math.min(10 * KB, Math.floor(max / 2)),
        Math.round(probe.minEstimatedBytes * 0.7),
        KB,
      ),
    );
    const desired = scan.fileBytes > 12 * MB ? 10 * MB : Math.round(scan.fileBytes / 2);
    const target = Math.min(max, Math.max(min, desired));
    return {
      file,
      scan,
      url: URL.createObjectURL(file),
      min,
      max,
      target,
      unit: scan.fileBytes >= 2 * MB ? MB : KB,
    };
  }

  private get current(): Output | undefined {
    const s = this.session;
    return s && s.output?.target === s.target && s.output.priority === this.priority
      ? s.output
      : undefined;
  }

  private markProgress(label: MessageKey, fraction: number): void {
    this.progress = Math.max(this.progress, Math.round(100 * fraction));
    const button = this.find(
      this.root.classList.contains('loaded') ? '[data-action]' : '[data-pick-btn]',
    );
    if (!button.classList.contains('working')) {
      button.classList.add('working');
      button.innerHTML = '<span class="progress-label"></span><span class="pct"></span>';
    }
    button.style.setProperty('--progress', `${this.progress}%`);
    this.find('.progress-label').textContent = this.t(label);
    this.find('.pct').textContent = `${this.progress}%`;
  }

  private async changePriority(mode: QualityPriority): Promise<void> {
    if (this.busy || !this.engine || !this.session || mode === this.priority) return;
    const previous = this.priority;
    this.error();
    this.priority = mode;
    this.busy = 'probe';
    this.lockControls();
    this.updateModes();
    try {
      await this.engine.ensurePriorityCurve(mode);
    } catch {
      this.priority = previous;
      this.error('workspace.probeFailed');
    } finally {
      this.busy = null;
      this.lockControls();
      this.settingsChanged();
    }
  }

  private async compress(): Promise<void> {
    const s = this.session;
    if (this.busy || !this.engine || !s) return;
    this.error();
    this.busy = 'compress';
    this.lockControls();
    this.progress = 0;
    this.markProgress('progress.compressing', 0);
    try {
      const result = await this.engine.compressToTarget(s.target, this.priority, (ev) => {
        this.markProgress(phases[ev.phase], ev.fraction);
      });
      if (s.output) URL.revokeObjectURL(s.output.url);
      s.output = {
        result,
        target: s.target,
        priority: this.priority,
        url: URL.createObjectURL(result.blob),
      };
      this.showOutput = true;
      // Give the two native GIF players a common starting point.
      URL.revokeObjectURL(s.url);
      s.url = URL.createObjectURL(s.file);
      this.find('.original', HTMLImageElement).src = s.url;
      this.find('.output', HTMLImageElement).src = s.output.url;
      if (!this.reduced.matches) {
        const timing = { duration: 480, easing: 'cubic-bezier(.18,.8,.21,1)' };
        this.find('.original').animate(
          { opacity: [1, 1], clipPath: ['inset(0 0 0 0)', 'inset(0 0 0 100%)'] },
          timing,
        );
        this.find('.output').animate(
          { opacity: [1, 1], clipPath: ['inset(0 100% 0 0)', 'inset(0 0 0 0)'] },
          timing,
        );
      }
    } catch {
      this.error('workspace.failed');
    } finally {
      this.busy = null;
      this.lockControls();
      this.updateAction();
      this.updatePreview();
      this.updateMetrics();
    }
  }

  private download(): void {
    const s = this.session;
    if (!s?.output) return;
    const a = document.createElement('a');
    a.href = s.output.url;
    const tag = (s.output.result.outputBytes / MB).toFixed(1);
    a.download = `${s.file.name.replace(/\.gif$/i, '') || 'compressed'}-${tag}mb.gif`;
    a.click();
  }

  private updateAction(): void {
    const button = this.find('[data-action]');
    const output = this.current;
    const action = output ? 'download' : 'compress';
    if (button.dataset['action'] === action && !button.classList.contains('working')) return;
    button.classList.remove('working');
    button.dataset['action'] = action;
    button.innerHTML = `<span class="action-content">${icon(action)}${this.t(output ? 'workspace.download' : 'workspace.compress')}
      ${output ? `<span class="file-size">${formatBytes(output.result.outputBytes)}</span>` : ''}</span>`;
  }

  private updatePreview(): void {
    const s = this.session;
    if (!s) return;
    const result = this.showOutput ? s.output?.result : undefined;
    this.find('.viewer').classList.toggle('has-output', !!s.output);
    this.find('.viewer').classList.toggle('show-output', !!result);
    this.find('.output').hidden = !s.output;
    this.find('.compare').hidden = !s.output;
    this.find('[data-original-label]').hidden = !!s.output;
    this.find('.compare').style.setProperty('--index', result ? '1' : '0');
    this.find('[data-show="output"]').textContent = this.t(
      this.current ? 'workspace.compressed' : 'workspace.last',
    );
    this.find('[data-show="original"]').setAttribute('aria-pressed', String(!result));
    this.find('[data-show="output"]').setAttribute('aria-pressed', String(!!result));
    this.find('.original').setAttribute('aria-hidden', String(!!result));
    this.find('.output').setAttribute('aria-hidden', String(!result));
    this.find('[data-image-size]').textContent = formatBytes(
      result?.outputBytes ?? s.scan.fileBytes,
    );
    this.find('[data-image-specs]').textContent = result
      ? ` · ${result.outWidth} × ${result.outHeight} · ${result.outFps} fps`
      : ` · ${s.scan.width} × ${s.scan.height} · ${s.scan.avgFps} fps`;
  }

  private zoom(): void {
    const s = this.session;
    if (!s) return;
    const dialog = this.find('.zoom', HTMLDialogElement);
    const output = this.showOutput ? s.output : undefined;
    dialog.innerHTML = `<img alt="${this.t(output ? 'workspace.altCompressed' : 'workspace.altOriginal')}" src="${output?.url ?? s.url}">
      <button class="round dismiss" aria-label="${this.t('app.close')}" data-dismiss>${icon('close')}</button>`;
    dialog.onclose = () => {
      dialog.replaceChildren();
    };
    dialog.showModal();
  }

  private updateModes(): void {
    this.find('.presets').style.setProperty('--index', String(modes.indexOf(this.priority)));
    this.root.querySelectorAll<HTMLElement>('[data-mode]').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset['mode'] === this.priority));
    });
  }

  private updateMetrics(): void {
    const s = this.session;
    if (!s) return;
    const result = this.current?.result;
    const spec = result ?? this.engine?.predictForTarget(s.target, this.priority);
    if (!spec) return;
    this.find('[data-metric-title]').textContent = this.t(
      result ? 'workspace.output' : 'workspace.estimatedOutput',
    );
    const saved = this.find('[data-savings]');
    saved.classList.toggle('exceeded', !!result && !result.hitTarget);
    saved.textContent =
      result && !result.hitTarget
        ? this.t('workspace.over', { size: formatBytes(result.outputBytes - result.targetBytes) })
        : result && result.outputBytes < result.inputBytes
          ? this.t('workspace.smaller', {
              amount: Math.round(100 * (1 - result.outputBytes / result.inputBytes)),
            })
          : '';
    for (const [key, text] of Object.entries(metricValues(spec))) {
      const el = this.find(`[data-value="${key}"]`);
      if (el.textContent === text) continue;
      el.textContent = text;
      if (!this.reduced.matches && !el.getAnimations().length)
        el.animate(
          [
            { transform: 'translateY(3px)', opacity: 0.58 },
            { transform: 'translateY(0)', opacity: 1 },
          ],
          { duration: 160, easing: 'ease-out' },
        );
    }
  }

  private syncSettings(): void {
    const s = this.session;
    if (!s) return;
    const input = this.find('#size', HTMLInputElement);
    input.value = (s.target / s.unit).toFixed(s.unit === MB ? (s.target < 0.1 * MB ? 3 : 2) : 0);
    this.find('[data-measure]').textContent = input.value;
    this.find('[data-unit]').textContent = s.unit === MB ? 'MB' : 'KB';
    const slider = this.find('[data-size-slider]', HTMLInputElement);
    const pos = bytesToSliderPosition(s.target, s.min, s.max);
    slider.value = String(pos);
    slider.setAttribute('aria-valuetext', formatBytes(s.target));
    this.find('.ruler').style.setProperty('--pos', String(pos / SLIDER_STEPS));
    this.updateModes();
    this.updateMetrics();
  }

  private settingsChanged(): void {
    this.syncSettings();
    if (this.session?.output) {
      this.showOutput = !!this.current;
      this.updatePreview();
    }
    this.updateAction();
  }

  private setTarget(value: number): void {
    const s = this.session;
    if (!s || this.busy) return;
    if (Number.isFinite(value) && value > 0)
      s.target = Math.max(s.min, Math.min(s.max, Math.round(value)));
    this.settingsChanged();
  }

  private pick(): void {
    if (!this.busy && this.compatibility.overallStatus !== 'failed') {
      this.find('[data-file-input]', HTMLInputElement).click();
    }
  }

  private listen(): void {
    this.root.addEventListener('click', (e) => {
      if (!(e.target instanceof Element)) return;
      const button = e.target.closest('button');
      if (e.target instanceof HTMLDialogElement) e.target.close();
      if (!button) return;
      if (button.hasAttribute('data-home') && this.session && !this.busy) {
        this.releaseUrls(this.session);
        this.session = null;
        this.error();
        this.renderMain();
        this.lockControls();
      }
      if (button.hasAttribute('data-theme-switch')) {
        const html = document.documentElement;
        const next = html.dataset['theme'] === 'dark' ? 'light' : 'dark';
        html.dataset['theme'] = next;
        savePreference('gif-theme', next);
      }
      if (button.hasAttribute('data-retry')) {
        button.disabled = true;
        this.startup = this.start();
      }
      if (button.hasAttribute('data-dismiss')) button.closest('dialog')?.close();
      if (button.hasAttribute('data-clear')) this.error();
      if (button.hasAttribute('data-pick-btn') || button.hasAttribute('data-art')) this.pick();
      if (button.hasAttribute('data-sample')) void this.load();
      if (button.hasAttribute('data-expand')) this.zoom();
      if (button.hasAttribute('data-show')) {
        this.showOutput = button.dataset['show'] === 'output';
        this.updatePreview();
      }
      const mode = modes.find((m) => m === button.dataset['mode']);
      if (mode) void this.changePriority(mode);
      if (button.hasAttribute('data-action')) {
        if (this.current) this.download();
        else void this.compress();
      }
    });

    this.root.addEventListener('change', (e) => {
      const target = e.target;
      if (target instanceof HTMLInputElement && target.type === 'file') {
        const file = target.files?.[0];
        target.value = '';
        if (file) void this.load(file);
      } else if (target instanceof HTMLInputElement && target.id === 'size' && this.session) {
        this.setTarget(Number(target.value.replace(',', '.')) * this.session.unit);
      } else if (
        target instanceof HTMLSelectElement &&
        target.hasAttribute('data-unit-select') &&
        this.session
      ) {
        this.session.unit = target.value === 'MB' ? MB : KB;
        this.syncSettings();
      } else if (target instanceof HTMLSelectElement && isLocaleId(target.value)) {
        this.locale = target.value;
        savePreference('gif-language', target.value);
        this.t = createTranslator(this.locale);
        this.render();
      }
    });
    this.root.addEventListener('input', (e) => {
      const input = e.target;
      if (!(input instanceof HTMLInputElement) || !this.session) return;
      if (input.type === 'range') {
        this.setTarget(
          sliderPositionToBytes(Number(input.value), this.session.min, this.session.max),
        );
      } else if (input.id === 'size') this.find('[data-measure]').textContent = input.value;
    });
    window.addEventListener('keydown', (e) => {
      if (this.root.querySelector('dialog[open]')) return;
      if (e.key.toLowerCase() === 'o' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        this.pick();
      }
      if (e.target instanceof HTMLInputElement && e.target.id === 'size') {
        if (e.key === 'Escape') this.syncSettings();
        if (e.key === 'Enter' || e.key === 'Escape') e.target.blur();
      }
    });
    window.addEventListener('paste', (e) => {
      const file = e.clipboardData?.files[0];
      if (file && !this.root.querySelector('dialog[open]')) void this.load(file);
    });
    window.addEventListener('dragenter', (e) => {
      if (
        !e.dataTransfer?.types.includes('Files') ||
        this.busy ||
        this.root.querySelector('dialog[open]')
      )
        return;
      e.preventDefault();
      if (this.dragDepth++ === 0) this.dragging(true);
    });
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });
    window.addEventListener('dragleave', () => {
      if (this.dragDepth > 0 && --this.dragDepth === 0) this.dragging(false);
    });
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      this.dragDepth = 0;
      this.dragging(false);
      const file = e.dataTransfer?.files[0];
      if (file && !this.root.querySelector('dialog[open]')) void this.load(file);
    });
  }

  private dragging(active: boolean): void {
    this.root.classList.toggle('dragging', active);
    const heading = this.root.querySelector('h1');
    if (heading) heading.textContent = this.t(active ? 'drop.active' : 'drop.heading');
  }
}
