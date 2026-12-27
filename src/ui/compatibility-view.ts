import type {
  CheckpointFailureCode,
  CheckpointId,
  CheckpointStatus,
  CompatibilityCheckpoint,
  CompatibilityViewModel,
} from '../engine/compatibility';
import { createTranslator, type MessageKey, type Translator } from '../i18n';

const CHECKPOINT_KEYS: Readonly<
  Record<CheckpointId, { readonly title: MessageKey; readonly desc: MessageKey }>
> = {
  'local-apis': {
    title: 'compat.cp.localApis.title',
    desc: 'compat.cp.localApis.desc',
  },
  'wasm-simd': {
    title: 'compat.cp.wasmSimd.title',
    desc: 'compat.cp.wasmSimd.desc',
  },
  webgpu: {
    title: 'compat.cp.webgpu.title',
    desc: 'compat.cp.webgpu.desc',
  },
  'wasm-workers': {
    title: 'compat.cp.wasmWorkers.title',
    desc: 'compat.cp.wasmWorkers.desc',
  },
};

const FAILURE_KEYS: Readonly<Record<CheckpointFailureCode, MessageKey>> = {
  'missing-apis': 'compat.cp.localApis.remediation',
  'no-simd': 'compat.cp.wasmSimd.remediation',
  'no-webgpu': 'compat.cp.webgpu.remediation',
  'worker-prereq': 'compat.cp.wasmWorkers.prereq',
  'worker-failed': 'compat.cp.wasmWorkers.remediation',
};

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderStatusIcon(status: CheckpointStatus, t: Translator): string {
  if (status === 'passed') {
    return `
      <span class="compat-status compat-status-passed" aria-label="${escapeHtml(t('compat.status.passed'))}">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M5 10.5L8.5 14L15 7" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      </span>
    `;
  }
  if (status === 'failed') {
    return `
      <span class="compat-status compat-status-failed" aria-label="${escapeHtml(t('compat.status.failed'))}">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M6 6L14 14M14 6L6 14" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" />
        </svg>
      </span>
    `;
  }
  if (status === 'checking') {
    return `
      <span class="compat-status compat-status-checking" aria-label="${escapeHtml(t('compat.status.checking'))}">
        <span class="compat-spinner"></span>
      </span>
    `;
  }
  return `<span class="compat-status compat-status-pending" aria-label="${escapeHtml(t('compat.status.pending'))}"></span>`;
}

function renderCheckpointRow(cp: CompatibilityCheckpoint, t: Translator): string {
  const keys = CHECKPOINT_KEYS[cp.id];
  const remediationText =
    cp.status === 'failed' && cp.failureCode ? t(FAILURE_KEYS[cp.failureCode]) : null;
  const remediationHtml = remediationText
    ? `<div class="compat-item-remediation">${escapeHtml(remediationText)}</div>`
    : '';

  return `
    <li class="compat-item compat-item-${cp.status}" data-checkpoint="${cp.id}">
      <div class="compat-item-copy">
        <div class="compat-item-title">${escapeHtml(t(keys.title))}</div>
        <div class="compat-item-desc">${escapeHtml(t(keys.desc))}</div>
        ${remediationHtml}
      </div>
      <div class="compat-item-badge">
        ${renderStatusIcon(cp.status, t)}
      </div>
    </li>
  `;
}

/**
 * Pure presentation renderer for the startup Compatibility Check screen.
 */
export function renderCompatibilityView(
  model: CompatibilityViewModel,
  t: Translator = createTranslator('en'),
): string {
  const failedCount = model.checkpoints.filter((c) => c.status === 'failed').length;
  const passedCount = model.checkpoints.filter((c) => c.status === 'passed').length;
  const totalCount = model.checkpoints.length;

  let heading = t('compat.checkingTitle');
  let subtitle = t('compat.checkingSubtitle');
  let stateClass = 'is-checking';

  if (model.overallStatus === 'passed') {
    heading = t('compat.passedTitle');
    subtitle = t('compat.passedSubtitle', { total: totalCount });
    stateClass = 'is-passed';
  } else if (model.overallStatus === 'failed') {
    heading = t('compat.failedTitle');
    subtitle = t(failedCount === 1 ? 'compat.failedSubtitleOne' : 'compat.failedSubtitleMany', {
      failed: failedCount,
      total: totalCount,
    });
    stateClass = 'is-failed';
  }

  let footerHtml = `
    <div class="compat-footer compat-footer-checking">
      <span class="compat-progress-text">${escapeHtml(t('compat.progressText', { passed: passedCount, total: totalCount }))}</span>
    </div>
  `;

  if (model.overallStatus === 'passed') {
    footerHtml = `
      <div class="compat-footer">
        <span class="compat-ready-note">${escapeHtml(t('compat.readyNote', { passed: passedCount, total: totalCount }))}</span>
        <button type="button" class="btn btn-primary btn-lg" data-compat-continue>
          ${escapeHtml(t('compat.continue'))}
        </button>
      </div>
    `;
  } else if (model.overallStatus === 'failed') {
    footerHtml = '';
  }

  const rowsHtml = model.checkpoints.map((cp) => renderCheckpointRow(cp, t)).join('');

  return `
    <section class="compat-shell" aria-label="${escapeHtml(t('compat.ariaLabel'))}">
      <div class="compat-stage ${stateClass}">
        <header class="compat-header">
          <h1 class="compat-title">${escapeHtml(heading)}</h1>
          <p class="compat-subtitle">${escapeHtml(subtitle)}</p>
        </header>

        <div class="compat-card ${stateClass}">
          <ul class="compat-list">
            ${rowsHtml}
          </ul>
        </div>

        ${footerHtml}
      </div>
    </section>
  `;
}
