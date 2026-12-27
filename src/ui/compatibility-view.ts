import type {
  CheckpointStatus,
  CompatibilityCheckpoint,
  CompatibilityViewModel,
} from '../engine/compatibility';

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderStatusIcon(status: CheckpointStatus): string {
  if (status === 'passed') {
    return `
      <span class="compat-status compat-status-passed" aria-label="Passed">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M5 10.5L8.5 14L15 7" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      </span>
    `;
  }
  if (status === 'failed') {
    return `
      <span class="compat-status compat-status-failed" aria-label="Not met">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M6 6L14 14M14 6L6 14" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" />
        </svg>
      </span>
    `;
  }
  if (status === 'checking') {
    return `
      <span class="compat-status compat-status-checking" aria-label="Checking">
        <span class="compat-spinner"></span>
      </span>
    `;
  }
  return `<span class="compat-status compat-status-pending" aria-label="Pending"></span>`;
}

function renderCheckpointRow(cp: CompatibilityCheckpoint): string {
  const remediationHtml =
    cp.status === 'failed' && cp.remediation
      ? `<div class="compat-item-remediation">${escapeHtml(cp.remediation)}</div>`
      : '';

  return `
    <li class="compat-item compat-item-${cp.status}" data-checkpoint="${cp.id}">
      <div class="compat-item-copy">
        <div class="compat-item-title">${escapeHtml(cp.title)}</div>
        <div class="compat-item-desc">${escapeHtml(cp.description)}</div>
        ${remediationHtml}
      </div>
      <div class="compat-item-badge">
        ${renderStatusIcon(cp.status)}
      </div>
    </li>
  `;
}

/**
 * Pure presentation renderer for the startup Compatibility Check screen.
 */
export function renderCompatibilityView(model: CompatibilityViewModel): string {
  const failedCount = model.checkpoints.filter((c) => c.status === 'failed').length;
  const passedCount = model.checkpoints.filter((c) => c.status === 'passed').length;
  const totalCount = model.checkpoints.length;

  let heading = 'Checking browser compatibility';
  let subtitle = 'Verifying required browser capabilities…';
  let stateClass = 'is-checking';

  if (model.overallStatus === 'passed') {
    heading = 'Compatibility check passed';
    subtitle = `All ${totalCount} required checkpoints passed.`;
    stateClass = 'is-passed';
  } else if (model.overallStatus === 'failed') {
    heading = 'Compatibility requirements not met';
    subtitle = `${failedCount} of ${totalCount} required ${failedCount === 1 ? 'checkpoint' : 'checkpoints'} did not pass. Resolve the highlighted ${failedCount === 1 ? 'item' : 'items'} below to continue.`;
    stateClass = 'is-failed';
  }

  let footerHtml = `
    <div class="compat-footer compat-footer-checking">
      <span class="compat-progress-text">${passedCount} / ${totalCount} verified…</span>
    </div>
  `;

  if (model.overallStatus === 'passed') {
    footerHtml = `
      <div class="compat-footer">
        <span class="compat-ready-note">${passedCount} / ${totalCount} passed</span>
        <button type="button" class="btn btn-primary btn-lg" data-compat-continue>
          Continue
        </button>
      </div>
    `;
  } else if (model.overallStatus === 'failed') {
    footerHtml = '';
  }

  const rowsHtml = model.checkpoints.map(renderCheckpointRow).join('');

  return `
    <section class="compat-shell" aria-label="Browser compatibility check">
      <div class="compat-card ${stateClass}">
        <header class="compat-header">
          <h1 class="compat-title">${escapeHtml(heading)}</h1>
          <p class="compat-subtitle">${escapeHtml(subtitle)}</p>
        </header>

        <ul class="compat-list">
          ${rowsHtml}
        </ul>

        ${footerHtml}
      </div>
    </section>
  `;
}
