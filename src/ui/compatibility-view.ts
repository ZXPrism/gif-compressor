import type {
  CheckpointFailureCode,
  CheckpointId,
  CompatibilityViewModel,
} from '../engine/compatibility';
import type { MessageKey, Translator } from '../i18n';

const CHECKPOINT_KEYS: Readonly<Record<CheckpointId, MessageKey>> = {
  'local-apis': 'compat.cp.localApis.title',
  'wasm-simd': 'compat.cp.wasmSimd.title',
  webgpu: 'compat.cp.webgpu.title',
  'wasm-workers': 'compat.cp.wasmWorkers.title',
};

const FAILURE_KEYS: Readonly<Record<CheckpointFailureCode, MessageKey>> = {
  'missing-apis': 'compat.cp.localApis.remediation',
  'no-simd': 'compat.cp.wasmSimd.remediation',
  'no-webgpu': 'compat.cp.webgpu.remediation',
  'worker-prereq': 'compat.cp.wasmWorkers.prereq',
  'worker-failed': 'compat.cp.wasmWorkers.remediation',
};

export function renderCompatibilityView(model: CompatibilityViewModel, t: Translator): string {
  if (model.overallStatus !== 'failed') return '';
  const issues = model.checkpoints
    .filter((cp) => cp.status === 'failed')
    .map(
      (cp) => `
      <li class="compat-item" data-checkpoint="${cp.id}">
        <strong>${t(CHECKPOINT_KEYS[cp.id])}</strong>
        ${cp.failureCode ? `<p>${t(FAILURE_KEYS[cp.failureCode])}</p>` : ''}
      </li>`,
    )
    .join('');

  return `<section class="diagnostics" aria-labelledby="compat-title">
    <h2 id="compat-title" role="alert">${t('compat.failedTitle')}</h2>
    <ul class="compat-list">${issues}</ul>
    <button type="button" class="primary retry" data-retry>${t('app.retry')}</button>
  </section>`;
}
