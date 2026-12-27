import { LOCALES, type Translator } from '../i18n';

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

/**
 * Pure presentation renderer for the startup Language Selection screen.
 * Locale order and labels are driven strictly by `LOCALES` in `src/i18n`.
 */
export function renderLanguageView(t: Translator): string {
  const optionsHtml = LOCALES.map(
    (loc) => `
      <li class="lang-item">
        <button type="button" class="lang-option" data-select-locale="${escapeHtml(loc.id)}" lang="${escapeHtml(loc.id)}">
          <span class="lang-option-name">${escapeHtml(loc.nativeName)}</span>
          <svg class="lang-option-arrow" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <path d="M6 3.5L10.5 8L6 12.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
        </button>
      </li>
    `,
  ).join('');

  return `
    <section class="compat-shell" aria-label="${escapeHtml(t('lang.ariaLabel'))}">
      <div class="lang-stage">
        <header class="lang-header">
          <h1 class="lang-title">${escapeHtml(t('lang.heading'))}</h1>
        </header>
        <div class="lang-card">
          <ul class="lang-list">
            ${optionsHtml}
          </ul>
        </div>
      </div>
    </section>
  `;
}
