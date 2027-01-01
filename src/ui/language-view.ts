import { LOCALES, type LocaleId, type Translator } from '../i18n';
import { icon } from './graphics';

export function renderLanguageView(locale: LocaleId, t: Translator): string {
  const options = LOCALES.map(
    ({ id, nativeName }) =>
      `<option lang="${id}" value="${id}" ${id === locale ? 'selected' : ''}>${nativeName}</option>`,
  );
  return `<label class="language">
    ${icon('globe')}
    <span>${LOCALES.find((item) => item.id === locale)?.nativeName ?? locale}</span>
    ${icon('down')}
    <select data-language aria-label="${t('lang.ariaLabel')}">${options.join('')}</select>
  </label>`;
}
