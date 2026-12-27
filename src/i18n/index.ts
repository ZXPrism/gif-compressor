import enMessages from './locales/en.json';
import zhCnMessages from './locales/zh-CN.json';

export type LocaleId = 'zh-CN' | 'en';
export type MessageKey = keyof typeof enMessages;
export type MessageCatalog = Readonly<Record<MessageKey, string>>;
export type TranslationParams = Readonly<Record<string, string | number>>;

export interface LocaleMeta {
  readonly id: LocaleId;
  readonly nativeName: string;
}

/**
 * Ordered list of supported locales presented on the startup language screen.
 * To add a new language: add a JSON catalog under `src/i18n/locales/`, register it in
 * `CATALOGS` (TypeScript enforces key parity), and append its entry here.
 */
export const LOCALES: readonly LocaleMeta[] = [
  { id: 'zh-CN', nativeName: '简体中文' },
  { id: 'en', nativeName: 'English' },
];

export const CATALOGS: Readonly<Record<LocaleId, MessageCatalog>> = {
  'zh-CN': zhCnMessages,
  en: enMessages,
};

export function isLocaleId(value: string): value is LocaleId {
  return value === 'zh-CN' || value === 'en';
}

export type Translator = (key: MessageKey, params?: TranslationParams) => string;

/** Create a pure translator function bound to a specific locale catalog. */
export function createTranslator(locale: LocaleId): Translator {
  const catalog = CATALOGS[locale];
  return (key: MessageKey, params?: TranslationParams): string => {
    const template = catalog[key];
    if (!params) {
      return template;
    }
    return template.replace(/\{(\w+)\}/g, (_match, name: string) => {
      const value = params[name];
      return value !== undefined ? String(value) : `{${name}}`;
    });
  };
}
