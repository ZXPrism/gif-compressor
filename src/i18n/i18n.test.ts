import { describe, expect, it } from 'vitest';

import { CATALOGS, createTranslator, LOCALES, type MessageKey } from './index';

function extractPlaceholders(text: string): string[] {
  const matches = text.match(/\{(\w+)\}/g) ?? [];
  return [...new Set(matches)].sort();
}

describe('i18n catalogs', () => {
  it('lists Chinese first, followed by English', () => {
    expect(LOCALES.map((l) => l.id)).toEqual(['zh-CN', 'en']);
  });

  it('maintains exact key parity, non-empty values, and matching placeholders across all locales', () => {
    const baseLocale = LOCALES[0];
    expect(baseLocale).toBeDefined();
    if (!baseLocale) {
      return;
    }

    const baseCatalog = CATALOGS[baseLocale.id];
    const baseKeys = Object.keys(baseCatalog).sort() as MessageKey[];
    expect(baseKeys.length).toBeGreaterThan(0);

    for (const locale of LOCALES) {
      const catalog = CATALOGS[locale.id];
      const keys = Object.keys(catalog).sort() as MessageKey[];
      expect(keys).toEqual(baseKeys);

      for (const key of baseKeys) {
        const val = catalog[key];
        expect(val.trim().length, `${locale.id}:${key} should not be empty`).toBeGreaterThan(0);
        expect(extractPlaceholders(val), `placeholder mismatch on ${locale.id}:${key}`).toEqual(
          extractPlaceholders(baseCatalog[key]),
        );
      }
    }
  });

  it('interpolates parameters cleanly in every locale', () => {
    for (const locale of LOCALES) {
      const t = createTranslator(locale.id);
      const rendered = t('compat.passedSubtitle', { total: 4 });
      expect(rendered).toContain('4');
      expect(rendered).not.toMatch(/\{\w+\}/);
    }
  });
});
