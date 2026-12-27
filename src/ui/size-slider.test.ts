import { describe, expect, it } from 'vitest';

import {
  bytesToLogFraction,
  bytesToSliderPosition,
  computeSliderDetents,
  SLIDER_STEPS,
  sliderPositionToBytes,
} from './size-slider';

const MB = 1024 * 1024;
const KB = 1024;

describe('size-slider logarithmic mapping & snapping', () => {
  it('allocates proportional travel to lower target sizes on large GIFs', () => {
    const minBytes = 1.5 * MB;
    const maxBytes = 40 * MB;

    const frac5 = bytesToLogFraction(5 * MB, minBytes, maxBytes);
    const frac10 = bytesToLogFraction(10 * MB, minBytes, maxBytes);
    const frac20 = bytesToLogFraction(20 * MB, minBytes, maxBytes);

    // Each doubling (5 -> 10 -> 20 MB) should occupy the exact same track span
    expect(frac10 - frac5).toBeCloseTo(frac20 - frac10, 4);
    expect(frac10).toBeGreaterThan(0.5);
  });

  it('snaps near detents and preserves exact endpoints', () => {
    const minBytes = 1.2 * MB;
    const maxBytes = 39.8 * MB;
    const detents = computeSliderDetents(minBytes, maxBytes);

    expect(detents.some((d) => d.bytes === 5 * MB)).toBe(true);
    expect(detents.some((d) => d.bytes === 10 * MB)).toBe(true);

    expect(sliderPositionToBytes(0, minBytes, maxBytes, true, detents)).toBe(minBytes);
    expect(sliderPositionToBytes(SLIDER_STEPS, minBytes, maxBytes, true, detents)).toBe(maxBytes);

    const pos10 = bytesToSliderPosition(10 * MB, minBytes, maxBytes);
    expect(sliderPositionToBytes(pos10 + 4, minBytes, maxBytes, true, detents)).toBe(10 * MB);
    expect(sliderPositionToBytes(pos10 - 4, minBytes, maxBytes, true, detents)).toBe(10 * MB);
  });

  it('produces clean KB-scale increments on small GIFs', () => {
    const minBytes = 80 * KB;
    const maxBytes = 900 * KB;
    const detents = computeSliderDetents(minBytes, maxBytes);

    const midBytes = sliderPositionToBytes(500, minBytes, maxBytes, false, detents);
    expect(midBytes).toBeGreaterThanOrEqual(minBytes);
    expect(midBytes).toBeLessThanOrEqual(maxBytes);
    expect(midBytes % (5 * KB)).toBe(0);
  });
});
