import { describe, expect, it } from 'vitest';

import {
  bytesToLogFraction,
  bytesToSliderPosition,
  SLIDER_STEPS,
  sliderPositionToBytes,
} from './size-slider';

const MB = 1024 * 1024;
const KB = 1024;

describe('size-slider continuous logarithmic mapping', () => {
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

  it('preserves exact endpoints and varies smoothly without snapping near milestones', () => {
    const minBytes = 1.2 * MB;
    const maxBytes = 39.8 * MB;

    expect(sliderPositionToBytes(0, minBytes, maxBytes)).toBe(minBytes);
    expect(sliderPositionToBytes(SLIDER_STEPS, minBytes, maxBytes)).toBe(maxBytes);

    const pos10 = bytesToSliderPosition(10 * MB, minBytes, maxBytes);
    const below = sliderPositionToBytes(pos10 - 1, minBytes, maxBytes);
    const at = sliderPositionToBytes(pos10, minBytes, maxBytes);
    const above = sliderPositionToBytes(pos10 + 1, minBytes, maxBytes);

    expect(below).toBeLessThan(at);
    expect(at).toBeLessThan(above);
  });

  it('is strictly monotonic across all slider positions on small GIFs', () => {
    const minBytes = 80 * KB;
    const maxBytes = 900 * KB;

    let prev = sliderPositionToBytes(0, minBytes, maxBytes);
    for (let pos = 1; pos <= SLIDER_STEPS; pos++) {
      const next = sliderPositionToBytes(pos, minBytes, maxBytes);
      expect(next).toBeGreaterThan(prev);
      prev = next;
    }
    expect(prev).toBe(maxBytes);
  });
});
