import { describe, expect, it } from 'vitest';

import { histogramL1Distance, segmentScenesFromSignatures } from './scene-detector';

function makePeakSig(binIndex: number): Float32Array {
  const sig = new Float32Array(64);
  sig[binIndex] = 1.0;
  return sig;
}

describe('scene-detector', () => {
  it('detects abrupt color scene cuts and flags divergent scenes for local palettes', () => {
    const sigs: Float32Array[] = [];
    for (let i = 0; i < 20; i++) sigs.push(makePeakSig(3)); // Blue scene
    for (let i = 0; i < 20; i++) sigs.push(makePeakSig(48)); // Red scene
    for (let i = 0; i < 20; i++) sigs.push(makePeakSig(12)); // Green scene

    const scenes = segmentScenesFromSignatures(sigs);
    expect(scenes).toHaveLength(3);
    expect(scenes[0]?.startFrame).toBe(0);
    expect(scenes[0]?.endFrame).toBe(20);
    expect(scenes[0]?.useLocalPalette).toBe(false);

    expect(scenes[1]?.startFrame).toBe(20);
    expect(scenes[1]?.endFrame).toBe(40);
    expect(scenes[1]?.useLocalPalette).toBe(true);

    expect(scenes[2]?.startFrame).toBe(40);
    expect(scenes[2]?.endFrame).toBe(60);
    expect(scenes[2]?.useLocalPalette).toBe(true);
  });

  it('keeps continuous single-scene GIFs as one global-palette scene', () => {
    const sigs: Float32Array[] = [];
    for (let i = 0; i < 60; i++) {
      const s = new Float32Array(64);
      const t = i / 60;
      s[10] = 0.6 - 0.1 * t;
      s[11] = 0.4 + 0.1 * t;
      sigs.push(s);
    }

    const scenes = segmentScenesFromSignatures(sigs);
    expect(scenes).toHaveLength(1);
    expect(scenes[0]?.useLocalPalette).toBe(false);
    expect(
      histogramL1Distance(sigs[0] ?? new Float32Array(64), sigs[59] ?? new Float32Array(64)),
    ).toBeLessThan(0.2);
  });
});
