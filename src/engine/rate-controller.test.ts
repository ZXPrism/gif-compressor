import { describe, expect, it } from 'vitest';

import type { CurveSample, GifFrameMeta, GifScanInfo } from '../types/gif';
import {
  computeScaledDimensions,
  evaluateLadder,
  PROBE_U_VALUES,
  selectKeptFrames,
  solveUForTarget,
} from './compression-ladder';
import {
  ChunkRateController,
  extrapolateFullGifBytes,
  selectStratifiedBursts,
} from './rate-controller';

function makeMockScan(frameCount: number, frameBytes = 10_000): GifScanInfo {
  const frames: GifFrameMeta[] = [];
  for (let i = 0; i < frameCount; i++) {
    frames.push({
      index: i,
      left: 0,
      top: 0,
      width: 640,
      height: 360,
      disposal: 1,
      interlaced: false,
      lzwMinCodeSize: 8,
      transparentIndex: 255,
      delayCs: 4,
      lctOffset: 0,
      lctSize: 0,
      dataOffset: 1000 + i * frameBytes,
      dataLen: frameBytes + (i % 5) * 800,
    });
  }
  const totalOrigFrameBytes = frames.reduce((s, f) => s + f.dataLen, 0);
  return {
    width: 640,
    height: 360,
    gctOffset: 13,
    gctSize: 256,
    bgIndex: 0,
    loopCount: 0,
    frameCount,
    totalOrigFrameBytes,
    totalSubrectPixels: frameCount * 640 * 360,
    totalDurationMs: frameCount * 40,
    avgFps: 25,
    fileBytes: totalOrigFrameBytes + 900,
    frames,
  };
}

describe('compression-ladder', () => {
  it('monotonically increases aggressiveness across u ∈ [0, 1]', () => {
    for (const priority of ['auto', 'sharp', 'smooth'] as const) {
      let prevTau = -1;
      let prevLambda = -1;
      let prevScale = 2;
      let prevFps = 2;
      let prevTable = 512;

      for (const u of PROBE_U_VALUES) {
        const p = evaluateLadder(u, priority, 120);
        expect(p.tauTemp).toBeGreaterThanOrEqual(prevTau);
        expect(p.lambdaLossy).toBeGreaterThanOrEqual(prevLambda);
        expect(p.scale).toBeLessThanOrEqual(prevScale);
        expect(p.fpsKeep).toBeLessThanOrEqual(prevFps);
        expect(p.tableSize).toBeLessThanOrEqual(prevTable);
        prevTau = p.tauTemp;
        prevLambda = p.lambdaLossy;
        prevScale = p.scale;
        prevFps = p.fpsKeep;
        prevTable = p.tableSize;
      }
    }
  });

  it('preserves exact total playback duration when thinning frames', () => {
    const scan = makeMockScan(80);
    const origTotalCs = scan.frames.reduce((sum, f) => sum + f.delayCs, 0);

    for (const fpsKeep of [1.0, 0.75, 0.5, 0.3]) {
      const decision = selectKeptFrames(scan.frames, fpsKeep);
      expect(decision.keepMask[0]).toBe(1);
      let newTotalCs = 0;
      for (let i = 0; i < scan.frameCount; i++) {
        if (decision.keepMask[i] === 1) {
          newTotalCs += decision.adjustedDelayCs[i] ?? 0;
        }
      }
      expect(newTotalCs).toBe(origTotalCs);
    }
  });

  it('interpolates u accurately via log-linear curve inversion', () => {
    const samples: CurveSample[] = [0.0, 0.25, 0.5, 0.75, 1.0].map((u) => {
      const params = evaluateLadder(u, 'auto', 100);
      const dims = computeScaledDimensions(640, 360, params.scale);
      // Exponential decay from 20MB down to 1MB
      const estimatedBytes = Math.round(20_000_000 * Math.pow(0.05, u));
      return {
        u,
        params,
        estimatedBytes,
        outWidth: dims.width,
        outHeight: dims.height,
        outFps: Math.round(25 * params.fpsKeep * 10) / 10,
      };
    });

    const pred = solveUForTarget(samples, 5_000_000, 'auto', 640, 360, 100, 25);
    // 20M * 0.05^u = 5M => u = ln(0.25)/ln(0.05) ≈ 0.4627
    expect(pred.u).toBeGreaterThan(0.42);
    expect(pred.u).toBeLessThan(0.5);
  });
});

describe('rate-controller', () => {
  it('selects stratified non-overlapping bursts within snapshot cap', () => {
    const scan = makeMockScan(240);
    const plan = selectStratifiedBursts(scan, 20);
    expect(plan.snapshotFrameIndices.length).toBeLessThanOrEqual(20);
    expect(plan.windows.length).toBeGreaterThanOrEqual(2);
    expect(plan.isBurstStart[0]).toBe(true);

    // Ensure indices are strictly increasing
    for (let i = 1; i < plan.snapshotFrameIndices.length; i++) {
      expect(plan.snapshotFrameIndices[i] ?? 0).toBeGreaterThan(
        plan.snapshotFrameIndices[i - 1] ?? -1,
      );
    }

    // Strictly respect small snapshot caps (e.g. 4K VRAM ceilings)
    for (const cap of [2, 3, 4, 5, 6, 8, 12, 24]) {
      const capped = selectStratifiedBursts(scan, cap);
      expect(capped.snapshotFrameIndices.length).toBeLessThanOrEqual(cap);
      expect(capped.snapshotFrameIndices.length).toBeGreaterThanOrEqual(2);
    }
  });

  it('extrapolates full GIF bytes cleanly from burst probe', () => {
    const scan = makeMockScan(100, 10_000);
    const plan = selectStratifiedBursts(scan, 20);
    // Suppose probe compressed burst to 50% of its original bytes
    const est = extrapolateFullGifBytes({
      scan,
      plan,
      burstEncodedBytes: Math.round(plan.totalBurstOrigBytes * 0.5),
      burstKeyframeCount: plan.windows.length,
      burstTotalFrames: plan.snapshotFrameIndices.length,
      headerBytes: 800,
      fpsKeep: 1.0,
    });
    // Should land reasonably close to 50% of totalOrigFrameBytes (~550KB)
    expect(est).toBeGreaterThan(350_000);
    expect(est).toBeLessThan(700_000);
  });

  it('steers lambda and tauTemp tighter when chunks run over budget', () => {
    const baseParams = evaluateLadder(0.35, 'auto', 120);
    const ctrl = new ChunkRateController({
      totalPayloadBudget: 400_000,
      origChunkBytes: [100_000, 100_000, 100_000, 100_000],
      baseParams,
    });

    const initial = ctrl.getParamsForNextChunk();
    // Chunk 0 runs 35% hotter than its 100KB budget
    ctrl.recordChunkResult(0, 135_000);
    const tightened = ctrl.getParamsForNextChunk();

    expect(tightened.lambdaLossy).toBeGreaterThan(initial.lambdaLossy);
    expect(tightened.tauTemp).toBeGreaterThan(initial.tauTemp);
    expect(ctrl.getCumulativeRatio()).toBeCloseTo(1.35, 2);
  });
});
