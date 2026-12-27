import type { GifScanInfo, LadderPoint } from '../types/gif';

export interface BurstWindow {
  /** Frame index where this consecutive burst starts */
  readonly startFrame: number;
  /** Number of consecutive frames in this burst */
  readonly length: number;
  /** Sum of original compressed frame bytes for frames in this burst */
  readonly origBytes: number;
}

export interface BurstPlan {
  readonly windows: readonly BurstWindow[];
  /** Flat ordered list of unique source frame indices to snapshot on GPU */
  readonly snapshotFrameIndices: readonly number[];
  /** For each snapshot slot: true if it is the start of a burst (keyframe), false if delta */
  readonly isBurstStart: readonly boolean[];
  /** Total original compressed bytes across all burst frames */
  readonly totalBurstOrigBytes: number;
  /** Sum of original bytes of delta frames (non-start frames) in all bursts */
  readonly deltaOrigBytes: number;
  /** Sum of original bytes of burst-start frames in all bursts */
  readonly startOrigBytes: number;
}

/**
 * Select 1..4 stratified consecutive frame bursts spread across the GIF timeline.
 * Consecutive bursts accurately measure inter-frame temporal stabilization & dirty-rect savings.
 * Respects `maxSnapshots` so burst VRAM never exceeds the GPU buffer budget.
 */
export function selectStratifiedBursts(scan: GifScanInfo, maxSnapshots: number): BurstPlan {
  const n = scan.frameCount;
  const clampedMax = Math.max(2, Math.min(24, maxSnapshots));

  if (n <= clampedMax) {
    let totalOrig = 0;
    let startOrig = 0;
    const indices: number[] = [];
    const isStart: boolean[] = [];
    for (let i = 0; i < n; i++) {
      const b = scan.frames[i]?.dataLen ?? 0;
      totalOrig += b;
      if (i === 0) {
        startOrig += b;
      }
      indices.push(i);
      isStart.push(i === 0);
    }
    return {
      windows: [{ startFrame: 0, length: n, origBytes: totalOrig }],
      snapshotFrameIndices: indices,
      isBurstStart: isStart,
      totalBurstOrigBytes: Math.max(1, totalOrig),
      deltaOrigBytes: Math.max(0, totalOrig - startOrig),
      startOrigBytes: Math.max(1, startOrig),
    };
  }

  // Pick up to 4 bursts of consecutive frames spaced evenly across the GIF,
  // strictly guaranteeing total snapshots <= clampedMax so VRAM caps are never exceeded.
  let burstCount: number;
  let burstLen: number;
  if (clampedMax <= 3) {
    burstCount = 1;
    burstLen = clampedMax;
  } else if (clampedMax < 6) {
    burstCount = 2;
    burstLen = Math.floor(clampedMax / 2);
  } else {
    burstCount = Math.min(4, Math.max(2, Math.floor(clampedMax / 5)));
    burstLen = Math.max(3, Math.min(6, Math.floor(clampedMax / burstCount)));
  }
  const windows: BurstWindow[] = [];
  const used = new Set<number>();

  for (let b = 0; b < burstCount; b++) {
    const anchor =
      burstCount === 1 ? 0 : Math.round((b / (burstCount - 1)) * Math.max(0, n - burstLen));
    const start = Math.max(0, Math.min(n - burstLen, anchor));

    // Avoid overlapping windows
    let overlaps = false;
    for (let k = start; k < start + burstLen; k++) {
      if (used.has(k)) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) {
      continue;
    }

    let origBytes = 0;
    for (let k = start; k < start + burstLen; k++) {
      used.add(k);
      origBytes += scan.frames[k]?.dataLen ?? 0;
    }
    windows.push({ startFrame: start, length: burstLen, origBytes });
  }

  windows.sort((a, b) => a.startFrame - b.startFrame);

  const snapshotFrameIndices: number[] = [];
  const isBurstStart: boolean[] = [];
  let totalBurstOrigBytes = 0;
  let startOrigBytes = 0;
  let deltaOrigBytes = 0;

  for (const w of windows) {
    for (let k = 0; k < w.length; k++) {
      const fIdx = w.startFrame + k;
      const b = scan.frames[fIdx]?.dataLen ?? 0;
      snapshotFrameIndices.push(fIdx);
      const isStart = k === 0;
      isBurstStart.push(isStart);
      totalBurstOrigBytes += b;
      if (isStart) {
        startOrigBytes += b;
      } else {
        deltaOrigBytes += b;
      }
    }
  }

  return {
    windows,
    snapshotFrameIndices,
    isBurstStart,
    totalBurstOrigBytes: Math.max(1, totalBurstOrigBytes),
    deltaOrigBytes: Math.max(0, deltaOrigBytes),
    startOrigBytes: Math.max(1, startOrigBytes),
  };
}

/**
 * Extrapolate full-GIF compressed size from encoded burst frames using byte-share weighting.
 * Separates keyframe cost (frame 0) from delta-frame cost so artificial burst keyframes
 * don't over-inflate the estimate!
 */
export function extrapolateFullGifBytes(options: {
  readonly scan: GifScanInfo;
  readonly plan: BurstPlan;
  readonly burstEncodedBytes: number;
  readonly burstKeyframeCount: number;
  readonly burstTotalFrames: number;
  readonly headerBytes: number;
  readonly fpsKeep: number;
  readonly burstAlreadyThinned?: boolean;
}): number {
  const {
    scan,
    plan,
    burstEncodedBytes,
    burstKeyframeCount,
    burstTotalFrames,
    headerBytes,
    fpsKeep,
    burstAlreadyThinned = false,
  } = options;

  if (burstTotalFrames >= scan.frameCount && (burstAlreadyThinned || fpsKeep >= 0.99)) {
    return Math.round(headerBytes + burstEncodedBytes + 1);
  }

  // Extra artificial keyframes beyond frame 0 are slightly heavier than delta frames
  const extraKeyframes = Math.max(0, burstKeyframeCount - 1);
  const effectiveBurstWeight = burstTotalFrames + extraKeyframes * 0.15;
  const correctedBurstBytes =
    effectiveBurstWeight > 0
      ? burstEncodedBytes * (burstTotalFrames / effectiveBurstWeight)
      : burstEncodedBytes;

  // Blend byte-weighted scaling (70%) with frame-count scaling (30%) for stability
  const byteRatio = scan.totalOrigFrameBytes / Math.max(1, plan.totalBurstOrigBytes);
  const frameRatio = scan.frameCount / Math.max(1, burstTotalFrames);
  const blendedScale = byteRatio * 0.7 + frameRatio * 0.3;

  const fpsFactor =
    burstAlreadyThinned || fpsKeep >= 0.99 ? 1.0 : Math.pow(Math.max(0.15, fpsKeep), 0.75);

  return Math.round(headerBytes + correctedBurstBytes * blendedScale * fpsFactor + 1);
}

/**
 * Single-pass VBV-style closed-loop rate controller across GOP chunks.
 * Locks structural parameters (resolution, FPS, palette) globally while smoothly steering
 * continuous parameters (`lambdaLossy` and `tauTemp`) within SSIM-safe envelopes so Pass 1
 * lands cleanly under target without introducing streaking or motion smear.
 */
export class ChunkRateController {
  private readonly chunkBudgets: readonly number[];
  private readonly baseLambda: number;
  private readonly baseTauTemp: number;
  private readonly maxLambda: number;
  private readonly maxTauTemp: number;

  private completedPlannedBytes = 0;
  private completedActualBytes = 0;
  private currentLambda: number;
  private currentTauTemp: number;

  public constructor(options: {
    readonly totalPayloadBudget: number;
    readonly origChunkBytes: readonly number[];
    readonly baseParams: LadderPoint;
  }) {
    const totalOrig = Math.max(
      1,
      options.origChunkBytes.reduce((sum, v) => sum + v, 0),
    );
    this.chunkBudgets = options.origChunkBytes.map((orig) =>
      Math.max(128, (options.totalPayloadBudget * orig) / totalOrig),
    );

    this.baseLambda = options.baseParams.lambdaLossy;
    this.baseTauTemp = options.baseParams.tauTemp;
    // Keep feedback actuators strictly inside SSIM-safe bounds
    this.maxLambda = Math.min(0.085, Math.max(0.035, this.baseLambda * 1.85 + 0.02));
    this.maxTauTemp = Math.min(0.028, Math.max(0.012, this.baseTauTemp * 1.45 + 0.006));
    this.currentLambda = this.baseLambda;
    this.currentTauTemp = this.baseTauTemp;
  }

  public getParamsForNextChunk(): { readonly lambdaLossy: number; readonly tauTemp: number } {
    return {
      lambdaLossy: this.currentLambda,
      tauTemp: this.currentTauTemp,
    };
  }

  public recordChunkResult(chunkIndex: number, actualEncodedBytes: number): void {
    const planned = this.chunkBudgets[chunkIndex] ?? 1024;
    this.completedPlannedBytes += planned;
    this.completedActualBytes += actualEncodedBytes;

    if (this.completedPlannedBytes <= 0) {
      return;
    }

    // Ratio > 1.0 means we are running hotter than budget -> tighten lambda & tauTemp
    // Ratio < 1.0 means we have spare budget -> relax slightly to preserve extra fidelity
    const ratio = this.completedActualBytes / this.completedPlannedBytes;
    const error = ratio - 1.0;

    if (Math.abs(error) < 0.03) {
      return;
    }

    // Damped proportional steering
    const delta = error * 0.65;
    const lambdaStep = Math.max(0.015, this.baseLambda * 0.8 + 0.015);
    const tauStep = Math.max(0.008, this.baseTauTemp * 0.6 + 0.008);

    const nextLambda = this.baseLambda + delta * lambdaStep * 2.0;
    const nextTau = this.baseTauTemp + delta * tauStep * 1.6;

    this.currentLambda = Math.max(0, Math.min(this.maxLambda, nextLambda));
    this.currentTauTemp = Math.max(0, Math.min(this.maxTauTemp, nextTau));
  }

  public getCumulativeRatio(): number {
    if (this.completedPlannedBytes <= 0) {
      return 1.0;
    }
    return this.completedActualBytes / this.completedPlannedBytes;
  }
}
