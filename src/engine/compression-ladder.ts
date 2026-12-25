import type {
  CurveSample,
  GifFrameMeta,
  LadderPoint,
  PredictedSpec,
  QualityPriority,
} from '../types/gif';

export const PROBE_U_VALUES: readonly number[] = [0.0, 0.14, 0.28, 0.42, 0.56, 0.7, 0.85, 1.0];

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * Math.max(0, Math.min(1, t));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Compute output dimensions preserving aspect ratio, aligned to even numbers when possible
 * and clamped to a clean minimum floor (>= 32px unless source is smaller).
 */
export function computeScaledDimensions(
  srcW: number,
  srcH: number,
  scale: number,
): { width: number; height: number } {
  if (scale >= 0.995) {
    return { width: srcW, height: srcH };
  }
  const minW = Math.min(srcW, 48);
  const minH = Math.min(srcH, 48);
  const rawW = Math.max(minW, Math.round(srcW * scale));
  const rawH = Math.max(minH, Math.round(srcH * scale));
  // Prefer even dimensions for cleaner scaling / browser compositing
  const width = rawW > minW && rawW % 2 === 1 ? rawW - 1 : rawW;
  const height = rawH > minH && rawH % 2 === 1 ? rawH - 1 : rawH;
  return { width: Math.max(1, width), height: Math.max(1, height) };
}

/**
 * Map a monotonic 1D quality compression index `u ∈ [0, 1]` and user priority mode
 * onto SSIM-optimal compression parameters:
 *   - Keeps temporal deadband (`tauTemp`) in the noise-floor sweet spot (<= 0.020) so static
 *     background jitter vanishes without smearing moving waves/edges.
 *   - Keeps Lossy LZW (`lambdaLossy`) moderate (<= 0.056) to save bytes without horizontal streaks.
 *   - Scales flat-region-gated 8x8 Bayer ordered dithering to palette step size to eliminate
 *     gradient contour banding while keeping solid UI regions clean.
 *   - Uses crisp Mitchell-Netravali downscaling + rich 128-256 color palettes longer before
 *     dropping to 64/32 colors.
 */
export function evaluateLadder(
  uRaw: number,
  priority: QualityPriority,
  frameCount: number,
): LadderPoint {
  const u = Math.max(0, Math.min(1, uRaw));

  // 1. Temporal stabilization (Oklab ΔE) — strictly capped to prevent moving-edge ghosting
  const maxTau = priority === 'sharp' ? 0.026 : 0.02;
  const tauTemp = u <= 0.01 ? 0 : lerp(0.006, maxTau, smoothstep(0.01, 0.75, u));

  // 2. Perceptual Lossy LZW threshold (Oklab ΔE) — kept in high-SSIM perceptual zone
  const lambdaLossy =
    u <= 0.01
      ? 0
      : lerp(0.008, 0.032, smoothstep(0.01, 0.6, u)) + lerp(0.0, 0.024, smoothstep(0.6, 1.0, u));

  // 3. Palette table size — keep 128-256 colors longer (clean Mitchell scale beats 64-color banding)
  let tableSize = 256;
  if (priority === 'sharp') {
    if (u >= 0.92) tableSize = 16;
    else if (u >= 0.78) tableSize = 32;
    else if (u >= 0.58) tableSize = 64;
    else if (u >= 0.3) tableSize = 128;
  } else {
    if (u >= 0.94) tableSize = 16;
    else if (u >= 0.84) tableSize = 32;
    else if (u >= 0.64) tableSize = 64;
    else if (u >= 0.28) tableSize = 128;
  }

  // 4. Subtle luminance-primary 8x8 Bayer ordered dither (calibrated to FFmpeg bayer_scale=4..5:
  //    eliminates gradient banding without injecting chroma checkerboard noise or inflating LZW!)
  const baseDither =
    tableSize >= 256 ? 0.008 : tableSize >= 128 ? 0.011 : tableSize >= 64 ? 0.014 : 0.018;
  const ditherStrength = priority === 'sharp' ? baseDither * 0.6 : baseDither;

  // 5 & 6. Priority-aware FPS thinning vs crisp Mitchell-Netravali downscaling
  let fpsKeep = 1.0;
  let scale = 1.0;

  if (priority === 'sharp') {
    // Keep native resolution as long as possible; shed FPS earlier
    if (frameCount > 6) {
      fpsKeep = lerp(1.0, 0.28, smoothstep(0.2, 0.95, u));
    }
    scale = lerp(1.0, 0.36, smoothstep(0.56, 1.0, u));
  } else if (priority === 'smooth') {
    // Keep full frame rate as long as possible; downscale earlier
    if (frameCount > 8) {
      fpsKeep = lerp(1.0, 0.45, smoothstep(0.66, 1.0, u));
    }
    scale = lerp(1.0, 0.26, smoothstep(0.14, 1.0, u));
  } else {
    // Balanced Pareto mix: crisp Mitchell downscale starts gently at u=0.16 so we preserve
    // rich 128-256 color palettes and high SSIM instead of heavy lossy smearing
    if (frameCount > 6) {
      fpsKeep = lerp(1.0, 0.32, smoothstep(0.28, 0.98, u));
    }
    scale = lerp(1.0, 0.28, smoothstep(0.16, 1.0, u));
  }

  return {
    u,
    tauTemp,
    lambdaLossy,
    tableSize,
    maxOpaqueColors: tableSize - 1,
    ditherStrength,
    fpsKeep,
    scale,
  };
}

export interface FrameKeepDecision {
  readonly keepMask: Uint8Array;
  readonly adjustedDelayCs: Uint16Array;
  readonly keptCount: number;
}

/**
 * Content-adaptive frame thinning that preserves total GIF duration exactly.
 * Always keeps frame 0, prefers dropping low-byte-delta frames within local windows,
 * and caps consecutive drops so motion never stutters.
 */
export function selectKeptFrames(
  frames: readonly GifFrameMeta[],
  fpsKeep: number,
): FrameKeepDecision {
  const n = frames.length;
  const keepMask = new Uint8Array(n);
  const adjustedDelayCs = new Uint16Array(n);

  if (n === 0) {
    return { keepMask, adjustedDelayCs, keptCount: 0 };
  }

  for (let i = 0; i < n; i++) {
    const d = frames[i]?.delayCs ?? 10;
    adjustedDelayCs[i] = d < 2 ? 10 : d;
  }

  if (fpsKeep >= 0.99 || n <= 2) {
    keepMask.fill(1);
    return { keepMask, adjustedDelayCs, keptCount: n };
  }

  const targetKept = Math.max(2, Math.round(n * Math.max(0.15, Math.min(1, fpsKeep))));
  const toDrop = n - targetKept;

  if (toDrop <= 0) {
    keepMask.fill(1);
    return { keepMask, adjustedDelayCs, keptCount: n };
  }

  // Max consecutive drops scales cleanly with keep ratio (prevents jarring freezes)
  const maxConsecDrop = Math.max(1, Math.min(4, Math.ceil(1 / Math.max(0.2, fpsKeep)) - 1));
  keepMask.fill(1);

  // Score candidate droppable frames (1..n-1): lower byte density = lower visual motion change
  const candidates: { idx: number; score: number }[] = [];
  for (let i = 1; i < n; i++) {
    const f = frames[i];
    if (!f) {
      continue;
    }
    // Slight periodic tie-breaker spreads drops evenly across uniform-motion sequences
    const jitter = ((i * 2654435761) >>> 24) * 0.001;
    candidates.push({ idx: i, score: f.dataLen + jitter });
  }
  candidates.sort((a, b) => a.score - b.score);

  let dropped = 0;
  for (const cand of candidates) {
    if (dropped >= toDrop) {
      break;
    }
    const idx = cand.idx;
    // Check consecutive dropped run around `idx`
    let leftRun = 0;
    for (let j = idx - 1; j >= 1 && keepMask[j] === 0; j--) {
      leftRun++;
    }
    let rightRun = 0;
    for (let j = idx + 1; j < n && keepMask[j] === 0; j++) {
      rightRun++;
    }
    if (leftRun + 1 + rightRun <= maxConsecDrop) {
      keepMask[idx] = 0;
      dropped++;
    }
  }

  // Fallback pass if strict consecutive cap left remaining drops needed for aggressive ratios
  if (dropped < toDrop) {
    const stride = n / targetKept;
    keepMask.fill(0);
    keepMask[0] = 1;
    for (let k = 1; k < targetKept; k++) {
      const idx = Math.min(n - 1, Math.round(k * stride));
      keepMask[idx] = 1;
    }
  }

  // Accumulate every dropped frame's delay onto the preceding kept frame so duration is exact
  let lastKept = 0;
  let keptCount = 0;
  for (let i = 0; i < n; i++) {
    if (keepMask[i] === 1) {
      lastKept = i;
      keptCount++;
    } else {
      const merged = (adjustedDelayCs[lastKept] ?? 10) + (adjustedDelayCs[i] ?? 10);
      adjustedDelayCs[lastKept] = Math.min(65535, merged);
      adjustedDelayCs[i] = 0;
    }
  }

  return { keepMask, adjustedDelayCs, keptCount };
}

/**
 * Invert an empirical `CurveSample[]` to find the minimum compression aggressiveness `u*`
 * whose predicted size fits under `targetBytes` (using log-linear interpolation on a
 * monotonically non-increasing envelope).
 */
export function solveUForTarget(
  samples: readonly CurveSample[],
  targetBytes: number,
  priority: QualityPriority,
  srcW: number,
  srcH: number,
  frameCount: number,
  avgFps: number,
): PredictedSpec {
  if (samples.length === 0) {
    const params = evaluateLadder(0.5, priority, frameCount);
    const dims = computeScaledDimensions(srcW, srcH, params.scale);
    return {
      u: 0.5,
      params,
      estimatedBytes: targetBytes,
      outWidth: dims.width,
      outHeight: dims.height,
      outFps: Math.max(1, Math.round(avgFps * params.fpsKeep * 10) / 10),
    };
  }

  // Build sorted, strictly non-increasing byte envelope
  const sorted = [...samples].sort((a, b) => a.u - b.u);
  const envBytes: number[] = [];
  let runningMin = Number.POSITIVE_INFINITY;
  for (const s of sorted) {
    runningMin = Math.min(runningMin, Math.max(1, s.estimatedBytes));
    envBytes.push(runningMin);
  }

  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  if (!first || !last) {
    throw new Error('Unexpected empty curve samples');
  }

  // If even lossless baseline fits under target, use u = 0!
  const firstBytes = envBytes[0] ?? first.estimatedBytes;
  if (targetBytes >= firstBytes) {
    return {
      u: first.u,
      params: first.params,
      estimatedBytes: Math.round(firstBytes),
      outWidth: first.outWidth,
      outHeight: first.outHeight,
      outFps: first.outFps,
    };
  }

  // If target is below our strongest ladder point, clamp to u = 1.0
  const lastBytes = envBytes[envBytes.length - 1] ?? last.estimatedBytes;
  if (targetBytes <= lastBytes) {
    return {
      u: last.u,
      params: last.params,
      estimatedBytes: Math.round(lastBytes),
      outWidth: last.outWidth,
      outHeight: last.outHeight,
      outFps: last.outFps,
    };
  }

  // Log-linear interpolation between the bracketing samples
  let solvedU = last.u;
  for (let i = 0; i < sorted.length - 1; i++) {
    const s0 = sorted[i];
    const s1 = sorted[i + 1];
    const b0 = envBytes[i];
    const b1 = envBytes[i + 1];
    if (!s0 || !s1 || b0 === undefined || b1 === undefined) {
      continue;
    }
    if (targetBytes <= b0 && targetBytes >= b1) {
      if (b0 <= b1 + 1) {
        solvedU = s1.u;
      } else {
        const log0 = Math.log(b0);
        const log1 = Math.log(b1);
        const logT = Math.log(Math.max(1, targetBytes));
        const frac = Math.max(0, Math.min(1, (log0 - logT) / (log0 - log1)));
        solvedU = s0.u + (s1.u - s0.u) * frac;
      }
      break;
    }
  }

  const params = evaluateLadder(solvedU, priority, frameCount);
  const dims = computeScaledDimensions(srcW, srcH, params.scale);
  return {
    u: solvedU,
    params,
    estimatedBytes: Math.round(targetBytes),
    outWidth: dims.width,
    outHeight: dims.height,
    outFps: Math.max(1, Math.round(avgFps * params.fpsKeep * 10) / 10),
  };
}
