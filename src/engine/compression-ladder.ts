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
 * onto concrete compression parameters ordered by Rate-Distortion efficiency:
 *   0.00       -> lossless dirty-rect + dedup baseline
 *   0.00..0.28 -> GPU temporal stabilization + subtle Oklab lossy LZW (full res & FPS)
 *   0.28..0.60 -> stronger lossy LZW + palette trim (256->128->64) + gentle priority-biased fps/scale
 *   0.60..1.00 -> progressive downscaling, adaptive frame thinning, and 32->16 colors
 */
export function evaluateLadder(
  uRaw: number,
  priority: QualityPriority,
  frameCount: number,
): LadderPoint {
  const u = Math.max(0, Math.min(1, uRaw));

  // 1. Temporal stabilization (Oklab ΔE) — massive win on static background shimmer
  const tauTemp =
    u <= 0.01
      ? 0
      : lerp(0.008, 0.032, smoothstep(0.01, 0.35, u)) + lerp(0.0, 0.068, smoothstep(0.35, 1.0, u));

  // 2. Perceptual Lossy LZW threshold (Oklab ΔE)
  const lambdaLossy =
    u <= 0.01
      ? 0
      : lerp(0.012, 0.055, smoothstep(0.01, 0.4, u)) + lerp(0.0, 0.115, smoothstep(0.4, 1.0, u));

  // 3. Palette table size (power of 2 -> directly shrinks LZW initial code bit width!)
  let tableSize = 256;
  if (priority === 'sharp') {
    if (u >= 0.88) tableSize = 16;
    else if (u >= 0.68) tableSize = 32;
    else if (u >= 0.46) tableSize = 64;
    else if (u >= 0.24) tableSize = 128;
  } else {
    if (u >= 0.9) tableSize = 16;
    else if (u >= 0.72) tableSize = 32;
    else if (u >= 0.5) tableSize = 64;
    else if (u >= 0.3) tableSize = 128;
  }

  // 4. Ordered Bayer dither attenuates as compression increases (noise destroys LZW!)
  const ditherStrength = lerp(0.018, 0.002, smoothstep(0.0, 0.65, u));

  // 5 & 6. Priority-aware FPS thinning vs Spatial downscaling
  let fpsKeep = 1.0;
  let scale = 1.0;

  if (priority === 'sharp') {
    // Keep native resolution as long as possible; shed FPS earlier
    if (frameCount > 6) {
      fpsKeep = lerp(1.0, 0.28, smoothstep(0.22, 0.95, u));
    }
    scale = lerp(1.0, 0.35, smoothstep(0.58, 1.0, u));
  } else if (priority === 'smooth') {
    // Keep full frame rate as long as possible; downscale earlier
    if (frameCount > 8) {
      fpsKeep = lerp(1.0, 0.45, smoothstep(0.65, 1.0, u));
    }
    scale = lerp(1.0, 0.24, smoothstep(0.25, 1.0, u));
  } else {
    // Auto / Balanced Pareto trade-off
    if (frameCount > 6) {
      fpsKeep = lerp(1.0, 0.3, smoothstep(0.36, 0.98, u));
    }
    scale = lerp(1.0, 0.26, smoothstep(0.34, 1.0, u));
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
