import type { GifFrameMeta, GifScanInfo } from '../types/gif';

export interface SceneSegment {
  readonly sceneId: number;
  readonly startFrame: number;
  /** Exclusive end frame index */
  readonly endFrame: number;
  /** True if this scene's palette diverges enough from Scene 0 (GCT) to warrant its own LCT */
  readonly useLocalPalette: boolean;
  /** Normalized 64-bin 4x4x4 RGB color signature for this scene */
  readonly signature: Float32Array;
}

const BINS = 64; // 4 x 4 x 4 coarse RGB cube
const SCENE_CUT_THRESHOLD = 0.36;
const LOCAL_PALETTE_DIVERGENCE = 0.26;
const MIN_SCENE_FRAMES = 4;
const MAX_SCENES = 12;

/**
 * Compute L1 histogram distance in [0, 1] between two normalized distributions.
 */
export function histogramL1Distance(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < BINS; i++) {
    sum += Math.abs((a[i] ?? 0) - (b[i] ?? 0));
  }
  return 0.5 * sum;
}

function computeFrameSignature(
  gifBytes: Uint8Array,
  scan: GifScanInfo,
  meta: GifFrameMeta,
  subrect: Uint8Array,
  prevSig: Float32Array | null,
): Float32Array {
  const palOff = meta.lctSize > 0 ? meta.lctOffset : scan.gctOffset;
  const palSize = meta.lctSize > 0 ? meta.lctSize : scan.gctSize;
  const hist = new Float32Array(BINS);

  if (palSize === 0 || subrect.byteLength === 0) {
    return prevSig ? prevSig.slice() : hist;
  }

  // Fast strided sampling (~2048 pixels max per frame -> ~0.01ms/frame)
  const len = subrect.byteLength;
  const stride = Math.max(1, Math.floor(len / 2048));
  let total = 0;

  for (let i = 0; i < len; i += stride) {
    const idx = subrect[i] ?? 0;
    if (idx === meta.transparentIndex || idx >= palSize) {
      continue;
    }
    const p = palOff + idx * 3;
    const r = (gifBytes[p] ?? 0) >> 6;
    const g = (gifBytes[p + 1] ?? 0) >> 6;
    const b = (gifBytes[p + 2] ?? 0) >> 6;
    const bin = (r << 4) | (g << 2) | b;
    hist[bin] = (hist[bin] ?? 0) + 1;
    total++;
  }

  if (total === 0) {
    return prevSig ? prevSig.slice() : hist;
  }

  const inv = 1 / total;
  for (let i = 0; i < BINS; i++) {
    hist[i] = (hist[i] ?? 0) * inv;
  }

  // For small dirty sub-rects, blend smoothly with previous canvas signature so cursor moves don't trigger cuts
  const canvasArea = Math.max(1, scan.width * scan.height);
  const coverage = Math.min(1, (meta.width * meta.height) / canvasArea);
  if (prevSig && coverage < 0.45) {
    const w = Math.max(0.15, coverage);
    for (let i = 0; i < BINS; i++) {
      hist[i] = (prevSig[i] ?? 0) * (1 - w) + (hist[i] ?? 0) * w;
    }
  }

  return hist;
}

/**
 * Pure scene segmentation given per-frame normalized 64-bin color signatures.
 */
export function segmentScenesFromSignatures(signatures: readonly Float32Array[]): SceneSegment[] {
  const n = signatures.length;
  if (n === 0) {
    return [];
  }

  const cutPoints: number[] = [0];
  let lastCut = 0;

  for (let i = 1; i < n; i++) {
    const prev = signatures[i - 1];
    const cur = signatures[i];
    if (!prev || !cur) {
      continue;
    }
    if (i - lastCut >= MIN_SCENE_FRAMES && histogramL1Distance(prev, cur) >= SCENE_CUT_THRESHOLD) {
      cutPoints.push(i);
      lastCut = i;
    }
  }

  const buildAvgSig = (start: number, end: number): Float32Array => {
    const avg = new Float32Array(BINS);
    const count = Math.max(1, end - start);
    for (let i = start; i < end; i++) {
      const s = signatures[i];
      if (!s) {
        continue;
      }
      for (let b = 0; b < BINS; b++) {
        avg[b] = (avg[b] ?? 0) + (s[b] ?? 0);
      }
    }
    for (let b = 0; b < BINS; b++) {
      avg[b] = (avg[b] ?? 0) / count;
    }
    return avg;
  };

  const rawScenes: { start: number; end: number; sig: Float32Array }[] = [];
  for (let s = 0; s < cutPoints.length; s++) {
    const start = cutPoints[s] ?? 0;
    const end = s + 1 < cutPoints.length ? (cutPoints[s + 1] ?? n) : n;
    rawScenes.push({ start, end, sig: buildAvgSig(start, end) });
  }

  // Merge most similar adjacent scenes if an unusual strobe GIF exceeds MAX_SCENES
  while (rawScenes.length > MAX_SCENES) {
    let bestMergeIdx = 0;
    let bestDist = Number.POSITIVE_INFINITY;
    for (let i = 0; i < rawScenes.length - 1; i++) {
      const a = rawScenes[i];
      const b = rawScenes[i + 1];
      if (!a || !b) {
        continue;
      }
      const d = histogramL1Distance(a.sig, b.sig);
      if (d < bestDist) {
        bestDist = d;
        bestMergeIdx = i;
      }
    }
    const left = rawScenes[bestMergeIdx];
    const right = rawScenes[bestMergeIdx + 1];
    if (!left || !right) {
      break;
    }
    rawScenes.splice(bestMergeIdx, 2, {
      start: left.start,
      end: right.end,
      sig: buildAvgSig(left.start, right.end),
    });
  }

  // Scene 0 uses the Global Color Table; subsequent scenes earn a dedicated Local Color Table
  // only when their color gamut diverges meaningfully from Scene 0!
  const gctSig = rawScenes[0]?.sig ?? new Float32Array(BINS);
  return rawScenes.map((sc, idx) => ({
    sceneId: idx,
    startFrame: sc.start,
    endFrame: sc.end,
    useLocalPalette: idx > 0 && histogramL1Distance(sc.sig, gctSig) >= LOCAL_PALETTE_DIVERGENCE,
    signature: sc.sig,
  }));
}

/**
 * Detect abrupt visual scene cuts from decoded subrects (~1-2ms for 150 frames).
 */
export function detectGifScenes(
  gifBytes: Uint8Array,
  scan: GifScanInfo,
  decodedSubrects: readonly Uint8Array[] | null,
): SceneSegment[] {
  if (!decodedSubrects || scan.frameCount < MIN_SCENE_FRAMES * 2) {
    return [
      {
        sceneId: 0,
        startFrame: 0,
        endFrame: scan.frameCount,
        useLocalPalette: false,
        signature: new Float32Array(BINS),
      },
    ];
  }

  const signatures: Float32Array[] = new Array<Float32Array>(scan.frameCount);
  let prevSig: Float32Array | null = null;
  for (let i = 0; i < scan.frameCount; i++) {
    const meta = scan.frames[i];
    const sub = decodedSubrects[i];
    if (!meta || !sub) {
      signatures[i] = prevSig ? prevSig.slice() : new Float32Array(BINS);
      continue;
    }
    const sig = computeFrameSignature(gifBytes, scan, meta, sub, prevSig);
    signatures[i] = sig;
    prevSig = sig;
  }

  return segmentScenesFromSignatures(signatures);
}
