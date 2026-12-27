const KB = 1024;
const MB = 1024 * 1024;

export const SLIDER_STEPS = 1000;

export interface SliderDetent {
  readonly bytes: number;
  readonly pct: number;
}

// Canonical 1-2-5 logarithmic milestones (naturally evenly spaced on a log track)
const MILESTONE_BYTES: readonly number[] = [
  100 * KB,
  200 * KB,
  500 * KB,
  1 * MB,
  2 * MB,
  5 * MB,
  10 * MB,
  20 * MB,
  50 * MB,
  100 * MB,
];

function safeRatio(minBytes: number, maxBytes: number): number {
  return Math.max(1.0001, maxBytes / Math.max(1, minBytes));
}

/** Map a byte value inside `[minBytes, maxBytes]` to normalized `[0, 1]` on a logarithmic curve. */
export function bytesToLogFraction(bytes: number, minBytes: number, maxBytes: number): number {
  if (maxBytes <= minBytes) {
    return 1;
  }
  const clamped = Math.max(minBytes, Math.min(maxBytes, bytes));
  const ratio = safeRatio(minBytes, maxBytes);
  return Math.max(0, Math.min(1, Math.log(clamped / minBytes) / Math.log(ratio)));
}

/** Map normalized `[0, 1]` on a logarithmic curve back to raw bytes. */
export function logFractionToRawBytes(
  fraction: number,
  minBytes: number,
  maxBytes: number,
): number {
  if (maxBytes <= minBytes) {
    return maxBytes;
  }
  const t = Math.max(0, Math.min(1, fraction));
  return minBytes * Math.pow(safeRatio(minBytes, maxBytes), t);
}

/** Pick a clean human-friendly rounding increment aligned with the displayed unit (MB or KB). */
export function getCleanStepBytes(bytes: number, useMbUnit: boolean): number {
  if (useMbUnit) {
    if (bytes < 5 * MB) {
      return Math.round(0.05 * MB);
    }
    if (bytes < 15 * MB) {
      return Math.round(0.1 * MB);
    }
    return Math.round(0.25 * MB);
  }
  if (bytes < 200 * KB) {
    return 5 * KB;
  }
  if (bytes < 600 * KB) {
    return 10 * KB;
  }
  return 25 * KB;
}

/** Compute non-overlapping clean round detents strictly inside `[minBytes, maxBytes]`. */
export function computeSliderDetents(minBytes: number, maxBytes: number): readonly SliderDetent[] {
  if (maxBytes <= minBytes) {
    return [];
  }
  const detents: SliderDetent[] = [];
  let lastPct = -100;

  for (const m of MILESTONE_BYTES) {
    if (m <= minBytes || m >= maxBytes) {
      continue;
    }
    const pct = bytesToLogFraction(m, minBytes, maxBytes) * 100;
    if (pct < 7 || pct > 93) {
      continue;
    }
    if (pct - lastPct < 10) {
      continue;
    }
    detents.push({ bytes: m, pct });
    lastPct = pct;
  }

  return detents;
}

/**
 * Convert an integer slider position `[0, SLIDER_STEPS]` into a clean byte target:
 * exact endpoints, subtle magnetic snap near round detents, and magnitude-aware clean rounding.
 */
export function sliderPositionToBytes(
  pos: number,
  minBytes: number,
  maxBytes: number,
  useMbUnit: boolean,
  detents: readonly SliderDetent[],
): number {
  if (pos <= 0) {
    return minBytes;
  }
  if (pos >= SLIDER_STEPS) {
    return maxBytes;
  }

  const pct = (pos / SLIDER_STEPS) * 100;
  for (const d of detents) {
    if (Math.abs(pct - d.pct) <= 1.2) {
      return d.bytes;
    }
  }

  const raw = logFractionToRawBytes(pos / SLIDER_STEPS, minBytes, maxBytes);
  const step = getCleanStepBytes(raw, useMbUnit);
  const snapped = Math.round(raw / step) * step;
  return Math.max(minBytes, Math.min(maxBytes, snapped));
}

export function bytesToSliderPosition(bytes: number, minBytes: number, maxBytes: number): number {
  return Math.round(bytesToLogFraction(bytes, minBytes, maxBytes) * SLIDER_STEPS);
}
