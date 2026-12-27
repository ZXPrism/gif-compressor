export const SLIDER_STEPS = 1000;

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

/**
 * Convert a continuous slider position `[0, SLIDER_STEPS]` into bytes along the logarithmic curve,
 * preserving exact endpoints without snapping.
 */
export function sliderPositionToBytes(pos: number, minBytes: number, maxBytes: number): number {
  if (pos <= 0) {
    return minBytes;
  }
  if (pos >= SLIDER_STEPS) {
    return maxBytes;
  }

  const raw = logFractionToRawBytes(pos / SLIDER_STEPS, minBytes, maxBytes);
  return Math.max(minBytes, Math.min(maxBytes, Math.round(raw)));
}

export function bytesToSliderPosition(bytes: number, minBytes: number, maxBytes: number): number {
  return Math.round(bytesToLogFraction(bytes, minBytes, maxBytes) * SLIDER_STEPS);
}
