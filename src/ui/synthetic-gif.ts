import type { GifCompressorEngine } from '../engine/compressor';
import type { FrameEncodeDescriptor } from '../types/gif';

export interface SyntheticPreset {
  readonly name: string;
  readonly width: number;
  readonly height: number;
  readonly frames: number;
  readonly delayCs: number;
}

export const SYNTHETIC_PRESETS: Record<'demo' | 'heavy', SyntheticPreset> = {
  demo: {
    name: 'sample-motion-640x360.gif',
    width: 640,
    height: 360,
    frames: 60,
    delayCs: 4,
  },
  heavy: {
    name: 'stress-test-800x450-180f.gif',
    width: 800,
    height: 450,
    frames: 180,
    delayCs: 3,
  },
};

/**
 * Generate a realistic animated GIF (moving gradients, crisp UI overlay bar, subtle dither noise)
 * directly in the browser using our multi-worker WASM encoder so the POC can be benchmarked
 * immediately without hunting for a large test file.
 */
export async function generateSyntheticGif(
  engine: GifCompressorEngine,
  preset: SyntheticPreset,
): Promise<{ fileName: string; bytes: Uint8Array }> {
  const { width, height, frames, delayCs } = preset;
  const paletteRgb = new Uint8Array(256 * 3);

  // Rich 255-color palette: smooth sky/ocean/plasma tones + crisp UI accents
  for (let i = 0; i < 255; i++) {
    const t = i / 254;
    const r = Math.round(128 + 124 * Math.sin(t * Math.PI * 2.4 + 0.2));
    const g = Math.round(128 + 124 * Math.sin(t * Math.PI * 2.4 + 2.1));
    const b = Math.round(128 + 124 * Math.sin(t * Math.PI * 2.4 + 4.0));
    paletteRgb[i * 3] = Math.max(0, Math.min(255, r));
    paletteRgb[i * 3 + 1] = Math.max(0, Math.min(255, g));
    paletteRgb[i * 3 + 2] = Math.max(0, Math.min(255, b));
  }

  const header = engine.getMainCodec().buildHeader(width, height, paletteRgb, 256, 255, 0, true);
  const workers = engine.getWorkerPool();
  const chunkSize = Math.max(4, Math.ceil(frames / workers.concurrency));
  const chunkJobs: Promise<Uint8Array>[] = [];

  for (let start = 0; start < frames; start += chunkSize) {
    const end = Math.min(frames, start + chunkSize);
    const count = end - start;
    const framePixels = width * height;
    const chunkBuf = new Uint8Array(count * framePixels);
    const descs: FrameEncodeDescriptor[] = [];

    for (let k = 0; k < count; k++) {
      const f = start + k;
      const base = k * framePixels;
      const phase = (f / frames) * Math.PI * 2;
      const orbX = width * (0.5 + 0.32 * Math.cos(phase));
      const orbY = height * (0.5 + 0.28 * Math.sin(phase * 2));
      const orb2X = width * (0.5 + 0.25 * Math.sin(phase * 1.5 + 1.0));
      const orb2Y = height * (0.5 + 0.22 * Math.cos(phase + 0.7));

      // Deliberately add mild film-grain/dither shimmer like real screen/video GIF captures!
      let seed = (f + 1) * 2654435761;
      for (let y = 0; y < height; y++) {
        const rowOff = base + y * width;
        const isHudBar = y >= height - 38 && y <= height - 14;
        const dy1 = y - orbY;
        const dy2 = y - orb2Y;

        for (let x = 0; x < width; x++) {
          seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
          const grain = ((seed >>> 24) & 7) - 3;

          if (isHudBar && x >= 24 && x <= width - 24) {
            const progressX = 24 + Math.floor(((width - 48) * f) / Math.max(1, frames - 1));
            chunkBuf[rowOff + x] = x <= progressX ? 210 : 12;
            continue;
          }

          const dx1 = x - orbX;
          const dx2 = x - orb2X;
          const d1 = Math.sqrt(dx1 * dx1 + dy1 * dy1);
          const d2 = Math.sqrt(dx2 * dx2 + dy2 * dy2);

          let val: number;
          if (d1 < 64) {
            val = Math.floor(200 + (64 - d1) * 0.8);
          } else if (d2 < 46) {
            val = Math.floor(60 + (46 - d2) * 1.4);
          } else {
            // Flowing background waves + mild camera/dither noise
            const wave =
              Math.sin((x + f * 3) * 0.024) * 38 +
              Math.cos((y - f * 2) * 0.028) * 34 +
              Math.sin((x + y) * 0.015 + phase) * 28;
            val = Math.floor(115 + wave + grain);
          }
          chunkBuf[rowOff + x] = Math.max(0, Math.min(254, val));
        }
      }

      descs.push({
        frameBaseOffset: base,
        srcStride: width,
        left: 0,
        top: 0,
        width,
        height,
        delayCs,
        disposal: 1,
        embedLct: false,
      });
    }

    chunkJobs.push(workers.encodeChunk(chunkBuf, descs, paletteRgb, 256, 255, 0.0, true));
  }

  const encodedChunks = await Promise.all(chunkJobs);
  let totalBytes = header.byteLength + 1;
  for (const c of encodedChunks) {
    totalBytes += c.byteLength;
  }

  const out = new Uint8Array(totalBytes);
  let cursor = 0;
  out.set(header, cursor);
  cursor += header.byteLength;
  for (const c of encodedChunks) {
    out.set(c, cursor);
    cursor += c.byteLength;
  }
  out[cursor] = 0x3b;

  return { fileName: preset.name, bytes: out };
}
