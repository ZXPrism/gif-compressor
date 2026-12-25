export interface GifFrameMeta {
  readonly index: number;
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
  readonly disposal: number;
  readonly interlaced: boolean;
  readonly lzwMinCodeSize: number;
  /** -1 if no transparency, otherwise 0..255 */
  readonly transparentIndex: number;
  /** Frame delay in centiseconds (1 cs = 10ms) */
  readonly delayCs: number;
  readonly lctOffset: number;
  readonly lctSize: number;
  readonly dataOffset: number;
  readonly dataLen: number;
}

export interface GifScanInfo {
  readonly width: number;
  readonly height: number;
  readonly gctOffset: number;
  readonly gctSize: number;
  readonly bgIndex: number;
  readonly loopCount: number;
  readonly frameCount: number;
  readonly totalOrigFrameBytes: number;
  readonly totalSubrectPixels: number;
  readonly totalDurationMs: number;
  readonly avgFps: number;
  readonly fileBytes: number;
  readonly frames: readonly GifFrameMeta[];
}

export type QualityPriority = 'auto' | 'sharp' | 'smooth';

export interface LadderPoint {
  /** Normalized compression aggressiveness in [0, 1] */
  readonly u: number;
  /** Oklab perceptual temporal deadband threshold (0 = off, ~0.01..0.11) */
  readonly tauTemp: number;
  /** Oklab perceptual Lossy LZW threshold (0 = lossless, ~0.01..0.16) */
  readonly lambdaLossy: number;
  /** Total color table size (power of 2: 256, 128, 64, 32, 16) */
  readonly tableSize: number;
  /** Opaque colors available (tableSize - 1, leaving 1 slot for transparency) */
  readonly maxOpaqueColors: number;
  /** Temporally stable ordered Bayer dither amplitude in Oklab units */
  readonly ditherStrength: number;
  /** Fraction of frames kept in (0, 1] */
  readonly fpsKeep: number;
  /** Spatial scale factor in (0, 1] */
  readonly scale: number;
}

export interface CurveSample {
  readonly u: number;
  readonly params: LadderPoint;
  readonly estimatedBytes: number;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly outFps: number;
}

export interface ProbeReport {
  readonly samples: readonly CurveSample[];
  readonly probeMs: number;
  readonly decodeMs: number;
  readonly scanMs: number;
  readonly paletteMs: number;
  readonly cachedSubrects: boolean;
  readonly minEstimatedBytes: number;
  readonly maxEstimatedBytes: number;
}

export interface PredictedSpec {
  readonly u: number;
  readonly params: LadderPoint;
  readonly estimatedBytes: number;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly outFps: number;
}

export interface CompressionTimings {
  readonly scanMs: number;
  readonly decodeMs: number;
  readonly probeMs: number;
  readonly gpuMs: number;
  readonly encodeMs: number;
  readonly overshootFixMs: number;
  readonly muxMs: number;
  readonly totalMs: number;
}

export interface CompressionResult {
  readonly blob: Blob;
  readonly bytes: Uint8Array;
  readonly inputBytes: number;
  readonly outputBytes: number;
  readonly targetBytes: number;
  readonly hitTarget: boolean;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly outFrames: number;
  readonly outFps: number;
  readonly colors: number;
  readonly overshootFixes: number;
  readonly timings: CompressionTimings;
}

export interface GpuAdapterSummary {
  readonly available: boolean;
  readonly label: string;
  readonly hasSubgroups: boolean;
  readonly hasF16: boolean;
}

export interface DecodedFrameChunk {
  readonly startIndex: number;
  readonly pixels: Uint8Array;
  readonly offsets: Uint32Array;
}

export interface FrameEncodeDescriptor {
  readonly frameBaseOffset: number;
  readonly srcStride: number;
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
  readonly delayCs: number;
  readonly disposal: number;
  readonly embedLct: boolean;
}
