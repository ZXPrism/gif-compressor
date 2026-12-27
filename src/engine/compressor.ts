import type {
  CompressionResult,
  CurveSample,
  FrameEncodeDescriptor,
  GifFrameMeta,
  GifScanInfo,
  GpuAdapterSummary,
  LadderPoint,
  PredictedSpec,
  ProbeReport,
  QualityPriority,
} from '../types/gif';
import {
  computeScaledDimensions,
  evaluateLadder,
  PROBE_U_VALUES,
  selectKeptFrames,
  solveUForTarget,
} from './compression-ladder';
import {
  type GpuFrameCompositeInput,
  GpuGifPipeline,
  type GpuQuantizedChunk,
} from './gpu-pipeline';
import {
  type BurstPlan,
  ChunkRateController,
  extrapolateFullGifBytes,
  selectStratifiedBursts,
} from './rate-controller';
import { detectGifScenes, type SceneSegment } from './scene-detector';
import { type DecodeBatchDescriptor, WasmCodec } from './wasm-loader';
import { CodecWorkerPool } from './worker-pool';

const PALETTE_TIERS: readonly number[] = [256, 128, 64, 32, 16];
/** Max subrect pixels cached in RAM (~220MB). Larger GIFs stream chunk-by-chunk automatically. */
const MAX_CACHED_SUBRECT_PIXELS = 220_000_000;
/** Target uncompressed RGBA memory ceiling per GPU chunk (~36MB). */
const TARGET_CHUNK_RGBA_BYTES = 36 * 1024 * 1024;
/** Target VRAM ceiling for burst snapshots (~44MB). */
const MAX_BURST_VRAM_BYTES = 44 * 1024 * 1024;
/** Soft ceiling for simultaneous in-flight probe/chunk pixel buffers in worker RAM. */
const MAX_INFLIGHT_ENCODE_BYTES = 20 * 1024 * 1024;
/** Cap on total quantized pixels retained in RAM for surgical overshoot re-encoding. */
const MAX_RETAINED_FIX_BYTES = 16 * 1024 * 1024;

export interface ProgressEvent {
  readonly phase: 'scan' | 'decode' | 'probe' | 'compress' | 'overshoot-fix' | 'mux';
  readonly fraction: number;
  readonly detail: string;
}

interface DecodedCache {
  /** Frame-indexed decoded 8-bit subrect slices (when cached in RAM) */
  readonly subrects: Uint8Array[];
}

interface ChunkRetention {
  readonly chunkIndex: number;
  readonly sceneId: number;
  readonly pixels: Uint8Array;
  readonly descs: FrameEncodeDescriptor[];
  encodedBytes: number;
  lambdaUsed: number;
}

/**
 * Unpack a GIF 24-bit RGB color table into 256 packed RGBA8 u32 entries (alpha = 255).
 */
function unpackPaletteToRgbaU32(
  gifBytes: Uint8Array,
  offset: number,
  colorCount: number,
  dst: Uint32Array,
  dstOffset: number,
): void {
  const count = Math.min(256, colorCount);
  for (let i = 0; i < count; i++) {
    const p = offset + i * 3;
    const r = gifBytes[p] ?? 0;
    const g = gifBytes[p + 1] ?? 0;
    const b = gifBytes[p + 2] ?? 0;
    dst[dstOffset + i] = r | (g << 8) | (b << 16) | (255 << 24);
  }
  for (let i = count; i < 256; i++) {
    dst[dstOffset + i] = 255 << 24;
  }
}

/**
 * Build packed 8-byte weighted RGB histogram records directly from decoded indexed frames
 * + their original palettes (~0.5-2ms, avoids RGBA expansion!).
 */
function buildWeightedColorEntries(
  gifBytes: Uint8Array,
  scan: GifScanInfo,
  sampledFrames: readonly { readonly meta: GifFrameMeta; readonly pixels: Uint8Array }[],
): { entries: Uint8Array; count: number } {
  // Accumulate exact RGB weights in a 5-bit quantized map for compactness (< 8192 entries)
  const counts = new Uint32Array(32768);
  const sumR = new Float64Array(32768);
  const sumG = new Float64Array(32768);
  const sumB = new Float64Array(32768);
  const freq256 = new Uint32Array(256);

  for (const sf of sampledFrames) {
    const { meta, pixels } = sf;
    const palOff = meta.lctSize > 0 ? meta.lctOffset : scan.gctOffset;
    const palSize = meta.lctSize > 0 ? meta.lctSize : scan.gctSize;
    if (palSize === 0) {
      continue;
    }

    freq256.fill(0);
    const len = pixels.byteLength;
    const stride = Math.max(1, Math.floor(len / 50_000));
    for (let i = 0; i < len; i += stride) {
      const idx = pixels[i] ?? 0;
      if (idx !== meta.transparentIndex) {
        freq256[idx] = (freq256[idx] ?? 0) + stride;
      }
    }

    const limit = Math.min(256, palSize);
    for (let c = 0; c < limit; c++) {
      const w = freq256[c] ?? 0;
      if (w === 0) {
        continue;
      }
      const p = palOff + c * 3;
      const r = gifBytes[p] ?? 0;
      const g = gifBytes[p + 1] ?? 0;
      const b = gifBytes[p + 2] ?? 0;
      const bin = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
      counts[bin] = (counts[bin] ?? 0) + w;
      sumR[bin] = (sumR[bin] ?? 0) + r * w;
      sumG[bin] = (sumG[bin] ?? 0) + g * w;
      sumB[bin] = (sumB[bin] ?? 0) + b * w;
    }
  }

  let nonEmpty = 0;
  for (let i = 0; i < 32768; i++) {
    if ((counts[i] ?? 0) > 0) {
      nonEmpty++;
    }
  }

  const entries = new Uint8Array(Math.max(1, nonEmpty) * 8);
  const view = new DataView(entries.buffer);
  let cursor = 0;
  for (let i = 0; i < 32768; i++) {
    const w = counts[i] ?? 0;
    if (w === 0) {
      continue;
    }
    const off = cursor * 8;
    entries[off] = Math.round((sumR[i] ?? 0) / w);
    entries[off + 1] = Math.round((sumG[i] ?? 0) / w);
    entries[off + 2] = Math.round((sumB[i] ?? 0) / w);
    entries[off + 3] = 0;
    view.setUint32(off + 4, w, true);
    cursor++;
  }

  return { entries, count: Math.max(1, cursor) };
}

/**
 * Top-level GIF Compressor Engine combining:
 * - Rust/WASM (+SIMD128) sub-block-jump scanner & multi-worker Lossy LZW codec
 * - WebGPU compute pipeline (compositing, downscaling, Oklab quantization, temporal deadband, dirty rects)
 * - Parallel stratified burst probing + single-pass VBV chunk rate control + surgical overshoot fix
 */
export class GifCompressorEngine {
  private readonly mainCodec: WasmCodec;
  private readonly workers: CodecWorkerPool;
  private readonly gpu: GpuGifPipeline;

  // Currently loaded GIF session state
  private rawBytes: Uint8Array | null = null;
  private scanInfo: GifScanInfo | null = null;
  private decodedCache: DecodedCache | null = null;
  private scenes: SceneSegment[] = [];
  private palettesBySceneAndSize = new Map<string, Uint8Array>();
  private burstPlan: BurstPlan | null = null;
  private curvesByPriority = new Map<QualityPriority, CurveSample[]>();
  private lastProbeMs = 0;
  private lastDecodeMs = 0;
  private lastScanMs = 0;

  public readonly gpuSummary: GpuAdapterSummary;
  public readonly workerCount: number;

  private constructor(mainCodec: WasmCodec, workers: CodecWorkerPool, gpu: GpuGifPipeline) {
    this.mainCodec = mainCodec;
    this.workers = workers;
    this.gpu = gpu;
    this.gpuSummary = gpu.summary;
    this.workerCount = workers.concurrency;
  }

  public static fromComponents(
    mainCodec: WasmCodec,
    workers: CodecWorkerPool,
    gpu: GpuGifPipeline,
  ): GifCompressorEngine {
    return new GifCompressorEngine(mainCodec, workers, gpu);
  }

  public static async create(wasmUrl = './codec.wasm'): Promise<GifCompressorEngine> {
    const [wasmResp, gpu] = await Promise.all([fetch(wasmUrl), GpuGifPipeline.create()]);
    if (!wasmResp.ok) {
      throw new Error(`Failed to fetch WASM codec (${wasmResp.status})`);
    }
    const wasmBytes = await wasmResp.arrayBuffer();
    const [mainCodec, workers] = await Promise.all([
      WasmCodec.fromBytes(wasmBytes.slice(0)),
      CodecWorkerPool.create(wasmBytes),
    ]);
    return new GifCompressorEngine(mainCodec, workers, gpu);
  }

  public getScanInfo(): GifScanInfo | null {
    return this.scanInfo;
  }

  public getMainCodec(): WasmCodec {
    return this.mainCodec;
  }

  public getWorkerPool(): CodecWorkerPool {
    return this.workers;
  }

  /**
   * Load a GIF file, decode in parallel across workers, capture burst snapshots on WebGPU,
   * and map the full compression curve across `PROBE_U_VALUES` in parallel.
   */
  public async loadAndProbe(
    fileBytes: Uint8Array,
    priority: QualityPriority = 'auto',
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<{ scan: GifScanInfo; probe: ProbeReport }> {
    this.rawBytes = fileBytes;
    this.decodedCache = null;
    this.scenes = [];
    this.palettesBySceneAndSize.clear();
    this.curvesByPriority.clear();
    this.gpu.releaseBurstSnapshots();

    // 1. Sub-block-jump GIF scan (~1-2ms for 50MB)
    onProgress?.({ phase: 'scan', fraction: 0.05, detail: 'Scanning GIF frame structure…' });
    const tScan0 = performance.now();
    const scan = this.mainCodec.scanGif(fileBytes);
    const scanMs = performance.now() - tScan0;
    this.scanInfo = scan;
    this.lastScanMs = scanMs;

    // 2. Choose burst plan bounded by GPU VRAM budget (min 3 frames so 4K stays <= ~95MB VRAM)
    const canvasBytes = Math.max(4, scan.width * scan.height * 4);
    const maxSnapshots = Math.max(3, Math.min(24, Math.floor(MAX_BURST_VRAM_BYTES / canvasBytes)));
    const burstPlan = selectStratifiedBursts(scan, maxSnapshots);
    this.burstPlan = burstPlan;

    // 3. Parallel LZW decode across all Web Workers
    const canCacheAll = scan.totalSubrectPixels <= MAX_CACHED_SUBRECT_PIXELS;
    onProgress?.({
      phase: 'decode',
      fraction: 0.25,
      detail: `Decoding ${scan.frameCount} frames across ${this.workerCount} workers…`,
    });
    const tDec0 = performance.now();
    if (canCacheAll) {
      const subrects = await this.decodeFrameRangeParallel(
        fileBytes,
        scan.frames,
        0,
        scan.frameCount,
      );
      this.decodedCache = { subrects };
    }
    const decodeMs = performance.now() - tDec0;
    this.lastDecodeMs = decodeMs;

    // 4. Detect scene cuts (~1-2ms) & capture exact composited burst snapshots into VRAM
    onProgress?.({
      phase: 'probe',
      fraction: 0.55,
      detail: 'Detecting scenes, building perceptual palettes & probing curve…',
    });
    const tPal0 = performance.now();
    this.scenes = detectGifScenes(fileBytes, scan, this.decodedCache?.subrects ?? null);
    const burstFrameSamples = await this.captureBurstsAndCollectSamples(fileBytes, scan, burstPlan);

    // 5. Build Global + per-scene Oklab palettes (256/128/64/32/16) in parallel across workers
    await this.buildAllScenePalettes(fileBytes, scan, burstFrameSamples);
    const paletteMs = performance.now() - tPal0;

    // 6. Probe full ladder curve for requested priority
    const tProbe0 = performance.now();
    const samples = await this.probePriorityCurve(priority);
    const probeMs = performance.now() - tProbe0;
    this.lastProbeMs = probeMs;
    this.gpu.releaseScratchBuffers();

    const minEstimatedBytes = samples.reduce(
      (min, s) => Math.min(min, s.estimatedBytes),
      Number.POSITIVE_INFINITY,
    );
    const maxEstimatedBytes = samples.reduce((max, s) => Math.max(max, s.estimatedBytes), 0);

    onProgress?.({ phase: 'probe', fraction: 1, detail: 'Ready' });

    return {
      scan,
      probe: {
        samples,
        probeMs,
        decodeMs,
        scanMs,
        paletteMs,
        cachedSubrects: canCacheAll,
        minEstimatedBytes: Math.round(minEstimatedBytes),
        maxEstimatedBytes: Math.round(maxEstimatedBytes),
      },
    };
  }

  /**
   * Ensure the curve for a priority mode is probed (reuses cached VRAM burst snapshots -> ~20-50ms!).
   */
  public async ensurePriorityCurve(priority: QualityPriority): Promise<readonly CurveSample[]> {
    const cached = this.curvesByPriority.get(priority);
    if (cached) {
      return cached;
    }
    if (!this.gpu.hasBurstSnapshots() && this.rawBytes && this.scanInfo && this.burstPlan) {
      await this.captureBurstsAndCollectSamples(this.rawBytes, this.scanInfo, this.burstPlan);
    }
    const samples = await this.probePriorityCurve(priority);
    this.gpu.releaseScratchBuffers();
    return samples;
  }

  /**
   * Instant (<0.1ms) prediction of output specs for any target size from the probed curve.
   */
  public predictForTarget(targetBytes: number, priority: QualityPriority): PredictedSpec | null {
    const scan = this.scanInfo;
    const samples = this.curvesByPriority.get(priority);
    if (!scan || !samples) {
      return null;
    }
    return solveUForTarget(
      samples,
      targetBytes,
      priority,
      scan.width,
      scan.height,
      scan.frameCount,
      scan.avgFps,
    );
  }

  /**
   * Compress the loaded GIF to strictly fit under `targetBytes` using single-pass
   * closed-loop VBV chunk rate control + surgical overshoot correction.
   */
  public async compressToTarget(
    targetBytes: number,
    priority: QualityPriority,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<CompressionResult> {
    const rawBytes = this.rawBytes;
    const scan = this.scanInfo;
    if (!rawBytes || !scan) {
      throw new Error('No GIF loaded');
    }

    const tTotal0 = performance.now();
    const samples = await this.ensurePriorityCurve(priority);
    // For ultra-high-res canvases (e.g. 4K where bursts > 44MB), release burst snapshots
    // before the compression pass so burst VRAM and pass buffers never overlap.
    if (this.gpu.getBurstSnapshotsBytes() > MAX_BURST_VRAM_BYTES) {
      this.gpu.releaseBurstSnapshots();
    }
    const clampedTarget = Math.max(1024, Math.min(targetBytes, rawBytes.byteLength));

    // Aim for 95.5% of target on Pass 1 so closed-loop VBV lands cleanly under target without overshoot
    const aimBytes = Math.round(clampedTarget * 0.955);
    const initialPred = solveUForTarget(
      samples,
      aimBytes,
      priority,
      scan.width,
      scan.height,
      scan.frameCount,
      scan.avgFps,
    );

    let passResult = await this.executeSinglePass(
      rawBytes,
      scan,
      initialPred.params,
      clampedTarget,
      onProgress,
    );

    let overshootFixMs = 0;
    let overshootFixes = 0;

    // Stage 3A: Surgical Overshoot Correction (~15-35ms) — re-encode only heaviest 1-4 chunks with tighter lambda!
    if (passResult.totalBytes > clampedTarget && passResult.retainedChunks.length > 0) {
      const tFix0 = performance.now();
      onProgress?.({
        phase: 'overshoot-fix',
        fraction: 0.92,
        detail: 'Fine-tuning heaviest segments to lock under target size…',
      });

      const excessRatio = passResult.totalBytes / clampedTarget;
      // Only try surgical chunk re-encode if overshoot is modest (< 22%); larger overshoot warrants 1 scale/fps step
      if (excessRatio <= 1.22) {
        const sortedHeavy = [...passResult.retainedChunks].sort(
          (a, b) => b.encodedBytes - a.encodedBytes,
        );
        const transparentIdx = initialPred.params.tableSize - 1;
        const boostLambda = Math.min(
          0.14,
          Math.max(0.045, initialPred.params.lambdaLossy * (1 + (excessRatio - 1) * 4.5) + 0.025),
        );

        const fixJobs = sortedHeavy.slice(0, Math.min(4, sortedHeavy.length)).map(async (ret) => {
          const paletteRgb = this.getPaletteForScene(ret.sceneId, initialPred.params.tableSize);
          const reEncoded = await this.workers.encodeChunk(
            ret.pixels,
            ret.descs,
            paletteRgb,
            initialPred.params.tableSize,
            transparentIdx,
            boostLambda,
            false,
          );
          return { chunkIndex: ret.chunkIndex, reEncoded };
        });

        const fixed = await Promise.all(fixJobs);
        for (const item of fixed) {
          const prevChunk = passResult.encodedChunks[item.chunkIndex];
          if (prevChunk && item.reEncoded.byteLength < prevChunk.byteLength) {
            passResult.totalBytes -= prevChunk.byteLength - item.reEncoded.byteLength;
            passResult.encodedChunks[item.chunkIndex] = item.reEncoded;
            overshootFixes++;
          }
          if (passResult.totalBytes <= clampedTarget) {
            break;
          }
        }
      }

      overshootFixMs += performance.now() - tFix0;
    }

    // Stage 3B: If STILL over target, calibrate exact u using observed Pass-1 size (up to 2 tries)
    let curU = initialPred.u;
    let curAim = aimBytes;
    for (
      let attempt = 0;
      attempt < 2 && passResult.totalBytes > clampedTarget && curU < 0.995;
      attempt++
    ) {
      const tFix0 = performance.now();
      onProgress?.({
        phase: 'overshoot-fix',
        fraction: 0.94,
        detail: 'Calibrating exact target size…',
      });

      const excess = passResult.totalBytes / Math.max(1, clampedTarget) - 1;
      const correctionFactor = (clampedTarget * 0.95) / Math.max(1, passResult.totalBytes);
      curAim = Math.max(1024, Math.round(curAim * correctionFactor));
      const correctedPred = solveUForTarget(
        samples,
        curAim,
        priority,
        scan.width,
        scan.height,
        scan.frameCount,
        scan.avgFps,
      );
      const minStep = Math.max(0.025, Math.min(0.12, excess * 0.55));
      curU = Math.min(1.0, Math.max(correctedPred.u, curU + minStep));
      const nextParams = evaluateLadder(curU, priority, scan.frameCount);

      passResult = await this.executeSinglePass(
        rawBytes,
        scan,
        nextParams,
        clampedTarget,
        onProgress,
      );
      overshootFixes++;
      overshootFixMs += performance.now() - tFix0;
    }

    // Stage 4: Zero-overhead Mux (Header + Encoded Chunks + Trailer 0x3B)
    this.gpu.releaseScratchBuffers();
    onProgress?.({ phase: 'mux', fraction: 0.98, detail: 'Assembling final GIF…' });
    const tMux0 = performance.now();
    const finalBytes = new Uint8Array(passResult.totalBytes);
    let cursor = 0;
    finalBytes.set(passResult.header, cursor);
    cursor += passResult.header.byteLength;
    for (const chunkBytes of passResult.encodedChunks) {
      finalBytes.set(chunkBytes, cursor);
      cursor += chunkBytes.byteLength;
    }
    finalBytes[cursor] = 0x3b;
    const muxMs = performance.now() - tMux0;
    const totalMs = performance.now() - tTotal0;

    const blob = new Blob([finalBytes], { type: 'image/gif' });
    const outFps =
      scan.totalDurationMs > 0
        ? Math.round((passResult.emittedFrameCount / (scan.totalDurationMs / 1000)) * 10) / 10
        : scan.avgFps;

    onProgress?.({ phase: 'mux', fraction: 1, detail: 'Done' });

    return {
      blob,
      bytes: finalBytes,
      inputBytes: rawBytes.byteLength,
      outputBytes: finalBytes.byteLength,
      targetBytes: clampedTarget,
      hitTarget: finalBytes.byteLength <= clampedTarget,
      outWidth: passResult.outWidth,
      outHeight: passResult.outHeight,
      outFrames: passResult.emittedFrameCount,
      outFps,
      colors: passResult.tableSize,
      overshootFixes,
      timings: {
        scanMs: this.lastScanMs,
        decodeMs: this.lastDecodeMs,
        probeMs: this.lastProbeMs,
        gpuMs: passResult.gpuMs,
        encodeMs: passResult.encodeMs,
        overshootFixMs,
        muxMs,
        totalMs,
      },
    };
  }

  private getSceneForFrame(frameIndex: number): SceneSegment {
    for (const sc of this.scenes) {
      if (frameIndex >= sc.startFrame && frameIndex < sc.endFrame) {
        return sc;
      }
    }
    return (
      this.scenes[0] ?? {
        sceneId: 0,
        startFrame: 0,
        endFrame: this.scanInfo?.frameCount ?? 0,
        useLocalPalette: false,
        signature: new Float32Array(64),
      }
    );
  }

  private getPaletteForScene(sceneId: number, tableSize: number): Uint8Array {
    const specific = this.palettesBySceneAndSize.get(`${sceneId}:${tableSize}`);
    if (specific) {
      return specific;
    }
    const fallback = this.palettesBySceneAndSize.get(`0:${tableSize}`);
    if (!fallback) {
      throw new Error(`Missing prebuilt palette for scene ${sceneId}, table size ${tableSize}`);
    }
    return fallback;
  }

  /**
   * Parallel LZW decode of frames `[startIdx, endIdx)` across all Web Workers.
   * Slices only the byte span needed by each worker so zero SharedArrayBuffer is required.
   */
  private async decodeFrameRangeParallel(
    fileBytes: Uint8Array,
    frames: readonly GifFrameMeta[],
    startIdx: number,
    endIdx: number,
  ): Promise<Uint8Array[]> {
    const count = endIdx - startIdx;
    if (count <= 0) {
      return [];
    }

    const workerGroups = Math.min(this.workerCount, Math.max(1, Math.ceil(count / 4)));
    const framesPerGroup = Math.ceil(count / workerGroups);
    const jobs: Promise<{
      groupStart: number;
      pixels: Uint8Array;
      offsets: Uint32Array;
      metas: GifFrameMeta[];
    }>[] = [];

    for (let g = 0; g < workerGroups; g++) {
      const gStart = startIdx + g * framesPerGroup;
      const gEnd = Math.min(endIdx, gStart + framesPerGroup);
      if (gStart >= gEnd) {
        break;
      }

      const metas: GifFrameMeta[] = [];
      let minOff = Number.POSITIVE_INFINITY;
      let maxEnd = 0;
      for (let i = gStart; i < gEnd; i++) {
        const f = frames[i];
        if (!f) {
          continue;
        }
        metas.push(f);
        if (f.dataOffset < minOff) {
          minOff = f.dataOffset;
        }
        const fEnd = f.dataOffset + f.dataLen;
        if (fEnd > maxEnd) {
          maxEnd = fEnd;
        }
      }

      if (metas.length === 0 || !Number.isFinite(minOff)) {
        continue;
      }

      const slice = fileBytes.subarray(minOff, Math.min(fileBytes.byteLength, maxEnd));
      const descs: DecodeBatchDescriptor[] = metas.map((m) => ({
        dataOffset: m.dataOffset - minOff,
        dataLen: m.dataLen,
        width: m.width,
        height: m.height,
        lzwMinCodeSize: m.lzwMinCodeSize,
        interlaced: m.interlaced,
      }));

      jobs.push(
        this.workers.decodeBatch(slice, descs).then((res) => ({
          groupStart: gStart - startIdx,
          pixels: res.pixels,
          offsets: res.offsets,
          metas,
        })),
      );
    }

    const results = await Promise.all(jobs);
    const out = new Array<Uint8Array>(count);
    for (const r of results) {
      for (let j = 0; j < r.metas.length; j++) {
        const m = r.metas[j];
        const off = r.offsets[j] ?? 0;
        if (!m) {
          continue;
        }
        const pxLen = m.width * m.height;
        out[r.groupStart + j] = r.pixels.subarray(off, off + pxLen);
      }
    }
    return out;
  }

  /**
   * Composite frames chunk-by-chunk on WebGPU with zero CPU readback, capturing the exact
   * burst snapshot frames into VRAM while also returning sampled decoded frames for palette building.
   */
  private async captureBurstsAndCollectSamples(
    fileBytes: Uint8Array,
    scan: GifScanInfo,
    burstPlan: BurstPlan,
  ): Promise<{ meta: GifFrameMeta; pixels: Uint8Array }[]> {
    const captureSlotByFrame = new Map<number, number>();
    let lastNeededFrame = 0;
    for (let s = 0; s < burstPlan.snapshotFrameIndices.length; s++) {
      const fIdx = burstPlan.snapshotFrameIndices[s];
      if (fIdx !== undefined) {
        captureSlotByFrame.set(fIdx, s);
        if (fIdx > lastNeededFrame) {
          lastNeededFrame = fIdx;
        }
      }
    }

    this.gpu.beginBurstCapture(scan.width, scan.height, burstPlan.snapshotFrameIndices.length);

    const sampledFrames: { meta: GifFrameMeta; pixels: Uint8Array }[] = [];
    const chunkFrames = this.computeChunkFrameCount(scan.width, scan.height);
    let prevMeta: GifFrameMeta | null = null;

    for (let cStart = 0; cStart <= lastNeededFrame; cStart += chunkFrames) {
      const cEnd = Math.min(lastNeededFrame + 1, cStart + chunkFrames);
      const subrects = this.decodedCache
        ? this.decodedCache.subrects.slice(cStart, cEnd)
        : await this.decodeFrameRangeParallel(fileBytes, scan.frames, cStart, cEnd);

      const packed = this.packChunkForGpu(fileBytes, scan, cStart, cEnd, subrects);
      const frameInputs: {
        readonly meta: GifFrameMeta;
        readonly subrectByteOffset: number;
        readonly paletteIndex: number;
        readonly captureSlot: number;
      }[] = [];

      for (let i = 0; i < cEnd - cStart; i++) {
        const fIdx = cStart + i;
        const meta = scan.frames[fIdx];
        const sub = subrects[i];
        if (!meta || !sub) {
          continue;
        }
        const captureSlot = captureSlotByFrame.get(fIdx) ?? -1;
        if (captureSlot >= 0) {
          sampledFrames.push({ meta, pixels: sub });
        }
        frameInputs.push({
          meta,
          subrectByteOffset: packed.subrectOffsets[i] ?? 0,
          paletteIndex: packed.paletteIndices[i] ?? 0,
          captureSlot,
        });
      }

      this.gpu.feedBurstCaptureChunk({
        srcW: scan.width,
        srcH: scan.height,
        subrectBytes: packed.subrectBytes,
        srcPalettesRgba: packed.srcPalettesRgba,
        frames: frameInputs,
        prevFrameMeta: prevMeta,
      });

      prevMeta = scan.frames[cEnd - 1] ?? prevMeta;
    }

    return sampledFrames;
  }

  /**
   * Build all 5 palette tiers (256 / 128 / 64 / 32 / 16) for Global Color Table (scene 0 + any
   * non-divergent scenes) AND dedicated local palettes for divergent scenes in parallel!
   */
  private async buildAllScenePalettes(
    fileBytes: Uint8Array,
    scan: GifScanInfo,
    burstSamples: readonly { readonly meta: GifFrameMeta; readonly pixels: Uint8Array }[],
  ): Promise<void> {
    const hasLocalSourcePalettes = scan.frames.some((f) => f.lctSize > 0);
    const localScenes = this.scenes.filter((s) => s.useLocalPalette);

    const sampleFramesInRange = (
      start: number,
      end: number,
      maxSamples: number,
    ): { meta: GifFrameMeta; pixels: Uint8Array }[] => {
      if (!this.decodedCache) {
        return burstSamples.filter((s) => s.meta.index >= start && s.meta.index < end);
      }
      const len = end - start;
      const step = Math.max(1, Math.floor(len / maxSamples));
      const out: { meta: GifFrameMeta; pixels: Uint8Array }[] = [];
      for (let i = start; i < end; i += step) {
        const meta = scan.frames[i];
        const pixels = this.decodedCache.subrects[i];
        if (meta && pixels) {
          out.push({ meta, pixels });
        }
      }
      return out;
    };

    // Global Color Table covers scene 0 (plus any non-divergent scenes sharing GCT)
    const gctSamples =
      localScenes.length === 0
        ? burstSamples
        : this.scenes
            .filter((s) => !s.useLocalPalette)
            .flatMap((s) => sampleFramesInRange(s.startFrame, s.endFrame, 12));
    const effectiveGctSamples = gctSamples.length > 0 ? gctSamples : burstSamples;
    const gctHist = buildWeightedColorEntries(fileBytes, scan, effectiveGctSamples);

    const jobs: Promise<void>[] = [];

    for (const tableSize of PALETTE_TIERS) {
      const maxOpaque = tableSize - 1;
      if (
        tableSize === 256 &&
        localScenes.length === 0 &&
        !hasLocalSourcePalettes &&
        scan.gctSize > 0 &&
        scan.gctSize <= 255
      ) {
        const padded = new Uint8Array(256 * 3);
        padded.set(fileBytes.subarray(scan.gctOffset, scan.gctOffset + scan.gctSize * 3));
        this.palettesBySceneAndSize.set('0:256', padded);
        continue;
      }

      jobs.push(
        this.workers
          .buildPaletteWeighted(gctHist.entries, gctHist.count, maxOpaque)
          .then((opaquePal) => {
            const fullTable = new Uint8Array(tableSize * 3);
            fullTable.set(opaquePal.subarray(0, maxOpaque * 3));
            this.palettesBySceneAndSize.set(`0:${tableSize}`, fullTable);
          }),
      );
    }

    // Build dedicated Oklab palettes for each divergent scene in parallel across workers
    for (const sc of localScenes) {
      const scSamples = sampleFramesInRange(sc.startFrame, sc.endFrame, 10);
      if (scSamples.length === 0) {
        continue;
      }
      const scHist = buildWeightedColorEntries(fileBytes, scan, scSamples);
      for (const tableSize of PALETTE_TIERS) {
        const maxOpaque = tableSize - 1;
        jobs.push(
          this.workers
            .buildPaletteWeighted(scHist.entries, scHist.count, maxOpaque)
            .then((opaquePal) => {
              const fullTable = new Uint8Array(tableSize * 3);
              fullTable.set(opaquePal.subarray(0, maxOpaque * 3));
              this.palettesBySceneAndSize.set(`${sc.sceneId}:${tableSize}`, fullTable);
            }),
        );
      }
    }

    await Promise.all(jobs);
  }

  /**
   * Probe all 8 ladder points using VRAM-resident burst snapshots + ACTUAL fpsKeep thinning
   * and scene-aware palettes for accurate Pass-1 size prediction.
   */
  private async probePriorityCurve(priority: QualityPriority): Promise<CurveSample[]> {
    const scan = this.scanInfo;
    const plan = this.burstPlan;
    if (!scan || !plan) {
      throw new Error('GIF not loaded');
    }

    const samples: CurveSample[] = [];
    let pendingJobs: Promise<CurveSample>[] = [];
    let pendingBytes = 0;

    for (const u of PROBE_U_VALUES) {
      const params = evaluateLadder(u, priority, scan.frameCount);
      const dims = computeScaledDimensions(scan.width, scan.height, params.scale);
      const transparentIdx = params.tableSize - 1;

      // Actually apply fpsKeep thinning within each burst window so delta-frame expansion is measured directly!
      const keptSlotsByScene = new Map<
        number,
        { slots: number[]; isKf: boolean[]; delays: number[]; useLct: boolean }
      >();

      let slotCursor = 0;
      let totalBurstKeptKeyframes = 0;
      for (const win of plan.windows) {
        const winLen = win.length;
        const keepCount =
          params.fpsKeep >= 0.99 || winLen <= 2
            ? winLen
            : Math.max(2, Math.round(winLen * params.fpsKeep));
        const keptLocal: number[] = [0];
        if (keepCount > 1 && winLen > 1) {
          for (let k = 1; k < keepCount; k++) {
            const rel = Math.min(winLen - 1, Math.round((k * (winLen - 1)) / (keepCount - 1)));
            if (rel !== keptLocal[keptLocal.length - 1]) {
              keptLocal.push(rel);
            }
          }
        }

        let prevSceneId = -1;
        for (let idx = 0; idx < keptLocal.length; idx++) {
          const rel = keptLocal[idx] ?? 0;
          const nextRel = idx + 1 < keptLocal.length ? (keptLocal[idx + 1] ?? winLen) : winLen;
          let delaySum = 0;
          for (let d = rel; d < nextRel; d++) {
            delaySum += Math.max(2, scan.frames[win.startFrame + d]?.delayCs ?? 10);
          }
          const fIdx = win.startFrame + rel;
          const scene = this.getSceneForFrame(fIdx);
          const scKey = scene.useLocalPalette ? scene.sceneId : 0;
          const isKf = idx === 0 || scKey !== prevSceneId;
          if (isKf) {
            totalBurstKeptKeyframes++;
          }
          prevSceneId = scKey;

          let bucket = keptSlotsByScene.get(scKey);
          if (!bucket) {
            bucket = { slots: [], isKf: [], delays: [], useLct: scene.useLocalPalette };
            keptSlotsByScene.set(scKey, bucket);
          }
          bucket.slots.push(slotCursor + rel);
          bucket.isKf.push(isKf);
          bucket.delays.push(delaySum);
        }

        slotCursor += winLen;
      }

      const subEncodeJobs: Promise<number>[] = [];
      let probePixelsBytes = 0;
      for (const [scKey, bucket] of keptSlotsByScene.entries()) {
        const paletteRgb = this.getPaletteForScene(scKey, params.tableSize);
        const gpuChunk = await this.gpu.quantizeBurstSnapshots({
          snapshotSlots: bucket.slots,
          isKeyframeFlags: bucket.isKf,
          outW: dims.width,
          outH: dims.height,
          paletteRgb,
          numOpaqueColors: params.maxOpaqueColors,
          transparentIdx,
          tauTemp: params.tauTemp,
          ditherStrength: params.ditherStrength,
        });

        const descs = this.buildChunkEncodeDescriptors(
          gpuChunk,
          bucket.delays,
          bucket.isKf,
          false,
          bucket.useLct,
        );

        probePixelsBytes += gpuChunk.pixels.byteLength;
        subEncodeJobs.push(
          this.workers
            .encodeChunk(
              gpuChunk.pixels,
              descs,
              paletteRgb,
              params.tableSize,
              transparentIdx,
              params.lambdaLossy,
              true,
            )
            .then((enc) => enc.byteLength),
        );
      }

      const headerBytes = 13 + params.tableSize * 3 + (scan.frameCount > 1 ? 19 : 0);
      const totalBurstWindowFrames = plan.snapshotFrameIndices.length;
      const job = Promise.all(subEncodeJobs).then((lens) => {
        const burstEncodedBytes = lens.reduce((a, b) => a + b, 0);
        const estimatedBytes = extrapolateFullGifBytes({
          scan,
          plan,
          burstEncodedBytes,
          burstKeyframeCount: totalBurstKeptKeyframes,
          burstTotalFrames: totalBurstWindowFrames,
          headerBytes,
          fpsKeep: params.fpsKeep,
          burstAlreadyThinned: true,
        });
        return {
          u,
          params,
          estimatedBytes,
          outWidth: dims.width,
          outHeight: dims.height,
          outFps: Math.max(1, Math.round(scan.avgFps * params.fpsKeep * 10) / 10),
        };
      });

      pendingJobs.push(job);
      pendingBytes += probePixelsBytes;

      // Keep small/medium probes 100% parallel, but bound concurrent 4K probe RAM
      if (pendingBytes >= MAX_INFLIGHT_ENCODE_BYTES) {
        samples.push(...(await Promise.all(pendingJobs)));
        pendingJobs = [];
        pendingBytes = 0;
      }
    }

    if (pendingJobs.length > 0) {
      samples.push(...(await Promise.all(pendingJobs)));
    }
    samples.sort((a, b) => a.u - b.u);
    this.curvesByPriority.set(priority, samples);
    return samples;
  }

  /**
   * Execute one full chunked GPU + Parallel WASM Worker pass with closed-loop VBV rate control.
   */
  private async executeSinglePass(
    fileBytes: Uint8Array,
    scan: GifScanInfo,
    baseParams: LadderPoint,
    targetBytes: number,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<{
    header: Uint8Array;
    encodedChunks: Uint8Array[];
    retainedChunks: ChunkRetention[];
    totalBytes: number;
    outWidth: number;
    outHeight: number;
    tableSize: number;
    emittedFrameCount: number;
    gpuMs: number;
    encodeMs: number;
  }> {
    const dims = computeScaledDimensions(scan.width, scan.height, baseParams.scale);
    const gctPaletteRgb = this.getPaletteForScene(0, baseParams.tableSize);
    const transparentIdx = baseParams.tableSize - 1;
    const includeLoop = scan.frameCount > 1;
    const header = this.mainCodec.buildHeader(
      dims.width,
      dims.height,
      gctPaletteRgb,
      baseParams.tableSize,
      transparentIdx,
      scan.loopCount,
      includeLoop,
    );

    const framePlan = selectKeptFrames(scan.frames, baseParams.fpsKeep);
    const chunkFrames = this.computeChunkFrameCount(scan.width, scan.height);

    // Split GOP chunks cleanly at scene boundaries so each chunk uses one consistent palette!
    const chunks: {
      start: number;
      end: number;
      origBytes: number;
      sceneId: number;
      useLct: boolean;
      isSceneStart: boolean;
    }[] = [];

    const activeScenes =
      this.scenes.length > 0
        ? this.scenes
        : [
            {
              sceneId: 0,
              startFrame: 0,
              endFrame: scan.frameCount,
              useLocalPalette: false,
              signature: new Float32Array(64),
            },
          ];

    for (const sc of activeScenes) {
      let isFirstInScene = true;
      for (let s = sc.startFrame; s < sc.endFrame; s += chunkFrames) {
        const e = Math.min(sc.endFrame, s + chunkFrames);
        let origBytes = 0;
        for (let i = s; i < e; i++) {
          origBytes += scan.frames[i]?.dataLen ?? 0;
        }
        chunks.push({
          start: s,
          end: e,
          origBytes,
          sceneId: sc.useLocalPalette ? sc.sceneId : 0,
          useLct: sc.useLocalPalette,
          isSceneStart: isFirstInScene,
        });
        isFirstInScene = false;
      }
    }

    // Reserve ~2.5% VBV margin below hard cap so Pass 1 lands safely under targetBytes
    const payloadBudget = Math.max(512, Math.round(targetBytes * 0.975) - header.byteLength - 1);
    const rateController = new ChunkRateController({
      totalPayloadBudget: payloadBudget,
      origChunkBytes: chunks.map((c) => c.origBytes),
      baseParams,
    });

    // Detect if source GIF is a transparent-background sticker (uses disposal=2/3 clearing)
    const sourceUsesBgRestore =
      scan.frames.some((f) => f.disposal === 2 || f.disposal === 3) &&
      ((scan.frames[0]?.transparentIndex ?? -1) >= 0 ||
        (scan.frames[0]?.width ?? scan.width) < scan.width);

    this.gpu.resetSession(scan.width, scan.height, dims.width, dims.height, transparentIdx);
    let activeGpuPaletteKey = -1;

    const encodedChunks = new Array<Uint8Array>(chunks.length);
    const retainedChunks: ChunkRetention[] = [];
    let retainedBytes = 0;
    const maxRetained = 4;

    let gpuMs = 0;
    let encodeWallStart = 0;
    let encodeWallEnd = 0;
    let emittedFrameCount = 0;
    let prevMeta: GifFrameMeta | null = null;
    const inFlightEncodes: Promise<void>[] = [];
    let inFlightEncodeBytes = 0;

    for (let cIdx = 0; cIdx < chunks.length; cIdx++) {
      const ch = chunks[cIdx];
      if (!ch) {
        continue;
      }

      onProgress?.({
        phase: 'compress',
        fraction: 0.05 + (cIdx / Math.max(1, chunks.length)) * 0.85,
        detail: `Compressing chunk ${cIdx + 1}/${chunks.length}…`,
      });

      const scenePaletteRgb = this.getPaletteForScene(ch.sceneId, baseParams.tableSize);
      const paletteSwitched = activeGpuPaletteKey !== ch.sceneId;
      if (paletteSwitched) {
        this.gpu.uploadTargetPalette(scenePaletteRgb);
        activeGpuPaletteKey = ch.sceneId;
      }

      const subrects = this.decodedCache
        ? this.decodedCache.subrects.slice(ch.start, ch.end)
        : await this.decodeFrameRangeParallel(fileBytes, scan.frames, ch.start, ch.end);

      const packed = this.packChunkForGpu(fileBytes, scan, ch.start, ch.end, subrects);
      const frameInputs: GpuFrameCompositeInput[] = [];
      const emittedDelays: number[] = [];
      const emittedKeyframes: boolean[] = [];
      let emitIndex = 0;
      let sceneKeyframeEmitted = !paletteSwitched && !ch.isSceneStart;

      for (let i = 0; i < ch.end - ch.start; i++) {
        const fIdx = ch.start + i;
        const meta = scan.frames[fIdx];
        if (!meta) {
          continue;
        }
        const keep = (framePlan.keepMask[fIdx] ?? 0) === 1;
        const prevOrig = fIdx > 0 ? scan.frames[fIdx - 1] : undefined;
        const isKeyframe =
          fIdx === 0 ||
          (keep && !sceneKeyframeEmitted) ||
          (sourceUsesBgRestore && (prevOrig?.disposal ?? 0) === 2);

        if (keep) {
          if (isKeyframe) {
            sceneKeyframeEmitted = true;
          }
          emittedDelays.push(framePlan.adjustedDelayCs[fIdx] ?? 10);
          emittedKeyframes.push(isKeyframe);
          frameInputs.push({
            meta,
            subrectByteOffset: packed.subrectOffsets[i] ?? 0,
            paletteIndex: packed.paletteIndices[i] ?? 0,
            keep: true,
            isKeyframe,
            emitIndex: emitIndex++,
          });
        } else {
          frameInputs.push({
            meta,
            subrectByteOffset: packed.subrectOffsets[i] ?? 0,
            paletteIndex: packed.paletteIndices[i] ?? 0,
            keep: false,
            isKeyframe: false,
            emitIndex: -1,
          });
        }
      }

      const steer = rateController.getParamsForNextChunk();

      const tGpu0 = performance.now();
      const gpuOut = await this.gpu.processChunk({
        srcW: scan.width,
        srcH: scan.height,
        outW: dims.width,
        outH: dims.height,
        subrectBytes: packed.subrectBytes,
        srcPalettesRgba: packed.srcPalettesRgba,
        frames: frameInputs,
        emittedCount: emitIndex,
        numOpaqueColors: baseParams.maxOpaqueColors,
        transparentIdx,
        tauTemp: steer.tauTemp,
        ditherStrength: baseParams.ditherStrength,
        prevFrameMeta: prevMeta,
      });
      gpuMs += performance.now() - tGpu0;

      prevMeta = scan.frames[ch.end - 1] ?? prevMeta;

      if (emitIndex === 0) {
        encodedChunks[cIdx] = new Uint8Array(0);
        rateController.recordChunkResult(cIdx, 0);
        continue;
      }

      const descs = this.buildChunkEncodeDescriptors(
        gpuOut,
        emittedDelays,
        emittedKeyframes,
        sourceUsesBgRestore,
        ch.useLct,
      );
      emittedFrameCount += descs.length;

      // Keep a compact copy for surgical overshoot fix within a strict RAM ceiling
      const chunkPxBytes = gpuOut.pixels.byteLength;
      const keepCopyForFix = chunkPxBytes <= 10 * 1024 * 1024;
      const pixelsForRetention = keepCopyForFix ? gpuOut.pixels.slice() : null;

      if (encodeWallStart === 0) {
        encodeWallStart = performance.now();
      }

      const chunkIndexCaptured = cIdx;
      const sceneIdCaptured = ch.sceneId;
      const lambdaCaptured = steer.lambdaLossy;
      const encodePromise = this.workers
        .encodeChunk(
          gpuOut.pixels,
          descs,
          scenePaletteRgb,
          baseParams.tableSize,
          transparentIdx,
          lambdaCaptured,
          true,
        )
        .then((encoded) => {
          encodeWallEnd = performance.now();
          encodedChunks[chunkIndexCaptured] = encoded;
          rateController.recordChunkResult(chunkIndexCaptured, encoded.byteLength);

          if (pixelsForRetention) {
            retainedChunks.push({
              chunkIndex: chunkIndexCaptured,
              sceneId: sceneIdCaptured,
              pixels: pixelsForRetention,
              descs,
              encodedBytes: encoded.byteLength,
              lambdaUsed: lambdaCaptured,
            });
            retainedBytes += pixelsForRetention.byteLength;
            while (
              retainedChunks.length > maxRetained ||
              (retainedChunks.length > 1 && retainedBytes > MAX_RETAINED_FIX_BYTES)
            ) {
              // Evict lightest chunk so RAM stays tightly bounded
              let minIdx = 0;
              for (let r = 1; r < retainedChunks.length; r++) {
                const cur = retainedChunks[r];
                const minC = retainedChunks[minIdx];
                if (cur && minC && cur.encodedBytes < minC.encodedBytes) {
                  minIdx = r;
                }
              }
              const evicted = retainedChunks.splice(minIdx, 1)[0];
              if (evicted) {
                retainedBytes -= evicted.pixels.byteLength;
              }
            }
          }
        });

      inFlightEncodes.push(encodePromise);
      inFlightEncodeBytes += chunkPxBytes;

      // Keep pipeline wave-synchronized by chunk count AND byte budget so VBV feedback stays fresh
      // and multi-worker WASM RAM stays bounded on 4K frames.
      if (
        inFlightEncodes.length >= Math.min(4, this.workerCount) ||
        inFlightEncodeBytes >= MAX_INFLIGHT_ENCODE_BYTES
      ) {
        await Promise.all(inFlightEncodes.splice(0, inFlightEncodes.length));
        inFlightEncodeBytes = 0;
      }
    }

    if (inFlightEncodes.length > 0) {
      await Promise.all(inFlightEncodes);
    }

    let totalBytes = header.byteLength + 1; // +1 for 0x3B trailer
    for (const c of encodedChunks) {
      totalBytes += c.byteLength;
    }

    const encodeMs =
      encodeWallStart > 0 && encodeWallEnd >= encodeWallStart ? encodeWallEnd - encodeWallStart : 0;

    return {
      header,
      encodedChunks,
      retainedChunks,
      totalBytes,
      outWidth: dims.width,
      outHeight: dims.height,
      tableSize: baseParams.tableSize,
      emittedFrameCount,
      gpuMs,
      encodeMs,
    };
  }

  private computeChunkFrameCount(srcW: number, srcH: number): number {
    const rgbaPerFrame = Math.max(1, srcW * srcH * 4);
    const byMem = Math.floor(TARGET_CHUNK_RGBA_BYTES / rgbaPerFrame);
    return Math.max(2, Math.min(36, byMem));
  }

  /**
   * Pack decoded subrect slices + deduplicated source palettes (GCT + any LCTs) for GPU upload.
   */
  private packChunkForGpu(
    fileBytes: Uint8Array,
    scan: GifScanInfo,
    start: number,
    end: number,
    subrects: readonly Uint8Array[],
  ): {
    subrectBytes: Uint8Array;
    subrectOffsets: Uint32Array;
    srcPalettesRgba: Uint32Array;
    paletteIndices: Uint32Array;
  } {
    const count = end - start;
    const subrectOffsets = new Uint32Array(count);
    const paletteIndices = new Uint32Array(count);

    let totalSubBytes = 0;
    const paletteKeyToIndex = new Map<string, number>();
    const paletteSources: { offset: number; size: number }[] = [];

    for (let i = 0; i < count; i++) {
      const sub = subrects[i];
      subrectOffsets[i] = totalSubBytes;
      totalSubBytes += sub?.byteLength ?? 0;

      const meta = scan.frames[start + i];
      const palOff = meta && meta.lctSize > 0 ? meta.lctOffset : scan.gctOffset;
      const palSize = meta && meta.lctSize > 0 ? meta.lctSize : scan.gctSize;
      const key = `${palOff}:${palSize}`;
      let palIdx = paletteKeyToIndex.get(key);
      if (palIdx === undefined) {
        palIdx = paletteSources.length;
        paletteKeyToIndex.set(key, palIdx);
        paletteSources.push({ offset: palOff, size: palSize });
      }
      paletteIndices[i] = palIdx;
    }

    // Pre-align to 4-byte boundary so WebGPU upload avoids allocating a second padded copy
    const alignedSubBytes = Math.max(4, Math.ceil(totalSubBytes / 4) * 4);
    const subrectBytes = new Uint8Array(alignedSubBytes);
    for (let i = 0; i < count; i++) {
      const sub = subrects[i];
      if (sub && sub.byteLength > 0) {
        subrectBytes.set(sub, subrectOffsets[i] ?? 0);
      }
    }

    const srcPalettesRgba = new Uint32Array(Math.max(1, paletteSources.length) * 256);
    for (let p = 0; p < paletteSources.length; p++) {
      const src = paletteSources[p];
      if (src) {
        unpackPaletteToRgbaU32(fileBytes, src.offset, src.size, srcPalettesRgba, p * 256);
      }
    }

    return { subrectBytes, subrectOffsets, srcPalettesRgba, paletteIndices };
  }

  /**
   * Build tight cropped FrameEncodeDescriptors from GPU dirty-rect stats.
   * Coalesces exact-duplicate frames (0 changed pixels) within the chunk by adding delayCs!
   */
  private buildChunkEncodeDescriptors(
    gpuOut: GpuQuantizedChunk,
    delaysCs: readonly number[],
    isKeyframes: readonly boolean[],
    sourceUsesBgRestore: boolean,
    embedLct: boolean,
  ): FrameEncodeDescriptor[] {
    const frameByteStride = gpuOut.outStrideBytes * gpuOut.outHeight;
    const descs: FrameEncodeDescriptor[] = [];

    for (let i = 0; i < gpuOut.stats.length; i++) {
      const st = gpuOut.stats[i];
      if (!st) {
        continue;
      }
      const delayCs = Math.max(2, delaysCs[i] ?? 10);
      const isKf = isKeyframes[i] ?? false;

      // Exact duplicate frame after quantization & temporal deadband!
      if (!isKf && st.changedCount === 0 && st.opaqueToTransCount === 0) {
        const prev = descs[descs.length - 1];
        if (prev) {
          descs[descs.length - 1] = {
            ...prev,
            delayCs: Math.min(65535, prev.delayCs + delayCs),
          };
          continue;
        }
        // First frame of chunk is completely unchanged: emit a tiny 1x1 transparent nop (~21 bytes)
        descs.push({
          frameBaseOffset: i * frameByteStride,
          srcStride: gpuOut.outStrideBytes,
          left: 0,
          top: 0,
          width: 1,
          height: 1,
          delayCs,
          disposal: 1,
          embedLct,
        });
        continue;
      }

      const left = isKf ? 0 : Math.min(gpuOut.outWidth - 1, st.minX);
      const top = isKf ? 0 : Math.min(gpuOut.outHeight - 1, st.minY);
      const maxX = isKf
        ? gpuOut.outWidth - 1
        : Math.min(gpuOut.outWidth - 1, Math.max(left, st.maxX));
      const maxY = isKf
        ? gpuOut.outHeight - 1
        : Math.min(gpuOut.outHeight - 1, Math.max(top, st.maxY));
      const width = Math.max(1, maxX - left + 1);
      const height = Math.max(1, maxY - top + 1);

      const nextIsKf = isKeyframes[i + 1] ?? false;
      const nextHasOpaqueToTrans = (gpuOut.stats[i + 1]?.opaqueToTransCount ?? 0) > 0;
      const disposal = (sourceUsesBgRestore && nextIsKf) || nextHasOpaqueToTrans ? 2 : 1;

      descs.push({
        frameBaseOffset: i * frameByteStride,
        srcStride: gpuOut.outStrideBytes,
        left,
        top,
        width,
        height,
        delayCs,
        disposal,
        embedLct,
      });
    }

    return descs;
  }

  public dispose(): void {
    this.workers.dispose();
    this.gpu.dispose();
  }
}
