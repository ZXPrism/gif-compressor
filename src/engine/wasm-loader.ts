import type { FrameEncodeDescriptor, GifFrameMeta, GifScanInfo } from '../types/gif';

interface CodecWasmExports {
  readonly memory: WebAssembly.Memory;
  wasm_alloc(size: number): number;
  wasm_free(ptr: number, size: number): void;
  wasm_last_ptr(): number;
  wasm_last_len(): number;
  wasm_release_last(): void;
  wasm_scan_gif(dataPtr: number, dataLen: number): number;
  wasm_decode_batch(gifPtr: number, gifLen: number, descsPtr: number, frameCount: number): number;
  wasm_build_palette_rgba(rgbaPtr: number, rgbaLen: number, maxColors: number): number;
  wasm_build_palette_weighted(entriesPtr: number, count: number, maxColors: number): number;
  wasm_encode_chunk(
    pixelsPtr: number,
    pixelsLen: number,
    frameDescsPtr: number,
    frameCount: number,
    palettePtr: number,
    paletteLen: number,
    tableSizePow2: number,
    transparentIdx: number,
    lambda: number,
  ): number;
  wasm_build_header(
    width: number,
    height: number,
    gctPtr: number,
    gctLen: number,
    tableSizePow2: number,
    bgIndex: number,
    loopCount: number,
    includeNetscapeLoop: number,
  ): number;
}

export interface DecodeBatchDescriptor {
  readonly dataOffset: number;
  readonly dataLen: number;
  readonly width: number;
  readonly height: number;
  readonly lzwMinCodeSize: number;
  readonly interlaced: boolean;
}

export class WasmCodec {
  private readonly exports: CodecWasmExports;

  private constructor(exports: CodecWasmExports) {
    this.exports = exports;
  }

  public static async fromBytes(wasmBytes: ArrayBuffer): Promise<WasmCodec> {
    const instantiated = await WebAssembly.instantiate(wasmBytes, {});
    const rawExports = instantiated.instance.exports as unknown as CodecWasmExports;
    return new WasmCodec(rawExports);
  }

  public static async fromUrl(url: string): Promise<WasmCodec> {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM codec (${resp.status}): ${url}`);
    }
    const bytes = await resp.arrayBuffer();
    return WasmCodec.fromBytes(bytes);
  }

  private allocCopyBytes(data: Uint8Array): number {
    const ptr = this.exports.wasm_alloc(data.byteLength);
    if (ptr === 0 && data.byteLength > 0) {
      throw new Error(`WASM OOM allocating ${data.byteLength} bytes`);
    }
    if (data.byteLength > 0) {
      new Uint8Array(this.exports.memory.buffer, ptr, data.byteLength).set(data);
    }
    return ptr;
  }

  private allocCopyU32(data: Uint32Array): number {
    const byteLen = data.byteLength;
    const ptr = this.exports.wasm_alloc(byteLen);
    if (ptr === 0 && byteLen > 0) {
      throw new Error(`WASM OOM allocating ${byteLen} bytes`);
    }
    if (byteLen > 0) {
      new Uint32Array(this.exports.memory.buffer, ptr, data.length).set(data);
    }
    return ptr;
  }

  private takeResultBytes(): Uint8Array {
    const ptr = this.exports.wasm_last_ptr();
    const len = this.exports.wasm_last_len();
    if (ptr === 0 || len === 0) {
      this.exports.wasm_release_last();
      return new Uint8Array(0);
    }
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(this.exports.memory.buffer, ptr, len));
    this.exports.wasm_release_last();
    return copy;
  }

  public scanGif(gifBytes: Uint8Array): GifScanInfo {
    const ptr = this.allocCopyBytes(gifBytes);
    try {
      const rc = this.exports.wasm_scan_gif(ptr, gifBytes.byteLength);
      if (rc !== 0) {
        throw new Error('Invalid or unsupported GIF file');
      }
      const raw = this.takeResultBytes();
      const words = new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
      const width = words[0] ?? 0;
      const height = words[1] ?? 0;
      const gctOffset = words[2] ?? 0;
      const gctSize = words[3] ?? 0;
      const bgIndex = words[4] ?? 0;
      const loopCount = words[5] ?? 0;
      const frameCount = words[6] ?? 0;
      const totalOrigFrameBytes = words[7] ?? 0;
      const subLo = words[8] ?? 0;
      const subHi = words[9] ?? 0;
      const totalSubrectPixels = subHi * 4_294_967_296 + subLo;

      const frames: GifFrameMeta[] = new Array<GifFrameMeta>(frameCount);
      let totalDurationMs = 0;

      for (let i = 0; i < frameCount; i++) {
        const base = 10 + i * 10;
        const packed = words[base + 4] ?? 0;
        const delayCs = words[base + 5] ?? 10;
        // Browsers clamp GIF delays < 2cs (20ms) to 10cs (100ms)
        const effectiveDelayMs = (delayCs < 2 ? 10 : delayCs) * 10;
        totalDurationMs += effectiveDelayMs;

        frames[i] = {
          index: i,
          left: words[base] ?? 0,
          top: words[base + 1] ?? 0,
          width: words[base + 2] ?? 0,
          height: words[base + 3] ?? 0,
          disposal: packed & 0x07,
          interlaced: ((packed >>> 3) & 1) !== 0,
          lzwMinCodeSize: (packed >>> 4) & 0xff,
          transparentIndex: ((packed >>> 12) & 0x1ff) - 1,
          delayCs,
          lctOffset: words[base + 6] ?? 0,
          lctSize: words[base + 7] ?? 0,
          dataOffset: words[base + 8] ?? 0,
          dataLen: words[base + 9] ?? 0,
        };
      }

      const avgFps =
        totalDurationMs > 0 ? Math.round((frameCount / (totalDurationMs / 1000)) * 10) / 10 : 10;

      return {
        width,
        height,
        gctOffset,
        gctSize,
        bgIndex,
        loopCount,
        frameCount,
        totalOrigFrameBytes,
        totalSubrectPixels,
        totalDurationMs,
        avgFps,
        fileBytes: gifBytes.byteLength,
        frames,
      };
    } finally {
      this.exports.wasm_free(ptr, gifBytes.byteLength);
    }
  }

  public decodeBatch(
    gifSlice: Uint8Array,
    descs: readonly DecodeBatchDescriptor[],
  ): { pixels: Uint8Array; offsets: Uint32Array } {
    const count = descs.length;
    const packed = new Uint32Array(count * 6);
    const offsets = new Uint32Array(count);
    let cursor = 0;

    for (let i = 0; i < count; i++) {
      const d = descs[i];
      if (!d) {
        continue;
      }
      offsets[i] = cursor;
      packed[i * 6] = d.dataOffset;
      packed[i * 6 + 1] = d.dataLen;
      packed[i * 6 + 2] = d.width;
      packed[i * 6 + 3] = d.height;
      packed[i * 6 + 4] = d.lzwMinCodeSize;
      packed[i * 6 + 5] = d.interlaced ? 1 : 0;
      cursor += d.width * d.height;
    }

    const gifPtr = this.allocCopyBytes(gifSlice);
    const descPtr = this.allocCopyU32(packed);
    try {
      const rc = this.exports.wasm_decode_batch(gifPtr, gifSlice.byteLength, descPtr, count);
      if (rc !== 0) {
        throw new Error('WASM decode batch failed');
      }
      const pixels = this.takeResultBytes();
      return { pixels, offsets };
    } finally {
      this.exports.wasm_free(descPtr, packed.byteLength);
      this.exports.wasm_free(gifPtr, gifSlice.byteLength);
    }
  }

  public buildPaletteFromRgba(rgba: Uint8Array, maxColors: number): Uint8Array {
    const ptr = this.allocCopyBytes(rgba);
    try {
      const rc = this.exports.wasm_build_palette_rgba(ptr, rgba.byteLength, maxColors);
      if (rc !== 0) {
        throw new Error('WASM palette build failed');
      }
      return this.takeResultBytes();
    } finally {
      this.exports.wasm_free(ptr, rgba.byteLength);
    }
  }

  /**
   * Build palette from packed weighted RGB entries: 8 bytes each `[r, g, b, 0, weightU32LE]`.
   */
  public buildPaletteWeighted(entries: Uint8Array, count: number, maxColors: number): Uint8Array {
    const ptr = this.allocCopyBytes(entries);
    try {
      const rc = this.exports.wasm_build_palette_weighted(ptr, count, maxColors);
      if (rc !== 0) {
        throw new Error('WASM weighted palette build failed');
      }
      return this.takeResultBytes();
    } finally {
      this.exports.wasm_free(ptr, entries.byteLength);
    }
  }

  public encodeChunk(
    pixels: Uint8Array,
    descs: readonly FrameEncodeDescriptor[],
    paletteRgb: Uint8Array,
    tableSizePow2: number,
    transparentIdx: number,
    lambda: number,
  ): Uint8Array {
    const count = descs.length;
    const packed = new Uint32Array(count * 9);
    for (let i = 0; i < count; i++) {
      const d = descs[i];
      if (!d) {
        continue;
      }
      const base = i * 9;
      packed[base] = d.frameBaseOffset;
      packed[base + 1] = d.srcStride;
      packed[base + 2] = d.left;
      packed[base + 3] = d.top;
      packed[base + 4] = d.width;
      packed[base + 5] = d.height;
      packed[base + 6] = d.delayCs;
      packed[base + 7] = d.disposal;
      packed[base + 8] = d.embedLct ? 1 : 0;
    }

    const pxPtr = this.allocCopyBytes(pixels);
    const descPtr = this.allocCopyU32(packed);
    const palPtr = this.allocCopyBytes(paletteRgb);
    try {
      const rc = this.exports.wasm_encode_chunk(
        pxPtr,
        pixels.byteLength,
        descPtr,
        count,
        palPtr,
        paletteRgb.byteLength,
        tableSizePow2,
        transparentIdx,
        lambda,
      );
      if (rc !== 0) {
        throw new Error('WASM encode chunk failed');
      }
      return this.takeResultBytes();
    } finally {
      this.exports.wasm_free(palPtr, paletteRgb.byteLength);
      this.exports.wasm_free(descPtr, packed.byteLength);
      this.exports.wasm_free(pxPtr, pixels.byteLength);
    }
  }

  public buildHeader(
    width: number,
    height: number,
    gctRgb: Uint8Array,
    tableSizePow2: number,
    bgIndex: number,
    loopCount: number,
    includeNetscapeLoop: boolean,
  ): Uint8Array {
    const gctPtr = this.allocCopyBytes(gctRgb);
    try {
      const rc = this.exports.wasm_build_header(
        width,
        height,
        gctPtr,
        gctRgb.byteLength,
        tableSizePow2,
        bgIndex,
        loopCount,
        includeNetscapeLoop ? 1 : 0,
      );
      if (rc !== 0) {
        throw new Error('WASM build header failed');
      }
      return this.takeResultBytes();
    } finally {
      this.exports.wasm_free(gctPtr, gctRgb.byteLength);
    }
  }
}
