import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

import { describe, expect, it } from 'vitest';

import type { FrameEncodeDescriptor } from '../types/gif';
import { WasmCodec } from './wasm-loader';

describe('WasmCodec (compiled public/codec.wasm integration)', () => {
  it('encodes, scans, decodes, and lossy-compresses a multi-frame GIF via real WASM', async () => {
    const wasmPath = resolve(process.cwd(), 'public/codec.wasm');
    const fileBuf = readFileSync(wasmPath);
    const wasmBytes = fileBuf.buffer.slice(
      fileBuf.byteOffset,
      fileBuf.byteOffset + fileBuf.byteLength,
    );

    const codec = await WasmCodec.fromBytes(wasmBytes);

    const width = 128;
    const height = 96;
    const frames = 10;
    const palette = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      palette[i * 3] = i;
      palette[i * 3 + 1] = Math.max(0, i - 6);
      palette[i * 3 + 2] = Math.min(255, i + 6);
    }

    const pixels = new Uint8Array(frames * width * height);
    const descs: FrameEncodeDescriptor[] = [];
    let seed = 0x1357_9bdf;
    for (let f = 0; f < frames; f++) {
      const base = f * width * height;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
          const noise = ((seed >>> 24) % 9) - 4;
          const v = Math.floor((x * 180) / width + (y * 40) / height + f * 3 + noise);
          pixels[base + y * width + x] = Math.max(0, Math.min(254, v));
        }
      }
      descs.push({
        frameBaseOffset: base,
        srcStride: width,
        left: 0,
        top: 0,
        width,
        height,
        delayCs: 4,
        disposal: 1,
        embedLct: false,
      });
    }

    const header = codec.buildHeader(width, height, palette, 256, 255, 0, true);
    const losslessBody = codec.encodeChunk(pixels, descs, palette, 256, 255, 0.0);
    const lossyBody = codec.encodeChunk(pixels, descs, palette, 256, 255, 0.08);

    // Lossy Oklab LZW should substantially outperform lossless on noisy gradients
    expect(lossyBody.byteLength).toBeLessThan(losslessBody.byteLength * 0.72);

    // Assemble complete valid GIF and scan + batch-decode it back
    const gif = new Uint8Array(header.byteLength + losslessBody.byteLength + 1);
    gif.set(header, 0);
    gif.set(losslessBody, header.byteLength);
    gif[gif.byteLength - 1] = 0x3b;

    const scan = codec.scanGif(gif);
    expect(scan.width).toBe(width);
    expect(scan.height).toBe(height);
    expect(scan.frameCount).toBe(frames);

    const decoded = codec.decodeBatch(
      gif,
      scan.frames.map((fm) => ({
        dataOffset: fm.dataOffset,
        dataLen: fm.dataLen,
        width: fm.width,
        height: fm.height,
        lzwMinCodeSize: fm.lzwMinCodeSize,
        interlaced: fm.interlaced,
      })),
    );
    expect(decoded.pixels).toEqual(pixels);
  });
});
