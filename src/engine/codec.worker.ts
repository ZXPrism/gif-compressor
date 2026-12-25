import type { FrameEncodeDescriptor } from '../types/gif';
import { type DecodeBatchDescriptor, WasmCodec } from './wasm-loader';

export type WorkerRequest =
  | {
      readonly id: number;
      readonly type: 'init';
      readonly wasmBytes: ArrayBuffer;
    }
  | {
      readonly id: number;
      readonly type: 'decodeBatch';
      readonly gifSlice: ArrayBuffer;
      readonly descs: readonly DecodeBatchDescriptor[];
    }
  | {
      readonly id: number;
      readonly type: 'encodeChunk';
      readonly pixels: ArrayBuffer;
      readonly descs: readonly FrameEncodeDescriptor[];
      readonly paletteRgb: ArrayBuffer;
      readonly tableSizePow2: number;
      readonly transparentIdx: number;
      readonly lambda: number;
    }
  | {
      readonly id: number;
      readonly type: 'buildPaletteWeighted';
      readonly entries: ArrayBuffer;
      readonly count: number;
      readonly maxColors: number;
    };

export type WorkerResponse =
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'init';
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'decodeBatch';
      readonly pixels: ArrayBuffer;
      readonly offsets: ArrayBuffer;
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'encodeChunk';
      readonly encoded: ArrayBuffer;
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'buildPaletteWeighted';
      readonly paletteRgb: ArrayBuffer;
    }
  | {
      readonly id: number;
      readonly ok: false;
      readonly error: string;
    };

let codec: WasmCodec | null = null;

function toTightArrayBuffer(view: Uint8Array | Uint32Array): ArrayBuffer {
  if (
    view.byteOffset === 0 &&
    view.byteLength === view.buffer.byteLength &&
    view.buffer instanceof ArrayBuffer
  ) {
    return view.buffer;
  }
  const copy = new Uint8Array(view.byteLength);
  copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  return copy.buffer;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>): Promise<void> => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      codec = await WasmCodec.fromBytes(msg.wasmBytes);
      const resp: WorkerResponse = { id: msg.id, ok: true, type: 'init' };
      self.postMessage(resp);
      return;
    }

    if (!codec) {
      throw new Error('Codec worker not initialized');
    }

    if (msg.type === 'decodeBatch') {
      const { pixels, offsets } = codec.decodeBatch(new Uint8Array(msg.gifSlice), msg.descs);
      const pxBuf = toTightArrayBuffer(pixels);
      const offBuf = toTightArrayBuffer(offsets);
      const resp: WorkerResponse = {
        id: msg.id,
        ok: true,
        type: 'decodeBatch',
        pixels: pxBuf,
        offsets: offBuf,
      };
      self.postMessage(resp, { transfer: [pxBuf, offBuf] });
      return;
    }

    if (msg.type === 'encodeChunk') {
      const encoded = codec.encodeChunk(
        new Uint8Array(msg.pixels),
        msg.descs,
        new Uint8Array(msg.paletteRgb),
        msg.tableSizePow2,
        msg.transparentIdx,
        msg.lambda,
      );
      const encBuf = toTightArrayBuffer(encoded);
      const resp: WorkerResponse = {
        id: msg.id,
        ok: true,
        type: 'encodeChunk',
        encoded: encBuf,
      };
      self.postMessage(resp, { transfer: [encBuf] });
      return;
    }

    const paletteRgb = codec.buildPaletteWeighted(
      new Uint8Array(msg.entries),
      msg.count,
      msg.maxColors,
    );
    const palBuf = toTightArrayBuffer(paletteRgb);
    const resp: WorkerResponse = {
      id: msg.id,
      ok: true,
      type: 'buildPaletteWeighted',
      paletteRgb: palBuf,
    };
    self.postMessage(resp, { transfer: [palBuf] });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    const resp: WorkerResponse = { id: msg.id, ok: false, error: message };
    self.postMessage(resp);
  }
};
