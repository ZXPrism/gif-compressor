import type { FrameEncodeDescriptor } from '../types/gif';
import type { WorkerRequest, WorkerResponse } from './codec.worker';
import type { DecodeBatchDescriptor } from './wasm-loader';

interface PendingTask {
  readonly resolve: (resp: WorkerResponse) => void;
  readonly reject: (err: Error) => void;
}

interface WorkerSlot {
  readonly worker: Worker;
  busy: boolean;
  readonly pending: Map<number, PendingTask>;
}

interface QueuedDispatch {
  readonly request: WorkerRequest;
  readonly transfer: Transferable[];
  readonly resolve: (resp: WorkerResponse) => void;
  readonly reject: (err: Error) => void;
}

/**
 * Multi-core ES-module Web Worker pool using zero-copy Transferable ArrayBuffers.
 * Works natively on GitHub Pages with zero SharedArrayBuffer / COOP-COEP requirements.
 */
export class CodecWorkerPool {
  private readonly slots: WorkerSlot[] = [];
  private readonly queue: QueuedDispatch[] = [];
  private nextId = 1;

  public readonly concurrency: number;

  private constructor(concurrency: number) {
    this.concurrency = concurrency;
  }

  public static async create(
    wasmBytes: ArrayBuffer,
    requestedWorkers?: number,
  ): Promise<CodecWorkerPool> {
    const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 4;
    // Cap at 6 workers: saturates 4-wide encode waves & 5 palette tiers while halving WASM/V8 RAM
    const count = Math.max(2, Math.min(6, requestedWorkers ?? (hw || 4)));
    const pool = new CodecWorkerPool(count);

    const initPromises: Promise<void>[] = [];
    for (let i = 0; i < count; i++) {
      const worker = new Worker(new URL('./codec.worker.ts', import.meta.url), {
        type: 'module',
      });
      const slot: WorkerSlot = {
        worker,
        busy: false,
        pending: new Map(),
      };

      worker.onmessage = (ev: MessageEvent<WorkerResponse>): void => {
        const resp = ev.data;
        const pending = slot.pending.get(resp.id);
        if (!pending) {
          return;
        }
        slot.pending.delete(resp.id);
        slot.busy = false;
        if (resp.ok) {
          pending.resolve(resp);
        } else {
          pending.reject(new Error(resp.error));
        }
        pool.drainQueue();
      };

      worker.onerror = (ev: ErrorEvent): void => {
        const err = new Error(ev.message || 'Worker crashed');
        for (const task of slot.pending.values()) {
          task.reject(err);
        }
        slot.pending.clear();
        slot.busy = false;
        pool.drainQueue();
      };

      pool.slots.push(slot);

      const copy = wasmBytes.slice(0);
      const id = pool.nextId++;
      initPromises.push(
        new Promise<void>((resolve, reject) => {
          slot.busy = true;
          slot.pending.set(id, {
            resolve: () => {
              resolve();
            },
            reject,
          });
          const req: WorkerRequest = { id, type: 'init', wasmBytes: copy };
          worker.postMessage(req, [copy]);
        }),
      );
    }

    await Promise.all(initPromises);
    return pool;
  }

  private dispatch(request: WorkerRequest, transfer: Transferable[]): Promise<WorkerResponse> {
    return new Promise<WorkerResponse>((resolve, reject) => {
      const freeSlot = this.slots.find((s) => !s.busy);
      if (freeSlot) {
        this.runOnSlot(freeSlot, request, transfer, resolve, reject);
      } else {
        this.queue.push({ request, transfer, resolve, reject });
      }
    });
  }

  private runOnSlot(
    slot: WorkerSlot,
    request: WorkerRequest,
    transfer: Transferable[],
    resolve: (resp: WorkerResponse) => void,
    reject: (err: Error) => void,
  ): void {
    slot.busy = true;
    slot.pending.set(request.id, { resolve, reject });
    slot.worker.postMessage(request, transfer);
  }

  private drainQueue(): void {
    while (this.queue.length > 0) {
      const freeSlot = this.slots.find((s) => !s.busy);
      if (!freeSlot) {
        return;
      }
      const next = this.queue.shift();
      if (!next) {
        return;
      }
      this.runOnSlot(freeSlot, next.request, next.transfer, next.resolve, next.reject);
    }
  }

  public async decodeBatch(
    gifSlice: Uint8Array,
    descs: readonly DecodeBatchDescriptor[],
  ): Promise<{ pixels: Uint8Array; offsets: Uint32Array }> {
    const id = this.nextId++;
    const sliceCopy = gifSlice.slice().buffer;
    const resp = await this.dispatch({ id, type: 'decodeBatch', gifSlice: sliceCopy, descs }, [
      sliceCopy,
    ]);
    if (!resp.ok || resp.type !== 'decodeBatch') {
      throw new Error('Unexpected worker decode response');
    }
    return {
      pixels: new Uint8Array(resp.pixels),
      offsets: new Uint32Array(resp.offsets),
    };
  }

  public async encodeChunk(
    pixels: Uint8Array,
    descs: readonly FrameEncodeDescriptor[],
    paletteRgb: Uint8Array,
    tableSizePow2: number,
    transparentIdx: number,
    lambda: number,
    transferPixelsBuffer = false,
  ): Promise<Uint8Array> {
    const id = this.nextId++;
    const pxBuf =
      transferPixelsBuffer &&
      pixels.byteOffset === 0 &&
      pixels.byteLength === pixels.buffer.byteLength &&
      pixels.buffer instanceof ArrayBuffer
        ? pixels.buffer
        : pixels.slice().buffer;
    const palBuf = paletteRgb.slice().buffer;
    const resp = await this.dispatch(
      {
        id,
        type: 'encodeChunk',
        pixels: pxBuf,
        descs,
        paletteRgb: palBuf,
        tableSizePow2,
        transparentIdx,
        lambda,
      },
      [pxBuf, palBuf],
    );
    if (!resp.ok || resp.type !== 'encodeChunk') {
      throw new Error('Unexpected worker encode response');
    }
    return new Uint8Array(resp.encoded);
  }

  public async buildPaletteWeighted(
    entries: Uint8Array,
    count: number,
    maxColors: number,
  ): Promise<Uint8Array> {
    const id = this.nextId++;
    const buf = entries.slice().buffer;
    const resp = await this.dispatch(
      { id, type: 'buildPaletteWeighted', entries: buf, count, maxColors },
      [buf],
    );
    if (!resp.ok || resp.type !== 'buildPaletteWeighted') {
      throw new Error('Unexpected worker palette response');
    }
    return new Uint8Array(resp.paletteRgb);
  }

  public dispose(): void {
    for (const slot of this.slots) {
      slot.worker.terminate();
      slot.pending.clear();
    }
    this.slots.length = 0;
    this.queue.length = 0;
  }
}
