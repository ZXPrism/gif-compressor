import { GifCompressorEngine } from './compressor';
import { GpuGifPipeline } from './gpu-pipeline';
import { WasmCodec } from './wasm-loader';
import { CodecWorkerPool } from './worker-pool';

export type CheckpointId = 'local-apis' | 'wasm-simd' | 'webgpu' | 'wasm-workers';
export type CheckpointStatus = 'pending' | 'checking' | 'passed' | 'failed';
export type CheckpointFailureCode =
  'missing-apis' | 'no-simd' | 'no-webgpu' | 'worker-prereq' | 'worker-failed';

export interface CompatibilityCheckpoint {
  readonly id: CheckpointId;
  readonly status: CheckpointStatus;
  readonly failureCode?: CheckpointFailureCode;
}

export interface CompatibilityViewModel {
  readonly overallStatus: 'checking' | 'passed' | 'failed';
  readonly checkpoints: readonly CompatibilityCheckpoint[];
}

export interface CompatibilityRunResult extends CompatibilityViewModel {
  readonly engine: GifCompressorEngine | null;
}

/**
 * Minimal valid WebAssembly module containing a single SIMD128 instruction (`v128.const`).
 * Used with `WebAssembly.validate()` to verify genuine SIMD128 execution support.
 */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00,
  0x61,
  0x73,
  0x6d, // \0asm
  0x01,
  0x00,
  0x00,
  0x00, // version 1
  0x01,
  0x05,
  0x01,
  0x60,
  0x00,
  0x01,
  0x7b, // type: () -> v128
  0x03,
  0x02,
  0x01,
  0x00, // func 0: type 0
  0x0a,
  0x16,
  0x01,
  0x14,
  0x00, // code section, 1 body
  0xfd,
  0x0c, // v128.const
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x00,
  0x0b, // end
]);

function createInitialCheckpoints(): CompatibilityCheckpoint[] {
  return [
    { id: 'local-apis', status: 'pending' },
    { id: 'wasm-simd', status: 'pending' },
    { id: 'webgpu', status: 'pending' },
    { id: 'wasm-workers', status: 'pending' },
  ];
}

function updateCheckpoint(
  list: readonly CompatibilityCheckpoint[],
  id: CheckpointId,
  patch: Partial<Omit<CompatibilityCheckpoint, 'id'>>,
): CompatibilityCheckpoint[] {
  return list.map((cp) => (cp.id === id ? { ...cp, ...patch } : cp));
}

function checkLocalBinaryApis(): boolean {
  return (
    typeof WebAssembly !== 'undefined' &&
    typeof Blob !== 'undefined' &&
    typeof URL !== 'undefined' &&
    typeof URL.createObjectURL === 'function' &&
    typeof File !== 'undefined' &&
    typeof File.prototype.arrayBuffer === 'function' &&
    typeof Worker !== 'undefined'
  );
}

function checkWasmSimd(): boolean {
  return (
    typeof WebAssembly !== 'undefined' &&
    typeof WebAssembly.validate === 'function' &&
    WebAssembly.validate(WASM_SIMD_PROBE)
  );
}

/**
 * Run every required runtime compatibility check in order, reusing the warmed GPU pipeline
 * and WASM worker pool so entering the compressor is instantaneous once all checks pass.
 */
export async function runCompatibilityCheck(
  wasmUrl: string,
  onUpdate: (model: CompatibilityViewModel) => void,
): Promise<CompatibilityRunResult> {
  let checkpoints = createInitialCheckpoints();
  const emit = (overallStatus: CompatibilityViewModel['overallStatus']): void => {
    onUpdate({ overallStatus, checkpoints });
  };

  emit('checking');

  // 1. Browser File Access
  checkpoints = updateCheckpoint(checkpoints, 'local-apis', { status: 'checking' });
  emit('checking');
  const apiOk = checkLocalBinaryApis();
  checkpoints = updateCheckpoint(
    checkpoints,
    'local-apis',
    apiOk ? { status: 'passed' } : { status: 'failed', failureCode: 'missing-apis' },
  );
  emit('checking');

  // 2. WebAssembly
  checkpoints = updateCheckpoint(checkpoints, 'wasm-simd', { status: 'checking' });
  emit('checking');
  const simdOk = checkWasmSimd();
  checkpoints = updateCheckpoint(
    checkpoints,
    'wasm-simd',
    simdOk ? { status: 'passed' } : { status: 'failed', failureCode: 'no-simd' },
  );
  emit('checking');

  // 3 & 4. Run WebGPU init and worker pool init in parallel for fast startup
  checkpoints = updateCheckpoint(checkpoints, 'webgpu', { status: 'checking' });
  checkpoints = updateCheckpoint(checkpoints, 'wasm-workers', { status: 'checking' });
  emit('checking');

  const gpuTask = (async (): Promise<GpuGifPipeline | null> => {
    try {
      const pipeline = await GpuGifPipeline.create();
      checkpoints = updateCheckpoint(checkpoints, 'webgpu', { status: 'passed' });
      emit('checking');
      return pipeline;
    } catch {
      checkpoints = updateCheckpoint(checkpoints, 'webgpu', {
        status: 'failed',
        failureCode: 'no-webgpu',
      });
      emit('checking');
      return null;
    }
  })();

  const workerTask = (async (): Promise<{
    mainCodec: WasmCodec;
    workers: CodecWorkerPool;
  } | null> => {
    if (!apiOk || !simdOk) {
      checkpoints = updateCheckpoint(checkpoints, 'wasm-workers', {
        status: 'failed',
        failureCode: 'worker-prereq',
      });
      emit('checking');
      return null;
    }

    try {
      const resp = await fetch(wasmUrl);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const wasmBytes = await resp.arrayBuffer();
      const [mainCodec, workers] = await Promise.all([
        WasmCodec.fromBytes(wasmBytes.slice(0)),
        CodecWorkerPool.create(wasmBytes),
      ]);
      checkpoints = updateCheckpoint(checkpoints, 'wasm-workers', { status: 'passed' });
      emit('checking');
      return { mainCodec, workers };
    } catch {
      checkpoints = updateCheckpoint(checkpoints, 'wasm-workers', {
        status: 'failed',
        failureCode: 'worker-failed',
      });
      emit('checking');
      return null;
    }
  })();

  const [gpu, workerBundle] = await Promise.all([gpuTask, workerTask]);

  const allPassed = checkpoints.every((cp) => cp.status === 'passed');
  if (allPassed && gpu && workerBundle) {
    const engine = GifCompressorEngine.fromComponents(
      workerBundle.mainCodec,
      workerBundle.workers,
      gpu,
    );
    const result: CompatibilityRunResult = {
      overallStatus: 'passed',
      checkpoints,
      engine,
    };
    onUpdate({ overallStatus: 'passed', checkpoints });
    return result;
  }

  // Clean up any partial resources if another required checkpoint failed
  gpu?.dispose();
  workerBundle?.workers.dispose();
  const failedResult: CompatibilityRunResult = {
    overallStatus: 'failed',
    checkpoints,
    engine: null,
  };
  onUpdate({ overallStatus: 'failed', checkpoints });
  return failedResult;
}
