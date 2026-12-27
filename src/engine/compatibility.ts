import { GifCompressorEngine } from './compressor';
import { GpuGifPipeline } from './gpu-pipeline';
import { WasmCodec } from './wasm-loader';
import { CodecWorkerPool } from './worker-pool';

export type CheckpointStatus = 'pending' | 'checking' | 'passed' | 'failed';

export interface CompatibilityCheckpoint {
  readonly id: 'local-apis' | 'wasm-simd' | 'webgpu' | 'wasm-workers';
  readonly title: string;
  readonly description: string;
  readonly status: CheckpointStatus;
  readonly remediation?: string;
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
    {
      id: 'local-apis',
      title: 'Browser File Access',
      description: 'Open GIF files from your device and save compressed results.',
      status: 'pending',
    },
    {
      id: 'wasm-simd',
      title: 'WebAssembly',
      description: 'Required to decode and compress GIFs in your browser.',
      status: 'pending',
    },
    {
      id: 'webgpu',
      title: 'GPU Acceleration (WebGPU)',
      description: 'Uses your graphics card to process frames smoothly.',
      status: 'pending',
    },
    {
      id: 'wasm-workers',
      title: 'Background Processing',
      description: 'Runs compression in the background without freezing the page.',
      status: 'pending',
    },
  ];
}

function updateCheckpoint(
  list: readonly CompatibilityCheckpoint[],
  id: CompatibilityCheckpoint['id'],
  patch: Partial<Omit<CompatibilityCheckpoint, 'id' | 'title' | 'description'>>,
): CompatibilityCheckpoint[] {
  return list.map((cp) => (cp.id === id ? { ...cp, ...patch } : cp));
}

function checkLocalBinaryApis(): { ok: true } | { ok: false; remediation: string } {
  const ok =
    typeof WebAssembly !== 'undefined' &&
    typeof Blob !== 'undefined' &&
    typeof URL !== 'undefined' &&
    typeof URL.createObjectURL === 'function' &&
    typeof File !== 'undefined' &&
    typeof File.prototype.arrayBuffer === 'function' &&
    typeof Worker !== 'undefined';

  if (!ok) {
    return {
      ok: false,
      remediation:
        'Your browser is missing required file support. Update to a current version of Chrome, Edge, Firefox, or Safari.',
    };
  }
  return { ok: true };
}

function checkWasmSimd(): { ok: true } | { ok: false; remediation: string } {
  if (
    typeof WebAssembly === 'undefined' ||
    typeof WebAssembly.validate !== 'function' ||
    !WebAssembly.validate(WASM_SIMD_PROBE)
  ) {
    return {
      ok: false,
      remediation:
        'Your browser version is too old to run the compressor. Update to a current version of Chrome, Edge, Firefox, or Safari.',
    };
  }
  return { ok: true };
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
  const apiRes = checkLocalBinaryApis();
  checkpoints = updateCheckpoint(
    checkpoints,
    'local-apis',
    apiRes.ok ? { status: 'passed' } : { status: 'failed', remediation: apiRes.remediation },
  );
  emit('checking');

  // 2. WebAssembly
  checkpoints = updateCheckpoint(checkpoints, 'wasm-simd', { status: 'checking' });
  emit('checking');
  const simdRes = checkWasmSimd();
  checkpoints = updateCheckpoint(
    checkpoints,
    'wasm-simd',
    simdRes.ok ? { status: 'passed' } : { status: 'failed', remediation: simdRes.remediation },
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
        remediation:
          'WebGPU is unavailable. Use a recent Chrome, Edge, or Safari browser and ensure hardware acceleration is enabled in browser settings.',
      });
      emit('checking');
      return null;
    }
  })();

  const workerTask = (async (): Promise<{
    mainCodec: WasmCodec;
    workers: CodecWorkerPool;
  } | null> => {
    if (!apiRes.ok || !simdRes.ok) {
      checkpoints = updateCheckpoint(checkpoints, 'wasm-workers', {
        status: 'failed',
        remediation: 'Requires browser file access and WebAssembly support first.',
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
        remediation:
          'Background workers are blocked or unavailable. Check browser privacy extensions or settings and try again.',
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
