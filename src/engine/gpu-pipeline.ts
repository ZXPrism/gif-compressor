import type { GifFrameMeta, GpuAdapterSummary } from '../types/gif';

export interface GpuFrameStats {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly changedCount: number;
  readonly opaqueToTransCount: number;
}

export interface GpuQuantizedChunk {
  /** Tightly packed 8-bit indexed frames, row stride = `outStrideBytes`, frame stride = `outStrideBytes * outHeight`. */
  readonly pixels: Uint8Array;
  readonly outStrideBytes: number;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly stats: readonly GpuFrameStats[];
}

export interface GpuFrameCompositeInput {
  readonly meta: GifFrameMeta;
  /** Offset in bytes inside the uploaded chunk subrect pixel buffer */
  readonly subrectByteOffset: number;
  /** Offset in u32 entries (256 u32s per palette) inside the uploaded palette buffer */
  readonly paletteIndex: number;
  /** True if this frame should be emitted after compositing; false if dropped (still composited for state!) */
  readonly keep: boolean;
  /** True if this frame is a keyframe (no temporal snapping / full refresh) */
  readonly isKeyframe: boolean;
  /** Frame index within emitted frames of this chunk (-1 if not kept) */
  readonly emitIndex: number;
}

const UNIFORM_STRIDE = 256;

const COMPOSITE_WGSL = /* wgsl */ `
struct CompositeParams {
  srcW: u32,
  srcH: u32,
  left: u32,
  top: u32,
  subW: u32,
  subH: u32,
  transparentIdx: i32,
  subrectByteOffset: u32,
  paletteOffset: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> subrects: array<u32>;
@group(0) @binding(2) var<storage, read> palettes: array<u32>;
@group(0) @binding(3) var<storage, read_write> canvas: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.subW || gid.y >= params.subH) {
    return;
  }
  let cx = params.left + gid.x;
  let cy = params.top + gid.y;
  if (cx >= params.srcW || cy >= params.srcH) {
    return;
  }

  let bytePos = params.subrectByteOffset + gid.y * params.subW + gid.x;
  let word = subrects[bytePos >> 2u];
  let idx = (word >> ((bytePos & 3u) * 8u)) & 0xFFu;

  if (i32(idx) == params.transparentIdx) {
    return;
  }

  let rgba = palettes[params.paletteOffset + idx];
  canvas[cy * params.srcW + cx] = rgba;
}
`;

const CLEAR_RECT_WGSL = /* wgsl */ `
struct ClearParams {
  srcW: u32,
  srcH: u32,
  left: u32,
  top: u32,
  subW: u32,
  subH: u32,
  clearRgba: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ClearParams;
@group(0) @binding(1) var<storage, read_write> canvas: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.subW || gid.y >= params.subH) {
    return;
  }
  let cx = params.left + gid.x;
  let cy = params.top + gid.y;
  if (cx >= params.srcW || cy >= params.srcH) {
    return;
  }
  canvas[cy * params.srcW + cx] = params.clearRgba;
}
`;

/**
 * Build the fused WebGPU Compute Kernel (optionally enabling native `shader-f16` and `subgroups`
 * when supported by the hardware GPU):
 *   1. Crisp Mitchell-Netravali (B=1/3, C=1/3) downscale (or exact 1:1 read) from composited canvas
 *   2. Exact sRGB -> Oklab perceptual conversion
 *   3. Temporal deadband snapping against actual displayed quantized canvas (zero ghosting)
 *   4. Single-pass flat-region-gated 8x8 Bayer ordered dithering + shared-memory Oklab palette search
 *      (uses scaled `vec3<f16>` when `shader-f16` is available for 2x ALU throughput & half shared mem)
 *   5. 4-pixels-per-thread packed u8 output (zero race, 4x smaller readback)
 *   6. Subgroup + workgroup reduced atomic dirty bounding-box & transparency-transition counter
 */
function buildResizeQuantizeWgsl(useF16: boolean, useSubgroups: boolean): string {
  const enables = [useF16 ? 'enable f16;' : '', useSubgroups ? 'enable subgroups;' : '']
    .filter((line) => line.length > 0)
    .join('\n');

  const palElemType = useF16 ? 'vec4<f16>' : 'vec4<f32>';
  const loadPalExpr = useF16
    ? 'vec4<f16>(vec3<f16>(paletteOklab[i].xyz * 8.0), f16(0.0))'
    : 'paletteOklab[i]';

  const searchFn = useF16
    ? /* wgsl */ `
fn findBestPalette(lab: vec3<f32>, dithered: vec3<f32>, count: u32, useDither: bool) -> u32 {
  let exactF16 = vec3<f16>(lab * 8.0);
  let dithF16 = vec3<f16>(dithered * 8.0);

  var bestExactIdx = 0u;
  var bestExactD2 = f16(60000.0);
  var bestDithIdx = 0u;
  var bestDithD2 = f16(60000.0);

  for (var i = 0u; i < count; i += 1u) {
    let p = wgPalette[i].xyz;
    let de = exactF16 - p;
    let d2e = dot(de, de);
    if (d2e < bestExactD2) {
      bestExactD2 = d2e;
      bestExactIdx = i;
    }
    if (useDither) {
      let dd = dithF16 - p;
      let d2d = dot(dd, dd);
      if (d2d < bestDithD2) {
        bestDithD2 = d2d;
        bestDithIdx = i;
      }
    }
  }

  // Gate dithering: flat solid colors within ΔE < 0.009 (scaled^2 = 0.0052) stay clean & solid!
  if (!useDither || bestExactD2 < f16(0.0052)) {
    return bestExactIdx;
  }
  return bestDithIdx;
}
`
    : /* wgsl */ `
fn findBestPalette(lab: vec3<f32>, dithered: vec3<f32>, count: u32, useDither: bool) -> u32 {
  var bestExactIdx = 0u;
  var bestExactD2 = 1e9;
  var bestDithIdx = 0u;
  var bestDithD2 = 1e9;

  for (var i = 0u; i < count; i += 1u) {
    let p = wgPalette[i].xyz;
    let de = lab - p;
    let d2e = dot(de, de);
    if (d2e < bestExactD2) {
      bestExactD2 = d2e;
      bestExactIdx = i;
    }
    if (useDither) {
      let dd = dithered - p;
      let d2d = dot(dd, dd);
      if (d2d < bestDithD2) {
        bestDithD2 = d2d;
        bestDithIdx = i;
      }
    }
  }

  // Gate dithering: flat solid colors within ΔE < 0.009 (d2 < 0.000081) stay clean & solid!
  if (!useDither || bestExactD2 < 0.000081) {
    return bestExactIdx;
  }
  return bestDithIdx;
}
`;

  const dispLabLookup = useF16
    ? 'vec3<f32>(wgPalette[prevIdx].xyz) * 0.125'
    : 'wgPalette[prevIdx].xyz';

  const reduceBlock = useSubgroups
    ? /* wgsl */ `
  let sgMinX = subgroupMin(localMinX);
  let sgMaxX = subgroupMax(localMaxX);
  let sgMinY = subgroupMin(localMinY);
  let sgMaxY = subgroupMax(localMaxY);
  let sgChanged = subgroupAdd(localChanged);
  let sgO2T = subgroupAdd(localO2T);

  if (subgroupElect()) {
    if (sgChanged > 0u) {
      atomicMin(&wgMinX, sgMinX);
      atomicMax(&wgMaxX, sgMaxX);
      atomicMin(&wgMinY, sgMinY);
      atomicMax(&wgMaxY, sgMaxY);
      atomicAdd(&wgChanged, sgChanged);
    }
    if (sgO2T > 0u) {
      atomicAdd(&wgOpaqueToTrans, sgO2T);
    }
  }
`
    : /* wgsl */ `
  if (localChanged > 0u) {
    atomicMin(&wgMinX, localMinX);
    atomicMax(&wgMaxX, localMaxX);
    atomicMin(&wgMinY, localMinY);
    atomicMax(&wgMaxY, localMaxY);
    atomicAdd(&wgChanged, localChanged);
  }
  if (localO2T > 0u) {
    atomicAdd(&wgOpaqueToTrans, localO2T);
  }
`;

  return /* wgsl */ `
${enables}

struct QuantParams {
  srcW: u32,
  srcH: u32,
  outW: u32,
  outH: u32,
  outStrideWords: u32,
  frameWordOffset: u32,
  statsIndex: u32,
  numOpaqueColors: u32,
  transparentIdx: u32,
  isKeyframe: u32,
  tauTempSq: f32,
  ditherStrength: f32,
}

struct FrameStatAtomics {
  minX: atomic<u32>,
  minY: atomic<u32>,
  maxX: atomic<u32>,
  maxY: atomic<u32>,
  changedCount: atomic<u32>,
  opaqueToTransCount: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: QuantParams;
@group(0) @binding(1) var<storage, read> canvas: array<u32>;
@group(0) @binding(2) var<storage, read> paletteOklab: array<vec4<f32>, 256>;
@group(0) @binding(3) var<storage, read_write> displayedIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outFrames: array<u32>;
@group(0) @binding(5) var<storage, read_write> frameStats: array<FrameStatAtomics>;

var<workgroup> wgPalette: array<${palElemType}, 256>;
var<workgroup> wgMinX: atomic<u32>;
var<workgroup> wgMinY: atomic<u32>;
var<workgroup> wgMaxX: atomic<u32>;
var<workgroup> wgMaxY: atomic<u32>;
var<workgroup> wgChanged: atomic<u32>;
var<workgroup> wgOpaqueToTrans: atomic<u32>;

// Zero-mean 8x8 Bayer ordered dithering matrix in [-0.492, +0.492] (LZW-friendly periodic pattern)
var<private> BAYER8: array<f32, 64> = array<f32, 64>(
  -0.4921875,  0.0078125, -0.3671875,  0.1328125, -0.4609375,  0.0390625, -0.3359375,  0.1640625,
   0.2578125, -0.2421875,  0.3828125, -0.1171875,  0.2890625, -0.2109375,  0.4140625, -0.0859375,
  -0.3046875,  0.1953125, -0.4296875,  0.0703125, -0.2734375,  0.2265625, -0.3984375,  0.1015625,
   0.4453125, -0.0546875,  0.3203125, -0.1796875,  0.4765625, -0.0234375,  0.3515625, -0.1484375,
  -0.4453125,  0.0546875, -0.3203125,  0.1796875, -0.4765625,  0.0234375, -0.3515625,  0.1484375,
   0.3046875, -0.1953125,  0.4296875, -0.0703125,  0.2734375, -0.2265625,  0.3984375, -0.1015625,
  -0.2578125,  0.2421875, -0.3828125,  0.1171875, -0.2890625,  0.2109375, -0.4140625,  0.0859375,
   0.4921875, -0.0078125,  0.3671875, -0.1328125,  0.4609375, -0.0390625,  0.3359375, -0.1640625
);

fn srgbToLinear(c: f32) -> f32 {
  if (c <= 0.04045) {
    return c * (1.0 / 12.92);
  }
  return pow((c + 0.055) * (1.0 / 1.055), 2.4);
}

fn cbrtPos(v: f32) -> f32 {
  if (v <= 1e-10) {
    return 0.0;
  }
  return pow(v, 1.0 / 3.0);
}

fn rgbToOklab(rgb: vec3<f32>) -> vec3<f32> {
  let rl = srgbToLinear(rgb.x);
  let gl = srgbToLinear(rgb.y);
  let bl = srgbToLinear(rgb.z);

  let l = 0.41222146 * rl + 0.53633255 * gl + 0.051445995 * bl;
  let m = 0.21190350 * rl + 0.68069950 * gl + 0.107396960 * bl;
  let s = 0.08830246 * rl + 0.28171885 * gl + 0.629978700 * bl;

  let l_ = cbrtPos(l);
  let m_ = cbrtPos(m);
  let s_ = cbrtPos(s);

  return vec3<f32>(
    0.21045426 * l_ + 0.79361780 * m_ - 0.004072047 * s_,
    1.97799850 * l_ - 2.42859220 * m_ + 0.450593700 * s_,
    0.025904037 * l_ + 0.78277177 * m_ - 0.808675770 * s_
  );
}

fn unpackRgba(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 0xFFu) * (1.0 / 255.0),
    f32((p >> 8u) & 0xFFu) * (1.0 / 255.0),
    f32((p >> 16u) & 0xFFu) * (1.0 / 255.0),
    f32((p >> 24u) & 0xFFu) * (1.0 / 255.0)
  );
}

// Mitchell-Netravali cubic kernel (B = 1/3, C = 1/3): crisp edges, low ringing
fn mitchell(xRaw: f32) -> f32 {
  let x = abs(xRaw);
  if (x < 1.0) {
    return ((7.0 / 6.0) * x - 2.0) * x * x + (8.0 / 9.0);
  }
  if (x < 2.0) {
    return (((-7.0 / 18.0) * x + 2.0) * x - (10.0 / 3.0)) * x + (16.0 / 9.0);
  }
  return 0.0;
}

fn sampleCanvas(ox: u32, oy: u32) -> vec4<f32> {
  if (params.outW == params.srcW && params.outH == params.srcH) {
    return unpackRgba(canvas[oy * params.srcW + ox]);
  }

  let scaleX = f32(params.srcW) / f32(params.outW);
  let scaleY = f32(params.srcH) / f32(params.outH);
  let cx = (f32(ox) + 0.5) * scaleX - 0.5;
  let cy = (f32(oy) + 0.5) * scaleY - 0.5;

  let invFilterX = 1.0 / max(1.0, scaleX);
  let invFilterY = 1.0 / max(1.0, scaleY);
  // Exact zero-skip Mitchell-Netravali for up to 2.5x downscale; clean exact area-box beyond 2.5x
  let useBox = scaleX > 2.5 || scaleY > 2.5;
  let radX = select(2.0 * max(1.0, scaleX), 0.5 * scaleX, useBox);
  let radY = select(2.0 * max(1.0, scaleY), 0.5 * scaleY, useBox);

  let xStart = u32(max(0.0, floor(cx - radX)));
  let yStart = u32(max(0.0, floor(cy - radY)));
  let xEnd = max(xStart, min(params.srcW - 1u, u32(max(0.0, ceil(cx + radX)))));
  let yEnd = max(yStart, min(params.srcH - 1u, u32(max(0.0, ceil(cy + radY)))));

  var accRgb = vec3<f32>(0.0);
  var accA = 0.0;
  var totalW = 0.0;

  for (var sy = yStart; sy <= yEnd; sy += 1u) {
    let wy = select(mitchell((f32(sy) - cy) * invFilterY), 1.0, useBox);
    if (wy != 0.0) {
      for (var sx = xStart; sx <= xEnd; sx += 1u) {
        let wx = select(mitchell((f32(sx) - cx) * invFilterX), 1.0, useBox);
        let w = wx * wy;
        if (w != 0.0) {
          let c = unpackRgba(canvas[sy * params.srcW + sx]);
          accRgb += c.rgb * (c.a * w);
          accA += c.a * w;
          totalW += w;
        }
      }
    }
  }

  let avgA = accA / max(abs(totalW), 0.0001);
  if (avgA < 0.5) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return vec4<f32>(clamp(accRgb / max(abs(accA), 0.0001), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

${searchFn}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32
) {
  for (var i = lid; i < 256u; i += 64u) {
    wgPalette[i] = ${loadPalExpr};
  }
  if (lid == 0u) {
    atomicStore(&wgMinX, 0xFFFFu);
    atomicStore(&wgMinY, 0xFFFFu);
    atomicStore(&wgMaxX, 0u);
    atomicStore(&wgMaxY, 0u);
    atomicStore(&wgChanged, 0u);
    atomicStore(&wgOpaqueToTrans, 0u);
  }
  workgroupBarrier();

  let xWord = gid.x;
  let y = gid.y;
  let inBounds = xWord < params.outStrideWords && y < params.outH;

  var localMinX = 0xFFFFu;
  var localMaxX = 0u;
  var localMinY = 0xFFFFu;
  var localMaxY = 0u;
  var localChanged = 0u;
  var localO2T = 0u;

  if (inBounds) {
    let dispWordOffset = y * params.outStrideWords + xWord;
    let oldDispWord = displayedIdx[dispWordOffset];
    var newDispWord = oldDispWord;
    var outWord = 0u;

    let trans = params.transparentIdx;
    let keyframe = params.isKeyframe != 0u;
    let numColors = params.numOpaqueColors;
    let useDither = params.ditherStrength > 0.0005;

    for (var lane = 0u; lane < 4u; lane += 1u) {
      let x = xWord * 4u + lane;
      let shift = lane * 8u;

      if (x >= params.outW) {
        outWord |= (trans << shift);
        continue;
      }

      let prevIdx = (oldDispWord >> shift) & 0xFFu;
      let rgba = sampleCanvas(x, y);

      var outIdx = trans;
      var nextDispIdx = prevIdx;

      if (rgba.a < 0.5) {
        if (!keyframe && prevIdx != trans) {
          localO2T += 1u;
        }
        outIdx = trans;
        nextDispIdx = trans;
      } else {
        let lab = rgbToOklab(rgba.rgb);
        var snapped = false;

        if (!keyframe && prevIdx != trans && prevIdx < numColors && params.tauTempSq > 0.0) {
          let dispLab = ${dispLabLookup};
          let diff = lab - dispLab;
          if (dot(diff, diff) <= params.tauTempSq) {
            snapped = true;
            outIdx = trans;
            nextDispIdx = prevIdx;
          }
        }

        if (!snapped) {
          let bayer = BAYER8[((y & 7u) << 3u) | (x & 7u)] * params.ditherStrength;
          let dithered = vec3<f32>(
            clamp(lab.x + bayer, 0.0, 1.0),
            lab.y + bayer * 0.14,
            lab.z + bayer * 0.14
          );
          let best = findBestPalette(lab, dithered, numColors, useDither);
          if (!keyframe && best == prevIdx) {
            outIdx = trans;
            nextDispIdx = prevIdx;
          } else {
            outIdx = best;
            nextDispIdx = best;
            localChanged += 1u;
            localMinX = min(localMinX, x);
            localMaxX = max(localMaxX, x);
          }
        }
      }

      outWord |= (outIdx << shift);
      newDispWord = (newDispWord & ~(0xFFu << shift)) | (nextDispIdx << shift);
    }

    displayedIdx[dispWordOffset] = newDispWord;
    outFrames[params.frameWordOffset + dispWordOffset] = outWord;

    if (localChanged > 0u) {
      localMinY = y;
      localMaxY = y;
    }
  }

  ${reduceBlock}

  workgroupBarrier();

  if (lid == 0u) {
    let ch = atomicLoad(&wgChanged);
    let o2t = atomicLoad(&wgOpaqueToTrans);
    if (ch > 0u) {
      let sIdx = params.statsIndex;
      atomicMin(&frameStats[sIdx].minX, atomicLoad(&wgMinX));
      atomicMin(&frameStats[sIdx].minY, atomicLoad(&wgMinY));
      atomicMax(&frameStats[sIdx].maxX, atomicLoad(&wgMaxX));
      atomicMax(&frameStats[sIdx].maxY, atomicLoad(&wgMaxY));
      atomicAdd(&frameStats[sIdx].changedCount, ch);
    }
    if (o2t > 0u) {
      atomicAdd(&frameStats[params.statsIndex].opaqueToTransCount, o2t);
    }
  }
}
`;
}

function alignUp(value: number, alignment: number): number {
  return Math.ceil(value / alignment) * alignment;
}

function srgbToLinearScalar(v: number): number {
  const x = v / 255;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

/** Precompute 256 vec4<f32> Oklab palette buffer on CPU (~0.01ms) for GPU upload. */
export function buildPaletteOklabFloatBuffer(paletteRgb: Uint8Array): Float32Array {
  const out = new Float32Array(256 * 4);
  const count = Math.min(256, Math.floor(paletteRgb.byteLength / 3));
  for (let i = 0; i < count; i++) {
    const r = srgbToLinearScalar(paletteRgb[i * 3] ?? 0);
    const g = srgbToLinearScalar(paletteRgb[i * 3 + 1] ?? 0);
    const b = srgbToLinearScalar(paletteRgb[i * 3 + 2] ?? 0);

    const l = Math.cbrt(0.41222146 * r + 0.53633255 * g + 0.051445995 * b);
    const m = Math.cbrt(0.2119035 * r + 0.6806995 * g + 0.10739696 * b);
    const s = Math.cbrt(0.08830246 * r + 0.28171885 * g + 0.6299787 * b);

    out[i * 4] = 0.21045426 * l + 0.7936178 * m - 0.004072047 * s;
    out[i * 4 + 1] = 1.9779985 * l - 2.4285922 * m + 0.4505937 * s;
    out[i * 4 + 2] = 0.025904037 * l + 0.78277177 * m - 0.80867577 * s;
    out[i * 4 + 3] = 1.0;
  }
  return out;
}

interface ScratchBufferSlot {
  buf: GPUBuffer;
  size: number;
}

/**
 * WebGPU Compute Pipeline for GIF compositing, downscaling, Oklab quantization,
 * temporal deadband stabilization, and dirty-rect bounding box extraction.
 */
export class GpuGifPipeline {
  private readonly device: GPUDevice;
  private readonly compositePipeline: GPUComputePipeline;
  private readonly clearRectPipeline: GPUComputePipeline;
  private readonly quantizePipeline: GPUComputePipeline;
  private readonly compositeLayout: GPUBindGroupLayout;
  private readonly clearRectLayout: GPUBindGroupLayout;
  private readonly quantizeLayout: GPUBindGroupLayout;

  // Persistent session canvas buffers (reallocated only when GIF dimensions change)
  private canvasW = 0;
  private canvasH = 0;
  private canvasBuf: GPUBuffer | null = null;
  // Lazily allocated only if a frame actually uses GIF disposal method 3 (Restore to Previous)
  private prevCanvasBuf: GPUBuffer | null = null;

  private dispOutW = 0;
  private dispOutH = 0;
  private displayedIdxBuf: GPUBuffer | null = null;

  private burstSnapshotsBuf: GPUBuffer | null = null;
  private burstSnapshotsBytes = 0;
  private burstSnapshotCount = 0;
  private burstSrcW = 0;
  private burstSrcH = 0;

  // Pooled per-chunk scratch buffers (eliminates Dawn/D3D12 create/destroy slab churn!)
  private scratchSubrect: ScratchBufferSlot | null = null;
  private scratchSrcPal: ScratchBufferSlot | null = null;
  private scratchCompUniform: ScratchBufferSlot | null = null;
  private scratchClearUniform: ScratchBufferSlot | null = null;
  private scratchQuantUniform: ScratchBufferSlot | null = null;
  private scratchOutFrames: ScratchBufferSlot | null = null;
  private scratchStats: ScratchBufferSlot | null = null;
  private scratchOutReadback: ScratchBufferSlot | null = null;
  private scratchStatsReadback: ScratchBufferSlot | null = null;

  private paletteOklabBuf: GPUBuffer;

  public readonly summary: GpuAdapterSummary;

  private constructor(
    device: GPUDevice,
    summary: GpuAdapterSummary,
    compositePipeline: GPUComputePipeline,
    clearRectPipeline: GPUComputePipeline,
    quantizePipeline: GPUComputePipeline,
    compositeLayout: GPUBindGroupLayout,
    clearRectLayout: GPUBindGroupLayout,
    quantizeLayout: GPUBindGroupLayout,
  ) {
    this.device = device;
    this.summary = summary;
    this.compositePipeline = compositePipeline;
    this.clearRectPipeline = clearRectPipeline;
    this.quantizePipeline = quantizePipeline;
    this.compositeLayout = compositeLayout;
    this.clearRectLayout = clearRectLayout;
    this.quantizeLayout = quantizeLayout;

    this.paletteOklabBuf = device.createBuffer({
      size: 256 * 4 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  public static async create(): Promise<GpuGifPipeline> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
      throw new Error(
        'WebGPU is not available in this browser. Use a modern Chromium/Edge/Safari browser.',
      );
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }

    const hasSubgroups = adapter.features.has('subgroups');
    const hasF16 = adapter.features.has('shader-f16');
    const requiredFeatures: GPUFeatureName[] = [];
    if (hasSubgroups) {
      requiredFeatures.push('subgroups');
    }
    if (hasF16) {
      requiredFeatures.push('shader-f16');
    }

    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(
          256 * 1024 * 1024,
          adapter.limits.maxStorageBufferBindingSize,
        ),
        maxBufferSize: Math.min(256 * 1024 * 1024, adapter.limits.maxBufferSize),
      },
    });

    const info = adapter.info;
    const parts = [info.vendor, info.architecture, info.description].filter(
      (s): s is string => typeof s === 'string' && s.trim().length > 0,
    );
    const label = parts.length > 0 ? parts.join(' · ') : 'WebGPU GPU';

    const compositeLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const clearRectLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const quantizeLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const compileModule = async (label: string, code: string): Promise<GPUShaderModule> => {
      const mod = device.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        const detail = errs
          .map((m) => `${label}:${m.lineNum}:${m.linePos} ${m.message}`)
          .join('\n');
        throw new Error(`WGSL compile error:\n${detail}`);
      }
      return mod;
    };

    const quantizeWgsl = buildResizeQuantizeWgsl(hasF16, hasSubgroups);

    const [compositeMod, clearRectMod, quantizeMod] = await Promise.all([
      compileModule('composite', COMPOSITE_WGSL),
      compileModule('clearRect', CLEAR_RECT_WGSL),
      compileModule('resizeQuantize', quantizeWgsl),
    ]);

    const [compositePipeline, clearRectPipeline, quantizePipeline] = await Promise.all([
      device.createComputePipelineAsync({
        label: 'compositePipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [compositeLayout] }),
        compute: { module: compositeMod, entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        label: 'clearRectPipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [clearRectLayout] }),
        compute: { module: clearRectMod, entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        label: 'quantizePipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [quantizeLayout] }),
        compute: { module: quantizeMod, entryPoint: 'main' },
      }),
    ]);

    return new GpuGifPipeline(
      device,
      { available: true, label, hasSubgroups, hasF16 },
      compositePipeline,
      clearRectPipeline,
      quantizePipeline,
      compositeLayout,
      clearRectLayout,
      quantizeLayout,
    );
  }

  private acquireScratch(
    current: ScratchBufferSlot | null,
    minBytes: number,
    usage: GPUBufferUsageFlags,
  ): ScratchBufferSlot {
    const needed = Math.max(4, alignUp(minBytes, 4));
    // Reuse existing buffer if big enough and not wildly oversized (>4x & >4MB)
    if (
      current &&
      current.size >= needed &&
      (current.size <= 4 * 1024 * 1024 || current.size <= needed * 4)
    ) {
      return current;
    }
    current?.buf.destroy();
    return {
      buf: this.device.createBuffer({ size: needed, usage }),
      size: needed,
    };
  }

  private writeAlignedSubrects(dst: GPUBuffer, subrectBytes: Uint8Array, paddedLen: number): void {
    if (subrectBytes.byteLength === 0) {
      return;
    }
    if ((subrectBytes.byteLength & 3) === 0) {
      this.device.queue.writeBuffer(
        dst,
        0,
        subrectBytes.buffer,
        subrectBytes.byteOffset,
        subrectBytes.byteLength,
      );
      return;
    }
    const aligned = new Uint8Array(paddedLen);
    aligned.set(subrectBytes);
    this.device.queue.writeBuffer(dst, 0, aligned);
  }

  private ensureCanvas(srcW: number, srcH: number): void {
    const srcBytes = Math.max(4, srcW * srcH * 4);
    if (!this.canvasBuf || this.canvasW !== srcW || this.canvasH !== srcH) {
      this.canvasBuf?.destroy();
      this.prevCanvasBuf?.destroy();
      this.prevCanvasBuf = null;
      this.canvasW = srcW;
      this.canvasH = srcH;
      this.canvasBuf = this.device.createBuffer({
        size: srcBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    }
  }

  private ensurePrevCanvas(srcW: number, srcH: number): GPUBuffer {
    if (!this.prevCanvasBuf) {
      const srcBytes = Math.max(4, srcW * srcH * 4);
      this.prevCanvasBuf = this.device.createBuffer({
        size: srcBytes,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    }
    return this.prevCanvasBuf;
  }

  public hasBurstSnapshots(): boolean {
    return this.burstSnapshotsBuf !== null;
  }

  public getBurstSnapshotsBytes(): number {
    return this.burstSnapshotsBytes;
  }

  /** Reset persistent source & displayed canvases for the start of a GIF pass or burst. */
  public resetSession(
    srcW: number,
    srcH: number,
    outW: number,
    outH: number,
    transparentIdx: number,
  ): void {
    const srcBytes = Math.max(4, srcW * srcH * 4);
    this.ensureCanvas(srcW, srcH);

    const outStrideWords = Math.ceil(outW / 4);
    const dispBytes = Math.max(4, outStrideWords * outH * 4);
    if (!this.displayedIdxBuf || this.dispOutW !== outW || this.dispOutH !== outH) {
      this.displayedIdxBuf?.destroy();
      this.dispOutW = outW;
      this.dispOutH = outH;
      this.displayedIdxBuf = this.device.createBuffer({
        size: dispBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }

    // Clear source canvas to transparent (0) and displayedIdx to transparentIdx packed 4x per u32
    const enc = this.device.createCommandEncoder();
    if (this.canvasBuf) {
      enc.clearBuffer(this.canvasBuf, 0, srcBytes);
    }
    if (this.prevCanvasBuf) {
      enc.clearBuffer(this.prevCanvasBuf, 0, srcBytes);
    }
    this.device.queue.submit([enc.finish()]);

    const fillWord =
      (transparentIdx & 0xff) |
      ((transparentIdx & 0xff) << 8) |
      ((transparentIdx & 0xff) << 16) |
      ((transparentIdx & 0xff) << 24);
    const initDisp = new Uint32Array(outStrideWords * outH);
    initDisp.fill(fillWord);
    this.device.queue.writeBuffer(this.displayedIdxBuf, 0, initDisp);
  }

  public uploadTargetPalette(paletteRgb: Uint8Array): void {
    const oklabFloats = buildPaletteOklabFloatBuffer(paletteRgb);
    this.device.queue.writeBuffer(
      this.paletteOklabBuf,
      0,
      oklabFloats.buffer,
      oklabFloats.byteOffset,
      oklabFloats.byteLength,
    );
  }

  /**
   * Process a contiguous chunk of GIF frames in a single GPU submission:
   * composite (with exact disposal 0/1/2/3) -> downscale -> Oklab quantize + Bayer dither
   * -> temporal deadband snap -> atomic dirty-rect extraction -> read back compact 8-bit indices.
   */
  public async processChunk(options: {
    readonly srcW: number;
    readonly srcH: number;
    readonly outW: number;
    readonly outH: number;
    readonly subrectBytes: Uint8Array;
    readonly srcPalettesRgba: Uint32Array;
    readonly frames: readonly GpuFrameCompositeInput[];
    readonly emittedCount: number;
    readonly numOpaqueColors: number;
    readonly transparentIdx: number;
    readonly tauTemp: number;
    readonly ditherStrength: number;
    readonly prevFrameMeta: GifFrameMeta | null;
  }): Promise<GpuQuantizedChunk> {
    const {
      srcW,
      srcH,
      outW,
      outH,
      subrectBytes,
      srcPalettesRgba,
      frames,
      emittedCount,
      numOpaqueColors,
      transparentIdx,
      tauTemp,
      ditherStrength,
    } = options;

    if (!this.canvasBuf || !this.displayedIdxBuf) {
      throw new Error('GPU session not initialized; call resetSession first');
    }

    const outStrideWords = Math.ceil(outW / 4);
    const outStrideBytes = outStrideWords * 4;
    const frameWordCount = outStrideWords * outH;
    const totalOutWords = Math.max(1, emittedCount * frameWordCount);
    const totalOutBytes = totalOutWords * 4;

    // Upload subrects padded to 4-byte multiple (pooled scratch buffer, zero-copy when aligned)
    const paddedSubLen = Math.max(4, alignUp(subrectBytes.byteLength, 4));
    this.scratchSubrect = this.acquireScratch(
      this.scratchSubrect,
      paddedSubLen,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    const subrectBuf = this.scratchSubrect.buf;
    this.writeAlignedSubrects(subrectBuf, subrectBytes, paddedSubLen);

    const palByteLen = Math.max(4, srcPalettesRgba.byteLength);
    this.scratchSrcPal = this.acquireScratch(
      this.scratchSrcPal,
      palByteLen,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    const srcPalBuf = this.scratchSrcPal.buf;
    if (srcPalettesRgba.byteLength > 0) {
      this.device.queue.writeBuffer(
        srcPalBuf,
        0,
        srcPalettesRgba.buffer,
        srcPalettesRgba.byteOffset,
        srcPalettesRgba.byteLength,
      );
    }

    // Dynamic uniform buffers for all frames in this chunk
    const compUniformBytes = Math.max(UNIFORM_STRIDE, frames.length * UNIFORM_STRIDE);
    const compUniformData = new ArrayBuffer(compUniformBytes);
    const compU32 = new Uint32Array(compUniformData);
    const compI32 = new Int32Array(compUniformData);

    const clearUniformBytes = Math.max(UNIFORM_STRIDE, frames.length * UNIFORM_STRIDE);
    const clearUniformData = new ArrayBuffer(clearUniformBytes);
    const clearU32 = new Uint32Array(clearUniformData);

    const quantUniformBytes = Math.max(UNIFORM_STRIDE, Math.max(1, emittedCount) * UNIFORM_STRIDE);
    const quantUniformData = new ArrayBuffer(quantUniformBytes);
    const quantU32 = new Uint32Array(quantUniformData);
    const quantF32 = new Float32Array(quantUniformData);

    let clearSlotCount = 0;
    const clearSlots: number[] = new Array<number>(frames.length).fill(-1);
    let prevMeta = options.prevFrameMeta;

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f) {
        continue;
      }
      if (prevMeta?.disposal === 2) {
        const cSlot = clearSlotCount++;
        clearSlots[i] = cSlot;
        const cOff = (cSlot * UNIFORM_STRIDE) / 4;
        clearU32[cOff] = srcW;
        clearU32[cOff + 1] = srcH;
        clearU32[cOff + 2] = prevMeta.left;
        clearU32[cOff + 3] = prevMeta.top;
        clearU32[cOff + 4] = prevMeta.width;
        clearU32[cOff + 5] = prevMeta.height;
        clearU32[cOff + 6] = 0x00000000;
        clearU32[cOff + 7] = 0;
      }

      const uOff = (i * UNIFORM_STRIDE) / 4;
      compU32[uOff] = srcW;
      compU32[uOff + 1] = srcH;
      compU32[uOff + 2] = f.meta.left;
      compU32[uOff + 3] = f.meta.top;
      compU32[uOff + 4] = f.meta.width;
      compU32[uOff + 5] = f.meta.height;
      compI32[uOff + 6] = f.meta.transparentIndex;
      compU32[uOff + 7] = f.subrectByteOffset;
      compU32[uOff + 8] = f.paletteIndex * 256;

      if (f.keep && f.emitIndex >= 0) {
        const qOff = (f.emitIndex * UNIFORM_STRIDE) / 4;
        quantU32[qOff] = srcW;
        quantU32[qOff + 1] = srcH;
        quantU32[qOff + 2] = outW;
        quantU32[qOff + 3] = outH;
        quantU32[qOff + 4] = outStrideWords;
        quantU32[qOff + 5] = f.emitIndex * frameWordCount;
        quantU32[qOff + 6] = f.emitIndex;
        quantU32[qOff + 7] = numOpaqueColors;
        quantU32[qOff + 8] = transparentIdx;
        quantU32[qOff + 9] = f.isKeyframe ? 1 : 0;
        quantF32[qOff + 10] = tauTemp * tauTemp;
        quantF32[qOff + 11] = ditherStrength;
      }

      prevMeta = f.meta;
    }

    this.scratchCompUniform = this.acquireScratch(
      this.scratchCompUniform,
      compUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const compUniformBuf = this.scratchCompUniform.buf;
    this.device.queue.writeBuffer(compUniformBuf, 0, compUniformData);

    this.scratchClearUniform = this.acquireScratch(
      this.scratchClearUniform,
      clearUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const clearUniformBuf = this.scratchClearUniform.buf;
    if (clearSlotCount > 0) {
      this.device.queue.writeBuffer(clearUniformBuf, 0, clearUniformData);
    }

    this.scratchQuantUniform = this.acquireScratch(
      this.scratchQuantUniform,
      quantUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const quantUniformBuf = this.scratchQuantUniform.buf;
    if (emittedCount > 0) {
      this.device.queue.writeBuffer(quantUniformBuf, 0, quantUniformData);
    }

    this.scratchOutFrames = this.acquireScratch(
      this.scratchOutFrames,
      totalOutBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    );
    const outFramesBuf = this.scratchOutFrames.buf;

    const statsCount = Math.max(1, emittedCount);
    const statsBytes = statsCount * 6 * 4;
    const initStats = new Uint32Array(statsCount * 6);
    for (let k = 0; k < statsCount; k++) {
      initStats[k * 6] = 0xffff; // minX
      initStats[k * 6 + 1] = 0xffff; // minY
      initStats[k * 6 + 2] = 0; // maxX
      initStats[k * 6 + 3] = 0; // maxY
      initStats[k * 6 + 4] = 0; // changedCount
      initStats[k * 6 + 5] = 0; // opaqueToTransCount
    }
    this.scratchStats = this.acquireScratch(
      this.scratchStats,
      statsBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    );
    const statsBuf = this.scratchStats.buf;
    this.device.queue.writeBuffer(statsBuf, 0, initStats);

    this.scratchOutReadback = this.acquireScratch(
      this.scratchOutReadback,
      totalOutBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const outReadbackBuf = this.scratchOutReadback.buf;
    this.scratchStatsReadback = this.acquireScratch(
      this.scratchStatsReadback,
      statsBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const statsReadbackBuf = this.scratchStatsReadback.buf;

    const compBindGroup = this.device.createBindGroup({
      layout: this.compositeLayout,
      entries: [
        { binding: 0, resource: { buffer: compUniformBuf, size: 48 } },
        { binding: 1, resource: { buffer: subrectBuf } },
        { binding: 2, resource: { buffer: srcPalBuf } },
        { binding: 3, resource: { buffer: this.canvasBuf } },
      ],
    });

    const clearBindGroup = this.device.createBindGroup({
      layout: this.clearRectLayout,
      entries: [
        { binding: 0, resource: { buffer: clearUniformBuf, size: 32 } },
        { binding: 1, resource: { buffer: this.canvasBuf } },
      ],
    });

    const quantBindGroup = this.device.createBindGroup({
      layout: this.quantizeLayout,
      entries: [
        { binding: 0, resource: { buffer: quantUniformBuf, size: 48 } },
        { binding: 1, resource: { buffer: this.canvasBuf } },
        { binding: 2, resource: { buffer: this.paletteOklabBuf } },
        { binding: 3, resource: { buffer: this.displayedIdxBuf } },
        { binding: 4, resource: { buffer: outFramesBuf } },
        { binding: 5, resource: { buffer: statsBuf } },
      ],
    });

    const canvasBytes = srcW * srcH * 4;
    const encoder = this.device.createCommandEncoder();
    let prevForDisp = options.prevFrameMeta;

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f) {
        continue;
      }

      // 1. Apply previous frame's disposal method
      if (prevForDisp) {
        if (prevForDisp.disposal === 2) {
          const cSlot = clearSlots[i] ?? -1;
          if (cSlot >= 0 && prevForDisp.width > 0 && prevForDisp.height > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.clearRectPipeline);
            pass.setBindGroup(0, clearBindGroup, [cSlot * UNIFORM_STRIDE]);
            pass.dispatchWorkgroups(
              Math.ceil(prevForDisp.width / 8),
              Math.ceil(prevForDisp.height / 8),
            );
            pass.end();
          }
        } else if (prevForDisp.disposal === 3) {
          const prevBuf = this.ensurePrevCanvas(srcW, srcH);
          encoder.copyBufferToBuffer(prevBuf, 0, this.canvasBuf, 0, canvasBytes);
        }
      }

      // 2. If THIS frame uses disposal 3 (Restore to Previous), snapshot canvas before drawing it
      if (f.meta.disposal === 3) {
        const prevBuf = this.ensurePrevCanvas(srcW, srcH);
        encoder.copyBufferToBuffer(this.canvasBuf, 0, prevBuf, 0, canvasBytes);
      }

      // 3. Composite this frame's indexed subrect onto GPU canvas
      if (f.meta.width > 0 && f.meta.height > 0) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.compositePipeline);
        pass.setBindGroup(0, compBindGroup, [i * UNIFORM_STRIDE]);
        pass.dispatchWorkgroups(Math.ceil(f.meta.width / 8), Math.ceil(f.meta.height / 8));
        pass.end();
      }

      // 4. If frame is kept, run fused downscale + Oklab quantize + temporal snap + dirty rect
      if (f.keep && f.emitIndex >= 0) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.quantizePipeline);
        pass.setBindGroup(0, quantBindGroup, [f.emitIndex * UNIFORM_STRIDE]);
        pass.dispatchWorkgroups(Math.ceil(outStrideWords / 8), Math.ceil(outH / 8));
        pass.end();
      }

      prevForDisp = f.meta;
    }

    if (emittedCount > 0) {
      encoder.copyBufferToBuffer(outFramesBuf, 0, outReadbackBuf, 0, totalOutBytes);
      encoder.copyBufferToBuffer(statsBuf, 0, statsReadbackBuf, 0, statsBytes);
    }

    this.device.queue.submit([encoder.finish()]);

    let pixels = new Uint8Array(0);
    const stats: GpuFrameStats[] = [];

    if (emittedCount > 0) {
      await Promise.all([
        outReadbackBuf.mapAsync(GPUMapMode.READ, 0, totalOutBytes),
        statsReadbackBuf.mapAsync(GPUMapMode.READ, 0, statsBytes),
      ]);

      const mappedOut = new Uint8Array(outReadbackBuf.getMappedRange(0, totalOutBytes));
      pixels = new Uint8Array(mappedOut.byteLength);
      pixels.set(mappedOut);
      outReadbackBuf.unmap();

      const mappedStats = new Uint32Array(statsReadbackBuf.getMappedRange(0, statsBytes));
      for (let k = 0; k < emittedCount; k++) {
        stats.push({
          minX: mappedStats[k * 6] ?? 0xffff,
          minY: mappedStats[k * 6 + 1] ?? 0xffff,
          maxX: mappedStats[k * 6 + 2] ?? 0,
          maxY: mappedStats[k * 6 + 3] ?? 0,
          changedCount: mappedStats[k * 6 + 4] ?? 0,
          opaqueToTransCount: mappedStats[k * 6 + 5] ?? 0,
        });
      }
      statsReadbackBuf.unmap();
    }

    return {
      pixels,
      outStrideBytes,
      outWidth: outW,
      outHeight: outH,
      stats,
    };
  }

  /**
   * Fast GPU-only composite pass (zero CPU readback!) that walks source frames chunk-by-chunk
   * and captures exact composited RGBA snapshots for selected burst frame indices in VRAM.
   * Subsequent ladder probes quantize directly from these VRAM snapshots in milliseconds.
   */
  public beginBurstCapture(srcW: number, srcH: number, totalSnapshots: number): void {
    const canvasBytes = Math.max(4, srcW * srcH * 4);
    this.ensureCanvas(srcW, srcH);

    this.burstSnapshotsBuf?.destroy();
    this.burstSnapshotCount = Math.max(1, totalSnapshots);
    this.burstSrcW = srcW;
    this.burstSrcH = srcH;
    this.burstSnapshotsBytes = canvasBytes * this.burstSnapshotCount;
    this.burstSnapshotsBuf = this.device.createBuffer({
      size: this.burstSnapshotsBytes,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    const enc = this.device.createCommandEncoder();
    if (this.canvasBuf) {
      enc.clearBuffer(this.canvasBuf, 0, canvasBytes);
    }
    if (this.prevCanvasBuf) {
      enc.clearBuffer(this.prevCanvasBuf, 0, canvasBytes);
    }
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Composite a chunk of source frames on GPU without readback, copying any frame with
   * `captureSlot >= 0` into `burstSnapshotsBuf`.
   */
  public feedBurstCaptureChunk(options: {
    readonly srcW: number;
    readonly srcH: number;
    readonly subrectBytes: Uint8Array;
    readonly srcPalettesRgba: Uint32Array;
    readonly frames: readonly {
      readonly meta: GifFrameMeta;
      readonly subrectByteOffset: number;
      readonly paletteIndex: number;
      readonly captureSlot: number;
    }[];
    readonly prevFrameMeta: GifFrameMeta | null;
  }): void {
    const { srcW, srcH, subrectBytes, srcPalettesRgba, frames } = options;
    if (!this.canvasBuf || !this.burstSnapshotsBuf) {
      throw new Error('Burst capture session not initialized');
    }

    const paddedSubLen = Math.max(4, alignUp(subrectBytes.byteLength, 4));
    this.scratchSubrect = this.acquireScratch(
      this.scratchSubrect,
      paddedSubLen,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    const subrectBuf = this.scratchSubrect.buf;
    this.writeAlignedSubrects(subrectBuf, subrectBytes, paddedSubLen);

    const palByteLen = Math.max(4, srcPalettesRgba.byteLength);
    this.scratchSrcPal = this.acquireScratch(
      this.scratchSrcPal,
      palByteLen,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    const srcPalBuf = this.scratchSrcPal.buf;
    if (srcPalettesRgba.byteLength > 0) {
      this.device.queue.writeBuffer(
        srcPalBuf,
        0,
        srcPalettesRgba.buffer,
        srcPalettesRgba.byteOffset,
        srcPalettesRgba.byteLength,
      );
    }

    const compUniformBytes = Math.max(UNIFORM_STRIDE, frames.length * UNIFORM_STRIDE);
    const compUniformData = new ArrayBuffer(compUniformBytes);
    const compU32 = new Uint32Array(compUniformData);
    const compI32 = new Int32Array(compUniformData);

    const clearUniformBytes = Math.max(UNIFORM_STRIDE, frames.length * UNIFORM_STRIDE);
    const clearUniformData = new ArrayBuffer(clearUniformBytes);
    const clearU32 = new Uint32Array(clearUniformData);

    let clearSlotCount = 0;
    const clearSlots: number[] = new Array<number>(frames.length).fill(-1);
    let prevMeta = options.prevFrameMeta;

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f) {
        continue;
      }
      if (prevMeta?.disposal === 2) {
        const cSlot = clearSlotCount++;
        clearSlots[i] = cSlot;
        const cOff = (cSlot * UNIFORM_STRIDE) / 4;
        clearU32[cOff] = srcW;
        clearU32[cOff + 1] = srcH;
        clearU32[cOff + 2] = prevMeta.left;
        clearU32[cOff + 3] = prevMeta.top;
        clearU32[cOff + 4] = prevMeta.width;
        clearU32[cOff + 5] = prevMeta.height;
        clearU32[cOff + 6] = 0;
        clearU32[cOff + 7] = 0;
      }

      const uOff = (i * UNIFORM_STRIDE) / 4;
      compU32[uOff] = srcW;
      compU32[uOff + 1] = srcH;
      compU32[uOff + 2] = f.meta.left;
      compU32[uOff + 3] = f.meta.top;
      compU32[uOff + 4] = f.meta.width;
      compU32[uOff + 5] = f.meta.height;
      compI32[uOff + 6] = f.meta.transparentIndex;
      compU32[uOff + 7] = f.subrectByteOffset;
      compU32[uOff + 8] = f.paletteIndex * 256;
      prevMeta = f.meta;
    }

    this.scratchCompUniform = this.acquireScratch(
      this.scratchCompUniform,
      compUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const compUniformBuf = this.scratchCompUniform.buf;
    this.device.queue.writeBuffer(compUniformBuf, 0, compUniformData);

    this.scratchClearUniform = this.acquireScratch(
      this.scratchClearUniform,
      clearUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const clearUniformBuf = this.scratchClearUniform.buf;
    if (clearSlotCount > 0) {
      this.device.queue.writeBuffer(clearUniformBuf, 0, clearUniformData);
    }

    const compBindGroup = this.device.createBindGroup({
      layout: this.compositeLayout,
      entries: [
        { binding: 0, resource: { buffer: compUniformBuf, size: 48 } },
        { binding: 1, resource: { buffer: subrectBuf } },
        { binding: 2, resource: { buffer: srcPalBuf } },
        { binding: 3, resource: { buffer: this.canvasBuf } },
      ],
    });

    const clearBindGroup = this.device.createBindGroup({
      layout: this.clearRectLayout,
      entries: [
        { binding: 0, resource: { buffer: clearUniformBuf, size: 32 } },
        { binding: 1, resource: { buffer: this.canvasBuf } },
      ],
    });

    const canvasBytes = srcW * srcH * 4;
    const encoder = this.device.createCommandEncoder();
    let prevForDisp = options.prevFrameMeta;

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f) {
        continue;
      }

      if (prevForDisp) {
        if (prevForDisp.disposal === 2) {
          const cSlot = clearSlots[i] ?? -1;
          if (cSlot >= 0 && prevForDisp.width > 0 && prevForDisp.height > 0) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.clearRectPipeline);
            pass.setBindGroup(0, clearBindGroup, [cSlot * UNIFORM_STRIDE]);
            pass.dispatchWorkgroups(
              Math.ceil(prevForDisp.width / 8),
              Math.ceil(prevForDisp.height / 8),
            );
            pass.end();
          }
        } else if (prevForDisp.disposal === 3) {
          const prevBuf = this.ensurePrevCanvas(srcW, srcH);
          encoder.copyBufferToBuffer(prevBuf, 0, this.canvasBuf, 0, canvasBytes);
        }
      }

      if (f.meta.disposal === 3) {
        const prevBuf = this.ensurePrevCanvas(srcW, srcH);
        encoder.copyBufferToBuffer(this.canvasBuf, 0, prevBuf, 0, canvasBytes);
      }

      if (f.meta.width > 0 && f.meta.height > 0) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.compositePipeline);
        pass.setBindGroup(0, compBindGroup, [i * UNIFORM_STRIDE]);
        pass.dispatchWorkgroups(Math.ceil(f.meta.width / 8), Math.ceil(f.meta.height / 8));
        pass.end();
      }

      if (f.captureSlot >= 0 && f.captureSlot < this.burstSnapshotCount) {
        encoder.copyBufferToBuffer(
          this.canvasBuf,
          0,
          this.burstSnapshotsBuf,
          f.captureSlot * canvasBytes,
          canvasBytes,
        );
      }

      prevForDisp = f.meta;
    }

    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Quantize selected VRAM-resident burst snapshots at a given ladder setting in a single GPU submit.
   */
  public async quantizeBurstSnapshots(options: {
    readonly snapshotSlots: readonly number[];
    readonly isKeyframeFlags: readonly boolean[];
    readonly outW: number;
    readonly outH: number;
    readonly paletteRgb: Uint8Array;
    readonly numOpaqueColors: number;
    readonly transparentIdx: number;
    readonly tauTemp: number;
    readonly ditherStrength: number;
  }): Promise<GpuQuantizedChunk> {
    if (!this.burstSnapshotsBuf || !this.canvasBuf) {
      throw new Error('No burst snapshots captured in VRAM');
    }

    const {
      snapshotSlots,
      isKeyframeFlags,
      outW,
      outH,
      paletteRgb,
      numOpaqueColors,
      transparentIdx,
      tauTemp,
      ditherStrength,
    } = options;
    const count = snapshotSlots.length;
    const srcW = this.burstSrcW;
    const srcH = this.burstSrcH;
    const canvasBytes = srcW * srcH * 4;

    this.uploadTargetPalette(paletteRgb);

    const outStrideWords = Math.ceil(outW / 4);
    const outStrideBytes = outStrideWords * 4;
    const dispBytes = Math.max(4, outStrideWords * outH * 4);
    if (!this.displayedIdxBuf || this.dispOutW !== outW || this.dispOutH !== outH) {
      this.displayedIdxBuf?.destroy();
      this.dispOutW = outW;
      this.dispOutH = outH;
      this.displayedIdxBuf = this.device.createBuffer({
        size: dispBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }

    const fillWord =
      (transparentIdx & 0xff) |
      ((transparentIdx & 0xff) << 8) |
      ((transparentIdx & 0xff) << 16) |
      ((transparentIdx & 0xff) << 24);
    const initDisp = new Uint32Array(outStrideWords * outH);
    initDisp.fill(fillWord);
    this.device.queue.writeBuffer(this.displayedIdxBuf, 0, initDisp);

    const frameWordCount = outStrideWords * outH;
    const totalOutBytes = Math.max(4, count * frameWordCount * 4);
    const quantUniformBytes = Math.max(UNIFORM_STRIDE, count * UNIFORM_STRIDE);
    const quantUniformData = new ArrayBuffer(quantUniformBytes);
    const quantU32 = new Uint32Array(quantUniformData);
    const quantF32 = new Float32Array(quantUniformData);

    for (let i = 0; i < count; i++) {
      const qOff = (i * UNIFORM_STRIDE) / 4;
      quantU32[qOff] = srcW;
      quantU32[qOff + 1] = srcH;
      quantU32[qOff + 2] = outW;
      quantU32[qOff + 3] = outH;
      quantU32[qOff + 4] = outStrideWords;
      quantU32[qOff + 5] = i * frameWordCount;
      quantU32[qOff + 6] = i;
      quantU32[qOff + 7] = numOpaqueColors;
      quantU32[qOff + 8] = transparentIdx;
      quantU32[qOff + 9] = isKeyframeFlags[i] ? 1 : 0;
      quantF32[qOff + 10] = tauTemp * tauTemp;
      quantF32[qOff + 11] = ditherStrength;
    }

    this.scratchQuantUniform = this.acquireScratch(
      this.scratchQuantUniform,
      quantUniformBytes,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    const quantUniformBuf = this.scratchQuantUniform.buf;
    this.device.queue.writeBuffer(quantUniformBuf, 0, quantUniformData);

    this.scratchOutFrames = this.acquireScratch(
      this.scratchOutFrames,
      totalOutBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    );
    const outFramesBuf = this.scratchOutFrames.buf;

    const statsCount = Math.max(1, count);
    const statsBytes = statsCount * 6 * 4;
    const initStats = new Uint32Array(statsCount * 6);
    for (let k = 0; k < statsCount; k++) {
      initStats[k * 6] = 0xffff;
      initStats[k * 6 + 1] = 0xffff;
      initStats[k * 6 + 2] = 0;
      initStats[k * 6 + 3] = 0;
      initStats[k * 6 + 4] = 0;
      initStats[k * 6 + 5] = 0;
    }
    this.scratchStats = this.acquireScratch(
      this.scratchStats,
      statsBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    );
    const statsBuf = this.scratchStats.buf;
    this.device.queue.writeBuffer(statsBuf, 0, initStats);

    this.scratchOutReadback = this.acquireScratch(
      this.scratchOutReadback,
      totalOutBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const outReadbackBuf = this.scratchOutReadback.buf;
    this.scratchStatsReadback = this.acquireScratch(
      this.scratchStatsReadback,
      statsBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const statsReadbackBuf = this.scratchStatsReadback.buf;

    const quantBindGroup = this.device.createBindGroup({
      layout: this.quantizeLayout,
      entries: [
        { binding: 0, resource: { buffer: quantUniformBuf, size: 48 } },
        { binding: 1, resource: { buffer: this.canvasBuf } },
        { binding: 2, resource: { buffer: this.paletteOklabBuf } },
        { binding: 3, resource: { buffer: this.displayedIdxBuf } },
        { binding: 4, resource: { buffer: outFramesBuf } },
        { binding: 5, resource: { buffer: statsBuf } },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    for (let i = 0; i < count; i++) {
      const slot = snapshotSlots[i] ?? 0;
      encoder.copyBufferToBuffer(
        this.burstSnapshotsBuf,
        slot * canvasBytes,
        this.canvasBuf,
        0,
        canvasBytes,
      );
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.quantizePipeline);
      pass.setBindGroup(0, quantBindGroup, [i * UNIFORM_STRIDE]);
      pass.dispatchWorkgroups(Math.ceil(outStrideWords / 8), Math.ceil(outH / 8));
      pass.end();
    }

    encoder.copyBufferToBuffer(outFramesBuf, 0, outReadbackBuf, 0, totalOutBytes);
    encoder.copyBufferToBuffer(statsBuf, 0, statsReadbackBuf, 0, statsBytes);
    this.device.queue.submit([encoder.finish()]);

    await Promise.all([
      outReadbackBuf.mapAsync(GPUMapMode.READ, 0, totalOutBytes),
      statsReadbackBuf.mapAsync(GPUMapMode.READ, 0, statsBytes),
    ]);

    const mappedOut = new Uint8Array(outReadbackBuf.getMappedRange(0, totalOutBytes));
    const pixels = new Uint8Array(mappedOut.byteLength);
    pixels.set(mappedOut);
    outReadbackBuf.unmap();

    const mappedStats = new Uint32Array(statsReadbackBuf.getMappedRange(0, statsBytes));
    const stats: GpuFrameStats[] = [];
    for (let k = 0; k < count; k++) {
      stats.push({
        minX: mappedStats[k * 6] ?? 0xffff,
        minY: mappedStats[k * 6 + 1] ?? 0xffff,
        maxX: mappedStats[k * 6 + 2] ?? 0,
        maxY: mappedStats[k * 6 + 3] ?? 0,
        changedCount: mappedStats[k * 6 + 4] ?? 0,
        opaqueToTransCount: mappedStats[k * 6 + 5] ?? 0,
      });
    }
    statsReadbackBuf.unmap();

    return {
      pixels,
      outStrideBytes,
      outWidth: outW,
      outHeight: outH,
      stats,
    };
  }

  public releaseScratchBuffers(): void {
    this.scratchSubrect?.buf.destroy();
    this.scratchSubrect = null;
    this.scratchSrcPal?.buf.destroy();
    this.scratchSrcPal = null;
    this.scratchCompUniform?.buf.destroy();
    this.scratchCompUniform = null;
    this.scratchClearUniform?.buf.destroy();
    this.scratchClearUniform = null;
    this.scratchQuantUniform?.buf.destroy();
    this.scratchQuantUniform = null;
    this.scratchOutFrames?.buf.destroy();
    this.scratchOutFrames = null;
    this.scratchStats?.buf.destroy();
    this.scratchStats = null;
    this.scratchOutReadback?.buf.destroy();
    this.scratchOutReadback = null;
    this.scratchStatsReadback?.buf.destroy();
    this.scratchStatsReadback = null;
  }

  public releaseBurstSnapshots(): void {
    this.burstSnapshotsBuf?.destroy();
    this.burstSnapshotsBuf = null;
    this.burstSnapshotsBytes = 0;
    this.burstSnapshotCount = 0;
  }

  public dispose(): void {
    this.releaseScratchBuffers();
    this.releaseBurstSnapshots();
    this.canvasBuf?.destroy();
    this.canvasBuf = null;
    this.prevCanvasBuf?.destroy();
    this.prevCanvasBuf = null;
    this.displayedIdxBuf?.destroy();
    this.displayedIdxBuf = null;
    this.paletteOklabBuf.destroy();
    this.device.destroy();
  }
}
