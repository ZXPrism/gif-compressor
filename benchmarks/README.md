# Quality, Speed & Resource Benchmarks

Portable, reproducible benchmark suite evaluating **speed**, **objective visual quality** (spatial + temporal), and **resource usage (RAM + VRAM)** against FFmpeg's GIF encoder. Zero hardcoded OS paths or required global binaries — Python dependencies (`imageio-ffmpeg`, `numpy`, `pillow`, `playwright`, `psutil`, `ruff`) are managed via [`uv`](https://docs.astral.sh/uv/).

## Setup (One-Time)

```bash
uv sync
uv run playwright install chromium
```

## Run

```bash
pnpm bench
```

The benchmark runs `GifCompressorEngine` directly via [`benchmarks/bench.html`](./bench.html) (decoupled from the frontend UI) and automatically compiles `public/codec.wasm` if missing.

Optional flags:

```bash
# Run only RAM/VRAM edge test cases (4K VRAM, streaming RAM, 1000-frame lifecycle)
uv run python benchmarks/run_benchmark.py --edge-only

# Run specific cases only
uv run python benchmarks/run_benchmark.py --only motion-50pct heavy-10mb edge-4k-vram

# Regenerate fixtures
uv run python benchmarks/run_benchmark.py --regen-fixtures

# Use a specific local Chromium/Chrome binary (e.g., hardware GPU browser)
CHROME_BIN=/path/to/chrome uv run python benchmarks/run_benchmark.py

# Explicitly allow software WebGPU (SwiftShader) in GPU-less CI environments
uv run python benchmarks/run_benchmark.py --allow-software-gpu
```

By default, the suite **refuses software WebGPU adapters** (e.g. SwiftShader / Lavapipe / WARP) so speed and hardware VRAM benchmarks always reflect real hardware GPU execution.

If `ffmpeg` is available on `PATH`, the suite also runs a side-by-side FFmpeg reference baseline automatically (pass `--skip-ffmpeg-ref` to skip).

## Edge Test Cases (RAM & VRAM)

In addition to standard workloads (`motion-*`, `ui-sharp-40pct`, `multiscene-35pct`, `heavy-*`), the suite includes three dedicated resource edge cases:

- **`edge-4k-vram`** (`3840×2160`, 16 frames @ 20 fps): Stresses peak WebGPU canvas, burst-snapshot, and readback VRAM (`~31.6 MB` per RGBA frame).
- **`edge-stream-ram`** (`1280×720`, 260 frames @ 25 fps, `239.6M` subrect pixels): Crosses `MAX_CACHED_SUBRECT_PIXELS` (`220M`), forcing the engine's streaming chunk-by-chunk decode path (`cachedSubrects=false`).
- **`edge-long-1000f`** (`480×270`, 1,000 frames @ 33 fps, 4 scenes): Stresses multi-chunk GPU buffer create/destroy lifecycle, worker-pool memory churn, and disposal leak checks.

## Resource Metrics

- **Peak RAM (Δ)**: Real deduplicated OS process-tree memory (`PSS` on Linux, `Private` commit on Windows, `USS` on macOS) sampled via `psutil` across all Chromium processes (browser + renderer/workers + GPU process) in an isolated tab per case, plus delta above pre-case baseline. FFmpeg reference RAM is sampled the same way.
- **Peak VRAM (Buf / HW)**:
  - **Buf**: Exact peak simultaneously live WebGPU `GPUBuffer` bytes (device + `MAP_READ` staging) tracked transparently in `bench.html`, plus post-dispose leak verification (`0 B` expected).
  - **HW**: Real per-process hardware dedicated GPU VRAM via native OS/driver APIs — Windows WDDM PDH (`\GPU Process Memory(*)\Dedicated Usage`), NVIDIA NVML (`ctypes`), or Linux DRM `fdinfo`. Honestly reports `N/A` on software adapters.

## Quality Metrics (Independently Graded via FFmpeg + Pillow + NumPy)

Every compressed GIF is decoded onto the original GIF's exact timestamp grid and upscaled back to original dimensions with Lanczos before scoring — so **downscaling blur**, **dropped-frame stutter**, and **palette/color distortion** are all penalized honestly:

- **SSIM (Mean & Min-frame)**: 8×8 windowed Wang-Bovik structural similarity (`0..1`, higher is better).
- **PSNR (dB)**: Signal fidelity across aligned frames (higher is better).
- **Oklab ΔE (Mean & P95)**: Perceptual human color error (`0` = identical, `<0.02` barely visible, `0.02–0.05` good).
- **Budget Utilization (%)**: `output_bytes / target_bytes` — ideal is `90–99%` (`≤ 100%` without wasting quality).
- **Duration Error (ms)**: Ensures frame thinning preserves exact playback duration.
