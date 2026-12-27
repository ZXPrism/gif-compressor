# Quality & Speed Benchmarks

Portable, reproducible benchmark suite evaluating both **speed** and **objective visual quality** (spatial + temporal) against FFmpeg's GIF encoder. Zero hardcoded OS paths or required global binaries — Python dependencies (`imageio-ffmpeg`, `numpy`, `pillow`, `playwright`, `ruff`) are managed via [`uv`](https://docs.astral.sh/uv/).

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
# Run specific cases only
uv run python benchmarks/run_benchmark.py --only motion-50pct heavy-10mb

# Regenerate fixtures
uv run python benchmarks/run_benchmark.py --regen-fixtures

# Use a specific local Chromium/Chrome binary (e.g., hardware GPU browser)
CHROME_BIN=/path/to/chrome uv run python benchmarks/run_benchmark.py

# Explicitly allow software WebGPU (SwiftShader) in GPU-less CI environments
uv run python benchmarks/run_benchmark.py --allow-software-gpu
```

By default, the suite **refuses software WebGPU adapters** (e.g. SwiftShader / Lavapipe / WARP) so speed benchmarks always reflect real hardware GPU execution.

If `ffmpeg` is available on `PATH`, the suite also runs a side-by-side FFmpeg reference baseline automatically (pass `--skip-ffmpeg-ref` to skip).

## Metrics (Independently Graded via Pillow + NumPy)

Every compressed GIF is decoded onto the original GIF's exact timestamp grid and upscaled back to original dimensions with Lanczos before scoring — so **downscaling blur**, **dropped-frame stutter**, and **palette/color distortion** are all penalized honestly:

- **SSIM (Mean & Min-frame)**: 8×8 windowed Wang-Bovik structural similarity (`0..1`, higher is better).
- **PSNR (dB)**: Signal fidelity across aligned frames (higher is better).
- **Oklab ΔE (Mean & P95)**: Perceptual human color error (`0` = identical, `<0.02` barely visible, `0.02–0.05` good).
- **Budget Utilization (%)**: `output_bytes / target_bytes` — ideal is `90–99%` (`≤ 100%` without wasting quality).
- **Duration Error (ms)**: Ensures frame thinning preserves exact playback duration.
