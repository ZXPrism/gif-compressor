# GIF Squeeze

A fast, zero-clutter, **target-size-first** GIF compressor that runs 100% locally in your browser using **WebGPU compute shaders** and a **multi-worker Rust/WASM (`simd128`) codec** — deployable as a static site on GitHub Pages with no server uploads.

## Why

Most web GIF compressors are ad-heavy, require uploading large files to a remote server, take tens of seconds, and force guess-and-check because you cannot set a target output size beforehand.

GIF Squeeze eliminates all three:

- **Target-size-first**: Pick a hard maximum size (e.g. `≤ 10 MB` for GitHub/Discord/Slack) and preview estimated dimensions, FPS, and palette size live before compressing.
- **Sub-second local processing**: Parallel Rust/WASM LZW decode/encode across Web Workers + WebGPU compute shaders for compositing, downscaling, perceptual Oklab quantization, and dirty-rect extraction.
- **Zero uploads, static hosting**: No backend and no `SharedArrayBuffer` / `COOP`+`COEP` headers required — runs cleanly on GitHub Pages.

## Prerequisites

- **Browser**: WebGPU-capable browser (Chrome, Edge, or modern Safari/Firefox with WebGPU).
- **Build toolchain**:
  - [Node.js](https://nodejs.org/) (v22+) & [pnpm](https://pnpm.io/)
  - [Rust](https://www.rust-lang.org/) with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- **Benchmarks (optional)**: [uv](https://docs.astral.sh/uv/) (manages Python, `imageio-ffmpeg`, `numpy`, `pillow`, `playwright`, and `ruff`).

## Quick Start

```bash
pnpm install
pnpm dev
```

`pnpm dev` automatically builds `public/codec.wasm` on first run if missing and starts Vite at `http://localhost:5173/`.

## Scripts

| Command             | Description                                                                                             |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| `pnpm dev`          | Build WASM (if needed) and start Vite dev server                                                        |
| `pnpm build`        | Build release WASM codec, typecheck, and bundle static site to `dist/`                                  |
| `pnpm preview`      | Serve production `dist/` bundle locally                                                                 |
| `pnpm typecheck`    | Run strict TypeScript check (`tsc --noEmit`)                                                            |
| `pnpm lint`         | Run strict type-checked ESLint                                                                          |
| `pnpm format:check` | Check Prettier formatting                                                                               |
| `pnpm test`         | Run Rust unit tests (`cargo test`) and Vitest integration tests                                         |
| `pnpm lint:py`      | Lint `benchmarks/` with `ruff` via `uv`                                                                 |
| `pnpm bench`        | Run the portable quality + speed benchmark suite (see [`benchmarks/README.md`](./benchmarks/README.md)) |

## Architecture

```text
Drop GIF
  ├─► Rust/WASM Scanner (~1–5 ms)        Sub-block jump scan for frame offsets & byte weights
  ├─► Worker Pool (Rust/WASM SIMD128)    Parallel LZW decode across CPU cores
  ├─► WebGPU Compute Pipeline            Compositing (disposal 0–3), downscaling, Oklab
  │                                      quantization, temporal deadband, atomic dirty rects
  ├─► Target-Size Controller             Parallel burst curve probe (feedforward) + chunk-level
  │                                      closed-loop rate control + surgical overshoot clamp
  └─► Worker Pool (Rust/WASM SIMD128)    Parallel perceptual Oklab Lossy LZW encode & mux
```

## Benchmarks

See [`benchmarks/README.md`](./benchmarks/README.md) for setup and independent SSIM / PSNR / Oklab ΔE + speed grading against FFmpeg.

## Deployment (GitHub Pages)

A GitHub Actions workflow is included at [`.github/workflows/deploy.yml`](./.github/workflows/deploy.yml). Enable **Pages → Source: GitHub Actions** in repository settings to deploy `dist/` automatically on pushes to `main`.

## License

[MIT](./LICENSE)
