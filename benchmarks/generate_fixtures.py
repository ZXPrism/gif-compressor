#!/usr/bin/env python3
"""Generate deterministic, cross-platform benchmark GIF fixtures using NumPy + Pillow.

Zero external OS binaries or hardcoded system font paths required. Every fixture is encoded
independently via Pillow's GIF encoder (adaptive per-frame palettes + Floyd-Steinberg dither)
to reflect real-world bloated GIFs across four distinct content profiles:

  1. motion-hd.gif    (~8-12 MB)  640x360 @ 25fps, 60f  — noisy rich-motion animation
  2. ui-screen.gif    (~5-9 MB)   800x450 @ 20fps, 60f  — sharp dark-mode UI/code capture
  3. multi-scene.gif  (~8-12 MB)  640x360 @ 25fps, 60f  — 3 scenes with disjoint color palettes
  4. heavy-40mb.gif   (~35-45 MB) 800x450 @ 30fps, 150f — high-entropy large GIF stress test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _save_gif(frames_rgb: list[Image.Image], out_path: Path, delay_ms: int) -> None:
    """Quantize each frame with an independent 256-color adaptive palette + Floyd-Steinberg dither."""
    pal_frames = [
        img.quantize(
            colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG
        )
        for img in frames_rgb
    ]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=delay_ms,
        loop=0,
        optimize=False,
        disposal=1,
    )


def _gen_motion_hd(out_path: Path) -> None:
    w, h, n_frames, delay_ms = 640, 360, 60, 40
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    font = ImageFont.load_default(size=18)

    frames: list[Image.Image] = []
    for f in range(n_frames):
        t = (f / n_frames) * 2.0 * np.pi
        r = 128.0 + 95.0 * np.sin(xx * 0.022 + t * 2.0) * np.cos(yy * 0.018 - t)
        g = 128.0 + 95.0 * np.sin((xx + yy) * 0.015 - t * 1.5)
        b = 128.0 + 95.0 * np.cos(yy * 0.025 + t * 2.5)

        # Moving specular orb
        cx = w * (0.5 + 0.34 * np.cos(t))
        cy = h * (0.5 + 0.28 * np.sin(2.0 * t))
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        orb = np.clip(1.0 - dist / 68.0, 0.0, 1.0) ** 1.5
        r = r * (1.0 - orb) + 252.0 * orb
        g = g * (1.0 - orb) + 230.0 * orb
        b = b * (1.0 - orb) + 170.0 * orb

        # Realistic mild camera grain
        noise = rng.normal(0.0, 6.0, size=(h, w, 3)).astype(np.float32)
        rgb = np.stack([r, g, b], axis=-1) + noise
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, 200, 46], fill=(14, 18, 28))
        draw.text((26, 22), f"MOTION  {f:03d} / {n_frames}", fill=(240, 246, 255), font=font)
        frames.append(img)

    _save_gif(frames, out_path, delay_ms)


def _gen_ui_screen(out_path: Path) -> None:
    w, h, n_frames, delay_ms = 800, 450, 60, 50
    rng = np.random.default_rng(108)
    title_font = ImageFont.load_default(size=16)
    code_font = ImageFont.load_default(size=15)

    code_lines: list[tuple[str, tuple[int, int, int]]] = [
        ("01  pub fn encode_lossy(pixels: &[u8], lambda: f32) -> Vec<u8> {", (125, 211, 252)),
        ("02      let mut table = HashTable::with_epoch();", (226, 232, 240)),
        ("03      for &px in pixels.iter() {", (244, 114, 182)),
        ("04          if oklab_dist(target, cand) <= lambda {", (134, 239, 172)),
        ("05              prefix = extend_run(prefix, cand);", (253, 224, 71)),
        ("06          } else {", (226, 232, 240)),
        ("07              writer.write_bits(prefix, code_size);", (196, 181, 253)),
        ("08          }", (226, 232, 240)),
        ("09      }", (244, 114, 182)),
        ("10  }", (125, 211, 252)),
    ]

    frames: list[Image.Image] = []
    for f in range(n_frames):
        img = Image.new("RGB", (w, h), (11, 14, 20))
        draw = ImageDraw.Draw(img)

        # Chrome bar + sidebar
        draw.rectangle([0, 0, w, 44], fill=(22, 27, 38))
        draw.rectangle([0, 44, 180, h], fill=(16, 20, 29))
        draw.rectangle([180, 44, 182, h], fill=(42, 51, 70))

        # Sidebar nav items
        for i in range(6):
            y0 = 66 + i * 32
            active = i == (f // 15) % 6
            if active:
                draw.rectangle([10, y0 - 4, 170, y0 + 22], fill=(32, 46, 74))
            draw.text(
                (20, y0),
                f"module_{i + 1}.rs",
                fill=(238, 242, 248) if active else (130, 145, 172),
                font=code_font,
            )

        # Animated progress bar
        bar_w = 24 + int(560 * (f / max(1, n_frames - 1)))
        draw.rectangle([196, 56, 780, 64], fill=(26, 32, 45))
        draw.rectangle([196, 56, 196 + bar_w, 64], fill=(45, 212, 160))

        # Highlighted active code line moving down smoothly
        active_row = (f // 5) % len(code_lines)
        hl_y = 88 + active_row * 28
        draw.rectangle([192, hl_y - 4, 784, hl_y + 22], fill=(33, 56, 94))

        draw.text(
            (18, 13),
            "GIF Compressor Benchmark — UI Text Sharpness Test",
            fill=(238, 242, 248),
            font=title_font,
        )
        for idx, (text, color) in enumerate(code_lines):
            draw.text((204, 88 + idx * 28), text, fill=color, font=code_font)

        draw.text(
            (204, 404),
            f"Frame {f + 1:02d}/{n_frames}  |  Target <= 40%  |  Sharpness Priority",
            fill=(148, 163, 184),
            font=code_font,
        )

        # Subtle capture quantization jitter (like real screen-capture GIFs)
        arr = np.asarray(img, dtype=np.int16)
        jitter = rng.integers(-3, 4, size=arr.shape, dtype=np.int16)
        noisy = Image.fromarray(np.clip(arr + jitter, 0, 255).astype(np.uint8), mode="RGB")
        frames.append(noisy)

    _save_gif(frames, out_path, delay_ms)


def _gen_multi_scene(out_path: Path) -> None:
    """Three abrupt 20-frame scenes with completely different color gamuts."""
    w, h, n_frames, delay_ms = 640, 360, 60, 40
    rng = np.random.default_rng(777)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    font = ImageFont.load_default(size=18)

    frames: list[Image.Image] = []
    for f in range(n_frames):
        scene = f // 20
        local_t = ((f % 20) / 20.0) * 2.0 * np.pi
        wave1 = np.sin(xx * 0.025 + local_t) * np.cos(yy * 0.022 - local_t)
        wave2 = np.cos((xx - yy) * 0.018 + local_t * 1.5)

        if scene == 0:
            # Deep ocean cyan & cobalt
            r = 18.0 + 35.0 * (wave1 + 1.0)
            g = 90.0 + 110.0 * (0.5 + 0.5 * wave1)
            b = 140.0 + 105.0 * (0.5 + 0.5 * wave2)
            label = "SCENE 1: OCEAN"
        elif scene == 1:
            # Fiery crimson & gold
            r = 155.0 + 95.0 * (0.5 + 0.5 * wave1)
            g = 50.0 + 165.0 * (0.5 + 0.5 * wave2)
            b = 12.0 + 30.0 * (0.5 + 0.5 * wave1)
            label = "SCENE 2: SUNSET"
        else:
            # Vivid emerald & magenta accents
            r = 30.0 + 140.0 * np.clip(wave2, 0.0, 1.0)
            g = 120.0 + 125.0 * (0.5 + 0.5 * wave1)
            b = 55.0 + 130.0 * np.clip(-wave2, 0.0, 1.0)
            label = "SCENE 3: FOREST"

        noise = rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
        rgb = np.stack([r, g, b], axis=-1) + noise
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, 220, 48], fill=(10, 10, 14))
        draw.text((26, 23), label, fill=(248, 250, 252), font=font)
        frames.append(img)

    _save_gif(frames, out_path, delay_ms)


def _gen_heavy_40mb(out_path: Path) -> None:
    """High-entropy ~35-45 MB 800x450 @ 30fps stress-test GIF."""
    w, h, n_frames, delay_ms = 800, 450, 150, 30
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    font = ImageFont.load_default(size=18)

    # Precompute multi-octave base coordinates for fast per-frame high-detail synthesis
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    rad = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)

    frames: list[Image.Image] = []
    for f in range(n_frames):
        t = (f / n_frames) * 2.0 * np.pi
        swirl = np.sin(rad * 18.0 - t * 4.0 + np.sin(ang * 5.0 + t))
        grid = np.cos(xx * 0.035 + t * 3.0) * np.sin(yy * 0.035 - t * 2.0)

        r = 128.0 + 82.0 * swirl + 36.0 * grid
        g = 128.0 + 78.0 * np.sin(rad * 14.0 + ang * 3.0 - t * 3.0) - 34.0 * grid
        b = 128.0 + 86.0 * np.cos(rad * 11.0 - ang * 4.0 + t * 2.0) + 28.0 * swirl

        noise = rng.normal(0.0, 9.0, size=(h, w, 3)).astype(np.float32)
        rgb = np.stack([r, g, b], axis=-1) + noise
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

        draw = ImageDraw.Draw(img)
        draw.rectangle([18, 18, 250, 50], fill=(12, 16, 24))
        draw.text((28, 25), f"STRESS 800p  {f + 1:03d}/{n_frames}", fill=(245, 248, 255), font=font)
        frames.append(img)

    _save_gif(frames, out_path, delay_ms)


GENERATORS = {
    "motion-hd.gif": _gen_motion_hd,
    "ui-screen.gif": _gen_ui_screen,
    "multi-scene.gif": _gen_multi_scene,
    "heavy-40mb.gif": _gen_heavy_40mb,
}


def ensure_fixtures(force: bool = False, only: list[str] | None = None) -> dict[str, Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, fn in GENERATORS.items():
        if only and name not in only:
            continue
        p = FIXTURES_DIR / name
        if force or not p.exists() or p.stat().st_size == 0:
            print(f"[fixtures] Generating {name} via NumPy + Pillow...", flush=True)
            fn(p)
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"[fixtures] Ready: {name} ({size_mb:.2f} MB)", flush=True)
        paths[name] = p
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate portable NumPy+Pillow GIF test fixtures")
    parser.add_argument("--force", action="store_true", help="Regenerate existing fixtures")
    parser.add_argument("--only", nargs="*", help="Specific fixture filenames to generate")
    args = parser.parse_args()
    ensure_fixtures(force=args.force, only=args.only)
