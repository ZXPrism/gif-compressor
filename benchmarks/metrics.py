"""Independent objective GIF quality metrics using bundled FFmpeg (`imageio-ffmpeg`) + Pillow + NumPy.

Evaluates BOTH spatial fidelity (downscaling blur, palette/dithering/lossy artifacts) AND temporal
fidelity (dropped frames) by aligning original and compressed GIFs on the original timestamp grid
and upscaling compressed frames back to source dimensions via Lanczos before grading:
  - FFmpeg native `ssim` (mean & worst-frame) and `psnr` (dB)
  - Vectorized NumPy Björn Ottosson Oklab ΔE (mean & P95)
  - Exact browser-spec duration preservation via Pillow
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GifProbeInfo:
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int
    file_bytes: int


@dataclass(frozen=True)
class QualityMetrics:
    ssim_mean: float
    ssim_min: float
    psnr_db: float
    oklab_de_mean: float
    oklab_de_p95: float
    orig_duration_sec: float
    comp_duration_sec: float
    duration_err_ms: float


# Precomputed sRGB u8 -> linear float32 LUT
_SRGB_LUT = np.array(
    [
        (i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4
        for i in range(256)
    ],
    dtype=np.float32,
)


def get_ffmpeg_exe() -> str:
    """Resolve FFmpeg via `imageio-ffmpeg` (bundled by uv), falling back to PATH if needed."""
    try:
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except RuntimeError:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise


def _effective_delay_ms(raw_ms: int | float) -> float:
    """Match browser GIF timing spec: delays < 20ms are clamped to 100ms."""
    ms = float(raw_ms)
    return 100.0 if ms < 20.0 else ms


def probe_gif(path: Path) -> GifProbeInfo:
    with Image.open(path) as img:
        width, height = img.size
        n_frames = getattr(img, "n_frames", 1)
        total_ms = 0.0
        for idx in range(n_frames):
            img.seek(idx)
            total_ms += _effective_delay_ms(img.info.get("duration", 100))

    duration_sec = total_ms / 1000.0
    fps = (n_frames / duration_sec) if duration_sec > 0 else 10.0
    return GifProbeInfo(
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        frame_count=n_frames,
        file_bytes=path.stat().st_size,
    )


def _compute_ffmpeg_ssim_psnr(
    orig_path: Path,
    comp_path: Path,
    orig_info: GifProbeInfo,
) -> tuple[float, float, float]:
    """Run timestamp-aligned FFmpeg SSIM + PSNR (upscaling compressed back to orig WxH via Lanczos)."""
    ffmpeg_bin = get_ffmpeg_exe()
    w, h = orig_info.width, orig_info.height
    eval_fps = f"{max(1.0, orig_info.fps):.4f}"
    filter_graph = (
        f"[0:v]fps={eval_fps},format=rgb24,setpts=PTS-STARTPTS,split=2[r1][r2];"
        f"[1:v]fps={eval_fps},scale={w}:{h}:flags=lanczos,format=rgb24,setpts=PTS-STARTPTS,split=2[d1][d2];"
        "[d1][r1]ssim=stats_file=-:shortest=1[s_out];"
        "[d2][r2]psnr=shortest=1[p_out]"
    )
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-i",
            str(orig_path),
            "-i",
            str(comp_path),
            "-filter_complex",
            filter_graph,
            "-map",
            "[s_out]",
            "-map",
            "[p_out]",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg SSIM/PSNR failed:\n{res.stderr}")

    frame_ssims: list[float] = []
    for line in res.stdout.splitlines():
        m = re.search(r"All:([0-9.]+)", line)
        if m:
            frame_ssims.append(float(m.group(1)))

    ssim_match = re.search(r"All:([0-9.]+)\s+\(", res.stderr)
    ssim_mean = (
        float(ssim_match.group(1))
        if ssim_match
        else (sum(frame_ssims) / len(frame_ssims) if frame_ssims else 0.0)
    )
    ssim_min = min(frame_ssims) if frame_ssims else ssim_mean

    psnr_match = re.search(r"average:([0-9.inf]+)", res.stderr)
    if psnr_match:
        val = psnr_match.group(1)
        psnr_db = 99.9 if val == "inf" else float(val)
    else:
        psnr_db = 0.0

    return ssim_mean, ssim_min, psnr_db


def _sample_gif_at_timestamps(
    path: Path,
    query_times_ms: list[float],
    resize_to: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    """Stream-seek a GIF and convert only frames needed at `query_times_ms` (half-res stride)."""
    out: list[np.ndarray] = []
    q_idx = 0
    t_ms = 0.0
    last_arr: np.ndarray | None = None

    with Image.open(path) as img:
        n_frames = getattr(img, "n_frames", 1)
        for idx in range(n_frames):
            img.seek(idx)
            t_ms += _effective_delay_ms(img.info.get("duration", 100))
            need_frame = q_idx < len(query_times_ms) and query_times_ms[q_idx] < t_ms
            if not need_frame and idx != n_frames - 1:
                continue

            rgb = img.convert("RGB")
            if resize_to is not None and rgb.size != resize_to:
                rgb = rgb.resize(resize_to, Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.uint8)[::2, ::2, :].copy()
            last_arr = arr

            while q_idx < len(query_times_ms) and query_times_ms[q_idx] < t_ms:
                out.append(arr)
                q_idx += 1

    while q_idx < len(query_times_ms) and last_arr is not None:
        out.append(last_arr)
        q_idx += 1

    return out


def _rgb_to_oklab_batch(rgb_u8: np.ndarray) -> np.ndarray:
    """Vectorized Björn Ottosson sRGB u8 (..., 3) -> Oklab float32 (..., 3)."""
    lin = _SRGB_LUT[rgb_u8]
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]

    l_lin = np.maximum(0.0, 0.41222146 * r + 0.53633255 * g + 0.051445995 * b)
    m_lin = np.maximum(0.0, 0.21190350 * r + 0.68069950 * g + 0.107396960 * b)
    s_lin = np.maximum(0.0, 0.08830246 * r + 0.28171885 * g + 0.629978700 * b)

    l_ = np.cbrt(l_lin)
    m_ = np.cbrt(m_lin)
    s_ = np.cbrt(s_lin)

    out_l = 0.21045426 * l_ + 0.79361780 * m_ - 0.004072047 * s_
    out_a = 1.97799850 * l_ - 2.42859220 * m_ + 0.450593700 * s_
    out_b = 0.025904037 * l_ + 0.78277177 * m_ - 0.808675770 * s_
    return np.stack([out_l, out_a, out_b], axis=-1)


def _compute_oklab_de(orig_path: Path, comp_path: Path) -> tuple[float, float]:
    # First lightweight pass: read frame durations & dimensions without expanding all frames to RGB
    with Image.open(orig_path) as img:
        orig_size = img.size
        n_orig = getattr(img, "n_frames", 1)
        orig_ends: list[float] = []
        t_ms = 0.0
        for idx in range(n_orig):
            img.seek(idx)
            t_ms += _effective_delay_ms(img.info.get("duration", 100))
            orig_ends.append(t_ms)

    step = max(1, n_orig // 40)
    sample_times: list[float] = []
    for idx in range(0, n_orig, step):
        prev_end = orig_ends[idx - 1] if idx > 0 else 0.0
        sample_times.append(0.5 * (prev_end + orig_ends[idx]))

    ref_samples = _sample_gif_at_timestamps(orig_path, sample_times)
    dist_samples = _sample_gif_at_timestamps(comp_path, sample_times, resize_to=orig_size)

    de_chunks: list[np.ndarray] = []
    for ref_arr, dist_arr in zip(ref_samples, dist_samples, strict=True):
        lab_diff = _rgb_to_oklab_batch(ref_arr) - _rgb_to_oklab_batch(dist_arr)
        de_chunks.append(np.sqrt(np.sum(lab_diff * lab_diff, axis=-1)).ravel())

    all_de = np.concatenate(de_chunks) if de_chunks else np.zeros(1, dtype=np.float32)
    return float(all_de.mean()), float(np.percentile(all_de, 95))


def evaluate_quality(orig_path: Path, comp_path: Path) -> QualityMetrics:
    orig_info = probe_gif(orig_path)
    comp_info = probe_gif(comp_path)
    ssim_mean, ssim_min, psnr_db = _compute_ffmpeg_ssim_psnr(orig_path, comp_path, orig_info)
    de_mean, de_p95 = _compute_oklab_de(orig_path, comp_path)
    return QualityMetrics(
        ssim_mean=ssim_mean,
        ssim_min=ssim_min,
        psnr_db=psnr_db,
        oklab_de_mean=de_mean,
        oklab_de_p95=de_p95,
        orig_duration_sec=orig_info.duration_sec,
        comp_duration_sec=comp_info.duration_sec,
        duration_err_ms=abs(orig_info.duration_sec - comp_info.duration_sec) * 1000.0,
    )
