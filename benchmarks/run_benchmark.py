#!/usr/bin/env python3
"""Portable Speed + Objective Quality Benchmark Suite.

Benchmarks `GifCompressorEngine` directly (decoupled from the frontend UI) inside headless
Chromium via Playwright (WebGPU + WASM workers) against deterministic NumPy+Pillow GIF fixtures,
grades every output using independent FFmpeg SSIM/PSNR + Pillow/NumPy Oklab ΔE, and compares
against FFmpeg's own GIF encoder.

Zero hardcoded OS paths and zero assumed global tools.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

from playwright.sync_api import sync_playwright

from generate_fixtures import FIXTURES_DIR, ensure_fixtures
from metrics import evaluate_quality, get_ffmpeg_exe, probe_gif

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    fixture: str
    target_ratio: float | None = None
    target_bytes: int | None = None
    priority: str = "auto"


DEFAULT_CASES: list[BenchCase] = [
    BenchCase("motion-50pct", "motion-hd.gif", target_ratio=0.50, priority="auto"),
    BenchCase("motion-25pct", "motion-hd.gif", target_ratio=0.25, priority="auto"),
    BenchCase("ui-sharp-40pct", "ui-screen.gif", target_ratio=0.40, priority="sharp"),
    BenchCase("multiscene-35pct", "multi-scene.gif", target_ratio=0.35, priority="auto"),
    BenchCase("heavy-10mb", "heavy-40mb.gif", target_bytes=10 * 1024 * 1024, priority="auto"),
    BenchCase("heavy-5mb", "heavy-40mb.gif", target_bytes=5 * 1024 * 1024, priority="auto"),
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_http(
    url: str,
    proc: subprocess.Popen[bytes] | None = None,
    timeout_sec: float = 15.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Vite exited unexpectedly (code {proc.returncode}):\n{stderr}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for Vite server at {url}")


def _ensure_wasm_built() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("`node` not found on PATH; required to serve engine modules via Vite.")
    subprocess.run(
        [node_bin, str(ROOT_DIR / "scripts" / "build-wasm.mjs"), "--if-missing"],
        cwd=ROOT_DIR,
        check=True,
    )


def _start_vite_server(port: int) -> subprocess.Popen[bytes]:
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("`node` not found on PATH; required to start Vite for engine modules.")
    vite_bin = ROOT_DIR / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_bin.exists():
        raise RuntimeError(f"Vite entrypoint not found at {vite_bin}. Run `pnpm install` first.")
    return subprocess.Popen(
        [
            node_bin,
            str(vite_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--strictPort",
        ],
        cwd=ROOT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def run_ffmpeg_reference(
    ffmpeg_bin: str,
    orig_path: Path,
    out_path: Path,
    target_bytes: int,
) -> tuple[int, float]:
    """FFmpeg reference baseline (`palettegen` + `paletteuse`)."""
    orig_info = probe_gif(orig_path)
    ratio = target_bytes / max(1, orig_info.file_bytes)

    if ratio >= 0.45:
        attempts = [
            (1.0, orig_info.fps, 128, "bayer:bayer_scale=3"),
            (0.85, orig_info.fps * 0.85, 96, "bayer:bayer_scale=4"),
            (0.70, orig_info.fps * 0.70, 64, "none"),
        ]
    elif ratio >= 0.22:
        attempts = [
            (0.80, orig_info.fps * 0.80, 96, "bayer:bayer_scale=4"),
            (0.68, orig_info.fps * 0.68, 64, "bayer:bayer_scale=5"),
            (0.55, orig_info.fps * 0.55, 48, "none"),
        ]
    else:
        attempts = [
            (0.65, orig_info.fps * 0.65, 64, "bayer:bayer_scale=5"),
            (0.52, orig_info.fps * 0.55, 48, "none"),
            (0.42, orig_info.fps * 0.45, 32, "none"),
        ]

    t0 = time.perf_counter()
    last_size = 0
    for scale, fps, colors, dither in attempts:
        w = max(48, round(orig_info.width * scale) // 2 * 2)
        h = max(48, round(orig_info.height * scale) // 2 * 2)
        vf = (
            f"fps={max(4.0, fps):.2f},scale={w}:{h}:flags=lanczos,"
            "split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither={dither}:diff_mode=rectangle"
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(orig_path),
                "-filter_complex",
                vf,
                str(out_path),
            ],
            check=True,
        )
        last_size = out_path.stat().st_size
        if last_size <= target_bytes:
            break

    return last_size, (time.perf_counter() - t0) * 1000.0


def is_software_gpu_label(label: str) -> bool:
    lower = label.lower()
    return any(
        token in lower
        for token in (
            "swiftshader",
            "llvmpipe",
            "lavapipe",
            "microsoft basic render",
            "software",
            "warp",
        )
    )


def run_engine_cases(
    case_specs: list[dict[str, Any]],
    browser_executable: str | None = None,
) -> dict[str, Any]:
    _ensure_wasm_built()
    done_event = threading.Event()
    done_payload: dict[str, Any] = {}
    cases_json = json.dumps(case_specs).encode("utf-8")

    class ApiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "content-type")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/cases":
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(cases_json)))
                self.end_headers()
                self.wfile.write(cases_json)
                return
            if path.startswith("/fixture/"):
                fname = path.removeprefix("/fixture/")
                fpath = FIXTURES_DIR / fname
                if fpath.exists():
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self._cors()
                    self.send_header("Content-Type", "image/gif")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_response(404)
            self._cors()
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path.startswith("/upload/"):
                case_id = self.path.removeprefix("/upload/")
                (RESULTS_DIR / f"{case_id}.ours.gif").write_bytes(body)
                self.send_response(200)
                self._cors()
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/done":
                done_payload.update(json.loads(body.decode("utf-8")))
                self.send_response(200)
                self._cors()
                self.end_headers()
                self.wfile.write(b"ok")
                done_event.set()
                return
            self.send_response(404)
            self._cors()
            self.end_headers()

    api_server = ThreadingHTTPServer(("127.0.0.1", 0), ApiHandler)
    api_port = api_server.server_address[1]
    api_thread = threading.Thread(target=api_server.serve_forever, daemon=True)
    api_thread.start()

    vite_port = _pick_free_port()
    vite_proc = _start_vite_server(vite_port)
    bench_url = (
        f"http://127.0.0.1:{vite_port}/benchmarks/bench.html"
        f"?api={quote(f'http://127.0.0.1:{api_port}', safe='')}"
    )

    try:
        _wait_for_http(f"http://127.0.0.1:{vite_port}/benchmarks/bench.html", proc=vite_proc)
        if browser_executable:
            with tempfile.TemporaryDirectory(prefix="gif-bench-profile-") as tmp_dir:
                proc = subprocess.Popen(
                    [
                        browser_executable,
                        "--headless=new",
                        "--enable-unsafe-webgpu",
                        "--ignore-gpu-blocklist",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--user-data-dir={tmp_dir}",
                        bench_url,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    if not done_event.wait(timeout=180):
                        raise RuntimeError("Timed out waiting for browser benchmark run")
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        else:
            launch_args = ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]
            if sys.platform.startswith("linux"):
                launch_args.append("--enable-features=Vulkan")

            with sync_playwright() as p:
                browser = p.chromium.launch(
                    channel="chromium",
                    headless=True,
                    args=launch_args,
                )
                try:
                    page = browser.new_page()
                    page.goto(bench_url, wait_until="domcontentloaded")
                    if not done_event.wait(timeout=180):
                        raise RuntimeError("Timed out waiting for Playwright Chromium benchmark")
                finally:
                    browser.close()
    finally:
        vite_proc.terminate()
        try:
            vite_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            vite_proc.kill()
        api_server.shutdown()
        api_server.server_close()

    return done_payload


def fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run portable GIF quality + speed benchmarks")
    parser.add_argument("--regen-fixtures", action="store_true", help="Force regenerate fixtures")
    parser.add_argument(
        "--skip-ffmpeg-ref", action="store_true", help="Skip optional FFmpeg reference comparison"
    )
    parser.add_argument(
        "--browser-path",
        default=os.environ.get("CHROME_BIN"),
        help="Optional path to a local Chromium/Chrome binary (defaults to Playwright Chromium)",
    )
    parser.add_argument(
        "--allow-software-gpu",
        action="store_true",
        help="Allow running on software WebGPU adapters (e.g., SwiftShader in GPU-less CI)",
    )
    parser.add_argument("--only", nargs="*", help="Only run specific case IDs")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected_cases = [c for c in DEFAULT_CASES if not args.only or c.case_id in args.only]
    needed_fixtures = sorted({c.fixture for c in selected_cases})
    fixture_paths = ensure_fixtures(force=args.regen_fixtures, only=needed_fixtures)

    case_specs: list[dict[str, Any]] = []
    for c in selected_cases:
        in_bytes = fixture_paths[c.fixture].stat().st_size
        target_bytes = (
            c.target_bytes
            if c.target_bytes is not None
            else int(in_bytes * (c.target_ratio or 0.5))
        )
        case_specs.append(
            {
                "case_id": c.case_id,
                "fixture": c.fixture,
                "priority": c.priority,
                "target_bytes": target_bytes,
            }
        )

    print(
        f"\n[bench] Running {len(case_specs)} engine cases directly in headless Chromium WebGPU...",
        flush=True,
    )
    browser_out = run_engine_cases(case_specs, browser_executable=args.browser_path)
    if not browser_out.get("ok"):
        raise RuntimeError(f"Engine benchmark failed:\n{json.dumps(browser_out, indent=2)}")

    init_info = browser_out["init"]
    gpu_label = str(init_info.get("gpu") or "")
    print(f"[bench] Runtime: {init_info['pill']} ({gpu_label})", flush=True)
    if is_software_gpu_label(gpu_label) and not args.allow_software_gpu:
        raise RuntimeError(
            f"Refusing untrustworthy software WebGPU adapter: {gpu_label!r}. "
            "Run natively on a hardware GPU OS (Windows/macOS/Linux with Vulkan) "
            "or pass --allow-software-gpu explicitly for GPU-less CI."
        )

    ffmpeg_bin = None if args.skip_ffmpeg_ref else get_ffmpeg_exe()

    rows: list[dict[str, Any]] = []
    for item in browser_out["results"]:
        case_id = item["case_id"]
        orig_path = fixture_paths[item["fixture"]]
        ours_path = RESULTS_DIR / f"{case_id}.ours.gif"

        print(f"[metrics] Grading {case_id} (ours)...", flush=True)
        ours_info = probe_gif(ours_path)
        ours_q = evaluate_quality(orig_path, ours_path)
        util_pct = (item["output_bytes"] / max(1, item["target_bytes"])) * 100.0

        row: dict[str, Any] = {
            "case_id": case_id,
            "fixture": item["fixture"],
            "priority": item["priority"],
            "input_bytes": item["input_bytes"],
            "target_bytes": item["target_bytes"],
            "ours": {
                "output_bytes": item["output_bytes"],
                "hit_target": item["output_bytes"] <= item["target_bytes"],
                "budget_util_pct": round(util_pct, 1),
                "out_dims": f"{ours_info.width}x{ours_info.height}",
                "out_frames": ours_info.frame_count,
                "compress_ms": item["wall_ms"],
                "timings": item["timings"],
                "quality": asdict(ours_q),
            },
        }

        if ffmpeg_bin is not None:
            ff_path = RESULTS_DIR / f"{case_id}.ffmpeg.gif"
            print(f"[metrics] Running & grading {case_id} (ffmpeg ref)...", flush=True)
            ff_bytes, ff_ms = run_ffmpeg_reference(
                ffmpeg_bin, orig_path, ff_path, item["target_bytes"]
            )
            ff_info = probe_gif(ff_path)
            ff_q = evaluate_quality(orig_path, ff_path)
            row["ffmpeg"] = {
                "output_bytes": ff_bytes,
                "hit_target": ff_bytes <= item["target_bytes"],
                "budget_util_pct": round((ff_bytes / max(1, item["target_bytes"])) * 100.0, 1),
                "out_dims": f"{ff_info.width}x{ff_info.height}",
                "out_frames": ff_info.frame_count,
                "compress_ms": round(ff_ms),
                "quality": asdict(ff_q),
            }

        rows.append(row)

    summary = {"init": init_info, "cases": rows}
    out_json = RESULTS_DIR / "latest.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n## Quality & Speed Benchmark Results\n")
    print(f"Runtime: `{init_info['pill']}` · GPU: `{init_info['gpu']}`\n")
    print(
        "| Case | Input -> Target | Engine | Output (Util%) | Spec | Time | SSIM (Min) | PSNR | Oklab ΔE (P95) | Dur Err |"
    )
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        in_t = f"{fmt_mb(r['input_bytes'])} -> ≤{fmt_mb(r['target_bytes'])}"
        o = r["ours"]
        oq = o["quality"]
        ok_mark = "✓" if o["hit_target"] else "✗"
        print(
            f"| {r['case_id']} | {in_t} | **Ours** | "
            f"{fmt_mb(o['output_bytes'])} ({o['budget_util_pct']:.0f}% {ok_mark}) | "
            f"{o['out_dims']} · {o['out_frames']}f | "
            f"{o['compress_ms']} ms | "
            f"{oq['ssim_mean']:.4f} ({oq['ssim_min']:.4f}) | "
            f"{oq['psnr_db']:.2f} dB | "
            f"{oq['oklab_de_mean']:.4f} ({oq['oklab_de_p95']:.4f}) | "
            f"{oq['duration_err_ms']:.0f} ms |"
        )
        if "ffmpeg" in r:
            f = r["ffmpeg"]
            fq = f["quality"]
            f_mark = "✓" if f["hit_target"] else "✗"
            print(
                f"| | | FFmpeg ref | "
                f"{fmt_mb(f['output_bytes'])} ({f['budget_util_pct']:.0f}% {f_mark}) | "
                f"{f['out_dims']} · {f['out_frames']}f | "
                f"{f['compress_ms']} ms | "
                f"{fq['ssim_mean']:.4f} ({fq['ssim_min']:.4f}) | "
                f"{fq['psnr_db']:.2f} dB | "
                f"{fq['oklab_de_mean']:.4f} ({fq['oklab_de_p95']:.4f}) | "
                f"{fq['duration_err_ms']:.0f} ms |"
            )

    print(f"\nFull JSON written to: {out_json}")


if __name__ == "__main__":
    main()
