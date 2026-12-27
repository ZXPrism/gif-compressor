#!/usr/bin/env python3
"""Portable Speed, Objective Quality, and Resource (RAM + VRAM) Benchmark Suite.

Benchmarks `GifCompressorEngine` directly (decoupled from the frontend UI) inside headless
Chromium via Playwright (WebGPU + WASM workers) against deterministic NumPy+Pillow GIF fixtures,
measures real OS process-tree RAM and WebGPU + hardware GPU VRAM per case, grades every output
using independent FFmpeg SSIM/PSNR + Pillow/NumPy Oklab ΔE, and compares against FFmpeg's own
GIF encoder.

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
from urllib.parse import quote, unquote

from playwright.sync_api import sync_playwright

from generate_fixtures import FIXTURES_DIR, ensure_fixtures
from metrics import evaluate_quality, get_ffmpeg_exe, probe_gif
from resources import (
    HardwareVramReader,
    ResourceSampler,
    ResourceSummary,
    collect_pid_tree,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    fixture: str
    target_ratio: float | None = None
    target_bytes: int | None = None
    priority: str = "auto"
    category: str = "standard"


DEFAULT_CASES: list[BenchCase] = [
    BenchCase("motion-50pct", "motion-hd.gif", target_ratio=0.50, priority="auto"),
    BenchCase("motion-25pct", "motion-hd.gif", target_ratio=0.25, priority="auto"),
    BenchCase("ui-sharp-40pct", "ui-screen.gif", target_ratio=0.40, priority="sharp"),
    BenchCase("multiscene-35pct", "multi-scene.gif", target_ratio=0.35, priority="auto"),
    BenchCase("heavy-10mb", "heavy-40mb.gif", target_bytes=10 * 1024 * 1024, priority="auto"),
    BenchCase("heavy-5mb", "heavy-40mb.gif", target_bytes=5 * 1024 * 1024, priority="auto"),
    BenchCase(
        "edge-4k-vram",
        "edge-4k-vram.gif",
        target_ratio=0.40,
        priority="auto",
        category="edge-vram",
    ),
    BenchCase(
        "edge-stream-ram",
        "edge-stream-ram.gif",
        target_ratio=0.35,
        priority="auto",
        category="edge-ram",
    ),
    BenchCase(
        "edge-long-1000f",
        "edge-long-1000f.gif",
        target_ratio=0.30,
        priority="auto",
        category="edge-ram-vram",
    ),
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
    vram_reader: HardwareVramReader | None = None,
) -> tuple[int, float, dict[str, Any]]:
    """FFmpeg reference baseline (`palettegen` + `paletteuse`) with OS RAM/VRAM tracking."""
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
    peak_ram_bytes = 0
    peak_rss_bytes = 0
    ram_metric = "rss"
    peak_hw_vram_bytes: int | None = None
    hw_vram_source: str | None = None
    total_samples = 0

    for scale, fps, colors, dither in attempts:
        w = max(48, round(orig_info.width * scale) // 2 * 2)
        h = max(48, round(orig_info.height * scale) // 2 * 2)
        vf = (
            f"fps={max(4.0, fps):.2f},scale={w}:{h}:flags=lanczos,"
            "split[s0][s1];"
            f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither={dither}:diff_mode=rectangle"
        )
        proc = subprocess.Popen(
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        sampler = ResourceSampler(
            lambda pid=proc.pid: collect_pid_tree(pid, "ffmpeg"),
            vram_reader=vram_reader,
            interval_sec=0.015,
        )
        sampler.start()
        _, stderr_bytes = proc.communicate()
        res_summary = sampler.stop()
        if proc.returncode != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
            raise RuntimeError(f"FFmpeg reference failed (code {proc.returncode}): {err_msg}")

        ram_metric = res_summary.ram_metric
        peak_ram_bytes = max(peak_ram_bytes, res_summary.peak_ram_bytes)
        peak_rss_bytes = max(peak_rss_bytes, res_summary.peak_rss_bytes)
        if res_summary.peak_hw_vram_bytes is not None:
            peak_hw_vram_bytes = max(peak_hw_vram_bytes or 0, res_summary.peak_hw_vram_bytes)
            hw_vram_source = res_summary.hw_vram_source
        total_samples += res_summary.samples

        last_size = out_path.stat().st_size
        if last_size <= target_bytes:
            break

    resources_info = {
        "ram_metric": ram_metric,
        "ram_peak_bytes": peak_ram_bytes,
        "ram_rss_peak_bytes": peak_rss_bytes,
        "hw_vram_peak_bytes": peak_hw_vram_bytes,
        "hw_vram_source": hw_vram_source,
        "samples": total_samples,
    }
    return last_size, (time.perf_counter() - t0) * 1000.0, resources_info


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


def _merge_case_resources(
    os_summary: ResourceSummary | None,
    browser_res: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if os_summary is not None:
        out.update(
            {
                "ram_metric": os_summary.ram_metric,
                "ram_baseline_bytes": os_summary.baseline_ram_bytes,
                "ram_peak_bytes": os_summary.peak_ram_bytes,
                "ram_delta_bytes": os_summary.delta_ram_bytes,
                "ram_end_bytes": os_summary.end_ram_bytes,
                "ram_rss_peak_bytes": os_summary.peak_rss_bytes,
                "ram_renderer_peak_bytes": os_summary.peak_renderer_ram_bytes,
                "ram_gpu_proc_peak_bytes": os_summary.peak_gpu_proc_ram_bytes,
                "hw_vram_baseline_bytes": os_summary.baseline_hw_vram_bytes,
                "hw_vram_peak_bytes": os_summary.peak_hw_vram_bytes,
                "hw_vram_delta_bytes": os_summary.delta_hw_vram_bytes,
                "hw_vram_end_bytes": os_summary.end_hw_vram_bytes,
                "hw_vram_source": os_summary.hw_vram_source,
                "os_samples": os_summary.samples,
            }
        )
    if browser_res:
        out.update(browser_res)
    return out


def run_engine_cases(
    case_specs: list[dict[str, Any]],
    vram_reader: HardwareVramReader,
    browser_executable: str | None = None,
) -> dict[str, Any]:
    _ensure_wasm_built()
    done_event = threading.Event()
    done_payload: dict[str, Any] = {}
    cases_json = json.dumps(case_specs).encode("utf-8")

    # Shared browser root PID set once Chromium is launched, used by per-case OS resource sampler
    browser_pid_holder: dict[str, int | None] = {"root_pid": None}
    sampler_lock = threading.Lock()
    active_sampler: dict[str, ResourceSampler | None] = {"sampler": None}
    case_os_resources: dict[str, ResourceSummary] = {}

    def _get_browser_pids() -> dict[int, str]:
        root_pid = browser_pid_holder["root_pid"]
        if root_pid is None:
            return {}
        return collect_pid_tree(root_pid, "chromium")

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
                fname = unquote(path.removeprefix("/fixture/"))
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
            if self.path.startswith("/case-start/"):
                case_id = unquote(self.path.removeprefix("/case-start/"))
                print(f"[bench]   -> running {case_id}...", flush=True)
                with sampler_lock:
                    prev = active_sampler["sampler"]
                    if prev is not None:
                        prev.stop()
                    sampler = ResourceSampler(
                        _get_browser_pids,
                        vram_reader=vram_reader,
                        interval_sec=0.025,
                    )
                    sampler.start()
                    active_sampler["sampler"] = sampler
                self.send_response(200)
                self._cors()
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path.startswith("/case-end/"):
                case_id = unquote(self.path.removeprefix("/case-end/"))
                with sampler_lock:
                    sampler = active_sampler["sampler"]
                    active_sampler["sampler"] = None
                if sampler is not None:
                    summary = sampler.stop()
                    case_os_resources[case_id] = summary
                    print(
                        f"[bench]   <- done {case_id} "
                        f"(RAM peak {fmt_mem_mb(summary.peak_ram_bytes)}, "
                        f"HW VRAM {fmt_mem_mb(summary.peak_hw_vram_bytes)})",
                        flush=True,
                    )
                self.send_response(200)
                self._cors()
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path.startswith("/upload/"):
                case_id = unquote(self.path.removeprefix("/upload/"))
                (RESULTS_DIR / f"{case_id}.ours.gif").write_bytes(body)
                self.send_response(200)
                self._cors()
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/done":
                with sampler_lock:
                    sampler = active_sampler["sampler"]
                    active_sampler["sampler"] = None
                if sampler is not None:
                    sampler.stop()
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
                        "--js-flags=--expose-gc",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--user-data-dir={tmp_dir}",
                        bench_url,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                browser_pid_holder["root_pid"] = proc.pid
                try:
                    if not done_event.wait(timeout=360):
                        raise RuntimeError("Timed out waiting for browser benchmark run")
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        else:
            launch_args = [
                "--enable-unsafe-webgpu",
                "--ignore-gpu-blocklist",
                "--js-flags=--expose-gc",
            ]
            if sys.platform.startswith("linux"):
                launch_args.append("--enable-features=Vulkan")

            with sync_playwright() as p:
                browser = p.chromium.launch(
                    channel="chromium",
                    headless=True,
                    args=launch_args,
                )
                try:
                    # Discover Chromium's OS browser PID via CDP before opening the benchmark page
                    try:
                        cdp = browser.new_browser_cdp_session()
                        proc_info = cdp.send("SystemInfo.getProcessInfo")
                        for entry in proc_info.get("processInfo", []):
                            if entry.get("type") == "browser" and isinstance(entry.get("id"), int):
                                browser_pid_holder["root_pid"] = int(entry["id"])
                                break
                        cdp.detach()
                    except Exception:
                        browser_pid_holder["root_pid"] = None

                    # Run each case in an isolated fresh tab/renderer process so prior cases
                    # never bleed V8/PartitionAlloc/WASM RAM into subsequent cases.
                    all_results: list[dict[str, Any]] = []
                    all_errors: list[str] = []
                    shared_init: dict[str, Any] | None = None

                    for spec in case_specs:
                        done_event.clear()
                        done_payload.clear()
                        page = browser.new_page()
                        page.on(
                            "console",
                            lambda msg: (
                                print(f"[browser:{msg.type}] {msg.text}", flush=True)
                                if msg.type == "error"
                                else None
                            ),
                        )
                        page.on(
                            "pageerror",
                            lambda exc: print(f"[browser:pageerror] {exc}", flush=True),
                        )
                        page.on(
                            "crash",
                            lambda: (
                                done_payload.update({"ok": False, "error": "Renderer crashed"}),
                                done_event.set(),
                            ),
                        )
                        case_url = f"{bench_url}&case={quote(str(spec['case_id']), safe='')}"
                        try:
                            page.goto(case_url, wait_until="domcontentloaded")
                            deadline = time.monotonic() + 360.0
                            while not done_event.is_set():
                                if time.monotonic() >= deadline:
                                    raise RuntimeError(
                                        f"Timed out waiting for Playwright case {spec['case_id']}"
                                    )
                                page.wait_for_timeout(100)
                        finally:
                            page.close()
                            time.sleep(0.15)

                        if not done_payload.get("ok"):
                            return dict(done_payload)
                        if shared_init is None and done_payload.get("init"):
                            shared_init = done_payload["init"]
                        all_results.extend(done_payload.get("results", []))
                        all_errors.extend(done_payload.get("errors", []))

                    done_payload.clear()
                    done_payload.update(
                        {
                            "ok": len(all_errors) == 0,
                            "init": shared_init,
                            "results": all_results,
                            "errors": all_errors,
                        }
                    )
                finally:
                    browser.close()
    finally:
        with sampler_lock:
            sampler = active_sampler["sampler"]
            active_sampler["sampler"] = None
        if sampler is not None:
            sampler.stop()
        vite_proc.terminate()
        try:
            vite_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            vite_proc.kill()
        api_server.shutdown()
        api_server.server_close()

    # Merge OS RAM/VRAM samples into each case result
    for item in done_payload.get("results", []):
        cid = item.get("case_id")
        item["resources"] = _merge_case_resources(
            case_os_resources.get(cid),
            item.pop("resources_browser", None),
        )

    return done_payload


def fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def fmt_mem_mb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "N/A"
    mb = num_bytes / (1024 * 1024)
    if mb >= 100.0:
        return f"{mb:.0f} MB"
    return f"{mb:.1f} MB"


def fmt_ram_cell(res: dict[str, Any], include_delta: bool = True) -> str:
    peak = res.get("ram_peak_bytes")
    if peak is None or peak <= 0:
        return "N/A"
    if not include_delta:
        return fmt_mem_mb(int(peak))
    delta = res.get("ram_delta_bytes")
    if delta is None:
        return fmt_mem_mb(int(peak))
    return f"{fmt_mem_mb(int(peak))} (+{fmt_mem_mb(int(delta))})"


def fmt_vram_cell(res: dict[str, Any], is_ffmpeg: bool = False) -> str:
    hw = res.get("hw_vram_peak_bytes")
    if is_ffmpeg:
        return fmt_mem_mb(int(hw)) if hw is not None and hw > 0 else "—"
    buf_peak = res.get("vram_buf_peak_bytes")
    buf_str = fmt_mem_mb(int(buf_peak)) if buf_peak is not None else "N/A"
    hw_str = fmt_mem_mb(int(hw)) if hw is not None else "N/A"
    return f"{buf_str} / {hw_str}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run portable GIF quality, speed, and RAM/VRAM resource benchmarks"
    )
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
    parser.add_argument(
        "--edge-only",
        action="store_true",
        help="Only run RAM/VRAM edge test cases (4K VRAM, streaming RAM, 1000-frame lifecycle)",
    )
    parser.add_argument("--only", nargs="*", help="Only run specific case IDs")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected_cases = list(DEFAULT_CASES)
    if args.edge_only:
        selected_cases = [c for c in selected_cases if c.category.startswith("edge")]
    if args.only:
        selected_cases = [c for c in selected_cases if c.case_id in args.only]
    if not selected_cases:
        raise RuntimeError("No benchmark cases matched the selected filters.")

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
                "category": c.category,
                "target_bytes": target_bytes,
            }
        )

    vram_reader = HardwareVramReader()
    try:
        print(
            f"\n[bench] Running {len(case_specs)} engine cases directly in headless Chromium WebGPU...",
            flush=True,
        )
        browser_out = run_engine_cases(
            case_specs,
            vram_reader=vram_reader,
            browser_executable=args.browser_path,
        )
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
                "category": item.get("category", "standard"),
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
                    "load_probe_ms": item.get("load_probe_ms"),
                    "cached_subrects": item.get("cached_subrects"),
                    "resources": item.get("resources", {}),
                    "timings": item["timings"],
                    "quality": asdict(ours_q),
                },
            }

            if ffmpeg_bin is not None:
                ff_path = RESULTS_DIR / f"{case_id}.ffmpeg.gif"
                print(f"[metrics] Running & grading {case_id} (ffmpeg ref)...", flush=True)
                ff_bytes, ff_ms, ff_res = run_ffmpeg_reference(
                    ffmpeg_bin,
                    orig_path,
                    ff_path,
                    item["target_bytes"],
                    vram_reader=vram_reader,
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
                    "resources": ff_res,
                    "quality": asdict(ff_q),
                }

            rows.append(row)
    finally:
        vram_reader.close()

    # Aggregate resource checks across all executed cases
    max_ram_case = max(rows, key=lambda r: int(r["ours"]["resources"].get("ram_peak_bytes") or 0))
    max_vram_buf_case = max(
        rows, key=lambda r: int(r["ours"]["resources"].get("vram_buf_peak_bytes") or 0)
    )
    hw_vram_cases = [
        r for r in rows if r["ours"]["resources"].get("hw_vram_peak_bytes") is not None
    ]
    max_hw_vram_case = (
        max(hw_vram_cases, key=lambda r: int(r["ours"]["resources"]["hw_vram_peak_bytes"]))
        if hw_vram_cases
        else None
    )
    total_vram_leaked = sum(
        int(r["ours"]["resources"].get("vram_buf_leaked_on_dispose_bytes") or 0) for r in rows
    )

    ram_metric = str(max_ram_case["ours"]["resources"].get("ram_metric") or "rss")
    resource_summary = {
        "ram_metric": ram_metric,
        "max_ram_case": max_ram_case["case_id"],
        "max_ram_peak_bytes": max_ram_case["ours"]["resources"].get("ram_peak_bytes"),
        "max_vram_buf_case": max_vram_buf_case["case_id"],
        "max_vram_buf_peak_bytes": max_vram_buf_case["ours"]["resources"].get(
            "vram_buf_peak_bytes"
        ),
        "max_hw_vram_case": max_hw_vram_case["case_id"] if max_hw_vram_case else None,
        "max_hw_vram_peak_bytes": (
            max_hw_vram_case["ours"]["resources"].get("hw_vram_peak_bytes")
            if max_hw_vram_case
            else None
        ),
        "hw_vram_source": (
            max_hw_vram_case["ours"]["resources"].get("hw_vram_source")
            if max_hw_vram_case
            else None
        ),
        "total_vram_leaked_on_dispose_bytes": total_vram_leaked,
    }

    summary = {"init": init_info, "resource_summary": resource_summary, "cases": rows}
    out_json = RESULTS_DIR / "latest.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n## Quality, Speed & Resource Benchmark Results\n")
    print(f"Runtime: `{init_info['pill']}` · GPU: `{init_info['gpu']}`\n")
    print(
        "| Case | Input -> Target | Engine | Output (Util%) | Spec | Time | Peak RAM (Δ) | Peak VRAM (Buf / HW) | SSIM (Min) | PSNR | Oklab ΔE (P95) | Dur Err |"
    )
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        in_t = f"{fmt_mb(r['input_bytes'])} -> ≤{fmt_mb(r['target_bytes'])}"
        o = r["ours"]
        oq = o["quality"]
        ores = o["resources"]
        ok_mark = "✓" if o["hit_target"] else "✗"
        print(
            f"| {r['case_id']} | {in_t} | **Ours** | "
            f"{fmt_mb(o['output_bytes'])} ({o['budget_util_pct']:.0f}% {ok_mark}) | "
            f"{o['out_dims']} · {o['out_frames']}f | "
            f"{o['compress_ms']} ms | "
            f"{fmt_ram_cell(ores, include_delta=True)} | "
            f"{fmt_vram_cell(ores, is_ffmpeg=False)} | "
            f"{oq['ssim_mean']:.4f} ({oq['ssim_min']:.4f}) | "
            f"{oq['psnr_db']:.2f} dB | "
            f"{oq['oklab_de_mean']:.4f} ({oq['oklab_de_p95']:.4f}) | "
            f"{oq['duration_err_ms']:.0f} ms |"
        )
        if "ffmpeg" in r:
            f = r["ffmpeg"]
            fq = f["quality"]
            fres = f["resources"]
            f_mark = "✓" if f["hit_target"] else "✗"
            print(
                f"| | | FFmpeg ref | "
                f"{fmt_mb(f['output_bytes'])} ({f['budget_util_pct']:.0f}% {f_mark}) | "
                f"{f['out_dims']} · {f['out_frames']}f | "
                f"{f['compress_ms']} ms | "
                f"{fmt_ram_cell(fres, include_delta=False)} | "
                f"{fmt_vram_cell(fres, is_ffmpeg=True)} | "
                f"{fq['ssim_mean']:.4f} ({fq['ssim_min']:.4f}) | "
                f"{fq['psnr_db']:.2f} dB | "
                f"{fq['oklab_de_mean']:.4f} ({fq['oklab_de_p95']:.4f}) | "
                f"{fq['duration_err_ms']:.0f} ms |"
            )

    print("\n### Resource Summary\n")
    print(
        f"- **Peak Process-Tree RAM ({resource_summary['ram_metric']})**: "
        f"`{fmt_mem_mb(resource_summary['max_ram_peak_bytes'])}` "
        f"(`{resource_summary['max_ram_case']}`)"
    )
    hw_vram_note = (
        f" · Hardware GPU VRAM ({resource_summary['hw_vram_source']}): "
        f"`{fmt_mem_mb(resource_summary['max_hw_vram_peak_bytes'])}` "
        f"(`{resource_summary['max_hw_vram_case']}`)"
        if resource_summary["max_hw_vram_peak_bytes"] is not None
        else " · Hardware GPU VRAM: `N/A` (software adapter or unsupported OS driver telemetry)"
    )
    print(
        f"- **Peak WebGPU Buffer VRAM**: `{fmt_mem_mb(resource_summary['max_vram_buf_peak_bytes'])}` "
        f"(`{resource_summary['max_vram_buf_case']}`){hw_vram_note}"
    )
    leak_mark = "✓" if total_vram_leaked == 0 else "✗"
    print(f"- **WebGPU Buffer Leaks on Dispose**: `{total_vram_leaked} B` {leak_mark}")
    for r in rows:
        if r["case_id"] == "edge-stream-ram":
            streamed = r["ours"].get("cached_subrects") is False
            print(
                f"- **Streaming RAM Path (`edge-stream-ram`)**: "
                f"`cachedSubrects={r['ours'].get('cached_subrects')}` {'✓' if streamed else '✗'}"
            )

    print(f"\nFull JSON written to: {out_json}")


if __name__ == "__main__":
    main()
