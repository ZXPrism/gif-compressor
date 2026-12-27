#!/usr/bin/env python3
"""Portable Speed + Objective Quality Benchmark Suite.

Runs the built `dist/` web app in headless Chromium via Playwright (WebGPU + WASM workers)
against deterministic NumPy+Pillow GIF fixtures, grades every output using independent
Pillow + NumPy windowed SSIM, PSNR, and Björn Ottosson Oklab ΔE, and optionally compares
against FFmpeg when `ffmpeg` is available on PATH.

Zero hardcoded OS paths and zero assumed global tools.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

from generate_fixtures import FIXTURES_DIR, ensure_fixtures
from metrics import evaluate_quality, get_ffmpeg_exe, probe_gif

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
    ".gif": "image/gif",
    ".map": "application/json",
}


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


def build_harness_html(case_specs: list[dict[str, Any]]) -> bytes:
    specs_json = json.dumps(case_specs)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>GIF Squeeze Benchmark Harness</title></head>
<body>
<iframe id="appFrame" src="/" style="width:1024px;height:800px"></iframe>
<script type="module">
const CASES = {specs_json};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const frame = document.getElementById('appFrame');

async function postJson(url, payload) {{
  await fetch(url, {{
    method: 'POST',
    headers: {{ 'content-type': 'application/json' }},
    body: JSON.stringify(payload),
  }});
}}

frame.addEventListener('load', async () => {{
  const win = frame.contentWindow;
  const doc = frame.contentDocument;
  const errors = [];
  win.addEventListener('error', (e) => errors.push('error: ' + e.message));
  win.addEventListener('unhandledrejection', (e) => errors.push('rejection: ' + String(e.reason)));

  try {{
    let init = null;
    for (let i = 0; i < 200; i++) {{
      // Click through startup compatibility check gate once all checks pass
      const continueBtn = doc.querySelector('[data-compat-continue]');
      if (continueBtn) {{
        continueBtn.click();
        await sleep(50);
      }}
      const failedCompat = doc.querySelector('.compat-card.is-failed');
      if (failedCompat) {{
        const unmet = Array.from(doc.querySelectorAll('.compat-item-failed')).map((el) =>
          el.textContent?.replace(/\\s+/g, ' ').trim(),
        );
        init = {{ ready: false, pill: 'Compatibility failed', gpu: '', err: unmet.join(' | ') }};
        break;
      }}
      const dot = doc.querySelector('.dot');
      if (dot?.classList.contains('ready') || dot?.classList.contains('error')) {{
        init = {{
          ready: dot.classList.contains('ready'),
          pill: doc.querySelector('.runtime-pill')?.textContent?.trim(),
          gpu: doc.querySelector('.runtime-pill')?.getAttribute('title'),
          err: doc.querySelector('.banner-error')?.textContent?.trim() ?? null,
        }};
        break;
      }}
      await sleep(100);
    }}
    if (!init?.ready) {{
      await postJson('/__done', {{ ok: false, stage: 'init', init, errors }});
      return;
    }}

    const results = [];
    for (const c of CASES) {{
      const resp = await fetch('/__fixture/' + encodeURIComponent(c.fixture));
      const rawBuf = await resp.arrayBuffer();
      const file = new File([rawBuf], c.fixture, {{ type: 'image/gif' }});
      const dt = new DataTransfer();
      dt.items.add(file);

      const input = doc.querySelector('[data-file-input]');
      input.files = dt.files;
      input.dispatchEvent(new Event('change', {{ bubbles: true }}));

      let loadOk = false;
      for (let i = 0; i < 600; i++) {{
        const err = doc.querySelector('.banner-error')?.textContent?.trim();
        if (err) throw new Error('Load error on ' + c.case_id + ': ' + err);
        const btn = doc.querySelector('[data-compress-btn]');
        if (btn && !btn.disabled) {{ loadOk = true; break; }}
        await sleep(50);
      }}
      if (!loadOk) throw new Error('Timeout loading ' + c.case_id);

      const pBtn = doc.querySelector('[data-priority="' + (c.priority || 'auto') + '"]');
      if (pBtn && !pBtn.classList.contains('active')) {{
        pBtn.click();
        await sleep(250);
      }}

      const slider = doc.querySelector('[data-size-slider]');
      slider.value = String(c.target_bytes);
      slider.dispatchEvent(new Event('input', {{ bubbles: true }}));
      await sleep(30);

      const t0 = performance.now();
      doc.querySelector('[data-compress-btn]').click();

      let dlBtn = null;
      for (let i = 0; i < 1200; i++) {{
        const err = doc.querySelector('.banner-error')?.textContent?.trim();
        if (err) throw new Error('Compress error on ' + c.case_id + ': ' + err);
        const dl = doc.querySelector('[data-download-btn]');
        if (dl) {{ dlBtn = dl; break; }}
        await sleep(30);
      }}
      if (!dlBtn) throw new Error('Timeout compressing ' + c.case_id);
      const wallMs = performance.now() - t0;

      const compImg = doc.querySelector('.preview-stage img[alt="Compressed GIF"]');
      const compResp = await fetch(compImg.src);
      const compBytes = await compResp.arrayBuffer();

      await fetch('/__upload/' + encodeURIComponent(c.case_id), {{
        method: 'POST',
        headers: {{ 'content-type': 'image/gif' }},
        body: compBytes,
      }});

      const timingCells = Object.fromEntries(
        Array.from(doc.querySelectorAll('.timing-cell')).map((cell) => [
          cell.querySelector('.k')?.textContent?.trim() ?? '',
          cell.querySelector('.v')?.textContent?.trim() ?? '',
        ])
      );

      results.push({{
        case_id: c.case_id,
        fixture: c.fixture,
        priority: c.priority,
        input_bytes: rawBuf.byteLength,
        target_bytes: c.target_bytes,
        output_bytes: compBytes.byteLength,
        wall_ms: Math.round(wallMs),
        timings: timingCells,
      }});

      doc.querySelector('[data-change-file]').click();
      await sleep(120);
    }}

    await postJson('/__done', {{ ok: errors.length === 0, init, results, errors }});
  }} catch (err) {{
    await postJson('/__done', {{ ok: false, stage: 'run', error: String(err), errors }});
  }}
}});
</script>
</body></html>"""
    return html.encode("utf-8")


def run_ffmpeg_reference(
    ffmpeg_bin: str,
    orig_path: Path,
    out_path: Path,
    target_bytes: int,
) -> tuple[int, float]:
    """Optional FFmpeg reference baseline (invoked only if `ffmpeg` exists on PATH)."""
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


def run_browser_cases(
    case_specs: list[dict[str, Any]],
    browser_executable: str | None = None,
) -> dict[str, Any]:
    if not (DIST_DIR / "index.html").exists():
        raise RuntimeError("dist/ not found. Run `pnpm build` before running benchmarks.")

    harness_bytes = build_harness_html(case_specs)
    done_event = threading.Event()
    done_payload: dict[str, Any] = {}

    class BenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/__bench.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(harness_bytes)
                return
            if path.startswith("/__fixture/"):
                fname = path.removeprefix("/__fixture/")
                fpath = FIXTURES_DIR / fname
                if fpath.exists():
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/gif")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()
                return

            rel = "index.html" if path == "/" else path.lstrip("/")
            full = DIST_DIR / rel
            if full.exists() and full.is_file():
                data = full.read_bytes()
                self.send_response(200)
                self.send_header(
                    "Content-Type", MIME_TYPES.get(full.suffix, "application/octet-stream")
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path.startswith("/__upload/"):
                case_id = self.path.removeprefix("/__upload/")
                (RESULTS_DIR / f"{case_id}.ours.gif").write_bytes(body)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/__done":
                done_payload.update(json.loads(body.decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                done_event.set()
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), BenchHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    url = f"http://127.0.0.1:{port}/__bench.html"
    try:
        if browser_executable:
            # Optional user-supplied browser executable (via --browser-path or CHROME_BIN env var)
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
                        url,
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
            # Default portable path: full Playwright Chromium (--headless=new) for real hardware GPU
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
                    page.goto(url, wait_until="domcontentloaded")
                    if not done_event.wait(timeout=180):
                        raise RuntimeError("Timed out waiting for Playwright Chromium benchmark")
                finally:
                    browser.close()
    finally:
        server.shutdown()
        server.server_close()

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

    print(f"\n[bench] Running {len(case_specs)} cases in headless Chromium WebGPU...", flush=True)
    browser_out = run_browser_cases(case_specs, browser_executable=args.browser_path)
    if not browser_out.get("ok"):
        raise RuntimeError(f"Browser benchmark failed:\n{json.dumps(browser_out, indent=2)}")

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
