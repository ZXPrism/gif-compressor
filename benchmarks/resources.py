"""Cross-platform OS RAM & Hardware GPU VRAM monitoring for benchmarks.

Samples live OS process-tree RAM (`psutil`) and, when running on a hardware GPU, per-process
dedicated VRAM via native OS/driver interfaces (zero external subprocesses during sampling):
  - Windows (NVIDIA / AMD / Intel): WDDM PDH (`\\GPU Process Memory(*)\\Dedicated Usage`)
  - NVIDIA (Linux / Windows fallback): NVML (`libnvidia-ml.so.1` / `nvml.dll`) via `ctypes`
  - Linux AMD / Intel: DRM `/proc/<pid>/fdinfo/*` (`drm-memory-vram`)

When running on a software WebGPU adapter (e.g. SwiftShader) or an OS without per-process VRAM
telemetry, `hw_vram_peak_bytes` is honestly reported as `None` (never estimated or faked).
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True)
class ResourceSnapshot:
    total_ram_bytes: int
    total_rss_bytes: int
    renderer_ram_bytes: int
    gpu_proc_ram_bytes: int
    ram_metric: str
    hw_vram_bytes: int | None
    hw_vram_source: str | None


@dataclass(frozen=True)
class ResourceSummary:
    ram_metric: str
    baseline_ram_bytes: int
    peak_ram_bytes: int
    delta_ram_bytes: int
    end_ram_bytes: int
    peak_rss_bytes: int
    peak_renderer_ram_bytes: int
    peak_gpu_proc_ram_bytes: int
    baseline_hw_vram_bytes: int | None
    peak_hw_vram_bytes: int | None
    delta_hw_vram_bytes: int | None
    end_hw_vram_bytes: int | None
    hw_vram_source: str | None
    samples: int


# ---------------------------------------------------------------------------
# Windows WDDM PDH Reader (Dedicated GPU Memory per PID — NVIDIA/AMD/Intel)
# ---------------------------------------------------------------------------

_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("largeValue", ctypes.c_int64),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PdhFmtCounterValue),
    ]


class _WindowsPdhVramReader:
    """Query `\\GPU Process Memory(*)\\Dedicated Usage` via native `pdh.dll`."""

    source_name = "wddm-pdh"

    def __init__(self) -> None:
        self._pdh: Any = None
        self._query = ctypes.c_void_p()
        self._counter = ctypes.c_void_p()
        self._lock = threading.Lock()
        self._available = False

        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh")
            pdh.PdhOpenQueryW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhOpenQueryW.restype = ctypes.c_uint32

            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32

            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_uint32

            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32

            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_uint32

            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
                return
            counter_path = r"\GPU Process Memory(*)\Dedicated Usage"
            if (
                pdh.PdhAddEnglishCounterW(self._query, counter_path, 0, ctypes.byref(self._counter))
                != 0
            ):
                pdh.PdhCloseQuery(self._query)
                return
            if pdh.PdhCollectQueryData(self._query) != 0:
                pdh.PdhCloseQuery(self._query)
                return

            self._pdh = pdh
            self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def query_pids(self, pids: set[int]) -> int | None:
        if not self._available or not pids:
            return None
        with self._lock:
            return self._query_pids_locked(pids)

    def _query_pids_locked(self, pids: set[int]) -> int | None:
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return None
            buf_size = ctypes.c_uint32(0)
            item_count = ctypes.c_uint32(0)
            status = self._pdh.PdhGetFormattedCounterArrayW(
                self._counter,
                _PDH_FMT_LARGE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                None,
            )
            if status != _PDH_MORE_DATA or buf_size.value == 0:
                return None

            raw_buf = ctypes.create_string_buffer(buf_size.value)
            status = self._pdh.PdhGetFormattedCounterArrayW(
                self._counter,
                _PDH_FMT_LARGE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                raw_buf,
            )
            if status != 0:
                return None

            items = ctypes.cast(raw_buf, ctypes.POINTER(_PdhFmtCounterValueItemW))
            prefixes = tuple(f"pid_{p}_" for p in pids)
            total = 0
            matched = False
            for i in range(item_count.value):
                item = items[i]
                if item.FmtValue.CStatus != 0 or not item.szName:
                    continue
                name = item.szName.lower()
                if name.startswith(prefixes):
                    val = int(item.FmtValue.largeValue)
                    if val >= 0:
                        total += val
                        matched = True
            return total if matched else None
        except Exception:
            return None

    def close(self) -> None:
        if self._available and self._pdh is not None:
            with self._lock, contextlib.suppress(Exception):
                self._pdh.PdhCloseQuery(self._query)
            self._available = False


# ---------------------------------------------------------------------------
# NVIDIA NVML Reader via ctypes (Linux & Windows fallback)
# ---------------------------------------------------------------------------

_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE_U64 = 0xFFFFFFFFFFFFFFFF


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("usedGpuMemory", ctypes.c_uint64),
    ]


class _NvmlProcessInfoV3(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("usedGpuMemory", ctypes.c_uint64),
        ("gpuInstanceId", ctypes.c_uint32),
        ("computeInstanceId", ctypes.c_uint32),
    ]


class _NvmlVramReader:
    """Query per-process NVIDIA GPU memory directly via NVML (`ctypes`)."""

    source_name = "nvml"

    def __init__(self) -> None:
        self._lib: Any = None
        self._handles: list[ctypes.c_void_p] = []
        self._available = False
        self._query_fns: list[tuple[Any, type[ctypes.Structure]]] = []

        candidates: list[str] = []
        if sys.platform == "win32":
            sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
            candidates.extend(["nvml.dll", str(Path(sys_root) / "System32" / "nvml.dll")])
        elif sys.platform.startswith("linux"):
            candidates.extend(["libnvidia-ml.so.1", "libnvidia-ml.so"])
        else:
            return

        lib = None
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            return

        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None or init_fn() != 0:
                return

            count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(
                lib, "nvmlDeviceGetCount", None
            )
            handle_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                lib, "nvmlDeviceGetHandleByIndex", None
            )
            if count_fn is None or handle_fn is None:
                return

            count = ctypes.c_uint32(0)
            if count_fn(ctypes.byref(count)) != 0 or count.value == 0:
                return

            handles: list[ctypes.c_void_p] = []
            handle_fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
            handle_fn.restype = ctypes.c_uint32
            for idx in range(count.value):
                h = ctypes.c_void_p()
                if handle_fn(ctypes.c_uint32(idx), ctypes.byref(h)) == 0:
                    handles.append(h)

            for base in (
                "nvmlDeviceGetGraphicsRunningProcesses",
                "nvmlDeviceGetComputeRunningProcesses",
            ):
                for suffix, struct_cls in (
                    ("_v3", _NvmlProcessInfoV3),
                    ("_v2", _NvmlProcessInfoV1),
                    ("", _NvmlProcessInfoV1),
                ):
                    fn = getattr(lib, f"{base}{suffix}", None)
                    if fn is not None:
                        fn.argtypes = [
                            ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_uint32),
                            ctypes.c_void_p,
                        ]
                        fn.restype = ctypes.c_uint32
                        self._query_fns.append((fn, struct_cls))
                        break

            if handles and self._query_fns:
                self._lib = lib
                self._handles = handles
                self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def query_pids(self, pids: set[int]) -> int | None:
        if not self._available or not pids:
            return None
        by_pid: dict[int, int] = {}
        for handle in self._handles:
            for fn, struct_cls in self._query_fns:
                try:
                    info_count = ctypes.c_uint32(0)
                    rc = fn(handle, ctypes.byref(info_count), None)
                    if rc not in (0, _NVML_ERROR_INSUFFICIENT_SIZE) or info_count.value == 0:
                        continue
                    cap = info_count.value + 8
                    arr = (struct_cls * cap)()
                    info_count = ctypes.c_uint32(cap)
                    rc = fn(handle, ctypes.byref(info_count), arr)
                    if rc != 0:
                        continue
                    for i in range(info_count.value):
                        pid = int(arr[i].pid)
                        mem = int(arr[i].usedGpuMemory)
                        if pid in pids and 0 <= mem < _NVML_VALUE_NOT_AVAILABLE_U64:
                            by_pid[pid] = max(by_pid.get(pid, 0), mem)
                except Exception:
                    continue
        if not by_pid:
            return None
        return sum(by_pid.values())

    def close(self) -> None:
        if self._available and self._lib is not None:
            with contextlib.suppress(Exception):
                shutdown_fn = getattr(self._lib, "nvmlShutdown", None)
                if shutdown_fn is not None:
                    shutdown_fn()
            self._available = False


# ---------------------------------------------------------------------------
# Linux DRM fdinfo Reader (AMD amdgpu / Intel i915 & xe)
# ---------------------------------------------------------------------------

_DRM_VRAM_RE = re.compile(r"^drm-(?:resident|memory)-vram:\s*(\d+)\s*(KiB|MiB|GiB|B)?", re.I)
_DRM_CLIENT_RE = re.compile(r"^drm-client-id:\s*(\S+)", re.I)
_UNIT_MULT = {"b": 1, "kib": 1024, "mib": 1024 * 1024, "gib": 1024 * 1024 * 1024}


class _LinuxDrmVramReader:
    """Read per-process VRAM from `/proc/<pid>/fdinfo/*` on native Linux DRM GPUs."""

    source_name = "drm-fdinfo"

    @property
    def available(self) -> bool:
        return sys.platform.startswith("linux")

    def query_pids(self, pids: set[int]) -> int | None:
        if not self.available or not pids:
            return None
        seen_clients: dict[tuple[int, str], int] = {}
        for pid in pids:
            fdinfo_dir = Path(f"/proc/{pid}/fdinfo")
            if not fdinfo_dir.is_dir():
                continue
            try:
                entries = list(fdinfo_dir.iterdir())
            except OSError:
                continue
            for entry in entries:
                try:
                    text = entry.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if "drm-" not in text:
                    continue
                client_id = entry.name
                vram_bytes: int | None = None
                for line in text.splitlines():
                    cm = _DRM_CLIENT_RE.match(line)
                    if cm:
                        client_id = cm.group(1)
                    vm = _DRM_VRAM_RE.match(line)
                    if vm:
                        val = int(vm.group(1))
                        unit = (vm.group(2) or "b").lower()
                        vram_bytes = val * _UNIT_MULT.get(unit, 1)
                if vram_bytes is not None:
                    key = (pid, client_id)
                    seen_clients[key] = max(seen_clients.get(key, 0), vram_bytes)
        if not seen_clients:
            return None
        return sum(seen_clients.values())

    def close(self) -> None:
        return


class HardwareVramReader:
    """Composite cross-platform hardware VRAM reader with clean fallback."""

    def __init__(self) -> None:
        self._readers: list[Any] = []
        if sys.platform == "win32":
            pdh = _WindowsPdhVramReader()
            if pdh.available:
                self._readers.append(pdh)
            nvml = _NvmlVramReader()
            if nvml.available:
                self._readers.append(nvml)
        elif sys.platform.startswith("linux"):
            nvml = _NvmlVramReader()
            if nvml.available:
                self._readers.append(nvml)
            drm = _LinuxDrmVramReader()
            if drm.available:
                self._readers.append(drm)

    def query(self, pids: set[int]) -> tuple[int | None, str | None]:
        for reader in self._readers:
            val = reader.query_pids(pids)
            if val is not None:
                return val, str(reader.source_name)
        return None, None

    def close(self) -> None:
        for reader in self._readers:
            reader.close()
        self._readers.clear()


# ---------------------------------------------------------------------------
# Process Tree Discovery + Background Sampler
# ---------------------------------------------------------------------------


def collect_pid_tree(root_pid: int, default_role: str = "other") -> dict[int, str]:
    """Return `{pid: role}` for `root_pid` and all living descendant processes."""
    roles: dict[int, str] = {}
    try:
        root = psutil.Process(root_pid)
        procs = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return roles

    for proc in procs:
        try:
            pid = proc.pid
            if default_role == "chromium":
                cmdline = " ".join(proc.cmdline())
                if "--type=gpu-process" in cmdline:
                    role = "gpu"
                elif "--type=renderer" in cmdline:
                    role = "renderer"
                elif "--type=utility" in cmdline:
                    role = "utility"
                elif "--type=" not in cmdline:
                    role = "browser"
                else:
                    role = "other"
            else:
                role = default_role
            roles[pid] = role
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return roles


def _read_proc_ram(proc: psutil.Process) -> tuple[int, int, str]:
    """Return `(dedup_ram_bytes, rss_bytes, metric_name)` without double-counting shared binaries.

    - Linux: Proportional Set Size (`pss`) via `memory_full_info()`
    - Windows: Private Commit Bytes (`private`) via `memory_info()` (fast, zero DLL double-count)
    - macOS: Unique Set Size (`uss`) via `memory_full_info()`
    - Fallback: `rss`
    """
    if sys.platform.startswith("linux"):
        try:
            mfi = proc.memory_full_info()
            pss = getattr(mfi, "pss", None)
            if isinstance(pss, int) and pss >= 0:
                return pss, int(mfi.rss), "pss"
            return int(mfi.uss), int(mfi.rss), "uss"
        except (psutil.AccessDenied, AttributeError):
            mi = proc.memory_info()
            return int(mi.rss), int(mi.rss), "rss"

    if sys.platform == "win32":
        mi = proc.memory_info()
        priv = getattr(mi, "private", None)
        if isinstance(priv, int) and priv >= 0:
            return priv, int(mi.rss), "private"
        return int(mi.rss), int(mi.rss), "rss"

    try:
        mfi = proc.memory_full_info()
        return int(mfi.uss), int(mfi.rss), "uss"
    except (psutil.AccessDenied, AttributeError):
        mi = proc.memory_info()
        return int(mi.rss), int(mi.rss), "rss"


def sample_process_resources(
    pid_roles: dict[int, str],
    vram_reader: HardwareVramReader | None = None,
) -> ResourceSnapshot:
    total_ram = 0
    total_rss = 0
    renderer_ram = 0
    gpu_proc_ram = 0
    ram_metric = "rss"
    alive_pids: set[int] = set()

    for pid, role in pid_roles.items():
        try:
            mem, rss, metric = _read_proc_ram(psutil.Process(pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        alive_pids.add(pid)
        ram_metric = metric
        total_ram += mem
        total_rss += rss
        if role == "renderer":
            renderer_ram += mem
        elif role == "gpu":
            gpu_proc_ram += mem

    hw_vram: int | None = None
    hw_src: str | None = None
    if vram_reader is not None and alive_pids:
        hw_vram, hw_src = vram_reader.query(alive_pids)

    return ResourceSnapshot(
        total_ram_bytes=total_ram,
        total_rss_bytes=total_rss,
        renderer_ram_bytes=renderer_ram,
        gpu_proc_ram_bytes=gpu_proc_ram,
        ram_metric=ram_metric,
        hw_vram_bytes=hw_vram,
        hw_vram_source=hw_src,
    )


class ResourceSampler:
    """High-frequency background sampler for a process group during a benchmark case."""

    def __init__(
        self,
        get_pid_roles: Callable[[], dict[int, str]],
        vram_reader: HardwareVramReader | None = None,
        interval_sec: float = 0.015,
    ) -> None:
        self._get_pid_roles = get_pid_roles
        self._vram_reader = vram_reader
        self._interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self._baseline: ResourceSnapshot | None = None
        self._ram_metric = "rss"
        self._peak_ram = 0
        self._peak_rss = 0
        self._peak_renderer_ram = 0
        self._peak_gpu_proc_ram = 0
        self._peak_hw_vram: int | None = None
        self._hw_vram_source: str | None = None
        self._samples = 0

    def _record(self, snap: ResourceSnapshot) -> None:
        with self._lock:
            self._samples += 1
            self._ram_metric = snap.ram_metric
            if snap.total_ram_bytes > self._peak_ram:
                self._peak_ram = snap.total_ram_bytes
            if snap.total_rss_bytes > self._peak_rss:
                self._peak_rss = snap.total_rss_bytes
            if snap.renderer_ram_bytes > self._peak_renderer_ram:
                self._peak_renderer_ram = snap.renderer_ram_bytes
            if snap.gpu_proc_ram_bytes > self._peak_gpu_proc_ram:
                self._peak_gpu_proc_ram = snap.gpu_proc_ram_bytes
            if snap.hw_vram_bytes is not None:
                if self._peak_hw_vram is None or snap.hw_vram_bytes > self._peak_hw_vram:
                    self._peak_hw_vram = snap.hw_vram_bytes
                if snap.hw_vram_source is not None:
                    self._hw_vram_source = snap.hw_vram_source

    def start(self) -> None:
        self._stop.clear()
        snap = sample_process_resources(self._get_pid_roles(), self._vram_reader)
        self._baseline = snap
        self._ram_metric = snap.ram_metric
        self._peak_ram = snap.total_ram_bytes
        self._peak_rss = snap.total_rss_bytes
        self._peak_renderer_ram = snap.renderer_ram_bytes
        self._peak_gpu_proc_ram = snap.gpu_proc_ram_bytes
        self._peak_hw_vram = snap.hw_vram_bytes
        self._hw_vram_source = snap.hw_vram_source
        self._samples = 1

        def _loop() -> None:
            while not self._stop.is_set():
                time.sleep(self._interval_sec)
                if self._stop.is_set():
                    break
                cur = sample_process_resources(self._get_pid_roles(), self._vram_reader)
                self._record(cur)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        end_snap = sample_process_resources(self._get_pid_roles(), self._vram_reader)
        self._record(end_snap)

        base = self._baseline or end_snap
        with self._lock:
            delta_ram = max(0, self._peak_ram - base.total_ram_bytes)
            delta_vram: int | None = None
            if self._peak_hw_vram is not None and base.hw_vram_bytes is not None:
                delta_vram = max(0, self._peak_hw_vram - base.hw_vram_bytes)
            elif self._peak_hw_vram is not None:
                delta_vram = self._peak_hw_vram

            return ResourceSummary(
                ram_metric=self._ram_metric,
                baseline_ram_bytes=base.total_ram_bytes,
                peak_ram_bytes=self._peak_ram,
                delta_ram_bytes=delta_ram,
                end_ram_bytes=end_snap.total_ram_bytes,
                peak_rss_bytes=self._peak_rss,
                peak_renderer_ram_bytes=self._peak_renderer_ram,
                peak_gpu_proc_ram_bytes=self._peak_gpu_proc_ram,
                baseline_hw_vram_bytes=base.hw_vram_bytes,
                peak_hw_vram_bytes=self._peak_hw_vram,
                delta_hw_vram_bytes=delta_vram,
                end_hw_vram_bytes=end_snap.hw_vram_bytes,
                hw_vram_source=self._hw_vram_source,
                samples=self._samples,
            )
