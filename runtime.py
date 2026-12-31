"""host-resources runtime — sampling, one-line formatting, thresholds, tool handler.

Everything here is read-only host observation and must never raise into a
turn: the ``pre_llm_call`` hook and the ``host_resources`` tool both wrap
their bodies in try/except and fail open (no injection / minimal payload).

Data sources:
- ``/proc/loadavg`` and ``/proc/meminfo`` — read directly, no subprocess.
- ``nvidia-smi`` — optional, 2 s timeout, 5 s TTL cache, degrades to no
  GPU segments when the binary is missing or fails.
- ``/proc/<pid>/statm`` + ``/proc/<pid>/comm`` for top-memory processes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

# Thresholds (bytes unless noted); overridable per-install via
# ``plugins.entries.host-resources.settings`` (see _setting below).
WARN_MEM_AVAILABLE = 2 * GIB          # MemAvailable < 2 GiB
WARN_SWAP_GROWTH = 500 * MIB          # SwapUsed grew > 500 MiB since last turn
WARN_GPU_UTIL = 90                    # any GPU utilization > 90 %
WARN_LOAD_MULTIPLIER = 1.0            # load1 > cpu_count * multiplier


def _num(value, default, cast):
    """Coerce a setting to *cast*; bad/missing values fall back to *default*."""
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


NVIDIA_CACHE_TTL = 5.0                # seconds
NVIDIA_TIMEOUT = 2.0                  # seconds

NVIDIA_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
    "--format=csv,noheader,nounits",
]

_LOADAVG_PATH = "/proc/loadavg"
_MEMINFO_PATH = "/proc/meminfo"


# ─── settings (fail-open to defaults) ────────────────────────────────────────

def _setting(key: str, default):
    """``plugins.entries.host-resources.settings[key]``, fail-open to default."""
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        plugins = cfg.get("plugins") if isinstance(cfg.get("plugins"), dict) else {}
        entries = plugins.get("entries") if isinstance(plugins.get("entries"), dict) else {}
        entry = entries.get("host-resources") if isinstance(entries.get("host-resources"), dict) else {}
        settings = entry.get("settings")
        if isinstance(settings, dict) and key in settings:
            return settings[key]
    except Exception:
        pass
    return default


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    try:
        return bool(value)
    except Exception:
        return default


# ─── pure parsers (fakes go straight in; tests use these) ───────────────────

def parse_loadavg(text: str) -> dict:
    """``1.23 4.56 7.89 3/123 45678`` → dict; incomplete fields stay None."""
    out = {"load1": None, "load5": None, "load15": None,
           "runnable": None, "threads": None, "pid": None}
    try:
        fields = (text or "").split()
        out["load1"], out["load5"], out["load15"] = (float(fields[i]) for i in range(3))
        runnable, threads = fields[3].split("/")
        out["runnable"], out["threads"] = int(runnable), int(threads)
        out["pid"] = int(fields[4])
    except Exception:
        pass
    return out


def parse_meminfo(text: str) -> dict:
    """``MemAvailable:  5976668 kB`` → {key: bytes} for every parsed line."""
    out: dict[str, int] = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        parts = rest.split()
        try:
            value = int(parts[0])          # meminfo is reported in kB
        except (IndexError, ValueError):
            continue
        unit = parts[1].lower() if len(parts) > 1 else "kb"
        out[key.strip()] = value * KIB if unit in ("kb", "kib") else value
    return out


def parse_nvidia_smi(text: str) -> list:
    """CSV rows from the nvidia-smi query → list of per-GPU dicts (mib/%/°C)."""
    gpus = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 6:
            continue

        def _num(raw, cast=int):
            if raw in ("", "[N/A]", "N/A", "Not Supported"):
                return None
            try:
                return cast(raw)
            except ValueError:
                return None

        gpus.append({
            "index": _num(cols[0]) if _num(cols[0]) is not None else len(gpus),
            "name": cols[1],
            "mem_used_mib": _num(cols[2]),
            "mem_total_mib": _num(cols[3]),
            "util_pct": _num(cols[4]),
            "temp_c": _num(cols[5]),
        })
    return gpus


# ─── live readers ────────────────────────────────────────────────────────────

def read_loadavg(path: str = _LOADAVG_PATH) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return parse_loadavg(fh.read())
    except Exception:
        return {"load1": None, "load5": None, "load15": None,
                "runnable": None, "threads": None, "pid": None}


def read_meminfo(path: str = _MEMINFO_PATH) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return parse_meminfo(fh.read())
    except Exception:
        return {}


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0)) or (os.cpu_count() or 0)
    except Exception:
        return os.cpu_count() or 0


_GPU_CACHE: dict = {"ts": 0.0, "gpus": [], "error": None}


def read_gpus(now=None, ttl: float = NVIDIA_CACHE_TTL,
              timeout: float = NVIDIA_TIMEOUT) -> tuple:
    """(gpus, error). Cached ``ttl`` seconds (including failures); a missing
    or timing-out ``nvidia-smi`` degrades to ``([], <reason>)`` — never raise."""
    if now is None:
        now = time.monotonic()
    if _GPU_CACHE["ts"] and (now - _GPU_CACHE["ts"]) < ttl:
        return _GPU_CACHE["gpus"], _GPU_CACHE["error"]

    gpus: list = []
    error = None
    try:
        proc = subprocess.run(NVIDIA_QUERY, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except FileNotFoundError:
        error = "nvidia-smi not found"
    except subprocess.TimeoutExpired:
        error = f"nvidia-smi timed out after {timeout:g}s"
    except Exception as exc:  # pragma: no cover - exotic failures
        error = f"nvidia-smi failed: {exc}"
    else:
        if proc.returncode != 0:
            error = (proc.stderr or "nvidia-smi exited "
                     f"{proc.returncode}").strip() or "nvidia-smi failed"
        else:
            gpus = parse_nvidia_smi(proc.stdout)

    _GPU_CACHE.update({"ts": now, "gpus": gpus, "error": error})
    return gpus, error


def swap_used(mem: dict) -> int | None:
    try:
        total, free = mem["SwapTotal"], mem["SwapFree"]
    except KeyError:
        return None
    return max(0, total - free)


def take_snapshot(loadavg_path: str = _LOADAVG_PATH,
                  meminfo_path: str = _MEMINFO_PATH) -> dict:
    """One host snapshot: loadavg, meminfo, swap, GPUs (cached), cpu count."""
    mem = read_meminfo(meminfo_path)
    gpus, gpu_error = read_gpus()
    return {
        "load": read_loadavg(loadavg_path),
        "mem": mem,
        "swap_used": swap_used(mem),
        "gpus": gpus,
        "gpu_error": gpu_error,
        "cpu_count": cpu_count(),
        "ts": time.time(),
    }


# ─── formatting ──────────────────────────────────────────────────────────────

def _gfmt(nbytes: int) -> str:
    """5.7G / 31G / 1.0G — one decimal below 10 GiB, whole above."""
    gib = nbytes / GIB
    return f"{gib:.1f}G" if gib < 10 else f"{gib:.0f}G"


def _delta_fmt(nbytes: int) -> str:
    """Growth deltas: ``600M`` below 1 GiB, else the regular GiB format."""
    if nbytes < GIB:
        return f"{nbytes / MIB:.0f}M"
    return _gfmt(nbytes)


def _visible_parts(snap: dict) -> list:
    """Status-line segments for *snap*, honouring show_*_segments toggles.

    Each metric's segments can be hidden from the injected line entirely
    (show_load_segments / show_mem_segments / show_swap_segments /
    show_gpu_segments, default true) independently of whether its threshold
    warning fires (warn_*_enabled).
    """
    show_load = _as_bool(_setting("show_load_segments", True), True)
    show_mem = _as_bool(_setting("show_mem_segments", True), True)
    show_swap = _as_bool(_setting("show_swap_segments", True), True)
    show_gpu = _as_bool(_setting("show_gpu_segments", True), True)

    load, mem, gpus = snap.get("load") or {}, snap.get("mem") or {}, snap.get("gpus") or []
    parts: list[str] = []

    if show_load:
        load1 = load.get("load1")
        if load1 is None:
            parts.append("load n/a")
        else:
            parts.append(f"load {load1:.1f} ({snap.get('cpu_count', 0)} thr)")

    if show_mem:
        avail, total = mem.get("MemAvailable"), mem.get("MemTotal")
        if avail is None or total is None:
            parts.append("mem n/a")
        else:
            parts.append(f"mem {_gfmt(avail)} free/{_gfmt(total)}")

    if show_swap:
        used = snap.get("swap_used")
        if used is None:
            parts.append("swap n/a")
        elif mem.get("SwapTotal", 0) == 0:
            parts.append("swap none")
        else:
            parts.append(f"swap {_gfmt(used)}")

    if show_gpu:
        for gpu in gpus:
            idx = gpu.get("index", 0)
            used_mib, total_mib = gpu.get("mem_used_mib"), gpu.get("mem_total_mib")
            util = gpu.get("util_pct")
            if used_mib is None or total_mib is None:
                parts.append(f"gpu{idx} mem n/a")
                continue
            free_bytes = max(0, total_mib - used_mib) * MIB
            util_txt = f"{util}%" if util is not None else "n/a%"
            parts.append(f"gpu{idx} {_gfmt(free_bytes)} free {util_txt}")

    return parts


def format_status_line(snap: dict) -> str:
    """The normal one-line readout.

    ``[host] load 7.6 (8 thr) · mem 5.7G free/31G · swap 2.2G · gpu0 1.0G free 0%``

    - ``(N thr)`` is the CPU hardware-thread count (the denominator of the
      load warn threshold).
    - The swap segment is swap **used** — the quantity the growth warning
      monitors.
    - GPU segments are omitted entirely when nvidia-smi is unavailable.
    - Segments of metrics with show_*_segments false are omitted entirely.
    """
    return "[host] " + " · ".join(_visible_parts(snap))


# ─── thresholds ──────────────────────────────────────────────────────────────

def evaluate_warnings(snap: dict, prev_swap_used: int | None = None) -> list:
    """Breach list for one snapshot. Strict inequalities, per spec:
    MemAvailable < warn_mem_mib · load1 > cpu_count * warn_load_multiplier ·
    SwapUsed growth > warn_swap_growth_mib · any GPU util > warn_gpu_util %.
    All four thresholds are configurable; bad settings fall back to defaults."""
    mem_warn = _num(_setting("warn_mem_mib", WARN_MEM_AVAILABLE // MIB),
                    WARN_MEM_AVAILABLE // MIB, int) * MIB
    swap_warn = _num(_setting("warn_swap_growth_mib", WARN_SWAP_GROWTH // MIB),
                     WARN_SWAP_GROWTH // MIB, int) * MIB
    gpu_warn = _num(_setting("warn_gpu_util", WARN_GPU_UTIL), WARN_GPU_UTIL, int)
    load_mult = _num(_setting("warn_load_multiplier", WARN_LOAD_MULTIPLIER),
                     WARN_LOAD_MULTIPLIER, float)
    mem_on = _as_bool(_setting("warn_mem_enabled", True), True)
    load_on = _as_bool(_setting("warn_load_enabled", True), True)
    swap_on = _as_bool(_setting("warn_swap_enabled", True), True)
    gpu_on = _as_bool(_setting("warn_gpu_enabled", True), True)

    warns: list[str] = []
    mem, load = snap.get("mem") or {}, snap.get("load") or {}

    avail = mem.get("MemAvailable")
    if mem_on and avail is not None and avail < mem_warn:
        warns.append(f"mem {_gfmt(avail)} free < {_gfmt(mem_warn)}")

    load1, nproc = load.get("load1"), snap.get("cpu_count")
    if load_on and load1 is not None and nproc:
        limit = nproc * load_mult
        if load1 > limit:
            warns.append(f"load {load1:.1f} > {limit:g}")

    used = snap.get("swap_used")
    if swap_on and used is not None and prev_swap_used is not None:
        growth = used - prev_swap_used
        if growth > swap_warn:
            warns.append(f"swap +{_delta_fmt(growth)}")

    if gpu_on:
        for gpu in snap.get("gpus") or []:
            util = gpu.get("util_pct")
            if util is not None and util > gpu_warn:
                warns.append(f"gpu{gpu.get('index', 0)} util {util}%")

    return warns


def build_status_line(snap: dict, state: dict | None = None) -> tuple:
    """Normal line, or an escalating WARN augmentation of it.

    Returns ``(line, warnings)`` and mutates *state* in place:
    ``prev_swap_used`` (growth baseline) and ``warn_streak`` (consecutive
    breaching turns — rendered as ``WARN×N``; resets to 0 when clean).
    """
    state = {} if state is None else state
    warns = evaluate_warnings(snap, state.get("prev_swap_used"))
    parts = _visible_parts(snap)

    state["prev_swap_used"] = snap.get("swap_used")
    if warns:
        state["warn_streak"] = int(state.get("warn_streak") or 0) + 1
        line = (f"[host][WARN×{state['warn_streak']}] "
                + " · ".join(warns + parts))
        return line, warns

    state["warn_streak"] = 0
    if not parts:
        return None, warns  # every metric hidden: inject nothing
    return "[host] " + " · ".join(parts), warns


# ─── process / disk detail ───────────────────────────────────────────────────

def top_mem_processes(limit: int = 5) -> list:
    """Top *limit* processes by RSS, read straight from /proc (fail-open [])."""
    pagesize = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    rows = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except Exception:
        return []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/statm", "r", encoding="utf-8") as fh:
                resident = int(fh.read().split()[1])
            with open(f"/proc/{pid}/comm", "r", encoding="utf-8") as fh:
                name = fh.read().strip()
        except Exception:
            continue
        rows.append({"pid": int(pid), "name": name,
                     "rss_bytes": resident * pagesize})
    rows.sort(key=lambda r: r["rss_bytes"], reverse=True)
    return rows[:limit]


def disk_usage(path: str = "/") -> dict:
    """shutil.disk_usage for *path* — bytes plus a used percentage."""
    try:
        du = shutil.disk_usage(path)
        return {"path": path, "total_bytes": du.total,
                "used_bytes": du.used, "free_bytes": du.free,
                "used_pct": round(du.used / du.total * 100, 1) if du.total else 0.0}
    except Exception as exc:
        return {"path": path, "error": str(exc)}


def host_resources_detail() -> dict:
    """Payload of the ``host_resources`` tool: everything, one call."""
    snap = take_snapshot()
    mem = snap["mem"]
    gpus = [{
        "index": g.get("index"),
        "name": g.get("name"),
        "mem_used_bytes": (g["mem_used_mib"] * MIB) if g.get("mem_used_mib") is not None else None,
        "mem_total_bytes": (g["mem_total_mib"] * MIB) if g.get("mem_total_mib") is not None else None,
        "util_pct": g.get("util_pct"),
        "temp_c": g.get("temp_c"),
    } for g in snap["gpus"]]
    return {
        "loadavg": {k: snap["load"].get(k) for k in ("load1", "load5", "load15")},
        "cpu_count": snap["cpu_count"],
        "mem": {
            "mem_total_bytes": mem.get("MemTotal"),
            "mem_available_bytes": mem.get("MemAvailable"),
            "mem_free_bytes": mem.get("MemFree"),
        },
        "swap": {
            "swap_total_bytes": mem.get("SwapTotal"),
            "swap_free_bytes": mem.get("SwapFree"),
            "swap_used_bytes": snap["swap_used"],
        },
        "gpus": gpus,
        "gpu_error": snap["gpu_error"],
        "top_memory_processes": top_mem_processes(5),
        "disk": disk_usage("/"),
    }


# ─── hook + tool entry points ────────────────────────────────────────────────

_STATE: dict = {"prev_swap_used": None, "warn_streak": 0}


def host_status_hook(**_kwargs) -> dict | None:
    """``pre_llm_call`` callback: inject the status line into this turn's
    user message. Return ``{"context": line}`` — or None (disabled/failed)."""
    try:
        if not _as_bool(_setting("enabled", True), True):
            return None
        line, _ = build_status_line(take_snapshot(), _STATE)
        return {"context": line} if line else None
    except Exception:
        return None  # fail open: the turn proceeds un-injected


def host_resources_tool(args=None, **_kwargs) -> dict:
    """``host_resources`` tool handler: full detail dict."""
    try:
        return host_resources_detail()
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": str(exc)}
