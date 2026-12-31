"""Line-formatting tests: faked /proc data through the pure parsers and the
formatter. Pins the exact one-line shape:

    [host] load 7.6 (8 thr) · mem 5.7G free/31G · swap 2.2G · gpu0 1.0G free 0%
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("host_resources_runtime", ROOT / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)

KIB, MIB, GIB = runtime.KIB, runtime.MIB, runtime.GIB

FAKE_LOADAVG = "7.60 5.10 3.20 4/512 99999\n"
FAKE_MEMINFO = (
    "MemTotal:       32768000 kB\n"
    "MemFree:         5000000 kB\n"
    "MemAvailable:    5976576 kB\n"      # 5.7 GiB
    "SwapTotal:     10485760 kB\n"       # 10 GiB
    "SwapFree:       8257536 kB\n"       # used = 2228224 kB ≈ 2.125 GiB
)
FAKE_SMI = (
    "0, NVIDIA H100 80GB HBM3, 80896, 81920, 0, 40\n"   # 1024 MiB used → 1.0G free-ish
    "1, NVIDIA H100 80GB HBM3, 79872, 81920, 0, 41\n"   # 2048 MiB used → 2.0G free
)


def make_snap(cpu_count=8):
    """Snapshot the way take_snapshot() shapes it, from the fakes above."""
    mem = runtime.parse_meminfo(FAKE_MEMINFO)
    return {
        "load": runtime.parse_loadavg(FAKE_LOADAVG),
        "mem": mem,
        "swap_used": runtime.swap_used(mem),
        "gpus": runtime.parse_nvidia_smi(FAKE_SMI),
        "gpu_error": None,
        "cpu_count": cpu_count,
        "ts": 0.0,
    }


# ─── parsers ─────────────────────────────────────────────────────────────────

def test_parse_loadavg():
    out = runtime.parse_loadavg(FAKE_LOADAVG)
    assert out["load1"] == 7.6
    assert out["load5"] == 5.1
    assert out["load15"] == 3.2
    assert out["runnable"] == 4
    assert out["threads"] == 512
    assert out["pid"] == 99999


def test_parse_loadavg_garbage_is_all_none():
    assert set(runtime.parse_loadavg("not numbers").values()) == {None}
    assert runtime.parse_loadavg("")["load1"] is None


def test_parse_meminfo_converts_kb_to_bytes():
    mem = runtime.parse_meminfo(FAKE_MEMINFO)
    assert mem["MemAvailable"] == 5976576 * KIB
    assert mem["SwapTotal"] == 10485760 * KIB
    assert mem["SwapFree"] == 8257536 * KIB


def test_swap_used():
    mem = runtime.parse_meminfo(FAKE_MEMINFO)
    assert runtime.swap_used(mem) == (10485760 - 8257536) * KIB
    assert runtime.swap_used({}) is None


def test_parse_nvidia_smi():
    gpus = runtime.parse_nvidia_smi(FAKE_SMI)
    assert len(gpus) == 2
    assert gpus[0]["index"] == 0
    assert gpus[0]["name"] == "NVIDIA H100 80GB HBM3"
    assert gpus[0]["mem_total_mib"] == 81920
    assert gpus[0]["util_pct"] == 0
    assert gpus[1]["temp_c"] == 41
    assert runtime.parse_nvidia_smi("") == []


# ─── number formatting ───────────────────────────────────────────────────────

@pytest.mark.parametrize("nbytes,expected", [
    (int(5.7 * GIB), "5.7G"),   # one decimal below 10 GiB
    (int(31 * GIB), "31G"),     # whole number above
    (int(1 * GIB), "1.0G"),
    (int(2.125 * GIB), "2.1G"),
    (int(0.5 * GIB), "0.5G"),
])
def test_gfmt(nbytes, expected):
    assert runtime._gfmt(nbytes) == expected


# ─── the line ────────────────────────────────────────────────────────────────

def test_status_line_full_shape_with_gpus():
    line = runtime.format_status_line(make_snap())
    assert line == (
        "[host] load 7.6 (8 thr) · mem 5.7G free/31G · swap 2.1G · "
        "gpu0 1.0G free 0% · gpu1 2.0G free 0%"
    )


def test_status_line_drops_gpu_segments_when_missing():
    snap = make_snap()
    snap["gpus"] = []
    line = runtime.format_status_line(snap)
    assert "gpu" not in line
    assert line.startswith("[host] load 7.6 (8 thr) · mem ")


def test_status_line_swap_none_without_swap():
    snap = make_snap()
    snap["mem"]["SwapTotal"] = 0
    snap["mem"]["SwapFree"] = 0
    snap["swap_used"] = 0
    assert "swap none" in runtime.format_status_line(snap)


def test_status_line_missing_mem_degrades_to_n_a():
    snap = make_snap()
    snap["load"] = runtime.parse_loadavg("")          # unreadable /proc/loadavg
    snap["mem"] = {}                                  # unreadable /proc/meminfo
    snap["swap_used"] = None
    snap["gpus"] = []
    line = runtime.format_status_line(snap)
    assert line == "[host] load n/a · mem n/a · swap n/a"


def test_status_line_zero_gpu_memory_shows_zero_free():
    snap = make_snap()
    snap["gpus"] = [{"index": 0, "name": "gpu", "mem_used_mib": 0,
                     "mem_total_mib": 0, "util_pct": 0, "temp_c": 30}]
    assert "gpu0 0.0G free 0%" in runtime.format_status_line(snap)


def test_reader_functions_accept_fake_proc_paths(tmp_path):
    """read_loadavg/read_meminfo read whatever path they are given."""
    la = tmp_path / "loadavg"
    la.write_text(FAKE_LOADAVG)
    mi = tmp_path / "meminfo"
    mi.write_text(FAKE_MEMINFO)
    assert runtime.read_loadavg(str(la))["load1"] == 7.6
    assert runtime.read_meminfo(str(mi))["MemTotal"] == 32768000 * KIB
    # a missing file degrades, never raises
    assert runtime.read_loadavg(str(tmp_path / "nope"))["load1"] is None
    assert runtime.read_meminfo(str(tmp_path / "nope")) == {}
