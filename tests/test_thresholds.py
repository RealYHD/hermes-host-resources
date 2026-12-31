"""Threshold logic: MemAvailable < 2 GiB, load1 > cpu_count, SwapUsed growth
> 500 MiB since the last turn, any GPU util > 90 % — plus the escalating
WARN×N line and the per-turn hook return shape."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("host_resources_runtime", ROOT / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)

KIB, MIB, GIB = runtime.KIB, runtime.MIB, runtime.GIB


def snap(load1=1.0, mem_avail_mib=8192, mem_total_mib=32768,
         swap_used_mib=0, gpus=None, cpu_count=8):
    return {
        "load": {"load1": load1, "load5": load1, "load15": load1},
        "mem": {"MemTotal": mem_total_mib * MIB,
                "MemAvailable": mem_avail_mib * MIB,
                "SwapTotal": 8192 * MIB,
                "SwapFree": (8192 - swap_used_mib) * MIB},
        "swap_used": swap_used_mib * MIB,
        "gpus": gpus if gpus is not None else [],
        "gpu_error": None,
        "cpu_count": cpu_count,
        "ts": 0.0,
    }


def gpu(util, index=0, used=1024, total=81920):
    return {"index": index, "name": f"GPU {index}", "mem_used_mib": used,
            "mem_total_mib": total, "util_pct": util, "temp_c": 40}


# ─── one condition at a time ─────────────────────────────────────────────────

def test_no_warnings_on_a_healthy_host():
    assert runtime.evaluate_warnings(snap()) == []


def test_low_memory_warns_below_2_gib():
    assert runtime.evaluate_warnings(snap(mem_avail_mib=2047)) == [
        "mem 2.0G free < 2.0G"
    ]
    assert runtime.evaluate_warnings(snap(mem_avail_mib=2048)) == []  # strict <


def test_high_load_warns_when_load1_exceeds_cpu_count():
    warns = runtime.evaluate_warnings(snap(load1=8.1, cpu_count=8))
    assert warns == ["load 8.1 > 8"]
    assert runtime.evaluate_warnings(snap(load1=8.0, cpu_count=8)) == []  # strict >


def test_swap_growth_warns_over_500_mib_since_last_turn():
    prev = 1000 * MIB
    warns = runtime.evaluate_warnings(snap(swap_used_mib=1501), prev_swap_used=prev)
    assert warns == ["swap +501M"]
    # exactly 500 MiB growth does not warn (strict >)
    assert runtime.evaluate_warnings(snap(swap_used_mib=1500),
                                     prev_swap_used=prev) == []
    # first turn (no baseline yet) never warns about growth
    assert runtime.evaluate_warnings(snap(swap_used_mib=5000)) == []
    # a shrink never warns
    assert runtime.evaluate_warnings(snap(swap_used_mib=500),
                                     prev_swap_used=prev) == []


def test_gpu_util_warns_over_90_percent():
    warns = runtime.evaluate_warnings(snap(gpus=[gpu(91)]))
    assert warns == ["gpu0 util 91%"]
    assert runtime.evaluate_warnings(snap(gpus=[gpu(90)])) == []      # strict >
    # N/A utilization never warns
    assert runtime.evaluate_warnings(snap(gpus=[gpu(None)])) == []
    # any GPU of many breaching is enough
    warns = runtime.evaluate_warnings(snap(gpus=[gpu(0, 0), gpu(95, 1)]))
    assert warns == ["gpu1 util 95%"]


def test_all_conditions_report_together():
    warns = runtime.evaluate_warnings(
        snap(load1=9.0, mem_avail_mib=1024, swap_used_mib=4000,
             gpus=[gpu(99)], cpu_count=8),
        prev_swap_used=3000 * MIB)
    assert warns == ["mem 1.0G free < 2.0G", "load 9.0 > 8",
                     "swap +1000M", "gpu0 util 99%"]


# ─── configurable thresholds ─────────────────────────────────────────────────

def _fake_settings(values):
    def fake(key, default):
        return values[key] if key in values else default
    return fake


def test_load_multiplier_is_configurable(monkeypatch):
    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"warn_load_multiplier": 2.0}))
    # 17 > 8 * 2.0 = 16 → warns; 15 does not
    assert runtime.evaluate_warnings(snap(load1=17.0, cpu_count=8)) == [
        "load 17.0 > 16"
    ]
    assert runtime.evaluate_warnings(snap(load1=15.0, cpu_count=8)) == []


def test_mem_and_gpu_thresholds_are_configurable(monkeypatch):
    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"warn_mem_mib": 4096, "warn_gpu_util": 50}))
    assert runtime.evaluate_warnings(snap(mem_avail_mib=3000)) == [
        "mem 2.9G free < 4.0G"
    ]
    assert runtime.evaluate_warnings(snap(gpus=[gpu(51)])) == ["gpu0 util 51%"]
    assert runtime.evaluate_warnings(snap(gpus=[gpu(49)])) == []


def test_bad_settings_fall_back_to_defaults(monkeypatch):
    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"warn_mem_mib": "abc",
                                        "warn_swap_growth_mib": None,
                                        "warn_gpu_util": [],
                                        "warn_load_multiplier": "x"}))
    # defaults: mem 2 GiB, swap 500 MiB, gpu 90 %, load multiplier 1.0
    assert runtime.evaluate_warnings(snap(mem_avail_mib=2047)) == [
        "mem 2.0G free < 2.0G"
    ]
    assert runtime.evaluate_warnings(snap(mem_avail_mib=2048)) == []
    assert runtime.evaluate_warnings(snap(load1=8.1, cpu_count=8)) == [
        "load 8.1 > 8"
    ]
    assert runtime.evaluate_warnings(snap(gpus=[gpu(91)])) == ["gpu0 util 91%"]
    prev = 1000 * MIB
    assert runtime.evaluate_warnings(snap(swap_used_mib=1501), prev) == [
        "swap +501M"
    ]


def test_each_threshold_can_be_disabled_independently(monkeypatch):
    # everything breaching at once...
    bad = snap(load1=9.0, mem_avail_mib=1024, swap_used_mib=4000,
               gpus=[gpu(99)], cpu_count=8)
    prev = 3000 * MIB
    assert len(runtime.evaluate_warnings(bad, prev)) == 4

    # ...and each off in turn removes only its own warning
    for key, expected in [
        ("warn_mem_enabled", ["load 9.0 > 8", "swap +1000M", "gpu0 util 99%"]),
        ("warn_load_enabled", ["mem 1.0G free < 2.0G", "swap +1000M",
                               "gpu0 util 99%"]),
        ("warn_swap_enabled", ["mem 1.0G free < 2.0G", "load 9.0 > 8",
                               "gpu0 util 99%"]),
        ("warn_gpu_enabled", ["mem 1.0G free < 2.0G", "load 9.0 > 8",
                              "swap +1000M"]),
    ]:
        monkeypatch.setattr(runtime, "_setting", _fake_settings({key: False}))
        assert runtime.evaluate_warnings(bad, prev) == expected, key

    # a bogus truthy value still disables nothing by accident: only real
    # booleans/strings flip it (fail-open to on)
    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"warn_gpu_enabled": "nonsense"}))
    assert runtime.evaluate_warnings(bad, prev) == [
        "mem 1.0G free < 2.0G", "load 9.0 > 8", "swap +1000M",
        "gpu0 util 99%"]


# ─── per-metric show toggles (independent of warn_*_enabled) ─────────────────

def test_show_toggles_hide_segments_from_line(monkeypatch):
    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"show_gpu_segments": False}))
    line = runtime.format_status_line(snap(gpus=[gpu(50)]))
    assert "gpu" not in line
    assert line.startswith("[host] load ")

    monkeypatch.setattr(runtime, "_setting",
                        _fake_settings({"show_mem_segments": False,
                                        "show_swap_segments": False}))
    line = runtime.format_status_line(snap())
    assert "mem" not in line and "swap" not in line

    # all four hidden with no breach → nothing injected at all
    monkeypatch.setattr(runtime, "_setting", _fake_settings({
        "show_load_segments": False, "show_mem_segments": False,
        "show_swap_segments": False, "show_gpu_segments": False}))
    line, warns = runtime.build_status_line(snap())
    assert line is None and warns == []


def test_warn_fires_even_when_segment_hidden(monkeypatch):
    # GPU pinned-high case: never warn, never show the figures
    monkeypatch.setattr(runtime, "_setting", _fake_settings({
        "warn_gpu_enabled": False, "show_gpu_segments": False}))
    line, warns = runtime.build_status_line(snap(gpus=[gpu(99)]))
    assert warns == []
    assert "gpu" not in line

    # warning on, segment hidden: breach still escalates, line carries only warns
    monkeypatch.setattr(runtime, "_setting", _fake_settings({
        "show_gpu_segments": False}))
    line, warns = runtime.build_status_line(snap(gpus=[gpu(99)]))
    assert warns == ["gpu0 util 99%"]
    assert line.startswith("[host][WARN×1] gpu0 util 99%")


# ─── the escalating WARN line ────────────────────────────────────────────────

def test_build_line_normal_when_healthy():
    state = {}
    line, warns = runtime.build_status_line(snap(load1=7.6, cpu_count=8), state)
    assert line.startswith("[host] load 7.6 (8 thr) · ")
    assert "WARN" not in line
    assert warns == []
    assert state["warn_streak"] == 0


def test_build_line_warn_augments_and_escalates():
    state = {}
    bad = snap(load1=9.0, cpu_count=8, mem_avail_mib=1024)
    line1, warns1 = runtime.build_status_line(bad, state)
    assert line1.startswith("[host][WARN×1] ")
    assert "mem 1.0G free < 2.0G" in line1
    assert "load 9.0 > 8" in line1
    # the normal readout is still present after the warnings
    assert " · load 9.0 (8 thr) · " in line1
    assert len(warns1) == 2

    line2, _ = runtime.build_status_line(bad, state)     # still breaching
    assert line2.startswith("[host][WARN×2] ")

    line3, _ = runtime.build_status_line(snap(load1=1.0, cpu_count=8), state)
    assert line3.startswith("[host] load ")
    assert state["warn_streak"] == 0                      # streak resets

    line4, _ = runtime.build_status_line(bad, state)
    assert line4.startswith("[host][WARN×1] ")            # escalation restarts


def test_build_line_tracks_swap_growth_across_turns():
    state = {}
    runtime.build_status_line(snap(swap_used_mib=1000), state)
    assert state["prev_swap_used"] == 1000 * MIB
    line, warns = runtime.build_status_line(snap(swap_used_mib=1600), state)
    assert warns == ["swap +600M"]
    assert line.startswith("[host][WARN×1] swap +600M · ")


# ─── the hook's return shape ─────────────────────────────────────────────────

def test_hook_returns_context_dict(monkeypatch):
    monkeypatch.setattr(runtime, "take_snapshot", lambda **kw: snap(load1=7.6, cpu_count=8))
    out = runtime.host_status_hook(session_id="s", user_message="hi")
    assert isinstance(out, dict)
    assert out["context"].startswith("[host] load 7.6 (8 thr) · ")


def test_hook_fails_open_when_sampling_explodes(monkeypatch):
    def boom(**kw):
        raise RuntimeError("no /proc today")
    monkeypatch.setattr(runtime, "take_snapshot", boom)
    assert runtime.host_status_hook() is None


def test_hook_respects_disabled_setting(monkeypatch):
    monkeypatch.setattr(runtime, "_setting",
                        lambda key, default: False if key == "enabled" else default)
    monkeypatch.setattr(runtime, "take_snapshot", lambda **kw: (_ for _ in ()).throw(
        AssertionError("must not sample when disabled")))
    assert runtime.host_status_hook() is None


def test_nvidia_smi_missing_degrades(monkeypatch):
    """A FileNotFoundError from nvidia-smi becomes ([], reason), never a raise."""
    monkeypatch.setattr(runtime.subprocess, "run",
                        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError()))
    runtime._GPU_CACHE.update({"ts": 0.0, "gpus": [], "error": None})
    gpus, error = runtime.read_gpus(now=100.0, ttl=0.0)
    assert gpus == []
    assert error == "nvidia-smi not found"
    # and the line still formats without GPU segments
    snap_no_gpu = snap()
    snap_no_gpu["gpus"] = gpus
    assert "gpu" not in runtime.format_status_line(snap_no_gpu)


def test_gpu_results_are_cached_within_ttl(monkeypatch):
    calls = {"n": 0}

    def fake_run(*a, **kw):
        calls["n"] += 1
        class P:
            returncode = 0
            stdout = "0, Fake, 0, 1024, 0, 30\n"
            stderr = ""
        return P()

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    runtime._GPU_CACHE.update({"ts": 0.0, "gpus": [], "error": None})
    first, _ = runtime.read_gpus(now=10.0, ttl=5.0)
    second, _ = runtime.read_gpus(now=12.0, ttl=5.0)   # inside TTL: cached
    third, _ = runtime.read_gpus(now=16.0, ttl=5.0)    # past TTL: refetched
    assert calls["n"] == 2
    assert first == second == third


# ─── plugin surface ──────────────────────────────────────────────────────────

def test_register_wires_hook_and_tool():
    spec_i = importlib.util.spec_from_file_location(
        "host_resources_init", ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec_i)
    spec_i.loader.exec_module(mod)

    class FakeCtx:
        def __init__(self):
            self.hooks, self.tools = [], []

        def register_hook(self, name, cb):
            self.hooks.append((name, cb))

        def register_tool(self, **kw):
            self.tools.append(kw)

    ctx = FakeCtx()
    mod.register(ctx)
    assert [h for h, _ in ctx.hooks] == ["pre_llm_call"]
    assert ctx.hooks[0][1] is mod.runtime.host_status_hook
    assert [t["name"] for t in ctx.tools] == ["host_resources"]
    assert ctx.tools[0]["toolset"] == "host"
    assert ctx.tools[0]["handler"] is mod.runtime.host_resources_tool


def test_host_resources_tool_returns_expected_keys(monkeypatch):
    monkeypatch.setattr(runtime, "take_snapshot", lambda **kw: snap())
    monkeypatch.setattr(runtime, "top_mem_processes", lambda n=5: [
        {"pid": 1, "name": "init", "rss_bytes": 1024}])
    monkeypatch.setattr(runtime, "disk_usage", lambda p="/": {
        "path": "/", "total_bytes": 100, "used_bytes": 40,
        "free_bytes": 60, "used_pct": 40.0})
    out = runtime.host_resources_tool()
    assert set(out) == {"loadavg", "cpu_count", "mem", "swap", "gpus",
                        "gpu_error", "top_memory_processes", "disk"}
    assert out["cpu_count"] == 8
    assert out["loadavg"]["load1"] == 1.0
    assert out["mem"]["mem_available_bytes"] == 8192 * MIB
    assert out["swap"]["swap_used_bytes"] == 0
    assert out["top_memory_processes"][0]["pid"] == 1
    assert out["disk"]["path"] == "/"
