# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Per-turn host status line.** A `pre_llm_call` hook injects one compact
  line into every agent turn — `[host] load 7.6 (8 thr) · mem 5.7G free/31G ·
  swap 2.2G · gpu0 1.0G free 0%` — sampled from `/proc/loadavg`,
  `/proc/meminfo` and `nvidia-smi` (5 s cache, 2 s timeout, GPU segments
  omitted when `nvidia-smi` is unavailable).

- **Escalating WARN line.** When `MemAvailable` < 2 GiB, `load1` exceeds the
  CPU thread count, `SwapUsed` grew > 500 MiB since the last turn, or any GPU
  utilization exceeds 90 %, the line gains a `[host][WARN×N]` prefix listing
  the breaches before the normal readout; `N` counts consecutive breaching
  turns and resets on a clean turn. Thresholds are tunable under
  `plugins.entries.host-resources.settings`.

- **`host_resources` tool.** Returns a dict with load averages, CPU count,
  memory and swap totals, per-GPU name / memory used and total / utilization /
  temperature, the top-5 processes by RSS (read from `/proc`), and disk usage
  for `/`.

- Test suite (pytest, faked `/proc` data): exact line formatting, each
  threshold's strict boundary, WARN escalation/reset, cache TTL, and the
  fail-open paths (missing `/proc`, missing `nvidia-smi`, disabled setting).

- Release tooling mirroring `hermes-basalt-status`: semantic-release
  (`.releaserc.json`, branches `["main"]`, `tagFormat "v${version}"`) with
  `commit-analyzer` → `@semantic-release/exec` (`scripts/sync-version.py`) →
  `@semantic-release/git` → `@semantic-release/github`, plus CI and
  release workflows.
