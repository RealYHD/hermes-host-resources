# Host Resources

A Hermes plugin that keeps the agent honest about the machine it runs on:

- **One compact status line, every turn** — injected into the user message via
  the `pre_llm_call` hook:

  ```
  [host] load 7.6 (8 thr) · mem 5.7G free/31G · swap 2.2G · gpu0 1.0G free 0% · gpu1 2.0G free 0%
  ```

- **Escalating WARN line when a threshold breaches**:

  ```
  [host][WARN×2] mem 1.8G free < 2.0G · load 9.1 > 8 · load 7.6 (8 thr) · mem 1.8G free/31G · swap 2.4G · gpu0 0.2G free 95%
  ```

- **`host_resources` tool** — the full detail dict on demand: load averages,
  CPU count, memory and swap, per-GPU name / memory / utilization /
  temperature, the top-5 memory-consuming processes, and disk usage for `/`.

Observation only: nothing here ever changes host state, and every path fails
open — an unreadable `/proc`, a missing `nvidia-smi`, or a raised exception
never affects the turn. With the plugin disabled the agent behaves exactly as
before.

## How it works

| Piece | Mechanism |
|---|---|
| Per-turn injection | `ctx.register_hook("pre_llm_call", …)` — fires **once per user turn** (`agent/turn_context.py`); a non-empty string or `{"context": …}` return is appended to that turn's **user message** (never the system prompt, so the prompt cache stays intact). |
| Detail tool | `ctx.register_tool(name="host_resources", toolset="host", …)` |
| Data sources | `/proc/loadavg`, `/proc/meminfo`, `/proc/<pid>/statm` + `comm`, `shutil.disk_usage("/")`, and `nvidia-smi` (optional). |

GPU reads are cached for **5 s** (both the hook and the tool hit the same
cache) with a **2 s** timeout. When `nvidia-smi` is missing or fails, the line
simply omits GPU segments and the tool reports `gpu_error` — it never raises.

### Line format

```
[host] load <load1> (<cpu_count> thr) · mem <MemAvailable> free/<MemTotal> · swap <SwapUsed> · gpu<i> <mem free> free <util>%
```

- `(N thr)` is the CPU hardware-thread count — the denominator of the load
  threshold, so the reader can judge `load 7.6 (8 thr)` at a glance.
- The **swap segment is swap used** (`SwapTotal − SwapFree`) — the exact
  quantity the growth warning monitors.
- Sizes: one decimal below 10 GiB (`5.7G`), whole GiB above (`31G`); growth
  deltas under 1 GiB are shown in MiB (`swap +600M`).
- Missing `/proc` data renders as `n/a`, never as a fabricated `0`.

### WARN thresholds

| Condition | Breach (default) |
|---|---|
| Memory | `MemAvailable` < `warn_mem_mib` (2048) |
| Load | `load1` > CPU thread count × `warn_load_multiplier` (1.0) |
| Swap growth | `SwapUsed` grew > `warn_swap_growth_mib` (500) since the previous turn |
| GPU | any GPU utilization > `warn_gpu_util` (90) % |

On a breach the line is **augmented**, not replaced: `[host][WARN×N] <breaches> · <normal line>`.
`N` is the number of consecutive breaching turns (escalation); it resets to 1
on the first breach after a clean turn. Growth needs a baseline, so the first
turn of a session never warns about swap.

All thresholds are tunable per install; bad values fall back to the defaults:

```bash
hermes config set plugins.entries.host-resources.settings.enabled true
hermes config set plugins.entries.host-resources.settings.warn_mem_mib 2048
hermes config set plugins.entries.host-resources.settings.warn_load_multiplier 1.0
hermes config set plugins.entries.host-resources.settings.warn_swap_growth_mib 500
hermes config set plugins.entries.host-resources.settings.warn_gpu_util 90
```

Each warning can also be switched off on its own, keeping the others active —
handy when a metric is pinned by design (e.g. a GPU that runs hot all day):

```bash
hermes config set plugins.entries.host-resources.settings.warn_gpu_enabled false
hermes config set plugins.entries.host-resources.settings.warn_mem_enabled true
hermes config set plugins.entries.host-resources.settings.warn_load_enabled true
hermes config set plugins.entries.host-resources.settings.warn_swap_enabled true
```

Independently of the warnings, each metric's segment can be hidden from the
per-turn line entirely (`show_load_segments`, `show_mem_segments`,
`show_swap_segments`, `show_gpu_segments`, default true). Hiding a segment
never silences its warning, and hiding all four injects nothing at all:

```bash
hermes config set plugins.entries.host-resources.settings.show_gpu_segments false
hermes config set plugins.entries.host-resources.settings.show_load_segments false
```

## Install

```bash
hermes plugins install <owner>/<repo>
hermes plugins enable host-resources
```

> The repo slug is a distribution label; the plugin **ID** is always
> `host-resources` (install directory, config key `plugins.entries.host-resources`
> and tool name all derive from the ID, not the repo name).

## Tool: `host_resources`

Returns a dict:

```json
{
  "loadavg": {"load1": 0.47, "load5": 1.46, "load15": 2.2},
  "cpu_count": 8,
  "mem": {"mem_total_bytes": 33595711488, "mem_available_bytes": 5678243840, "mem_free_bytes": 1345826816},
  "swap": {"swap_total_bytes": 34217127936, "swap_free_bytes": 30491586560, "swap_used_bytes": 3725541376},
  "gpus": [{"index": 0, "name": "…", "mem_used_bytes": 15629025280, "mem_total_bytes": 17103323136, "util_pct": 0, "temp_c": null}],
  "gpu_error": null,
  "top_memory_processes": [{"pid": 876320, "name": "basalt", "rss_bytes": 22374764544}],
  "disk": {"path": "/", "total_bytes": 972285538304, "used_bytes": 630996578304, "free_bytes": 291824066560, "used_pct": 64.9}
}
```

A null field means the host did not report it (e.g. `temp_c` on consumer
drivers) — missing is never rendered as `0`.

## Development

```bash
python3 -m pytest -q          # 38 tests: line formatting + thresholds, faked /proc data
hermes plugins validate .     # manifest, capability probe, declared-vs-registered
```

Repository conventions (mirroring `hermes-basalt-status`):

- **Branches:** GitFlow — `develop` is the working branch; releases cut from
  `main` (`.releaserc.json` `branches: ["main"]`, `tagFormat: "v${version}"`).
- **Commits:** Conventional (`feat:`, `fix:`, `chore:`) — semantic-release
  derives the version from them.
- **Release:** pushing to `main` triggers `.github/workflows/release.yml` →
  `npm ci` → `npx semantic-release`: `commit-analyzer` computes the version,
  `@semantic-release/exec` runs `python3 scripts/sync-version.py <version>`
  to update `plugin.yaml`, `@semantic-release/git` commits the version files,
  `@semantic-release/github` tags and publishes the release. The job is
  guarded to this repository's own fork. `docs:`/`chore:`/`ci:` commits never
  cut a release.
- `package.json` / `package-lock.json` exist solely to pin the release tooling;
  the plugin itself is plain Python with no runtime dependencies.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## Caveats

- `load1` is the kernel's 1-minute average; the thread count is a static
  hardware-thread count, not runnable threads (that number sits in
  `/proc/loadavg`'s `3/123` field and is available via the tool).
- GPU temperature depends on the driver exposing `temperature.gpu`; `null`
  means "not reported", not "cold".
- Swap growth is measured against the previous **plugin turn** — a swap spike
  between turns is attributed to the turn where it is first observed.
- The injected line is persisted with the turn (as `api_content`), so resumed
  sessions and compaction see exactly what the model saw. Append-every-turn
  is the settled design: latest-turn-only (ephemeral) injection was evaluated
  and rejected — Hermes has no post-turn hook to strip prior lines without a
  core patch, and ~50 tokens/turn is negligible against a 524K window.

## License

[Apache-2.0](LICENSE)
