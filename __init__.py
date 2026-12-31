"""host-resources — per-turn host compute status for Hermes.

Registers exactly two things:

- a ``pre_llm_call`` hook that injects one compact host status line
  (``[host] load 7.6 (8 thr) · mem 5.7G free/31G · …``) into every agent
  turn — escalating to a ``[WARN×N]`` line when a threshold breaches;
- the ``host_resources`` tool, returning the full detail dict.

Every path fails open: an unreadable /proc, a missing ``nvidia-smi``, or a
raised exception must never affect the turn — with this plugin disabled the
agent behaves exactly as before.
"""

from __future__ import annotations

try:  # loaded as part of the plugin package
    from . import runtime
except ImportError:  # loaded as a loose module
    import runtime  # type: ignore[no-redef]


def register(ctx):
    try:
        ctx.register_hook("pre_llm_call", runtime.host_status_hook)
    except Exception:
        pass  # fail open: no injection, the turn still runs

    try:
        ctx.register_tool(
            name="host_resources",
            toolset="host",
            schema={
                "name": "host_resources",
                "description": (
                    "Live host compute status: CPU load average and core "
                    "count, memory and swap totals, per-GPU name / memory "
                    "used and total / utilization / temperature, the top 5 "
                    "memory-consuming processes, and disk usage for /."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
            handler=runtime.host_resources_tool,
            description="Live host compute status (load, mem, swap, GPU, top procs, disk).",
        )
    except Exception:
        pass  # fail open: the tool simply won't exist
