"""Run python3.11 examples/monitoring/dashboard/build.py to refresh grafana-dashboard.json.

Edit the PromQL and row layout here, panel styles in panels.py and the header and
section labels in branding.py. Keep existing panel IDs when adding or moving a chart.
"""

import argparse
import json
from pathlib import Path

from branding import lifetime, masthead, section
from panels import AMBER, CYAN, LIME, SOURCE, chart, gpu_chart, gpu_load, layout, stat

OUTPUT = Path(__file__).resolve().parents[1] / "grafana-dashboard.json"
SELECTOR = '{job="$job",instance="$instance"}'


def metric(name):
    return f"capy_flash_{name}{SELECTOR}"


def rate(name):
    return f"rate({metric(name + '_total')}[$__rate_interval])"


def variables():
    def labels(name, query):
        return dict(
            type="query",
            name=name,
            label=name.title(),
            datasource=SOURCE,
            query=query,
            refresh=1,
            sort=1,
            options=[],
            current={},
        )

    return [
        dict(type="datasource", name="source", label="Source", query="prometheus", current={}, options=[], refresh=1),
        labels("job", "label_values(capy_flash_engine_loaded, job)"),
        labels("instance", 'label_values(capy_flash_engine_loaded{job="$job"}, instance)'),
    ]


def overview():
    # Keep an unreachable target distinct from an unloaded model.
    state = metric("engine_loaded") + f" or ((up{SELECTOR} == 0) - 1)"
    engine = stat(
        "ENGINE",
        state,
        states={
            "-1": dict(text="Offline", color="red"),
            "0": dict(text="Inactive", color="orange"),
            "1": dict(text="Loaded", color="green"),
        },
    )
    hits = rate("prefix_cache_hit_tokens")
    # Filter out idle windows instead of reporting a false 0% hit rate.
    reuse = f"{hits} / (({hits} + {rate('prefill_tokens')}) > 0)"
    return [
        (2, 5, engine),
        (3, 4, stat("RUNNING", metric("requests_running"), color="blue")),
        (4, 5, stat("QUEUED", metric("requests_waiting"), alert="orange")),
        (5, 5, stat("KV CACHE", metric("kv_cache_usage_ratio"), unit="percentunit", color="purple")),
        (
            6,
            5,
            stat(
                "REUSE",
                reuse,
                unit="percentunit",
                description="Reused tokens divided by all prompt tokens in the rate window. Empty when idle.",
            ),
        ),
    ]


def token_flow():
    decode = chart(
        "Decode",
        "suffix: tok/s",
        [("Committed", rate("decode_tokens"), CYAN)],
        decimals=1,
        fill=28,
        description="Committed decode tokens per second, including warmup.",
    )
    prefill = chart(
        "Prefill",
        "suffix: tok/s",
        [("Computed", rate("prefill_tokens"), AMBER), ("Reused", rate("prefix_cache_hit_tokens"), LIME)],
        description="Prompt tokens computed and served from cache per second.",
    )
    return [
        (7, 4, section(1, "TOKEN FLOW", "TOKENS / SEC", "How much prefill did the prefix cache save?")),
        (8, 10, decode),
        (9, 10, prefill),
    ]


def machine():
    load = metric("gpu_utilization_ratio")
    return [
        (10, 4, section(2, "THE MACHINE", "CUDA DEVICES", "How does power change with GPU load?")),
        (11, 10, gpu_chart("GPU utilization", load, "percentunit", decimals=1)),
        (12, 10, gpu_chart("Device memory", metric("gpu_memory_used_bytes"), "bytes", decimals=1, minimum=None)),
    ], [
        (15, 4, gpu_load(load)),
        (13, 10, gpu_chart("Board power", metric("gpu_power_watts"), "watt")),
        (14, 10, gpu_chart("Temperature", metric("gpu_temperature_celsius"), "celsius", minimum=None)),
    ]


def requests():
    queue = chart(
        "Request queue",
        "short",
        [("Running", metric("requests_running"), CYAN), ("Queued", metric("requests_waiting"), AMBER)],
        steps=True,
    )
    misses = chart(
        "Decode expert misses",
        "suffix: experts/s",
        [("CPU", rate("decode_cpu_experts"), AMBER), ("GPU", rate("decode_gpu_experts"), CYAN)],
        decimals=1,
        description="Only available on models reporting expert cache activity.",
    )
    return [
        (16, 4, section(3, "REQUESTS", "ADMISSION", "When did requests queue? Where did expert misses run?")),
        (17, 10, queue),
        (18, 10, misses),
    ]


def totals():
    return [
        (19, 4, lifetime()),
        (20, 7, stat("COMPLETED", metric("requests_completed_total"))),
        (21, 6, stat("FAILED", metric("requests_failed_total"), alert="red")),
        (22, 7, stat("REJECTED", metric("requests_rejected_total"), alert="orange")),
    ]


def dashboard():
    # Each row has a height and a list of (stable panel ID, width, panel).
    devices, power = machine()
    panels = layout(
        [
            (6, [(1, 24, masthead())]),
            (3, overview()),
            (7, token_flow()),
            (7, devices),
            (7, power),
            (7, requests()),
            (3, totals()),
        ]
    )
    return dict(
        uid="capy-flash",
        title="capy-flash · Inference monitor",
        description="Live serving metrics for one capy-flash instance.",
        schemaVersion=39,
        version=1,
        tags=["capy-flash", "inference"],
        timezone="browser",
        refresh="10s",
        time={"from": "now-15m", "to": "now"},
        timepicker=dict(refresh_intervals=["5s", "10s", "30s", "1m", "5m"]),
        graphTooltip=1,
        templating=dict(list=variables()),
        panels=panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the checked-in JSON needs rebuilding.")
    args = parser.parse_args()
    content = json.dumps(dashboard(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != content:
            raise SystemExit("Dashboard is out of date. Run python3.11 examples/monitoring/dashboard/build.py")
    else:
        OUTPUT.write_text(content, encoding="utf-8")
