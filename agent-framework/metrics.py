"""Run metrics: LLM calls/tokens/latency, tool stats, runs, cost. Export as JSON / JSONL / Prometheus."""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, deque
from pathlib import Path
from typing import Optional


def _pct(sorted_vals: list, p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(p / 100 * len(sorted_vals)) - 1))
    return sorted_vals[idx]


class Metrics:
    def __init__(self, price_input_per_1k: float = 0.0, price_output_per_1k: float = 0.0):
        self.price_in = price_input_per_1k
        self.price_out = price_output_per_1k
        self.started = time.time()
        self.llm_calls = 0
        self.llm_errors = 0
        self.estimated_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latencies: deque = deque(maxlen=1000)
        self.by_label: Counter = Counter()
        self.tools: dict = {}
        self.runs = 0
        self.run_failures = 0
        self.run_steps = 0
        self.run_seconds = 0.0

    # ---- recording ---------------------------------------------------------
    def record_llm(self, label: str, seconds: float, in_tokens: int, out_tokens: int,
                   estimated: bool = False, error: bool = False) -> None:
        self.llm_calls += 1
        self.by_label[label] += 1
        self.latencies.append(seconds)
        self.input_tokens += in_tokens
        self.output_tokens += out_tokens
        if estimated:
            self.estimated_calls += 1
        if error:
            self.llm_errors += 1

    def record_tool(self, name: str, seconds: float, error: bool = False) -> None:
        t = self.tools.setdefault(name, {"calls": 0, "errors": 0, "seconds": 0.0})
        t["calls"] += 1
        t["seconds"] += seconds
        if error:
            t["errors"] += 1

    def record_run(self, seconds: float, steps: int, ok: bool) -> None:
        self.runs += 1
        self.run_steps += steps
        self.run_seconds += seconds
        if not ok:
            self.run_failures += 1

    @property
    def cost_usd(self) -> float:
        return round(self.input_tokens / 1000 * self.price_in + self.output_tokens / 1000 * self.price_out, 6)

    # ---- reporting ---------------------------------------------------------
    def snapshot(self, context: Optional[dict] = None, plan: Optional[dict] = None,
                 memory_items: Optional[int] = None) -> dict:
        lat = sorted(self.latencies)
        tool_calls = sum(t["calls"] for t in self.tools.values())
        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "uptime_s": round(time.time() - self.started, 3),
            "llm": {
                "calls": self.llm_calls,
                "errors": self.llm_errors,
                "calls_with_estimated_tokens": self.estimated_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
                "latency_ms": {
                    "avg": round(1000 * sum(lat) / len(lat), 2) if lat else 0.0,
                    "p50": round(1000 * _pct(lat, 50), 2),
                    "p95": round(1000 * _pct(lat, 95), 2),
                    "max": round(1000 * (lat[-1] if lat else 0.0), 2),
                },
                "by_label": dict(self.by_label),
            },
            "tools": {
                "calls": tool_calls,
                "errors": sum(t["errors"] for t in self.tools.values()),
                "by_name": {
                    n: {"calls": t["calls"], "errors": t["errors"],
                        "avg_ms": round(1000 * t["seconds"] / t["calls"], 2) if t["calls"] else 0.0}
                    for n, t in sorted(self.tools.items())
                },
            },
            "runs": {
                "count": self.runs,
                "failures": self.run_failures,
                "steps_total": self.run_steps,
                "avg_steps": round(self.run_steps / self.runs, 2) if self.runs else 0.0,
                "avg_duration_s": round(self.run_seconds / self.runs, 4) if self.runs else 0.0,
            },
            "cost_usd": self.cost_usd,
            "context": context,
            "plan": plan,
            "memory_items": memory_items,
        }


def format_metrics(s: dict) -> str:
    llm, tools, runs = s["llm"], s["tools"], s["runs"]
    lat = llm["latency_ms"]
    lines = [
        f"LLM    : {llm['calls']} calls ({llm['errors']} errors) | tokens in {llm['input_tokens']} / out {llm['output_tokens']}"
        + (" (some estimated)" if llm["calls_with_estimated_tokens"] else ""),
        f"Latency: avg {lat['avg']}ms  p50 {lat['p50']}ms  p95 {lat['p95']}ms  max {lat['max']}ms",
        f"Tools  : {tools['calls']} calls ({tools['errors']} errors)"
        + "".join(f"\n         - {n}: {v['calls']} calls, {v['errors']} errors, avg {v['avg_ms']}ms" for n, v in tools["by_name"].items()),
        f"Runs   : {runs['count']} ({runs['failures']} failed) | avg {runs['avg_steps']} steps, {runs['avg_duration_s']}s",
        f"Cost   : ${s['cost_usd']}",
    ]
    if s.get("context"):
        c = s["context"]
        lines.append(f"Context: {c['used_tokens']}/{c['budget_tokens']} tokens ({c['percent']}%), summarized {c['summarized_messages']}, dropped {c['dropped_messages']}")
    if s.get("plan"):
        p = s["plan"]
        lines.append(f"Plan   : {p['finished']}/{p['total']} steps ({p['percent']}%)")
    if s.get("memory_items") is not None:
        lines.append(f"Memory : {s['memory_items']} long-term items")
    return "\n".join(lines)


def _label(v: str) -> str:
    return re.sub(r'[^A-Za-z0-9_:.\-]', "_", str(v))


def to_prometheus(s: dict) -> str:
    out: list = []

    def metric(name, kind, help_, samples):
        out.append(f"# HELP {name} {help_}")
        out.append(f"# TYPE {name} {kind}")
        for labels, value in samples:
            lab = "{" + ",".join(f'{k}="{_label(v)}"' for k, v in labels.items()) + "}" if labels else ""
            out.append(f"{name}{lab} {value}")

    llm, tools, runs = s["llm"], s["tools"], s["runs"]
    metric("agentfw_llm_calls_total", "counter", "LLM calls", [({}, llm["calls"])])
    metric("agentfw_llm_errors_total", "counter", "Failed LLM calls", [({}, llm["errors"])])
    metric("agentfw_tokens_total", "counter", "Tokens used", [({"type": "input"}, llm["input_tokens"]), ({"type": "output"}, llm["output_tokens"])])
    metric("agentfw_llm_latency_milliseconds", "gauge", "LLM latency", [({"stat": k}, v) for k, v in llm["latency_ms"].items()])
    metric("agentfw_tool_calls_total", "counter", "Tool calls", [({"tool": n}, v["calls"]) for n, v in tools["by_name"].items()] or [({}, 0)])
    metric("agentfw_tool_errors_total", "counter", "Tool errors", [({"tool": n}, v["errors"]) for n, v in tools["by_name"].items()] or [({}, 0)])
    metric("agentfw_runs_total", "counter", "Agent runs", [({}, runs["count"])])
    metric("agentfw_run_failures_total", "counter", "Failed agent runs", [({}, runs["failures"])])
    metric("agentfw_run_steps_total", "counter", "Loop steps across runs", [({}, runs["steps_total"])])
    metric("agentfw_cost_usd", "counter", "Estimated cost in USD", [({}, s["cost_usd"])])
    if s.get("context"):
        metric("agentfw_context_used_tokens", "gauge", "Tokens currently in the context window", [({}, s["context"]["used_tokens"])])
    if s.get("plan"):
        metric("agentfw_plan_progress_percent", "gauge", "Plan completion", [({}, s["plan"]["percent"])])
    if s.get("memory_items") is not None:
        metric("agentfw_memory_items", "gauge", "Long-term memory entries", [({}, s["memory_items"])])
    return "\n".join(out) + "\n"


def export_snapshot(snapshot: dict, path: Path, fmt: str = "json") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
        return path
    text = to_prometheus(snapshot) if fmt == "prometheus" else json.dumps(snapshot, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path
