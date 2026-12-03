"""Tiny eval harness: run declarative cases against the agent, report pass/fail + cost.

Cases file (JSON): a list, or {"cases": [...]}. Every field except "input" is optional:

    {
      "name": "adds numbers",
      "input": "calc 2*(3+4)",                # or "inputs": ["turn 1", "turn 2"] for multi-turn
      "expect_contains": ["14"],              # all must appear in the final answer (case-insensitive)
      "expect_not_contains": ["error"],
      "expect_tools": ["calculator"],         # all of these must have been called
      "forbid_tools": ["read_file"],          # none of these may be called
      "expect_plan_percent": 100,             # plan progress at the end
      "max_steps": 4,                         # loop steps across all inputs
      "max_tokens": 5000                      # total tokens used
    }

Each case runs on a fresh agent with throw-away memory, no session, no trace and no status files,
and with approval-gated tools denied, so evals never touch your real data.

    python agent-framework/run.py --eval agent-framework/evals/sample_evals.json
"""
from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from agent import Agent
from config import Config


def load_cases(path: Path) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError("eval file must contain a non-empty list of cases")
    for i, c in enumerate(cases, 1):
        if not isinstance(c, dict) or not (c.get("input") or c.get("inputs")):
            raise ValueError(f"case {i} needs an 'input' (or 'inputs')")
    return cases


def run_cases(cfg: Config, prompt_text: str, cases: list,
              provider_factory: Optional[Callable] = None) -> dict:
    results = []
    for i, case in enumerate(cases, 1):
        name = case.get("name") or f"case {i}"
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(cfg)
            c.memory.memory_file = str(Path(tmp) / "memory.json")
            c.memory.session_dir = str(Path(tmp) / "sessions")
            c.planning.status_file = ""
            c.metrics.export_every_run = False
            c.logging.trace_file = ""
            agent = Agent(c, prompt_text, provider=provider_factory() if provider_factory else None,
                          approver=lambda n, a: False)
            tools_called: list = []
            agent.on(lambda e: tools_called.append(e["name"]) if e["type"] == "tool_call" else None)
            inputs = case.get("inputs") or [case["input"]]
            answer, error, t0 = "", "", time.perf_counter()
            try:
                for text in inputs:
                    answer = agent.run(text)
            except Exception as e:  # a crashing agent is a failing case, not a crashing eval
                error = f"{type(e).__name__}: {e}"
            seconds = time.perf_counter() - t0
            m = agent.metrics
            tokens = m.input_tokens + m.output_tokens
            failures = []
            if error:
                failures.append(f"raised {error}")
            low = answer.lower()
            for s in case.get("expect_contains", []):
                if str(s).lower() not in low:
                    failures.append(f"answer is missing {s!r}")
            for s in case.get("expect_not_contains", []):
                if str(s).lower() in low:
                    failures.append(f"answer contains forbidden {s!r}")
            for t in case.get("expect_tools", []):
                if t not in tools_called:
                    failures.append(f"tool {t!r} was not called")
            for t in case.get("forbid_tools", []):
                if t in tools_called:
                    failures.append(f"tool {t!r} must not be called")
            if "expect_plan_percent" in case:
                got = (agent.progress() or {}).get("percent", 0)
                if got != case["expect_plan_percent"]:
                    failures.append(f"plan progress is {got}%, expected {case['expect_plan_percent']}%")
            if "max_steps" in case and m.run_steps > case["max_steps"]:
                failures.append(f"used {m.run_steps} steps (max {case['max_steps']})")
            if "max_tokens" in case and tokens > case["max_tokens"]:
                failures.append(f"used {tokens} tokens (max {case['max_tokens']})")
            results.append({
                "name": name, "passed": not failures, "failures": failures, "answer": answer[:300],
                "tools": tools_called, "steps": m.run_steps, "tokens": tokens, "seconds": round(seconds, 3),
            })
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": len(results), "passed": passed, "failed": len(results) - passed,
        "tokens": sum(r["tokens"] for r in results),
        "seconds": round(sum(r["seconds"] for r in results), 3),
        "results": results,
    }


def format_report(report: dict) -> str:
    lines = []
    for r in report["results"]:
        lines.append(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['name']}  "
                     f"({r['steps']} steps, {r['tokens']} tokens, {r['seconds']}s, tools: {', '.join(r['tools']) or '-'})")
        lines += [f"         - {f}" for f in r["failures"]]
    lines.append(f"\n{report['passed']}/{report['total']} passed | {report['tokens']} tokens | {report['seconds']}s")
    return "\n".join(lines)
