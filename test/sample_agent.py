"""Sample agent: a hands-on tour of everything in /agent-framework.

Run from /workspaces/AI:

    python test/sample_agent.py                   # offline demo, no API key needed
    python test/sample_agent.py --ask-approval    # you answer y/n when the agent wants to read a file
    python test/sample_agent.py --live            # same agent, but YOUR LLM (set it in test/sample.config) decides
    python test/sample_agent.py --monitor         # slowed down, with a live dashboard at http://127.0.0.1:8765/

In the offline demo a scripted stand-in for the LLM (DemoLLM) replays a fixed list of replies, so every
tool gets exercised deterministically. Everything around it is the real framework: the agent loop,
planner, memory, safety checks, metrics, events. With --live nothing is scripted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent-framework"))  # make the framework importable

from agent import Agent                      # noqa: E402  the agent loop
from config import ConfigError, load_config  # noqa: E402  reads the .config file
from llm import LLMProvider, LLMResponse     # noqa: E402  base class for model backends
from metrics import format_metrics           # noqa: E402
from monitor import Monitor                  # noqa: E402  live dashboard, health, alerts

CONFIG = HERE / "sample.config"


# --------------------------------------------------------------------------------------------
# 1. A stand-in "LLM". A real model decides what to call; this one replays a script.
#    Tools are called by replying with JSON: {"tool": "<name>", "args": {...}}
# --------------------------------------------------------------------------------------------
def call(name: str, **args) -> str:
    return json.dumps({"tool": name, "args": args})


TASK = "Prepare a short project status brief from the workspace notes."

SCRIPT = [
    # think - private scratchpad
    call("think", thought="Multi-step job: plan first, gather facts, do the maths, save key facts to memory."),
    # planning - creates the checklist + progress bar
    call("plan_create", goal="Prepare a project status brief", steps=[
        "Check the current time", "See what files the workspace has", "Read the project notes",
        "Work out the total budget", "Count the words in the draft",
        "Save key facts to long-term memory", "Write the final brief"]),
    call("plan_update", id=1, status="in_progress"),
    call("current_time"),                                                  # built-in tool
    call("plan_update", id=1, status="done", note="timestamped"),
    call("plan_update", id=2, status="in_progress"),
    call("list_files", path="."),                                          # built-in tool (sandboxed to workspace)
    call("plan_update", id=2, status="done"),
    call("plan_update", id=3, status="in_progress"),
    call("read_file", path="notes.txt"),                                   # built-in tool; needs approval (see config)
    call("plan_update", id=3, status="done", note="notes read"),
    call("plan_update", id=4, status="in_progress"),
    call("calculator", expression="1200 + 1200*0.15 + 80"),                # built-in tool (safe maths)
    call("plan_add", title="Double-check the budget arithmetic", after=4),  # plan changes mid-flight (gets id 8)
    call("calculator", expression="round(1200*1.15 + 80)"),
    call("plan_update", id=8, status="done"),
    call("plan_update", id=4, status="done", note="total 1460"),
    call("plan_update", id=5, status="in_progress"),
    call("word_count", text="Project Atlas is on track. Total budget is 1460 USD. Deadline is Friday."),  # custom tool
    call("plan_update", id=5, status="done"),
    call("plan_update", id=6, status="in_progress"),
    call("remember", text="User prefers jasmine tea", tags="preferences"),  # long-term memory: save
    call("remember", text="Status briefs are due every Friday", tags="schedule"),
    call("recall", query="tea"),                                           # long-term memory: search
    call("forget", id=2),                                                  # long-term memory: delete
    call("plan_update", id=6, status="done"),
    call("plan_update", id=7, status="in_progress"),
    call("plan_update", id=7, status="done"),
    # a reply WITHOUT a tool call is the final answer; <think> blocks are stripped and shown as thinking
    "<think>Everything is finished.</think>Status brief: Project Atlas is on track. "
    "Total budget 1460 USD (1200 base + 15% contingency + 80 licences). Deadline: Friday.",
]


class DemoLLM(LLMProvider):
    """Replays SCRIPT. (Real providers live in agent-framework/llm.py.)"""

    def __init__(self, script, delay: float = 0.0):
        self.script = list(script)
        self.delay = delay  # pause per reply so you can watch the dashboard

    def chat(self, messages):
        time.sleep(self.delay)
        return LLMResponse(self.script.pop(0) if self.script else "(script finished)")


class MemoryEchoLLM(LLMProvider):
    """Used in part 2 to PROVE memory retrieval: it can only answer from the 'Relevant long-term
    memories' section the framework put into its system prompt."""

    def chat(self, messages):
        found = [l[2:] for l in messages[0]["content"].splitlines() if l.startswith("- (#")]
        return LLMResponse("From my long-term memory: " + "; ".join(found) if found
                           else "I have nothing stored about that.")


# --------------------------------------------------------------------------------------------
# 2. Events: agent.on(callback) streams everything that happens (this is how a UI would hook in)
# --------------------------------------------------------------------------------------------
def line(tag: str, text: str) -> None:
    print(f"  {tag:<8}| {text}")


class Reporter:
    def __init__(self, agent: Agent):
        self.agent = agent

    def __call__(self, ev: dict) -> None:
        t = ev["type"]
        if t == "run_start":
            line("run", f"start: {ev['input'][:80]}")
        elif t == "think":
            line("think", ev["text"][:110])
        elif t == "tool_call":
            line("tool", f"{ev['name']}({json.dumps(ev['args'])[:95]})")
        elif t == "tool_result":
            line("result", ("OK " if ev["ok"] else "ERR ") + ev["result"].replace("\n", " | ")[:95])
        elif t == "plan":
            p = self.agent.progress()
            line("plan", f"{self.agent.progress_bar(16, ascii=True)}  next: {p['current'] or 'all done'}")
        elif t == "memory":
            detail = ev.get("text") or f"#{ev.get('id')}" if ev["action"] != "inject" else f"{ev['count']} injected"
            line("memory", f"{ev['action']}: {detail}")
        elif t == "approval":
            line("approve", f"{ev['name']}: {'approved' if ev['approved'] else 'DENIED'}")
        elif t in ("repair", "loop", "limit"):
            line("guard", f"{t}: {ev.get('reason') or ev.get('name') or ''}")
        elif t == "run_end":
            line("run", f"end ok={ev['ok']} steps={ev['steps']} {ev['seconds']}s")


def make_approver(ask: bool):
    """Called for tools listed in [safety] require_approval. Return True to allow."""
    def approve(name: str, args: dict) -> bool:
        if not ask:
            return True  # demo default: allow
        try:
            return input(f"  allow {name}({json.dumps(args)})? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False
    return approve


# --------------------------------------------------------------------------------------------
# 3. Reading results back out of the agent
# --------------------------------------------------------------------------------------------
def summarize(agent: Agent, answer: str) -> None:
    print("\nFinal answer:\n  " + answer)
    if agent.plan:
        print("\nProgress bar : " + agent.progress_bar(24, ascii=True))          # agent.progress_bar()
        print("Checklist    :\n  " + agent.checklist().replace("\n", "\n  "))   # agent.checklist()
        print(f"Progress dict: {agent.progress()}")                              # agent.progress()
    snap = agent.metrics_snapshot()                                              # agent.metrics_snapshot()
    used, available = set(snap["tools"]["by_name"]), set(agent.tools.names)
    print(f"\nTools used   : {len(used & available)}/{len(available)}  ({', '.join(sorted(used))})")
    if available - used:
        print(f"Not used     : {', '.join(sorted(available - used))}")
    print("\nMetrics:\n  " + format_metrics(snap).replace("\n", "\n  "))
    if agent.memory:
        print("\nLong-term memory now holds:")
        for item in agent.memory.all():
            print(f"  #{item.id}: {item.text}  {item.tags}")


def start_monitor(agent: Agent, cfg, args):
    """Optional live dashboard. A Monitor listens to agent events and serves them over HTTP."""
    if not args.monitor:
        return None
    mon = Monitor(agent, cfg.monitor)                  # <- attach to the agent
    try:
        url = mon.start()                              # <- watcher thread + HTTP server
    except (OSError, ConfigError) as e:
        print(f"monitor could not start: {e}")
        mon.close()
        return None
    print(f"\n  >>> live dashboard: {url}")
    print("  >>> open it in your browser now; the run starts in 6 seconds ...")
    time.sleep(6)
    return mon


def hold_open(mon) -> None:
    if mon is None:
        return
    print(f"\nMonitor still running at {mon.url}  (status: {mon.health()['status']}). Press Enter to stop.")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass
    mon.close()


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def reset_demo_data(cfg) -> None:
    """Start the demo from a clean slate so memory ids and logs are predictable."""
    for p in (cfg.memory.memory_file, cfg.planning.status_file, cfg.logging.trace_file):
        path = cfg.resolve(p) if p else None
        if path and path.exists():
            path.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample agent that exercises every framework tool.")
    ap.add_argument("--live", action="store_true", help="use the real LLM configured in test/sample.config")
    ap.add_argument("--ask-approval", action="store_true", help="ask y/n before read_file runs")
    ap.add_argument("--monitor", action="store_true", help="slow the demo down and serve a live dashboard (port in sample.config)")
    args = ap.parse_args()

    try:
        cfg = load_config(CONFIG)  # <- the whole framework is configured by one .config file
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2
    approver = make_approver(args.ask_approval)

    if args.live:
        if cfg.llm.provider == "mock":
            print("--live needs a real model: edit [llm] in test/sample.config "
                  "(provider, model, base_url, api_key_env) and try again.", file=sys.stderr)
            return 2
        banner(f"LIVE: {cfg.llm.provider}:{cfg.llm.model} decides which tools to use")
        agent = Agent.from_files(cfg, approver=approver)
        agent.on(Reporter(agent))
        monitor = start_monitor(agent, cfg, args)
        summarize(agent, agent.run(
            "Prepare a short project status brief. Make a plan, check the time, list the workspace files, "
            "read notes.txt, calculate the total budget (base + contingency + licences), count the words "
            "in your draft summary, remember one preference and the deadline, then give the brief."))
        hold_open(monitor)
        return 0

    reset_demo_data(cfg)

    banner("PART 1  One run that uses all the tools (scripted LLM, real framework)")
    agent = Agent.from_files(cfg, provider=DemoLLM(SCRIPT, delay=0.3 if args.monitor else 0), approver=approver)
    agent.on(Reporter(agent))                                                   # <- subscribe to events
    monitor = start_monitor(agent, cfg, args)                                   # <- optional: live dashboard
    answer = agent.run(TASK)                                                    # <- run one task
    summarize(agent, answer)

    banner("PART 2  A brand-new agent (empty chat) recalls what the first one saved")
    agent2 = Agent.from_files(cfg, provider=MemoryEchoLLM(cfg.llm), approver=approver)
    agent2.on(Reporter(agent2))
    print("\nAnswer:\n  " + agent2.run("Which tea do I like?"))

    banner("Files written (open them to see the raw data)")
    for label, p in [("memory", cfg.memory.memory_file), ("plan status (for UIs)", cfg.planning.status_file),
                     ("metrics", cfg.metrics.export_path), ("trace / audit log", cfg.logging.trace_file)]:
        print(f"  {label:<22} {cfg.resolve(p).relative_to(cfg.root)}")
    hold_open(monitor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
