"""Command line: interactive chat or one-shot, with live plan checklist + progress bar.

    python agent-framework/run.py
    python agent-framework/run.py --once "plan: research; draft; review"
    python agent-framework/run.py --session work --prompt agents/prompt.md
    python agent-framework/run.py --once "hi" --metrics-out metrics.prom --metrics-format prometheus

Progress, thinking and tool activity go to stderr; the final answer goes to stdout.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from agent import Agent, load_prompt
from config import DEFAULT_CONFIG, ConfigError, load_config
from evals import format_report, load_cases, run_cases
from llm import LLMError
from metrics import format_metrics, to_prometheus
from monitor import Monitor

HELP = """Commands:
  /plan [goal]     show the plan; with a goal, ask the agent to plan it and carry it out
  /progress        show the progress bar only
  /think [on|off]  show or hide the agent's thinking
  /memory          list long-term memories      /remember <text>   save one
  /forget <id>     delete a memory
  /metrics [json|prom]   show metrics           /export [path]     write metrics file
  /monitor         dashboard URL + health (needs --monitor)
  /stats           context-window usage         /reset             clear chat + plan (memory kept)
  /help  /quit"""

QUIET_TOOLS = {"think", "plan_create", "plan_update", "plan_add", "remember"}


def _ascii_only() -> bool:
    enc = (getattr(sys.stderr, "encoding", None) or "").lower()
    return "utf" not in enc


class ConsoleReporter:
    """Prints agent events to stderr so the checklist and progress bar are always visible."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.ascii = _ascii_only()

    def out(self, text: str = "") -> None:
        print(text, file=sys.stderr, flush=True)

    def __call__(self, ev: dict) -> None:
        t = ev["type"]
        if t == "think":
            if self.agent.show_thinking:
                body = "\n         ".join(ev["text"].splitlines()) or ev["text"]
                self.out(f"  [think] {body}")
        elif t == "tool_call":
            if ev["name"] not in QUIET_TOOLS:
                args = json.dumps(ev["args"], ensure_ascii=False)
                self.out(f"  [tool] {ev['name']}({args[:120]})")
        elif t == "tool_result":
            if not ev["ok"] and ev["name"] not in {"plan_update", "plan_add"}:
                self.out(f"  [tool error] {ev['name']}: {ev['result'][:160]}")
        elif t == "plan":
            if self.agent.plan:
                self.out()
                self.out(self.agent.plan.render(20, self.ascii))
                self.out()
        elif t == "memory":
            if ev["action"] == "add":
                self.out(f"  [memory] saved #{ev['id']}: {ev['text'][:100]}")
            elif ev["action"] == "inject":
                self.out(f"  [memory] using {ev['count']} relevant memor{'y' if ev['count'] == 1 else 'ies'}")
            elif ev["action"] == "forget":
                self.out(f"  [memory] forgot #{ev['id']}")
        elif t == "approval":
            self.out(f"  [approval] {ev['name']}: {'approved' if ev['approved'] else 'denied'}")
        elif t == "loop":
            self.out(f"  [guard] blocked repeated call to {ev['name']} (x{ev['repeats']})")
        elif t == "repair":
            self.out("  [guard] invalid tool call from the model; asking it to retry")
        elif t == "limit":
            self.out(f"  [guard] {ev['reason']}")


def _approve(name: str, args: dict) -> bool:
    try:
        ans = input(f"  Allow tool '{name}' with {json.dumps(args, ensure_ascii=False)[:150]}? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        return False
    return ans.strip().lower() in ("y", "yes")


def _handle_command(agent: Agent, cfg, line: str, monitor=None) -> bool:
    """Returns True if the line was a command."""
    cmd, _, rest = line.partition(" ")
    rest = rest.strip()
    ascii_ = _ascii_only()
    if cmd == "/help":
        print(HELP)
    elif cmd == "/stats":
        for k, v in agent.ctx.usage().items():
            print(f"  {k}: {v}")
    elif cmd == "/reset":
        agent.reset()
        print("conversation and plan cleared (long-term memory kept)")
    elif cmd == "/progress":
        print(agent.progress_bar(20, ascii_) or "no active plan")
    elif cmd == "/plan":
        if not cfg.planning.enabled:
            print("planning is disabled ([planning] enabled = false)")
        elif rest:
            prompt = ("Create a step-by-step plan for the goal below using plan_create, then carry it out, "
                      f"updating each step with plan_update as you go.\nGoal: {rest}")
            print(f"{cfg.agent.name}> {agent.run(prompt)}")
        else:
            print(agent.plan.render(20, ascii_) if agent.plan else "no active plan - use /plan <goal>")
    elif cmd == "/think":
        if rest in ("on", "off"):
            agent.show_thinking = rest == "on"
        elif rest:
            print("usage: /think [on|off]")
            return True
        print(f"thinking display: {'on' if agent.show_thinking else 'off'}")
    elif cmd == "/memory":
        if agent.memory is None:
            print("long-term memory is disabled ([memory] enabled = false)")
        else:
            items = agent.memory.all()
            print("\n".join(f"  #{i.id}: {i.text}" + (f"  [{', '.join(i.tags)}]" if i.tags else "") for i in items) or "  (empty)")
    elif cmd == "/remember":
        if agent.memory is None or not rest:
            print("usage: /remember <text>  (requires [memory] enabled = true)")
        else:
            it = agent.memory.add(rest)
            print(f"saved #{it.id}: {it.text}")
    elif cmd == "/forget":
        if agent.memory is None or not rest.isdigit():
            print("usage: /forget <id>")
        else:
            print("forgotten" if agent.memory.forget(int(rest)) else "no memory with that id")
    elif cmd == "/metrics":
        snap = agent.metrics_snapshot()
        if rest == "json":
            print(json.dumps(snap, indent=2))
        elif rest in ("prom", "prometheus"):
            print(to_prometheus(snap), end="")
        else:
            print(format_metrics(snap))
    elif cmd == "/monitor":
        if monitor is None:
            print("monitoring is off - start with --monitor or set [monitor] enabled = true")
        else:
            h = monitor.health()
            print(f"dashboard: {monitor.url}\nstatus: {h['status']} | healthy: {h['healthy']} | alerts: {h['alerts_total']}")
            for reason in h["reasons"]:
                print(f"  ! {reason}")
    elif cmd == "/export":
        try:
            print(f"metrics written to {agent.export_metrics(rest or None)}")
        except OSError as e:
            print(f"could not write metrics: {e}")
    else:
        return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="agent-framework", description="Run an agent.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to config file")
    ap.add_argument("--prompt", help="system prompt file (overrides [agent] prompt_file)")
    ap.add_argument("--session", help="session name; saved & resumed from [memory] session_dir")
    ap.add_argument("--once", metavar="MESSAGE", help="send one message, print reply, exit")
    ap.add_argument("--quiet", action="store_true", help="hide progress/thinking/tool output")
    ap.add_argument("--monitor", action="store_true", help="start the live monitor (dashboard, /health, /metrics, alerts)")
    ap.add_argument("--monitor-port", type=int, metavar="PORT", help="monitor port (default from [monitor] port; 0 = any free port)")
    ap.add_argument("--eval", metavar="CASES.json", help="run eval cases against the agent, print a report, exit 0 if all pass")
    ap.add_argument("--eval-report", metavar="PATH", help="also write the eval report as JSON")
    ap.add_argument("--metrics-out", metavar="PATH", help="write metrics here after each run")
    ap.add_argument("--metrics-format", choices=["json", "jsonl", "prometheus"], help="metrics file format")
    args = ap.parse_args(argv)

    if args.eval:
        try:
            cfg = load_config(args.config)
            prompt = load_prompt(cfg.resolve(args.prompt or cfg.agent.prompt_file))
            cases = load_cases(args.eval)
            report = run_cases(cfg, prompt, cases)
        except (ConfigError, ValueError, OSError, LLMError) as e:
            print(f"Eval error: {e}", file=sys.stderr)
            return 2
        print(format_report(report))
        if args.eval_report:
            with open(args.eval_report, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        return 0 if report["failed"] == 0 else 1

    try:
        cfg = load_config(args.config)
        if args.metrics_out:
            cfg.metrics.enabled, cfg.metrics.export_path = True, args.metrics_out
        if args.metrics_format:
            cfg.metrics.format = args.metrics_format
        logging.basicConfig(
            level=getattr(logging, cfg.logging.level.upper(), logging.WARNING),
            format="%(levelname)s %(name)s: %(message)s",
        )
        agent = Agent.from_files(cfg, args.prompt, session=args.session, approver=_approve)
    except (ConfigError, ValueError, ImportError) as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2
    if not args.quiet:
        agent.on(ConsoleReporter(agent))

    monitor = None
    if cfg.monitor.enabled or args.monitor:
        if args.monitor_port is not None:
            cfg.monitor.port = args.monitor_port
        try:
            monitor = Monitor(agent, cfg.monitor)
            print(f"[monitor] dashboard: {monitor.start()}", file=sys.stderr)
        except (OSError, ConfigError, ValueError) as e:
            print(f"[monitor] could not start: {e}", file=sys.stderr)
            if monitor is not None:
                monitor.close()
                monitor = None

    try:
        if args.once:
            print(agent.run(args.once))
            return 0
        print(f"[{cfg.agent.name}] {cfg.llm.provider}:{cfg.llm.model} | /help for commands")
        while True:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in ("/quit", "/exit"):
                return 0
            try:
                if line.startswith("/") and _handle_command(agent, cfg, line, monitor):
                    continue
                if line.startswith("/") and line.split()[0] not in ("/plan",):
                    print("unknown command - /help")
                    continue
                print(f"{cfg.agent.name}> {agent.run(line)}")
            except KeyboardInterrupt:
                print("\n(cancelled)")
    except LLMError as e:
        print(f"LLM error: {e}", file=sys.stderr)
        return 1
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    raise SystemExit(main())
