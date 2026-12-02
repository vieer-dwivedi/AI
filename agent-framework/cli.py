"""Command line: interactive chat or one-shot.

    python agent-framework/run.py
    python agent-framework/run.py --once "calc 2*(3+4)"
    python agent-framework/run.py --session work --prompt agents/prompt.md
"""
from __future__ import annotations

import argparse
import logging
import sys

from agent import Agent
from config import DEFAULT_CONFIG, ConfigError, load_config
from llm import LLMError

HELP = "Commands: /stats  /reset  /help  /quit"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="agent-framework", description="Run an agent.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to config file")
    ap.add_argument("--prompt", help="system prompt file (overrides [agent] prompt_file)")
    ap.add_argument("--session", help="session name; saved & resumed from [memory] session_dir")
    ap.add_argument("--once", metavar="MESSAGE", help="send one message, print reply, exit")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, cfg.logging.level.upper(), logging.WARNING),
            format="%(levelname)s %(name)s: %(message)s",
        )
        agent = Agent.from_files(cfg, args.prompt, session=args.session)
    except (ConfigError, ValueError, ImportError) as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    try:
        if args.once:
            print(agent.run(args.once))
            return 0
        print(f"[{cfg.agent.name}] {cfg.llm.provider}:{cfg.llm.model} | {HELP}")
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
            if line == "/help":
                print(HELP)
            elif line == "/reset":
                agent.reset()
                print("context cleared")
            elif line == "/stats":
                for k, v in agent.ctx.usage().items():
                    print(f"  {k}: {v}")
            else:
                print(f"{cfg.agent.name}> {agent.run(line)}")
    except LLMError as e:
        print(f"LLM error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
