"""Orchestrator entry: the list of agent plug-ins and `create_orchestrator()`.

Every plug-in is an async context manager (agents/<name>.py: `dasha_plugin`, `transit_plugin`, `kp_plugin`) that connects to its own MCP server and
yields an `AgentSpec`. `create_orchestrator()` starts the plug-ins, registers the specs and builds the routing graph. An agent whose MCP server is not
running is skipped with a warning, so you can start only the servers you need; if none of them is reachable a RuntimeError says which and how to start it.

Run a simple console chat without a database:   python orchestrator.py
(`python main.py` is the main entry: same orchestrator, conversations saved per user id.)
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Callable, Optional

from agents.core.graph import Orchestrator, build_orchestrator
from agents.core.registry import AgentRegistry
from agents.dasha import dasha_plugin
from agents.kp import kp_plugin
from agents.transit import transit_plugin

PLUGINS: list[Callable[..., Any]] = [dasha_plugin, transit_plugin, kp_plugin]


@asynccontextmanager
async def create_orchestrator(verbose: bool = True, on_token: Optional[Callable[[str], None]] = None,
                              plugins: Optional[list[Callable[..., Any]]] = None):
    """Start the plug-ins, register their agents and yield an `Orchestrator` (`ask`, `seed`)."""
    registry = AgentRegistry()
    problems: list[str] = []
    async with AsyncExitStack() as stack:
        for plugin in plugins if plugins is not None else PLUGINS:
            try:
                spec = await stack.enter_async_context(plugin(verbose=verbose, on_token=on_token))
            except Exception as exc:  # most often: that agent's MCP server is not running
                name = getattr(plugin, "__name__", "plugin").replace("_plugin", "")
                problems.append(f"{name}: {exc}")
                print(f"[startup] agent '{name}' skipped: {exc}", file=sys.stderr)
                continue
            registry.register(spec)
        if not len(registry):
            raise RuntimeError("No agent could start. " + " | ".join(problems) if problems else "No agent plug-ins are configured.")
        print(f"[startup] agents ready: {', '.join(registry.names())}", file=sys.stderr)
        yield Orchestrator(build_orchestrator(registry), registry)


async def console_chat() -> None:
    """Plain console chat (no database, no saved birth details: the agents ask for them)."""
    async with create_orchestrator() as orch:
        print("Type your question (empty line or 'exit' to quit).\n")
        while True:
            text = (await asyncio.to_thread(input, "You: ")).strip()
            if not text or text.lower() in {"exit", "quit"}:
                break
            try:
                print(f"\nAI: {await orch.ask(text, thread_id='console')}\n")
            except Exception as exc:
                print(f"\nError: {exc}\n")


if __name__ == "__main__":
    try:
        asyncio.run(console_chat())
    except RuntimeError as exc:
        raise SystemExit(f"\nStartup error: {exc}")
