"""The agent loop: prompt file -> context manager -> LLM <-> tools."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from config import Config, ConfigError
from context import ContextManager, Message
from llm import LLMProvider, create_provider
from session import SessionStore
from tools import ToolRegistry, build_registry

log = logging.getLogger("agentfw.agent")

TOOL_INSTRUCTIONS = """

## Tools
You can call tools. To call one, reply with ONLY one JSON object, nothing else:
{"tool": "<name>", "args": {...}}
The result comes back as a message starting with [tool_result:<name>]. You may then
call another tool or give your final answer. A reply without a tool JSON object is
treated as your final answer to the user.

Available tools:
{tools}
"""

SUMMARIZER_SYSTEM = (
    "You compress conversations. Produce a compact, factual summary that preserves "
    "user goals, decisions, key facts, names, numbers, file paths, and open tasks. "
    "Merge the prior summary with the new transcript. No preamble."
)


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise ConfigError(
            f"Prompt file not found: {path}\n"
            "Create it (plain text/markdown) or pass --prompt path/to/prompt.md"
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ConfigError(f"Prompt file is empty: {path}")
    return text


def parse_tool_call(text: str) -> Optional[tuple[str, dict]]:
    """Find the first JSON object in text that has a string 'tool' key."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                args = obj.get("args", {})
                return obj["tool"], args if isinstance(args, dict) else {}
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None


class Agent:
    def __init__(
        self,
        cfg: Config,
        prompt_text: str,
        provider: Optional[LLMProvider] = None,
        tools: Optional[ToolRegistry] = None,
        session: Optional[str] = None,
    ):
        self.cfg = cfg
        self.provider = provider or create_provider(cfg.llm)
        self.tools = tools if tools is not None else build_registry(cfg.tools, cfg.root)
        system = prompt_text
        if self.tools.names:
            system += TOOL_INSTRUCTIONS.replace("{tools}", self.tools.describe())
        self.ctx = ContextManager(
            cfg.context,
            system,
            reserve_output_tokens=cfg.llm.max_output_tokens,
            summarizer=self._summarize,
        )
        self.store = SessionStore(cfg.resolve(cfg.memory.session_dir), session) if session else None
        if self.store and self.store.load_into(self.ctx):
            log.info("resumed session %s", session)

    @classmethod
    def from_files(cls, cfg: Config, prompt_file: Optional[str] = None, **kw) -> "Agent":
        path = cfg.resolve(prompt_file or cfg.agent.prompt_file)
        return cls(cfg, load_prompt(path), **kw)

    # ---- summarization callback used by the context manager ----------
    def _summarize(self, old: list[Message], prior: str) -> str:
        transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in old)
        user = (f"Prior summary:\n{prior}\n\n" if prior else "") + f"New transcript to merge:\n{transcript}"
        resp = self.provider.chat(
            [
                {"role": "system", "content": SUMMARIZER_SYSTEM},
                {"role": "user", "content": user},
            ]
        )
        return resp.text

    # ---- main loop ----------------------------------------------------
    def run(self, user_input: str) -> str:
        self.ctx.add("user", user_input)
        final = None
        for step in range(self.cfg.agent.max_steps):
            text = self.provider.chat(self.ctx.build()).text.strip()
            self.ctx.add("assistant", text)
            call = parse_tool_call(text) if self.tools.names else None
            if call is None:
                final = text
                break
            name, args = call
            log.info("step %d: tool %s %s", step + 1, name, args)
            result = self.tools.call(name, args)
            self.ctx.add("user", f"[tool_result:{name}]\n{result}")
        if final is None:
            final = f"(stopped after {self.cfg.agent.max_steps} steps without a final answer)"
            self.ctx.add("assistant", final)
        self.save()
        return final

    def save(self) -> None:
        if self.store and self.cfg.memory.autosave:
            self.store.save(self.ctx)

    def reset(self) -> None:
        self.ctx.reset()
        self.save()
