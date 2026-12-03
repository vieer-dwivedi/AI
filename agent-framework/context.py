"""Context-window manager: token budgeting, clamping, summarizing, truncating."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from config import ContextConfig

log = logging.getLogger("agentfw.context")

PER_MESSAGE_OVERHEAD = 4  # role/formatting tokens


class TokenCounter:
    """chars/4 estimate by default; exact for OpenAI-style models with tiktoken."""

    def __init__(self, mode: str = "approx"):
        self._enc = None
        if mode == "tiktoken":
            try:
                import tiktoken  # type: ignore

                self._enc = tiktoken.get_encoding("cl100k_base")
            except Exception:
                log.warning("tiktoken unavailable, falling back to approx counter")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, (len(text) + 3) // 4)


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    pinned: bool = False  # pinned messages are never summarized or dropped

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


Summarizer = Callable[[list, str], str]  # (messages_to_compress, prior_summary) -> summary


class ContextManager:
    def __init__(
        self,
        cfg: ContextConfig,
        system_prompt: str,
        reserve_output_tokens: int = 1024,
        summarizer: Optional[Summarizer] = None,
    ):
        self.cfg = cfg
        self.system_prompt = system_prompt
        self.reserve = reserve_output_tokens
        self.summarizer = summarizer
        self.counter = TokenCounter(cfg.token_counter)
        self.messages: list[Message] = []
        self.summary: str = ""
        self.blocks: dict[str, str] = {}  # dynamic system-prompt sections (plan, memory, ...)
        self._warned = False
        self.stats = {"summarized_messages": 0, "dropped_messages": 0, "clamped_messages": 0}

    # ---- budgeting -------------------------------------------------
    @property
    def budget(self) -> int:
        """Max INPUT tokens: window minus room reserved for the reply."""
        return max(self.cfg.max_context_tokens - self.reserve, 256)

    def set_block(self, name: str, text: str) -> None:
        """Attach (or clear, if text is empty) a named section of the system prompt."""
        if text:
            self.blocks[name] = text
        else:
            self.blocks.pop(name, None)

    def system_text(self) -> str:
        parts = [self.system_prompt, *[b for b in self.blocks.values() if b]]
        if self.summary:
            parts.append(f"## Summary of earlier conversation\n{self.summary}")
        return "\n\n".join(parts)

    def _msg_tokens(self, m: Message) -> int:
        return self.counter.count(m.content) + PER_MESSAGE_OVERHEAD

    def total_tokens(self) -> int:
        return (
            self.counter.count(self.system_text())
            + PER_MESSAGE_OVERHEAD
            + sum(self._msg_tokens(m) for m in self.messages)
        )

    # ---- mutation --------------------------------------------------
    def _clamp(self, text: str, limit: int) -> str:
        tokens = self.counter.count(text)
        if tokens <= limit:
            return text
        ratio = len(text) / tokens
        keep = max(int(limit * ratio), 80)
        head, tail = int(keep * 0.6), int(keep * 0.4)
        cut = len(text) - head - tail
        return f"{text[:head]}\n...[{cut} chars truncated]...\n{text[-tail:]}"

    def add(self, role: str, content: str, pinned: bool = False) -> None:
        clamped = self._clamp(content, self.cfg.max_message_tokens)
        if clamped != content:
            self.stats["clamped_messages"] += 1
        self.messages.append(Message(role, clamped, pinned))

    def reset(self) -> None:
        self.messages.clear()
        self.summary = ""
        self.blocks.clear()

    # ---- fitting ---------------------------------------------------
    def _summarize_old(self, keep: int | None = None) -> None:
        keep = max(self.cfg.keep_last_messages if keep is None else keep, 1)
        old = [m for m in self.messages[:-keep] if not m.pinned]
        if not old or self.summarizer is None:
            return
        try:
            new_summary = self.summarizer(old, self.summary)
        except Exception as e:  # never let summarization kill the agent
            log.warning("summarizer failed (%s); falling back to truncation", e)
            return
        if not new_summary.strip():
            return
        self.summary = self._clamp(new_summary.strip(), self.cfg.summary_max_tokens)
        ids = {id(m) for m in old}
        self.messages = [m for m in self.messages if id(m) not in ids]
        self.stats["summarized_messages"] += len(old)
        log.info("summarized %d messages", len(old))

    def _drop_oldest(self) -> bool:
        # never drop the newest message
        for i, m in enumerate(self.messages[:-1]):
            if not m.pinned:
                del self.messages[i]
                self.stats["dropped_messages"] += 1
                return True
        return False

    def fit(self) -> None:
        if (
            self.cfg.strategy == "summarize"
            and self.total_tokens() > self.budget * self.cfg.summarize_trigger
        ):
            self._summarize_old()
        # Still too big (recent messages alone exceed the budget)? Summarize
        # everything except the newest message before resorting to dropping.
        if (
            self.cfg.strategy == "summarize"
            and self.total_tokens() > self.budget
            and len(self.messages) > 1
        ):
            self._summarize_old(keep=1)
        while self.total_tokens() > self.budget and self._drop_oldest():
            pass
        if self.total_tokens() > self.budget:
            if not self._warned:  # once per episode, not on every call
                log.warning(
                    "context still over budget (%d > %d): the system prompt/instructions or the latest "
                    "message are too large for max_context_tokens; raise it or disable features you don't use",
                    self.total_tokens(),
                    self.budget,
                )
                self._warned = True
        else:
            self._warned = False

    def build(self) -> list[dict]:
        """Messages ready to send to the LLM (system first), guaranteed to fit if possible."""
        self.fit()
        return [{"role": "system", "content": self.system_text()}] + [
            m.to_dict() for m in self.messages
        ]

    # ---- introspection / persistence -------------------------------
    def usage(self) -> dict:
        used = self.total_tokens()
        return {
            "used_tokens": used,
            "budget_tokens": self.budget,
            "percent": round(100 * used / self.budget, 1),
            "messages": len(self.messages),
            "has_summary": bool(self.summary),
            **self.stats,
        }

    def to_state(self) -> dict:
        return {
            "summary": self.summary,
            "messages": [m.__dict__ for m in self.messages],
            "stats": self.stats,
        }

    def load_state(self, state: dict) -> None:
        self.summary = state.get("summary", "")
        self.messages = [Message(**m) for m in state.get("messages", [])]
        self.stats.update(state.get("stats", {}))
