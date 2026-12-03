"""LLM providers. Add a new one by subclassing LLMProvider and registering it."""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from config import LLMConfig

log = logging.getLogger("agentfw.llm")


class LLMError(Exception):
    pass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None


def _post_json(url: str, headers: dict, payload: dict, cfg: LLMConfig) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last: Exception | None = None
    for attempt in range(cfg.max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            finally:
                e.close()  # release the socket held by the error response
            err = LLMError(f"HTTP {e.code} from {url}: {body}")
            if e.code in (408, 409, 429) or e.code >= 500:
                last = err  # retryable
            else:
                raise err from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = LLMError(f"Network error calling {url}: {e}")
        if attempt < cfg.max_retries:
            delay = cfg.retry_backoff ** attempt
            log.warning("LLM call failed (%s); retrying in %.1fs", last, delay)
            time.sleep(delay)
    assert last is not None
    raise last


class LLMProvider:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def chat(self, messages: list[dict]) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    def _api_key(self) -> str:
        if not self.cfg.api_key_env:
            return ""
        key = os.environ.get(self.cfg.api_key_env, "")
        if not key:
            raise LLMError(
                f"Environment variable {self.cfg.api_key_env!r} (from [llm] api_key_env) is not set"
            )
        return key


class OpenAICompatibleProvider(LLMProvider):
    def chat(self, messages):
        base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        headers = {}
        key = self._api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_output_tokens,
        }
        out = _post_json(f"{base}/chat/completions", headers, payload, self.cfg)
        try:
            text = out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"Unexpected response shape: {str(out)[:300]}") from None
        usage = out.get("usage", {}) or {}
        return LLMResponse(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), out)


class AnthropicProvider(LLMProvider):
    @staticmethod
    def _convert(messages: list[dict]):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        merged: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n\n" + m["content"]
            else:
                merged.append({"role": m["role"], "content": m["content"]})
        if not merged or merged[0]["role"] != "user":
            merged.insert(0, {"role": "user", "content": "(conversation continues)"})
        return system, merged

    def chat(self, messages):
        base = (self.cfg.base_url or "https://api.anthropic.com/v1").rstrip("/")
        system, msgs = self._convert(messages)
        headers = {
            "x-api-key": self._api_key(),
            "anthropic-version": self.cfg.anthropic_version,
        }
        payload = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_output_tokens,
            "temperature": self.cfg.temperature,
            "messages": msgs,
        }
        if system:
            payload["system"] = system
        out = _post_json(f"{base}/messages", headers, payload, self.cfg)
        try:
            text = "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
        except (KeyError, TypeError):
            raise LLMError(f"Unexpected response shape: {str(out)[:300]}") from None
        usage = out.get("usage", {}) or {}
        return LLMResponse(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), out)


class MockProvider(LLMProvider):
    """Offline provider for demos/tests. Try: 'calc 2*(3+4)', 'plan: a; b; c',
    'remember I like green tea', 'recall tea', 'think about lunch', 'what time is it'."""

    @staticmethod
    def _tool(name: str, args: dict) -> LLMResponse:
        return LLMResponse(json.dumps({"tool": name, "args": args}))

    def chat(self, messages):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if system.startswith("You compress conversations"):
            return LLMResponse("MOCK SUMMARY: " + last[:300].replace("\n", " "))
        m = re.match(r"\[tool_result:([^\]]+)\]", last)
        if m:
            if m.group(1).startswith("plan_"):  # work through the plan shown in the system prompt
                nxt = re.search(r"^\[( |~)\] (\d+)\.", system, re.M)
                if nxt:
                    return self._tool("plan_update", {"id": int(nxt.group(2)), "status": "done", "note": "done (mock)"})
                return LLMResponse("All plan steps are complete.")
            return LLMResponse("The tool returned: " + last.split("\n", 1)[-1][:300])
        low = last.lower().strip()
        if low.startswith("plan:"):
            steps = [x.strip() for x in last.split(":", 1)[1].split(";") if x.strip()]
            return self._tool("plan_create", {"goal": "Mock goal", "steps": steps})
        if "using plan_create" in low:
            goal = last.split("Goal:", 1)[-1].strip() or "Mock goal"
            return self._tool("plan_create", {"goal": goal, "steps": ["Understand the goal", "Do the work", "Review the result"]})
        if low.startswith("remember "):
            return self._tool("remember", {"text": last[9:].strip()})
        if low.startswith("recall "):
            return self._tool("recall", {"query": last[7:].strip()})
        if low.startswith("think "):
            return LLMResponse(f"<think>weighing the options for: {last[6:60]}</think>Here is my answer about: {last[6:80]}")
        if low.startswith("calc "):
            return self._tool("calculator", {"expression": last[5:].strip()})
        if "time" in low:
            return self._tool("current_time", {})
        return LLMResponse(f"[mock:{self.cfg.model}] You said: {last[:200]}")


PROVIDERS = {
    "openai_compatible": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
    "mock": MockProvider,
}


def create_provider(cfg: LLMConfig) -> LLMProvider:
    try:
        return PROVIDERS[cfg.provider](cfg)
    except KeyError:
        raise LLMError(f"Unknown provider {cfg.provider!r}") from None
