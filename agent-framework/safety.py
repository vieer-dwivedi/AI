"""Guardrails: secret redaction, tool timeouts, repeated-call (loop) detection."""
from __future__ import annotations

import json
import re
import threading

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*\S+"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def redact(text: str) -> str:
    """Mask things that look like API keys, tokens, passwords, private keys."""
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


def run_with_timeout(fn, timeout: float, *args, **kwargs):
    """Run fn; raise TimeoutError after `timeout` seconds (0 = no limit).

    A Python thread cannot be force-killed, so a timed-out tool keeps running in a
    background daemon thread; the agent simply stops waiting for it.
    """
    if not timeout or timeout <= 0:
        return fn(*args, **kwargs)
    box: dict = {}

    def target():
        try:
            box["value"] = fn(*args, **kwargs)
        except BaseException as e:  # propagate to caller thread
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"timed out after {timeout}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


class LoopGuard:
    """Counts identical consecutive tool calls so a stuck model can be stopped."""

    def __init__(self, limit: int):
        self.limit = limit
        self._last = None
        self.count = 0

    def reset(self) -> None:
        self._last, self.count = None, 0

    def check(self, name: str, args: dict) -> int:
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if key == self._last:
            self.count += 1
        else:
            self._last, self.count = key, 1
        return self.count
