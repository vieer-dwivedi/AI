"""Persist/restore a conversation (context + plan) as JSON."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from context import ContextManager


class SessionStore:
    def __init__(self, directory: Path, name: str):
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        self.path = Path(directory) / f"{safe}.json"

    def load_into(self, ctx: ContextManager) -> Optional[dict]:
        """Restore the context. Returns the extra saved state (e.g. {"plan": ...}) or None if no session exists."""
        if not self.path.is_file():
            return None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if "context" in data:
            ctx.load_state(data["context"])
            return data.get("extra", {})
        ctx.load_state(data)  # older format: context only
        return {}

    def save(self, ctx: ContextManager, extra: Optional[dict] = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        payload = {"context": ctx.to_state(), "extra": extra or {}}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic
