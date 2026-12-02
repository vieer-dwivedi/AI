"""Persist/restore a conversation (context state) as JSON."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from context import ContextManager


class SessionStore:
    def __init__(self, directory: Path, name: str):
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        self.path = Path(directory) / f"{safe}.json"

    def load_into(self, ctx: ContextManager) -> bool:
        if not self.path.is_file():
            return False
        ctx.load_state(json.loads(self.path.read_text(encoding="utf-8")))
        return True

    def save(self, ctx: ContextManager) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ctx.to_state(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic
