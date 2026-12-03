"""Long-term memory: durable facts that survive across sessions (JSON file, no dependencies).

Short-term memory is the conversation (see context.py). This store holds what is worth
keeping forever: preferences, facts, decisions. Relevant items are retrieved by keyword
relevance (IDF-weighted overlap) and injected into the prompt each turn.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from safety import redact

_STOP = set(
    "a an and are as at be but by for from has have i if in is it its me my of on or our so that the "
    "their them then there these they this to us was we were what when where which who will with you your".split()
)


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def tokens(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 1 and w not in _STOP}


@dataclass
class MemoryItem:
    id: int
    text: str
    tags: list = field(default_factory=list)
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    hits: int = 0

    def token_set(self) -> set:
        return tokens(self.text) | tokens(" ".join(self.tags))


class LongTermMemory:
    def __init__(self, path: Optional[Path] = None, max_items: int = 500):
        self.path = Path(path) if path else None
        self.max_items = max_items
        self.items: list[MemoryItem] = []
        self.next_id = 1
        self._dirty = False
        self._load()

    # ---- persistence -----------------------------------------------------
    def _load(self) -> None:
        if not self.path or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.items = [MemoryItem(**i) for i in data.get("items", [])]
            self.next_id = data.get("next_id", max((i.id for i in self.items), default=0) + 1)
        except (json.JSONDecodeError, TypeError, OSError):
            # never crash the agent over a damaged memory file; keep a copy and start fresh
            try:
                self.path.rename(self.path.with_suffix(".corrupt"))
            except OSError:
                pass

    def save(self) -> None:
        self._dirty = False
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {"next_id": self.next_id, "items": [i.__dict__ for i in self.items]}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def flush(self) -> None:
        if self._dirty:
            self.save()

    # ---- operations --------------------------------------------------------
    def add(self, text: str, tags: Optional[list] = None) -> MemoryItem:
        text = redact(str(text).strip())  # secrets never get stored
        tags = [t.strip().lower() for t in (tags or []) if t.strip()]
        norm = " ".join(text.lower().split())
        for it in self.items:
            if " ".join(it.text.lower().split()) == norm:
                it.tags = sorted(set(it.tags) | set(tags))
                self.save()
                return it
        item = MemoryItem(self.next_id, text, tags)
        self.next_id += 1
        self.items.append(item)
        if len(self.items) > self.max_items:  # retention: drop least-used, then oldest
            victim = min(self.items[:-1], key=lambda i: (i.hits, i.id))
            self.items.remove(victim)
        self.save()
        return item

    def search(self, query: str, k: int = 5, touch: bool = True) -> list:
        """Return [(score, item)] best first. Score 0 items are never returned."""
        q = tokens(query)
        if not q or not self.items or k <= 0:
            return []
        n = len(self.items)
        sets = [(it, it.token_set()) for it in self.items]
        df = {t: sum(1 for _, s in sets if t in s) for t in q}
        scored = []
        for it, s in sets:
            score = sum(math.log(1 + n / (1 + df[t])) for t in q if t in s)
            if score > 0:
                scored.append((score, it))
        scored.sort(key=lambda x: (x[0], x[1].hits, x[1].id), reverse=True)
        top = scored[:k]
        if touch and top:
            for _, it in top:
                it.hits += 1
            self._dirty = True
        return top

    def forget(self, item_id: int) -> bool:
        for it in self.items:
            if it.id == item_id:
                self.items.remove(it)
                self.save()
                return True
        return False

    def all(self) -> list:
        return list(self.items)
