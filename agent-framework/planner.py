"""Plan = goal + ordered checklist. Renders a progress bar and a status file for any UI."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

STATUSES = ("pending", "in_progress", "done", "failed", "skipped")
MARKS = {"pending": " ", "in_progress": "~", "done": "x", "failed": "!", "skipped": "-"}
MAX_STEPS = 30
_ALIASES = {
    "complete": "done", "completed": "done", "finished": "done", "success": "done",
    "started": "in_progress", "doing": "in_progress", "running": "in_progress",
    "todo": "pending", "error": "failed", "skip": "skipped", "blocked": "failed",
}


class PlanError(ValueError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


@dataclass
class Step:
    id: int
    title: str
    status: str = "pending"
    note: str = ""


@dataclass
class Plan:
    goal: str
    steps: list = field(default_factory=list)  # list[Step]
    created: str = field(default_factory=_now)
    updated: str = field(default_factory=_now)

    # ---- construction / mutation -------------------------------------
    @classmethod
    def create(cls, goal: str, titles: list) -> "Plan":
        titles = [str(t).strip() for t in titles if str(t).strip()]
        if not titles:
            raise PlanError("a plan needs at least one step")
        if len(titles) > MAX_STEPS:
            raise PlanError(f"a plan can have at most {MAX_STEPS} steps")
        return cls(str(goal).strip() or "Untitled goal", [Step(i + 1, t) for i, t in enumerate(titles)])

    def _get(self, step_id: int) -> Step:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise PlanError(f"no step with id {step_id} (valid ids: {', '.join(str(s.id) for s in self.steps)})")

    @staticmethod
    def normalize_status(status: str) -> str:
        key = str(status).strip().lower().replace("-", "_").replace(" ", "_")
        key = _ALIASES.get(key, key)
        if key not in STATUSES:
            raise PlanError(f"invalid status {status!r}; use one of: {', '.join(STATUSES)}")
        return key

    def update(self, step_id: int, status: str, note: str = "") -> Step:
        step = self._get(step_id)
        step.status = self.normalize_status(status)
        if note:
            step.note = str(note).strip()[:200]
        self.updated = _now()
        return step

    def add_step(self, title: str, after: Optional[int] = None) -> Step:
        title = str(title).strip()
        if not title:
            raise PlanError("step title is empty")
        if len(self.steps) >= MAX_STEPS:
            raise PlanError(f"a plan can have at most {MAX_STEPS} steps")
        step = Step(max((s.id for s in self.steps), default=0) + 1, title)
        if after is None:
            self.steps.append(step)
        else:
            idx = self.steps.index(self._get(after))
            self.steps.insert(idx + 1, step)
        self.updated = _now()
        return step

    # ---- progress ------------------------------------------------------
    def progress(self) -> dict:
        total = len(self.steps)
        count = lambda st: sum(1 for s in self.steps if s.status == st)  # noqa: E731
        done, skipped = count("done"), count("skipped")
        finished = done + skipped
        current = next((s for s in self.steps if s.status == "in_progress"), None) or next(
            (s for s in self.steps if s.status == "pending"), None
        )
        return {
            "total": total,
            "done": done,
            "skipped": skipped,
            "failed": count("failed"),
            "in_progress": count("in_progress"),
            "pending": count("pending"),
            "finished": finished,
            "percent": round(100 * finished / total) if total else 0,
            "current": current.title if current else None,
        }

    @property
    def finished(self) -> bool:
        return bool(self.steps) and all(s.status in ("done", "skipped") for s in self.steps)

    # ---- rendering -------------------------------------------------------
    def render_bar(self, width: int = 20, ascii: bool = False) -> str:
        p = self.progress()
        filled = round(width * p["finished"] / p["total"]) if p["total"] else 0
        full, empty = ("#", "-") if ascii else ("\u2588", "\u2591")
        return f"[{full * filled}{empty * (width - filled)}] {p['finished']}/{p['total']} {p['percent']}%"

    def render_checklist(self) -> str:
        lines = []
        for s in self.steps:
            note = f"  ({s.note})" if s.note else ""
            lines.append(f"[{MARKS[s.status]}] {s.id}. {s.title}{note}")
        return "\n".join(lines)

    def render(self, width: int = 20, ascii: bool = False) -> str:
        return f"Plan: {self.goal}\n{self.render_bar(width, ascii)}\n{self.render_checklist()}"

    def prompt_block(self) -> str:
        """What the model sees every turn so it never loses track of the plan."""
        return f"## Current plan: {self.goal}\n{self.render_bar(10, ascii=True)}\n{self.render_checklist()}"

    # ---- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "created": self.created,
            "updated": self.updated,
            "steps": [s.__dict__.copy() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        return cls(
            d.get("goal", ""),
            [Step(**s) for s in d.get("steps", [])],
            d.get("created", _now()),
            d.get("updated", _now()),
        )

    def status_dict(self, ascii: bool = False) -> dict:
        return {
            **self.to_dict(),
            "progress": self.progress(),
            "bar": self.render_bar(20, ascii),
            "checklist": self.render_checklist(),
            "finished": self.finished,
        }


def write_status(path: Optional[Path], plan: Optional[Plan]) -> None:
    """Atomically write the current plan status as JSON so external UIs can poll it."""
    if not path:
        return
    path = Path(path)
    data = plan.status_dict() if plan else {"goal": None, "steps": [], "progress": None, "finished": False}
    data["status_written"] = _now()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
