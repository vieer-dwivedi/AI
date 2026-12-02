"""Knowledge base loader, validator and search for the Kundalini MCP server.

Everything is read from local files under ./data (no internet, no database):
    data/topics/*.md   topics ("=== id" blocks with header lines, then body)
    data/sources.json  bibliography, each entry says how it was checked
    data/chakras.json  data/glossary.json  data/timeline.json  data/crisis.json
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"

EVIDENCE_LEVELS = {
    "textual": "What a historical text says (a claim about the text, not about reality).",
    "tradition": "What a tradition teaches or practises (belief and practice, not demonstrated fact).",
    "historical": "Documented history of people, movements or events.",
    "research": "Reported or measured in published studies (note each study's limits).",
    "clinical": "Clinical, safety or public-health guidance; general information, not medical advice.",
    "speculative": "Hypothesis, analogy or interpretation that has not been demonstrated.",
    "modern-teaching": "What a modern organisation or teacher teaches; not independently verified.",
}
RISK_LEVELS = ("informational", "low", "moderate", "high")
SOURCE_CHECKS = {
    "registry": "DOI or PubMed record resolved and title/authors matched while building",
    "web": "Page or search result was read while building",
    "reference": "Standard reference from background knowledge; not re-checked online while building",
}
REQUIRED_KEYS = ("title", "evidence", "tags", "sources", "related")

_SYNONYMS = {
    "cakra": "chakra", "chakras": "chakra", "cakras": "chakra",
    "sakti": "shakti", "saktipat": "shaktipat", "shaktipata": "shaktipat", "saktipata": "shaktipat",
    "siva": "shiva", "susumna": "sushumna", "shushumna": "sushumna", "sushumna": "sushumna",
    "pranayam": "pranayama", "kundalinis": "kundalini", "kundali": "kundalini",
    "hatha": "hatha", "awakenings": "awakening", "mudras": "mudra", "bandhas": "bandha",
    "nadis": "nadi", "granthi": "granthi", "granthis": "granthi", "psychotic": "psychosis",
    "schizophrenia": "psychosis", "meditating": "meditation", "meditate": "meditation",
    "breathing": "breath", "breathwork": "breath", "dangerous": "risk", "danger": "risk",
    "risks": "risk", "unsafe": "risk", "safe": "safety", "yogi": "yoga", "yogic": "yoga",
    "kriyas": "kriya", "siddhi": "siddhi", "siddhis": "siddhi", "powers": "siddhi",
}
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "what", "how",
         "does", "do", "with", "about", "me", "my", "i", "it", "this", "that", "be", "can", "was", "as", "by"}


def normalise(text: str) -> str:
    """Lowercase and strip diacritics (kuṇḍalinī -> kundalini)."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


def tokens(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[a-z0-9]+", normalise(text)):
        if raw in _STOP:
            continue
        tok = _SYNONYMS.get(raw, raw)
        if len(tok) > 4 and tok.endswith("s") and tok not in _SYNONYMS.values():
            tok = tok[:-1]
        out.append(_SYNONYMS.get(tok, tok))
    return out


@dataclass
class Topic:
    id: str
    title: str
    category: str
    evidence: str
    tags: list[str]
    sources: list[str]
    related: list[str]
    body: str
    risk: str | None = None
    cautions: str | None = None
    file: str = ""
    _tok: dict[str, set[str]] = field(default_factory=dict, repr=False)

    def summary(self, n: int = 300) -> str:
        first = self.body.strip().split("\n\n")[0].replace("\n", " ").strip()
        return first if len(first) <= n else first[: n - 1].rsplit(" ", 1)[0] + "…"

    def brief(self) -> dict[str, Any]:
        out = {"id": self.id, "title": self.title, "category": self.category, "evidence": self.evidence}
        if self.risk:
            out["risk"] = self.risk
        return out


class KnowledgeBaseError(ValueError):
    pass


def _parse_topic_file(path: Path, category: str) -> list[Topic]:
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^=== ", text)
    topics: list[Topic] = []
    for block in blocks[1:]:
        lines = block.split("\n")
        tid = lines[0].strip()
        header: dict[str, str] = {}
        i = 1
        while i < len(lines) and lines[i].strip():
            key, sep, val = lines[i].partition(":")
            if not sep:
                raise KnowledgeBaseError(f"{path.name}:{tid}: bad header line {lines[i]!r}")
            header[key.strip().lower()] = val.strip()
            i += 1
        body_lines, risk, cautions = [], None, None
        for line in lines[i + 1:]:
            m = re.match(r"^(risk|cautions):\s*(.*)$", line)
            if m:
                if m.group(1) == "risk":
                    risk = m.group(2).strip()
                else:
                    cautions = m.group(2).strip()
            else:
                body_lines.append(line)
        missing = [k for k in REQUIRED_KEYS if k not in header]
        if missing:
            raise KnowledgeBaseError(f"{path.name}:{tid}: missing header keys {missing}")

        def csv(v: str) -> list[str]:
            return [x.strip() for x in v.split(",") if x.strip()]

        topics.append(Topic(
            id=tid, title=header["title"], category=category, evidence=header["evidence"],
            tags=csv(header["tags"]), sources=csv(header["sources"]), related=csv(header["related"]),
            body="\n".join(body_lines).strip(), risk=risk, cautions=cautions, file=path.name,
        ))
    return topics


class KnowledgeBase:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.topics: dict[str, Topic] = {}
        self.categories: dict[str, list[str]] = {}
        for path in sorted((data_dir / "topics").glob("*.md")):
            category = re.sub(r"^\d+_", "", path.stem).replace("_", "-")
            for t in _parse_topic_file(path, category):
                if t.id in self.topics:
                    raise KnowledgeBaseError(f"duplicate topic id {t.id!r} ({path.name} and {self.topics[t.id].file})")
                self.topics[t.id] = t
                self.categories.setdefault(category, []).append(t.id)
        self.sources: dict[str, dict[str, Any]] = {
            k: v for k, v in self._json("sources.json").items() if not k.startswith("_")
        }
        self.chakras: list[dict[str, Any]] = self._json("chakras.json")["chakras"]
        self.chakras_note: str = self._json("chakras.json")["_note"]
        self.glossary: dict[str, str] = self._json("glossary.json")["terms"]
        self.timeline: list[dict[str, Any]] = sorted(self._json("timeline.json")["events"], key=lambda e: e["year"])
        self.crisis: dict[str, Any] = self._json("crisis.json")
        for t in self.topics.values():
            t._tok = {
                "title": set(tokens(t.title)), "id": set(tokens(t.id.replace("-", " "))),
                "tags": set(tokens(" ".join(t.tags))), "body": set(tokens(t.body)),
            }

    def _json(self, name: str) -> dict[str, Any]:
        return json.loads((self.data_dir / name).read_text(encoding="utf-8"))

    # ---------- validation ----------
    def validate(self) -> list[str]:
        """Return a list of problems (empty means the knowledge base is consistent)."""
        problems: list[str] = []
        for t in self.topics.values():
            if t.evidence not in EVIDENCE_LEVELS:
                problems.append(f"{t.id}: unknown evidence {t.evidence!r}")
            if t.risk is not None and t.risk not in RISK_LEVELS:
                problems.append(f"{t.id}: unknown risk {t.risk!r}")
            if t.risk == "high" and not t.cautions:
                problems.append(f"{t.id}: high-risk topic has no cautions")
            if not t.sources:
                problems.append(f"{t.id}: no sources")
            if len(t.body) < 60:
                problems.append(f"{t.id}: body too short")
            for s in t.sources:
                if s not in self.sources:
                    problems.append(f"{t.id}: unknown source {s!r}")
            for r in t.related:
                if r not in self.topics:
                    problems.append(f"{t.id}: related topic {r!r} does not exist")
                if r == t.id:
                    problems.append(f"{t.id}: relates to itself")
        for sid, s in self.sources.items():
            if s.get("check") not in SOURCE_CHECKS:
                problems.append(f"source {sid}: bad check {s.get('check')!r}")
            if not s.get("citation"):
                problems.append(f"source {sid}: no citation")
            if s.get("check") == "registry" and not (s.get("doi") or s.get("pmid")):
                problems.append(f"source {sid}: registry-checked but no doi/pmid")
            if s.get("check") == "web" and not s.get("url"):
                problems.append(f"source {sid}: web-checked but no url")
        used = {s for t in self.topics.values() for s in t.sources}
        used |= {s for e in self.timeline for s in e.get("sources", [])} | set(self._json("chakras.json")["source_ids"])
        for sid in self.sources:
            if sid not in used:
                problems.append(f"source {sid}: never cited")
        for e in self.timeline:
            for tid in e.get("topics", []):
                if tid not in self.topics:
                    problems.append(f"timeline {e['label']}: unknown topic {tid!r}")
            for s in e.get("sources", []):
                if s not in self.sources:
                    problems.append(f"timeline {e['label']}: unknown source {s!r}")
        for c in self.chakras:
            for k in ("id", "name", "location", "petals", "element", "seed_syllable", "presiding_deity", "traditional_notes", "modern_associations"):
                if k not in c:
                    problems.append(f"chakra {c.get('id')}: missing {k}")
        return problems

    # ---------- lookups ----------
    def get(self, topic_id: str) -> Topic | None:
        key = topic_id.strip().lower().replace("_", "-").replace(" ", "-")
        return self.topics.get(key)

    def suggest(self, query: str, n: int = 5) -> list[str]:
        q = set(tokens(query))
        scored = sorted(self.topics.values(), key=lambda t: -len(q & (t._tok["id"] | t._tok["title"])))
        return [t.id for t in scored[:n] if q & (t._tok["id"] | t._tok["title"])]

    def _idf(self, tok: str) -> float:
        """Rarer words count for more: 'kundalini' is in most topics and tells us little."""
        if not hasattr(self, "_df"):
            df: dict[str, int] = {}
            for t in self.topics.values():
                for tk in set().union(*t._tok.values()):
                    df[tk] = df.get(tk, 0) + 1
            self._df = df
        return math.log((len(self.topics) + 1) / (1 + self._df.get(tok, 0))) + 0.3

    def search(self, query: str, category: str | None = None, evidence: str | None = None, limit: int = 8) -> list[tuple[float, Topic]]:
        q = tokens(query)
        if not q:
            return []
        qset = set(q)
        raw = "-".join(re.findall(r"[a-z0-9]+", normalise(query)))
        qnorm = " ".join(q)
        results: list[tuple[float, Topic]] = []
        for t in self.topics.values():
            if category and t.category != category:
                continue
            if evidence and t.evidence != evidence:
                continue
            score = 0.0
            for tok in qset:
                w = self._idf(tok)
                if tok in t._tok["id"]:
                    score += 6 * w
                if tok in t._tok["title"]:
                    score += 5 * w
                if tok in t._tok["tags"]:
                    score += 3 * w
                if tok in t._tok["body"]:
                    score += 1 * w
            if not score:
                continue
            covered = sum(1 for tok in qset if any(tok in t._tok[k] for k in t._tok))
            score *= 0.5 + covered / len(qset)
            if raw == t.id:
                score += 60
            elif len(raw) > 5 and (raw in t.id or t.id in raw):
                score += 12
            if qnorm and qnorm in " ".join(tokens(t.title)):
                score += 8
            results.append((score, t))
        results.sort(key=lambda x: (-x[0], x[1].id))
        return results[:limit]

    def related_graph(self, topic_id: str, depth: int = 1) -> dict[str, list[str]]:
        seen: dict[str, list[str]] = {}
        frontier = [topic_id]
        for _ in range(depth):
            nxt: list[str] = []
            for tid in frontier:
                t = self.topics.get(tid)
                if not t or tid in seen:
                    continue
                seen[tid] = list(t.related)
                nxt.extend(t.related)
            frontier = nxt
        return seen


@lru_cache(maxsize=1)
def load_kb() -> KnowledgeBase:
    kb = KnowledgeBase()
    problems = kb.validate()
    if problems:
        raise KnowledgeBaseError("knowledge base invalid:\n  " + "\n  ".join(problems))
    return kb


if __name__ == "__main__":
    kb = KnowledgeBase()
    probs = kb.validate()
    print(f"{len(kb.topics)} topics in {len(kb.categories)} categories, {len(kb.sources)} sources, {len(probs)} problems")
    for p in probs:
        print("  -", p)
    raise SystemExit(1 if probs else 0)
