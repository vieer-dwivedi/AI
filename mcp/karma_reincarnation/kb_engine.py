"""Knowledge-base engine for the Karma & Reincarnation MCP.

Pure standard library (no web, no database, no ML): the whole knowledge base is plain Python data in the
`data_*.py` modules, loaded once, validated, and indexed with a small BM25 search.

Entry = one unit of knowledge (a concept, tradition, text, thinker, practice, research finding, philosophical
problem, story, myth, glossary term, cosmology item). Every entry carries:
  kind        what sort of thing it is (see KINDS)
  traditions  tradition ids it belongs to (see data_traditions.py), may be empty for cross-cultural material
  confidence  how solid the statement is (see CONFIDENCE) so a client never mistakes a contested claim for a fact
  sources     bibliography ids (data_sources.py)
  related     ids of other entries (validated: a dangling link is a test failure)
"""

from __future__ import annotations

import importlib
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional

KINDS = (
    "tradition", "concept", "text", "thinker", "cosmology", "practice",
    "research", "problem", "story", "myth", "term",
)

# How much weight a statement can bear. Shown with every answer.
CONFIDENCE = {
    "textual": "Stated in the primary scriptures/texts of the tradition (what the tradition says, not whether it is true).",
    "scholarly_consensus": "Broad agreement among historians / philologists / academic specialists.",
    "tradition_internal": "Held by (some) followers or schools; later commentary or doctrinal development, not universal.",
    "disputed": "Scholars or schools genuinely disagree; read the entry for the positions.",
    "empirical_claim": "A claim about observable evidence; reported by researchers, not established science.",
    "empirical_critique": "Sceptical / methodological analysis of an empirical claim.",
    "modern_interpretation": "A modern reading, reform movement or popular synthesis.",
    "historical_fact": "A documented historical event, date, publication or survey result.",
    "myth_busting": "A common claim that is wrong or oversimplified, with the correction.",
}


@dataclass(frozen=True)
class Entry:
    id: str
    kind: str
    title: str
    summary: str
    body: str = ""
    traditions: tuple = ()
    tags: tuple = ()
    aliases: tuple = ()
    related: tuple = ()
    sources: tuple = ()
    confidence: str = "textual"

    def to_dict(self, full: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id, "kind": self.kind, "title": self.title, "summary": self.summary,
            "traditions": list(self.traditions), "confidence": self.confidence,
        }
        if full:
            d.update({"body": self.body, "aliases": list(self.aliases), "tags": list(self.tags),
                      "related": list(self.related), "sources": list(self.sources),
                      "confidence_meaning": CONFIDENCE.get(self.confidence, "")})
        return d


def E(id: str, kind: str, title: str, summary: str, body: str = "", traditions: Iterable[str] = (),
      tags: Iterable[str] = (), aliases: Iterable[str] = (), related: Iterable[str] = (),
      sources: Iterable[str] = (), confidence: str = "textual") -> Entry:
    """Short constructor used by the data modules."""
    return Entry(id, kind, title, summary.strip(), " ".join(body.split()) if body else "", tuple(traditions),
                 tuple(tags), tuple(aliases), tuple(related), tuple(sources), confidence)


KIND_WEIGHT = {"thinker": 0.55, "tradition": 0.9, "term": 0.95}


class KBError(ValueError):
    """Raised for a bad lookup; the server turns it into a clean tool error."""


# ------------------------------------------------------------------------------------------------------------
# text normalisation + BM25
# ------------------------------------------------------------------------------------------------------------
_SYN = {
    "kamma": "karma", "karman": "karma", "karmic": "karma", "karmas": "karma",
    "dhamma": "dharma", "nibbana": "nirvana", "nirvana": "nirvana",
    "reincarnation": "rebirth", "reincarnations": "rebirth", "transmigration": "rebirth", "metempsychosis": "rebirth",
    "punarjanma": "rebirth", "reborn": "rebirth", "rebirths": "rebirth", "palingenesis": "rebirth",
    "mukti": "moksha", "moksa": "moksha", "liberation": "moksha", "salvation": "moksha", "deliverance": "moksha",
    "anatman": "anatta", "nonself": "anatta", "atta": "atman",
    "sansara": "samsara", "vipaka": "phala", "vipak": "phala", "fruit": "phala", "fruits": "phala", "result": "phala", "results": "phala",
    "cetana": "intention", "cetanā": "intention", "volition": "intention",
    "hungry": "preta", "ghost": "preta", "ghosts": "preta", "peta": "preta",
    "dukkha": "duhkha", "suffering": "duhkha",
}
_STOP = frozenset("a an the of and or to in on for with is are was were be by as at it its this that these those from "
                  "what which who how why does do did can could should would about into than then there their they "
                  "i you me my we our your his her he she not no".split())


def fold(text: str) -> str:
    """Lowercase and strip diacritics: 'Nirvāṇa' -> 'nirvana'."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.lower().replace("ṭ", "t").replace("ḍ", "d")


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", fold(text)):
        if w in _STOP or len(w) < 2:
            continue
        w = _SYN.get(w, w)
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
            w = w[:-1]
        out.append(_SYN.get(w, w))
    return out


class Index:
    """Tiny BM25 index over entries (title x4, aliases x4, tags x3, summary x2, body x1)."""

    K1, B = 1.4, 0.75

    def __init__(self, entries: Iterable[Entry]):
        self.docs: dict[str, list[str]] = {}
        self.tf: dict[str, dict[str, int]] = {}
        self.df: dict[str, int] = defaultdict(int)
        for e in entries:
            toks = (tokens(e.title) * 4 + tokens(" ".join(e.aliases)) * 4 + tokens(" ".join(e.tags)) * 3
                    + tokens(e.summary) * 2 + tokens(e.body))
            self.docs[e.id] = toks
            counts: dict[str, int] = defaultdict(int)
            for t in toks:
                counts[t] += 1
            self.tf[e.id] = counts
            for t in counts:
                self.df[t] += 1
        self.n = max(1, len(self.docs))
        self.avg = sum(len(v) for v in self.docs.values()) / self.n if self.docs else 1.0

    def score(self, query_tokens: list[str]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        for qt in set(query_tokens):
            df = self.df.get(qt, 0)
            if not df:
                continue
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for did, counts in self.tf.items():
                f = counts.get(qt, 0)
                if f:
                    dl = len(self.docs[did])
                    scores[did] += idf * (f * (self.K1 + 1)) / (f + self.K1 * (1 - self.B + self.B * dl / self.avg))
        return scores


# ------------------------------------------------------------------------------------------------------------
# registry
# ------------------------------------------------------------------------------------------------------------
DATA_MODULES = [
    "data_sources", "data_traditions", "data_hindu", "data_buddhist", "data_jain_sikh", "data_other_traditions",
    "data_cosmology", "data_gaps_a", "data_gaps_b", "data_extra", "data_thinkers", "data_enrich", "data_research", "data_philosophy", "data_practices", "data_glossary", "data_myths",
    "data_frameworks", "data_compare", "data_timeline", "data_paths",
]


class KB:
    def __init__(self, modules: Iterable[str] = DATA_MODULES):
        self.entries: dict[str, Entry] = {}
        self.sources: dict[str, dict[str, Any]] = {}
        self.traditions: dict[str, dict[str, Any]] = {}
        self.frameworks: dict[str, dict[str, Any]] = {}
        self.positions: dict[str, dict[str, Any]] = {}
        self.timeline: list[dict[str, Any]] = []
        self.paths: dict[str, dict[str, Any]] = {}
        self.loaded_modules: list[str] = []
        for m in modules:
            try:
                mod = importlib.import_module(m)
            except ModuleNotFoundError as exc:  # a module not written yet (build in progress) is skipped, not fatal
                if exc.name == m:
                    continue
                raise
            self.loaded_modules.append(m)
            for e in getattr(mod, "ENTRIES", []):
                if e.id in self.entries:
                    raise KBError(f"duplicate entry id {e.id!r} (module {m})")
                self.entries[e.id] = e
            for sid, s in getattr(mod, "SOURCES", {}).items():
                if sid in self.sources:
                    raise KBError(f"duplicate source id {sid!r}")
                self.sources[sid] = s
            for tid, t in getattr(mod, "TRADITIONS", {}).items():
                self.traditions[tid] = t
            for fid, f in getattr(mod, "FRAMEWORKS", {}).items():
                if fid in self.frameworks:
                    raise KBError(f"duplicate framework id {fid!r}")
                self.frameworks[fid] = f
            for pid, p in getattr(mod, "POSITIONS", {}).items():
                self.positions[pid] = p
            self.timeline.extend(getattr(mod, "TIMELINE", []))
            for pid, p in getattr(mod, "STUDY_PATHS", {}).items():
                self.paths[pid] = p
        for m in self.loaded_modules:                      # optional ENRICH = {entry_id: extra detail appended to the body}
            for eid, extra in getattr(importlib.import_module(m), "ENRICH", {}).items():
                if eid not in self.entries:
                    raise KBError(f"ENRICH in {m} refers to unknown entry {eid!r}")
                e = self.entries[eid]
                self.entries[eid] = replace(e, body=(e.body + " " + " ".join(extra.split())).strip())
        for m in self.loaded_modules:                      # optional ALIASES = {entry_id: [extra search phrases]} (question-style phrasings)
            for eid, extra in getattr(importlib.import_module(m), "ALIASES", {}).items():
                if eid not in self.entries:
                    raise KBError(f"ALIASES in {m} refers to unknown entry {eid!r}")
                e = self.entries[eid]
                self.entries[eid] = replace(e, aliases=tuple(dict.fromkeys(e.aliases + tuple(extra))))
        self.timeline.sort(key=lambda ev: (ev["year"], ev["event"]))
        self.index = Index(self.entries.values())
        self.by_kind: dict[str, list[str]] = defaultdict(list)
        self.by_tradition: dict[str, list[str]] = defaultdict(list)
        self.by_tag: dict[str, list[str]] = defaultdict(list)
        self.by_term: dict[str, list[str]] = defaultdict(list)
        for e in self.entries.values():
            self.by_kind[e.kind].append(e.id)
            for t in e.traditions:
                self.by_tradition[t].append(e.id)
            for tag in e.tags:
                self.by_tag[fold(tag)].append(e.id)
            for name in (e.title, *e.aliases):
                self.by_term[fold(name).strip()].append(e.id)

    # ---- lookups -------------------------------------------------------------------------------------------
    def get(self, entry_id: str) -> Entry:
        e = self.entries.get(entry_id)
        if e is None:
            guess = [i for i in self.entries if entry_id.lower() in i.lower()][:5]
            hint = f" Did you mean: {', '.join(guess)}?" if guess else " Use search_knowledge to find an id."
            raise KBError(f"unknown entry id {entry_id!r}.{hint}")
        return e

    def titles(self, ids: Iterable[str]) -> list[dict[str, str]]:
        return [{"id": i, "title": self.entries[i].title, "kind": self.entries[i].kind} for i in ids if i in self.entries]

    def resolve_sources(self, ids: Iterable[str]) -> list[dict[str, Any]]:
        out = []
        for sid in ids:
            s = self.sources.get(sid)
            if s:
                out.append({"id": sid, **s})
        return out

    def search(self, query: str, kind: Optional[str] = None, tradition: Optional[str] = None,
               confidence: Optional[str] = None, tag: Optional[str] = None, limit: int = 8) -> list[tuple[float, Entry]]:
        q = query.strip()
        if not q:
            raise KBError("query is empty")
        qt = tokens(q)
        scores = self.index.score(qt) if qt else {}
        for eid in list(scores):                           # generic questions should not be answered by a biography first
            scores[eid] *= KIND_WEIGHT.get(self.entries[eid].kind, 1.0)
        fq = fold(q).strip()
        for eid in self.by_term.get(fq, []):          # exact title/alias hit
            scores[eid] = scores.get(eid, 0.0) + 25.0
        if fq in self.entries:
            scores[fq] = scores.get(fq, 0.0) + 40.0
        out = []
        for eid, sc in sorted(scores.items(), key=lambda kv: -kv[1]):
            e = self.entries[eid]
            if kind and e.kind != kind:
                continue
            if tradition and tradition not in e.traditions:
                continue
            if confidence and e.confidence != confidence:
                continue
            if tag and fold(tag) not in [fold(t) for t in e.tags]:
                continue
            out.append((sc, e))
            if len(out) >= max(1, min(limit, 50)):
                break
        return out

    # ---- integrity ------------------------------------------------------------------------------------------
    def validate(self) -> list[str]:
        errs: list[str] = []
        for e in self.entries.values():
            if e.kind not in KINDS:
                errs.append(f"{e.id}: bad kind {e.kind!r}")
            if e.confidence not in CONFIDENCE:
                errs.append(f"{e.id}: bad confidence {e.confidence!r}")
            if not re.fullmatch(r"[a-z0-9_]+", e.id):
                errs.append(f"{e.id}: id must be lowercase a-z 0-9 _")
            if len(e.summary) < 20:
                errs.append(f"{e.id}: summary too short")
            if len(e.summary) > 600:
                errs.append(f"{e.id}: summary too long ({len(e.summary)})")
            if e.kind != "term" and len(e.body) < 60:
                errs.append(f"{e.id}: body missing/short for kind {e.kind}")
            for t in e.traditions:
                if t not in self.traditions:
                    errs.append(f"{e.id}: unknown tradition {t!r}")
            for r in e.related:
                if r not in self.entries:
                    errs.append(f"{e.id}: dangling related {r!r}")
            for s in e.sources:
                if s not in self.sources:
                    errs.append(f"{e.id}: unknown source {s!r}")
        for fid, f in self.frameworks.items():
            for k in ("title", "description", "items"):
                if k not in f:
                    errs.append(f"framework {fid}: missing {k}")
            for t in f.get("traditions", []):
                if t not in self.traditions:
                    errs.append(f"framework {fid}: unknown tradition {t!r}")
            for s in f.get("sources", []):
                if s not in self.sources:
                    errs.append(f"framework {fid}: unknown source {s!r}")
            for r in f.get("related", []):
                if r not in self.entries:
                    errs.append(f"framework {fid}: dangling related {r!r}")
        for pid, p in self.positions.items():
            for t in p.get("views", {}):
                if t not in self.traditions:
                    errs.append(f"positions {pid}: unknown tradition {t!r}")
        for ev in self.timeline:
            for r in ev.get("related", []):
                if r not in self.entries:
                    errs.append(f"timeline {ev['year']} {ev['event'][:30]}: dangling related {r!r}")
        for pid, p in self.paths.items():
            for step in p.get("steps", []):
                for r in step.get("entries", []):
                    if r not in self.entries:
                        errs.append(f"path {pid}: dangling entry {r!r}")
        for tid, t in self.traditions.items():
            if "name" not in t or "summary" not in t:
                errs.append(f"tradition {tid}: needs name+summary")
        return errs

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "by_kind": {k: len(v) for k, v in sorted(self.by_kind.items())},
            "traditions": len(self.traditions), "frameworks": len(self.frameworks),
            "comparison_topics": len(self.positions), "timeline_events": len(self.timeline),
            "sources": len(self.sources), "study_paths": len(self.paths),
            "modules_loaded": self.loaded_modules,
        }


_KB: Optional[KB] = None


def get_kb() -> KB:
    global _KB
    if _KB is None:
        _KB = KB()
    return _KB
