"""Knowledge-base core for the Past-Life Regression (PLR) MCP.

Every piece of static knowledge is an `Entry`. Data modules (pl_history, pl_traditions, ...) build Entry lists;
this module registers them, checks them, and offers search / lookup.

Design rules of the whole server
  * Stance labels: every entry says whether a statement is a FACT (documented), a CLAIM (made by practitioners or
    researchers), a CRITIQUE (made by sceptics), or TRADITION (a religious / cultural teaching). The server never
    asserts that reincarnation is real or unreal; it reports who says what, and on what evidence.
  * No network: everything is local and deterministic.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

STANCES = ("fact", "claim", "critique", "tradition", "method", "guidance", "mixed")


@dataclass(frozen=True)
class Entry:
    id: str                      # unique, snake_case, prefixed by category e.g. "person_wambach"
    category: str                # history | person | tradition | technique | school | science | case | safety | theme | era | astro | glossary | book | org | faq | concept
    title: str
    summary: str                 # 1-3 sentences
    body: tuple = ()             # detail paragraphs / bullet strings
    tags: tuple = ()
    sources: tuple = ()          # human-readable citations
    stance: str = "mixed"
    extra: Optional[dict] = None  # structured payload (dates, scores, ...)

    def to_dict(self, full: bool = True) -> dict:
        d = {"id": self.id, "category": self.category, "title": self.title, "summary": self.summary}
        if full:
            if self.body:
                d["details"] = list(self.body)
            if self.tags:
                d["tags"] = list(self.tags)
            if self.sources:
                d["sources"] = list(self.sources)
            d["stance"] = self.stance
            if self.extra:
                d["data"] = self.extra
        return d


def E(id: str, category: str, title: str, summary: str, body=(), tags=(), sources=(), stance: str = "mixed", extra=None) -> Entry:
    """Terse constructor used by the data modules."""
    return Entry(id, category, title, summary, tuple(body), tuple(tags), tuple(sources), stance, extra)


# --------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------
class KnowledgeBaseError(Exception):
    pass


class KnowledgeBase:
    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}
        self._index_ready = False
        self._tf: dict[str, dict[str, float]] = {}
        self._df: dict[str, int] = {}
        self._len: dict[str, float] = {}
        self._avg_len = 1.0

    # -- loading ------------------------------------------------------------------------------
    def add(self, entries: Iterable[Entry]) -> None:
        for e in entries:
            if e.id in self._entries:
                raise KnowledgeBaseError(f"duplicate entry id: {e.id}")
            if e.stance not in STANCES:
                raise KnowledgeBaseError(f"entry {e.id}: bad stance {e.stance!r}")
            self._entries[e.id] = e
        self._index_ready = False

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, entry_id: str) -> Optional[Entry]:
        return self._entries.get(entry_id)

    def all(self) -> list[Entry]:
        return list(self._entries.values())

    def by_category(self, category: str) -> list[Entry]:
        return [e for e in self._entries.values() if e.category == category]

    def categories(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self._entries.values():
            out[e.category] = out.get(e.category, 0) + 1
        return dict(sorted(out.items()))

    # -- lookup by loose name ---------------------------------------------------------------------
    def find(self, name: str, category: Optional[str] = None) -> Optional[Entry]:
        """Resolve an id, exact title, or alias/tag to an entry. Falls back to best search hit when the match is strong."""
        if not name:
            return None
        key = norm(name)
        pool = self._entries.values() if category is None else self.by_category(category)
        pool = list(pool)
        for e in pool:  # exact id
            if e.id == name or norm(e.id) == key:
                return e
        for e in pool:  # exact title
            if norm(e.title) == key:
                return e
        for e in pool:  # alias via tags
            if key in {norm(t) for t in e.tags}:
                return e
        for e in pool:  # title contains / startswith
            nt = norm(e.title)
            if key in nt or (len(nt) > 3 and nt in key):
                return e
        hits = self.search(name, limit=1, category=category)
        if hits and hits[0]["score"] >= 4.0 and hits[0]["coverage"] >= 0.6:
            return self._entries[hits[0]["id"]]
        return None

    # -- search ---------------------------------------------------------------------------------
    def _build_index(self) -> None:
        self._tf.clear()
        self._df.clear()
        self._len.clear()
        total = 0.0
        for e in self._entries.values():
            weights: dict[str, float] = {}
            for field_text, w in ((e.title, 5.0), (" ".join(e.tags), 4.0), (e.summary, 2.0), (" ".join(e.body), 1.0), (e.category, 1.0)):
                for tok in tokens(field_text):
                    weights[tok] = weights.get(tok, 0.0) + w
            self._tf[e.id] = weights
            ln = sum(weights.values())
            self._len[e.id] = ln
            total += ln
            for tok in weights:
                self._df[tok] = self._df.get(tok, 0) + 1
        self._avg_len = total / max(1, len(self._entries))
        self._index_ready = True

    def search(self, query: str, limit: int = 10, category: Optional[str] = None) -> list[dict]:
        if not self._index_ready:
            self._build_index()
        q_tokens = expand_query(tokens(query))
        if not q_tokens:
            return []
        n_docs = len(self._entries)
        results = []
        for e in self._entries.values():
            if category and e.category != category:
                continue
            tf = self._tf[e.id]
            score = 0.0
            matched = 0
            for tok, qw in q_tokens.items():
                f = tf.get(tok)
                if not f:
                    continue
                matched += 1
                idf = math.log(1 + (n_docs - self._df[tok] + 0.5) / (self._df[tok] + 0.5))
                k1, b = 1.4, 0.6
                denom = f + k1 * (1 - b + b * self._len[e.id] / self._avg_len)
                score += qw * idf * (f * (k1 + 1)) / denom
            if matched == 0:
                continue
            coverage = matched / len(q_tokens)
            score *= (0.5 + coverage)
            title_toks = set(tokens(e.title))
            if title_toks:
                in_title = sum(1 for t in q_tokens if t in title_toks) / len(q_tokens)
                score *= (1.0 + 0.6 * in_title)
            score *= _CAT_WEIGHT.get(e.category, 1.0)
            nt = norm(e.title)
            nq = norm(query)
            if nq and nq == nt:
                score += 10
            elif nq and nq in nt:
                score += 4
            results.append((score, e, coverage))
        results.sort(key=lambda t: (-t[0], t[1].id))
        out = []
        for score, e, cov in results[: max(1, limit)]:
            d = e.to_dict(full=False)
            d["score"] = round(score, 3)
            d["coverage"] = round(cov, 2)
            d["stance"] = e.stance
            out.append(d)
        return out


# --------------------------------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------------------------------
_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were", "it", "its", "this", "that",
    "with", "as", "by", "at", "be", "from", "about", "what", "how", "do", "does", "did", "can", "i", "you", "me", "my",
    "tell", "explain", "show", "give", "who", "which", "when", "why", "there", "their", "they", "them", "than", "then",
}

# loose synonyms so that natural-language queries hit the right entries
_SYN = {
    "plr": ["past", "life", "regression"],
    "pastlife": ["past", "life"],
    "reincarnation": ["rebirth", "reincarnation"],
    "rebirth": ["reincarnation", "rebirth"],
    "hypnosis": ["hypnosis", "hypnotic", "hypnotherapy"],
    "hypnotherapy": ["hypnosis", "hypnotherapy"],
    "false": ["false", "pseudomemory", "confabulation"],
    "fake": ["false", "fabricat"],
    "dangerous": ["risk", "safety", "adverse"],
    "danger": ["risk", "safety", "adverse"],
    "safe": ["safety", "risk"],
    "kids": ["child", "children"],
    "kid": ["child", "children"],
    "afterlife": ["between", "interlife", "bardo", "lbl"],
    "interlife": ["between", "lbl"],
    "lbl": ["between", "lives", "newton"],
    "qhht": ["cannon", "quantum", "healing"],
    "dmp": ["woolger", "deep", "memory"],
    "karma": ["karma", "karmic", "samskara"],
    "ketu": ["ketu", "south", "node"],
    "rahu": ["rahu", "north", "node"],
    "birthmark": ["birthmarks", "birthmark"],
    "phobia": ["phobia", "fear"],
    "script": ["induction", "script"],
    "sceptic": ["skeptic", "critique"],
    "skeptic": ["skeptic", "critique"],
    "skeptical": ["skeptic", "critique"],
    "proof": ["evidence", "verification"],
    "evidence": ["evidence", "verification", "study"],
    "buddhism": ["buddhist", "buddhism"],
    "hindu": ["hindu", "hinduism"],
    "jain": ["jain", "jainism"],
    "tibetan": ["tibetan", "bardo", "tulku"],
}


# reference-type categories rank a little lower than substantive ones for the same match
_CAT_WEIGHT = {"person": 1.2, "case": 1.1, "glossary": 0.7, "book": 0.6, "org": 0.6, "faq": 0.85, "history": 0.9, "school": 0.9}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _stem(t: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            if suf == "ies":
                return t[: -3] + "y"
            return t[: -len(suf)]
    return t


def tokens(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[a-z0-9]+", text.lower()):
        if raw in _STOP or len(raw) < 2:
            continue
        out.append(_stem(raw))
    return out


def expand_query(toks: list[str]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for t in toks:
        weights[t] = max(weights.get(t, 0.0), 1.0)
    raw_syn_keys = {_stem(k): k for k in _SYN}
    for t in list(toks):
        key = raw_syn_keys.get(t)
        if key:
            for s in _SYN[key]:
                st = _stem(s)
                weights[st] = max(weights.get(st, 0.0), 0.6)
    return weights


KB = KnowledgeBase()
