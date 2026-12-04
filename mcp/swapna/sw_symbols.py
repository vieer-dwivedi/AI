"""Dream-symbol dictionary and detector for the Swapna Shastra MCP.

Symbols live in data/symbols/*.txt (one per line, nine ' | '-separated fields, see the header comments in those
files) and multi-element rules in data/combos.txt. This module loads them, validates them, and finds them in free
text, in English, Hindi / Marathi (Devanagari) and common transliterations.
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from typing import Optional

from sw_core import DATA_DIR, KnowledgeError, Sources, normalize

VERDICTS = ("shubha", "ashubha", "mixed", "unclassed")
SEVERITIES = ("info", "caution", "strong")
GROUPS = ("animal", "nature", "body", "person", "event", "act", "object", "food", "place", "modern")
OUTCOMES = (
    "wealth", "kingship", "son", "wife", "learning", "health", "cure", "long-life", "victory", "renown", "fortune",
    "prosperity", "danger", "disease", "sorrow", "loss", "death-omen", "disgrace", "difficulty",
)

_DEV = "\u0900-\u097F"
_NEGATORS = re.compile(r"(?:\b(?:no|not|never|without|nothing|neither|nor|wasn't|weren't|didn't|don't|did not|was not)\b|n't)[^.;!?]{0,18}$")

# phrases that would otherwise trigger a symbol by accident
_NOISE_PHRASES = (
    "fell asleep", "fall asleep", "falling asleep", "falls asleep", "fell back asleep", "fall in love", "fell in love",
    "falling in love", "fall back asleep", "fell into a deep sleep", "woke up", "wake up", "woken up",
)


@dataclass(frozen=True)
class Symbol:
    id: str
    name: str
    aliases: tuple
    group: str
    verdict: str
    outcomes: tuple
    classical: tuple  # ((source_key, text), ...)
    popular: str
    psych: str

    def to_dict(self, sources: Optional[Sources] = None, full: bool = True) -> dict:
        d = {"id": self.id, "name": self.name, "group": self.group, "classical_verdict": self.verdict}
        if self.outcomes:
            d["outcomes"] = list(self.outcomes)
        d["classical_readings"] = [
            {"source": (sources.short(k) if sources else k), "source_key": k, "reading": t} for k, t in self.classical
        ]
        if not self.classical:
            d["classical_note"] = "No reading was found in the classical texts read for this server."
        if self.popular:
            d["popular_reading"] = self.popular
            d["popular_label"] = "popular dream dictionaries; not traced to the classical texts"
        if self.psych:
            d["psychological_reading"] = self.psych
        if full:
            d["aliases"] = list(self.aliases)
        return d


@dataclass(frozen=True)
class Combo:
    id: str
    groups: tuple  # tuple of tuples of terms
    verdict: str
    severity: str
    text: str
    sources: tuple


def _split(line: str, n: int, origin: str, lineno: int) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=\s)\|(?=\s)", line)]
    if len(parts) != n:
        raise KnowledgeError(f"{origin}:{lineno}: expected {n} fields separated by ' | ', got {len(parts)}: {line[:80]!r}")
    return parts


def load_symbols(directory: Optional[str] = None) -> list[Symbol]:
    directory = directory or os.path.join(DATA_DIR, "symbols")
    out: list[Symbol] = []
    seen: set[str] = set()
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(directory, fname), encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                sid, name, aliases, group, verdict, outcomes, classical, popular, psych = _split(line, 9, fname, lineno)
                if not re.fullmatch(r"[a-z][a-z0-9_]*", sid):
                    raise KnowledgeError(f"{fname}:{lineno}: bad symbol id {sid!r}")
                if sid in seen:
                    raise KnowledgeError(f"{fname}:{lineno}: duplicate symbol id {sid}")
                seen.add(sid)
                if verdict not in VERDICTS:
                    raise KnowledgeError(f"{fname}:{lineno}: {sid}: bad verdict {verdict!r}")
                if group not in GROUPS:
                    raise KnowledgeError(f"{fname}:{lineno}: {sid}: bad group {group!r}")
                outs = tuple(o.strip() for o in outcomes.split(",") if o.strip())
                for o in outs:
                    if o not in OUTCOMES:
                        raise KnowledgeError(f"{fname}:{lineno}: {sid}: unknown outcome {o!r}")
                cl: list[tuple[str, str]] = []
                for item in [c.strip() for c in classical.split(" ;; ") if c.strip()]:
                    m = re.match(r"([a-z0-9\-]+):\s+(.*)$", item)
                    if not m:
                        raise KnowledgeError(f"{fname}:{lineno}: {sid}: bad classical item {item[:60]!r}")
                    cl.append((m.group(1), m.group(2)))
                if verdict != "unclassed" and not cl:
                    raise KnowledgeError(f"{fname}:{lineno}: {sid}: verdict {verdict} but no classical reading")
                if verdict == "unclassed" and cl and not all(k in ("bvp", "sushruta", "charaka", "agni", "hayanaratna", "padma") for k, _ in cl):
                    pass
                al = tuple(dict.fromkeys(a.strip() for a in aliases.split(",") if a.strip()))
                if not al:
                    raise KnowledgeError(f"{fname}:{lineno}: {sid}: no aliases")
                out.append(Symbol(sid, name, al, group, verdict, outs, tuple(cl), popular, psych))
    return out


def _terms(expr: str) -> tuple:
    return tuple(t.strip() for t in expr.split("/") if t.strip())


def load_combos(path: Optional[str] = None) -> list[Combo]:
    path = path or os.path.join(DATA_DIR, "combos.txt")
    out: list[Combo] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cid, req, verdict, severity, text, srcs = _split(line, 6, "combos.txt", lineno)
            if cid in seen:
                raise KnowledgeError(f"combos.txt:{lineno}: duplicate combo id {cid}")
            seen.add(cid)
            if verdict not in VERDICTS[:3]:
                raise KnowledgeError(f"combos.txt:{lineno}: {cid}: bad verdict {verdict!r}")
            if severity not in SEVERITIES:
                raise KnowledgeError(f"combos.txt:{lineno}: {cid}: bad severity {severity!r}")
            groups = []
            for g in req.split(" & "):
                g = g.strip().strip("()")
                terms = _terms(g)
                for t in terms:
                    if not (t.startswith("s:") or t.startswith("w:")):
                        raise KnowledgeError(f"combos.txt:{lineno}: {cid}: bad term {t!r}")
                groups.append(terms)
            out.append(Combo(cid, tuple(groups), verdict, severity, text, tuple(s.strip() for s in srcs.split(",") if s.strip())))
    return out


# --------------------------------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------------------------------
def _has_dev(s: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in s)


class SymbolIndex:
    def __init__(self, symbols: list[Symbol], combos: list[Combo]) -> None:
        self.symbols = {s.id: s for s in symbols}
        self.combos = combos
        self._patterns: list[tuple[int, str, str, re.Pattern]] = []  # (length, symbol id, alias, regex)
        for s in symbols:
            for alias in s.aliases:
                a = normalize(alias).strip()
                if not a:
                    continue
                if _has_dev(a):
                    right = rf"(?![{_DEV}])" if len(a) <= 3 else ""
                    pat = re.compile(rf"(?<![{_DEV}])" + re.escape(a) + right)
                else:
                    body = r"\s+".join(re.escape(p) for p in a.split())
                    pat = re.compile(rf"(?<![a-z0-9]){body}(?:s|es)?(?![a-z0-9])")
                self._patterns.append((len(a), s.id, a, pat))
        self._patterns.sort(key=lambda x: (-x[0], x[2]))

    # -- lookup by name ------------------------------------------------------------------------
    def get(self, sid: str) -> Symbol:
        return self.symbols[sid]

    def find_by_name(self, name: str, limit: int = 5) -> list[Symbol]:
        q = normalize(name).strip()
        if not q:
            return []
        exact: list[Symbol] = []
        for s in self.symbols.values():
            if q == s.id or q == normalize(s.name) or q in [normalize(a) for a in s.aliases]:
                exact.append(s)
        if exact:
            return exact[:limit]
        # alias-in-query (e.g. "snake bite")
        hits = self.detect(name)["symbols"]
        if hits:
            return [self.symbols[h["id"]] for h in hits[:limit]]
        # fuzzy
        keys: dict[str, str] = {}
        for s in self.symbols.values():
            keys[s.id] = s.id
            keys[normalize(s.name)] = s.id
            for a in s.aliases:
                keys[normalize(a)] = s.id
        near = difflib.get_close_matches(q, list(keys), n=limit * 2, cutoff=0.72)
        seen: list[str] = []
        for k in near:
            if keys[k] not in seen:
                seen.append(keys[k])
        return [self.symbols[i] for i in seen[:limit]]

    # -- detection -------------------------------------------------------------------------------
    def detect(self, text: str) -> dict:
        """Return {'symbols': [...], 'negated': [...], 'combos': [...], 'tokens': set}."""
        norm = normalize(text)
        for phrase in _NOISE_PHRASES:
            norm = norm.replace(phrase, " " * len(phrase))
        mask = [False] * len(norm)
        found: dict[str, dict] = {}
        negated: dict[str, str] = {}
        for _, sid, alias, pat in self._patterns:
            for m in pat.finditer(norm):
                a, b = m.span()
                if any(mask[a:b]):
                    continue
                for i in range(a, b):
                    mask[i] = True
                before = re.split(r"\b(?:but|however|though|although|yet|instead)\b|[,;.!?]", norm[max(0, a - 40):a])[-1]
                if _NEGATORS.search(before):
                    negated.setdefault(sid, alias)
                    continue
                if sid not in found:
                    found[sid] = {"id": sid, "matched": alias, "position": a, "count": 1}
                else:
                    found[sid]["count"] += 1
        ordered = sorted(found.values(), key=lambda d: d["position"])
        negated = {k: v for k, v in negated.items() if k not in found}
        words = set(re.findall(r"[a-z0-9\-]+|[\u0900-\u097F]+", norm))
        words |= {w.rstrip("s") for w in words if len(w) > 3}
        ids = {d["id"] for d in ordered}
        return {"symbols": ordered, "negated": [{"id": k, "matched": v} for k, v in negated.items()],
                "combos": self.match_combos(ids, words), "words": words}

    def match_combos(self, ids: set[str], words: set[str]) -> list[Combo]:
        hits: list[Combo] = []
        for c in self.combos:
            ok = True
            for group in c.groups:
                if not any((t[2:] in ids) if t.startswith("s:") else (t[2:] in words) for t in group):
                    ok = False
                    break
            if ok:
                hits.append(c)
        order = {"strong": 0, "caution": 1, "info": 2}
        hits.sort(key=lambda c: (order[c.severity], c.id))
        return hits

    # -- validation ------------------------------------------------------------------------------
    def validate(self, sources: Sources) -> list[str]:
        problems: list[str] = []
        for s in self.symbols.values():
            for k, _ in s.classical:
                if k not in sources:
                    problems.append(f"symbol {s.id}: unknown source key {k!r}")
        for c in self.combos:
            for g in c.groups:
                for t in g:
                    if t.startswith("s:") and t[2:] not in self.symbols:
                        problems.append(f"combo {c.id}: unknown symbol {t[2:]!r}")
            for k in c.sources:
                if k not in sources:
                    problems.append(f"combo {c.id}: unknown source key {k!r}")
        # alias collisions between different symbols (same normalised alias)
        seen: dict[str, str] = {}
        for s in self.symbols.values():
            for a in s.aliases:
                na = normalize(a)
                if na in seen and seen[na] != s.id:
                    problems.append(f"alias {na!r} used by both {seen[na]} and {s.id}")
                seen.setdefault(na, s.id)
        return problems
