"""Knowledge-base core: loading, indexing, search, rendering and validation."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

import tantra_sanskrit as sk
from tdata.base import CATEGORIES
from tdata.sources import SOURCES

_MODULES = ["traditions", "philosophy", "texts", "deities", "bijas", "mantras", "mantra_theory", "yantras", "chakras", "rituals", "mudras", "people", "glossary", "sacred_time", "ethics", "supplement"]


# ------------------------------------------------------------------ folding
_PHON = {"ś": "sh", "ṣ": "sh", "ṛ": "ri", "ṝ": "ri", "ḷ": "li", "ḹ": "li", "ṃ": "m", "ṁ": "m", "ḥ": "h", "ṅ": "n", "ñ": "n", "ṭ": "t", "ḍ": "d", "ṇ": "n", "ā": "a", "ī": "i", "ū": "u"}


def fold(s: str) -> str:
    """Lowercase, strip diacritics with phonetic hints (ś -> sh)."""
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s).lower()
    out = []
    for ch in s:
        if ch in _PHON:
            out.append(_PHON[ch])
        else:
            d = unicodedata.normalize("NFD", ch)
            out.append("".join(c for c in d if not unicodedata.combining(c)))
    return "".join(out)


def loose(s: str) -> str:
    """Aggressive fold so that shakti/sakti/shakthi, hreem/hrim, krishna/krsna match."""
    t = fold(s)
    t = t.replace("w", "v").replace("z", "s").replace("ee", "i").replace("oo", "u").replace("aa", "a").replace("ii", "i").replace("uu", "u")
    t = re.sub(r"([bcdgjkptn])h", r"\1", t)      # aspirates
    t = t.replace("sh", "s").replace("ri", "r") if False else t.replace("sh", "s")
    t = t.replace("kṣ", "ks").replace("ksh", "ks").replace("x", "ks")
    t = re.sub(r"(.)\1+", r"\1", t)              # collapse doubles
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokens(s: str) -> list[str]:
    return [w for w in loose(s).split(" ") if w]


# ------------------------------------------------------------------ loading
def _flatten(v, depth=0) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return " ".join(f"{k} {_flatten(x, depth + 1)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return " ".join(_flatten(x, depth + 1) for x in v)
    return str(v)


class KB:
    def __init__(self):
        self.entries: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.by_cat: dict[str, list[dict]] = defaultdict(list)
        self._alias: dict[str, list[dict]] = defaultdict(list)
        self.problems: list[str] = []
        self._load()

    def _load(self):
        import importlib
        for name in _MODULES:
            mod = importlib.import_module(f"tdata.{name}")
            for e in mod.ENTRIES:
                if e["id"] in self.by_id:
                    self.problems.append(f"duplicate id {e['id']} ({name})")
                    continue
                self._decorate(e)
                self.entries.append(e)
                self.by_id[e["id"]] = e
                self.by_cat[e["cat"]].append(e)
        for e in self.entries:
            keys = {loose(e["title"]), loose(e["id"].replace("-", " "))}
            keys.update(loose(a) for a in e["aliases"])
            for k in keys:
                if k:
                    self._alias[k].append(e)
            e["_blob_title"] = loose(" ".join([e["title"], *e["aliases"], e["id"].replace("-", " ")]))
            e["_blob_tags"] = loose(" ".join(e["tags"]))
            e["_blob_sum"] = loose(e["summary"])
            e["_blob_facts"] = loose(_flatten(e["facts"]) + " " + (e.get("notes") or ""))

    def _decorate(self, e: dict):
        txt = e.get("text") or e.get("syllable")
        if txt:
            iast, _ = sk.to_iast(txt, "iast")
            e["iast"] = iast
            e["devanagari"] = sk.iast_to_deva(iast)

    # ---------------------------------------------------------- validation
    def validate(self) -> list[str]:
        probs = list(self.problems)
        for e in self.entries:
            for f in ("id", "cat", "title", "summary"):
                if not e.get(f):
                    probs.append(f"{e.get('id')}: missing {f}")
            if e["cat"] not in CATEGORIES:
                probs.append(f"{e['id']}: unknown category {e['cat']}")
            if e["confidence"] not in ("established", "traditional", "variant", "uncertain"):
                probs.append(f"{e['id']}: bad confidence {e['confidence']}")
            for r in e["related"]:
                if r not in self.by_id:
                    probs.append(f"{e['id']}: related id not found: {r}")
            for s in e["sources"]:
                if s not in SOURCES:
                    probs.append(f"{e['id']}: unknown source {s}")
        return probs

    # ---------------------------------------------------------- lookup
    def resolve(self, name: str, cat: str | None = None) -> dict | None:
        """Find one entry by id, title, alias, else best search hit."""
        if not name:
            return None
        n = name.strip()
        cand = self.by_id.get(n) or self.by_id.get(n.lower().replace(" ", "-"))
        if cand and (cat is None or cand["cat"] == cat):
            return cand
        k = loose(n)
        hits = [e for e in self._alias.get(k, []) if cat is None or e["cat"] == cat]
        if hits:
            hits.sort(key=lambda e: (e["confidence"] != "established", len(e["title"])))
            return hits[0]
        res = self.search(n, cat=cat, limit=1)
        return res[0][1] if res and res[0][0] >= 6 else None

    def suggest(self, name: str, cat: str | None = None, n: int = 5) -> list[str]:
        return [f"{e['id']} ({e['title']})" for _, e in self.search(name, cat=cat, limit=n)]

    # ---------------------------------------------------------- search
    def search(self, query: str, cat: str | None = None, tag: str | None = None, limit: int = 10) -> list[tuple[float, dict]]:
        q = loose(query)
        toks = [t for t in q.split(" ") if t]
        if not toks:
            return []
        scored: list[tuple[float, dict]] = []
        for e in self.entries:
            if cat and e["cat"] != cat:
                continue
            if tag and loose(tag) not in e["_blob_tags"]:
                continue
            s = 0.0
            title = e["_blob_title"]
            if q and q in self._alias and e in self._alias[q]:
                s += 40
            if q in title:
                s += 14
            for t in toks:
                if re.search(rf"(?<![a-z0-9]){re.escape(t)}", title):
                    s += 8
                if re.search(rf"(?<![a-z0-9]){re.escape(t)}", e["_blob_tags"]):
                    s += 4
                c = len(re.findall(rf"(?<![a-z0-9]){re.escape(t)}", e["_blob_sum"]))
                s += min(c, 3) * 2.5
                c = len(re.findall(rf"(?<![a-z0-9]){re.escape(t)}", e["_blob_facts"]))
                s += min(c, 4) * 1.0
            if len(toks) > 1 and q in e["_blob_sum"]:
                s += 6
            if len(toks) > 1 and q in e["_blob_facts"]:
                s += 3
            if s > 0:
                s += {"established": 0.3, "traditional": 0.2, "variant": 0.1, "uncertain": 0}[e["confidence"]]
                scored.append((s, e))
        scored.sort(key=lambda x: (-x[0], x[1]["title"]))
        return scored[:limit]

    # ---------------------------------------------------------- stats
    def counts(self) -> dict[str, int]:
        return {c: len(self.by_cat.get(c, [])) for c in CATEGORIES}


# ------------------------------------------------------------------ rendering
def _fmt(v, indent=0) -> str:
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        lines = []
        for k, x in v.items():
            if isinstance(x, (dict, list)):
                lines.append(f"{pad}- {k}:\n{_fmt(x, indent + 1)}")
            else:
                lines.append(f"{pad}- {k}: {x}")
        return "\n".join(lines)
    if isinstance(v, (list, tuple)):
        lines = []
        for x in v:
            if isinstance(x, (dict, list)):
                lines.append(f"{pad}-\n{_fmt(x, indent + 1)}")
            else:
                lines.append(f"{pad}- {x}")
        return "\n".join(lines)
    return str(v)


CONF_LABEL = {"established": "established (scholarly/textual consensus)", "traditional": "traditional (as asserted by the tradition)", "variant": "variant (differs between schools/texts)", "uncertain": "uncertain (dating/attribution disputed)"}


def render(kb: KB, e: dict, related: bool = True, sources: bool = True, facts: bool = True) -> str:
    out = [f"# {e['title']}", f"*Category: {e['cat']} | id: `{e['id']}` | confidence: {CONF_LABEL[e['confidence']]}*"]
    if e["aliases"]:
        out.append("Also known as: " + ", ".join(e["aliases"]))
    out.append("")
    out.append(e["summary"])
    if e.get("devanagari") and e.get("text"):
        out.append("")
        out.append(f"**IAST:** {e['iast']}")
        out.append(f"**Devanagari:** {e['devanagari']}")
    if facts and e["facts"]:
        out.append("")
        for k, v in e["facts"].items():
            if isinstance(v, (dict, list)):
                out.append(f"**{k}:**\n{_fmt(v, 0)}")
            else:
                out.append(f"**{k}:** {v}")
    if e.get("notes"):
        out.append("")
        out.append(f"> Note: {e['notes']}")
    if related and e["related"]:
        out.append("")
        out.append("Related: " + "; ".join(f"{kb.by_id[r]['title']} (`{r}`)" for r in e["related"] if r in kb.by_id))
    if sources and e["sources"]:
        out.append("")
        out.append("Sources:")
        for s in e["sources"]:
            out.append(f"- {SOURCES[s]['cite']} [{SOURCES[s]['kind']}]")
    return "\n".join(out)


def brief(e: dict, width: int = 160) -> str:
    s = e["summary"]
    s = s if len(s) <= width else s[: width - 1].rsplit(" ", 1)[0] + "…"
    return f"- **{e['title']}** (`{e['id']}`, {e['cat']}): {s}"


_KB: KB | None = None


def get_kb() -> KB:
    global _KB
    if _KB is None:
        _KB = KB()
    return _KB
