"""Knowledge-base core for the Swapna Shastra MCP.

Static knowledge lives in plain-text data files, so it can be read, diffed and corrected without touching code:

  data/sources.json        bibliography; every entry says HOW it was checked (registry / web / reference)
  data/topics/*.md         long-form topics   (=== id blocks with a small header, then paragraphs / bullets)
  data/symbols/*.txt       the dream-symbol dictionary (one symbol per line, see sw_symbols.py)
  data/combos.txt          multi-element rules ("south & donkey") with severity
  data/cases.md            famous dreams from scripture, epics and history (same block format as topics)

Design rules of the whole server
  * Every statement carries a STANCE so nobody mistakes a tradition for a finding:
      text       what a named classical text says (a translation, not an endorsement)
      tradition  a cultural / religious teaching or popular practice
      claim      something practitioners or researchers assert
      science    a result or model from sleep / dream research
      critique   a sceptical or historical-critical point
      method     a procedure (how to do something)
      guidance   safety or usage guidance written for this server
      legend     a story, anecdote or biographical report whose accuracy is not guaranteed
  * The server never claims that dreams predict the future. It reports who says what, in which text, and what
    modern research says.
  * No network at run time: everything is local and deterministic.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

STANCES = ("text", "tradition", "claim", "science", "critique", "method", "guidance", "legend", "mixed")

CATEGORIES = (
    "foundations", "vedic", "purana", "ayurveda", "jyotish", "timing", "remedy", "world", "psychology",
    "science", "lucid", "case", "safety", "glossary", "faq", "practice", "theory",
)

CHECK_LEVELS = ("registry", "web", "reference")


class KnowledgeError(Exception):
    """Raised for malformed data files or unknown ids."""


# --------------------------------------------------------------------------------------------------
# text normalisation (shared by search and symbol matching)
# --------------------------------------------------------------------------------------------------
_IAST = str.maketrans({
    "ā": "a", "Ā": "a", "ī": "i", "Ī": "i", "ū": "u", "Ū": "u", "ṛ": "r", "Ṛ": "r", "ṝ": "r", "ḷ": "l",
    "ṣ": "s", "Ṣ": "s", "ś": "s", "Ś": "s", "ṇ": "n", "Ṇ": "n", "ṭ": "t", "Ṭ": "t", "ḍ": "d", "Ḍ": "d",
    "ñ": "n", "ṅ": "n", "ṃ": "m", "ṁ": "m", "ḥ": "h", "é": "e", "è": "e", "ö": "o", "ü": "u", "’": "'",
    "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
})

_TOKEN = re.compile(r"[a-z0-9]+|[\u0900-\u097F]+")


def normalize(text: str) -> str:
    """Lower-case and fold Sanskrit diacritics to ASCII; Devanagari is left untouched."""
    return (text or "").translate(_IAST).lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


_STOP = frozenset(
    "a an and are as at be by for from has have in is it of on or that the this to was were with i me my we our you your "
    "he she they them his her their its not no but if then so do did does am been being into out up down over under about".split()
)


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOP and (len(t) > 1 or "\u0900" <= t[0] <= "\u097F")]


# --------------------------------------------------------------------------------------------------
# Hindi / Marathi query support: Devanagari stems -> English search words
# --------------------------------------------------------------------------------------------------
DEVANAGARI_TERMS = {
    "स्वप्न": "dream svapna swapna", "सपन": "dream svapna", "सपना": "dream svapna", "सपने": "dream svapna",
    "शास्त्र": "shastra", "फल": "result phala", "शुभ": "auspicious shubha", "अशुभ": "inauspicious ashubha",
    "उपाय": "remedy parihara", "परिहार": "remedy parihara", "दुःस्वप्न": "bad dream duhsvapna nightmare", "दुस्वप्न": "bad dream duhsvapna nightmare",
    "बुरा": "bad inauspicious nightmare", "वाईट": "bad inauspicious nightmare", "डरावन": "nightmare fear", "भीती": "fear nightmare",
    "प्रहर": "prahar watch night timing", "ब्रह्म": "brahma muhurta dawn", "मुहूर्त": "muhurta dawn", "सुबह": "dawn morning", "सकाळ": "dawn morning",
    "समय": "timing time night", "वेळ": "timing time night", "आयुर्वेद": "ayurveda", "चरक": "charaka", "सुश्रुत": "sushruta",
    "पुराण": "purana", "अग्नि": "agni purana", "ब्रह्मवैवर्त": "brahmavaivarta", "पद्म": "padma purana", "ज्योतिष": "jyotish astrology tajika",
    "निद्रा": "nidra sleep", "नींद": "sleep nidra", "झोप": "sleep nidra", "मंत्र": "mantra remedy", "दोष": "dosha", "वात": "vata dosha", "पित्त": "pitta dosha", "कफ": "kapha dosha",
    "मृत्यु": "death omen", "मौत": "death omen", "भविष्य": "future prediction precognition", "सच": "come true prediction", "खरे": "come true prediction",
    "जागृत": "waking jagrat", "सुषुप्ति": "deep sleep sushupti", "तुरीय": "turiya four states", "माण्डूक्य": "mandukya", "उपनिषद": "upanishad",
    "स्पष्ट": "lucid", "ल्युसिड": "lucid", "योग": "yoga dream yoga", "वेद": "veda vedic", "ऋग्वेद": "rigveda", "अथर्ववेद": "atharvaveda",
    "रामायण": "ramayana", "जैन": "jain", "बौद्ध": "buddhist", "इस्लाम": "islamic", "कुरान": "islamic", "मनोविज्ञान": "psychology", "फ्रायड": "freud", "युंग": "jung",
    "विज्ञान": "science", "सुरक्षा": "safety", "डर": "fear nightmare", "पूर्वज": "ancestor pitri", "पितर": "ancestor pitri", "पितृ": "ancestor pitri",
    "डायरी": "journal", "सूची": "glossary", "शब्द": "glossary terms", "कथा": "case story", "प्रसिद्ध": "famous case",
}


def expand_devanagari(query: str) -> list[str]:
    """Extra English search words for Devanagari words in a query (prefix match on stems)."""
    out: list[str] = []
    for tok in re.findall(r"[\u0900-\u097F]+", query or ""):
        for stem, words in DEVANAGARI_TERMS.items():
            if tok.startswith(stem) or (len(tok) >= 3 and stem.startswith(tok)):
                out.extend(words.split())
    return out


# --------------------------------------------------------------------------------------------------
# entries
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    id: str
    category: str
    title: str
    summary: str
    body: tuple = ()
    tags: tuple = ()
    sources: tuple = ()
    stance: str = "mixed"
    related: tuple = ()

    def to_dict(self, full: bool = True) -> dict:
        d = {"id": self.id, "category": self.category, "title": self.title, "summary": self.summary, "stance": self.stance}
        if full:
            if self.body:
                d["details"] = list(self.body)
            if self.tags:
                d["tags"] = list(self.tags)
            if self.sources:
                d["sources"] = list(self.sources)
            if self.related:
                d["related"] = list(self.related)
        return d


def parse_blocks(text: str, origin: str = "?") -> list[Entry]:
    """Parse '=== id' blocks.

    Header lines are 'key: value' (title, category, stance, tags, sources, related, summary) up to the first blank
    line; the rest is the body. If no 'summary:' header is given, the first paragraph becomes the summary and the
    remaining paragraphs / bullets are the details.
    """
    entries: list[Entry] = []
    chunks = re.split(r"(?m)^===[ \t]+", text)
    for chunk in chunks[1:]:
        lines = chunk.split("\n")
        eid = lines[0].strip()
        if not eid or not re.fullmatch(r"[a-z0-9][a-z0-9_\-]*", eid):
            raise KnowledgeError(f"{origin}: bad entry id {eid!r}")
        header: dict[str, str] = {}
        i = 1
        while i < len(lines) and lines[i].strip():
            m = re.match(r"([a-z]+):\s*(.*)$", lines[i])
            if not m:
                raise KnowledgeError(f"{origin}: entry {eid}: bad header line {lines[i]!r}")
            header[m.group(1)] = m.group(2).strip()
            i += 1
        body_text = "\n".join(lines[i:]).strip()
        paras = [p.strip() for p in re.split(r"\n\s*\n", body_text) if p.strip()]
        items: list[str] = []
        for p in paras:
            if all(l.lstrip().startswith("- ") for l in p.split("\n")):
                items.extend(l.strip()[2:].strip() for l in p.split("\n"))
            else:
                items.append(" ".join(l.strip() for l in p.split("\n")))
        summary = header.get("summary")
        if summary is None:
            if not items:
                raise KnowledgeError(f"{origin}: entry {eid}: empty")
            summary, items = items[0], items[1:]
        for req in ("title", "category", "stance"):
            if req not in header:
                raise KnowledgeError(f"{origin}: entry {eid}: missing header '{req}'")
        if header["category"] not in CATEGORIES:
            raise KnowledgeError(f"{origin}: entry {eid}: unknown category {header['category']!r}")
        if header["stance"] not in STANCES:
            raise KnowledgeError(f"{origin}: entry {eid}: unknown stance {header['stance']!r}")

        def lst(key: str) -> tuple:
            return tuple(x.strip() for x in header.get(key, "").split(",") if x.strip())

        entries.append(Entry(eid, header["category"], header["title"], summary, tuple(items), lst("tags"),
                             lst("sources"), header["stance"], lst("related")))
    return entries


# --------------------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------------------
class Sources:
    def __init__(self, path: Optional[str] = None) -> None:
        path = path or os.path.join(DATA_DIR, "sources.json")
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        self.checks: dict[str, str] = raw.pop("_checks", {})
        self.items: dict[str, dict] = raw
        for key, item in self.items.items():
            if item.get("check") not in CHECK_LEVELS:
                raise KnowledgeError(f"source {key}: bad check level {item.get('check')!r}")
            if "citation" not in item:
                raise KnowledgeError(f"source {key}: no citation")

    def get(self, key: str) -> dict:
        if key not in self.items:
            raise KnowledgeError(f"unknown source key: {key}")
        return {"key": key, **self.items[key], "check_meaning": self.checks.get(self.items[key]["check"], "")}

    def short(self, key: str) -> str:
        item = self.items.get(key)
        if not item:
            return key
        return item.get("short") or item["citation"][:70]

    def cite(self, key: str) -> str:
        return self.items[key]["citation"] if key in self.items else key

    def __contains__(self, key: str) -> bool:
        return key in self.items

    def keys(self) -> list[str]:
        return list(self.items)


# --------------------------------------------------------------------------------------------------
# knowledge base with BM25 search
# --------------------------------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}
        self._ready = False
        self._tf: dict[str, dict[str, float]] = {}
        self._df: dict[str, int] = {}
        self._len: dict[str, float] = {}
        self._avg = 1.0
        self._vocab: list[str] = []

    def add(self, entries: Iterable[Entry]) -> None:
        for e in entries:
            if e.id in self._entries:
                raise KnowledgeError(f"duplicate entry id: {e.id}")
            self._entries[e.id] = e
        self._ready = False

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, eid: str) -> Entry:
        if eid in self._entries:
            return self._entries[eid]
        # forgiving lookup: case, spaces, hyphens
        key = re.sub(r"[\s\-]+", "_", eid.strip().lower())
        for k, e in self._entries.items():
            if k.replace("-", "_") == key:
                return e
        raise KnowledgeError(f"unknown topic id {eid!r}. Use search_knowledge or list_topics to find ids.")

    def has(self, eid: str) -> bool:
        return eid in self._entries

    def all(self) -> list[Entry]:
        return list(self._entries.values())

    def by_category(self, category: str) -> list[Entry]:
        return [e for e in self._entries.values() if e.category == category]

    def categories(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self._entries.values():
            out[e.category] = out.get(e.category, 0) + 1
        return dict(sorted(out.items()))

    # -- index ----------------------------------------------------------------------------------
    def _build(self) -> None:
        self._tf, self._df, self._len = {}, {}, {}
        for e in self._entries.values():
            weighted: dict[str, float] = {}
            for text, w in ((e.title, 4.0), (" ".join(e.tags), 3.0), (e.summary, 2.0), (" ".join(e.body), 1.0), (e.id.replace("_", " "), 3.0)):
                for t in content_tokens(text):
                    weighted[t] = weighted.get(t, 0.0) + w
            self._tf[e.id] = weighted
            self._len[e.id] = sum(weighted.values()) or 1.0
            for t in weighted:
                self._df[t] = self._df.get(t, 0) + 1
        self._avg = sum(self._len.values()) / max(1, len(self._len))
        self._vocab = sorted(self._df)
        self._ready = True

    def search(self, query: str, category: Optional[str] = None, limit: int = 8, stance: Optional[str] = None) -> list[tuple[float, Entry]]:
        if not self._ready:
            self._build()
        q = content_tokens(query)
        q = [t for t in q if not ("\u0900" <= t[0] <= "\u097F")] + expand_devanagari(query)
        q = list(dict.fromkeys(q))
        if not q:
            return []
        # typo tolerance: replace unknown words by their closest vocabulary word
        fixed: list[str] = []
        for t in q:
            if t in self._df or len(t) < 5:
                fixed.append(t)
                continue
            near = difflib.get_close_matches(t, self._vocab, n=1, cutoff=0.82)
            fixed.append(near[0] if near else t)
        q = list(dict.fromkeys(fixed))
        n = len(self._entries)
        k1, b = 1.4, 0.7
        out: list[tuple[float, Entry]] = []
        qnorm = normalize(query).strip()
        for eid, e in self._entries.items():
            if category and e.category != category:
                continue
            if stance and e.stance != stance:
                continue
            tf = self._tf[eid]
            score = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    # light prefix match for plurals / inflections
                    f = max((v for tok, v in tf.items() if len(t) > 3 and (tok.startswith(t) or t.startswith(tok)) and abs(len(tok) - len(t)) <= 2), default=0.0) * 0.6
                    if not f:
                        continue
                idf = math.log(1 + (n - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5))
                score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * self._len[eid] / self._avg))
            if score and qnorm and (qnorm in normalize(e.title) or qnorm == e.id.replace("_", " ")):
                score *= 1.6
            if score > 0:
                out.append((score, e))
        out.sort(key=lambda x: (-x[0], x[1].id))
        return out[:limit]

    # -- validation -----------------------------------------------------------------------------
    def validate(self, sources: Optional[Sources] = None) -> list[str]:
        problems: list[str] = []
        for e in self._entries.values():
            for r in e.related:
                if r not in self._entries:
                    problems.append(f"{e.id}: related id {r!r} does not exist")
            if sources is not None:
                for s in e.sources:
                    if s not in sources:
                        problems.append(f"{e.id}: source key {s!r} not in sources.json")
            if len(e.summary) < 20:
                problems.append(f"{e.id}: summary too short")
        return problems


def load_topic_files(directory: Optional[str] = None, extra_files: Iterable[str] = ()) -> list[Entry]:
    directory = directory or os.path.join(DATA_DIR, "topics")
    entries: list[Entry] = []
    files = sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".md")) if os.path.isdir(directory) else []
    for path in list(files) + list(extra_files):
        with open(path, encoding="utf-8") as fh:
            entries.extend(parse_blocks(fh.read(), origin=os.path.basename(path)))
    return entries
