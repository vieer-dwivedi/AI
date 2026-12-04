"""Knowledge-base engine for the Karma MCP server (pure Python, no MCP dependency, fully testable)."""

from __future__ import annotations

import difflib
from collections import Counter
from typing import Any

from karma_analogies import ANALOGIES
from karma_compare import DIMENSIONS, TYPES
from karma_concepts1 import CONCEPTS_1
from karma_concepts2 import CONCEPTS_2
from karma_faq import FAQS
from karma_glossary import GLOSSARY
from karma_jyotisha import CHECKLIST, CROSS_REFERENCE_NOTE, DISCLAIMER, MAPPINGS
from karma_practices import PRACTICES, SITUATIONS, STUDY_PATHS, THINKERS
from karma_schools import COMPARISON_QUESTIONS, DEBATES, SCHOOLS
from karma_sources import SOURCE_BY_ID, SOURCES
from karma_stories import STORIES
from karma_texts import TEXTS
from karma_util import BM25Index, best_snippet, flatten, normalize, tokenize

SERVER_VERSION = "1.0.0"
KIND_WEIGHT = {"concept": 1.15, "faq": 1.1, "debate": 1.05, "text": 1.0, "story": 1.0, "analogy": 1.0, "school": 0.95,
               "practice": 0.95, "situation": 0.95, "jyotisha": 1.0, "thinker": 0.8, "source": 0.65, "glossary": 0.6}
from karma_extra2 import EXTRA_CONCEPTS  # noqa: E402

CONCEPTS = CONCEPTS_1 + CONCEPTS_2 + EXTRA_CONCEPTS
KINDS = ["concept", "text", "faq", "story", "analogy", "school", "debate", "practice", "situation", "jyotisha", "glossary", "thinker", "source"]

SCRIPTURE_NOTE = (
    "Sanskrit/Pāli text is in IAST. Paraphrases are original summaries, not published translations. 'verification' says whether the wording "
    "was checked against an online page while building this server (verified_online), written from standard memory (recalled_standard) or only "
    "partly seen (fragment_online). Verify 'recalled_standard' items in a critical edition before publishing."
)


def _slug(text: str) -> str:
    return "".join(tokenize(text, keep_stop=True))


class KarmaKB:
    def __init__(self) -> None:
        self.concepts = {c["id"]: c for c in CONCEPTS}
        self.texts = {t["id"]: t for t in TEXTS}
        self.faqs = {f["id"]: f for f in FAQS}
        self.stories = {s["id"]: s for s in STORIES}
        self.analogies = {a["id"]: a for a in ANALOGIES}
        self.schools = {s["id"]: s for s in SCHOOLS}
        self.debates = {d["id"]: d for d in DEBATES}
        self.practices = {p["id"]: p for p in PRACTICES}
        self.situations = {s["id"]: s for s in SITUATIONS}
        self.mappings = {m["id"]: m for m in MAPPINGS}
        self.thinkers = {t["id"]: t for t in THINKERS}
        self.sources = SOURCE_BY_ID
        self.glossary = GLOSSARY

        self._concept_keys: dict[str, str] = {}
        for c in CONCEPTS:
            for k in [c["id"], c["term"], c["english"], *c.get("aliases", [])]:
                self._concept_keys.setdefault(_slug(k), c["id"])
        self._glossary_keys = {_slug(g["term"]): i for i, g in enumerate(GLOSSARY)}
        self._build_index()

    # ------------------------------------------------------------------ indexing
    def _build_index(self) -> None:
        docs: list[dict[str, str]] = []
        self._doc_meta: dict[str, dict[str, Any]] = {}

        def add(kind: str, rid: str, title: str, boosted: str, text: str, payload: dict[str, Any]) -> None:
            key = f"{kind}:{rid}"
            docs.append({"key": key, "boosted": f"{title} {boosted}", "text": text})
            self._doc_meta[key] = {"kind": kind, "id": rid, "title": title, "text": text, "payload": payload}

        for c in CONCEPTS:
            add("concept", c["id"], f'{c["term"]} ({c["english"]})', " ".join([c["id"], c["devanagari"], *c.get("aliases", [])]),
                flatten([c["summary"], c["explanation"], c["deep"], c["key_points"], c["misconceptions"], c["practical"]]), {})
        for t in TEXTS:
            add("text", t["id"], f'{t["ref"]} — {self.sources[t["work"]]["title"]}', " ".join([t["id"], *t["topics"]]),
                flatten([t["original"], t["paraphrase"], t["note"], t["topics"]]), {})
        for f in FAQS:
            add("faq", f["id"], f["q"], " ".join(f["tags"]), flatten([f["a"]]), {})
        for s in STORIES:
            add("story", s["id"], s["title"], " ".join(s["themes"]), flatten([s["summary"], s["karma_reading"], s["lessons"]]), {})
        for a in ANALOGIES:
            add("analogy", a["id"], a["name"], a["id"], flatten([a["image"], a["mapping"], a["attribution"], a["strengths"], a["limits"]]), {})
        for s in SCHOOLS:
            add("school", s["id"], s["name"], " ".join(s["figures"]), flatten([v for k, v in s.items() if k not in ("id", "name", "sources")]), {})
        for d in DEBATES:
            add("debate", d["id"], d["title"], d["id"], flatten([d["question"], d["positions"], d["assessment"], d["open_points"]]), {})
        for p in PRACTICES:
            add("practice", p["id"], p["name"], " ".join(p["targets"]), flatten([p["how"], p["why"], p["caution"], p["tradition"]]), {})
        for s in SITUATIONS:
            add("situation", s["id"], s["label"], s["id"], flatten([s["lenses"], s["classical_guidance"], s["cautions"], s["questions"]]), {})
        for m in MAPPINGS:
            add("jyotisha", m["id"], m["aspect"], m["maps_to"], flatten([m["how"], m["classical_basis"], m["caution"], m["status"]]), {})
        for i, g in enumerate(GLOSSARY):
            add("glossary", str(i), g["term"], g["devanagari"], g["meaning"], {})
        for t in THINKERS:
            add("thinker", t["id"], t["name"], t["tradition"], flatten([t["contribution"], t["dates"]]), {})
        for s in SOURCES:
            add("source", s["id"], s["title"], s["tradition"], flatten([s["note"], s["refs"]]), {})
        self._index = BM25Index(docs)

    # ------------------------------------------------------------------ helpers
    def resolve_concept(self, name: str) -> str | None:
        if not name or not name.strip():
            return None
        key = _slug(name)
        if key in self._concept_keys:
            return self._concept_keys[key]
        # drop trailing generic words ("sanchita karma", "prarabdha karma")
        for suffix in ("karma", "karmas", "type", "kind"):
            if key.endswith(suffix) and key[: -len(suffix)] in self._concept_keys:
                return self._concept_keys[key[: -len(suffix)]]
        close = difflib.get_close_matches(key, list(self._concept_keys), n=1, cutoff=0.78)
        if close:
            return self._concept_keys[close[0]]
        return None

    def _coverage(self, query: str, key: str) -> float:
        """Fraction of the query's tokens that occur in the indexed document `key`."""
        qt = set(tokenize(query))
        if not qt:
            return 0.0
        meta = self._doc_meta[key]
        dt = set(tokenize(meta["title"] + " " + meta["text"]))
        return len(qt & dt) / len(qt)

    def _text_card(self, t: dict, full: bool = True) -> dict:
        src = self.sources[t["work"]]
        card = {"id": t["id"], "work": src["title"], "work_id": t["work"], "ref": t["ref"], "language": t["language"],
                "paraphrase": t["paraphrase"], "verification": t["verification"], "school": t["school"]}
        if full:
            card.update({"original": t["original"], "topics": t["topics"], "note": t["note"], "source_url": src.get("url")})
        return card

    def _source_card(self, sid: str) -> dict:
        s = self.sources[sid]
        return {"id": sid, "title": s["title"], "kind": s["kind"], "tradition": s["tradition"], "date": s["date"], "url": s.get("url")}

    # ------------------------------------------------------------------ overview / topics
    def overview(self) -> dict:
        counts = {
            "concepts": len(self.concepts), "scripture_passages": len(self.texts), "faqs": len(self.faqs), "stories": len(self.stories),
            "analogies": len(self.analogies), "schools": len(self.schools), "debates": len(self.debates), "practices": len(self.practices),
            "situation_lenses": len(self.situations), "jyotisha_mappings": len(self.mappings), "glossary_terms": len(self.glossary),
            "thinkers": len(self.thinkers), "sources": len(self.sources),
        }
        return {
            "title": "Sañcita, Prārabdha and Kriyamāṇa/Āgāmi Karma — knowledge server",
            "version": SERVER_VERSION,
            "one_paragraph": (
                "Karma, the law that willed action leaves a trace that ripens in experience, is sorted by time. Sañcita is the stored mass of past karma "
                "not yet ripe; prārabdha is the part of it already in motion that gave rise to this body and life (exhausted only by experience); "
                "kriyamāṇa (also called āgāmi) is the karma being made now — the one class where choice is real. The triad's textual roots are "
                "Brahma Sūtra 4.1.13–19, Yoga Sūtra 2.12–14, Bhagavad Gītā 4.37 and 18.14, and the textbook formulation is the Tattvabodha."),
            "counts": counts,
            "how_to_use": [
                "Start with get_concept('sanchita' | 'prarabdha' | 'kriyamana' | 'agami') and compare_karma_types().",
                "Ask free-form questions with answer_question(); look across everything with search_knowledge().",
                "Check the sources: get_scripture(), get_sources(), get_reading_list(), verification_report().",
                "See how traditions differ: list_schools(), compare_schools(), list_debates().",
                "Apply: get_practices(), apply_framework(situation), get_jyotisha_framework().",
                "Follow a curriculum with study_path(level).",
            ],
            "terminology_warning": "Kriyamāṇa/āgāmi are used in at least three senses (synonyms; act vs future fruit; Tattvabodha's post-knowledge action). See get_debate('kriyamana-vs-agami').",
            "ethical_note": "The framework is for understanding responsibility in the present. It is not a basis for telling anyone their suffering was deserved (cf. Gītā 4.17; Sīvaka Sutta).",
            "confidence_note": "Every record carries a confidence or verification field. Items marked low/medium or recalled_standard should be verified before publication.",
        }

    def list_topics(self) -> dict:
        return {
            "concepts_by_category": {cat: [c["id"] for c in CONCEPTS if c["category"] == cat] for cat in sorted({c["category"] for c in CONCEPTS})},
            "faq_tags": sorted({t for f in FAQS for t in f["tags"]}),
            "story_themes": sorted({t for s in STORIES for t in s["themes"]}),
            "scripture_works": sorted({t["work"] for t in TEXTS}),
            "scripture_topics": sorted({t for x in TEXTS for t in x["topics"]}),
            "schools": [s["id"] for s in SCHOOLS],
            "debates": [d["id"] for d in DEBATES],
            "situations": [s["id"] for s in SITUATIONS],
            "practice_targets": sorted({t for p in PRACTICES for t in p["targets"]}),
            "jyotisha_mapping_ids": [m["id"] for m in MAPPINGS],
            "study_levels": [p["level"] for p in STUDY_PATHS],
        }

    # ------------------------------------------------------------------ concepts
    def list_concepts(self, category: str | None = None) -> dict:
        items = [c for c in CONCEPTS if not category or c["category"] == category.strip().lower()]
        if category and not items:
            return {"error": f"No concepts in category '{category}'.", "categories": sorted({c["category"] for c in CONCEPTS})}
        return {"count": len(items), "concepts": [{"id": c["id"], "term": c["term"], "english": c["english"], "category": c["category"], "summary": c["summary"]} for c in items]}

    def get_concept(self, concept: str, depth: str = "standard") -> dict:
        depth = (depth or "standard").strip().lower()
        if depth not in ("brief", "standard", "deep"):
            return {"error": "depth must be one of: brief, standard, deep"}
        cid = self.resolve_concept(concept)
        if not cid:
            hits = [h for h in self.search(concept, kinds=["concept"], limit=5)["results"]]
            return {"error": f"No concept matches '{concept}'.", "did_you_mean": [{"id": h["id"], "title": h["title"]} for h in hits],
                    "available": sorted(self.concepts)}
        c = self.concepts[cid]
        out: dict[str, Any] = {"id": cid, "term": c["term"], "devanagari": c["devanagari"], "english": c["english"], "category": c["category"],
                               "summary": c["summary"], "key_points": c["key_points"], "confidence": c["confidence"], "depth": depth}
        if depth == "brief":
            return out
        out.update({"explanation": c["explanation"], "misconceptions": c["misconceptions"], "practical": c["practical"],
                    "see_also": [{"id": r, "term": self.concepts[r]["term"]} for r in c["see_also"]],
                    "aliases": c["aliases"],
                    "scripture": [self._text_card(self.texts[t], full=False) for t in c["texts"]],
                    "sources": [self._source_card(s) for s in c["sources"]]})
        if depth == "deep":
            out.update({"deep": c["deep"], "etymology": c["etymology"],
                        "scripture": [self._text_card(self.texts[t], full=True) for t in c["texts"]],
                        "related_analogies": [a["id"] for a in ANALOGIES if c["id"] in a["mapping"] or any(c["id"] in k for k in a["mapping"])],
                        "related_faqs": [f["id"] for f in FAQS if cid in f["concepts"]],
                        "related_debates": [d["id"] for d in DEBATES if cid in flatten(d["question"]).lower() or cid in d["id"]]})
        return out

    # ------------------------------------------------------------------ comparison
    def compare_karma_types(self, dimensions: list[str] | None = None, types: list[str] | None = None) -> dict:
        types = [normalize(t) for t in (types or TYPES)]
        types = [self.resolve_concept(t) or t for t in types]
        bad = [t for t in types if t not in TYPES]
        if bad:
            return {"error": f"Unknown karma types: {bad}", "valid_types": TYPES}
        dims = DIMENSIONS
        if dimensions:
            want = {_slug(d) for d in dimensions}
            dims = [d for d in DIMENSIONS if _slug(d["id"]) in want or _slug(d["label"]) in want]
            if not dims:
                return {"error": "No matching dimensions.", "valid_dimensions": [d["id"] for d in DIMENSIONS]}
        return {
            "types": types,
            "table": [{"dimension": d["id"], "label": d["label"], **{t: d["values"][t] for t in types}} for d in dims],
            "note": "Kriyamāṇa and āgāmi are separate columns because authors treat them differently; see get_debate('kriyamana-vs-agami').",
        }

    # ------------------------------------------------------------------ search / Q&A
    def search(self, query: str, kinds: list[str] | None = None, limit: int = 10) -> dict:
        if not query or not query.strip():
            return {"error": "query is empty", "results": []}
        limit = max(1, min(int(limit or 10), 30))
        kinds_n = None
        if kinds:
            kinds_n = [k.strip().lower() for k in kinds]
            unknown = [k for k in kinds_n if k not in KINDS]
            if unknown:
                return {"error": f"Unknown kinds {unknown}", "valid_kinds": KINDS, "results": []}
        scored: list[tuple[str, float]] = []
        for key, score in self._index.score(query):
            scored.append((key, score * KIND_WEIGHT.get(self._doc_meta[key]["kind"], 1.0)))
        # an exact concept name/alias in the query is the strongest signal
        cid = self.resolve_concept(query)
        if cid:
            ckey = f"concept:{cid}"
            top = max((s for _, s in scored), default=1.0)
            scored = [(k, s) for k, s in scored if k != ckey] + [(ckey, top * 1.25)]
        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for key, score in scored:
            meta = self._doc_meta[key]
            if kinds_n and meta["kind"] not in kinds_n:
                continue
            results.append({"kind": meta["kind"], "id": meta["id"], "title": meta["title"], "score": round(score, 3),
                            "snippet": best_snippet(meta["text"], query)})
            if len(results) >= limit:
                break
        out: dict[str, Any] = {"query": query, "count": len(results), "results": results}
        if not results:
            out["hint"] = "No match. Try a Sanskrit term (prārabdha), an English concept ('free will'), or list_topics()."
        return out

    def answer_question(self, question: str) -> dict:
        if not question or not question.strip():
            return {"error": "question is empty"}
        faq_hits = self.search(question, kinds=["faq"], limit=3)["results"]
        concept_hits = self.search(question, kinds=["concept"], limit=3)["results"]
        text_hits = self.search(question, kinds=["text"], limit=3)["results"]
        debate_hits = self.search(question, kinds=["debate"], limit=2)["results"]
        answers = []
        for h in faq_hits:
            f = self.faqs[h["id"]]
            answers.append({"question": f["q"], "answer": f["a"], "confidence": f["confidence"], "relevance": h["score"],
                            "concepts": f["concepts"], "sources": [self._source_card(s) for s in f["sources"]]})
        out = {
            "question": question,
            "best_answers": answers,
            "related_concepts": [{"id": h["id"], "title": h["title"]} for h in concept_hits],
            "supporting_scripture": [self._text_card(self.texts[h["id"]], full=False) for h in text_hits],
            "related_debates": [{"id": h["id"], "title": h["title"]} for h in debate_hits],
            "caution": "These are summaries of traditional positions, which differ by school; they are not claims about any particular person's karma.",
        }
        if not answers:
            out["hint"] = "No FAQ matched closely; see related_concepts, or use search_knowledge with other wording."
        return out

    # ------------------------------------------------------------------ scripture
    def get_scripture(self, ref: str) -> dict:
        if not ref or not ref.strip():
            return {"error": "ref is empty"}
        r = ref.strip()
        if r in self.texts:
            return {**self._text_card(self.texts[r]), "note_on_texts": SCRIPTURE_NOTE}
        rs = _slug(r)
        for t in TEXTS:
            if _slug(t["id"]) == rs or _slug(f'{t["work"]} {t["ref"]}') == rs or _slug(t["ref"]) == rs:
                return {**self._text_card(t), "note_on_texts": SCRIPTURE_NOTE}
        hits = self.search(r, kinds=["text"], limit=5)["results"]
        if hits and hits[0]["score"] > 3 and self._coverage(r, f"text:{hits[0]['id']}") >= 0.6:
            t = self.texts[hits[0]["id"]]
            return {**self._text_card(t), "matched_by": "search", "alternatives": [h["id"] for h in hits[1:]], "note_on_texts": SCRIPTURE_NOTE}
        return {"error": f"No passage for '{ref}'.", "did_you_mean": [h["id"] for h in hits], "hint": "Use list_scriptures() to browse."}

    def list_scriptures(self, work: str | None = None, topic: str | None = None, school: str | None = None) -> dict:
        items = TEXTS
        if work:
            w = _slug(work)
            items = [t for t in items if w in _slug(t["work"]) or w in _slug(self.sources[t["work"]]["title"])]
        if topic:
            tp = _slug(topic)
            items = [t for t in items if any(tp in _slug(x) for x in t["topics"])]
        if school:
            sc = _slug(school)
            items = [t for t in items if sc in _slug(t["school"])]
        if not items:
            return {"count": 0, "passages": [], "works": sorted({t["work"] for t in TEXTS}),
                    "hint": "No passages for that filter; works/topics are listed in list_topics()."}
        return {"count": len(items), "passages": [self._text_card(t, full=False) for t in items], "note_on_texts": SCRIPTURE_NOTE}

    # ------------------------------------------------------------------ schools / debates
    def list_schools(self) -> dict:
        return {"schools": [{"id": s["id"], "name": s["name"], "confidence": s["confidence"], "distinctive": s["distinctive"]} for s in SCHOOLS]}

    def get_school_view(self, school: str) -> dict:
        key = _slug(school or "")
        match = None
        for s in SCHOOLS:
            if key in (_slug(s["id"]), _slug(s["name"])) or (key and key in _slug(s["name"])):
                match = s
                break
        if not match:
            close = difflib.get_close_matches(key, [_slug(s["id"]) for s in SCHOOLS], n=1, cutoff=0.7)
            if close:
                match = next(s for s in SCHOOLS if _slug(s["id"]) == close[0])
        if not match:
            return {"error": f"Unknown school '{school}'.", "schools": [s["id"] for s in SCHOOLS]}
        out = dict(match)
        out["sources"] = [self._source_card(s) for s in match["sources"]]
        out["texts"] = list(match["texts"])
        return out

    def compare_schools(self, question: str | None = None, schools: list[str] | None = None) -> dict:
        qs = COMPARISON_QUESTIONS
        if question:
            qk = _slug(question)
            sel = [q for q in qs if qk == _slug(q["id"]) or qk in _slug(q["id"]) or qk in _slug(q["question"])]
            if not sel:
                hit = None
                qtoks = set(tokenize(question))
                best = 0
                for q in qs:
                    overlap = len(qtoks & set(tokenize(q["question"] + " " + q["id"])))
                    if overlap > best:
                        best, hit = overlap, q
                sel = [hit] if hit else []
            if not sel:
                return {"error": f"No comparison question matches '{question}'.", "valid_questions": [{"id": q["id"], "question": q["question"]} for q in qs]}
            qs = sel
        ids = [s["id"] for s in SCHOOLS]
        if schools:
            want = []
            for s in schools:
                r = self.get_school_view(s)
                if "error" in r:
                    return r
                want.append(r["id"])
            ids = want
        return {"comparisons": [{"id": q["id"], "question": q["question"], "answers": {i: q["answers"].get(i, "—") for i in ids}} for q in qs],
                "note": "Short orientation answers; see get_school_view for nuance and caveats."}

    def list_debates(self) -> dict:
        return {"debates": [{"id": d["id"], "title": d["title"], "question": d["question"], "confidence": d["confidence"]} for d in DEBATES]}

    def get_debate(self, debate: str) -> dict:
        key = _slug(debate or "")
        for d in DEBATES:
            if key in (_slug(d["id"]), _slug(d["title"])):
                return self._debate_card(d)
        hits = self.search(debate or "", kinds=["debate"], limit=3)["results"]
        if hits and hits[0]["score"] > 2:
            return {**self._debate_card(self.debates[hits[0]["id"]]), "matched_by": "search"}
        return {"error": f"No debate matches '{debate}'.", "debates": [d["id"] for d in DEBATES]}

    def _debate_card(self, d: dict) -> dict:
        out = dict(d)
        out["positions"] = [{**p, "sources": [self._source_card(s) for s in p["sources"] if s in self.sources]} for p in d["positions"]]
        return out

    # ------------------------------------------------------------------ analogies / stories / practices
    def get_analogies(self, karma_type: str | None = None, origin: str | None = None) -> dict:
        items = ANALOGIES
        if karma_type:
            kt = self.resolve_concept(karma_type) or normalize(karma_type)
            items = [a for a in items if kt in a["mapping"]]
        if origin:
            o = _slug(origin)
            items = [a for a in items if o in _slug(a["origin"])]
        if not items:
            return {"count": 0, "analogies": [], "hint": "Types: sanchita, prarabdha, kriyamana, agami. Origins: classical, popular, modern, attributed."}
        return {"count": len(items), "analogies": items}

    def get_stories(self, theme: str | None = None, story: str | None = None) -> dict:
        if story:
            sk = _slug(story)
            for s in STORIES:
                if sk in (_slug(s["id"]), _slug(s["title"])) or sk in _slug(s["id"]):
                    return s
            return {"error": f"No story '{story}'.", "stories": [s["id"] for s in STORIES]}
        items = STORIES
        if theme:
            tk = _slug(theme)
            items = [s for s in STORIES if any(tk in _slug(t) for t in s["themes"]) or tk in _slug(s["title"]) or tk in _slug(s["summary"])]
        if not items:
            return {"count": 0, "stories": [], "themes": sorted({t for s in STORIES for t in s["themes"]})}
        return {"count": len(items), "stories": items}

    def get_practices(self, karma_type: str | None = None, tradition: str | None = None) -> dict:
        items = PRACTICES
        if karma_type:
            kt = self.resolve_concept(karma_type) or normalize(karma_type)
            items = [p for p in items if kt in p["targets"]]
        if tradition:
            tr = _slug(tradition)
            items = [p for p in items if tr in _slug(p["tradition"])]
        if not items:
            return {"count": 0, "practices": [], "targets": sorted({t for p in PRACTICES for t in p["targets"]})}
        return {"count": len(items), "practices": items,
                "note": "Practices are described as the traditions present them. They are not medical, legal or psychological advice."}

    def apply_framework(self, situation: str | None = None) -> dict:
        if not situation:
            return {"situations": [{"id": s["id"], "label": s["label"]} for s in SITUATIONS]}
        sk = _slug(situation)
        match = None
        for s in SITUATIONS:
            if sk in (_slug(s["id"]), _slug(s["label"])):
                match = s
                break
        if not match:
            hits = self.search(situation, kinds=["situation"], limit=1)["results"]
            if hits and hits[0]["score"] > 1.5:
                match = self.situations[hits[0]["id"]]
        if not match:
            return {"error": f"No situation lens for '{situation}'.", "situations": [{"id": s["id"], "label": s["label"]} for s in SITUATIONS]}
        return {**match, "disclaimer": "A reflective framework drawn from traditional texts, not advice. It never assigns a karmic cause to another person's suffering; for health, safety or legal matters seek qualified help."}

    # ------------------------------------------------------------------ jyotisha
    def get_jyotisha_framework(self, aspect: str | None = None) -> dict:
        base = {"disclaimer": DISCLAIMER, "cross_reference": CROSS_REFERENCE_NOTE}
        if aspect and _slug(aspect) in {_slug(x) for x in ("checklist", "reading checklist", "steps")}:
            return {**base, "checklist": CHECKLIST}
        items = MAPPINGS
        if aspect:
            ak = _slug(aspect)
            kt = self.resolve_concept(aspect)
            items = [m for m in MAPPINGS if ak in _slug(m["id"]) or ak in _slug(m["aspect"]) or ak == _slug(m["status"]) or (kt and m["maps_to"] == kt)]
            if not items:
                hits = self.search(aspect, kinds=["jyotisha"], limit=4)["results"]
                items = [self.mappings[h["id"]] for h in hits]
            if not items:
                return {**base, "error": f"No mapping matches '{aspect}'.", "ids": [m["id"] for m in MAPPINGS]}
        out = {**base, "count": len(items), "mappings": [{**m, "sources": [self._source_card(s) for s in m["sources"]]} for m in items],
               "status_legend": {"classical": "recognised in classical Jyotiṣa", "interpretive": "widely taught reading, not clearly classical", "synthesis": "proposed by this server"}}
        if not aspect:
            out["checklist_available"] = "call with aspect='checklist'"
        return out

    # ------------------------------------------------------------------ glossary / sources / thinkers
    def lookup_term(self, term: str) -> dict:
        if not term or not term.strip():
            return {"error": "term is empty"}
        key = _slug(term)
        idx = self._glossary_keys.get(key)
        matches = []
        if idx is not None:
            matches.append(self.glossary[idx])
        else:
            for g in self.glossary:
                if key and (key in _slug(g["term"]) or key in _slug(g["devanagari"]) or key in _slug(g["meaning"])):
                    matches.append(g)
            if not matches:
                close = difflib.get_close_matches(key, list(self._glossary_keys), n=3, cutoff=0.75)
                matches = [self.glossary[self._glossary_keys[c]] for c in close]
        if not matches:
            return {"error": f"No glossary entry for '{term}'.", "hint": "Try search_knowledge for broader matches."}
        out = []
        for g in matches[:8]:
            out.append({**g, "concept_entries": [c for c in g["concepts"] if c in self.concepts]})
        return {"count": len(out), "terms": out}

    def get_sources(self, kind: str | None = None, with_url: bool = False) -> dict:
        items = SOURCES
        if kind:
            items = [s for s in items if s["kind"] == kind.strip().lower()]
        if with_url:
            items = [s for s in items if s.get("url")]
        kinds = Counter(s["kind"] for s in SOURCES)
        if not items:
            return {"count": 0, "sources": [], "kinds": dict(kinds)}
        return {"count": len(items), "sources": items, "kinds": dict(kinds),
                "note": "url is present only where the page was opened while building this server."}

    def get_source(self, source_id: str) -> dict:
        s = self.sources.get(source_id)
        if not s:
            close = difflib.get_close_matches(source_id or "", list(self.sources), n=3, cutoff=0.5)
            return {"error": f"No source '{source_id}'.", "did_you_mean": close}
        used_by = {"concepts": [c["id"] for c in CONCEPTS if source_id in c["sources"]],
                   "passages": [t["id"] for t in TEXTS if t["work"] == source_id],
                   "faqs": [f["id"] for f in FAQS if source_id in f["sources"]]}
        return {**s, "used_by": used_by}

    def get_thinkers(self, name: str | None = None) -> dict:
        if not name:
            return {"count": len(THINKERS), "thinkers": THINKERS}
        key = _slug(name)
        items = [t for t in THINKERS if key in _slug(t["name"]) or key in _slug(t["id"])]
        if not items:
            return {"error": f"No thinker '{name}'.", "thinkers": [t["id"] for t in THINKERS]}
        return {"count": len(items), "thinkers": items}

    def study_path(self, level: str | None = None) -> dict:
        if not level:
            return {"paths": [{"level": p["level"], "title": p["title"], "steps": len(p["steps"])} for p in STUDY_PATHS]}
        lk = level.strip().lower()
        for p in STUDY_PATHS:
            if p["level"] == lk:
                return p
        return {"error": f"Unknown level '{level}'.", "levels": [p["level"] for p in STUDY_PATHS]}

    def get_reading_list(self, kind: str | None = None) -> dict:
        """Curated further reading: scholarship, translations and the online pages used in this build."""
        books = [s for s in SOURCES if s["tradition"] in ("scholarship", "translation")]
        online = [s for s in SOURCES if s.get("url") and s["kind"] in ("modern", "reference", "teacher")]
        primary = [s for s in SOURCES if s["kind"] in ("scripture", "commentary", "treatise") and s.get("url")]
        groups = {
            "scholarship_and_translations": [{"id": s["id"], "title": s["title"], "note": s["note"], "opened_in_build": bool(s.get("url"))} for s in books],
            "primary_texts_with_online_copies": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in primary],
            "online_discussions_and_studies": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in online],
        }
        if kind:
            k = _slug(kind)
            groups = {n: v for n, v in groups.items() if k in _slug(n)}
            if not groups:
                return {"error": f"Unknown group '{kind}'.", "groups": ["scholarship", "primary", "online"]}
        return {"groups": groups,
                "advice": "For Śaṅkara's own account start with the Brahma-sūtra-bhāṣya passages 4.1.13–19, 3.2.38–41 and 2.1.34–36, then the Tattvabodha, then Pañcadaśī 7. "
                          "Items with opened_in_build=false are listed from standard bibliography knowledge and were not opened; check publication details before citing."}

    def verification_report(self) -> dict:
        by_ver = Counter(t["verification"] for t in TEXTS)
        weak_concepts = [c["id"] for c in CONCEPTS if c["confidence"].startswith(("low", "medium-low", "medium"))]
        weak_schools = [s["id"] for s in SCHOOLS if s["confidence"].startswith(("low", "medium-low"))]
        return {
            "scripture_verification": dict(by_ver),
            "recalled_standard_passages": [t["id"] for t in TEXTS if t["verification"] == "recalled_standard"],
            "fragment_passages": [t["id"] for t in TEXTS if t["verification"] == "fragment_online"],
            "concepts_below_high_confidence": weak_concepts,
            "schools_with_low_verification": weak_schools,
            "debates_below_high_confidence": [d["id"] for d in DEBATES if not d["confidence"].startswith("high")],
            "known_gaps": [
                "Vivekacūḍāmaṇi verse numbers on prārabdha were not verified.",
                "Primary Mādhva, Śaiva Siddhānta and Sikh sources were not re-opened; those school entries are orientation only.",
                "Dṛḍha/adṛḍha and sañcita↔D60 mappings are modern Jyotiṣa pedagogy without a verified classical source.",
                "Anubhūti-prakāśa intensity classes are reported from a secondary survey.",
                "Section numbers for Mahābhārata and Purāṇic narratives vary by edition.",
                "Books in the reading list (Doniger, Bronkhorst, Obeyesekere, Neufeldt, Gambhirananda, Medhananda) were not opened; details are from standard bibliographic knowledge or a publisher page.",
                "Śaiva Siddhānta, Mādhva and Sikh entries rest on secondary summaries or recalled doctrine; the primary texts were not read.",
                "Four short passages remain 'recalled_standard' (see recalled_standard_passages).",
            ],
            "advice": "Treat verified_online items as checked against an online page; verify all others in an edition before citing.",
        }


_KB: KarmaKB | None = None


def get_kb() -> KarmaKB:
    global _KB
    if _KB is None:
        _KB = KarmaKB()
    return _KB
