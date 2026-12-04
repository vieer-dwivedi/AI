"""High-level behaviour of the Swapna Shastra MCP: loading, interpretation, comparison, journal."""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import tempfile
import threading
from collections import Counter
from typing import Optional

import sw_engine as eng
from sw_core import DATA_DIR, KnowledgeBase, KnowledgeError, Sources, load_topic_files, parse_blocks
from sw_symbols import SymbolIndex, load_combos, load_symbols

DISCLAIMER = ("Traditional and cultural material, reported with its sources. Not a prediction and not medical, legal or financial advice; "
              "modern sleep science finds no evidence that dreams foretell events.")

_CRISIS = re.compile(r"\b(kill(?:ing)? myself|suicid\w*|end(?:ing)? my life|want(?:ed)? to die|don't want to live|self[- ]?harm\w*|hurt(?:ing)? myself|cut(?:ting)? myself)\b", re.I)

SUPPORT_NOTE = ("If you are having thoughts of harming yourself, please reach out now: in India call 112 for an emergency, or the free 24x7 Tele-MANAS "
                "helpline 14416 (1-800-89-14416); elsewhere, your local crisis line or emergency number. Talking to someone you trust helps. "
                "Dream lore is not a substitute for support.")

LEAN_TEXT = {
    "auspicious": "leans auspicious (shubha) by the classical lists",
    "inauspicious": "leans inauspicious (ashubha) by the classical lists",
    "mixed": "mixed: the classical lists give both auspicious and inauspicious readings",
    "none": "no classical reading found for the images detected",
}


def _lean(counts: dict) -> str:
    s, a, m = counts.get("shubha", 0), counts.get("ashubha", 0), counts.get("mixed", 0)
    if not (s or a or m):
        return "none"
    if s and a:
        return "mixed"
    if a and not s:
        return "inauspicious" if a >= m or a else "mixed"
    if s and not a:
        return "auspicious" if s >= m or s else "mixed"
    return "mixed"


class Swapna:
    def __init__(self, data_dir: Optional[str] = None) -> None:
        self.data_dir = data_dir or DATA_DIR
        self.sources = Sources(os.path.join(self.data_dir, "sources.json"))
        self.kb = KnowledgeBase()
        self.kb.add(load_topic_files(os.path.join(self.data_dir, "topics")))
        cases = os.path.join(self.data_dir, "cases.md")
        if os.path.exists(cases):
            with open(cases, encoding="utf-8") as fh:
                self.kb.add(parse_blocks(fh.read(), "cases.md"))
        self.index = SymbolIndex(load_symbols(os.path.join(self.data_dir, "symbols")), load_combos(os.path.join(self.data_dir, "combos.txt")))

    # ---------------------------------------------------------------- health / validation
    TOOL_NAMES = frozenset(
        "swapna_overview list_topics get_topic search_knowledge list_sources get_source lookup_symbol list_symbols symbols_by_outcome "
        "interpret_dream interpretation_checklist classify_dream_type assess_fruitfulness dream_timing dosha_dream_analysis what_to_do_after "
        "remedies compare_traditions scriptural_dreams lucid_dreaming_guide nightmare_and_sleep_safety glossary judge_sequence "
        "tajika_dream_theme journal_add journal_list journal_search journal_patterns journal_delete server_health".split())

    def validate(self) -> list[str]:
        problems = [p for p in self.kb.validate(self.sources)
                    if not any(f"related id {t!r}" in p for t in self.TOOL_NAMES)]
        problems += self.index.validate(self.sources)
        return problems

    def health(self) -> dict:
        problems = self.validate()
        checks = Counter(v["check"] for v in self.sources.items.values())
        sym = list(self.index.symbols.values())
        return {
            "ok": not problems,
            "problems": problems[:30],
            "topics": len(self.kb),
            "topic_categories": self.kb.categories(),
            "symbols": len(sym),
            "symbols_with_classical_reading": sum(1 for s in sym if s.classical),
            "symbol_aliases": sum(len(s.aliases) for s in sym),
            "combo_rules": len(self.index.combos),
            "sources": len(self.sources.items),
            "source_check_levels": dict(checks),
        }

    # ---------------------------------------------------------------- symbols
    def symbol_view(self, sid: str, compact: bool = False) -> dict:
        s = self.index.get(sid)
        d = s.to_dict(self.sources, full=False)
        if compact and len(d["classical_readings"]) > 3:
            extra = len(d["classical_readings"]) - 3
            d["classical_readings"] = d["classical_readings"][:3]
            d["more_readings"] = f"{extra} more classical readings: use lookup_symbol('{s.id}')."
        return d

    def lookup(self, name: str) -> dict:
        hits = self.index.find_by_name(name)
        if not hits:
            return {"found": False, "query": name,
                    "message": "No symbol matched. Try a simpler word (snake, teeth, water), a Hindi or Marathi word, or search_knowledge for topics.",
                    "tip": "list_symbols(group=...) browses all symbols."}
        return {"found": True, "query": name, "matches": [self.symbol_view(s.id) for s in hits],
                "label_key": {"classical": "reading traced to a classical text read for this server", "popular": "popular dream dictionaries, not traced to the classical texts", "psychological": "a modern reading, hedged"},
                "caution": DISCLAIMER}

    def list_symbols(self, group: Optional[str] = None, verdict: Optional[str] = None, outcome: Optional[str] = None, limit: int = 60) -> dict:
        rows = []
        for s in self.index.symbols.values():
            if group and s.group != group:
                continue
            if verdict and s.verdict != verdict:
                continue
            if outcome and outcome not in s.outcomes:
                continue
            rows.append({"id": s.id, "name": s.name, "group": s.group, "classical_verdict": s.verdict, "outcomes": list(s.outcomes)})
        rows.sort(key=lambda r: r["id"])
        return {"count": len(rows), "shown": min(len(rows), limit), "symbols": rows[:limit]}

    def symbols_by_outcome(self, outcome: str) -> dict:
        o = outcome.strip().lower().replace(" ", "-")
        from sw_symbols import OUTCOMES
        if o not in OUTCOMES:
            return {"error": f"unknown outcome {outcome!r}", "valid_outcomes": list(OUTCOMES)}
        items = []
        for s in self.index.symbols.values():
            if o in s.outcomes:
                items.append({"id": s.id, "name": s.name, "classical_verdict": s.verdict,
                              "readings": [f"{self.sources.short(k)}: {t}" for k, t in s.classical][:4]})
        items.sort(key=lambda r: r["id"])
        return {"outcome": o, "count": len(items), "images": items,
                "caution": "These are the images that the classical texts associate with this outcome. Associations, not forecasts."}

    # ---------------------------------------------------------------- interpretation
    def omen_score(self, detected: dict) -> float:
        score = 0.0
        for c in detected["combos"]:
            score += {"strong": 0.8, "caution": 0.6, "info": 0.4}[c.severity]
        classical = [d for d in detected["symbols"] if self.index.get(d["id"]).classical]
        return min(2.0, score) + min(1.0, 0.25 * len(classical))

    def interpret(self, description: str, time_of_night: Optional[str] = None, sunrise: str = eng.DEFAULT_SUNRISE, sunset: str = eng.DEFAULT_SUNSET,
                  dream_date: Optional[str] = None, woke_up_after: Optional[bool] = None, slept_again: Optional[bool] = None,
                  own_dosha: Optional[str] = None, daytime_nap: bool = False, anxious_or_ill: bool = False,
                  hungry_or_heavy_meal: bool = False, mind_full_of_day_events: bool = False) -> dict:
        text = (description or "").strip()
        if not text:
            raise ValueError("description is empty: describe the dream in a few sentences")
        out: dict = {"disclaimer": DISCLAIMER}
        if _CRISIS.search(text):
            out["support_note"] = SUPPORT_NOTE
        det = self.index.detect(text)
        syms = det["symbols"]
        counts = Counter()
        rows = []
        compact = len(syms) > 8
        for d in syms:
            s = self.index.get(d["id"])
            counts[s.verdict] += 1
            v = self.symbol_view(s.id, compact=compact)
            v["matched_word"] = d["matched"]
            rows.append(v)
        out["symbols_found"] = rows
        if det["negated"]:
            out["ignored_as_negated"] = [n["matched"] for n in det["negated"]]
        if not syms:
            out["no_symbols_note"] = ("No symbol from the dictionary was recognised. Try describing the main objects, beings and actions plainly "
                                      "(for example 'a snake bit my hand', 'my teeth fell out'), or use search_knowledge.")
        combos = []
        for c in det["combos"]:
            combos.append({"id": c.id, "severity": c.severity, "classical_verdict": c.verdict, "text": c.text,
                           "sources": [self.sources.short(k) for k in c.sources]})
            if c.verdict != "mixed":
                counts[c.verdict] += 1
            else:
                counts["mixed"] += 1
        out["combinations"] = combos
        classical_counts = {k: counts.get(k, 0) for k in ("shubha", "ashubha", "mixed", "unclassed")}
        lean = _lean(classical_counts)
        out["classical_tally"] = classical_counts
        out["overall_classical_lean"] = LEAN_TEXT[lean]
        out["lean_key"] = lean
        if any(c["severity"] == "strong" for c in combos) or any(self.index.get(d["id"]).verdict == "ashubha" and "death-omen" in self.index.get(d["id"]).outcomes for d in syms):
            out["death_omen_note"] = ("Some images here are 'death-omens' in the classical lists. In Charaka and Sushruta they are signs for a physician about an already ill patient, "
                                      "the same texts discount most dreams, and modern research finds no predictive value in them. They are not a reason to fear for yourself or anyone else. "
                                      "See topic 'death_omen_caution'.")
        # context
        context = {}
        flags = dict(daytime_nap=daytime_nap, anxious_or_ill=anxious_or_ill, hungry_or_heavy_meal=hungry_or_heavy_meal, mind_full_of_day_events=mind_full_of_day_events)
        dosha = eng.dosha_analysis(text, own_dosha)
        if any(dosha["scores"][d]["classical_points"] or dosha["scores"][d]["popular_points"] for d in dosha["scores"]):
            context["dosha"] = {k: dosha[k] for k in ("leaning", "basis") if k in dosha}
            if "matches_own_temperament" in dosha:
                context["dosha"]["matches_own_temperament"] = dosha["matches_own_temperament"]
        timing = None
        if time_of_night:
            timing = eng.dream_timing(time_of_night, sunrise, sunset, dream_date, woke_up_after, slept_again)
            context["timing"] = {k: timing[k] for k in ("watch", "is_dawn_dream", "result", "notes", "sleep_rules", "window_ends_on_or_before", "period") if k in timing}
        if any(flags.values()) or own_dosha or slept_again or (timing and timing.get("period") == "daytime"):
            fr = eng.assess_fruitfulness(daytime_nap=daytime_nap or bool(timing and timing.get("period") == "daytime"), anxious_or_ill=anxious_or_ill,
                                         matches_own_temperament=bool(dosha.get("matches_own_temperament")), hungry_or_heavy_meal=hungry_or_heavy_meal,
                                         mind_full_of_day_events=mind_full_of_day_events, slept_again_after_good_dream=bool(slept_again and lean == "auspicious"))
            context["classical_fruitfulness"] = {"verdict": fr["verdict"], "explanation": fr["explanation"], "rules_fired": [r["text"] for r in fr["rules_fired"]], "notes": fr["notes"]}
        else:
            out["tip"] = ("Tell me the time of night, whether you were ill, anxious, hungry or napping, and your constitution (vata, pitta or kapha) to apply the classical filters; "
                          "see interpretation_checklist.")
        guess = eng.classify_dream_type(text, felt_unwell=True if anxious_or_ill else None, omen_score=self.omen_score(det))
        context["charaka_type_guess"] = {"most_likely_type": guess["most_likely_type"], "classical_note": guess["classical_note"], "method": guess["method"]}
        out["context"] = context
        out["what_classical_texts_advise"] = self._advice(lean, timing)
        prompts = ["What was happening in your waking life in the last few days that this dream could echo (continuity hypothesis)?",
                   "How did you feel in the dream and on waking? Modern interpreters weigh feelings above images.",
                   "If each image were a part of you or someone you know, what would it say?"]
        psych = [f"{r['name']}: {r['psychological_reading']}" for r in rows if r.get("psychological_reading")][:6]
        out["psychological_view"] = {"readings": psych, "reflective_questions": prompts,
                                     "note": "Research finds dream content mostly mirrors the dreamer's own waking concerns; fixed symbol dictionaries have weak support."}
        cited = {r["source_key"] for row in rows for r in row["classical_readings"]} | {k for c in det["combos"] for k in c.sources}
        out["sources_cited"] = {k: self.sources.cite(k) for k in sorted(cited) if k in self.sources}
        out["related_topics"] = ["prahar_timing", "assess_fruitfulness (tool)", "text_disagreements", "death_omen_caution", "continuity_hypothesis"]
        return out

    def _advice(self, lean: str, timing: Optional[dict]) -> list[str]:
        tips: list[str] = []
        if lean == "auspicious":
            tips += ["Do not go back to sleep after a good dream (Agni 229 v.19; Charaka 5.45); tell it, if at all, to a learned or kind person, and not the same night (Brahmavaivarta 9-12)."]
        elif lean == "inauspicious":
            tips += ["After a bad dream, go back to sleep after calming the mind with a holy thought or mantra, and do not narrate it (Agni 229 v.15; Sushruta 29; Brahmavaivarta).",
                     "Remedies named in the texts: bathe, worship, sesame oblations, charity, the Gayatri, three nights in a temple (Agni 229; Sushruta 29). See remedies()."]
        elif lean == "mixed":
            tips += ["Mixed readings: the texts say to judge by the whole dream and by the later of two dreams in a night (Agni 229; Charaka 5.46)."]
        else:
            tips += ["The classical texts give no reading for the images found. Treat it as an ordinary dream."]
        if timing and timing.get("watch") in (3, 4) or (timing and timing.get("is_dawn_dream")):
            tips.append("A late-night or dawn dream is the strongest in the Puranic scheme (fruit sooner), but the same texts treat only a minority of dreams as meaningful.")
        tips.append("Modern advice: if the dream disturbed you, rest, breathe slowly, and talk it over with someone; if nightmares are frequent, see nightmare_and_sleep_safety().")
        return tips

    def judge_sequence(self, dreams: list[str]) -> dict:
        if not dreams or len(dreams) < 2:
            raise ValueError("give at least two dream descriptions in the order they occurred during the night")
        rows = []
        for i, t in enumerate(dreams, 1):
            det = self.index.detect(t)
            counts = Counter(self.index.get(d["id"]).verdict for d in det["symbols"])
            for c in det["combos"]:
                counts[c.verdict] += 1
            lean = _lean({k: counts.get(k, 0) for k in ("shubha", "ashubha", "mixed")})
            rows.append({"dream": i, "lean": LEAN_TEXT[lean], "lean_key": lean, "symbols": [d["id"] for d in det["symbols"]]})
        last = rows[-1]
        if last["lean_key"] in ("auspicious", "inauspicious"):
            final = f"By the rule 'the later dream decides' (Agni 229; Charaka 5.46; Sushruta 29), the night's verdict follows dream {last['dream']}: {last['lean']}."
        else:
            final = "The last dream has no clear classical lean, so the later-dream rule cannot be applied cleanly; judge the night as mixed."
        return {"dreams": rows, "verdict": final, "source_keys": ["agni", "charaka", "sushruta"], "disclaimer": DISCLAIMER}

    # ---------------------------------------------------------------- topics and comparison
    def topic(self, tid: str) -> dict:
        e = self.kb.get(tid)
        d = e.to_dict(True)
        d["source_citations"] = [{"key": k, "citation": self.sources.cite(k), "check": self.sources.items[k]["check"]} for k in e.sources if k in self.sources]
        d.pop("sources", None)
        return d

    def search(self, query: str, category: Optional[str] = None, limit: int = 8, stance: Optional[str] = None) -> dict:
        hits = self.kb.search(query, category, limit, stance)
        sym = self.index.detect(query)["symbols"]
        return {"query": query, "results": [dict(e.to_dict(False), score=round(sc, 2)) for sc, e in hits],
                "symbols_matched": [{"id": d["id"], "name": self.index.get(d["id"]).name} for d in sym][:5],
                "hint": "Use get_topic(id) for full details and lookup_symbol(name) for a symbol." if hits or sym else "No match: try fewer or different words."}

    def compare_traditions(self, query: str) -> dict:
        out: dict = {"query": query, "disclaimer": DISCLAIMER}
        hits = self.index.find_by_name(query, 1)
        if hits:
            out["symbol"] = self.symbol_view(hits[0].id)
        wanted = [e for sc, e in self.kb.search(query, None, 12) if e.category in ("world", "psychology", "science", "purana", "ayurveda", "vedic", "jyotish")]
        out["topics"] = [e.to_dict(False) for e in wanted[:6]]
        out["structural_parallels"] = self.kb.get("world_traditions_overview").to_dict(True)
        out["honest_limit"] = ("This server holds verified material for the Indian classical texts and for psychology and sleep science. It does not carry symbol-by-symbol tables for "
                               "Islamic, Greek, Chinese or other dream manuals, because those were not verified; the world-tradition topics describe each tradition's method and rules instead.")
        return out

    def remedies(self, kind: str = "all") -> dict:
        k = (kind or "all").strip().lower()
        table = {
            "vedic": ["remedies_vedic", "vedic_dream_hymns"], "puranic": ["remedies_puranic", "gajendra_remedy"],
            "ayurvedic": ["remedies_ayurvedic", "sushruta_remedy"], "islamic": ["islamic_etiquette"],
            "popular": ["remedies_popular"], "modern": ["remedies_modern", "nightmare_help"], "rules": ["do_dont_after_dream"],
        }
        if k == "all":
            ids = [i for v in table.values() for i in v]
        elif k in table:
            ids = table[k]
        else:
            return {"error": f"unknown kind {kind!r}", "valid": ["all"] + list(table)}
        seen, items = set(), []
        for i in ids:
            if i not in seen:
                seen.add(i)
                items.append(self.topic(i))
        return {"kind": k, "topics": items, "caution": "Traditional practices and modern treatments are different things. See nightmare_help for when to see a doctor."}

    def cases(self, name: Optional[str] = None) -> dict:
        if name:
            hits = [e for sc, e in self.kb.search(name, "case", 5)]
            if not hits:
                return {"found": False, "available": [e.id for e in self.kb.by_category("case")]}
            return {"found": True, "cases": [self.topic(e.id) for e in hits[:3]]}
        return {"cases": [e.to_dict(False) for e in self.kb.by_category("case")]}

    def glossary(self, term: Optional[str] = None) -> dict:
        g = self.kb.get("glossary_core")
        if not term:
            return {"glossary": g.to_dict(True)}
        t = term.strip().lower()
        lines = [x for x in g.body if t in x.lower()]
        extra = [dict(e.to_dict(False)) for sc, e in self.kb.search(term, None, 3)]
        return {"term": term, "matches": lines or ["No line in the core glossary mentions it."], "related_topics": extra}

    def overview(self) -> dict:
        h = self.health()
        return {
            "name": "Swapna Shastra MCP",
            "disclaimer": DISCLAIMER,
            "what_it_covers": {
                "foundations": "meaning of svapna, the four states, schools of Indian thought on dreams",
                "classical texts": "Vedic dream hymns, Agni, Brahmavaivarta and Padma Puranas, Charaka and Sushruta, Tajika astrology, epic dreams",
                "rules": "watch-of-night timing, which dreams count, what to do and not do after a dream, remedies",
                "symbols": f"{h['symbols']} symbols with classical, popular and psychological readings (English, Hindi, Marathi)",
                "world traditions": "Jain, Buddhist, Islamic, Jewish, Christian, Greek, Egyptian, Chinese, Japanese",
                "psychology and science": "Freud, Jung, continuity, sleep stages, nightmares, lucid dreaming, precognition evidence",
                "practice": "dream journal with pattern analysis, interpretation workflow, lucid-dream and dream-yoga guidance",
                "safety": "death-omen caution, nightmare help, Tele-MANAS",
            },
            "categories": h["topic_categories"],
            "main_tools": ["interpret_dream", "lookup_symbol", "assess_fruitfulness", "dream_timing", "judge_sequence", "search_knowledge", "get_topic", "journal_add", "journal_patterns"],
            "labels": {"text": "what a named classical text says", "tradition": "a cultural or religious teaching", "claim": "asserted but not verified here",
                       "science": "a research finding or model", "critique": "a sceptical or historical-critical point", "method": "a procedure", "guidance": "safety or usage advice", "legend": "a story or anecdote"},
            "stats": {k: h[k] for k in ("topics", "symbols", "combo_rules", "sources")},
        }


# --------------------------------------------------------------------------------------------------
# journal
# --------------------------------------------------------------------------------------------------
class Journal:
    """A local JSON dream journal. Nothing leaves the machine."""

    def __init__(self, path: Optional[str] = None, app: Optional[Swapna] = None) -> None:
        self.path = path or os.environ.get("SWAPNA_JOURNAL") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "journal", "journal.json")
        self.app = app
        self._lock = threading.Lock()

    def _load(self) -> dict:
        if not os.path.exists(self.path):
            return {"next": 1, "entries": []}
        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "entries" not in data:
            raise ValueError(f"{self.path} is not a Swapna journal file")
        return data

    def _save(self, data: dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def add(self, text: str, date: Optional[str] = None, time: Optional[str] = None, mood: Optional[str] = None, tags: Optional[list] = None,
            lucid: bool = False, recurring: bool = False, woke_up_after: Optional[bool] = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("the dream text is empty")
        d = date or _dt.date.today().isoformat()
        try:
            _dt.date.fromisoformat(d)
        except ValueError as exc:
            raise ValueError(f"bad date {d!r}; use YYYY-MM-DD") from exc
        watch = None
        if time:
            watch = eng.dream_timing(time).get("watch")
        symbols, lean = [], "none"
        if self.app:
            det = self.app.index.detect(text)
            symbols = [x["id"] for x in det["symbols"]]
            counts = Counter(self.app.index.get(i).verdict for i in symbols)
            for c in det["combos"]:
                counts[c.verdict] += 1
            lean = _lean(dict(counts))
        with self._lock:
            data = self._load()
            eid = f"d{data['next']:04d}"
            entry = {"id": eid, "date": d, "time": time, "watch": watch, "text": text, "mood": (mood or "").strip().lower() or None,
                     "tags": sorted({t.strip().lower() for t in (tags or []) if t.strip()}), "lucid": bool(lucid), "recurring": bool(recurring),
                     "woke_up_after": woke_up_after, "symbols": symbols, "classical_lean": lean, "saved_at": _dt.datetime.now().isoformat(timespec="seconds")}
            data["entries"].append(entry)
            data["next"] += 1
            self._save(data)
        return {"saved": entry, "total_entries": len(data["entries"]), "journal_file": self.path}

    def list(self, limit: int = 10, since: Optional[str] = None) -> dict:
        data = self._load()
        rows = data["entries"]
        if since:
            rows = [e for e in rows if e["date"] >= since]
        rows = sorted(rows, key=lambda e: (e["date"], e["id"]), reverse=True)[:limit]
        return {"total_entries": len(data["entries"]), "entries": rows}

    def search(self, query: str, limit: int = 10) -> dict:
        q = (query or "").strip().lower()
        if not q:
            raise ValueError("empty query")
        words = q.split()
        hits = []
        for e in self._load()["entries"]:
            hay = " ".join([e["text"].lower(), " ".join(e["tags"]), " ".join(e["symbols"]), e.get("mood") or ""])
            if all(w in hay for w in words):
                hits.append(e)
        hits.sort(key=lambda e: (e["date"], e["id"]), reverse=True)
        return {"query": query, "count": len(hits), "entries": hits[:limit]}

    def delete(self, entry_id: str) -> dict:
        with self._lock:
            data = self._load()
            keep = [e for e in data["entries"] if e["id"] != entry_id]
            if len(keep) == len(data["entries"]):
                return {"deleted": False, "reason": f"no entry {entry_id}"}
            data["entries"] = keep
            self._save(data)
        return {"deleted": True, "remaining": len(keep)}

    def patterns(self) -> dict:
        entries = self._load()["entries"]
        n = len(entries)
        if n == 0:
            return {"entries": 0, "message": "The journal is empty. Add dreams with journal_add."}
        sym = Counter(s for e in entries for s in e["symbols"])
        lean = Counter(e["classical_lean"] for e in entries)
        moods = Counter(e["mood"] for e in entries if e.get("mood"))
        watches = Counter(e["watch"] for e in entries if e.get("watch"))
        pairs: Counter = Counter()
        for e in entries:
            ss = sorted(set(e["symbols"]))
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    pairs[(ss[i], ss[j])] += 1
        months = Counter(e["date"][:7] for e in entries)
        out = {
            "entries": n,
            "date_range": [min(e["date"] for e in entries), max(e["date"] for e in entries)],
            "most_frequent_symbols": [{"symbol": s, "dreams": c} for s, c in sym.most_common(10)],
            "recurring_symbols": [s for s, c in sym.items() if c >= 2][:20],
            "symbol_pairs_together": [{"pair": list(p), "dreams": c} for p, c in pairs.most_common(5) if c >= 2],
            "classical_lean_counts": dict(lean),
            "moods": dict(moods),
            "dreams_by_watch_of_night": {str(k): v for k, v in sorted(watches.items())},
            "dreams_per_month": dict(sorted(months.items())),
            "lucid_dreams": sum(1 for e in entries if e["lucid"]),
            "marked_recurring": sum(1 for e in entries if e["recurring"]),
        }
        notes = []
        if n < 10:
            notes.append("Fewer than ten dreams: patterns are only suggestive.")
        if lean.get("inauspicious", 0) > n / 2 and n >= 5:
            notes.append("Most entries lean inauspicious by the classical lists; modern research links frequent unpleasant dreams to stress and poor sleep far more than to omens. If this troubles you, see nightmare_and_sleep_safety.")
        if notes:
            out["notes"] = notes
        out["privacy"] = f"Stored only in {self.path}"
        return out
