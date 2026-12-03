"""Swapna Shastra (dream interpretation) MCP server.

    python swapna/main.py             # stdio
    python swapna/main.py --http      # http://127.0.0.1:8010/mcp

All knowledge is local data (see sw_core.py); there are no network calls at run time. Every reading names its
source and its stance (text / tradition / claim / science / critique / method / guidance / legend).
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP  # noqa: E402

import sw_engine as eng  # noqa: E402
from sw_core import KnowledgeError  # noqa: E402
from sw_interpret import DISCLAIMER, Journal, Swapna  # noqa: E402

INSTRUCTIONS = """Swapna Shastra: Indian dream lore, with comparisons to world traditions and to modern sleep science.
How to use it well:
- To read a dream, call interpret_dream with the description (add time_of_night, own_dosha, and the yes/no context flags when known). It returns symbol readings labelled classical (traced to a text), popular, or psychological, plus classical rules about which dreams count.
- Always present results as what traditions SAY, never as predictions; relay the disclaimer and any death_omen_note or support_note exactly in spirit, kindly and without alarm.
- For one image use lookup_symbol; for a theme (wealth, son, death-omen) use symbols_by_outcome; for rules and texts use search_knowledge then get_topic.
- Never claim dreams foretell events. Say where the texts disagree (topic text_disagreements).
- If the person seems distressed or mentions self-harm, put support first (nightmare_and_sleep_safety)."""

mcp = FastMCP("swapna", instructions=INSTRUCTIONS)
APP = Swapna()
JOURNAL = Journal(app=APP)


def _safe(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (KnowledgeError, eng.EngineError, ValueError) as exc:
            return {"error": str(exc)}
    return wrapper


def tool(fn):
    return mcp.tool()(_safe(fn))


# ------------------------------------------------------------------ orientation
@tool
def swapna_overview() -> dict:
    """What this server covers, how readings are labelled, and which tools to start with."""
    return APP.overview()


@tool
def server_health() -> dict:
    """Self-check: counts of topics, symbols, rules and sources, and any data problems found by validation."""
    return APP.health()


@tool
def list_topics(category: Optional[str] = None) -> dict:
    """List topic ids and titles, optionally for one category.

    Categories: foundations, vedic, purana, ayurveda, jyotish, timing, remedy, world, psychology, science, lucid, case, safety, glossary, faq, practice.
    """
    if category:
        items = APP.kb.by_category(category)
        if not items:
            return {"error": f"no topics in category {category!r}", "categories": APP.kb.categories()}
    else:
        items = APP.kb.all()
    return {"count": len(items), "categories": APP.kb.categories(), "topics": [{"id": e.id, "category": e.category, "title": e.title, "stance": e.stance} for e in items]}


@tool
def get_topic(topic_id: str) -> dict:
    """Full text of one topic by id (see list_topics / search_knowledge), with source citations and related topic ids."""
    return APP.topic(topic_id)


@tool
def search_knowledge(query: str, category: Optional[str] = None, stance: Optional[str] = None, limit: int = 8) -> dict:
    """Ranked search across all topics (texts, rules, traditions, science). Also reports which dream symbols the query mentions.

    stance filters to one of: text, tradition, claim, science, critique, method, guidance, legend.
    """
    return APP.search(query, category, max(1, min(limit, 25)), stance)


@tool
def list_sources(check: Optional[str] = None) -> dict:
    """The bibliography. check = registry (DOI verified), web (page read), or reference (background, not re-checked)."""
    keys = [k for k in APP.sources.keys() if not check or APP.sources.items[k]["check"] == check]
    return {"count": len(keys), "sources": [{"key": k, "check": APP.sources.items[k]["check"], "citation": APP.sources.items[k]["citation"]} for k in keys],
            "check_meanings": APP.sources.checks}


@tool
def get_source(key: str) -> dict:
    """One bibliography entry, including how it was checked and a URL where available."""
    return APP.sources.get(key)


# ------------------------------------------------------------------ symbols
@tool
def lookup_symbol(name: str) -> dict:
    """Readings for one dream image (English, Hindi, Marathi or transliteration), e.g. 'snake', 'सांप', 'teeth', 'hathi'.

    Returns classical readings by source, then popular and psychological readings, each labelled.
    """
    return APP.lookup(name)


@tool
def list_symbols(group: Optional[str] = None, verdict: Optional[str] = None, outcome: Optional[str] = None, limit: int = 60) -> dict:
    """Browse the symbol dictionary. group: animal, nature, body, person, event, act, object, food, place, modern. verdict: shubha, ashubha, mixed, unclassed."""
    return APP.list_symbols(group, verdict, outcome, max(1, min(limit, 300)))


@tool
def symbols_by_outcome(outcome: str) -> dict:
    """Which images the classical texts link to an outcome: wealth, kingship, son, wife, learning, health, cure, long-life, victory, renown, fortune, prosperity, danger, disease, sorrow, loss, death-omen, disgrace, difficulty."""
    return APP.symbols_by_outcome(outcome)


# ------------------------------------------------------------------ interpretation
@tool
def interpret_dream(description: str, time_of_night: Optional[str] = None, sunrise: str = "06:00", sunset: str = "18:00",
                    dream_date: Optional[str] = None, woke_up_after: Optional[bool] = None, slept_again: Optional[bool] = None,
                    own_dosha: Optional[str] = None, daytime_nap: bool = False, anxious_or_ill: bool = False,
                    hungry_or_heavy_meal: bool = False, mind_full_of_day_events: bool = False) -> dict:
    """Read a dream through Swapna Shastra.

    description: the dream in plain words (English, Hindi or Marathi). One dream per call; use judge_sequence for several in one night.
    time_of_night: local clock time of the dream ('04:30' or '4:30 am') to get the watch of the night and the classical delay.
    own_dosha: vata, pitta or kapha, to test the 'matches your own temperament' filter.
    The booleans apply classical filters (daytime nap, anxious/ill dreamer, heavy meal, day-residue).
    Results are traditions reported with sources, not predictions.
    """
    return APP.interpret(description, time_of_night, sunrise, sunset, dream_date, woke_up_after, slept_again, own_dosha, daytime_nap,
                         anxious_or_ill, hungry_or_heavy_meal, mind_full_of_day_events)


@tool
def judge_sequence(dreams: list[str]) -> dict:
    """Two or more dreams from the same night, in order: applies the rule 'the later dream decides' (Agni Purana 229, Charaka 5.46)."""
    return APP.judge_sequence(dreams)


@tool
def interpretation_checklist() -> dict:
    """The questions to ask the dreamer before interpreting, each with the text that makes it relevant."""
    return {
        "questions": [
            {"ask": "What time of night did the dream occur, and did you wake up straight after (or go back to sleep)?", "why": "The watch of the night sets the traditional delay; dawn dreams are strongest; sleeping again spoils a good dream (Agni 229; Brahmavaivarta; Charaka 5.45)."},
            {"ask": "Was it a daytime nap, or a very short or very long dream?", "why": "Such dreams are fruitless (Charaka 5.44)."},
            {"ask": "Were you ill, feverish, anxious, hungry, or had you eaten heavily?", "why": "Anxious or sick dreamers' dreams are futile (Brahmavaivarta 7-8); body-state dreams are the 'doshaja' type (Charaka)."},
            {"ask": "What is your constitution (vata, pitta, kapha), if you know it?", "why": "A dream that matches your own temperament is ineffectual (Sushruta 29; Padma 120)."},
            {"ask": "Is the dream a clear memory, or half-forgotten and reconstructed?", "why": "A forgotten dream is ineffectual (Sushruta 29)."},
            {"ask": "Did another dream follow it the same night?", "why": "The later dream decides (Agni 229; Charaka 5.46)."},
            {"ask": "What has been on your mind in the last few days?", "why": "Premeditated thought and day residue make a dream ineffectual (Sushruta 29), as the continuity hypothesis expects."},
            {"ask": "How did you feel in the dream and when you woke?", "why": "Modern interpreters (Hartmann, Jung) weigh the emotion above the image; it also shows whether a nightmare needs attention."},
            {"ask": "Has this dream recurred, or is it linked to a life event?", "why": "Recurrent dreams are linked to unresolved stress or trauma more than to omens (recurrent_dreams_science)."},
        ],
        "disclaimer": DISCLAIMER,
    }


@tool
def assess_fruitfulness(dream_type: Optional[str] = None, daytime_nap: bool = False, too_short: bool = False, too_long: bool = False,
                        anxious_or_ill: bool = False, forgotten_or_reconstructed: bool = False, premeditated_daytime_thought: bool = False,
                        matches_own_temperament: bool = False, followed_by_auspicious_dream: bool = False, dream_was_inauspicious: Optional[bool] = None,
                        slept_again_after_good_dream: bool = False, told_someone_same_night: bool = False, hungry_or_heavy_meal: bool = False,
                        mind_full_of_day_events: bool = False) -> dict:
    """Apply the classical filters that discount a dream (Charaka 5.44-46, Sushruta 29, Brahmavaivarta 7-9, Agni 229). Returns which rules fire, with citations.

    dream_type, if known, is one of drishta, shruta, anubhuta, prarthita, kalpita, bhavika, doshaja.
    """
    return eng.assess_fruitfulness(dream_type, daytime_nap, too_short, too_long, anxious_or_ill, forgotten_or_reconstructed, premeditated_daytime_thought,
                                   matches_own_temperament, followed_by_auspicious_dream, dream_was_inauspicious, slept_again_after_good_dream,
                                   told_someone_same_night, hungry_or_heavy_meal, mind_full_of_day_events)


@tool
def classify_dream_type(description: str, day_residue: Optional[bool] = None, sound_while_asleep: Optional[bool] = None, body_sensation: Optional[bool] = None,
                        strong_wish: Optional[bool] = None, felt_unwell: Optional[bool] = None, symbolic_omen_like: Optional[bool] = None) -> dict:
    """Heuristic guess at Charaka's seven kinds (seen, heard, experienced, desired, imagined, prophetic, humoral) from the text and yes/no hints."""
    det = APP.index.detect(description)
    return eng.classify_dream_type(description, day_residue, sound_while_asleep, body_sensation, strong_wish, felt_unwell, symbolic_omen_like, APP.omen_score(det))


@tool
def dream_timing(local_time: str, sunrise: str = "06:00", sunset: str = "18:00", dream_date: Optional[str] = None,
                 woke_up_after: Optional[bool] = None, slept_again: Optional[bool] = None) -> dict:
    """Which watch (prahar) of the night a dream fell in and what the Agni, Brahmavaivarta, Charaka and Padma texts say about when it bears fruit.

    Times as '04:30' or '4:30 am'. Give the real local sunrise and sunset for better watch boundaries. dream_date (YYYY-MM-DD) adds outer dates of the 'within X' windows.
    """
    return eng.dream_timing(local_time, sunrise, sunset, dream_date, woke_up_after, slept_again)


@tool
def dosha_dream_analysis(description: str, own_dosha: Optional[str] = None) -> dict:
    """Which dosha (vata, pitta, kapha) the dream imagery leans towards, using Sushruta 29 and Padma Purana 120 plus popular Ayurvedic lists (counted less)."""
    return eng.dosha_analysis(description, own_dosha)


@tool
def tajika_dream_theme(planet: str, planet_is_dignified: Optional[bool] = None) -> dict:
    """Dream theme assigned to a planet in the Tajika 'judgement of dreams' (Varshatantra 18.48-50 via the Hayanaratna). planet: sun, moon, mars, mercury, jupiter, venus, saturn, rahu, ketu."""
    return eng.tajika_theme(planet, planet_is_dignified)


@tool
def what_to_do_after(kind: str = "unknown") -> dict:
    """What the traditions advise after a dream. kind: good, bad, frightening, unknown. Includes Hindu, Islamic and modern advice, labelled."""
    k = (kind or "unknown").strip().lower()
    if k not in ("good", "bad", "frightening", "unknown"):
        return {"error": "kind must be good, bad, frightening or unknown"}
    out: dict = {"kind": k, "disclaimer": DISCLAIMER}
    if k in ("good", "unknown"):
        out["after_a_good_dream"] = {
            "hindu_classical": ["Do not go back to sleep (Agni 229 v.19; Charaka 5.45; Brahmavaivarta 9).", "Do not tell it the same night; later, tell it only to a learned or kind person (Brahmavaivarta 9-12)."],
            "islamic": ["Praise God, be glad, and tell it to those you love, not to those you dislike (hadith reports summarised by IslamQA)."],
            "modern": ["Write it down while it is fresh (dream_journal_method)."]}
    if k in ("bad", "frightening", "unknown"):
        out["after_a_bad_dream"] = {
            "hindu_classical": ["Go back to sleep after calming the mind with a holy thought or the mantra of any god (Agni 229 v.15; Sushruta 29; Brahmavaivarta).",
                                "Do not tell it to anyone (Sushruta 29).",
                                "In the morning: bathe, worship, make sesame oblations, give charity; stay three nights in a temple if the dream was grave (Agni 229; Sushruta 29)."],
            "vedic": ["Recite RV 10.164 or AV 7.100.1, the old dream-averting hymns (remedies_vedic)."],
            "islamic": ["Spit lightly three times to the left, seek refuge in God, turn over, do not mention it, and pray (hadith reports summarised by IslamQA)."],
            "modern": ["Slow breathing, a drink of water, light on, orient yourself in the room; do not try to solve it at 3 am.",
                       "If nightmares are frequent, see a doctor: image rehearsal therapy works (AASM 2018). See nightmare_help."]}
    out["more"] = "Full rules: get_topic('do_dont_after_dream'); remedies(kind)."
    return out


@tool
def remedies(kind: str = "all") -> dict:
    """Remedies for bad dreams. kind: all, vedic, puranic, ayurvedic, islamic, popular, modern, rules."""
    return APP.remedies(kind)


@tool
def compare_traditions(query: str) -> dict:
    """Compare how Indian, psychological and other traditions treat an image or a theme (e.g. 'snake', 'teeth', 'narrating a dream', 'dawn dream')."""
    return APP.compare_traditions(query)


@tool
def scriptural_dreams(name: Optional[str] = None) -> dict:
    """Famous dreams from scripture, epics and history (Trijata, Bharata, Trishala's fourteen, Maya, Pasenadi, Joseph, Ramanujan...). Omit name to list them."""
    return APP.cases(name)


@tool
def lucid_dreaming_guide(topic: Optional[str] = None) -> dict:
    """Lucid dreaming, dream yoga (Tibetan), Yoga Sutra 1.38, yoga nidra, techniques and risks. Optionally filter by a topic word."""
    ids = [e.id for e in APP.kb.by_category("lucid")]
    if topic:
        ids = [e.id for sc, e in APP.kb.search(topic, "lucid", 6)] or ids
    return {"topics": [APP.topic(i) for i in ids], "also_see": ["dream_journal_method", "dream_incubation"], "caution": "See lucid_dreaming_risks before practising."}


@tool
def nightmare_and_sleep_safety(concern: Optional[str] = None) -> dict:
    """Safety guidance: death-omen caution, when nightmares need a doctor, sleep paralysis, and the Tele-MANAS helpline (India: 14416)."""
    ids = ["death_omen_caution", "nightmare_help", "medical_disclaimer", "nightmare_science", "sleep_paralysis_science", "remedies_modern"]
    out = {"topics": [APP.topic(i) for i in ids],
           "help": "India: emergency 112; Tele-MANAS 14416 or 1-800-89-14416 (free, 24x7). Elsewhere: your local emergency number or crisis line."}
    if concern:
        out["search"] = APP.search(concern, None, 5)
    return out


@tool
def glossary(term: Optional[str] = None) -> dict:
    """Glossary of Sanskrit, Arabic, Greek and scientific terms used in dream lore. Optionally look up one term."""
    return APP.glossary(term)


# ------------------------------------------------------------------ journal
@tool
def journal_add(text: str, date: Optional[str] = None, time: Optional[str] = None, mood: Optional[str] = None, tags: Optional[list[str]] = None,
                lucid: bool = False, recurring: bool = False, woke_up_after: Optional[bool] = None) -> dict:
    """Save a dream in the local journal (a JSON file on this machine). Symbols and the classical lean are detected automatically. date YYYY-MM-DD (default today); time like '04:30'."""
    return JOURNAL.add(text, date, time, mood, tags, lucid, recurring, woke_up_after)


@tool
def journal_list(limit: int = 10, since: Optional[str] = None) -> dict:
    """Most recent journal entries (optionally since YYYY-MM-DD)."""
    return JOURNAL.list(max(1, min(limit, 100)), since)


@tool
def journal_search(query: str, limit: int = 10) -> dict:
    """Find journal entries containing all the words in the query (text, tags, symbol ids, mood)."""
    return JOURNAL.search(query, max(1, min(limit, 100)))


@tool
def journal_patterns() -> dict:
    """Patterns across the journal: most frequent and recurring symbols, symbol pairs, classical-lean counts, moods, watch of night, lucid dreams."""
    return JOURNAL.patterns()


@tool
def journal_delete(entry_id: str) -> dict:
    """Delete one journal entry by id (for example 'd0003')."""
    return JOURNAL.delete(entry_id)


# ------------------------------------------------------------------ resources and prompts
@mcp.resource("swapna://overview")
def overview_resource() -> str:
    import json
    return json.dumps(APP.overview(), ensure_ascii=False, indent=1)


@mcp.resource("swapna://topic/{topic_id}")
def topic_resource(topic_id: str) -> str:
    import json
    return json.dumps(_safe(APP.topic)(topic_id), ensure_ascii=False, indent=1)


@mcp.prompt()
def interpret_my_dream(description: str) -> str:
    """Guided prompt for a careful reading of one dream."""
    return ("Please read the following dream using the swapna tools. First call interpretation_checklist and ask me only the questions that matter "
            "if I have not already said. Then call interpret_dream with everything I have told you. Present: (1) the classical readings by source, "
            "keeping the labels classical / popular / psychological; (2) whether the classical filters discount the dream; (3) the timing; (4) the modern, "
            "psychological view; (5) gentle suggestions. Make clear these are traditions, not predictions, and be kind if the dream was frightening.\n\nDream: " + description)


@mcp.prompt()
def review_my_dream_journal() -> str:
    """Guided prompt to review recurring themes in the journal."""
    return ("Call journal_patterns, then for the top three recurring symbols call lookup_symbol. Summarise recurring themes in a warm, non-alarming tone, "
            "connect them with what the continuity hypothesis predicts (waking concerns), mention classical readings only as tradition, and suggest what to track next.")


if __name__ == "__main__":
    mcp.run()
