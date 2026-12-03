"""Past-Life Regression (PLR) MCP server. Free, local, deterministic: no web APIs, no randomness, no stored sessions.

A researched knowledge base (history, traditions, techniques, schools, evidence and critique, cases, safety and ethics, themes, historical
plausibility data, astrology lore, glossary, reading list) plus computed tools (client screening, session planner, leading-question analyser,
anachronism checker, claim assessor, population arithmetic, astrology lookup).

Stance: the server never asserts that reincarnation is real or unreal. Every entry carries a stance label (fact / claim / critique / tradition /
method / guidance / mixed) so you can see who says what and on what evidence.

Run as a script (NOT `python -m`) so the folder name `mcp` does not shadow the official `mcp` SDK:

    python mcp/pastlife/main.py            # stdio
    python mcp/pastlife/main.py --http     # streamable-http on 127.0.0.1:8023/mcp
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

import pl_logic as L
import pl_methods
import pl_safety
import pl_science
import pl_misc
import pl_eras
import pl_themes

KB = L.load_kb()

mcp = FastMCP(
    "pastlife",
    instructions=(
        "Past-life regression (PLR) knowledge and tools. Start with plr_topic_map, then search_knowledge or get_entry. "
        "The server reports what traditions, practitioners and researchers claim and what critics and experiments found; it does not "
        "assert that reincarnation is real or unreal, and it is not medical advice. Use screen_client before build_session_plan; "
        "use check_era_plausibility, assess_claim and review_transcript to evaluate a regression story critically; use get_safety_guidance for ethics and risks. "
        "If someone describes a crisis, give get_crisis_resources first."
    ),
)

_RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register a read-only tool and turn unexpected exceptions into structured errors."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            return {"error": f"{type(exc).__name__}: {exc}"}

    return mcp.tool(annotations=_RO)(wrapper)


def _not_found(name: str, category: Optional[str] = None) -> dict:
    return {"error": f"no entry found for '{name}'", "did_you_mean": [h["title"] + f" ({h['id']})" for h in KB.search(name, limit=5, category=category)],
            "hint": "Use search_knowledge for broader queries."}


def _entry(name: str, category: Optional[str] = None) -> dict:
    e = KB.find(name, category)
    if not e:
        return _not_found(name, category)
    d = e.to_dict()
    related = [h for h in KB.search(e.title + " " + " ".join(e.tags[:3]), limit=6, category=None) if h["id"] != e.id][:4]
    d["related"] = [{"id": r["id"], "title": r["title"], "category": r["category"]} for r in related]
    return d


# ------------------------------------------------------------------------------------------------- orientation
@tool
def plr_topic_map() -> dict:
    """Map of everything the server covers: topics with entry ids, category counts, and which tool to use for what. Call this first."""
    topics = {grp: [{"id": i, "title": KB.get(i).title} for i in ids] for grp, ids in L.TOPIC_MAP.items()}
    return {
        "about": "Past-life regression: practice, history, traditions, evidence and critique, ethics and safety, with computed tools.",
        "categories": KB.categories(), "total_entries": len(KB), "starting_points": topics,
        "tools_by_purpose": {
            "find information": ["search_knowledge", "get_entry", "list_entries", "get_faq", "get_glossary"],
            "history and people": ["get_timeline", "get_person"],
            "traditions": ["get_tradition", "compare_traditions"],
            "practice": ["get_technique", "list_techniques", "compare_approaches", "get_session_scripts", "get_question_bank", "analyze_question", "review_transcript", "build_session_plan"],
            "evidence": ["get_evidence", "get_hypotheses", "get_case", "list_cases", "assess_claim", "build_verification_plan"],
            "plausibility": ["list_eras", "get_era", "check_era_plausibility", "population_history"],
            "safety": ["screen_client", "get_safety_guidance", "get_crisis_resources"],
            "themes": ["get_symptom_theme"],
            "astrology": ["astro_past_life_indicators"],
            "reading": ["get_reading_list", "get_organizations"],
        },
        "stance_labels": {"fact": "documented", "claim": "asserted by practitioners/researchers", "critique": "sceptical or experimental",
                          "tradition": "religious/cultural teaching", "method": "how practitioners work", "guidance": "recommended practice", "mixed": "several views"},
        "disclaimer": L.DISCLAIMER,
    }


@tool
def search_knowledge(query: str, category: Optional[str] = None, limit: int = 8) -> dict:
    """Ranked keyword search over the whole knowledge base (e.g. 'affect bridge', 'false memories hypnosis', 'Tibetan bardo', 'birthmarks').
    category optionally restricts to: history, person, tradition, technique, school, science, case, safety, theme, era, astro, glossary, book, org, faq."""
    limit = max(1, min(25, limit))
    if category and category not in KB.categories():
        return {"error": f"unknown category '{category}'", "valid": list(KB.categories())}
    hits = KB.search(query, limit=limit, category=category)
    return {"query": query, "count": len(hits), "results": hits, "next": "Use get_entry with an id for full detail."}


@tool
def get_entry(entry: str) -> dict:
    """Full detail for any entry by id or name (e.g. 'sci_spanos_1991', 'Helen Wambach', 'affect bridge'), with related entries."""
    return _entry(entry)


@tool
def list_entries(category: str, limit: int = 100) -> dict:
    """List entries in a category (id, title, one-line summary). Categories: history, person, tradition, technique, school, science, case, safety, theme, era, astro, glossary, book, org, faq."""
    cats = KB.categories()
    if category not in cats:
        return {"error": f"unknown category '{category}'", "valid": cats}
    rows = [e.to_dict(full=False) for e in KB.by_category(category)][: max(1, min(300, limit))]
    return {"category": category, "total": cats[category], "returned": len(rows), "entries": rows}


# ------------------------------------------------------------------------------------------------- history / people
@tool
def get_timeline(start_year: Optional[int] = None, end_year: Optional[int] = None) -> dict:
    """Dated timeline of past-life ideas, regression practice and research (BCE years negative). Optional start_year/end_year filter."""
    return L.timeline(start_year, end_year)


@tool
def get_person(name: str) -> dict:
    """Biography, contribution, method and critiques of a pioneer or researcher (Stevenson, Tucker, Wambach, Netherton, Weiss, Woolger, TenDam, Newton, Cannon, Fiore, Spanos, Loftus, ...)."""
    return _entry(name, "person")


# ------------------------------------------------------------------------------------------------- traditions
@tool
def get_tradition(name: str) -> dict:
    """What a religion or culture teaches about rebirth and remembering past lives (Hinduism, Buddhism, Jainism, Greek, Jewish, Christian, Islam/Druze, Spiritism, indigenous, ...)."""
    return _entry(name, "tradition")


@tool
def compare_traditions(names: Optional[list[str]] = None) -> dict:
    """Side-by-side comparison of traditions: is rebirth core, is there a permanent self, can past lives be recalled, the goal, and attitude to regression. Omit names for all."""
    return L.compare_traditions(names)


# ------------------------------------------------------------------------------------------------- practice
@tool
def get_technique(name: str) -> dict:
    """Detail on a technique or school: inductions, deepening, bridges (affect, somatic, visual, verbal), orientation, death scene, LBL, QHHT, DMP, grounding, documentation, ..."""
    e = KB.find(name, "technique") or KB.find(name, "school")
    return e.to_dict() if e else _not_found(name)


@tool
def list_techniques(kind: str = "all") -> dict:
    """List techniques and schools. kind: 'technique', 'school' or 'all'."""
    if kind not in ("all", "technique", "school"):
        return {"error": "kind must be all, technique or school"}
    cats = ["technique", "school"] if kind == "all" else [kind]
    return {c: [{"id": e.id, "title": e.title, "summary": e.summary} for e in KB.by_category(c)] for c in cats}


@tool
def compare_approaches(a: str, b: str) -> dict:
    """Compare two techniques or schools (e.g. 'Netherton Method' vs 'Deep Memory Process'; 'LBL' vs 'QHHT')."""
    ea = KB.find(a, "technique") or KB.find(a, "school")
    eb = KB.find(b, "technique") or KB.find(b, "school")
    if not ea:
        return _not_found(a)
    if not eb:
        return _not_found(b)
    return {"a": ea.to_dict(), "b": eb.to_dict(), "evidence_note": "Neither approach has controlled evidence of retrieving verifiable past-life memories; see get_evidence('clinical outcomes').",
            "disclaimer": L.DISCLAIMER}


@tool
def get_session_scripts(name: Optional[str] = None) -> dict:
    """Original, ethically framed script snippets: grounded_imagery_opening, deepening_staircase, bridge_open_invitation, observer_stance, return_and_ground. Omit name for all."""
    scripts = pl_methods.INDUCTION_SCRIPTS
    if name:
        if name not in scripts:
            return {"error": f"unknown script '{name}'", "available": list(scripts)}
        return {name: scripts[name]}
    return {"scripts": scripts, "use": "For qualified practitioners and educational use; adapt to the person; never use with a red-flag screening result.", "disclaimer": L.DISCLAIMER}


@tool
def get_question_bank(phase: Optional[str] = None) -> dict:
    """Non-leading question bank by phase: orientation, life_events, emotion, death, meaning, reality_check, closing. Omit phase for all."""
    qb = pl_methods.QUESTION_BANK
    if phase:
        if phase not in qb:
            return {"error": f"unknown phase '{phase}'", "available": list(qb)}
        return {phase: qb[phase]}
    return {"phases": qb, "principle": "Open, present-tense, no names/eras/roles supplied; accept 'I don't know'."}


@tool
def analyze_question(question: str) -> dict:
    """Score a practitioner's question for leading wording (yes/no openers, naming eras/roles/trauma, tag questions, presuppositions) and suggest neutral alternatives."""
    return L.analyze_question(question)


@tool
def review_transcript(transcript: str, year: Optional[int] = None, era_id: Optional[str] = None, region: Optional[str] = None) -> dict:
    """Review a regression transcript written as alternating lines ('Therapist: ...' / 'Client: ...'). Reports leading questions, practitioner-introduced details that the client later
    echoes (contamination), pressure after 'I don't know', talk share, client-originated specifics, and (if year or era_id is given) anachronisms in the client's statements.
    Returns a suggestion-risk grade (low / some / high) with recommendations."""
    return L.review_transcript(transcript, year, era_id, region)


@tool
def build_verification_plan(story: str, year: Optional[int] = None, region: Optional[str] = None) -> dict:
    """Turn a regression story into a verification protocol: a freeze list of specific vs vague details, base-rate warnings for common names, where to search (people, places, dates, roles,
    death events, objects, language; India/Europe/Americas-specific archives), a 7-step blind protocol and common pitfalls. Does not search anything itself."""
    return L.build_verification_plan(story, year, region)


@tool
def build_session_plan(goal: str = "", approach: str = "standard", duration_minutes: Optional[int] = None, screening_level: str = "unscreened",
                       include_scripts: bool = True, include_interlife: Optional[bool] = None) -> dict:
    """Build an ethically framed session outline with timings, steps, scripts, question banks, consent statement and documentation template.
    approach: standard | affect_bridge | deep_memory | lbl | group | self_guided. screening_level (the 'level' from screen_client): green | amber | red | unscreened (default; the plan then starts with a warning to screen first). Red returns a referral, not a plan."""
    return L.build_session_plan(goal, approach, duration_minutes, screening_level, include_scripts, include_interlife)


# ------------------------------------------------------------------------------------------------- safety
@tool
def screen_client(answers: dict[str, bool]) -> dict:
    """Contraindication screen. Pass {key: true/false}; keys include suicidal_thoughts, psychosis_current_or_history, mania_recent, dissociative_disorder,
    severe_trauma_unprocessed, intoxicated, minor_without_guardian, wants_to_prove_accusation, seizure_disorder, severe_depression, pregnancy, grief_recent, ... (call with {} to list keys).
    Returns green / amber / red with reasons, 'incomplete' if answers are missing or unrecognised, or 'not_screened' for {} (never read those as safe). Not a clinical assessment."""
    return L.screen_client(answers)


@tool
def get_safety_guidance(topic: Optional[str] = None) -> dict:
    """Safety, ethics and consumer guidance: overview, contraindications, adverse effects, false-memory risk, informed consent, abreaction, ethical debate, professional bodies,
    red flags in practitioners, questions to ask, legal notes, children, self-regression. Omit topic for the overview."""
    if not topic:
        return _entry("safety_overview")
    e = KB.find(topic, "safety")
    return e.to_dict() if e else _not_found(topic, "safety")


@tool
def get_crisis_resources(country: Optional[str] = None) -> dict:
    """Crisis and mental-health helplines (India, United States, United Kingdom, international directory). Verify numbers locally; call your emergency number if in danger."""
    res = pl_safety.CRISIS_RESOURCES
    if country:
        key = next((k for k in res if k.lower() == country.lower()), None)
        if not key or key == "note":
            return {"error": f"no listing for '{country}'", "available": [k for k in res if k != "note"], "note": res["note"], "international": res["International"]}
        return {"country": key, "resources": res[key], "note": res["note"]}
    return res


# ------------------------------------------------------------------------------------------------- evidence
@tool
def get_evidence(topic: Optional[str] = None) -> dict:
    """Scientific evidence and critique. topic examples: 'overview', 'Stevenson criticisms', 'Spanos 1991', 'false memory', 'birthmarks', 'hypnosis memory', 'xenoglossy',
    'population argument', 'clinical outcomes', 'therapeutic mechanisms', 'ideal study'. Omit for the balanced overview."""
    if not topic:
        return _entry("sci_overview")
    e = KB.find(topic, "science")
    return e.to_dict() if e else _not_found(topic, "science")


@tool
def get_hypotheses() -> dict:
    """The nine competing explanations (reincarnation, cryptomnesia, imagination/role enactment, false memory, parental shaping, super-psi, genetic memory, spirit influence, psychopathology), each with what it explains well, what it struggles with and what would need to be shown."""
    return {"hypotheses": pl_science.HYPOTHESES, "note": "The explanations are not mutually exclusive; different cases may involve different processes.", "disclaimer": L.DISCLAIMER}


@tool
def get_case(name: str) -> dict:
    """A notable case with claims, investigations and critiques: Bridey Murphy, Shanti Devi, Kumkum Verma, Chanai, James Leininger, 'Catherine' (Weiss), Jane Evans/Bloxham, Helene Smith, American cases, Burmese-Japanese cases, Thai intermission cases."""
    return _entry(name, "case")


@tool
def list_cases() -> dict:
    """List the case library."""
    return {"cases": [e.to_dict(full=False) for e in KB.by_category("case")]}


@tool
def assess_claim(recorded_before_verification: bool = False, verified_specific_details: int = 0, incorrect_details: int = 0,
                 details_unavailable_by_normal_means: bool = False, independent_investigator: bool = False, birthmark_match_documented: bool = False,
                 spontaneous_child_case: bool = False, prior_contact_between_families: bool = False, prior_exposure_to_period: bool = False,
                 leading_questions_used: bool = False, hypnosis_or_guided_imagery_used: bool = False, claims_famous_figure: bool = False,
                 anachronisms_found: int = 0) -> dict:
    """Rate the evidential quality of a past-life claim with a transparent checklist (0-100 with every factor shown, alternative explanations to rule out, next steps).
    Rates the quality of evidence, not whether reincarnation is true."""
    return L.assess_claim(recorded_before_verification, verified_specific_details, incorrect_details, details_unavailable_by_normal_means, independent_investigator,
                          birthmark_match_documented, spontaneous_child_case, prior_contact_between_families, prior_exposure_to_period, leading_questions_used,
                          hypnosis_or_guided_imagery_used, claims_famous_figure, anachronisms_found)


# ------------------------------------------------------------------------------------------------- plausibility
@tool
def list_eras() -> dict:
    """List the historical eras with everyday-life data (Egypt, Mesopotamia, Indus, Maurya, Greece, Rome, China, medieval Europe, Islamic Golden Age, Mughal India, pre-Columbian Americas, Tudor, colonial, Victorian/Raj, world wars, Viking, Japan, West Africa)."""
    return {"eras": [{"id": e["id"], "label": e["label"], "start": e["start"], "end": e["end"], "regions": e["regions"]} for e in pl_eras.ERAS]}


@tool
def get_era(name: str) -> dict:
    """Everyday-life details for an era (clothing, footwear, food, housing, money, technology, writing, causes of death, what did not yet exist). Accepts an id or name."""
    e = KB.find(name, "era")
    return e.to_dict() if e else _not_found(name, "era")


@tool
def check_era_plausibility(text: str, year: Optional[int] = None, era_id: Optional[str] = None, region: Optional[str] = None) -> dict:
    """Scan a regression description for anachronisms (potatoes, tea, forks, paper, guns, AD/BC dates...). Give year (BCE negative) or era_id; region optional (europe, india, east asia, africa, mideast, americas)."""
    return L.check_era_plausibility(text, year, era_id, region)


@tool
def population_history(year: int) -> dict:
    """World population estimate (low/high/mid, millions) for a year from 10,000 BCE to 2022, ratio to today, humans-ever-born figures, and the standard replies to the 'where do the souls come from?' objection."""
    return L.population_history(year)


# ------------------------------------------------------------------------------------------------- themes / astro / reference
@tool
def get_symptom_theme(theme: str) -> dict:
    """Side by side: practitioner claim vs conventional explanation vs evidence-based care for a symptom or theme (fear of water, chronic pain, relationship patterns, deja vu, child talk, gender identity, grief, famous lives, karma blame, ...)."""
    e = KB.find(theme, "theme")
    return e.to_dict() if e else _not_found(theme, "theme")


@tool
def astro_past_life_indicators(ketu_house: Optional[int] = None, rahu_house: Optional[int] = None, south_node_sign: Optional[str] = None,
                               planets_in_houses: Optional[dict[str, list[str]]] = None) -> dict:
    """Traditional Jyotish/Western past-life readings for placements you supply (Ketu or Rahu house, Western south-node sign, planets by house, e.g. {"12": ["Saturn"]}). Lore only; no chart computation and no empirical validation."""
    return L.astro_indicators(ketu_house, rahu_house, south_node_sign, planets_in_houses)


@tool
def get_glossary(term: Optional[str] = None) -> dict:
    """Define a term (cryptomnesia, affect bridge, samskara, bardo, taqammus, DRM paradigm, ...). Omit term to list all terms."""
    if not term:
        return {"count": len(pl_misc.GLOSSARY), "terms": sorted(pl_misc.GLOSSARY)}
    e = KB.find(term, "glossary")
    return {"term": e.title, "definition": e.summary} if e else _not_found(term, "glossary")


@tool
def get_faq(question: Optional[str] = None) -> dict:
    """Answers to common questions (Is it real? Is it dangerous? Does hypnosis recover memories? How do I choose a practitioner?). Omit for the list of questions."""
    if not question:
        return {"questions": [q for q, _ in pl_misc.FAQ]}
    hits = KB.search(question, limit=3, category="faq")
    return {"question": question, "answers": [{"q": h["title"], "a": h["summary"]} for h in hits]} if hits else _not_found(question, "faq")


@tool
def get_reading_list(orientation: Optional[str] = None, query: Optional[str] = None) -> dict:
    """Bibliography. orientation filter: believer, researcher, sceptical, scientific, professional, scholarly, tradition, journalist, anthology. query filters by author/title."""
    rows = [e for e in KB.by_category("book")]
    if orientation:
        rows = [e for e in rows if e.extra["orientation"] == orientation.lower()]
    if query:
        q = query.lower()
        rows = [e for e in rows if q in e.extra["title"].lower() or q in e.extra["author"].lower()]
    rows.sort(key=lambda e: (e.extra["year"], e.extra["author"]))
    return {"count": len(rows), "books": [{"author": e.extra["author"], "year": e.extra["year"], "title": e.extra["title"], "orientation": e.extra["orientation"], "note": e.summary.split(". ")[1] if ". " in e.summary else ""} for e in rows],
            "tip": "Read both a proponent (Tucker, Stevenson) and a critic (Edwards, Spanos, Sudduth) to see the full debate."}


@tool
def get_organizations() -> dict:
    """Research bodies, regression and hypnosis organisations and sceptical groups, with what each does."""
    return {"organizations": [{"name": e.title, "type": e.extra["kind"], "about": e.summary} for e in KB.by_category("org")]}


@tool
def kb_stats() -> dict:
    """Server health: entry counts by category, tools registered, rule counts."""
    return {"entries": len(KB), "by_category": KB.categories(), "eras": len(pl_eras.ERAS), "anachronism_rules": len(pl_eras.ANACHRONISMS),
            "screening_items": len(pl_safety.SCREEN_ITEMS), "themes": len(pl_themes.THEMES), "hypotheses": len(pl_science.HYPOTHESES),
            "glossary_terms": len(pl_misc.GLOSSARY), "books": len(pl_misc.BOOKS)}


# ------------------------------------------------------------------------------------------------- prompts and resources
@mcp.prompt(name="evaluate_regression_story", description="Critically evaluate a past-life regression story using the server's tools.")
def evaluate_regression_story(story: str, claimed_year: str = "", region: str = "") -> str:
    return (
        "Evaluate the following past-life regression story critically and fairly. Do not assert that reincarnation is real or unreal.\n\n"
        f"STORY:\n{story}\n\nClaimed year: {claimed_year or 'unknown'}; region: {region or 'unknown'}.\n\n"
        "Steps: (1) call check_era_plausibility for anachronisms (use the year if known); (2) call build_verification_plan to list specific vs vague details and where to check them; "
        "(3) call get_hypotheses and say which explanations (cryptomnesia, imagination, suggestion, etc.) best fit what is described; (4) if the story came from a session transcript, "
        "call review_transcript; (5) call assess_claim with honest values and show the factor breakdown; (6) end with next steps and a plain statement of what would count as strong evidence."
    )


@mcp.prompt(name="plan_ethical_session", description="Plan an ethically framed regression session: screening first, then a plan with consent and aftercare.")
def plan_ethical_session(goal: str = "", approach: str = "standard") -> str:
    return (
        f"Help plan an ethically framed imagery/regression session. Goal: {goal or 'not stated'}; approach: {approach}.\n"
        "Steps: (1) ask the person each screening item and call screen_client with all answers (stop and give get_crisis_resources if there is any risk of self-harm); "
        "(2) only if the level is green, or amber with a licensed clinician, call build_session_plan with that level; (3) call get_symptom_theme for the stated goal and mention evidence-based care first; "
        "(4) call get_safety_guidance('informed consent') and include honest consent wording; (5) remind them that the experience is imagery of uncertain origin."
    )


@mcp.prompt(name="explain_past_life_regression", description="Explain past-life regression to a beginner: what it is, the evidence, the risks.")
def explain_past_life_regression(level: str = "beginner") -> str:
    return (
        f"Explain past-life regression at a {level} level in a balanced way. Use plr_topic_map, get_evidence('overview'), get_hypotheses, get_safety_guidance and get_faq. "
        "Cover: what it is; where the idea comes from (compare_traditions); what children's-case research and critics say; what experiments on hypnosis and memory show; the risks; and how to decide. "
        "Keep stance labels visible (claim, critique, tradition) and do not pick a side on whether reincarnation is real."
    )


@mcp.resource("plr://topic-map", mime_type="application/json", description="Map of topics and starting entries.")
def resource_topic_map() -> str:
    import json
    return json.dumps(plr_topic_map(), indent=2)


@mcp.resource("plr://safety/overview", mime_type="text/plain", description="The five safety rules and contraindications.")
def resource_safety_overview() -> str:
    a = KB.get("safety_overview")
    b = KB.get("safety_contraindications")
    return "\n".join([a.title, a.summary, *a.body, "", b.title, *b.body, "", L.DISCLAIMER])


@mcp.resource("plr://glossary", mime_type="text/plain", description="Glossary of terms used in past-life regression and research.")
def resource_glossary() -> str:
    return "\n".join(f"{t}: {d}" for t, d in sorted(pl_misc.GLOSSARY.items()))
