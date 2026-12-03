"""Kundalini MCP server: a sourced, offline knowledge base about Kundalini awakening.

Run as a script (NOT `python -m`), so this folder, not the project root, is on sys.path
and the folder name `mcp` does not shadow the official `mcp` SDK:

    python mcp/kundalini/main.py            # stdio (for MCP clients that start the server)
    python mcp/kundalini/main.py --http     # streamable-http on 127.0.0.1:8004/mcp

Design rules:
  * Every topic carries an evidence label (textual / tradition / historical / research / clinical /
    speculative / modern-teaching), so what a text says, what a tradition believes and what research found
    are never blended.
  * Every topic cites sources; sources record how they were checked.
  * Safety information is general, never a diagnosis, and never an intensive practice protocol.
  * No tool needs the internet.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

from kundalini_data import EVIDENCE_LEVELS, RISK_LEVELS, SOURCE_CHECKS, KnowledgeBase, load_kb, normalise

INSTRUCTIONS = """Kundalini knowledge base (offline, sourced).
- Start with search_topics or list_categories, then get_topic for the full entry.
- Each topic has an `evidence` label. Keep these apart in your answers: 'textual' says what a text states,
  'tradition' is belief or practice, 'research' is what studies found (with limits), 'speculative' is unproven,
  'clinical' is general safety information. Never present tradition or speculation as established fact.
- No instrument has measured kundalini as an energy. Say so when relevant (see get_topic evidence-status).
- Safety: this server gives general information only, no diagnosis, and no protocols for intensive breath,
  retention or other risky practice. For symptoms or distress use safety_check; if anyone may be in danger,
  point the user to crisis_resources and emergency services first.
- Cite sources from get_topic / get_sources when making factual claims."""

mcp = FastMCP("kundalini", instructions=INSTRUCTIONS)

DISCLAIMER = ("General information, not medical or psychological advice. Cannot diagnose. "
              "If worried about your health or safety, speak to a qualified clinician.")


def kb() -> KnowledgeBase:
    return load_kb()


def _src(sid: str) -> dict[str, Any]:
    s = kb().sources[sid]
    out = {"id": sid, "citation": s["citation"], "type": s["type"], "checked": s["check"]}
    for k in ("url", "doi", "pmid", "figures_checked"):
        if s.get(k):
            out[k] = s[k]
    return out


def _topic_dict(tid: str, with_related: bool = True) -> dict[str, Any]:
    t = kb().topics[tid]
    out: dict[str, Any] = {
        "id": t.id, "title": t.title, "category": t.category,
        "evidence": t.evidence, "evidence_meaning": EVIDENCE_LEVELS[t.evidence],
        "tags": t.tags, "body": t.body,
    }
    if t.risk:
        out["risk"] = t.risk
    if t.cautions:
        out["cautions"] = t.cautions
    out["sources"] = [_src(s) for s in t.sources]
    if with_related:
        out["related"] = [kb().topics[r].brief() for r in t.related]
    if t.category in ("safety", "practices") or t.risk in ("moderate", "high"):
        out["disclaimer"] = DISCLAIMER
    return out


def _need_topic(topic_id: str):
    t = kb().get(topic_id)
    if t is None:
        sug = kb().suggest(topic_id)
        hint = f" Did you mean: {', '.join(sug)}?" if sug else " Use search_topics to find one."
        raise ValueError(f"No topic with id {topic_id!r}.{hint}")
    return t


# ----------------------------------------------------------------------------- browsing

@mcp.tool()
def server_info() -> dict[str, Any]:
    """Overview of this knowledge base: size, categories, evidence labels and how sources were checked.
    Call first to see what is covered."""
    k = kb()
    return {
        "name": "kundalini", "topics": len(k.topics), "categories": {c: len(v) for c, v in k.categories.items()},
        "sources": len(k.sources), "chakras": len(k.chakras), "glossary_terms": len(k.glossary),
        "timeline_events": len(k.timeline),
        "evidence_labels": EVIDENCE_LEVELS, "risk_levels": list(RISK_LEVELS),
        "source_checks": SOURCE_CHECKS,
        "source_check_counts": {c: sum(1 for s in k.sources.values() if s["check"] == c) for c in SOURCE_CHECKS},
        "notes": [
            "Built from web research and registry-checked citations; only 'registry' and 'web' sources were checked online.",
            "Kundalini has never been measured as an energy; topics describe texts, traditions, reported experiences and studies.",
            "Offline: no tool contacts the internet.",
        ],
        "disclaimer": DISCLAIMER,
    }


@mcp.tool()
def list_categories() -> list[dict[str, Any]]:
    """List topic categories with counts and a sample of titles."""
    k = kb()
    return [{"category": c, "count": len(ids), "sample_titles": [k.topics[i].title for i in ids[:4]]}
            for c, ids in k.categories.items()]


@mcp.tool()
def list_topics(category: Optional[str] = None, evidence: Optional[str] = None, risk: Optional[str] = None) -> list[dict[str, Any]]:
    """List topics (id, title, category, evidence), optionally filtered by category, evidence label or risk level.
    category: see list_categories. evidence: textual, tradition, historical, research, clinical, speculative, modern-teaching.
    risk: informational, low, moderate, high (only practice topics carry a risk level)."""
    k = kb()
    if category and category not in k.categories:
        raise ValueError(f"Unknown category {category!r}. Choose from: {', '.join(k.categories)}")
    if evidence and evidence not in EVIDENCE_LEVELS:
        raise ValueError(f"Unknown evidence label {evidence!r}. Choose from: {', '.join(EVIDENCE_LEVELS)}")
    if risk and risk not in RISK_LEVELS:
        raise ValueError(f"Unknown risk level {risk!r}. Choose from: {', '.join(RISK_LEVELS)}")
    return [t.brief() | {"summary": t.summary(160)} for t in k.topics.values()
            if (not category or t.category == category) and (not evidence or t.evidence == evidence)
            and (not risk or t.risk == risk)]


@mcp.tool()
def search_topics(query: str, category: Optional[str] = None, evidence: Optional[str] = None, limit: int = 8) -> dict[str, Any]:
    """Search the knowledge base (diacritics, common spellings such as cakra/chakra, small typos and everyday words like 'shaking' or 'hot spine' are handled).
    Returns ranked topics with a short summary. Use get_topic for the full text and sources."""
    k = kb()
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if category and category not in k.categories:
        raise ValueError(f"Unknown category {category!r}. Choose from: {', '.join(k.categories)}")
    if evidence and evidence not in EVIDENCE_LEVELS:
        raise ValueError(f"Unknown evidence label {evidence!r}. Choose from: {', '.join(EVIDENCE_LEVELS)}")
    limit = max(1, min(int(limit), 25))
    hits = k.search(query, category, evidence, limit)
    res = [t.brief() | {"score": round(s, 1), "summary": t.summary(260), "match_snippet": k.snippet(t, query)} for s, t in hits]
    out: dict[str, Any] = {"query": query, "count": len(res), "results": res}
    if not res:
        out["hint"] = "No match. Try fewer or different words, a Sanskrit term, or list_categories."
    return out


@mcp.tool()
def get_topic(topic_id: str) -> dict[str, Any]:
    """Full entry for a topic: text, evidence label and what it means, risk and cautions (practices),
    full source citations and related topics."""
    return _topic_dict(_need_topic(topic_id).id)


@mcp.tool()
def get_related(topic_id: str, depth: int = 1) -> dict[str, Any]:
    """Topics connected to a topic (depth 1-3), as a small graph {topic: [related ids]} plus titles."""
    t = _need_topic(topic_id)
    depth = max(1, min(int(depth), 3))
    graph = kb().related_graph(t.id, depth)
    ids = set(graph) | {r for v in graph.values() for r in v}
    return {"topic": t.id, "depth": depth, "graph": graph, "titles": {i: kb().topics[i].title for i in sorted(ids)}}


@mcp.tool()
def compare_topics(topic_ids: list[str]) -> dict[str, Any]:
    """Compare 2-5 topics side by side: evidence label, risk, summary, sources and overlapping tags.
    Useful for comparing traditions, texts or models. Flags when the topics rest on different kinds of evidence."""
    if not (2 <= len(topic_ids) <= 5):
        raise ValueError("Give between 2 and 5 topic ids")
    ts = [_need_topic(i) for i in topic_ids]
    rows = [{"id": t.id, "title": t.title, "evidence": t.evidence, "risk": t.risk,
             "summary": t.summary(600), "sources": t.sources, "tags": t.tags} for t in ts]
    common = set(ts[0].tags)
    for t in ts[1:]:
        common &= set(t.tags)
    ev = {t.evidence for t in ts}
    out: dict[str, Any] = {"topics": rows, "shared_tags": sorted(common),
                           "shared_sources": sorted(set.intersection(*[set(t.sources) for t in ts]))}
    if len(ev) > 1:
        out["evidence_warning"] = ("These topics rest on different kinds of evidence (" + ", ".join(sorted(ev)) +
                                   "). Resemblance between a tradition's claims and a research finding does not show they are the same thing.")
    return out


# ----------------------------------------------------------------------------- reference data

_CHAKRA_ALIASES = {
    "root": "muladhara", "base": "muladhara", "sacral": "svadhisthana", "svadhishthana": "svadhisthana",
    "solar plexus": "manipura", "navel": "manipura", "heart": "anahata", "throat": "vishuddha",
    "visuddha": "vishuddha", "third eye": "ajna", "brow": "ajna", "agya": "ajna", "crown": "sahasrara",
    "1": "muladhara", "2": "svadhisthana", "3": "manipura", "4": "anahata", "5": "vishuddha", "6": "ajna", "7": "sahasrara",
}


@mcp.tool()
def list_chakras() -> dict[str, Any]:
    """The seven centres in the Sat-cakra-nirupana scheme (six chakras plus sahasrara), in order, with a note
    that other texts teach other numbers."""
    k = kb()
    return {"note": k.chakras_note, "chakras": [{"order": c["order"], "id": c["id"], "name": c["name"], "english": c["english"],
                                                 "location": c["location"]} for c in k.chakras],
            "see_topics": ["chakras-overview", "chakra-history-modern", "sat-chakra-nirupana"]}


@mcp.tool()
def get_chakra(name: str) -> dict[str, Any]:
    """Details of one chakra: traditional attributes (petals, letters, element, seed syllable, deity) kept apart from
    modern associations (colours, themes, body systems) that are not in the old texts. Accepts Sanskrit names,
    common English names (root, heart, third eye...) or the number 1-7."""
    k = kb()
    key = normalise(name).strip()
    key = _CHAKRA_ALIASES.get(key, key)
    hit = next((c for c in k.chakras if c["id"] == key or normalise(c["name"]) == key), None)
    if hit is None:
        raise ValueError(f"Unknown chakra {name!r}. Use one of: {', '.join(c['id'] for c in k.chakras)} (or root, sacral, solar plexus, heart, throat, third eye, crown, or 1-7).")
    return {**hit, "note": k.chakras_note, "sources": [_src(s) for s in ("avalon1919", "wallis2022")],
            "evidence": {"traditional_notes": "textual", "modern_associations": "modern-teaching"}}


@mcp.tool()
def glossary_lookup(term: str) -> dict[str, Any]:
    """Define a Sanskrit or technical term (diacritics ignored). Returns exact and close matches and related topics."""
    k = kb()
    q = normalise(term).strip()
    if not q:
        raise ValueError("term must not be empty")
    norm = {normalise(t): t for t in k.glossary}
    exact = norm.get(q)
    close = [t for n, t in norm.items() if n != q and (q in n or n in q)][:8]
    if exact is None and not close:
        return {"term": term, "found": False, "suggested_topics": [x.id for _, x in k.search(term, limit=5)],
                "hint": "Not in the glossary; try search_topics."}
    out: dict[str, Any] = {"term": term, "found": exact is not None}
    if exact:
        out["definition"] = k.glossary[exact]
        out["matched_term"] = exact
    out["close_matches"] = {t: k.glossary[t] for t in close}
    out["related_topics"] = [x.id for _, x in k.search(term, limit=4)]
    return out


@mcp.tool()
def get_timeline(from_year: Optional[int] = None, to_year: Optional[int] = None) -> dict[str, Any]:
    """Chronology of key texts, people, studies and events, with a confidence note (premodern dates are estimates)."""
    k = kb()
    ev = [e for e in k.timeline if (from_year is None or e["year"] >= from_year) and (to_year is None or e["year"] <= to_year)]
    return {"count": len(ev), "events": ev,
            "note": "Dates of premodern texts are scholarly estimates; 'confidence' says how firm each is."}


@mcp.tool()
def get_sources(topic_id: str) -> list[dict[str, Any]]:
    """Source citations for a topic, with how each source was checked (registry / web / reference)."""
    return [_src(s) for s in _need_topic(topic_id).sources]


@mcp.tool()
def list_sources(check: Optional[str] = None, source_type: Optional[str] = None) -> dict[str, Any]:
    """Bibliography. Filter by `check` (registry, web, reference) or by type (journal, book, rct, survey, government...).
    'registry' entries were matched against Crossref/PubMed while building; 'reference' entries were not re-checked online."""
    k = kb()
    if check and check not in SOURCE_CHECKS:
        raise ValueError(f"Unknown check {check!r}. Choose from: {', '.join(SOURCE_CHECKS)}")
    items = [_src(sid) for sid, s in k.sources.items() if (not check or s["check"] == check) and (not source_type or s["type"] == source_type)]
    return {"count": len(items), "check_meanings": SOURCE_CHECKS, "sources": items}


@mcp.tool()
def evidence_guide() -> dict[str, Any]:
    """Explain the evidence labels and give rules for answering questions about kundalini honestly."""
    return {
        "labels": EVIDENCE_LEVELS,
        "rules": [
            "Say whose claim it is: a text, a tradition, a teacher, or a study.",
            "Never state that kundalini energy exists as a measured physical thing; it has not been measured.",
            "Report study findings with their sample and limits (self-selected, self-report, small).",
            "Resemblance between traditions or between a tradition and a study is not proof of identity.",
            "For symptoms or distress, give general safety information and encourage a qualified clinician.",
            "Do not give protocols for intensive breath retention, forceful breathing, fasting or sleep deprivation.",
        ],
        "topic_counts": {lv: sum(1 for t in kb().topics.values() if t.evidence == lv) for lv in EVIDENCE_LEVELS},
    }


# ----------------------------------------------------------------------------- safety

_COUNTRY_ALIASES = {"india": "IN", "indian": "IN", "us": "US", "usa": "US", "united states": "US", "america": "US",
                    "uk": "GB", "united kingdom": "GB", "britain": "GB", "england": "GB", "gb": "GB",
                    "australia": "AU", "au": "AU", "canada": "CA", "ca": "CA", "in": "IN"}


@mcp.tool()
def crisis_resources(country: Optional[str] = None) -> dict[str, Any]:
    """Emergency numbers and crisis helplines. country: name or ISO code (IN, US, GB, AU, CA); omit for directories.
    India's Tele-MANAS details were checked online; other numbers were not re-checked, so confirm locally."""
    c = kb().crisis
    out: dict[str, Any] = {"advice": c["default_advice"], "directories": c["directories"], "note": c["_note"]}
    if country:
        code = _COUNTRY_ALIASES.get(normalise(country).strip(), country.strip().upper())
        if code in c["countries"]:
            out["country"] = c["countries"][code]
        else:
            out["country_not_listed"] = f"No entry for {country!r}; use a directory above or your local emergency number."
    else:
        out["available_countries"] = {k: v["name"] for k, v in c["countries"].items()}
    return out


_EMERGENCY = [
    ("thoughts of suicide or self-harm", r"\b(suicid\w*|kill(ing)? (myself|me)|end(ing)? (my|this) life|want(ed)? to die|self[- ]?harm\w*|hurt(ing)? myself|harm(ing)? myself|end it all|better off dead)\b"),
    ("thoughts of harming someone else", r"\b(kill|hurt|harm|attack)\w* (someone|him|her|them|people|others|my (wife|husband|partner|child|children|mother|father|family))\b"),
    ("chest pain", r"\bchest (pain|pressure|tightness|hurts?)\b|\bheart attack\b"),
    ("severe breathing difficulty", r"\b(can ?not|can't|cannot|unable to|struggling to|hard to) breathe\b|\bshort(ness)? of breath\b|\bbreathless\w*\b|\bcollapsed lung\b|\bpneumothorax\b"),
    ("fainting or collapse", r"\b(fainted|fainting|passed out|blacked out|collapsed|unconscious)\b"),
    ("seizure", r"\bseizure\w*|\bconvuls\w*|\bbit (my|his|her) tongue\b"),
    ("possible stroke signs", r"\b(face droop\w*|slurred speech|sudden weakness|one[- ]sided (weakness|numbness)|sudden (vision|speech) (loss|change|problem)s?|worst headache)\b"),
    ("voices or beliefs urging dangerous action", r"\bvoices? (is|are)? ?(telling|command\w*|order\w*) (me|us)\b|\bcommand hallucination\w*\b|\bmust (save|destroy) (the world|everyone)\b"),
]
_SEEK_SOON = [
    ("several nights of little or no sleep", r"\b(not|haven't|hasn't|no|barely|without) (slept|sleep|sleeping)\b|\binsomnia\b|\bsleepless\b|\bcan't sleep\b|\bnot sleeping\b"),
    ("intense fear, panic or paranoia", r"\b(panic\w*|terrified|terror|paranoi\w*|dread|overwhelming fear|in fear)\b"),
    ("confusion or feeling unreal", r"\b(confus\w*|disorient\w*|derealis\w*|derealiz\w*|depersonalis\w*|depersonaliz\w*|dissociat\w*|feel(ing)? unreal|losing (my )?mind|losing touch with reality)\b"),
    ("hallucinations or fixed unusual beliefs", r"\b(hallucinat\w*|hearing voices|seeing things|delusion\w*|being watched|chosen one|special mission|i am (god|the messiah))\b"),
    ("high energy with little need for sleep", r"\b(racing thoughts|can't stop (talking|thinking)|manic|mania|extremely energi[sz]ed|no need (for|to) sleep)\b"),
    ("not able to work or look after yourself", r"\b(can't|cannot|unable to) (work|function|eat|cook|study|care for)\b|\bnot eating\b|\bstopped eating\b"),
    ("symptoms that began or worsened after intense practice", r"\b(after|since) (a )?(retreat|breathwork|pranayama|kriya|meditation|awakening|shaktipat|practice|practising|practicing)\b|\bworse(ned)? (since|after)\b"),
    ("uncontrollable shaking or movements", r"\b(can't|cannot|unable to) (stop|control) (shaking|trembling|moving|twitching)\b|\buncontrollable (shaking|movements?)\b"),
    ("burning heat that will not settle", r"\b(burning|intense heat|heat) (that )?(won't|will not|doesn't|does not) (stop|go away|settle)\b"),
    ("persistent unexplained physical symptoms", r"\bfor (weeks|months)\b|\bpersist\w*\b|\bkeeps? (happening|coming back)\b"),
]
_CONDITION_GROUPS = [
    ("psychosis, mania or bipolar disorder (or family history)", r"psychosis|psychotic|schizo|mania|manic|bipolar|hallucinat|delusion",
     "Highest caution. Intensive breathwork, retention, long retreats and sleep restriction can destabilise some people. Speak to your psychiatrist before any such practice; do not change medication because of a spiritual belief."),
    ("trauma, PTSD, panic or severe anxiety, dissociation", r"trauma|ptsd|panic|anxiety|dissociat|depersonal",
     "Intense practices may worsen symptoms (childhood adversity raised meditation adverse-effect risk in one survey). Prefer gentle, trauma-sensitive approaches with a clinician's agreement."),
    ("epilepsy or unexplained fainting", r"epilep|seizure|faint",
     "Forceful or prolonged breathing and sleep loss can lower seizure threshold or cause fainting. Get medical advice first."),
    ("heart, blood pressure, lung or circulation problems", r"heart|cardiac|blood pressure|hypertens|asthma|copd|lung|pneumothorax|arrhythm",
     "Avoid forceful breathing and long breath holds unless your doctor agrees. Sudden chest pain or breathlessness is an emergency."),
    ("pregnancy or postpartum", r"pregnan|postpartum|post-partum|breastfeed",
     "Avoid forceful breathing, long holds, abdominal locks and heated practice unless your clinician agrees."),
    ("eating disorder, diabetes or fasting-related risk", r"eating disorder|anorexi|bulimi|diabet|fasting",
     "Avoid purging or fasting-based practices; they can be harmful. Discuss with your doctor."),
    ("alcohol, drug or substance use", r"alcohol|drug|cannabis|marijuana|psychedelic|lsd|psilocybin|ayahuasca|dmt|stimulant|substance",
     "Substances can trigger or worsen anxiety, mania and psychosis and interact unpredictably with intense practice. Tell a clinician."),
    ("recent surgery, glaucoma or other physical condition", r"surgery|glaucoma|hernia|injur|retina",
     "Inversions, abdominal locks and strain may be unsuitable. Ask your doctor before practice."),
    ("child or adolescent", r"child|teen|adolescent|minor|under 18",
     "Intensive energy practices are not suitable for children. Check safeguarding and involve parents or guardians."),
]


def _match(text: str, rules: list[tuple[str, str]]) -> list[str]:
    return [label for label, pat in rules if re.search(pat, text, re.I)]


@mcp.tool()
def safety_check(description: str, country: Optional[str] = None) -> dict[str, Any]:
    """Rule-based triage of a description of symptoms or an experience (NOT a diagnosis).
    Returns an urgency tier (emergency / seek_help_soon / monitor_and_ground), the warning features noticed,
    general next steps and relevant topics. If there are signs of danger it includes crisis resources.
    description: free text in the user's words. country: optional, for helplines (e.g. IN, US)."""
    if not description or not description.strip():
        raise ValueError("description must not be empty")
    text = normalise(description)
    emergency = _match(text, _EMERGENCY)
    soon = _match(text, _SEEK_SOON)
    k = kb()
    if emergency:
        urgency, actions = "emergency", [
            "Contact local emergency services now (112 in India, 911 in the US, 999 in the UK, 000 in Australia).",
            "If you are thinking about ending your life or harming someone, contact a crisis line or emergency service immediately and stay with someone you trust.",
            "Do not continue breathwork, retention, fasting or other intensive practice.",
            "Do not stay alone if you are unsafe; ask a person nearby to stay with you.",
        ]
        topics = ["red-flags-urgent", "crisis-resources", "psychosis-differential"]
    elif soon:
        urgency, actions = "seek_help_soon", [
            "Arrange to see a doctor or mental health professional soon (within days), and sooner if things worsen.",
            "Pause intensive practice (forceful breathing, retention, long meditation, sleep restriction).",
            "Keep regular sleep, meals and company; avoid alcohol, drugs and stimulants.",
            "A medical check is sensible because several physical conditions can cause similar sensations.",
        ]
        topics = ["when-to-seek-help", "acute-grounding", "differential-overview", "psychosis-differential"]
    else:
        urgency, actions = "monitor_and_ground", [
            "Nothing in this description matches the urgent patterns this tool checks, but it cannot rule anything out.",
            "Keep ordinary routines, reduce practice intensity, and note what helps or worsens it.",
            "See a clinician if symptoms are new, persistent, frightening or affect daily life.",
        ]
        topics = ["grounding-practices", "when-to-seek-help", "safety-overview"]
    out: dict[str, Any] = {
        "urgency": urgency, "warning_features_noticed": emergency + soon, "next_steps": actions,
        "relevant_topics": [k.topics[t].brief() for t in topics],
        "limits": "Keyword-based, English only, no medical knowledge of the individual. It cannot judge whether an experience is spiritual, psychological or medical.",
        "disclaimer": DISCLAIMER,
    }
    if emergency:
        out["crisis_resources"] = crisis_resources(country)
    return out


@mcp.tool()
def practice_safety(practice: str, conditions: Optional[list[str]] = None) -> dict[str, Any]:
    """Risk level and cautions for a practice (e.g. 'kapalabhati', 'breath retention', 'mantra', 'shaktipat', 'mudras'),
    plus extra cautions for any health conditions you list (e.g. ['pregnancy', 'bipolar']).
    Describes risk only: it does NOT give instructions for performing intensive practices."""
    k = kb()
    hits = [t for s, t in k.search(practice, limit=10) if t.risk]
    if not hits:
        raise ValueError(f"No practice matching {practice!r}. Try: pranayama, kapalabhati, bandhas, mudras, mantra, meditation, shaktipat, asana, breathwork.")
    t = hits[0]
    out: dict[str, Any] = {
        "practice_topic": t.id, "title": t.title, "risk": t.risk, "cautions": t.cautions,
        "evidence": t.evidence, "summary": t.summary(400),
        "other_matches": [h.id for h in hits[1:4]],
        "sources": [_src(s) for s in t.sources],
        "note": "This tool describes risk. Learn any intensive practice in person from a qualified, accountable teacher and clear it with your doctor.",
        "disclaimer": DISCLAIMER,
    }
    if conditions:
        joined = normalise(" ".join(conditions))
        extra = [{"condition": label, "caution": text} for label, pat, text in _CONDITION_GROUPS if re.search(pat, joined)]
        out["condition_cautions"] = extra
        if t.risk in ("moderate", "high") and any("psychosis" in e["condition"] or "epilepsy" in e["condition"] or "heart" in e["condition"] or "pregnan" in e["condition"] for e in extra):
            out["recommendation"] = "Do not attempt this practice without your clinician's agreement."
        unmatched = [c for c in conditions if not any(re.search(p, normalise(c)) for _, p, _ in _CONDITION_GROUPS)]
        if unmatched:
            out["unrecognised_conditions"] = unmatched
            out["unrecognised_note"] = "These were not recognised by the tool; ask your clinician about them."
    return out


# ----------------------------------------------------------------------------- resources and prompts

@mcp.resource("kundalini://index")
def index_resource() -> str:
    """Index of all topics grouped by category."""
    k = kb()
    lines = ["# Kundalini knowledge base index", ""]
    for cat, ids in k.categories.items():
        lines.append(f"## {cat}")
        lines += [f"- {i}: {k.topics[i].title} [{k.topics[i].evidence}]" for i in ids]
        lines.append("")
    return "\n".join(lines)


@mcp.resource("kundalini://topic/{topic_id}")
def topic_resource(topic_id: str) -> str:
    """One topic as markdown, with evidence label, sources and related topics."""
    d = _topic_dict(_need_topic(topic_id).id)
    lines = [f"# {d['title']}", f"*Evidence: {d['evidence']}: {d['evidence_meaning']}*"]
    if d.get("risk"):
        lines.append(f"*Risk: {d['risk']}*")
    lines += ["", d["body"]]
    if d.get("cautions"):
        lines += ["", f"**Cautions:** {d['cautions']}"]
    lines += ["", "## Sources"] + [f"- {s['citation']} (checked: {s['checked']})" for s in d["sources"]]
    lines += ["", "## Related"] + [f"- {r['id']}: {r['title']}" for r in d["related"]]
    return "\n".join(lines)


@mcp.resource("kundalini://sources")
def sources_resource() -> str:
    """Bibliography with check status."""
    return "\n".join(f"- [{s['checked']}] {s['citation']}" for s in (_src(i) for i in kb().sources))


@mcp.prompt()
def explain_kundalini(topic: str = "what-is-kundalini", audience: str = "general reader") -> str:
    """Explain a kundalini topic accurately for an audience, keeping evidence types apart."""
    return (f"Using the kundalini MCP tools (search_topics, get_topic), explain '{topic}' to a {audience}. "
            "Separate what texts say, what traditions teach and what research found, using each topic's evidence label. "
            "State that kundalini has not been measured as an energy. Cite sources from get_topic. "
            "Mention relevant safety topics if the subject is a practice or an experience.")


@mcp.prompt()
def safety_conversation(situation: str) -> str:
    """Respond kindly and safely to someone describing a kundalini-related experience or symptoms."""
    return ("Someone says: " + situation + "\n\nFirst call safety_check with their words. If urgency is 'emergency', "
            "lead with calm, caring words and crisis_resources; do not argue about beliefs. Otherwise acknowledge the experience, "
            "give grounding and when-to-seek-help guidance from get_topic, encourage a qualified clinician without dismissing their spirituality, "
            "and do not give intensive practice instructions or a diagnosis.")


@mcp.prompt()
def compare_traditions(first: str, second: str) -> str:
    """Compare two kundalini-related traditions, texts or models carefully."""
    return (f"Use search_topics to find topics for '{first}' and '{second}', then compare_topics. "
            "Report similarities and differences, flag when they rest on different kinds of evidence, "
            "and avoid claiming the traditions describe the same underlying thing unless the sources say so.")
