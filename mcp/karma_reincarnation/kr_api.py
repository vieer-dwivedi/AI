"""Pure-Python API of the Karma & Reincarnation knowledge server. kr_server.py only wraps these functions as MCP tools,
so everything here can be tested without MCP. All functions return JSON-serialisable dicts/lists and raise KBError on bad input."""

from __future__ import annotations

import re
from typing import Any, Optional

from kb_engine import CONFIDENCE, KBError, KINDS, fold, get_kb

DISCLAIMER = ("Describes what traditions teach and what research reports; it does not establish that karma or rebirth are true, "
              "and it never tells you why a particular person suffers.")


def _snip(e, n: int = 260) -> str:
    return e.summary if len(e.summary) <= n else e.summary[: n - 1] + "…"


# --------------------------------------------------------------------------------------------------- overview
def overview() -> dict[str, Any]:
    kb = get_kb()
    return {
        "name": "Karma & Reincarnation knowledge server",
        "scope": ("Karma theory and rebirth across Hindu/Vedic schools, Buddhism (Early, Theravada, Mahayana, Vajrayana), Jainism, Sikhism, Greek, Jewish, "
                  "Christian, Middle-Eastern, indigenous and modern esoteric traditions; cosmology and the death-to-rebirth passage; research on children's "
                  "past-life reports and its critique; philosophy, psychology and surveys; practices, misconceptions, thinkers, timeline and bibliography."),
        "stats": kb.stats(),
        "kinds": list(KINDS),
        "confidence_levels": CONFIDENCE,
        "how_to_use": [
            "ask(question) for a quick grounded answer outline; search_knowledge(query, kind=, tradition=) to explore.",
            "get_entry(id) for the full entry with related entries and sources; lookup_term(term) for any Sanskrit/Pali/Tibetan/Hebrew/Arabic word.",
            "compare_traditions(topic) for side-by-side views; get_framework(id) for numbered schemes (twelve links, 14 gunasthanas, 31 planes...).",
            "verify_claim(text) to check a popular claim against the misconception entries; analyze_action(...) to apply the frameworks to an act.",
            "Always report an entry's `confidence`: 'textual' means the tradition says so, not that it is true.",
        ],
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------------------------------- search & get
def search_knowledge(query: str, kind: Optional[str] = None, tradition: Optional[str] = None,
                     confidence: Optional[str] = None, tag: Optional[str] = None, limit: int = 8) -> dict[str, Any]:
    kb = get_kb()
    if kind and kind not in KINDS:
        raise KBError(f"unknown kind {kind!r}; choose from {', '.join(KINDS)}")
    if tradition and tradition not in kb.traditions:
        raise KBError(f"unknown tradition {tradition!r}; call list_traditions")
    if confidence and confidence not in CONFIDENCE:
        raise KBError(f"unknown confidence {confidence!r}; choose from {', '.join(CONFIDENCE)}")
    hits = kb.search(query, kind=kind, tradition=tradition, confidence=confidence, tag=tag, limit=limit)
    return {"query": query, "count": len(hits),
            "results": [{"score": round(s, 2), "id": e.id, "kind": e.kind, "title": e.title, "summary": _snip(e),
                         "traditions": list(e.traditions), "confidence": e.confidence} for s, e in hits],
            "hint": None if hits else "No match. Try fewer words, a Sanskrit/Pali spelling, or list_traditions / list_entries."}


def get_entry(entry_id: str) -> dict[str, Any]:
    kb = get_kb()
    e = kb.get(entry_id)
    d = e.to_dict(full=True)
    d["related"] = kb.titles(e.related)
    d["sources"] = kb.resolve_sources(e.sources)
    d["traditions"] = [{"id": t, "name": kb.traditions[t]["name"]} for t in e.traditions if t in kb.traditions]
    d["disclaimer"] = DISCLAIMER
    return d


def list_entries(kind: Optional[str] = None, tradition: Optional[str] = None, tag: Optional[str] = None,
                 offset: int = 0, limit: int = 40) -> dict[str, Any]:
    kb = get_kb()
    if kind and kind not in KINDS:
        raise KBError(f"unknown kind {kind!r}; choose from {', '.join(KINDS)}")
    ids = list(kb.entries)
    if kind:
        ids = [i for i in ids if kb.entries[i].kind == kind]
    if tradition:
        if tradition not in kb.traditions:
            raise KBError(f"unknown tradition {tradition!r}")
        ids = [i for i in ids if tradition in kb.entries[i].traditions]
    if tag:
        t = fold(tag)
        ids = [i for i in ids if t in [fold(x) for x in kb.entries[i].tags]]
    ids.sort(key=lambda i: (kb.entries[i].kind, kb.entries[i].title.lower()))
    page = ids[max(0, offset): max(0, offset) + max(1, min(limit, 200))]
    return {"total": len(ids), "offset": offset, "returned": len(page),
            "entries": [{"id": i, "kind": kb.entries[i].kind, "title": kb.entries[i].title} for i in page]}


def list_traditions() -> dict[str, Any]:
    kb = get_kb()
    out = []
    for tid, t in kb.traditions.items():
        out.append({"id": tid, "name": t["name"], "region": t.get("region"), "era": t.get("era"), "summary": t["summary"],
                    "entry_count": len(kb.by_tradition.get(tid, []))})
    return {"count": len(out), "traditions": out}


def get_tradition(tradition_id: str) -> dict[str, Any]:
    kb = get_kb()
    if tradition_id not in kb.traditions:
        raise KBError(f"unknown tradition {tradition_id!r}; call list_traditions")
    t = kb.traditions[tradition_id]
    groups: dict[str, list[dict[str, str]]] = {}
    for eid in kb.by_tradition.get(tradition_id, []):
        e = kb.entries[eid]
        if eid == tradition_id:
            continue
        groups.setdefault(e.kind, []).append({"id": eid, "title": e.title})
    for v in groups.values():
        v.sort(key=lambda x: x["title"].lower())
    profile = kb.entries.get(tradition_id)
    fw = [{"id": fid, "title": f["title"]} for fid, f in kb.frameworks.items() if tradition_id in f.get("traditions", [])]
    return {"id": tradition_id, **{k: v for k, v in t.items()},
            "profile": profile.to_dict(full=True) if profile else None,
            "profile_sources": kb.resolve_sources(profile.sources) if profile else [],
            "entries_by_kind": groups, "frameworks": fw}


# --------------------------------------------------------------------------------------------------- terms
def lookup_term(term: str, limit: int = 6) -> dict[str, Any]:
    """Resolve any spelling/alias (Sanskrit, Pali, Tibetan, Hebrew, Arabic, English) to glossary and concept entries."""
    kb = get_kb()
    key = fold(term).strip()
    if not key:
        raise KBError("term is empty")
    exact = [i for i in kb.by_term.get(key, [])]
    matches = list(dict.fromkeys(exact))
    fuzzy = False
    if not matches:
        hits = kb.search(term, limit=limit)
        matches = [e.id for _, e in hits]
        fuzzy = True
    ranked = sorted(matches, key=lambda i: (kb.entries[i].kind != "term", kb.entries[i].kind != "concept"))
    out = []
    for i in ranked[:limit]:
        e = kb.entries[i]
        out.append({"id": i, "kind": e.kind, "title": e.title, "definition": e.summary,
                    "aliases": list(e.aliases)[:12], "traditions": list(e.traditions), "confidence": e.confidence,
                    "see_also": kb.titles(e.related)[:6]})
    return {"term": term, "match": "approximate" if fuzzy else "exact", "count": len(out), "results": out,
            "hint": None if out else "No match; try search_knowledge."}


# --------------------------------------------------------------------------------------------------- comparison
def list_comparison_topics() -> dict[str, Any]:
    kb = get_kb()
    return {"topics": [{"id": k, "title": v["title"], "question": v["question"], "traditions": list(v["views"])} for k, v in kb.positions.items()]}


def compare_traditions(topic: str, traditions: Optional[list[str]] = None) -> dict[str, Any]:
    kb = get_kb()
    p = kb.positions.get(topic)
    if p is None:
        keys = [k for k in kb.positions if topic.lower() in k or topic.lower() in kb.positions[k]["title"].lower()]
        if len(keys) == 1:
            topic, p = keys[0], kb.positions[keys[0]]
        else:
            raise KBError(f"unknown comparison topic {topic!r}; available: {', '.join(kb.positions)}")
    wanted = traditions or list(p["views"])
    for t in wanted:
        if t not in kb.traditions:
            raise KBError(f"unknown tradition {t!r}; call list_traditions")
    rows = [{"tradition": t, "name": kb.traditions[t]["name"],
             "view": p["views"].get(t, "No position recorded in this knowledge base for this tradition.")} for t in wanted]
    return {"topic": topic, "title": p["title"], "question": p["question"], "rows": rows,
            "note": "Statements summarise mainstream doctrine; schools within a tradition may differ. See each tradition's entry for nuance."}


# --------------------------------------------------------------------------------------------------- frameworks
def list_frameworks(category: Optional[str] = None, tradition: Optional[str] = None) -> dict[str, Any]:
    kb = get_kb()
    out = []
    for fid, f in kb.frameworks.items():
        if category and f.get("category") != category:
            continue
        if tradition and tradition not in f.get("traditions", []):
            continue
        out.append({"id": fid, "title": f["title"], "category": f.get("category"), "items": len(f["items"]), "traditions": f.get("traditions", [])})
    return {"count": len(out), "frameworks": out}


def get_framework(framework_id: str) -> dict[str, Any]:
    kb = get_kb()
    f = kb.frameworks.get(framework_id)
    if f is None:
        raise KBError(f"unknown framework {framework_id!r}; available: {', '.join(kb.frameworks)}")
    return {"id": framework_id, **f, "sources": kb.resolve_sources(f.get("sources", [])), "related": kb.titles(f.get("related", []))}


def karma_types(tradition: Optional[str] = None) -> dict[str, Any]:
    """All classification schemes of karma (karma_classification frameworks), optionally for one tradition."""
    kb = get_kb()
    out = []
    for fid, f in kb.frameworks.items():
        if f.get("category") != "karma_classification":
            continue
        if tradition and tradition not in f.get("traditions", []):
            continue
        out.append({"id": fid, "title": f["title"], "traditions": f.get("traditions", []), "description": f["description"], "items": f["items"], "note": f.get("note")})
    return {"tradition": tradition, "count": len(out), "schemes": out}


def get_realms(tradition: Optional[str] = None) -> dict[str, Any]:
    kb = get_kb()
    fw = [{"id": fid, "title": f["title"], "description": f["description"], "items": f["items"], "note": f.get("note")}
          for fid, f in kb.frameworks.items() if f.get("category") == "cosmology" and (not tradition or tradition in f.get("traditions", []))]
    ents = [{"id": e.id, "title": e.title, "summary": e.summary} for e in kb.entries.values()
            if e.kind == "cosmology" and (not tradition or tradition in e.traditions)]
    return {"tradition": tradition, "frameworks": fw, "entries": ents}


# --------------------------------------------------------------------------------------------------- timeline, sources, paths
def timeline(start_year: Optional[int] = None, end_year: Optional[int] = None, keyword: Optional[str] = None, tradition: Optional[str] = None) -> dict[str, Any]:
    kb = get_kb()
    out = []
    for ev in kb.timeline:
        if start_year is not None and ev["year"] < start_year:
            continue
        if end_year is not None and ev["year"] > end_year:
            continue
        if keyword and fold(keyword) not in fold(ev["event"] + " " + ev["when"]):
            continue
        if tradition and not any(tradition in kb.entries[r].traditions for r in ev["related"] if r in kb.entries):
            continue
        out.append({**{k: ev[k] for k in ("when", "event", "certainty")}, "related": kb.titles(ev["related"])})
    return {"count": len(out), "events": out, "note": "BCE years are negative internally; the 'when' label is the honest date. Early dates are approximate or debated."}


def bibliography(query: Optional[str] = None, source_type: Optional[str] = None, limit: int = 30) -> dict[str, Any]:
    kb = get_kb()
    out = []
    q = fold(query) if query else None
    for sid, s in kb.sources.items():
        if source_type and s.get("type") != source_type:
            continue
        if q and q not in fold(" ".join([sid, s["title"], s["author"], s["note"]])):
            continue
        out.append({"id": sid, **s})
    return {"count": len(out), "sources": out[: max(1, min(limit, 200))], "types": ["primary", "secondary", "reference", "survey", "popular"]}


def cite(entry_id: str) -> dict[str, Any]:
    kb = get_kb()
    e = kb.get(entry_id)
    cites = []
    for s in kb.resolve_sources(e.sources):
        line = f'{s["author"]}. {s["title"]}.'
        if s.get("url"):
            line += f' {s["url"]}'
        cites.append({"id": s["id"], "type": s["type"], "citation": line})
    return {"entry": e.id, "title": e.title, "confidence": e.confidence, "citations": cites}


def study_path(path_id: Optional[str] = None) -> dict[str, Any]:
    kb = get_kb()
    if not path_id:
        return {"paths": [{"id": k, "title": v["title"], "level": v["level"], "minutes": v["minutes"], "audience": v["audience"],
                           "steps": len(v["steps"])} for k, v in kb.paths.items()]}
    p = kb.paths.get(path_id)
    if p is None:
        raise KBError(f"unknown study path {path_id!r}; available: {', '.join(kb.paths)}")
    steps = []
    for i, st in enumerate(p["steps"], 1):
        steps.append({"step": i, "title": st["title"], "note": st.get("note"), "entries": kb.titles(st["entries"])})
    return {"id": path_id, "title": p["title"], "level": p["level"], "minutes": p["minutes"], "audience": p["audience"], "steps": steps}


# --------------------------------------------------------------------------------------------------- ask / verify
def ask(question: str, limit: int = 5) -> dict[str, Any]:
    """Retrieval-based answer outline: best entries, relevant misconception corrections and the sources to cite. No text is generated beyond the entries."""
    kb = get_kb()
    hits = kb.search(question, limit=max(1, min(limit, 10)))
    myths = [h for h in kb.search(question, kind="myth", limit=2) if h[0] > 4.0]
    contested = [e.id for _, e in hits if e.confidence in ("disputed", "empirical_claim", "empirical_critique", "tradition_internal")]
    srcs: dict[str, Any] = {}
    for _, e in hits:
        for s in kb.resolve_sources(e.sources):
            srcs.setdefault(s["id"], {"id": s["id"], "title": s["title"], "author": s["author"], "type": s["type"]})
    return {
        "question": question,
        "answer_outline": [{"id": e.id, "title": e.title, "key_point": _snip(e, 320), "confidence": e.confidence, "traditions": list(e.traditions)} for _, e in hits],
        "possible_misconceptions": [{"id": e.id, "title": e.title, "claim_and_correction": e.summary} for _, e in myths],
        "flags": {"contested_entries": contested,
                  "advice": "Say which tradition each point comes from, state its confidence label, and note disagreement; do not present tradition claims as established fact."},
        "sources": list(srcs.values())[:12],
        "next": [f"get_entry('{hits[0][1].id}')" if hits else "search_knowledge with other words"],
    }


def verify_claim(claim: str) -> dict[str, Any]:
    kb = get_kb()
    myth_hits = kb.search(claim, kind="myth", limit=3)
    strong = [(s, e) for s, e in myth_hits if s > 5.0]
    if strong:
        return {"claim": claim, "verdict": "matches a known misconception", "matches": [
            {"id": e.id, "title": e.title, "claim_and_correction": e.summary, "detail": e.body, "sources": kb.resolve_sources(e.sources), "score": round(s, 1)} for s, e in strong]}
    other = kb.search(claim, limit=4)
    return {"claim": claim, "verdict": "no matching misconception entry; compare with the closest topic entries (judge by their confidence labels)",
            "closest": [{"id": e.id, "title": e.title, "summary": _snip(e), "confidence": e.confidence} for _, e in other]}


# --------------------------------------------------------------------------------------------------- analyse an action
_COURSES = {
    "killing": ("panatipata", "body", r"\b(kill|murder|slaughter|stab|poison|assault|beat up|hurt|harm(ed)? (an|the)? ?(animal|person|child)|violen|swat|squash|crush(ed)? (a|an|the)? ?(insect|ant|snail|bug))"),
    "stealing": ("adinnadana", "body", r"\b(steal|stole|theft|rob(bed)?|cheat(ed)?|fraud|embezzl|plagiari|shoplift|scam|took (money|what) |swindl)"),
    "sexual misconduct": ("kamesu micchacara", "body", r"(adulter|affair|cheat(ed)? on (my|his|her) (wife|husband|partner)|sexual(ly)? (abus|harass|exploit|misconduct)|harass)"),
    "false speech": ("musavada", "speech", r"\b(lie|lied|lying|deceiv|mislead|misled|perjur|fib|false(ly)? (claim|state|accus))"),
    "divisive speech": ("pisunavaca", "speech", r"(slander|backbit|gossip|turn(ed)? (people|colleagues|friends|them|others)? ?against|spread(ing)? (rumou?rs?|lies)|divid(e|ed|ing) (people|friends|the team)|sow(ed)? discord)"),
    "harsh speech": ("pharusavaca", "speech", r"(insult|abus(e|ed|ive) (him|her|them|verbally)|yell(ed)? at|shout(ed)? at|humiliat|bully|bullied|curse(d)? at|screamed at|berat)"),
    "idle chatter": ("samphappalapa", "speech", r"(idle (talk|chatter)|frivolous|pointless (talk|chatter)|chit-?chat)"),
    "covetousness": ("abhijjha", "mind", r"(covet|envy|envied|jealous|greed|craved|wanted (what|their|his|her) )"),
    "ill will": ("byapada", "mind", r"(hatred|hated|ill will|resent|revenge|vengeance|wished (him|her|them) harm|grudge)"),
    "wrong view": ("miccha ditthi", "mind", r"(deny that actions|nothing matters|no consequences|wrong view|actions have no (results|consequences))"),
}
_WHOLESOME = ("help", "give", "donate", "share", "forgive", "volunteer", "teach", "protect", "care for", "nurse", "honest", "kindness", "generous", "support", "comfort", "serve")
_ROOT_MAP = {"greed": "lobha", "hatred": "dosa", "delusion": "moha", "non-greed": "alobha", "generosity": "alobha", "non-hatred": "adosa",
             "goodwill": "adosa", "loving-kindness": "adosa", "non-delusion": "amoha", "wisdom": "amoha"}


def analyze_action(action: str, motivation: Optional[list[str]] = None, deliberate: Optional[bool] = None, harm_to_others: Optional[bool] = None,
                   repeated: bool = False, attached_to_result: Optional[bool] = None, regretted: Optional[bool] = None,
                   toward_benefactor_or_holy: bool = False) -> dict[str, Any]:
    """Apply the classical frameworks to an act described by the user. It classifies and lists what each tradition would look at; it does NOT predict
    consequences or judge a person."""
    kb = get_kb()
    text = fold(action)
    if len(text.strip()) < 3:
        raise KBError("describe the action in a few words")
    motivation = [fold(m).strip() for m in (motivation or [])]
    for m in motivation:
        if m not in _ROOT_MAP:
            raise KBError(f"unknown motivation {m!r}; use any of: {', '.join(_ROOT_MAP)}")
    bad_roots = [m for m in motivation if _ROOT_MAP[m] in ("lobha", "dosa", "moha")]
    good_roots = [m for m in motivation if _ROOT_MAP[m] in ("alobha", "adosa", "amoha")]
    courses = [{"course": c, "pali": v[0], "door": v[1]} for c, v in _COURSES.items() if re.search(v[2], text)]
    looks_good = any(k in text for k in _WHOLESOME)
    # ---- Buddhist
    if bad_roots and not good_roots:
        quality = "unwholesome (akusala)"
    elif good_roots and not bad_roots:
        quality = "wholesome (kusala)"
    elif bad_roots and good_roots:
        quality = "mixed: both unwholesome and wholesome roots present"
    elif courses and (harm_to_others or deliberate):
        quality = "likely unwholesome if the intention was harmful; state the motivation to be sure"
    elif looks_good:
        quality = "likely wholesome if the intention was goodwill; state the motivation to be sure"
    else:
        quality = "undetermined: kamma depends on the intention, which was not given"
    raises, lowers = [], []
    if deliberate is True:
        raises.append("deliberate, intended act (intention is kamma)")
    if deliberate is False:
        lowers.append("unintended or accidental: much weaker kamma (intention absent)")
    if repeated:
        raises.append("habitual repetition (acinna kamma carries more weight)")
    if toward_benefactor_or_holy:
        raises.append("directed at parents, teachers or the virtuous (weightier object)")
    if regretted is True:
        lowers.append("sincere regret and resolve not to repeat (see four opponent powers)")
    if regretted is False and bad_roots:
        raises.append("no regret: the act is reinforced")
    buddhist = {"classification": quality, "ten_courses_matched": courses, "roots_named": [{"you": m, "pali": _ROOT_MAP[m]} for m in motivation],
                "weight_raised_by": raises, "weight_lowered_by": lowers,
                "reflection": "Rahula discourse (MN 61): ask before, during and after the act whether it harms oneself or others; if harmful, stop, own it, resolve not to repeat.",
                "see": ["buddhist_karma_intention", "ten_courses_of_action", "rahula_advice_reflect_on_action", "four_opponent_powers"]}
    # ---- Jain
    passion = bool(bad_roots) or bool(harm_to_others and deliberate)
    jain = {"influx": "Any activity of mind, speech or body causes influx (asrava), including well-meant acts.",
            "binding": ("Passions (anger, pride, deceit, greed) make the bond long-lasting (samparayika) and its strength depends on intensity, deliberateness and means (Tattvartha 6.6)."
                        if passion else "Binding is weak or momentary without passions; ordinary people nevertheless act with some passion, so reflect on which passion is present."),
            "factors": {"deliberate": deliberate, "repeated": repeated, "harm_to_others": harm_to_others},
            "see": ["jain_asrava_bandha", "jain_samvara_nirjara", "jain_pratikramana"]}
    # ---- Hindu / Gita
    if attached_to_result is False and not bad_roots:
        guna = "sattvic (Gita 18.23): done as duty, without attachment, aversion or desire for the fruit"
    elif bad_roots and ("delusion" in bad_roots):
        guna = "tamasic (Gita 18.25): done from delusion, ignoring consequences, loss or injury"
    elif attached_to_result is True or "greed" in bad_roots:
        guna = "rajasic (Gita 18.24): driven by desire for results and ego"
    else:
        guna = "undetermined: the Gita classifies action by attachment, ego and delusion; state whether the result was craved"
    hindu = {"gita_classification": guna,
             "nishkama_check": "Gita 2.47/3.9/5.10: acting without clinging to fruit, as offering, does not bind." if attached_to_result is not True else
                               "Attachment to results (Gita 3.9) is what binds; the remedy is to act as duty or offering.",
             "five_factors": "Remember the five factors (Gita 18.14): body/seat, agent, instruments, efforts and the unseen; the agent is not the sole cause.",
             "repair": "Dharmashastra expiation (prayashchitta) and, in theistic schools, surrender (prapatti) are the classical responses to wrong action.",
             "see": ["karma_yoga_nishkama", "gita_five_factors_of_action", "prayashchitta_expiation", "gunas_and_rebirth"]}
    sikh = {"lens": "Ego (haumai) is the problem; actions aligned with God's order (hukam), such as honest work, sharing and service (seva), are the response; grace (nadar) is decisive.",
            "see": ["karma_and_grace_sikh", "sikh_seva_simran_practice"]}
    return {
        "action": action,
        "lenses": {"buddhist": buddhist, "jain": jain, "hindu_gita_yoga": hindu, "sikh": sikh},
        "common_ground": ["Intention and the mind behind an act matter most.", "Results are not a script: effort, repair and context change outcomes.",
                          "All major traditions recommend acknowledgement, repair and non-repetition."],
        "cautions": ["This applies frameworks to a described act; it does not predict consequences or say that anyone's suffering was deserved.",
                     "Traditions disagree on mechanisms and on whether rebirth is literal; use the entries' confidence labels."],
    }


# --------------------------------------------------------------------------------------------------- coverage
def coverage_report() -> dict[str, Any]:
    from kr_taxonomy import TAXONOMY, KNOWN_GAPS
    kb = get_kb()
    areas: dict[str, dict[str, Any]] = {}
    missing = []
    for area, topic, ids in TAXONOMY:
        have = [i for i in ids if i in kb.entries]
        a = areas.setdefault(area, {"topics": 0, "covered": 0})
        a["topics"] += 1
        if have:
            a["covered"] += 1
        else:
            missing.append({"area": area, "topic": topic})
    total = sum(a["topics"] for a in areas.values())
    covered = sum(a["covered"] for a in areas.values())
    return {"topics_checked": total, "covered": covered, "coverage_percent": round(100 * covered / max(1, total), 1),
            "by_area": areas, "missing_topics": missing, "known_gaps_not_included": KNOWN_GAPS}


def random_study_card(seed: Optional[int] = None) -> dict[str, Any]:
    import random
    kb = get_kb()
    rnd = random.Random(seed)
    pool = [e for e in kb.entries.values() if e.kind in ("concept", "text", "story", "practice", "problem", "myth")]
    e = rnd.choice(pool)
    return {"id": e.id, "kind": e.kind, "title": e.title, "summary": e.summary, "confidence": e.confidence, "read_more": f"get_entry('{e.id}')"}
