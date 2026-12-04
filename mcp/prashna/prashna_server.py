"""Prashna Shastra MCP server: free and local (Swiss Ephemeris + built-in classical tables, no web APIs).

Covers Prashna (horary) in the Kerala (Prasna Marga), Tajika, classical (Shatpanchashika / Prasna Tantra) and KP traditions:
the chart of the moment, Arudha/Chatra/Veethi, touch, number, letter, direction and cowries, Ashtamangala, omens, breath,
Tajika yogas, KP 1-249, topical judgement (lost things, theft, health, pregnancy, marriage, journeys, victory, rain,
thought questions ...), timing and remedies, plus a searchable knowledge base of the whole subject.

Every judgement returns the evidence it used (factor, weight, note, source). Weights are an ordering heuristic created for
this server, not classical numbers. Prashna is a traditional system without scientific validation: results are indications,
never guarantees, and never a substitute for medical, legal or financial advice.

Run as a script (NOT `python -m`) so the folder name `mcp` does not shadow the official `mcp` SDK:

    python mcp/prashna/main.py            # stdio
    python mcp/prashna/main.py --http     # streamable-http on 127.0.0.1:8050/mcp
"""

from __future__ import annotations

import functools
import re
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import arudha as R
import astro as A
import data as D
import judge as J
import kb
import kb2
import kp as K
import prasna_tantra as PT
import qtypes as Q
import tajika as T
import timing as TM
from state import Moment

ALL_TOPICS = kb.TOPICS + kb2.TOPICS2
TOPIC_INDEX = {t["id"]: t for t in ALL_TOPICS}

mcp = FastMCP(
    "prashna",
    instructions=(
        "Prashna Shastra (Indian horary astrology) toolkit. Start with `prashna_overview` or `list_question_types`. For a "
        "question asked now, call `full_prashna_report` (one call: chart, radicality, Arudha/Chatra, judgement, Tajika yogas, "
        "timing) or the individual tools. Pass the exact LOCAL date, time and place of the question in `moment` (sidereal "
        "Lahiri by default). For the querist's devices use `get_arudha` (number 1-108, cowries, direction, touched body part), "
        "`pranakshara` (first letter) and `ashtamangala` (cowrie piles). For KP use `kp_horary_analysis` with a number 1-249. "
        "Use `analyze_prashna` with `relation` for a question about another person (derived-house method). Everything is "
        "rule-based tradition: show the evidence list, state the school, and never present results as certainties; never "
        "pronounce on death. Use `get_prashna_topic` / `search_prashna_knowledge` for explanations of any topic."
    ),
)


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; engine errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (A.PrashnaError, KeyError) as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


def _sign(x: Any) -> int:
    if isinstance(x, int):
        if 1 <= x <= 12:
            return x - 1
        raise A.PrashnaError("sign number must be 1..12 (Aries=1)")
    s = str(x).strip()
    if s.isdigit():
        return _sign(int(s))
    return D.sign_index(s)


def _planet(x: str) -> str:
    n = x.strip().capitalize()
    if n not in D.PLANETS:
        raise A.PrashnaError(f"planet must be one of {D.PLANETS}")
    return n


# ======================================================================================================== knowledge
@tool
def prashna_overview() -> dict[str, Any]:
    """What Prashna Shastra is, its schools and texts, the standard step-by-step workflow and which tool does what."""
    return {"overview": kb.OVERVIEW, "workflow": kb.WORKFLOW,
            "groups": sorted({t["group"] for t in ALL_TOPICS}), "topic_count": len(ALL_TOPICS),
            "question_types": sorted(Q.QTYPES), "classical_texts": [t["name"] for t in kb.TEXTS],
            "how_to_use": "list_prashna_topics -> get_prashna_topic for any subject; full_prashna_report for a live question.",
            "limits": kb.LIMITS}


@tool
def list_prashna_topics(group: Optional[str] = None) -> dict[str, Any]:
    """Index of every topic in the knowledge base (id, title, group, whether a tool computes it). Optional `group`:
    foundations, chart analysis, devices, tajika & kp, topics."""
    rows = [t for t in ALL_TOPICS if group is None or t["group"].lower() == group.lower()]
    items = [{"id": t["id"], "title": t["title"], "group": t["group"], "summary": t["summary"], "status": t["status"],
              "tools": t["tools"]} for t in rows]
    return {"count": len(items), "groups": sorted({t["group"] for t in ALL_TOPICS}), "items": items}


@tool
def get_prashna_topic(topic_id: str) -> dict[str, Any]:
    """Full entry for one topic: summary, rules, sources and the tools that compute it. Use `list_prashna_topics` for ids."""
    t = TOPIC_INDEX.get(topic_id.strip().lower())
    if t is None:
        close = [k for k in TOPIC_INDEX if topic_id.lower() in k][:8]
        raise A.PrashnaError(f"Unknown topic '{topic_id}'. Close matches: {close or 'none'}. Use list_prashna_topics.")
    return t


def _score(text: str, terms: list[str]) -> int:
    low = text.lower()
    return sum(low.count(t) for t in terms)


@tool
def search_prashna_knowledge(query: str, limit: int = 12) -> dict[str, Any]:
    """Keyword search across topics, glossary, texts, omens and remedies. Returns the best matches with a snippet."""
    terms = [w for w in re.findall(r"[a-zA-Z]+", query.lower()) if len(w) > 2]
    if not terms:
        raise A.PrashnaError("Give at least one search word of 3+ letters.")
    hits: list[tuple[int, dict[str, Any]]] = []
    for t in ALL_TOPICS:
        blob = " ".join([t["title"], t["summary"]] + t["points"])
        s = _score(blob, terms) + 3 * _score(t["title"], terms)
        if s:
            hits.append((s, {"kind": "topic", "id": t["id"], "title": t["title"], "snippet": t["summary"]}))
    for k, v in kb.GLOSSARY.items():
        s = _score(k + " " + v, terms) + 2 * _score(k, terms)
        if s:
            hits.append((s, {"kind": "glossary", "term": k, "snippet": v}))
    for x in kb.TEXTS:
        s = _score(x["name"] + " " + x["about"], terms)
        if s:
            hits.append((s, {"kind": "text", "id": x["id"], "title": x["name"], "snippet": x["about"]}))
    for o in Q.OMENS:
        s = _score(o["omen"], terms)
        if s:
            hits.append((s, {"kind": "omen", "snippet": o["omen"], "omen_kind": o["kind"]}))
    for k, v in Q.REMEDIES["planetary"].items():
        s = _score(k + " " + v, terms)
        if s:
            hits.append((s, {"kind": "remedy", "planet": k, "snippet": v}))
    hits.sort(key=lambda x: -x[0])
    items = [h for _s, h in hits[: max(1, min(limit, 40))]]
    return {"query": query, "count": len(items), "items": items}


@tool
def list_classical_texts() -> dict[str, Any]:
    """The classical and modern texts of Prashna Shastra with author, era, school and what each contributes."""
    return {"count": len(kb.TEXTS), "items": kb.TEXTS}


@tool
def get_glossary(term: Optional[str] = None) -> Any:
    """Glossary of Prashna terms. With `term`, returns matching entries; without, the whole glossary."""
    if term is None:
        return kb.GLOSSARY
    t = term.strip().lower()
    m = {k: v for k, v in kb.GLOSSARY.items() if t in k or t in v.lower()}
    if not m:
        raise A.PrashnaError(f"No glossary entry matches '{term}'.")
    return m


@tool
def get_ethics_guidelines() -> dict[str, Any]:
    """Traditional conduct of the astrologer and querist, and the guidelines this server follows."""
    return {"guidelines": kb.ETHICS}


@tool
def get_limitations() -> dict[str, Any]:
    """What this server does not compute and the caveats on its rules and weights."""
    return {"limitations": kb.LIMITS}


@tool
def get_prayer_procedure() -> dict[str, Any]:
    """The traditional procedure of the astrologer and querist at the start of a Prashna (Prasna Marga ch. II)."""
    return {"procedure": Q.PRAYER_PROCEDURE}


@tool
def list_question_types() -> dict[str, Any]:
    """Every question type the judgement engine supports, with the houses, karakas and a note."""
    items = [{"id": k, "label": v["label"], "houses": v["houses"], "karakas": v["karakas"], "aliases": v.get("aliases", []),
              "texts": v.get("texts"), "special_handler": v.get("handler")} for k, v in Q.QTYPES.items()]
    return {"count": len(items), "items": items}


@tool
def get_question_type_guide(question_type: str) -> dict[str, Any]:
    """Step-by-step guide for one question type: houses, karakas, the Tajika pair, the classical rules and the right tools."""
    qt = Q.resolve_qtype(question_type)
    s = Q.QTYPES[qt]
    h0 = s["houses"][0]
    related = [t["id"] for t in ALL_TOPICS if qt in t["id"] or any(a in t["id"] for a in s.get("aliases", []))]
    return {"id": qt, "label": s["label"], "karya_house": h0,
            "houses": {h: D.HOUSE_INFO[h]["prashna"] for h in s["houses"]}, "karakas": s["karakas"],
            "tajika": f"Lagnesha = lord of the Lagna; Karyesha = lord of the {h0}th. Look for Ithasala, Kamboola; avoid Easarapha, Radda, Durupha.",
            "note": s["note"], "texts": s.get("texts"), "wants_change": s["wants_change"],
            "tools": ["full_prashna_report", "analyze_prashna", "tajika_yogas", "prashna_timing"]
                     + ([f"judge_{s['handler']}"] if s.get("handler") else []),
            "related_topics": related,
            "for_another_person": "Pass `relation` (e.g. father, spouse, child) to centre the chart on that person's house."}


@tool
def get_house_info(house: int) -> dict[str, Any]:
    """Meaning of a house in Prashna (1..12): name, significations, the body part it governs, matters it answers."""
    if house not in D.HOUSE_INFO:
        raise A.PrashnaError("house must be 1..12")
    i = D.HOUSE_INFO[house]
    kind = [n for n, v in (("kendra", D.KENDRA), ("panaphara", D.PANAPHARA), ("apoklima", D.APOKLIMA), ("trikona", D.TRIKONA),
                           ("dusthana", D.DUSTHANA), ("upachaya", D.UPACHAYA)) if house in v]
    qts = [k for k, v in Q.QTYPES.items() if house in v["houses"]]
    return {"house": house, **i, "classes": kind, "body_part": D.HOUSE_BODY[house], "question_types_using_it": qts}


@tool
def get_planet_info(planet: str) -> dict[str, Any]:
    """Prashna significations of a planet: persons, direction, caste, colour, taste, body, diseases, thief type, objects, remedy."""
    p = _planet(planet)
    info = dict(D.PLANET_INFO[p])
    info.update({"planet": p, "sanskrit": D.PLANET_SANSKRIT[p], "disease": Q.PLANET_DISEASE.get(p),
                 "thief_description": Q.PLANET_THIEF.get(p), "objects": Q.PLANET_THINGS.get(p),
                 "chinta_category": D.CHINTA_BY_PLANET.get(p), "remedy": Q.REMEDIES["planetary"].get(p),
                 "natural_nature": "benefic" if p in ("Jupiter", "Venus") else "malefic" if p in D.MALEFICS else "benefic when waxing (Moon) / unafflicted (Mercury)",
                 "tajika_gender": D.TAJIKA_GENDER.get(p), "deeptamsa": D.DEEPTAMSA.get(p),
                 "exaltation": f"{D.SIGN_NAMES[D.EXALT[p][0]]} {D.EXALT[p][1]}°" if p in D.EXALT else D.NODE_EXALT_VARIANTS.get(p),
                 "friends": D.FRIENDS.get(p)})
    return info


@tool
def get_sign_info(sign: str) -> dict[str, Any]:
    """Everything a sign tells in Prashna: lord, element, mode, gender, direction, body part, rising mode, feet, Dhatu/Moola/Jiva."""
    s = _sign(sign)
    return {"sign": D.SIGN_NAMES[s], "sanskrit": D.SIGN_SANSKRIT[s], "number": s + 1, "lord": D.SIGN_LORDS[s],
            "element": D.SIGN_ELEMENT[s], "mode": D.SIGN_MODE[s], "gender": D.SIGN_GENDER[s],
            "direction": D.SIGN_DIRECTION[s], "body_part": D.SIGN_BODY[s], "rising": D.SIGN_RISING[s],
            "feet": D.SIGN_FEET[s], "chinta_category": D.CHINTA_BY_MODE[D.SIGN_MODE[s]],
            "caution": "A Lagna in the first or last degree of a sign is a junction position (doubtful)."}


@tool
def get_nakshatra_info(nakshatra: str) -> dict[str, Any]:
    """Nakshatra facts for Prashna: number, lord, sign span, gana, nature (fixed/movable/fierce...), KP sub lords in order."""
    n = nakshatra.strip().lower()
    idx = next((i for i, x in enumerate(D.NAKSHATRAS) if x.lower() == n or str(i + 1) == n), None)
    if idx is None:
        raise A.PrashnaError("Unknown nakshatra. Use a name (e.g. 'Rohini') or its number 1-27.")
    star = D.NAK_LORDS[idx]
    order = D.VIMSHOTTARI_ORDER
    s0 = order.index(star)
    subs = [{"sub_lord": order[(s0 + k) % 9], "start": A.fmt_lon(idx * 40 / 3 + sum(40 / 3 * D.VIMSHOTTARI_YEARS[order[(s0 + j) % 9]] / 120 for j in range(k)))}
            for k in range(9)]
    return {"nakshatra": D.NAKSHATRAS[idx], "number": idx + 1, "lord": star, "span": f"{A.fmt_lon(idx * 40 / 3)} to {A.fmt_lon((idx + 1) * 40 / 3 - 1e-6)}",
            "gana": D.nak_gana(D.NAKSHATRAS[idx]), "nature": D.nak_nature(D.NAKSHATRAS[idx]), "kp_subs": subs}


@tool
def get_remedies(planet_or_cause: Optional[str] = None) -> Any:
    """Traditional remedies (Parihara): by planet or by cause (deva_badha, sarpa, pitru, drishti, bhuta_preta, abhichara, general). Traditional information only."""
    if planet_or_cause is None:
        return Q.REMEDIES
    k = planet_or_cause.strip().lower()
    for p, v in Q.REMEDIES["planetary"].items():
        if p.lower() == k:
            return {"planet": p, "remedy": v, "disclaimer": Q.REMEDIES["disclaimer"]}
    if k in Q.REMEDIES and k not in ("planetary", "disclaimer"):
        return {"cause": k, "remedy": Q.REMEDIES[k], "disclaimer": Q.REMEDIES["disclaimer"]}
    raise A.PrashnaError("Give a planet name or one of: deva_badha, sarpa, pitru, drishti, bhuta_preta, abhichara, general.")


@tool
def read_omens(observed: Optional[list[str]] = None) -> dict[str, Any]:
    """Traditional omen (Nimitta/Shakuna) lore. With `observed` (list of things seen/heard, e.g. ['crow cawing on the left', 'empty pot'])
    each item is matched to the omen table and the tally returned; without it, the whole table."""
    if not observed:
        return {"omens": Q.OMENS, "notes": Q.OMEN_NOTES}
    res, good, bad = [], 0, 0
    for o in observed:
        terms = set(w for w in re.findall(r"[a-z]+", o.lower()) if len(w) > 3)
        best, bs = None, 0
        for e in Q.OMENS:
            s = len(terms & set(re.findall(r"[a-z]+", e["omen"].lower())))
            if s > bs:
                best, bs = e, s
        if best and bs:
            res.append({"observed": o, "matched": best["omen"], "kind": best["kind"], "sphere": best["sphere"]})
            good += best["kind"] == "good"
            bad += best["kind"] == "bad"
        else:
            res.append({"observed": o, "matched": None, "kind": "unknown"})
    return {"readings": res, "good": good, "bad": bad,
            "tally": "favourable omens" if good > bad else "unfavourable omens" if bad > good else "balanced / indeterminate",
            "notes": Q.OMEN_NOTES}


@tool
def swarodaya_reading(nostril: str, tattva: Optional[str] = None, weekday: Optional[str] = None,
                      tithi: Optional[int] = None, dark_half: Optional[bool] = None) -> dict[str, Any]:
    """Breath (Swarodaya) reading at the moment of the question. `nostril`: left / right / both. Optional `tattva`
    (prithvi, apas, tejas, vayu, akasha). With `weekday` (and/or `tithi` 1-15 with `dark_half`) it also checks whether the
    nostril matches the one that should be active at sunrise."""
    k = nostril.strip().lower()
    if k not in Q.SWARA["nostrils"]:
        raise A.PrashnaError("nostril must be left, right or both")
    out: dict[str, Any] = {"nostril": Q.SWARA["nostrils"][k]}
    if tattva:
        key = next((x for x in Q.SWARA["tattvas"] if x.lower().startswith(tattva.strip().lower()[:4])), None)
        if key is None:
            raise A.PrashnaError("tattva must be prithvi, apas, tejas, vayu or akasha")
        out["tattva"] = {key: Q.SWARA["tattvas"][key]}
    exp = []
    if weekday:
        w = weekday.strip().lower()[:3]
        exp.append(("weekday", "left" if w in ("mon", "wed", "thu", "fri") else "right" if w in ("sun", "tue", "sat") else None))
    if tithi:
        t = (tithi - 1) // 3
        bright_left = t % 2 == 0  # tithis 1-3, 7-9, 13-15 left in the bright half
        if dark_half:
            bright_left = not bright_left
        exp.append(("tithi", "left" if bright_left else "right"))
    for src, e in exp:
        if e:
            out[f"expected_by_{src}"] = e
            out[f"matches_{src}"] = (e == k)
    out["rule_of_day"] = Q.SWARA["rule_of_day"]
    out["for_questions"] = Q.SWARA["for_questions"]
    out["source"] = Q.SWARA["source"]
    return out


@tool
def dream_timing(watch: Optional[str] = None) -> dict[str, Any]:
    """When a dream bears fruit by the watch of the night in which it was seen, and good/bad dream lore (Swapna Prashna)."""
    rows = Q.DREAM_TIMING
    if watch:
        w = watch.strip().lower()
        rows = [r for r in rows if w in r["watch"].lower()] or rows
    return {"timing": rows, "rules": Q.DREAM_RULES}


# ======================================================================================================== chart
def _chart(moment: Moment) -> A.Chart:
    return A.build_chart(moment)


@tool
def cast_prashna_chart(moment: Moment, house_reference: str = "udaya", arudha_sign: Optional[str] = None,
                       include_placidus: bool = False) -> dict[str, Any]:
    """Cast the sidereal Prashna chart for the moment and place: lagna, whole-sign houses, planets (dignity, combustion,
    retrogression, avasthas, aspects, strength), divisional signs, panchanga, hora, Gulika/Mandi. `house_reference`:
    'udaya' (default), 'arudha' (needs arudha_sign) or 'moon' to count houses from another reference."""
    ch = _chart(moment)
    ref = None
    if house_reference == "arudha":
        if arudha_sign is None:
            raise A.PrashnaError("house_reference='arudha' needs arudha_sign")
        ref = _sign(arudha_sign)
    elif house_reference == "moon":
        ref = ch.p("Moon").sign
    out = A.chart_to_dict(ch, ref, include_placidus)
    out["gulika_mandi"] = A.gulika_positions(ch)
    return out


@tool
def prashna_panchanga(moment: Moment) -> dict[str, Any]:
    """Tithi, vara, nakshatra, yoga, karana and hora of the moment, with traditional quality notes."""
    ch = _chart(moment)
    p = A.panchanga(ch)
    notes = []
    if p["tithi"]["class"] == "Rikta":
        notes.append("Rikta tithi (4, 9, 14): traditionally unfavourable for beginnings")
    if p["yoga"]["inauspicious"]:
        notes.append(f"{p['yoga']['name']} yoga is classed inauspicious")
    if p["karana"]["vishti_bhadra"]:
        notes.append("Vishti (Bhadra) karana: traditionally unfavourable")
    return {"moment": moment.summary(), "panchanga": p, "hora": A.hora_lord(ch), "notes": notes}


@tool
def check_radicality(moment: Moment) -> dict[str, Any]:
    """Is the question sincere and the chart fit to judge? Insincerity and sincerity indicators (Prasna Marga, Prasna Tantra),
    junction degrees of Lagna and Moon."""
    ch = _chart(moment)
    rows = J.radicality(ch)
    flagged_bad = [r["check"] for r in rows if r["flag"] and (r["check"].startswith("insincere") or r["check"].startswith("Lagna at") or r["check"].startswith("Moon at"))]
    flagged_good = [r["check"] for r in rows if r["flag"] and r["check"].startswith("sincere")]
    return {"moment": moment.summary(), "checks": rows, "concerns": flagged_bad, "supports": flagged_good,
            "verdict": ("doubtful: judge with caution" if flagged_bad and not flagged_good else
                        "fit to judge" if not flagged_bad else "mixed: concerns and supports both present")}


@tool
def compute_sphutas(moment: Moment, gulika_method: str = "end") -> dict[str, Any]:
    """Gulika/Mandi and the Prasna Marga sphutas: Prana, Deha, Mrityu, Trisphuta, Chatursphuta, Panchasphuta. `gulika_method`:
    start, middle or end of Saturn's part (schools differ; default 'end')."""
    if gulika_method not in ("start", "middle", "end"):
        raise A.PrashnaError("gulika_method must be start, middle or end")
    ch = _chart(moment)
    g = A.gulika_positions(ch)
    if not g.get("available"):
        raise A.PrashnaError("Gulika cannot be computed here: " + g.get("reason", ""))
    sp = A.sphutas(ch, g[gulika_method]["longitude"])
    return {"moment": moment.summary(), "gulika": g, "gulika_used": gulika_method, "sphutas": sp,
            "note": "Prana = 5xLagna + Gulika; Deha = 8xMoon + Gulika; Mrityu = 7xGulika + Sun; Trisphuta = sum; Chatursphuta = Trisphuta + Sun; "
                    "Panchasphuta = Chatursphuta + Rahu. Used in Prasna Marga for disease, longevity and its timing."}


@tool
def multi_question_lagnas(moment: Moment) -> dict[str, Any]:
    """When the querist has several questions: the sign to use as lagna for the 1st..6th question (Prasna Tantra)."""
    return {"moment": moment.summary(), "questions": R.multi_question_signs(_chart(moment)),
            "rule": "1st: Lagna; 2nd: Moon's sign; 3rd: Sun's; 4th: Jupiter's; 5th: stronger of Mercury/Venus; 6th: the weaker (Prasna Tantra / Prasna Marga)."}


@tool
def moon_analysis(moment: Moment, orb_rule: str = "half_sum") -> dict[str, Any]:
    """The Moon in the Prashna chart: house, dignity, phase, nakshatra, applying and separating links (Tajika), void status."""
    ch = _chart(moment)
    m = ch.p("Moon")
    ev = J.moon_evidence(ch, ch.lagna_sign, orb_rule)
    return {"moment": moment.summary(), "moon": m.to_dict(), "phase": A.panchanga(ch)["tithi"],
            "relations": T.moon_relations(ch, orb_rule), "evidence": [e.d() for e in ev],
            "score": round(sum(e.weight for e in ev), 2)}


# ======================================================================================================== devices
@tool
def get_arudha(number: Optional[int] = None, cowries: Optional[int] = None, direction: Optional[str] = None,
               touched_part: Optional[str] = None, first_letter: Optional[str] = None, sign: Optional[str] = None,
               moment: Optional[Moment] = None) -> dict[str, Any]:
    """Fix the Arudha (sign mounted by the question) from the querist's device: `number` (1-108), `cowries` (handful count),
    `touched_part` (body part), `first_letter` (syllable), `direction` (N, NE ... facing/standing) or an explicit `sign`.
    Priority when several are given: number, cowries, touched_part, first_letter, sign, direction. With `moment`, also
    returns Veethi, Chatra, the Udaya-Arudha relation and which lagna is stronger."""
    methods: dict[str, Any] = {}
    sign_idx: Optional[int] = None
    touched_sign: Optional[int] = None
    if number is not None:
        methods["number"] = R.arudha_from_number(number)
        sign_idx = methods["number"]["arudha_sign_index"]
    if cowries is not None:
        methods["cowries"] = R.arudha_from_cowries(cowries)
        sign_idx = sign_idx if sign_idx is not None else methods["cowries"]["arudha_sign_index"]
    if touched_part is not None:
        methods["touch"] = R.arudha_from_touch(touched_part)
        touched_sign = methods["touch"]["sign_index"]
        sign_idx = sign_idx if sign_idx is not None else touched_sign
    if first_letter is not None:
        methods["letter"] = R.pranakshara(first_letter, None)
        pm = methods["letter"]["prasna_marga_sign_index"]
        sign_idx = sign_idx if sign_idx is not None else pm
    if sign is not None:
        s = _sign(sign)
        methods["sign"] = {"arudha_sign": D.SIGN_NAMES[s], "arudha_sign_index": s}
        sign_idx = sign_idx if sign_idx is not None else s
    ch = _chart(moment) if moment is not None else None
    if direction is not None:
        methods["direction"] = R.arudha_from_direction(direction, ch.lagna_sign if ch else None)
        cands = methods["direction"]["candidate_indices"]
        if sign_idx is None and ch and ch.lagna_sign in cands:
            sign_idx = ch.lagna_sign
    if not methods:
        raise A.PrashnaError("Give at least one of: number, cowries, touched_part, first_letter, sign, direction.")
    out: dict[str, Any] = {"methods": methods,
                           "arudha_sign": D.SIGN_NAMES[sign_idx] if sign_idx is not None else None,
                           "arudha_sign_index": sign_idx}
    if sign_idx is None:
        out["note"] = "Direction alone gives candidate signs only; add a number, touch, letter or sign (or give the moment so the Udaya can break the tie)."
    if ch is not None:
        out["moment"] = moment.summary()
        out["udaya_lagna"] = D.SIGN_NAMES[ch.lagna_sign]
        out["six_rasis"] = R.six_rasis(ch, sign_idx, touched_sign)
    return out


@tool
def pranakshara(letter: str, moment: Optional[Moment] = None) -> dict[str, Any]:
    """First letter spoken by the querist -> Lagna sign and varga planet (Prasna Marga sign table and Prasna Tantra odd/even method).
    Roman (ka, kha, ma, tta for the retroflex, ta for the dental) or Devanagari."""
    udaya = _chart(moment).lagna_sign if moment is not None else None
    return R.pranakshara(letter, udaya)


@tool
def ashtamangala(piles: list[int]) -> dict[str, Any]:
    """Ashtamangala number from the cowrie piles (counts of each pile; 3 piles for past, present, future): each count mod 8 (0 = 8)
    gives a digit; digit -> planet/Aya/direction/animal, odd = favourable."""
    return R.ashtamangala_number(piles)


@tool
def root_number(n: int) -> dict[str, Any]:
    """Root-number reckoning from Prasna Marga's chapter on numbers: n mod 30, 27, 7, 12 -> tithi, nakshatra, weekday, month/sign."""
    return R.root_number_reckoning(n)


# ======================================================================================================== judgement
def _arudha_idx(arudha_sign: Optional[str]) -> Optional[int]:
    return None if arudha_sign is None else _sign(arudha_sign)


@tool
def analyze_prashna(moment: Moment, question_type: str = "general", reference: str = "udaya", arudha_sign: Optional[str] = None,
                    relation: Optional[str] = None, querist_gender: Optional[str] = None, orb_rule: str = "half_sum",
                    houses_override: Optional[list[int]] = None) -> dict[str, Any]:
    """Main judgement: the evidence-based reading of the Prashna chart for a question type (see `list_question_types`:
    marriage, job, health, lost_article, theft, journey, pregnancy, litigation, rainfall, chinta ...). `reference`: udaya | arudha
    (needs arudha_sign) | moon. `relation` (father, spouse, child, brother ...) re-centres the chart on that person (derived-house
    method). `houses_override` replaces the matter's houses (first = karya house). `orb_rule`: half_sum (default) or each_within_other."""
    if orb_rule not in ("half_sum", "each_within_other"):
        raise A.PrashnaError("orb_rule must be half_sum or each_within_other")
    ch = _chart(moment)
    res = J.analyze(ch, question_type, reference, _arudha_idx(arudha_sign), relation, orb_rule, houses_override, querist_gender)
    res["moment"] = moment.summary()
    return res


def _wrap(qtype: str, handler: str) -> Callable[..., dict[str, Any]]:
    def f(moment: Moment, relation: Optional[str] = None, reference: str = "udaya", arudha_sign: Optional[str] = None,
          querist_gender: Optional[str] = None, orb_rule: str = "half_sum") -> dict[str, Any]:
        ch = _chart(moment)
        res = J.analyze(ch, qtype, reference, _arudha_idx(arudha_sign), relation, orb_rule, None, querist_gender)
        res["moment"] = moment.summary()
        res["focus"] = res["handler_results"].get(handler)
        return res
    return f


def _register_judges() -> None:
    specs = [("judge_lost_article", "lost_article", "lost", "Lost article (Nashta): recovery, direction, distance, place, and the thief's description (type by Lagna/Navamsa mode, planets, house)."),
             ("judge_theft", "theft", "lost", "Theft (Chora): will it be recovered, direction, and the thief's nature by the classical rules."),
             ("judge_health", "health", "health", "Illness (Roga): indicated severity, recovery points, course by Lagna mode, limbs and diseases by planets, Trisphuta, Gulika. Traditional indication only."),
             ("judge_pregnancy", "pregnancy", "pregnancy", "Pregnancy (Garbha): confirmation tests, the Shatpanchashika sex-of-child tally, Beeja/Kshetra sphutas."),
             ("judge_progeny", "progeny", "progeny", "Children (Santana): 5th house, Jupiter, afflictions, plus the pregnancy tests."),
             ("judge_marriage", "marriage", "marriage", "Marriage (Vivaha): early/soon/happy-marriage tests from the Navamsa, Tajika Lagnesha-7th lord, karaka, timing hint."),
             ("judge_journey", "journey", "travel", "Journey (Yatra): will it happen, direction, obstacles; movable/fixed Lagna and Moon."),
             ("judge_return_of_traveller", "return", "return", "Return of a traveller or missing person (Agata/Gata): link between Lagnesha and the traveller's lord, house, direction, distance. Use `relation` for a specific relative."),
             ("judge_victory", "victory", "victory", "Victory in a court case, contest, election or conflict: the Lagna side versus the 7th side."),
             ("judge_rainfall", "rainfall", "rain", "Rainfall (Vrishti): watery signs and benefic influence on the Lagna and Moon."),
             ("judge_chinta", "chinta", "chinta", "Thought / fist / silent question (Chinta, Mushti, Muka): Dhatu-Moola-Jiva category and the subject on the mind.")]
    for name, qt, handler, doc in specs:
        fn = _wrap(qt, handler)
        fn.__name__ = name
        fn.__doc__ = doc + " Args: moment (the time of the question), optional relation, reference (udaya/arudha/moon), arudha_sign, querist_gender, orb_rule."
        tool(fn)


_register_judges()


@tool
def sex_of_child(moment: Moment) -> dict[str, Any]:
    """Shatpanchashika tests for the sex of the child asked about, with the full tally (odd/even signs and navamsas)."""
    ch = _chart(moment)
    return {"moment": moment.summary(), **J.sex_of_child(ch)}


# ======================================================================================================== Tajika
@tool
def tajika_pair(moment: Moment, planet_a: str, planet_b: str, orb_rule: str = "half_sum") -> dict[str, Any]:
    """Tajika relation of two planets (Sun..Saturn): aspect type, applying (Ithasala: Poorna/Vartamana/Bhavishya) or separating (Easarapha), orb, degrees to perfect."""
    ch = _chart(moment)
    return {"moment": moment.summary(), **T.pair(ch, _planet(planet_a), _planet(planet_b), orb_rule)}


@tool
def tajika_yogas(moment: Moment, house: Optional[int] = None, lagnesha: Optional[str] = None, karyesha: Optional[str] = None,
                 reference: str = "udaya", arudha_sign: Optional[str] = None, relation: Optional[str] = None,
                 orb_rule: str = "half_sum") -> dict[str, Any]:
    """Evaluate all sixteen Tajika yogas for a Lagnesha-Karyesha pair. Give `house` (the house of the matter; its lord is the Karyesha)
    or name `karyesha` directly. Lagnesha defaults to the lord of the reference lagna."""
    ch = _chart(moment)
    ref, label = J.reference_sign(ch, reference, _arudha_idx(arudha_sign), relation)
    L = _planet(lagnesha) if lagnesha else D.SIGN_LORDS[ref]
    if karyesha:
        Kp = _planet(karyesha)
    elif house:
        if not 1 <= house <= 12:
            raise A.PrashnaError("house must be 1..12")
        Kp = D.SIGN_LORDS[(ref + house - 1) % 12]
    else:
        raise A.PrashnaError("Give `house` or `karyesha`.")
    res = T.sixteen_yogas(ch, L, Kp, orb_rule)
    res["moment"] = moment.summary()
    res["reference"] = label
    res["formed"] = [y["yoga"] for y in res["yogas"] if y["formed"]]
    res["tajika_aspect_rule"] = "conjunction; friendly sextile 3/11 and trine 5/9; hostile square 4/10 and opposition 7; none at 2/12, 6/8"
    return res


@tool
def compute_sahams(moment: Moment) -> dict[str, Any]:
    """Punya, Yashas and Putra sahams (Arabic parts) of the Prashna chart (day/night aware). Other sahams are not computed (sources disagree)."""
    ch = _chart(moment)
    return {"moment": moment.summary(), **T.sahams(ch)}


# ======================================================================================================== Prasna Tantra rules
_PT_TOPIC = {"general": "general", "marriage": "marriage", "love": "marriage", "divorce": "marriage", "progeny": "children",
             "pregnancy": "children", "job": "service", "promotion": "authority", "business": "trade", "partnership": "trade",
             "wealth": "finance", "loan": "finance", "speculation": "finance", "property": "land", "vehicle": "trade",
             "education": "general", "exam": "general", "foreign": "journey", "journey": "journey", "return": "traveller",
             "missing_person": "missing_person", "lost_article": "lost_property", "theft": "thief", "health": "disease",
             "death": "disease", "litigation": "victory", "victory": "victory", "enemy": "victory", "rainfall": "crops",
             "treasure": "finance", "spiritual": "general", "chinta": "nature_of_query"}


@tool
def list_prasna_tantra_topics() -> dict[str, Any]:
    """Topics covered by the Prasna Tantra rule engine and how many rules each has (63 rules paraphrased from Neelakantha's text)."""
    counts: dict[str, int] = {}
    for r in PT.RULES:
        counts[r["topic"]] = counts.get(r["topic"], 0) + 1
    return {"topics": counts, "total_rules": len(PT.RULES), "question_type_to_topic": _PT_TOPIC,
            "source": "Prasna Tantra (Neelakantha; B.V. Raman's translation): Bhava Prasna, Vishesha Prasna, Prakirnaka"}


@tool
def prasna_tantra_rules(moment: Moment, topic: str = "general", karya_house: Optional[int] = None, reference: str = "udaya",
                        arudha_sign: Optional[str] = None, relation: Optional[str] = None, orb_rule: str = "half_sum") -> dict[str, Any]:
    """Apply the classical rules of Neelakantha's Prasna Tantra to the chart: which stated combinations are present for a topic
    (general, finance, siblings, land, children, disease, service, marriage, victory, journey, authority, friendship, traveller,
    missing_person, prisoner, lost_property, thief, trade, crops, meals, dreams, hunting, nature_of_query, or 'all'). Each fired
    rule shows the stanza range, the paraphrased rule and the chart detail. `karya_house` overrides the matter's house (the significator
    is its lord). Includes the 'fraction of success' reading and the Tajika avasthas of Lagnesha and Karyesha."""
    if orb_rule not in ("half_sum", "each_within_other"):
        raise A.PrashnaError("orb_rule must be half_sum or each_within_other")
    if karya_house is not None and not 1 <= karya_house <= 12:
        raise A.PrashnaError("karya_house must be 1..12")
    ch = _chart(moment)
    ref, label = J.reference_sign(ch, reference, _arudha_idx(arudha_sign), relation)
    t = topic.strip().lower().replace(" ", "_")
    if t in _PT_TOPIC and t not in PT.TOPICS and t != "all":
        t = _PT_TOPIC[t]
    out = PT.evaluate(ch, t, karya_house, orb_rule, ref)
    out["moment"] = moment.summary()
    out["reference"] = label
    return out


@tool
def planet_avasthas(moment: Moment) -> dict[str, Any]:
    """Tajika states of the seven planets named in Prasna Tantra (Deeptha, Deena, Swastha, Muditha, Suptha, Mushita, Pariheena, Suveerya)
    and the result each gives. Nipeeditha and Athiveerya are not computed (definitions unverified)."""
    ch = _chart(moment)
    rows = {}
    for p in D.SEVEN:
        st = PT.avasthas(ch, p)
        rows[p] = {"states": st, "results": [PT.AVASTHA_RESULTS[x] for x in st if x in PT.AVASTHA_RESULTS],
                   "baladi": A.baladi_avastha(ch.p(p).lon), "dignity": ch.p(p).dignity.get("state")}
    return {"moment": moment.summary(), "avasthas": rows, "result_table": PT.AVASTHA_RESULTS}


@tool
def natal_compatibility(moment: Moment, natal_moon_sign: Optional[str] = None, natal_nakshatra: Optional[str] = None,
                        natal_lagna_sign: Optional[str] = None) -> dict[str, Any]:
    """Prashna combined with the querist's birth chart (Muhurta-style checks): Chandra bala (Prashna Moon's house from the natal Moon: 1, 3, 6, 7, 10, 11
    good; 8 is Chandrashtama), Tara bala (Prashna Moon's nakshatra counted from the birth nakshatra, remainder mod 9) and the Prashna Lagna's house
    from the natal Lagna. Give at least one natal item."""
    if not (natal_moon_sign or natal_nakshatra or natal_lagna_sign):
        raise A.PrashnaError("Give natal_moon_sign, natal_nakshatra and/or natal_lagna_sign.")
    ch = _chart(moment)
    out: dict[str, Any] = {"moment": moment.summary(), "prashna_moon": ch.p("Moon").to_dict()["position"],
                           "prashna_moon_nakshatra": D.NAKSHATRAS[ch.p("Moon").nak]}
    if natal_moon_sign:
        ns = _sign(natal_moon_sign)
        h = D.house_of(ch.p("Moon").sign, ns)
        out["chandra_bala"] = {"natal_moon_sign": D.SIGN_NAMES[ns], "prashna_moon_house_from_natal_moon": h,
                               "favourable": h in (1, 3, 6, 7, 10, 11), "chandrashtama": h == 8,
                               "rule": "Moon in the 1st, 3rd, 6th, 7th, 10th or 11th from the natal Moon is favourable; the 8th is Chandrashtama (avoid new undertakings)"}
    if natal_nakshatra:
        n = natal_nakshatra.strip().lower()
        idx = next((i for i, x in enumerate(D.NAKSHATRAS) if x.lower() == n or str(i + 1) == n), None)
        if idx is None:
            raise A.PrashnaError("Unknown natal nakshatra (name or 1-27).")
        count = (ch.p("Moon").nak - idx) % 27 + 1
        r = count % 9 or 9
        names = {1: "Janma (birth): mixed/unfavourable", 2: "Sampat (wealth): favourable", 3: "Vipat (danger): unfavourable",
                 4: "Kshema (well-being): favourable", 5: "Pratyari (obstacle): unfavourable", 6: "Sadhaka (achievement): favourable",
                 7: "Vadha/Naidhana (harm): unfavourable", 8: "Mitra (friend): favourable", 9: "Ati-mitra (great friend): favourable"}
        out["tara_bala"] = {"natal_nakshatra": D.NAKSHATRAS[idx], "count_inclusive": count, "tara": names[r],
                            "favourable": r in (2, 4, 6, 8, 9)}
    if natal_lagna_sign:
        nl = _sign(natal_lagna_sign)
        out["prashna_lagna_from_natal_lagna"] = {"natal_lagna": D.SIGN_NAMES[nl], "house": D.house_of(ch.lagna_sign, nl),
                                                  "note": "Prashna Lagna in the natal 1st, 5th, 9th, 10th or 11th is traditionally supportive (traditional)."}
    return out


# ======================================================================================================== KP
@tool
def kp_number_info(number: int) -> dict[str, Any]:
    """KP horary number 1-249: its sign, star lord, sub lord and degree range."""
    return K.division_row(number)


@tool
def kp_table(start: int = 1, end: int = 249) -> dict[str, Any]:
    """Rows of the generated KP 249 table (number, degrees, sign, nakshatra, star lord, sub lord). Whole table by default."""
    if not (1 <= start <= end <= 249):
        raise A.PrashnaError("Need 1 <= start <= end <= 249.")
    rows = [{k: v for k, v in r.items() if k in ("number", "start", "end", "sign", "nakshatra", "star_lord", "sub_lord", "split")}
            for r in K.sub_table()[start - 1:end]]
    return {"count": len(rows), "items": rows}


@tool
def kp_horary_analysis(moment: Moment, number: int, event: Optional[str] = None, favourable_houses: Optional[list[int]] = None,
                       denial_houses: Optional[list[int]] = None, key_cusp: Optional[int] = None, ayanamsa: str = "KP_NEW",
                       ascendant_point: str = "start", timing_days: int = 0) -> dict[str, Any]:
    """KP horary: ascendant from `number` (1-249), planets at `moment`, Placidus cusps, cuspal sub lords, A-D significators, ruling planets,
    and the promise test for an `event` (marriage, childbirth, job, promotion, business, education, foreign_travel, property_purchase, property_sale,
    vehicle, loan, litigation, recovery, lost_article, speculation, election) or custom `favourable_houses`. `timing_days` > 0 adds Moon+Sun transit
    windows (star lords among the fruitful significators). `ascendant_point`: start / middle / end of the number's sub."""
    kpc = K.kp_chart(moment, number, ayanamsa, ascendant_point)
    sig = K.significations(kpc)
    rp = K.ruling_planets(kpc["chart"])
    out: dict[str, Any] = {"moment": moment.summary(), "number": K.division_row(number), "ayanamsa": ayanamsa,
                           "ascendant": A.fmt_lon(kpc["ascendant"]), "lagna_note": kpc["lagna_note"],
                           "cusps": kpc["cusp_rows"], "planets": kpc["planets"], "significators": sig["planets"],
                           "house_significators": sig["houses"], "ruling_planets": rp}
    if event or favourable_houses:
        j = K.judge_event(kpc, event, favourable_houses, denial_houses, key_cusp)
        out["judgement"] = j
        rps = set(rp["counts"])
        out["fruitful_and_ruling"] = [x["planet"] for x in j["fruitful_significators"] if x["planet"] in rps]
        if timing_days > 0:
            targets = out["fruitful_and_ruling"] or [x["planet"] for x in j["fruitful_significators"][:3]]
            out["timing_windows"] = K.transit_windows(moment, targets, timing_days, ayanamsa)
            out["timing_targets"] = targets
            out["timing_rule"] = "Moon's star lord and Sun's star lord both among the target planets (days from the Moon, months from the Sun)."
    return out


# ======================================================================================================== timing
@tool
def prashna_timing(moment: Moment, question_type: str = "general", significator: Optional[str] = None, reference: str = "udaya",
                   arudha_sign: Optional[str] = None, relation: Optional[str] = None, orb_rule: str = "half_sum") -> dict[str, Any]:
    """When? Degree method between Lagnesha and Karyesha (days/weeks/months by Lagna mode), Krishneeya counts, and the Moon/Sun/Jupiter transit rule."""
    ch = _chart(moment)
    ref, label = J.reference_sign(ch, reference, _arudha_idx(arudha_sign), relation)
    qt = Q.resolve_qtype(question_type)
    karya = Q.QTYPES[qt]["houses"][0]
    L = D.SIGN_LORDS[ref]
    Kp = _planet(significator) if significator else D.SIGN_LORDS[(ref + karya - 1) % 12]
    out = {"moment": moment.summary(), "reference": label, "lagnesha": L, "karyesha_or_significator": Kp,
           "transit_rule": TM.transit_rule()}
    if L != Kp:
        out["degree_method"] = TM.degree_timing(ch, L, Kp, ref, orb_rule)
    else:
        out["degree_method"] = {"note": "Lagnesha and Karyesha are the same planet; use the Moon's applying link instead."}
        mr = T.moon_relations(ch, orb_rule)
        if mr["applying"]:
            out["degree_method_with_moon"] = TM.degree_timing(ch, "Moon", mr["applying"][0]["planet"], ref, orb_rule)
    out["krishneeya"] = TM.krishneeya(ch, Kp, ref)
    return out


@tool
def moon_ingress(moment: Moment, sign: str, count: int = 3, horizon_days: int = 90) -> dict[str, Any]:
    """Dates when the Moon next enters (and leaves) a sign: e.g. the navamsa sign of the 7th lord for marriage timing. Local times."""
    s = _sign(sign)
    return {"sign": D.SIGN_NAMES[s], "from": moment.summary()["datetime_local"], "ingresses": TM.moon_ingress_dates(moment, s, max(1, min(count, 12)), horizon_days)}


# ======================================================================================================== one call
@tool
def full_prashna_report(moment: Moment, question_type: str = "general", number_1_to_108: Optional[int] = None,
                        cowries: Optional[int] = None, direction: Optional[str] = None, touched_part: Optional[str] = None,
                        first_letter: Optional[str] = None, relation: Optional[str] = None, querist_gender: Optional[str] = None,
                        kp_number: Optional[int] = None, kp_event: Optional[str] = None, orb_rule: str = "half_sum",
                        observed_omens: Optional[list[str]] = None, nostril: Optional[str] = None) -> dict[str, Any]:
    """One call for a live question: chart + panchanga, radicality, Arudha/Chatra (if a device is given), the judgement
    for `question_type`, Tajika yogas, timing, optional KP horary (`kp_number`, `kp_event`), omens and breath. Chooses the Arudha as
    reference if it is stronger than the Udaya; otherwise the Udaya. Returns a compact summary plus every section."""
    ch = _chart(moment)
    qt = Q.resolve_qtype(question_type)
    rep: dict[str, Any] = {"moment": moment.summary(), "question_type": qt}
    rep["lagna"] = A.chart_to_dict(ch)["lagna"]
    rep["panchanga"] = A.panchanga(ch)
    rep["radicality"] = check_radicality(moment)
    arudha_idx: Optional[int] = None
    if any(x is not None for x in (number_1_to_108, cowries, direction, touched_part, first_letter)):
        ar = get_arudha(number=number_1_to_108, cowries=cowries, direction=direction, touched_part=touched_part,
                   first_letter=first_letter, moment=moment)
        if ar is not None:
            rep["arudha"] = ar
            arudha_idx = ar.get("arudha_sign_index")
    reference = "udaya"
    if arudha_idx is not None:
        use = rep["arudha"]["six_rasis"].get("stronger_reference", {}).get("use", "Udaya Lagna")
        reference = "arudha" if use == "Arudha" else "udaya"
    rep["reference_used"] = reference
    res = J.analyze(ch, qt, reference, arudha_idx, relation, orb_rule, None, querist_gender)
    rep["judgement"] = res
    rep["summary"] = {"lean": res["lean"], "score": res["score"], "percentile": res.get("percentile"), "reference": res["reference"],
                      "tajika_formed": [y["yoga"] for y in res["tajika"]["formed_yogas"]],
                      "top_factors": [f"{e['factor']} ({e['weight']:+})" for e in res["evidence"][:6]]}
    # timing
    ref_sign = J.reference_sign(ch, reference, arudha_idx, relation)[0]
    karya = Q.QTYPES[qt]["houses"][0]
    L, Kp = D.SIGN_LORDS[ref_sign], D.SIGN_LORDS[(ref_sign + karya - 1) % 12]
    tm: dict[str, Any] = {"krishneeya": TM.krishneeya(ch, Kp, ref_sign), "transit_rule": TM.transit_rule()}
    if L != Kp:
        tm["degree_method"] = TM.degree_timing(ch, L, Kp, ref_sign, orb_rule)
    rep["timing"] = tm
    pt_topic = _PT_TOPIC.get(qt, "general")
    pt = PT.evaluate(ch, pt_topic, None, orb_rule, ref_sign)
    rep["prasna_tantra"] = {"topic": pt_topic, "fired": [{"ref": f["ref"], "detail": f["detail"], "effect": f["effect"]}
                                                          for f in pt["fired"] if "error" not in f],
                            "success_fraction": pt["success_fraction"], "avasthas": pt["avasthas_of_lagnesha_and_karyesha"]}
    if qt == "marriage":
        h = res["handler_results"].get("marriage", {}).get("timing_hint")
        if h:
            idx = D.SIGN_NAMES.index(h["its_navamsa_sign"])
            rep["timing"]["moon_ingress_7th_lord_navamsa"] = TM.moon_ingress_dates(moment, idx, 3, 60)
    if kp_number is not None:
        kpc = K.kp_chart(moment, kp_number)
        kp_out: dict[str, Any] = {"number": K.division_row(kp_number), "ascendant": A.fmt_lon(kpc["ascendant"]),
                                  "ruling_planets": K.ruling_planets(kpc["chart"])}
        ev = kp_event or {"marriage": "marriage", "job": "job", "promotion": "promotion", "business": "business", "education": "education",
                          "exam": "education", "foreign": "foreign_travel", "property": "property_purchase", "vehicle": "vehicle", "loan": "loan",
                          "litigation": "litigation", "victory": "election", "lost_article": "lost_article", "speculation": "speculation",
                          "progeny": "childbirth", "health": "recovery"}.get(qt)
        if ev:
            kp_out["judgement"] = K.judge_event(kpc, ev)
        rep["kp"] = kp_out
    if observed_omens:
        rep["omens"] = read_omens(observed_omens)
    if nostril:
        rep["breath"] = swarodaya_reading(nostril)
    rep["remedies_hint"] = "Use get_remedies(planet) for the weak significators; remedies are traditional and never replace professional advice."
    rep["caveat"] = ("Rule-based traditional indications, not certainties. Weights are an ordering heuristic. Do not pronounce on death; "
                     "see get_ethics_guidelines and get_limitations.")
    return rep
