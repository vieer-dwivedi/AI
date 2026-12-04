"""Tool logic for the Upapada MCP (no MCP dependency, so it is directly unit-testable)."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

import up_analysis as AN
import up_astro as A
import up_core as c
import up_dasa as D
import up_knowledge as K
import up_tables as T
import up_timing as TM

UpapadaError = c.UpapadaError


def _ov(state: A.ChartState, sign: int) -> Optional[str]:
    o = state.colord_override or {}
    return o.get(c.SIGNS_EN[sign]) or o.get(c.SIGNS_SA[sign])


def _header(state: A.ChartState, ch: c.Chart) -> dict[str, Any]:
    h = {
        "input": state.summary(),
        "conventions": {"lordship": state.lordship, "exceptions": state.exceptions, "karaka_scheme": state.karaka_scheme,
                        "colord_override": state.colord_override, "zodiac": "sidereal" if not state.is_manual else "as supplied"},
        "lagna": c.SIGNS_EN[ch.lagna],
    }
    if not state.is_manual:
        h["ephemeris"] = ch.meta.get("ephemeris")
        h["ayanamsa_value_deg"] = ch.meta.get("ayanamsa_value_deg")
    return h


def _chart(state: A.ChartState) -> c.Chart:
    return A.build_chart(state)


# ------------------------------------------------------------------ chart tools
def get_chart(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    return {**_header(state, ch), **A.describe_chart(ch)}


def calculate_upapada(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    ul = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 12)))
    ul["name"] = c.ARUDHA_NAMES[12]
    steps = [
        f"Lagna: {c.SIGNS_EN[ch.lagna]}; 12th house: {ul['house_sign']['name']}.",
        *ul["lord_selection"],
        f"Lord {ul['lord']} is in {ul['lord_sign']['name']}: house {ul['lord_house_from_house']} counted from the 12th (count n = {ul['count_to_lord']}).",
        f"Counting {ul['count_to_lord']} again from {ul['lord_sign']['name']} gives the raw pada {ul['raw_pada']['name']}.",
        (f"Exception applied ({ul['exception_applied']}): take the 10th from it." if ul["exception_applied"] else "No exception needed."),
        f"Upapada Lagna = {ul['pada']['name']} (house {ul['pada_house_from_lagna']} from lagna).",
    ]
    ul2 = c.sign_at(ul["pada_index"], 2)
    return {**_header(state, ch), "upapada": ul, "steps": steps,
            "second_from_ul": c.sgd(ul2), "seventh_from_ul": c.sgd(c.sign_at(ul["pada_index"], 7)), "eighth_from_ul": c.sgd(c.sign_at(ul["pada_index"], 8))}


def all_arudha_padas(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    rows = []
    for r in c.all_padas(ch, state.lordship, state.exceptions):
        rows.append({"label": r["label"], "name": r["name"], "house_sign": r["house_sign"]["name"], "lord": r["lord"], "lord_in": r["lord_sign"]["name"],
                     "exception": r["exception_applied"], "pada": r["pada"]["name"], "pada_house_from_lagna": r["pada_house_from_lagna"]})
    return {**_header(state, ch), "padas": rows}


def analyze_upapada(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    res = AN.analyze(ch, state.lordship, state.exceptions, state.karaka_scheme, state.colord_override)
    return {**_header(state, ch), **res}


def upapada_house_map(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    ul = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 12)))["pada_index"]
    return {**_header(state, ch), "upapada": c.sgd(ul), "houses_from_ul": AN.house_map_from_ul(ch, ul, state.lordship, state.colord_override)}


def argala_on_upapada(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    ul = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 12)))["pada_index"]
    return {**_header(state, ch), "upapada": c.sgd(ul), "argala_on_UL": c.argala_on(ch, ul), "argala_on_2nd_from_UL": c.argala_on(ch, c.sign_at(ul, 2)),
            "reference": "Jaimini Upadesa Sutras 1.1.5-10; BPHS ch. 31"}


def _ul_dk(state: A.ChartState, ch: c.Chart) -> tuple[int, str]:
    ul = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 12)))["pada_index"]
    dk = next(k for k in c.chara_karakas(ch, state.karaka_scheme) if k["karaka"] == "Darakaraka")["planet"]
    return ul, dk


def marriage_activation_signs(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    ul, dk = _ul_dk(state, ch)
    a7 = c.bhava_pada(ch, 7, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 7)))["pada_index"]
    t = TM.activation_targets(ch, ul, state.lordship, c.navamsa_chart(ch), dk, state.colord_override, a7)
    return {**_header(state, ch), "upapada": c.sgd(ul), "darakaraka": dk,
            "activation_signs": {c.SIGNS_EN[int(k)]: v for k, v in t.items()},
            "use": "Match these against the running Chara/Narayana dasa sign (Dasha MCP) and against Jupiter/Saturn transits (upapada_timing)."}


def upapada_timing(state: A.ChartState, start: date, end: date, max_rows: int = 60) -> dict[str, Any]:
    if state.is_manual:
        ch = _chart(state)
        ay, nd = state.ayanamsa, state.node
    else:
        ch = _chart(state)
        ay, nd = state.ayanamsa, state.node
    ul, dk = _ul_dk(state, ch)
    a7 = c.bhava_pada(ch, 7, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 7)))["pada_index"]
    res = TM.transit_windows(ch, ul, state.lordship, start, end, ay, nd, c.navamsa_chart(ch), dk, state.colord_override, max_rows, a7)
    return {**_header(state, ch), "upapada": c.sgd(ul), **res}


def navamsa_upapada(state: A.ChartState) -> dict[str, Any]:
    ch = _chart(state)
    nav = c.navamsa_chart(ch)
    ul = c.bhava_pada(nav, 12, state.lordship, state.exceptions)
    a1 = c.bhava_pada(nav, 1, state.lordship, state.exceptions)
    a7 = c.bhava_pada(nav, 7, state.lordship, state.exceptions)
    return {**_header(state, ch), "navamsa_lagna": c.SIGNS_EN[nav.lagna],
            "navamsa_planets": {p: c.SIGNS_EN[nav.sign_of(p)] for p in c.PLANETS},
            "navamsa_upapada": {"sign": ul["pada"]["name"], "lord": ul["lord"], "lord_selection": ul["lord_selection"], "house_from_navamsa_lagna": ul["pada_house_from_lagna"]},
            "navamsa_arudha_lagna": a1["pada"]["name"], "navamsa_darapada": a7["pada"]["name"],
            "rasi_upapada": c.SIGNS_EN[c.bhava_pada(ch, 12, state.lordship, state.exceptions)["pada_index"]],
            "note": "Refinement only; classical rules are stated for the rasi chart."}


def birth_time_sensitivity(state: A.ChartState, window_minutes: int = 40, step_minutes: int = 1) -> dict[str, Any]:
    return {"input": state.summary(), **TM.birth_time_sensitivity(state, window_minutes, step_minutes)}


def compare_upapadas(a: A.ChartState, b: A.ChartState) -> dict[str, Any]:
    """Light synastry between two charts through UL/AL/lagna. Heuristic (tier: popular/derived) - not a classical rule set."""
    ca, cb = _chart(a), _chart(b)
    info = {}
    for tag, st, ch in (("A", a, ca), ("B", b, cb)):
        ul = c.bhava_pada(ch, 12, st.lordship, st.exceptions, _ov(st, c.sign_at(ch.lagna, 12)))["pada_index"]
        al = c.bhava_pada(ch, 1, st.lordship, st.exceptions, _ov(st, ch.lagna))["pada_index"]
        a7 = c.bhava_pada(ch, 7, st.lordship, st.exceptions, _ov(st, c.sign_at(ch.lagna, 7)))["pada_index"]
        info[tag] = {"name": st.name, "lagna": ch.lagna, "UL": ul, "AL": al, "A7": a7, "moon": ch.sign_of("Moon")}
    A_, B_ = info["A"], info["B"]
    pairs = {
        "UL(A) vs lagna(B)": (A_["UL"], B_["lagna"]),
        "UL(B) vs lagna(A)": (B_["UL"], A_["lagna"]),
        "UL(A) vs UL(B)": (A_["UL"], B_["UL"]),
        "AL(A) vs AL(B)": (A_["AL"], B_["AL"]),
        "Moon(A) vs Moon(B)": (A_["moon"], B_["moon"]),
    }
    rel = {}
    for k, (x, y) in pairs.items():
        pr = c.pair_relation(x, y)
        rel[k] = {"first": c.SIGNS_EN[x], "second": c.SIGNS_EN[y], "axis": pr["axis"], "class": pr["class"], "second_from_first": pr["house_of_b_from_a"]}
    return {"charts": {k: {"name": v["name"], "lagna": c.SIGNS_EN[v["lagna"]], "UL": c.SIGNS_EN[v["UL"]], "AL": c.SIGNS_EN[v["AL"]], "A7": c.SIGNS_EN[v["A7"]]} for k, v in info.items()},
            "relations": rel,
            "caution": "Heuristic compatibility lens (tier: derived/popular). 6/8 and 2/12 axes are conventionally the friction axes; kendra/trine/3-11 the supportive ones. "
                       "Classical texts do not give a UL-synastry procedure; use with the full analysis of each chart."}


# ------------------------------------------------------------------ chart-free tools
def upapada_from_signs(lagna: Any, twelfth_lord_sign: Any, exceptions: str = "classical") -> dict[str, Any]:
    lg, ls = c.sign_index(lagna), c.sign_index(twelfth_lord_sign)
    h12 = c.sign_at(lg, 12)
    a = c.arudha_sign(h12, ls, exceptions)
    return {"lagna": c.SIGNS_EN[lg], "twelfth_house": c.SIGNS_EN[h12], "twelfth_lord_in": c.SIGNS_EN[ls],
            "twelfth_lord_house_from_lagna": c.house_from(ls, lg), "count_to_lord": a["count_to_lord"],
            "raw_pada": c.SIGNS_EN[a["raw_pada"]], "exception": a["exception"], "upapada": c.SIGNS_EN[a["pada"]],
            "upapada_house_from_lagna": c.house_from(a["pada"], lg),
            "note": "You supply the sign of the 12th lord. For Sagittarius/Pisces lagna decide the Scorpio/Aquarius co-lord yourself (see topic dual_lordship)."}


def ul_in_house_from_lagna(house: int) -> dict[str, Any]:
    if house not in T.UL_HOUSE_FROM_LAGNA:
        raise UpapadaError("house must be 1-12")
    v = T.UL_HOUSE_FROM_LAGNA[house]
    lords_in = [h for h, u in T.UL_FROM_12TH_LORD_HOUSE.items() if u == house]
    return {"house": house, "possible_with_exception_rule": v["possible"], "tier": v.get("tier", "computational"), "text": v["text"],
            "occurs_when_12th_lord_is_in_houses": lords_in}


def explain_ul_sign(sign: Any) -> dict[str, Any]:
    s = c.sign_index(sign)
    return {"sign": c.sgd(s), "tier": "derived", "texture": T.UL_SIGN[s], "modality": c.modality(s), "lord": c.CLASSICAL_LORD[s],
            "co_lord": (c.CO_LORD[s][1] if s in c.CO_LORD and c.CO_LORD[s][0] == c.CLASSICAL_LORD[s] else None),
            "aspected_by_signs": [c.SIGNS_EN[x] for x in c.signs_aspecting(s)],
            "caution": "Derived from sign nature; read with planets in/aspecting the UL and the UL lord."}


def explain_planet_in_ul(planet: str) -> dict[str, Any]:
    p = c.planet_name(planet)
    return {"planet": p, **T.PLANET_IN_UL[p]}


def explain_planet_in_ul2(planet: str) -> dict[str, Any]:
    p = c.planet_name(planet)
    return {"planet": p, **T.PLANET_IN_UL2[p]}


def explain_ul_lord_placement(house_from_ul: int) -> dict[str, Any]:
    if house_from_ul not in T.UL_LORD_FROM_UL:
        raise UpapadaError("house_from_ul must be 1-12")
    tier, text = T.UL_LORD_FROM_UL[house_from_ul]
    return {"house_from_ul": house_from_ul, "tier": tier, "text": text}


def explain_ul_al_relation(ul_house_from_al: int) -> dict[str, Any]:
    if not 1 <= ul_house_from_al <= 12:
        raise UpapadaError("ul_house_from_al must be 1-12")
    ax = {1: "1/1", 2: "2/12", 3: "3/11", 4: "4/10", 5: "5/9", 6: "6/8", 7: "1/7", 8: "6/8", 9: "5/9", 10: "4/10", 11: "3/11", 12: "2/12"}[ul_house_from_al]
    tier, contested, text = T.UL_AL_AXIS[ax]
    return {"ul_house_from_al": ul_house_from_al, "axis": ax, "tier": tier, "contested": contested, "text": text}


def sutra_catalogue() -> dict[str, Any]:
    return {"sutras": T.SUTRAS, "warning": "Paraphrases. Numbering confidence is stated per entry; translations (Rath vs Rao vs Sastri) conflict in places."}


def bphs_chapter30() -> dict[str, Any]:
    return {"verses": T.BPHS_CH30, "warning": "Summaries; sloka numbers follow secondary sources of Santhanam's translation - verify before quoting."}


def glossary(term: Optional[str] = None) -> dict[str, Any]:
    if term:
        t = term.strip().lower()
        hits = {k: v for k, v in T.GLOSSARY.items() if t in k.lower()}
        if not hits:
            raise UpapadaError(f"No glossary entry matching '{term}'")
        return {"entries": hits}
    return {"entries": T.GLOSSARY}


def list_sources() -> dict[str, Any]:
    return {"sources": T.SOURCES, "tiers": {"classical": "stated in BPHS/Jaimini", "tradition": "taught by PVR/Rath/KN Rao",
                                              "derived": "follows from rules/bhava logic", "popular": "contemporary heuristic, low confidence",
                                              "computational": "established by this engine's arithmetic"}}


def list_conventions() -> dict[str, Any]:
    return {"lordship": {"stronger_colord": "Scorpio: stronger of Mars/Ketu; Aquarius: stronger of Saturn/Rahu (Jaimini/PVR/Rath)", "classical": "Mars rules Scorpio, Saturn rules Aquarius"},
            "exceptions": {"classical": "apply the 1st/7th arudha exception (BPHS, Jaimini, PVR, Rath)", "none": "ignore it (K.N. Rao school, as reported)"},
            "node": {"mean": "mean Rahu/Ketu (default)", "true": "true node"},
            "ayanamsa": list(A.AYANAMSA), "karaka_scheme": {"7": "7 chara karakas", "8": "8 with Rahu"}}


def list_topics(category: Optional[str] = None) -> dict[str, Any]:
    rows = [{"id": t["id"], "title": t["title"], "category": t["category"], "tier": t["tier"], "summary": t["summary"]}
            for t in K.TOPICS.values() if not category or t["category"] == category.lower()]
    if not rows:
        raise UpapadaError(f"No topics in category '{category}'. Categories: {sorted({t['category'] for t in K.TOPICS.values()})}")
    return {"count": len(rows), "categories": sorted({t["category"] for t in K.TOPICS.values()}), "topics": rows}


def get_topic(topic_id: str) -> dict[str, Any]:
    t = K.TOPICS.get(topic_id.strip().lower())
    if not t:
        near = [r["id"] for r in K.search(topic_id, 5)]
        raise UpapadaError(f"Unknown topic '{topic_id}'. Closest: {near or 'none'}. Use list_topics.")
    return t


def search_knowledge(query: str, limit: int = 8) -> dict[str, Any]:
    if not query.strip():
        raise UpapadaError("query is empty")
    res = K.search(query, max(1, min(limit, 25)))
    return {"query": query, "count": len(res), "results": res}


def alternate_upapadas(state: A.ChartState) -> dict[str, Any]:
    """UL counted from the lagna (classical), the Moon (Chandra arudha 12th) and the Sun (Surya arudha 12th)."""
    ch = _chart(state)
    out = {}
    for label, base in (("lagna", ch.lagna), ("moon", ch.sign_of("Moon")), ("sun", ch.sign_of("Sun"))):
        twelfth = c.sign_at(base, 12)
        r = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, twelfth), base=base)
        out[label] = {"base_sign": c.SIGNS_EN[base], "twelfth_from_base": r["house_sign"]["name"], "lord": r["lord"], "lord_selection": r["lord_selection"],
                      "exception": r["exception_applied"], "upapada": r["pada"]["name"], "house_from_lagna": r["pada_house_from_lagna"]}
    return {**_header(state, ch), "upapadas": out,
            "note": "The lagna-based UL is the classical one. Chandra/Surya versions are extensions used by some practitioners (PyJHora/Jagannatha Hora list the Chandra and Surya arudhas)."}


def chara_dasha(state: A.ChartState, exaltation_adjustment: bool = True, cycles: int = 2, with_antardashas: bool = True) -> dict[str, Any]:
    """Jaimini Chara dasa (K.N. Rao convention). Dates need birth data; a manual chart gets offsets in years from birth only."""
    ch = _chart(state)
    birth = None if state.is_manual else state.utc_datetime()
    res = D.chara_dasha(ch, birth, state.lordship, state.colord_override, exaltation_adjustment, cycles, with_antardashas)
    return {**_header(state, ch), **res}


def chara_marriage_windows(state: A.ChartState, start: date, end: date, min_antardasha_score: int = 2, exaltation_adjustment: bool = True,
                           cycles: int = 2, max_rows: int = 40) -> dict[str, Any]:
    """Chara antardashas in [start, end] connected to the K.N. Rao marriage points (DK, DKN, A7, UL, 7th lord, 7th from navamsa lagna)."""
    if state.is_manual:
        raise UpapadaError("chara_marriage_windows needs birth data (dates), not a manual chart. Use chara_dasha for offsets.")
    from datetime import datetime, timezone as _tz
    ch = _chart(state)
    ul = c.bhava_pada(ch, 12, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 12)))["pada_index"]
    a7 = c.bhava_pada(ch, 7, state.lordship, state.exceptions, _ov(state, c.sign_at(ch.lagna, 7)))["pada_index"]
    dk = next(k for k in c.chara_karakas(ch, state.karaka_scheme) if k["karaka"] == "Darakaraka")["planet"]
    res = D.marriage_windows(ch, ul, a7, dk, state.utc_datetime(), datetime(start.year, start.month, start.day, tzinfo=_tz.utc),
                             datetime(end.year, end.month, end.day, tzinfo=_tz.utc), state.lordship, state.colord_override, exaltation_adjustment,
                             cycles, min_antardasha_score, max_rows)
    return {**_header(state, ch), "upapada": c.sgd(ul), "darapada": c.sgd(a7), "darakaraka": dk, **res}
