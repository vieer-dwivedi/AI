"""Bhrigu Nandi Nadi (BNN) MCP server. Facts and stated rules only, with source tiers; no verdicts, no longevity.

Run as a script (NOT `python -m`), so the folder name `mcp` does not shadow the MCP SDK:

    python mcp/bnn/main.py --http     # http://127.0.0.1:8004/mcp
    python mcp/bnn/main.py            # stdio
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import bnn_astro as A
import bnn_chart as C
import bnn_data as D
import bnn_events as E
import bnn_rules as R
import bnn_timing as G
import bnn_transit as T
from bnn_chart import ChartInput

mcp = FastMCP("bnn")

WEIGHTS_HELP = "Relation weights: rao_percent (default 100/75/50/25/15), check_order (2/12/7 first), equal, kumar_directional (S15)."
FRIEND_HELP = "Friend/enemy table: nadi_saptarishis (default) or parashari_natural."
RANGE_HELP = "Range: start/end as YYYY-MM-DD, or from_age/to_age in years."


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        try:
            res = fn(*a, **k)
        except (ValueError, KeyError, NotImplementedError) as exc:
            raise ValueError(str(exc)) from exc
        if isinstance(res, dict):
            bound = sig.bind(*a, **k)
            bound.apply_defaults()
            prov = {"tool": fn.__name__, "engine_version": D.ENGINE_VERSION, "disclaimer": D.DISCLAIMER}
            ch = bound.arguments.get("chart")
            if ch is not None and "provenance_chart" not in res:
                prov["chart_source"] = "birth data" if ch.birth else "manual positions"
            res.setdefault("provenance", prov)
        return res
    return mcp.tool()(wrapper)


def _opt(weights="rao_percent", friendship="nadi_saptarishis", node_dignity="none", use_parivartana=False, node_aspects="uniform") -> R.Opt:
    return R.Opt(weights, friendship, node_dignity, use_parivartana, node_aspects).validate()


def _chart(c: ChartInput) -> C.Chart:
    return C.build(c)


def _meta(ch: C.Chart) -> dict:
    m = {k: v for k, v in ch.meta.items() if k != "has_degrees"}
    m["chart_fingerprint"] = ch.fingerprint()
    m["source"] = ch.source
    m["gender"] = ch.gender
    return m


def _range(ch, start, end, from_age, to_age, df=0.0, dt=90.0):
    return T.resolve_range(ch, start, end, from_age, to_age, df, dt)


# ================================================================= reference (no birth data)
@tool
def bnn_overview() -> dict[str, Any]:
    """What Bhrigu Nandi Nadi is, how this server models it, the evidence tiers, and what it does NOT do. Read first."""
    return {
        "system": "Bhrigu Nandi Nadi (BNN): a planet-to-planet, karaka-based, transit-timed system. Lagna is not primary; Jupiter (male) / Venus (female) stand for the native; "
                  "Saturn is the karma karaka; houses are counted from the planet studied; timing is by transit of Jupiter, Saturn, Rahu, Ketu (Mars to some extent). Principal modern text: R.G. Rao, Jyotish Bhrigu Nandi Nadi.",
        "method_in_one_line": "karaka -> five factors (sign, sign lord, same-sign planets, planets in 7th/12th/2nd, Jupiter's transit) -> relation hierarchy -> friend/enemy kartari -> exchange and node axis -> transit windows",
        "evidence_tiers": {"A": "R.G. Rao primary text", "B": "Saptarishis / Subramanya lineage notes", "C": "commercial or practitioner pages, unchecked", "D": "general Jyotisha filler, labelled"},
        "sources": D.SOURCES, "school_differences": D.SCHOOL_DIFFERENCES,
        "not_done": ["no Vimshottari or any dasha (use the dasha / DBA servers)", "no longevity or death dates", "no verdicts, probabilities or remedies",
                     "no Lagna-based reading", "Saptarishi/Chandra Kala/other Nadi retrieval systems are different systems and are not modelled"],
        "input": "Every chart tool takes `chart`: birth data (birth, timezone or utc_offset_hours, gender) OR manual sign positions (positions, gender).",
        "tool_groups": {
            "reference": ["bnn_overview", "bnn_reading_method", "bnn_list_rules", "bnn_explain_rule", "bnn_karakatwas", "bnn_relationship_hierarchy",
                          "bnn_friendship_table", "bnn_sign_reference", "bnn_glossary", "bnn_school_differences", "bnn_list_events"],
            "chart": ["bnn_build_chart", "bnn_planet_relations", "bnn_read_planet", "bnn_read_relation", "bnn_sequence", "bnn_rahu_ketu_axis",
                      "bnn_parivartana", "bnn_movement", "bnn_conjunction_themes", "bnn_sign_sensitivity", "bnn_bhrigu_bindu"],
            "events": ["bnn_marriage", "bnn_children", "bnn_career", "bnn_education", "bnn_siblings", "bnn_parents", "bnn_pilgrimage", "bnn_wealth_property", "bnn_body_signatures", "bnn_full_report"],
            "timing": ["bnn_transit_snapshot", "bnn_transit_contacts", "bnn_slow_rounds", "bnn_double_transit", "bnn_bandhana", "bnn_event_windows", "bnn_progression",
                       "bnn_retrograde_episodes", "bnn_exchange_triggers"],
        },
        "disclaimer": D.DISCLAIMER,
    }


@tool
def bnn_reading_method() -> dict[str, Any]:
    """The step-by-step procedure an agent should follow, with the tool to call at each step."""
    return {"steps": [
        {"n": 1, "do": "Fix the question and the karaka (relation -> planet).", "tool": "bnn_karakatwas / bnn_read_relation"},
        {"n": 2, "do": "Build the chart (sign-level). Check fragile planets near sign edges.", "tool": "bnn_build_chart, bnn_sign_sensitivity"},
        {"n": 3, "do": "Rao's five factors for the karaka: sign, sign lord, same-sign planets, 7th and 12th (and 2nd), Jupiter's transit.", "tool": "bnn_read_planet"},
        {"n": 4, "do": "Relation hierarchy for every planet pair around the karaka (same sign, trines, 7th, 3-11, 2-12).", "tool": "bnn_planet_relations"},
        {"n": 5, "do": "Friend/enemy: kartari on 2nd and 12th, 7th as maraka, need for one friend in 2/12/7/5/9.", "tool": "bnn_read_planet (kartari)"},
        {"n": 6, "do": "Exchanges, node-axis separation, direction of motion (retro, toward Ketu).", "tool": "bnn_parivartana, bnn_rahu_ketu_axis, bnn_movement"},
        {"n": 7, "do": "Event module for the area.", "tool": "bnn_marriage / bnn_children / bnn_career / bnn_education / bnn_siblings / bnn_parents / bnn_pilgrimage / bnn_wealth_property"},
        {"n": 8, "do": "Timing: Jupiter/Saturn/Rahu/Ketu windows over the karaka; double transit; Bhrigu Bindu.", "tool": "bnn_event_windows, bnn_transit_contacts, bnn_double_transit, bnn_bhrigu_bindu"},
        {"n": 9, "do": "Report facts with rule ids and tiers, list conflicts between schools, state what is not known. Do not give verdicts or death dates.", "tool": "-"},
    ], "report_style": "Say which rule fired, its source and tier; if the result depends on a school option, say so; never present a window as a forecast.",
        "common_errors": ["counting houses from Lagna instead of the karaka", "stopping after one rule", "treating percentages as arithmetic", "using Vimshottari with BNN"]}


@tool
def bnn_list_rules(topic: Optional[str] = None, tier: Optional[str] = None) -> dict[str, Any]:
    """The rule register: id, topic, paraphrased rule, source, tier, and the tool that implements it. Filter by topic (foundation, kartari,
    direction, nodes, parivartana, sequence, timing, marriage, children, career, education, parents, bandhana, scope) or tier (A-D)."""
    rows = []
    for rid, tp, text, src, impl in D.RULES:
        if topic and tp != topic:
            continue
        t = D.SOURCES[src]["tier"]
        if tier and t != tier.upper():
            continue
        rows.append({"id": rid, "topic": tp, "rule": text, "source": src, "tier": t, "implemented_by": impl})
    return {"count": len(rows), "rules": rows, "topics": sorted({r[1] for r in D.RULES})}


@tool
def bnn_explain_rule(rule_id: str) -> dict[str, Any]:
    """One rule with its source record (title, URL, note, tier)."""
    for rid, tp, text, src, impl in D.RULES:
        if rid.upper() == rule_id.strip().upper():
            return {"id": rid, "topic": tp, "rule": text, "source": {"id": src, **D.SOURCES[src]}, "implemented_by": impl}
    raise ValueError("unknown rule id %r" % rule_id)


@tool
def bnn_karakatwas(planet: Optional[str] = None, relation: Optional[str] = None, gender: Optional[str] = None) -> dict[str, Any]:
    """Karakatwas. With `planet`: relations, body, work fields, things, qualities. With `relation` (father, mother, wife, husband, children, profession,
    education, elder_brother, younger_sister, landed_property, vehicles, ...): the karaka planet(s), source and note. Neither: the full table."""
    if planet:
        p = D.norm_planet(planet)
        return {"planet": p, "themes": D.PLANET_THEMES[p] if p in D.PLANET_THEMES else None,
                "relations": [{"relation": r[0], "source": r[2], "tier": D.SOURCES[r[2]]["tier"], "note": r[3]} for r in D.RELATION_KARAKAS if r[1] == p]}
    if relation:
        rows = D.karakas_for(relation, gender)
        return {"relation": relation, "karakas": [{"relation": r[0], "planet": r[1], "source": r[2], "tier": D.SOURCES[r[2]]["tier"], "note": r[3]} for r in rows]}
    return {"relations": [{"relation": r[0], "planet": r[1], "source": r[2], "tier": D.SOURCES[r[2]]["tier"], "note": r[3]} for r in D.RELATION_KARAKAS],
            "planet_themes": D.PLANET_THEMES}


@tool
def bnn_relationship_hierarchy() -> dict[str, Any]:
    """Position of planet B counted from planet A (1 = same sign) with class, role and the three weight profiles side by side."""
    return {"positions": [{"position": n, "class": D.POSITION_CLASS[n], "role": D.POSITION_ROLE[n],
                           "rao_percent": D.WEIGHT_PROFILES["rao_percent"][n], "check_order_rank": D.WEIGHT_PROFILES["check_order"][n],
                           "equal": D.WEIGHT_PROFILES["equal"][n]} for n in range(1, 13)],
            "reciprocal": "If B is the nth from A then A is the (14-n)th from B (5<->9, 2<->12, 3<->11, 7<->7).",
            "dead_positions": D.DEAD_POSITIONS, "rule_ids": ["BNN-F06", "BNN-F07", "BNN-F08"],
            "note": "The percent hierarchy is quoted from AstroIndus citing Rao/Subramanya; Subramanya's own wording gives only the order. Treat as directional weights (DIFF-1)."}


@tool
def bnn_friendship_table(school: str = "nadi_saptarishis") -> dict[str, Any]:
    """Friend/enemy table for a school (nadi_saptarishis or parashari_natural). Attitude is directional: A's view of B may differ from B's view of A."""
    if school not in D.FRIENDSHIP_SCHOOLS:
        raise ValueError("school must be one of %s" % D.FRIENDSHIP_SCHOOLS)
    return {"school": school, "table": {p: {"enemies": D.enemies_of(p, school), "friends": D.friends_of(p, school)} for p in D.PLANETS},
            "note": "Basic Rules: Jupiter has no enemies as the Jeeva, but the Moon can be taken as one." if school == "nadi_saptarishis" else "Parashari natural friendship; neutrals are the planets in neither list.",
            "source": "S2" if school == "nadi_saptarishis" else "D"}


@tool
def bnn_sign_reference() -> dict[str, Any]:
    """Signs with lord, element, modality; exaltation/debilitation/own signs; nakshatra lords; mean years per sign for slow planets."""
    return {"signs": [{"number": i + 1, "name": s, "lord": D.SIGN_LORD[i], "element": D.ELEMENT[i], "modality": D.MODALITY[i]} for i, s in enumerate(D.SIGNS)],
            "exaltation": {p: {"sign": D.SIGNS[v[0]], "degree": v[1], "debilitation_sign": D.SIGNS[(v[0] + 6) % 12]} for p, v in D.EXALT.items()},
            "own_signs": {p: [D.SIGNS[i] for i in v] for p, v in D.OWN.items()}, "node_dignity_schools": list(D.NODE_DIGNITY_SCHOOLS),
            "years_per_sign_mean": {p: round(v, 3) for p, v in D.YEARS_PER_SIGN.items()}, "nakshatras": [{"n": i + 1, "name": n, "lord": D.NAK_LORD[i]} for i, n in enumerate(D.NAKSHATRAS)]}


@tool
def bnn_glossary() -> dict[str, Any]:
    """Short definitions of BNN terms used by the tools."""
    return D.GLOSSARY


@tool
def bnn_school_differences() -> dict[str, Any]:
    """Where sources disagree and what the server does about each."""
    return {"differences": D.SCHOOL_DIFFERENCES}


@tool
def bnn_list_events() -> dict[str, Any]:
    """Event names accepted by bnn_event_windows and the signatures each uses (needs no birth data for the names)."""
    return {"events": E.EVENTS + ["any relation name from bnn_karakatwas", "any planet name"],
            "planet_factor": E.PLANET_MULT, "primary_positions": E.POS_PRIMARY}


# ================================================================= chart
@tool
def bnn_build_chart(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", node_dignity: str = "none") -> dict[str, Any]:
    """Normalised chart: sign, degree, retrograde, nakshatra, dignity, sign-lord attitude, plus input metadata (UTC used, ayanamsa, ephemeris, warnings).
    The Lagna appears only as reference when latitude and longitude are given."""
    ch = _chart(chart)
    o = _opt(weights, friendship, node_dignity)
    d = R.describe_chart(ch, o)
    d["meta"] = _meta(ch)
    d["has_degrees"] = ch.has_degrees
    d["options_used"] = o.as_dict()
    return d


@tool
def bnn_planet_relations(chart: ChartInput, planet: Optional[str] = None, weights: str = "rao_percent", friendship: str = "nadi_saptarishis",
                         use_parivartana: bool = False, node_aspects: str = "uniform") -> dict[str, Any]:
    """Relations by position. With `planet`: every other planet's position counted from it (class, weight, friend/enemy both ways).
    Without: the full position matrix and the linked pairs, strongest first. node_aspects = uniform (default) or no_seventh_for_nodes (Rahu/Ketu do not
    link by the 7th: BNN-N05, tier C)."""
    ch = _chart(chart)
    o = _opt(weights, friendship, use_parivartana=use_parivartana, node_aspects=node_aspects)
    w = R.working(ch, o)
    if planet:
        p = D.norm_planet(planet)
        return {"planet": p, "relations": R.relations(w, p, o), "options_used": o.as_dict(), "rule_ids": ["BNN-F06", "BNN-F07", "BNN-F08"]}
    return {"matrix_position_of_column_from_row": R.matrix(w, o), "linked_pairs": R.linked_pairs(w, o), "options_used": o.as_dict(),
            "rule_ids": ["BNN-F06", "BNN-F07", "BNN-F08"]}


@tool
def bnn_read_planet(chart: ChartInput, planet: str, on_date: Optional[str] = None, weights: str = "rao_percent", friendship: str = "nadi_saptarishis",
                    node_dignity: str = "none", use_parivartana: bool = False, node_aspects: str = "uniform") -> dict[str, Any]:
    """Rao's five-factor reading of one planet plus Basic Rules checks (kartari, 7th, friend support, exaltation/debilitation, exchange, node side).
    With birth data and `on_date` (default: skipped), transit Jupiter's position relative to the planet is added."""
    ch = _chart(chart)
    o = _opt(weights, friendship, node_dignity, use_parivartana, node_aspects)
    p = D.norm_planet(planet)
    js = None
    if on_date and ch.source == "birth":
        ctx = T.ctx_for(ch)
        js = ctx.sign("Jupiter", A.jd_ut(T.parse_when(on_date)))
    r = R.read_planet(ch, p, o, js)
    r["summary"] = R.summary_line(r)
    return r


@tool
def bnn_read_relation(chart: ChartInput, relation: str, weights: str = "rao_percent", friendship: str = "nadi_saptarishis",
                      use_parivartana: bool = False) -> dict[str, Any]:
    """Read the karaka(s) of a relation or matter: father, mother, wife/husband/spouse, children, sons, daughters, profession, education,
    elder_brother, younger_brother, elder_sister, younger_sister, maternal_uncle, livelihood_finance, vehicles, landed_property, ..."""
    ch = _chart(chart)
    return E.read_relation(ch, _opt(weights, friendship, use_parivartana=use_parivartana), relation)


@tool
def bnn_sequence(chart: ChartInput, planet: str = "Jupiter") -> dict[str, Any]:
    """Planets in zodiac order from `planet`: what it meets next (ahead) and what is in the sign behind. Used for siblings (Jupiter) and career phases (Saturn)."""
    ch = _chart(chart)
    return R.sequence(ch, D.norm_planet(planet))


@tool
def bnn_rahu_ketu_axis(chart: ChartInput, pairs: Optional[list[list[str]]] = None, orb_deg: float = 3.0) -> dict[str, Any]:
    """Which planets sit on each side of the Rahu-Ketu axis, lonely planet, all-on-one-side, separated karaka pairs; with degrees, the degree-school notes
    (within ~3 degrees of the nodes / Jupiter / axis midpoint)."""
    ch = _chart(chart)
    prs = [(D.norm_planet(a), D.norm_planet(b)) for a, b in pairs] if pairs else None
    return R.rk_axis(ch, prs, orb_deg)


@tool
def bnn_parivartana(chart: ChartInput) -> dict[str, Any]:
    """Exchanges of signs between planets (read as each in its own sign): dignity before and after the swap, companions before and after, closeness by degree,
    neecha bhanga flag, third planets joined to the pair; plus nakshatra-level exchanges when degrees are known (S15, tier C)."""
    ch = _chart(chart)
    out = {"exchanges": R.parivartana(ch), "rule_ids": ["BNN-P01", "BNN-P02", "BNN-P03"]}
    try:
        out["nakshatra_exchanges"] = R.nakshatra_exchange(ch)
    except ValueError as exc:
        out["nakshatra_exchanges"] = {"skipped": str(exc)}
    return out


@tool
def bnn_movement(chart: ChartInput) -> dict[str, Any]:
    """Direction of each planet (direct, retrograde, nodes retrograde) and which planets it is moving toward; planets approaching Ketu or Rahu."""
    ch = _chart(chart)
    return R.movement(ch)


@tool
def bnn_conjunction_themes(chart: ChartInput, min_weight: float = 15, planet: Optional[str] = None, weights: str = "rao_percent",
                           friendship: str = "nadi_saptarishis", node_aspects: str = "uniform") -> dict[str, Any]:
    """Linked planet pairs with weight, mutual attitudes, a documented note when one exists (source-tagged), and the composed karakatwas of the two planets."""
    ch = _chart(chart)
    o = _opt(weights, friendship, node_aspects=node_aspects)
    return {"pairs": R.pair_themes(ch, o, min_weight, [D.norm_planet(planet)] if planet else None), "options_used": o.as_dict(),
            "note": "Documented notes come from Rao's worked charts or lineage notes; 'composed_karakatwas' is the union of the two planets' themes, not a verdict."}


@tool
def bnn_sign_sensitivity(chart: ChartInput, minutes: float = 30.0) -> dict[str, Any]:
    """Birth-data only. Which planets change sign under other ayanamsas or a birth-time error of +/- `minutes` (BNN is sign-based)."""
    return G.sign_sensitivity(_chart(chart), None, minutes)


@tool
def bnn_bhrigu_bindu(chart: ChartInput, start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None, to_age: Optional[float] = None,
                     weights: str = "rao_percent") -> dict[str, Any]:
    """Bhrigu Bindu (Rahu-to-Moon midpoint): position, nakshatra, natal planets joined, and (birth data with a range) transit hits by Jupiter, Saturn, Rahu, Ketu.
    Needs degrees. RANGE: start/end YYYY-MM-DD or from_age/to_age."""
    ch = _chart(chart)
    j0 = j1 = None
    if ch.source == "birth" and (start or end or from_age is not None or to_age is not None):
        j0, j1 = _range(ch, start, end, from_age, to_age)
    return G.bhrigu_report(ch, _opt(weights), j0, j1)


# ================================================================= events
@tool
def bnn_marriage(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """Marriage findings from the three karaka readings (Rao, Basic Rules, AstroIndus sutra) with rule ids and tiers, and the transit signatures to time it. Needs gender."""
    return E.marriage(_chart(chart), _opt(weights, friendship, use_parivartana=use_parivartana))


@tool
def bnn_children(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """Children findings: Jupiter, its 5th, Sun (sons) and Venus (daughters) kartari, plus timing signatures."""
    return E.children(_chart(chart), _opt(weights, friendship, use_parivartana=use_parivartana))


@tool
def bnn_career(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """Career findings: Saturn reading, field hints from linked planets, career phases from the order in which Saturn meets planets, timing signatures."""
    return E.career(_chart(chart), _opt(weights, friendship, use_parivartana=use_parivartana))


@tool
def bnn_education(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """Education findings from Mercury and its 2nd/12th/same-sign planets, with timing signatures."""
    return E.education(_chart(chart), _opt(weights, friendship, use_parivartana=use_parivartana))


@tool
def bnn_siblings(chart: ChartInput) -> dict[str, Any]:
    """Siblings by Rao's Jupiter method: planets behind Jupiter (elder), planets Jupiter meets in its first round (younger), eldest flag. Heuristic counts are labelled."""
    return E.siblings(_chart(chart), _opt())


@tool
def bnn_parents(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis") -> dict[str, Any]:
    """Father (Sun) and mother (Moon): Moon from Sun, node-axis separation, kartari of each, timing signatures. No statement on length of life."""
    return E.parents(_chart(chart), _opt(weights, friendship))


@tool
def bnn_pilgrimage(chart: ChartInput) -> dict[str, Any]:
    """Rao's rule: Jupiter's transit over the sign of Ketu gives religious travel/pilgrimage. Returns Ketu's sign and the signatures."""
    return E.pilgrimage(_chart(chart), _opt())


@tool
def bnn_wealth_property(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis") -> dict[str, Any]:
    """Livelihood, vehicles (Venus), landed property (Mercury per Subramanya; Mars in Rao's charts): readings and kartari findings."""
    return E.wealth_property(_chart(chart), _opt(weights, friendship))


@tool
def bnn_body_signatures(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """Body areas by planet karakatwa, with the planets whose karakatwas are under strain by the Basic Rules (enemy kartari, enemy in the 7th, debilitated among enemies).
    Descriptive only: not a diagnosis, not medical advice."""
    return E.body_signatures(_chart(chart), _opt(weights, friendship, use_parivartana=use_parivartana))


@tool
def bnn_full_report(chart: ChartInput, weights: str = "rao_percent", friendship: str = "nadi_saptarishis", use_parivartana: bool = False) -> dict[str, Any]:
    """All natal modules in one call: chart, linked pairs, exchanges, node axis, movement, Bhrigu Bindu (if degrees), and each event module that the chart supports
    (marriage only with gender). Modules that cannot run report why."""
    ch = _chart(chart)
    o = _opt(weights, friendship, use_parivartana=use_parivartana)
    out: dict[str, Any] = {"meta": _meta(ch), "chart": R.describe_chart(ch, o), "linked_pairs": R.linked_pairs(R.working(ch, o), o),
                           "parivartana": R.parivartana(ch), "node_axis": R.rk_axis(ch) if ch.has("Rahu") else None, "movement_approaching_nodes": R.movement(ch)["approaching_nodes"]}
    mods = {"marriage": E.marriage, "children": E.children, "career": E.career, "education": E.education, "parents": E.parents, "pilgrimage": E.pilgrimage,
            "wealth_property": E.wealth_property, "siblings": lambda c, op: E.siblings(c, op), "body_signatures": E.body_signatures}
    out["modules"] = {}
    for name, fn in mods.items():
        try:
            out["modules"][name] = fn(ch, o)
        except ValueError as exc:
            out["modules"][name] = {"skipped": str(exc)}
    try:
        out["bhrigu_bindu"] = G.bhrigu_report(ch, o)
    except ValueError as exc:
        out["bhrigu_bindu"] = {"skipped": str(exc)}
    out["options_used"] = o.as_dict()
    return out


# ================================================================= timing
@tool
def bnn_transit_snapshot(chart: ChartInput, on_date: Optional[str] = None, weights: str = "rao_percent") -> dict[str, Any]:
    """Birth data. Transit Jupiter, Saturn, Rahu, Ketu, Mars on a date (default today): sign, degree, retrograde, and which natal planets each is linked to by position."""
    return G.snapshot(_chart(chart), _opt(weights), on_date)


@tool
def bnn_transit_contacts(chart: ChartInput, transit_planet: str = "Jupiter", natal_planet: str = "Venus", positions: Optional[list[int]] = None,
                         start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None, to_age: Optional[float] = None,
                         exact: bool = True) -> dict[str, Any]:
    """Birth data. Windows when the transit planet is in the nth sign (default 1,5,9 = same sign + trines) from a natal planet, with exact degree crossings
    (retrograde passes flagged). Default range: birth to age 90. RANGE: start/end or from_age/to_age."""
    ch = _chart(chart)
    tp, npl = D.norm_planet(transit_planet), D.norm_planet(natal_planet)
    if tp not in T.TRANSIT_PLANETS:
        raise ValueError("transit_planet must be one of %s" % T.TRANSIT_PLANETS)
    pos = positions or D.CLASS_SETS["trinal"]
    if any(n not in range(1, 13) for n in pos):
        raise ValueError("positions must be numbers 1-12")
    j0, j1 = _range(ch, start, end, from_age, to_age)
    return G.contacts(ch, tp, npl, pos, j0, j1, exact)


@tool
def bnn_slow_rounds(chart: ChartInput, planet: str = "Jupiter", positions: Optional[list[int]] = None, start: Optional[str] = None, end: Optional[str] = None,
                    from_age: Optional[float] = None, to_age: Optional[float] = None) -> dict[str, Any]:
    """Birth data. Rao-style table of rounds: when Jupiter (or Saturn, Rahu, Ketu, Mars) is in the sign of each natal planet, in age order, plus the sign ingress list.
    Default positions [1] (same sign). Default range: birth to age 60."""
    ch = _chart(chart)
    p = D.norm_planet(planet)
    if p not in T.TRANSIT_PLANETS:
        raise ValueError("planet must be one of %s" % T.TRANSIT_PLANETS)
    j0, j1 = _range(ch, start, end, from_age, to_age, 0.0, 60.0)
    return G.slow_rounds(ch, p, j0, j1, positions)


@tool
def bnn_double_transit(chart: ChartInput, natal_planet: str, positions: Optional[list[int]] = None, saturn_positions: Optional[list[int]] = None,
                       start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None, to_age: Optional[float] = None) -> dict[str, Any]:
    """Birth data. Windows in which Jupiter and Saturn are both linked (default 1,5,9) to the same natal planet (course-teaching rule, tier C)."""
    ch = _chart(chart)
    j0, j1 = _range(ch, start, end, from_age, to_age)
    return G.double_transit(ch, D.norm_planet(natal_planet), positions or D.CLASS_SETS["trinal"], j0, j1, saturn_positions)


@tool
def bnn_bandhana(chart: ChartInput, planet: str, start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None,
                 to_age: Optional[float] = None, friendship: str = "nadi_saptarishis") -> dict[str, Any]:
    """Is a planet bound (enemy planets in its 2nd and 12th)? With birth data and a range, the Jupiter-Saturn double-transit windows that activate or release it."""
    ch = _chart(chart)
    p = D.norm_planet(planet)
    j0 = j1 = None
    if ch.source == "birth":
        j0, j1 = _range(ch, start, end, from_age, to_age)
    return G.bandhana(ch, _opt(friendship=friendship), p, j0, j1)


@tool
def bnn_event_windows(chart: ChartInput, event: str, start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None,
                      to_age: Optional[float] = None, roles: Optional[list[str]] = None, min_score: float = 0.0, max_windows: int = 30,
                      weights: str = "rao_percent") -> dict[str, Any]:
    """Birth data. Windows where the event's transit signatures overlap, ranked by a transparent overlap score (not a probability). Events: marriage, children,
    career, education, pilgrimage, property, father, mother, a relation name, or a planet. roles: any of primary, secondary, fine_tune (default all).
    Default range: age 15 to 80."""
    ch = _chart(chart)
    j0, j1 = _range(ch, start, end, from_age, to_age, 15.0, 80.0)
    if max_windows < 1 or max_windows > 200:
        raise ValueError("max_windows must be 1..200")
    return G.event_windows(ch, event, _opt(weights), j0, j1, tuple(roles) if roles else ("primary", "secondary", "fine_tune"), min_score, max_windows)


@tool
def bnn_progression(chart: ChartInput, ages: list[float], planets: Optional[list[str]] = None, assume_degree: float = 15.0, weights: str = "rao_percent",
                    method: str = "mean_motion") -> dict[str, Any]:
    """Chart-only (works for manual charts): the sign Jupiter/Saturn/Rahu has reached at given ages by mean motion from the natal sign, with links to natal planets.
    method = mean_motion (default: the planet starts at its natal sign and advances by mean sign-time) or macro_micro (S15: the macro sign advances each cycle,
    the micro sign restarts from it; DIFF-15). Rough estimates; use bnn_transit_* for real dates."""
    ch = _chart(chart)
    if not ages or len(ages) > 60 or any(a < 0 or a > 130 for a in ages):
        raise ValueError("ages: 1-60 values between 0 and 130")
    ps = tuple(D.norm_planet(p) for p in planets) if planets else ("Jupiter", "Saturn", "Rahu")
    return G.progression(ch, ages, _opt(weights), ps, assume_degree, method)


@tool
def bnn_retrograde_episodes(chart: ChartInput, planet: str = "Jupiter", start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None,
                            to_age: Optional[float] = None) -> dict[str, Any]:
    """Birth data. Retrograde episodes of Mercury, Venus, Mars, Jupiter or Saturn: station dates, the sign and degree where it turns retrograde and direct, the arc covered,
    whether it stays in one sign or crosses back, and the natal planets lying inside that arc (S15, tier C). Default range: birth to age 60."""
    ch = _chart(chart)
    p = D.norm_planet(planet)
    j0, j1 = _range(ch, start, end, from_age, to_age, 0.0, 60.0)
    return G.retrograde_episodes(ch, p, j0, j1)


@tool
def bnn_exchange_triggers(chart: ChartInput, start: Optional[str] = None, end: Optional[str] = None, from_age: Optional[float] = None, to_age: Optional[float] = None,
                          friendship: str = "nadi_saptarishis") -> dict[str, Any]:
    """Birth data. For each natal exchange of signs, the windows in which transit Jupiter or Saturn is in the sign of either partner, and when both are (S16, tier C).
    Returns has_exchange = false when the chart has no exchange. Default range: birth to age 90."""
    ch = _chart(chart)
    j0, j1 = _range(ch, start, end, from_age, to_age)
    return G.exchange_triggers(ch, _opt(friendship=friendship), j0, j1)
