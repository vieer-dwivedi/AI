"""Ashtakavarga MCP server. Every chart tool receives a `state` (birth data OR typed-in sign placements) and returns JSON.

Start it with main.py (see there); run as a script, never `python -m`, so the folder name `mcp` does not shadow the MCP SDK.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import av_astro as A
import av_data as D
import av_engine as E
import av_events as EV
import av_knowledge as K
import av_transit as T
from av_core import AshtakavargaError
from state import ChartState

mcp = FastMCP("ashtakavarga")

WHEN_HELP = "Local date/time at the chart's timezone: YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]. Omit for 'now'."


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; engine errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except AshtakavargaError as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


# =============================================================================================== knowledge (no chart)
GROUPS: dict[str, list[str]] = {
    "knowledge": ["ashtakavarga_overview", "list_topics", "explain_topic", "get_glossary", "get_rules", "get_bav_contribution_rules",
                  "get_reference_constants", "list_variants", "verify_tables", "get_worked_example", "interpret_bindus", "interpret_sav",
                  "list_supported_vargas", "get_kakshya_table"],
    "tables": ["get_chart_positions", "get_bhinnashtakavarga", "get_prastarashtakavarga", "get_sarvashtakavarga", "render_ashtakavarga_chart",
               "get_lagna_ashtakavarga"],
    "reductions_and_pindas": ["get_trikona_shodhana", "get_ekadhipatya_shodhana", "get_shodhita_ashtakavarga", "get_sodhya_pinda",
                              "get_pinda_nakshatra_rasi"],
    "natal_analysis": ["get_special_points_sav", "get_sav_analysis", "get_planet_analysis", "get_bhava_report", "get_karaka_readings", "get_full_report"],
    "transits_and_timing": ["get_event_timing", "get_transit_ashtakavarga", "get_kakshya_for_position", "get_planet_transit_timeline", "get_strong_transit_windows",
                            "get_slow_planet_outlook", "get_sade_sati_ashtakavarga", "get_dasha_ashtakavarga"],
    "muhurta": ["get_muhurta_support", "get_muhurta_windows", "get_sun_month_ratings", "get_moon_day_ratings"],
    "validation": ["compare_variants", "verify_tables"],
}


@tool
def ashtakavarga_overview() -> dict[str, Any]:
    """Start here. Map of the whole subject: what Ashtakavarga is, every topic available through explain_topic, every tool grouped by purpose,
    how to describe a chart (birth data or typed-in signs), and the recommended reading workflow. Needs no chart."""
    return {
        "what": K.TOPICS["overview"]["body"], "workflow": K.TOPICS["workflow"]["body"], "topics": K.list_topics()["topics"], "tool_groups": GROUPS,
        "chart_input": {
            "birth_data": {"date_of_birth": "1990-05-15", "time_of_birth": "10:30", "latitude": 19.07, "longitude": 72.87, "timezone": "Asia/Kolkata"},
            "or_typed_in_signs": {"placements": {"Lagna": "Scorpio", "Sun": "Capricorn", "Moon": "Aries", "Mars": "Sagittarius", "Mercury": "Sagittarius",
                                                 "Jupiter": "Libra", "Venus": "Aquarius", "Saturn": "Aries", "Rahu": "Aries", "Ketu": "Libra"}},
            "options": {"ayanamsa": "LAHIRI", "divisional_chart_factor": 1, "tradition": "standard | pvr", "moon_table": "standard | pvr",
                        "rasimana": "standard | virgo6", "lagna_occupies": False, "nodes_occupy": False},
        },
        "defaults": "Standard Parashari (BPHS/Raman/Santhanam): whole signs, Lahiri, 337 total. See list_variants for the documented alternatives.",
        "guarantees": "Every BAV/SAV result is checked against the fixed totals (48/49/39/54/56/52/39, 337).",
        "disclaimer": "Computational aid for study and consultation; not medical, legal or financial advice, and not a lifespan predictor.",
    }


@tool
def list_topics() -> dict[str, Any]:
    """List all knowledge topics (key + title) that explain_topic can return."""
    return K.list_topics()


@tool
def explain_topic(topic: str) -> dict[str, Any]:
    """Explain an Ashtakavarga topic in depth. Keys: overview, history_sources, terminology, eight_contributors, bhinnashtakavarga, prastara,
    sarvashtakavarga, trikona_shodhana, ekadhipatya_shodhana, shodhita_ashtakavarga, pinda, transit, kakshya, samudaya_rules, karaka_effects, longevity,
    dasha_integration, muhurta, varga_ashtakavarga, variants, limitations, workflow. Partial words also work (searches titles and text)."""
    return K.get_topic(topic)


@tool
def get_glossary(term: Optional[str] = None) -> dict[str, Any]:
    """Glossary of Sanskrit/technical terms (bindu, rekha, shodhana, pinda, kakshya, ...). Give `term` to search, omit for all."""
    return K.glossary(term)


@tool
def get_rules(category: Optional[str] = None) -> dict[str, Any]:
    """The rule library with source and confidence tags (classical / commentary / modern / thumb-rule). Categories: structure, sav_signs,
    sav_houses, bav_placement, transit, kakshya, shodhana, pinda, muhurta, caveat. Omit for all."""
    return K.rules(category)


@tool
def get_bav_contribution_rules(planet: Optional[str] = None, moon_table: str = "standard") -> dict[str, Any]:
    """The Parashari contribution tables: for each planet's Ashtakavarga, the houses (counted from each of the eight contributors) that give a bindu,
    with per-contributor counts and verified totals (48/49/39/54/56/52/39 = 337). moon_table: 'standard' or 'pvr'."""
    return K.contribution_rules(planet, moon_table)


@tool
def get_reference_constants() -> dict[str, Any]:
    """Constants: signs and lords, trikona groups, Ekadhipatya pairs, Rasimana and Grahamana multipliers, kakshya lords, thresholds, karaka houses."""
    return K.constants()


@tool
def list_variants() -> dict[str, Any]:
    """The documented textual/convention variants (Moon table, Virgo multiplier, lagna/nodes as occupants, tradition presets) and what each affects."""
    return K.variants_info()


@tool
def verify_tables() -> dict[str, Any]:
    """Self-check of the built-in tables: all BAV totals, SAV 337, lagna table 49, house-list sanity, multiplier sums."""
    return K.verify_tables()


@tool
def get_worked_example(planet: str = "Sun", tradition: str = "standard") -> dict[str, Any]:
    """Step-by-step worked example on a published textbook chart (PVR Chart 7): prastara, BAV, SAV, Trikona and Ekadhipatya steps, shodhita BAV and pindas
    for the chosen planet. tradition='pvr' reproduces the published numbers exactly."""
    return K.worked_example(planet, tradition)


@tool
def interpret_bindus(planet: str, bindus: int, house: Optional[int] = None) -> dict[str, Any]:
    """Meaning of a planet's own-BAV bindu count (0-8) in a sign, optionally as a transit through a given house (1-12)."""
    return K.interpret_bindus(planet, bindus, house)


@tool
def interpret_sav(sav: int, house: Optional[int] = None) -> dict[str, Any]:
    """Meaning of a Sarvashtakavarga score for a sign/house (BPHS bands >30 / 25-30 / <25), with the house's typical level and dusthana caveat."""
    return K.interpret_sav(sav, house)


@tool
def list_supported_vargas() -> dict[str, Any]:
    """Divisional charts the server can build an ashtakavarga on (options.divisional_chart_factor)."""
    return {"supported": {f"D{k}": v for k, v in A.SUPPORTED_VARGAS.items()}, "method": "Parashari (BPHS) divisions; D2 is the Parashari Sun/Moon hora.",
            "note": "Needs birth data. With typed-in `placements`, enter the divisional chart's own signs and leave divisional_chart_factor = 1."}


@tool
def get_kakshya_table() -> dict[str, Any]:
    """The eight kakshyas of a sign: number, lord, degree range (3°45' each; Saturn, Jupiter, Mars, Sun, Venus, Mercury, Moon, Lagna)."""
    return {"kakshyas": A.kakshya_table(), "rule": K.TOPICS["kakshya"]["body"]}


# =============================================================================================== tables
@tool
def get_chart_positions(state: ChartState) -> dict[str, Any]:
    """The chart the ashtakavarga is built on: Lagna, planets (and nodes), sign, house, degrees and nakshatra (birth data) in the chosen divisional chart."""
    return E.chart_positions(state)


@tool
def get_bhinnashtakavarga(state: ChartState, planet: Optional[str] = None) -> dict[str, Any]:
    """Bhinnashtakavarga (BAV): each planet's 12-sign bindu table (0-8 per sign) with totals checked against 48/49/39/54/56/52/39 and the
    values re-indexed by house from the Lagna. Give `planet` for one table."""
    return E.get_bav(state, planet)


@tool
def get_prastarashtakavarga(state: ChartState, planet: str) -> dict[str, Any]:
    """Prastarashtakavarga of one planet: the 8 x 12 grid showing which contributor (Sun..Saturn, Lagna) gives a bindu in which sign."""
    return E.get_prastara(state, planet)


@tool
def get_sarvashtakavarga(state: ChartState, reference: str = "lagna") -> dict[str, Any]:
    """Sarvashtakavarga (SAV): bindu total per sign (sum 337) and per house counted from `reference` ('lagna' default, 'moon' for the Chandra view,
    or 'sun'), with BPHS bands and each planet's contribution to every sign."""
    return E.get_sav(state, reference)


@tool
def render_ashtakavarga_chart(state: ChartState, what: str = "sav", planet: Optional[str] = None) -> dict[str, Any]:
    """South-Indian-style text rendering (plus structured values) of an ashtakavarga chart. what: 'sav', 'bav' (needs planet), 'shodhita_sav',
    'shodhita_bav' (needs planet). Planets and Lagna are marked in their signs."""
    return E.render_chart(state, what, planet)


@tool
def get_lagna_ashtakavarga(state: ChartState) -> dict[str, Any]:
    """Supplementary Lagna ashtakavarga (49 bindus), the eighth table some authors build. Not part of the standard 337 SAV; experimental."""
    return E.get_lagna_bav(state)


# =============================================================================================== reductions & pindas
@tool
def get_trikona_shodhana(state: ChartState, planet: Optional[str] = None, show_steps: bool = True) -> dict[str, Any]:
    """Trikona Shodhana (trine reduction) of the BAV, per trine with the rule applied, plus the trikona-reduced SAV."""
    return E.get_trikona(state, planet, show_steps)


@tool
def get_ekadhipatya_shodhana(state: ChartState, planet: Optional[str] = None, show_steps: bool = True) -> dict[str, Any]:
    """Ekadhipatya Shodhana (same-lord reduction) after Trikona, per Mars/Venus/Mercury/Jupiter/Saturn pair with the rule applied (BPHS Sanskrit reading),
    plus the shodhita SAV. Occupancy follows options (lagna_occupies, nodes_occupy)."""
    return E.get_ekadhipatya(state, planet, show_steps)


@tool
def get_shodhita_ashtakavarga(state: ChartState) -> dict[str, Any]:
    """Raw -> trikona-reduced -> shodhita BAV for all seven planets side by side, with raw, trikona and shodhita SAV."""
    return E.get_shodhita(state)


@tool
def get_sodhya_pinda(state: ChartState) -> dict[str, Any]:
    """Rasi Pinda, Graha Pinda and Sodhya (Yoga) Pinda of every planet, with the multipliers used and the strength ranking."""
    return E.get_pinda(state)


@tool
def get_pinda_nakshatra_rasi(state: ChartState, use_shodhita_rekhas: bool = False) -> dict[str, Any]:
    """BPHS timing method: for each planet, rekhas in its significator house x Sodhya Pinda, mod 27 -> nakshatra and mod 12 -> sign (with trines) whose
    Saturn transit is sensitive for that planet's matters."""
    return E.get_pinda_nakshatra_rasi(state, use_shodhita_rekhas)


# =============================================================================================== natal analysis
@tool
def get_sav_analysis(state: ChartState, reference: str = "lagna") -> dict[str, Any]:
    """Full Sarvashtakavarga analysis: house bands vs BPHS thresholds and vs each house's typical level, purushartha trines, house groups, life
    sections, the classical rules (11>10>1>12, lagna largest, ...) checked true/false, and the dusthana caveat."""
    return E.get_sav_analysis(state, reference)


@tool
def get_planet_analysis(state: ChartState) -> dict[str, Any]:
    """For each planet: bindus in its natal sign (own BAV, with band), shodhita value, sign SAV, bindus by house from the Lagna, best and weakest transit
    signs, and Sodhya Pinda with a strength ranking."""
    return E.get_planet_analysis(state)


@tool
def get_bhava_report(state: ChartState) -> dict[str, Any]:
    """House-by-house report: sign, lord, SAV vs typical, lord's own-BAV bindus where it stands and in the house sign, occupants with their bindus,
    and a transparent support indicator (well supported / mixed / thin)."""
    return E.get_bhava_report(state)


@tool
def get_karaka_readings(state: ChartState) -> dict[str, Any]:
    """BPHS planet-wise readings: each planet's significations judged by its own bindus in its karaka house (Sun 9th, Moon 4th, Mars 3rd, Mercury 4th,
    Jupiter 5th, Venus 7th, Saturn 8th, from the planet)."""
    r = E.get_karaka_readings(state)
    r["note_mars_house"] = "BPHS names the planet-house pairs for Sun, Moon, Mercury, Jupiter, Venus and Saturn; Mars's 3rd (brothers/valour) is the conventional reading."
    return r


@tool
def get_full_report(state: ChartState, when: Optional[str] = None) -> dict[str, Any]:
    """One-call overview: chart, BAV totals check, SAV by sign and house, key SAV findings, planet strengths, shodhita SAV, pinda ranking, today's transits
    (Saturn/Jupiter highlighted) and, with birth data, the running dasha with bindus. Use the individual tools for detail."""
    ctx = E.get_ctx(state)
    sa = E.get_sav_analysis(state)
    pl = E.get_planet_analysis(state)
    out: dict[str, Any] = {
        "settings": E.settings_echo(ctx), "lagna": E.sname(ctx.lagna), "moon_sign": E.sname(ctx.moon),
        "bav_totals_check": ("ok" if not E.C.validate(ctx.bav, ctx.sav) else E.C.validate(ctx.bav, ctx.sav)),
        "bav": {p: ctx.bav[p] for p in D.PLANETS}, "signs": D.SIGNS, "sav_by_sign": ctx.sav, "sav_by_house": E.C.house_values(ctx.sav, ctx.lagna),
        "shodhita_sav": ctx.report["shodhana"]["shodhita_sav"],
        "sav_findings": {k: sa[k] for k in ("signs_above_30", "signs_below_25", "strongest_house", "weakest_house", "strongest_purushartha",
                                            "wealth_ordering_rules_satisfied")},
        "planets": [{k: p[k] for k in ("planet", "sign", "house", "bindus_in_own_sign", "band", "sav_of_sign", "sodhya_pinda")} for p in pl["planets"]],
        "pinda_ranking": pl["pinda_ranking"],
    }
    try:
        tr = T.transit_overview(state, when)
        out["transits_now"] = {"as_of": tr["local_time"], "summary": tr["summary"],
                               "planets": [{k: r.get(k) for k in ("planet", "sign", "house_from_lagna", "bindus", "sav")} for r in tr["transits"]]}
    except Exception as exc:  # transits need no birth data, but a bad `when` should not hide the rest
        out["transits_now"] = {"error": str(exc)}
    if ctx.nat["mode"] == "birth":
        try:
            d = T.dasha_overlay(state, when, depth=2)
            out["running_dasha"] = [{k: x.get(k) for k in ("level", "lord", "from", "to", "natal_sign", "own_bav_bindus_in_natal_sign", "sav_of_sign")}
                                    for x in d["running"]]
        except Exception as exc:
            out["running_dasha"] = {"error": str(exc)}
    return out


# =============================================================================================== transits & timing
@tool
def get_transit_ashtakavarga(state: ChartState, when: Optional[str] = None) -> dict[str, Any]:
    """Transits at a moment read through the natal ashtakavarga: for each planet its sign, degree, house from Lagna and Moon, own-BAV bindus and band,
    sign SAV, kakshya lord and whether that lord contributed a bindu, with a verdict. Rahu/Ketu: SAV only. `when` is local time YYYY-MM-DD[THH:MM]; omit for now."""
    return T.transit_overview(state, when)


@tool
def get_kakshya_for_position(state: ChartState, planet: str, sign: str, degree: float) -> dict[str, Any]:
    """Kakshya of a given position (planet, sign, degree 0-30 within the sign): kakshya number and lord, whether the lord contributed a bindu in the
    planet's BAV, which contributors support the sign, and all eight kakshyas of the sign flagged supportive or not."""
    return T.kakshya_for_position(state, planet, sign, degree)


@tool
def get_planet_transit_timeline(state: ChartState, planet: str, start: Optional[str] = None, end: Optional[str] = None,
                                include_kakshya: bool = False) -> dict[str, Any]:
    """Dated timeline of a planet (Sun..Saturn) through signs (or through each 3°45' kakshya with include_kakshya) between start and end, including
    retrograde re-entries, each with own-BAV bindus, SAV, houses and verdict. Defaults: Moon 30 days, Sun/Mercury/Venus 1 year, Mars 2 years, Jupiter/Saturn 4 years."""
    return T.planet_timeline(state, planet, start, end, include_kakshya)


@tool
def get_strong_transit_windows(state: ChartState, planet: str, start: Optional[str] = None, end: Optional[str] = None, min_bindus: int = 5,
                               require_kakshya_support: bool = False, min_sav: int = 0) -> dict[str, Any]:
    """Date windows when a planet transits signs where its own BAV has at least `min_bindus` (and optionally the sign SAV >= min_sav and the kakshya lord
    supports). Merged contiguous windows with total days."""
    return T.strong_windows(state, planet, start, end, min_bindus, require_kakshya_support, min_sav)


@tool
def get_slow_planet_outlook(state: ChartState, when: Optional[str] = None, months: int = 36) -> dict[str, Any]:
    """Saturn and Jupiter sign-by-sign outlook for the next `months` (default 36, max 120) with dates, bindus, SAV, houses and a one-line headline each."""
    return T.slow_planet_outlook(state, when, months)


@tool
def get_sade_sati_ashtakavarga(state: ChartState, when: Optional[str] = None) -> dict[str, Any]:
    """Sade Sati / Ashtama / Kantaka status with Saturn's bindus in the 12th, 1st and 2nd signs from the natal Moon, a severity hint, and dated windows
    from 9 years before to 12 years after."""
    return T.sade_sati(state, when)


@tool
def get_dasha_ashtakavarga(state: ChartState, when: Optional[str] = None, depth: int = 3, list_mahadashas: bool = False,
                           year_days: float = 365.25) -> dict[str, Any]:
    """Vimshottari dasha (year_days, default 365.25; also 365.2422 tropical, 365.2564 sidereal, 360 savana) with ashtakavarga support: running Mahadasha/Antardasha/Pratyantar with dates, each lord's own-BAV bindus
    where it stands, the SAV of its sign, the houses it rules with SAV and bindus, Sodhya Pinda, and the Antardasha lord's sign bindus in the Mahadasha
    lord's BAV. Needs birth data."""
    return T.dasha_overlay(state, when, depth, list_mahadashas, year_days)


@tool
def get_event_timing(state: ChartState, topic: str, start: Optional[str] = None, end: Optional[str] = None,
                     planets: Optional[list[str]] = None, min_bindus: int = 4, min_sav: int = 0) -> dict[str, Any]:
    """Ashtakavarga-filtered transit windows for a life topic (marriage, career, children, wealth, property, education, foreign_travel): stretches when
    Jupiter/Saturn (or `planets`) transit over or aspect the topic's natal significator signs (house signs, house lords' signs, karakas) while their own
    BAV bindus >= min_bindus (and sign SAV >= min_sav), plus Jupiter-Saturn 'double transit' overlaps. Each window lists its reasons. Defaults: next 3 years."""
    return EV.event_timing(state, topic, start, end, planets, min_bindus, min_sav)


@tool
def get_special_points_sav(state: ChartState) -> dict[str, Any]:
    """Sarvashtakavarga of special points: Arudha Lagna, A2, A7, A10, A11, Upapada Lagna (A12), Moon and Sun signs and, with birth data, the Karakamsa
    (Navamsa sign of the Atmakaraka), each with SAV, band, house from Lagna and the usual SAV level of that house."""
    return EV.special_points_sav(state)


# =============================================================================================== muhurta
@tool
def get_muhurta_support(state: ChartState, when: str, latitude: Optional[float] = None, longitude: Optional[float] = None) -> dict[str, Any]:
    """Judge a moment by BPHS Samudaya logic: SAV of the signs of the Sun, Moon, Jupiter and the rising sign (latitude/longitude default to the chart's)
    with a favourable / mixed / unfavourable verdict."""
    return T.muhurta_support(state, when, latitude, longitude)


@tool
def get_muhurta_windows(state: ChartState, date: str, latitude: Optional[float] = None, longitude: Optional[float] = None,
                        min_ascendant_sav: int = 28, step_minutes: int = 10) -> dict[str, Any]:
    """Time windows on a date when the rising sign has at least `min_ascendant_sav` in the natal SAV, with the day's Sun and Moon sign support."""
    return T.muhurta_windows(state, date, latitude, longitude, min_ascendant_sav, step_minutes)


@tool
def get_sun_month_ratings(state: ChartState, year: Optional[int] = None) -> dict[str, Any]:
    """The twelve solar months of a year rated by the natal SAV of the Sun's sign (BPHS: >30 auspicious, <25 avoid), with dates and best/weakest months."""
    return T.sun_month_ratings(state, year)


@tool
def get_moon_day_ratings(state: ChartState, start: Optional[str] = None, days: int = 30) -> dict[str, Any]:
    """The Moon's sign stays over the next `days` (default 30, max 120) rated by sign SAV and the Moon's own bindus (Chandra bala via ashtakavarga), with the best five."""
    return T.moon_day_ratings(state, start, days)


# =============================================================================================== validation
@tool
def compare_variants(state: ChartState) -> dict[str, Any]:
    """Compute this chart under every documented variant (Moon table x lagna-as-occupant x Virgo multiplier) and show which signs and pindas change.
    Use to test whether a conclusion is robust."""
    return T.compare_variants(state)


def _check_group_registry() -> None:
    registered = {t.name for t in mcp._tool_manager.list_tools()}
    listed = {n for names in GROUPS.values() for n in names}
    missing = registered - listed
    extra = listed - registered
    if missing or extra:
        raise RuntimeError(f"tool group registry out of sync: missing={sorted(missing)} extra={sorted(extra)}")


_check_group_registry()
