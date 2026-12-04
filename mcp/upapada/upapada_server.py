"""Upapada Lagna MCP server.

Chart tools take a `state` (birth data OR a manual chart) on every call; the server is stateless.
Knowledge tools need no chart.

Run as a script (NOT `python -m`) so the folder name `mcp` does not shadow the official MCP SDK:
    python mcp/upapada/main.py            # stdio
    python mcp/upapada/main.py --http     # http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import functools
from datetime import date
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import up_engine as E
from up_astro import ChartState

mcp = FastMCP("upapada")

STATE_HELP = "Chart input: birth data (date_of_birth, time_of_birth, latitude, longitude, timezone) or manual_lagna + manual_planets."


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except E.UpapadaError as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


# ---------------------------------------------------------------- chart tools
@tool
def get_chart(state: ChartState) -> dict[str, Any]:
    """Sidereal rasi chart (lagna, 9 planets with sign, degree, house, dignity, navamsa) used by every other chart tool."""
    return E.get_chart(state)


@tool
def calculate_upapada(state: ChartState) -> dict[str, Any]:
    """Calculate the Upapada Lagna (UL, A12) with a step-by-step trace: 12th lord (co-lord decision for Scorpio/Aquarius), count, exception, result, plus 2nd/7th/8th from UL."""
    return E.calculate_upapada(state)


@tool
def all_arudha_padas(state: ChartState) -> dict[str, Any]:
    """All twelve bhava padas A1 (Arudha Lagna) .. A7 (Darapada) .. A12 (Upapada) with lord, exception flag and house from lagna."""
    return E.all_arudha_padas(state)


@tool
def analyze_upapada(state: ChartState) -> dict[str, Any]:
    """Full UL analysis: UL/AL/A7 relations, lords and their dignity, influences on UL / 2nd / 7th from UL, Darakaraka, argala, and a rule-by-rule list of Jaimini/BPHS/tradition findings, each with source tier and mitigation."""
    return E.analyze_upapada(state)


@tool
def upapada_house_map(state: ChartState) -> dict[str, Any]:
    """Treat the UL as house 1: sign, lord, occupants, aspects and benefic/malefic influence for all 12 houses from the UL."""
    return E.upapada_house_map(state)


@tool
def argala_on_upapada(state: ChartState) -> dict[str, Any]:
    """Argala (intervention) and virodha argala (obstruction) on the UL and on the 2nd from UL (Jaimini 1.1.5-10)."""
    return E.argala_on_upapada(state)


@tool
def marriage_activation_signs(state: ChartState) -> dict[str, Any]:
    """Signs that connect to the UL (UL, 2nd/7th from UL, UL lord's sign, aspecting signs, 7th house/lord, DK, navamsa 7th lord) - to intersect with Chara/Narayana dasa from the Dasha MCP."""
    return E.marriage_activation_signs(state)


@tool
def upapada_timing(state: ChartState, start: date, end: date, max_rows: int = 60) -> dict[str, Any]:
    """Jupiter and Saturn sign timeline between two dates (YYYY-MM-DD, max 40 years) with the UL-related signs each activates, plus 'double transit' candidate windows. Heuristic, not a marriage date."""
    return E.upapada_timing(state, start, end, max_rows)


@tool
def chara_dasha(state: ChartState, exaltation_adjustment: bool = True, cycles: int = 2, with_antardashas: bool = True) -> dict[str, Any]:
    """Jaimini Chara dasa (K.N. Rao convention) with antardashas. exaltation_adjustment: +1/-1 year for an exalted/debilitated sign lord (source-conflict option). cycles: 1 or 2 (2nd cycle = 12 minus first). Dates need birth data."""
    return E.chara_dasha(state, exaltation_adjustment, cycles, with_antardashas)


@tool
def chara_marriage_windows(state: ChartState, start: date, end: date, min_antardasha_score: int = 2, exaltation_adjustment: bool = True,
                           cycles: int = 2, max_rows: int = 40) -> dict[str, Any]:
    """Chara antardashas between two dates whose sign connects (contains/aspects) to K.N. Rao's marriage points: Darakaraka, DK in Navamsa, Darapada, UL, 7th lord, 7th from Navamsa lagna; also 2nd/7th from UL. Heuristic over-generating checklist: narrow with upapada_timing."""
    return E.chara_marriage_windows(state, start, end, min_antardasha_score, exaltation_adjustment, cycles, max_rows)


@tool
def navamsa_upapada(state: ChartState) -> dict[str, Any]:
    """UL, Arudha Lagna and Darapada computed inside the Navamsa (D9) chart, next to the rasi UL."""
    return E.navamsa_upapada(state)


@tool
def alternate_upapadas(state: ChartState) -> dict[str, Any]:
    """UL counted from the lagna (classical) and, as extensions, from the Moon (Chandra) and the Sun (Surya) as house 1."""
    return E.alternate_upapadas(state)


@tool
def birth_time_sensitivity(state: ChartState, window_minutes: int = 40, step_minutes: int = 1) -> dict[str, Any]:
    """Recompute the UL for birth times within +/- window_minutes and report where it changes (rectification aid). Needs birth data."""
    return E.birth_time_sensitivity(state, window_minutes, step_minutes)


@tool
def compare_upapadas(state_a: ChartState, state_b: ChartState) -> dict[str, Any]:
    """Heuristic UL/AL/lagna/Moon relationships between two charts (2/12, 6/8, kendra, trine...). Derived/popular tier, not a classical procedure."""
    return E.compare_upapadas(state_a, state_b)


# ---------------------------------------------------------------- chart-free calculation + explainers
@tool
def upapada_from_signs(lagna: str, twelfth_lord_sign: str, exceptions: str = "classical") -> dict[str, Any]:
    """Pure arithmetic UL from the lagna sign and the sign occupied by the 12th lord (names like 'Aries'/'Mesha' or 0-11). exceptions: 'classical' or 'none'."""
    return E.upapada_from_signs(lagna, twelfth_lord_sign, exceptions)


@tool
def ul_in_house_from_lagna(house: int) -> dict[str, Any]:
    """Meaning of the UL falling in a given house (1-12) from lagna; says which houses are impossible and which 12th-lord positions produce it."""
    return E.ul_in_house_from_lagna(house)


@tool
def explain_ul_sign(sign: str) -> dict[str, Any]:
    """Spouse temperament texture of a UL sign (derived tier) plus its rasi-drishti aspecting signs."""
    return E.explain_ul_sign(sign)


@tool
def explain_planet_in_ul(planet: str) -> dict[str, Any]:
    """What a planet in/aspecting the UL signifies (tier-labelled)."""
    return E.explain_planet_in_ul(planet)


@tool
def explain_planet_in_ul2(planet: str) -> dict[str, Any]:
    """What a planet in the 2nd from UL signifies per BPHS 30 / Jaimini 1.4."""
    return E.explain_planet_in_ul2(planet)


@tool
def explain_ul_lord_placement(house_from_ul: int) -> dict[str, Any]:
    """Reading of the UL lord sitting in the Nth house from the UL (1-12)."""
    return E.explain_ul_lord_placement(house_from_ul)


@tool
def explain_ul_al_relation(ul_house_from_al: int) -> dict[str, Any]:
    """Reading of the UL being the Nth house from the Arudha Lagna (1-12): 2/12, 6/8, trines (contested) etc."""
    return E.explain_ul_al_relation(ul_house_from_al)


# ---------------------------------------------------------------- knowledge
@tool
def list_topics(category: Optional[str] = None) -> dict[str, Any]:
    """List knowledge topics (foundations, calculation, interpretation, timing, extensions, method, texts, faq)."""
    return E.list_topics(category)


@tool
def get_topic(topic_id: str) -> dict[str, Any]:
    """Full text of a knowledge topic by id (see list_topics)."""
    return E.get_topic(topic_id)


@tool
def search_knowledge(query: str, limit: int = 8) -> dict[str, Any]:
    """Ranked keyword search across all Upapada topics, with snippets."""
    return E.search_knowledge(query, limit)


@tool
def sutra_catalogue() -> dict[str, Any]:
    """Paraphrased catalogue of Jaimini Upadesa Sutras on Upapada (1.4) and the pada definition (1.1.28-31) with numbering confidence and translation conflicts."""
    return E.sutra_catalogue()


@tool
def bphs_chapter30() -> dict[str, Any]:
    """Summary of BPHS chapter 30 (Upapada)."""
    return E.bphs_chapter30()


@tool
def glossary(term: Optional[str] = None) -> dict[str, Any]:
    """Glossary of Upapada-related terms (optionally filtered)."""
    return E.glossary(term)


@tool
def list_sources() -> dict[str, Any]:
    """Sources consulted and the meaning of the evidence tiers (classical / tradition / derived / popular / computational)."""
    return E.list_sources()


@tool
def list_conventions() -> dict[str, Any]:
    """The calculation options (lordship, exceptions, node, ayanamsa, karaka scheme) and what each means."""
    return E.list_conventions()


if __name__ == "__main__":
    import sys

    mcp.run(transport="streamable-http" if len(sys.argv) > 1 and sys.argv[1] == "http" else "stdio")
