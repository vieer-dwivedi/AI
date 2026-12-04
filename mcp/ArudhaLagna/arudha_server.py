"""Arudha Lagna MCP server (Jaimini padas). Every tool receives the birth `state` and returns JSON.

Run as a script (NOT with `python -m`), so this folder, not the project root, is on sys.path and the folder name
`mcp` does not shadow the official `mcp` SDK:

    python mcp/ArudhaLagna/main.py            # stdio (for MCP clients that launch the server)
    python mcp/ArudhaLagna/main.py --http     # streamable-http on 127.0.0.1:8010/mcp
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import arudha_engine as engine
from arudha_core import ArudhaError
from arudha_guide import GUIDE
from arudha_state import ArudhaOptions, BirthState

mcp = FastMCP("arudha-lagna")


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; engine errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ArudhaError as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


@tool
def arudha_guide(topic: Optional[str] = None) -> dict[str, Any]:
    """Methodology reference: how padas are computed, exceptions, lordship rules, options, sources and the tool map.
    `topic` (optional) returns only one key, e.g. 'core_method', 'argala', 'tools'. Needs no birth data."""
    if topic:
        if topic not in GUIDE:
            raise ValueError(f"Unknown topic '{topic}'. Topics: {list(GUIDE)}")
        return {topic: GUIDE[topic]}
    return GUIDE


@tool
def calculate_arudhas_from_signs(
    lagna: str, planets: dict[str, str], degrees: Optional[dict[str, float]] = None, options: Optional[ArudhaOptions] = None
) -> dict[str, Any]:
    """Arudhas from a chart given only as signs (no birth time or ephemeris). `lagna` e.g. 'Gemini'; `planets` maps Sun, Moon,
    Mars, Mercury, Jupiter, Venus, Saturn, Rahu (Ketu is placed opposite if omitted) to signs. Optional `degrees` (in-sign) improves
    Scorpio/Aquarius strength decisions. Returns A1-A12 with working, graha arudhas and argala on AL/UL."""
    return engine.arudhas_from_signs(lagna, planets, degrees, options)


@tool
def get_chart(state: BirthState) -> dict[str, Any]:
    """Sidereal chart used for the arudha work: lagna, nine grahas (longitude, nakshatra, dignity, retrogression, house, chara karaka)
    and the 12 houses, in the divisional chart selected by options.varga."""
    return engine.get_chart(state)


@tool
def get_arudha_lagna(state: BirthState) -> dict[str, Any]:
    """Arudha Lagna (A1) with the full count, exception handling, lordship resolution, results under other schools' conventions,
    the lagna lord's placement, planets in/aspecting AL, and birth-time warnings."""
    return engine.get_arudha_lagna(state)


@tool
def get_bhava_padas(state: BirthState, base: Optional[str] = None, include_longitudes: bool = False) -> dict[str, Any]:
    """All twelve bhava padas A1-A12 (A12 = Upapada) with working, house from lagna/AL, occupants and a sensitivity check.
    `base` counts the houses from another point: a planet (Surya/Chandra arudhas), 'Karakamsa', 'Hora Lagna', 'Ghati Lagna', 'Sri Lagna',
    'Indu Lagna', 'Varnada Lagna' or a sign. `include_longitudes` adds PVR degree-refined pada longitudes (D1, lagna base)."""
    return engine.get_bhava_padas(state, base, include_longitudes)


@tool
def get_graha_arudhas(state: BirthState) -> dict[str, Any]:
    """Graha arudhas (planet padas) for the nine grahas, with the owned sign used and both signs for dual owners."""
    return engine.get_graha_arudhas(state)


@tool
def get_upapada(state: BirthState) -> dict[str, Any]:
    """Upapada Lagna study: UL with working, its lord, 2nd/7th/8th from UL, Dara Pada (A7), Darakaraka, argala on UL and attributed reading aids."""
    return engine.get_upapada(state)


@tool
def get_arudha_relationships(state: BirthState) -> dict[str, Any]:
    """Relations between padas (AL-A7, AL-A10, A2-A11, AL-UL ...), houses counted from AL and UL, planets from each reference,
    income indicators from AL (11th/6th) and classical Jaimini conditions that hold in the chart."""
    return engine.get_arudha_relationships(state)


@tool
def get_argala(state: BirthState, reference: str = "AL", summary_of_key_points: bool = True) -> dict[str, Any]:
    """Argala and virodhargala on a reference: 'AL', 'UL', 'Lagna', 'A2'..'A12', a planet, 'Karakamsa', a special lagna or a sign.
    Lists causing and obstructing planets, their nature, and the net status of each argala."""
    return engine.get_argala(state, reference, summary_of_key_points)


@tool
def get_rashi_drishti(state: BirthState, reference: str = "AL", full_grid: bool = False) -> dict[str, Any]:
    """Jaimini sign aspects on and from a reference (AL, UL, Lagna, A1-A12, planet, sign...): occupants, aspecting planets, aspected signs/planets."""
    return engine.get_rashi_drishti(state, reference, full_grid)


@tool
def get_chara_karakas(state: BirthState) -> dict[str, Any]:
    """Chara karakas (7 or 8 scheme), Karakamsa and what stands in/aspects/12th from it, and its relation to AL."""
    return engine.get_chara_karakas(state)


@tool
def get_arudha_vargas(state: BirthState, vargas: Optional[list[int]] = None, full: bool = False) -> dict[str, Any]:
    """AL, A7 and UL (all padas if `full`) in divisional charts, default [1, 9, 10, 12]. Supported: 1,2,3,4,7,9,10,12,16,20,24,27,30,40,45,60."""
    return engine.get_arudha_vargas(state, vargas, full)


@tool
def get_special_lagnas(state: BirthState, varnada_method: str = "bv_raman") -> dict[str, Any]:
    """Bhava, Hora, Ghati, Sri, Indu and Varnada lagna (varnada_method 'bv_raman' or 'rath'). Sunrise based; unavailable in polar day/night."""
    return engine.get_special_lagnas(state, varnada_method)


@tool
def get_arudha_transits(state: BirthState, on_date: Optional[str] = None) -> dict[str, Any]:
    """Transiting grahas against Lagna, AL, UL, A7 and A10: house from each, conjunction/rashi-drishti links, and whether Jupiter and Saturn both link.
    `on_date`: local date/time at the birth place, YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS (default now)."""
    return engine.get_arudha_transits(state, on_date)


@tool
def analyze_dasha_vs_arudha(state: BirthState, signs: Optional[list[str]] = None, planets: Optional[list[str]] = None) -> dict[str, Any]:
    """Relate dasha signs (from Chara/Narayana dasha in the Dasha MCP) and/or dasha lords to AL, UL, A7 and the lagna:
    house counts, conjunction/rashi-drishti links, 7th-from-UL, and lordship of AL/UL."""
    return engine.analyze_dasha_vs_arudha(state, signs, planets)


@tool
def get_birth_time_sensitivity(state: BirthState, window_minutes: int = 60, step_minutes: int = 1) -> dict[str, Any]:
    """Scans minutes around the birth time and reports when lagna, AL, A7, UL or any pada changes sign, to show whether rectification is needed."""
    return engine.get_birth_time_sensitivity(state, window_minutes, step_minutes)


@tool
def get_arudha_yogas(state: BirthState) -> dict[str, Any]:
    """Classical conditions around AL and the padas (Jaimini Upadesa Sutras 1.3 etc.): income from the 11th from AL, Moon/Jupiter/Venus in the 2nd or 5th from AL,
    AL-A7 raja yoga, 9th-from-AL benefics, Kemadruma from lagna/AL, argala on AL/lagna/7th, equal-planet pairs, plus a benefic/malefic influence screen of A1, A2, A7, A10, A11, UL.
    Each entry says whether it holds and why; no predictions."""
    return engine.get_arudha_yogas(state)


@tool
def get_arudha_ashtakavarga(state: BirthState, shodhana: bool = False, rasimana: str = "pvr") -> dict[str, Any]:
    """Ashtakavarga (standard BPHS tables) read against the arudhas: Bhinna points of the seven planets, Sarva points per sign, and the bindus in the lagna and in each pada sign
    (A1-A12), plus Sarva points of the houses counted from Lagna and from AL. Rath uses these with Narayana Dasa. `shodhana=true` adds trikona and ekadhipatya reductions with rasi/graha/sodhya pindas (`rasimana` 'pvr' or 'alternate')."""
    return engine.get_arudha_ashtakavarga(state, shodhana, rasimana)


@tool
def get_narayana_dasha(state: BirthState, method: str = "pvr", on_date: Optional[str] = None, antardasha: str = "current", cycles: int = 2, year_type: str = "tropical") -> dict[str, Any]:
    """Narayana (Padakrama) Dasa, the Arudha school's sign dasa (Sanjay Rath / PVR): seed, order, lengths with dates, paka rasi and bhoga arudha of each dasa sign, and each period's
    house/links from Lagna, AL, UL and A7. method 'pvr' or 'rath' (antardasa rules); antardasha 'current', 'all' or 'none'; cycles 1 or 2; year_type tropical/sidereal/savana/gregorian.
    on_date: local birth-place date (default now)."""
    return engine.get_narayana_dasha(state, method, on_date, antardasha, cycles, year_type)


@tool
def get_chara_dasha(state: BirthState, on_date: Optional[str] = None, antardasha: str = "current", year_type: str = "tropical") -> dict[str, Any]:
    """Jaimini Chara Dasa by K.N. Rao's method with dates, and each period's house/links from Lagna, AL, UL and A7."""
    return engine.get_chara_dasha(state, on_date, antardasha, year_type)


@tool
def get_arudha_report(state: BirthState, sections: Optional[list[str]] = None) -> dict[str, Any]:
    """Everything in one call: chart, AL, bhava padas (with longitudes), graha arudhas, upapada, relationships, argala, karakas, vargas,
    special lagnas, time sensitivity and a headline. `sections` limits the output to some of those keys."""
    return engine.get_report(state, sections)
