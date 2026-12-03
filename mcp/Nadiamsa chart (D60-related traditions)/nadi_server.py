"""Nadiamsa MCP server (D150 Nadiamsa / Chandra-Kala-Amsa, D300 Ardha-Nadiamsa, with the D60 Shashtiamsa alongside).

Run as a script (NOT with `python -m`), so this folder, not the project root, is on sys.path and the folder name
`mcp` does not shadow the official `mcp` SDK:

    python "mcp/Nadiamsa chart (D60-related traditions)/main.py"            # stdio
    python "mcp/Nadiamsa chart (D60-related traditions)/main.py" --http     # streamable-http on 127.0.0.1:8030/mcp
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional, Union

from mcp.server.fastmcp import FastMCP

import nadi_engine as E
from nadi_chart import BirthState, ChartError
from nadi_core import FIXED_READINGS, NadiError
from nadi_guide import GUIDE

mcp = FastMCP("nadiamsa")

_FR = f"Ardha-nadiamsa ruler order for FIXED signs: one of {list(FIXED_READINGS)} (default forward_from_saturn)."


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; engine errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (NadiError, ChartError) as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


@tool
def nadiamsa_guide(topic: Optional[str] = None) -> dict[str, Any]:
    """Methodology reference: uniform vs Chandra Kala Nadi (non-uniform) divisions, numbering by sign modality, sign-chart rules, D60 relation,
    ardha-nadiamsa rulership, rectification use, sources and errata found. `topic` (optional) returns one key, e.g. 'numbering', 'errata_found_while_verifying'."""
    if topic:
        if topic not in GUIDE:
            raise ValueError(f"Unknown topic '{topic}'. Topics: {list(GUIDE)}")
        return {topic: GUIDE[topic]}
    return GUIDE


@tool
def nadiamsa_traditions() -> dict[str, Any]:
    """Every D150 sign-placement rule (rayudu, odd_even, self, navamsa_style, panchamsa_style, aries, cyclic, cyclic_even_reversed) with its rule text, source and
    documentation status, plus the numbering conventions and the two divisions (uniform 12' / Chandra Kala non-uniform)."""
    return E.traditions_report()


@tool
def nadiamsa_of_point(
    longitude: Optional[float] = None, sign: Optional[str] = None, degrees: Optional[Union[float, str]] = None,
    methods: Optional[list[str]] = None, divisions: Optional[list[str]] = None, fixed_reading: str = "forward_from_saturn",
) -> dict[str, Any]:
    """Nadiamsa of one point, no birth data needed. Give `longitude` (sidereal 0-360) OR `sign` ('Scorpio') with `degrees` (25.73, '25:44' or "25°44'10\\""). Returns uniform and
    Chandra Kala nadi (number, name, bounds, Purva/Uttara, eighth), D60 part and name, D300 ruler and the D150 sign by each rule.
    `methods`: subset of the placement rules or ['all']; `divisions`: ['equal'], ['unequal'] or both (default)."""
    return E.nadiamsa_of_longitude(longitude, sign, degrees, methods, divisions, fixed_reading)


@tool
def get_nadiamsa_chart(
    state: BirthState, methods: Optional[list[str]] = None, divisions: Optional[list[str]] = None,
    fixed_reading: str = "forward_from_saturn", include_sign_charts: bool = True,
) -> dict[str, Any]:
    """Full Nadiamsa chart: Lagna, the seven planets, Rahu and Ketu with nadi number/name/bounds (uniform and Chandra Kala), D60 and D300 context and the D150
    sign by each requested rule, plus the sign charts (houses from the D150 Lagna). Default rules: rayudu, odd_even, self; pass ['all'] for every rule."""
    return E.nadiamsa_chart(state, methods, divisions, fixed_reading, include_sign_charts)


@tool
def get_d60_nadiamsa_chart(state: BirthState, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """D60-centred view for every body: Shashtiamsa name/nature/D60 sign beside its nadiamsa (uniform + Chandra Kala), how many nadiamsas share the D60 part, the
    ardha-nadiamsa ruler and whether the D60 and D150 'self' signs agree."""
    return E.d60_nadiamsa_chart(state, fixed_reading)


@tool
def get_ardha_nadiamsa(state: BirthState, methods: Optional[list[str]] = None, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Ardha-Nadiamsa (D300): 6' parts, their Purva/Uttara half, the ruling graha (nine grahas in weekday order, 100 each over a triplet) and the D300 signs by rule."""
    return E.ardha_nadiamsa(state, methods, fixed_reading)


@tool
def compare_nadiamsa_traditions(
    state: Optional[BirthState] = None, longitude: Optional[float] = None, sign: Optional[str] = None,
    degrees: Optional[Union[float, str]] = None, divisions: Optional[list[str]] = None,
) -> dict[str, Any]:
    """All D150 placement rules side by side, for every body of a birth `state` or for one point (`longitude`, or `sign`+`degrees`), with the rules grouped by the
    sign they agree on, so the effect of the choice of tradition is visible."""
    return E.compare_traditions(state, longitude, sign, degrees, divisions)


@tool
def get_nadi_table(sign: str, division: str = "unequal") -> dict[str, Any]:
    """The 150 rows of a sign: position, nadi number, name and degree bounds. `division`: 'unequal' (Chandra Kala, default) or 'equal' (12' parts).
    Counting direction follows the sign's modality (movable 1..150, fixed 150..1, dual from 76)."""
    return E.nadi_table_report(sign, division)


@tool
def find_nadi(sign: str, number: Optional[int] = None, name: Optional[str] = None, division: str = "equal") -> dict[str, Any]:
    """Where a given nadi lies in a sign: by `number` (1-150) or by `name` (names repeat, so several matches are possible). Returns the in-sign and absolute degree range."""
    return E.find_nadi_report(sign, number, name, division)


@tool
def get_d60_nadiamsa_map(include_boundaries: bool = True) -> dict[str, Any]:
    """How the 60 D60 (Shashtiamsa) parts of 0.5 deg contain the 150 Chandra Kala nadiamsas: every D60 part holds 1-7 whole nadiamsas."""
    return E.d60_alignment_report(include_boundaries)


@tool
def get_house_cusp_nadis(state: BirthState, house_system: str = "sripati", divisions: Optional[list[str]] = None) -> dict[str, Any]:
    """Nadiamsa at the start (cusp) of each of the 12 bhavas, as used in KAS/Nadi practice. house_system: whole_sign, equal, sripati (default), porphyry, placidus,
    koch, campanus, regiomontanus, meridian."""
    return E.house_cusp_nadis(state, house_system, divisions)


@tool
def get_birth_time_sensitivity(state: BirthState, window_seconds: float = 600.0) -> dict[str, Any]:
    """Seconds before/after the recorded birth time at which the Lagna changes rasi, D60 part, uniform nadiamsa, Chandra Kala nadiamsa or D300 part (exact scan of the
    ascendant), plus linear estimates for the other bodies. Use it to judge whether a nadiamsa-level reading is justified by the birth-time accuracy."""
    return E.birth_time_sensitivity(state, window_seconds)


@tool
def compare_births(state_a: BirthState, state_b: BirthState, methods: Optional[list[str]] = None) -> dict[str, Any]:
    """Twin differentiation: for two births, which bodies share the rasi, D60 part, uniform nadiamsa, Chandra Kala nadiamsa and D150 sign (per rule) and which differ."""
    return E.compare_births(state_a, state_b, methods)


@tool
def get_d60_traditions(state: BirthState) -> dict[str, Any]:
    """Every body under each D60 (Shashtiamsa) tradition: BPHS count from the natal sign, even-signs-reversed (JHora option) and the literal from-Aries reading, with the
    D60 sign, the graha ruling the Shashtiamsa (lord of the D60 sign), deity, nature and notes where recensions disagree (e.g. Sarpa/Ahibhaga, Ardra, Kalinasa)."""
    return E.d60_traditions(state)


@tool
def get_karaka_nadiamsa(state: BirthState, scheme: int = 7, methods: Optional[list[str]] = None, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Jaimini chara karakas (scheme 7 or 8: Atmakaraka, Amatyakaraka ... Darakaraka) with each karaka's nadiamsa (uniform and Chandra Kala), D60 deity/nature/lord,
    D300 ruler and D150 signs. D60 is read through the Atmakaraka in Jaimini practice."""
    return E.karaka_nadiamsa(state, scheme, methods, fixed_reading)


@tool
def get_special_lagna_nadiamsa(state: BirthState, sunrise: str = "upper_limb", methods: Optional[list[str]] = None,
                               fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Nadiamsa of the Bhava, Hora and Ghati Lagnas (BPHS ch.4, from the Sun at the governing sunrise) and the Chandra Lagna. `sunrise`: upper_limb (default),
    disc_center or geometric_center. Returns the sunrise, elapsed ghatis and each lagna's nadi, D60 and D150 signs."""
    return E.special_lagna_nadiamsa(state, sunrise, methods, fixed_reading)


@tool
def get_rectification_slots(state: BirthState, minutes_before: float = 5.0, minutes_after: float = 5.0, division: str = "unequal",
                            methods: Optional[list[str]] = None) -> dict[str, Any]:
    """Birth-time rectification slots: every consecutive Lagna nadiamsa (Chandra Kala 'unequal' by default, or 'equal' 12') in the window around the recorded time, with exact
    local clock start/end, nadi number/name, D60 part/name/nature, ardha ruler and the D150 Lagna sign by rule. Choose the slot that fits dated life events."""
    return E.rectification_slots(state, minutes_before, minutes_after, division, methods)
