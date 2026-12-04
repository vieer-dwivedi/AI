"""Shodasha Varga (16 divisional charts) MCP server. Free and local: Swiss Ephemeris + BPHS rule tables, no web APIs.

Tools state calculations and classical (Brihat Parashara Hora Shastra) rules; they never predict outcomes.
Chart tools take the birth `state` (date/time/place or manual sidereal longitudes); knowledge tools take no state.
Run as a script (NOT `python -m`) so the folder name `mcp` does not shadow the official `mcp` SDK:

    python mcp/shodasha/main.py            # stdio
    python mcp/shodasha/main.py --http     # streamable-http on 127.0.0.1:8010/mcp
"""

from __future__ import annotations

import functools
import re
from typing import Any, Callable, List, Optional, Union

from mcp.server.fastmcp import FastMCP

import chart as CH
import varga_core as C
import varga_engine as E
import varga_knowledge as K
import upagrahas as U
import varga_tables as T
from chart import ChartState, build_chart, dms

mcp = FastMCP(
    "shodasha-varga",
    instructions=(
        "Shodasha Varga (the sixteen divisional charts of Brihat Parashara Hora Shastra): D1 Rasi, D2 Hora, D3 Drekkana, D4 Chaturthamsa, D7 Saptamsa, "
        "D9 Navamsa, D10 Dasamsa, D12 Dwadasamsa, D16 Shodasamsa, D20 Vimsamsa, D24 Chaturvimsamsa, D27 Saptavimsamsa, D30 Trimsamsa, D40 Khavedamsa, "
        "D45 Akshavedamsa, D60 Shashtiamsa, plus D5, D6, D8, D11 and the extended D81, D108, D144, D150. Sidereal zodiac (default Lahiri). Pass the same birth `state` to every chart tool "
        "(or manual sidereal longitudes). `varga` accepts 9, 'D9' or 'navamsa'. Start with list_vargas / explain_varga for knowledge, "
        "get_shodashavarga_table for placements, get_vimshopaka_bala for strength, get_vargottama, get_shashtiamsa_analysis for D60, get_pushkara_analysis, "
        "get_chara_karakas (Karakamsa) and get_upagrahas (Gulika/Mandi in the vargas). "
        "Results are rule-based facts from classical rules, not predictions; birth time must be accurate for D16 and finer."
    ),
)

STATE_HELP = ("Birth state: {date:'YYYY-MM-DD', time:'HH:MM', latitude, longitude, timezone:'Asia/Kolkata', ayanamsa:'LAHIRI', node_type:'mean'} "
              "or {manual_longitudes:{Lagna, Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu}} (sidereal degrees).")


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; engine errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (C.VargaError, CH.ChartError) as exc:
            raise ValueError(str(exc)) from exc

    mcp.tool()(wrapper)
    return wrapper


# --------------------------------------------------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------------------------------------------------
_NAMES = {
    "rasi": 1, "rashi": 1, "lagna": 1, "kshetra": 1, "hora": 2, "drekkana": 3, "dreshkana": 3, "decanate": 3, "chaturthamsa": 4, "turyamsa": 4,
    "panchamsa": 5, "shashthamsa": 6, "shasthamsa": 6, "saptamsa": 7, "ashtamsa": 8, "navamsa": 9, "navamsha": 9, "dasamsa": 10, "dashamsa": 10,
    "rudramsa": 11, "ekadasamsa": 11, "ekadashamsa": 11, "dwadasamsa": 12, "dvadashamsa": 12, "dwadashamsa": 12, "suryamsa": 12,
    "shodasamsa": 16, "shodashamsa": 16, "kalamsa": 16, "vimsamsa": 20, "vimshamsa": 20, "chaturvimsamsa": 24, "chaturvimshamsa": 24,
    "siddhamsa": 24, "saptavimsamsa": 27, "saptavimshamsa": 27, "bhamsa": 27, "nakshatramsa": 27, "trimsamsa": 30, "trimshamsa": 30,
    "khavedamsa": 40, "chatvarimsamsa": 40, "akshavedamsa": 45, "shashtiamsa": 60, "shastiamsa": 60, "shashtyamsha": 60, "shashtiamsha": 60,
}


def parse_varga(v: Union[int, str]) -> int:
    if isinstance(v, int):
        n = v
    else:
        s = str(v).strip().lower().replace(" ", "")
        m = re.fullmatch(r"d?-?(\d+)", s)
        if m:
            n = int(m.group(1))
        elif s in _NAMES:
            n = _NAMES[s]
        else:
            raise C.VargaError(f"Unknown varga '{v}'. Use a number (9), 'D9' or a name like 'navamsa'. Supported: {C.SUPPORTED}")
    if n not in T.VARGAS:
        raise C.VargaError(f"D{n} is not supported. Supported: {C.SUPPORTED}")
    return n


def parse_vargas(vs: Optional[List[Union[int, str]]]) -> Optional[List[int]]:
    return [parse_varga(v) for v in vs] if vs else None


def _chart(state: ChartState):
    return build_chart(state)


def _meta(ch) -> dict:
    return {"ayanamsa": ch.ayanamsa, "ayanamsa_value": round(ch.ayanamsa_value, 6) if ch.ayanamsa_value is not None else None,
            "utc": ch.utc, "source": ch.source}


# --------------------------------------------------------------------------------------------------------------------
# knowledge tools (no state)
# --------------------------------------------------------------------------------------------------------------------
@tool
def list_vargas(include_extra: bool = True) -> dict:
    """List the divisional charts: the 16 of Parashara's Shodashavarga, plus (include_extra) D5/D6/D8/D11 and the extended D81/D108/D144/D150, with arc, BPHS signification, themes and available calculation methods."""
    rows = []
    for n, v in T.VARGAS.items():
        if not v["core"] and not include_extra:
            continue
        rows.append({"varga": v["chart"], "name": v["name"], "sanskrit": v["sanskrit"], "divisions_per_sign": n, "arc": v["arc"],
                     "tier": v["tier"], "in_shodashavarga": v["core"], "bphs_signification": v["bphs"], "themes": v["themes"],
                     "methods": C.methods_for(n)})
    return {"count_core": 16, "vargas": rows,
            "schemes": {k: [f"D{n}" for n in w] for k, w in T.VIMSHOPAKA_SCHEMES.items()}}


@tool
def explain_varga(varga: Union[int, str]) -> dict:
    """Full explanation of one varga: how it is calculated, what it signifies, how to read it, presiding deities, and its weight in each Vimshopaka scheme."""
    n = parse_varga(varga)
    v = T.VARGAS[n]
    weights = {k: w[n] for k, w in T.VIMSHOPAKA_SCHEMES.items() if n in w}
    return {"varga": v["chart"], "name": v["name"], "sanskrit": v["sanskrit"], "divisions_per_sign": n, "arc": v["arc"],
            "tier": v["tier"], "in_shodashavarga": v["core"], "calculation": K.CALC_RULES[n], "bphs_signification": v["bphs"], "themes": v["themes"],
            "how_to_read": K.READING_TIPS.get(n, "Read as a chart in its own right using the relevant house, its lord and the karaka."),
            "vimshopaka_weights": weights or "Not part of any BPHS Vimshopaka scheme.",
            "deities_or_names": K.reference_for(n), "methods_available": C.methods_for(n),
            "method_notes": {m: C.SPECIAL[m][n] for m in C.SPECIAL if n in C.SPECIAL[m]}}


@tool
def varga_deity_table(varga: Union[int, str]) -> dict:
    """Presiding deities / Shashtiamsa names for a varga (BPHS ch.6), with the odd/even-sign ordering."""
    n = parse_varga(varga)
    return {"varga": f"D{n}", "name": T.VARGAS[n]["name"], "reference": K.reference_for(n)}


@tool
def shodasha_principles() -> dict:
    """Core principles of reading the sixteen vargas, Vimshopaka weight schemes and named states, glossary, sources and known limits of this server."""
    return {"principles": T.PRINCIPLES, "vimshopaka_schemes": {k: {f"D{n}": w for n, w in ws.items()} for k, ws in T.VIMSHOPAKA_SCHEMES.items()},
            "dignity_points_out_of_20": T.VARGA_VISHWA, "dignity_names": T.VARGA_VISHWA_NAMES,
            "named_states_by_good_varga_count": T.VARGA_VISESHA, "interpretation_thresholds": {"below 5": "cannot give auspicious results",
            "5-10": "some good effects", "10-15": "mediocre", "above 15": "wholly favourable"}, "glossary": K.GLOSSARY, "sources": K.SOURCES, "limits": K.LIMITS}


@tool
def topic_to_vargas(topic: str) -> dict:
    """Which vargas to consult for a life topic (marriage, career, children, education, property, health, parents, karma ...)."""
    return E.topic_vargas(topic)


@tool
def varga_for_longitude(longitude: Optional[float] = None, sign: Optional[str] = None, degree: Optional[float] = None,
                        vargas: Optional[List[Union[int, str]]] = None, method: str = "parashara") -> dict:
    """Divisional signs for ONE sidereal longitude (no birth data needed). Give `longitude` (0-360) or `sign` + `degree` (0-30). `vargas` defaults to the 16."""
    if longitude is None:
        if sign is None or degree is None:
            raise C.VargaError("Give `longitude`, or both `sign` and `degree`.")
        names = [s.lower() for s in T.SIGNS]
        key = sign.strip().lower()
        if key in names:
            idx = names.index(key)
        elif key.isdigit() and 1 <= int(key) <= 12:
            idx = int(key) - 1
        else:
            sa = [s.lower() for s in T.SIGNS_SA]
            if key in sa:
                idx = sa.index(key)
            else:
                raise C.VargaError(f"Unknown sign '{sign}'")
        if not 0 <= degree < 30:
            raise C.VargaError("degree must be 0 <= degree < 30")
        longitude = idx * 30 + degree
    ns = parse_vargas(vargas) or T.CORE_VARGAS
    rows = []
    for n in ns:
        d = C.divide(longitude, n, method)
        row = {"varga": f"D{n}", "sign": T.SIGNS[d.sign], "part": d.part + 1, "degree_in_varga_sign": round(d.varga_degree, 2), "phase": d.phase,
               "sign_lord": T.SIGN_LORDS[d.sign]}
        if method == "parashara":
            row["deity"] = C.deity(d)
            if n == 60:
                nm, nat, _ = C.d60_entry(d)
                row["nature"] = "benefic" if nat == "B" else "malefic"
        rows.append(row)
    return {"longitude": round(longitude % 360, 6), "natal": dms(longitude), "method": method, "vargas": rows}


@tool
def explain_varga_calculation(longitude: float, varga: Union[int, str], method: str = "parashara") -> dict:
    """Step-by-step working of how one sidereal longitude is placed in one varga (transparent 'show your work')."""
    n = parse_varga(varga)
    d = C.divide(longitude, n, method)
    s = d.natal_sign
    steps = [
        f"Longitude {longitude % 360:.6f}° = {d.natal_degree:.6f}° in {T.SIGNS[s]} (sign {s + 1}, {'odd' if C.is_odd(s) else 'even'}, "
        f"{T.QUALITIES[C.quality(s)].lower()}, {T.ELEMENTS[C.element(s)].lower()}).",
        f"D{n} divides each sign into {n if n != 30 else 5} part(s); here the part is {d.part_size:g}° wide.",
        f"The longitude lies in part {d.part + 1} ({d.deg_in_part:.4f}° into it, {d.fraction * 100:.1f}% through → {d.phase}).",
        f"Rule ({method}): {K.CALC_RULES[n] if method == 'parashara' else 'Parivritti scheme: ' + method}",
        f"Result: part {d.part + 1} falls in {T.SIGNS[d.sign]} (lord {T.SIGN_LORDS[d.sign]}); position inside the varga sign ≈ {d.varga_degree:.2f}°.",
    ]
    if method == "parashara":
        dt = C.deity(d)
        if dt:
            steps.append(f"Presiding deity/name: {dt}.")
    return {"varga": f"D{n}", "result_sign": T.SIGNS[d.sign], "steps": steps}


# --------------------------------------------------------------------------------------------------------------------
# chart tools
# --------------------------------------------------------------------------------------------------------------------
@tool
def calculate_chart(state: ChartState) -> dict:
    """Sidereal positions (Lagna + 9 grahas) used by every other tool: longitude, sign, degree, retrograde, combustion. """
    ch = _chart(state)
    rows = []
    for b in E.bodies(ch):
        lon = ch.lon[b]
        row = {"body": b, "longitude": round(lon, 6), "position": dms(lon), "sign": T.SIGNS[C.sign_of(lon)]}
        if b in ch.retro and b != "Lagna":
            row["retrograde"] = ch.retro[b]
        if b in ch.speed:
            row["speed_deg_per_day"] = round(ch.speed[b], 4)
        if b in T.SEVEN:
            row["dignity"] = E.basic_dignity(b, C.sign_of(lon), lon % 30)
            row["combust"] = E.is_combust(ch, b)
        rows.append(row)
    return {**_meta(ch), "bodies": rows, "notes": ch.notes}


@tool
def get_varga_chart(state: ChartState, varga: Union[int, str], method: str = "parashara") -> dict:
    """One divisional chart: Lagna and every graha with varga sign, part, position, phase, deity (Shashtiamsa name/nature for D60). `method`: parashara (default) | cyclic | even_reversed | somanatha, or a division-specific variant such as jagannatha (D3), krishna_mishra (D9), raman (D11), even_backward (D7/D10/D12/D60) - see explain_varga for what each division offers."""
    ch = _chart(state)
    n = parse_varga(varga)
    return {**_meta(ch), **E.varga_chart(ch, n, method)}


@tool
def get_varga_houses(state: ChartState, varga: Union[int, str], method: str = "parashara") -> dict:
    """A varga read as its own chart: varga lagna, 12 whole-sign houses with occupants and lords, lagna lord's house, every graha's house."""
    ch = _chart(state)
    return {**_meta(ch), **E.varga_houses(ch, parse_varga(varga), method)}


@tool
def get_shodashavarga_table(state: ChartState, vargas: Optional[List[Union[int, str]]] = None, method: str = "parashara") -> dict:
    """The classic table: sign of Lagna and each graha in all 16 vargas (or the `vargas` you list, e.g. [9,10,60,5,6,8,11])."""
    ch = _chart(state)
    return {**_meta(ch), **E.shodashavarga_table(ch, parse_vargas(vargas), method)}


@tool
def get_vargottama(state: ChartState) -> dict:
    """Vargottama bodies (same sign in D1 and D9) and, for each body, every other varga repeating its D1 sign."""
    ch = _chart(state)
    return {**_meta(ch), **E.vargottama(ch)}


@tool
def get_varga_dignities(state: ChartState, vargas: Optional[List[Union[int, str]]] = None, friendship_basis: str = "rasi",
                        method: str = "parashara") -> dict:
    """Each of the seven grahas' dignity in every varga: exalted/own/moolatrikona and compound relation (adhimitra..adhishatru) to the sign lord.
    friendship_basis: 'rasi' (temporal friendship from the birth chart, default) or 'varga' (from each varga's own placements)."""
    ch = _chart(state)
    return {**_meta(ch), **E.varga_dignities(ch, parse_vargas(vargas), friendship_basis, method)}


@tool
def get_vimshopaka_bala(state: ChartState, scheme: str = "shodashavarga", friendship_basis: str = "rasi", method: str = "parashara",
                        debilitation_lowest: bool = True, detail: bool = True, exalted_as_own: bool = True) -> dict:
    """Vimshopaka Bala (BPHS 7.17-27), score out of 20 per graha for scheme shadvarga | saptavarga | dashavarga | shodashavarga, with per-varga dignity,
    good-varga count, named state (Kimshuka ... Sri Vallabha) and the BPHS assessment tier. Combustion adjustment shown separately.
    Conventions: exalted_as_own=True scores exaltation 20 (BPHS 7.9-12), False scores it by sign-lord relation (Jagannatha Hora);
    debilitation_lowest=True floors a debilitated planet at 5 (Khala), False scores it by sign-lord relation (Jagannatha Hora)."""
    ch = _chart(state)
    return {**_meta(ch), **E.vimshopaka(ch, scheme, friendship_basis, method, debilitation_lowest, detail, exalted_as_own)}


@tool
def get_vimshopaka_all_schemes(state: ChartState, friendship_basis: str = "rasi", method: str = "parashara") -> dict:
    """Vimshopaka scores of all seven grahas under all four BPHS schemes side by side."""
    ch = _chart(state)
    return {**_meta(ch), **E.vimshopaka_all(ch, friendship_basis, method)}


@tool
def get_saptavargaja_bala(state: ChartState, friendship_basis: str = "rasi", method: str = "parashara",
                          moolatrikona_by_degree: bool = True) -> dict:
    """Saptavargaja Bala (Shadbala component): virupas for each graha across D1, D2, D3, D7, D9, D12, D30 (moolatrikona 45 ... adhishatru 1.875).
    moolatrikona_by_degree=True applies the BPHS 3.51-54 degree ranges in D1; False scores the whole moolatrikona sign as 45 (Jagannatha Hora)."""
    ch = _chart(state)
    return {**_meta(ch), **E.saptavargaja(ch, friendship_basis, method, moolatrikona_by_degree)}


@tool
def get_shashtiamsa_analysis(state: ChartState) -> dict:
    """D60 detail for Lagna and grahas: sign, Shashtiamsa number and name, benefic/malefic nature, distance to the next boundary (birth-time sensitivity)."""
    ch = _chart(state)
    return {**_meta(ch), **E.shashtiamsa_analysis(ch)}


@tool
def get_trimsamsa_analysis(state: ChartState) -> dict:
    """D30 detail: Trimshamsa lord (Mars/Saturn/Jupiter/Mercury/Venus), deity and segment width for Lagna and grahas (Sun reads like Mars, Moon like Venus)."""
    ch = _chart(state)
    return {**_meta(ch), **E.trimsamsa_analysis(ch)}


@tool
def get_hora_analysis(state: ChartState) -> dict:
    """D2 detail per BPHS 7.13-16: each graha's hora (Sun/Moon), whether it is in its favourable hora, and the powerful-hora rule."""
    ch = _chart(state)
    return {**_meta(ch), **E.hora_analysis(ch)}


@tool
def get_planet_varga_report(state: ChartState, planet: str, vargas: Optional[List[Union[int, str]]] = None, method: str = "parashara") -> dict:
    """One graha (or Lagna/Rahu/Ketu) across all 16 vargas: sign, part, phase, deity/Shashtiamsa, dignity, vargottama, plus its Vimshopaka scores."""
    ch = _chart(state)
    return {**_meta(ch), **E.planet_report(ch, planet, parse_vargas(vargas), method)}


@tool
def get_bhava_lord_varga_check(state: ChartState) -> dict:
    """BPHS 7.7-8 check per house: is the house lord in a malefic Shashtiamsa (bhava diminishes) and in a good Shodashamsa (flourishes)?"""
    ch = _chart(state)
    return {**_meta(ch), **E.bhava_lord_check(ch)}


@tool
def compare_varga_methods(state: ChartState, varga: Union[int, str]) -> dict:
    """The same varga computed by every available scheme (Parashara, cyclic, even_reversed, somanatha) to see where schools disagree."""
    ch = _chart(state)
    return {**_meta(ch), **E.compare_methods(ch, parse_varga(varga))}


@tool
def get_full_varga_report(state: ChartState) -> dict:
    """Compact all-in-one summary: positions, 16-varga table, Vimshopaka (all schemes), vargottama, D60 and Hora highlights, caveats."""
    ch = _chart(state)
    d60 = E.shashtiamsa_analysis(ch)
    return {**_meta(ch), "positions": {b: dms(ch.lon[b]) for b in E.bodies(ch)},
            "shodashavarga_table": E.shodashavarga_table(ch)["table"],
            "vimshopaka_scores": E.vimshopaka_all(ch)["scores_out_of_20"],
            "vimshopaka_shodashavarga_ranking": E.vimshopaka(ch, "shodashavarga", detail=False)["ranking"],
            "vargottama_navamsa": E.vargottama(ch)["navamsa_vargottama"],
            "d60": {"benefic": d60["benefic"], "malefic": d60["malefic"]},
            "hora_favourable": [r["planet"] for r in E.hora_analysis(ch)["planets"] if r["in_favourable_hora"]],
            "caveats": K.LIMITS, "notes": ch.notes}


# --------------------------------------------------------------------------------------------------------------------
# Pushkara, Chara Karakas / Karakamsa, Upagrahas
# --------------------------------------------------------------------------------------------------------------------
@tool
def pushkara_reference() -> dict:
    """The 24 Pushkara Navamsa arcs (degrees, navamsa sign and lord, vargottama flag) and both Pushkara Bhaga degree tables."""
    return {"arcs": E.pushkara_arcs(), "pushkara_bhaga_tables": T.PUSHKARA_BHAGA,
            "note": "Pushkara = 'nourishing'. Planets in these navamsas/degrees are traditionally considered strengthened; Pushkara Bhaga is the arc ending at the listed degree."}


@tool
def get_pushkara_analysis(state: ChartState, bhaga_scheme: str = "element") -> dict:
    """Which of Lagna and the grahas fall in a Pushkara Navamsa and/or Pushkara Bhaga. bhaga_scheme: 'element' (21/14/24/7, default) or 'jataka_parijata' (per-sign list)."""
    ch = _chart(state)
    return {**_meta(ch), **E.pushkara_analysis(ch, bhaga_scheme)}


@tool
def get_chara_karakas(state: ChartState, scheme: str = "eight") -> dict:
    """Jaimini Chara Karakas (AK, AmK, BK, MK, PiK, PuK, GK, DK) by degree within sign, the Karakamsa (Atmakaraka's Navamsa sign), houses from Karakamsa in D9 and D1, and the Ishta Devata indicator.
    scheme: eight (Parashari, default) | seven | seven_pk_merged_mk | mixed."""
    ch = _chart(state)
    return {**_meta(ch), **E.chara_karakas(ch, scheme)}


@tool
def get_upagrahas(state: ChartState, vargas: Optional[List[Union[int, str]]] = None, gulika_part: str = "begin", mandi_part: str = "middle",
                  sunrise_convention: str = "hindu", include_solar: bool = True, method: str = "parashara") -> dict:
    """Gulika and Mandi (Saturn's portion of the day/night; needs birth data) plus the Sun-based upagrahas (Dhuma, Vyatipata, Parivesha, Indrachapa, Upaketu), each placed in the vargas (default the 16).
    gulika_part / mandi_part: begin | middle | end of Saturn's portion (defaults: Gulika begin, Mandi middle). sunrise_convention: hindu (default) | standard."""
    ch = _chart(state)
    out: dict = {**_meta(ch)}
    if ch.source == "ephemeris":
        out["gulika_mandi_details"] = U.gulika_mandi(ch, gulika_part, mandi_part, sunrise_convention)
    out.update(U.upagraha_vargas(ch, parse_vargas(vargas), method, gulika_part=gulika_part, mandi_part=mandi_part,
                                 sunrise_convention=sunrise_convention, include_solar=include_solar))
    return out
