"""High-level Arudha computations: every public function takes a BirthState (or raw signs) and returns plain JSON data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Optional

import arudha_core as C
import arudha_dasha as D
import arudha_yogas as Y
import arudha_ashtaka as AV
from arudha_core import ArudhaError, Chart, PLANETS, sign_ref, house_from, sign_at
from arudha_astro import (Sky, deg_str, ephemeris_in_use, jd_to_utc, nakshatra_of, resolve_time, sky_at, sunrise_jd, utc_to_jd)
from arudha_state import ArudhaOptions, BirthState

PLANET_ID = {"Mars": C.MARS, "Ketu": C.KETU, "Saturn": C.SATURN, "Rahu": C.RAHU}


# ---------------------------------------------------------------------------------------------------------
# bundle: everything derived once from the birth state
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Bundle:
    state: BirthState
    opts: ArudhaOptions
    jd: float
    sky: Sky
    d1: Chart
    chart: Chart
    tz: dict[str, Any]

    @property
    def asc(self) -> float:
        assert self.sky.asc is not None
        return self.sky.asc


def _d1_from_sky(sky: Sky) -> Chart:
    pos = {}
    for p in range(9):
        lon = sky.lon[p]
        retro = True if p in (C.RAHU, C.KETU) else sky.speed[p] < 0
        pos[p] = C.PlanetPos(int(lon // 30) % 12, lon % 30.0, retro)
    asc = sky.asc if sky.asc is not None else 0.0
    return Chart(int(asc // 30) % 12, pos, lagna_deg=asc % 30.0)


def _bundle_at(state: BirthState, jd: float, tz: dict[str, Any]) -> Bundle:
    o = state.options
    sky = sky_at(jd, o.ayanamsa, o.node_type, state.latitude, state.longitude)
    d1 = _d1_from_sky(sky)
    chart = C.varga_chart(d1, o.varga, sky.asc)
    return Bundle(state, o, jd, sky, d1, chart, tz)


@lru_cache(maxsize=64)
def _cached(fp: str) -> Bundle:
    state = BirthState.model_validate_json(fp)
    ti = resolve_time(state)
    tz = {"zone": ti.zone_name, "utc_offset_hours": ti.offset_hours, "source": ti.source, "utc": ti.utc.isoformat()}
    return _bundle_at(state, utc_to_jd(ti.utc), tz)


def bundle(state: BirthState) -> Bundle:
    return _cached(state.fingerprint())


def lord_kwargs(o: ArudhaOptions) -> dict[str, Any]:
    return {"mode": o.lordship, "scorpio": PLANET_ID.get(o.scorpio_lord) if o.scorpio_lord else None,
            "aquarius": PLANET_ID.get(o.aquarius_lord) if o.aquarius_lord else None}


def argala_opts(o: ArudhaOptions) -> C.ArgalaOptions:
    return C.ArgalaOptions(o.argala_secondary, o.argala_extended, o.argala_special_third, o.argala_ketu_reverse, o.argala_ketu_causes)


# ---------------------------------------------------------------------------------------------------------
# special lagnas (absolute longitudes)
# ---------------------------------------------------------------------------------------------------------
_RATES = {"Bhava Lagna": 0.25, "Hora Lagna": 0.5, "Ghati Lagna": 1.25}


def special_lagna_longitudes(b: Bundle, varnada_method: str = "bv_raman") -> dict[str, float]:
    st = b.state
    sr = sunrise_jd(b.jd, st.latitude, st.longitude, st.elevation_m)
    sun_sr = sky_at(sr, b.opts.ayanamsa, b.opts.node_type).lon[C.SUN]
    minutes = (b.jd - sr) * 1440.0
    out = {name: (sun_sr + minutes * rate) % 360.0 for name, rate in _RATES.items()}
    out["Sri Lagna"] = C.sri_lagna_lon(b.asc, b.sky.lon[C.MOON])
    il = C.indu_lagna(int(b.asc // 30), int(b.sky.lon[C.MOON] // 30))
    out["Indu Lagna"] = il["sign"]["index"] * 30.0 + b.sky.lon[C.MOON] % 30.0
    out["Varnada Lagna"] = C.varnada_lagna_lon(b.asc, out["Hora Lagna"], varnada_method)
    out["_sunrise_jd"] = sr
    out["_minutes_since_sunrise"] = minutes
    return out


def karakamsa_sign(b: Bundle) -> tuple[int, int]:
    """(Atmakaraka planet id, its navamsa sign) from the D1 degrees, honouring the karaka scheme."""
    ak = C.chara_karakas(b.d1, b.opts.karaka_scheme)[0]["planet"]
    pid = C.parse_planet(ak)
    return pid, C.varga_sign(b.d1.lon(pid), 9)


def resolve_ref(b: Bundle, ref: Any, rows: Optional[list[dict[str, Any]]] = None) -> tuple[int, str]:
    """Reference name -> (sign index in the working chart, label). AL, UL, A1..A12, Lagna, planet, Karakamsa, special lagna or a sign."""
    text = str(ref).strip()
    low = text.lower()
    ch = b.chart
    if low in ("lagna", "asc", "ascendant", "lagna (d1)"):
        return ch.lagna, "Lagna"
    if low in ("al", "arudha lagna", "a1", "pada lagna"):
        rows = rows or C.bhava_padas(ch, None, use_exceptions=b.opts.use_exceptions, **lord_kwargs(b.opts))
        return rows[0]["_final"], "AL (A1)"
    if low in ("ul", "upapada", "a12"):
        rows = rows or C.bhava_padas(ch, None, use_exceptions=b.opts.use_exceptions, **lord_kwargs(b.opts))
        return rows[11]["_final"], "UL (A12)"
    if low.startswith("a") and low[1:].isdigit() and 1 <= int(low[1:]) <= 12:
        n = int(low[1:])
        rows = rows or C.bhava_padas(ch, None, use_exceptions=b.opts.use_exceptions, **lord_kwargs(b.opts))
        return rows[n - 1]["_final"], f"A{n}"
    if low in ("karakamsa", "swamsa"):
        _, s = karakamsa_sign(b)
        return s, "Karakamsa"
    spl = {"hora lagna": "Hora Lagna", "hl": "Hora Lagna", "ghati lagna": "Ghati Lagna", "gl": "Ghati Lagna", "bhava lagna": "Bhava Lagna",
           "sri lagna": "Sri Lagna", "indu lagna": "Indu Lagna", "varnada lagna": "Varnada Lagna", "vl": "Varnada Lagna"}
    if low in spl:
        lon = special_lagna_longitudes(b)[spl[low]]
        return C.varga_sign(lon, b.opts.varga), spl[low]
    try:
        p = C.parse_planet(text)
        return ch.sign_of(p), PLANETS[p]
    except ArudhaError:
        pass
    s = C.parse_sign(ref)
    return s, C.SIGNS_EN[s]


def _pl(ps: list[int]) -> list[str]:
    return [PLANETS[p] for p in ps]


def _pada_signs(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {r["label"]: r["_final"] for r in rows}


# ---------------------------------------------------------------------------------------------------------
# chart
# ---------------------------------------------------------------------------------------------------------
def get_chart(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    ch = b.chart
    ks = C.chara_karakas(b.d1, b.opts.karaka_scheme)
    kmap = {r["planet"]: r["karaka"] for r in ks}
    rows = []
    for p in range(9):
        lon = b.sky.lon[p]
        pp = ch.planets[p]
        rows.append({
            "planet": PLANETS[p], "longitude": C.r4(lon), "position": f"{deg_str(lon)} {C.SIGNS_EN[int(lon // 30)]}",
            "retrograde": b.d1.planets[p].retro, "nakshatra": nakshatra_of(lon),
            "sign_in_chart": sign_ref(pp.sign), "house_from_lagna": house_from(ch.lagna, pp.sign),
            "dignity": C.dignity(p, pp.sign), "nature": C.nature_label(ch, p), "chara_karaka": kmap.get(PLANETS[p]),
        })
    return {
        "native": b.state.summary(), "time": b.tz, "ayanamsa": {"name": b.sky.ayanamsa_name, "value_deg": C.r4(b.sky.ayanamsa)},
        "node_type": b.opts.node_type, "ephemeris": ephemeris_in_use(), "chart": ch.label,
        "lagna": {"sign": sign_ref(ch.lagna), "longitude_d1": C.r4(b.asc), "position_d1": f"{deg_str(b.asc)} {C.SIGNS_EN[int(b.asc // 30)]}"},
        "planets": rows,
        "houses": [{"house": h, "sign": sign_ref(sign_at(ch.lagna, h)), "planets": _pl(ch.occupants(sign_at(ch.lagna, h)))} for h in range(1, 13)],
    }


# ---------------------------------------------------------------------------------------------------------
# bhava padas
# ---------------------------------------------------------------------------------------------------------
def _rows(b: Bundle, base: Optional[int] = None, **over: Any) -> list[dict[str, Any]]:
    kw = lord_kwargs(b.opts)
    kw.update(over.pop("lord", {}))
    ue = over.pop("use_exceptions", b.opts.use_exceptions)
    return C.bhava_padas(b.chart, base, use_exceptions=ue, **kw)


def pada_longitudes(b: Bundle, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """PVR Narasimha Rao degree-refined padas (D1): A = 2*L - B on equal houses cusped at the lagna degree, with the
    1st/7th house-span correction (-90 degrees). Informational; the sign-based pada remains the classical answer."""
    out = []
    for i, r in enumerate(rows):
        lord = C.parse_planet(r["lord"]["planet"])
        B = b.asc + 30.0 * i
        L = b.sky.lon[lord]
        A = (2 * L - B) % 360.0
        S = B - 15.0
        delta = (A - S) % 360.0
        shifted = (0 <= delta < 30) or (180 <= delta < 210)
        if shifted and b.opts.use_exceptions:
            A = (A - 90.0) % 360.0
        out.append({"label": r["label"], "longitude": C.r4(A), "position": f"{deg_str(A)} {C.SIGNS_EN[int(A // 30)]}",
                    "sign_differs_from_classical_pada": int(A // 30) != r["_final"], "exception_shift_applied": shifted and b.opts.use_exceptions})
    return out


def parse_base(b: Bundle, base: Optional[str]) -> tuple[Optional[int], str]:
    if base is None or str(base).strip().lower() in ("", "lagna"):
        return None, "Lagna"
    s, label = resolve_ref(b, base)
    return s, label


def get_bhava_padas(state: BirthState, base: Optional[str] = None, include_longitudes: bool = False) -> dict[str, Any]:
    b = bundle(state)
    base_sign, base_label = parse_base(b, base)
    rows = _rows(b, base_sign)
    ref = b.chart.lagna if base_sign is None else base_sign
    al = rows[0]["_final"]
    out_rows = []
    for r in rows:
        r2 = C.strip_private(dict(r))
        r2["pada_house_from_base"] = house_from(ref, r["_final"])
        r2["pada_house_from_lagna"] = house_from(b.chart.lagna, r["_final"])
        r2["pada_house_from_AL"] = house_from(al, r["_final"])
        r2["planets_in_pada"] = _pl(b.chart.occupants(r["_final"]))
        out_rows.append(r2)
    res = {
        "chart": b.chart.label, "base": base_label, "base_sign": sign_ref(ref),
        "settings": {"lordship": b.opts.lordship, "use_exceptions": b.opts.use_exceptions, "ayanamsa": b.opts.ayanamsa},
        "padas": out_rows, "summary": {r["label"]: C.SIGN_ABBR[r["_final"]] for r in rows},
        "sensitivity": _sensitivity(b, base_sign),
    }
    if include_longitudes:
        if b.opts.varga != 1 or base_sign is not None:
            res["pada_longitudes_note"] = "Pada longitudes are only given for the D1 chart counted from the lagna."
        else:
            res["pada_longitudes_pvr"] = pada_longitudes(b, rows)
    return res


def _sensitivity(b: Bundle, base_sign: Optional[int]) -> dict[str, Any]:
    """Which padas change under the other common school choices."""
    main = _rows(b, base_sign)
    variants = {
        "classical_lordship_(Mars/Saturn_only)": _rows(b, base_sign, lord={"mode": "classical", "scorpio": None, "aquarius": None}),
        "no_1st_7th_exception": _rows(b, base_sign, use_exceptions=False),
    }
    diffs = {}
    for name, rows in variants.items():
        d = [{"pada": m["label"], "this_run": C.SIGN_ABBR[m["_final"]], "alternative": C.SIGN_ABBR[v["_final"]]} for m, v in zip(main, rows) if m["_final"] != v["_final"]]
        diffs[name] = d
    ties = [r["label"] for r in main if r["lord"].get("tie")]
    return {"differences_under_alternatives": diffs, "unresolved_ties": ties,
            "note": "Empty lists mean the pada does not depend on that choice for this chart."}


# ---------------------------------------------------------------------------------------------------------
# arudha lagna
# ---------------------------------------------------------------------------------------------------------
def _close_to_boundary(lon: float, tol: float = 1.0) -> bool:
    d = lon % 30.0
    return d < tol or d > 30.0 - tol


def get_arudha_lagna(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    ch = b.chart
    rows = _rows(b)
    al = rows[0]
    als = al["_final"]
    lord_p = C.parse_planet(al["lord"]["planet"])
    lord_sign = ch.sign_of(lord_p)
    alt = {}
    for name, r in {"classical_lordship": _rows(b, lord={"mode": "classical", "scorpio": None, "aquarius": None})[0],
                    "without_exception": _rows(b, use_exceptions=False)[0]}.items():
        alt[name] = {"sign": sign_ref(r["_final"]), "differs": r["_final"] != als}
    flags = []
    if _close_to_boundary(b.asc):
        flags.append("Lagna is within 1 degree of a sign boundary: verify the birth time (see get_birth_time_sensitivity).")
    if _close_to_boundary(b.sky.lon[lord_p]):
        flags.append(f"Lagna lord {PLANETS[lord_p]} is within 1 degree of a sign boundary.")
    if al["lord"].get("tie"):
        flags.append("Lordship of Scorpio/Aquarius could not be separated by the strength rules.")
    if any(v["differs"] for v in alt.values()):
        flags.append("The Arudha Lagna changes under another school's convention (see `alternatives`).")
    infl = C.influences_on_sign(ch, als)
    return {
        "native": b.state.summary(), "chart": ch.label,
        "lagna": sign_ref(ch.lagna),
        "arudha_lagna": {
            "sign": sign_ref(als), "house_from_lagna": house_from(ch.lagna, als),
            "calculation": C.strip_private({k: al[k] for k in ("house_sign", "lord", "lord_house_from_house", "count_house_to_lord", "count_lord_to_pada", "raw_sign", "raw_house_from_house", "exception_applied")}),
            "rule": "Count from the lagna to its lord, count the same number again from the lord; a result in the lagna itself or its 7th is moved to the 10th from it.",
        },
        "alternatives": alt,
        "lagna_lord": {"planet": PLANETS[lord_p], "sign": sign_ref(lord_sign), "house_from_lagna": house_from(ch.lagna, lord_sign),
                       "house_from_AL": house_from(als, lord_sign), "dignity": C.dignity(lord_p, lord_sign)},
        "al_surroundings": {"planets_in_AL": _pl(infl["occupying"]), "rashi_drishti_on_AL_from": _pl(infl["aspecting"]),
                            "signs_aspected_by_AL": [C.SIGN_ABBR[s] for s in C.rashi_drishti_targets(als)]},
        "al_position_quality": {"house_from_lagna": house_from(ch.lagna, als),
                                "in_kendra_or_trikona_from_lagna": house_from(ch.lagna, als) in (1, 4, 5, 7, 9, 10),
                                "note": "With the exceptions applied the AL can only be the 3rd, 4th, 5th, 9th, 10th or 11th from the lagna."},
        "flags": flags,
    }


# ---------------------------------------------------------------------------------------------------------
# graha arudhas
# ---------------------------------------------------------------------------------------------------------
def get_graha_arudhas(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    rows = C.graha_arudhas(b.chart, b.opts.use_exceptions)
    al = _rows(b)[0]["_final"]
    out = []
    for r in rows:
        r2 = C.strip_private(dict(r))
        r2["pada_house_from_lagna"] = house_from(b.chart.lagna, r["_final"])
        r2["pada_house_from_AL"] = house_from(al, r["_final"])
        out.append(r2)
    rahu, ketu = rows[C.RAHU]["_final"], rows[C.KETU]["_final"]
    return {"chart": b.chart.label, "graha_arudhas": out, "summary": {r["planet"]: C.SIGN_ABBR[r["_final"]] for r in rows},
            "checks": {"rahu_and_ketu_padas_share_a_sign": rahu == ketu},
            "method": "Count from the planet's sign to the sign it owns (stronger one when it owns two), then the same distance again; 1st/7th exception applies. Rahu uses Aquarius, Ketu Scorpio."}


# ---------------------------------------------------------------------------------------------------------
# upapada
# ---------------------------------------------------------------------------------------------------------
def _sign_block(b: Bundle, sign: int, ref: Optional[int] = None) -> dict[str, Any]:
    ch = b.chart
    lord = C.resolve_lord(ch, sign, **lord_kwargs(b.opts))
    d = {"sign": sign_ref(sign), "planets": _pl(ch.occupants(sign)), "rashi_drishti_from": _pl(C.planets_aspecting_sign(ch, sign)),
         "lord": PLANETS[lord.planet], "lord_sign": sign_ref(ch.sign_of(lord.planet)), "lord_dignity": C.dignity(lord.planet, ch.sign_of(lord.planet))}
    if ref is not None:
        d["lord_house_from_reference"] = house_from(ref, ch.sign_of(lord.planet))
    return d


def get_upapada(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    ch = b.chart
    rows = _rows(b)
    ul, a7, al = rows[11]["_final"], rows[6]["_final"], rows[0]["_final"]
    ul_lord = C.parse_planet(rows[11]["lord"]["planet"])
    dk = C.chara_karakas(b.d1, 8 if b.opts.karaka_scheme == 8 else 7)[-1]
    dk_p = C.parse_planet(dk["planet"])
    dk_sign = ch.sign_of(dk_p)
    s2, s7, s8 = sign_at(ul, 2), sign_at(ul, 7), sign_at(ul, 8)
    notes = []
    lh = house_from(ul, ch.sign_of(ul_lord))
    if lh in (6, 8, 12):
        notes.append(f"UL lord {PLANETS[ul_lord]} is {lh}th from UL (Rath school: read as complications around the first marriage).")
    mal2 = [p for p in ch.occupants(s2) if not C.is_benefic(ch, p)]
    if mal2:
        notes.append(f"Malefic(s) {', '.join(_pl(mal2))} in the 2nd from UL (stress on the continuity of marriage in the Rath school).")
    combos = [(C.SATURN, C.RAHU), (C.VENUS, C.KETU), (C.MERCURY, C.RAHU), (C.JUPITER, C.RAHU), (C.MERCURY, C.MARS)]
    occ2 = set(ch.occupants(s2))
    ch30 = []
    for a_, b_ in combos:
        if a_ in occ2 and b_ in occ2:
            if (a_, b_) == (C.MERCURY, C.MARS) and s2 in (2, 5, 0, 7):
                continue  # only counts outside the signs of Mercury and Mars
            ch30.append({"condition": f"{PLANETS[a_]} with {PLANETS[b_]} in the 2nd from UL", "source": "BPHS ch. 30 (Upapada): an affliction of the spouse's longevity/health"})
    lord7 = C.resolve_lord(ch, s7, **lord_kwargs(b.opts)).planet
    s_l7 = ch.sign_of(lord7)
    for node in (C.RAHU, C.KETU):
        if ch.sign_of(node) == sign_at(s_l7, 2):
            ch30.append({"condition": f"{PLANETS[node]} in the 2nd from the lord of the 7th from UL ({PLANETS[lord7]})", "source": "BPHS ch. 30 (Upapada)"})
    ketu_link = []
    ul_lord_sign = ch.sign_of(ul_lord)
    for nm, tgt in (("UL", ul), ("UL lord", ul_lord_sign)):
        if ch.sign_of(C.KETU) == tgt:
            ketu_link.append(f"Ketu conjunct {nm}")
        if tgt in C.rashi_drishti_targets(ch.sign_of(C.KETU)):
            ketu_link.append(f"Ketu rashi-drishti on {nm}")
    if ketu_link:
        ch30.append({"condition": "; ".join(ketu_link), "source": "Rath's school: observed to deny or delay marriage (stated as an observation, not a sutra)"})
    fam = {"7th from UL": _pl(ch.occupants(s7)), "12th from UL": _pl(ch.occupants(sign_at(ul, 12)))}
    return {
        "native": b.state.summary(), "chart": ch.label,
        "bphs_ch30_and_rath_conditions": ch30,
        "jaimini_1_4_conditions": Y.upapada_js14(ch, ul, lord_kwargs(b.opts), C.parse_planet(C.chara_karakas(b.d1, b.opts.karaka_scheme)[0]["planet"])),
        "planets_7th_12th_from_UL": {**fam, "note": "Rath: planets in the 7th/12th from UL are read for strain with the spouse's family (e.g. Sun = father-in-law)."},
        "upapada": {
            "sign": sign_ref(ul), "house_from_lagna": house_from(ch.lagna, ul),
            "calculation": C.strip_private({k: rows[11][k] for k in ("house_sign", "lord", "count_house_to_lord", "count_lord_to_pada", "raw_sign", "raw_house_from_house", "exception_applied")}),
            "possible_houses_from_lagna": [2, 3, 4, 8, 9, 10],
            "ul_sign_details": _sign_block(b, ul, ul),
            "ul_lord_house_from_UL": lh,
        },
        "second_from_UL": {**_sign_block(b, s2, ul), "reads": "sustenance / continuity of the marriage"},
        "seventh_from_UL": {**_sign_block(b, s7, ul), "reads": "the spouse as a partner"},
        "eighth_from_UL": {**_sign_block(b, s8, ul), "reads": "longevity of the marriage; 7th from the 2nd, hence the house of a second marriage (Rath)"},
        "dara_pada_A7": {"sign": sign_ref(a7), "house_from_lagna": house_from(ch.lagna, a7), "relation_to_UL": C.mutual_relation(ul, a7),
                         "relation_to_AL": C.mutual_relation(al, a7), "planets": _pl(ch.occupants(a7))},
        "darakaraka": {"planet": dk["planet"], "sign": sign_ref(dk_sign), "house_from_UL": house_from(ul, dk_sign), "house_from_lagna": house_from(ch.lagna, dk_sign)},
        "relation_UL_to_AL": C.mutual_relation(al, ul),
        "argala_on_UL": C.argala_on(ch, ul, argala_opts(b.opts)),
        "reading_aids": notes,
        "caveat": "Reading aids restate rules from the Rath/Jaimini tradition; they are not verified predictions.",
    }


# ---------------------------------------------------------------------------------------------------------
# relationships and AL based facts
# ---------------------------------------------------------------------------------------------------------
def get_arudha_relationships(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    ch = b.chart
    rows = _rows(b)
    ps = _pada_signs(rows)
    al, a7, ul = ps["A1"], ps["A7"], ps["A12"]
    kp, ks = karakamsa_sign(b)
    pairs = {"AL-A7": (al, a7), "AL-A10": (al, ps["A10"]), "AL-A11": (al, ps["A11"]), "A2-A11": (ps["A2"], ps["A11"]), "AL-UL": (al, ul),
             "A7-UL": (a7, ul), "Lagna-AL": (ch.lagna, al), "Lagna-UL": (ch.lagna, ul), "Karakamsa-AL": (ks, al), "Lagna-Karakamsa": (ch.lagna, ks)}
    pair_out = {k: C.mutual_relation(*v) for k, v in pairs.items()}
    eleven = sign_at(al, 11)
    six = sign_at(al, 6)
    inf11 = C.influences_on_sign(ch, eleven)
    inf6 = C.influences_on_sign(ch, six)
    ben11 = [p for p in set(inf11["occupying"] + inf11["aspecting"]) if C.is_benefic(ch, p)]
    mal11 = [p for p in set(inf11["occupying"] + inf11["aspecting"]) if not C.is_benefic(ch, p)]
    mal6 = [p for p in set(inf6["occupying"] + inf6["aspecting"]) if not C.is_benefic(ch, p)]
    facts = []
    rel = pair_out["AL-A7"]
    if any(k in rel["kinds"] for k in ("kendra", "trikona", "3/11 (upachaya link)")):
        facts.append({"fact": "AL and Dara Pada (A7) are in mutual kendra/trikona or 3rd/11th from each other",
                      "tradition": "Raja yoga condition from Jaimini's padas (quoted in Rath's school and standard Raja yoga surveys)", "relation": rel["pair"]})
    if house_from(ch.lagna, al) in (1, 4, 5, 7, 9, 10):
        facts.append({"fact": "AL is in a kendra/trikona from the lagna", "tradition": "Listed as a prosperity condition in Jaimini-based yoga lists (J. Mani Manjusha)"})
    if inf11["occupying"] or inf11["aspecting"]:
        facts.append({"fact": f"11th from AL ({C.SIGN_ABBR[eleven]}) is influenced by {', '.join(_pl(sorted(set(inf11['occupying'] + inf11['aspecting']))))}",
                      "tradition": "Jaimini Sutras 1.3.2-5: benefics there = gains by fair means, malefics = questionable means"})
    if mal11 and mal6:
        common = [p for p in mal11 if p in mal6]
        if common:
            facts.append({"fact": f"Malefic(s) {', '.join(_pl(common))} influence both the 11th and the 6th from AL", "tradition": "Jaimini: income from questionable sources (as commented by Rath's school)"})
    return {
        "chart": ch.label, "padas": {k: sign_ref(v) for k, v in ps.items()},
        "padas_house_from_lagna": {k: house_from(ch.lagna, v) for k, v in ps.items()},
        "padas_house_from_AL": {k: house_from(al, v) for k, v in ps.items()},
        "pairs": pair_out,
        "planets_by_reference": {"Lagna": C.planet_positions_from(ch, ch.lagna), "AL": C.planet_positions_from(ch, al), "UL": C.planet_positions_from(ch, ul)},
        "houses_from_AL": C.houses_from_reference(ch, al),
        "houses_from_UL": C.houses_from_reference(ch, ul),
        "income_indicators_from_AL": {"eleventh": {"sign": sign_ref(eleven), **{k: _pl(v) for k, v in inf11.items()}, "benefic": _pl(ben11), "malefic": _pl(mal11)},
                                       "sixth": {"sign": sign_ref(six), **{k: _pl(v) for k, v in inf6.items()}}},
        "karakamsa": {"atmakaraka": PLANETS[kp], "sign": sign_ref(ks)},
        "classical_facts_present": facts,
        "caveat": "Entries in `classical_facts_present` state a classical condition that holds in this chart; they are not predictions.",
    }


# ---------------------------------------------------------------------------------------------------------
# argala / rashi drishti
# ---------------------------------------------------------------------------------------------------------
def get_argala(state: BirthState, reference: str = "AL", summary_of_key_points: bool = True) -> dict[str, Any]:
    b = bundle(state)
    rows = _rows(b)
    sign, label = resolve_ref(b, reference, rows)
    res = C.argala_on(b.chart, sign, argala_opts(b.opts))
    out = {"chart": b.chart.label, "reference": label, **res}
    if summary_of_key_points:
        out["key_points_summary"] = {}
        for nm, s in (("Lagna", b.chart.lagna), ("AL", rows[0]["_final"]), ("UL", rows[11]["_final"]), ("A7", rows[6]["_final"]), ("A10", rows[9]["_final"])):
            out["key_points_summary"][nm] = C.argala_on(b.chart, s, argala_opts(b.opts))["net_summary"]
    return out


def get_rashi_drishti(state: BirthState, reference: str = "AL", full_grid: bool = False) -> dict[str, Any]:
    b = bundle(state)
    rows = _rows(b)
    sign, label = resolve_ref(b, reference, rows)
    ch = b.chart
    res = {
        "chart": ch.label, "reference": label, "sign": sign_ref(sign),
        "planets_in_sign": _pl(ch.occupants(sign)),
        "aspected_by_signs": [C.SIGN_ABBR[s] for s in C.signs_aspecting(sign)],
        "planets_aspecting": [{"planet": PLANETS[p], "from_sign": C.SIGN_ABBR[ch.sign_of(p)]} for p in C.planets_aspecting_sign(ch, sign)],
        "signs_aspected_by_this_sign": [C.SIGN_ABBR[s] for s in C.rashi_drishti_targets(sign)],
        "planets_aspected_by_this_sign": _pl(C.planets_aspected_from(ch, sign)),
        "rule": "Movable signs aspect fixed signs except the adjacent one; fixed aspect movable except the adjacent one; dual aspect the other dual signs (Jaimini Upadesa Sutras 1.1.2-3).",
    }
    if full_grid:
        res["grid"] = {C.SIGNS_EN[s]: [C.SIGNS_EN[t] for t in C.rashi_drishti_targets(s)] for s in range(12)}
    return res


# ---------------------------------------------------------------------------------------------------------
# karakas, vargas, special lagnas
# ---------------------------------------------------------------------------------------------------------
def get_chara_karakas(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    rows = _rows(b)
    al = rows[0]["_final"]
    ks7 = C.chara_karakas(b.d1, b.opts.karaka_scheme)
    pid, ksign = karakamsa_sign(b)
    ch9 = C.varga_chart(b.d1, 9, b.asc)
    return {
        "scheme": b.opts.karaka_scheme, "karakas": ks7,
        "karakamsa": {"atmakaraka": PLANETS[pid], "navamsa_sign": sign_ref(ksign), "house_from_D1_lagna": house_from(b.d1.lagna, ksign),
                      "house_from_AL": house_from(al, ksign) if b.opts.varga == 1 else None,
                      "d1_planets_in_karakamsa_sign": _pl(b.d1.occupants(ksign)), "d1_rashi_drishti_on_karakamsa_from": _pl(C.planets_aspecting_sign(b.d1, ksign)),
                      "navamsa_planets_in_karakamsa": _pl(ch9.occupants(ksign)),
                      "twelfth_from_karakamsa": {"sign": sign_ref(sign_at(ksign, 12)), "planets_d1": _pl(b.d1.occupants(sign_at(ksign, 12)))}},
        "karakamsa_readings": Y.karakamsa_readings(b.d1, ch9, pid, ksign),
        "note": "Karakamsa = navamsa sign of the Atmakaraka. Rahu uses 30 minus its degrees in the 8-karaka scheme. Readings are curated from Jaimini 1.2; health and bodily-defect sutras are intentionally not mechanised.",
    }


def get_arudha_vargas(state: BirthState, vargas: Optional[list[int]] = None, full: bool = False) -> dict[str, Any]:
    b = bundle(state)
    vargas = vargas or [1, 9, 10, 12]
    out = {}
    for n in vargas:
        if n not in C.SUPPORTED_VARGAS:
            raise ArudhaError(f"D{n} unsupported; use {list(C.SUPPORTED_VARGAS)}")
        ch = C.varga_chart(b.d1, n, b.asc)
        rows = C.bhava_padas(ch, None, use_exceptions=b.opts.use_exceptions, **lord_kwargs(b.opts))
        item = {"name": C.VARGA_NAMES[n], "lagna": sign_ref(ch.lagna), "AL": sign_ref(rows[0]["_final"]), "A7": sign_ref(rows[6]["_final"]), "UL": sign_ref(rows[11]["_final"]),
                "AL_house_from_lagna": house_from(ch.lagna, rows[0]["_final"]), "UL_house_from_lagna": house_from(ch.lagna, rows[11]["_final"]),
                "planets": {PLANETS[p]: C.SIGN_ABBR[ch.sign_of(p)] for p in range(9)}}
        if full:
            item["padas"] = {r["label"]: C.SIGN_ABBR[r["_final"]] for r in rows}
        out[f"D{n}"] = item
    return {"vargas": out, "note": "Parashara divisional charts; arudhas are computed inside each varga with the same lordship rules."}


def get_special_lagnas(state: BirthState, varnada_method: str = "bv_raman") -> dict[str, Any]:
    b = bundle(state)
    lons = special_lagna_longitudes(b, varnada_method)
    out = {}
    for name, lon in lons.items():
        if name.startswith("_"):
            continue
        s = int(lon // 30)
        out[name] = {"longitude": C.r4(lon), "position": f"{deg_str(lon)} {C.SIGNS_EN[s]}", "sign": sign_ref(s), "house_from_lagna": house_from(b.d1.lagna, s),
                     "sign_in_selected_chart": sign_ref(C.varga_sign(lon, b.opts.varga))}
    return {"special_lagnas": out, "minutes_since_sunrise": C.r4(lons["_minutes_since_sunrise"]), "sunrise_utc": jd_to_utc(lons["_sunrise_jd"]).isoformat(),
            "method": "Bhava/Hora/Ghati lagna advance from the Sun at sunrise by 15/30/75 degrees per hour; Sri lagna = lagna + (Moon's nakshatra fraction x 360); Indu lagna by kalas of the 9th lords; Varnada from lagna and Hora lagna."}


# ---------------------------------------------------------------------------------------------------------
# transits and dasha links
# ---------------------------------------------------------------------------------------------------------
def _linked(ch: Chart, planet_sign: int, target: int) -> list[str]:
    kinds = []
    if planet_sign == target:
        kinds.append("conjunct")
    if target in C.rashi_drishti_targets(planet_sign):
        kinds.append("rashi drishti")
    return kinds


def get_arudha_transits(state: BirthState, on_date: Optional[str] = None) -> dict[str, Any]:
    b = bundle(state)
    if on_date:
        try:
            local = datetime.fromisoformat(on_date)
        except ValueError as exc:
            raise ArudhaError("on_date must be YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS") from exc
        ti = resolve_time(b.state, local)
        jd = utc_to_jd(ti.utc)
    else:
        jd = utc_to_jd(datetime.now(tz=__import__("datetime").timezone.utc))
    o = b.opts
    sky = sky_at(jd, o.ayanamsa, o.node_type)
    tpos = {p: C.varga_sign(sky.lon[p], o.varga) for p in range(9)}
    rows = _rows(b)
    ps = _pada_signs(rows)
    targets = {"Lagna": b.chart.lagna, "AL": ps["A1"], "UL": ps["A12"], "A7": ps["A7"], "A10": ps["A10"]}
    transit = []
    for p in range(9):
        transit.append({"planet": PLANETS[p], "sign": sign_ref(tpos[p]), "longitude": C.r4(sky.lon[p]),
                        "house_from": {k: house_from(v, tpos[p]) for k, v in targets.items()}})
    links = {}
    for k, t in targets.items():
        links[k] = {PLANETS[p]: _linked(b.chart, tpos[p], t) for p in range(9) if _linked(b.chart, tpos[p], t)}
    both = {k: (C.JUPITER in [C.parse_planet(n) for n in v] and C.SATURN in [C.parse_planet(n) for n in v]) for k, v in links.items()}
    return {"transit_utc": jd_to_utc(jd).isoformat(), "chart": b.chart.label, "targets": {k: sign_ref(v) for k, v in targets.items()},
            "transit_positions": transit, "links_to_targets": links, "jupiter_and_saturn_both_linked": both,
            "note": "Links are by sign: conjunction (same sign) or Jaimini rashi drishti. Facts only; interpretation is left to the reader."}


def analyze_dasha_vs_arudha(state: BirthState, signs: Optional[list[str]] = None, planets: Optional[list[str]] = None) -> dict[str, Any]:
    """Relate dasha signs (e.g. from Chara/Narayana dasha) or dasha lords to AL, UL, A7 and the lagna."""
    b = bundle(state)
    ch = b.chart
    rows = _rows(b)
    ps = _pada_signs(rows)
    targets = {"Lagna": ch.lagna, "AL": ps["A1"], "UL": ps["A12"], "A7": ps["A7"]}
    lords = {"AL": PLANETS[C.parse_planet(rows[0]["lord"]["planet"])], "UL": PLANETS[C.parse_planet(rows[11]["lord"]["planet"])]}
    res: dict[str, Any] = {"targets": {k: sign_ref(v) for k, v in targets.items()}, "lords_of_AL_UL": lords, "signs": [], "planets": []}
    for s_in in signs or []:
        s = C.parse_sign(s_in)
        res["signs"].append({"sign": sign_ref(s), "house_from": {k: house_from(v, s) for k, v in targets.items()},
                             "link_to": {k: _linked(ch, s, v) for k, v in targets.items() if _linked(ch, s, v)},
                             "is_7th_from_UL": house_from(ps["A12"], s) == 7, "planets_in_sign": _pl(ch.occupants(s))})
    for p_in in planets or []:
        p = C.parse_planet(p_in)
        s = ch.sign_of(p)
        res["planets"].append({"planet": PLANETS[p], "sign": sign_ref(s), "house_from": {k: house_from(v, s) for k, v in targets.items()},
                               "link_to": {k: _linked(ch, s, v) for k, v in targets.items() if _linked(ch, s, v)},
                               "is_lord_of": [k for k, n in lords.items() if n == PLANETS[p]],
                               "signs_owned": [sign_ref(x) for x in C.OWNED_SIGNS[p]]})
    return res


# ---------------------------------------------------------------------------------------------------------
# birth time sensitivity
# ---------------------------------------------------------------------------------------------------------
def get_birth_time_sensitivity(state: BirthState, window_minutes: int = 60, step_minutes: int = 1) -> dict[str, Any]:
    if not (1 <= step_minutes <= 60 and 1 <= window_minutes <= 720):
        raise ArudhaError("window_minutes must be 1..720 and step_minutes 1..60")
    b0 = bundle(state)
    ti = resolve_time(state)
    base_jd = utc_to_jd(ti.utc)
    sig0 = None
    timeline = []
    for off in range(-window_minutes, window_minutes + 1, step_minutes):
        b = _bundle_at(state, base_jd + off / 1440.0, b0.tz)
        rows = C.bhava_padas(b.chart, None, use_exceptions=b.opts.use_exceptions, **lord_kwargs(b.opts))
        sig = (b.chart.lagna, tuple(r["_final"] for r in rows))
        if off == 0:
            sig0 = sig
        timeline.append((off, sig))
    assert sig0 is not None

    def first_change(direction: int, idx: Optional[int]) -> Optional[dict[str, Any]]:
        seq = [t for t in timeline if (t[0] > 0 if direction > 0 else t[0] < 0)]
        seq = sorted(seq, key=lambda t: t[0] if direction > 0 else -t[0])
        for off, sig in seq:
            cur = sig[0] if idx is None else sig[1][idx]
            base = sig0[0] if idx is None else sig0[1][idx]
            if cur != base:
                return {"minutes_from_birth_time": off, "new_sign": C.SIGNS_EN[cur]}
        return None

    keys = [("Lagna", None), ("AL", 0), ("A7", 6), ("UL", 11)]
    stab = {}
    for name, idx in keys:
        lo, hi = first_change(-1, idx), first_change(1, idx)
        stab[name] = {"current_sign": C.SIGNS_EN[sig0[0] if idx is None else sig0[1][idx]], "changes_earlier": lo, "changes_later": hi,
                      "stable_for_whole_window": lo is None and hi is None}
    all_pada_change = [off for off, sig in timeline if sig[1] != sig0[1]]
    return {"window_minutes": window_minutes, "step_minutes": step_minutes, "stability": stab,
            "any_pada_changes_within_window": bool(all_pada_change),
            "earliest_offset_with_any_pada_change": min(all_pada_change, key=abs) if all_pada_change else None,
            "use": "If the AL/UL changes a few minutes either side of the recorded time, the birth time needs rectification before reading them."}


# ---------------------------------------------------------------------------------------------------------
# calculation from bare signs (no ephemeris)
# ---------------------------------------------------------------------------------------------------------
def arudhas_from_signs(lagna: str, planets: dict[str, str], degrees: Optional[dict[str, float]] = None, options: Optional[ArudhaOptions] = None) -> dict[str, Any]:
    o = options or ArudhaOptions()
    ch = C.chart_from_signs(lagna, planets, degrees)
    rows = C.bhava_padas(ch, None, use_exceptions=o.use_exceptions, **lord_kwargs(o))
    ps = _pada_signs(rows)
    return {"lagna": sign_ref(ch.lagna), "planet_signs": ch.to_signs(),
            "padas": [C.strip_private(r) for r in rows], "summary": {k: C.SIGN_ABBR[v] for k, v in ps.items()},
            "graha_arudhas": {r["planet"]: C.SIGN_ABBR[r["_final"]] for r in C.graha_arudhas(ch, o.use_exceptions)},
            "argala_on_AL": C.argala_on(ch, ps["A1"], argala_opts(o))["net_summary"],
            "argala_on_UL": C.argala_on(ch, ps["A12"], argala_opts(o))["net_summary"]}


# ---------------------------------------------------------------------------------------------------------
# AL yogas
# ---------------------------------------------------------------------------------------------------------
def get_arudha_yogas(state: BirthState) -> dict[str, Any]:
    b = bundle(state)
    rows = _rows(b)
    ak = C.parse_planet(C.chara_karakas(b.d1, b.opts.karaka_scheme)[0]["planet"])
    extras: dict[str, int] = {"karakamsa": karakamsa_sign(b)[1]}
    if b.opts.varga == 1:
        extras["navamsa_lagna"] = C.varga_sign(b.asc, 9)
        extras["drekkana_lagna"] = C.varga_sign(b.asc, 3)
        try:
            sl = special_lagna_longitudes(b)
            extras["hora"] = int(sl["Hora Lagna"] // 30)
            extras["ghati"] = int(sl["Ghati Lagna"] // 30)
        except ArudhaError:
            pass  # polar day/night: the sutras that need Hora/Ghati lagna are skipped
    res = Y.arudha_yogas(b.chart, rows, lord_kwargs(b.opts), argala_opts(b.opts), ak, extras)
    return {"chart": b.chart.label, "AL": sign_ref(rows[0]["_final"]), "UL": sign_ref(rows[11]["_final"]), **res}


# ---------------------------------------------------------------------------------------------------------
# sign dashas read against the arudhas
# ---------------------------------------------------------------------------------------------------------
_YEAR_DAYS = {"tropical": 365.24219, "sidereal": 365.25636, "savana": 360.0, "gregorian": 365.2425}


def _fmt(b: Bundle, years: float, year_days: float) -> str:
    jd = b.jd + years * year_days
    u = jd_to_utc(jd) + timedelta(hours=b.tz["utc_offset_hours"])
    return u.strftime("%Y-%m-%d %H:%M")


def _annotate(b: Bundle, sign: int, targets: dict[str, int]) -> dict[str, Any]:
    ch = b.chart
    return {"house_from": {k: house_from(v, sign) for k, v in targets.items()},
            "link_to": {k: _linked(ch, sign, v) for k, v in targets.items() if _linked(ch, sign, v)},
            "is_7th_from_UL": house_from(targets["UL"], sign) == 7, "planets_in_sign": _pl(ch.occupants(sign))}


def _dasha_core(state: BirthState, system: str, method: str, on_date: Optional[str], antardasha: str, cycles: int, year_type: str) -> dict[str, Any]:
    if year_type not in _YEAR_DAYS:
        raise ArudhaError(f"year_type must be one of {list(_YEAR_DAYS)}")
    if antardasha not in ("current", "all", "none"):
        raise ArudhaError("antardasha must be 'current', 'all' or 'none'")
    if cycles not in (1, 2):
        raise ArudhaError("cycles must be 1 or 2")
    b = bundle(state)
    ch = b.chart
    lk = lord_kwargs(b.opts)
    rows = _rows(b)
    ps = _pada_signs(rows)
    targets = {"Lagna": ch.lagna, "AL": ps["A1"], "UL": ps["A12"], "A7": ps["A7"]}
    res = D.narayana(ch, lk, method) if system == "narayana" else D.chara_knrao(ch, lk)
    yd = _YEAR_DAYS[year_type]
    if on_date:
        try:
            local = datetime.fromisoformat(on_date)
        except ValueError as exc:
            raise ArudhaError("on_date must be YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS") from exc
        jd_now = utc_to_jd(resolve_time(b.state, local).utc)
    else:
        jd_now = utc_to_jd(datetime.now(tz=__import__("datetime").timezone.utc))
    age_now = (jd_now - b.jd) / yd
    periods = [p for p in res["periods"] if p["cycle"] <= cycles and p["years"] > 0]
    out_periods = []
    running = None
    for p in periods:
        s_idx = p["sign"]["index"]
        item = {"sign": p["sign"], "cycle": p["cycle"], "years": round(p["years"], 3), "start": _fmt(b, p["start_years"], yd), "end": _fmt(b, p["start_years"] + p["years"], yd),
                "age_at_start": round(p["start_years"], 2), "length_basis": p["length_basis"], **_annotate(b, s_idx, targets)}
        if system == "narayana":
            lord = C.parse_planet(p["length_basis"]["lord"])
            ls = ch.sign_of(lord)
            bh = C.arudha_from(s_idx, ls, b.opts.use_exceptions)
            item["paka_rasi"] = {"sign": sign_ref(ls), "house_from_lagna": house_from(ch.lagna, ls)}
            item["bhoga_arudha"] = {"sign": bh["pada_sign"], "house_from_AL": house_from(targets["AL"], bh["_final"])}
        is_run = p["start_years"] <= age_now < p["start_years"] + p["years"]
        if is_run:
            running = p
            item["running"] = True
        if antardasha == "all" or (antardasha == "current" and is_run):
            item["antardasas"] = [{"sign": a["sign"], "start": _fmt(b, a["start_years"], yd), "end": _fmt(b, a["start_years"] + a["years"], yd),
                                   "running": a["start_years"] <= age_now < a["start_years"] + a["years"], **_annotate(b, a["sign"]["index"], targets)} for a in p["antardasas"]]
        out_periods.append(item)
    cur = None
    if running is not None:
        ant = next((a for a in running["antardasas"] if a["start_years"] <= age_now < a["start_years"] + a["years"]), None)
        cur = {"mahadasha": running["sign"], "antardasha": ant["sign"] if ant else None, "age_years": round(age_now, 2),
               "mahadasha_links": _annotate(b, running["sign"]["index"], targets), "antardasha_links": _annotate(b, ant["sign"]["index"], targets) if ant else None}
    head = {k: v for k, v in res.items() if k not in ("periods",)}
    return {"native": b.state.summary(), "chart": ch.label, **head, "year_length_days": yd, "targets": {k: sign_ref(v) for k, v in targets.items()},
            "as_of_local": on_date or "now", "current": cur, "periods": out_periods,
            "note": "Read each dasa sign from the lagna AND from AL (Rath: 'bhoga' from AL); links show conjunction / rashi drishti to AL, UL, A7. Facts only."}


def get_narayana_dasha(state: BirthState, method: str = "pvr", on_date: Optional[str] = None, antardasha: str = "current", cycles: int = 2, year_type: str = "tropical") -> dict[str, Any]:
    return _dasha_core(state, "narayana", method, on_date, antardasha, cycles, year_type)


def get_chara_dasha(state: BirthState, on_date: Optional[str] = None, antardasha: str = "current", year_type: str = "tropical") -> dict[str, Any]:
    return _dasha_core(state, "chara", "knrao", on_date, antardasha, 1, year_type)


def get_arudha_ashtakavarga(state: BirthState, shodhana: bool = False, rasimana: str = "pvr") -> dict[str, Any]:
    b = bundle(state)
    rows = _rows(b)
    res = AV.read_against_padas(b.chart, _pada_signs(rows))
    out = {"chart": b.chart.label, **res}
    if shodhana:
        out["shodhana"] = AV.shodhana_report(b.chart, rasimana)
    return out


# ---------------------------------------------------------------------------------------------------------
# full report
# ---------------------------------------------------------------------------------------------------------
def get_report(state: BirthState, sections: Optional[list[str]] = None) -> dict[str, Any]:
    avail = {
        "chart": lambda: get_chart(state), "arudha_lagna": lambda: get_arudha_lagna(state), "bhava_padas": lambda: get_bhava_padas(state, include_longitudes=state.options.varga == 1),
        "graha_arudhas": lambda: get_graha_arudhas(state), "upapada": lambda: get_upapada(state), "relationships": lambda: get_arudha_relationships(state),
        "argala": lambda: get_argala(state, "AL"), "karakas": lambda: get_chara_karakas(state), "vargas": lambda: get_arudha_vargas(state),
        "special_lagnas": lambda: get_special_lagnas(state), "yogas": lambda: get_arudha_yogas(state), "ashtakavarga": lambda: get_arudha_ashtakavarga(state), "narayana_dasha": lambda: get_narayana_dasha(state), "chara_dasha": lambda: get_chara_dasha(state), "time_sensitivity": lambda: get_birth_time_sensitivity(state, 30, 1),
    }
    chosen = sections or list(avail)
    bad = [s for s in chosen if s not in avail]
    if bad:
        raise ArudhaError(f"Unknown sections {bad}; choose from {list(avail)}")
    rep: dict[str, Any] = {}
    for s in chosen:
        try:
            rep[s] = avail[s]()
        except ArudhaError as exc:
            rep[s] = {"error": str(exc)}
    b = bundle(state)
    rows = _rows(b)
    rep["headline"] = {"lagna": C.SIGNS_EN[b.chart.lagna], "AL": C.SIGNS_EN[rows[0]["_final"]], "UL": C.SIGNS_EN[rows[11]["_final"]], "A7": C.SIGNS_EN[rows[6]["_final"]],
                       "A10": C.SIGNS_EN[rows[9]["_final"]], "A11": C.SIGNS_EN[rows[10]["_final"]], "chart": b.chart.label}
    return rep


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=str)
