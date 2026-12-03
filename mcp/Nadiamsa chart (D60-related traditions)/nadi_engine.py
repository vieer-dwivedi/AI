"""High-level Nadiamsa analysis: every function returns a JSON-ready dict. Pure arithmetic is in nadi_core, the sky in nadi_chart."""

from __future__ import annotations

from typing import Any, Optional

import nadi_chart as H
import nadi_core as C
import nadi_data as D
from nadi_chart import BirthState, ChartError
from nadi_core import NadiError

MAX_METHODS = C.METHOD_ORDER
ADVICE = ("A nadiamsa lasts about 48 s of Lagna time on average (only a few seconds for the shortest non-uniform ones), so the Lagna row is only "
          "meaningful for a birth time known to the second. Slow planets are stable for hours.")


# ---------------------------------------------------------------------------------------------------------------------
# argument handling
# ---------------------------------------------------------------------------------------------------------------------
def _methods(methods: Optional[list[str]]) -> list[str]:
    if not methods:
        return list(C.DEFAULT_METHODS)
    if len(methods) == 1 and str(methods[0]).lower() == "all":
        return list(MAX_METHODS)
    out = []
    for m in methods:
        k = str(m).strip().lower().replace("-", "_").replace(" ", "_")
        if k not in C.METHODS:
            raise NadiError(f"Unknown method '{m}'. Use {MAX_METHODS} or ['all'].")
        if k not in out:
            out.append(k)
    return out


def _divisions(divisions: Optional[list[str]]) -> list[str]:
    if not divisions:
        return ["equal", "unequal"]
    out = []
    for d in divisions:
        k = str(d).strip().lower()
        k = {"uniform": "equal", "chandra_kala": "unequal", "non_uniform": "unequal", "nonuniform": "unequal"}.get(k, k)
        if k not in C.DIVISIONS:
            raise NadiError(f"division must be 'equal' (uniform 12') or 'unequal' (Chandra Kala Nadi), got '{d}'")
        if k not in out:
            out.append(k)
    return out


def _pos(lon: float) -> dict[str, Any]:
    s, d = C.split_longitude(lon)
    return {"longitude": round(lon % 360.0, 6), "rasi": D.SIGNS[s], "modality": D.MODALITIES[C.modality(s)], "degree_in_sign": round(d, 6),
            "dms": C.dms(d, 1), "_s": s, "_d": d}


def _clean(row: dict[str, Any]) -> dict[str, Any]:
    row.pop("_s", None)
    row.pop("_d", None)
    return row


def ephemeris_label() -> str:
    swe = H._swe()
    with H._LOCK:
        flag = swe.calc_ut(2451545.0, swe.SUN, swe.FLG_SWIEPH)[1]
    return "Moshier built-in ephemeris (~1 arc-second planets, a few for the Moon)" if (flag & swe.FLG_MOSEPH) else "Swiss Ephemeris files"


def _meta(state: BirthState, chart: H.Chart) -> dict[str, Any]:
    m: dict[str, Any] = {"source": chart.source, "ayanamsa": chart.ayanamsa, "notes": list(chart.notes)}
    if chart.source == "ephemeris":
        cw = H.clock_warning(state)
        if cw:
            m["notes"].append(cw)
        m.update({"utc": chart.utc, "ayanamsa_value_deg": round(chart.ayanamsa_value or 0.0, 6), "node_type": state.node_type,
                  "ephemeris": ephemeris_label(), "warning": ADVICE})
    return m


def _lookup_key(sign: int, deg: float) -> dict[str, Any]:
    """Keys under which Deva Keralam (Chandra Kala Nadi, Santhanam's translation, Ranjan 2004, vols 2-3) lists the effects of a Lagna nadiamsa:
    the ascendant's class (movable / immovable=fixed / common=dual, with separate rules for some signs such as Leo, Scorpio, Capricorn), the nadiamsa name
    and its Purva or Uttara half. The effect texts are copyrighted and are not reproduced here."""
    loc = C.locate(sign, deg, "equal")
    uloc = C.locate(sign, deg, "unequal")
    return {"ascendant_sign": D.SIGNS[sign], "ascendant_class": {0: "Movable", 1: "Fixed (immovable)", 2: "Common (dual)"}[C.modality(sign)],
            "nadiamsa_name": loc["nadi_name"], "nadiamsa_number": loc["nadi_number"], "bhaga": loc["bhaga"],
            "non_uniform_nadiamsa_name": uloc["nadi_name"], "non_uniform_nadiamsa_number": uloc["nadi_number"], "non_uniform_bhaga": uloc["bhaga"]}


def _bodies(chart: H.Chart) -> list[str]:
    return [b for b in D.BODIES if b in chart.lon]


# ---------------------------------------------------------------------------------------------------------------------
# a single point
# ---------------------------------------------------------------------------------------------------------------------
def point_report(sign: int, deg: float, divisions: list[str], methods: list[str], fixed_reading: str, include_d300: bool = True,
                 include_d60: bool = True) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for dv in divisions:
        key = "nadiamsa_uniform_12min" if dv == "equal" else "nadiamsa_chandra_kala_non_uniform"
        row[key] = C.locate(sign, deg, dv)
    if include_d60:
        d60 = C.d60_entry(sign, deg)
        idx150 = C.unequal_index(deg)
        part = d60["part_in_sign"]
        members = [i + 1 for i in range(150) if C.LOWER_F[i] >= (part - 1) * 0.5 - 1e-9 and C.UPPER_F[i] <= part * 0.5 + 1e-9]
        d60["nadiamsas_in_this_d60_part"] = {"position_indices": members, "this_one_is_number": members.index(idx150) + 1 if idx150 in members else None,
                                             "of": len(members)}
        row["d60_shashtiamsa"] = d60
    if include_d300:
        row["ardha_nadiamsa_d300"] = C.ardha_locate(sign, deg, fixed_reading)
    signs: dict[str, dict[str, str]] = {}
    for dv in divisions:
        signs[dv] = {m: D.SIGNS[C.chart_sign(sign, deg, m, 150, dv)] for m in methods}
    row["d150_sign_by_method"] = signs
    return row


def nadiamsa_of_longitude(longitude: Optional[float] = None, sign: Optional[str] = None, degrees: Optional[Any] = None,
                          methods: Optional[list[str]] = None, divisions: Optional[list[str]] = None,
                          fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Nadiamsa of one point given as an absolute sidereal longitude, or as sign + degrees."""
    if longitude is None and (sign is None or degrees is None):
        raise NadiError("Give `longitude` (0-360) or both `sign` and `degrees`.")
    if longitude is not None:
        s, d = C.split_longitude(float(longitude))
    else:
        s, d = C.parse_sign(sign), C.parse_degrees(degrees)
        if not 0 <= d < 30:
            raise NadiError("degrees within the sign must be >= 0 and < 30")
    res = {"rasi": D.SIGNS[s], "modality": D.MODALITIES[C.modality(s)], "degree_in_sign": round(d, 6), "dms": C.dms(d, 1)}
    res.update(point_report(s, d, _divisions(divisions), _methods(methods), fixed_reading))
    return res


# ---------------------------------------------------------------------------------------------------------------------
# a birth chart
# ---------------------------------------------------------------------------------------------------------------------
def _sign_chart(rows: dict[str, dict], method: str, division: str) -> dict[str, Any]:
    """D150 chart by one rule; houses are counted from the D150 Lagna (the divisional Lagna), as in any varga chart."""
    by_sign: dict[int, list[str]] = {i: [] for i in range(12)}
    placed = {b: C.chart_sign(r["_s"], r["_d"], method, 150, division) for b, r in rows.items()}
    for b, sg in placed.items():
        by_sign[sg].append(b)
    lagna_sign = placed.get("Lagna")
    houses = []
    for s in range(12):
        h = ((s - lagna_sign) % 12 + 1) if lagna_sign is not None else None
        houses.append({"sign": D.SIGNS[s], "house": h, "bodies": [b for b in by_sign[s] if b != "Lagna"]})
    if lagna_sign is not None:
        houses.sort(key=lambda x: x["house"])
    return {"method": method, "division": division, "lagna_sign": D.SIGNS[lagna_sign] if lagna_sign is not None else None, "houses": houses}


def _rows(chart: H.Chart, divisions: list[str], methods: list[str], fixed_reading: str, include_d300: bool = True,
          include_d60: bool = True) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for b in _bodies(chart):
        r = _pos(chart.lon[b])
        s, d = r["_s"], r["_d"]
        r.update(point_report(s, d, divisions, methods, fixed_reading, include_d300, include_d60))
        if b in chart.speed:
            r["retrograde"] = chart.speed[b] < 0
        if b == "Lagna":
            r["deva_keralam_lookup_key"] = _lookup_key(s, d)
        rows[b] = r
    return rows


def nadiamsa_chart(state: BirthState, methods: Optional[list[str]] = None, divisions: Optional[list[str]] = None,
                   fixed_reading: str = "forward_from_saturn", include_sign_charts: bool = True) -> dict[str, Any]:
    """Nadiamsa of the Lagna, the seven planets, Rahu and Ketu, by the uniform and Chandra Kala Nadi divisions, with the
    sign-based D150 charts by each requested rule."""
    ms, dvs = _methods(methods), _divisions(divisions)
    chart = H.build_chart(state)
    rows = _rows(chart, dvs, ms, fixed_reading)
    out: dict[str, Any] = {"meta": _meta(state, chart), "bodies": {b: _clean(dict(r)) for b, r in rows.items()}}
    if include_sign_charts:
        out["d150_sign_charts"] = {m: {dv: _sign_chart(rows, m, dv) for dv in dvs} for m in ms}
    out["methods_used"] = {m: C.METHODS[m]["title"] + f" [{C.METHODS[m]['status']}]" for m in ms}
    return out


def d60_nadiamsa_chart(state: BirthState, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """The D60-centred view: each body's Shashtiamsa (name, nature, D60 sign) beside its non-uniform nadiamsa, how many nadiamsas share
    that D60 part, the ardha-nadiamsa ruler, and whether the D60 and D150 signs agree under the 'self' (BPHS count-from-the-sign) rule."""
    chart = H.build_chart(state)
    rows = []
    for b in _bodies(chart):
        r = _pos(chart.lon[b])
        s, d = r["_s"], r["_d"]
        rep = point_report(s, d, ["equal", "unequal"], ["self", "rayudu", "odd_even"], fixed_reading)
        d60 = rep["d60_shashtiamsa"]
        rows.append({
            "body": b, "rasi": r["rasi"], "dms": r["dms"],
            "d60": {"part": d60["part_in_sign"], "name": d60["name"], "nature": d60["nature"], "sign": d60["d60_sign"]},
            "nadi_chandra_kala": {"number": rep["nadiamsa_chandra_kala_non_uniform"]["nadi_number"],
                                  "name": rep["nadiamsa_chandra_kala_non_uniform"]["nadi_name"],
                                  "from": rep["nadiamsa_chandra_kala_non_uniform"]["from"], "to": rep["nadiamsa_chandra_kala_non_uniform"]["to"]},
            "nadi_uniform": {"number": rep["nadiamsa_uniform_12min"]["nadi_number"], "name": rep["nadiamsa_uniform_12min"]["nadi_name"]},
            "nadis_sharing_this_d60_part": d60["nadiamsas_in_this_d60_part"],
            "ardha_nadiamsa": rep["ardha_nadiamsa_d300"],
            "d150_sign": {"self_rule": rep["d150_sign_by_method"]["equal"]["self"], "rayudu": rep["d150_sign_by_method"]["equal"]["rayudu"],
                          "odd_even": rep["d150_sign_by_method"]["equal"]["odd_even"]},
            "d60_sign_equals_d150_self_sign": d60["d60_sign"] == rep["d150_sign_by_method"]["equal"]["self"],
        })
    return {"meta": _meta(state, chart), "bodies": rows,
            "reading_note": ("BPHS 7.1-8: grahas in benefic Shashtiamsas give good results, malefic ones the reverse. The nadiamsa refines the D60 part "
                             "(every D60 boundary is a nadiamsa boundary, so each D60 part holds a whole number of nadiamsas, 1 to 7). "
                             "No verified per-nadi interpretive text is shipped; the nadi name and number are the reference for the printed Nadi texts.")}


def ardha_nadiamsa(state: BirthState, methods: Optional[list[str]] = None, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """D300: halves of the 12' nadiamsas (Purva/Uttara), their ruling grahas and the D300 signs."""
    ms = [m for m in _methods(methods) if m != "rayudu"] or ["self"]
    chart = H.build_chart(state)
    rows = []
    sign_by_method: dict[str, dict[str, str]] = {m: {} for m in ms}
    for b in _bodies(chart):
        r = _pos(chart.lon[b])
        s, d = r["_s"], r["_d"]
        for m in ms:
            sign_by_method[m][b] = D.SIGNS[C.chart_sign(s, d, m, parts=300, division="equal")]
        rows.append({"body": b, "rasi": r["rasi"], "dms": r["dms"], **C.ardha_locate(s, d, fixed_reading)})
    return {"meta": _meta(state, chart), "fixed_sign_reading": fixed_reading, "bodies": rows, "d300_sign_by_method": sign_by_method,
            "rulership_rule": "Nine grahas in weekday order (Sun..Saturn, Rahu, Ketu) repeat over the 300 parts: movable signs from the Sun, fixed signs from "
                              "Saturn (counted from the sign's end), dual signs from Mercury (counted from the middle), so each graha owns 100 across a triplet."}


def compare_traditions(state: Optional[BirthState] = None, longitude: Optional[float] = None, sign: Optional[str] = None,
                       degrees: Optional[Any] = None, divisions: Optional[list[str]] = None) -> dict[str, Any]:
    """Every placement rule side by side for one point or every body of a chart, with the rules grouped by the sign they agree on."""
    dvs = _divisions(divisions)
    if state is not None:
        chart = H.build_chart(state)
        pts = {b: C.split_longitude(chart.lon[b]) for b in _bodies(chart)}
        meta = _meta(state, chart)
    else:
        if longitude is not None:
            pts = {"Point": C.split_longitude(float(longitude))}
        elif sign is not None and degrees is not None:
            pts = {"Point": (C.parse_sign(sign), C.parse_degrees(degrees))}
        else:
            raise NadiError("Give a birth `state`, or `longitude`, or `sign` and `degrees`.")
        meta = {}
    res = {}
    for b, (s, d) in pts.items():
        per: dict[str, Any] = {"rasi": D.SIGNS[s], "dms": C.dms(d, 1)}
        for dv in dvs:
            signs = {m: D.SIGNS[C.chart_sign(s, d, m, 150, dv)] for m in MAX_METHODS}
            groups: dict[str, list[str]] = {}
            for m, sg in signs.items():
                groups.setdefault(sg, []).append(m)
            per[dv] = {"sign_by_method": signs, "agreement_groups": groups, "distinct_signs": len(groups)}
        res[b] = per
    return {"meta": meta, "points": res}


def nadi_table_report(sign: str, division: str = "unequal") -> dict[str, Any]:
    s = C.parse_sign(sign)
    dv = _divisions([division])[0]
    return {"sign": D.SIGNS[s], "modality": D.MODALITIES[C.modality(s)], "division": dv,
            "counting": {0: "numbers run 1 to 150 from the start of the sign", 1: "numbers run 150 down to 1 from the start of the sign (nadi 1 is at the sign's end)",
                         2: "number 76 is at the start of the sign, 150 at the middle (15 deg), 1 just after, 75 at the sign's end"}[C.modality(s)],
            "rows": C.nadi_table(s, dv)}


def find_nadi_report(sign: str, number: Optional[int] = None, name: Optional[str] = None, division: str = "equal") -> dict[str, Any]:
    s = C.parse_sign(sign)
    dv = _divisions([division])[0]
    return {"query": {"sign": D.SIGNS[s], "number": number, "name": name, "division": dv}, "matches": C.find_nadi(s, number, name, dv)}


def d60_alignment_report(include_boundaries: bool = True) -> dict[str, Any]:
    al = C.d60_alignment()
    counts: dict[int, int] = {}
    for r in al:
        counts[r["count"]] = counts.get(r["count"], 0) + 1
    return {"statement": "Every D60 boundary (multiples of 0.5 deg) is also a non-uniform nadiamsa boundary, so each D60 part holds a whole number of nadiamsas.",
            "total_nadiamsas": sum(r["count"] for r in al), "parts_by_nadi_count": {str(k): v for k, v in sorted(counts.items())},
            "parts": al if include_boundaries else None}


def house_cusp_nadis(state: BirthState, system: str = "sripati", divisions: Optional[list[str]] = None) -> dict[str, Any]:
    """Nadiamsa at the start of each bhava (KAS/Nadi practice: the nadi at a cusp shows which grahas hold that house)."""
    dvs = _divisions(divisions)
    cusps = H.house_cusps(state, system)
    chart = H.build_chart(state)
    rows = []
    for i, c in enumerate(cusps):
        s, d = C.split_longitude(c)
        row = {"house": i + 1, "cusp": C.dms(d, 1), "rasi": D.SIGNS[s], "longitude": round(c, 6)}
        for dv in dvs:
            loc = C.locate(s, d, dv)
            row["nadi_" + dv] = {"number": loc["nadi_number"], "name": loc["nadi_name"], "from": loc["from"], "to": loc["to"]}
        rows.append(row)
    return {"meta": _meta(state, chart), "house_system": system,
            "note": "Sripati/Bhava-Chalit cusps are bhava beginnings; whole_sign cusps are sign starts. Lagna itself is in the Lagna row of get_nadiamsa_chart.",
            "houses": rows}


# ---------------------------------------------------------------------------------------------------------------------
# birth-time sensitivity and comparison
# ---------------------------------------------------------------------------------------------------------------------
def _classifiers() -> dict[str, Any]:
    def key(f):
        return lambda lon: (lambda sd: f(*sd))(C.split_longitude(lon))
    return {
        "rasi_sign": lambda lon: C.split_longitude(lon)[0],
        "d60_part": key(lambda s, d: (s, C.d60_part(d))),
        "nadi_chandra_kala": key(lambda s, d: (s, C.unequal_index(d))),
        "nadi_uniform": key(lambda s, d: (s, C.equal_index(d))),
        "ardha_nadi_d300": key(lambda s, d: (s, C.ardha_index(d))),
    }


def birth_time_sensitivity(state: BirthState, window_seconds: float = 600.0) -> dict[str, Any]:
    """How many seconds the Lagna stays in the same part either side of the given birth time, for rasi, D60, both nadiamsa divisions and D300;
    and the same for every other body, estimated from its speed (linear)."""
    chart = H.build_chart(state)
    if not chart.has_lagna or chart.source != "ephemeris":
        raise ChartError("Birth-time sensitivity needs real birth data (date, time, place).")
    res = H.lagna_boundaries(state, _classifiers(), window_seconds)
    base = res.pop("_base_lagna")
    lag = {}
    for k, v in res.items():
        b, a = v["before"], v["after"]
        lag[k] = {"part_began_seconds_before_birth": b, "part_ends_seconds_after_birth": a,
                  "stable_window_seconds": round(b + a, 3) if (b is not None and a is not None) else None}
    others = {}
    for body in _bodies(chart):
        if body == "Lagna":
            continue
        sp = chart.speed.get(body, 0.0)
        s, d = C.split_longitude(chart.lon[body])
        lo, hi = C.part_bounds(C.equal_index(d), "equal")
        if abs(sp) < 1e-9:
            others[body] = {"note": "stationary"}
            continue
        to_hi = (hi - d) / sp * 24 if sp > 0 else (d - lo) / (-sp) * 24
        to_lo = (d - lo) / sp * 24 if sp > 0 else (hi - d) / (-sp) * 24
        others[body] = {"speed_deg_per_day": round(sp, 5), "uniform_nadi_began_hours_before": round(to_lo, 3),
                        "uniform_nadi_ends_hours_after": round(to_hi, 3), "basis": "linear estimate from the instantaneous speed"}
    return {"meta": _meta(state, chart), "lagna_sidereal": round(base, 6), "search_window_seconds": window_seconds,
            "lagna_stability": lag, "other_bodies_uniform_nadi": others,
            "reading": ("None means the part does not change within the window. A nadiamsa-based reading of the Lagna is trustworthy only if the "
                        "recorded birth time is accurate to within the smaller of the two numbers for nadi_uniform / nadi_chandra_kala.")}


def compare_births(state_a: BirthState, state_b: BirthState, methods: Optional[list[str]] = None) -> dict[str, Any]:
    """Twin differentiation: where two births share or differ in nadiamsa and D150 sign, body by body."""
    ms = _methods(methods)
    ca, cb = H.build_chart(state_a), H.build_chart(state_b)
    rows = []
    for b in D.BODIES:
        if b not in ca.lon or b not in cb.lon:
            continue
        sa, da = C.split_longitude(ca.lon[b])
        sb, db = C.split_longitude(cb.lon[b])
        ua, ub = C.locate(sa, da, "unequal"), C.locate(sb, db, "unequal")
        ea, eb = C.locate(sa, da, "equal"), C.locate(sb, db, "equal")
        rows.append({
            "body": b, "rasi": [D.SIGNS[sa], D.SIGNS[sb]], "same_rasi": sa == sb,
            "d60_part": [C.d60_part(da), C.d60_part(db)], "same_d60_part": (sa, C.d60_part(da)) == (sb, C.d60_part(db)),
            "nadi_uniform": [ea["nadi_number"], eb["nadi_number"]], "same_nadi_uniform": (sa, ea["position_index"]) == (sb, eb["position_index"]),
            "nadi_chandra_kala": [ua["nadi_number"], ub["nadi_number"]], "same_nadi_chandra_kala": (sa, ua["position_index"]) == (sb, ub["position_index"]),
            "d150_sign_by_method": {m: [D.SIGNS[C.chart_sign(sa, da, m, 150, "equal")], D.SIGNS[C.chart_sign(sb, db, m, 150, "equal")]] for m in ms},
            "separation_arcsec": round(abs(((ca.lon[b] - cb.lon[b] + 180) % 360) - 180) * 3600, 2),
        })
    differing = [r["body"] for r in rows if not r["same_nadi_chandra_kala"]]
    return {"meta_a": _meta(state_a, ca), "meta_b": _meta(state_b, cb), "bodies": rows, "bodies_in_different_nadiamsa": differing,
            "summary": f"{len(differing)} of {len(rows)} bodies fall in different Chandra Kala nadiamsas." if rows else "No common bodies."}


def traditions_report() -> dict[str, Any]:
    return {"sign_placement_methods": {m: {k: v for k, v in info.items()} for m, info in C.METHODS.items()},
            "nadi_numbering": {"movable": "1..150 forward", "fixed": "150..1 (counted from the sign's end)", "dual": "76..150 from the middle, then 1..75"},
            "divisions": {"equal": "150 parts of 0'12 (0.2 deg), about 48 s of Lagna time", "unequal":
                          "150 non-uniform parts from superimposing the sixteen Parashari vargas (1'40\" to 30')"},
            "d60_variants": C.D60_VARIANTS, "ardha_fixed_readings": list(C.FIXED_READINGS), "default_methods": C.DEFAULT_METHODS, "all_methods": MAX_METHODS}


def rectification_slots(state: BirthState, minutes_before: float = 5.0, minutes_after: float = 5.0, division: str = "unequal",
                        methods: Optional[list[str]] = None) -> dict[str, Any]:
    """The candidate birth-time slots around the recorded time: every consecutive Lagna nadiamsa (with its clock times, nadi number/name, D60 part and
    name, ardha ruler and D150 sign by rule). Rectification then means choosing the slot whose Lagna-nadi/D60/D150 fits the known life events."""
    dv = _divisions([division])[0]
    ms = _methods(methods)
    if dv == "equal":
        classify = lambda l: (lambda sd: (sd[0], C.equal_index(sd[1])))(C.split_longitude(l))
    else:
        classify = lambda l: (lambda sd: (sd[0], C.unequal_index(sd[1])))(C.split_longitude(l))
    chart = H.build_chart(state)
    slots = H.lagna_slots(state, minutes_before * 60.0, minutes_after * 60.0, classify)
    rows = []
    for i, sl in enumerate(slots):
        s, d = C.split_longitude(sl["lagna_at_start"] + 1e-6)
        loc = C.locate(s, d, dv)
        d60 = C.d60_entry(s, d)
        rows.append({
            "slot": i + 1, "from_local": H.local_clock(state, sl["from_s"]), "to_local": H.local_clock(state, sl["to_s"]),
            "from_seconds_vs_recorded": sl["from_s"], "to_seconds_vs_recorded": sl["to_s"], "duration_seconds": round(sl["to_s"] - sl["from_s"], 3),
            "contains_recorded_time": sl["from_s"] <= 0 < sl["to_s"],
            "lagna_rasi": D.SIGNS[s], "nadi_number": loc["nadi_number"], "nadi_name": loc["nadi_name"], "nadi_bounds": f"{loc['from']} - {loc['to']}",
            "d60": {"part": d60["part_in_sign"], "name": d60["name"], "nature": d60["nature"]},
            "ardha_ruler": C.ardha_locate(s, d)["ruler"],
            "d150_lagna_sign": {m: D.SIGNS[C.chart_sign(s, d, m, 150, dv)] for m in ms},
        })
    return {"meta": _meta(state, chart), "division": dv, "window_minutes": [-minutes_before, minutes_after], "slot_count": len(rows), "slots": rows,
            "use": ("Each slot is a stretch of clock time with one Lagna nadiamsa. Other bodies change slowly across the window (Moon: one 12' nadi per ~22 min), "
                    "so the choice between slots is a choice of Lagna nadi / D60 part / D150 Lagna sign; test each against dated life events.")}


# ---------------------------------------------------------------------------------------------------------------------
# D60 traditions, chara karakas, special lagnas
# ---------------------------------------------------------------------------------------------------------------------
def d60_traditions(state: BirthState) -> dict[str, Any]:
    """Every body under each D60 tradition (BPHS from the natal sign, even-signs-reversed, literal from-Aries): D60 sign, its lord (the graha ruling the
    Shashtiamsa), deity and nature, with recension notes where editions differ, and how the variants agree."""
    chart = H.build_chart(state)
    rows = []
    for b in _bodies(chart):
        s, d = C.split_longitude(chart.lon[b])
        per = {}
        for v in C.D60_VARIANT_ORDER:
            e = C.d60_entry(s, d, v)
            per[v] = {"d60_sign": e["d60_sign"], "d60_lord": e["d60_lord"]}
        base = C.d60_entry(s, d)
        groups: dict[str, list[str]] = {}
        for v, x in per.items():
            groups.setdefault(x["d60_sign"], []).append(v)
        row = {"body": b, "rasi": D.SIGNS[s], "dms": C.dms(d, 1), "part": base["part_in_sign"], "deity_number": base["shashtiamsa_number"],
               "deity": base["name"], "nature": base["nature"], "variants": per, "agreement_groups": groups}
        if "recension_notes" in base:
            row["recension_notes"] = base["recension_notes"]
        rows.append(row)
    return {"meta": _meta(state, chart), "variants": C.D60_VARIANTS, "bodies": rows,
            "note": "Deity and nature depend only on the part and the sign's parity; the variants differ in which SIGN the part falls in (even signs, and the literal from-Aries reading)."}


def karaka_nadiamsa(state: BirthState, scheme: int = 7, methods: Optional[list[str]] = None, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Jaimini chara karakas (7- or 8-karaka scheme) with the nadiamsa (uniform and Chandra Kala), D60 deity and nature, D300 ruler and D150 signs of each.
    D60 is read through the Atmakaraka in the Jaimini D60 practice: its deity and nature are listed first."""
    ms = _methods(methods)
    chart = H.build_chart(state)
    ranking = C.chara_karakas(chart.lon, scheme)
    rows = []
    for k in ranking:
        s, d = C.split_longitude(chart.lon[k["graha"]])
        rep = point_report(s, d, ["equal", "unequal"], ms, fixed_reading)
        rows.append({**k, "rasi": D.SIGNS[s], "dms": C.dms(d, 1),
                     "nadiamsa_chandra_kala": {x: rep["nadiamsa_chandra_kala_non_uniform"][x] for x in ("nadi_number", "nadi_name", "from", "to", "bhaga")},
                     "nadiamsa_uniform": {x: rep["nadiamsa_uniform_12min"][x] for x in ("nadi_number", "nadi_name", "bhaga")},
                     "d60": {x: rep["d60_shashtiamsa"][x] for x in ("part_in_sign", "name", "nature", "d60_sign", "d60_lord")},
                     "ardha_nadiamsa": {x: rep["ardha_nadiamsa_d300"][x] for x in ("ardha_number", "ruler")},
                     "d150_sign_by_method": rep["d150_sign_by_method"]["equal"]})
    ties = [r["graha"] for r in rows if r["tied_with"]]
    return {"meta": _meta(state, chart), "scheme": f"{scheme}-karaka", "karakas": rows,
            "note": "Karakas are ranked by degrees in sign (8-scheme: Rahu counted as 30 minus its degrees). " + (f"Tied degrees: {ties}." if ties else "No ties.")}


def special_lagna_nadiamsa(state: BirthState, sunrise: str = "upper_limb", methods: Optional[list[str]] = None,
                           fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    """Nadiamsa of the Bhava, Hora and Ghati Lagnas (BPHS ch.4: from the Sun at the governing sunrise) and of the Chandra Lagna (Moon), which Chandra Kala
    Nadi also reads. Sunrise convention is selectable because it shifts the arcs by minutes."""
    ms = _methods(methods)
    chart = H.build_chart(state)
    sr = H.sunrise_before_birth(state, sunrise)
    lons = C.special_lagna_longitudes(sr["sun_longitude"], sr["elapsed_minutes"])
    lons["Chandra Lagna"] = chart.lon["Moon"]
    rows = []
    for name, lon in lons.items():
        s, d = C.split_longitude(lon)
        rep = point_report(s, d, ["equal", "unequal"], ms, fixed_reading)
        rows.append({"lagna": name, "longitude": round(lon, 6), "rasi": D.SIGNS[s], "dms": C.dms(d, 1),
                     "nadiamsa_uniform": {x: rep["nadiamsa_uniform_12min"][x] for x in ("nadi_number", "nadi_name", "bhaga")},
                     "nadiamsa_chandra_kala": {x: rep["nadiamsa_chandra_kala_non_uniform"][x] for x in ("nadi_number", "nadi_name", "from", "to", "bhaga")},
                     "d60": {x: rep["d60_shashtiamsa"][x] for x in ("part_in_sign", "name", "nature")},
                     "d150_sign_by_method": rep["d150_sign_by_method"]["equal"]})
    return {"meta": _meta(state, chart), "sunrise_convention": sunrise,
            "sunrise_utc": sr["sunrise_utc"].strftime("%Y-%m-%d %H:%M:%S UTC"), "sun_at_sunrise": round(sr["sun_longitude"], 6),
            "elapsed_since_sunrise_minutes": round(sr["elapsed_minutes"], 3), "elapsed_ghatis": round(sr["elapsed_minutes"] / 24.0, 4),
            "lagnas": rows,
            "rates": "Bhava Lagna 0.25 deg/min (a sign per 5 ghatis), Hora Lagna 0.5 deg/min (per 2.5 ghatis), Ghati Lagna 1.25 deg/min (a sign per ghati), "
                     "all added to the sidereal Sun at sunrise (BPHS ch.4). Hora/Ghati Lagna sweep a nadiamsa in about 24 s / 10 s, so their nadiamsa is "
                     "only as good as the birth time to the second."}
