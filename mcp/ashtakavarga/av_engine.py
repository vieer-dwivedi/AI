"""Chart-based Ashtakavarga engine: builds on av_core (pure maths) and av_astro (ephemeris).

Every public function takes a `ChartState` (and tool arguments) and returns plain JSON-serialisable dicts.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone as _tz
from typing import Any, Optional
from zoneinfo import ZoneInfo

import av_astro as A
import av_core as C
import av_data as D
from av_core import AshtakavargaError, AVOptions
from state import ChartState

_LOCK = threading.RLock()
_CACHE: dict[str, "Ctx"] = {}
_MAX_EVENTS = 1500


# ------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, state: ChartState) -> None:
        self.state = state
        self.nat = A.natal(state)
        self.chart: dict[str, int] = A.core_chart(self.nat)
        r = state.options.resolved()
        self.opts = AVOptions(**r)
        self.report = C.full_report(self.chart, self.opts)
        self.bav = self.report["bav"]
        self.sav = self.report["sav"]
        self.prastara = self.report["prastara"]
        self.shodhita = self.report["shodhana"]["ekadhipatya"]
        self.lagna = self.chart["Lagna"]
        self.moon = self.chart["Moon"]

    def house(self, sign: int, ref: Optional[int] = None) -> int:
        return (sign - (self.lagna if ref is None else ref)) % 12 + 1

    def sign_at_house(self, h: int) -> int:
        return (self.lagna + h - 1) % 12


def get_ctx(state: ChartState) -> Ctx:
    key = state.model_dump_json()
    with _LOCK:
        c = _CACHE.get(key)
        if c is None:
            if len(_CACHE) > 64:
                _CACHE.clear()
            c = _CACHE[key] = Ctx(state)
        return c


def sname(i: int) -> str:
    return D.SIGNS[i]


def settings_echo(ctx: Ctx) -> dict[str, Any]:
    o = ctx.state.options
    return {"mode": ctx.nat["mode"], "ayanamsa": o.ayanamsa if ctx.nat["mode"] == "birth" else None,
            "divisional_chart": f"D{o.divisional_chart_factor}", "tradition": o.tradition, **ctx.opts.describe()}


# ------------------------------------------------------------------------------------------------- time helpers
def _off(state: ChartState, local: datetime) -> float:
    return state.utc_offset_at(local) if (state.timezone or state.timezone_offset_hours is not None) else 0.0


def tz_label(state: ChartState) -> str:
    if state.timezone:
        return state.timezone
    if state.timezone_offset_hours is not None:
        return f"UTC{state.timezone_offset_hours:+g}"
    return "UTC (no timezone given)"


def parse_when(value: Optional[str], state: ChartState, default: Optional[datetime] = None) -> datetime:
    if value is None or str(value).strip() == "":
        if default is not None:
            return default
        if state.timezone:
            return datetime.now(ZoneInfo(state.timezone)).replace(tzinfo=None, microsecond=0)
        if state.timezone_offset_hours is not None:
            return (datetime.now(_tz.utc) + timedelta(hours=state.timezone_offset_hours)).replace(tzinfo=None, microsecond=0)
        return datetime.now(_tz.utc).replace(tzinfo=None, microsecond=0)
    text = str(value).strip().replace(" ", "T")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AshtakavargaError(f"cannot read date '{value}'. Use YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS] (local time)") from exc
    return dt.replace(tzinfo=None, microsecond=0)


def jd_of(state: ChartState, local: datetime) -> float:
    return A.julian_day_ut(local, _off(state, local))


def local_of(state: ChartState, jd: float) -> datetime:
    off0 = 0.0
    if state.timezone or state.timezone_offset_hours is not None:
        guess = A.jd_to_local(jd, state.timezone_offset_hours or 0.0)
        off0 = _off(state, guess)
    return A.jd_to_local(jd, off0)


def fmt(dt: datetime, with_time: bool = True) -> str:
    return dt.strftime("%Y-%m-%d %H:%M" if with_time else "%Y-%m-%d")


# ------------------------------------------------------------------------------------------------- basic outputs
def chart_positions(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    rows = []
    for b in D.SOURCES + ["Rahu", "Ketu"]:
        if b not in ctx.chart:
            continue
        si = ctx.chart[b]
        row: dict[str, Any] = {"body": b, "sign": sname(si), "sign_number": si + 1, "house": ctx.house(si)}
        if ctx.nat["longitudes"]:
            lon = ctx.nat["longitudes"][b]
            row.update({"longitude": round(lon, 4), "degree_in_sign": A.dms(A.deg_in_sign(lon)),
                        "rasi_sign": sname(A.sign_of(lon))})
            if b not in ("Lagna",):
                row["nakshatra"] = A.nakshatra_of(lon)
            if b in ctx.nat["positions"]:
                row["retrograde"] = ctx.nat["positions"][b]["retrograde"]
        rows.append(row)
    out = {"settings": settings_echo(ctx), "lagna": sname(ctx.lagna), "positions": rows}
    if ctx.nat["mode"] == "birth":
        out["utc_offset_hours"] = ctx.nat["utc_offset"]
        out["julian_day_ut"] = ctx.nat["jd"]
    return out


def _row_sheet(table: dict[str, list[int]], names: list[str]) -> list[dict[str, Any]]:
    return [{"planet": p, "by_sign": dict(zip(D.SIGNS, table[p])), "values": table[p], "total": sum(table[p])} for p in names]


def get_bav(state: ChartState, planet: Optional[str] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    names = [_planet(planet)] if planet else D.PLANETS
    out = {"settings": settings_echo(ctx), "lagna": sname(ctx.lagna), "signs": D.SIGNS,
           "bhinnashtakavarga": _row_sheet(ctx.bav, names)}
    for r in out["bhinnashtakavarga"]:
        r["expected_total"] = D.EXPECTED_TOTALS[r["planet"]]
        r["from_lagna_houses"] = C.house_values(r["values"], ctx.lagna)
    out["checksum_problems"] = C.validate(ctx.bav, ctx.sav) if not planet else None
    return out


def _planet(name: Optional[str]) -> str:
    if name is None:
        raise AshtakavargaError("planet is required")
    k = name.strip().lower()
    for p in D.PLANETS:
        if p.lower() == k or D.PLANET_SANSKRIT[p].lower() == k:
            return p
    raise AshtakavargaError(f"unknown planet '{name}'. Use one of: {', '.join(D.PLANETS)} (Rahu/Ketu have no ashtakavarga)")


def get_prastara(state: ChartState, planet: str) -> dict[str, Any]:
    ctx = get_ctx(state)
    p = _planet(planet)
    pr = ctx.prastara[p]
    rows = []
    for src in D.SOURCES:
        rows.append({"contributor": src, "contributor_sign": sname(ctx.chart[src]),
                     "houses_that_give_bindu": D.contrib_tables(ctx.opts.moon_table)[p][src],
                     "bindus_by_sign": pr[src], "count": sum(pr[src])})
    bav = ctx.bav[p]
    return {"settings": settings_echo(ctx), "target_planet": p, "signs": D.SIGNS, "prastara": rows,
            "column_totals_bhinnashtakavarga": bav, "grand_total": sum(bav), "expected_total": D.EXPECTED_TOTALS[p],
            "reading": f"Each row is one of the eight contributors; a 1 means that contributor, counting from its own sign, "
                       f"gives {p} a bindu in that sign. Summing the columns gives {p}'s Bhinnashtakavarga."}


def get_sav(state: ChartState, reference: str = "lagna") -> dict[str, Any]:
    ctx = get_ctx(state)
    ref = _ref_sign(ctx, reference)
    by_house = C.house_values(ctx.sav, ref)
    rows = []
    for h in range(12):
        si = (ref + h) % 12
        rows.append({"house": h + 1, "sign": sname(si), "sav": ctx.sav[si], "band": D.sav_band(ctx.sav[si]),
                     "planet_contributions": {p: ctx.bav[p][si] for p in D.PLANETS}})
    return {"settings": settings_echo(ctx), "reference": reference, "reference_sign": sname(ref),
            "sarvashtakavarga_by_sign": dict(zip(D.SIGNS, ctx.sav)), "by_house": rows, "values_by_sign": ctx.sav,
            "values_by_house": by_house, "total": sum(ctx.sav), "average_per_sign": round(sum(ctx.sav) / 12, 2),
            "checksum_ok": sum(ctx.sav) == D.EXPECTED_SAV_TOTAL}


def _ref_sign(ctx: Ctx, reference: str) -> int:
    r = reference.strip().lower()
    if r in ("lagna", "ascendant", "asc"):
        return ctx.lagna
    if r in ("moon", "chandra"):
        return ctx.moon
    if r in ("sun", "surya"):
        return ctx.chart["Sun"]
    raise AshtakavargaError("reference must be 'lagna', 'moon' or 'sun'")


def get_lagna_bav(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    lb = C.compute_lagna_bav(ctx.chart)
    return {"settings": settings_echo(ctx), "signs": D.SIGNS, "bav": lb["bav"], "total": sum(lb["bav"]),
            "contributions": {s: {"houses": D.LAGNA_CONTRIB[s], "by_sign": lb["prastara"][s]} for s in D.SOURCES},
            "note": ("Supplementary table (49 bindus). Parashara's standard Sarvashtakavarga (337) sums only the seven planets; "
                     "the Lagna acts as an eighth *contributor* but not as an eighth chart. Sources differ on this table; "
                     "treat as experimental.")}


# ------------------------------------------------------------------------------------------------- shodhana / pinda
def get_trikona(state: ChartState, planet: Optional[str] = None, show_steps: bool = True) -> dict[str, Any]:
    ctx = get_ctx(state)
    names = [_planet(planet)] if planet else D.PLANETS
    sh = ctx.report["shodhana"]
    res = {"settings": settings_echo(ctx), "signs": D.SIGNS, "results": {}}
    for p in names:
        res["results"][p] = {"before": ctx.bav[p], "after_trikona": sh["trikona"][p],
                             "bindus_removed": sum(ctx.bav[p]) - sum(sh["trikona"][p])}
        if show_steps:
            res["results"][p]["steps"] = sh["trikona_steps"][p]
    res["trikona_sarvashtakavarga"] = sh["trikona_sav"]
    return res


def get_ekadhipatya(state: ChartState, planet: Optional[str] = None, show_steps: bool = True) -> dict[str, Any]:
    ctx = get_ctx(state)
    names = [_planet(planet)] if planet else D.PLANETS
    sh = ctx.report["shodhana"]
    res = {"settings": settings_echo(ctx), "signs": D.SIGNS, "occupied_signs_used": sh["occupied_signs"], "results": {}}
    for p in names:
        res["results"][p] = {"after_trikona": sh["trikona"][p], "after_ekadhipatya": sh["ekadhipatya"][p],
                             "bindus_removed": sum(sh["trikona"][p]) - sum(sh["ekadhipatya"][p])}
        if show_steps:
            res["results"][p]["steps"] = sh["ekadhipatya_steps"][p]
    res["shodhita_sarvashtakavarga"] = sh["shodhita_sav"]
    return res


def get_shodhita(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    sh = ctx.report["shodhana"]
    return {"settings": settings_echo(ctx), "signs": D.SIGNS,
            "table": [{"planet": p, "raw_bav": ctx.bav[p], "after_trikona": sh["trikona"][p],
                       "shodhita_bav": sh["ekadhipatya"][p], "raw_total": sum(ctx.bav[p]),
                       "shodhita_total": sum(sh["ekadhipatya"][p])} for p in D.PLANETS],
            "raw_sav": ctx.sav, "trikona_sav": sh["trikona_sav"], "shodhita_sav": sh["shodhita_sav"],
            "occupied_signs_used": sh["occupied_signs"],
            "note": "Shodhita (reduced) values are used for pindas, longevity-type and strength calculations; transit work normally uses the raw tables."}


def get_pinda(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    sp = ctx.report["pinda"]
    rows = []
    for p in D.PLANETS:
        rows.append({"planet": p, "rasi_pinda": sp[p]["rasi_pinda"], "graha_pinda": sp[p]["graha_pinda"],
                     "sodhya_pinda": sp[p]["sodhya_pinda"], "graha_terms": sp[p]["graha_terms"]})
    rank = sorted(rows, key=lambda r: -r["sodhya_pinda"])
    return {"settings": settings_echo(ctx), "rasimana_multipliers": dict(zip(D.SIGNS, D.RASIMANA[ctx.opts.rasimana])),
            "grahamana_multipliers": D.GRAHAMANA, "pindas": rows,
            "ranking_by_sodhya_pinda": [r["planet"] for r in rank],
            "total_sodhya_pinda": sum(r["sodhya_pinda"] for r in rows),
            "note": "Sodhya (Yoga) Pinda = Rasi Pinda + Graha Pinda, computed on the shodhita (doubly reduced) BAV."}


def get_pinda_nakshatra_rasi(state: ChartState, use_shodhita_rekhas: bool = False) -> dict[str, Any]:
    """BPHS 'effects of the Ashtakavarga' method: rekhas in the planet's significator house x Yoga (Sodhya) Pinda,
    divided by 27 -> nakshatra, divided by 12 -> sign. Saturn's transit through those (and their trines) is sensitive."""
    ctx = get_ctx(state)
    sp = ctx.report["pinda"]
    rows = []
    for p in D.PLANETS:
        h = D.KARAKA_HOUSE[p]
        si = (ctx.chart[p] + h - 1) % 12
        rekhas = (ctx.shodhita if use_shodhita_rekhas else ctx.bav)[p][si]
        prod = rekhas * sp[p]["sodhya_pinda"]
        nk, rs = C.mod_remainder(prod, 27), C.mod_remainder(prod, 12)
        nk_trines = [((nk - 1 + k) % 27) + 1 for k in (0, 9, 18)]
        rs_trines = [((rs - 1 + k) % 12) + 1 for k in (0, 4, 8)]
        rows.append({
            "planet": p, "significator_house_from_planet": h, "significator_sign": sname(si), "rekhas_used": rekhas,
            "sodhya_pinda": sp[p]["sodhya_pinda"], "product": prod, "nakshatra_number": nk, "nakshatra": D.NAKSHATRAS[nk - 1],
            "nakshatra_trines": [D.NAKSHATRAS[n - 1] for n in nk_trines], "sign_number": rs, "sign": sname(rs - 1),
            "sign_trines": [sname(n - 1) for n in rs_trines], "matters": D.KARAKA_MATTERS[p]})
    return {"settings": settings_echo(ctx), "method": "BPHS Ashtakavarga results chapter (rekhas x Yoga Pinda, mod 27 and mod 12)",
            "uses": "shodhita rekhas" if use_shodhita_rekhas else "raw BAV rekhas (as 'marked' in the planet's Ashtakavarga)",
            "readings": rows,
            "interpretation": ("Per BPHS, harm to the matters of a planet is expected when Saturn transits the derived nakshatra or "
                               "sign, or their trines, especially in an unfavourable dasha; a favourable dasha softens it. This is a "
                               "classical timing heuristic - treat as one indicator among many."),
            "caveat": "Editions differ on whether raw or reduced rekhas are meant; both are available via use_shodhita_rekhas."}


# ------------------------------------------------------------------------------------------------- analysis
# Mean SAV per house. Computed exactly from 20,000 uniformly random charts; agrees with the published JHora sample means
# (11th 31.3, 10th 30.4, 6th 30.3, 7th 25.3, 12th 25.4). The 2nd is 27.3 (not 29.3).
_HOUSE_NORMS = {1: 29.3, 2: 27.3, 3: 29.3, 4: 29.3, 5: 26.3, 6: 30.3, 7: 25.3, 8: 26.3, 9: 26.3, 10: 30.3, 11: 31.3, 12: 25.3}


def get_sav_analysis(state: ChartState, reference: str = "lagna") -> dict[str, Any]:
    ctx = get_ctx(state)
    ref = _ref_sign(ctx, reference)
    hv = C.house_values(ctx.sav, ref)
    h = {i + 1: hv[i] for i in range(12)}
    avg = sum(hv) / 12
    houses = [{"house": i, "sign": sname((ref + i - 1) % 12), "sav": h[i], "band": D.sav_band(h[i]),
               "vs_typical": round(h[i] - _HOUSE_NORMS[i], 1)} for i in range(1, 13)]
    pur = {k: {"houses": v, "sav_sum": sum(h[i] for i in v)} for k, v in D.PURUSHARTHA.items()}
    strongest = max(pur, key=lambda k: pur[k]["sav_sum"])
    weakest = min(pur, key=lambda k: pur[k]["sav_sum"])
    kinds = {k: {"houses": v, "sav_sum": sum(h[i] for i in v), "average": round(sum(h[i] for i in v) / len(v), 1)}
             for k, v in D.HOUSE_KINDS.items()}
    first = sum(h[i] for i in (1, 4, 5, 7, 9, 10))
    rest = sum(h[i] for i in (2, 3, 6, 8, 11, 12))
    rules = [
        {"rule": "11th > 10th", "holds": h[11] > h[10], "values": [h[11], h[10]], "source": "Raman / classical wealth ordering"},
        {"rule": "10th > 1st", "holds": h[10] > h[1], "values": [h[10], h[1]], "source": "Raman / classical wealth ordering"},
        {"rule": "1st > 12th", "holds": h[1] > h[12], "values": [h[1], h[12]], "source": "Raman / classical wealth ordering"},
        {"rule": "11th > 12th", "holds": h[11] > h[12], "values": [h[11], h[12]], "source": "BPHS (Samudaya chapter): 12th fewer than 11th"},
        {"rule": "Lagna has the most rekhas of all houses", "holds": h[1] == max(h.values()),
         "values": [h[1], max(h.values())], "source": "BPHS (Samudaya chapter) - with the above, wealth and comfort"},
        {"rule": "Houses 1,4,5,7,9,10 together exceed houses 2,3,6,8,11,12", "holds": first > rest, "values": [first, rest],
         "source": "popular thumb rule (not BPHS)"},
    ]
    holds = sum(1 for r in rules[:4] if r["holds"])
    sections = {"houses_1_4 (childhood)": sum(h[i] for i in (1, 2, 3, 4)), "houses_5_8 (youth)": sum(h[i] for i in (5, 6, 7, 8)),
                "houses_9_12 (later life)": sum(h[i] for i in (9, 10, 11, 12))}
    trika = {i: {"sav": h[i], "note": "BPHS commentary: for 6/8/12 FEWER rekhas than 25 make the house's (usually negative) results favourable"
                 if h[i] < 25 else "above 25 strengthens the house's own (difficult) results"} for i in (6, 8, 12)}
    return {
        "settings": settings_echo(ctx), "reference": reference, "total": sum(hv), "average_per_house": round(avg, 2),
        "houses": houses, "signs_above_30": [x["sign"] for x in houses if x["sav"] > 30],
        "signs_above_40": [x["sign"] for x in houses if x["sav"] > 40], "signs_below_25": [x["sign"] for x in houses if x["sav"] < 25],
        "strongest_house": max(houses, key=lambda x: x["sav"]), "weakest_house": min(houses, key=lambda x: x["sav"]),
        "purushartha_trikonas": pur, "strongest_purushartha": strongest, "weakest_purushartha": weakest,
        "house_groups": kinds, "life_sections": sections, "strongest_life_section": max(sections, key=sections.get),
        "classical_rules": rules, "wealth_ordering_rules_satisfied": f"{holds} of 4", "trika_houses": trika,
        "how_to_read": ("BPHS bands: >30 favourable, 25-30 medium, <25 adverse (>40 exceptional). Some houses are low in almost every chart "
                        "(7th, 12th), so 'vs_typical' compares each house with its usual level (approximate sample means)."),
    }


def get_planet_analysis(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    sp = ctx.report["pinda"]
    out = []
    for p in D.PLANETS:
        si = ctx.chart[p]
        row = ctx.bav[p]
        rows_sorted = sorted(range(12), key=lambda i: -row[i])
        n_ge4 = sum(1 for v in row if v >= 4)
        out.append({
            "planet": p, "sign": sname(si), "house": ctx.house(si), "bindus_in_own_sign": row[si], "band": D.bindu_band(row[si]),
            "shodhita_bindus_in_own_sign": ctx.shodhita[p][si], "sav_of_sign": ctx.sav[si],
            "bindus_by_house_from_lagna": C.house_values(row, ctx.lagna), "signs_with_4_or_more": n_ge4,
            "best_signs_for_transit": [{"sign": sname(i), "bindus": row[i]} for i in rows_sorted[:3]],
            "weakest_signs_for_transit": [{"sign": sname(i), "bindus": row[i]} for i in rows_sorted[-3:][::-1]],
            "sodhya_pinda": sp[p]["sodhya_pinda"]})
    rank = sorted(out, key=lambda r: -r["sodhya_pinda"])
    return {"settings": settings_echo(ctx), "planets": out, "pinda_ranking": [r["planet"] for r in rank],
            "reading": ("A planet with 5+ bindus in its own sign is well supported natally; 0-2 means that planet delivers with difficulty "
                        "there (Parashara: results of a planet are measured by the rekhas of its own ashtakavarga where it stands). "
                        "Bindus by house show where its transits will be strongest.")}


def get_bhava_report(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    houses = []
    for h in range(1, 13):
        si = ctx.sign_at_house(h)
        lord = D.SIGN_LORDS[si]
        lord_sign = ctx.chart[lord]
        occupants = [p for p in D.PLANETS if ctx.chart[p] == si]
        sav = ctx.sav[si]
        lord_bindu_in_house = ctx.bav[lord][si]
        lord_bindu_own = ctx.bav[lord][lord_sign]
        score = (sav - _HOUSE_NORMS[h]) / 4.0 + (lord_bindu_own - 4) * 0.5 + (lord_bindu_in_house - 4) * 0.25
        label = "well supported" if score >= 1.0 else ("thin" if score <= -1.0 else "mixed")
        houses.append({
            "house": h, "sign": sname(si), "lord": lord, "lord_in_house": ctx.house(lord_sign), "lord_in_sign": sname(lord_sign),
            "sav": sav, "sav_band": D.sav_band(sav), "typical_sav": _HOUSE_NORMS[h],
            "lord_bindus_in_this_house_sign_(own_BAV)": lord_bindu_in_house,
            "lord_bindus_where_it_stands_(own_BAV)": lord_bindu_own,
            "occupants": [{"planet": p, "own_bav_bindus_here": ctx.bav[p][si]} for p in occupants],
            "support_indicator": label, "indicator_score": round(score, 2)})
    return {"settings": settings_echo(ctx), "houses": houses,
            "method": ("Support indicator blends: house SAV relative to its typical level, the lord's own-BAV bindus where the lord stands, "
                       "and the lord's own-BAV bindus in the house sign. It is a transparent heuristic, not a classical verdict; "
                       "judge houses 6/8/12 with the reversed logic (low = easier)."),
            }


def get_karaka_readings(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    rows = []
    for p in D.PLANETS:
        h = D.KARAKA_HOUSE[p]
        si = (ctx.chart[p] + h - 1) % 12
        v = ctx.bav[p][si]
        rows.append({"planet": p, "matters": D.KARAKA_MATTERS[p], "judged_from": f"{h}th house from {p} ({sname(si)})",
                     "bindus": v, "band": D.bindu_band(v), "sav_of_that_sign": ctx.sav[si],
                     "reading": ("many bindus: the matters signified prosper" if v >= 5 else
                                 "middling support" if v == 4 else "few bindus: the matters signified need effort / are delayed")})
    return {"settings": settings_echo(ctx), "readings": rows,
            "source": "BPHS, 'Effects of the Ashtakavarga' (planet-wise significations; Jupiter's 5th = progeny, Saturn's 8th = longevity, ...)",
            "extra": "Per BPHS the number of children is related to the rekhas in Jupiter's 5th when that sign is not a debilitation/enemy sign."}


def render_chart(state: ChartState, what: str = "sav", planet: Optional[str] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    w = what.strip().lower()
    if w == "sav":
        vals, title = ctx.sav, "Sarvashtakavarga"
    elif w in ("bav", "bhinna"):
        p = _planet(planet)
        vals, title = ctx.bav[p], f"{p} Bhinnashtakavarga"
    elif w in ("shodhita_sav", "shodhita"):
        vals, title = ctx.report["shodhana"]["shodhita_sav"], "Shodhita Sarvashtakavarga"
    elif w == "shodhita_bav":
        p = _planet(planet)
        vals, title = ctx.shodhita[p], f"{p} Shodhita BAV"
    else:
        raise AshtakavargaError("what must be one of: sav, bav, shodhita_sav, shodhita_bav (bav/shodhita_bav need planet)")
    occ = {i: [] for i in range(12)}
    for b in D.PLANETS:
        occ[ctx.chart[b]].append(b[:2])
    cells = []
    for i in range(12):
        tag = ("L " if i == ctx.lagna else "") + (" ".join(occ[i]))
        cells.append((D.SIGN_ABBR[i], str(vals[i]), tag.strip()))
    return {"settings": settings_echo(ctx), "title": title, "values_by_sign": dict(zip(D.SIGNS, vals)), "total": sum(vals),
            "south_indian": _south_grid(cells, title, sum(vals)),
            "by_house": [{"house": h, "sign": sname(ctx.sign_at_house(h)), "value": vals[ctx.sign_at_house(h)]} for h in range(1, 13)]}


def _south_grid(cells: list[tuple[str, str, str]], title: str, total: int) -> str:
    w = 13
    layout = [[11, 0, 1, 2], [10, None, None, 3], [9, None, None, 4], [8, 7, 6, 5]]
    sep = "+" + "+".join(["-" * w] * 4) + "+"
    out = [sep]
    for r, row in enumerate(layout):
        for part in range(3):
            line = "|"
            if r in (1, 2):
                c0, c3 = row[0], row[3]
                left = _cell_txt(cells[c0], part, w)
                right = _cell_txt(cells[c3], part, w)
                mid = ""
                if r == 1 and part == 1:
                    mid = title
                elif r == 2 and part == 1:
                    mid = f"total {total}"
                line += left + "|" + mid.center(w * 2 + 1)[: w * 2 + 1] + "|" + right + "|"
            else:
                line += "|".join(_cell_txt(cells[c], part, w) for c in row) + "|"
            out.append(line)
        out.append(_edge_sep(w, r))
    return "\n".join(out)


def _cell_txt(cell: tuple[str, str, str], part: int, w: int) -> str:
    ab, v, tag = cell
    t = f" {ab}" if part == 0 else (f" {v}" if part == 1 else f" {tag}")
    return t[:w].ljust(w)


def _edge_sep(w: int, r: int) -> str:
    # separator after row r: rows 0 and 3 are full; rows 1 and 2 only separate the side columns from the open centre
    if r == 0:
        return "+" + "+".join(["-" * w] * 4) + "+"
    if r == 1:
        return "+" + "-" * w + "+" + " " * (w * 2 + 1) + "+" + "-" * w + "+"
    if r == 2:
        return "+" + "-" * w + "+" + "-" * (w * 2 + 1) + "+" + "-" * w + "+"
    return "+" + "+".join(["-" * w] * 4) + "+"
