"""Ashtakavarga in time: transits, kakshya, timelines, Sade Sati, dasha overlay, muhurta, month/day ratings."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

import av_astro as A
import av_core as C
import av_data as D
import av_engine as E
from av_core import AshtakavargaError
from av_engine import Ctx, fmt, get_ctx, parse_when, sname
from state import ChartState


# ------------------------------------------------------------------------------------------------- helpers
def _verdict(bindus: Optional[int], sav: int) -> str:
    if bindus is None:
        return "SAV only (Rahu/Ketu have no ashtakavarga)"
    if bindus >= 5 and sav >= 28:
        return "supported: strong own bindus and a well-supported sign"
    if bindus >= 5:
        return "good for the planet, but the sign's overall support is thin"
    if bindus == 4:
        return "average"
    if bindus <= 2 and sav < 28:
        return "difficult: few own bindus and a thinly supported sign"
    return "weak for the planet" + (" but cushioned by a strong sign" if sav >= 30 else "")


def sign_row(ctx: Ctx, planet: str, si: int) -> dict[str, Any]:
    r: dict[str, Any] = {"sign": sname(si), "house_from_lagna": ctx.house(si), "house_from_moon": ctx.house(si, ctx.moon),
                         "sav": ctx.sav[si], "sav_band": D.sav_band(ctx.sav[si])}
    if planet in D.PLANETS:
        b = ctx.bav[planet][si]
        r.update({"bindus": b, "band": D.bindu_band(b), "shodhita_bindus": ctx.shodhita[planet][si]})
        r["verdict"] = _verdict(b, ctx.sav[si])
    else:
        r["verdict"] = _verdict(None, ctx.sav[si])
    return r


def kakshya_info(ctx: Ctx, planet: str, lon: float) -> dict[str, Any]:
    k = A.kakshya_of(lon)
    si = A.sign_of(lon)
    out = {"number": k["number"], "lord": k["lord"], "range_in_sign": k["range"]}
    if planet in D.PLANETS:
        c = ctx.prastara[planet][k["lord"]][si]
        out["lord_contributed_bindu"] = bool(c)
        out["reading"] = (f"{k['lord']} gave {planet} a bindu in {sname(si)}: this stretch tends to deliver the sign's good results"
                          if c else f"{k['lord']} gave no bindu to {planet} in {sname(si)}: results in this stretch are muted")
    return out


# ------------------------------------------------------------------------------------------------- snapshot
def transit_overview(state: ChartState, when: Optional[str] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    local = parse_when(when, state)
    jd = E.jd_of(state, local)
    pos = A.sidereal_positions(jd, state.options.ayanamsa, state.options.node_type)
    rows = []
    good = weak = 0
    for b in D.PLANETS + ["Rahu", "Ketu"]:
        lon = pos[b]["longitude"]
        si = A.sign_of(lon)
        row = {"planet": b, "longitude": round(lon, 4), "degree_in_sign": A.dms(A.deg_in_sign(lon)),
               "retrograde": pos[b]["retrograde"], **sign_row(ctx, b, si)}
        if b in D.PLANETS:
            tbl = D.contrib_tables(ctx.opts.moon_table)[b]
            row["classical_gochara"] = {
                "favourable_from_moon": row["house_from_moon"] in tbl["Moon"], "favourable_houses_from_moon": tbl["Moon"],
                "favourable_from_lagna": row["house_from_lagna"] in tbl["Lagna"], "favourable_houses_from_lagna": tbl["Lagna"],
                "agrees_with_bindus": (row["house_from_moon"] in tbl["Moon"]) == (row["bindus"] >= 4)}
            row["kakshya"] = kakshya_info(ctx, b, lon)
            if row["bindus"] >= 4:
                good += 1
            elif row["bindus"] <= 2:
                weak += 1
        rows.append(row)
    jup = next(r for r in rows if r["planet"] == "Jupiter")
    sat = next(r for r in rows if r["planet"] == "Saturn")
    return {"settings": E.settings_echo(ctx), "local_time": fmt(local), "timezone": E.tz_label(state),
            "natal_lagna": sname(ctx.lagna), "natal_moon_sign": sname(ctx.moon), "transits": rows,
            "summary": {"planets_with_4_or_more_bindus": good, "planets_with_2_or_fewer_bindus": weak,
                        "jupiter": f"{jup['sign']} (house {jup['house_from_lagna']}): {jup['bindus']} bindus, SAV {jup['sav']}",
                        "saturn": f"{sat['sign']} (house {sat['house_from_lagna']}): {sat['bindus']} bindus, SAV {sat['sav']}"},
            "gochara_note": ("classical_gochara: the houses from the natal Moon (and Lagna) in which each planet's transit is classically favourable are exactly "
                             "the houses that the Moon (resp. Lagna) contributes to that planet's Ashtakavarga. Ashtakavarga refines that single-reference rule "
                             "by adding the other six contributors."),
            "reading_guide": ("5+ bindus in the transiting planet's own BAV = results of that house/sign tend to come easily; 4 = middling; "
                              "3 or fewer = effort/delay. The sign's SAV is the background (BPHS: >30 favourable, <25 adverse). Within the sign, "
                              "the kakshya lord's bindu refines the timing. Always read with the running dasha.")}


def kakshya_for_position(state: ChartState, planet: str, sign: str, degree: float) -> dict[str, Any]:
    ctx = get_ctx(state)
    p = E._planet(planet)
    from state import parse_sign
    si = parse_sign(sign)
    if not 0 <= degree < 30:
        raise AshtakavargaError("degree must be 0 <= degree < 30 (degrees within the sign)")
    lon = si * 30 + degree
    k = kakshya_info(ctx, p, lon)
    p_row = {"contributors_giving_bindu_in_this_sign": [s for s in D.SOURCES if ctx.prastara[p][s][si]],
             "contributors_not_giving": [s for s in D.SOURCES if not ctx.prastara[p][s][si]]}
    return {"settings": E.settings_echo(ctx), "planet": p, "sign": sname(si), "degree": degree, "kakshya": k,
            "sign_info": sign_row(ctx, p, si), **p_row,
            "all_kakshyas_in_sign": [{"number": i + 1, "lord": D.KAKSHYA_LORDS[i], "range": A.kakshya_table()[i]["range"],
                                      "lord_contributed": bool(ctx.prastara[p][D.KAKSHYA_LORDS[i]][si])} for i in range(8)]}


# ------------------------------------------------------------------------------------------------- timelines
def _segments(ctx: Ctx, planet: str, start: datetime, end: datetime, kakshya: bool) -> tuple[list[dict[str, Any]], bool]:
    state = ctx.state
    if planet not in D.PLANETS:
        raise AshtakavargaError("planet must be one of Sun..Saturn")
    jd0, jd1 = E.jd_of(state, start), E.jd_of(state, end)
    size = D.KAKSHYA_SIZE if kakshya else 30.0
    n = int(round(360 / size))
    ay, nt = state.options.ayanamsa, state.options.node_type
    ev = A.find_crossings(planet, jd0, jd1, size, ay, nt, E._MAX_EVENTS)
    truncated = len(ev) >= E._MAX_EVENTS
    lon0, _ = A.sidereal_longitude(jd0, planet, ay, nt)
    cell, t0, entry = int(lon0 // size) % n, jd0, "start of range"
    raw: list[tuple[int, float, float, str]] = []
    for e in ev:
        raw.append((cell, t0, e["jd"], entry))
        cell, t0 = e["to_index"], e["jd"]
        entry = "retrograde re-entry" if e["direction"] < 0 else "direct entry"
    raw.append((cell, t0, jd1, entry))
    segs = []
    for cell, a, b, entry in raw:
        si = cell // 8 if kakshya else cell
        row: dict[str, Any] = {"from": fmt(E.local_of(state, a)), "to": fmt(E.local_of(state, b)), "days": round(b - a, 2),
                               "entry": entry, **sign_row(ctx, planet, si)}
        if kakshya:
            k = cell % 8
            lord = D.KAKSHYA_LORDS[k]
            row["kakshya"] = {"number": k + 1, "lord": lord, "lord_contributed_bindu": bool(ctx.prastara[planet][lord][si])}
        segs.append(row)
    return segs, truncated


def _check_range(start: datetime, end: datetime, planet: str, kakshya: bool) -> None:
    if end <= start:
        raise AshtakavargaError("end must be after start")
    days = (end - start).days
    limits = {"Moon": 120 if kakshya else 800, "Mercury": 700, "Venus": 1500, "Sun": 2000, "Mars": 3000}
    lim = limits.get(planet, 20000)
    if kakshya and planet in ("Sun", "Mercury", "Venus", "Mars"):
        lim = min(lim, 800)
    if kakshya and planet in ("Jupiter", "Saturn"):
        lim = min(lim, 3650)
    if days > lim:
        raise AshtakavargaError(f"range of {days} days is too long for {planet}{' with kakshya' if kakshya else ''}; maximum {lim} days")


def planet_timeline(state: ChartState, planet: str, start: Optional[str] = None, end: Optional[str] = None,
                    include_kakshya: bool = False) -> dict[str, Any]:
    ctx = get_ctx(state)
    p = E._planet(planet)
    s = parse_when(start, state)
    default_len = {"Moon": 30, "Mercury": 365, "Venus": 365, "Sun": 365, "Mars": 730, "Jupiter": 1460, "Saturn": 1460}[p]
    e = parse_when(end, state, default=s + timedelta(days=default_len))
    _check_range(s, e, p, include_kakshya)
    segs, trunc = _segments(ctx, p, s, e, include_kakshya)
    return {"settings": E.settings_echo(ctx), "planet": p, "from": fmt(s), "to": fmt(e), "timezone": E.tz_label(state),
            "kakshya_detail": include_kakshya, "segments": segs, "segment_count": len(segs), "truncated": trunc,
            "note": ("Each segment is the stretch during which the planet stays in one " + ("kakshya (3°45')" if include_kakshya else "sign") +
                     "; retrograde re-entries are listed as separate segments. Times are local to the chart's timezone. "
                     "Transit positions use the Rasi (D1) zodiac whatever divisional chart the ashtakavarga was built on.")}


def strong_windows(state: ChartState, planet: str, start: Optional[str] = None, end: Optional[str] = None, min_bindus: int = 5,
                   require_kakshya_support: bool = False, min_sav: int = 0) -> dict[str, Any]:
    ctx = get_ctx(state)
    p = E._planet(planet)
    s = parse_when(start, state)
    default_len = {"Moon": 30, "Mercury": 365, "Venus": 365, "Sun": 365, "Mars": 730, "Jupiter": 1460, "Saturn": 1460}[p]
    e = parse_when(end, state, default=s + timedelta(days=default_len))
    _check_range(s, e, p, require_kakshya_support)
    segs, trunc = _segments(ctx, p, s, e, require_kakshya_support)
    keep = [x for x in segs if x["bindus"] >= min_bindus and x["sav"] >= min_sav and
            (not require_kakshya_support or x["kakshya"]["lord_contributed_bindu"])]
    # merge consecutive kept segments that touch
    merged: list[dict[str, Any]] = []
    for x in keep:
        if merged and merged[-1]["to"] == x["from"] and merged[-1]["sign"] == x["sign"]:
            merged[-1]["to"] = x["to"]
            merged[-1]["days"] = round(merged[-1]["days"] + x["days"], 2)
        else:
            merged.append(dict(x))
    return {"settings": E.settings_echo(ctx), "planet": p, "criteria": {"min_bindus": min_bindus, "min_sav": min_sav,
            "kakshya_lord_must_contribute": require_kakshya_support}, "from": fmt(s), "to": fmt(e), "windows": merged,
            "window_count": len(merged), "total_days": round(sum(w["days"] for w in merged), 1), "truncated": trunc}


def slow_planet_outlook(state: ChartState, when: Optional[str] = None, months: int = 36) -> dict[str, Any]:
    ctx = get_ctx(state)
    if not 1 <= months <= 120:
        raise AshtakavargaError("months must be between 1 and 120")
    s = parse_when(when, state)
    e = s + timedelta(days=int(months * 30.44))
    out: dict[str, Any] = {"settings": E.settings_echo(ctx), "from": fmt(s), "to": fmt(e), "timezone": E.tz_label(state)}
    for p in ("Saturn", "Jupiter"):
        segs, _ = _segments(ctx, p, s, e, False)
        out[p.lower()] = [{k: v for k, v in x.items() if k in ("from", "to", "sign", "house_from_lagna", "house_from_moon", "bindus",
                                                                "band", "sav", "entry", "verdict")} for x in segs]
    sa = out["saturn"]
    out["headline"] = [f"Saturn in {x['sign']} ({x['from']} -> {x['to']}): {x['bindus']} bindus, SAV {x['sav']} - {x['verdict']}" for x in sa]
    out["headline"] += [f"Jupiter in {x['sign']} ({x['from']} -> {x['to']}): {x['bindus']} bindus, SAV {x['sav']} - {x['verdict']}"
                        for x in out["jupiter"]]
    return out


def sade_sati(state: ChartState, when: Optional[str] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    s = parse_when(when, state)
    jd = E.jd_of(state, s)
    ay, nt = state.options.ayanamsa, state.options.node_type
    lon, _ = A.sidereal_longitude(jd, "Saturn", ay, nt)
    si = A.sign_of(lon)
    h = ctx.house(si, ctx.moon)
    phase = {12: "Sade Sati - rising phase (Saturn 12th from Moon)", 1: "Sade Sati - peak phase (Saturn over the Moon sign)",
             2: "Sade Sati - setting phase (Saturn 2nd from Moon)", 8: "Ashtama Shani (Saturn 8th from Moon)",
             4: "Kantaka / Ardhashtama Shani (Saturn 4th from Moon)"}.get(h, "no Sade Sati / Shani dosha by sign from the Moon")
    around = [(ctx.moon - 1) % 12, ctx.moon, (ctx.moon + 1) % 12]
    sat_bav = ctx.bav["Saturn"]
    three = [{"phase": n, "sign": sname(i), "saturn_bindus": sat_bav[i], "band": D.bindu_band(sat_bav[i]), "sav": ctx.sav[i]}
             for n, i in zip(("rising (12th from Moon)", "peak (Moon sign)", "setting (2nd from Moon)"), around)]
    tot = sum(sat_bav[i] for i in around)
    segs, _ = _segments(ctx, "Saturn", s - timedelta(days=365 * 9), s + timedelta(days=365 * 12), False)
    windows = []
    for x in segs:
        hm = x["house_from_moon"]
        if hm in (12, 1, 2, 4, 8):
            label = {12: "Sade Sati rising", 1: "Sade Sati peak", 2: "Sade Sati setting", 4: "Kantaka (4th)", 8: "Ashtama (8th)"}[hm]
            windows.append({"phase": label, "from": x["from"], "to": x["to"], "sign": x["sign"], "saturn_bindus": x["bindus"],
                            "sav": x["sav"], "entry": x["entry"]})
    return {"settings": E.settings_echo(ctx), "as_of": fmt(s), "natal_moon_sign": sname(ctx.moon),
            "saturn_now": {"sign": sname(si), "house_from_moon": h, "retrograde": A.sidereal_longitude(jd + 0.01, "Saturn", ay, nt)[1] < 0,
                           "bindus_in_sign": sat_bav[si], "sav": ctx.sav[si]},
            "status": phase, "sade_sati_signs_saturn_bindus": three, "total_saturn_bindus_across_the_three_signs": tot,
            "severity_hint": ("lighter: Saturn is well supported across the three signs (above the ~9.75 average)" if tot >= 13 else
                              "moderate: close to the average (~9.75 for three signs)" if tot >= 8 else
                              "heavier: Saturn is thinly supported across the three signs"),
            "windows_from_9y_before_to_12y_after": windows,
            "note": ("Bindus show how smoothly Saturn is likely to move through each sign (5+ in a phase's sign = productive, 3 or fewer = strain). "
                     "Sade Sati status uses whole signs from the natal Moon. The severity hint is a rule of thumb: Saturn averages 3.25 bindus per sign, "
                     "so about 9.75 across three signs; 13+ is clearly above average, under 8 clearly below.")}


# ------------------------------------------------------------------------------------------------- dasha overlay
def _lord_profile(ctx: Ctx, lord: str) -> dict[str, Any]:
    si = ctx.chart[lord] if lord in ctx.chart else None
    if si is None:
        raise AshtakavargaError(f"{lord} not in chart")
    prof: dict[str, Any] = {"lord": lord, "natal_sign": sname(si), "natal_house": ctx.house(si), "sav_of_sign": ctx.sav[si]}
    if lord in D.PLANETS:
        prof["own_bav_bindus_in_natal_sign"] = ctx.bav[lord][si]
        prof["band"] = D.bindu_band(ctx.bav[lord][si])
        owned = [(i, sname(i)) for i in range(12) if D.SIGN_LORDS[i] == lord]
        prof["houses_ruled"] = [{"house": ctx.house(i), "sign": n, "sav": ctx.sav[i], "own_bav_bindus_there": ctx.bav[lord][i]}
                                for i, n in owned]
        prof["sodhya_pinda"] = ctx.report["pinda"][lord]["sodhya_pinda"]
    else:
        disp = D.SIGN_LORDS[si]
        prof["note"] = "Rahu/Ketu have no ashtakavarga; judged through their dispositor"
        prof["dispositor"] = disp
        prof["dispositor_bindus_in_its_sign"] = ctx.bav[disp][ctx.chart[disp]]
    return prof


def dasha_overlay(state: ChartState, when: Optional[str] = None, depth: int = 3, list_mahadashas: bool = False,
                  year_days: float = 365.25) -> dict[str, Any]:
    ctx = get_ctx(state)
    if ctx.nat["mode"] != "birth":
        raise AshtakavargaError("dasha needs birth data (the Moon's exact longitude); it is not available with `placements`")
    if not 1 <= depth <= 3:
        raise AshtakavargaError("depth must be 1, 2 or 3")
    if not 300 <= year_days <= 400:
        raise AshtakavargaError("year_days must be between 300 and 400 (365.25 default; 365.2422 tropical; 365.2564 sidereal; 360 savana)")
    local = parse_when(when, state)
    jd = E.jd_of(state, local)
    moon_lon = ctx.nat["longitudes"]["Moon"]
    tree = A.vimshottari(moon_lon, ctx.nat["jd"], depth, year_days)
    chain = A.dasha_at(tree, jd)
    if not chain:
        raise AshtakavargaError("date is outside the 120-year Vimshottari span from birth")
    names = ["Mahadasha", "Antardasha", "Pratyantardasha"]
    cur = []
    for i, n in enumerate(chain):
        item = {"level": names[i], **_lord_profile(ctx, n["lord"]), "from": fmt(E.local_of(state, n["start_jd"])),
                "to": fmt(E.local_of(state, n["end_jd"]))}
        cur.append(item)
    if len(chain) >= 2 and chain[0]["lord"] in D.PLANETS:
        ad_sign = ctx.chart[chain[1]["lord"]]
        cur[1]["bindus_of_this_sign_in_mahadasha_lord_BAV"] = ctx.bav[chain[0]["lord"]][ad_sign]
    nk = A.nakshatra_of(moon_lon)
    out: dict[str, Any] = {"settings": E.settings_echo(ctx), "as_of": fmt(local), "birth_moon_nakshatra": nk, "year_length_days": year_days,
                           "running": cur,
                           "reading_hint": ("A dasha lord with 5+ bindus in its own BAV where it stands, ruling houses with a high SAV and its own "
                                            "bindus, tends to deliver; thin support asks for effort. Judge together with the lord's houses, "
                                            "aspects and the transits (see get_transit_ashtakavarga).")}
    if len(chain) >= 2:
        nxt = [n for n in chain[0]["children"] if n["start_jd"] >= chain[1]["end_jd"] - 1e-9][:3] if chain[0]["children"] else []
        out["next_antardashas"] = [{"lord": n["lord"], "from": fmt(E.local_of(state, n["start_jd"])), "to": fmt(E.local_of(state, n["end_jd"])),
                                    "own_bav_bindus_in_natal_sign": ctx.bav[n["lord"]][ctx.chart[n["lord"]]] if n["lord"] in D.PLANETS else None,
                                    "sav_of_sign": ctx.sav[ctx.chart[n["lord"]]]} for n in nxt]
    if list_mahadashas:
        out["mahadashas"] = [{"lord": m["lord"], "from": fmt(E.local_of(state, m["start_jd"]), False), "to": fmt(E.local_of(state, m["end_jd"]), False),
                              "own_bav_bindus_in_natal_sign": ctx.bav[m["lord"]][ctx.chart[m["lord"]]] if m["lord"] in D.PLANETS else None,
                              "sav_of_sign": ctx.sav[ctx.chart[m["lord"]]]} for m in tree]
    return out


# ------------------------------------------------------------------------------------------------- muhurta & ratings
def muhurta_support(state: ChartState, when: str, latitude: Optional[float] = None, longitude: Optional[float] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    local = parse_when(when, state)
    jd = E.jd_of(state, local)
    ay, nt = state.options.ayanamsa, state.options.node_type
    lat = latitude if latitude is not None else state.latitude
    lon = longitude if longitude is not None else state.longitude
    pos = {b: A.sidereal_longitude(jd, b, ay, nt)[0] for b in ("Sun", "Moon", "Jupiter")}
    rows = []
    for b, l in pos.items():
        si = A.sign_of(l)
        rows.append({"body": b, "sign": sname(si), "sav": ctx.sav[si], "band": D.sav_band(ctx.sav[si]), "own_bav_bindus": ctx.bav[b][si]})
    if lat is not None and lon is not None:
        al = A.ascendant_longitude(jd, lat, lon, ay)
        si = A.sign_of(al)
        rows.append({"body": "Ascendant (muhurta lagna)", "sign": sname(si), "sav": ctx.sav[si], "band": D.sav_band(ctx.sav[si])})
    else:
        al = None
    strong = sum(1 for r in rows if r["sav"] > 30)
    low = sum(1 for r in rows if r["sav"] < 25)
    verdict = ("favourable" if strong >= 2 and low == 0 else "unfavourable" if low >= 2 else "mixed")
    return {"settings": E.settings_echo(ctx), "moment": fmt(local), "timezone": E.tz_label(state), "support": rows,
            "bodies_in_signs_above_30": strong, "bodies_in_signs_below_25": low, "verdict": verdict,
            "method": ("BPHS (Samudaya chapter): auspicious acts - marriage etc. - are best done when the Sun (month), Jupiter (year), the Moon "
                       "(day, Chandra bala) and the rising sign are in signs rich in Sarvashtakavarga rekhas (>30), avoiding signs below 25. "
                       "This is the natal-chart SAV of the person/event owner."),
            "ascendant_not_computed": al is None}


def muhurta_windows(state: ChartState, date: str, latitude: Optional[float] = None, longitude: Optional[float] = None,
                    min_ascendant_sav: int = 28, step_minutes: int = 10) -> dict[str, Any]:
    ctx = get_ctx(state)
    lat = latitude if latitude is not None else state.latitude
    lon = longitude if longitude is not None else state.longitude
    if lat is None or lon is None:
        raise AshtakavargaError("latitude and longitude are needed to compute the rising sign")
    if not 1 <= step_minutes <= 60:
        raise AshtakavargaError("step_minutes must be 1..60")
    day = parse_when(date, state).replace(hour=0, minute=0, second=0)
    ay, nt = state.options.ayanamsa, state.options.node_type
    wins: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    t = day
    end = day + timedelta(days=1)
    while t < end:
        jd = E.jd_of(state, t)
        si = A.sign_of(A.ascendant_longitude(jd, lat, lon, ay))
        ok = ctx.sav[si] >= min_ascendant_sav
        if ok and cur is not None and cur["sign"] == sname(si):
            cur["to"] = fmt(t + timedelta(minutes=step_minutes))
        elif ok:
            cur = {"from": fmt(t), "to": fmt(t + timedelta(minutes=step_minutes)), "sign": sname(si), "ascendant_sav": ctx.sav[si],
                   "band": D.sav_band(ctx.sav[si])}
            wins.append(cur)
        else:
            cur = None
        t += timedelta(minutes=step_minutes)
    jd_noon = E.jd_of(state, day + timedelta(hours=12))
    moon_sign = A.sign_of(A.sidereal_longitude(jd_noon, "Moon", ay, nt)[0])
    sun_sign = A.sign_of(A.sidereal_longitude(jd_noon, "Sun", ay, nt)[0])
    return {"settings": E.settings_echo(ctx), "date": fmt(day, False), "timezone": E.tz_label(state), "criteria": {"min_ascendant_sav": min_ascendant_sav},
            "windows": wins, "sun_sign_today": {"sign": sname(sun_sign), "sav": ctx.sav[sun_sign]},
            "moon_sign_at_noon": {"sign": sname(moon_sign), "sav": ctx.sav[moon_sign]},
            "note": "Windows are when the rising sign has at least the requested SAV in the natal chart; check the Sun/Moon rows and your other muhurta rules (tithi, nakshatra, panchaka, rahu kala) separately."}


def sun_month_ratings(state: ChartState, year: Optional[int] = None) -> dict[str, Any]:
    ctx = get_ctx(state)
    y = year or parse_when(None, state).year
    s, e = datetime(y, 1, 1), datetime(y + 1, 1, 1)
    segs, _ = _segments(ctx, "Sun", s, e, False)
    rows = [{"from": x["from"], "to": x["to"], "sun_sign": x["sign"], "sav": x["sav"], "band": x["sav_band"], "sun_bindus_own_bav": x["bindus"],
             "advice": ("auspicious month for important undertakings" if x["sav"] > 30 else "avoid launching major auspicious events" if x["sav"] < 25 else "ordinary")}
            for x in segs]
    return {"settings": E.settings_echo(ctx), "year": y, "months": rows, "best_months": [r["sun_sign"] for r in sorted(rows, key=lambda r: -r["sav"])[:3]],
            "weakest_months": [r["sun_sign"] for r in sorted(rows, key=lambda r: r["sav"])[:3]],
            "source": "BPHS Samudaya chapter v. 29-31: the month (and year, nakshatra) of a sign with more than 30 rekhas is auspicious; check Ashtakavarga before functions like marriage."}


def moon_day_ratings(state: ChartState, start: Optional[str] = None, days: int = 30) -> dict[str, Any]:
    ctx = get_ctx(state)
    if not 1 <= days <= 120:
        raise AshtakavargaError("days must be between 1 and 120")
    s = parse_when(start, state)
    segs, _ = _segments(ctx, "Moon", s, s + timedelta(days=days), False)
    rows = [{"from": x["from"], "to": x["to"], "moon_sign": x["sign"], "house_from_lagna": x["house_from_lagna"],
             "house_from_moon": x["house_from_moon"], "sav": x["sav"], "band": x["sav_band"], "moon_bindus_own_bav": x["bindus"],
             "rating": ("excellent" if x["sav"] > 30 and x["bindus"] >= 5 else "good" if x["sav"] > 30 or x["bindus"] >= 5 else
                        "poor" if x["sav"] < 25 or x["bindus"] <= 2 else "ordinary")} for x in segs]
    return {"settings": E.settings_echo(ctx), "from": fmt(s), "days": days, "timezone": E.tz_label(state), "moon_stays": rows,
            "best": sorted(rows, key=lambda r: (-r["sav"], -r["moon_bindus_own_bav"]))[:5],
            "source": "BPHS: the Moon's transit through the sign with the most rekhas is best for beginning auspicious acts (Chandra bala via Samudaya)."}


# ------------------------------------------------------------------------------------------------- variants
def compare_variants(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    combos = []
    for mt in ("standard", "pvr"):
        for lo in (False, True):
            for rm in ("standard", "virgo6"):
                o = C.AVOptions(moon_table=mt, rasimana=rm, lagna_occupies=lo, nodes_occupy=False)
                r = C.full_report(ctx.chart, o)
                combos.append({"moon_table": mt, "lagna_occupies": lo, "rasimana": rm, "sav": r["sav"],
                               "shodhita_sav": r["shodhana"]["shodhita_sav"],
                               "sodhya_pindas": {p: r["pinda"][p]["sodhya_pinda"] for p in D.PLANETS},
                               "moon_bav": r["bav"]["Moon"]})
    base = combos[0]
    for c in combos:
        c["sav_differs_from_standard_signs"] = [D.SIGNS[i] for i in range(12) if c["sav"][i] != base["sav"][i]]
        c["pinda_differences"] = {p: c["sodhya_pindas"][p] - base["sodhya_pindas"][p] for p in D.PLANETS if c["sodhya_pindas"][p] != base["sodhya_pindas"][p]}
    return {"settings": E.settings_echo(ctx), "variants": combos,
            "explanation": ("moon_table changes the raw Moon BAV and therefore the SAV (the other six tables are not disputed). lagna_occupies and "
                            "rasimana only affect shodhana-based numbers (shodhita SAV, pindas). If the outcome of an analysis flips between variants, "
                            "treat it as inconclusive.")}
