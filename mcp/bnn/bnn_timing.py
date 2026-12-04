"""BNN timing tools built on bnn_transit + bnn_events. Facts about windows; no probabilities."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import bnn_astro as A
import bnn_data as D
import bnn_events as E
import bnn_rules as R
import bnn_transit as T
from bnn_chart import Chart

MAX_WINDOWS = 200


def snapshot(chart: Chart, opt: R.Opt, on_date: Optional[str], transit_planets=None) -> dict:
    ctx = T.ctx_for(chart)
    when = T.parse_when(on_date)
    jd = A.jd_ut(when)
    tps = transit_planets or T.TRANSIT_PLANETS
    w = D.weights(opt.weights)
    rows = []
    for tp in tps:
        lon, sp = ctx.lon_speed(tp, jd)
        s = A.sign_of(lon)
        links = []
        for np_ in chart.planets:
            n = D.pos_from(chart.sign(np_), s)
            if w[n] > 0:
                links.append({"natal_planet": np_, "position_from_natal": n, "class": D.POSITION_CLASS[n], "weight": w[n]})
        links.sort(key=lambda x: -x["weight"])
        rows.append({"transit_planet": tp, "sign": D.SIGNS[s], "degree": A.dms(A.deg_in_sign(lon)), "retrograde": sp < 0,
                     "links_to_natal": links})
    return {"date": when.strftime("%Y-%m-%d"), "age": round(T.age_at(chart, jd), 2), "transits": rows,
            "jupiter_sign_for_five_factor": next(r["sign"] for r in rows if r["transit_planet"] == "Jupiter") if "Jupiter" in tps else None,
            "rule_ids": ["BNN-T01", "BNN-T02"]}


def contacts(chart: Chart, transit_planet: str, natal_planet: str, positions: list[int], jd0: float, jd1: float,
             exact: bool = True) -> dict:
    ctx = T.ctx_for(chart)
    segs = T.sign_segments(ctx, transit_planet, jd0, jd1)
    wins = T.contact_windows(chart, transit_planet, natal_planet, positions, jd0, jd1, ctx, segs)
    out = {"transit_planet": transit_planet, "natal_planet": natal_planet, "natal_sign": D.SIGNS[chart.sign(natal_planet)],
           "positions_used": positions, "windows": [T.window_row(chart, x) for x in wins[:MAX_WINDOWS]],
           "truncated": len(wins) > MAX_WINDOWS, "rule_ids": ["BNN-T01", "BNN-T02"]}
    if exact and chart.lon(natal_planet) is not None:
        pts = []
        base = chart.lon(natal_planet)
        for n in positions:
            off = {1: 0, 5: 120, 9: 240, 7: 180}.get(n)
            if off is None:
                continue
            for c in T.exact_crossings(ctx, transit_planet, (base + off) % 360, jd0, jd1):
                pts.append(T.crossing_row(chart, c, "%s %s° natal %s" % ("conjunction" if off == 0 else "trine" if off in (120, 240) else "opposition", off, natal_planet)))
        pts.sort(key=lambda r: r["date"])
        out["exact_degree_crossings"] = pts[:MAX_WINDOWS]
        out["exact_note"] = "Exact crossings are by degree (same-sign windows use signs). Retrograde passes are listed separately."
    return out


def slow_rounds(chart: Chart, planet: str, jd0: float, jd1: float, positions=None) -> dict:
    """Rao-style table: for each natal planet, when `planet` (Jupiter/Saturn/Rahu/Ketu) is in its sign (default same sign)."""
    positions = positions or [1]
    ctx = T.ctx_for(chart)
    segs = T.sign_segments(ctx, planet, jd0, jd1)
    rows = []
    for np_ in chart.planets:
        if np_ == planet:
            label = "own natal sign (return)"
        else:
            label = None
        for w in T.contact_windows(chart, planet, np_, positions, jd0, jd1, ctx, segs):
            r = T.window_row(chart, w)
            r.update({"natal_planet": np_, "note": label})
            rows.append(r)
    rows.sort(key=lambda r: (r["age_from"], r["natal_planet"]))
    return {"transit_planet": planet, "positions_used": positions, "contacts_in_order": rows[:MAX_WINDOWS], "truncated": len(rows) > MAX_WINDOWS,
            "ingresses": [T.seg_row(chart, ctx, planet, s) for s in segs], "rule_ids": ["BNN-T01", "BNN-T02", "BNN-Q01"]}


def double_transit(chart: Chart, natal_planet: str, positions: list[int], jd0: float, jd1: float, saturn_positions=None) -> dict:
    ctx = T.ctx_for(chart)
    j = T.contact_windows(chart, "Jupiter", natal_planet, positions, jd0, jd1, ctx)
    s = T.contact_windows(chart, "Saturn", natal_planet, saturn_positions or positions, jd0, jd1, ctx)
    both = T.intersect(j, s)
    return {"natal_planet": natal_planet, "natal_sign": D.SIGNS[chart.sign(natal_planet)], "jupiter_positions": positions,
            "saturn_positions": saturn_positions or positions,
            "jupiter_windows": [T.window_row(chart, x) for x in j], "saturn_windows": [T.window_row(chart, x) for x in s],
            "double_transit_windows": [{"from": T.jd_date(x["start"]), "to": T.jd_date(x["end"]), "age_from": round(T.age_at(chart, x["start"]), 2),
                                        "age_to": round(T.age_at(chart, x["end"]), 2), "days": round(x["end"] - x["start"], 1)} for x in both],
            "rule_ids": ["BNN-T06"], "source": "S7", "tier": "C",
            "note": "Jupiter-Saturn double transit is taught in course material (S7); the exact criteria used by teachers are not published in the pages read."}


def bandhana(chart: Chart, opt: R.Opt, planet: str, jd0: Optional[float] = None, jd1: Optional[float] = None) -> dict:
    k = R.kartari(chart, planet, opt)
    enemies = []
    for side, g in (("2nd", k["front_2nd"]), ("12th", k["rear_12th"])):
        for p, a in g["attitudes"].items():
            if a == "enemy":
                enemies.append({"planet": p, "in": side})
    out = {"planet": planet, "bound": bool(enemies), "obstructing_enemies_in_2nd_12th": enemies, "kartari": k["overall"],
           "signifies": [r[0] for r in D.RELATION_KARAKAS if r[1] == planet], "rule_ids": ["BNN-B01", "BNN-K01"], "source": "S7", "tier": "C"}
    if jd0 is not None and chart.source == "birth":
        out["release_or_activation"] = double_transit(chart, planet, [1, 5, 9], jd0, jd1)["double_transit_windows"]
    return out


def event_windows(chart: Chart, event: str, opt: R.Opt, jd0: float, jd1: float, include_roles=("primary", "secondary", "fine_tune"),
                  min_score: float = 0.0, max_windows: int = 30) -> dict:
    ctx = T.ctx_for(chart)
    w = D.weights(opt.weights)
    sigs = [s for s in E.event_signatures(chart, event) if s["role"] in include_roles]
    if not sigs:
        raise ValueError("no transit signatures for %r with this chart" % event)
    cache: dict = {}
    items = []
    for sg in sigs:
        tp = sg["transit_planet"]
        if tp not in cache:
            cache[tp] = T.sign_segments(ctx, tp, jd0, jd1)
        for win in T.contact_windows(chart, tp, sg["natal_planet"], sg["positions"], jd0, jd1, ctx, cache[tp]):
            wt = w[win["position"]] / 100.0 * E.PLANET_MULT[tp]
            if sg["role"] == "caution":
                wt = 0.0
            items.append({"start": win["start"], "end": win["end"], "label": sg["label"], "weight": wt,
                          "transit_planet": tp, "natal_planet": sg["natal_planet"], "role": sg["role"]})
    segs = T.sweep(items)
    rows = []
    for s in segs:
        if s["score"] < min_score:
            continue
        act = [i for i in items if i["start"] <= s["start"] and i["end"] >= s["end"]]
        tps = {i["transit_planet"] for i in act if i["weight"] > 0}
        rows.append({"from": T.jd_date(s["start"]), "to": T.jd_date(s["end"]), "age_from": round(T.age_at(chart, s["start"]), 2),
                     "age_to": round(T.age_at(chart, s["end"]), 2), "days": round(s["end"] - s["start"], 1),
                     "score": round(s["score"], 3), "jupiter_and_saturn_both_active": {"Jupiter", "Saturn"} <= tps,
                     "active_signatures": [{"label": i["label"], "role": i["role"]} for i in act],
                     "caution_signatures": [i["label"] for i in act if i["role"] == "caution"]})
    ranked = sorted(rows, key=lambda r: (-r["score"], r["from"]))[:max_windows]
    return {"event": event, "signatures": sigs, "windows_by_score": ranked, "windows_chronological": sorted(ranked, key=lambda r: r["from"]),
            "segments_total": len(rows),
            "scoring": ("score = sum over active signatures of (relation weight / 100) x planet factor (Jupiter 1.0, Saturn 0.7, Rahu/Ketu 0.5, Mars 0.4); "
                        "weights profile '%s'. It orders windows by how many stated links overlap. It is not a probability." % opt.weights),
            "rule_ids": ["BNN-T01", "BNN-T02", "BNN-T04", "BNN-T05"]}


def retrograde_episodes(chart: Chart, planet: str, jd0: float, jd1: float) -> dict:
    ctx = T.ctx_for(chart)
    eps = T.retro_episodes(ctx, planet, jd0, jd1)
    rows = []
    for e in eps:
        inside = []
        for q in chart.planets:
            lq = chart.lon(q)
            if lq is None or q == planet:
                continue
            back = (e["start_lon"] - lq) % 360.0       # how far back from the station the natal planet lies
            if back <= e["arc_deg"]:
                inside.append({"natal_planet": q, "degrees_from_retro_station": round(back, 2)})
        signs_touched = sorted({e["start_sign"], e["end_sign"]})
        rows.append({"from": T.jd_date(e["start"]), "to": T.jd_date(e["end"]), "age_from": round(T.age_at(chart, e["start"]), 2),
                     "age_to": round(T.age_at(chart, e["end"]), 2), "days": round(e["end"] - e["start"], 1),
                     "retro_starts_at": "%s %s" % (D.SIGNS[e["start_sign"]], A.dms(A.deg_in_sign(e["start_lon"]))),
                     "direct_again_at": "%s %s" % (D.SIGNS[e["end_sign"]], A.dms(A.deg_in_sign(e["end_lon"]))),
                     "arc_deg": round(e["arc_deg"], 2), "kind": e["kind"],
                     "natal_planets_inside_the_retro_arc": inside,
                     "natal_planets_in_signs_touched": {D.SIGNS[sg]: chart.in_sign(sg) for sg in signs_touched},
                     "began_before_range": e["began_before_range"], "ended_after_range": e["ended_after_range"]})
    return {"planet": planet, "episodes": rows[:MAX_WINDOWS], "count": len(rows), "truncated": len(rows) > MAX_WINDOWS,
            "note": ("S15 describes three kinds of retrogression; the ephemeris shows two (within a sign, and crossing back into the previous sign), which are the ones reported. "
                     "Natal planets inside the arc are the ones lying in the stretch the planet covers while retrograde."),
            "rule_ids": ["BNN-D05", "BNN-D06"], "source": "S15", "tier": "C"}


def exchange_triggers(chart: Chart, opt: R.Opt, jd0: float, jd1: float, planets=("Jupiter", "Saturn")) -> dict:
    """Windows in which Jupiter or Saturn transits a sign involved in a natal exchange (S16)."""
    pairs = R.parivartana(chart, opt.friendship)
    ctx = T.ctx_for(chart)
    segs = {tp: T.sign_segments(ctx, tp, jd0, jd1) for tp in planets}
    out = []
    for pv in pairs:
        a, b = pv["planets"]
        rows = []
        for tp in planets:
            for np_ in (a, b):
                for w in T.contact_windows(chart, tp, np_, [1], jd0, jd1, ctx, segs[tp]):
                    r = T.window_row(chart, w)
                    r.update({"transit_planet": tp, "in_the_sign_of_natal": np_})
                    rows.append(r)
        rows.sort(key=lambda r: r["from"])
        both = []
        if len(planets) == 2:
            both = [{"from": T.jd_date(x["start"]), "to": T.jd_date(x["end"]), "days": round(x["end"] - x["start"], 1)}
                    for x in T.intersect([w for w in _union(chart, planets[0], a, b, jd0, jd1, ctx, segs)], [w for w in _union(chart, planets[1], a, b, jd0, jd1, ctx, segs)])]
        out.append({"exchange": pv["planets"], "signs": pv["signs"], "transit_windows": rows[:MAX_WINDOWS],
                    "both_transit_planets_in_exchange_signs": both})
    return {"exchanges": out, "has_exchange": bool(pairs), "rule_ids": ["BNN-P04"], "source": "S16", "tier": "C",
            "note": "An exchange is said to activate when Jupiter or Saturn transits the signs involved; the windows are when that is true, not a forecast."}


def _union(chart, tp, a, b, jd0, jd1, ctx, segs):
    ws = T.contact_windows(chart, tp, a, [1], jd0, jd1, ctx, segs[tp]) + T.contact_windows(chart, tp, b, [1], jd0, jd1, ctx, segs[tp])
    return [{"start": w["start"], "end": w["end"]} for w in ws]


def progression(chart: Chart, ages: list[float], opt: R.Opt, planets=("Jupiter", "Saturn", "Rahu"), assume_degree: float = 15.0, method: str = "mean_motion") -> dict:
    if method == "macro_micro":
        return progression_macro_micro(chart, ages, opt, planets)
    if method != "mean_motion":
        raise ValueError("method must be mean_motion or macro_micro")
    rows = []
    w = D.weights(opt.weights)
    for a in ages:
        row = {"age": a, "progressed": []}
        for p in planets:
            if not chart.has(p):
                continue
            s = T.progressed_sign(chart, p, a, assume_degree)
            links = [{"natal_planet": q, "position_from_natal": D.pos_from(chart.sign(q), s), "weight": w[D.pos_from(chart.sign(q), s)]}
                     for q in chart.planets if q != p and w[D.pos_from(chart.sign(q), s)] > 0]
            links.sort(key=lambda x: -x["weight"])
            row["progressed"].append({"planet": p, "sign": D.SIGNS[s], "same_sign_natal_planets": chart.in_sign(s, exclude=(p,)), "links": links})
        rows.append(row)
    return {"progression": rows, "method_name": "mean_motion", "method": "chart-only mean-motion estimate: Jupiter ~0.99 y per sign, Saturn ~2.45 y, Rahu backwards ~1.55 y; starts from the natal sign "
                                           "with the remainder of the first sign taken from the natal degree (assumed %.0f° if unknown)" % assume_degree,
            "caution": "can differ from real ingress dates by a year or more; use bnn_transit_* for dates", "rule_ids": ["BNN-T07"], "source": "S7", "tier": "C"}


def progression_macro_micro(chart: Chart, ages: list[float], opt: R.Opt, planets=("Jupiter", "Saturn", "Rahu")) -> dict:
    w = D.weights(opt.weights)
    rows = []
    for a in ages:
        row = {"age": a, "progressed": []}
        for p in planets:
            if not chart.has(p):
                continue
            mm = T.macro_micro(chart, p, a)
            s_ = mm["micro_sign"]
            links = [{"natal_planet": q, "position_from_natal": D.pos_from(chart.sign(q), s_), "weight": w[D.pos_from(chart.sign(q), s_)]}
                     for q in chart.planets if q != p and w[D.pos_from(chart.sign(q), s_)] > 0]
            links.sort(key=lambda x: -x["weight"])
            row["progressed"].append({"planet": p, "macro_sign": D.SIGNS[mm["macro_sign"]], "micro_sign": D.SIGNS[s_],
                                      "macro_cycle_number": mm["macro_cycle_number"], "years_into_cycle": mm["years_into_cycle"],
                                      "same_sign_natal_planets_in_micro_sign": chart.in_sign(s_, exclude=(p,)),
                                      "natal_planets_in_macro_sign": chart.in_sign(mm["macro_sign"], exclude=(p,)),
                                      "degrees_per_year": mm["degrees_per_year"], "links": links})
        rows.append(row)
    return {"progression": rows, "method_name": "macro_micro",
            "method": ("S15 macro/micro: the macro sign advances every cycle (Jupiter 12 y, Saturn 30 y, Rahu/Ketu 18 y backward); the micro sign restarts from the macro sign and "
                       "advances one sign per 1 / 2.5 / 1.5 years. At age 13 Jupiter's micro sign is the natal sign + 2 (plain mean motion gives + 1)."),
            "caution": "one practitioner's method (tier C); can differ from real ingress dates; use bnn_transit_* for dates", "rule_ids": ["BNN-T10"], "source": "S15", "tier": "C"}


def bhrigu_report(chart: Chart, opt: R.Opt, jd0: Optional[float] = None, jd1: Optional[float] = None, planets=("Jupiter", "Saturn", "Rahu", "Ketu")) -> dict:
    bb = T.bhrigu_bindu(chart)
    s = bb["sign"]
    out = {"bhrigu_bindu": {"longitude": round(bb["longitude"], 4), "sign": D.SIGNS[s], "degree": A.dms(bb["degree"]), "nakshatra": bb["nakshatra"],
                            "arc_rahu_to_moon_deg": round(bb["arc_rahu_to_moon_deg"], 3)},
           "natal_planets_in_sign": chart.in_sign(s), "natal_planets_in_trine": [p for p in chart.planets if D.pos_from(s, chart.sign(p)) in (5, 9)],
           "natal_planets_opposite": [p for p in chart.planets if D.pos_from(s, chart.sign(p)) == 7],
           "rule_ids": ["BNN-T08"], "source": "S11", "tier": "C",
           "note": "Formula: Rahu + half of the forward arc from Rahu to the Moon. A different Venus-Sun midpoint also circulates on the web (DIFF-8); not coded."}
    if chart.has_degrees:
        out["natal_within_5_deg"] = [{"planet": p, "orb_deg": round(abs(A.angle_diff(chart.lon(p), bb["longitude"])), 2)} for p in chart.planets
                                      if abs(A.angle_diff(chart.lon(p), bb["longitude"])) <= 5]
    if jd0 is not None and chart.source == "birth":
        ctx = T.ctx_for(chart)
        hits = []
        for tp in planets:
            segs = T.sign_segments(ctx, tp, jd0, jd1)
            for sg in segs:
                if sg["sign"] == s:
                    hits.append({"transit_planet": tp, "type": "same sign", "from": T.jd_date(sg["start"]), "to": T.jd_date(sg["end"]),
                                 "age_from": round(T.age_at(chart, sg["start"]), 2), "age_to": round(T.age_at(chart, sg["end"]), 2)})
            for c in T.exact_crossings(ctx, tp, bb["longitude"], jd0, jd1):
                hits.append({"transit_planet": tp, "type": "exact degree", "date": T.jd_date(c["jd"]), "age": round(T.age_at(chart, c["jd"]), 2),
                             "retrograde_pass": c["retrograde"]})
        out["transit_hits"] = sorted(hits, key=lambda h: h.get("from", h.get("date")))
    return out


def sign_sensitivity(chart: Chart, ayanamsas=None, minutes: float = 30.0) -> dict:
    """BNN is sign-based, so a planet near a sign edge may change sign with the ayanamsa or a small time error."""
    if chart.source != "birth":
        raise ValueError("needs birth data")
    jd = chart.meta["jd_ut"]
    names = ayanamsas or list(D.AYANAMSAS)
    base = chart.meta["ayanamsa"]
    rows = []
    per = {n: A.positions(jd, n, chart.meta["node"]) for n in names}
    for p in chart.planets:
        lon = chart.lon(p)
        edge = min(A.deg_in_sign(lon), 30 - A.deg_in_sign(lon))
        signs = {n: D.SIGNS[A.sign_of(per[n][p]["lon"])] for n in names}
        dt = minutes / 1440.0
        a = A.positions(jd - dt, base, chart.meta["node"], [p] if p not in D.NODES else None)[p]["lon"]
        b = A.positions(jd + dt, base, chart.meta["node"], [p] if p not in D.NODES else None)[p]["lon"]
        rows.append({"planet": p, "sign": D.SIGNS[chart.sign(p)], "degrees_to_nearest_sign_edge": round(edge, 3),
                     "sign_by_ayanamsa": signs, "sign_differs_across_ayanamsas": len(set(signs.values())) > 1,
                     "sign_changes_within_birth_time_error": A.sign_of(a) != A.sign_of(b) or A.sign_of(a) != chart.sign(p) or A.sign_of(b) != chart.sign(p),
                     "birth_time_error_minutes_tested": minutes})
    fragile = [r["planet"] for r in rows if r["sign_differs_across_ayanamsas"] or r["sign_changes_within_birth_time_error"]]
    return {"base_ayanamsa": base, "planets": rows, "fragile_planets": fragile,
            "note": "Every BNN relation here depends on signs. If a planet is fragile, readings that involve it change with the choice."}
