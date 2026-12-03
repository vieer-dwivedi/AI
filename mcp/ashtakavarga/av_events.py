"""Event-timing windows and special-point (arudha / karakamsa) Sarvashtakavarga.

Both are *applications* layered on the classical tables: a transparent combination of (a) the natal chart's significator signs,
(b) Parashari sign aspects of the transiting planet and (c) the transiting planet's own-BAV bindus and the sign's SAV.
Everything returned lists the reasons, so a client (or a human) can check each window.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

import av_astro as A
import av_data as D
import av_engine as E
import av_transit as T
from av_core import AshtakavargaError
from av_engine import Ctx, fmt, get_ctx, parse_when, sname
from state import ChartState

# Topic -> significator houses (first = primary), natural karakas, default transiting planets
EVENT_TOPICS: dict[str, dict[str, Any]] = {
    "marriage": {"houses": [7, 2, 11], "karakas": ["Venus", "Jupiter"], "planets": ["Jupiter", "Saturn"],
                 "basis": "7th (spouse), 2nd (family), 11th (fulfilment); Venus and Jupiter as karakas"},
    "career": {"houses": [10, 6, 11], "karakas": ["Sun", "Saturn"], "planets": ["Jupiter", "Saturn"],
               "basis": "10th (karma), 6th (service), 11th (gains); Sun (authority) and Saturn (work)"},
    "children": {"houses": [5, 9, 2], "karakas": ["Jupiter"], "planets": ["Jupiter", "Saturn"],
                 "basis": "5th (progeny), 9th, 2nd; Jupiter as putrakaraka"},
    "wealth": {"houses": [2, 11, 9], "karakas": ["Jupiter", "Venus"], "planets": ["Jupiter", "Saturn"],
               "basis": "2nd (stored wealth), 11th (income), 9th (fortune); Jupiter and Venus"},
    "property": {"houses": [4, 11], "karakas": ["Mars", "Venus"], "planets": ["Jupiter", "Saturn"],
                 "basis": "4th (home/land), 11th (gains); Mars (land) and Venus (comforts)"},
    "education": {"houses": [4, 5, 9], "karakas": ["Mercury", "Jupiter"], "planets": ["Jupiter", "Saturn"],
                  "basis": "4th (schooling), 5th (intellect), 9th (higher learning); Mercury and Jupiter"},
    "foreign_travel": {"houses": [12, 9, 3], "karakas": [], "planets": ["Jupiter", "Saturn"],
                       "basis": "12th (distant lands), 9th (long journeys), 3rd (short journeys); Saturn as karaka of distance"},
}
ASPECTS = {"Jupiter": (5, 7, 9), "Saturn": (3, 7, 10), "Mars": (4, 7, 8), "Sun": (7,), "Moon": (7,), "Mercury": (7,), "Venus": (7,)}


def _targets(ctx: Ctx, topic: str) -> list[dict[str, Any]]:
    cfg = EVENT_TOPICS[topic]
    out: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()

    def add(si: int, label: str, weight: int) -> None:
        if (si, label) not in seen:
            seen.add((si, label))
            out.append({"sign_index": si, "sign": sname(si), "label": label, "weight": weight})

    for rank, h in enumerate(cfg["houses"]):
        si = ctx.sign_at_house(h)
        w = 3 if rank == 0 else 2
        add(si, f"house {h} sign", w)
        lord = D.SIGN_LORDS[si]
        add(ctx.chart[lord], f"house {h} lord {lord}'s natal sign", w)
    for k in cfg["karakas"]:
        if k in D.PLANETS:
            add(ctx.chart[k], f"karaka {k}'s natal sign", 2)
    if topic == "foreign_travel":
        add(ctx.chart["Saturn"], "karaka Saturn's natal sign", 1)
    return out


def _relation(transit_sign: int, target_sign: int, planet: str) -> Optional[str]:
    offset = (target_sign - transit_sign) % 12 + 1
    if offset == 1:
        return "transits over"
    if offset in ASPECTS.get(planet, (7,)):
        return f"aspects (house {offset} from it)"
    return None


def _p(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M")


def event_timing(state: ChartState, topic: str, start: Optional[str] = None, end: Optional[str] = None,
                 planets: Optional[list[str]] = None, min_bindus: int = 4, min_sav: int = 0) -> dict[str, Any]:
    ctx = get_ctx(state)
    t = topic.strip().lower().replace(" ", "_")
    if t not in EVENT_TOPICS:
        raise AshtakavargaError(f"unknown topic '{topic}'. Supported: {', '.join(EVENT_TOPICS)} (health is deliberately not offered)")
    cfg = EVENT_TOPICS[t]
    plist = [E._planet(p) for p in (planets or cfg["planets"])]
    for p in plist:
        if p not in ASPECTS:
            raise AshtakavargaError(f"{p} is not supported for event timing")
    if not 0 <= min_bindus <= 8:
        raise AshtakavargaError("min_bindus must be 0..8")
    s = parse_when(start, state)
    e = parse_when(end, state, default=s + timedelta(days=365 * 3))
    targets = _targets(ctx, t)
    windows: list[dict[str, Any]] = []
    per_planet_sign_spans: dict[tuple[str, int], list[tuple[datetime, datetime]]] = {}
    for p in plist:
        T._check_range(s, e, p, False)
        segs, _ = T._segments(ctx, p, s, e, False)
        for sg in segs:
            si = D.SIGNS.index(sg["sign"])
            reasons = []
            for tg in targets:
                rel = _relation(si, tg["sign_index"], p)
                if rel:
                    reasons.append({"target": tg["label"], "target_sign": tg["sign"], "relation": rel, "weight": tg["weight"]})
            if not reasons:
                continue
            for tsign in {D.SIGNS.index(r["target_sign"]) for r in reasons}:
                per_planet_sign_spans.setdefault((p, tsign), []).append((_p(sg["from"]), _p(sg["to"])))
            ok = sg["bindus"] >= min_bindus and sg["sav"] >= min_sav
            windows.append({"planet": p, "from": sg["from"], "to": sg["to"], "transit_sign": sg["sign"], "bindus_own_bav": sg["bindus"],
                            "band": sg["band"], "sav": sg["sav"], "entry": sg["entry"], "passes_bindu_filter": ok,
                            "strength_score": sum(r["weight"] for r in reasons) + sg["bindus"], "reasons": reasons})
    good = [w for w in windows if w["passes_bindu_filter"]]
    good.sort(key=lambda w: w["from"])
    # double transit: Jupiter and Saturn both touching the same target sign at overlapping times
    double: list[dict[str, Any]] = []
    if "Jupiter" in plist and "Saturn" in plist:
        for ti in {k[1] for k in per_planet_sign_spans}:
            for (a0, a1) in per_planet_sign_spans.get(("Jupiter", ti), []):
                for (b0, b1) in per_planet_sign_spans.get(("Saturn", ti), []):
                    lo, hi = max(a0, b0), min(a1, b1)
                    if lo < hi:
                        double.append({"target_sign": sname(ti), "from": fmt(lo), "to": fmt(hi), "days": round((hi - lo).total_seconds() / 86400, 1),
                                       "targets": [tg["label"] for tg in targets if tg["sign_index"] == ti]})
        double.sort(key=lambda d: d["from"])
    return {"settings": E.settings_echo(ctx), "topic": t, "basis": cfg["basis"], "from": fmt(s), "to": fmt(e), "timezone": E.tz_label(state),
            "natal_targets": targets, "criteria": {"transit_planets": plist, "min_bindus_own_bav": min_bindus, "min_sav": min_sav,
                                                   "aspects_used": {p: ASPECTS[p] for p in plist}},
            "supportive_windows": good, "all_touching_windows": len(windows), "double_transit_overlaps": double,
            "method": ("A window is a stretch during which the transiting planet stays in one sign that is (or aspects, by Parashari sign aspect) a "
                       "natal significator sign of the topic. It is 'supportive' when the planet's own BAV bindus in that sign meet min_bindus (and the "
                       "sign SAV meets min_sav). 'Double transit' = Jupiter and Saturn simultaneously influencing the same significator sign. "
                       "This is a transparent timing heuristic; it still needs the running dasha and the natal promise for the topic."),
            "caution": "Timing indications, not predictions. Check dasha (get_dasha_ashtakavarga) and the natal strength of the relevant houses (get_bhava_report)."}


# ------------------------------------------------------------------------------------------------- special points
def _arudha(ctx: Ctx, house: int) -> int:
    s_h = ctx.sign_at_house(house)
    lord = D.SIGN_LORDS[s_h]
    p = ctx.chart[lord]
    d = (p - s_h) % 12 + 1
    a = (p + d - 1) % 12
    if a == s_h or a == (s_h + 6) % 12:
        a = (a + 9) % 12
    return a


def special_points_sav(state: ChartState) -> dict[str, Any]:
    ctx = get_ctx(state)
    pts: list[tuple[str, int, str]] = []
    names = {1: "Arudha Lagna (AL / pada of the 1st)", 2: "A2 (arudha of the 2nd: wealth image)", 7: "A7 (arudha of the 7th: partnerships)",
             10: "A10 (arudha of the 10th: career image)", 11: "A11 (arudha of the 11th: gains)", 12: "Upapada Lagna (UL = A12)"}
    for h, label in names.items():
        pts.append((label, _arudha(ctx, h), "arudha (Parashari lord; exceptions: same/7th sign -> 10th from it)"))
    pts.append(("Moon sign (Chandra lagna)", ctx.moon, "reference"))
    pts.append(("Sun sign (Surya lagna)", ctx.chart["Sun"], "reference"))
    karakamsa = None
    if ctx.nat["mode"] == "birth":
        lons = ctx.nat["longitudes"]
        ak = max(D.PLANETS, key=lambda p: A.deg_in_sign(lons[p]))
        ksi = A.varga_sign(lons[ak], 9)
        karakamsa = {"atmakaraka": ak, "degree_in_sign": A.dms(A.deg_in_sign(lons[ak])), "navamsa_sign": sname(ksi)}
        pts.append((f"Karakamsa (Navamsa sign of Atmakaraka {ak}, 7-karaka scheme)", ksi, "navamsa sign read in the rasi SAV"))
    rows = []
    for label, si, how in pts:
        rows.append({"point": label, "sign": sname(si), "house_from_lagna": ctx.house(si), "sav": ctx.sav[si], "band": D.sav_band(ctx.sav[si]),
                     "typical_for_that_house": E._HOUSE_NORMS[ctx.house(si)], "occupants": [p for p in D.PLANETS if ctx.chart[p] == si], "how_found": how})
    return {"settings": E.settings_echo(ctx), "points": rows, "karakamsa_detail": karakamsa,
            "note": ("Modern Jaimini-plus-Ashtakavarga practice: the Sarvashtakavarga of the arudha signs is read as the strength of the 'image' of that "
                     "house in the world, UL for marriage, AL for status. Lords used are the Parashari single lords (Jaimini's dual lordship of Scorpio and "
                     "Aquarius is not applied). Not from BPHS's Ashtakavarga chapters; treat as a convention, compare SAV with the usual level of the house the point falls in."),
            "arudha_rule": "Count from the house sign to its lord's sign (d signs); the arudha is d signs further on from the lord's sign; if that equals the house sign or its 7th, take the 10th from it."}
