"""Timing methods for Prashna ('when will it happen?').

Only methods that could be verified in the sources are implemented:
 1. Degree method: degrees between the (Lagnesha / Karyesha) significators = days, weeks or months by the mode of the
    Lagna (movable / dual / fixed).        [an extract of a horary-astrology text on Krishneeya timing, which calls this the "more satisfactory method"]
 2. Krishneeya method A: nakshatras from the Lagna's star to the significator's star = days (fixed Lagna), doubled
    (dual Lagna), trebled (movable Lagna).
 3. Krishneeya method B: signs from the Lagna to the significator x 12 = days (movable), months (dual), years (fixed).
 4. KP / Moon-Sun-Jupiter transit rule: if the answer is in days, move the Moon to the promised point; months, the
    Sun; years, Jupiter.
 5. Moon-ingress dates (e.g. marriage when the Moon transits the 7th lord's navamsa sign).
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Optional

import astro as A
import data as D
import tajika as T
from state import Moment

_UNIT_BY_MODE = {"movable": "days", "dual": "weeks", "fixed": "months"}
_UNIT_DAYS = {"days": 1.0, "weeks": 7.0, "months": 30.0}


def degree_timing(ch: A.Chart, p1: str, p2: str, ref_sign: Optional[int] = None, rule: str = "half_sum") -> dict[str, Any]:
    ref = ch.lagna_sign if ref_sign is None else ref_sign
    pr = T.pair(ch, p1, p2, rule)
    mode = D.SIGN_MODE[ref]
    unit = _UNIT_BY_MODE[mode]
    out: dict[str, Any] = {"pair": [p1, p2], "relation": pr["status"], "aspect": pr["aspect"]["type"],
                           "lagna_mode": mode, "unit": unit}
    if pr["status"] == "ithasala":
        n = pr["degrees_to_perfect"]
        out["degrees_to_perfect"] = n
        out["estimate"] = f"about {n:.1f} {unit} (≈ {n * _UNIT_DAYS[unit]:.0f} days)"
        out["days_estimate"] = round(n * _UNIT_DAYS[unit], 1)
        out["note"] = ("Retrograde or combust planets, or a sign change before perfection, delay or cancel the Ithasala; "
                       "the figure is the classical 'degrees = time units' estimate, not a calendar date.")
    elif pr["status"] == "easarapha":
        out["estimate"] = "the yoga is separating: the moment has passed; no fulfilment by this pair"
    else:
        out["estimate"] = "no applying link between these two: no timing can be read from this method"
    return out


def krishneeya(ch: A.Chart, significator: str, ref_sign: Optional[int] = None) -> dict[str, Any]:
    ref = ch.lagna_sign if ref_sign is None else ref_sign
    lag_lon = ch.lagna if ref == ch.lagna_sign else ref * 30.0
    mode = D.SIGN_MODE[ref]
    b = ch.p(significator)
    nak_diff = (b.nak - A.nak_index(lag_lon)) % 27
    mult = {"fixed": 1, "dual": 2, "movable": 3}[mode]
    signs = (b.sign - ref) % 12                 # signs one must pass from the Lagna to reach the significator's sign
    unit_b = {"movable": "days", "dual": "months", "fixed": "years"}[mode]
    return {"significator": significator, "lagna_mode": mode,
            "method_A": {"nakshatras_from_lagna_star": nak_diff, "days": nak_diff * mult, "rule": "nakshatras x1 (fixed), x2 (dual), x3 (movable) = days"},
            "method_B": {"signs_from_lagna": signs, "value": signs * 12, "unit": unit_b,
                         "rule": "signs x 12 = days (movable) / months (dual) / years (fixed)"},
            "caveat": "The source text itself calls both Krishneeya methods 'not quite satisfactory'; use them as rough bounds. "
                      "'Signs from the Lagna' is counted as the number of signs to pass to reach the significator's sign (0 if in the Lagna)."}


def transit_rule() -> dict[str, Any]:
    return {"days": "move the Moon to the point promised by the significator (Moon transit: ~2.3 days per sign)",
            "months": "move the Sun (about a month per sign)", "years": "move Jupiter (about a year per sign)",
            "source": "KP ruling-planet timing as taught from Krishnamurti's Readers",
            "also": "If the Lagna at judgement is movable, prefer the earliest such point; if fixed, the last (KP practitioners' rule)."}


def moon_ingress_dates(moment: Moment, sign_index: int, count: int = 3, horizon_days: int = 90) -> list[dict[str, Any]]:
    """When will the Moon next enter a given sign (and when does it leave)? Scans hourly."""
    start = moment.local_datetime
    out: list[dict[str, Any]] = []
    t = start
    end = start + timedelta(days=min(horizon_days, 400))
    inside = False
    cur: dict[str, Any] = {}
    prev_sign = None
    while t <= end and len(out) < count:
        utc = t - timedelta(hours=moment.tz_at(t))
        jd = A.julian_day(utc)
        lon = A.planet_longitudes(jd, moment.ayanamsa, moment.node_type)["Moon"].lon
        s = A.sign_of(lon)
        if s == sign_index and not inside:
            inside = True
            cur = {"enters": t.strftime("%Y-%m-%d %H:%M")}
        if s != sign_index and inside:
            inside = False
            cur["leaves"] = t.strftime("%Y-%m-%d %H:%M")
            out.append(cur)
        prev_sign = s
        t += timedelta(hours=1)
    if inside and len(out) < count:
        cur["leaves"] = "after " + end.strftime("%Y-%m-%d")
        out.append(cur)
    return out
