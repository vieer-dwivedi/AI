"""Special yogas, doshas and personal balam for a Panchang day. All times JD (UT).

Windows are clipped to the Panchang day [sunrise, next sunrise]. A weekday-dependent yoga uses the weekday of the
Panchang day (the weekday that starts at that sunrise), as published panchangs do.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import astro
import data
import elements
from astro import DayFrame, Ephem, NAK_SPAN, find_crossing, norm360
from state import PanchangError


def _clip(segs: Iterable[dict[str, Any]], a: float, b: float) -> list[tuple[float, float, dict[str, Any]]]:
    out = []
    for s in segs:
        s0, e0 = max(s["start_jd"], a), min(s["end_jd"], b)
        if e0 > s0:
            out.append((s0, e0, s))
    return out


def _merge(wins: list[tuple[float, float]]) -> list[tuple[float, float]]:
    wins = sorted(wins)
    out: list[list[float]] = []
    for s, e in wins:
        if out and s <= out[-1][1] + 1e-7:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for s1, e1 in a:
        for s2, e2 in b:
            s, e = max(s1, s2), min(e1, e2)
            if e > s:
                out.append((s, e))
    return _merge(out)


def _win(name: str, s: float, e: float, **extra: Any) -> dict[str, Any]:
    d = {"name": name, "start_jd": s, "end_jd": e}
    d.update(extra)
    return d


# ------------------------------------------------------------------------------------------------
# helpers on nakshatra / tithi windows inside the day
# ------------------------------------------------------------------------------------------------
def _nak_windows(E: Ephem, frame: DayFrame, wanted: set[int]) -> list[tuple[float, float]]:
    wins = []
    for s0, e0, seg in _clip(elements.timeline(E, "nakshatra", frame.sunrise, frame.next_sunrise), frame.sunrise, frame.next_sunrise):
        if seg["index"] in wanted:
            wins.append((s0, e0))
    return _merge(wins)


def _tithi_windows(E: Ephem, frame: DayFrame, wanted_paksha_tithis: set[int]) -> list[tuple[float, float]]:
    wins = []
    for s0, e0, seg in _clip(elements.timeline(E, "tithi", frame.sunrise, frame.next_sunrise), frame.sunrise, frame.next_sunrise):
        if (seg["index"]) % 15 + 1 in wanted_paksha_tithis:
            wins.append((s0, e0))
    return _merge(wins)


# ------------------------------------------------------------------------------------------------
# the yogas
# ------------------------------------------------------------------------------------------------
def special_yogas(E: Ephem, frame: DayFrame) -> list[dict[str, Any]]:
    wd = frame.weekday
    out: list[dict[str, Any]] = []

    def add(name: str, wins: list[tuple[float, float]], quality: str, note: str) -> None:
        for s, e in wins:
            out.append(_win(name, s, e, quality=quality, note=note))

    add("Sarvartha Siddhi Yoga", _nak_windows(E, frame, set(data.SARVARTHA_SIDDHI[wd])), "auspicious",
        "Weekday and nakshatra combination that makes the period suitable for almost any undertaking.")
    add("Amrit Siddhi Yoga", _nak_windows(E, frame, {data.AMRIT_SIDDHI[wd]}), "auspicious",
        "Weekday and nakshatra combination considered nectar-like; excellent for new beginnings.")

    # Ravi yoga: Moon in the 4th, 6th, 9th, 10th, 13th or 20th nakshatra from the Sun's nakshatra
    sun_nak = astro.nakshatra_of(E.sun(frame.sunrise))[0]
    wanted = {(sun_nak + c - 1) % 27 for c in data.RAVI_YOGA_COUNTS}
    add("Ravi Yoga", _nak_windows(E, frame, wanted), "auspicious", "Moon in a Ravi-yoga nakshatra counted from the Sun; reduces other doshas of the day.")

    if wd in data.PUSHKAR_WEEKDAYS:
        tw = _tithi_windows(E, frame, data.PUSHKAR_TITHIS)
        add("Dwipushkar Yoga", _intersect(tw, _nak_windows(E, frame, data.DWIPUSHKAR_NAK)), "mixed",
            "Sun/Tue/Sat + Dwitiya/Saptami/Dwadashi + Mrigashira/Chitra/Dhanishta: results of an act are doubled (good or bad).")
        add("Tripushkar Yoga", _intersect(tw, _nak_windows(E, frame, data.TRIPUSHKAR_NAK)), "mixed",
            "Same weekday and tithi group with Krittika/Punarvasu/U.Phalguni/Vishakha/U.Ashadha/P.Bhadrapada: results tripled.")

    pushya = {7}
    if wd == 4:
        add("Guru Pushya Yoga", _nak_windows(E, frame, pushya), "auspicious", "Thursday with Moon in Pushya: among the best times to buy gold or start ventures.")
    if wd == 0:
        add("Ravi Pushya Yoga", _nak_windows(E, frame, pushya), "auspicious", "Sunday with Moon in Pushya: highly auspicious.")
    out.sort(key=lambda r: r["start_jd"])
    return out


# ------------------------------------------------------------------------------------------------
# Anandadi yoga (28 nakshatra system with Abhijit)
# ------------------------------------------------------------------------------------------------
_B28 = []  # 28 boundaries of the Abhijit system in degrees (start of each division)
for _i in range(27):
    _B28.append(_i * NAK_SPAN)
# insert Abhijit: U.Ashadha is index 20 (266.67..280); carve [276.67, 280.89) out -> Abhijit; Shravana starts at 280.89
_B28 = [b for b in _B28 if b not in (21 * NAK_SPAN,)]
_B28 += [data.ABHIJIT_START, data.ABHIJIT_END]
_B28.sort()
# result: starts at 0,13.33,...,266.67, 276.67 (Abhijit), 280.89 (Shravana), 293.33 (Dhanishta)... -> 28 entries
assert len(_B28) == 28, len(_B28)


def moon_28_index(lon: float) -> int:
    lon = norm360(lon)
    idx = 0
    for i, b in enumerate(_B28):
        if lon >= b:
            idx = i
    return idx


def anandadi(E: Ephem, frame: DayFrame) -> list[dict[str, Any]]:
    start = data.ANANDADI_START_28[frame.weekday]
    # walk the Moon through the 28 divisions during the day
    out = []
    t = frame.sunrise
    idx = moon_28_index(E.moon(t))
    guard = 0
    while t < frame.next_sunrise and guard < 6:
        guard += 1
        nxt_b = _B28[(idx + 1) % 28]
        end = find_crossing(E.moon, nxt_b % 360.0, t + 1e-7, +1, 0.05)
        y = data.ANANDADI[(idx - start) % 28]
        name28 = "Abhijit" if idx == 20 + 1 else None
        out.append(_win(y, max(t, frame.sunrise), min(end, frame.next_sunrise), index=(idx - start) % 28 + 1,
                        auspicious=y in data.ANANDADI_AUSPICIOUS, moon_division=idx))
        t = end
        idx = (idx + 1) % 28
    return out


# ------------------------------------------------------------------------------------------------
# Bhadra, Panchaka, Gandmool
# ------------------------------------------------------------------------------------------------
def bhadra(E: Ephem, frame: DayFrame) -> list[dict[str, Any]]:
    out = []
    for s0, e0, seg in _clip(elements.timeline(E, "karana", frame.sunrise, frame.next_sunrise), frame.sunrise, frame.next_sunrise):
        if data.karana_is_vishti(seg["index"] + 1):
            mid = 0.5 * (s0 + e0)
            sign = astro.sign_of(E.moon(mid))
            loka = data.BHADRA_LOKA[sign]
            out.append(_win("Bhadra (Vishti Karana)", s0, e0, moon_sign=astro.SIGNS[sign], loka=loka,
                            harmful=loka == "Prithvi",
                            note="Bhadra on Earth (Moon in Karka/Simha/Kumbha/Meena) is harmful for auspicious work; in Swarga/Patala it is considered harmless."))
    return out


def panchaka(E: Ephem, frame: DayFrame) -> list[dict[str, Any]]:
    out = []
    for s0, e0, seg in _clip(elements.moon_sign_timeline(E, frame.sunrise, frame.next_sunrise), frame.sunrise, frame.next_sunrise):
        if seg["index"] in (10, 11):
            typ = data.PANCHAKA_TYPE[frame.weekday]
            out.append(_win("Panchaka", s0, e0, moon_sign=seg["name"], type=typ, note="Moon in Kumbha/Meena (Dhanishta 2nd half to Revati)."))
    return out


def gandmool(E: Ephem, frame: DayFrame) -> list[dict[str, Any]]:
    wins = _nak_windows(E, frame, set(data.GANDMOOL))
    return [_win("Gandmool Nakshatra", s, e, note="Junction nakshatra (Ashwini, Ashlesha, Magha, Jyeshtha, Mula, Revati).") for s, e in wins]


def sun_nakshatra(E: Ephem, jd: float) -> dict[str, Any]:
    lon = E.sun(jd)
    n, p = astro.nakshatra_of(lon)
    return {"name": data.NAKSHATRA[n], "pada": p}


# ------------------------------------------------------------------------------------------------
# Chandra balam and Tara balam
# ------------------------------------------------------------------------------------------------
def parse_sign(value: str) -> int:
    v = value.strip().lower()
    for i, (a, b) in enumerate(zip(astro.SIGNS, astro.SIGNS_EN)):
        if v in (a.lower(), b.lower()):
            return i
    if v.isdigit() and 1 <= int(v) <= 12:
        return int(v) - 1
    raise PanchangError(f"Unknown sign '{value}'. Use a Sanskrit/English sign name (Mesha/Aries ...) or 1-12.")


def parse_nakshatra(value: str) -> int:
    v = value.strip().lower().replace("-", " ").replace("_", " ")
    names = [n.lower() for n in data.NAKSHATRA]
    if v in names:
        return names.index(v)
    for i, n in enumerate(names):
        if n.replace(" ", "") == v.replace(" ", "") or n.startswith(v) and len(v) >= 4:
            return i
    if v.isdigit() and 1 <= int(v) <= 27:
        return int(v) - 1
    raise PanchangError(f"Unknown nakshatra '{value}'. Use a name such as 'Rohini' or a number 1-27.")


def tara_of(birth_nak: int, day_nak: int) -> dict[str, Any]:
    n = (day_nak - birth_nak) % 27 + 1
    t = (n - 1) % 9
    name, good = data.TARA[t]
    return {"count_from_birth_nakshatra": n, "tara_number": t + 1, "tara": name, "favourable": good}


def balam_for_day(E: Ephem, frame: DayFrame, birth_sign: Optional[int], birth_nak: Optional[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if birth_sign is not None:
        rows = []
        for seg in elements.moon_sign_timeline(E, frame.sunrise, frame.next_sunrise):
            house = (seg["index"] - birth_sign) % 12 + 1
            rows.append({"moon_sign": seg["name"], "house_from_birth_moon": house,
                         "favourable": house in data.CHANDRABALA_GOOD_HOUSES,
                         "start_jd": max(seg["start_jd"], frame.sunrise), "end_jd": min(seg["end_jd"], frame.next_sunrise)})
        out["chandrabalam"] = rows
    if birth_nak is not None:
        rows = []
        for seg in elements.timeline(E, "nakshatra", frame.sunrise, frame.next_sunrise):
            t = tara_of(birth_nak, seg["index"])
            t.update({"nakshatra": data.NAKSHATRA[seg["index"]],
                      "start_jd": max(seg["start_jd"], frame.sunrise), "end_jd": min(seg["end_jd"], frame.next_sunrise)})
            rows.append(t)
        out["tarabalam"] = rows
    return out
