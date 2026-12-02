"""Muhurtas and time divisions of the Panchang day. All times are JD (UT); rendering is done by the caller.

Conventions (validated against Drik Panchang values for Mumbai/New Delhi, Oct and Dec 2026):
  * day = sunrise..sunset, night = sunset..next sunrise;
  * 15 muhurtas per day and per night (each = length/15, not a fixed 48 minutes);
  * Brahma Muhurta = 14th night muhurta (2 muhurtas before sunrise, 1 muhurta long);
  * Pratah / Sayahna Sandhya = 1.5 night-muhurtas before sunrise / after sunset;
  * Abhijit = 8th day muhurta, Vijaya = 11th day muhurta, Nishita = 8th night muhurta;
  * Rahu Kala, Yamaganda, Gulika = one of the eight parts of the day by weekday.
"""

from __future__ import annotations

from typing import Any, Optional

import astro
import data
import elements
from astro import DayFrame, Ephem, Location, find_crossing

DAY_MUHURTA_NAMES = [
    "Rudra", "Ahi", "Mitra", "Pitri", "Vasu", "Vara", "Vishvedeva", "Vidhi (Abhijit)", "Satamukhi", "Puruhuta",
    "Vahini", "Naktanakara", "Varuna", "Aryaman", "Bhaga",
]
NIGHT_MUHURTA_NAMES = [
    "Girisha", "Ajapada", "Ahirbudhnya", "Pushya", "Ashvini", "Yama", "Agni", "Vidhatri", "Kanda", "Aditi",
    "Jiva (Amrita)", "Vishnu", "Dyumadgadyuti", "Brahma", "Samudra",
]
# traditional quality of the 30 muhurtas is not used for scoring (too tradition-dependent); names are informational.


def _w(name: str, start: float, end: float, **extra: Any) -> dict[str, Any]:
    d = {"name": name, "start_jd": start, "end_jd": end}
    d.update(extra)
    return d


# ------------------------------------------------------------------------------------------------
# day parts
# ------------------------------------------------------------------------------------------------
def eighth_of_day(frame: DayFrame, part: int) -> tuple[float, float]:
    """Part 1..8 of the daytime."""
    eighth = frame.day_len / 8.0
    s = frame.sunrise + (part - 1) * eighth
    return s, s + eighth


def rahu_kala(frame: DayFrame) -> dict[str, Any]:
    s, e = eighth_of_day(frame, data.RAHU_KALA_PART[frame.weekday])
    return _w("Rahu Kala", s, e, auspicious=False)


def yamaganda(frame: DayFrame) -> dict[str, Any]:
    s, e = eighth_of_day(frame, data.YAMAGANDA_PART[frame.weekday])
    return _w("Yamaganda", s, e, auspicious=False)


def gulika_kala(frame: DayFrame) -> dict[str, Any]:
    s, e = eighth_of_day(frame, data.GULIKA_PART[frame.weekday])
    return _w("Gulika Kala", s, e, auspicious=False)


def day_muhurta(frame: DayFrame, n: int) -> tuple[float, float]:
    """n = 1..15 of the daytime."""
    m = frame.day_len / 15.0
    s = frame.sunrise + (n - 1) * m
    return s, s + m


def night_muhurta(frame: DayFrame, n: int, which: str = "following") -> tuple[float, float]:
    """n = 1..15 of the night after this day's sunset (which='following') or the night before its sunrise ('previous')."""
    if which == "previous":
        start0, length = frame.prev_sunset, frame.prev_night_len
    else:
        start0, length = frame.sunset, frame.night_len
    m = length / 15.0
    s = start0 + (n - 1) * m
    return s, s + m


def abhijit(frame: DayFrame) -> dict[str, Any]:
    s, e = day_muhurta(frame, 8)
    effective = frame.weekday != 3
    return _w("Abhijit Muhurta", s, e, auspicious=True, effective=effective,
              note=None if effective else "Wednesday: Abhijit is traditionally not used (the 8th muhurta is Dur Muhurta that day).")


def brahma_muhurta(frame: DayFrame) -> dict[str, Any]:
    s, e = night_muhurta(frame, 14, "previous")
    return _w("Brahma Muhurta", s, e, auspicious=True)


def vijaya_muhurta(frame: DayFrame) -> dict[str, Any]:
    s, e = day_muhurta(frame, 11)
    return _w("Vijaya Muhurta", s, e, auspicious=True)


def nishita_muhurta(frame: DayFrame) -> dict[str, Any]:
    s, e = night_muhurta(frame, 8, "following")
    return _w("Nishita Muhurta", s, e, auspicious=None, note="Midnight muhurta (8th of the night); used for Maha Shivaratri and Krishna Janmashtami pujas.")


def godhuli(frame: DayFrame) -> dict[str, Any]:
    s = frame.sunset
    return _w("Godhuli Muhurta", s, s + frame.day_len / 30.0, auspicious=True,
              note="Cow-dust twilight just after sunset; traditionally good for marriage when other muhurtas fail.")


def sandhyas(frame: DayFrame) -> list[dict[str, Any]]:
    m_prev = frame.prev_night_len / 15.0
    m_next = frame.night_len / 15.0
    return [
        _w("Pratah Sandhya", frame.sunrise - 1.5 * m_prev, frame.sunrise, auspicious=True),
        _w("Madhyahna Sandhya", frame.midday - 0.5 * frame.day_len / 15.0 * 1.5, frame.midday + 0.5 * frame.day_len / 15.0 * 1.5, auspicious=True),
        _w("Sayahna Sandhya", frame.sunset, frame.sunset + 1.5 * m_next, auspicious=True),
    ]


def pradosh_kala(frame: DayFrame) -> dict[str, Any]:
    return _w("Pradosh Kala", frame.sunset, frame.sunset + 144.0 / 1440.0, auspicious=True,
              note="Sunset to sunset + 2h 24m (3 muhurtas). Pradosh vrata needs Trayodashi during this window.")


def dur_muhurta(frame: DayFrame) -> list[dict[str, Any]]:
    out = []
    for part, n in data.DURMUHURTA[frame.weekday]:
        if part == "day":
            s, e = day_muhurta(frame, n)
        else:
            s, e = night_muhurta(frame, n, "following")
        out.append(_w("Dur Muhurta", s, e, auspicious=False, part=part, muhurta_number=n))
    return out


# ------------------------------------------------------------------------------------------------
# nakshatra-based windows
# ------------------------------------------------------------------------------------------------
def _nak_window(seg_start: float, seg_end: float, start_ghati: float) -> tuple[float, float]:
    dur = seg_end - seg_start
    s = seg_start + dur * start_ghati / 60.0
    return s, s + dur * 4.0 / 60.0


def nakshatra_windows(E: Ephem, frame: DayFrame) -> dict[str, list[dict[str, Any]]]:
    """Varjyam and Amrit Kalam (Amrita ghati) for every nakshatra that touches the Panchang day, clipped to overlap."""
    varj, amrit = [], []
    for seg in elements.timeline(E, "nakshatra", frame.sunrise, frame.next_sunrise):
        i = seg["index"]
        starts = data.VARJYAM_GHATI[i]
        for g in (starts if isinstance(starts, tuple) else (starts,)):
            s, e = _nak_window(seg["start_jd"], seg["end_jd"], g)
            if e > frame.sunrise and s < frame.next_sunrise:
                varj.append(_w("Varjyam", s, e, auspicious=False, nakshatra=data.NAKSHATRA[i]))
        s, e = _nak_window(seg["start_jd"], seg["end_jd"], data.AMRIT_GHATI[i])
        if e > frame.sunrise and s < frame.next_sunrise:
            amrit.append(_w("Amrit Kalam", s, e, auspicious=True, nakshatra=data.NAKSHATRA[i]))
    return {"varjyam": varj, "amrit_kalam": amrit}


# ------------------------------------------------------------------------------------------------
# choghadiya and hora
# ------------------------------------------------------------------------------------------------
def choghadiya(frame: DayFrame) -> dict[str, list[dict[str, Any]]]:
    day, night = [], []
    d = frame.day_len / 8.0
    for i in range(8):
        k = data.CHOGHADIYA_DAY[frame.weekday][i]
        s = frame.sunrise + i * d
        day.append(_w(data.CHOGHADIYA_NAMES[k], s, s + d, good=k in data.CHOGHADIYA_GOOD))
    n = frame.night_len / 8.0
    for i in range(8):
        k = data.CHOGHADIYA_NIGHT[frame.weekday][i]
        s = frame.sunset + i * n
        night.append(_w(data.CHOGHADIYA_NAMES[k], s, s + n, good=k in data.CHOGHADIYA_GOOD))
    return {"day": day, "night": night}


def hora(frame: DayFrame) -> dict[str, list[dict[str, Any]]]:
    start = data.HORA_ORDER.index(data.VARA_LORD[frame.weekday])
    day, night = [], []
    d = frame.day_len / 12.0
    for i in range(12):
        lord = data.HORA_ORDER[(start + i) % 7]
        s = frame.sunrise + i * d
        day.append(_w(lord, s, s + d, number=i + 1, good=lord in data.HORA_GOOD))
    n = frame.night_len / 12.0
    for i in range(12):
        lord = data.HORA_ORDER[(start + 12 + i) % 7]
        s = frame.sunset + i * n
        night.append(_w(lord, s, s + n, number=13 + i, good=lord in data.HORA_GOOD))
    return {"day": day, "night": night}


# ------------------------------------------------------------------------------------------------
# lagna table
# ------------------------------------------------------------------------------------------------
def lagna_table(E: Ephem, loc: Location, jd_start: float, jd_end: float) -> list[dict[str, Any]]:
    """Rising (ascendant) sidereal signs between two instants, with exact change times."""
    fn = lambda j: astro.ascendant(E, j, loc)  # noqa: E731
    asc0 = fn(jd_start)
    sign = astro.sign_of(asc0)
    cur = jd_start
    rows = []
    guard = 0
    while cur < jd_end and guard < 40:
        guard += 1
        nxt = find_crossing(fn, ((sign + 1) * 30.0) % 360.0, cur + 1e-7, +1, 0.004, limit_days=0.5)
        rows.append({"index": sign, "name": astro.SIGNS[sign], "name_en": astro.SIGNS_EN[sign],
                     "name_hi": data.RASHI_HI[sign], "start_jd": cur, "end_jd": min(nxt, nxt)})
        cur = nxt
        sign = (sign + 1) % 12
    if rows:
        rows[-1]["end_jd"] = rows[-1]["end_jd"]
    return rows
