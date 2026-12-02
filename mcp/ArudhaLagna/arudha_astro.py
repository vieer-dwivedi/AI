"""Ephemeris access for the Arudha MCP (pyswisseph, sidereal).

Everything numeric about the sky sits here; arudha_core.py never imports swisseph.
Time convention: a Julian Day (JD) is Universal Time unless a name says otherwise.

Sidereal longitudes are computed as  (tropical longitude without nutation) - (mean ayanamsa),  which equals
swisseph's own FLG_SIDEREAL result (checked) but also works for star-based ayanamsas with the true node, where the
FLG_SIDEREAL path fails on the built-in Moshier ephemeris. The ascendant uses swisseph's sidereal house routine.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import swisseph as swe

from arudha_core import ArudhaError
from arudha_state import BirthState

UTC = timezone.utc
_LOCK = threading.RLock()
_FLAGS = swe.FLG_SWIEPH | swe.FLG_SPEED
_BODIES = [swe.SUN, swe.MOON, swe.MARS, swe.MERCURY, swe.JUPITER, swe.VENUS, swe.SATURN]

AYANAMSA_CODES: dict[str, int] = {}
for _name, _attr in [
    ("LAHIRI", "SIDM_LAHIRI"), ("RAMAN", "SIDM_RAMAN"), ("KP", "SIDM_KRISHNAMURTI"), ("FAGAN_BRADLEY", "SIDM_FAGAN_BRADLEY"),
    ("YUKTESHWAR", "SIDM_YUKTESHWAR"), ("JN_BHASIN", "SIDM_JN_BHASIN"), ("SURYASIDDHANTA", "SIDM_SURYASIDDHANTA"),
    ("ARYABHATA", "SIDM_ARYABHATA"), ("TRUE_CITRA", "SIDM_TRUE_CITRA"), ("TRUE_REVATI", "SIDM_TRUE_REVATI"),
    ("TRUE_PUSHYA", "SIDM_TRUE_PUSHYA"), ("LAHIRI_1940", "SIDM_LAHIRI_1940"), ("SS_CITRA", "SIDM_SS_CITRA"), ("DELUCE", "SIDM_DELUCE"),
]:
    if hasattr(swe, _attr):
        AYANAMSA_CODES[_name] = getattr(swe, _attr)

# Use extra ephemeris files if the PyJHora package (already part of this project) ships them; otherwise swisseph falls back
# to its built-in Moshier ephemeris (about 1 arc-second for the planets, a few arc-seconds for the Moon).
for _cand in (os.environ.get("SE_EPHE_PATH", ""), "/usr/share/ephe"):
    if _cand and os.path.isdir(_cand):
        swe.set_ephe_path(_cand)
        break


def ephemeris_in_use() -> str:
    with _LOCK:
        flag = swe.calc_ut(2451545.0, swe.SUN, swe.FLG_SWIEPH)[1]
    return "moshier (built-in, ~1 arc-second planets)" if (flag & swe.FLG_MOSEPH) else "swiss ephemeris files"


# ---------------------------------------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------------------------------------
@dataclass
class TimeInfo:
    utc: datetime
    offset_hours: float
    zone_name: Optional[str]
    source: str  # 'timezone' | 'offset' | 'coordinates'


def resolve_time(state: BirthState, local_dt: Optional[datetime] = None) -> TimeInfo:
    """Local civil time at the birth place -> aware UTC datetime, with the offset (daylight saving included)."""
    dt = local_dt or state.local_datetime
    if state.timezone:
        aware = dt.replace(tzinfo=ZoneInfo(state.timezone))
        off = aware.utcoffset()
        return TimeInfo(aware.astimezone(UTC), off.total_seconds() / 3600.0 if off else 0.0, state.timezone, "timezone")
    if state.timezone_offset_hours is not None:
        off_h = state.timezone_offset_hours
        return TimeInfo((dt - timedelta(hours=off_h)).replace(tzinfo=UTC), off_h, None, "offset")
    try:
        from timezonefinder import TimezoneFinder

        name = TimezoneFinder().timezone_at(lat=state.latitude, lng=state.longitude)
    except Exception as exc:  # pragma: no cover - library missing or bad data
        raise ArudhaError("Give `timezone` (IANA name) or `timezone_offset_hours`; automatic lookup is unavailable.") from exc
    if not name:
        raise ArudhaError("Could not infer the timezone from the coordinates; give `timezone` or `timezone_offset_hours`.")
    aware = dt.replace(tzinfo=ZoneInfo(name))
    off = aware.utcoffset()
    return TimeInfo(aware.astimezone(UTC), off.total_seconds() / 3600.0 if off else 0.0, name, "coordinates")


def utc_to_jd(dt: datetime) -> float:
    u = dt.astimezone(UTC)
    return swe.julday(u.year, u.month, u.day, u.hour + u.minute / 60.0 + (u.second + u.microsecond / 1e6) / 3600.0)


def jd_to_utc(jd: float) -> datetime:
    y, m, d, h = swe.revjul(jd)
    return datetime(y, m, d, tzinfo=UTC) + timedelta(hours=h)


# ---------------------------------------------------------------------------------------------------------
# sky
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Sky:
    jd: float
    lon: list[float]     # 9 sidereal longitudes, Sun..Ketu
    speed: list[float]   # deg/day (Ketu = Rahu)
    asc: Optional[float]
    ayanamsa: float
    ayanamsa_name: str


def _set_mode(ayanamsa: str) -> None:
    code = AYANAMSA_CODES.get(ayanamsa)
    if code is None:
        raise ArudhaError(f"Ayanamsa {ayanamsa} is not available in this swisseph build")
    swe.set_sid_mode(code)


def sky_at(jd: float, ayanamsa: str = "LAHIRI", node: str = "MEAN", lat: Optional[float] = None, lon: Optional[float] = None) -> Sky:
    """Sidereal positions of the nine grahas (and the ascendant when lat/lon are given) at JD (UT)."""
    with _LOCK:
        _set_mode(ayanamsa)
        ay = swe.get_ayanamsa_ut(jd)
        longs: list[float] = []
        speeds: list[float] = []
        try:
            for b in _BODIES:
                xx = swe.calc_ut(jd, b, _FLAGS | swe.FLG_NONUT)[0]
                longs.append((xx[0] - ay) % 360.0)
                speeds.append(xx[3])
            xn = swe.calc_ut(jd, swe.TRUE_NODE if node == "TRUE" else swe.MEAN_NODE, _FLAGS | swe.FLG_NONUT)[0]
        except swe.Error as exc:
            raise ArudhaError(f"Ephemeris error: {exc}") from exc
        rahu = (xn[0] - ay) % 360.0
        longs += [rahu, (rahu + 180.0) % 360.0]
        speeds += [xn[3], xn[3]]
        asc = None
        if lat is not None and lon is not None:
            try:
                asc = swe.houses_ex(jd, lat, lon, b"W", swe.FLG_SIDEREAL)[1][0] % 360.0
            except swe.Error as exc:
                raise ArudhaError(f"Cannot compute the ascendant at this latitude: {exc}") from exc
    return Sky(jd, longs, speeds, asc, ay, ayanamsa)


def sunrise_jd(jd: float, lat: float, lon: float, alt: float = 0.0) -> float:
    """JD (UT) of the last sunrise at or before `jd` (centre of the Sun's disc on the true horizon, no refraction: the traditional Indian definition)."""
    best = None
    t = jd - 1.6
    for _ in range(6):
        with _LOCK:
            try:
                ret, tret = swe.rise_trans(t, swe.SUN, swe.CALC_RISE | swe.BIT_DISC_CENTER | swe.BIT_NO_REFRACTION, (lon, lat, alt), 0.0, 0.0)
            except swe.Error as exc:
                raise ArudhaError(f"Sunrise calculation failed: {exc}") from exc
        if ret < 0:
            raise ArudhaError("The Sun does not rise or set at this latitude on this date (polar day/night): sunrise-based special lagnas are unavailable.")
        if tret[0] > jd + 1e-9:
            break
        best = tret[0]
        t = tret[0] + 0.05
    if best is None:
        raise ArudhaError("Could not find the preceding sunrise")
    return best


def deg_str(d: float) -> str:
    d = d % 360.0
    s_in = d % 30.0
    deg = int(s_in)
    minutes = int((s_in - deg) * 60)
    seconds = round(((s_in - deg) * 60 - minutes) * 60)
    if seconds == 60:
        seconds = 0
        minutes += 1
    if minutes == 60:
        minutes = 0
        deg += 1
    return f"{deg}\u00b0{minutes:02d}'{seconds:02d}\""


NAKSHATRAS = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni",
    "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha",
    "Shravana", "Dhanishta", "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]


def nakshatra_of(lon: float) -> dict:
    span = 360.0 / 27.0
    i = int(lon % 360.0 // span)
    pada = int((lon % span) // (span / 4.0)) + 1
    return {"name": NAKSHATRAS[i], "number": i + 1, "pada": pada}
