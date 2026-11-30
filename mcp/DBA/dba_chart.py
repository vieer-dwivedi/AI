"""DBA Phase 5: natal positions from Swiss Ephemeris (pyswisseph). Sidereal longitudes with the chosen ayanamsa.

Facts only. Needs `pyswisseph` (already listed in requirements.txt); falls back to the Moshier ephemeris when no
data files are present (about 1 arcsec for planets, 3 arcsec for the Moon).
Lagna uses the equal-house routine only to obtain the ascendant (no house system is applied to anything else: houses
elsewhere in DBA are whole-sign counts from the lagna sign).
"""
from datetime import datetime, timedelta

import swisseph as swe

from dba_astro import _mode, julian_day_ut

PLANET_IDS = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER,
              "Venus": swe.VENUS, "Saturn": swe.SATURN}


def positions(utc: datetime, ayanamsa="LAHIRI", node="mean"):
    """{planet: {"lon": sidereal deg, "speed": deg/day}} for Sun..Saturn, Rahu and Ketu."""
    if node not in ("mean", "true"):
        raise ValueError("node must be 'mean' or 'true'")
    mode, _ = _mode(ayanamsa)
    swe.set_sid_mode(mode)
    jd = julian_day_ut(utc)
    flags = swe.FLG_SWIEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
    out = {}
    for name, pid in PLANET_IDS.items():
        r = swe.calc_ut(jd, pid, flags)[0]
        out[name] = {"lon": r[0], "speed": r[3]}
    r = swe.calc_ut(jd, swe.MEAN_NODE if node == "mean" else swe.TRUE_NODE, flags)[0]
    out["Rahu"] = {"lon": r[0], "speed": r[3]}
    out["Ketu"] = {"lon": (r[0] + 180) % 360, "speed": r[3]}
    return out


def lagna(utc: datetime, latitude, longitude_east, ayanamsa="LAHIRI"):
    """Sidereal ascendant longitude in degrees."""
    if not -90 <= latitude <= 90 or not -180 <= longitude_east <= 180:
        raise ValueError("latitude must be -90..90 and longitude -180..180 (east positive)")
    mode, _ = _mode(ayanamsa)
    swe.set_sid_mode(mode)
    _, ascmc = swe.houses_ex(julian_day_ut(utc), latitude, longitude_east, b"E", swe.FLG_SIDEREAL)
    return ascmc[0] % 360


def lagna_speed_deg_per_day(utc: datetime, latitude, longitude_east, ayanamsa="LAHIRI"):
    """Mean lagna speed over one minute after `utc`, degrees per day (about 360 per day, varies with sign and latitude)."""
    a = lagna(utc, latitude, longitude_east, ayanamsa)
    b = lagna(utc + timedelta(minutes=1), latitude, longitude_east, ayanamsa)
    return ((b - a) % 360) * 1440
