"""BNN astronomy layer: local time -> UTC, sidereal positions (Swiss Ephemeris), retrograde flags, nodes, nakshatra.

Facts only. Needs pyswisseph (falls back to the built-in Moshier ephemeris when no data files are installed).
Lagna is computed only as reference information; BNN readings never use it.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import swisseph as swe

import bnn_data as D

UTC = ZoneInfo("UTC")
_PID = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER,
        "Venus": swe.VENUS, "Saturn": swe.SATURN}


# ------------------------------------------------------------------------------------------ time
def _offset(naive, tz, fold):
    return naive.replace(tzinfo=tz, fold=fold).utcoffset()


def to_utc(local_naive: datetime, tz_name=None, utc_offset_hours=None, ambiguous="earlier", nonexistent="shift_forward"):
    """Local wall-clock -> UTC with explicit rules. Exactly one of tz_name / utc_offset_hours."""
    warnings = []
    if (tz_name is None) == (utc_offset_hours is None):
        raise ValueError("give exactly one of timezone (IANA name) or utc_offset_hours")
    if tz_name is None:
        off = timedelta(seconds=round(float(utc_offset_hours) * 3600))
        return {"utc": local_naive - off, "offset_hours": off.total_seconds() / 3600,
                "tz_rule_used": "fixed offset %+.4f h" % float(utc_offset_hours), "warnings": warnings}
    try:
        tz = ZoneInfo(tz_name)
    except Exception as exc:
        raise ValueError("unknown timezone %r" % tz_name) from exc
    o0, o1 = _offset(local_naive, tz, 0), _offset(local_naive, tz, 1)
    rule = "tzdata %s" % tz_name
    if o0 != o1:
        round_trip = local_naive.replace(tzinfo=tz, fold=0).astimezone(UTC).astimezone(tz).replace(tzinfo=None)
        if round_trip != local_naive:
            if nonexistent == "reject":
                raise ValueError("nonexistent local time %s in %s" % (local_naive, tz_name))
            off = o0
            warnings.append("nonexistent local time (clock gap); used the offset before the gap")
            rule += " (gap, shift_forward)"
        else:
            if ambiguous == "reject":
                raise ValueError("ambiguous local time %s in %s" % (local_naive, tz_name))
            fold = 0 if ambiguous == "earlier" else 1
            off = _offset(local_naive, tz, fold)
            warnings.append("ambiguous local time (clocks went back); used the %s occurrence" % ambiguous)
            rule += " (fold=%d)" % fold
    else:
        off = o0
    name = local_naive.replace(tzinfo=tz).tzname()
    if name == "LMT" or (tz_name in ("Asia/Kolkata", "Asia/Calcutta") and local_naive < datetime(1906, 1, 1)):
        warnings.append("pre-1906 or LMT zone data: India used local mean times; verify the source of the birth time")
    return {"utc": local_naive - off, "offset_hours": off.total_seconds() / 3600, "tz_rule_used": rule,
            "warnings": warnings}


def parse_local(s: str) -> datetime:
    try:
        return datetime.fromisoformat(str(s).strip().replace("Z", ""))
    except ValueError as exc:
        raise ValueError("birth/date must look like YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]; got %r" % (s,)) from exc


def jd_ut(utc: datetime) -> float:
    return swe.julday(utc.year, utc.month, utc.day,
                      utc.hour + utc.minute / 60.0 + utc.second / 3600.0 + utc.microsecond / 3.6e9, swe.GREG_CAL)


def jd_to_utc(jd: float) -> datetime:
    y, m, d, h = swe.revjul(jd, swe.GREG_CAL)
    base = datetime(y, m, d)
    return base + timedelta(seconds=round(h * 3600))


# ------------------------------------------------------------------------------------------ positions
def _mode(name: str):
    key = str(name).upper()
    if key not in D.AYANAMSAS:
        raise ValueError("unknown ayanamsa %r; options: %s" % (name, ", ".join(D.AYANAMSAS)))
    return getattr(swe, D.AYANAMSAS[key]), key


def sign_of(lon: float) -> int:
    return int((lon % 360.0) // 30)


def deg_in_sign(lon: float) -> float:
    return (lon % 360.0) % 30.0


def nakshatra_of(lon: float):
    lon = lon % 360.0
    span = 360.0 / 27
    i = int(lon // span)
    within = lon - i * span
    pada = int(within // (span / 4)) + 1
    return {"index": i + 1, "name": D.NAKSHATRAS[i], "pada": pada, "lord": D.NAK_LORD[i]}


def dms(deg: float) -> str:
    d = int(deg)
    m = int((deg - d) * 60)
    s = int(round(((deg - d) * 60 - m) * 60))
    if s == 60:
        s, m = 0, m + 1
    if m == 60:
        m, d = 0, d + 1
    return "%d°%02d'%02d\"" % (d, m, s)


def node_lon_speed(jd: float, mode, node: str):
    """Sidereal longitude and speed of the (mean or true) Rahu. The true node is computed tropically and the ayanamsa subtracted here:
    Swiss Ephemeris fails on TRUE_NODE + a star-based ayanamsa (TRUE_CITRA) when no data files are installed."""
    swe.set_sid_mode(mode)
    ayan = swe.get_ayanamsa_ut(jd)
    if node == "mean":
        r, _ = swe.calc_ut(jd, swe.MEAN_NODE, swe.FLG_SWIEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED)
        return r[0] % 360.0, r[3]
    r, _ = swe.calc_ut(jd, swe.TRUE_NODE, swe.FLG_SWIEPH | swe.FLG_SPEED)
    return (r[0] - ayan) % 360.0, r[3]


def positions(jd: float, ayanamsa: str = D.DEFAULT_AYANAMSA, node: str = "mean", planets=None) -> dict:
    """{planet: {lon, speed, retro}} sidereal. Rahu/Ketu are flagged retro=True always (BNN convention)."""
    if node not in ("mean", "true"):
        raise ValueError("node must be 'mean' or 'true'")
    mode, _ = _mode(ayanamsa)
    swe.set_sid_mode(mode)
    flags = swe.FLG_SWIEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
    want = list(planets) if planets else D.PLANETS
    out = {}
    for name in want:
        if name in _PID:
            r, _rf = swe.calc_ut(jd, _PID[name], flags)
            out[name] = {"lon": r[0] % 360.0, "speed": r[3], "retro": r[3] < 0}
    if "Rahu" in want or "Ketu" in want:
        rl, spd = node_lon_speed(jd, mode, node)
        sp = spd if spd != 0 else -0.053
        if "Rahu" in want:
            out["Rahu"] = {"lon": rl, "speed": sp, "retro": True}
        if "Ketu" in want:
            out["Ketu"] = {"lon": (rl + 180.0) % 360.0, "speed": sp, "retro": True}
    return out


def ephemeris_used(jd: float) -> str:
    """'swieph' (data files) or 'moshier' (built in) for a test calculation."""
    mode, _ = _mode(D.DEFAULT_AYANAMSA)
    swe.set_sid_mode(mode)
    _, rf = swe.calc_ut(jd, swe.SUN, swe.FLG_SWIEPH | swe.FLG_SIDEREAL)
    return "moshier" if rf & swe.FLG_MOSEPH else ("swieph" if rf & swe.FLG_SWIEPH else "jpl")


def lagna(utc: datetime, latitude: float, longitude_east: float, ayanamsa: str = D.DEFAULT_AYANAMSA) -> float:
    if not -90 <= latitude <= 90 or not -180 <= longitude_east <= 180:
        raise ValueError("latitude must be -90..90 and longitude -180..180 (east positive)")
    mode, _ = _mode(ayanamsa)
    swe.set_sid_mode(mode)
    _, ascmc = swe.houses_ex(jd_ut(utc), latitude, longitude_east, b"E", swe.FLG_SIDEREAL)
    return ascmc[0] % 360.0


def ayanamsa_value(jd: float, ayanamsa: str = D.DEFAULT_AYANAMSA) -> float:
    mode, _ = _mode(ayanamsa)
    swe.set_sid_mode(mode)
    return swe.get_ayanamsa_ut(jd)


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a - b in (-180, 180]."""
    return ((a - b + 180.0) % 360.0) - 180.0
