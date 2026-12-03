"""Birth-data model, sidereal chart builder (Swiss Ephemeris) and the Lagna boundary search for the Nadiamsa MCP.

Everything numeric about the sky is here; nadi_core.py never imports swisseph. One lock guards the ephemeris because sidereal mode is global state.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import nadi_data as D


class ChartError(ValueError):
    pass


_PIDS = {"Sun": 0, "Moon": 1, "Mars": 4, "Mercury": 2, "Jupiter": 5, "Venus": 3, "Saturn": 6}  # swisseph body ids
_LOCK = threading.RLock()
_SWE = None


def _swe():
    global _SWE
    if _SWE is None:
        try:
            import swisseph  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ChartError("pyswisseph is not installed. Run: pip install pyswisseph") from exc
        for cand in (os.environ.get("SE_EPHE_PATH", ""), "/usr/share/ephe"):
            if cand and os.path.isdir(cand):
                swisseph.set_ephe_path(cand)
                break
        _SWE = swisseph
    return _SWE


class BirthState(BaseModel):
    """Birth details. Give EITHER (date, time, latitude, longitude, timezone | utc_offset) OR `manual_longitudes`."""

    model_config = ConfigDict(extra="ignore")

    date: Optional[str] = Field(None, description="Local birth date YYYY-MM-DD")
    time: Optional[str] = Field(None, description="Local birth time HH:MM or HH:MM:SS (24h). Seconds matter: a nadiamsa lasts about 48 s of Lagna time.")
    latitude: Optional[float] = Field(None, description="Degrees, north positive")
    longitude: Optional[float] = Field(None, description="Degrees, east positive")
    timezone: Optional[str] = Field(None, description="IANA zone, e.g. Asia/Kolkata (handles historical offsets and daylight saving)")
    utc_offset: Optional[float] = Field(None, description="Hours east of UTC (e.g. 5.5). Used only if `timezone` is not given")
    ayanamsa: str = Field("LAHIRI", description=f"Sidereal ayanamsa: {', '.join(D.AYANAMSAS)}")
    node_type: str = Field("mean", description="Rahu/Ketu: 'mean' (default) or 'true'")
    manual_longitudes: Optional[Dict[str, float]] = Field(
        None,
        description=("Alternative to birth data: sidereal longitudes in degrees 0-360 keyed Lagna (optional), Sun, Moon, Mars, Mercury, Jupiter, Venus, "
                     "Saturn, Rahu (Ketu is derived if omitted). Birth-time tools (house cusps, Lagna stability) are then unavailable."),
    )

    @field_validator("ayanamsa")
    @classmethod
    def _ay(cls, v: str) -> str:
        k = v.strip().upper().replace(" ", "_").replace("-", "_")
        k = D.AYANAMSA_ALIASES.get(k, k)
        if k not in D.AYANAMSAS:
            raise ValueError(f"Unknown ayanamsa '{v}'. Use one of {list(D.AYANAMSAS)}")
        return k

    @field_validator("node_type")
    @classmethod
    def _nt(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("mean", "true"):
            raise ValueError("node_type must be 'mean' or 'true'")
        return v

    @model_validator(mode="after")
    def _need(self):
        if self.manual_longitudes:
            norm: Dict[str, float] = {}
            for k, v in self.manual_longitudes.items():
                kk = k.strip().capitalize()
                if kk not in D.BODIES:
                    raise ValueError(f"Unknown body '{k}' in manual_longitudes. Use {D.BODIES}")
                norm[kk] = float(v) % 360.0
            missing = [p for p in D.PLANETS if p not in norm]
            if missing:
                raise ValueError(f"manual_longitudes missing: {missing}")
            if "Rahu" not in norm:
                raise ValueError("manual_longitudes needs Rahu (Ketu is derived)")
            self.manual_longitudes = norm
            return self
        for f in ("date", "time", "latitude", "longitude"):
            if getattr(self, f) is None:
                raise ValueError(f"Missing '{f}'. Provide birth data (date, time, latitude, longitude, timezone) or manual_longitudes.")
        if self.timezone is None and self.utc_offset is None:
            raise ValueError("Provide `timezone` (IANA) or `utc_offset`.")
        if not -90 <= self.latitude <= 90 or not -180 <= self.longitude <= 180:
            raise ValueError("latitude must be -90..90 and longitude -180..180")
        return self


@dataclass
class Chart:
    lon: Dict[str, float]
    speed: Dict[str, float] = field(default_factory=dict)
    ayanamsa: str = "LAHIRI"
    ayanamsa_value: Optional[float] = None
    jd_ut: Optional[float] = None
    utc: Optional[str] = None
    source: str = "ephemeris"
    has_lagna: bool = True
    notes: list = field(default_factory=list)


def to_utc(state: BirthState) -> datetime:
    try:
        d = datetime.strptime(state.date, "%Y-%m-%d")
    except ValueError as exc:
        raise ChartError("date must be YYYY-MM-DD (a real calendar date)") from exc
    fmt = "%H:%M:%S" if state.time.count(":") == 2 else "%H:%M"
    try:
        t = datetime.strptime(state.time, fmt)
    except ValueError as exc:
        raise ChartError("time must be HH:MM or HH:MM:SS (24h)") from exc
    local = d.replace(hour=t.hour, minute=t.minute, second=t.second)
    if state.timezone:
        try:
            return local.replace(tzinfo=ZoneInfo(state.timezone)).astimezone(timezone.utc)
        except ZoneInfoNotFoundError as exc:
            raise ChartError(f"Unknown timezone '{state.timezone}'") from exc
    return (local - timedelta(hours=state.utc_offset)).replace(tzinfo=timezone.utc)


def _jd(utc: datetime) -> float:
    return _swe().julday(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60 + utc.second / 3600)


def _set_mode(state: BirthState) -> None:
    swe = _swe()
    attr = D.AYANAMSAS[state.ayanamsa]
    if not hasattr(swe, attr):
        raise ChartError(f"This pyswisseph build has no '{attr}' for ayanamsa {state.ayanamsa}")
    swe.set_sid_mode(getattr(swe, attr))


def build_chart(state: BirthState) -> Chart:
    if state.manual_longitudes:
        lon = dict(state.manual_longitudes)
        if "Ketu" not in lon:
            lon["Ketu"] = (lon["Rahu"] + 180.0) % 360.0
        has = "Lagna" in lon
        notes = [] if has else ["No Lagna supplied: Lagna rows, house cusps and birth-time tools are unavailable."]
        return Chart(lon=lon, ayanamsa=state.ayanamsa, source="manual", has_lagna=has, notes=notes)
    utc = to_utc(state)
    swe = _swe()
    with _LOCK:
        jd = _jd(utc)
        _set_mode(state)
        ay = swe.get_ayanamsa_ut(jd)
        flags = swe.FLG_SWIEPH | swe.FLG_SPEED | swe.FLG_SIDEREAL
        lon: Dict[str, float] = {}
        speed: Dict[str, float] = {}
        for name, pid in _PIDS.items():
            xx, _ = swe.calc_ut(jd, pid, flags)
            lon[name], speed[name] = xx[0] % 360.0, xx[3]
        nid = swe.MEAN_NODE if state.node_type == "mean" else swe.TRUE_NODE
        try:
            xx, _ = swe.calc_ut(jd, nid, flags)
            rahu, rspeed = xx[0] % 360.0, xx[3]
        except Exception:  # star-based ayanamsa + true node on the built-in ephemeris: tropical minus mean ayanamsa instead
            xx, _ = swe.calc_ut(jd, nid, swe.FLG_SWIEPH | swe.FLG_SPEED)
            rahu, rspeed = (xx[0] - ay) % 360.0, xx[3]
        lon["Rahu"], speed["Rahu"] = rahu, rspeed
        lon["Ketu"], speed["Ketu"] = (rahu + 180.0) % 360.0, rspeed
        _, ascmc = swe.houses_ex(jd, state.latitude, state.longitude, b"W", swe.FLG_SIDEREAL)
        lon["Lagna"] = ascmc[0] % 360.0
    return Chart(lon=lon, speed=speed, ayanamsa=state.ayanamsa, ayanamsa_value=ay, jd_ut=jd, utc=utc.strftime("%Y-%m-%d %H:%M:%S UTC"))


def house_cusps(state: BirthState, system: str = "sripati") -> list[float]:
    """Sidereal cusps of houses 1..12 (degrees) in the chosen house system. Needs real birth data."""
    if state.manual_longitudes:
        raise ChartError("House cusps need birth date, time and place (not manual_longitudes).")
    if system not in D.HOUSE_SYSTEMS:
        raise ChartError(f"house system must be one of {list(D.HOUSE_SYSTEMS)}")
    swe = _swe()
    utc = to_utc(state)
    with _LOCK:
        jd = _jd(utc)
        _set_mode(state)
        try:
            cusps, ascmc = swe.houses_ex(jd, state.latitude, state.longitude, D.HOUSE_SYSTEMS[system].encode(), swe.FLG_SIDEREAL)
        except Exception as exc:
            raise ChartError(f"House system '{system}' failed at this latitude ({exc}). Try whole_sign, equal or sripati.") from exc
    c = [x % 360.0 for x in cusps]
    if len(c) == 13:  # some builds put a dummy at index 0
        c = c[1:]
    return c[:12]


def lagna_boundaries(state: BirthState, classifiers: Dict[str, Callable[[float], Any]], window_seconds: float = 600.0,
                     step: float = 0.5) -> Dict[str, Dict[str, Optional[float]]]:
    """For each classifier (sidereal Lagna longitude -> hashable part key) find how many seconds before and after the birth time
    the key changes, i.e. the window of clock time during which the Lagna stays in the same part. None means: not within `window_seconds`.
    The ascendant rises monotonically with time, so a forward/backward scan followed by bisection is exact to ~1 ms."""
    if state.manual_longitudes:
        raise ChartError("Lagna stability needs birth date, time and place (not manual_longitudes).")
    if not 1 <= window_seconds <= 7200:
        raise ChartError("window_seconds must be between 1 and 7200")
    swe = _swe()
    utc = to_utc(state)
    with _LOCK:
        jd0 = _jd(utc)
        _set_mode(state)

        def asc(t: float) -> float:
            _, ascmc = swe.houses_ex(jd0 + t / 86400.0, state.latitude, state.longitude, b"W", swe.FLG_SIDEREAL)
            return ascmc[0] % 360.0

        base_lon = asc(0.0)
        base = {k: f(base_lon) for k, f in classifiers.items()}
        out: Dict[str, Dict[str, Optional[float]]] = {k: {"before": None, "after": None} for k in classifiers}
        for direction, label in ((1, "after"), (-1, "before")):
            pending = set(classifiers)
            prev_t = 0.0
            t = step
            while pending and t <= window_seconds + 1e-9:
                lon = asc(direction * t)
                for k in list(pending):
                    if classifiers[k](lon) != base[k]:
                        lo, hi = prev_t, t  # key is base at lo, different at hi
                        for _ in range(40):
                            mid = (lo + hi) / 2
                            if classifiers[k](asc(direction * mid)) != base[k]:
                                hi = mid
                            else:
                                lo = mid
                        out[k][label] = round(hi, 3)
                        pending.discard(k)
                prev_t = t
                t += step
    return {"_base_lagna": base_lon, **out}  # type: ignore[return-value]


def lagna_slots(state: BirthState, seconds_before: float, seconds_after: float, classify: Callable[[float], Any],
                step: float = 0.5, max_slots: int = 800) -> list[dict[str, Any]]:
    """Consecutive stretches of clock time (relative to the recorded birth time, in seconds) during which the sidereal Lagna stays in one
    part, as defined by `classify`. The first and last slot are clipped to the window. Boundaries are refined by bisection to ~1 ms."""
    if state.manual_longitudes:
        raise ChartError("Rectification slots need birth date, time and place (not manual_longitudes).")
    if seconds_before < 0 or seconds_after < 0 or seconds_before + seconds_after < 1 or seconds_before + seconds_after > 7200:
        raise ChartError("window must be 0-7200 seconds in total")
    swe = _swe()
    utc = to_utc(state)
    with _LOCK:
        jd0 = _jd(utc)
        _set_mode(state)

        def asc(t: float) -> float:
            _, ascmc = swe.houses_ex(jd0 + t / 86400.0, state.latitude, state.longitude, b"W", swe.FLG_SIDEREAL)
            return ascmc[0] % 360.0

        t0, t1 = -seconds_before, seconds_after
        slots: list[dict[str, Any]] = []
        start, lon_start = t0, asc(t0)
        key = classify(lon_start)
        t = t0 + step
        prev = t0
        while prev < t1 - 1e-9:
            t = min(t, t1)
            lon = asc(t)
            if classify(lon) != key:
                lo, hi = prev, t
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if classify(asc(mid)) != key:
                        hi = mid
                    else:
                        lo = mid
                slots.append({"from_s": round(start, 3), "to_s": round(hi, 3), "lagna_at_start": lon_start})
                if len(slots) >= max_slots:
                    raise ChartError(f"More than {max_slots} slots in this window; use a shorter window.")
                start, lon_start, key = hi, asc(hi + 1e-3), classify(asc(hi + 1e-3))
            prev = t
            t += step
        slots.append({"from_s": round(start, 3), "to_s": round(t1, 3), "lagna_at_start": lon_start})
    return slots


def local_clock(state: BirthState, offset_seconds: float) -> str:
    """Local civil time of the recorded birth time shifted by offset_seconds (zone rules, DST included)."""
    utc = to_utc(state) + timedelta(seconds=offset_seconds)
    if state.timezone:
        loc = utc.astimezone(ZoneInfo(state.timezone))
    else:
        loc = utc + timedelta(hours=state.utc_offset)
    return loc.strftime("%Y-%m-%d %H:%M:%S") + (f".{int(loc.microsecond / 1000):03d}" if loc.microsecond else "")


def clock_warning(state: BirthState) -> Optional[str]:
    """Warn when the local time does not exist (daylight-saving gap) or occurs twice (overlap): the result then depends on a guess."""
    if state.manual_longitudes or not state.timezone:
        return None
    d = datetime.strptime(state.date, "%Y-%m-%d")
    fmt = "%H:%M:%S" if state.time.count(":") == 2 else "%H:%M"
    t = datetime.strptime(state.time, fmt)
    local = d.replace(hour=t.hour, minute=t.minute, second=t.second)
    z = ZoneInfo(state.timezone)
    a, b = local.replace(tzinfo=z, fold=0), local.replace(tzinfo=z, fold=1)
    if a.utcoffset() != b.utcoffset():
        back = a.astimezone(timezone.utc).astimezone(z).replace(tzinfo=None)
        if back != local:
            return (f"The local time {state.time} on {state.date} does not exist in {state.timezone} (daylight-saving gap); it was read with the "
                    f"offset before the change (= {back.strftime('%H:%M:%S')} local). Check the recorded time.")
        return (f"The local time {state.time} on {state.date} occurs twice in {state.timezone} (daylight-saving overlap); the first occurrence "
                "(daylight time) was used. Give utc_offset if it was the second.")
    return None


SUNRISE_MODES = {"upper_limb": 0, "disc_center": 256, "geometric_center": 256 | 512}  # swisseph BIT_DISC_CENTER=256, BIT_NO_REFRACTION=512


def sunrise_before_birth(state: BirthState, mode: str = "upper_limb") -> dict[str, Any]:
    """The Hindu-day sunrise governing the birth: the latest sunrise at or before the birth moment. Returns its UTC time, the sidereal Sun there and the
    minutes elapsed. `mode`: upper_limb (refraction, upper limb: Swiss default), disc_center (refraction, centre of disc), geometric_center (neither)."""
    if state.manual_longitudes:
        raise ChartError("Special lagnas need birth date, time and place (not manual_longitudes).")
    if mode not in SUNRISE_MODES:
        raise ChartError(f"sunrise mode must be one of {list(SUNRISE_MODES)}")
    swe = _swe()
    utc = to_utc(state)
    with _LOCK:
        jd = _jd(utc)
        _set_mode(state)
        geo = (state.longitude, state.latitude, 0.0)
        flag = swe.CALC_RISE | SUNRISE_MODES[mode]
        rise = None
        for back in (1.0, 2.0):
            try:
                res, tret = swe.rise_trans(jd - back, swe.SUN, flag, geo, 1013.25, 15.0)
            except Exception as exc:
                raise ChartError(f"Sunrise could not be computed ({exc})") from exc
            if res != 0:
                raise ChartError("The Sun does not rise on this date at this latitude (polar day/night): the special lagnas are undefined.")
            if tret[0] <= jd + 1e-9:
                # keep the latest rise not after birth: the first search can overshoot, the second is earlier
                cand = tret[0]
                try:
                    res2, t2 = swe.rise_trans(cand + 0.5, swe.SUN, flag, geo, 1013.25, 15.0)
                    if res2 == 0 and t2[0] <= jd + 1e-9:
                        cand = t2[0]
                except Exception:
                    pass
                rise = cand
                break
        if rise is None:
            raise ChartError("Could not find the sunrise before the birth time.")
        xx, _ = swe.calc_ut(rise, swe.SUN, swe.FLG_SWIEPH | swe.FLG_SIDEREAL)
        sun = xx[0] % 360.0
    y, mo, d, h = swe.revjul(rise)
    secs = round(h * 3600)
    from datetime import datetime as _dt
    rise_utc = _dt(int(y), int(mo), int(d), tzinfo=timezone.utc) + timedelta(seconds=secs)
    return {"jd_ut": rise, "sunrise_utc": rise_utc, "sun_longitude": sun, "elapsed_minutes": (jd - rise) * 1440.0}
