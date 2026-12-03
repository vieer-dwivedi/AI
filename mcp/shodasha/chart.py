"""Birth-state model and sidereal chart builder (Swiss Ephemeris, lazy import; one lock because sidereal mode is global)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import varga_tables as T

AYANAMSAS = {
    "LAHIRI": "SIDM_LAHIRI", "RAMAN": "SIDM_RAMAN", "KP": "SIDM_KRISHNAMURTI_VP291", "KP_OLD": "SIDM_KRISHNAMURTI",
    "TRUE_CITRA": "SIDM_TRUE_CITRA", "TRUE_PUSHYA": "SIDM_TRUE_PUSHYA", "TRUE_REVATI": "SIDM_TRUE_REVATI",
    "FAGAN_BRADLEY": "SIDM_FAGAN_BRADLEY", "YUKTESHWAR": "SIDM_YUKTESHWAR", "JN_BHASIN": "SIDM_JN_BHASIN",
    "SURYASIDDHANTA": "SIDM_SURYASIDDHANTA", "ARYABHATA": "SIDM_ARYABHATA", "LAHIRI_ICRC": "SIDM_LAHIRI_ICRC",
}
_ALIASES = {"CHITRAPAKSHA": "LAHIRI", "KRISHNAMURTI": "KP", "KP_NEW": "KP", "TRUE_CHITRA": "TRUE_CITRA", "B_V_RAMAN": "RAMAN"}
_PIDS = {"Sun": 0, "Moon": 1, "Mars": 4, "Mercury": 2, "Jupiter": 5, "Venus": 3, "Saturn": 6}  # swisseph ids


class ChartError(ValueError):
    pass


class ChartState(BaseModel):
    """Birth details. Give EITHER (date, time, latitude, longitude, timezone|utc_offset) OR `manual_longitudes`."""

    model_config = ConfigDict(extra="ignore")

    date: Optional[str] = Field(None, description="Local birth date YYYY-MM-DD")
    time: Optional[str] = Field(None, description="Local birth time HH:MM or HH:MM:SS (24h)")
    latitude: Optional[float] = Field(None, description="Degrees, north positive")
    longitude: Optional[float] = Field(None, description="Degrees, east positive")
    timezone: Optional[str] = Field(None, description="IANA zone, e.g. Asia/Kolkata (handles historical offsets)")
    utc_offset: Optional[float] = Field(None, description="Hours east of UTC (e.g. 5.5). Used only if `timezone` is not given")
    ayanamsa: str = Field("LAHIRI", description=f"Sidereal ayanamsa: {', '.join(AYANAMSAS)}")
    node_type: str = Field("mean", description="Rahu/Ketu: 'mean' (default) or 'true'")
    true_positions: bool = Field(False, description=("False (default): Swiss Ephemeris apparent positions. True: geometric 'true' positions without "
                                                     "aberration/light-time (~20 arc-seconds different; Jagannatha Hora / PyJHora convention)."))
    manual_longitudes: Optional[Dict[str, float]] = Field(
        None,
        description=("Alternative to birth data: sidereal longitudes in degrees 0-360 keyed Lagna, Sun, Moon, Mars, Mercury, Jupiter, Venus, "
                     "Saturn, Rahu (Ketu is derived if omitted). Lagna is optional. Use when you already have a computed chart."),
    )
    retrograde: Optional[list[str]] = Field(None, description="With manual_longitudes: planets that are retrograde (affects combustion orbs)")

    @field_validator("ayanamsa")
    @classmethod
    def _ay(cls, v: str) -> str:
        k = v.strip().upper().replace(" ", "_").replace("-", "_")
        k = _ALIASES.get(k, k)
        if k not in AYANAMSAS:
            raise ValueError(f"Unknown ayanamsa '{v}'. Use one of {list(AYANAMSAS)}")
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
                if kk not in T.BODIES:
                    raise ValueError(f"Unknown body '{k}' in manual_longitudes. Use {T.BODIES}")
                norm[kk] = float(v) % 360.0
            missing = [p for p in T.SEVEN if p not in norm]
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
    retro: Dict[str, bool] = field(default_factory=dict)
    speed: Dict[str, float] = field(default_factory=dict)
    ayanamsa: str = "LAHIRI"
    ayanamsa_value: Optional[float] = None
    jd_ut: Optional[float] = None
    utc: Optional[str] = None
    source: str = "ephemeris"
    has_lagna: bool = True
    notes: list = field(default_factory=list)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    local_date: Optional[str] = None      # civil date at the birthplace, YYYY-MM-DD
    utc_offset: Optional[float] = None    # hours east of UTC at the birth moment


_LOCK = threading.Lock()
_SWE = None


def _swe():
    global _SWE
    if _SWE is None:
        try:
            import swisseph  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ChartError("pyswisseph is not installed. Run: pip install -r requirements.txt") from exc
        _SWE = swisseph
    return _SWE


def to_utc(state: ChartState) -> datetime:
    try:
        d = datetime.strptime(state.date, "%Y-%m-%d")
    except ValueError as exc:
        raise ChartError("date must be YYYY-MM-DD") from exc
    fmt = "%H:%M:%S" if state.time.count(":") == 2 else "%H:%M"
    try:
        t = datetime.strptime(state.time, fmt)
    except ValueError as exc:
        raise ChartError("time must be HH:MM or HH:MM:SS") from exc
    local = d.replace(hour=t.hour, minute=t.minute, second=t.second)
    if state.timezone:
        try:
            return local.replace(tzinfo=ZoneInfo(state.timezone)).astimezone(timezone.utc)
        except ZoneInfoNotFoundError as exc:
            raise ChartError(f"Unknown timezone '{state.timezone}'") from exc
    return (local - timedelta(hours=state.utc_offset)).replace(tzinfo=timezone.utc)


def build_chart(state: ChartState) -> Chart:
    if state.manual_longitudes:
        lon = dict(state.manual_longitudes)
        if "Ketu" not in lon:
            lon["Ketu"] = (lon["Rahu"] + 180.0) % 360.0
        has_lagna = "Lagna" in lon
        retro = {p: (p in (state.retrograde or [])) for p in T.PLANETS}
        notes = [] if has_lagna else ["No Lagna supplied: varga lagna and house tools are unavailable."]
        return Chart(lon=lon, retro=retro, ayanamsa=state.ayanamsa, source="manual", has_lagna=has_lagna, notes=notes)

    utc = to_utc(state)
    swe = _swe()
    with _LOCK:
        jd = swe.julday(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60 + utc.second / 3600)
        swe.set_sid_mode(getattr(swe, AYANAMSAS[state.ayanamsa]))
        ay = swe.get_ayanamsa_ut(jd)
        flags = swe.FLG_SWIEPH | swe.FLG_SPEED | swe.FLG_SIDEREAL
        if state.true_positions:
            flags |= swe.FLG_TRUEPOS
        lon: Dict[str, float] = {}
        speed: Dict[str, float] = {}
        retro: Dict[str, bool] = {}
        for name, pid in _PIDS.items():
            xx, _ = swe.calc_ut(jd, pid, flags)
            lon[name], speed[name] = xx[0] % 360.0, xx[3]
            retro[name] = xx[3] < 0
        nid = swe.MEAN_NODE if state.node_type == "mean" else swe.TRUE_NODE
        xx, _ = swe.calc_ut(jd, nid, flags)
        lon["Rahu"], speed["Rahu"] = xx[0] % 360.0, xx[3]
        lon["Ketu"] = (xx[0] + 180.0) % 360.0
        speed["Ketu"] = xx[3]
        retro["Rahu"] = retro["Ketu"] = True  # nodes are always retrograde in the mean sense; true node may briefly move direct
        if state.node_type == "true":
            retro["Rahu"] = retro["Ketu"] = xx[3] < 0
        _, ascmc = swe.houses_ex(jd, state.latitude, state.longitude, b"W", swe.FLG_SIDEREAL)
        lon["Lagna"] = ascmc[0] % 360.0
    local_naive = datetime.strptime(state.date, "%Y-%m-%d")
    t = datetime.strptime(state.time, "%H:%M:%S" if state.time.count(":") == 2 else "%H:%M")
    local_naive = local_naive.replace(hour=t.hour, minute=t.minute, second=t.second)
    offset = (local_naive - utc.replace(tzinfo=None)).total_seconds() / 3600.0
    return Chart(lon=lon, retro=retro, speed=speed, ayanamsa=state.ayanamsa, ayanamsa_value=ay, jd_ut=jd,
                 utc=utc.strftime("%Y-%m-%d %H:%M:%S UTC"), latitude=state.latitude, longitude=state.longitude,
                 local_date=state.date, utc_offset=offset)


def dms(deg: float) -> str:
    deg = deg % 360.0
    s = int(deg // 30)
    d = deg - 30 * s
    m = (d - int(d)) * 60
    sec = (m - int(m)) * 60
    return f"{int(d):02d}°{int(m):02d}'{sec:04.1f}\" {T.SIGNS[s]}"
