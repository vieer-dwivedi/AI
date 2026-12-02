"""Ephemeris layer for the Upapada MCP: birth data -> sidereal Chart (pyswisseph, no PyJHora dependency).

Falls back automatically to the built-in Moshier ephemeris when Swiss Ephemeris data files are absent
(accuracy ~1 arc-second for the Sun, a few arc-seconds for the Moon: ample for sign-level Jaimini work).
Every call that depends on the global sidereal mode sets it inside a lock.
"""

from __future__ import annotations

import threading
from datetime import date, datetime, time, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import swisseph as swe
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import up_core as c

_LOCK = threading.RLock()

AYANAMSA = {
    "LAHIRI": swe.SIDM_LAHIRI,
    "RAMAN": swe.SIDM_RAMAN,
    "KP": swe.SIDM_KRISHNAMURTI,
    "FAGAN_BRADLEY": swe.SIDM_FAGAN_BRADLEY,
    "YUKTESHWAR": swe.SIDM_YUKTESHWAR,
    "JN_BHASIN": swe.SIDM_JN_BHASIN,
    "SURYASIDDHANTA": swe.SIDM_SURYASIDDHANTA,
    "ARYABHATA": swe.SIDM_ARYABHATA,
    "TRUE_CITRA": swe.SIDM_TRUE_CITRA,
    "LAHIRI_1940": swe.SIDM_LAHIRI_1940,
}
BODIES = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER, "Venus": swe.VENUS, "Saturn": swe.SATURN}
_FLAGS = swe.FLG_SWIEPH | swe.FLG_SPEED | swe.FLG_SIDEREAL


class ManualPlanet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sign: str | int = Field(..., description="Sign name ('Aries'/'Mesha') or index 0-11 (0 = Aries).")
    degree: float = Field(15.0, ge=0, lt=30, description="Degrees within the sign (0-30). Needed only for karaka / D9 work.")
    retrograde: bool = False


class ChartState(BaseModel):
    """Chart input. Give EITHER birth data (date_of_birth, time_of_birth, latitude, longitude, timezone) OR a manual chart
    (`manual_lagna` + `manual_planets`). The server is stateless: send this with every call."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field("Native", description="Label only.")
    date_of_birth: Optional[date] = Field(None, description="Local birth date YYYY-MM-DD.")
    time_of_birth: Optional[time] = Field(None, description="Local birth time HH:MM[:SS], 24h.")
    latitude: Optional[float] = Field(None, ge=-90, le=90)
    longitude: Optional[float] = Field(None, ge=-180, le=180, description="East positive.")
    timezone: Optional[str] = Field(None, description="IANA zone e.g. 'Asia/Kolkata' (DST handled for the birth date).")
    timezone_offset_hours: Optional[float] = Field(None, ge=-14, le=14, description="Used only if `timezone` is absent.")
    ayanamsa: str = Field("LAHIRI", description=f"One of {list(AYANAMSA)}.")
    node: str = Field("mean", description="'mean' (default; Jagannatha Hora default) or 'true' Rahu/Ketu.")
    lordship: str = Field("stronger_colord", description="'stronger_colord' (Jaimini/PVR/Rath: stronger of Mars/Ketu, Saturn/Rahu) or 'classical' (Mars, Saturn only).")
    exceptions: str = Field("classical", description="'classical' applies the 1st/7th arudha exception (BPHS, Jaimini, PVR, Rath). 'none' ignores it (K.N. Rao school).")
    karaka_scheme: int = Field(7, description="7 or 8 chara karakas (8 includes Rahu).")
    colord_override: Optional[dict[str, str]] = Field(None, description="Force a co-lord, e.g. {'Scorpio':'Ketu','Aquarius':'Saturn'}.")
    manual_lagna: Optional[str | int] = Field(None, description="Manual chart: lagna sign.")
    manual_lagna_degree: float = Field(15.0, ge=0, lt=30)
    manual_planets: Optional[dict[str, ManualPlanet | str | int]] = Field(None, description="Manual chart: planet -> sign (or object with sign/degree/retrograde). Sun..Saturn + Rahu (Ketu derived).")

    @field_validator("ayanamsa")
    @classmethod
    def _ay(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in AYANAMSA:
            raise ValueError(f"ayanamsa must be one of {list(AYANAMSA)}")
        return v

    @field_validator("node")
    @classmethod
    def _node(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("mean", "true"):
            raise ValueError("node must be 'mean' or 'true'")
        return v

    @field_validator("lordship")
    @classmethod
    def _lord(cls, v: str) -> str:
        if v not in c.LORDSHIP_METHODS:
            raise ValueError(f"lordship must be one of {c.LORDSHIP_METHODS}")
        return v

    @field_validator("exceptions")
    @classmethod
    def _exc(cls, v: str) -> str:
        if v not in c.EXCEPTION_POLICIES:
            raise ValueError(f"exceptions must be one of {c.EXCEPTION_POLICIES}")
        return v

    @field_validator("karaka_scheme")
    @classmethod
    def _ks(cls, v: int) -> int:
        if v not in (7, 8):
            raise ValueError("karaka_scheme must be 7 or 8")
        return v

    @model_validator(mode="after")
    def _check(self) -> "ChartState":
        manual = self.manual_lagna is not None or self.manual_planets is not None
        birth = any(x is not None for x in (self.date_of_birth, self.time_of_birth, self.latitude, self.longitude))
        if manual and birth:
            raise ValueError("Give either birth data or a manual chart, not both.")
        if manual:
            if self.manual_lagna is None or not self.manual_planets:
                raise ValueError("A manual chart needs both manual_lagna and manual_planets.")
        else:
            missing = [n for n in ("date_of_birth", "time_of_birth", "latitude", "longitude") if getattr(self, n) is None]
            if missing:
                raise ValueError(f"Birth data incomplete, missing: {missing} (or provide manual_lagna + manual_planets).")
            if self.timezone is None and self.timezone_offset_hours is None:
                raise ValueError("Give `timezone` (IANA) or `timezone_offset_hours`.")
            if self.date_of_birth.year < 1000:  # type: ignore[union-attr]
                raise ValueError("date_of_birth year must be >= 1000")
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown IANA timezone '{self.timezone}'") from exc
        return self

    @property
    def is_manual(self) -> bool:
        return self.manual_lagna is not None

    def utc_datetime(self) -> datetime:
        local = datetime.combine(self.date_of_birth, self.time_of_birth.replace(microsecond=0))  # type: ignore[arg-type,union-attr]
        if self.timezone is not None:
            return local.replace(tzinfo=ZoneInfo(self.timezone)).astimezone(timezone.utc)
        from datetime import timedelta
        return (local - timedelta(hours=self.timezone_offset_hours or 0.0)).replace(tzinfo=timezone.utc)

    def utc_offset_hours(self) -> Optional[float]:
        if self.is_manual:
            return None
        u = self.utc_datetime()
        local = datetime.combine(self.date_of_birth, self.time_of_birth)  # type: ignore[arg-type]
        return (local - u.replace(tzinfo=None)).total_seconds() / 3600.0

    def summary(self) -> dict[str, Any]:
        if self.is_manual:
            return {"name": self.name, "source": "manual chart"}
        return {
            "name": self.name,
            "source": "birth data",
            "date_of_birth": self.date_of_birth.isoformat(),  # type: ignore[union-attr]
            "time_of_birth": self.time_of_birth.strftime("%H:%M:%S"),  # type: ignore[union-attr]
            "latitude": self.latitude,
            "longitude": self.longitude,
            "timezone": self.timezone,
            "utc_offset_hours": self.utc_offset_hours(),
            "ayanamsa": self.ayanamsa,
            "node": self.node,
        }


def julian_day_ut(dt_utc: datetime) -> float:
    h = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0 + dt_utc.microsecond / 3.6e9
    return swe.julday(dt_utc.year, dt_utc.month, dt_utc.day, h)


def _split(lon: float) -> tuple[int, float]:
    lon %= 360.0
    s = int(lon // 30)
    return s, lon - 30 * s


def sidereal_positions(jd: float, ayanamsa: str = "LAHIRI", node: str = "mean") -> dict[str, tuple[float, float]]:
    """name -> (sidereal longitude, speed deg/day) for the 9 grahas."""
    out: dict[str, tuple[float, float]] = {}
    with _LOCK:
        swe.set_sid_mode(AYANAMSA[ayanamsa], 0, 0)
        for name, body in BODIES.items():
            r = swe.calc_ut(jd, body, _FLAGS)[0]
            out[name] = (r[0] % 360.0, r[3])
        rahu = swe.calc_ut(jd, swe.MEAN_NODE if node == "mean" else swe.TRUE_NODE, _FLAGS)[0]
    out["Rahu"] = (rahu[0] % 360.0, rahu[3])
    out["Ketu"] = ((rahu[0] + 180.0) % 360.0, rahu[3])
    return out


def sidereal_ascendant(jd: float, lat: float, lon: float, ayanamsa: str = "LAHIRI") -> float:
    with _LOCK:
        swe.set_sid_mode(AYANAMSA[ayanamsa], 0, 0)
        _, ascmc = swe.houses_ex(jd, lat, lon, b"P", swe.FLG_SIDEREAL)
    return ascmc[0] % 360.0


def ayanamsa_value(jd: float, ayanamsa: str = "LAHIRI") -> float:
    with _LOCK:
        swe.set_sid_mode(AYANAMSA[ayanamsa], 0, 0)
        return swe.get_ayanamsa_ut(jd)


def ephemeris_in_use() -> str:
    with _LOCK:
        flag = swe.calc_ut(2451545.0, swe.SUN, swe.FLG_SWIEPH)[1]
    return "moshier (built-in)" if (flag & swe.FLG_MOSEPH) else "swiss ephemeris files"


def build_chart(state: ChartState) -> c.Chart:
    """ChartState -> rasi Chart. Manual charts are used as given."""
    if state.is_manual:
        pl: dict[str, Any] = {}
        for k, v in (state.manual_planets or {}).items():
            if isinstance(v, ManualPlanet):
                pl[k] = {"sign": v.sign, "deg": v.degree, "retro": v.retrograde}
            elif isinstance(v, dict):
                pl[k] = {"sign": v.get("sign"), "deg": v.get("degree", v.get("deg", 15.0)), "retro": v.get("retrograde", False)}
            else:
                pl[k] = v
        ch = c.chart_from_signs(state.manual_lagna, pl)
        ch.lagna_deg = state.manual_lagna_degree
        ch.meta = {"source": "manual"}
        return ch
    jd = julian_day_ut(state.utc_datetime())
    pos = sidereal_positions(jd, state.ayanamsa, state.node)
    asc = sidereal_ascendant(jd, state.latitude, state.longitude, state.ayanamsa)  # type: ignore[arg-type]
    planets: dict[str, c.Placement] = {}
    for name, (lon, spd) in pos.items():
        s, d = _split(lon)
        planets[name] = c.Placement(s, d, spd < 0 and name not in ("Rahu", "Ketu") or (name in ("Rahu", "Ketu")))
    ls, ld = _split(asc)
    ch = c.Chart(ls, planets, ld, "rasi")
    ch.meta = {
        "source": "birth data",
        "jd_ut": jd,
        "ayanamsa": state.ayanamsa,
        "ayanamsa_value_deg": round(ayanamsa_value(jd, state.ayanamsa), 6),
        "ephemeris": ephemeris_in_use(),
        "longitudes": {k: round(v[0], 6) for k, v in pos.items()},
        "ascendant_longitude": round(asc, 6),
    }
    return ch


def describe_chart(ch: c.Chart) -> dict[str, Any]:
    def row(name: str, p: c.Placement) -> dict[str, Any]:
        return {
            "planet": name,
            "sign": c.SIGNS_EN[p.sign],
            "degree": round(p.deg, 4),
            "house_from_lagna": c.house_from(p.sign, ch.lagna),
            "retrograde": p.retro,
            "dignity": c.dignity(name, p.sign),
            "navamsa": c.SIGNS_EN[c.navamsa_sign(p.sign, p.deg)],
        }

    return {
        "lagna": {"sign": c.SIGNS_EN[ch.lagna], "degree": round(ch.lagna_deg, 4), "navamsa": c.SIGNS_EN[c.navamsa_sign(ch.lagna, ch.lagna_deg)]},
        "planets": [row(n, ch.planets[n]) for n in c.PLANETS],
    }
