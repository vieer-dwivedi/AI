"""State models for the Ashtakavarga MCP server.

Every chart-based tool receives a `ChartState`. It can describe the chart in ONE of two ways:
  1. birth details (date, time, place, timezone) - positions are computed with the Swiss Ephemeris, or
  2. `placements` - the sign of the Lagna and the seven planets typed in directly (Rahu/Ketu optional). This works
     for any chart (historical, textbook, horary, a divisional chart read off from software) and needs no ephemeris.

Pure Python + pydantic; no ephemeris import here.
"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, Optional, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

import av_data as D

_SIGN_LOOKUP: dict[str, int] = {}
for _i, (_n, _a, _s) in enumerate(zip(D.SIGNS, D.SIGN_ABBR, D.SIGN_SANSKRIT)):
    for _k in (_n, _a, _s):
        _SIGN_LOOKUP[_k.lower()] = _i
_SIGN_LOOKUP.update({"sagitarius": 8, "scorpion": 7, "makar": 9, "kumbh": 10, "meen": 11, "mesh": 0, "vrishabh": 1,
                     "mithun": 2, "kark": 3, "simh": 4, "tula": 6, "dhanus": 8, "vrishchik": 7})

_BODY_KEYS = {"sun": "Sun", "moon": "Moon", "mars": "Mars", "mercury": "Mercury", "jupiter": "Jupiter",
              "venus": "Venus", "saturn": "Saturn", "lagna": "Lagna", "ascendant": "Lagna", "asc": "Lagna",
              "rahu": "Rahu", "ketu": "Ketu", "surya": "Sun", "chandra": "Moon", "mangala": "Mars", "budha": "Mercury",
              "guru": "Jupiter", "shukra": "Venus", "shani": "Saturn"}


def parse_sign(value: Any) -> int:
    """Sign name / abbreviation / Sanskrit name / number 1-12 -> 0-based index."""
    if isinstance(value, bool):
        raise ValueError("sign must be a name or a number 1-12")
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        n = int(value)
        if not 1 <= n <= 12:
            raise ValueError(f"sign number must be 1..12 (1=Aries), got {n}")
        return n - 1
    if isinstance(value, str):
        k = value.strip().lower()
        if k in _SIGN_LOOKUP:
            return _SIGN_LOOKUP[k]
    raise ValueError(f"unknown sign {value!r}; use a name like 'Leo', an abbreviation ('Le') or 1-12 (1=Aries)")


class AVSettings(BaseModel):
    """Calculation settings. Defaults give the standard Parashari (BPHS / Raman / Santhanam) method."""

    model_config = ConfigDict(extra="ignore")

    ayanamsa: str = Field("LAHIRI", description="Sidereal ayanamsa: LAHIRI (default), RAMAN, KRISHNAMURTI, FAGAN_BRADLEY, YUKTESHWAR, "
                                                "TRUE_CITRA, ... Only used when positions are computed from birth data.")
    divisional_chart_factor: int = Field(1, description="Chart the ashtakavarga is built on: 1 = Rasi (D1, default), 9 = Navamsa, "
                                                        "10 = Dasamsa, etc. See list_supported_vargas. Birth-data charts only.")
    tradition: str = Field("standard", description="'standard' = BPHS/Raman/Santhanam. 'pvr' = PVR Narasimha Rao / Jagannatha Hora "
                                                   "conventions (alternate Moon table, lagna counts as an occupant in Ekadhipatya). "
                                                   "The individual switches below override the preset.")
    moon_table: Optional[str] = Field(None, description="'standard' or 'pvr' Moon contribution table (see list_variants).")
    rasimana: Optional[str] = Field(None, description="'standard' (Virgo multiplier 5) or 'virgo6' (Virgo 6).")
    lagna_occupies: Optional[bool] = Field(None, description="Count the lagna sign as occupied in Ekadhipatya Shodhana.")
    nodes_occupy: Optional[bool] = Field(None, description="Count Rahu/Ketu as occupants in Ekadhipatya Shodhana (needs nodes).")
    node_type: str = Field("mean", description="'mean' (default) or 'true' lunar node (only for the Rahu/Ketu occupancy switch).")

    @field_validator("ayanamsa")
    @classmethod
    def _ay(cls, v: str) -> str:
        return v.strip().upper().replace(" ", "_")

    @field_validator("tradition")
    @classmethod
    def _tr(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("standard", "pvr"):
            raise ValueError("tradition must be 'standard' or 'pvr'")
        return v

    @field_validator("divisional_chart_factor")
    @classmethod
    def _dv(cls, v: int) -> int:
        if v < 1 or v > 144:
            raise ValueError("divisional_chart_factor must be between 1 and 144")
        return v

    @field_validator("node_type")
    @classmethod
    def _nt(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("mean", "true"):
            raise ValueError("node_type must be 'mean' or 'true'")
        return v

    def resolved(self) -> dict[str, Any]:
        pvr = self.tradition == "pvr"
        return {
            "moon_table": self.moon_table or ("pvr" if pvr else "standard"),
            "rasimana": self.rasimana or "standard",
            "lagna_occupies": self.lagna_occupies if self.lagna_occupies is not None else pvr,
            "nodes_occupy": self.nodes_occupy if self.nodes_occupy is not None else False,
        }


class ChartState(BaseModel):
    """Chart + settings: the 'state' every chart-based tool receives."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field("Native", description="Label only.")
    date_of_birth: Optional[date] = Field(None, description="Local birth date YYYY-MM-DD (birth-data mode).")
    time_of_birth: Optional[time] = Field(None, description="Local birth time 24h HH:MM or HH:MM:SS (birth-data mode).")
    place_name: str = Field("Unknown", description="Label only, e.g. 'Mumbai, IN'.")
    latitude: Optional[float] = Field(None, ge=-90, le=90, description="Birth latitude, north positive.")
    longitude: Optional[float] = Field(None, ge=-180, le=180, description="Birth longitude, east positive.")
    timezone: Optional[str] = Field(None, description="IANA timezone, e.g. 'Asia/Kolkata' (daylight saving aware).")
    timezone_offset_hours: Optional[float] = Field(None, ge=-14, le=14, description="UTC offset at birth if `timezone` is not given.")
    placements: Optional[dict[str, Union[str, int]]] = Field(
        None,
        description=("Manual mode: signs of 'Lagna','Sun','Moon','Mars','Mercury','Jupiter','Venus','Saturn' (all required), "
                     "optionally 'Rahu','Ketu'. Value = sign name ('Leo'), abbreviation ('Le') or number 1-12 (1=Aries). "
                     "Example: {\"Lagna\":\"Scorpio\",\"Sun\":\"Capricorn\",\"Moon\":\"Aries\",...}"),
    )
    options: AVSettings = Field(default_factory=AVSettings)
    _norm: dict = PrivateAttr(default_factory=dict)

    @field_validator("name", "place_name")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip() or "Unknown"

    @model_validator(mode="after")
    def _check(self) -> "ChartState":
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown IANA timezone '{self.timezone}'") from exc
        if self.placements is not None:
            norm: dict[str, int] = {}
            for k, v in self.placements.items():
                key = _BODY_KEYS.get(str(k).strip().lower())
                if key is None:
                    raise ValueError(f"unknown placement key {k!r}; use Lagna, Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu")
                norm[key] = parse_sign(v)
            missing = [b for b in D.SOURCES if b not in norm]
            if missing:
                raise ValueError(f"placements is missing: {', '.join(missing)}")
            self._norm = norm
        else:
            need = {"date_of_birth": self.date_of_birth, "time_of_birth": self.time_of_birth,
                    "latitude": self.latitude, "longitude": self.longitude}
            miss = [k for k, v in need.items() if v is None]
            if miss:
                raise ValueError("give either `placements` (signs typed in) or full birth data; missing: " + ", ".join(miss))
            if self.timezone is None and self.timezone_offset_hours is None:
                raise ValueError("birth data needs `timezone` (IANA) or `timezone_offset_hours`")
            if self.date_of_birth.year < 1000:  # type: ignore[union-attr]
                raise ValueError("date_of_birth year must be 1000 or later")
        return self

    # ------------------------------------------------------------------------------------------
    @property
    def is_manual(self) -> bool:
        return self.placements is not None

    @property
    def manual_signs(self) -> dict[str, int]:
        return dict(self._norm)

    def local_birth_datetime(self) -> datetime:
        assert self.date_of_birth is not None and self.time_of_birth is not None
        return datetime.combine(self.date_of_birth, self.time_of_birth.replace(microsecond=0))

    def utc_offset_at(self, local: datetime) -> float:
        """UTC offset in hours at a local wall-clock moment (daylight saving aware when `timezone` is named)."""
        if self.timezone is not None:
            off = local.replace(tzinfo=ZoneInfo(self.timezone)).utcoffset()
            return off.total_seconds() / 3600.0 if off is not None else 0.0
        return float(self.timezone_offset_hours or 0.0)
