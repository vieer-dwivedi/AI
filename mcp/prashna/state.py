"""Input models for the Prashna MCP. Pure Python + pydantic (no swisseph import).

`Moment` = the instant the question is asked (or understood by the astrologer) + the place + calculation options.
The server keeps no session data: every tool receives the Moment it needs.
"""

from __future__ import annotations

from datetime import date as _Date, datetime, time as _Time, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import places

AYANAMSAS = ("LAHIRI", "KP_NEW", "KP_OLD", "RAMAN")
_AYA_ALIASES = {"LAHIRI": "LAHIRI", "CHITRAPAKSHA": "LAHIRI", "KP": "KP_NEW", "KP_NEW": "KP_NEW", "KPNA": "KP_NEW",
                "KP-NEW": "KP_NEW", "KP_OLD": "KP_OLD", "KP-OLD": "KP_OLD", "KRISHNAMURTI": "KP_OLD",
                "RAMAN": "RAMAN"}


class Moment(BaseModel):
    """The moment of the question and the place. `date`/`time` are LOCAL clock time at the place.

    Classical rule (Prasna Marga ch. II, V): take the time when the question is put (or understood). Leave `date`
    and `time` out to use 'now'. Give either `place_name` (offline gazetteer, e.g. 'Mumbai') or latitude+longitude.
    """

    model_config = ConfigDict(extra="ignore")

    date: Optional[_Date] = Field(None, description="Local date YYYY-MM-DD. Omit for 'now'.")
    time: Optional[_Time] = Field(None, description="Local time HH:MM[:SS], 24-hour. Omit for 'now' (midnight if only a date is given).")
    place_name: Optional[str] = Field(None, description="Place looked up in the offline gazetteer (Indian cities and pilgrimage places, some world cities). Else give latitude and longitude.")
    latitude: Optional[float] = Field(None, ge=-66.5, le=66.5, description="Degrees north (south negative). Placidus/horary houses need |lat| < 66.5.")
    longitude: Optional[float] = Field(None, ge=-180, le=180, description="Degrees east (west negative).")
    timezone: Optional[str] = Field(None, description="IANA time zone, e.g. 'Asia/Kolkata'. Defaults to Asia/Kolkata for places in India; required elsewhere unless timezone_offset_hours is given.")
    timezone_offset_hours: Optional[float] = Field(None, ge=-14, le=14, description="Fixed UTC offset in hours (alternative to `timezone`; no daylight-saving handling).")
    ayanamsa: str = Field("LAHIRI", description="Sidereal ayanamsa: LAHIRI (default, Chitrapaksha; Kerala and most Prashna practice), KP_NEW, KP_OLD, RAMAN. Do not mix ayanamsas between charts.")
    node_type: str = Field("mean", description="Rahu/Ketu: 'mean' (default; the traditional choice) or 'true'.")

    @field_validator("ayanamsa")
    @classmethod
    def _aya(cls, v: str) -> str:
        key = v.strip().upper().replace(" ", "_")
        if key not in _AYA_ALIASES:
            raise ValueError(f"ayanamsa must be one of {list(AYANAMSAS)}")
        return _AYA_ALIASES[key]

    @field_validator("node_type")
    @classmethod
    def _node(cls, v: str) -> str:
        k = v.strip().lower()
        if k not in ("mean", "true"):
            raise ValueError("node_type must be 'mean' or 'true'")
        return k

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown IANA timezone '{v}'") from exc
        return v

    @model_validator(mode="after")
    def _place(self) -> "Moment":
        if self.latitude is None or self.longitude is None:
            if self.place_name:
                hit = places.lookup_place(self.place_name)
                if hit is None:
                    raise ValueError(f"Place '{self.place_name}' is not in the offline gazetteer; give latitude and longitude.")
                canon, lat, lon = hit
                self.place_name = canon
                self.latitude, self.longitude = lat, lon
            else:
                raise ValueError("Give `place_name` or both `latitude` and `longitude`.")
        if self.timezone is None and self.timezone_offset_hours is None:
            if 6.0 <= self.latitude <= 37.5 and 68.0 <= self.longitude <= 97.5:
                self.timezone = "Asia/Kolkata"  # inside the India bounding box
            else:
                raise ValueError("Outside India: give `timezone` (IANA name) or `timezone_offset_hours`.")
        return self

    # ------------------------------------------------------------------ time helpers
    def tz_at(self, when: datetime) -> float:
        if self.timezone is not None:
            off = when.replace(tzinfo=ZoneInfo(self.timezone)).utcoffset()
            return off.total_seconds() / 3600.0 if off is not None else 0.0
        return float(self.timezone_offset_hours or 0.0)

    def now_local(self) -> datetime:
        if self.timezone is not None:
            return datetime.now(ZoneInfo(self.timezone)).replace(tzinfo=None, microsecond=0)
        off = float(self.timezone_offset_hours or 0.0)
        return (datetime.now(timezone.utc) + timedelta(hours=off)).replace(tzinfo=None, microsecond=0)

    @property
    def local_datetime(self) -> datetime:
        if self.date is None and self.time is None:
            return self.now_local()
        d = self.date or self.now_local().date()
        t = self.time or _Time(0, 0, 0)
        return datetime.combine(d, t.replace(microsecond=0))

    def utc_datetime(self) -> datetime:
        dt = self.local_datetime
        return dt - timedelta(hours=self.tz_at(dt))

    def summary(self) -> dict[str, Any]:
        dt = self.local_datetime
        return {"datetime_local": dt.strftime("%Y-%m-%dT%H:%M:%S"), "weekday": dt.strftime("%A"),
                "place": self.place_name, "latitude": self.latitude, "longitude": self.longitude,
                "timezone": self.timezone, "timezone_offset_hours": self.tz_at(dt),
                "ayanamsa": self.ayanamsa, "node_type": self.node_type}

    def at(self, local_dt: datetime) -> "Moment":
        """Same place/options at another local datetime."""
        return self.model_copy(update={"date": local_dt.date(), "time": local_dt.time().replace(microsecond=0)})
