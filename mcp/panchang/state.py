"""State models for the Panchang MCP server.

The MCP client (agent) sends a `Location` (and optional `PanchangOptions`) with every tool call. The server
holds no session data. Everything here is pure Python + pydantic: it can be validated and unit tested without
touching the ephemeris.

A `Location` can be given in three ways:
  * only `place_name` ("Mumbai", "Edison, NJ"): coordinates come from the offline gazetteer;
  * `latitude` + `longitude` (+ optional `place_name`): the IANA time zone is found from the coordinates;
  * `latitude` + `longitude` + `timezone` (or `timezone_offset_hours`): fully explicit.
"""

from __future__ import annotations

import functools
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from places import lookup_place, known_places


class PanchangError(ValueError):
    """Any user-facing calculation or input error. The server turns it into a clean tool error."""


# Sidereal modes offered to callers. The ephemeris module maps these names to swisseph constants.
AYANAMSA_NAMES = [
    "LAHIRI", "RAMAN", "KP", "FAGAN_BRADLEY", "YUKTESHWAR", "JN_BHASIN", "SURYASIDDHANTA",
    "ARYABHATA", "TRUE_CITRA", "TRUE_REVATI", "TRUE_PUSHYA", "LAHIRI_1940", "SS_CITRA", "DELUCE",
]


@functools.lru_cache(maxsize=2048)
def _tz_for_coordinates(lat: float, lon: float) -> Optional[str]:
    try:
        from timezonefinder import TimezoneFinder

        return _finder().timezone_at(lat=lat, lng=lon)
    except Exception:  # pragma: no cover - library problem, caller falls back to an explicit offset
        return None


@functools.lru_cache(maxsize=1)
def _finder():
    from timezonefinder import TimezoneFinder

    return TimezoneFinder()


class PanchangOptions(BaseModel):
    """Optional calculation settings. Every field has a sensible default."""

    model_config = ConfigDict(extra="forbid")

    ayanamsa: str = Field(
        "LAHIRI",
        description=f"Sidereal zodiac correction. One of {AYANAMSA_NAMES}. LAHIRI (Chitrapaksha) is the Indian government standard.",
    )
    month_system: Literal["amanta", "purnimanta"] = Field(
        "amanta",
        description="Which lunar month name is the 'primary' one: amanta (month ends at new moon: Maharashtra, Gujarat, "
        "South India) or purnimanta (month ends at full moon: North India). Both names are always returned.",
    )
    sunrise_definition: Literal["drik", "center", "center_refraction"] = Field(
        "drik",
        description="'drik' = upper limb of the Sun on the refracted horizon (what Drik Panchang and newspapers use); "
        "'center' = centre of the disc, no refraction (geometric, Surya Siddhanta style); "
        "'center_refraction' = centre of the disc with refraction.",
    )

    @field_validator("ayanamsa")
    @classmethod
    def _check_ayanamsa(cls, v: str) -> str:
        key = v.strip().upper().replace(" ", "_").replace("-", "_")
        if key == "KRISHNAMURTI":
            key = "KP"
        if key not in AYANAMSA_NAMES:
            raise ValueError(f"Unknown ayanamsa '{v}'. Choose one of {AYANAMSA_NAMES}")
        return key


class Location(BaseModel):
    """Where the Panchang is calculated. Sunrise, sunset and therefore every day boundary depend on it."""

    model_config = ConfigDict(extra="forbid")

    place_name: Optional[str] = Field(
        None, description="Place name. Alone it is looked up in the offline gazetteer (e.g. 'Mumbai', 'Ujjain', 'London')."
    )
    latitude: Optional[float] = Field(None, ge=-90, le=90, description="Degrees north (+) / south (-).")
    longitude: Optional[float] = Field(None, ge=-180, le=180, description="Degrees east (+) / west (-).")
    timezone: Optional[str] = Field(
        None, description="IANA zone, e.g. 'Asia/Kolkata'. Optional: found from latitude/longitude when omitted. Daylight saving is handled."
    )
    timezone_offset_hours: Optional[float] = Field(
        None, ge=-14, le=14, description="Fixed UTC offset in hours (e.g. 5.5). Only used when `timezone` is not given and cannot be found."
    )
    elevation_m: float = Field(0.0, ge=-500, le=9000, description="Elevation in metres (affects rise/set slightly). Default 0 = sea level, as Drik Panchang.")

    # -- resolved by the validator below --
    resolved_from: Optional[str] = Field(None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _accept_plain_string(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"place_name": data}
        return data

    @model_validator(mode="after")
    def _resolve(self) -> "Location":
        if self.latitude is None or self.longitude is None:
            if (self.latitude is None) != (self.longitude is None):
                raise ValueError("Give both latitude and longitude, or neither (then place_name must be known).")
            if not self.place_name:
                raise ValueError("Give a place_name, or latitude and longitude.")
            hit = lookup_place(self.place_name)
            if hit is None:
                raise ValueError(
                    f"Place '{self.place_name}' is not in the offline gazetteer. Pass latitude and longitude "
                    f"(use the `lookup_place` tool to see known names)."
                )
            canonical, lat, lon = hit
            self.latitude, self.longitude = lat, lon
            if not self.place_name.strip():
                self.place_name = canonical
            self.resolved_from = "gazetteer"
        else:
            self.resolved_from = "coordinates"
        if not self.place_name:
            self.place_name = f"{self.latitude:.4f}, {self.longitude:.4f}"
        if self.timezone is None:
            found = _tz_for_coordinates(round(self.latitude, 3), round(self.longitude, 3))
            if found:
                self.timezone = found
            elif self.timezone_offset_hours is None:
                raise ValueError("Could not find a time zone for these coordinates. Pass `timezone` or `timezone_offset_hours`.")
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown IANA timezone '{self.timezone}'") from exc
        return self

    @property
    def tz(self) -> tzinfo:
        if self.timezone is not None:
            return ZoneInfo(self.timezone)
        return timezone(timedelta(hours=float(self.timezone_offset_hours or 0.0)))

    def summary(self) -> dict[str, Any]:
        return {
            "place": self.place_name,
            "latitude": round(float(self.latitude), 5),
            "longitude": round(float(self.longitude), 5),
            "timezone": self.timezone or f"UTC{self.timezone_offset_hours:+g}",
            "elevation_m": self.elevation_m,
        }

    def fingerprint(self) -> str:
        return f"{self.latitude:.5f}|{self.longitude:.5f}|{self.timezone}|{self.timezone_offset_hours}|{self.elevation_m}"


# ----------------------------------------------------------------------------------------------------
# date helpers
# ----------------------------------------------------------------------------------------------------
_DATE_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*$")


def parse_date(value: Optional[str], tz: tzinfo) -> date:
    """'YYYY-MM-DD' (also accepts a full ISO datetime and keeps its date). None = today in `tz`."""
    if value is None or not str(value).strip():
        return datetime.now(tz).date()
    text = str(value).strip()
    m = _DATE_RE.match(text)
    try:
        if m:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise PanchangError(f"Cannot read date '{value}'. Use YYYY-MM-DD.") from exc


def parse_datetime(value: Optional[str], tz: tzinfo) -> datetime:
    """Local date-time at the location: 'YYYY-MM-DD', 'YYYY-MM-DDTHH:MM[:SS]' (naive = local time at the place).
    A value with an explicit offset or 'Z' is converted to the place's zone. None = now."""
    if value is None or not str(value).strip():
        return datetime.now(tz).replace(microsecond=0)
    text = str(value).strip().replace(" ", "T", 1) if re.match(r"^\d{4}-\d{1,2}-\d{1,2} \d", str(value).strip()) else str(value).strip()
    try:
        if _DATE_RE.match(text):
            d = parse_date(text, tz)
            return datetime(d.year, d.month, d.day, 12, 0, 0, tzinfo=tz)  # date only -> local noon
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PanchangError(f"Cannot read date-time '{value}'. Use YYYY-MM-DDTHH:MM[:SS] in local time.") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def date_range(start: date, end: date, max_days: int) -> list[date]:
    if end < start:
        raise PanchangError("end_date is before start_date")
    n = (end - start).days + 1
    if n > max_days:
        raise PanchangError(f"Range of {n} days is too long for this tool (max {max_days}). Split it into smaller ranges.")
    return [start + timedelta(days=i) for i in range(n)]


__all__ = [
    "AYANAMSA_NAMES", "Location", "PanchangError", "PanchangOptions", "date_range", "known_places",
    "parse_date", "parse_datetime",
]
