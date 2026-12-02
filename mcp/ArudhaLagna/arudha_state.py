"""Input models for the Arudha MCP server.

Every tool receives a `BirthState` (birth data + calculation options). The server keeps no session data.
This module is pure pydantic: it needs no ephemeris, so inputs can be validated without the astrology libraries.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AYANAMSA_NAMES = [
    "LAHIRI", "RAMAN", "KP", "FAGAN_BRADLEY", "YUKTESHWAR", "JN_BHASIN", "SURYASIDDHANTA", "ARYABHATA",
    "TRUE_CITRA", "TRUE_REVATI", "TRUE_PUSHYA", "LAHIRI_1940", "SS_CITRA", "DELUCE",
]


class ArudhaOptions(BaseModel):
    """How the chart is calculated and which school's rules are used. Defaults follow the Jaimini school
    (Sanjay Rath / K.N. Rao / P.V.R. Narasimha Rao): Lahiri ayanamsa, mean node, Rahu/Ketu as co-lords of
    Aquarius/Scorpio when stronger, 1st/7th exceptions applied."""

    model_config = ConfigDict(extra="forbid")

    ayanamsa: str = Field("LAHIRI", description=f"Sidereal ayanamsa. One of {AYANAMSA_NAMES}.")
    node_type: Literal["MEAN", "TRUE"] = Field("MEAN", description="Rahu/Ketu: mean node (default) or true node.")
    lordship: Literal["jaimini", "classical"] = Field(
        "jaimini",
        description="'jaimini': Scorpio = stronger of Mars/Ketu, Aquarius = stronger of Saturn/Rahu (default). "
        "'classical': Scorpio = Mars only, Aquarius = Saturn only.",
    )
    scorpio_lord: Optional[Literal["Mars", "Ketu"]] = Field(None, description="Force the lord of Scorpio (overrides `lordship`).")
    aquarius_lord: Optional[Literal["Saturn", "Rahu"]] = Field(None, description="Force the lord of Aquarius (overrides `lordship`).")
    use_exceptions: bool = Field(
        True,
        description="Apply the 1st/7th exception (a pada never falls in its own house or the 7th from it; Jaimini/BPHS, taught by "
        "Rath and most schools). False = raw count only (K.N. Rao's alternative, as quoted by some authors).",
    )
    varga: int = Field(1, description="Divisional chart for the arudha work: 1 (Rasi, default), 9 (Navamsa), 10, 12, 2, 3, 4, 7, 16, 20, 24, 27, 30, 40, 45 or 60.")
    karaka_scheme: Literal[7, 8] = Field(7, description="Chara karakas: 7 (Sun..Saturn, default) or 8 (adds Rahu with 30-degrees).")
    argala_secondary: bool = Field(True, description="Count the 5th (obstructed by 9th) as a secondary argala (BPHS 31.6).")
    argala_extended: bool = Field(False, description="Also count the 8th (obstructed by 6th) as secondary argala (some modern texts).")
    argala_special_third: bool = Field(True, description="Malefics in the 3rd cause argala themselves and obstruct the 11th.")
    argala_ketu_reverse: bool = Field(True, description="Jaimini 1.1.10: count argala in reverse for a sign occupied by Ketu.")
    argala_ketu_causes: bool = Field(True, description="False = planet Ketu is never counted as causing/obstructing argala.")

    @field_validator("ayanamsa")
    @classmethod
    def _ayan(cls, v: str) -> str:
        v = v.strip().upper().replace(" ", "_")
        if v == "KRISHNAMURTI":
            v = "KP"
        if v not in AYANAMSA_NAMES:
            raise ValueError(f"ayanamsa must be one of {AYANAMSA_NAMES}")
        return v

    @field_validator("varga")
    @classmethod
    def _varga(cls, v: int) -> int:
        from arudha_core import SUPPORTED_VARGAS

        if v not in SUPPORTED_VARGAS:
            raise ValueError(f"varga must be one of {list(SUPPORTED_VARGAS)}")
        return v


class BirthState(BaseModel):
    """Birth details + options: the 'state' every Arudha MCP tool receives."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field("Native", description="Person's name (label only).")
    date_of_birth: date = Field(..., description="Local birth date, ISO YYYY-MM-DD.")
    time_of_birth: time = Field(..., description="Local birth time, 24-hour HH:MM or HH:MM:SS.")
    place_name: str = Field("Unknown", description="Birth place label, e.g. 'Mumbai, IN'.")
    latitude: float = Field(..., ge=-90, le=90, description="Birth latitude, north positive.")
    longitude: float = Field(..., ge=-180, le=180, description="Birth longitude, east positive.")
    timezone: Optional[str] = Field(None, description="IANA timezone, e.g. 'Asia/Kolkata'. Daylight saving is resolved for the birth moment. If omitted, it is looked up from latitude/longitude.")
    timezone_offset_hours: Optional[float] = Field(None, ge=-14, le=14, description="UTC offset in hours at birth (e.g. 5.5). Used only if `timezone` is not given.")
    elevation_m: float = Field(0.0, ge=-500, le=9000, description="Elevation in metres (only used for sunrise).")
    options: ArudhaOptions = Field(default_factory=ArudhaOptions)

    @field_validator("name", "place_name")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip() or "Unknown"

    @field_validator("date_of_birth")
    @classmethod
    def _year(cls, v: date) -> date:
        if v.year < 1000:
            raise ValueError("date_of_birth year must be 1000 or later")
        return v

    @model_validator(mode="after")
    def _tz(self) -> "BirthState":
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown IANA timezone '{self.timezone}'") from exc
        return self

    @property
    def local_datetime(self) -> datetime:
        return datetime.combine(self.date_of_birth, self.time_of_birth.replace(microsecond=0))

    def fingerprint(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, default=str)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "date_of_birth": self.date_of_birth.isoformat(),
            "time_of_birth": self.time_of_birth.strftime("%H:%M:%S"),
            "place": self.place_name,
            "latitude": self.latitude,
            "longitude": self.longitude,
        }
