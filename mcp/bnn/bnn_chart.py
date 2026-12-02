"""BNN input models and the Chart object.

A chart is built either from birth data (Swiss Ephemeris, sidereal) or from manual sign positions (the way R.G. Rao's
worked charts are given: signs only). Every tool takes the same `ChartInput`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

import bnn_astro as A
import bnn_data as D


class ChartInput(BaseModel):
    """Birth data OR manual positions. Give exactly one of `birth` / `positions`."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(None, description="Free label, echoed back. Not used in any calculation.")
    gender: Optional[Literal["male", "female"]] = Field(
        None, description="Needed for the Jeeva karaka and for marriage: male = Jupiter / wife = Venus; female = Venus / husband = Mars.")
    birth: Optional[str] = Field(
        None, description="Local birth date-time YYYY-MM-DDTHH:MM[:SS] (24 h). Needs `timezone` or `utc_offset_hours`.")
    timezone: Optional[str] = Field(None, description="IANA time zone, e.g. Asia/Kolkata.")
    utc_offset_hours: Optional[float] = Field(None, description="Fixed offset east of UTC in hours, e.g. 5.5. Use instead of `timezone`.")
    latitude: Optional[float] = Field(None, description="Degrees north. Used only for the reference Lagna; BNN does not read Lagna.")
    longitude: Optional[float] = Field(None, description="Degrees east. Used only for the reference Lagna.")
    positions: Optional[dict[str, Any]] = Field(
        None,
        description=("Manual chart. Map planet -> sign, or planet -> {sign, degree?, retro?, longitude?}. Sign = name or 1-12 "
                     "(1 = Aries). Example: {\"Jupiter\": \"Capricorn\", \"Moon\": {\"sign\": 9, \"degree\": 4.5}, \"Rahu\": \"Gemini\"}. "
                     "If only one node is given the other is placed in the opposite sign. Nodes are retrograde."))
    ayanamsa: str = Field("LAHIRI", description="LAHIRI (default), RAMAN, KP_NEW, KP_OLD, FAGAN_BRADLEY, TRUE_CITRA. Birth-data charts only.")
    node: Literal["mean", "true"] = Field("mean", description="Rahu/Ketu: mean (default) or true node. Birth-data charts only.")
    ambiguous: Literal["earlier", "later", "reject"] = "earlier"
    nonexistent: Literal["shift_forward", "reject"] = "shift_forward"


@dataclass
class Placement:
    planet: str
    sign: int
    lon: Optional[float] = None
    retro: bool = False
    speed: Optional[float] = None

    @property
    def deg(self) -> Optional[float]:
        return None if self.lon is None else A.deg_in_sign(self.lon)


@dataclass
class Chart:
    placements: dict[str, Placement]
    gender: Optional[str] = None
    source: str = "manual"
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- access
    def has(self, planet: str) -> bool:
        return planet in self.placements

    def need(self, *planets: str) -> None:
        missing = [p for p in planets if p not in self.placements]
        if missing:
            raise ValueError("chart has no position for: %s" % ", ".join(missing))

    def sign(self, planet: str) -> int:
        self.need(planet)
        return self.placements[planet].sign

    def lon(self, planet: str) -> Optional[float]:
        self.need(planet)
        return self.placements[planet].lon

    def retro(self, planet: str) -> bool:
        self.need(planet)
        return self.placements[planet].retro

    def in_sign(self, sign: int, exclude: tuple = ()) -> list[str]:
        return [p for p in D.PLANETS if p in self.placements and self.placements[p].sign == sign and p not in exclude]

    @property
    def planets(self) -> list[str]:
        return [p for p in D.PLANETS if p in self.placements]

    @property
    def has_degrees(self) -> bool:
        return all(pl.lon is not None for pl in self.placements.values())

    def fingerprint(self) -> str:
        rows = [(p, pl.sign, None if pl.lon is None else round(pl.lon, 3), pl.retro) for p, pl in sorted(self.placements.items())]
        return hashlib.sha256(json.dumps([rows, self.gender]).encode()).hexdigest()[:16]

    def require_gender(self, why: str) -> str:
        if self.gender not in ("male", "female"):
            raise ValueError("gender (male/female) is required for %s" % why)
        return self.gender


def _spec(planet: str, spec: Any):
    sign = lon = None
    retro = None
    if isinstance(spec, dict):
        if "longitude" in spec and spec["longitude"] is not None:
            lon = float(spec["longitude"]) % 360.0
            sign = A.sign_of(lon)
        if "sign" in spec and spec["sign"] is not None:
            s2 = D.norm_sign(spec["sign"])
            if lon is not None and s2 != sign:
                raise ValueError("%s: longitude %.3f is in %s but sign says %s" % (planet, lon, D.SIGNS[sign], D.SIGNS[s2]))
            sign = s2
        if "degree" in spec and spec["degree"] is not None:
            d = float(spec["degree"])
            if not 0 <= d < 30:
                raise ValueError("%s: degree must be 0 <= d < 30" % planet)
            if sign is None:
                raise ValueError("%s: degree needs a sign" % planet)
            if lon is None:
                lon = sign * 30 + d
        retro = spec.get("retro")
        if sign is None:
            raise ValueError("%s: give a sign" % planet)
    else:
        sign = D.norm_sign(spec)
    return sign, lon, retro


def build_manual(positions: dict, gender=None, name=None) -> Chart:
    if not positions:
        raise ValueError("positions is empty")
    pl: dict[str, Placement] = {}
    for key, spec in positions.items():
        p = D.norm_planet(key)
        sign, lon, retro = _spec(p, spec)
        if p in D.NODES:
            retro = True
        pl[p] = Placement(p, sign, lon, bool(retro))
    # node pair
    for a, b in (("Rahu", "Ketu"), ("Ketu", "Rahu")):
        if a in pl and b not in pl:
            src = pl[a]
            pl[b] = Placement(b, (src.sign + 6) % 12, None if src.lon is None else (src.lon + 180) % 360, True)
    if "Rahu" in pl and "Ketu" in pl and (pl["Rahu"].sign - pl["Ketu"].sign) % 12 != 6:
        raise ValueError("Rahu and Ketu must be in opposite signs")
    return Chart(pl, gender, "manual", {"name": name, "input": "manual positions",
                                        "has_degrees": all(p.lon is not None for p in pl.values())})


def build_from_birth(inp: ChartInput) -> Chart:
    local = A.parse_local(inp.birth)
    t = A.to_utc(local, inp.timezone, inp.utc_offset_hours, inp.ambiguous, inp.nonexistent)
    utc = t["utc"]
    jd = A.jd_ut(utc)
    pos = A.positions(jd, inp.ayanamsa, inp.node)
    pl = {p: Placement(p, A.sign_of(v["lon"]), v["lon"], v["retro"], v["speed"]) for p, v in pos.items()}
    meta = {"name": inp.name, "input": "birth data", "birth_local": local.isoformat(), "utc_used": utc.isoformat(),
            "offset_hours": t["offset_hours"], "tz_rule_used": t["tz_rule_used"], "warnings": t["warnings"],
            "jd_ut": jd, "ayanamsa": inp.ayanamsa.upper(), "ayanamsa_deg": A.ayanamsa_value(jd, inp.ayanamsa),
            "node": inp.node, "ephemeris": A.ephemeris_used(jd), "has_degrees": True}
    if inp.latitude is not None and inp.longitude is not None:
        lg = A.lagna(utc, inp.latitude, inp.longitude, inp.ayanamsa)
        meta["lagna_reference_only"] = {"longitude": lg, "sign": D.SIGNS[A.sign_of(lg)], "degree": A.dms(A.deg_in_sign(lg)),
                                        "note": "BNN does not read the Lagna; shown for cross-checking only."}
    elif inp.latitude is not None or inp.longitude is not None:
        meta["warnings"] = meta["warnings"] + ["latitude and longitude must both be given to get the reference Lagna"]
    return Chart(pl, inp.gender, "birth", meta)


def build(inp: ChartInput) -> Chart:
    has_b, has_p = inp.birth is not None, inp.positions is not None
    if has_b == has_p:
        raise ValueError("give exactly one of `birth` (with timezone/utc_offset_hours) or `positions`")
    ch = build_from_birth(inp) if has_b else build_manual(inp.positions, inp.gender, inp.name)
    ch.gender = inp.gender
    ch.meta["name"] = inp.name
    return ch
