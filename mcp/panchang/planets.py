"""Sidereal planet positions for Panchang use (graha sthiti): sign, degree, nakshatra, pada, speed, retrograde, combustion."""

from __future__ import annotations

from typing import Any

import astro
import data
from astro import Ephem

_BODIES = [("Sun", astro.SUN), ("Moon", astro.MOON), ("Mars", astro.MARS), ("Mercury", astro.MERCURY),
           ("Jupiter", astro.JUPITER), ("Venus", astro.VENUS), ("Saturn", astro.SATURN)]
# classical combustion orbs (degrees from the Sun): direct / retrograde
_COMBUST = {"Moon": (12.0, 12.0), "Mars": (17.0, 17.0), "Mercury": (14.0, 12.0), "Jupiter": (11.0, 11.0),
            "Venus": (10.0, 8.0), "Saturn": (15.0, 15.0)}


def positions(E: Ephem, jd: float, true_node: bool = True) -> list[dict[str, Any]]:
    rows = []
    sun_lon = E.sun(jd)
    for name, body in _BODIES:
        lon, speed = E.sidereal(body, jd)
        rows.append(_row(name, lon, speed, name in ("Sun", "Moon")))
    node_body = astro.TRUE_NODE if true_node else astro.MEAN_NODE
    rlon, rspeed = E.sidereal(node_body, jd)
    rows.append(_row("Rahu", rlon, rspeed, False, force_retro=True))
    rows.append(_row("Ketu", astro.norm360(rlon + 180.0), rspeed, False, force_retro=True))
    for r in rows:
        orb = _COMBUST.get(r["name"])
        if orb:
            sep = abs(astro.wrap180(r["longitude"] - sun_lon))
            r["combust"] = sep < (orb[1] if r["retrograde"] else orb[0])
            r["elongation_from_sun"] = round(sep, 3)
    return rows


def _row(name: str, lon: float, speed: float, luminary: bool, force_retro: bool = False) -> dict[str, Any]:
    lon = astro.norm360(lon)
    sign = astro.sign_of(lon)
    nak, pada = astro.nakshatra_of(lon)
    return {
        "name": name, "longitude": round(lon, 6), "sign": astro.SIGNS[sign], "sign_en": astro.SIGNS_EN[sign],
        "sign_hi": data.RASHI_HI[sign], "degrees_in_sign": round(lon - sign * 30.0, 6),
        "nakshatra": data.NAKSHATRA[nak], "pada": pada, "nakshatra_lord": data.NAKSHATRA_LORD[nak],
        "speed_deg_per_day": round(speed, 5),
        "retrograde": True if force_retro else (speed < 0 and not luminary),
    }
