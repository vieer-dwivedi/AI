"""Solar and lunar eclipses (Surya / Chandra Grahan) with local visibility, contacts, Sutak and Panchang context."""

from __future__ import annotations

from typing import Any, Optional

import swisseph as swe

import astro
import data
from astro import Ephem
from state import Location

_FL = swe.FLG_SWIEPH
_ECL_VISIBLE = 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384  # any visible phase bit


def _kind_solar(flag: int) -> str:
    if flag & 32:
        return "Hybrid (annular-total)"
    if flag & 4:
        return "Total"
    if flag & 8:
        return "Annular"
    return "Partial"


def _kind_lunar(flag: int) -> str:
    if flag & 4:
        return "Total"
    if flag & 16:
        return "Partial"
    return "Penumbral"


def _context(E: Ephem, jd: float) -> dict[str, Any]:
    n, p = astro.nakshatra_of(E.moon(jd))
    sign = astro.sign_of(E.moon(jd))
    return {"moon_nakshatra": data.NAKSHATRA[n], "pada": p, "moon_sign": astro.SIGNS[sign], "sun_sign": astro.SIGNS[astro.sign_of(E.sun(jd))]}


def eclipses(E: Ephem, loc: Location, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    geopos = (float(loc.longitude), float(loc.latitude), float(loc.elevation_m))
    out: list[dict[str, Any]] = []

    t = jd_a
    for _ in range(40):
        flag, tret = swe.sol_eclipse_when_glob(t, _FL, 0, False)
        mx = tret[0]
        if mx > jd_b:
            break
        row: dict[str, Any] = {"body": "Surya Grahan (solar eclipse)", "type": _kind_solar(flag),
                               "maximum_jd": mx, "global_begin_jd": tret[2] if tret[2] else None, "global_end_jd": tret[3] if tret[3] else None,
                               **_context(E, mx), "visible_here": False}
        try:
            f2, t2, attr = swe.sol_eclipse_when_loc(mx - 2.0, geopos, _FL, False)
            if abs(t2[0] - mx) < 1.0 and (f2 & 128):
                alt = attr[5]
                visible = True
                row["visible_here"] = visible
                if visible:
                    row["local"] = {
                        "begin_jd": t2[1] or None, "maximum_jd": t2[0], "end_jd": t2[4] or None,
                        "magnitude": round(attr[0], 4), "obscuration_pct": round(attr[2] * 100.0, 2),
                        "sun_altitude_at_max_deg": round(alt, 2),
                    }
                    if visible and t2[1]:
                        row["sutak_begins_jd"] = t2[1] - 12.0 / 24.0
                        row["sutak_note"] = "Sutak (12 hours before first contact) applies where the eclipse is visible."
        except Exception:
            pass
        out.append(row)
        t = mx + 20.0

    t = jd_a
    for _ in range(40):
        flag, tret = swe.lun_eclipse_when(t, _FL, 0, False)
        mx = tret[0]
        if mx > jd_b:
            break
        kind = _kind_lunar(flag)
        row = {"body": "Chandra Grahan (lunar eclipse)", "type": kind, "maximum_jd": mx,
               "partial_begin_jd": tret[2] or None, "partial_end_jd": tret[3] or None,
               "total_begin_jd": tret[4] or None, "total_end_jd": tret[5] or None,
               "penumbral_begin_jd": tret[6] or None, "penumbral_end_jd": tret[7] or None,
               **_context(E, mx), "visible_here": False,
               "religiously_observed": kind != "Penumbral"}
        try:
            f2, t2, attr = swe.lun_eclipse_when_loc(mx - 2.0, geopos, _FL, False)
            if abs(t2[0] - mx) < 1.0 and (f2 & 128):
                alt = attr[5]
                row["visible_here"] = True
                row["maximum_visible_here"] = bool(f2 & 256)
                row["local"] = {"moon_altitude_at_reported_time_deg": round(alt, 2), "umbral_magnitude": round(attr[0], 4),
                                "penumbral_magnitude": round(attr[1], 4),
                                "note": None if (f2 & 256) else "The Moon rises or sets during the eclipse: only part of it is visible here."}
                if kind != "Penumbral" and row["partial_begin_jd"]:
                    row["sutak_begins_jd"] = row["partial_begin_jd"] - 9.0 / 24.0
                    row["sutak_note"] = "Sutak starts 9 hours before the partial/total phase begins and applies where the eclipse is visible."
        except Exception:
            pass
        out.append(row)
        t = mx + 20.0

    out.sort(key=lambda r: r["maximum_jd"])
    return out
