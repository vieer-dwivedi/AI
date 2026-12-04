"""Upagrahas: Gulika and Mandi (Saturn's portion of the day/night) and the five Sun-based upagrahas, with their varga positions."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import chart as CH
import varga_core as C
import varga_tables as T
from chart import Chart, ChartError, dms

WEEKDAY_LORDS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"]
PARTS = ("begin", "middle", "end")
SUN_UPAGRAHAS = ["Dhuma", "Vyatipata", "Parivesha", "Indrachapa", "Upaketu"]


def solar_upagrahas(sun_longitude: float) -> Dict[str, float]:
    """Classical Sun-based upagrahas (sidereal): Dhuma = Sun + 133°20'; Vyatipata = 360 - Dhuma; Parivesha = Vyatipata + 180;
    Indrachapa = 360 - Parivesha; Upaketu = Indrachapa + 16°40'."""
    dhuma = (sun_longitude + 133 + 20 / 60) % 360
    vyatipata = (360 - dhuma) % 360
    parivesha = (vyatipata + 180) % 360
    indrachapa = (360 - parivesha) % 360
    upaketu = (indrachapa + 16 + 40 / 60) % 360
    return {"Dhuma": dhuma, "Vyatipata": vyatipata, "Parivesha": parivesha, "Indrachapa": indrachapa, "Upaketu": upaketu}


def _event(swe, jd_from: float, lat: float, lon: float, kind: str, hindu: bool) -> float:
    flag = (swe.CALC_RISE if kind == "rise" else swe.CALC_SET) | (swe.BIT_HINDU_RISING if hindu else 0)
    res = swe.rise_trans(jd_from, swe.SUN, flag, (lon, lat, 0.0), 0.0, 0.0, swe.FLG_SWIEPH)
    if res[0] != 0:
        raise ChartError("The Sun does not rise or set on this date at this latitude (polar day/night); Gulika/Mandi cannot be computed.")
    return res[1][0]


def _asc(swe, jd: float, lat: float, lon: float) -> float:
    _, ascmc = swe.houses_ex(jd, lat, lon, b"W", swe.FLG_SIDEREAL)
    return ascmc[0] % 360.0


def gulika_mandi(chart: Chart, gulika_part: str = "begin", mandi_part: str = "middle", sunrise_convention: str = "hindu") -> Dict[str, Any]:
    if chart.source != "ephemeris" or chart.latitude is None:
        raise ChartError("Gulika/Mandi need birth date, time and place (they are not available with manual_longitudes).")
    for nm, v in (("gulika_part", gulika_part), ("mandi_part", mandi_part)):
        if v not in PARTS:
            raise C.VargaError(f"{nm} must be one of {PARTS}")
    if sunrise_convention not in ("hindu", "standard"):
        raise C.VargaError("sunrise_convention must be 'hindu' (disc centre, no refraction; default) or 'standard' (upper limb with refraction)")
    hindu = sunrise_convention == "hindu"
    swe = CH._swe()
    lat, lon, off = chart.latitude, chart.longitude, chart.utc_offset
    y, m, d = map(int, chart.local_date.split("-"))
    with CH._LOCK:
        swe.set_sid_mode(getattr(swe, CH.AYANAMSAS[chart.ayanamsa]))
        jd_mid = swe.julday(y, m, d, 0.0) - off / 24.0           # local midnight as UT
        sr = _event(swe, jd_mid, lat, lon, "rise", hindu)
        ss = _event(swe, sr, lat, lon, "set", hindu)
        civil_wd = (datetime(y, m, d).weekday() + 1) % 7         # Sunday = 0
        jd = chart.jd_ut
        if jd < sr:                                              # before sunrise: still the previous Vedic day, night portion
            sr_prev = _event(swe, jd_mid - 1.0, lat, lon, "rise", hindu)
            ss_prev = _event(swe, sr_prev, lat, lon, "set", hindu)
            start, end, weekday, is_day = ss_prev, sr, (civil_wd - 1) % 7, False
        elif jd >= ss:                                           # after sunset: night until next sunrise
            start, end, weekday, is_day = ss, _event(swe, ss, lat, lon, "rise", hindu), civil_wd, False
        else:
            start, end, weekday, is_day = sr, ss, civil_wd, True
        first = weekday if is_day else (weekday + 4) % 7         # night: counted from the 5th weekday lord
        k = (6 - first) % 7                                      # index of Saturn's portion (0-based)
        one = (end - start) / 8.0
        p_start = start + k * one

        def at(part: str) -> float:
            return p_start + {"begin": 0.0, "middle": 0.5, "end": 1.0}[part] * one

        def when(j: float) -> str:
            yy, mm, dd, hh = swe.revjul(j + off / 24.0)
            return f"{yy:04d}-{mm:02d}-{dd:02d} {int(hh):02d}:{int((hh % 1) * 60):02d}:{int(((hh * 60) % 1) * 60):02d} local"

        g_jd, m_jd = at(gulika_part), at(mandi_part)
        g_lon, m_lon = _asc(swe, g_jd, lat, lon), _asc(swe, m_jd, lat, lon)
    portions = [{"portion": i + 1, "lord": WEEKDAY_LORDS[(first + i) % 7] if i < 7 else None} for i in range(8)]
    return {
        "vedic_weekday": WEEKDAY_LORDS[weekday] + "day", "birth_in": "day" if is_day else "night", "sunrise_convention": sunrise_convention,
        "span_start": when(start), "span_end": when(end), "portion_length_minutes": round(one * 1440, 3), "portions": portions,
        "saturn_portion": k + 1, "saturn_portion_start": when(p_start), "saturn_portion_end": when(p_start + one),
        "Gulika": {"longitude": round(g_lon, 6), "position": dms(g_lon), "taken_at": gulika_part, "time": when(g_jd)},
        "Mandi": {"longitude": round(m_lon, 6), "position": dms(m_lon), "taken_at": mandi_part, "time": when(m_jd)},
        "rule": ("BPHS: the day (sunrise-sunset) or night (sunset-next sunrise) is split into eight parts ruled in weekday order from the weekday "
                 "lord (night: from the 5th lord); Saturn's part is Gulika/Mandi and the Lagna rising at it is the longitude. Defaults follow "
                 "Jagannatha Hora: Gulika at the beginning, Mandi at the middle of Saturn's part. Other schools put either at the end, or treat them as one point."),
    }


def upagraha_positions(chart: Chart, gulika_part: str = "begin", mandi_part: str = "middle", sunrise_convention: str = "hindu",
                       include_solar: bool = True) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if chart.source == "ephemeris":
        gm = gulika_mandi(chart, gulika_part, mandi_part, sunrise_convention)
        out["Gulika"], out["Mandi"] = gm["Gulika"]["longitude"], gm["Mandi"]["longitude"]
    if include_solar:
        out.update(solar_upagrahas(chart.lon["Sun"]))
    if not out:
        raise ChartError("Nothing to compute: Gulika/Mandi need birth data and the solar upagrahas were switched off.")
    return out


def upagraha_vargas(chart: Chart, vargas: Optional[List[int]] = None, method: str = "parashara", **kw) -> Dict[str, Any]:
    vargas = vargas or T.CORE_VARGAS
    pos = upagraha_positions(chart, **kw)
    rows = {}
    for name, lon in pos.items():
        row = {"natal": dms(lon)}
        for n in vargas:
            dv = C.divide(lon, n, method)
            row[f"D{n}"] = T.SIGNS[dv.sign]
        rows[name] = row
    return {"method": method, "vargas": [f"D{n}" for n in vargas], "upagrahas": rows}
