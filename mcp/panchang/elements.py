"""The five limbs (pancha-anga) with exact start/end times, plus moon/sun sign spans.

Every function works in JD (UT). Rendering to local ISO strings happens in `render.py`.
Segments are plain dicts with `*_jd` keys.
"""

from __future__ import annotations

from typing import Any, Optional

import astro
import data
from astro import Ephem, NAK_SPAN, find_crossing, norm360

# search step in days for each angle kind (must keep the angle moving < 180 degrees per step; smaller is safer
# for very short elements)
_STEP = {"tithi": 0.1, "karana": 0.05, "nakshatra": 0.1, "yoga": 0.15, "pada": 0.05, "moon_sign": 0.2, "sun_sign": 1.0}
_COUNT = {"tithi": 30, "karana": 60, "nakshatra": 27, "yoga": 27, "pada": 108, "moon_sign": 12, "sun_sign": 12}


def span(E: Ephem, kind: str, jd: float) -> tuple[int, float, float]:
    """(0-based index in the full cycle, start JD, end JD) of the division that holds at `jd`."""
    fn, width = E.angle_fn(kind)
    n = _COUNT[kind]
    a = fn(jd)
    idx = min(int(a // width), n - 1)
    step = _STEP[kind]
    end = find_crossing(fn, ((idx + 1) * width) % 360.0, jd, +1, step)
    start = find_crossing(fn, (idx * width) % 360.0, jd, -1, step)
    return idx, start, end


def timeline(E: Ephem, kind: str, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    """All divisions that overlap [jd_a, jd_b]: [{'index', 'start_jd', 'end_jd'}, ...] (first/last are not clipped)."""
    idx, start, end = span(E, kind, jd_a)
    n = _COUNT[kind]
    fn, width = E.angle_fn(kind)
    step = _STEP[kind]
    out = [{"index": idx, "start_jd": start, "end_jd": end}]
    while end < jd_b:
        idx = (idx + 1) % n
        nxt = find_crossing(fn, ((idx + 1) * width) % 360.0, end + 1e-7, +1, step)
        out.append({"index": idx, "start_jd": end, "end_jd": nxt})
        end = nxt
    return out


# ------------------------------------------------------------------------------------------------
# describers (index -> dict with names/qualities)
# ------------------------------------------------------------------------------------------------
def describe_tithi(idx: int) -> dict[str, Any]:
    n = idx + 1
    paksha = "Shukla" if n <= 15 else "Krishna"
    pn = n if n <= 15 else n - 15
    return {
        "number": n,
        "name": data.tithi_name(n),
        "name_hi": data.tithi_name_hi(n),
        "paksha": paksha,
        "paksha_tithi": pn,
        "nature": data.tithi_nature(n),
        "deity": data.tithi_deity(n),
    }


def describe_nakshatra(idx: int, pada: Optional[int] = None) -> dict[str, Any]:
    d = {
        "number": idx + 1,
        "name": data.NAKSHATRA[idx],
        "name_hi": data.NAKSHATRA_HI[idx],
        "lord": data.NAKSHATRA_LORD[idx],
        "deity": data.NAKSHATRA_DEITY[idx],
        "gana": data.NAKSHATRA_GANA[idx],
        "nature": data.NAKSHATRA_NATURE_OF[idx],
        "gandmool": idx in data.GANDMOOL,
    }
    if pada is not None:
        d["pada"] = pada
    return d


def describe_yoga(idx: int) -> dict[str, Any]:
    return {
        "number": idx + 1,
        "name": data.YOGA[idx],
        "name_hi": data.YOGA_HI[idx],
        "auspicious": idx not in data.YOGA_INAUSPICIOUS,
        "deity": data.YOGA_LORD[idx],
    }


def describe_karana(idx: int) -> dict[str, Any]:
    k = idx + 1
    return {
        "number": k,
        "name": data.karana_name(k),
        "name_hi": data.karana_name_hi(k),
        "vishti_bhadra": data.karana_is_vishti(k),
        "fixed": k == 1 or k >= 58,
    }


DESCRIBE = {
    "tithi": describe_tithi,
    "nakshatra": describe_nakshatra,
    "yoga": describe_yoga,
    "karana": describe_karana,
}


def segments(E: Ephem, kind: str, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    """Described segments overlapping [jd_a, jd_b]. For nakshatras each segment carries its pada timeline."""
    out = []
    for seg in timeline(E, kind, jd_a, jd_b):
        d = dict(DESCRIBE[kind](seg["index"]))
        d["start_jd"] = seg["start_jd"]
        d["end_jd"] = seg["end_jd"]
        if kind == "nakshatra":
            d["padas"] = _pada_spans(E, seg["index"], seg["start_jd"], seg["end_jd"])
        out.append(d)
    return out


def _pada_spans(E: Ephem, nak_idx: int, start: float, end: float) -> list[dict[str, Any]]:
    """The four pada boundaries inside one nakshatra segment."""
    fn, width = E.angle_fn("pada")
    rows = []
    cur = start
    for p in range(4):
        gidx = nak_idx * 4 + p
        if p == 3:
            nxt = end
        else:
            nxt = find_crossing(fn, ((gidx + 1) * width) % 360.0, cur + 1e-7, +1, _STEP["pada"])
        rows.append({"pada": p + 1, "start_jd": cur, "end_jd": nxt})
        cur = nxt
    return rows


# ------------------------------------------------------------------------------------------------
# instant values
# ------------------------------------------------------------------------------------------------
def moment_limbs(E: Ephem, jd: float) -> dict[str, Any]:
    """The five limbs at one instant, each with the exact start and end of the running division."""
    out: dict[str, Any] = {}
    for kind in ("tithi", "nakshatra", "yoga", "karana"):
        idx, s, e = span(E, kind, jd)
        d = dict(DESCRIBE[kind](idx))
        d["start_jd"], d["end_jd"] = s, e
        if kind == "nakshatra":
            lon = E.moon(jd)
            n, pada = astro.nakshatra_of(lon)
            d["pada"] = pada
            d["moon_longitude"] = round(lon, 6)
            d["degrees_into_nakshatra"] = round(lon - n * NAK_SPAN, 6)
            d["fraction_elapsed"] = round((jd - s) / (e - s), 6)
        else:
            d["fraction_elapsed"] = round((jd - s) / (e - s), 6)
        out[kind] = d
    return out


def moon_sign_span(E: Ephem, jd: float) -> dict[str, Any]:
    idx, s, e = span(E, "moon_sign", jd)
    return {"index": idx, "name": astro.SIGNS[idx], "name_en": astro.SIGNS_EN[idx], "name_hi": data.RASHI_HI[idx],
            "lord": data.SIGN_LORD[idx], "start_jd": s, "end_jd": e}


def moon_sign_timeline(E: Ephem, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    out = []
    for seg in timeline(E, "moon_sign", jd_a, jd_b):
        i = seg["index"]
        out.append({"index": i, "name": astro.SIGNS[i], "name_en": astro.SIGNS_EN[i], "name_hi": data.RASHI_HI[i],
                    "lord": data.SIGN_LORD[i], "start_jd": seg["start_jd"], "end_jd": seg["end_jd"]})
    return out


def element_at_sunrise(E: Ephem, kind: str, sunrise_jd: float) -> int:
    """Index of the division that holds at sunrise."""
    fn, width = E.angle_fn(kind)
    return min(int(fn(sunrise_jd) // width), _COUNT[kind] - 1)


def tithi_status_in_day(E: Ephem, sunrise_jd: float, next_sunrise_jd: float) -> dict[str, Any]:
    """Which tithis touch the Panchang day, which one holds at sunrise, and any kshaya/vriddhi.

    kshaya  : a tithi that starts after this sunrise and ends before the next one (never at sunrise).
    vriddhi : the tithi at sunrise also holds at the next sunrise.
    """
    segs = timeline(E, "tithi", sunrise_jd, next_sunrise_jd)
    at_sr = segs[0]["index"]
    at_next = element_at_sunrise(E, "tithi", next_sunrise_jd)
    inside = [s["index"] for s in segs]
    kshaya = [i for i in inside[1:] if i not in (at_sr, at_next)]
    return {
        "indices": inside,
        "at_sunrise": at_sr,
        "kshaya_indices": kshaya,
        "vriddhi": at_sr == at_next,
    }
