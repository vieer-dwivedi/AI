"""Astronomy layer: Swiss Ephemeris positions, ascendant, divisional charts, kakshya, crossing searches, Vimshottari.

Sidereal positions via pyswisseph (Moshier fallback is automatic when ephemeris files are absent; both are far more
precise than anything Ashtakavarga needs). All tool-facing times are LOCAL wall-clock times of the chart's timezone.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

import swisseph as swe

import av_data as D
from av_core import AshtakavargaError
from state import ChartState

_BODIES = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER,
           "Venus": swe.VENUS, "Saturn": swe.SATURN}

AYANAMSAS = {
    "LAHIRI": "SIDM_LAHIRI", "CHITRAPAKSHA": "SIDM_LAHIRI", "RAMAN": "SIDM_RAMAN", "KRISHNAMURTI": "SIDM_KRISHNAMURTI",
    "KP": "SIDM_KRISHNAMURTI", "FAGAN_BRADLEY": "SIDM_FAGAN_BRADLEY", "FAGAN": "SIDM_FAGAN_BRADLEY",
    "YUKTESHWAR": "SIDM_YUKTESHWAR", "TRUE_CITRA": "SIDM_TRUE_CITRA", "TRUE_REVATI": "SIDM_TRUE_REVATI",
    "TRUE_PUSHYA": "SIDM_TRUE_PUSHYA", "JN_BHASIN": "SIDM_JN_BHASIN", "SURYASIDDHANTA": "SIDM_SURYASIDDHANTA",
    "ARYABHATA": "SIDM_ARYABHATA", "USHASHASHI": "SIDM_USHASHASHI", "DELUCE": "SIDM_DELUCE", "DJWHAL_KHUL": "SIDM_DJWHAL_KHUL",
}

SUPPORTED_VARGAS = {
    1: "Rasi (D1)", 2: "Hora (D2, Parashari: Sun/Moon horas)", 3: "Drekkana (D3)", 4: "Chaturthamsa (D4)",
    7: "Saptamsa (D7)", 9: "Navamsa (D9)", 10: "Dasamsa (D10)", 12: "Dwadasamsa (D12)", 16: "Shodasamsa (D16)",
    20: "Vimsamsa (D20)", 24: "Chaturvimsamsa (D24)", 27: "Saptavimsamsa/Bhamsa (D27)", 30: "Trimsamsa (D30)",
    40: "Khavedamsa (D40)", 45: "Akshavedamsa (D45)", 60: "Shashtiamsa (D60)",
}


def _sid_flag(ayanamsa: str) -> int:
    name = AYANAMSAS.get(ayanamsa)
    if name is None or not hasattr(swe, name):
        raise AshtakavargaError(f"unknown ayanamsa '{ayanamsa}'. Supported: {', '.join(sorted(AYANAMSAS))}")
    swe.set_sid_mode(getattr(swe, name), 0, 0)
    return swe.FLG_SIDEREAL


def julian_day_ut(local: datetime, utc_offset_hours: float) -> float:
    ut = local - timedelta(hours=utc_offset_hours)
    return swe.julday(ut.year, ut.month, ut.day, ut.hour + ut.minute / 60 + ut.second / 3600)


def jd_to_local(jd: float, utc_offset_hours: float) -> datetime:
    y, m, d, h = swe.revjul(jd)
    base = datetime(y, m, d) + timedelta(hours=h)
    return (base + timedelta(hours=utc_offset_hours)).replace(microsecond=0)


def sidereal_longitude(jd: float, body: str, ayanamsa: str = "LAHIRI", node_type: str = "mean") -> tuple[float, float]:
    """(longitude 0-360, speed deg/day) of a body. Rahu/Ketu supported ('Rahu','Ketu')."""
    flag = _sid_flag(ayanamsa) | swe.FLG_SPEED
    if body in _BODIES:
        xx, _ = swe.calc_ut(jd, _BODIES[body], flag)
        return xx[0] % 360.0, xx[3]
    if body in ("Rahu", "Ketu"):
        xx, _ = swe.calc_ut(jd, swe.MEAN_NODE if node_type == "mean" else swe.TRUE_NODE, flag)
        lon = xx[0] % 360.0
        return (lon if body == "Rahu" else (lon + 180.0) % 360.0), xx[3]
    raise AshtakavargaError(f"unknown body {body}")


def sidereal_positions(jd: float, ayanamsa: str = "LAHIRI", node_type: str = "mean") -> dict[str, dict[str, float]]:
    out = {}
    for b in D.PLANETS + ["Rahu", "Ketu"]:
        lon, sp = sidereal_longitude(jd, b, ayanamsa, node_type)
        out[b] = {"longitude": lon, "speed": sp, "retrograde": sp < 0 and b not in ("Sun", "Moon")}
    return out


def ascendant_longitude(jd: float, lat: float, lon: float, ayanamsa: str = "LAHIRI") -> float:
    flag = _sid_flag(ayanamsa)
    _, ascmc = swe.houses_ex(jd, lat, lon, b"W", flag)
    return ascmc[0] % 360.0


def sign_of(lon: float) -> int:
    return int(lon // 30) % 12


def deg_in_sign(lon: float) -> float:
    return lon % 30.0


def dms(deg: float) -> str:
    d = int(deg)
    m_f = (deg - d) * 60
    m = int(m_f)
    s = int(round((m_f - m) * 60))
    if s == 60:
        s, m = 0, m + 1
    if m == 60:
        m, d = 0, d + 1
    return f"{d}°{m:02d}'{s:02d}\""


def nakshatra_of(lon: float) -> dict[str, Any]:
    span = 360.0 / 27
    idx = int(lon // span) % 27
    within = lon - idx * span
    return {"index": idx + 1, "name": D.NAKSHATRAS[idx], "pada": int(within // (span / 4)) + 1,
            "lord": D.VIM_ORDER[idx % 9]}


# ------------------------------------------------------------------------------------------------- vargas
def varga_sign(lon: float, n: int) -> int:
    """Sign (0-11) occupied in divisional chart Dn (Parashari methods)."""
    s = sign_of(lon)
    deg = deg_in_sign(lon)
    odd = s % 2 == 0  # Aries (0) is an odd sign
    mod = s % 3  # 0 movable, 1 fixed, 2 dual
    elem = s % 4  # 0 fire, 1 earth, 2 air, 3 water

    def part(k: int) -> int:
        return min(int(deg / (30.0 / k)), k - 1)

    if n == 1:
        return s
    if n == 2:
        first = deg < 15
        return (4 if first else 3) if odd else (3 if first else 4)
    if n == 3:
        return (s + [0, 4, 8][part(3)]) % 12
    if n == 4:
        return (s + [0, 3, 6, 9][part(4)]) % 12
    if n == 7:
        return ((s if odd else s + 6) + part(7)) % 12
    if n == 9:
        return ((s, s + 8, s + 4)[mod] + part(9)) % 12
    if n == 10:
        return ((s if odd else s + 8) + part(10)) % 12
    if n == 12:
        return (s + part(12)) % 12
    if n == 16:
        return ((0, 4, 8)[mod] + part(16)) % 12
    if n == 20:
        return ((0, 8, 4)[mod] + part(20)) % 12
    if n == 24:
        return ((4 if odd else 3) + part(24)) % 12
    if n == 27:
        return ((0, 3, 6, 9)[elem] + part(27)) % 12
    if n == 30:
        if odd:
            for lim, sg in ((5, 0), (10, 10), (18, 8), (25, 2), (30, 6)):
                if deg < lim:
                    return sg
        else:
            for lim, sg in ((5, 1), (12, 5), (20, 11), (25, 9), (30, 7)):
                if deg < lim:
                    return sg
        return s
    if n == 40:
        return ((0 if odd else 6) + part(40)) % 12
    if n == 45:
        return ((0, 4, 8)[mod] + part(45)) % 12
    if n == 60:
        return (s + part(60)) % 12
    raise AshtakavargaError(f"divisional chart D{n} is not supported. Supported: {sorted(SUPPORTED_VARGAS)}")


# ------------------------------------------------------------------------------------------------- natal chart
def natal(state: ChartState) -> dict[str, Any]:
    """Resolve a ChartState to the sign-chart used for Ashtakavarga.

    Returns {"signs": {body: idx} (varga-transformed if requested), "rasi_signs": {...}, "longitudes": {...}|None,
             "jd": float|None, "mode": "manual"|"birth", "utc_offset": float|None, "positions": {...}|None}
    """
    if state.is_manual:
        signs = state.manual_signs
        if state.options.divisional_chart_factor != 1:
            raise AshtakavargaError("divisional_chart_factor needs birth data (degrees); with `placements` give the "
                                    "divisional chart's own signs and leave divisional_chart_factor = 1")
        return {"signs": dict(signs), "rasi_signs": dict(signs), "longitudes": None, "jd": None, "mode": "manual",
                "utc_offset": None, "positions": None}
    local = state.local_birth_datetime()
    off = state.utc_offset_at(local)
    jd = julian_day_ut(local, off)
    ay, nt = state.options.ayanamsa, state.options.node_type
    pos = sidereal_positions(jd, ay, nt)
    asc = ascendant_longitude(jd, state.latitude, state.longitude, ay)  # type: ignore[arg-type]
    lons = {b: pos[b]["longitude"] for b in pos}
    lons["Lagna"] = asc
    n = state.options.divisional_chart_factor
    rasi = {b: sign_of(l) for b, l in lons.items()}
    signs = {b: varga_sign(l, n) for b, l in lons.items()}
    return {"signs": signs, "rasi_signs": rasi, "longitudes": lons, "jd": jd, "mode": "birth", "utc_offset": off,
            "positions": pos}


def core_chart(nat: dict[str, Any]) -> dict[str, int]:
    """The 8-entry sign chart (plus nodes if present) fed to av_core."""
    return dict(nat["signs"])


# ------------------------------------------------------------------------------------------------- kakshya
def kakshya_of(lon: float) -> dict[str, Any]:
    d = deg_in_sign(lon)
    idx = min(int(d // D.KAKSHYA_SIZE), 7)
    start = idx * D.KAKSHYA_SIZE
    return {"number": idx + 1, "lord": D.KAKSHYA_LORDS[idx], "start_deg": start, "end_deg": start + D.KAKSHYA_SIZE,
            "range": f"{dms(start)} - {dms(start + D.KAKSHYA_SIZE)}"}


def kakshya_table() -> list[dict[str, Any]]:
    return [{"number": i + 1, "lord": D.KAKSHYA_LORDS[i], "from_deg": i * D.KAKSHYA_SIZE,
             "to_deg": (i + 1) * D.KAKSHYA_SIZE, "range": f"{dms(i * D.KAKSHYA_SIZE)} - {dms((i + 1) * D.KAKSHYA_SIZE)}"}
            for i in range(8)]


# ------------------------------------------------------------------------------------------------- crossings
def find_crossings(planet: str, jd0: float, jd1: float, size: float, ayanamsa: str = "LAHIRI", node_type: str = "mean",
                   max_events: int = 1000) -> list[dict[str, Any]]:
    """Every time `planet`'s sidereal longitude crosses a multiple of `size` degrees between jd0 and jd1 (UT).

    Handles retrograde re-entries. Returns [{jd, direction (+1/-1), from_index, to_index, longitude}]."""
    if jd1 <= jd0:
        raise AshtakavargaError("end must be after start")
    n_cells = int(round(360.0 / size))
    dt = max(0.02, min(5.0, size / (2.2 * D.MAX_SPEED[planet])))
    if (jd1 - jd0) / dt > 400000:
        raise AshtakavargaError("range too long for this planet/step; shorten the date range")

    def idx(jd: float) -> int:
        return int(sidereal_longitude(jd, planet, ayanamsa, node_type)[0] // size) % n_cells

    events: list[dict[str, Any]] = []
    t_prev, i_prev = jd0, idx(jd0)
    t = jd0
    while t < jd1:
        t = min(t + dt, jd1)
        i_now = idx(t)
        if i_now != i_prev:
            lo, hi = t_prev, t
            for _ in range(40):
                mid = (lo + hi) / 2
                if idx(mid) == i_prev:
                    lo = mid
                else:
                    hi = mid
            tc = hi
            direction = 1 if (i_now - i_prev) % n_cells == 1 else -1
            events.append({"jd": tc, "direction": direction, "from_index": i_prev, "to_index": i_now,
                           "longitude": sidereal_longitude(tc, planet, ayanamsa, node_type)[0]})
            if len(events) >= max_events:
                break
        t_prev, i_prev = t, i_now
    return events


# ------------------------------------------------------------------------------------------------- Vimshottari
def vimshottari(moon_lon: float, birth_jd: float, depth: int = 3, year_days: float = 365.25) -> list[dict[str, Any]]:
    """Full Vimshottari tree (Mahadasha -> Antardasha -> Pratyantar) from birth; `year_days` defaults to 365.25.

    depth 1 = MD only, 2 = MD+AD, 3 = MD+AD+PD. Each node: lord, start_jd, end_jd, level, children."""
    span = 360.0 / 27
    nk = int(moon_lon // span) % 27
    lord = D.VIM_ORDER[nk % 9]
    frac_elapsed = (moon_lon - nk * span) / span
    first_len = D.VIM_YEARS[lord] * year_days
    start = birth_jd - frac_elapsed * first_len
    li = D.VIM_ORDER.index(lord)

    def build(lord_idx: int, s: float, total: float, level: int) -> list[dict[str, Any]]:
        nodes, cur = [], s
        for k in range(9):
            lname = D.VIM_ORDER[(lord_idx + k) % 9]
            ln = total * D.VIM_YEARS[lname] / 120.0
            node = {"lord": lname, "level": level, "start_jd": cur, "end_jd": cur + ln, "children": []}
            nodes.append(node)
            cur += ln
        return nodes

    mds = []
    cur = start
    for k in range(9):
        lname = D.VIM_ORDER[(li + k) % 9]
        ln = D.VIM_YEARS[lname] * year_days
        md = {"lord": lname, "level": 1, "start_jd": cur, "end_jd": cur + ln, "children": []}
        if depth >= 2:
            md["children"] = build((li + k) % 9, cur, ln, 2)
            if depth >= 3:
                for ad in md["children"]:
                    ad["children"] = build(D.VIM_ORDER.index(ad["lord"]), ad["start_jd"], ad["end_jd"] - ad["start_jd"], 3)
        mds.append(md)
        cur += ln
    return mds


def dasha_at(tree: list[dict[str, Any]], jd: float) -> list[dict[str, Any]]:
    """The chain [MD, AD, PD] active at jd (shallower if the tree is shallower). Empty if outside the 120-year span."""
    chain: list[dict[str, Any]] = []
    nodes = tree
    while nodes:
        hit = next((n for n in nodes if n["start_jd"] <= jd < n["end_jd"]), None)
        if hit is None:
            break
        chain.append(hit)
        nodes = hit["children"]
    return chain
