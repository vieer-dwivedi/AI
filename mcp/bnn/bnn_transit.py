"""BNN transit engine: real ephemeris windows and the chart-only Nadi age estimate.

Transit planets named by the Nadi texts: Jupiter, Saturn, Rahu, Ketu (Mars "to some extent").
A window is the time in which a stated sign relation is true (same sign, trine, 7th, ...), computed from the Swiss
Ephemeris. It is a fact about the sky, not a forecast. Retrograde re-entries give separate windows.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import swisseph as swe

import bnn_astro as A
import bnn_data as D
from bnn_chart import Chart

TRANSIT_PLANETS = ["Jupiter", "Saturn", "Rahu", "Ketu", "Mars"]
STEP_DAYS = {"Jupiter": 2.0, "Saturn": 3.0, "Rahu": 5.0, "Ketu": 5.0, "Mars": 1.0}
DAYS_PER_YEAR = 365.2425
MAX_SPAN_YEARS = 130


class Ctx:
    """Calculation context. Sets the sidereal mode every time it is used (swisseph keeps it globally)."""

    def __init__(self, ayanamsa: str, node: str):
        self.ayanamsa, self.node = ayanamsa, node
        self.mode, _ = A._mode(ayanamsa)
        self.flags = swe.FLG_SWIEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
        self.calls = 0

    def lon_speed(self, planet: str, jd: float):
        swe.set_sid_mode(self.mode)
        self.calls += 1
        if planet in D.NODES:
            lon, spd = A.node_lon_speed(jd, self.mode, self.node)
            sp = spd if spd != 0 else -0.053
            return (lon if planet == "Rahu" else (lon + 180.0) % 360.0), sp
        r, _ = swe.calc_ut(jd, A._PID[planet], self.flags)
        return r[0] % 360.0, r[3]

    def lon(self, planet: str, jd: float) -> float:
        return self.lon_speed(planet, jd)[0]

    def sign(self, planet: str, jd: float) -> int:
        return A.sign_of(self.lon(planet, jd))


def ctx_for(chart: Chart) -> Ctx:
    if chart.source != "birth":
        raise ValueError("real transit dates need birth data (date, time, time zone). For a manual chart use bnn_progression, "
                         "which gives the chart-only Nadi age estimate.")
    return Ctx(chart.meta["ayanamsa"], chart.meta["node"])


def birth_jd(chart: Chart) -> float:
    if chart.source != "birth" or "jd_ut" not in chart.meta:
        raise ValueError("real transit dates need birth data (date, time, time zone). For a manual chart use bnn_progression, "
                         "which gives the chart-only Nadi age estimate.")
    return chart.meta["jd_ut"]


def jd_date(jd: float) -> str:
    return A.jd_to_utc(jd).strftime("%Y-%m-%d")


def age_at(chart: Chart, jd: float) -> float:
    return (jd - birth_jd(chart)) / DAYS_PER_YEAR


def jd_at_age(chart: Chart, age: float) -> float:
    return birth_jd(chart) + age * DAYS_PER_YEAR


def parse_when(s: Optional[str], default: Optional[datetime] = None) -> datetime:
    if s is None:
        if default is None:
            return datetime.now(timezone.utc).replace(tzinfo=None, hour=12, minute=0, second=0, microsecond=0)
        return default
    return A.parse_local(s)


def resolve_range(chart: Chart, start=None, end=None, from_age=None, to_age=None, default_from=0.0, default_to=90.0):
    """Returns (jd0, jd1). start/end are dates (UTC-ish, day precision); from_age/to_age are years of age."""
    b = birth_jd(chart)
    if start is not None:
        j0 = A.jd_ut(A.parse_local(start))
    elif from_age is not None:
        j0 = b + float(from_age) * DAYS_PER_YEAR
    else:
        j0 = b + default_from * DAYS_PER_YEAR
    if end is not None:
        j1 = A.jd_ut(A.parse_local(end))
    elif to_age is not None:
        j1 = b + float(to_age) * DAYS_PER_YEAR
    else:
        j1 = b + default_to * DAYS_PER_YEAR
    if j1 <= j0:
        raise ValueError("the end of the range must be after its start")
    if (j1 - j0) / DAYS_PER_YEAR > MAX_SPAN_YEARS:
        raise ValueError("range too long (limit %d years)" % MAX_SPAN_YEARS)
    return j0, j1


# ------------------------------------------------------------------------------------------ sign segments
def sign_segments(ctx: Ctx, planet: str, jd0: float, jd1: float) -> list[dict]:
    """Consecutive stretches during which `planet` stays in one sign (refined to about 20 minutes)."""
    step = STEP_DAYS.get(planet, 1.0)
    segs = []
    t = jd0
    cur = ctx.sign(planet, t)
    seg_start = t
    while t < jd1:
        t2 = min(t + step, jd1)
        s2 = ctx.sign(planet, t2)
        if s2 != cur:
            lo, hi = t, t2
            for _ in range(13):
                mid = (lo + hi) / 2
                if ctx.sign(planet, mid) == cur:
                    lo = mid
                else:
                    hi = mid
            segs.append({"sign": cur, "start": seg_start, "end": hi})
            seg_start, cur = hi, s2
            t = hi
            continue
        t = t2
    segs.append({"sign": cur, "start": seg_start, "end": jd1})
    return segs


def seg_row(chart: Chart, ctx: Ctx, planet: str, sg: dict) -> dict:
    mid = (sg["start"] + sg["end"]) / 2
    return {"sign": D.SIGNS[sg["sign"]], "from": jd_date(sg["start"]), "to": jd_date(sg["end"]),
            "age_from": round(age_at(chart, sg["start"]), 2), "age_to": round(age_at(chart, sg["end"]), 2)}


def ingress_table(chart: Chart, planet: str, jd0: float, jd1: float) -> dict:
    ctx = ctx_for(chart)
    segs = sign_segments(ctx, planet, jd0, jd1)
    rows = []
    for i, sg in enumerate(segs):
        row = seg_row(chart, ctx, planet, sg)
        row["retrograde_re_entry"] = i > 0 and any(prev["sign"] == sg["sign"] for prev in segs[:i])
        rows.append(row)
    return {"planet": planet, "step_days": STEP_DAYS.get(planet, 1.0), "stretches": rows, "ephemeris_calls": ctx.calls}


def contact_windows(chart: Chart, transit_planet: str, natal_planet: str, positions: list[int], jd0: float, jd1: float,
                    ctx: Optional[Ctx] = None, segs: Optional[list] = None) -> list[dict]:
    """Windows in which `transit_planet` is in the n-th sign (n in positions) counted from the natal planet's sign."""
    ctx = ctx or ctx_for(chart)
    segs = segs if segs is not None else sign_segments(ctx, transit_planet, jd0, jd1)
    ns = chart.sign(natal_planet)
    out = []
    for sg in segs:
        n = D.pos_from(ns, sg["sign"])
        if n in positions:
            out.append({"start": sg["start"], "end": sg["end"], "position": n, "transit_sign": D.SIGNS[sg["sign"]]})
    # merge back-to-back windows with the same position (can happen at a step boundary)
    merged = []
    for w in out:
        if merged and abs(merged[-1]["end"] - w["start"]) < 1e-6 and merged[-1]["position"] == w["position"]:
            merged[-1]["end"] = w["end"]
        else:
            merged.append(dict(w))
    return merged


def window_row(chart: Chart, w: dict) -> dict:
    return {"from": jd_date(w["start"]), "to": jd_date(w["end"]), "age_from": round(age_at(chart, w["start"]), 2),
            "age_to": round(age_at(chart, w["end"]), 2), "position": w["position"],
            "class": D.POSITION_CLASS[w["position"]], "transit_sign": w["transit_sign"],
            "days": round(w["end"] - w["start"], 1)}


# ------------------------------------------------------------------------------------------ exact crossings
def exact_crossings(ctx: Ctx, planet: str, target_lon: float, jd0: float, jd1: float) -> list[dict]:
    step = STEP_DAYS.get(planet, 1.0) / 2
    out = []
    t = jd0
    prev = A.angle_diff(ctx.lon(planet, t), target_lon)
    while t < jd1:
        t2 = min(t + step, jd1)
        cur = A.angle_diff(ctx.lon(planet, t2), target_lon)
        if abs(prev) < 90 and abs(cur) < 90 and ((prev < 0 <= cur) or (prev > 0 >= cur)):
            lo, hi = t, t2
            flo = prev
            for _ in range(40):
                mid = (lo + hi) / 2
                fm = A.angle_diff(ctx.lon(planet, mid), target_lon)
                if (flo < 0) == (fm < 0):
                    lo, flo = mid, fm
                else:
                    hi = mid
            jd = (lo + hi) / 2
            _, sp = ctx.lon_speed(planet, jd)
            out.append({"jd": jd, "retrograde": sp < 0})
        prev, t = cur, t2
    return out


def crossing_row(chart: Chart, c: dict, label: str) -> dict:
    return {"date": jd_date(c["jd"]), "age": round(age_at(chart, c["jd"]), 2), "retrograde_pass": c["retrograde"], "point": label}


# ------------------------------------------------------------------------------------------ interval algebra
def intersect(a: list[dict], b: list[dict]) -> list[dict]:
    out = []
    for x in a:
        for y in b:
            s, e = max(x["start"], y["start"]), min(x["end"], y["end"])
            if e > s:
                out.append({"start": s, "end": e})
    return out


def sweep(items: list[dict]) -> list[dict]:
    """items: {start,end,label,weight}. Returns segments with the active labels and the summed weight."""
    cuts = sorted({i["start"] for i in items} | {i["end"] for i in items})
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        act = [i for i in items if i["start"] <= a and i["end"] >= b]
        if not act:
            continue
        labels = sorted({i["label"] for i in act})
        score = sum(i["weight"] for i in act)
        if segs and segs[-1]["labels"] == labels and abs(segs[-1]["end"] - a) < 1e-9:
            segs[-1]["end"] = b
        else:
            segs.append({"start": a, "end": b, "labels": labels, "score": score,
                         "items": [{"label": i["label"], "weight": i["weight"]} for i in act]})
    return segs


# ------------------------------------------------------------------------------------------ chart-only (Nadi age estimate)
def nadi_age_windows(chart: Chart, transit_planet: str, natal_planet: str, positions: list[int], max_age: float = 90.0,
                     assume_degree: float = 15.0) -> list[dict]:
    """Mean-motion estimate with no ephemeris: the planet starts in its natal sign at birth and advances one sign per
    mean sign-time (Jupiter ~0.99 y, Saturn ~2.45 y, nodes ~1.55 y backwards). Rough: real ingress dates can differ by a
    year or more because of retrogression and the unknown degree."""
    yps = D.YEARS_PER_SIGN[transit_planet]
    d = -1 if transit_planet in D.NODES else 1
    s0 = chart.sign(transit_planet)
    deg = chart.placements[transit_planet].deg
    used_deg = deg if deg is not None else assume_degree
    remaining = (30.0 - used_deg) / 30.0 if d > 0 else used_deg / 30.0
    rem = max(remaining * yps, 1e-6)
    ns = chart.sign(natal_planet)
    out = []
    j = 0
    while True:
        t0 = 0.0 if j == 0 else rem + (j - 1) * yps
        if t0 > max_age:
            break
        t1 = rem if j == 0 else t0 + yps
        sign = (s0 + d * j) % 12
        n = D.pos_from(ns, sign)
        if n in positions:
            if out and abs(out[-1]["age_to"] - t0) < 1e-9 and out[-1]["position"] == n:
                out[-1]["age_to"] = min(t1, max_age)
            else:
                out.append({"age_from": round(t0, 2), "age_to": round(min(t1, max_age), 2), "position": n,
                            "class": D.POSITION_CLASS[n], "transit_sign": D.SIGNS[sign], "round": j // 12 + 1})
        j += 1
    for w in out:
        w["age_to"] = round(w["age_to"], 2)
    return out


def progressed_sign(chart: Chart, planet: str, age: float, assume_degree: float = 15.0) -> int:
    yps = D.YEARS_PER_SIGN[planet]
    d = -1 if planet in D.NODES else 1
    s0 = chart.sign(planet)
    deg = chart.placements[planet].deg
    used = deg if deg is not None else assume_degree
    rem = max(((30.0 - used) / 30.0 if d > 0 else used / 30.0) * yps, 1e-6)
    if age < rem:
        return s0
    j = 1 + int((age - rem) // yps)
    return (s0 + d * j) % 12


# ------------------------------------------------------------------------------------------ retrograde episodes (S15)
RETRO_PLANETS = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn"]
RETRO_STEP = {"Mercury": 1.0, "Venus": 2.0, "Mars": 2.0, "Jupiter": 5.0, "Saturn": 5.0}


def _station(ctx: Ctx, planet: str, lo: float, hi: float) -> float:
    """Time at which the speed changes sign between lo and hi (bisection)."""
    s_lo = ctx.lon_speed(planet, lo)[1] < 0
    for _ in range(40):
        mid = (lo + hi) / 2
        if (ctx.lon_speed(planet, mid)[1] < 0) == s_lo:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def retro_episodes(ctx: Ctx, planet: str, jd0: float, jd1: float) -> list[dict]:
    """Retrograde stretches of `planet` between jd0 and jd1: station dates, longitudes, signs, and the arc covered (backward)."""
    if planet not in RETRO_PLANETS:
        raise ValueError("planet must be one of %s (Rahu and Ketu are always retrograde; Sun and Moon never)" % RETRO_PLANETS)
    step = RETRO_STEP[planet]
    eps = []
    t = jd0
    lon, sp = ctx.lon_speed(planet, t)
    cur = None
    if sp < 0:
        cur = {"start": jd0, "start_lon": lon, "began_before_range": True}
    prev_retro = sp < 0
    while t < jd1:
        t2 = min(t + step, jd1)
        lon2, sp2 = ctx.lon_speed(planet, t2)
        r2 = sp2 < 0
        if r2 != prev_retro:
            st = _station(ctx, planet, t, t2)
            slon = ctx.lon(planet, st)
            if r2:
                cur = {"start": st, "start_lon": slon, "began_before_range": False}
            elif cur is not None:
                cur.update({"end": st, "end_lon": slon, "ended_after_range": False})
                eps.append(cur)
                cur = None
        prev_retro, t = r2, t2
    if cur is not None:
        cur.update({"end": jd1, "end_lon": ctx.lon(planet, jd1), "ended_after_range": True})
        eps.append(cur)
    for e in eps:
        e["arc_deg"] = (e["start_lon"] - e["end_lon"]) % 360.0
        e["start_sign"], e["end_sign"] = A.sign_of(e["start_lon"]), A.sign_of(e["end_lon"])
        e["kind"] = "within one sign" if e["start_sign"] == e["end_sign"] else "crosses back into the previous sign"
    return eps


# ------------------------------------------------------------------------------------------ macro / micro progression (S15)
def macro_micro(chart: Chart, planet: str, age: float) -> dict:
    """S15 progression: the macro sign advances every cycle (Jupiter 12 y, Saturn 30 y, Rahu/Ketu 18 y backward); the micro sign restarts from the
    macro sign and advances one sign per 1 / 2.5 / 1.5 years."""
    if planet not in D.MACRO_MICRO:
        raise ValueError("macro_micro progression exists for Jupiter, Saturn, Rahu, Ketu")
    cyc, step = D.MACRO_MICRO[planet]
    d = -1 if planet in D.NODES else 1
    s0 = chart.sign(planet)
    mi = int(age // cyc)
    within = age - mi * cyc
    ni = int(within // step)
    macro = (s0 + d * mi) % 12
    micro = (macro + d * ni) % 12
    return {"macro_sign": macro, "micro_sign": micro, "macro_cycle_number": mi + 1, "years_into_cycle": round(within, 3),
            "degrees_per_year": round(D.DEGREES_PER_YEAR[planet], 4)}


# ------------------------------------------------------------------------------------------ Bhrigu Bindu
def bhrigu_bindu(chart: Chart) -> dict:
    """Midpoint of Rahu to Moon, measured forward from Rahu to the Moon (note S11). Needs longitudes."""
    chart.need("Moon", "Rahu")
    lm, lr = chart.lon("Moon"), chart.lon("Rahu")
    if lm is None or lr is None:
        raise ValueError("Bhrigu Bindu needs degrees (birth data, or manual positions with `degree` for Moon and Rahu)")
    arc = (lm - lr) % 360.0
    bb = (lr + arc / 2.0) % 360.0
    return {"longitude": bb, "sign": A.sign_of(bb), "degree": A.deg_in_sign(bb), "arc_rahu_to_moon_deg": arc,
            "nakshatra": A.nakshatra_of(bb)}
