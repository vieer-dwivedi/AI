"""KP (Krishnamurti Paddhati) horary: the 249-number table, horary chart from a number, cuspal sub lords,
significators (A-D), ruling planets and event house groups.

The 249 table is generated (not typed in): each of the 27 nakshatras is divided into nine subs in Vimshottari
proportion starting with the star lord; a sub that straddles a sign boundary is listed once per sign. The
generator is asserted to give 243 subs and exactly 249 rows (see test/test_kp.py).
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Any, Optional

import swisseph as swe

import astro as A
import data as D

NAK_SPAN = Fraction(40, 3)  # 13 deg 20 min
YEARS = D.VIMSHOTTARI_YEARS
ORDER = D.VIMSHOTTARI_ORDER


@lru_cache(maxsize=1)
def sub_table() -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    n = 0
    for nak in range(27):
        star = D.NAK_LORDS[nak]
        start_idx = ORDER.index(star)
        pos = NAK_SPAN * nak
        for k in range(9):
            sub = ORDER[(start_idx + k) % 9]
            length = NAK_SPAN * YEARS[sub] / 120
            s, e = pos, pos + length
            pos = e
            # split at sign boundaries (multiples of 30) strictly inside the sub
            cuts = [Fraction(30 * m) for m in range(1, 12) if s < Fraction(30 * m) < e]
            edges = [s] + cuts + [e]
            for a, b in zip(edges[:-1], edges[1:]):
                n += 1
                sg = int(a // 30)
                rows.append({"number": n, "start": float(a), "end": float(b), "sign_index": sg,
                             "sign": D.SIGN_NAMES[sg], "sign_lord": D.SIGN_LORDS[sg], "nakshatra": D.NAKSHATRAS[nak],
                             "nakshatra_index": nak, "star_lord": star, "sub_lord": sub,
                             "split": bool(cuts)})
    return tuple(rows)


def division_row(number: int) -> dict[str, Any]:
    if not 1 <= number <= 249:
        raise A.PrashnaError("The KP horary number must be between 1 and 249.")
    r = dict(sub_table()[number - 1])
    r["start_dms"] = A.fmt_lon(r["start"])
    r["end_dms"] = A.fmt_lon(min(r["end"], 359.9999999))
    return r


@lru_cache(maxsize=1)
def _starts() -> tuple[float, ...]:
    return tuple(r["start"] for r in sub_table())


def lords_at(lon: float) -> dict[str, str]:
    """Sign lord, star lord and sub lord of a sidereal longitude (KP)."""
    lon = A.norm360(lon)
    import bisect
    i = bisect.bisect_right(_starts(), lon + 1e-9) - 1
    r = sub_table()[max(0, i)]
    return {"sign_lord": D.SIGN_LORDS[A.sign_of(lon)], "star_lord": r["star_lord"], "sub_lord": r["sub_lord"],
            "number": r["number"]}


# ------------------------------------------------------------------------------------ horary chart from a number
def number_to_lagna(number: int, point: str = "start") -> float:
    r = division_row(number)
    if point == "start":
        return r["start"] + 1.0 / 3600.0        # one arc-second inside, away from the boundary
    if point == "middle":
        return (r["start"] + r["end"]) / 2.0
    if point == "end":
        return r["end"] - 1.0 / 3600.0
    raise A.PrashnaError("point must be 'start', 'middle' or 'end'.")


def _obliquity(jd: float) -> float:
    xx, _ = swe.calc_ut(jd, swe.ECL_NUT, swe.FLG_MOSEPH)
    return xx[0]


def cusps_for_ascendant(jd: float, lat: float, target_sidereal_asc: float, aya: str) -> dict[str, Any]:
    """Placidus cusps (sidereal) of the chart whose ascendant is `target_sidereal_asc` at `lat`.

    KP horary: the Ascendant comes from the number; the sidereal time is the one that would raise that degree, and
    the other cusps follow. Solved by bisection on the RAMC with swe.houses_armc."""
    with A._LOCK:
        swe.set_sid_mode(A._SIDM[aya], 0, 0)
        ay = swe.get_ayanamsa_ut(jd)
        eps = _obliquity(jd)
        target_trop = A.norm360(target_sidereal_asc + ay)

        def asc_trop(armc: float) -> float:
            _c, am = swe.houses_armc(armc, lat, eps, b"P")
            return am[0]

        def f(armc: float) -> float:
            d = (asc_trop(armc) - target_trop + 180.0) % 360.0 - 180.0
            return d

        lo = hi = None
        prev_a, prev_v = 0.0, f(0.0)
        a = 2.0
        while a <= 362.0:
            v = f(a % 360.0)
            if prev_v <= 0 < v and abs(prev_v) < 60 and abs(v) < 60:
                lo, hi = prev_a % 360.0, a % 360.0
                break
            prev_a, prev_v = a, v
            a += 2.0
        if lo is None:
            raise A.PrashnaError("Could not solve the horary ascendant for this latitude.")
        if hi < lo:
            hi += 360.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if f(mid % 360.0) <= 0:
                lo = mid
            else:
                hi = mid
        armc = ((lo + hi) / 2.0) % 360.0
        cusps, ascmc = swe.houses_armc(armc, lat, eps, b"P")
    sid = [A.norm360(c - ay) for c in cusps]
    return {"cusps": sid, "ramc": armc, "ascendant": A.norm360(ascmc[0] - ay), "mc": A.norm360(ascmc[1] - ay)}


def _house_of_lon(lon: float, cusps: list[float]) -> int:
    for h in range(12):
        a, b = cusps[h], cusps[(h + 1) % 12]
        span = (b - a) % 360.0
        if (lon - a) % 360.0 < span:
            return h + 1
    return 12


def kp_chart(moment, number: Optional[int] = None, ayanamsa: str = "KP_NEW", point: str = "start") -> dict[str, Any]:
    """KP chart. With `number` (1-249): horary chart (Ascendant from the number, planets at `moment`). Without: the
    real chart for the moment."""
    m = moment.model_copy(update={"ayanamsa": ayanamsa})
    ch = A.build_chart(m)
    lat = float(m.latitude)
    if number is None:
        cus = list(ch.cusps_placidus)
        asc = ch.lagna
        ramc = ch.ramc
        lagna_note = "real ascendant of the moment (no number given)"
    else:
        asc = number_to_lagna(number, point)
        sol = cusps_for_ascendant(ch.jd, lat, asc, ayanamsa)
        cus, ramc = sol["cusps"], sol["ramc"]
        asc = sol["ascendant"]
        lagna_note = f"ascendant from horary number {number} ({point} of the sub)"
    cusp_rows = []
    for h in range(1, 13):
        c = cus[h - 1]
        lw = lords_at(c)
        cusp_rows.append({"house": h, "longitude": round(c, 4), "position": A.fmt_lon(c),
                          "sign": D.SIGN_NAMES[A.sign_of(c)], "sign_lord": lw["sign_lord"],
                          "star_lord": lw["star_lord"], "sub_lord": lw["sub_lord"],
                          "nakshatra": D.NAKSHATRAS[A.nak_index(c)]})
    planets = {}
    for n, b in ch.planets.items():
        lw = lords_at(b.lon)
        planets[n] = {"planet": n, "longitude": round(b.lon, 4), "position": A.fmt_lon(b.lon),
                      "house": _house_of_lon(b.lon, cus), "sign": D.SIGN_NAMES[b.sign],
                      "nakshatra": D.NAKSHATRAS[b.nak], "sign_lord": lw["sign_lord"], "star_lord": lw["star_lord"],
                      "sub_lord": lw["sub_lord"], "retrograde": b.true_retro or n in ("Rahu", "Ketu")}
    return {"chart": ch, "cusps": cus, "cusp_rows": cusp_rows, "planets": planets, "ascendant": asc, "ramc": ramc,
            "lagna_note": lagna_note, "ayanamsa": ayanamsa}


# ------------------------------------------------------------------------------------ significators
def owned_houses(cusp_rows: list[dict[str, Any]], planet: str) -> list[int]:
    """Houses whose cusp falls in a sign ruled by the planet (Rahu/Ketu own none; they act through lords)."""
    return [r["house"] for r in cusp_rows if r["sign_lord"] == planet]


def significations(kpc: dict[str, Any]) -> dict[str, Any]:
    """A-D signification of every planet. Level A: house occupied by its star lord; B: house it occupies;
    C: houses owned by its star lord; D: houses it owns. House significators (for the 12 houses) follow."""
    rows, pl = kpc["cusp_rows"], kpc["planets"]
    out: dict[str, Any] = {}
    for n, p in pl.items():
        star = p["star_lord"]
        A_ = [pl[star]["house"]] if star in pl else []
        B_ = [p["house"]]
        C_ = owned_houses(rows, star)
        D_ = owned_houses(rows, n)
        ordered, seen = [], set()
        for lvl, hs in (("A", A_), ("B", B_), ("C", C_), ("D", D_)):
            for h in hs:
                if h not in seen:
                    seen.add(h)
                    ordered.append((h, lvl))
        out[n] = {"A": A_, "B": B_, "C": C_, "D": D_, "houses": sorted(seen),
                  "ranked": [{"house": h, "level": l} for h, l in ordered]}
    houses: dict[int, dict[str, list[str]]] = {}
    for h in range(1, 13):
        houses[h] = {"A": [], "B": [], "C": [], "D": []}
    for n, s in out.items():
        for lvl in "ABCD":
            for h in s[lvl]:
                houses[h][lvl].append(n)
    return {"planets": out, "houses": houses}


def ruling_planets(chart: A.Chart) -> dict[str, Any]:
    """KSK ruling planets at the moment of judgement: day lord, Moon sign/star (+sub) lords, Lagna sign/star
    (+sub) lords. Rahu/Ketu act for the planets they conjoin or whose signs they occupy."""
    moon = chart.p("Moon")
    ml = lords_at(moon.lon)
    ll = lords_at(chart.lagna)
    rp = [("day lord", chart.day_lord()), ("Moon sign lord", ml["sign_lord"]), ("Moon star lord", ml["star_lord"]),
          ("Moon sub lord", ml["sub_lord"]), ("Lagna sign lord", ll["sign_lord"]),
          ("Lagna star lord", ll["star_lord"]), ("Lagna sub lord", ll["sub_lord"])]
    counts: dict[str, int] = {}
    for _lab, p in rp:
        counts[p] = counts.get(p, 0) + 1
    # nodes: add if conjunct a ruling planet in the same sign (agent rule)
    agents = []
    for node in ("Rahu", "Ketu"):
        for _lab, p in rp:
            if p not in ("Rahu", "Ketu") and chart.p(node).sign == chart.p(p).sign:
                agents.append({"node": node, "acts_for": p})
    return {"list": [{"role": lab, "planet": p} for lab, p in rp],
            "strength_order": sorted(counts, key=lambda x: -counts[x]), "counts": counts, "node_agents": agents,
            "note": "Ruling planets are taken at the moment of judgement (KSK); the Lagna sub lord and Moon sub lord "
                    "were added by his students."}


# ------------------------------------------------------------------------------------ event groups
EVENTS: dict[str, dict[str, Any]] = {
    "marriage": {"label": "Marriage", "favourable": [2, 7, 11], "denial": [1, 6, 10], "cusp": 7},
    "childbirth": {"label": "Birth of a child / conception", "favourable": [2, 5, 11], "denial": [1, 4, 10], "cusp": 5},
    "job": {"label": "Getting a job", "favourable": [2, 6, 10, 11], "denial": [1, 5, 9, 12], "cusp": 10},
    "promotion": {"label": "Promotion", "favourable": [6, 10, 11], "denial": [5, 9, 12], "cusp": 10},
    "business": {"label": "Business success (trade/partnership)", "favourable": [2, 7, 10, 11], "denial": [1, 5, 8, 12],
                 "cusp": 10},
    "education": {"label": "Education / exam success", "favourable": [4, 9, 11], "denial": [3, 8, 12], "cusp": 4},
    "foreign_travel": {"label": "Journey abroad", "favourable": [3, 9, 12], "denial": [2, 4, 11], "cusp": 9},
    "property_purchase": {"label": "Buying property", "favourable": [4, 11, 12], "denial": [3, 5, 10], "cusp": 4},
    "property_sale": {"label": "Selling property", "favourable": [3, 5, 10], "denial": [4, 11, 12], "cusp": 4},
    "vehicle": {"label": "Buying a vehicle", "favourable": [4, 11], "denial": [3, 10, 12], "cusp": 4},
    "loan": {"label": "Obtaining a loan", "favourable": [6, 8, 11], "denial": [5, 12], "cusp": 6},
    "litigation": {"label": "Winning a court case", "favourable": [1, 6, 11], "denial": [5, 8, 12], "cusp": 6},
    "recovery": {"label": "Recovery from illness", "favourable": [1, 5, 11], "denial": [6, 8, 12], "cusp": 1},
    "lost_article": {"label": "Recovery of a lost article", "favourable": [2, 11], "denial": [12], "cusp": 2},
    "speculation": {"label": "Gain from speculation/lottery", "favourable": [5, 8, 11], "denial": [4, 10, 12],
                    "cusp": 5},
    "election": {"label": "Winning an election/competition", "favourable": [6, 10, 11], "denial": [5, 9, 12], "cusp": 10},
}


def judge_event(kpc: dict[str, Any], event: Optional[str] = None, favourable: Optional[list[int]] = None,
                denial: Optional[list[int]] = None, cusp: Optional[int] = None) -> dict[str, Any]:
    """KP promise test: does the cuspal sub lord of the key house signify the favourable house group (promise) or
    the denial group (denial)? Stronger if the sub lord's star lord also does."""
    if event:
        if event not in EVENTS:
            raise A.PrashnaError(f"Unknown KP event '{event}'. Known: {sorted(EVENTS)}")
        e = EVENTS[event]
        fav, den, c, label = e["favourable"], e["denial"], e["cusp"], e["label"]
    else:
        if not favourable:
            raise A.PrashnaError("Give `event` or a custom `favourable_houses` list.")
        fav, den, c, label = favourable, denial or [], cusp or favourable[0], "Custom event"
    sig = significations(kpc)
    row = kpc["cusp_rows"][c - 1]
    csl = row["sub_lord"]
    s = sig["planets"].get(csl, {"houses": []})
    csl_houses = set(s["houses"])
    star = kpc["planets"][csl]["star_lord"] if csl in kpc["planets"] else None
    star_houses = set(sig["planets"][star]["houses"]) if star in sig["planets"] else set()
    f_hit = sorted(csl_houses & set(fav))
    d_hit = sorted(csl_houses & set(den))
    fstar = sorted(star_houses & set(fav))
    promise = len(f_hit) >= 2 or (len(f_hit) >= 1 and len(fstar) >= 1)
    verdict = ("promised" if promise and len(f_hit) > len(d_hit) else
               "denied" if len(d_hit) > len(f_hit) else "doubtful/mixed")
    # fruitful significators of the favourable group (A/B levels weigh most)
    fruitful: dict[str, float] = {}
    for h in fav:
        for lvl, wt in (("A", 4), ("B", 3), ("C", 2), ("D", 1)):
            for p in sig["houses"][h][lvl]:
                fruitful[p] = fruitful.get(p, 0) + wt
    for h in den:
        for lvl, wt in (("A", 4), ("B", 3), ("C", 2), ("D", 1)):
            for p in sig["houses"][h][lvl]:
                fruitful[p] = fruitful.get(p, 0) - 0.5 * wt
    ranked = sorted(fruitful.items(), key=lambda x: -x[1])
    return {"event": event or "custom", "label": label, "key_cusp": c, "cuspal_sub_lord": csl,
            "csl_star_lord": star, "csl_signifies": sorted(csl_houses), "favourable_houses": fav,
            "denial_houses": den, "favourable_hit": f_hit, "denial_hit": d_hit, "star_lord_favourable_hit": fstar,
            "verdict": verdict, "fruitful_significators": [{"planet": p, "score": sc} for p, sc in ranked if sc > 0],
            "rule": "KP: the sub lord of the key cusp must signify the event houses (through itself and its star "
                    "lord) for the event to be promised; signifying the denial houses blocks it.",
            "source": "K.S. Krishnamurti's Readers (Reader VI: Horary Astrology); house groups as commonly taught"}


# ------------------------------------------------------------------------------------ timing by transit
def transit_windows(moment, targets: list[str], horizon_days: int = 120, ayanamsa: str = "KP_NEW",
                    require_sun: bool = True, max_windows: int = 12) -> list[dict[str, Any]]:
    """Windows in which the Moon's star lord is a target planet (and, if `require_sun`, the Sun's star lord is too):
    the usual KP transit method for timing (Moon: days; Sun: months)."""
    from datetime import timedelta
    tgt = set(targets)
    m0 = moment.model_copy(update={"ayanamsa": ayanamsa})
    start = m0.local_datetime
    step = timedelta(hours=3)
    cur: Optional[dict[str, Any]] = None
    out: list[dict[str, Any]] = []
    t = start
    end = start + timedelta(days=max(1, min(horizon_days, 400)))
    while t <= end and len(out) < max_windows:
        utc = t - timedelta(hours=m0.tz_at(t))
        jd = A.julian_day(utc)
        bodies = A.planet_longitudes(jd, ayanamsa, "mean")
        ms = lords_at(bodies["Moon"].lon)["star_lord"]
        ss = lords_at(bodies["Sun"].lon)["star_lord"]
        ok = ms in tgt and (not require_sun or ss in tgt)
        if ok and cur is None:
            cur = {"from": t.strftime("%Y-%m-%d %H:%M"), "moon_star_lord": ms, "sun_star_lord": ss}
        if cur is not None and not ok:
            cur["to"] = (t - step).strftime("%Y-%m-%d %H:%M")
            out.append(cur)
            cur = None
        t += step
    if cur is not None and len(out) < max_windows:
        cur["to"] = end.strftime("%Y-%m-%d %H:%M")
        out.append(cur)
    return out
