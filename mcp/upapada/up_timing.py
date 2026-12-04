"""Timing helpers around the Upapada Lagna.

Provides:
  * activation_signs      - signs that, when activated by a sign-dasa (Chara/Narayana) or a transit, relate to marriage via the UL.
  * transit_windows       - Jupiter and Saturn sign timeline over a date range with the UL-related targets each activates
                            (occupation or Jaimini rasi drishti), plus 'double transit' windows.
  * birth_time_sensitivity- how the UL changes across a window of birth times (rectification aid).

Rules used (cited in the knowledge base): Rath, Crux of Vedic Astrology 10.5.3 (Jupiter over/aspecting the 2nd from UL; Jupiter over the 7th
house/lord/navamsa of the 7th lord; Saturn on UL or lagna lord) and the Jaimini Chara dasa principle that the operative sign should connect
to the UL, its lord, the 7th from it, or a sign aspecting it. These are heuristics: they produce candidate windows, not dates of marriage.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import swisseph as swe

import up_astro as A
import up_core as c


def _jd_to_date(jd: float) -> str:
    y, m, d, h = swe.revjul(jd)
    return f"{y:04d}-{m:02d}-{d:02d}"


def _date_to_jd(d: date) -> float:
    return swe.julday(d.year, d.month, d.day, 0.0)


def activation_targets(ch: c.Chart, ul: int, lordship: str, nav: Optional[c.Chart] = None, dk: Optional[str] = None,
                       override: Optional[dict[str, str]] = None, a7: Optional[int] = None) -> dict[str, list[str]]:
    """Map sign index (as str) -> list of reasons it matters for marriage timing."""
    ov = lambda s: (override or {}).get(c.SIGNS_EN[s]) or (override or {}).get(c.SIGNS_SA[s])  # noqa: E731
    out: dict[int, list[str]] = {}

    def add(sign: int, why: str) -> None:
        out.setdefault(sign, [])
        if why not in out[sign]:
            out[sign].append(why)

    add(ul, "Upapada Lagna (UL)")
    ul2 = c.sign_at(ul, 2)
    add(ul2, "2nd from UL (sustenance of the marriage; Rath: Jupiter over/aspecting it gives marriage)")
    add(c.sign_at(ul, 7), "7th from UL (spouse; Chara dasa of the 7th from UL can give marriage)")
    l_ul = c.resolve_lord(ch, ul, lordship, ov(ul))["lord"]
    add(ch.sign_of(l_ul), f"sign of the UL lord ({l_ul})")
    for s in c.signs_aspecting(ul):
        add(s, "aspects the UL by rasi drishti")
    h7 = c.sign_at(ch.lagna, 7)
    add(h7, "7th house from lagna")
    l7 = c.resolve_lord(ch, h7, lordship, ov(h7))["lord"]
    add(ch.sign_of(l7), f"sign of the 7th lord ({l7})")
    if a7 is not None:
        add(a7, "Darapada (A7) - K.N. Rao connection point")
    if dk:
        add(ch.sign_of(dk), f"Darakaraka's sign ({dk}) - K.N. Rao: Saturn and Jupiter aspecting the DK")
        if nav is not None:
            add(nav.sign_of(dk), f"Darakaraka in Navamsa (DKN) of {dk} - K.N. Rao connection point")
    if nav is not None:
        n7 = c.sign_at(nav.lagna, 7)
        ln7 = c.resolve_lord(nav, n7, lordship)["lord"]
        add(nav.sign_of(ln7), f"navamsa sign of the navamsa-7th lord ({ln7}) - Rath: Jupiter transit over it favours marriage")
    return {str(k): v for k, v in sorted(out.items())}


def _planet_sign_at(planet: str, jd: float, ayanamsa: str, node: str) -> int:
    lon = A.sidereal_positions(jd, ayanamsa, node)[planet][0]
    return int(lon // 30) % 12


def sign_timeline(planet: str, jd0: float, jd1: float, ayanamsa: str = "LAHIRI", node: str = "mean") -> list[tuple[float, float, int]]:
    """[(start_jd, end_jd, sign)] covering [jd0, jd1]. Slow planets only (Jupiter/Saturn/nodes): 1-day sampling then bisection."""
    if planet not in ("Jupiter", "Saturn", "Rahu", "Ketu", "Mars"):
        raise c.UpapadaError("sign_timeline supports Jupiter, Saturn, Mars, Rahu, Ketu")
    step = 1.0 if planet != "Mars" else 0.5
    segs: list[tuple[float, float, int]] = []
    t = jd0
    cur = _planet_sign_at(planet, t, ayanamsa, node)
    seg_start = t
    while t < jd1:
        nt = min(t + step, jd1)
        ns = _planet_sign_at(planet, nt, ayanamsa, node)
        if ns != cur:
            lo, hi = t, nt
            for _ in range(24):
                mid = (lo + hi) / 2
                if _planet_sign_at(planet, mid, ayanamsa, node) == cur:
                    lo = mid
                else:
                    hi = mid
            segs.append((seg_start, hi, cur))
            seg_start, cur = hi, ns
        t = nt
    segs.append((seg_start, jd1, cur))
    return segs


def _activates(planet_sign: int, target: int) -> Optional[str]:
    if planet_sign == target:
        return "occupies"
    if c.rasi_aspects(planet_sign, target):
        return "rasi-aspects"
    return None


def transit_windows(ch: c.Chart, ul: int, lordship: str, start: date, end: date, ayanamsa: str = "LAHIRI", node: str = "mean",
                    nav: Optional[c.Chart] = None, dk: Optional[str] = None, override: Optional[dict[str, str]] = None,
                    max_rows: int = 60, a7: Optional[int] = None) -> dict[str, Any]:
    if end <= start:
        raise c.UpapadaError("end must be after start")
    if (end - start).days > 366 * 40:
        raise c.UpapadaError("Date range too long (max 40 years).")
    jd0, jd1 = _date_to_jd(start), _date_to_jd(end)
    targets = activation_targets(ch, ul, lordship, nav, dk, override, a7)
    primary_reasons = ("Upapada Lagna (UL)", "2nd from UL", "7th house from lagna", "sign of the 7th lord", "7th from UL", "Darapada", "Darakaraka")

    def is_primary(reasons: list[str]) -> bool:
        return any(r.startswith(pr) for r in reasons for pr in primary_reasons)

    tl = {p: sign_timeline(p, jd0, jd1, ayanamsa, node) for p in ("Jupiter", "Saturn")}

    def hits(sign: int) -> list[dict[str, Any]]:
        out = []
        for tsign, reasons in targets.items():
            how = _activates(sign, int(tsign))
            if how:
                out.append({"target_sign": c.SIGNS_EN[int(tsign)], "how": how, "reasons": reasons, "primary": is_primary(reasons)})
        return out

    rows = {}
    for p, segs in tl.items():
        r = []
        for (a, b, s) in segs:
            r.append({"from": _jd_to_date(a), "to": _jd_to_date(b), "transit_sign": c.SIGNS_EN[s], "activates": hits(s)})
        rows[p] = r

    # double transit: overlap of Jupiter and Saturn segments where each activates >=1 primary target
    double = []
    for (ja, jb, js) in tl["Jupiter"]:
        jh = [h for h in hits(js) if h["primary"]]
        if not jh:
            continue
        for (sa, sb, ss) in tl["Saturn"]:
            lo, hi = max(ja, sa), min(jb, sb)
            if hi <= lo:
                continue
            sh = [h for h in hits(ss) if h["primary"]]
            if not sh:
                continue
            dk_both = any("Darakaraka" in r for h in jh for r in h["reasons"]) and any("Darakaraka" in r for h in sh for r in h["reasons"])
            double.append({
                "from": _jd_to_date(lo), "to": _jd_to_date(hi), "days": round(hi - lo, 1),
                "rao_dk_rule": dk_both,
                "jupiter_in": c.SIGNS_EN[js], "saturn_in": c.SIGNS_EN[ss],
                "jupiter_activates": [f"{h['how']} {h['target_sign']} ({'; '.join(h['reasons'][:2])})" for h in jh],
                "saturn_activates": [f"{h['how']} {h['target_sign']} ({'; '.join(h['reasons'][:2])})" for h in sh],
                "score": len({h['target_sign'] for h in jh}) + len({h['target_sign'] for h in sh}) + (2 if dk_both else 0),
            })
    double.sort(key=lambda d: (-d["score"], d["from"]))
    return {
        "range": {"start": start.isoformat(), "end": end.isoformat()},
        "marriage_activation_signs": {c.SIGNS_EN[int(k)]: v for k, v in targets.items()},
        "jupiter_timeline": rows["Jupiter"][:max_rows],
        "saturn_timeline": rows["Saturn"][:max_rows],
        "double_transit_windows": sorted(double[:max_rows], key=lambda d: d["from"]),
        "method_note": ("Jupiter/Saturn (sidereal) occupy or Jaimini-rasi-aspect the listed signs. A 'double transit' window needs BOTH planets activating a primary "
                        "target (UL, 2nd/7th from UL, 7th house, 7th lord's sign, Darapada, Darakaraka sign or its Navamsa sign); windows where both also activate the "
                        "Darakaraka carry rao_dk_rule=true (K.N. Rao's Saturn+Jupiter-on-DK rule) and score higher. These are candidate windows only: combine with the running "
                        "Chara/Narayana dasa (see the dasha MCP) and Vimshottari before concluding. Dates are UTC calendar dates."),
    }


def birth_time_sensitivity(state: A.ChartState, window_minutes: int = 40, step_minutes: int = 1) -> dict[str, Any]:
    """Recompute the UL for every `step_minutes` between -window and +window minutes around the stated birth time."""
    if state.is_manual:
        raise c.UpapadaError("Birth-time sensitivity needs birth data, not a manual chart.")
    if not 1 <= window_minutes <= 240 or not 1 <= step_minutes <= 30:
        raise c.UpapadaError("window_minutes 1-240, step_minutes 1-30")
    base_utc = state.utc_datetime()
    rows = []
    for off in range(-window_minutes, window_minutes + 1, step_minutes):
        t = base_utc + timedelta(minutes=off)
        jd = A.julian_day_ut(t)
        pos = A.sidereal_positions(jd, state.ayanamsa, state.node)
        asc = A.sidereal_ascendant(jd, state.latitude, state.longitude, state.ayanamsa)  # type: ignore[arg-type]
        ls, ld = divmod(asc % 360, 30)
        planets = {n: c.Placement(int(pos[n][0] // 30) % 12, pos[n][0] % 30) for n in c.PLANETS}
        ch = c.Chart(int(ls), planets, ld)
        ul = c.upapada(ch, state.lordship, state.exceptions)
        al = c.bhava_pada(ch, 1, state.lordship, state.exceptions)
        rows.append((off, c.SIGNS_EN[ch.lagna], ul["pada"]["name"], al["pada"]["name"]))
    segs = []
    for off, lag, ul, al in rows:
        if segs and segs[-1]["lagna"] == lag and segs[-1]["UL"] == ul and segs[-1]["AL"] == al:
            segs[-1]["to_offset_min"] = off
        else:
            segs.append({"from_offset_min": off, "to_offset_min": off, "lagna": lag, "UL": ul, "AL": al})
    return {
        "window": f"{-window_minutes}..+{window_minutes} min around stated birth time",
        "distinct_UL": sorted({r[2] for r in rows}),
        "distinct_lagna": sorted({r[1] for r in rows}),
        "stable": len({r[2] for r in rows}) == 1,
        "segments": segs,
        "advice": ("The UL is identical across the whole window - safe to read." if len({r[2] for r in rows}) == 1 else
                   "The UL changes inside this window: the stated birth time is near a boundary. Rectify the birth time (events: marriage date, spouse traits) before trusting UL-based readings."),
    }
