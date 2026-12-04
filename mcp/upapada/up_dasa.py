"""Jaimini Chara dasa (K.N. Rao convention) and a marriage-window scorer built on the UL, DK, Darapada and Navamsa points.

Conventions (sources: K.N. Rao, Predicting through Jaimini's Chara Dasa; PVR; cross-checked with PyJHora 'KN Rao' variant):
  * The dasa starts at birth from the lagna sign (no balance of the first period).
  * Sequence direction: forward if the 9th house from lagna is Aries, Taurus, Gemini, Libra, Scorpio or Sagittarius, else backward.
  * Years of a sign = count from the sign to its lord (backward for Cancer, Leo, Virgo, Capricorn, Aquarius, Pisces; forward for
    the others) minus one; a lord in its own sign gives 12. Scorpio/Aquarius: stronger co-lord (same engine as the UL).
  * Option exaltation_adjustment: +1 year for an exalted lord, -1 for a debilitated one (applied by PyJHora and some authors; K.N. Rao's
    own text is reported by other sources to omit it - a genuine source conflict, so it is an option; default True).
  * 12 equal sub-periods; sub-periods run in the direction the parent sign would have as a lagna, starting from the NEXT sign, the
    parent sign last (K.N. Rao).
  * cycles=2 adds a second cycle with 12 - first-cycle years for each sign (a documented variant); cycles=1 stops after one round.
The marriage scorer is a heuristic checklist, not a derivation from a sutra (tier: tradition / popular).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import up_core as c

YEAR_DAYS = 365.25
ODD_FOOTED = {0, 1, 2, 6, 7, 8}  # Aries, Taurus, Gemini, Libra, Scorpio, Sagittarius
EVEN_FOOTED = {3, 4, 5, 9, 10, 11}  # Cancer, Leo, Virgo, Capricorn, Aquarius, Pisces
FORWARD_LAGNAS = {0, 4, 5, 6, 10, 11}  # lagnas whose 9th house is an odd-footed sign -> forward sequence


def chara_sequence(start_sign: int) -> list[int]:
    """The 12 signs in dasa order for a sequence starting at `start_sign` (the lagna for the maha-dasa)."""
    ninth = (start_sign + 8) % 12
    if ninth in ODD_FOOTED:
        return [(start_sign + h) % 12 for h in range(12)]
    return [(start_sign - h) % 12 for h in range(12)]


def antardasha_order(parent_sign: int) -> list[int]:
    """K.N. Rao sub-period order: starts at the sign after (or before, if backward) the parent; the parent sign is last."""
    if parent_sign in FORWARD_LAGNAS:
        return [(parent_sign + 1 + h) % 12 for h in range(12)]
    return [(parent_sign - 1 - h) % 12 for h in range(12)]


def sign_years(chart: c.Chart, sign: int, lordship: str = "stronger_colord", override: Optional[dict[str, str]] = None,
               exaltation_adjustment: bool = True) -> dict[str, Any]:
    ov = None
    if override:
        ov = override.get(c.SIGNS_EN[sign]) or override.get(c.SIGNS_SA[sign])
    res = c.resolve_lord(chart, sign, lordship, ov)
    lord = res["lord"]
    ls = chart.sign_of(lord)
    count = (sign - ls) % 12 + 1 if sign in EVEN_FOOTED else (ls - sign) % 12 + 1
    years = count - 1
    note = f"count {count} from {c.SIGNS_EN[sign]} to {lord} in {c.SIGNS_EN[ls]} ({'backward' if sign in EVEN_FOOTED else 'forward'}), minus one"
    if years <= 0:
        years = 12
        note = f"{lord} is in its own sign {c.SIGNS_EN[sign]}: 12 years"
    adj = 0
    if exaltation_adjustment:
        d = c.dignity(lord, ls)
        # a planet in a sign that is both its exaltation and its own sign (Mercury in Virgo) is treated as in its own sign: no adjustment
        if d == "exalted" and ls not in c.OWN[lord]:
            adj = 1
        elif d == "debilitated":
            adj = -1
    total = max(1, min(12, years + adj))  # a Chara period lasts 1-12 years
    return {"sign": sign, "lord": lord, "lord_sign": ls, "count": count, "years_before_adjustment": years, "adjustment": adj, "years": total,
            "note": note + (f"; {lord} {c.dignity(lord, ls)} -> {adj:+d}" if adj else ""), "lord_selection": res["trace"]}


def chara_dasha(chart: c.Chart, birth_utc: Optional[datetime] = None, lordship: str = "stronger_colord", override: Optional[dict[str, str]] = None,
                exaltation_adjustment: bool = True, cycles: int = 2, with_antardashas: bool = True) -> dict[str, Any]:
    if cycles not in (1, 2):
        raise c.UpapadaError("cycles must be 1 or 2")
    seq = chara_sequence(chart.lagna)
    first = {s: sign_years(chart, s, lordship, override, exaltation_adjustment) for s in range(12)}
    periods = []
    t = 0.0
    for cyc in (1, 2)[:cycles]:
        for s in seq:
            yrs = first[s]["years"] if cyc == 1 else 12 - first[s]["years"]
            if yrs <= 0:
                continue
            p = {"cycle": cyc, "sign": c.SIGNS_EN[s], "sign_index": s, "years": yrs, "start_offset_years": round(t, 6), "end_offset_years": round(t + yrs, 6)}
            if cyc == 1:
                p["basis"] = first[s]["note"]
            if birth_utc is not None:
                p["start"] = (birth_utc + timedelta(days=t * YEAR_DAYS)).date().isoformat()
                p["end"] = (birth_utc + timedelta(days=(t + yrs) * YEAR_DAYS)).date().isoformat()
            if with_antardashas:
                subs = []
                st = t
                for ss in antardasha_order(s):
                    d = yrs / 12.0
                    sub = {"sign": c.SIGNS_EN[ss], "sign_index": ss, "start_offset_years": round(st, 6), "end_offset_years": round(st + d, 6)}
                    if birth_utc is not None:
                        sub["start"] = (birth_utc + timedelta(days=st * YEAR_DAYS)).date().isoformat()
                        sub["end"] = (birth_utc + timedelta(days=(st + d) * YEAR_DAYS)).date().isoformat()
                    subs.append(sub)
                    st += d
                p["antardashas"] = subs
            periods.append(p)
            t += yrs
    return {"lagna": c.SIGNS_EN[chart.lagna], "direction": "forward" if chart.lagna in FORWARD_LAGNAS else "backward",
            "sequence": [c.SIGNS_EN[s] for s in seq], "years_per_sign_first_cycle": {c.SIGNS_EN[s]: first[s]["years"] for s in seq},
            "year_length_days": YEAR_DAYS, "conventions": {"exaltation_adjustment": exaltation_adjustment, "cycles": cycles, "lordship": lordship},
            "periods": periods}


# ---------------------------------------------------------------------------------------------
# marriage scoring
# ---------------------------------------------------------------------------------------------
def marriage_points(chart: c.Chart, ul: int, a7: int, dk: str, lordship: str, override: Optional[dict[str, str]] = None) -> dict[str, dict[str, Any]]:
    """Signs whose connection (occupying or rasi-aspecting) with a Chara dasa sign suggests marriage, per K.N. Rao's checklist."""
    nav = c.navamsa_chart(chart)
    ov = lambda s: (override or {}).get(c.SIGNS_EN[s]) or (override or {}).get(c.SIGNS_SA[s])  # noqa: E731
    h7 = c.sign_at(chart.lagna, 7)
    l7 = c.resolve_lord(chart, h7, lordship, ov(h7))["lord"]
    ak = c.chara_karakas(chart, 7)[0]["planet"]
    karakamsa = nav.sign_of(ak)
    pts = {
        "Darakaraka (DK) sign": {"sign": chart.sign_of(dk), "tier": "tradition", "source": "K.N. Rao"},
        "Darakaraka in Navamsa (DKN)": {"sign": nav.sign_of(dk), "tier": "tradition", "source": "K.N. Rao"},
        "Darapada (A7)": {"sign": a7, "tier": "tradition", "source": "K.N. Rao"},
        "Upapada (UL)": {"sign": ul, "tier": "tradition", "source": "K.N. Rao; Rath"},
        f"sign of the 7th lord ({l7})": {"sign": chart.sign_of(l7), "tier": "tradition", "source": "K.N. Rao"},
        "7th house from Navamsa lagna": {"sign": c.sign_at(nav.lagna, 7), "tier": "tradition", "source": "K.N. Rao (worked examples)"},
        "7th from Karakamsa": {"sign": c.sign_at(karakamsa, 7), "tier": "popular", "source": "contemporary Jaimini-navamsa timing notes"},
    }
    return pts


def sign_connections(sign: int, points: dict[str, dict[str, Any]], ul: int) -> list[str]:
    out = []
    for name, p in points.items():
        ps = p["sign"]
        if sign == ps:
            out.append(f"is/contains {name}")
        elif c.rasi_aspects(sign, ps):
            out.append(f"aspects {name}")
    if sign == c.sign_at(ul, 2):
        out.append("is the 2nd from UL")
    if sign == c.sign_at(ul, 7):
        out.append("is the 7th from UL")
    return out


def marriage_windows(chart: c.Chart, ul: int, a7: int, dk: str, birth_utc: datetime, start: datetime, end: datetime,
                     lordship: str = "stronger_colord", override: Optional[dict[str, str]] = None, exaltation_adjustment: bool = True,
                     cycles: int = 2, min_antardasha_score: int = 2, max_rows: int = 40) -> dict[str, Any]:
    """Antardashas inside [start, end] whose sign connects to >= min_antardasha_score marriage points while the mahadasha sign connects to >= 1."""
    if end <= start:
        raise c.UpapadaError("end must be after start")
    if not 1 <= min_antardasha_score <= 8:
        raise c.UpapadaError("min_antardasha_score must be 1-8")
    d = chara_dasha(chart, birth_utc, lordship, override, exaltation_adjustment, cycles, True)
    pts = marriage_points(chart, ul, a7, dk, lordship, override)
    rows = []
    s0, e0 = start.date().isoformat(), end.date().isoformat()
    for p in d["periods"]:
        if p["end"] < s0 or p["start"] > e0:
            continue
        md_conn = sign_connections(p["sign_index"], pts, ul)
        for a in p["antardashas"]:
            if a["end"] < s0 or a["start"] > e0:
                continue
            ad_conn = sign_connections(a["sign_index"], pts, ul)
            if len(ad_conn) >= min_antardasha_score and len(md_conn) >= 1:
                rows.append({"from": a["start"], "to": a["end"], "mahadasha": p["sign"], "antardasha": a["sign"],
                             "antardasha_score": len(ad_conn), "mahadasha_score": len(md_conn),
                             "antardasha_connections": ad_conn, "mahadasha_connections": md_conn})
    rows.sort(key=lambda r: (-(r["antardasha_score"] * 2 + r["mahadasha_score"]), r["from"]))
    top = rows[:max_rows]
    top.sort(key=lambda r: r["from"])
    return {"marriage_points": {k: {"sign": c.SIGNS_EN[v["sign"]], "tier": v["tier"], "source": v["source"]} for k, v in pts.items()},
            "conventions": d["conventions"], "direction": d["direction"], "candidates": top, "total_candidates_found": len(rows),
            "method_note": ("Heuristic checklist from K.N. Rao's practice: marriage tends to fall in a Chara antardasha whose sign contains or aspects the "
                            "Darakaraka, its Navamsa sign, the Darapada, the UL or the 7th lord, inside a mahadasha that is itself connected; also signs that are "
                            "the 2nd/7th from UL. It over-generates by design (many signs are connected): narrow it with the transit windows (upapada_timing) "
                            "and Vimshottari. Dates use a 365.25-day year; antardashas are 1/12 of the mahadasa."),
            }
