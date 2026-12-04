"""DBA Phase 6 (B.6 / B.7): native nakshatra dashas and the conditional-dasha applicability audit. Pure, no ephemeris.

Native timelines only for systems where each birth star gives one lord, so the balance is the unelapsed share of that
nakshatra (same rule of three as Vimshottari). Sources: progress.md V3b / V3d (BPHS, Sanskrit numbering).
Ashtottari and Shashtihayani are native too since 2026-12-02: each lord owns a BLOCK of consecutive stars (BPHS 46.17-20 and
46.40-42, Devanagari read), the balance is the unelapsed share of the BLOCK, and the sub-periods are proportional.
Ashtottari: from Ardra, blocks of 4,3,4,3,... stars in the lord order Sun, Moon, Mars, Mercury, Saturn, Jupiter, Rahu, Venus
(years 6,15,8,17,10,19,12,21). That is 28 stars (Abhijit counted); with the usual 27 stars (Abhijit absorbed into
Uttarashadha / Shravana) Saturn's block has 3 stars: 20-22 in 1-based numbering, which is what PyJHora uses and what is coded.
The 28-star variant (Abhijit as its own slot) is NOT built. Shashtihayani: from Ashwini, blocks 3,4,3,3,4,3,3,4 = 27 stars
in the lord order Jupiter, Sun, Mars, Moon, Mercury, Venus, Saturn, Rahu (years 10,10,10,6,6,6,6,6).
Sub-periods are proportional (parent x child years / total). Which lord opens the sub-periods is NOT verified in the
notes, so it is the option `sub_start` ('own' = parent's lord, default; 'next' = the lord after it).
"""
from fractions import Fraction
from math import floor

import dba_context as ctx
import dba_vimshottari as v
from dba_core import Period, to_fraction

ASHWINI, PUSHYA, ANURADHA, SWATI, MULA, SHRAVANA, REVATI = 0, 7, 16, 14, 18, 21, 26


def _table(pairs):
    return tuple(p[0] for p in pairs), dict(pairs)


def _system(pairs, anchor, direction, verses, note=None):
    lords, years = _table(pairs)
    return {"lords": lords, "years": years, "total": sum(years.values()), "anchor": anchor, "direction": direction,
            "source": "BPHS ch.46 (Sanskrit numbering) " + verses, "note": note}


def _blocks_system(pairs, blocks, verses, note=None):
    """Systems in which each lord owns a block of consecutive stars: blocks = [(lord, first star 0..26, number of stars)]."""
    lords, years = _table(pairs)
    return {"lords": lords, "years": years, "total": sum(years.values()), "anchor": None, "direction": None,
            "blocks": tuple(blocks), "source": "BPHS ch.46 (Sanskrit numbering) " + verses, "note": note}


# direction: 'from' = count from the anchor star to the birth star; 'to' = from the birth star forward to the anchor
SYSTEMS = {
    "yogini": _system([("Moon", 1), ("Sun", 2), ("Jupiter", 3), ("Mars", 4), ("Mercury", 5), ("Saturn", 6),
                       ("Venus", 7), ("Rahu", 8)], None, None, "v.200; start rule from Santhanam (V3b)"),
    "shodashottari": _system([("Sun", 11), ("Mars", 12), ("Jupiter", 13), ("Saturn", 14), ("Ketu", 15), ("Moon", 16),
                              ("Mercury", 17), ("Venus", 18)], PUSHYA, "from", "v.24-26"),
    "dwadashottari": _system([("Sun", 7), ("Jupiter", 9), ("Ketu", 11), ("Mercury", 13), ("Rahu", 15), ("Mars", 17),
                              ("Saturn", 19), ("Moon", 21)], REVATI, "to", "v.27-28"),
    "panchottari": _system([("Sun", 12), ("Mercury", 13), ("Saturn", 14), ("Mars", 15), ("Venus", 16), ("Moon", 17),
                            ("Jupiter", 18)], ANURADHA, "from", "v.29-31"),
    "shatabdika": _system([("Sun", 5), ("Moon", 5), ("Venus", 10), ("Mercury", 10), ("Jupiter", 20), ("Mars", 20),
                           ("Saturn", 30)], REVATI, "from", "v.32-34"),
    "chaturashiti_sama": _system([(x, 12) for x in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")],
                                 SWATI, "from", "v.35-36"),
    "dwisaptati_sama": _system([(x, 9) for x in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu")],
                               MULA, "from", "v.37-39",
                               "lord ORDER is the usual one and is NOT confirmed by the verse text read so far"),
    "shat_trimsha_sama": _system([("Moon", 1), ("Sun", 2), ("Jupiter", 3), ("Mars", 4), ("Mercury", 5), ("Saturn", 6),
                                  ("Venus", 7), ("Rahu", 8)], SHRAVANA, "from", "v.42-43"),
}
ARDRA, ASHWINI_ = 5, 0


def _consecutive(first, sizes, lords):
    out, st = [], first
    for lord, n in zip(lords, sizes):
        out.append((lord, st % 27, n))
        st += n
    return out


_ASHT_LORDS = ("Sun", "Moon", "Mars", "Mercury", "Saturn", "Jupiter", "Rahu", "Venus")
SYSTEMS["ashtottari"] = _blocks_system(
    list(zip(_ASHT_LORDS, (6, 15, 8, 17, 10, 19, 12, 21))), _consecutive(ARDRA, (4, 3, 4, 3, 3, 3, 4, 3), _ASHT_LORDS),
    "v.17-20", "27-star form: Saturn's block of 4 loses Abhijit (see module docstring); Rahu's block is Uttarabhadra, Revati, Ashwini, Bharani")
_SHASH_LORDS = ("Jupiter", "Sun", "Mars", "Moon", "Mercury", "Venus", "Saturn", "Rahu")
SYSTEMS["shashtihayani"] = _blocks_system(
    list(zip(_SHASH_LORDS, (10, 10, 10, 6, 6, 6, 6, 6))), _consecutive(ASHWINI_, (3, 4, 3, 3, 4, 3, 3, 4), _SHASH_LORDS), "v.40-42")
NOT_NATIVE = {}
SUB_STARTS = ("own", "next")


def get_system(name):
    if name == "vimshottari":
        return None
    if name in NOT_NATIVE:
        raise NotImplementedError("%s has no native timeline: %s" % (name, NOT_NATIVE[name]))
    if name not in SYSTEMS:
        raise ValueError("unknown system %r; native: vimshottari, %s" % (name, ", ".join(SYSTEMS)))
    return SYSTEMS[name]


def start_lord(system, moon_deg):
    """(nakshatra index 0..26, index of the first lord, fraction of the nakshatra elapsed)."""
    s = get_system(system)
    nak, _, frac = v.moon_start(moon_deg)
    if s is None:
        return nak, nak % 9, frac
    n = len(s["lords"])
    if s.get("blocks"):
        star = Fraction(360, 27)
        for i, (_, first, size) in enumerate(s["blocks"]):
            if (nak - first) % 27 < size:
                elapsed = (Fraction(moon_deg) - first * star) % 360
                return nak, i, elapsed / (size * star)
        raise AssertionError("blocks must cover all 27 stars")
    if system == "yogini":
        idx = (nak + 1 + 3 - 1) % n      # remainder of (1-based star + 3) / 8; remainder 1 = first, 0 = last
    else:
        a, b = (s["anchor"], nak) if s["direction"] == "from" else (nak, s["anchor"])
        idx = ((b - a) % 27) % n         # inclusive count = diff + 1; count 1 = first lord
    return nak, idx, frac


def mahadashas(system, moon_deg, year_days=v.DEFAULT_YEAR_MODE, count=None):
    s = get_system(system)
    if s is None:
        return v.mahadashas(moon_deg, year_days, count or 9)
    yd = v.year_days_from(year_days)
    n = len(s["lords"])
    _, i0, frac = start_lord(system, moon_deg)
    tau = -frac * s["years"][s["lords"][i0]]
    out = []
    for k in range(count or n):
        lord = s["lords"][(i0 + k) % n]
        nxt = tau + s["years"][lord]
        if v.is_map(yd):
            out.append(Period((lord,), yd.days(tau), yd.days(nxt), tau, nxt, yd))
        else:
            out.append(Period((lord,), tau * yd, nxt * yd))
        tau = nxt
    return out


def children(system, parent, sub_start="own"):
    if sub_start not in SUB_STARTS:
        raise ValueError("sub_start must be 'own' or 'next'")
    s = get_system(system)
    if s is None:
        if sub_start != "own":
            raise ValueError("Vimshottari sub-periods always start with the parent's lord")
        return v.children(parent)
    n = len(s["lords"])
    i = s["lords"].index(parent.lord) + (sub_start == "next")
    tm = parent.tmap
    pos = parent.tau_start if tm is not None else parent.start
    span = (parent.tau_end - parent.tau_start) if tm is not None else parent.duration
    out = []
    for k in range(n):
        lord = s["lords"][(i + k) % n]
        nxt = pos + span * s["years"][lord] / s["total"]
        if tm is not None:
            out.append(Period(parent.path + (lord,), tm.days(pos), tm.days(nxt), pos, nxt, tm))
        else:
            out.append(Period(parent.path + (lord,), pos, nxt))
        pos = nxt
    return out


def _cycle_count(system, hi, yd):
    s = get_system(system)
    n, total = (9, 120) if s is None else (len(s["lords"]), s["total"])
    return n * (int(hi / (total * v.nominal_year_days(yd))) + 2)


def ladder_at(system, moon_deg, t, year_days=v.DEFAULT_YEAR_MODE, depth=3, sub_start="own"):
    if not 1 <= depth <= 6:
        raise ValueError("depth must be 1..6")
    t = to_fraction(t)
    if t < 0:
        raise ValueError("t must be on or after birth")
    yd = v.year_days_from(year_days)
    cur = next(p for p in mahadashas(system, moon_deg, yd, _cycle_count(system, t, yd)) if p.contains(t))
    out = [cur]
    for _ in range(depth - 1):
        cur = next(c for c in children(system, cur, sub_start) if c.contains(t))
        out.append(cur)
    return out


def find_periods(system, moon_deg, predicate, level, t_from, t_to, year_days=v.DEFAULT_YEAR_MODE, sub_start="own",
                 max_results=100000):
    if not 1 <= level <= 6:
        raise ValueError("level must be 1..6")
    lo, hi = to_fraction(t_from), to_fraction(t_to)
    if not 0 <= lo < hi:
        raise ValueError("need 0 <= start < end (days from birth)")
    yd = v.year_days_from(year_days)
    found, truncated = [], False

    def walk(p):
        nonlocal truncated
        if truncated or p.end <= lo or p.start >= hi:
            return
        if p.level == level:
            if predicate(p):
                if len(found) >= max_results:
                    truncated = True
                else:
                    found.append(p)
            return
        for c in children(system, p, sub_start):
            walk(c)

    for m in mahadashas(system, moon_deg, yd, _cycle_count(system, hi, yd)):
        walk(m)
        if truncated or m.start >= hi:
            break
    return {"periods": found, "truncated": truncated}


def system_lords(system):
    return v.LORDS if get_system(system) is None else get_system(system)["lords"]


# ---------- applicability audit ----------
CONDITIONAL = ("ashtottari", "shodashottari", "dwadashottari", "panchottari", "shatabdika", "chaturashiti_sama",
               "dwisaptati_sama", "shashtihayani", "shat_trimsha_sama")
NEAR_HORIZON_DEG = 1.5


def hora_of(lon):
    """Odd signs: first 15 deg Sun, then Moon. Even signs: first Moon, then Sun."""
    first_half = (lon % 30) < 15
    odd = ctx.sign_of(lon) % 2 == 0
    return "Sun" if first_half == odd else "Moon"


def dwadashamsa_sign(lon):
    return (ctx.sign_of(lon) + floor((lon % 30) * 2 / 5)) % 12


def applicability_audit(positions, lagna_lon):
    """Every reading of every conditional-dasha rule for one chart. Passing is necessary, not sufficient."""
    cx = ctx.Context(positions, lagna_lon)
    sun, moon = positions["Sun"]["lon"] % 360, positions["Moon"]["lon"] % 360
    asc = lagna_lon % 360
    rel = (sun - asc) % 360
    day = rel > 180                       # Sun's ecliptic point above the horizon (no refraction)
    horizon_gap = min(rel % 180, 180 - rel % 180)
    shukla = (moon - sun) % 360 < 180
    hora = hora_of(asc)
    house = lambda p: ctx.count_from(cx.lagna, cx.sign[p])
    lagna_lord = cx.house_lord(1)
    rahu_from_ll = ctx.count_from(cx.sign[lagna_lord], cx.sign["Rahu"])
    nav = ctx.navamsa_sign(asc)
    d12_cancer = dwadashamsa_sign(asc) == 3

    def row(readings, source, notes=None):
        vals = [r["passes"] for r in readings]
        return {"readings": readings, "verdict": "passes" if all(vals) else ("fails" if not any(vals) else "readings disagree"),
                "source": "BPHS ch.46 " + source, "notes": notes}

    def r(name, passes):
        return {"reading": name, "passes": bool(passes)}

    systems = {
        "ashtottari": row([r("v.17: Rahu not in lagna, and in a kendra/trikona from the lagna lord",
                             house("Rahu") != 1 and rahu_from_ll in (1, 4, 5, 7, 9, 10))], "v.17",
                          {"v23_extra_criterion (day+Krishna or night+Shukla), reported separately": bool(day != shukla)}),
        "shodashottari": row([r("Moon hora in Krishna paksha, or Sun hora in Shukla paksha",
                                (hora == "Moon" and not shukla) or (hora == "Sun" and shukla))], "v.24"),
        "dwadashottari": row([r("lagna in a Venus navamsa", nav in (1, 6))], "v.27",
                             "a vargottama variant is mentioned by some translations but is not coded"),
        "panchottari": row([r("lagna in Cancer dwadashamsa", d12_cancer),
                            r("Cancer lagna AND Cancer dwadashamsa", d12_cancer and cx.lagna == 3)], "v.29",
                           "verse text is defective; neither reading is confirmed"),
        "shatabdika": row([r("vargottama lagna", nav == cx.lagna)], "v.32"),
        "chaturashiti_sama": row([r("10th lord in the 10th", house(cx.house_lord(10)) == 10)], "v.35"),
        "dwisaptati_sama": row([r("lagna lord in the 7th, or 7th lord in the lagna",
                                  house(lagna_lord) == 7 or house(cx.house_lord(7)) == 1)], "v.38"),
        "shashtihayani": row([r("Sun in the lagna sign", house("Sun") == 1)], "v.40-41"),
        "shat_trimsha_sama": row([r("day birth with Sun hora, or night birth with Moon hora",
                                    (day and hora == "Sun") or (not day and hora == "Moon"))], "v.43"),
    }
    for name, e in systems.items():
        e["native_timeline"] = name in SYSTEMS
    warnings = []
    if horizon_gap < NEAR_HORIZON_DEG:
        warnings.append("Sun is %.2f deg from the horizon: day/night depends on the sunrise definition" % float(horizon_gap))
    return {"inputs": {"lagna_sign": ctx.SIGNS[cx.lagna], "lagna_hora": hora, "day_birth": day,
                       "paksha": "Shukla" if shukla else "Krishna", "sign_lordship": "traditional (no node co-lords)"},
            "systems": systems, "warnings": warnings,
            "note": "A passing condition is necessary, not sufficient: it does not show the system outranks Vimshottari."}
