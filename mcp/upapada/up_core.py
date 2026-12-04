"""Pure Jyotisha logic for Upapada Lagna (UL). No ephemeris, no I/O: sign arithmetic only.

Signs are integers 0..11 (0 = Aries/Mesha). Houses are counted 1..12.

Everything here is deterministic and unit-tested (see test/). Where schools differ, the choice is an explicit
option and the result carries a `trace` explaining what was done and why.

Sources for the rules implemented here (details in up_knowledge.py):
  * Jaimini Upadesa Sutras 1.1.28-31 (pada), 1.1.2-4 (rasi drishti), 1.1.5-10 (argala), 1.4 (Upapada).
  * Brihat Parasara Hora Sastra ch. 29 (bhava padas, exceptions) and ch. 30 (Upapada).
  * P.V.R. Narasimha Rao, "Vedic Astrology: An Integrated Approach" (arudha chapter, strength of planets).
  * Sanjay Rath, "Crux of Vedic Astrology" / Upadesa Sutras translation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

SIGNS_EN = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGNS_SA = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika", "Dhanu", "Makara", "Kumbha", "Meena"]
PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]

CLASSICAL_LORD = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter"]
SCORPIO, AQUARIUS = 7, 10
CO_LORD = {SCORPIO: ("Mars", "Ketu"), AQUARIUS: ("Saturn", "Rahu")}

EXALT = {"Sun": 0, "Moon": 1, "Mars": 9, "Mercury": 5, "Jupiter": 3, "Venus": 11, "Saturn": 6, "Rahu": 2, "Ketu": 8}
DEBIL = {p: (s + 6) % 12 for p, s in EXALT.items()}
# Rahu/Ketu: PVR's table treats Rahu as exalted in Taurus and Gemini (debilitated Scorpio/Sagittarius) and Ketu the reverse.
EXALT_SIGNS = {p: {s} for p, s in EXALT.items()}
DEBIL_SIGNS = {p: {s} for p, s in DEBIL.items()}
EXALT_SIGNS["Rahu"], DEBIL_SIGNS["Rahu"] = {1, 2}, {7, 8}
EXALT_SIGNS["Ketu"], DEBIL_SIGNS["Ketu"] = {7, 8}, {1, 2}
OWN = {"Sun": [4], "Moon": [3], "Mars": [0, 7], "Mercury": [2, 5], "Jupiter": [8, 11], "Venus": [1, 6], "Saturn": [9, 10], "Rahu": [10], "Ketu": [7]}
MOOLATRIKONA = {"Sun": 4, "Moon": 1, "Mars": 0, "Mercury": 5, "Jupiter": 8, "Venus": 6, "Saturn": 10, "Rahu": 5, "Ketu": 11}  # PVR table 6

NATURAL_MALEFICS = {"Sun", "Mars", "Saturn", "Rahu", "Ketu"}
NATURAL_BENEFICS_FIXED = {"Jupiter", "Venus"}

MOVABLE, FIXED, DUAL = "movable", "fixed", "dual"


class UpapadaError(ValueError):
    """Bad input to the Upapada engine."""


# ---------------------------------------------------------------------------------------------
# sign helpers
# ---------------------------------------------------------------------------------------------
def sign_index(value: Any) -> int:
    """Accept 0-11 ints, or names ('Aries', 'Mesha', 'ari', 'Sagittarius'...). Case-insensitive, prefix-tolerant."""
    if isinstance(value, bool):
        raise UpapadaError(f"Not a sign: {value!r}")
    if isinstance(value, int):
        if 0 <= value <= 11:
            return value
        raise UpapadaError(f"Sign index must be 0-11 (0 = Aries), got {value}")
    if isinstance(value, str):
        v = value.strip().lower()
        if v.isdigit():
            return sign_index(int(v))
        for i in range(12):
            if v in (SIGNS_EN[i].lower(), SIGNS_SA[i].lower()):
                return i
        alias = {"vrishabh": 1, "vrisha": 1, "karkataka": 3, "kark": 3, "thula": 6, "dhanus": 8, "kumbh": 10, "meen": 11, "sagit": 8, "scorp": 7, "capric": 9, "aquar": 10}
        if v in alias:
            return alias[v]
        if len(v) >= 3:
            hits = [i for i in range(12) if SIGNS_EN[i].lower().startswith(v) or SIGNS_SA[i].lower().startswith(v)]
            if len(hits) == 1:
                return hits[0]
    raise UpapadaError(f"Unknown sign: {value!r}. Use 0-11 or a name like 'Aries'/'Mesha'.")


def planet_name(value: str) -> str:
    v = str(value).strip().lower()
    for p in PLANETS:
        if p.lower() == v:
            return p
    alias = {"surya": "Sun", "ravi": "Sun", "chandra": "Moon", "mangal": "Mars", "kuja": "Mars", "budha": "Mercury", "guru": "Jupiter",
             "brihaspati": "Jupiter", "shukra": "Venus", "sukra": "Venus", "shani": "Saturn", "sani": "Saturn"}
    if v in alias:
        return alias[v]
    raise UpapadaError(f"Unknown planet: {value!r}")


def sg(i: int) -> str:
    return SIGNS_EN[i % 12]


def sgd(i: int) -> dict[str, Any]:
    return {"index": i % 12, "name": SIGNS_EN[i % 12], "sanskrit": SIGNS_SA[i % 12]}


def house_from(sign: int, base: int) -> int:
    """House number (1-12) of `sign` counted from `base` (base = house 1)."""
    return (sign - base) % 12 + 1


def sign_at(base: int, house: int) -> int:
    """Sign of the `house`-th house counted from `base`."""
    return (base + house - 1) % 12


def modality(sign: int) -> str:
    return (MOVABLE, FIXED, DUAL)[sign % 3]


def rasi_aspects(a: int, b: int) -> bool:
    """Jaimini rasi drishti: does sign `a` aspect sign `b`? (Jaimini Sutras 1.1.2-4.)

    Movable signs aspect fixed signs except the adjacent one; fixed aspect movable except the adjacent one;
    dual signs aspect the other dual signs. Aspect is mutual (symmetric).
    """
    if a == b:
        return False
    ma, mb = modality(a), modality(b)
    if ma == MOVABLE and mb == FIXED:
        return b != (a + 1) % 12
    if ma == FIXED and mb == MOVABLE:
        return b != (a - 1) % 12
    if ma == DUAL and mb == DUAL:
        return True
    return False


def signs_aspecting(sign: int) -> list[int]:
    return [s for s in range(12) if rasi_aspects(s, sign)]


# ---------------------------------------------------------------------------------------------
# chart container
# ---------------------------------------------------------------------------------------------
@dataclass
class Placement:
    sign: int
    deg: float = 15.0  # degrees within sign, 0-30
    retro: bool = False


@dataclass
class Chart:
    lagna: int
    planets: dict[str, Placement]
    lagna_deg: float = 15.0
    label: str = "rasi"
    meta: dict[str, Any] = field(default_factory=dict)

    def sign_of(self, planet: str) -> int:
        return self.planets[planet].sign

    def in_sign(self, sign: int, exclude: Optional[str] = None) -> list[str]:
        return [p for p in PLANETS if p in self.planets and self.planets[p].sign == sign and p != exclude]

    def validate(self) -> None:
        missing = [p for p in PLANETS if p not in self.planets]
        if missing:
            raise UpapadaError(f"Chart is missing planets: {missing}")


def chart_from_signs(lagna: Any, planets: dict[str, Any], label: str = "rasi") -> Chart:
    """Build a Chart from names -> sign (int/name) or (sign, degrees). Missing Ketu is derived 7th from Rahu."""
    lg = sign_index(lagna)
    out: dict[str, Placement] = {}
    for k, v in planets.items():
        name = planet_name(k)
        if isinstance(v, (tuple, list)):
            out[name] = Placement(sign_index(v[0]), float(v[1]) % 30 if len(v) > 1 else 15.0)
        elif isinstance(v, dict):
            out[name] = Placement(sign_index(v.get("sign")), float(v.get("deg", 15.0)) % 30, bool(v.get("retro", False)))
        else:
            out[name] = Placement(sign_index(v))
    if "Ketu" not in out and "Rahu" in out:
        out["Ketu"] = Placement((out["Rahu"].sign + 6) % 12, out["Rahu"].deg)
    if "Rahu" not in out and "Ketu" in out:
        out["Rahu"] = Placement((out["Ketu"].sign + 6) % 12, out["Ketu"].deg)
    c = Chart(lg, out, label=label)
    c.validate()
    return c


# ---------------------------------------------------------------------------------------------
# planetary strength helpers (used for the stronger-co-lord decision and analysis)
# ---------------------------------------------------------------------------------------------
def dignity(planet: str, sign: int) -> str:
    if sign in EXALT_SIGNS[planet]:
        return "exalted"
    if sign in DEBIL_SIGNS[planet]:
        return "debilitated"
    if sign == MOOLATRIKONA[planet]:
        return "moolatrikona"
    if sign in OWN[planet]:
        return "own"
    return "neutral"


def is_strong_dignity(planet: str, sign: int) -> bool:
    return dignity(planet, sign) in ("exalted", "moolatrikona", "own")


def advancement(chart: Chart, planet: str) -> float:
    """Degrees advanced in the sign; Rahu/Ketu are measured from the END of the sign (PVR; Jaimini)."""
    d = chart.planets[planet].deg
    return 30.0 - d if planet in ("Rahu", "Ketu") else d


def is_benefic(chart: Chart, planet: str) -> bool:
    """Natural benefic/malefic as taught by PVR ch.3: Jupiter, Venus benefic; Sun, Mars, Saturn, Rahu, Ketu malefic;
    Moon benefic when waxing (Sukla paksha); Mercury benefic unless joined by more malefics than benefics."""
    if planet in NATURAL_BENEFICS_FIXED:
        return True
    if planet in NATURAL_MALEFICS:
        return False
    if planet == "Moon":
        sun = chart.planets["Sun"]
        moon = chart.planets["Moon"]
        elong = ((moon.sign * 30 + moon.deg) - (sun.sign * 30 + sun.deg)) % 360
        return elong < 180
    if planet == "Mercury":
        mates = chart.in_sign(chart.sign_of("Mercury"), exclude="Mercury")
        mal = sum(1 for p in mates if p in NATURAL_MALEFICS or (p == "Moon" and not is_benefic(chart, "Moon")))
        ben = sum(1 for p in mates if p in NATURAL_BENEFICS_FIXED or (p == "Moon" and is_benefic(chart, "Moon")))
        return mal <= ben
    return False


def planets_influencing_sign(chart: Chart, sign: int) -> dict[str, list[str]]:
    """Planets that occupy `sign` and planets that aspect it by Jaimini rasi drishti (planet's sign aspects `sign`)."""
    occupy = chart.in_sign(sign)
    aspect = [p for p in PLANETS if p in chart.planets and rasi_aspects(chart.sign_of(p), sign)]
    return {"occupying": occupy, "aspecting": aspect}


# ---------------------------------------------------------------------------------------------
# lordship, including the Scorpio / Aquarius co-lord problem
# ---------------------------------------------------------------------------------------------
LORDSHIP_METHODS = ("stronger_colord", "classical")


def _colord_scores(chart: Chart, planet: str) -> dict[str, Any]:
    sign = chart.sign_of(planet)
    mates = chart.in_sign(sign, exclude=planet)
    helpers = [h for h in ("Jupiter", "Mercury", CLASSICAL_LORD[sign]) if h != planet]  # three separate factors (the dispositor counts even if it is Jupiter/Mercury)
    helper_count = 0
    for h in helpers:
        if h in chart.planets and (chart.sign_of(h) == sign or rasi_aspects(chart.sign_of(h), sign)):
            helper_count += 1
    return {
        "planet": planet,
        "sign": SIGNS_EN[sign],
        "conjunct_planets": len(mates),
        "jup_mer_lord_influence": helper_count,
        "dignity": dignity(planet, sign),
        "exalted": 1 if dignity(planet, sign) == "exalted" and sign not in OWN[planet] else (1 if dignity(planet, sign) == "exalted" else 0),
        "modality_rank": {DUAL: 3, FIXED: 2, MOVABLE: 1}[modality(sign)],
        "advancement": round(advancement(chart, planet), 4),
    }


def resolve_lord(chart: Chart, sign: int, method: str = "stronger_colord", override: Optional[str] = None) -> dict[str, Any]:
    """Return {'lord': planet, 'trace': [...]} for the lord of `sign`.

    method 'classical'       : Mars rules Scorpio, Saturn rules Aquarius (nodes never rule).
    method 'stronger_colord' : for Scorpio (Mars/Ketu) and Aquarius (Saturn/Rahu) take the STRONGER co-lord
                               (Jaimini; P.V.R. Narasimha Rao; Sanjay Rath). Rule order (PVR's list, as implemented by PyJHora and
                               verified against it in the tests):
        0. Basic rule: if exactly one co-lord sits in the sign itself, the OTHER one is the lord.
        1. The co-lord joined by MORE planets.
        2. Tie: the co-lord conjoined/aspected (rasi drishti) by more of {Jupiter, Mercury, lord of the sign it occupies}.
        3. Tie: the co-lord in EXALTATION (Rahu: Taurus/Gemini; Ketu: Scorpio/Sagittarius) when the other is not.
        4. Tie: the co-lord in a dual sign > fixed > movable.
        5. Tie: higher advancement in sign (Rahu/Ketu from the end of the sign).
        6. Still tied: the classical lord (Mars / Saturn).
    `override` forces a specific planet (must be one of the two co-lords of a dual-lord sign).
    Note: one published reading adds own-sign/moolatrikona next to exaltation in step 3; the engine follows the exalted-only reading.
    """
    if method not in LORDSHIP_METHODS:
        raise UpapadaError(f"lordship method must be one of {LORDSHIP_METHODS}")
    classical = CLASSICAL_LORD[sign]
    if sign not in CO_LORD:
        if override and planet_name(override) != classical:
            raise UpapadaError(f"{SIGNS_EN[sign]} has a single lord ({classical}); override '{override}' is invalid.")
        return {"lord": classical, "co_lords": None, "trace": [f"{SIGNS_EN[sign]} has a single lord: {classical}."]}
    a, b = CO_LORD[sign]
    trace: list[str] = [f"{SIGNS_EN[sign]} has two lords: {a} and {b}."]
    if override:
        o = planet_name(override)
        if o not in (a, b):
            raise UpapadaError(f"Override '{override}' is not a lord of {SIGNS_EN[sign]} (use {a} or {b}).")
        trace.append(f"Lord forced by caller: {o}.")
        return {"lord": o, "co_lords": [a, b], "trace": trace}
    if method == "classical":
        trace.append(f"Classical lordship in use: {classical} (nodes are not sign lords).")
        return {"lord": classical, "co_lords": [a, b], "trace": trace}

    in_sign = [p for p in (a, b) if chart.sign_of(p) == sign]
    if len(in_sign) == 1:
        other = b if in_sign[0] == a else a
        trace.append(f"Basic rule: {in_sign[0]} sits in {SIGNS_EN[sign]} itself, so the other co-lord {other} is the lord.")
        return {"lord": other, "co_lords": [a, b], "trace": trace}
    if len(in_sign) == 2:
        trace.append(f"Both co-lords sit in {SIGNS_EN[sign]} (the count to the lord is 1 either way, so the pada is unaffected); continuing the rules for labelling.")

    sa, sb = _colord_scores(chart, a), _colord_scores(chart, b)
    if len(in_sign) == 0:
        trace.append(f"Neither co-lord is in the sign. {a}: {sa['sign']} ({sa['dignity']}), {b}: {sb['sign']} ({sb['dignity']}).")
    steps = [
        ("conjunct_planets", "joined by more planets"),
        ("jup_mer_lord_influence", "conjoined/aspected by more of Jupiter, Mercury and the lord of its sign"),
        ("exalted", "in exaltation while the other is not"),
        ("modality_rank", "in a dual sign (dual > fixed > movable)"),
        ("advancement", "more advanced in its sign (nodes counted from the end)"),
    ]
    for key, label in steps:
        va, vb = sa[key], sb[key]
        if va == vb:
            trace.append(f"Rule '{label}': tie ({va}).")
            continue
        win = a if va > vb else b
        trace.append(f"Rule '{label}': {a}={va} vs {b}={vb} -> {win} is stronger.")
        return {"lord": win, "co_lords": [a, b], "trace": trace, "scores": {a: sa, b: sb}}
    trace.append(f"All rules tie; falling back to the classical lord {classical}.")
    return {"lord": classical, "co_lords": [a, b], "trace": trace, "scores": {a: sa, b: sb}}


# ---------------------------------------------------------------------------------------------
# arudha (pada) computation
# ---------------------------------------------------------------------------------------------
EXCEPTION_POLICIES = ("classical", "none")


def arudha_sign(house_sign: int, lord_sign: int, exceptions: str = "classical") -> dict[str, Any]:
    """Arudha (pada) of the house in `house_sign` whose lord sits in `lord_sign`.

    Count from the house to its lord (both inclusive) = n. Count n again from the lord (both inclusive) = raw pada.
    Exception (BPHS 29.4-5, Jaimini 1.1.30-31, PVR, Rath): if the raw pada falls in the house itself (1st) or in its
    7th, take the 10th from that raw pada. In effect:
        lord in house 1 or 7 from the house  -> pada is the 10th from the house;
        lord in house 4 or 10 from the house -> pada is the 4th from the house.
    exceptions='none' reproduces the school (K.N. Rao) that ignores the exception.
    """
    if exceptions not in EXCEPTION_POLICIES:
        raise UpapadaError(f"exceptions must be one of {EXCEPTION_POLICIES}")
    n = (lord_sign - house_sign) % 12 + 1
    raw = (lord_sign + n - 1) % 12
    d = (raw - house_sign) % 12 + 1  # house number of raw pada counted from the house
    exception_applied = None
    final = raw
    if exceptions == "classical" and d in (1, 7):
        final = (raw + 9) % 12
        exception_applied = "raw pada fell in the house itself" if d == 1 else "raw pada fell in the 7th from the house"
    return {
        "house_sign": house_sign,
        "lord_sign": lord_sign,
        "count_to_lord": n,
        "raw_pada": raw,
        "raw_pada_house_from_source": d,
        "exception": exception_applied,
        "pada": final,
        "pada_house_from_source": (final - house_sign) % 12 + 1,
    }


def bhava_pada(chart: Chart, house: int, lordship: str = "stronger_colord", exceptions: str = "classical",
               lord_override: Optional[str] = None, base: Optional[int] = None) -> dict[str, Any]:
    """Arudha of house number `house` (1-12) counted from `base` (default: the lagna). A1 = Arudha Lagna, A7 = Darapada, A12 = Upapada.
    Passing the Moon's or Sun's sign as `base` gives the Chandra / Surya arudhas."""
    if not 1 <= house <= 12:
        raise UpapadaError("house must be 1-12")
    hs = sign_at(chart.lagna if base is None else base, house)
    res = resolve_lord(chart, hs, lordship, lord_override)
    lord = res["lord"]
    lord_sign = chart.sign_of(lord)
    ar = arudha_sign(hs, lord_sign, exceptions)
    return {
        "house": house,
        "label": f"A{house}",
        "house_sign": sgd(hs),
        "lord": lord,
        "lord_selection": res["trace"],
        "lord_sign": sgd(lord_sign),
        "lord_house_from_house": (lord_sign - hs) % 12 + 1,
        "count_to_lord": ar["count_to_lord"],
        "raw_pada": sgd(ar["raw_pada"]),
        "exception_applied": ar["exception"],
        "pada": sgd(ar["pada"]),
        "pada_index": ar["pada"],
        "pada_house_from_lagna": house_from(ar["pada"], chart.lagna),
    }


ARUDHA_NAMES = {
    1: "Arudha Lagna (AL / pada)", 2: "Dhana pada (A2)", 3: "Vikrama pada (A3)", 4: "Matri pada (A4)", 5: "Mantra / Putra pada (A5)",
    6: "Roga / Shatru pada (A6)", 7: "Dara pada (A7, Darapada)", 8: "Mrityu pada (A8)", 9: "Pitri / Bhagya pada (A9)",
    10: "Rajya / Karma pada (A10)", 11: "Labha pada (A11)", 12: "Upapada Lagna (UL / A12)",
}


def all_padas(chart: Chart, lordship: str = "stronger_colord", exceptions: str = "classical") -> list[dict[str, Any]]:
    out = []
    for h in range(1, 13):
        r = bhava_pada(chart, h, lordship, exceptions)
        r["name"] = ARUDHA_NAMES[h]
        out.append(r)
    return out


def upapada(chart: Chart, lordship: str = "stronger_colord", exceptions: str = "classical", lord_override: Optional[str] = None) -> dict[str, Any]:
    r = bhava_pada(chart, 12, lordship, exceptions, lord_override)
    r["name"] = ARUDHA_NAMES[12]
    return r


def ul_table(exceptions: str = "classical") -> dict[str, Any]:
    """UL house-from-lagna for every (lagna, house-of-12th-lord) pair, using classical single lords only.

    Pure arithmetic: the 12th lord's house (1-12 from lagna) fully determines the UL house. Returns a dict
    {12th_lord_house: UL_house_from_lagna} which is the same for every lagna.
    """
    res = {}
    for lh in range(1, 13):
        # 12th house sign index 11 when lagna=0; lord in house lh -> sign lh-1
        a = arudha_sign(11, lh - 1, exceptions)
        res[lh] = (a["pada"] - 0) % 12 + 1
    return res


# ---------------------------------------------------------------------------------------------
# Argala (Jaimini Sutras 1.1.5-10; BPHS ch.31)
# ---------------------------------------------------------------------------------------------
ARGALA_HOUSES = {2: 12, 4: 10, 11: 3}  # argala house -> virodha (obstructing) house
SECONDARY_ARGALA = {5: 9}  # trikona (Jaimini 1.1.9 'pragvastrikone'; Parasara 5th as secondary)


def sign_at_reverse(base: int, house: int) -> int:
    """Sign of the `house`-th house counted BACKWARD (zodiacally reversed) from `base` - used for Ketu's argala."""
    return (base - house + 1) % 12


def argala_on(chart: Chart, ref_sign: int, include_secondary: bool = True, reverse: Optional[bool] = None) -> dict[str, Any]:
    """Argala (intervention) on `ref_sign`.

    Forward counting (Jaimini 1.1.5-9): planets in the 2nd, 4th, 11th (and 5th, secondary) from the reference give argala;
    planets in the 12th, 10th, 3rd (and 9th) respectively obstruct (virodha). Obstruction stands unless the obstructors are
    fewer or weaker (1.1.8) - here: it stands if obstructing planets >= argala planets. Malefics in the 3rd give a bad argala
    only if there are more than two (1.1.6, Rao's translation).

    Ketu (Jaimini 1.1.10, 'viparitam ketoh'): for a sign occupied by Ketu the argala and its obstruction are reckoned in REVERSE
    order, i.e. the signs counted backward: the 12th, 10th, 3rd (forward) give argala and the 2nd, 4th, 11th obstruct them; the
    9th (forward) is the secondary argala, countered by the 5th. `reverse=None` applies this automatically when Ketu occupies
    `ref_sign`; pass True/False to force. Only Ketu is reversed (Jaimini names only Ketu; BPHS commentary is ambiguous about Rahu).
    The malefic-3rd 'papa argala' is not evaluated for a reversed reference (the sources say malefics in the 3rd and 8th from
    Ketu do not form it).
    """
    if reverse is None:
        reverse = "Ketu" in chart.in_sign(ref_sign)
    pos = sign_at_reverse if reverse else sign_at
    items = []
    spec = dict(ARGALA_HOUSES)
    if include_secondary:
        spec.update(SECONDARY_ARGALA)
    for h, vh in sorted(spec.items()):
        s_arg = pos(ref_sign, h)
        s_obs = pos(ref_sign, vh)
        arg = chart.in_sign(s_arg)
        obs = chart.in_sign(s_obs)
        if arg:
            blocked = len(obs) >= len(arg)
            items.append({
                "type": "primary" if h in ARGALA_HOUSES else "secondary",
                "house_from_reference": h,
                "counted": "reverse (Ketu)" if reverse else "forward",
                "actual_house_forward": house_from(s_arg, ref_sign),
                "sign": SIGNS_EN[s_arg],
                "planets": arg,
                "obstructing_house": vh,
                "obstructing_sign": SIGNS_EN[s_obs],
                "obstructing_planets": obs,
                "obstructed": blocked,
                "effective": not blocked,
                "nature": "benefic" if all(is_benefic(chart, p) for p in arg) else ("malefic" if all(not is_benefic(chart, p) for p in arg) else "mixed"),
            })
    if not reverse:
        s3 = sign_at(ref_sign, 3)
        mal3 = [p for p in chart.in_sign(s3) if not is_benefic(chart, p)]
        if len(mal3) >= 3:
            items.append({"type": "papa (malefic) argala", "house_from_reference": 3, "counted": "forward", "actual_house_forward": 3, "sign": SIGNS_EN[s3],
                          "planets": mal3, "obstructing_house": 11, "obstructing_planets": chart.in_sign(sign_at(ref_sign, 11)), "obstructed": False,
                          "effective": True, "nature": "malefic"})
    return {"reference_sign": SIGNS_EN[ref_sign], "reversed_for_ketu": reverse, "argalas": items,
            "note": ("Ketu occupies the reference sign: argala counted in reverse (Jaimini 1.1.10)." if reverse else
                     "Forward counting. If Ketu occupied the reference sign the order would be reversed (Jaimini 1.1.10).")}


# ---------------------------------------------------------------------------------------------
# Navamsa & chara karakas
# ---------------------------------------------------------------------------------------------
def navamsa_sign(sign: int, deg: float) -> int:
    """D-9 sign. Fire signs start at Aries, earth at Capricorn, air at Libra, water at Cancer (PVR 6.2.9)."""
    part = min(int(deg // (30.0 / 9.0)), 8)
    start = {0: 0, 1: 9, 2: 6, 3: 3}[sign % 4]
    return (start + part) % 12


def navamsa_chart(chart: Chart) -> Chart:
    pl = {p: Placement(navamsa_sign(v.sign, v.deg), (v.deg * 9) % 30, v.retro) for p, v in chart.planets.items()}
    lag = navamsa_sign(chart.lagna, chart.lagna_deg)
    return Chart(lag, pl, (chart.lagna_deg * 9) % 30, label="navamsa (D9)")


def chara_karakas(chart: Chart, scheme: int = 7) -> list[dict[str, Any]]:
    """Jaimini chara karakas by advancement in sign (Rahu counted from the end of its sign in the 8-karaka scheme).

    scheme 7: Sun..Saturn -> AK, AmK, BK, MK, PK, GK, DK.   scheme 8: adds Rahu -> AK, AmK, BK, MK, PiK, PK, GK, DK.
    """
    names7 = ["Atmakaraka", "Amatyakaraka", "Bhratrikaraka", "Matrikaraka", "Putrakaraka", "Gnatikaraka", "Darakaraka"]
    names8 = ["Atmakaraka", "Amatyakaraka", "Bhratrikaraka", "Matrikaraka", "Pitrikaraka", "Putrakaraka", "Gnatikaraka", "Darakaraka"]
    if scheme not in (7, 8):
        raise UpapadaError("karaka scheme must be 7 or 8")
    pool = PLANETS[:7] + (["Rahu"] if scheme == 8 else [])
    ranked = sorted(pool, key=lambda p: advancement(chart, p), reverse=True)
    names = names7 if scheme == 7 else names8
    return [{"karaka": n, "planet": p, "sign": SIGNS_EN[chart.sign_of(p)], "advancement_deg": round(advancement(chart, p), 4)} for n, p in zip(names, ranked)]


# ---------------------------------------------------------------------------------------------
# relationship vocabulary between two signs
# ---------------------------------------------------------------------------------------------
REL_NAMES = {1: "same sign (1/1)", 2: "2/12", 3: "3/11", 4: "4/10 (kendra)", 5: "5/9 (trine)", 6: "6/8 (shadashtaka)", 7: "1/7 (opposition)"}


def pair_relation(a: int, b: int) -> dict[str, Any]:
    """Relationship of sign b counted from sign a, as the mutual axis name (e.g. 2/12, 6/8)."""
    h = (b - a) % 12 + 1
    axis = {1: "1/1", 2: "2/12", 3: "3/11", 4: "4/10", 5: "5/9", 6: "6/8", 7: "1/7", 8: "6/8", 9: "5/9", 10: "4/10", 11: "3/11", 12: "2/12"}[h]
    return {"house_of_b_from_a": h, "house_of_a_from_b": (a - b) % 12 + 1, "axis": axis,
            "class": {"1/1": "conjunct", "1/7": "opposition", "4/10": "kendra", "5/9": "trine", "6/8": "dusthana-pair (6/8)", "2/12": "2/12 pair", "3/11": "3/11 pair"}[axis]}
