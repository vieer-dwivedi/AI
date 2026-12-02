"""Pure-logic core of the Arudha Lagna MCP: Jaimini / Parashara arudha (pada) mathematics.

No ephemeris and no I/O in this module: everything works on a `Chart` made of sign numbers (0 = Aries ... 11 = Pisces)
and in-sign degrees, so every rule can be unit-tested exactly and re-used for any divisional chart.

Sources the rules follow (see README.md for the full list):
  * Jaimini Upadesa Sutras 1.1 (rashi drishti, argala, padas) with Sanjay Rath's commentary
  * Brihat Parashara Hora Shastra ch. 29 (padas / arudhas), ch. 30 (upapada), ch. 31 (argala)
  * P.V.R. Narasimha Rao, "Vedic Astrology: An Integrated Approach" (stronger co-lord rules)
  * K.N. Rao / Sanjay Rath / PVR conventions for Scorpio-Aquarius co-lordship
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

# ---------------------------------------------------------------------------------------------------------
# names and tables
# ---------------------------------------------------------------------------------------------------------
SIGNS_EN = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGNS_SA = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika", "Dhanu", "Makara", "Kumbha", "Meena"]
SIGN_ABBR = ["Ar", "Ta", "Ge", "Cn", "Le", "Vi", "Li", "Sc", "Sg", "Cp", "Aq", "Pi"]

SUN, MOON, MARS, MERCURY, JUPITER, VENUS, SATURN, RAHU, KETU = range(9)
PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
PLANET_ABBR = ["Su", "Mo", "Ma", "Me", "Ju", "Ve", "Sa", "Ra", "Ke"]
_PLANET_ALIASES = {
    "surya": SUN, "ravi": SUN, "chandra": MOON, "soma": MOON, "mangal": MARS, "kuja": MARS, "bhauma": MARS, "budha": MERCURY,
    "guru": JUPITER, "brihaspati": JUPITER, "shukra": VENUS, "sukra": VENUS, "shani": SATURN, "sani": SATURN,
}

MOVABLE = (0, 3, 6, 9)
FIXED = (1, 4, 7, 10)
DUAL = (2, 5, 8, 11)

# classical single lord of every sign (Scorpio=Mars, Aquarius=Saturn). Rahu/Ketu co-lordship is handled separately.
CLASSICAL_LORD = [MARS, VENUS, MERCURY, MOON, SUN, MERCURY, VENUS, MARS, JUPITER, SATURN, SATURN, JUPITER]
# signs a graha owns (Jaimini: Rahu owns Aquarius, Ketu owns Scorpio as co-lords)
OWNED_SIGNS: dict[int, list[int]] = {
    SUN: [4], MOON: [3], MARS: [0, 7], MERCURY: [2, 5], JUPITER: [8, 11], VENUS: [1, 6], SATURN: [9, 10], RAHU: [10], KETU: [7],
}
EXALT_SIGNS: dict[int, list[int]] = {
    SUN: [0], MOON: [1], MARS: [9], MERCURY: [5], JUPITER: [3], VENUS: [11], SATURN: [6], RAHU: [1, 2], KETU: [7, 8],
}
DEBIL_SIGNS: dict[int, list[int]] = {
    SUN: [6], MOON: [7], MARS: [3], MERCURY: [11], JUPITER: [9], VENUS: [5], SATURN: [0], RAHU: [7, 8], KETU: [1, 2],
}
MOOLATRIKONA_SIGN = {SUN: 4, MOON: 1, MARS: 0, MERCURY: 5, JUPITER: 8, VENUS: 6, SATURN: 10}
NATURAL_FRIENDS = {
    SUN: {MOON, MARS, JUPITER}, MOON: {SUN, MERCURY}, MARS: {SUN, MOON, JUPITER}, MERCURY: {SUN, VENUS},
    JUPITER: {SUN, MOON, MARS}, VENUS: {MERCURY, SATURN}, SATURN: {MERCURY, VENUS},
}
NATURAL_ENEMIES = {
    SUN: {VENUS, SATURN}, MOON: set(), MARS: {MERCURY}, MERCURY: {MOON}, JUPITER: {MERCURY, VENUS}, VENUS: {SUN, MOON},
    SATURN: {SUN, MOON, MARS},
}
NATURAL_MALEFICS = {SUN, MARS, SATURN, RAHU, KETU}

BHAVA_PADA_INFO: dict[int, dict[str, Any]] = {
    1: {"label": "A1", "name": "Arudha Lagna (Pada Lagna)", "aliases": ["Lagna Pada", "Tanu Pada", "AL"], "signifies": "public image / how the self is perceived"},
    2: {"label": "A2", "name": "Dhana Pada", "aliases": ["Dhanarudha"], "signifies": "perceived wealth, family, speech"},
    3: {"label": "A3", "name": "Vikrama Pada", "aliases": ["Bhratri Pada", "Sahaja Pada"], "signifies": "perceived courage, siblings, efforts"},
    4: {"label": "A4", "name": "Matri Pada", "aliases": ["Sukha Pada"], "signifies": "perceived home, mother, comforts, property"},
    5: {"label": "A5", "name": "Mantra Pada", "aliases": ["Putra Pada"], "signifies": "perceived intelligence, advisory role, children"},
    6: {"label": "A6", "name": "Shatru Pada", "aliases": ["Roga Pada (some texts)"], "signifies": "perceived enemies, litigation, service, debts"},
    7: {"label": "A7", "name": "Dara Pada", "aliases": ["Kalatra Pada"], "signifies": "perceived partnerships, public dealings, spouse"},
    8: {"label": "A8", "name": "Mrityu Pada", "aliases": ["Randhra Pada", "Roga Pada (Rath)"], "signifies": "perceived obstacles, hidden matters, transformation"},
    9: {"label": "A9", "name": "Bhagya Pada", "aliases": ["Pitri Pada", "Dharma Pada"], "signifies": "perceived fortune, dharma, father, teachers"},
    10: {"label": "A10", "name": "Rajya Pada", "aliases": ["Karma Pada"], "signifies": "perceived status, profession, authority"},
    11: {"label": "A11", "name": "Labha Pada", "aliases": ["Labharudha"], "signifies": "perceived gains, networks, fulfilment of desires"},
    12: {"label": "A12", "name": "Upapada Lagna (UL)", "aliases": ["Gauna Pada", "Vyaya Pada", "Moksha Pada", "UL"], "signifies": "marriage / the spouse and the family one marries into"},
}

DIGNITY_RANK = {"exalted": 6, "own": 5, "friend": 4, "neutral": 3, "enemy": 2, "debilitated": 1}


# ---------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------
class ArudhaError(ValueError):
    """Bad input or an impossible request. Surfaced to the MCP client as a tool error."""


def sign_ref(i: int) -> dict[str, Any]:
    i %= 12
    return {"index": i, "number": i + 1, "name": SIGNS_EN[i], "sanskrit": SIGNS_SA[i], "abbr": SIGN_ABBR[i]}


def parse_sign(value: Any) -> int:
    """Sign name (English / Sanskrit / abbreviation) or sign number 1..12 (Aries = 1) -> index 0..11."""
    if isinstance(value, bool):
        raise ArudhaError(f"Not a sign: {value!r}")
    if isinstance(value, int):
        if 1 <= value <= 12:
            return value - 1
        raise ArudhaError(f"Sign number must be 1..12 (Aries=1), got {value}")
    text = str(value).strip().lower()
    if text.isdigit():
        return parse_sign(int(text))
    for i in range(12):
        if text in (SIGNS_EN[i].lower(), SIGNS_SA[i].lower(), SIGN_ABBR[i].lower()):
            return i
    extra = {"sagittarius": 8, "dhanus": 8, "dhanu": 8, "cancer": 3, "kataka": 3, "karkata": 3, "karka": 3, "mina": 11, "meena": 11,
             "mesh": 0, "vrishchika": 7, "vrischika": 7, "simha": 4, "kanya": 5, "tula": 6, "makara": 9, "kumbha": 10}
    if text in extra:
        return extra[text]
    raise ArudhaError(f"Unknown sign {value!r}. Use e.g. 'Aries', 'Mesha', 'Ar' or a number 1-12.")


def parse_planet(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        if 0 <= value <= 8:
            return value
        raise ArudhaError(f"Planet id must be 0..8 (Sun..Ketu), got {value}")
    text = str(value).strip().lower()
    for i in range(9):
        if text in (PLANETS[i].lower(), PLANET_ABBR[i].lower()):
            return i
    if text in _PLANET_ALIASES:
        return _PLANET_ALIASES[text]
    raise ArudhaError(f"Unknown planet {value!r}. Use Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu or Ketu.")


def house_from(base: int, sign: int) -> int:
    """House number (1..12) of `sign` counted from `base` (base itself is house 1)."""
    return (sign - base) % 12 + 1


def sign_at(base: int, house: int) -> int:
    """Sign of the `house`-th house counted from `base`."""
    return (base + house - 1) % 12


def modality(sign: int) -> str:
    return "movable" if sign in MOVABLE else "fixed" if sign in FIXED else "dual"


def is_odd_sign(sign: int) -> bool:
    """Aries, Gemini, Leo ... are 'odd' signs (index is even)."""
    return sign % 2 == 0


def _floor(x: float) -> int:
    return math.floor(x + 1e-9)


def r4(x: float) -> float:
    return round(float(x), 4)


def relation_kind(h: int) -> list[str]:
    """Classical relationship labels of a pair separated by house count `h` (1..12)."""
    kinds = []
    if h == 1:
        kinds.append("same sign")
    if h in (4, 7, 10):
        kinds.append("kendra")
    if h in (5, 9):
        kinds.append("trikona")
    if h in (3, 11):
        kinds.append("3/11 (upachaya link)")
    if h in (6, 8):
        kinds.append("6/8 (shashtashtaka)")
    if h in (2, 12):
        kinds.append("2/12 (dwirdwadasha)")
    if h == 7:
        kinds.append("opposition")
    return kinds


def mutual_relation(a: int, b: int) -> dict[str, Any]:
    """How sign `b` stands from sign `a` and `a` from `b` (e.g. 3/11 each way)."""
    ab = house_from(a, b)
    ba = house_from(b, a)
    return {"b_from_a": ab, "a_from_b": ba, "kinds": relation_kind(ab), "pair": f"{ab}/{ba}"}


# ---------------------------------------------------------------------------------------------------------
# chart model
# ---------------------------------------------------------------------------------------------------------
@dataclass
class PlanetPos:
    sign: int
    deg: float = 15.0  # degrees inside the sign, 0 <= deg < 30
    retro: bool = False

    @property
    def lon(self) -> float:
        return self.sign * 30.0 + self.deg


@dataclass
class Chart:
    """One rasi-type chart (D1 or any varga). `planets` must hold all nine grahas (ids 0..8)."""

    lagna: int
    planets: dict[int, PlanetPos]
    lagna_deg: float = 15.0
    varga: int = 1
    label: str = "D1"

    def __post_init__(self) -> None:
        self.lagna %= 12
        for p in range(9):
            if p not in self.planets:
                raise ArudhaError(f"Chart is missing {PLANETS[p]}")

    def sign_of(self, p: int) -> int:
        return self.planets[p].sign

    def occupants(self, sign: int, exclude: Iterable[int] = ()) -> list[int]:
        ex = set(exclude)
        return [p for p in range(9) if self.planets[p].sign == sign and p not in ex]

    def conjunct_with(self, p: int) -> list[int]:
        return [q for q in range(9) if q != p and self.planets[q].sign == self.planets[p].sign]

    def lon(self, p: int) -> float:
        return self.planets[p].lon

    def is_waxing_moon(self) -> bool:
        return (self.planets[MOON].lon - self.planets[SUN].lon) % 360.0 < 180.0

    def to_signs(self) -> dict[str, int]:
        return {PLANETS[p]: self.planets[p].sign for p in range(9)}


def chart_from_signs(lagna: Any, planet_signs: dict[str, Any], degrees: Optional[dict[str, float]] = None) -> Chart:
    """Build a Chart from sign names/numbers, e.g. chart_from_signs('Gemini', {'Sun': 'Leo', ...}).

    Rahu/Ketu may be omitted when only one is given: the other is placed in the opposite sign.
    """
    degrees = degrees or {}
    given: dict[int, int] = {}
    for name, s in planet_signs.items():
        given[parse_planet(name)] = parse_sign(s)
    if RAHU in given and KETU not in given:
        given[KETU] = (given[RAHU] + 6) % 12
    if KETU in given and RAHU not in given:
        given[RAHU] = (given[KETU] + 6) % 12
    missing = [PLANETS[p] for p in range(9) if p not in given]
    if missing:
        raise ArudhaError(f"Missing planets: {', '.join(missing)}")
    deg_by_id = {parse_planet(k): float(v) for k, v in degrees.items()}
    pos = {}
    for p in range(9):
        d = deg_by_id.get(p, 15.0)
        if not (0 <= d < 30):
            raise ArudhaError(f"Degree for {PLANETS[p]} must be within 0..30 (in-sign degrees), got {d}")
        pos[p] = PlanetPos(given[p], d)
    return Chart(parse_sign(lagna), pos, lagna_deg=float(deg_by_id.get(-1, 15.0)))


# ---------------------------------------------------------------------------------------------------------
# dignity / nature
# ---------------------------------------------------------------------------------------------------------
def dignity(p: int, sign: int) -> str:
    """exalted / debilitated / own / friend / neutral / enemy of graha `p` in `sign` (natural relationships)."""
    if sign in EXALT_SIGNS.get(p, []):
        return "exalted"
    if sign in DEBIL_SIGNS.get(p, []):
        return "debilitated"
    if sign in OWNED_SIGNS.get(p, []):
        return "own"
    if p in (RAHU, KETU):
        return "neutral"
    lord = CLASSICAL_LORD[sign]
    if lord == p:
        return "own"
    if lord in NATURAL_FRIENDS.get(p, set()):
        return "friend"
    if lord in NATURAL_ENEMIES.get(p, set()):
        return "enemy"
    return "neutral"


def is_benefic(chart: Chart, p: int) -> bool:
    """Natural benefic / malefic. Moon: waxing = benefic. Mercury: benefic unless joined by Mars, Saturn, Rahu or Ketu."""
    if p in (JUPITER, VENUS):
        return True
    if p == MOON:
        return chart.is_waxing_moon()
    if p == MERCURY:
        return not any(q in (MARS, SATURN, RAHU, KETU) for q in chart.conjunct_with(MERCURY))
    return False


def nature_label(chart: Chart, p: int) -> str:
    return "benefic" if is_benefic(chart, p) else "malefic"


# ---------------------------------------------------------------------------------------------------------
# Jaimini rashi drishti (sign aspects)
# ---------------------------------------------------------------------------------------------------------
def rashi_drishti_targets(sign: int) -> list[int]:
    """Signs aspected by `sign` (Jaimini Upadesa Sutras 1.1.2-3): movable -> fixed except the adjacent one,
    fixed -> movable except the adjacent one, dual -> the other dual signs."""
    sign %= 12
    if sign in MOVABLE:
        return [f for f in FIXED if f != (sign + 1) % 12]
    if sign in FIXED:
        return [m for m in MOVABLE if m != (sign - 1) % 12]
    return [d for d in DUAL if d != sign]


def signs_aspecting(sign: int) -> list[int]:
    return [s for s in range(12) if sign in rashi_drishti_targets(s)]


def planets_aspecting_sign(chart: Chart, sign: int) -> list[int]:
    """Grahas whose sign casts rashi drishti on `sign` (planets in the same sign are conjunct, not aspecting)."""
    srcs = set(signs_aspecting(sign))
    return [p for p in range(9) if chart.planets[p].sign in srcs]


def planets_aspected_from(chart: Chart, sign: int) -> list[int]:
    tg = set(rashi_drishti_targets(sign))
    return [p for p in range(9) if chart.planets[p].sign in tg]


def influences_on_sign(chart: Chart, sign: int) -> dict[str, list[int]]:
    """Grahas occupying and grahas aspecting (rashi drishti) a sign."""
    return {"occupying": chart.occupants(sign), "aspecting": planets_aspecting_sign(chart, sign)}


# ---------------------------------------------------------------------------------------------------------
# strength rules: stronger of two co-lords (Mars/Ketu, Saturn/Rahu) and stronger of two owned signs
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Decision:
    winner: Optional[int]
    rule: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    tie: bool = False


def _advancement(chart: Chart, p: int) -> float:
    """Degrees advanced in the sign; Rahu/Ketu are retrograde so 30 - degrees (Jaimini)."""
    d = chart.planets[p].deg
    return 30.0 - d if p in (RAHU, KETU) else d


def is_exalted_strict(p: int, sign: int) -> bool:
    """Exalted and not also in its own sign (Mercury in Virgo counts as own sign, as in JHora)."""
    return sign in EXALT_SIGNS[p] and sign not in OWNED_SIGNS[p]


def _mercury_jupiter_dispositor_influence(chart: Chart, sign: int, exclude: Optional[int] = None) -> int:
    """How many of the list [Mercury, Jupiter, dispositor of `sign`] occupy or rashi-aspect `sign`.
    The list is counted with multiplicity: when the dispositor is Mercury or Jupiter that planet counts twice (JHora/PVR convention)."""
    cands = [MERCURY, JUPITER, CLASSICAL_LORD[sign]]
    asp = set(planets_aspecting_sign(chart, sign))
    occ = set(chart.occupants(sign))
    if exclude is not None:
        occ.discard(exclude)
    return sum(1 for c in cands if c in asp or c in occ)


def _co_lord_keys(chart: Chart, home_sign: int, duration_fn: Optional[Callable[[int], float]] = None) -> list[tuple[str, Callable[[int], float]]]:
    def outside(p: int) -> float:
        return 0 if chart.planets[p].sign == home_sign else 1

    def conj(p: int) -> float:
        return len(chart.conjunct_with(p))

    def infl(p: int) -> float:
        return _mercury_jupiter_dispositor_influence(chart, chart.planets[p].sign, exclude=p)

    def exalted(p: int) -> float:
        return 1 if is_exalted_strict(p, chart.planets[p].sign) else 0

    def mod(p: int) -> float:
        s = chart.planets[p].sign
        return 3 if s in DUAL else 2 if s in FIXED else 1

    def adv(p: int) -> float:
        return _advancement(chart, p)

    keys = [
        ("one co-lord is inside the sign, the other outside (outside one is the lord)", outside),
        ("more planets conjoined", conj),
        ("more of Mercury / Jupiter / dispositor conjoining or aspecting", infl),
        ("exalted co-lord", exalted),
        ("stronger sign type of its position (dual > fixed > movable)", mod),
    ]
    if duration_fn is not None:  # Narayana antardasa seed rule 5(a): the co-lord giving the longer dasa
        keys.append(("co-lord whose sign gives the longer Narayana dasa", lambda p: duration_fn(chart.planets[p].sign)))
    keys.append(("greater advancement in sign (30-degrees for Rahu/Ketu)", adv))
    return keys


def stronger_co_lord(chart: Chart, p1: int, p2: int, duration_fn: Optional[Callable[[int], float]] = None) -> Decision:
    """Stronger of Mars/Ketu (Scorpio) or Saturn/Rahu (Aquarius). Order of rules follows PVR Narasimha Rao /
    K.N. Rao / Sanjay Rath (Chara Dasa and arudha practice)."""
    pair = {p1, p2}
    if pair == {MARS, KETU}:
        home = 7
    elif pair == {SATURN, RAHU}:
        home = 10
    else:
        raise ArudhaError("stronger_co_lord works only for Mars/Ketu or Saturn/Rahu")
    for label, key in _co_lord_keys(chart, home, duration_fn):
        v1, v2 = key(p1), key(p2)
        trace_row = {"rule": label, PLANETS[p1]: v1, PLANETS[p2]: v2}
        if v1 != v2:
            win = p1 if v1 > v2 else p2
            return Decision(win, label, [trace_row])  # trace kept short: deciding rule only
        # note: earlier non-deciding rules are cheap to recompute, so we rebuild the whole trace lazily below
    # exact tie on everything: the node is taken (it advances less in the sign only by convention); pick the first argument
    return Decision(p1, "exact tie on every rule - first co-lord kept", [], tie=True)


def stronger_co_lord_trace(chart: Chart, p1: int, p2: int, duration_fn: Optional[Callable[[int], float]] = None) -> list[dict[str, Any]]:
    pair = {p1, p2}
    home = 7 if pair == {MARS, KETU} else 10
    rows = []
    for label, key in _co_lord_keys(chart, home, duration_fn):
        v1, v2 = key(p1), key(p2)
        rows.append({"rule": label, PLANETS[p1]: v1, PLANETS[p2]: v2, "decides": v1 != v2})
        if v1 != v2:
            break
    return rows


def _sign_keys(chart: Chart) -> list[tuple[str, Callable[[int], float]]]:
    def n_planets(s: int) -> float:
        return len(chart.occupants(s))

    def infl(s: int) -> float:
        return _mercury_jupiter_dispositor_influence(chart, s)

    def has_exalted(s: int) -> float:
        return 1 if any(is_exalted_strict(p, s) for p in chart.occupants(s)) else 0

    def oddity(s: int) -> float:
        lord_sign = chart.planets[CLASSICAL_LORD[s]].sign
        return 1 if is_odd_sign(lord_sign) != is_odd_sign(s) else 0

    def mod(s: int) -> float:
        return 3 if s in DUAL else 2 if s in FIXED else 1

    return [
        ("sign with more planets", n_planets),
        ("more of Mercury / Jupiter / sign lord conjoining or aspecting", infl),
        ("sign containing an exalted planet", has_exalted),
        ("lord placed in a sign of different oddity", oddity),
        ("stronger sign type (dual > fixed > movable)", mod),
    ]


def stronger_sign(chart: Chart, s1: int, s2: int, lord_fn: Optional[Callable[[int], int]] = None) -> Decision:
    """Stronger of two signs (used when a graha owns two signs: BPHS 29.6-7 'sabalavadhi')."""
    rows = []
    for label, key in _sign_keys(chart):
        v1, v2 = key(s1), key(s2)
        rows.append({"rule": label, SIGNS_EN[s1]: v1, SIGNS_EN[s2]: v2})
        if v1 != v2:
            return Decision(s1 if v1 > v2 else s2, label, rows)
    if lord_fn is not None:  # sixth rule used for dasha seeds: lord more advanced in its sign
        a1, a2 = _advancement(chart, lord_fn(s1)), _advancement(chart, lord_fn(s2))
        rows.append({"rule": "lord more advanced in its sign (30-degrees for Rahu/Ketu)", SIGNS_EN[s1]: r4(a1), SIGNS_EN[s2]: r4(a2)})
        if a1 > a2:
            return Decision(s1, "lord more advanced in its sign", rows)
        return Decision(s2, "lord more advanced in its sign" if a2 > a1 else "exact tie - second sign kept", rows, tie=(a1 == a2))
    # same lord for both signs, nothing separates them: keep the later sign (as PyJHora) and say so
    return Decision(s2, "tie on every rule - later owned sign kept by convention", rows, tie=True)


# ---------------------------------------------------------------------------------------------------------
# lordship resolution
# ---------------------------------------------------------------------------------------------------------
@dataclass
class LordInfo:
    planet: int
    candidates: list[int]
    rule: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    tie: bool = False

    def as_dict(self, chart: Chart) -> dict[str, Any]:
        return {
            "planet": PLANETS[self.planet],
            "sign": sign_ref(chart.planets[self.planet].sign),
            "candidates": [PLANETS[c] for c in self.candidates],
            "rule": self.rule,
            "trace": self.trace,
            "tie": self.tie,
        }


def resolve_lord(chart: Chart, sign: int, mode: str = "jaimini", scorpio: Optional[int] = None, aquarius: Optional[int] = None,
                 duration_fn: Optional[Callable[[int], float]] = None) -> LordInfo:
    """Lord of a sign for arudha work.

    mode "jaimini" : Scorpio = Mars/Ketu, Aquarius = Saturn/Rahu, resolved by stronger_co_lord
    mode "classical": Scorpio = Mars, Aquarius = Saturn only
    scorpio / aquarius override with a fixed planet (Mars or Ketu / Saturn or Rahu).
    """
    sign %= 12
    classical = CLASSICAL_LORD[sign]
    if sign not in (7, 10):
        return LordInfo(classical, [classical], "single lord of the sign")
    pair = (MARS, KETU) if sign == 7 else (SATURN, RAHU)
    forced = scorpio if sign == 7 else aquarius
    if forced is not None:
        if forced not in pair:
            raise ArudhaError(f"{SIGNS_EN[sign]} can only be forced to {PLANETS[pair[0]]} or {PLANETS[pair[1]]}")
        return LordInfo(forced, list(pair), "forced by option")
    if mode == "classical":
        return LordInfo(pair[0], list(pair), f"classical lordship: {PLANETS[pair[0]]} only")
    dec = stronger_co_lord(chart, pair[0], pair[1], duration_fn)
    return LordInfo(dec.winner if dec.winner is not None else pair[0], list(pair), dec.rule, stronger_co_lord_trace(chart, pair[0], pair[1], duration_fn), dec.tie)


# ---------------------------------------------------------------------------------------------------------
# arudha mathematics
# ---------------------------------------------------------------------------------------------------------
def arudha_from(house_sign: int, lord_sign: int, use_exceptions: bool = True) -> dict[str, Any]:
    """Core arudha step: count from the house to its lord, then the same distance again from the lord.

    Exceptions (Jaimini / BPHS 29): a pada can never be the house itself or its 7th. If the raw result is the house
    itself take the 10th from it; if it is the 7th take the 10th from the 7th (= 4th from the house)."""
    count = (lord_sign - house_sign) % 12 + 1  # inclusive count house -> lord (1 = lord in the house)
    raw = (lord_sign + count - 1) % 12
    rel = house_from(house_sign, raw)
    final = raw
    exception = None
    if use_exceptions and rel in (1, 7):
        final = (raw + 9) % 12
        exception = (
            "raw pada fell in the house itself -> 10th from it" if rel == 1 else "raw pada fell in the 7th from the house -> 10th from that (4th from the house)"
        )
    return {
        "count_house_to_lord": count,
        "count_lord_to_pada": count,
        "raw_sign": sign_ref(raw),
        "raw_house_from_house": rel,
        "exception_applied": exception,
        "pada_sign": sign_ref(final),
        "pada_house_from_house": house_from(house_sign, final),
        "_final": final,
        "_raw": raw,
    }


def bhava_padas(chart: Chart, base_sign: Optional[int] = None, mode: str = "jaimini", use_exceptions: bool = True,
                scorpio: Optional[int] = None, aquarius: Optional[int] = None) -> list[dict[str, Any]]:
    """A1..A12 counted from `base_sign` (default: the lagna). Each row carries the full working."""
    base = chart.lagna if base_sign is None else base_sign % 12
    rows: list[dict[str, Any]] = []
    for h in range(1, 13):
        hs = sign_at(base, h)
        lord = resolve_lord(chart, hs, mode, scorpio, aquarius)
        ls = chart.planets[lord.planet].sign
        calc = arudha_from(hs, ls, use_exceptions)
        info = BHAVA_PADA_INFO[h]
        row = {
            "label": info["label"], "house": h, "name": info["name"], "aliases": info["aliases"],
            "house_sign": sign_ref(hs),
            "lord": lord.as_dict(chart),
            "lord_house_from_house": house_from(hs, ls),
            **calc,
        }
        rows.append(row)
    return rows


def pada_signs(rows: list[dict[str, Any]]) -> list[int]:
    return [r["_final"] for r in rows]


def strip_private(d: Any) -> Any:
    """Remove helper keys starting with '_' from nested dict/list output."""
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, list):
        return [strip_private(x) for x in d]
    return d


def graha_arudhas(chart: Chart, use_exceptions: bool = True) -> list[dict[str, Any]]:
    """Graha padas (BPHS 29.4-7, Rath): from the planet count to its own sign, then the same distance again.

    A graha owning two signs uses the stronger one; both are also reported. Rahu = Aquarius, Ketu = Scorpio (Jaimini)."""
    out = []
    for p in range(9):
        ps = chart.planets[p].sign
        owned = OWNED_SIGNS[p]
        decision = None
        if len(owned) == 2:
            decision = stronger_sign(chart, owned[0], owned[1])
            chosen = decision.winner if decision.winner is not None else owned[1]
        else:
            chosen = owned[0]
        main = arudha_from(ps, chosen, use_exceptions)
        # arudha_from(house_sign, lord_sign): here the 'house' is the planet's sign and the 'lord' the own sign
        row = {
            "planet": PLANETS[p],
            "planet_sign": sign_ref(ps),
            "owned_signs": [sign_ref(s) for s in owned],
            "sign_used": sign_ref(chosen),
            "sign_choice_rule": decision.rule if decision else "single owned sign",
            "sign_choice_tie": bool(decision.tie) if decision else False,
            **main,
        }
        if len(owned) == 2:
            row["by_each_owned_sign"] = [
                {"owned_sign": sign_ref(s), "pada_sign": arudha_from(ps, s, use_exceptions)["pada_sign"]} for s in owned
            ]
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------
# argala (planetary intervention)
# ---------------------------------------------------------------------------------------------------------
@dataclass
class ArgalaOptions:
    include_secondary: bool = True       # 5th causes argala, 9th obstructs (BPHS 31.6)
    include_eighth_sixth: bool = False   # 8th causes, 6th obstructs (some modern texts)
    special_third: bool = True           # malefics in the 3rd cause argala (and obstruct the 11th)
    ketu_reverse: bool = True            # Jaimini 1.1.10: count in reverse for a sign occupied by Ketu / for Ketu itself
    ketu_causes_argala: bool = True      # False = planets Ketu never causes/obstructs argala (some commentators)


def argala_on(chart: Chart, ref_sign: int, opts: Optional[ArgalaOptions] = None, exclude: Iterable[int] = ()) -> dict[str, Any]:
    """Argala and virodhargala on a sign.

    Primary pairs: 2nd (obstructed by 12th), 4th (by 10th), 11th (by 3rd). Secondary: 5th (by 9th).
    Argala stands when the causing house holds MORE planets than the obstructing house; equal and non-empty = contested."""
    opts = opts or ArgalaOptions()
    ref_sign %= 12
    ex = set(exclude)
    if not opts.ketu_causes_argala:
        ex.add(KETU)
    ketu_in_ref = chart.planets[KETU].sign == ref_sign
    reverse = bool(opts.ketu_reverse and ketu_in_ref)

    def sign_of_house(n: int) -> int:
        return (ref_sign - (n - 1)) % 12 if reverse else (ref_sign + n - 1) % 12

    def occupants(n: int) -> list[int]:
        return chart.occupants(sign_of_house(n), exclude=ex)

    pairs: list[tuple[int, int, str]] = [(2, 12, "primary"), (4, 10, "primary"), (11, 3, "primary")]
    if opts.include_secondary:
        pairs.append((5, 9, "secondary"))
    if opts.include_eighth_sixth:
        pairs.append((8, 6, "secondary (extended)"))

    rows = []
    for ah, vh, kind in pairs:
        causers = occupants(ah)
        obstructers = occupants(vh)
        # a malefic group in the 3rd obstructs the 11th, and cannot itself be obstructed (special argala handled below)
        n_a, n_v = len(causers), len(obstructers)
        if n_a == 0:
            status = "none"
        elif n_v == 0:
            status = "effective"
        elif n_a > n_v:
            status = "effective (partly obstructed)"
        elif n_a == n_v:
            status = "contested (equal numbers)"
        else:
            status = "obstructed"
        rows.append({
            "kind": kind,
            "argala_house": ah, "argala_sign": sign_ref(sign_of_house(ah)),
            "causing": [{"planet": PLANETS[p], "nature": nature_label(chart, p)} for p in causers],
            "virodha_house": vh, "virodha_sign": sign_ref(sign_of_house(vh)),
            "obstructing": [{"planet": PLANETS[p], "nature": nature_label(chart, p)} for p in obstructers],
            "status": status,
            "benefic_argala": bool(causers) and all(is_benefic(chart, p) for p in causers),
            "malefic_argala": bool(causers) and all(not is_benefic(chart, p) for p in causers),
        })
    special = None
    if opts.special_third:
        mal3 = [p for p in occupants(3) if not is_benefic(chart, p)]
        if mal3:
            special = {
                "kind": "special (malefics in the 3rd)",
                "argala_house": 3, "argala_sign": sign_ref(sign_of_house(3)),
                "causing": [{"planet": PLANETS[p], "nature": "malefic"} for p in mal3],
                "status": "effective (no obstruction recognised)",
            }
            rows.append(special)
    return {
        "reference_sign": sign_ref(ref_sign),
        "direction": "reverse (Ketu in the reference sign, Jaimini 1.1.10)" if reverse else "forward",
        "argalas": rows,
        "net_summary": [
            f"{r['kind']}: {r['argala_house']}th" + (f" vs {r['virodha_house']}th" if "virodha_house" in r else "") + f" -> {r['status']}"
            for r in rows if r["status"] != "none"
        ],
    }


# ---------------------------------------------------------------------------------------------------------
# chara karakas
# ---------------------------------------------------------------------------------------------------------
KARAKA_NAMES_7 = ["Atmakaraka (AK)", "Amatyakaraka (AmK)", "Bhratrikaraka (BK)", "Matrikaraka (MK)", "Putrakaraka (PK)", "Gnatikaraka (GK)", "Darakaraka (DK)"]
KARAKA_NAMES_8 = ["Atmakaraka (AK)", "Amatyakaraka (AmK)", "Bhratrikaraka (BK)", "Matrikaraka (MK)", "Pitrikaraka (PiK)", "Putrakaraka (PK)", "Gnatikaraka (GK)", "Darakaraka (DK)"]


def chara_karakas(chart: Chart, scheme: int = 7) -> list[dict[str, Any]]:
    """Chara karakas by degrees advanced in sign (highest = Atmakaraka). scheme 7 = Sun..Saturn; 8 = adds Rahu (30-deg)."""
    if scheme not in (7, 8):
        raise ArudhaError("karaka scheme must be 7 or 8")
    ids = list(range(7)) + ([RAHU] if scheme == 8 else [])
    scored = sorted(((_advancement(chart, p), p) for p in ids), key=lambda t: (-t[0], t[1]))
    names = KARAKA_NAMES_8 if scheme == 8 else KARAKA_NAMES_7
    out = []
    for i, (adv, p) in enumerate(scored):
        close = [PLANETS[q] for a2, q in scored if q != p and abs(a2 - adv) < 1.0 / 3600.0]
        out.append({"karaka": names[i], "planet": PLANETS[p], "degrees_advanced": r4(adv), "sign": sign_ref(chart.planets[p].sign),
                    "tie_with": close})
    return out


# ---------------------------------------------------------------------------------------------------------
# divisional charts (Parashara)
# ---------------------------------------------------------------------------------------------------------
SUPPORTED_VARGAS = (1, 2, 3, 4, 7, 9, 10, 12, 16, 20, 24, 27, 30, 40, 45, 60)
VARGA_NAMES = {
    1: "Rasi", 2: "Hora", 3: "Drekkana", 4: "Chaturthamsa", 7: "Saptamsa", 9: "Navamsa", 10: "Dasamsa", 12: "Dwadasamsa",
    16: "Shodasamsa", 20: "Vimsamsa", 24: "Chaturvimsamsa", 27: "Bhamsa (Nakshatramsa)", 30: "Trimsamsa", 40: "Khavedamsa",
    45: "Akshavedamsa", 60: "Shashtiamsa",
}


def varga_sign(lon: float, n: int) -> int:
    """Sign of an absolute sidereal longitude (0..360) in Parashara divisional chart D-n."""
    lon %= 360.0
    s = int(lon // 30) % 12
    d = lon - 30.0 * int(lon // 30)
    odd = is_odd_sign(s)
    if n == 1:
        return s
    if n == 2:
        first = d < 15.0
        return 4 if (odd == first) else 3  # odd sign: first half Leo, second Cancer; even: reverse
    if n == 3:
        return (s + 4 * min(_floor(d / 10.0), 2)) % 12
    if n == 4:
        return (s + 3 * min(_floor(d / 7.5), 3)) % 12
    if n == 7:
        base = s if odd else (s + 6) % 12
        return (base + min(_floor(d / (30.0 / 7)), 6)) % 12
    if n == 9:
        return _floor(lon * 9.0 / 30.0) % 12
    if n == 10:
        base = s if odd else (s + 8) % 12
        return (base + min(_floor(d / 3.0), 9)) % 12
    if n == 12:
        return (s + min(_floor(d / 2.5), 11)) % 12
    if n == 16:
        start = {"movable": 0, "fixed": 4, "dual": 8}[modality(s)]
        return (start + min(_floor(d * 16 / 30.0), 15)) % 12
    if n == 20:
        start = {"movable": 0, "fixed": 8, "dual": 4}[modality(s)]
        return (start + min(_floor(d * 20 / 30.0), 19)) % 12
    if n == 24:
        start = 4 if odd else 3
        return (start + min(_floor(d * 24 / 30.0), 23)) % 12
    if n == 27:
        start = {0: 0, 1: 3, 2: 6, 3: 9}[s % 4]  # fire/earth/air/water -> Aries/Cancer/Libra/Capricorn
        return (start + min(_floor(d * 27 / 30.0), 26)) % 12
    if n == 30:
        if odd:
            if d < 5:
                return 0
            if d < 10:
                return 10
            if d < 18:
                return 8
            if d < 25:
                return 2
            return 6
        if d < 5:
            return 1
        if d < 12:
            return 5
        if d < 20:
            return 11
        if d < 25:
            return 9
        return 7
    if n == 40:
        start = 0 if odd else 6
        return (start + min(_floor(d * 40 / 30.0), 39)) % 12
    if n == 45:
        start = {"movable": 0, "fixed": 4, "dual": 8}[modality(s)]
        return (start + min(_floor(d * 45 / 30.0), 44)) % 12
    if n == 60:
        return (s + min(_floor(d * 2.0), 59)) % 12
    raise ArudhaError(f"Divisional chart D{n} is not supported. Supported: {list(SUPPORTED_VARGAS)}")


def varga_chart(chart: Chart, n: int, lagna_lon: Optional[float] = None) -> Chart:
    """Re-cast a D1 chart (which must carry real degrees) into D-n."""
    if n == 1:
        return chart
    lon_l = lagna_lon if lagna_lon is not None else chart.lagna * 30.0 + chart.lagna_deg
    planets = {}
    for p in range(9):
        s = varga_sign(chart.planets[p].lon, n)
        planets[p] = PlanetPos(s, 15.0, chart.planets[p].retro)
    return Chart(varga_sign(lon_l, n), planets, lagna_deg=15.0, varga=n, label=f"D{n}")


# ---------------------------------------------------------------------------------------------------------
# special-lagna math that needs no sunrise
# ---------------------------------------------------------------------------------------------------------
INDU_KALAS = {SUN: 30, MOON: 16, MARS: 6, MERCURY: 8, JUPITER: 10, VENUS: 12, SATURN: 1}


def indu_lagna(lagna_sign: int, moon_sign: int) -> dict[str, Any]:
    """Indu Lagna: kalas of the 9th lords from Lagna and from Moon, sum mod 12 (0 -> 12), counted from the Moon."""
    l1 = CLASSICAL_LORD[sign_at(lagna_sign, 9)]
    l2 = CLASSICAL_LORD[sign_at(moon_sign, 9)]
    total = INDU_KALAS[l1] + INDU_KALAS[l2]
    rem = total % 12 or 12
    sign = (moon_sign + rem - 1) % 12
    return {"sign": sign_ref(sign), "ninth_lord_from_lagna": PLANETS[l1], "ninth_lord_from_moon": PLANETS[l2], "kalas_total": total, "count_from_moon": rem}


def sri_lagna_lon(lagna_lon: float, moon_lon: float) -> float:
    """Sri Lagna = lagna + (fraction of Moon's nakshatra elapsed) x 360 degrees."""
    nak = 360.0 / 27.0
    frac = (moon_lon % nak) / nak
    return (lagna_lon + frac * 360.0) % 360.0


def varnada_lagna_lon(lagna_lon: float, hora_lon: float, method: str = "bv_raman") -> float:
    """Varnada Lagna (JS 1.1.x family). method 'bv_raman' (sign-count version) or 'rath' (longitude version)."""
    ls = int(lagna_lon // 30) % 12
    hs = int(hora_lon // 30) % 12
    l_odd, h_odd = is_odd_sign(ls), is_odd_sign(hs)
    if method == "rath":
        a = lagna_lon if l_odd else 360.0 - lagna_lon
        b = hora_lon if h_odd else 360.0 - hora_lon
        v = (a + b) % 360.0 if l_odd == h_odd else abs(a - b) % 360.0
        if not l_odd:
            v = 360.0 - v
        return v % 360.0
    if method != "bv_raman":
        raise ArudhaError("varnada method must be 'bv_raman' or 'rath'")
    c1 = ls + 1 if l_odd else 12 - ls
    c2 = hs + 1 if h_odd else 12 - hs
    count = (c1 + c2) % 12 if l_odd == h_odd else abs(c1 - c2) % 12
    count = count or 12
    sign = count - 1 if l_odd else 12 - count
    return (sign % 12) * 30.0 + (lagna_lon % 30.0)


# ---------------------------------------------------------------------------------------------------------
# AL / UL oriented analysis helpers (facts, not predictions)
# ---------------------------------------------------------------------------------------------------------
def houses_from_reference(chart: Chart, ref_sign: int) -> list[dict[str, Any]]:
    """For a reference sign (AL, UL, a pada ...): house by house, the sign, its lord, occupants and rashi-drishti aspects."""
    rows = []
    for h in range(1, 13):
        s = sign_at(ref_sign, h)
        rows.append({
            "house": h, "sign": sign_ref(s),
            "planets": [PLANETS[p] for p in chart.occupants(s)],
            "rashi_drishti_from": [PLANETS[p] for p in planets_aspecting_sign(chart, s)],
        })
    return rows


def planet_positions_from(chart: Chart, ref_sign: int) -> list[dict[str, Any]]:
    return [{"planet": PLANETS[p], "sign": sign_ref(chart.planets[p].sign), "house_from_reference": house_from(ref_sign, chart.planets[p].sign)} for p in range(9)]


def pada_relationship_matrix(padas: dict[str, int]) -> list[dict[str, Any]]:
    """Pairwise house relationships between labelled signs (A1..A12 ...)."""
    names = list(padas)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rel = mutual_relation(padas[a], padas[b])
            out.append({"from": a, "to": b, **rel})
    return out
