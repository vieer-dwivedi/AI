"""Pure Nadiamsa arithmetic (no ephemeris, no I/O). Longitudes are sidereal degrees. Sign index 0 = Aries ... 11 = Pisces.

What is computed
  * the NON-UNIFORM ("Chandra Kala Nadi") nadiamsas: the union of the boundaries of the sixteen Parashari vargas, derived exactly with
    fractions (it gives exactly 150 parts per sign: smallest 1'40", largest 30');
  * the UNIFORM nadiamsas: 150 parts of 12' (0.2 deg), and the half-parts of the ardha-nadiamsa (D300);
  * the nadi NUMBER (1..150) by sign modality: movable forward, fixed reversed (150..1), dual from the middle (76..150, then 1..75);
  * the D60 (Shashtiamsa) part, name and nature, and how the D60 parts line up with the nadiamsas;
  * sign-based "Nadiamsa charts" (D150, also D300) by every placement rule met in the literature.

Tolerance: a longitude is rounded to 1e-9 degree before it is assigned to a part, so a value a hair under a boundary is treated as on it.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from fractions import Fraction as Fr
from typing import Any, Optional, Union

import nadi_data as D


class NadiError(ValueError):
    pass


UNION_DIVISIONS = (1, 2, 3, 4, 7, 9, 10, 12, 16, 20, 24, 27, 30, 40, 45, 60)  # the sixteen vargas of BPHS ch.6
D30_ODD_ARCS = (5, 5, 8, 7, 5)    # Trimshamsa in an odd sign: Mars, Saturn, Jupiter, Mercury, Venus
D30_EVEN_ARCS = (5, 7, 8, 5, 5)   # even sign: Venus, Mercury, Jupiter, Saturn, Mars
D30_MODES = ("equal", "parashara_odd", "parashara_even")
DIVISIONS = ("equal", "unequal")
ROUND = 9


# ---------------------------------------------------------------------------------------------------------------------
# exact derivation of the 150 non-uniform parts
# ---------------------------------------------------------------------------------------------------------------------
def shodasha_boundaries(d30: str = "equal") -> list[Fr]:
    """Sorted upper boundaries (degrees, exact) of the parts obtained by superimposing all sixteen vargas of one sign.
    `d30`: how Trimshamsa is taken - 'equal' (30 parts of 1 deg), or the Parashari unequal 5 parts for an odd/even sign. The result is
    the same set in all three cases (every Trimshamsa boundary is already a multiple of the Shashtiamsa step of 0.5 deg)."""
    if d30 not in D30_MODES:
        raise NadiError(f"d30 must be one of {D30_MODES}")
    pts: set[Fr] = set()
    for n in UNION_DIVISIONS:
        if n == 30 and d30 != "equal":
            continue
        for k in range(1, n + 1):
            pts.add(Fr(30 * k, n))
    if d30 != "equal":
        acc = 0
        for a in (D30_ODD_ARCS if d30 == "parashara_odd" else D30_EVEN_ARCS):
            acc += a
            pts.add(Fr(acc))
    return sorted(pts)


UPPER: list[Fr] = shodasha_boundaries()
assert len(UPPER) == 150 and UPPER[-1] == 30
UPPER_F: list[float] = [round(float(x), ROUND) for x in UPPER]
LOWER_F: list[float] = [0.0] + UPPER_F[:-1]


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def modality(sign: int) -> int:
    """0 movable, 1 fixed, 2 dual."""
    return sign % 3


def is_odd_sign(sign: int) -> bool:
    """Odd by name: Aries, Gemini, Leo, Libra, Sagittarius, Aquarius."""
    return sign % 2 == 0


def split_longitude(lon: float) -> tuple[int, float]:
    lon = round(lon % 360.0, ROUND) % 360.0
    sign = int(lon // 30)
    return sign, round(lon - 30 * sign, ROUND)


def dms(deg: float, places: int = 0) -> str:
    total = round(deg * 3600.0, places)
    d, rem = divmod(total, 3600.0)
    m, s = divmod(rem, 60.0)
    sec = f"{s:0{3 + places if places else 2}.{places}f}"
    return f"{int(d)}°{int(m):02d}'{sec}\""


_DMS = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:[°:\s]\s*(\d+(?:\.\d+)?)\s*(?:['′:\s]\s*(\d+(?:\.\d+)?)\s*[\"″]?)?\s*['′]?)?\s*$")


def parse_degrees(value: Union[float, int, str]) -> float:
    """Accepts 20.85, '20.85', '20:51', '20:51:30', "20°51'30\"" and returns decimal degrees."""
    if isinstance(value, (int, float)):
        return float(value)
    m = _DMS.match(str(value))
    if not m:
        raise NadiError(f"Cannot read degrees from {value!r}. Use 20.85, 20:51:30 or 20°51'30\".")
    d, mi, se = m.group(1), m.group(2), m.group(3)
    if mi is None and se is None:
        return float(d)
    return float(d) + float(mi or 0) / 60.0 + float(se or 0) / 3600.0


def parse_sign(value: Union[int, str]) -> int:
    if isinstance(value, int):
        if 0 <= value <= 11:
            return value
        raise NadiError("sign index must be 0..11")
    key = str(value).strip().lower()
    for i, name in enumerate(D.SIGNS):
        if key in (name.lower(), name[:3].lower()):
            return i
    raise NadiError(f"Unknown sign '{value}'. Use one of {D.SIGNS}")


# ---------------------------------------------------------------------------------------------------------------------
# part indices, numbers, bounds
# ---------------------------------------------------------------------------------------------------------------------
def equal_index(deg: float, parts: int = 150) -> int:
    """1-based part of an equal division of the sign into `parts` (150 -> 12' each) counted along the zodiac from the sign start."""
    i = math.floor(round(deg * parts / 30.0, ROUND)) + 1
    return min(max(i, 1), parts)


def unequal_index(deg: float) -> int:
    """1-based part (1..150) of the non-uniform Chandra Kala Nadi division, counted along the zodiac from the sign start."""
    return min(bisect_right(UPPER_F, round(deg, ROUND)) + 1, 150)


def index_for(deg: float, division: str) -> int:
    if division == "equal":
        return equal_index(deg)
    if division == "unequal":
        return unequal_index(deg)
    raise NadiError(f"division must be one of {DIVISIONS}")


def part_bounds(idx: int, division: str) -> tuple[float, float]:
    if not 1 <= idx <= 150:
        raise NadiError("part index must be 1..150")
    if division == "equal":
        return round((idx - 1) * 0.2, ROUND), round(idx * 0.2, ROUND)
    if division == "unequal":
        return LOWER_F[idx - 1], UPPER_F[idx - 1]
    raise NadiError(f"division must be one of {DIVISIONS}")


def number_from_index(idx: int, sign: int) -> int:
    """Nadi number as printed in Chandra Kala Nadi: movable 1..150; fixed 150..1 (counted from the sign's end);
    dual 76..150 then 1..75 (counted from the sign's middle)."""
    m = modality(sign)
    if m == 0:
        return idx
    if m == 1:
        return 151 - idx
    return (idx - 1 + 75) % 150 + 1


def index_from_number(n: int, sign: int) -> int:
    if not 1 <= n <= 150:
        raise NadiError("nadi number must be 1..150")
    m = modality(sign)
    if m == 0:
        return n
    if m == 1:
        return 151 - n
    return (n + 74) % 150 + 1


def count_fraction(lo: float, hi: float, deg: float, sign: int) -> float:
    """How far through the part the longitude is, measured in the direction the nadis are counted (reversed in fixed signs)."""
    f = (deg - lo) / (hi - lo) if hi > lo else 0.0
    f = min(max(f, 0.0), 1.0)
    return 1.0 - f if modality(sign) == 1 else f


def locate(sign: int, deg: float, division: str = "equal") -> dict[str, Any]:
    """Nadiamsa of a point: number, name, bounds, Purva/Uttara half and eighth, distance to the part's edges."""
    idx = index_for(deg, division)
    lo, hi = part_bounds(idx, division)
    n = number_from_index(idx, sign)
    frac = count_fraction(lo, hi, deg, sign)
    out = {
        "division": division, "nadi_number": n, "nadi_name": D.NADI_NAMES[n - 1], "position_index": idx,
        "from": dms(lo, 2), "to": dms(hi, 2), "from_deg": lo, "to_deg": hi, "size_arcsec": round((hi - lo) * 3600, 3),
        "bhaga": "Purva" if frac < 0.5 else "Uttara", "eighth": min(int(frac * 8), 7) + 1,
        "arcsec_from_start": round((deg - lo) * 3600, 3), "arcsec_to_end": round((hi - deg) * 3600, 3),
    }
    return out


def find_nadi(sign: int, number: Optional[int] = None, name: Optional[str] = None, division: str = "equal") -> list[dict[str, Any]]:
    """Where a nadi lies in a sign: by number (one hit) or by name (names repeat, so possibly several)."""
    if number is None and not name:
        raise NadiError("give a nadi number or a name")
    if number is not None:
        nums = [number]
    else:
        key = name.strip().lower()
        nums = [i + 1 for i, nm in enumerate(D.NADI_NAMES) if nm.lower() == key]
        for k, alts in D.NAME_VARIANTS.items():
            if any(a.lower() == key for a in alts) and k not in nums:
                nums.append(k)
        if not nums:
            raise NadiError(f"No nadi named '{name}'. Names are matched exactly (case-insensitive); see nadi_table for the list.")
    res = []
    for n in sorted(nums):
        idx = index_from_number(n, sign)
        lo, hi = part_bounds(idx, division)
        res.append({"sign": D.SIGNS[sign], "nadi_number": n, "nadi_name": D.NADI_NAMES[n - 1], "division": division, "position_index": idx,
                    "from": dms(lo, 2), "to": dms(hi, 2), "from_deg": lo, "to_deg": hi,
                    "absolute_from": round(sign * 30 + lo, ROUND), "absolute_to": round(sign * 30 + hi, ROUND)})
    return res


def nadi_table(sign: int, division: str = "unequal") -> list[dict[str, Any]]:
    rows = []
    for idx in range(1, 151):
        lo, hi = part_bounds(idx, division)
        n = number_from_index(idx, sign)
        rows.append({"position_index": idx, "nadi_number": n, "nadi_name": D.NADI_NAMES[n - 1], "from": dms(lo, 2), "to": dms(hi, 2),
                     "from_deg": lo, "to_deg": hi, "size_arcsec": round((hi - lo) * 3600, 3)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# ardha nadiamsa (D300)
# ---------------------------------------------------------------------------------------------------------------------
FIXED_READINGS = ("forward_from_saturn", "reverse_from_ketu")


def ardha_index(deg: float) -> int:
    return min(max(math.floor(round(deg * 10, ROUND)) + 1, 1), 300)


def ardha_number(idx: int, sign: int) -> int:
    m = modality(sign)
    if m == 0:
        return idx
    if m == 1:
        return 301 - idx
    return (idx - 1 + 150) % 300 + 1


def ardha_ruler(number: int, sign: int, fixed_reading: str = "forward_from_saturn") -> str:
    """Ruling graha of an ardha nadiamsa, nine grahas in weekday order (Sun..Saturn, Rahu, Ketu) repeating over the 300 parts.
    Movable signs start with the Sun (extra 34th turn: Sun, Moon, Mars); fixed signs start with Saturn (extras Saturn, Rahu, Ketu);
    dual signs, by the 100-each rule, start with Mercury (extras Mercury, Jupiter, Venus)."""
    if fixed_reading not in FIXED_READINGS:
        raise NadiError(f"fixed_reading must be one of {FIXED_READINGS}")
    k = number - 1
    m = modality(sign)
    seq = D.NINE_GRAHAS
    if m == 0:
        return seq[k % 9]
    if m == 1:
        return seq[(6 + k) % 9] if fixed_reading == "forward_from_saturn" else seq[(8 - k) % 9]
    return seq[(3 + k) % 9]


def ardha_locate(sign: int, deg: float, fixed_reading: str = "forward_from_saturn") -> dict[str, Any]:
    idx = ardha_index(deg)
    n = ardha_number(idx, sign)
    lo, hi = round((idx - 1) * 0.1, ROUND), round(idx * 0.1, ROUND)
    nadi_idx = equal_index(deg)
    nadi_n = number_from_index(nadi_idx, sign)
    return {"ardha_number": n, "ruler": ardha_ruler(n, sign, fixed_reading), "from": dms(lo, 2), "to": dms(hi, 2), "position_index": idx,
            "parent_nadi_number": nadi_n, "half_of_nadi": "Purva" if (n % 2 == 1) else "Uttara"}


# ---------------------------------------------------------------------------------------------------------------------
# D60 (Shashtiamsa) and how it lines up with the nadiamsas
# ---------------------------------------------------------------------------------------------------------------------
def d60_part(deg: float) -> int:
    return min(max(math.floor(round(deg * 2, ROUND)) + 1, 1), 60)


D60_VARIANTS: dict[str, dict[str, str]] = {
    "parashara": {
        "title": "BPHS (Santhanam): sign counted from the natal sign; names reversed in even signs", "status": "documented",
        "rule": "D60 sign = natal sign + floor(degrees x 2). The 60 names run Ghora..Chandrarekha in odd signs and the other way in even signs. "
                "Jagannatha Hora's 'traditional Parashara' D60.",
    },
    "even_reversed": {
        "title": "Even signs reversed in the calculation as well as the names", "status": "documented-in-practice",
        "rule": "As parashara in odd signs; in even signs the part is counted from the sign's end, so the D60 sign = natal sign + (deity serial number - 1) "
                "in every sign. This is a reading of the JHora 'even sign reversal' option as users describe it (one reading of the BPHS Sanskrit: in even "
                "signs the calculation as well as the deities are reversed). Names and natures equal parashara; only the sign differs, in even signs.",
    },
    "from_aries": {
        "title": "Literal 'remainder + 1' = sign counted from Aries", "status": "literal-reading",
        "rule": "Some summaries of the BPHS rule ('multiply by 2, divide by 12, add 1 to the remainder = the sign') are read as counting from Aries. "
                "Not the usual practice; included so the effect of the reading can be seen.",
    },
}
D60_VARIANT_ORDER = list(D60_VARIANTS)


def d60_variant_sign(sign: int, deg: float, variant: str = "parashara") -> int:
    if variant not in D60_VARIANTS:
        raise NadiError(f"Unknown D60 variant '{variant}'. Use one of {D60_VARIANT_ORDER}")
    part = d60_part(deg)
    if variant == "parashara":
        return (sign + part - 1) % 12
    if variant == "even_reversed":
        serial = part if is_odd_sign(sign) else 61 - part
        return (sign + serial - 1) % 12
    return (part - 1) % 12


def d60_entry(sign: int, deg: float, variant: str = "parashara") -> dict[str, Any]:
    """BPHS ch.6 rule: names run forward in odd signs and reversed in even signs; the D60 sign counts floor(degrees x 2) from the natal sign
    (other readings via `variant`). The graha ruling the Shashtiamsa is the lord of the D60 sign (BPHS)."""
    part = d60_part(deg)
    number = part if is_odd_sign(sign) else 61 - part
    name, nat = D.D60[number - 1]
    d60_sign = d60_variant_sign(sign, deg, variant)
    entry: dict[str, Any] = {"part_in_sign": part, "shashtiamsa_number": number, "name": name, "nature": "benefic" if nat == "B" else "malefic",
                             "d60_sign": D.SIGNS[d60_sign], "d60_lord": D.SIGN_LORDS[d60_sign],
                             "from": dms((part - 1) * 0.5), "to": dms(part * 0.5)}
    notes = []
    if number in D.D60_ALT_NAMES:
        notes.append("other recensions name this part " + " / ".join(D.D60_ALT_NAMES[number]))
    if number in D.D60_ALT_NATURE:
        alt = "benefic" if D.D60_ALT_NATURE[number] == "B" else "malefic"
        if alt != entry["nature"]:
            notes.append(f"nature disputed: other sources call it {alt}")
    if number in D.D60_DISPUTED:
        notes.append("nature disputed in the commentaries")
    if notes:
        entry["recension_notes"] = notes
    return entry


def d60_alignment() -> list[dict[str, Any]]:
    """Every D60 part (0.5 deg) holds a whole number of non-uniform nadiamsas, because each D60 boundary is a nadiamsa boundary."""
    out = []
    for k in range(1, 61):
        lo, hi = (k - 1) * 0.5, k * 0.5
        members = [i + 1 for i in range(150) if LOWER_F[i] >= lo - 1e-9 and UPPER_F[i] <= hi + 1e-9]
        out.append({"d60_part": k, "from": dms(lo), "to": dms(hi), "nadi_position_indices": members, "count": len(members)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# sign-based "Nadiamsa charts"
# ---------------------------------------------------------------------------------------------------------------------
METHODS: dict[str, dict[str, str]] = {
    "rayudu": {
        "title": "Rayudu triplet rule", "status": "documented",
        "rule": "Within each movable-fixed-dual triplet (Aries-Taurus-Gemini, Cancer-Leo-Virgo, Libra-Scorpio-Sagittarius, Capricorn-Aquarius-"
                "Pisces) the nadi chart sign is counted forward from the triplet's movable sign by the 12' part of the longitude. Equivalent to his "
                "'count anticlockwise from Virgo/Sagittarius/Pisces/Gemini' for fixed signs and 'from Cancer/Libra/Capricorn/Aries' for dual signs.",
        "source": "P.V.R. Rayudu, 'Nadi Amsha Chart' (Saptarishis, 2009): twelve worked placements and a complete example chart reproduce exactly.",
    },
    "odd_even": {
        "title": "Odd forward from Aries / even backward from Pisces", "status": "documented",
        "rule": "Odd signs (Aries, Gemini ...) count forward from Aries; even signs (Taurus, Cancer ...) count backward from Pisces. Same as the "
                "'alternate (Somanatha)' Parivritti rule and the common web-calculator convention.",
        "source": "dekhopanchang D-150 page (formula and two worked examples, one prose example there contains a slip, see guide 'errata'); "
                  "Parivritti alternate rule (PyJHora-derived), here applied to D150.",
    },
    "self": {
        "title": "From the sign itself (BPHS D60 principle)", "status": "documented-principle",
        "rule": "Counting starts at the natal sign for every sign - exactly how BPHS builds the D60 (degrees x 2 from the sign itself), here with "
                "degrees x 5 (12' parts).",
        "source": "BPHS ch.6 D60 rule generalised; Jagannatha Hora's custom D-N 'start from the base itself'.",
    },
    "navamsa_style": {
        "title": "Movable from itself, fixed from 9th, dual from 5th", "status": "family-option",
        "rule": "Start sign = the sign itself (movable), 9th from it (fixed), 5th from it (dual) - the BPHS Navamsa start, applied to 12' parts.",
        "source": "Jagannatha Hora 'custom divisional chart' start options (1st/9th/5th by modality).",
    },
    "panchamsa_style": {
        "title": "Movable from itself, fixed from 5th, dual from 9th", "status": "family-option",
        "rule": "Start sign = the sign itself (movable), 5th from it (fixed), 9th from it (dual).",
        "source": "Jagannatha Hora 'custom divisional chart' start options (1st/5th/9th by modality).",
    },
    "aries": {
        "title": "Every sign from Aries", "status": "family-option",
        "rule": "Part p (0-based) goes to sign p mod 12 whatever the natal sign. Jagannatha Hora's 'Aries as the base' option.",
        "source": "Jagannatha Hora custom D-N (base = Aries).",
    },
    "self_even_reversed": {
        "title": "From the sign itself, even signs counted from the end (D60 even-reversal analogue)", "status": "derived-extension",
        "rule": "As 'self' in odd signs; in even signs the 12' parts are counted from the sign's end, so part p goes to sign + (149 - p). The D150 counterpart "
                "of the D60 'even_reversed' tradition; derived here, not a published D150 rule.",
        "source": "D60 even-sign reversal (JHora option, BPHS 6.40 reading) extended to D150.",
    },
    "cyclic": {
        "title": "Parivritti cyclic", "status": "derived-extension",
        "rule": "Parts of the twelve signs run on one after another round the zodiac: sign s, part p -> (s x N + p) mod 12 (N = 150 -> 6s + p).",
        "source": "Parivritti 'cyclic' rule as listed for PyJHora's other divisions; its use for D150 is an extension made here, not a published D150 rule.",
    },
    "cyclic_even_reversed": {
        "title": "Parivritti, even signs reversed", "status": "derived-extension",
        "rule": "As cyclic, but the parts of an even sign (Taurus, Cancer ...) are taken last to first.",
        "source": "Parivritti 'even signs reversed' rule (PyJHora list), extended to D150 here.",
    },
}
METHOD_ORDER = list(METHODS)
DEFAULT_METHODS = ["rayudu", "odd_even", "self"]
_MODALITY_START = {"navamsa_style": (0, 8, 4), "panchamsa_style": (0, 4, 8)}


def _part0(deg: float, parts: int, division: str) -> int:
    if division == "equal":
        return equal_index(deg, parts) - 1
    if division == "unequal":
        if parts != 150:
            raise NadiError("the non-uniform division exists only for 150 parts")
        return unequal_index(deg) - 1
    raise NadiError(f"division must be one of {DIVISIONS}")


def chart_sign(sign: int, deg: float, method: str, parts: int = 150, division: str = "equal") -> int:
    """Sign of the D-`parts` chart that a point at `deg` of natal `sign` falls in, by the given placement rule."""
    if method not in METHODS:
        raise NadiError(f"Unknown method '{method}'. Use one of {METHOD_ORDER}")
    p = _part0(deg, parts, division)
    if method == "rayudu":
        if parts != 150:
            raise NadiError("the Rayudu rule is defined for D150 only")
        return (3 * (sign // 3) + p) % 12
    if method == "odd_even":
        return p % 12 if is_odd_sign(sign) else (11 - p % 12)
    if method == "self":
        return (sign + p) % 12
    if method in _MODALITY_START:
        return (sign + _MODALITY_START[method][modality(sign)] + p) % 12
    if method == "self_even_reversed":
        q = p if is_odd_sign(sign) else parts - 1 - p
        return (sign + q) % 12
    if method == "aries":
        return p % 12
    if method == "cyclic":
        return (sign * parts + p) % 12
    if method == "cyclic_even_reversed":
        q = parts - 1 - p if not is_odd_sign(sign) else p
        return (sign * parts + q) % 12
    raise NadiError(method)  # pragma: no cover


def varga_sign(lon: float, parts: int, method: str = "self") -> int:
    """Generic D-`parts` sign for an absolute longitude (used to cross-check D60 against the sibling shodasha server)."""
    sign, deg = split_longitude(lon)
    return chart_sign(sign, deg, method, parts=parts, division="equal")


def sign_name(i: int) -> str:
    return D.SIGNS[i % 12]


# ---------------------------------------------------------------------------------------------------------------------
# Jaimini chara karakas and Parashari special lagnas (pure arithmetic)
# ---------------------------------------------------------------------------------------------------------------------
def chara_karakas(lons: dict[str, float], scheme: int = 7) -> list[dict[str, Any]]:
    """Jaimini chara karakas: grahas ranked by degrees travelled in their sign, highest first. 7-karaka scheme: Sun..Saturn; 8-karaka scheme adds Rahu
    with its degrees reckoned backwards (30 - degrees). Returns karaka, graha, degrees and any tie."""
    if scheme not in (7, 8):
        raise NadiError("scheme must be 7 or 8")
    cand = {b: split_longitude(lons[b])[1] for b in D.PLANETS}
    if scheme == 8:
        cand["Rahu"] = round(30.0 - split_longitude(lons["Rahu"])[1], ROUND)
    order = sorted(cand.items(), key=lambda kv: -kv[1])
    names = D.KARAKAS_7 if scheme == 7 else D.KARAKAS_8
    out = []
    for i, (b, deg) in enumerate(order):
        tie = [o for o, dg in order if o != b and abs(dg - deg) < 1e-9]
        out.append({"karaka": names[i], "graha": b, "degrees_used": deg, "tied_with": tie})
    return out


def special_lagna_longitudes(sun_sunrise: float, elapsed_minutes: float) -> dict[str, float]:
    """BPHS ch.4: from the Sun's longitude at sunrise, Bhava Lagna advances a sign per 5 ghatis (0.25 deg/min), Hora Lagna a sign per 2.5 ghatis
    (0.5 deg/min), Ghati Lagna a sign per ghati of 24 minutes (1.25 deg/min; 1 vighati = 0.5 deg)."""
    return {"Bhava Lagna": (sun_sunrise + elapsed_minutes * 0.25) % 360.0, "Hora Lagna": (sun_sunrise + elapsed_minutes * 0.5) % 360.0,
            "Ghati Lagna": (sun_sunrise + elapsed_minutes * 1.25) % 360.0}
