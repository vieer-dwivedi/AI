"""Pure divisional-chart arithmetic (no ephemeris). Longitudes are sidereal degrees 0-360.

`divide(lon, n, method)` returns a `Division` with the varga sign, the part index, the position inside the part and the
position (0-30) the body would have inside the varga sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import varga_tables as T

PARASHARA = "parashara"
PARIVRITTI = ("cyclic", "even_reversed", "somanatha")
# The Parivritti formulas are generic, so every division above D1 supports all three (verified against PyJHora for each).
PARIVRITTI_SUPPORTED = {m: set(T.VARGAS) - {1} for m in PARIVRITTI}
# Named alternate rules defined for specific divisions (method name -> {division: description})
SPECIAL = {
    "jagannatha": {3: "Jagannatha Drekkana: Aries/Leo/Sagittarius-type signs use Ar-Le-Sg, Taurus-type Cp-Ta-Vi, Gemini-type Li-Aq-Ge, Cancer-type Cn-Sc-Pi"},
    "even_backward": {7: "even signs start from the 7th and count backward", 10: "even signs start from the 9th and count backward",
                      12: "even signs count backward from the sign itself", 60: "even signs count backward from the sign itself"},
    "even_backward_end_7th": {7: "even signs count backward and end in the 7th sign"},
    "even_reverse_9th": {10: "even signs start from the 9th counted backward (the 5th sign) and go backward"},
    "raman": {11: "B.V. Raman Ekadasamsa: the Rath rule reversed (anti-zodiacal)"},
    "from_sign": {30: "Shashtiamsa-like Trimsamsa: thirty 1-degree parts counted from the sign itself"},
    "from_aries": {60: "Shashtiamsa counted from Aries for every sign"},
    "krishna_mishra": {9: "Krishna Mishra / Rangacharya / Sanjay Rath Nadi Navamsa: fire from Aries and air from Libra forward, water from Cancer and earth from Capricorn backward"},
}
METHODS = ("parashara",) + PARIVRITTI + tuple(SPECIAL)
SUPPORTED = sorted(T.VARGAS)
# Divisions built by applying two divisions in sequence (Parashara-traditional rule of Jagannatha Hora)
NESTED = {81: (9, 9), 108: (9, 12), 144: (12, 12)}
JAGANNATHA_D3 = [(0, 4, 8), (9, 1, 5), (6, 10, 2), (3, 7, 11)]


def methods_for(n: int) -> list:
    out = ["parashara"] + [m for m in PARIVRITTI if n in PARIVRITTI_SUPPORTED[m]]
    out += [m for m, d in SPECIAL.items() if n in d]
    return out


class VargaError(ValueError):
    pass


@dataclass
class Division:
    n: int
    sign: int           # 0-11 varga sign
    part: int           # 0-based part index inside the natal sign
    part_size: float    # degrees of the part
    deg_in_part: float  # degrees travelled inside the part
    fraction: float     # 0-1 progress through the part
    varga_degree: float  # position (0-30) inside the varga sign, proportional
    natal_sign: int
    natal_degree: float
    method: str

    @property
    def phase(self) -> str:
        """BPHS 7.13-16: full effect at the beginning, medium in the middle, nil at the end of a division."""
        if self.fraction < 1 / 3:
            return "beginning"
        if self.fraction < 2 / 3:
            return "middle"
        return "end"


def is_odd(sign: int) -> bool:
    """Aries (index 0) is an odd sign."""
    return sign % 2 == 0


def quality(sign: int) -> int:
    return sign % 3  # 0 movable, 1 fixed, 2 dual


def element(sign: int) -> int:
    return sign % 4  # 0 fire, 1 earth, 2 air, 3 water


def _trimsamsa(sign: int, d: float):
    """Unequal D30. Returns (varga sign, segment index, segment start, segment size)."""
    odd = is_odd(sign)
    table = T.D30_ODD if odd else T.D30_EVEN
    signs = T.D30_SIGN_ODD if odd else T.D30_SIGN_EVEN
    start = 0.0
    for i, (_, size, _) in enumerate(table):
        if d < start + size - 1e-12 or i == len(table) - 1:
            return signs[i], i, start, size
        start += size
    raise AssertionError


def _parashara_start(n: int, s: int):
    """Return a function part->sign for the Parashara (BPHS) rule of division `n`; None for special cases."""
    q, e, odd = quality(s), element(s), is_odd(s)
    if n == 1:
        return lambda p: s
    if n == 2:
        return lambda p: [4, 3][p] if odd else [3, 4][p]  # Sun hora = Leo, Moon hora = Cancer
    if n == 3:
        return lambda p: (s + (0, 4, 8)[p]) % 12
    if n == 4:
        return lambda p: (s + 3 * p) % 12
    if n == 5:
        return lambda p: (0, 10, 8, 2, 6)[p] if odd else (1, 5, 11, 9, 7)[p]
    if n == 6:
        st = 0 if odd else 6
    elif n == 7:
        st = s if odd else s + 6
    elif n == 8:
        st = (0, 8, 4)[q]
    elif n == 9:
        st = (s, s + 8, s + 4)[q]
    elif n == 10:
        st = s if odd else s + 8
    elif n == 11:
        st = (-s) % 12  # Sanjay Rath / Jagannatha Hora rule
    elif n == 12:
        st = s
    elif n == 16:
        st = (0, 4, 8)[q]
    elif n == 20:
        st = (0, 8, 4)[q]
    elif n == 24:
        st = 4 if odd else 3
    elif n == 27:
        st = (0, 3, 6, 9)[e]
    elif n == 40:
        st = 0 if odd else 6
    elif n == 45:
        st = (0, 4, 8)[q]
    elif n == 60:
        st = s
    else:
        raise VargaError(f"D{n} is not supported. Supported: {SUPPORTED}")
    return lambda p: (st + p) % 12


def _parivritti(method: str, n: int, s: int, p: int) -> int:
    odd = is_odd(s)
    if method == "cyclic":
        return (s * n + p) % 12
    if method == "even_reversed":
        pp = p if odd else n - 1 - p
        return (s * n + pp) % 12
    # somanatha / alternate: odd signs draw consecutive signs ascending from Aries (running across successive odd signs),
    # even signs consecutive signs descending from Pisces (running across successive even signs).
    k = s // 2
    return (k * n + p) % 12 if odd else (11 - (k * n + p)) % 12


def _special_sign(method: str, n: int, s: int, p: int) -> int:
    odd = is_odd(s)
    if method == "jagannatha":
        return JAGANNATHA_D3[s % 4][p]
    if method == "even_backward":
        if n == 7:
            return (s + p) % 12 if odd else (s - (p + 6)) % 12
        if n == 10:
            return (s + p) % 12 if odd else (s - p - 4) % 12
        return (s + p) % 12 if odd else (s - p) % 12  # D12, D60
    if method == "even_backward_end_7th":
        return (s + p) % 12 if odd else (s - p) % 12
    if method == "even_reverse_9th":
        return (s + p) % 12 if odd else (s - (p + 8)) % 12
    if method == "raman":
        return (11 - ((-s + p) % 12)) % 12
    if method == "from_sign":
        return (s + p) % 12
    if method == "from_aries":
        return p % 12
    if method == "krishna_mishra":
        seed, direction = ((0, 1), (9, -1), (6, 1), (3, -1))[element(s)]  # fire, earth, air, water
        return (seed + direction * p) % 12
    raise AssertionError(method)


def _check_method(n: int, method: str) -> None:
    if method == PARASHARA:
        return
    if method in PARIVRITTI:
        if n not in PARIVRITTI_SUPPORTED[method]:
            raise VargaError(f"Method '{method}' is not defined for D{n}. Defined for: {sorted(PARIVRITTI_SUPPORTED[method])}")
        return
    if method in SPECIAL:
        if n not in SPECIAL[method]:
            raise VargaError(f"Method '{method}' is defined only for {['D%d' % k for k in SPECIAL[method]]}, not D{n}")
        return
    raise VargaError(f"Unknown method '{method}'. Use one of {METHODS}")


def divide(longitude: float, n: int, method: str = PARASHARA) -> Division:
    if n not in T.VARGAS:
        raise VargaError(f"D{n} is not supported. Supported: {SUPPORTED}")
    method = (method or PARASHARA).lower()
    _check_method(n, method)
    lon = round(longitude % 360.0, 9) % 360.0
    s = int(lon // 30)
    d = lon - 30 * s
    if n == 30 and method == PARASHARA:
        vs, idx, start, size = _trimsamsa(s, d)
        frac = (d - start) / size
        return Division(30, vs, idx, size, d - start, frac, 30 * frac, s, d, method)
    size = 30.0 / n
    p = min(int(d / size + 1e-9), n - 1)
    frac = min(max((d - p * size) / size, 0.0), 1.0)
    if method == PARASHARA:
        if n in NESTED:
            a, b = NESTED[n]
            first = divide(lon, a)
            second = divide(first.sign * 30 + first.varga_degree, b)
            vs = second.sign
        elif n == 150:
            vs = (s + p) % 12  # uniform 12-arc-minute parts counted from the sign itself (Jagannatha Hora / PVR)
        else:
            vs = _parashara_start(n, s)(p)
    elif method in PARIVRITTI:
        vs = _parivritti(method, n, s, p)
    else:
        vs = _special_sign(method, n, s, p)
    return Division(n, vs, p, size, d - p * size, frac, 30 * frac, s, d, method)


def sign_of(longitude: float) -> int:
    return int((longitude % 360.0) // 30)


# --------------------------------------------------------------------------------------------------------------------
# deities / names per division
# --------------------------------------------------------------------------------------------------------------------
def deity(div: Division) -> Optional[str]:
    """Presiding deity (or Shashtiamsa name) of the division, per BPHS ch.6. Only for the Parashara rule."""
    n, s, p = div.n, div.natal_sign, div.part
    odd = is_odd(s)
    q = T.QUALITIES[quality(s)]
    if n == 2:
        return "Surya (Sun hora)" if (p == 0) == odd else "Chandra (Moon hora)"
    if n == 3:
        return T.D3_DEITIES[p]
    if n == 4:
        return T.D4_DEITIES[p]
    if n == 7:
        return T.D7_DEITIES[p] if odd else T.D7_DEITIES[6 - p]
    if n == 9:
        return T.D9_DEITY_BY_QUALITY[q][p % 3]
    if n == 10:
        return T.D10_DEITIES[p] if odd else T.D10_DEITIES[9 - p]
    if n == 12:
        return T.D12_DEITIES[p % 4]
    if n == 16:
        return T.D16_DEITIES[p % 4] if odd else T.D16_DEITIES[3 - (p % 4)]
    if n == 20:
        return (T.D20_ODD if odd else T.D20_EVEN)[p]
    if n == 24:
        seq = T.D24_ODD * 2
        return seq[p] if odd else list(reversed(seq))[p]
    if n == 27:
        return T.D27_DEITIES[p] if odd else T.D27_DEITIES[26 - p]
    if n == 30:
        return (T.D30_ODD if odd else T.D30_EVEN)[p][2]
    if n == 40:
        return T.D40_DEITIES[p % 12]
    if n == 45:
        return T.D45_DEITIES[q][p % 3]
    if n == 60:
        return d60_entry(div)[0]
    return None


def d60_entry(div: Division):
    """(name, 'B'|'M', 1-based index in the odd-sign list)"""
    s, p = div.natal_sign, div.part
    idx = p if is_odd(s) else 59 - p
    name, nat = T.D60[idx]
    return name, nat, idx + 1


def d30_lord(div: Division) -> str:
    odd = is_odd(div.natal_sign)
    return (T.D30_ODD if odd else T.D30_EVEN)[div.part][0]


def hora_lord(div: Division) -> str:
    return "Sun" if (div.part == 0) == is_odd(div.natal_sign) else "Moon"


def varga_lord(div: Division) -> str:
    """Lord of the varga sign (the 'varga-pati' used in dignity checks)."""
    return T.SIGN_LORDS[div.sign]
