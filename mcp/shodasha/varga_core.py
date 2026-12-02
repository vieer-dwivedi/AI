"""Pure divisional-chart arithmetic (no ephemeris). Longitudes are sidereal degrees 0-360.

`divide(lon, n, method)` returns a `Division` with the varga sign, the part index, the position inside the part and the
position (0-30) the body would have inside the varga sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import varga_tables as T

PARASHARA = "parashara"
METHODS = ("parashara", "cyclic", "even_reversed", "somanatha")
PARIVRITTI_SUPPORTED = {
    "cyclic": {2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 16, 20, 40, 45},
    "even_reversed": {2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 16, 20, 27, 40, 45},
    "somanatha": {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 27, 40, 45},
}
SUPPORTED = sorted(T.VARGAS)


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
    if n not in PARIVRITTI_SUPPORTED[method]:
        raise VargaError(f"Method '{method}' is not defined for D{n}. Defined for: {sorted(PARIVRITTI_SUPPORTED[method])}")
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


def divide(longitude: float, n: int, method: str = PARASHARA) -> Division:
    if n not in T.VARGAS:
        raise VargaError(f"D{n} is not supported. Supported: {SUPPORTED}")
    method = (method or PARASHARA).lower()
    if method not in METHODS:
        raise VargaError(f"Unknown method '{method}'. Use one of {METHODS}")
    lon = round(longitude % 360.0, 9) % 360.0
    s = int(lon // 30)
    d = lon - 30 * s
    if n == 30:
        if method != PARASHARA:
            raise VargaError("Alternate (Parivritti) schemes are not defined for D30 here; only the Parashara unequal division.")
        vs, idx, start, size = _trimsamsa(s, d)
        frac = (d - start) / size
        return Division(30, vs, idx, size, d - start, frac, 30 * frac, s, d, method)
    size = 30.0 / n
    p = min(int(d / size + 1e-9), n - 1)
    frac = min(max((d - p * size) / size, 0.0), 1.0)
    if method == PARASHARA:
        vs = _parashara_start(n, s)(p)
    else:
        vs = _parivritti(method, n, s, p)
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
