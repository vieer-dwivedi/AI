"""Pure Ashtakavarga computation: BAV, Prastara, SAV, Trikona/Ekadhipatya Shodhana, Sodhya Pinda.

No ephemeris, no I/O. A chart is a mapping {"Sun": sign_index, ..., "Lagna": sign_index} with sign indexes 0..11
(0 = Aries). Optional "Rahu"/"Ketu" entries are only used for the Ekadhipatya occupancy test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import av_data as D


class AshtakavargaError(ValueError):
    pass


@dataclass
class AVOptions:
    moon_table: str = "standard"          # 'standard' | 'pvr'
    rasimana: str = "standard"            # 'standard' (Virgo 5) | 'virgo6'
    lagna_occupies: bool = False          # does the lagna sign count as "occupied" in Ekadhipatya?
    nodes_occupy: bool = False            # do Rahu/Ketu count as occupants in Ekadhipatya?

    def describe(self) -> dict[str, Any]:
        return {"moon_table": self.moon_table, "rasimana": self.rasimana, "lagna_occupies": self.lagna_occupies,
                "nodes_occupy": self.nodes_occupy}


def _check_chart(chart: dict[str, int]) -> None:
    for k in D.SOURCES:
        if k not in chart:
            raise AshtakavargaError(f"chart is missing '{k}'")
        if not isinstance(chart[k], int) or not 0 <= chart[k] <= 11:
            raise AshtakavargaError(f"sign index of {k} must be an int 0..11, got {chart[k]!r}")


def compute_prastara(chart: dict[str, int], opts: Optional[AVOptions] = None) -> dict[str, dict[str, list[int]]]:
    """prastara[target][source] = 12 values (0/1), one per sign: does `source` give a bindu to `target` in that sign."""
    opts = opts or AVOptions()
    _check_chart(chart)
    tables = D.contrib_tables(opts.moon_table)
    out: dict[str, dict[str, list[int]]] = {}
    for tgt in D.PLANETS:
        out[tgt] = {}
        for src in D.SOURCES:
            row = [0] * 12
            for h in tables[tgt][src]:
                row[(chart[src] + h - 1) % 12] = 1
            out[tgt][src] = row
    return out


def compute_bav(chart: dict[str, int], opts: Optional[AVOptions] = None) -> dict[str, list[int]]:
    pr = compute_prastara(chart, opts)
    return {t: [sum(pr[t][s][i] for s in D.SOURCES) for i in range(12)] for t in D.PLANETS}


def compute_sav(bav: dict[str, list[int]]) -> list[int]:
    return [sum(bav[p][i] for p in D.PLANETS) for i in range(12)]


def compute_lagna_bav(chart: dict[str, int]) -> dict[str, Any]:
    """Supplementary Lagna ashtakavarga (49 bindus). Not part of the standard Sarvashtakavarga."""
    _check_chart(chart)
    rows = {}
    for src, houses in D.LAGNA_CONTRIB.items():
        row = [0] * 12
        for h in houses:
            row[(chart[src] + h - 1) % 12] = 1
        rows[src] = row
    return {"prastara": rows, "bav": [sum(rows[s][i] for s in D.SOURCES) for i in range(12)]}


# ------------------------------------------------------------------------------------------------ shodhana
def trikona_shodhana(row: list[int]) -> tuple[list[int], list[dict[str, Any]]]:
    """BPHS Trikona Shodhana. Per trine: if any sign has 0 -> unchanged; if all equal -> all 0; else subtract the
    smallest value from each of the three (the sign with the least keeps 0)."""
    out = list(row)
    steps = []
    for gi, grp in enumerate(D.TRIKONA_GROUPS):
        vals = [row[i] for i in grp]
        if 0 in vals:
            rule, new = "a zero is present: no reduction", vals
        elif vals[0] == vals[1] == vals[2]:
            rule, new = "all three equal: all become 0", [0, 0, 0]
        else:
            m = min(vals)
            rule, new = f"subtract the smallest ({m}) from each", [v - m for v in vals]
        for i, v in zip(grp, new):
            out[i] = v
        steps.append({"trine": D.TRIKONA_GROUP_NAMES[gi], "signs": [D.SIGNS[i] for i in grp], "before": vals,
                      "after": new, "rule": rule})
    return out, steps


def occupied_signs(chart: dict[str, int], opts: AVOptions) -> set[int]:
    occ = {chart[p] for p in D.PLANETS}
    if opts.lagna_occupies:
        occ.add(chart["Lagna"])
    if opts.nodes_occupy:
        for n in ("Rahu", "Ketu"):
            if n in chart:
                occ.add(chart[n])
    return occ


def ekadhipatya_shodhana(row: list[int], occupied: set[int]) -> tuple[list[int], list[dict[str, Any]]]:
    """BPHS Ekadhipatya Shodhana (verified against the Sanskrit of BPHS ch. 68 vv.1-6). For each planet owning two signs
    (Mars, Venus, Mercury, Jupiter, Saturn), on the post-trikona values (a, b):
      * a zero in either sign -> no reduction;  * both occupied -> no reduction;
      * both empty: equal -> both 0, unequal -> both take the smaller value;
      * one occupied (o) and one empty (e): e > o -> e := o ;  e <= o -> e := 0.
    Sun and Moon own one sign each and are never reduced."""
    out = list(row)
    steps = []
    for lord, (i, j) in D.EKADHIPATYA_PAIRS.items():
        a, b = out[i], out[j]
        oi, oj = i in occupied, j in occupied
        if a == 0 or b == 0:
            rule, na, nb = "one sign has no bindu: no reduction", a, b
        elif oi and oj:
            rule, na, nb = "both signs occupied by planets: no reduction", a, b
        elif not oi and not oj:
            if a == b:
                rule, na, nb = "both empty and equal: both become 0", 0, 0
            else:
                m = min(a, b)
                rule, na, nb = f"both empty and unequal: both take the smaller value ({m})", m, m
        else:
            occ_v, emp_v = (a, b) if oi else (b, a)
            if emp_v > occ_v:
                rule, new_emp = f"one occupied: the empty sign (larger) is reduced to the occupied value ({occ_v})", occ_v
            else:
                rule, new_emp = "one occupied: the empty sign (not larger) becomes 0", 0
            na, nb = (a, new_emp) if oi else (new_emp, b)
        out[i], out[j] = na, nb
        steps.append({"lord": lord, "signs": [D.SIGNS[i], D.SIGNS[j]], "occupied": [oi, oj], "before": [a, b],
                      "after": [na, nb], "rule": rule})
    return out, steps


def shodhana_all(chart: dict[str, int], bav: dict[str, list[int]], opts: Optional[AVOptions] = None) -> dict[str, Any]:
    opts = opts or AVOptions()
    occ = occupied_signs(chart, opts)
    res: dict[str, Any] = {"trikona": {}, "ekadhipatya": {}, "trikona_steps": {}, "ekadhipatya_steps": {},
                           "occupied_signs": sorted(D.SIGNS[i] for i in occ)}
    for p in D.PLANETS:
        t_row, t_steps = trikona_shodhana(bav[p])
        e_row, e_steps = ekadhipatya_shodhana(t_row, occ)
        res["trikona"][p], res["ekadhipatya"][p] = t_row, e_row
        res["trikona_steps"][p], res["ekadhipatya_steps"][p] = t_steps, e_steps
    res["shodhita_sav"] = compute_sav(res["ekadhipatya"])
    res["trikona_sav"] = compute_sav(res["trikona"])
    return res


# ------------------------------------------------------------------------------------------------ pinda
def sodhya_pinda(chart: dict[str, int], shodhita: dict[str, list[int]], opts: Optional[AVOptions] = None) -> dict[str, Any]:
    """Rasi Pinda = sum(shodhita[sign] * rasimana[sign]); Graha Pinda = sum over the 7 planets of
    shodhita[sign of planet] * grahamana[planet]; Sodhya (Yoga) Pinda = Rasi + Graha pinda."""
    opts = opts or AVOptions()
    rm = D.RASIMANA[opts.rasimana]
    out = {}
    for p in D.PLANETS:
        row = shodhita[p]
        rasi_terms = [row[i] * rm[i] for i in range(12)]
        graha_terms = {q: row[chart[q]] * D.GRAHAMANA[q] for q in D.PLANETS}
        rp, gp = sum(rasi_terms), sum(graha_terms.values())
        out[p] = {"rasi_pinda": rp, "graha_pinda": gp, "sodhya_pinda": rp + gp, "rasi_terms": rasi_terms,
                  "graha_terms": graha_terms}
    return out


def mod_remainder(value: int, n: int) -> int:
    r = value % n
    return n if r == 0 else r


# ------------------------------------------------------------------------------------------------ helpers
def house_values(sign_values: list[int], lagna_sign: int) -> list[int]:
    """Re-index 12 per-sign values into houses 1..12 counted from `lagna_sign`."""
    return [sign_values[(lagna_sign + h) % 12] for h in range(12)]


def full_report(chart: dict[str, int], opts: Optional[AVOptions] = None) -> dict[str, Any]:
    opts = opts or AVOptions()
    pr = compute_prastara(chart, opts)
    bav = {t: [sum(pr[t][s][i] for s in D.SOURCES) for i in range(12)] for t in D.PLANETS}
    sav = compute_sav(bav)
    sh = shodhana_all(chart, bav, opts)
    sp = sodhya_pinda(chart, sh["ekadhipatya"], opts)
    return {"prastara": pr, "bav": bav, "sav": sav, "shodhana": sh, "pinda": sp}


def validate(bav: dict[str, list[int]], sav: list[int]) -> list[str]:
    problems = []
    for p, exp in D.EXPECTED_TOTALS.items():
        if sum(bav[p]) != exp:
            problems.append(f"{p} BAV totals {sum(bav[p])}, expected {exp}")
    if sum(sav) != D.EXPECTED_SAV_TOTAL:
        problems.append(f"SAV totals {sum(sav)}, expected {D.EXPECTED_SAV_TOTAL}")
    return problems
