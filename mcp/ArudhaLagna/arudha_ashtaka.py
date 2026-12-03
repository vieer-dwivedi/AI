"""Ashtakavarga (BPHS standard tables) read against the arudhas.

Rath uses Sarva/Bhinna ashtakavarga bindus with Narayana Dasa and with the padas; this module only computes and relates the numbers.
Standard BAV totals: Sun 48, Moon 49, Mars 39, Mercury 54, Jupiter 56, Venus 52, Saturn 39 (SAV 337), Lagna 49.
"""

from __future__ import annotations

from typing import Any

import arudha_core as C
from arudha_core import Chart, PLANETS, sign_at, sign_ref

# TABLE[target][source] = benefic houses counted from the source. target 0..6 = Sun..Saturn; source 0..6 the same, 7 = Lagna.
TABLE: dict[int, list[list[int]]] = {
    0: [[1, 2, 4, 7, 8, 9, 10, 11], [3, 6, 10, 11], [1, 2, 4, 7, 8, 9, 10, 11], [3, 5, 6, 9, 10, 11, 12], [5, 6, 9, 11], [6, 7, 12], [1, 2, 4, 7, 8, 9, 10, 11], [3, 4, 6, 10, 11, 12]],
    1: [[3, 6, 7, 8, 10, 11], [1, 3, 6, 7, 9, 10, 11], [2, 3, 5, 6, 10, 11], [1, 3, 4, 5, 7, 8, 10, 11], [1, 2, 4, 7, 8, 10, 11], [3, 4, 5, 7, 9, 10, 11], [3, 5, 6, 11], [3, 6, 10, 11]],
    2: [[3, 5, 6, 10, 11], [3, 6, 11], [1, 2, 4, 7, 8, 10, 11], [3, 5, 6, 11], [6, 10, 11, 12], [6, 8, 11, 12], [1, 4, 7, 8, 9, 10, 11], [1, 3, 6, 10, 11]],
    3: [[5, 6, 9, 11, 12], [2, 4, 6, 8, 10, 11], [1, 2, 4, 7, 8, 9, 10, 11], [1, 3, 5, 6, 9, 10, 11, 12], [6, 8, 11, 12], [1, 2, 3, 4, 5, 8, 9, 11], [1, 2, 4, 7, 8, 9, 10, 11], [1, 2, 4, 6, 8, 10, 11]],
    4: [[1, 2, 3, 4, 7, 8, 9, 10, 11], [2, 5, 7, 9, 11], [1, 2, 4, 7, 8, 10, 11], [1, 2, 4, 5, 6, 9, 10, 11], [1, 2, 3, 4, 7, 8, 10, 11], [2, 5, 6, 9, 10, 11], [3, 5, 6, 12], [1, 2, 4, 5, 6, 7, 9, 10, 11]],
    5: [[8, 11, 12], [1, 2, 3, 4, 5, 8, 9, 11, 12], [3, 4, 6, 9, 11, 12], [3, 5, 6, 9, 11], [5, 8, 9, 10, 11], [1, 2, 3, 4, 5, 8, 9, 10, 11], [3, 4, 5, 8, 9, 10, 11], [1, 2, 3, 4, 5, 8, 9, 11]],
    6: [[1, 2, 4, 7, 8, 10, 11], [3, 6, 11], [3, 5, 6, 10, 11, 12], [6, 8, 9, 10, 11, 12], [5, 6, 11, 12], [6, 11, 12], [3, 5, 6, 11], [1, 3, 4, 6, 10, 11]],
}
LAGNA_TABLE = [[3, 4, 6, 10, 11, 12], [3, 6, 10, 11, 12], [1, 3, 6, 10, 11], [1, 2, 4, 6, 8, 10, 11], [1, 2, 4, 5, 6, 7, 9, 10, 11], [1, 2, 3, 4, 5, 8, 9], [1, 3, 4, 6, 10, 11], [3, 6, 10, 11]]
STANDARD_TOTALS = {0: 48, 1: 49, 2: 39, 3: 54, 4: 56, 5: 52, 6: 39}


def _refs(chart: Chart) -> list[int]:
    return [chart.sign_of(p) for p in range(7)] + [chart.lagna]


def bhinna(chart: Chart) -> dict[int, list[int]]:
    """BAV of the seven planets: bindus per sign (12 numbers each)."""
    refs = _refs(chart)
    out: dict[int, list[int]] = {}
    for t in range(7):
        row = [0] * 12
        for src, houses in enumerate(TABLE[t]):
            for h in houses:
                row[sign_at(refs[src], h)] += 1
        out[t] = row
    return out


def lagna_bhinna(chart: Chart) -> list[int]:
    refs = _refs(chart)
    row = [0] * 12
    for src, houses in enumerate(LAGNA_TABLE):
        for h in houses:
            row[sign_at(refs[src], h)] += 1
    return row


def sarva(bav: dict[int, list[int]]) -> list[int]:
    return [sum(bav[t][s] for t in range(7)) for s in range(12)]


def read_against_padas(chart: Chart, pada_signs: dict[str, int]) -> dict[str, Any]:
    bav = bhinna(chart)
    sav = sarva(bav)
    avg = sum(sav) / 12.0
    al = pada_signs["A1"]

    def at(sign: int) -> dict[str, Any]:
        return {"sign": sign_ref(sign), "sav": sav[sign], "vs_average": round(sav[sign] - avg, 2), "bhinna": {PLANETS[t]: bav[t][sign] for t in range(7)}}

    return {
        "sav_by_sign": {C.SIGNS_EN[s]: sav[s] for s in range(12)}, "sav_total": sum(sav), "sav_average_per_sign": round(avg, 2),
        "bhinna_by_planet": {PLANETS[t]: {"total": sum(bav[t]), "by_sign": {C.SIGN_ABBR[s]: bav[t][s] for s in range(12)}} for t in range(7)},
        "lagna_bhinna": {C.SIGN_ABBR[s]: v for s, v in enumerate(lagna_bhinna(chart))},
        "at_lagna": at(chart.lagna), "at_padas": {k: at(v) for k, v in pada_signs.items()},
        "houses_from_lagna": [{"house": h, "sav": sav[sign_at(chart.lagna, h)]} for h in range(1, 13)],
        "houses_from_AL": [{"house": h, "sav": sav[sign_at(al, h)]} for h in range(1, 13)],
        "note": "Sun..Saturn with Lagna as contributor (Rahu/Ketu excluded), standard BPHS tables; about 28 per sign is average; no shodhana reductions applied.",
    }
