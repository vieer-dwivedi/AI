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


# ---------------------------------------------------------------------------------------------------------
# shodhana (reductions) and pindas  (BPHS ch. 70-72; PVR "Vedic Astrology: An Integrated Approach")
# ---------------------------------------------------------------------------------------------------------
RASIMANA = {"pvr": [7, 10, 8, 4, 10, 6, 7, 8, 9, 5, 11, 12], "alternate": [7, 10, 8, 4, 10, 5, 7, 8, 9, 5, 11, 12]}  # the sources differ on Virgo (6 or 5)
GRAHAMANA = [5, 5, 8, 5, 10, 7, 5]
DUAL_OWNED = [(0, 7), (2, 5), (8, 11), (1, 6), (9, 10)]  # Mars, Mercury, Jupiter, Venus, Saturn


def trikona_sodhana(bav: dict[int, list[int]]) -> dict[int, list[int]]:
    """Trikona shodhana: for each trine of signs (r, r+4, r+8): any zero -> unchanged; all equal -> all zero; else subtract the minimum."""
    out = {t: row[:] for t, row in bav.items()}
    for t in range(7):
        row = out[t]
        for r in range(4):
            a, b, c = row[r], row[r + 4], row[r + 8]
            if a == 0 or b == 0 or c == 0:
                continue
            if a == b == c:
                row[r] = row[r + 4] = row[r + 8] = 0
            else:
                m = min(a, b, c)
                row[r] -= m
                row[r + 4] -= m
                row[r + 8] -= m
    return out


def ekadhipatya_sodhana(bav: dict[int, list[int]], occupied: set[int]) -> dict[int, list[int]]:
    """Ekadhipatya shodhana on the five pairs of signs owned by one planet (Mars, Mercury, Jupiter, Venus, Saturn), applied to every planet's BAV.
    Both occupied -> unchanged; one occupied: empty sign becomes 0 if not higher, else equals the occupied one; both empty: equal -> both 0, unequal -> both the lower."""
    out = {t: row[:] for t, row in bav.items()}
    for t in range(7):
        row = out[t]
        for r1, r2 in DUAL_OWNED:
            o1, o2 = r1 in occupied, r2 in occupied
            if row[r1] == 0 or row[r2] == 0 or (o1 and o2):
                continue
            if not o1 and not o2:
                if row[r1] != row[r2]:
                    m = min(row[r1], row[r2])
                    row[r1] = row[r2] = m
                else:
                    row[r1] = row[r2] = 0
            elif o1:
                row[r2] = 0 if row[r2] <= row[r1] else row[r1]
            else:
                row[r1] = 0 if row[r1] <= row[r2] else row[r2]
    return out


def pindas(bav: dict[int, list[int]], chart: Chart, rasimana: str = "pvr") -> dict[str, Any]:
    mult = RASIMANA[rasimana]
    out = {}
    for t in range(7):
        rasi = sum(b * m for b, m in zip(bav[t], mult))
        graha = sum(GRAHAMANA[rp] * bav[t][chart.sign_of(rp)] for rp in range(7))
        out[PLANETS[t]] = {"rasi_pinda": rasi, "graha_pinda": graha, "sodhya_pinda": rasi + graha}
    return out


def shodhana_report(chart: Chart, rasimana: str = "pvr", count_lagna_and_nodes_as_occupants: bool = True) -> dict[str, Any]:
    if rasimana not in RASIMANA:
        raise C.ArudhaError("rasimana must be 'pvr' or 'alternate'")
    bav = bhinna(chart)
    tri = trikona_sodhana(bav)
    occ = {chart.sign_of(p) for p in range(7)}
    if count_lagna_and_nodes_as_occupants:
        occ |= {chart.sign_of(C.RAHU), chart.sign_of(C.KETU), chart.lagna}
    eka = ekadhipatya_sodhana(tri, occ)
    return {
        "rasimana_multipliers": rasimana, "occupied_signs_counted": sorted(C.SIGN_ABBR[s] for s in occ),
        "after_trikona": {PLANETS[t]: {C.SIGN_ABBR[s]: v for s, v in enumerate(tri[t])} for t in range(7)},
        "after_ekadhipatya_sodhita": {PLANETS[t]: {"total": sum(eka[t]), "by_sign": {C.SIGN_ABBR[s]: v for s, v in enumerate(eka[t])}} for t in range(7)},
        "sodhita_sarva_by_sign": {C.SIGN_ABBR[s]: sum(eka[t][s] for t in range(7)) for s in range(12)},
        "pindas": pindas(eka, chart, rasimana),
        "note": "Occupied signs include Lagna and the nodes by default (JHora convention); sources differ on Virgo's rasimana multiplier (6 in PVR, 5 elsewhere).",
    }
