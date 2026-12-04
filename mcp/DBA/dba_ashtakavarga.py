"""DBA Phase D support: Ashtakavarga (Bhinnashtakavarga and Sarvashtakavarga). Pure, no ephemeris.

Facts only: a bindu is a count of how many of the eight contributors (Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn,
Lagna) are in a "benefic place" for a given planet, counted by whole signs from the contributor's natal sign. The numbers say
nothing about what a transit does; no source gives evidence beyond tradition, and the threshold lore (e.g. "28 bindus
is good") is NOT built.

TWO TABLE VARIANTS (option `variant`). The sources disagree on four entries; the totals are identical in both:
  standard  Moon from Moon 1,3,6,7,10,11; Moon from Mars 2,3,5,6,9,10,11; Moon from Jupiter 1,4,7,8,10,11,12; Venus from Mars 3,5,6,9,11,12
  pvr_rao   Moon from Moon + 9th; Moon from Mars without the 9th; Moon from Jupiter with the 2nd instead of the 12th;
            Venus from Mars with the 4th instead of the 5th (PyJHora's defaults, which its comments attribute to PVR Narasimha
            Rao's book; the two variants are what PyJHora's six `moon_*` / `venus_*` flags switch)
Which variant is the BPHS verse is NOT settled here: BPHS 66.43-68 (read in the Devanagari 2026-12-02) lists the rekha
places house by house in compounds that I decoded only where they agreed with the Sun's table (66.44-46: 2nd/11th/1st
Saturn-Mars-Sun, 5th Jupiter-Mercury, 3rd Mercury-Moon-Lagna, 4th Lagna-Sun-Saturn-Mars, 6th, 7th, 9th as in the table), not
for the four disputed entries. Default `standard` = my original table; use `pvr_rao` to match PyJHora.

TABLE: `BENEFIC_PLACES[planet][contributor]` = houses (counted from the contributor's sign, 1 = the same sign) in which
`planet` receives a bindu from that contributor. Written from the standard Parashari table (BPHS ch.66-68; the Devanagari
verses are cryptic compounds and were NOT decoded here) and pinned by three checks:
  1. the known totals: Sun 48, Moon 49, Mars 39, Mercury 54, Jupiter 56, Venus 52, Saturn 39; Sarvashtakavarga 337
  2. a hand-worked chart in test/test_ashtakavarga.py
  3. test/diff_ashtakavarga.py: the same numbers from PyJHora on random charts (its Moon / Venus variants are options there)
Not built: Trikona and Ekadhipatya sodhana (reductions), Pinda values, Kakshya, Prastara display beyond the per-contributor
rows, the Rahu/Ketu contributions of some schools.
"""
import dba_context as ctx

CONTRIBUTORS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Lagna")
BAV_TOTALS = {"Sun": 48, "Moon": 49, "Mars": 39, "Mercury": 54, "Jupiter": 56, "Venus": 52, "Saturn": 39}
SAV_TOTAL = 337

BENEFIC_PLACES = {
    "Sun": {"Sun": (1, 2, 4, 7, 8, 9, 10, 11), "Moon": (3, 6, 10, 11), "Mars": (1, 2, 4, 7, 8, 9, 10, 11),
            "Mercury": (3, 5, 6, 9, 10, 11, 12), "Jupiter": (5, 6, 9, 11), "Venus": (6, 7, 12),
            "Saturn": (1, 2, 4, 7, 8, 9, 10, 11), "Lagna": (3, 4, 6, 10, 11, 12)},
    "Moon": {"Sun": (3, 6, 7, 8, 10, 11), "Moon": (1, 3, 6, 7, 10, 11), "Mars": (2, 3, 5, 6, 9, 10, 11),
             "Mercury": (1, 3, 4, 5, 7, 8, 10, 11), "Jupiter": (1, 4, 7, 8, 10, 11, 12),
             "Venus": (3, 4, 5, 7, 9, 10, 11), "Saturn": (3, 5, 6, 11), "Lagna": (3, 6, 10, 11)},
    "Mars": {"Sun": (3, 5, 6, 10, 11), "Moon": (3, 6, 11), "Mars": (1, 2, 4, 7, 8, 10, 11), "Mercury": (3, 5, 6, 11),
             "Jupiter": (6, 10, 11, 12), "Venus": (6, 8, 11, 12), "Saturn": (1, 4, 7, 8, 9, 10, 11),
             "Lagna": (1, 3, 6, 10, 11)},
    "Mercury": {"Sun": (5, 6, 9, 11, 12), "Moon": (2, 4, 6, 8, 10, 11), "Mars": (1, 2, 4, 7, 8, 9, 10, 11),
                "Mercury": (1, 3, 5, 6, 9, 10, 11, 12), "Jupiter": (6, 8, 11, 12), "Venus": (1, 2, 3, 4, 5, 8, 9, 11),
                "Saturn": (1, 2, 4, 7, 8, 9, 10, 11), "Lagna": (1, 2, 4, 6, 8, 10, 11)},
    "Jupiter": {"Sun": (1, 2, 3, 4, 7, 8, 9, 10, 11), "Moon": (2, 5, 7, 9, 11), "Mars": (1, 2, 4, 7, 8, 10, 11),
                "Mercury": (1, 2, 4, 5, 6, 9, 10, 11), "Jupiter": (1, 2, 3, 4, 7, 8, 10, 11),
                "Venus": (2, 5, 6, 9, 10, 11), "Saturn": (3, 5, 6, 12), "Lagna": (1, 2, 4, 5, 6, 7, 9, 10, 11)},
    "Venus": {"Sun": (8, 11, 12), "Moon": (1, 2, 3, 4, 5, 8, 9, 11, 12), "Mars": (3, 5, 6, 9, 11, 12),
              "Mercury": (3, 5, 6, 9, 11), "Jupiter": (5, 8, 9, 10, 11), "Venus": (1, 2, 3, 4, 5, 8, 9, 10, 11),
              "Saturn": (3, 4, 5, 8, 9, 10, 11), "Lagna": (1, 2, 3, 4, 5, 8, 9, 11)},
    "Saturn": {"Sun": (1, 2, 4, 7, 8, 10, 11), "Moon": (3, 6, 11), "Mars": (3, 5, 6, 10, 11, 12),
               "Mercury": (6, 8, 9, 10, 11, 12), "Jupiter": (5, 6, 11, 12), "Venus": (6, 11, 12),
               "Saturn": (3, 5, 6, 11), "Lagna": (1, 3, 4, 6, 10, 11)},
}


VARIANTS = ("standard", "pvr_rao")


def places(variant="standard"):
    """The benefic-place table of a variant (a fresh copy)."""
    if variant not in VARIANTS:
        raise ValueError("variant must be one of %s" % (VARIANTS,))
    t = {p: {w: tuple(h) for w, h in d.items()} for p, d in BENEFIC_PLACES.items()}
    if variant == "pvr_rao":
        t["Moon"]["Moon"] = tuple(sorted(set(t["Moon"]["Moon"]) | {9}))
        t["Moon"]["Mars"] = tuple(h for h in t["Moon"]["Mars"] if h != 9)
        t["Moon"]["Jupiter"] = tuple(sorted((set(t["Moon"]["Jupiter"]) | {2}) - {12}))
        t["Venus"]["Mars"] = tuple(sorted((set(t["Venus"]["Mars"]) | {4}) - {5}))
    return t


def contributor_signs(cx):
    """Natal sign index of each contributor (Lagna = the lagna sign)."""
    out = {p: cx.sign[p] for p in ctx.SEVEN}
    out["Lagna"] = cx.lagna
    return out


def prastara(planet, signs, variant="standard"):
    """{contributor: [12 flags per sign Aries..Pisces]}: where each contributor gives `planet` a bindu."""
    rows, table = {}, places(variant)
    for who in CONTRIBUTORS:
        flags = [0] * 12
        for h in table[planet][who]:
            flags[(signs[who] + h - 1) % 12] = 1
        rows[who] = flags
    return rows


def bhinna(planet, signs, variant="standard"):
    """Bhinnashtakavarga of `planet`: bindus in each of the 12 signs, Aries first."""
    rows = prastara(planet, signs, variant)
    return [sum(rows[who][s] for who in CONTRIBUTORS) for s in range(12)]


def ashtakavarga(cx, variant="standard"):
    """{"bav": {planet: [12]}, "sav": [12], "contributor_signs": {...}} for a chart (Rahu and Ketu are not contributors)."""
    signs = contributor_signs(cx)
    bav = {p: bhinna(p, signs, variant) for p in ctx.SEVEN}
    return {"variant": variant, "bav": bav, "sav": [sum(bav[p][s] for p in ctx.SEVEN) for s in range(12)],
            "contributor_signs": {k: ctx.SIGNS[v] for k, v in signs.items()}}
