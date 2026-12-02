"""Static data for the Ashtakavarga MCP server: contribution tables, constants and documented variants.

Pure Python, no dependencies. Everything here was checked against:
  * BPHS (Brihat Parashara Hora Shastra), Ashtakavarga chapters (numbering differs by edition:
    Santhanam / Ranjan: ch. 66-72; Girish Chand Sharma: ch. 68-74). The Sanskrit text of the Ekadhipatya chapter
    was read directly (verses 1-6), because the English translations of the occupied/empty rule disagree.
  * The checksum property: planet totals 48/49/39/54/56/52/39 and a Sarvashtakavarga of 337.
  * PyJHora 5.0.0 tables (independent implementation) in the project's tests.
"""

from __future__ import annotations

PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"]
SOURCES = PLANETS + ["Lagna"]  # the eight contributors (ashta = eight)
SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn",
         "Aquarius", "Pisces"]
SIGN_ABBR = ["Ar", "Ta", "Ge", "Cn", "Le", "Vi", "Li", "Sc", "Sg", "Cp", "Aq", "Pi"]
SIGN_SANSKRIT = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika", "Dhanu", "Makara",
                 "Kumbha", "Meena"]
SIGN_LORDS = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn",
              "Jupiter"]
PLANET_SANSKRIT = {"Sun": "Surya", "Moon": "Chandra", "Mars": "Mangala", "Mercury": "Budha", "Jupiter": "Guru",
                   "Venus": "Shukra", "Saturn": "Shani", "Lagna": "Lagna", "Rahu": "Rahu", "Ketu": "Ketu"}

# ---------------------------------------------------------------------------------------------------------------
# Contribution tables (BPHS). CONTRIB[target][source] = houses, counted from `source`, where `target` gets a bindu.
# ---------------------------------------------------------------------------------------------------------------
_T = {
    "Sun": {
        "Sun": [1, 2, 4, 7, 8, 9, 10, 11], "Moon": [3, 6, 10, 11], "Mars": [1, 2, 4, 7, 8, 9, 10, 11],
        "Mercury": [3, 5, 6, 9, 10, 11, 12], "Jupiter": [5, 6, 9, 11], "Venus": [6, 7, 12],
        "Saturn": [1, 2, 4, 7, 8, 9, 10, 11], "Lagna": [3, 4, 6, 10, 11, 12]},
    "Moon": {
        "Sun": [3, 6, 7, 8, 10, 11], "Moon": [1, 3, 6, 7, 10, 11], "Mars": [2, 3, 5, 6, 9, 10, 11],
        "Mercury": [1, 3, 4, 5, 7, 8, 10, 11], "Jupiter": [1, 4, 7, 8, 10, 11, 12],
        "Venus": [3, 4, 5, 7, 9, 10, 11], "Saturn": [3, 5, 6, 11], "Lagna": [3, 6, 10, 11]},
    "Mars": {
        "Sun": [3, 5, 6, 10, 11], "Moon": [3, 6, 11], "Mars": [1, 2, 4, 7, 8, 10, 11], "Mercury": [3, 5, 6, 11],
        "Jupiter": [6, 10, 11, 12], "Venus": [6, 8, 11, 12], "Saturn": [1, 4, 7, 8, 9, 10, 11],
        "Lagna": [1, 3, 6, 10, 11]},
    "Mercury": {
        "Sun": [5, 6, 9, 11, 12], "Moon": [2, 4, 6, 8, 10, 11], "Mars": [1, 2, 4, 7, 8, 9, 10, 11],
        "Mercury": [1, 3, 5, 6, 9, 10, 11, 12], "Jupiter": [6, 8, 11, 12], "Venus": [1, 2, 3, 4, 5, 8, 9, 11],
        "Saturn": [1, 2, 4, 7, 8, 9, 10, 11], "Lagna": [1, 2, 4, 6, 8, 10, 11]},
    "Jupiter": {
        "Sun": [1, 2, 3, 4, 7, 8, 9, 10, 11], "Moon": [2, 5, 7, 9, 11], "Mars": [1, 2, 4, 7, 8, 10, 11],
        "Mercury": [1, 2, 4, 5, 6, 9, 10, 11], "Jupiter": [1, 2, 3, 4, 7, 8, 10, 11],
        "Venus": [2, 5, 6, 9, 10, 11], "Saturn": [3, 5, 6, 12], "Lagna": [1, 2, 4, 5, 6, 7, 9, 10, 11]},
    "Venus": {
        "Sun": [8, 11, 12], "Moon": [1, 2, 3, 4, 5, 8, 9, 11, 12], "Mars": [3, 4, 6, 9, 11, 12],
        "Mercury": [3, 5, 6, 9, 11], "Jupiter": [5, 8, 9, 10, 11], "Venus": [1, 2, 3, 4, 5, 8, 9, 10, 11],
        "Saturn": [3, 4, 5, 8, 9, 10, 11], "Lagna": [1, 2, 3, 4, 5, 8, 9, 11]},
    "Saturn": {
        "Sun": [1, 2, 4, 7, 8, 10, 11], "Moon": [3, 6, 11], "Mars": [3, 5, 6, 10, 11, 12],
        "Mercury": [6, 8, 9, 10, 11, 12], "Jupiter": [5, 6, 11, 12], "Venus": [6, 11, 12],
        "Saturn": [3, 5, 6, 11], "Lagna": [1, 3, 4, 6, 10, 11]},
}
STANDARD_CONTRIB: dict[str, dict[str, list[int]]] = _T

# Supplementary "Lagna ashtakavarga" (the lagna as a 8th target). Not part of the standard 337 Sarvashtakavarga.
LAGNA_CONTRIB: dict[str, list[int]] = {
    "Sun": [3, 4, 6, 10, 11, 12], "Moon": [3, 6, 10, 11, 12], "Mars": [1, 3, 6, 10, 11],
    "Mercury": [1, 2, 4, 6, 8, 10, 11], "Jupiter": [1, 2, 4, 5, 6, 7, 9, 10, 11],
    "Venus": [1, 2, 3, 4, 5, 8, 9], "Saturn": [1, 3, 4, 6, 10, 11], "Lagna": [3, 6, 10, 11],
}

EXPECTED_TOTALS = {"Sun": 48, "Moon": 49, "Mars": 39, "Mercury": 54, "Jupiter": 56, "Venus": 52, "Saturn": 39}
EXPECTED_SAV_TOTAL = 337

# Moon-table variant used by PVR Narasimha Rao / Jagannatha Hora's default (also 49 bindus): Moon gets a bindu 9th
# from the Moon (not 9th from Mars), and 2nd from Jupiter (not 12th from Jupiter).
MOON_TABLE_VARIANTS = {
    "standard": "Raman / Santhanam: Moon from Moon 1,3,6,7,10,11; from Mars 2,3,5,6,9,10,11; from Jupiter 1,4,7,8,10,11,12.",
    "pvr": ("PVR Narasimha Rao / PyJHora default: Moon from Moon 1,3,6,7,9,10,11; from Mars 2,3,5,6,10,11; "
            "from Jupiter 1,2,4,7,8,10,11."),
}


def contrib_tables(moon_table: str = "standard") -> dict[str, dict[str, list[int]]]:
    """Return a deep copy of the contribution tables for the chosen Moon variant."""
    t = {tg: {s: list(h) for s, h in row.items()} for tg, row in STANDARD_CONTRIB.items()}
    if moon_table == "pvr":
        t["Moon"]["Moon"] = [1, 3, 6, 7, 9, 10, 11]
        t["Moon"]["Mars"] = [2, 3, 5, 6, 10, 11]
        t["Moon"]["Jupiter"] = [1, 2, 4, 7, 8, 10, 11]
    elif moon_table != "standard":
        raise ValueError("moon_table must be 'standard' or 'pvr'")
    return t


# ---------------------------------------------------------------------------------------------------------------
# Shodhana / pinda constants
# ---------------------------------------------------------------------------------------------------------------
TRIKONA_GROUPS = [(0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)]  # 0-based sign indexes
TRIKONA_GROUP_NAMES = ["Fire (Aries-Leo-Sagittarius)", "Earth (Taurus-Virgo-Capricorn)", "Air (Gemini-Libra-Aquarius)",
                       "Water (Cancer-Scorpio-Pisces)"]
EKADHIPATYA_PAIRS = {"Mars": (0, 7), "Venus": (1, 6), "Mercury": (2, 5), "Jupiter": (8, 11), "Saturn": (9, 10)}

RASIMANA = {
    "standard": [7, 10, 8, 4, 10, 5, 7, 8, 9, 5, 11, 12],  # Virgo 5 (BPHS Rasiman chakra as printed; astrobix, Horosoft)
    "virgo6": [7, 10, 8, 4, 10, 6, 7, 8, 9, 5, 11, 12],    # Virgo 6 (PVR Narasimha Rao book; BPHS ch. text in some editions)
}
GRAHAMANA = {"Sun": 5, "Moon": 5, "Mars": 8, "Mercury": 5, "Jupiter": 10, "Venus": 7, "Saturn": 5}

# Kakshya (BPHS): each sign = 8 parts of 3deg45', lords in this order
KAKSHYA_LORDS = ["Saturn", "Jupiter", "Mars", "Sun", "Venus", "Mercury", "Moon", "Lagna"]
KAKSHYA_SIZE = 3.75

# BPHS Samudaya thresholds (rekhas in a sign / bhava)
SAV_STRONG = 30
SAV_MEDIUM_LOW = 25
SAV_AVERAGE = 337 / 12

# Dharma / Artha / Kama / Moksha trikonas of houses (1-based)
PURUSHARTHA = {"Dharma": [1, 5, 9], "Artha": [2, 6, 10], "Kama": [3, 7, 11], "Moksha": [4, 8, 12]}
HOUSE_KINDS = {"Kendra": [1, 4, 7, 10], "Trikona": [1, 5, 9], "Upachaya": [3, 6, 10, 11], "Dusthana": [6, 8, 12],
               "Maraka": [2, 7]}

# BPHS ch. 70 (Santhanam numbering): the bhava each planet's own ashtakavarga is used to judge, counted from itself
KARAKA_HOUSE = {"Sun": 9, "Moon": 4, "Mars": 3, "Mercury": 4, "Jupiter": 5, "Venus": 7, "Saturn": 8}
KARAKA_MATTERS = {
    "Sun": "self (atma), nature, physical strength, joys and sorrows, father",
    "Moon": "mind, intelligence, happiness, mother (house/village from the 4th)",
    "Mars": "co-borns (brothers), valour, strength, qualities, land",
    "Mercury": "business dealings, livelihood, friends, family and maternal relatives (4th from Mercury)",
    "Jupiter": "nourishment of the body, learning, children, wealth, property, religious inclination (5th from Jupiter)",
    "Venus": "marriage, enjoyments, conveyances, sensual pleasures (7th from Venus)",
    "Saturn": "longevity, means of maintenance, grief, danger, losses, death (8th from Saturn)",
}

# Vimshottari
VIM_ORDER = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
VIM_YEARS = {"Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7, "Rahu": 18, "Jupiter": 16, "Saturn": 19,
             "Mercury": 17}
NAKSHATRAS = ["Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha",
              "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha",
              "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha",
              "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"]

# Planet mean daily motion ceilings (deg/day) used to choose search steps
MAX_SPEED = {"Sun": 1.1, "Moon": 15.5, "Mars": 0.85, "Mercury": 2.3, "Jupiter": 0.3, "Venus": 1.3, "Saturn": 0.14}

# Bindu quality bands in a planet's own BAV for a transit / placement
def bindu_band(n: int) -> str:
    if n >= 6:
        return "excellent"
    if n == 5:
        return "good"
    if n == 4:
        return "average"
    if n == 3:
        return "weak"
    return "poor" if n >= 1 else "very poor (no bindu)"


def sav_band(n: int) -> str:
    if n > 40:
        return "exceptional (>40)"
    if n > SAV_STRONG:
        return "strong (>30)"
    if n >= SAV_MEDIUM_LOW:
        return "medium (25-30)"
    return "weak (<25)"
