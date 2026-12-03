"""Static knowledge tables for the Shodasha Varga (16 divisional charts) MCP server.

Pure data, no imports beyond typing. Primary source: Brihat Parashara Hora Shastra (BPHS) chapters 6 and 7
(R. Santhanam / G.C. Sharma translations). Where a rule comes from a later or alternative tradition it is labelled.
"""

from __future__ import annotations

SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGNS_SA = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika", "Dhanu", "Makara", "Kumbha", "Meena"]
SIGN_LORDS = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter"]
QUALITIES = ["Movable", "Fixed", "Dual"]
ELEMENTS = ["Fire", "Earth", "Air", "Water"]

PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
SEVEN = PLANETS[:7]
PLANET_SA = {"Sun": "Surya", "Moon": "Chandra", "Mars": "Mangala", "Mercury": "Budha", "Jupiter": "Guru", "Venus": "Shukra",
             "Saturn": "Shani", "Rahu": "Rahu", "Ketu": "Ketu"}
BODIES = ["Lagna"] + PLANETS

# --- classical dignity data (BPHS ch.3 sl.49-54) -------------------------------------------------------------------
EXALT_SIGN = {"Sun": 0, "Moon": 1, "Mars": 9, "Mercury": 5, "Jupiter": 3, "Venus": 11, "Saturn": 6}
EXALT_DEG = {"Sun": 10.0, "Moon": 3.0, "Mars": 28.0, "Mercury": 15.0, "Jupiter": 5.0, "Venus": 27.0, "Saturn": 20.0}
DEBIL_SIGN = {p: (s + 6) % 12 for p, s in EXALT_SIGN.items()}
OWN_SIGNS = {"Sun": [4], "Moon": [3], "Mars": [0, 7], "Mercury": [2, 5], "Jupiter": [8, 11], "Venus": [1, 6], "Saturn": [9, 10]}
# moolatrikona: (sign index, start deg, end deg) per BPHS 3.51-54
MOOLATRIKONA = {"Sun": (4, 0.0, 20.0), "Moon": (1, 3.0, 30.0), "Mars": (0, 0.0, 12.0), "Mercury": (5, 15.0, 20.0),
                "Jupiter": (8, 0.0, 10.0), "Venus": (6, 0.0, 15.0), "Saturn": (10, 0.0, 20.0)}

# natural friendship (naisargika maitri), classical table consistent with BPHS 3.55
NAT_FRIENDS = {"Sun": ["Moon", "Mars", "Jupiter"], "Moon": ["Sun", "Mercury"], "Mars": ["Sun", "Moon", "Jupiter"],
               "Mercury": ["Sun", "Venus"], "Jupiter": ["Sun", "Moon", "Mars"], "Venus": ["Mercury", "Saturn"],
               "Saturn": ["Mercury", "Venus"]}
NAT_ENEMIES = {"Sun": ["Venus", "Saturn"], "Moon": [], "Mars": ["Mercury"], "Mercury": ["Moon"], "Jupiter": ["Mercury", "Venus"],
               "Venus": ["Sun", "Moon"], "Saturn": ["Sun", "Moon", "Mars"]}

# combustion orbs (degrees from the Sun): (direct, retrograde)
COMBUST_ORB = {"Moon": (12.0, 12.0), "Mars": (17.0, 17.0), "Mercury": (14.0, 12.0), "Jupiter": (11.0, 11.0),
               "Venus": (10.0, 8.0), "Saturn": (15.0, 15.0)}

# --- Vimshopaka schemes (BPHS 7.17-25) -----------------------------------------------------------------------------
VIMSHOPAKA_SCHEMES = {
    "shadvarga": {1: 6, 2: 2, 3: 4, 9: 5, 12: 2, 30: 1},
    "saptavarga": {1: 5, 2: 2, 3: 3, 7: 1, 9: 2.5, 12: 4.5, 30: 2},  # verified vs saravali.github.io, PyJHora, Vimshopaka tables
    "dashavarga": {1: 3, 2: 1.5, 3: 1.5, 7: 1.5, 9: 1.5, 10: 1.5, 12: 1.5, 16: 1.5, 30: 1.5, 60: 5},
    "shodashavarga": {1: 3.5, 2: 1, 3: 1, 4: 0.5, 7: 0.5, 9: 3, 10: 0.5, 12: 0.5, 16: 2, 20: 0.5, 24: 0.5, 27: 0.5, 30: 1, 40: 0.5,
                      45: 0.5, 60: 4},
}
# varga vishwa (dignity points out of 20) BPHS 7.24-25
VARGA_VISHWA = {"own": 20.0, "adhimitra": 18.0, "mitra": 15.0, "sama": 10.0, "shatru": 7.0, "adhishatru": 5.0}
VARGA_VISHWA_NAMES = {"own": "Swavarga (own)", "adhimitra": "Pramudita", "mitra": "Shanta", "sama": "Swastha", "shatru": "Duhkhita",
                      "adhishatru": "Khala"}

# Saptavargaja bala (Shadbala component), virupas
SAPTAVARGAJA_VARGAS = [1, 2, 3, 7, 9, 12, 30]
SAPTAVARGAJA_POINTS = {"moolatrikona": 45.0, "own": 30.0, "adhimitra": 22.5, "mitra": 15.0, "sama": 7.5, "shatru": 3.75, "adhishatru": 1.875}

# Names for number of "good" vargas (BPHS 6.42-53)
VARGA_VISESHA = {
    "shadvarga": {2: "Kimshuka", 3: "Vyanjana", 4: "Chamara", 5: "Chatra", 6: "Kundala"},
    "saptavarga": {2: "Kimshuka", 3: "Vyanjana", 4: "Chamara", 5: "Chatra", 6: "Kundala", 7: "Mukuta"},
    "dashavarga": {2: "Parijata", 3: "Uttama", 4: "Gopura", 5: "Simhasana", 6: "Paravata", 7: "Devaloka", 8: "Brahmaloka",
                   9: "Sakravahana", 10: "Sridhama"},
    "shodashavarga": {2: "Bhedaka", 3: "Kusuma", 4: "Nagapushpa", 5: "Kanduka", 6: "Kerala", 7: "Kalpavriksha", 8: "Chandanavana",
                      9: "Purnachandra", 10: "Uchchaisravas", 11: "Dhanvantari", 12: "Suryakanta", 13: "Vidruma", 14: "Chakra-Simhasana",
                      15: "Goloka", 16: "Sri Vallabha"},
}

# --- Varga catalogue -----------------------------------------------------------------------------------------------
# key: divisor. 'core' = one of the 16 of Parashara (Shodashavarga). Others = additional classical vargas.
VARGAS = {
    1: dict(name="Rasi", sanskrit="Kshetra / Rasi", chart="D1", core=True, arc="30°",
            bphs="Physique (tanu), the whole life; Rasi owned by a planet is its Kshetra.",
            themes="Body, appearance, health, general life, the base chart for everything"),
    2: dict(name="Hora", sanskrit="Hora", chart="D2", core=True, arc="15°",
            bphs="Wealth (dhana) from Hora.",
            themes="Wealth, resources, family wealth, sustenance; Sun-hora vs Moon-hora"),
    3: dict(name="Drekkana", sanskrit="Dreshkana", chart="D3", core=True, arc="10°",
            bphs="Happiness through co-born (siblings) from Dreshkana.",
            themes="Siblings, courage, initiative, effort, inner nature, co-borns"),
    4: dict(name="Chaturthamsa", sanskrit="Chaturthamsa / Turyamsa", chart="D4", core=True, arc="7°30'",
            bphs="Fortunes (bhagya) from Chaturthamsa.",
            themes="Fortune, residence, fixed property, land, houses, general happiness"),
    5: dict(name="Panchamsa", sanskrit="Panchamsa", chart="D5", core=False, arc="6°",
            bphs="Not in the 16 of Parashara; described in Jaimini / later texts.",
            themes="Fame, authority, power, followers, spiritual merit (purva punya)"),
    6: dict(name="Shashthamsa", sanskrit="Shashthamsa", chart="D6", core=False, arc="5°",
            bphs="Not in the 16 of Parashara; described in later texts.",
            themes="Health troubles, disease, debts, enemies, litigation"),
    7: dict(name="Saptamsa", sanskrit="Saptamsa", chart="D7", core=True, arc="4°17'08.57\"",
            bphs="Sons and grandsons (putra-pautra) from Saptamsa.",
            themes="Children, progeny, grandchildren, creativity"),
    8: dict(name="Ashtamsa", sanskrit="Ashtamsa", chart="D8", core=False, arc="3°45'",
            bphs="Not in the 16 of Parashara; described in later texts.",
            themes="Sudden events, obstacles, longevity matters, unexpected troubles, litigation"),
    9: dict(name="Navamsa", sanskrit="Navamsa", chart="D9", core=True, arc="3°20'",
            bphs="Spouse (kalatra) from Navamsa; second in Vimshopaka weight only to Shashtiamsa in the 16-fold scheme.",
            themes="Marriage, spouse, dharma, inner self, fruition of every planet, strength of planets"),
    10: dict(name="Dasamsa", sanskrit="Dashamsa", chart="D10", core=True, arc="3°",
             bphs="Power and position / honour (rajya) from Dashamsa.",
             themes="Career, profession, status, achievements in society"),
    11: dict(name="Rudramsa / Ekadasamsa", sanskrit="Ekadashamsa (Rudramsa)", chart="D11", core=False, arc="2°43'38.18\"",
             bphs="Not in the 16 of Parashara; Jaimini / later texts.",
             themes="Gains, income of effort, destruction and endings (Rudra), death-related matters in some schools"),
    12: dict(name="Dwadasamsa", sanskrit="Dvadashamsa (Suryamsa)", chart="D12", core=True, arc="2°30'",
             bphs="Parents (matapitra) from Dvadashamsa.",
             themes="Parents, ancestry, lineage, heritage"),
    16: dict(name="Shodasamsa", sanskrit="Shodashamsa (Kalamsa)", chart="D16", core=True, arc="1°52'30\"",
             bphs="Benefits and adversities through conveyances (vahana) from Shodashamsa; lord of bhava in benefic D16 makes it flourish.",
             themes="Vehicles, conveyances, comforts, luxuries, general happiness"),
    20: dict(name="Vimsamsa", sanskrit="Vimshamsa", chart="D20", core=True, arc="1°30'",
             bphs="Worship (upasana) from Vimshamsa.",
             themes="Spiritual practice, worship, devotion, mantra and deity inclination"),
    24: dict(name="Chaturvimsamsa", sanskrit="Chaturvimshamsa (Siddhamsa)", chart="D24", core=True, arc="1°15'",
             bphs="Learning (vidya) from Chaturvimshamsa.",
             themes="Education, learning, knowledge, academic success"),
    27: dict(name="Saptavimsamsa", sanskrit="Saptavimshamsa (Bhamsa / Nakshatramsa)", chart="D27", core=True, arc="1°06'40\"",
             bphs="Strength and weakness (bala-abala) from Saptavimshamsa.",
             themes="Innate strengths and weaknesses, stamina, resilience"),
    30: dict(name="Trimsamsa", sanskrit="Trimshamsa", chart="D30", core=True, arc="Unequal: 5°,5°,8°,7°,5°",
             bphs="Evil effects (arishta) from Trimshamsa.",
             themes="Misfortunes, evils, sufferings, character flaws; Sun reads like Mars and Moon like Venus here (BPHS 7.16)"),
    40: dict(name="Khavedamsa", sanskrit="Khavedamsa (Chatvarimshamsa)", chart="D40", core=True, arc="0°45'",
             bphs="Auspicious and inauspicious effects (shubhashubha) from Khavedamsa.",
             themes="Maternal lineage legacy, overall auspicious and inauspicious effects"),
    45: dict(name="Akshavedamsa", sanskrit="Akshavedamsa", chart="D45", core=True, arc="0°40'",
             bphs="All indications (sarva) from Akshavedamsa.",
             themes="Paternal lineage legacy, general character and conduct"),
    60: dict(name="Shashtiamsa", sanskrit="Shashtiamsa", chart="D60", core=True, arc="0°30'",
             bphs="All indications (sarva) from Shashtiamsa; a bhava whose lord is in a malefic Shashtiamsa diminishes.",
             themes="Past-life karma, root cause of events, the finest check of any placement"),
}
# Extended divisions beyond the classical sixteen (Jagannatha Hora supports all of these); research use, not in BPHS ch.6
VARGAS.update({
    81: dict(name="Nava-Navamsa", sanskrit="Nava-Navamsa", chart="D81", core=False, arc="0°22'13.33\"",
             bphs="Not in BPHS's sixteen; Navamsa of the Navamsa.",
             themes="Subtle strength of the Navamsa, finer fruition and spiritual refinement (research chart)"),
    108: dict(name="Ashtottaramsa", sanskrit="Ashtottaramsa", chart="D108", core=False, arc="0°16'40\"",
              bphs="Not in BPHS's sixteen; 108 parts echoing the 108 nakshatra padas.",
              themes="Spiritual inclination and deep planetary strength (research chart)"),
    144: dict(name="Dwadas-Dwadasamsa", sanskrit="Dvadasha-Dvadashamsa", chart="D144", core=False, arc="0°12'30\"",
              bphs="Not in BPHS's sixteen; Dwadasamsa of the Dwadasamsa.",
              themes="Finer ancestry/lineage and karmic detail (research chart)"),
    150: dict(name="Nadiamsa", sanskrit="Nadiamsa", chart="D150", core=False, arc="0°12'",
              bphs="Not in BPHS; from the Nadi tradition. Only the uniform Jagannatha Hora version is implemented.",
              themes="Nadi-style fine analysis, extremely birth-time sensitive (research chart)"),
})
for _n, _v in VARGAS.items():
    _v["tier"] = "classical-16" if _v["core"] else ("extra" if _n in (5, 6, 8, 11) else "extended")
CORE_VARGAS = [n for n, v in VARGAS.items() if v["core"]]
EXTRA_VARGAS = [n for n, v in VARGAS.items() if v["tier"] == "extra"]
EXTENDED_VARGAS = [n for n, v in VARGAS.items() if v["tier"] == "extended"]
assert len(CORE_VARGAS) == 16

# --- Presiding deities per varga (BPHS ch.6) -----------------------------------------------------------------------
D3_DEITIES = ["Narada", "Agastya", "Durvasa"]
D4_DEITIES = ["Sanaka", "Sananda", "Kumara", "Sanatana"]
D7_DEITIES = ["Kshara (salt sea)", "Ksheera (milk sea)", "Dadhi (curd sea)", "Ghrita (ghee sea)", "Ikshu (sugarcane-juice sea)",
              "Rasa/Madya (liquor sea)", "Shuddha Jala (pure-water sea)"]
D9_DEITY_BY_QUALITY = {"Movable": ["Deva", "Manushya", "Rakshasa"], "Fixed": ["Manushya", "Rakshasa", "Deva"],
                       "Dual": ["Rakshasa", "Manushya", "Deva"]}  # per the G.C. Sharma translation of BPHS 6.12; translations vary
D10_DEITIES = ["Indra", "Agni", "Yama", "Rakshasa (Nirriti)", "Varuna", "Vayu", "Kubera", "Ishana", "Brahma", "Ananta"]
D12_DEITIES = ["Ganesha", "Ashwini Kumara", "Yama", "Sarpa"]
D16_DEITIES = ["Brahma", "Vishnu", "Shiva", "Surya"]
D20_ODD = ["Kali", "Gauri", "Jaya", "Lakshmi", "Vijaya", "Vimala", "Sati", "Tara", "Jvalamukhi", "Sveta", "Lalita", "Bagalamukhi",
           "Pratyangira", "Sachi", "Raudri", "Bhavani", "Varada", "Jaya", "Tripura", "Sumukhi"]
D20_EVEN = ["Daya", "Megha", "Chhinnamasta", "Pishachini", "Dhumavati", "Matangi", "Bala", "Bhadra", "Aruna", "Anala", "Pingala",
            "Chhuchchhuka", "Ghora", "Varahi", "Vaishnavi", "Sita", "Bhuvaneshwari", "Bhairavi", "Mangala", "Aparajita"]
D24_ODD = ["Skanda", "Parashudhara", "Anala", "Vishwakarma", "Bhaga", "Mitra", "Maya", "Antaka", "Vrishadhwaja", "Govinda", "Madana",
           "Bhima"]
D27_DEITIES = ["Dasra (Ashwini Kumara)", "Yama", "Agni", "Brahma", "Chandra", "Isa", "Aditi", "Jiva (Brihaspati)", "Ahi (Sarpa)", "Pitar",
               "Bhaga", "Aryama", "Surya", "Tvashta", "Marut", "Chakragni (Indragni)", "Mitra", "Vasava (Indra)", "Rakshasa (Nirriti)",
               "Varuna (Apah)", "Vishwadeva", "Govinda (Vishnu)", "Vasu", "Varuna (Shatabhisha)", "Ajapada", "Ahirbudhnya", "Pushya (Pusha)"]
D30_ODD = [("Mars", 5.0, "Agni"), ("Saturn", 5.0, "Vayu"), ("Jupiter", 8.0, "Indra"), ("Mercury", 7.0, "Kubera"), ("Venus", 5.0, "Varuna")]
D30_EVEN = [("Venus", 5.0, "Varuna"), ("Mercury", 7.0, "Kubera"), ("Jupiter", 8.0, "Indra"), ("Saturn", 5.0, "Vayu"), ("Mars", 5.0, "Agni")]
D30_SIGN_ODD = [0, 10, 8, 2, 6]   # Mars->Aries, Saturn->Aquarius, Jupiter->Sagittarius, Mercury->Gemini, Venus->Libra
D30_SIGN_EVEN = [1, 5, 11, 9, 7]  # Venus->Taurus, Mercury->Virgo, Jupiter->Pisces, Saturn->Capricorn, Mars->Scorpio
D40_DEITIES = ["Vishnu", "Chandra", "Marichi", "Tvashta", "Dhata", "Shiva", "Ravi", "Yama", "Yaksha", "Gandharva", "Kala", "Varuna"]
D45_DEITIES = {"Movable": ["Brahma", "Shiva", "Vishnu"], "Fixed": ["Shiva", "Vishnu", "Brahma"], "Dual": ["Vishnu", "Brahma", "Shiva"]}

# D60 names (BPHS 6.33-41) for odd signs; reversed for even signs. Nature B=benefic, M=malefic.
# BPHS gives the names and says benefic/malefic Shashtiamsas matter, but the per-name classification comes from the commentarial tradition
# (Parashari/Jagannatha-Hora-style tables). A few entries differ between authors (noted in SHASHTIAMSA_DISPUTED).
D60 = [
    ("Ghora", "M"), ("Rakshasa", "M"), ("Deva", "B"), ("Kubera", "B"), ("Yaksha", "B"), ("Kinnara", "B"), ("Bhrashta", "M"),
    ("Kulaghna", "M"), ("Garala", "M"), ("Vahni", "M"), ("Maya", "M"), ("Purishaka", "M"), ("Apampathi", "B"), ("Marutwan", "B"),
    ("Kaala", "M"), ("Sarpa", "M"), ("Amrita", "B"), ("Indu", "B"), ("Mridu", "B"), ("Komala", "B"), ("Heramba", "B"), ("Brahma", "B"),
    ("Vishnu", "B"), ("Maheshwara", "B"), ("Deva", "B"), ("Ardra", "M"), ("Kalinasa", "M"), ("Kshitisa", "B"), ("Kamalakara", "B"),
    ("Gulika", "M"), ("Mrityu", "M"), ("Kaala", "M"), ("Davagni", "M"), ("Ghora", "M"), ("Yama", "M"), ("Kantaka", "M"), ("Suddha", "B"),
    ("Amrita", "B"), ("Purnachandra", "B"), ("Vishadagdha", "M"), ("Kulanasa", "M"), ("Vamshakshaya", "M"), ("Utpata", "M"),
    ("Kaala", "M"), ("Saumya", "B"), ("Komala", "B"), ("Sheetala", "B"), ("Karaladamshtra", "M"), ("Chandramukhi", "B"),
    ("Praveena", "B"), ("Kaalapavaka", "M"), ("Dandayudha", "M"), ("Nirmala", "B"), ("Saumya", "B"), ("Kroora", "M"),
    ("Atisheetala", "B"), ("Amrita", "B"), ("Payodhi", "B"), ("Bhramana", "M"), ("Chandrarekha", "B"),
]
assert len(D60) == 60
SHASHTIAMSA_DISPUTED = {
    # key = 1-based position in the BPHS odd-sign list. Cross-checked against PyJHora's lists (54 of 60 agree) and four web tables.
    5: "Yaksha: benefic in most tables; one source rates it neutral.",
    7: "Bhrashta: malefic here and in most tables for the first dozen; PyJHora's list rates it benefic.",
    10: "Vahni (Agni): malefic in most Parashari tables; some modern tables call it benefic (fire as purifier).",
    26: "Ardra: malefic here; the Venkatesa-tradition table and PyJHora list it benefic.",
    27: "Kalinasa: malefic here; PyJHora rates it benefic (the name can be read 'destroyer of Kali').",
    36: "Kantaka: malefic here; PyJHora rates it benefic.",
    41: "Kulanasa: malefic here (name: 'destroyer of the family'); PyJHora rates it benefic.",
    51: "Kalapavaka: PyJHora/Jagannatha Hora list this deity as Kalagni; same fire deity, same malefic nature.",
    52: "Dandayudha: malefic here; the Venkatesa-tradition table lists it benefic.",
    55: "Kroora: malefic here (name: 'cruel'); PyJHora rates it benefic.",
    59: "Bhramana/Brahmana (BPHS reads 'Brahman'): malefic in most tables.",
}

# Hora-lord compatibility (BPHS 7.13-16)
HORA_SUN_PLANETS = ["Jupiter", "Sun", "Mars"]
HORA_MOON_PLANETS = ["Moon", "Venus", "Saturn"]

# Topic -> vargas (BPHS ch.7 + common practice). Used by topic_to_vargas.
TOPIC_VARGAS = {
    "body": [1], "health": [1, 6, 8, 30], "disease": [6, 30, 1], "wealth": [2, 11, 1], "money": [2, 11], "family": [2, 12],
    "siblings": [3], "courage": [3, 27], "property": [4], "land": [4], "house": [4], "fortune": [4, 40], "fame": [5, 10], "power": [5, 10],
    "children": [7, 9], "progeny": [7], "marriage": [9], "spouse": [9, 1], "dharma": [9], "career": [10, 1], "profession": [10],
    "status": [10, 5], "gains": [11], "parents": [12], "mother": [12, 40], "father": [12, 45], "vehicle": [16], "comforts": [16, 4],
    "spirituality": [20, 9], "worship": [20], "education": [24], "learning": [24], "strength": [27, 1], "weakness": [27, 30],
    "misfortune": [30, 8], "evil": [30], "enemies": [6, 30], "litigation": [6, 8], "sudden events": [8, 30], "longevity": [8, 1],
    "maternal lineage": [40], "paternal lineage": [45], "character": [45, 60, 1], "karma": [60, 9], "past life": [60, 9],
    "overall": [60, 9, 1],
}

PRINCIPLES = [
    "The Rasi (D1) shows what is promised; vargas show the quality, area and fruition. A varga is read like a chart in its own right: "
    "its lagna, the lord of that lagna, the house lords and the occupants all matter (use get_varga_houses).",
    "Planets are judged by the sign they occupy in each varga: own / exalted / moolatrikona / friend = good varga, enemy / debilitated = poor. "
    "Counting good vargas gives the named states (Parijata ... Sridhama, Bhedaka ... Sri Vallabha) of BPHS 6.42-53.",
    "Vimshopaka bala (BPHS 7.17-27) turns varga dignities into a score out of 20: below 5 cannot give good results, 5-10 some, 10-15 "
    "mediocre, above 15 wholly favourable.",
    "Vargottama (same sign in D1 and D9) greatly strengthens a planet; the same idea extends to any varga repeating the D1 sign.",
    "Within a division the beginning gives full effect, the middle medium and the end nil (BPHS 7.13-16, for Hora, Drekkana, Chaturthamsa, "
    "Navamsa etc.).",
    "The Shashtiamsa (D60) is the finest division: a Bhava whose lord sits in a malefic Shashtiamsa diminishes (BPHS 7.1-8). It is extremely "
    "sensitive to birth time (half a degree is about 2 minutes of time for the Lagna), so rectify the birth time before relying on D60, D40, D45.",
    "The Moon and fast bodies move through varga signs quickly; verify birth time to the minute for D16 and finer.",
]


# --- Pushkara Navamsa / Pushkara Bhaga (Jataka Parijata 1.58 and later texts) --------------------------------------
# Two navamsas (0-based part index of the 9 parts of a sign) per sign, chosen by element: those whose navamsa signs are Venus/Jupiter's
# (18 of 24) or Moon's/Mercury's (6 of 24). fire 7th & 9th, earth 3rd & 5th, air 6th & 8th, water 1st & 3rd.
PUSHKARA_PARTS = {0: (6, 8), 1: (2, 4), 2: (5, 7), 3: (0, 2)}   # keyed by element index: fire, earth, air, water
# Pushkara Bhaga: the degree (the arc ending at this degree) in each sign
PUSHKARA_BHAGA = {
    "element": [21, 14, 24, 7, 21, 14, 24, 7, 21, 14, 24, 7],                      # Aries .. Pisces
    "jataka_parijata": [21, 14, 18, 8, 19, 9, 24, 11, 23, 14, 19, 9],
}


# --- Jaimini Chara Karakas ---------------------------------------------------------------------------------------------
KARAKA_ROLES = [("AK", "Atmakaraka"), ("AmK", "Amatyakaraka"), ("BK", "Bhratrikaraka"), ("MK", "Matrikaraka"), ("PiK", "Pitrikaraka"),
                ("PuK", "Putrakaraka"), ("GK", "Gnatikaraka"), ("DK", "Darakaraka")]
KARAKA_SCHEMES = {
    "eight": "Parashari 8-karaka (BPHS): Rahu competes, counted as 30° minus its degree. Default.",
    "seven": "7-karaka (Jaimini Upadesa Sutras, K.N. Rao): Sun to Saturn only, no Pitrikaraka.",
    "seven_pk_merged_mk": "7 grahas filling 8 roles: Putrakaraka is the same graha as Matrikaraka (Jagannatha Hora option).",
    "mixed": "Parashara mixed rule: the 8-karaka scheme if any two of the seven grahas share a whole degree, otherwise the merged 7-karaka scheme.",
}
