"""BNN knowledge base: signs, planets, karakatwas, relationship hierarchy, friendships, source register, rule register.

Pure data + tiny helpers. No ephemeris. Every rule carries a source id and an evidence tier so callers can see
what is primary text, what is lineage teaching, what is commercial/practitioner material, and what is general Jyotisha.

Evidence tiers
  A = R.G. Rao, "Jyotish Bhrigu Nandi Nadi" (primary text, read in full-text form on archive.org)
  B = Saptarishis / lineage articles and notes that restate Nadi rules (H.N. Subramanya, "Basic Rules of Bhrigu Nadi")
  C = commercial or practitioner web pages (not checked against a text; may contradict each other)
  D = general Jyotisha (Parashari-style) convention used only to fill a gap, always labelled
"""
from __future__ import annotations

ENGINE_VERSION = "0.1"

SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn",
         "Aquarius", "Pisces"]
SIGN_ALIASES = {
    "mesha": 0, "vrishabha": 1, "vrishab": 1, "mithuna": 2, "karka": 3, "karkata": 3, "simha": 4, "kanya": 5,
    "tula": 6, "vrischika": 7, "vrishchika": 7, "dhanus": 8, "dhanu": 8, "makara": 9, "kumbha": 10, "meena": 11,
    "mesh": 0, "vrishabh": 1, "mithun": 2, "kark": 3, "singh": 4, "kanyaa": 5, "vrischik": 7, "makar": 9,
    "aqu": 10, "pis": 11, "ari": 0, "tau": 1, "gem": 2, "can": 3, "leo": 4, "vir": 5, "lib": 6, "sco": 7,
    "sag": 8, "cap": 9,
}
SIGN_LORD = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn",
             "Jupiter"]
MODALITY = ["movable", "fixed", "dual", "movable", "fixed", "dual", "movable", "fixed", "dual", "movable", "fixed",
            "dual"]
ELEMENT = ["fire", "earth", "air", "water", "fire", "earth", "air", "water", "fire", "earth", "air", "water"]

PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
SEVEN = PLANETS[:7]
NODES = ["Rahu", "Ketu"]
SLOW_TRANSIT = ["Jupiter", "Saturn", "Rahu", "Ketu"]          # the transit planets named by the Nadi texts (Mars "to some extent")
PLANET_ALIASES = {"dh": "Rahu", "dt": "Ketu", "dh.": "Rahu", "dt.": "Ketu", "jupt": "Jupiter", "jup": "Jupiter",
                  "sat": "Saturn", "ven": "Venus", "mer": "Mercury", "mars": "Mars", "sun": "Sun", "moon": "Moon",
                  "rahu": "Rahu", "ketu": "Ketu", "k2": "Ketu", "demon's head": "Rahu", "demon's tail": "Ketu",
                  "jupiter": "Jupiter", "saturn": "Saturn", "venus": "Venus", "mercury": "Mercury",
                  "guru": "Jupiter", "shani": "Saturn", "shukra": "Venus", "budha": "Mercury", "surya": "Sun",
                  "chandra": "Moon", "mangal": "Mars", "kuja": "Mars"}

# ---- dignity (sidereal). Exaltation (sign index, degree). Debilitation is the opposite sign, same degree.
EXALT = {"Sun": (0, 10.0), "Moon": (1, 3.0), "Mars": (9, 28.0), "Mercury": (5, 15.0), "Jupiter": (3, 5.0),
         "Venus": (11, 27.0), "Saturn": (6, 20.0)}
OWN = {"Sun": [4], "Moon": [3], "Mars": [0, 7], "Mercury": [2, 5], "Jupiter": [8, 11], "Venus": [1, 6],
       "Saturn": [9, 10]}
NODE_DIGNITY_SCHOOLS = {
    "none": {},
    "taurus_scorpio": {"Rahu": {"exalt": 1, "debil": 7}, "Ketu": {"exalt": 7, "debil": 1}},
    "gemini_sagittarius": {"Rahu": {"exalt": 2, "debil": 8}, "Ketu": {"exalt": 8, "debil": 2}},
}

NAKSHATRAS = ["Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha",
              "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha",
              "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha",
              "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"]
_VIM = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
NAK_LORD = [_VIM[i % 9] for i in range(27)]

AYANAMSAS = {"LAHIRI": "SIDM_LAHIRI", "RAMAN": "SIDM_RAMAN", "KP_NEW": "SIDM_KRISHNAMURTI_VP291",
             "KP_OLD": "SIDM_KRISHNAMURTI", "FAGAN_BRADLEY": "SIDM_FAGAN_BRADLEY", "TRUE_CITRA": "SIDM_TRUE_CITRA"}
DEFAULT_AYANAMSA = "LAHIRI"

# Mean time a planet needs to cross one sign (years). Used only for the chart-only "Nadi age" estimate.
YEARS_PER_SIGN = {"Jupiter": 11.862 / 12, "Saturn": 29.457 / 12, "Rahu": 18.613 / 12, "Ketu": 18.613 / 12,
                  "Mars": 1.881 / 12, "Sun": 1.0 / 12, "Moon": 27.32 / 365.25 / 12, "Mercury": 1.0 / 12,
                  "Venus": 1.0 / 12}

# ------------------------------------------------------------------------------------------------------------
# Relationship hierarchy (position of planet B counted from planet A, inclusive: same sign = 1)
# ------------------------------------------------------------------------------------------------------------
POSITION_CLASS = {1: "same_sign", 2: "front_2nd", 3: "third", 4: "none_4th", 5: "trine_5th", 6: "none_6th",
                  7: "opposite_7th", 8: "none_8th", 9: "trine_9th", 10: "none_10th", 11: "eleventh", 12: "rear_12th"}
# Role words from the Saptarishis "Basic Rules": 1-5-9 same direction, 3-7-11 opposite direction, 2-12 front and rear
POSITION_ROLE = {1: "same direction (conjunct)", 2: "front (ahead in the zodiac)", 3: "opposite direction (attachment)",
                 4: "no relation", 5: "same direction (conjunct)", 6: "no relation",
                 7: "opposite direction (attachment) / maraka position", 8: "no relation",
                 9: "same direction (conjunct)", 10: "no relation", 11: "opposite direction (attachment)",
                 12: "rear (behind in the zodiac)"}
WEIGHT_PROFILES = {
    # Percent hierarchy quoted by AstroIndus and attributed to R.G. Rao / H.N. Subramanya (directional weights, not arithmetic)
    "rao_percent": {1: 100, 5: 75, 9: 75, 7: 50, 3: 25, 11: 25, 2: 15, 12: 15, 4: 0, 6: 0, 8: 0, 10: 0},
    # "Basic Rules": planets in 2nd, 12th and 7th decide the result and are checked first, then 5th and 9th, then
    # the same sign. These are ranks (higher = looked at first), not percentages.
    "check_order": {2: 6, 12: 6, 7: 5, 5: 4, 9: 4, 1: 3, 3: 2, 11: 2, 4: 0, 6: 0, 8: 0, 10: 0},
    "equal": {1: 1, 2: 1, 3: 1, 5: 1, 7: 1, 9: 1, 11: 1, 12: 1, 4: 0, 6: 0, 8: 0, 10: 0},
}
DEFAULT_WEIGHTS = "rao_percent"
RELATED_POSITIONS = [1, 2, 3, 5, 7, 9, 11, 12]
DEAD_POSITIONS = [4, 6, 8, 10]
# Positions that count as "linked" when a classes shortcut is used
CLASS_SETS = {
    "conjunct": [1],
    "trinal": [1, 5, 9],
    "trinal_7": [1, 5, 9, 7],
    "core": [1, 5, 9, 7, 2, 12],
    "all_related": RELATED_POSITIONS,
}

# ------------------------------------------------------------------------------------------------------------
# Friend / enemy conventions
# ------------------------------------------------------------------------------------------------------------
# Source B ("Basic Rules of Bhrigu Nadi"): "Enemies for each planet are as listed; the rest are friends."
NADI_ENEMIES = {
    "Sun": ["Venus", "Saturn", "Rahu"],
    "Moon": ["Venus", "Mercury", "Saturn", "Rahu"],
    "Mars": ["Mercury", "Saturn", "Rahu"],
    "Mercury": ["Moon", "Ketu", "Mars"],
    "Jupiter": ["Moon"],
    "Venus": ["Sun", "Moon", "Ketu"],
    "Saturn": ["Sun", "Moon", "Mars", "Ketu"],
    "Rahu": ["Sun", "Moon", "Mars"],
    "Ketu": ["Mercury", "Venus", "Saturn"],
}
# Source D: natural friendship in the Parashari tradition. Rao's worked charts also call Jupiter/Venus, Saturn/Mars,
# Sun/Venus and Sun/Saturn enemies, so the two conventions overlap but are not identical.
PARASHARI_FRIENDS = {
    "Sun": ["Moon", "Mars", "Jupiter"], "Moon": ["Sun", "Mercury"], "Mars": ["Sun", "Moon", "Jupiter"],
    "Mercury": ["Sun", "Venus"], "Jupiter": ["Sun", "Moon", "Mars"], "Venus": ["Mercury", "Saturn"],
    "Saturn": ["Mercury", "Venus"], "Rahu": ["Venus", "Saturn", "Mercury"], "Ketu": ["Mars", "Venus", "Saturn"],
}
PARASHARI_ENEMIES = {
    "Sun": ["Venus", "Saturn"], "Moon": [], "Mars": ["Mercury"], "Mercury": ["Moon"], "Jupiter": ["Mercury", "Venus"],
    "Venus": ["Sun", "Moon"], "Saturn": ["Sun", "Moon", "Mars"], "Rahu": ["Sun", "Moon", "Mars"],
    "Ketu": ["Sun", "Moon"],
}
FRIENDSHIP_SCHOOLS = ["nadi_saptarishis", "parashari_natural"]
DEFAULT_FRIENDSHIP = "nadi_saptarishis"

# ------------------------------------------------------------------------------------------------------------
# Karakatwas
# ------------------------------------------------------------------------------------------------------------
# (relation, planet, source id, note). Several rows for one relation = alternatives that sources give.
RELATION_KARAKAS = [
    ("self_male", "Jupiter", "S1", "Jupiter = Jeeva; represents the native in a male chart (Rao: 'Jupiter represents the native')"),
    ("self_female", "Venus", "S2", "Venus = female Jeeva / Lagna substitute (lineage teaching)"),
    ("character_appearance", "Jupiter", "S2", ""),
    ("father", "Sun", "S2", ""),
    ("mother", "Moon", "S2", ""),
    ("wife", "Venus", "S2", "male chart; Rao: 'Venus for marriages'"),
    ("husband", "Mars", "S2", "female chart"),
    ("education", "Mercury", "S1", "Rao: 'Mercury for education'"),
    ("profession", "Saturn", "S1", "Rao: Saturn = Lord of Karma, 'neither good nor bad'"),
    ("children", "Jupiter", "S1", "Rao: 'Jupiter for births of children'"),
    ("sons", "Sun", "S1x", "Rao chart 24 and the 'Essence' example: the Sun 'who gives children'; male issue; example-derived"),
    ("daughters", "Venus", "S1x", "Rao chart 1: Jupiter's contact with Venus gives a daughter; example-derived"),
    ("elder_brother", "Saturn", "S2", ""),
    ("younger_brother", "Mars", "S2", ""),
    ("younger_brother_2", "Mercury", "S2", "second younger brother"),
    ("elder_sister", "Moon", "S2", "Rao chart 1: Moon one sign behind Jupiter = elder sister"),
    ("younger_sister", "Venus", "S2", "Rao chart 1: Venus crossed by Jupiter = a younger sister"),
    ("younger_sister_2", "Mercury", "S2", "third younger sister"),
    ("paternal_grandfather", "Rahu", "S2", "Rao chart 95: grandfather represented by Rahu"),
    ("maternal_grandfather", "Ketu", "S2", ""),
    ("maternal_uncle", "Mercury", "S2", ""),
    ("girlfriend_boyfriend", "Mercury", "S2", ""),
    ("mother_in_law", "Moon", "S2", ""),
    ("father_in_law", "Mercury", "S2", ""),
    ("livelihood_finance", "Venus", "S2", ""),
    ("vehicles", "Venus", "S2", ""),
    ("landed_property", "Mercury", "S2", "alternative in Rao's worked charts: Mars (land), Sun/Saturn (inherited land); see notes"),
    ("landed_property", "Mars", "S1x", "Rao chart 1 and chart 13: Mars aspecting / with Saturn or Sun = lands; example-derived"),
    ("pilgrimage_religious_travel", "Ketu", "S1", "Rao: Jupiter's transit over the sign occupied by Ketu"),
    ("mouth_speech", "Rahu", "S1", "Rao: 'Rahu = mouth'"),
    ("tail_end_detachment", "Ketu", "S1", "Rao: 'Ketu = tail'; lineage: terminator"),
]
RELATION_ALIASES = {
    "native": "self", "self": "self", "dad": "father", "mom": "mother", "spouse": "spouse", "partner": "spouse",
    "kids": "children", "child": "children", "job": "profession", "career": "profession", "work": "profession",
    "money": "livelihood_finance", "finance": "livelihood_finance", "wealth": "livelihood_finance",
    "land": "landed_property", "property": "landed_property", "vehicle": "vehicles", "car": "vehicles",
    "brother": "younger_brother", "sister": "younger_sister", "study": "education", "studies": "education",
    "marriage": "spouse", "travel_religious": "pilgrimage_religious_travel", "pilgrimage": "pilgrimage_religious_travel",
}

PLANET_THEMES = {
    "Sun": {
        "nature": "Atma (soul), ego, authority, power, light",
        "body": ["bones", "heart", "head", "right eye", "vitality"],
        "work_fields": ["government service", "administration", "authority roles", "medicine (herbs, cures) with Ketu/Mercury (Rao charts 79, 81)"],
        "things": ["gold", "copper", "wheat", "fire"],
        "qualities": ["pride", "dignity", "leadership", "father's sphere"],
        "source": "S1 examples + D",
    },
    "Moon": {
        "nature": "Mind, mother, emotions, public, fluids",
        "body": ["blood and body fluids", "stomach", "chest", "left eye", "phlegm"],
        "work_fields": ["liquids and drinks", "milk products", "water-related work", "dealing with the public", "chemicals with Saturn/Ketu (Rao 36, 72)"],
        "things": ["silver", "pearls", "rice", "water", "land near water (Rao chart 69: Moon 2nd from Saturn)"],
        "qualities": ["mood changes", "mother's sphere", "unstable mind when afflicted"],
        "source": "S1 examples + D",
    },
    "Mars": {
        "nature": "Courage, younger brothers, husband (female chart), land, conflict",
        "body": ["blood", "muscles", "marrow", "wounds, swellings and cuts (Rao chart 1)", "accidents"],
        "work_fields": ["engineering and machinery", "weapons and security", "surgery", "land and construction", "technical work"],
        "things": ["land", "fire and metals", "tools"],
        "qualities": ["aggression", "bravery", "disputes", "siblings (younger)"],
        "source": "S1 examples + D",
    },
    "Mercury": {
        "nature": "Intellect, education, speech, trade, friends, maternal uncle",
        "body": ["nerves", "skin", "speech", "lungs", "nervous system"],
        "work_fields": ["trade and commerce", "accounts and banking", "writing and printing", "teaching", "broadcasting", "education institutions"],
        "things": ["books", "records", "business goods", "landed property (Subramanya list)"],
        "qualities": ["cleverness", "adaptability", "friendship", "intellect"],
        "source": "S1 + S2 + D",
    },
    "Jupiter": {
        "nature": "Jeeva (life), free will, dharma, wisdom, children, grace",
        "body": ["stomach", "liver", "fat", "thighs"],
        "work_fields": ["teaching", "law and judiciary", "religion and philosophy", "counselling", "finance advisory"],
        "things": ["wealth", "religious texts", "gold"],
        "qualities": ["wisdom", "generosity", "faith", "expansion"],
        "source": "S1 + S2 + D",
    },
    "Venus": {
        "nature": "Wife, livelihood, comforts, vehicles, arts, younger sister",
        "body": ["reproductive system", "face", "kidneys", "urinary system", "venereal troubles (Rao charts 20, 90)"],
        "work_fields": ["finance and treasury", "jewellery and costly goods", "clothes and dresses", "arts, music, film and media", "drinks and luxury trade", "vehicles"],
        "things": ["vehicles", "jewellery", "clothes", "perfumes", "drinks"],
        "qualities": ["attraction", "luxury", "vanity", "women in the life"],
        "source": "S1 + S2 + D",
    },
    "Saturn": {
        "nature": "Karma (work), fate, delay, labour, elder brother, servants",
        "body": ["bones", "joints", "legs", "nerves", "chronic troubles"],
        "work_fields": ["any profession (karaka of profession; the planet it meets shapes the field)", "labour and service", "machinery with Mars/Ketu", "government with Sun", "religious institutions with Jupiter/Ketu"],
        "things": ["iron", "oil", "land (Rao chart 1)"],
        "qualities": ["discipline", "delay", "hard work", "detachment"],
        "source": "S1 + S2 + D",
    },
    "Rahu": {
        "nature": "Mouth, paternal grandfather, unconventional, foreign, sudden, always retrograde",
        "body": ["gas and wind troubles (Rao chart 1)", "mouth", "nervous weakness", "poison"],
        "work_fields": ["foreign dealings", "chemicals and intoxicants", "unconventional work", "technology"],
        "things": ["poison", "intoxicants", "foreign things"],
        "qualities": ["obsession", "illusion", "ambition", "sudden turns"],
        "source": "S1 + S2 + D",
    },
    "Ketu": {
        "nature": "Tail, maternal grandfather, detachment, terminator, religion, always retrograde",
        "body": ["abortions and obstruction in female matters (Rao 42)", "nervous weakness", "wounds"],
        "work_fields": ["religion and spirituality", "medicine and chemicals", "machinery with Saturn/Mars", "renunciation"],
        "things": ["pilgrim places", "temples"],
        "qualities": ["detachment", "obstruction", "ending of what it touches", "spiritual turn"],
        "source": "S1 + S2 + D",
    },
}
FEMININE = ["Moon", "Venus"]

# ------------------------------------------------------------------------------------------------------------
# Source register
# ------------------------------------------------------------------------------------------------------------
SOURCES = {
    "S1": {"tier": "A", "title": "R.G. Rao, Jyotish Bhrigu Nandi Nadi (full text, archive.org scan)",
           "url": "https://ia600500.us.archive.org/24/items/jyotish-bhrigu-nandi-nadi-rg-rao/Jyotish_Bhrigu%20nandi%20nadi_RG%20Rao.pdf",
           "note": "Primary text. Introduction lists the method; charts 1-96 read in this research."},
    "S1x": {"tier": "A", "title": "Rao worked charts (example-derived rules)",
            "url": "same as S1", "note": "A rule inferred from one or two worked charts; Rao is not always consistent between charts."},
    "S2": {"tier": "B", "title": "Basic Rules of Bhrigu Nadi (Saptarishis-derived notes, PDFCoffee)",
           "url": "https://pdfcoffee.com/basic-rules-of-bhrigu-nadi-pdf-free.html",
           "note": "Friend/enemy table, kartari, 7th as maraka, node axis, relation-karaka list."},
    "S3": {"tier": "B", "title": "H.N. Subramanya, The Confluence of Nadi Astrology and Parashara (Saptarishis)",
           "url": "https://saptarishisastrology.com/wp-content/uploads/2023/01/the-confluence-of-nadi-astrology-and-parashara-by-subramanya-h-n.pdf",
           "note": "States the 1-5-9 / 7 / 3-11 / 2-12 ordering of strength; moving-toward-Ketu 'terminator' reading."},
    "S4": {"tier": "C", "title": "AstroIndus BNN pages (sutras, marriage timing, how to read)",
           "url": "https://astroindus.com/bhrigu-nandi-nadi/sutras/",
           "note": "Percent hierarchy 100/75/50/25/15, male marriage sutra, female marriage sutra, 7-step method. Commercial site; says some named sutras are not checked against Rao."},
    "S5": {"tier": "C", "title": "AstroSight BNN prediction techniques",
           "url": "https://astrosight.ai/nadi/bhrigu-nandi-nadi-prediction-techniques",
           "note": "5-degree same-sign rule, retrograde previous-sign rule. Mixes in dasha; treated with caution."},
    "S6": {"tier": "B", "title": "Selva Ganesh, Planetary Degrees Prediction (Saptarishis)",
           "url": "https://saptarishisastrology.com/planetary-degrees-prediction-by-selva-ganesh/",
           "note": "Degree-based reading: planets within about 3 degrees of Rahu/Ketu suffer, near Jupiter prosper; planet alone at node-axis midpoint loses beneficence."},
    "S7": {"tier": "C", "title": "Udemy BNN course descriptions (progression, bandhana, double transit)",
           "url": "https://www.udemy.com/course/masterclass-in-bhrigu-nandi-nadi-astrology-from-0-to-hero/",
           "note": "Only course blurbs were read: flow through 2-12, 5-9, 4-10, 1-7; bandhana; Jupiter-Saturn double transit; Jupiter/Saturn progression."},
    "S8": {"tier": "C", "title": "Sitharsa BNN rules index", "url": "https://sitharsastrology.com/blog/bhrigu-nandi-nadi-rules-index",
           "note": "Same sign, trine, 2/12/7 combine; transits of Jupiter, Saturn, Rahu, Ketu time events."},
    "S9": {"tier": "C", "title": "Lakshmi Varaha Astrology BNN service page", "url": "https://www.lakshmivarahaastrology.com/service-bhrigu-nandi-nadi.html",
           "note": "No Vimshottari dasha; timing by gochar of Jupiter, Saturn, Rahu, Ketu."},
    "S10": {"tier": "C", "title": "Scribd 'Essence of Nadi Astrology' (R.G. Rao, retro Jupiter / 2nd-12th examples)",
            "url": "https://www.scribd.com/doc/208041853/Nadi-Astrology-R-G-Rao",
            "note": "Retro Jupiter: the sign behind is its 2nd; retro Jupiter aspects up to the 6th sign. Secondary scan, low confidence."},
    "S11": {"tier": "C", "title": "Scribd note on Bhrigu Bindu (Rahu-Moon midpoint)", "url": "https://www.scribd.com/document/270789169/Bhrigu",
            "note": "Bhrigu-bindu = midpoint of Rahu and Moon, measured from Rahu to Moon; transits of benefics/malefics over it."},
    "S13": {"tier": "C", "title": "AstroSight, Nadi Astrology Combinations for Profession",
            "url": "https://astrosight.ai/nadi/nadi-astrology-combinations-profession",
            "note": "Only its Saturn-pair profession table is used. The page blends 10th house, D10, Atmakaraka/Darakaraka, yogas and dasha into 'BNN' and quotes accuracy percentages with no source; none of that is imported (DIFF-11, DIFF-12)."},
    "S14": {"tier": "C", "title": "Zenodo: Dr. A. Jagadeesan, Profession from Saturn in Nadi method (2024)",
            "url": "https://zenodo.org/records/13691609",
            "note": "Abstract only (the PDF could not be fetched: the site disallows automated access). It confirms that profession is read from Saturn by Rao's rules; no rule text was taken from it."},
    "S12": {"tier": "B", "title": "Phaladeepika/Vakri grahas (general retrograde convention)", "url": "https://en.wikipedia.org/wiki/Vakri_grahas",
            "note": "Retrograde planets give the effect of the previous sign (general Jyotisha, used for the retro option)."},
}

# ------------------------------------------------------------------------------------------------------------
# Rule register. status: implemented:<tool> | reference
# ------------------------------------------------------------------------------------------------------------
RULES = [
    # --- foundation
    ("BNN-F01", "foundation", "Lagna is not the primary reference. The planets and their signs are read; houses are counted from the planet being studied.", "S1", "bnn_read_planet"),
    ("BNN-F02", "foundation", "A planet's karakatwa matters more than its lordship; there are no good or bad planets, only friends and enemies.", "S2", "bnn_read_planet"),
    ("BNN-F03", "foundation", "Reading factors for any planet: its sign, the sign lord, other planets in the sign, planets in the 7th and 12th from it, exchange of signs, and Jupiter's transit.", "S1", "bnn_read_planet"),
    ("BNN-F04", "foundation", "To study an aspect of life take its karaka planet, look at the adjacent signs (2nd and 12th) and the 7th from it.", "S1", "bnn_read_relation"),
    ("BNN-F05", "foundation", "Jupiter is the Jeeva (life, free will); Saturn is the karma karaka (fate). Jupiter represents the native in a male chart, Venus in a female chart.", "S2", "bnn_read_relation"),
    ("BNN-F06", "foundation", "Planets in 1-5-9 from each other are 'conjunct' (work together); planets in 3-7-11 are in the opposite direction (attachments); 2 and 12 are front and rear.", "S2", "bnn_planet_relations"),
    ("BNN-F07", "foundation", "Strength order given by Subramanya: trines (1-5-9) act about 75% like a conjunction; next the 7th, then 3-11, last 2-12. Percentages are directional weights, not arithmetic.", "S3", "bnn_planet_relations"),
    ("BNN-F08", "foundation", "Alternative ordering (Basic Rules): check the 2nd, 12th and 7th first; then the 5th and 9th. Planets in the 5th from a planet show promise in this life.", "S2", "bnn_planet_relations"),
    ("BNN-F09", "foundation", "A planet always gives the karakatwa results of the planets conjoining or aspecting it.", "S2", "bnn_conjunction_themes"),
    # --- friends, kartari
    ("BNN-K01", "kartari", "Planets in the 2nd and 12th form a kartari (pinch) based on friendship: friends there support, enemies there damage the karakatwas of the planet in question.", "S2", "bnn_read_planet"),
    ("BNN-K02", "kartari", "A planet in the 7th can do the maximum damage (maraka position for the planet).", "S2", "bnn_read_planet"),
    ("BNN-K03", "kartari", "For a planet to give good results at least one friendly planet should be in its 2nd, 12th, 7th, 5th or 9th.", "S2", "bnn_read_planet"),
    ("BNN-K04", "kartari", "An exalted planet with nothing in its 2nd, 7th or 12th gives little from its exaltation; friends there give the benefit, enemies there restrict it.", "S2", "bnn_read_planet"),
    ("BNN-K05", "kartari", "A debilitated planet with friends in those positions has its bad results reduced; with enemies they are magnified.", "S2", "bnn_read_planet"),
    ("BNN-K06", "kartari", "No planet in the 2nd or 12th to Venus indicates domestic discord (Rao chart 276 comment); no planet adjoining Saturn means no settled career and frequent change (Rao chart 18).", "S1x", "bnn_read_planet"),
    # --- retrograde / direction
    ("BNN-D01", "direction", "A retrograde enemy planet in the 2nd speeds up its effect (it travels toward the planet); in the 12th its effect is smaller (it travels away).", "S2", "bnn_movement"),
    ("BNN-D02", "direction", "Rahu and Ketu are always retrograde; Rao treats Rahu as pouncing on the planet in the sign behind it and says retro Rahu takes years to reach a planet.", "S1", "bnn_movement"),
    ("BNN-D03", "direction", "A retrograde planet gives the result of the previous sign; for retro Jupiter the sign behind acts as its 2nd sign.", "S10", "bnn_movement"),
    ("BNN-D04", "direction", "Planets that move toward Ketu (the terminator) have their qualities cut; planets moving toward Rahu are afflicted (Subramanya examples).", "S3", "bnn_movement"),
    # --- node axis
    ("BNN-N01", "nodes", "Planets separated by the Rahu-Ketu axis are deemed separate: for example, Sun and Moon on opposite sides mean the father and mother are not close.", "S2", "bnn_rahu_ketu_axis"),
    ("BNN-N02", "nodes", "A lonely planet on one side of the axis with all others on the other side makes the native wander and meets impediments (Rao chart 60).", "S1x", "bnn_rahu_ketu_axis"),
    ("BNN-N03", "nodes", "Degree school: planets within about 3 degrees of Rahu or Ketu suffer in their karakatwas; planets close to Jupiter's degree prosper; a planet alone at the midpoint of the axis loses beneficence.", "S6", "bnn_rahu_ketu_axis"),
    ("BNN-N04", "nodes", "Rahu and Ketu are not good or bad by themselves; Ketu's sign is where Jupiter's transit brings religious travel; Ketu also acts as a terminator.", "S1", "bnn_read_planet"),
    # --- exchange
    ("BNN-P01", "parivartana", "Exchange of signs (parivartana) is very important: analyse the planets as if each sat in its own sign.", "S2", "bnn_parivartana"),
    ("BNN-P02", "parivartana", "Two debilitated planets in exchange give neecha bhanga; a third planet conjoining one of the exchange pair has its karakatwas suffer.", "S2", "bnn_parivartana"),
    # --- sequences / order of contact
    ("BNN-Q01", "sequence", "Planets are met in zodiac order by a transiting planet: the planets ahead of a planet are what it will contact next; the planets behind were passed already.", "S1", "bnn_sequence"),
    ("BNN-Q02", "sequence", "Siblings: planets in the sign behind Jupiter are elder siblings (Moon = elder sister); no planet behind Jupiter = eldest. Planets crossed by Jupiter in its first round are younger siblings (Mars, Mercury brothers; Venus, Moon sisters).", "S1x", "bnn_siblings"),
    ("BNN-Q03", "sequence", "Profession phases follow the planets Saturn meets in order; the planets adjoining Saturn show the field (Sun = government, Mars = machinery, Mercury = trade, Venus = finance and drinks, Ketu = medicine/religion).", "S1x", "bnn_career"),
    # --- timing
    ("BNN-T01", "timing", "Timing is by transit of Jupiter, Saturn, Rahu, Ketu (Mars to some extent) over the natal planets; a sambandha forms when the natal and transit planets are in trine to each other.", "S2", "bnn_transit_contacts"),
    ("BNN-T02", "timing", "Jupiter takes the result of the sign it transits; Jupiter's transit over a planet triggers the matter that planet signifies.", "S1", "bnn_transit_contacts"),
    ("BNN-T03", "timing", "Jupiter's transit over the sign occupied by Ketu gives religious travel or pilgrimage.", "S1", "bnn_pilgrimage"),
    ("BNN-T04", "timing", "Marriage is timed by Venus (Rao); modern teaching: Jupiter transiting or trining natal Venus (male) or Mars (female), fine-tuned by Saturn.", "S4", "bnn_marriage"),
    ("BNN-T05", "timing", "Rao reads marriage when Jupiter contacts Venus, children when Jupiter contacts Venus (daughter) or returns to its natal sign (every 12 years), and a higher job when Jupiter/Saturn contact the Sun and Saturn.", "S1x", "bnn_event_windows"),
    ("BNN-T06", "timing", "Jupiter and Saturn double transit over the same natal planet or sign activates it; malefics in the 2nd and 12th from a planet cause bandhana (obstruction) until released.", "S7", "bnn_double_transit"),
    ("BNN-T07", "timing", "Progression: Jupiter moves one sign per year of age from its natal sign (12-year round); Saturn about one sign per 2.5 years (30-year round).", "S7", "bnn_progression"),
    ("BNN-T08", "timing", "Bhrigu Bindu is the midpoint of Rahu to Moon; transits of benefics over it raise good results and malefics raise bad ones.", "S11", "bnn_bhrigu_bindu"),
    ("BNN-T09", "timing", "Jupiter's transit over Mercury is read for education; Saturn's transit over a planet marks change in what that planet signifies.", "S1", "bnn_education"),
    # --- marriage
    ("BNN-M01", "marriage", "Male chart: if Venus is in the 1st, 2nd, 3rd, 5th, 7th, 9th, 11th or 12th from Jupiter, marriage is promised (not in the 4th, 6th, 8th, 10th).", "S4", "bnn_marriage"),
    ("BNN-M02", "marriage", "Female chart: if Mars is in the 1st, 2nd, 3rd, 5th, 7th, 9th, 11th or 12th from Venus, marriage is promised.", "S4", "bnn_marriage"),
    ("BNN-M03", "marriage", "Jupiter in the 12th to Venus, or Venus in the 12th to Jupiter, points to an unhappy first marriage or trouble from women (Rao charts 17 and 79).", "S1x", "bnn_marriage"),
    ("BNN-M04", "marriage", "Venus in a dual sign: the possibility of two marriages (Rao chart 35); weak, example-derived.", "S1x", "bnn_marriage"),
    ("BNN-M05", "marriage", "Venus or Mars sitting alone on the far side of the Rahu-Ketu axis from Jupiter/Venus: the partner karaka is separated from the native.", "S2", "bnn_marriage"),
    # --- children
    ("BNN-C01", "children", "Jupiter is the karaka of children; planets in its 5th show promise; the Sun hemmed by enemies (Saturn, Venus) in its 2nd and 12th denies male issue (Rao 'Essence' example).", "S1x", "bnn_children"),
    ("BNN-C02", "children", "Jupiter's contact with Venus gives a daughter; Jupiter returning to its natal sign gives a son (Rao chart 1: ages 33 and 36).", "S1x", "bnn_children"),
    # --- career
    ("BNN-E01", "career", "Saturn conjoined with Sun, Moon, Mars or Mercury shows the profession type through the karakatwas of the planet joined; Jupiter and Saturn transits time entry, change and exit.", "S4", "bnn_career"),
    ("BNN-E02", "career", "Exalted Saturn with the Sun and Mercury next to it: government employment in a high post (Rao charts 1, 37).", "S1x", "bnn_career"),
    # --- education
    ("BNN-U01", "education", "Mercury is the karaka of education; Mars or Saturn in the 2nd or 12th, or Rahu behind, brings breaks or impediments; Jupiter in the 2nd helps (Rao charts 20, 21, 41, 79).", "S1x", "bnn_education"),
    # --- parents
    ("BNN-A01", "parents", "Sun = father, Moon = mother. The Moon neither in the 2nd nor the 7th from the Sun: the mother lives apart (Rao chart 76); Sun hemmed by enemy planets: trouble for the father.", "S1x", "bnn_parents"),
    # --- bandhana
    ("BNN-B01", "bandhana", "Bandhana: malefics (enemies) in the 2nd and 12th from a planet obstruct its significations; activation comes through the Jupiter-Saturn double transit.", "S7", "bnn_bandhana"),
    # --- scope
    ("BNN-X01", "scope", "BNN does not use Vimshottari dasha; timing is by transit. Dasha tools live in the dasha / DBA servers.", "S9", "reference"),
    ("BNN-X02", "scope", "No longevity or date-of-death module is provided. Rao's worked charts give ages of death; this server does not reproduce that.", "S1", "reference"),
    ("BNN-X03", "scope", "Bhrigu Samhita (Vimshottari + transit, Lagna central) is a different branch from Bhrigu Nandi Nadi.", "S4", "reference"),
]

SCHOOL_DIFFERENCES = [
    {"id": "DIFF-1", "topic": "Strength order of relations",
     "views": ["Percent hierarchy 100/75/50/25/15 (same sign, trines, 7th, 3-11, 2-12): AstroIndus, citing Rao and Subramanya.",
               "Basic Rules: check 2nd, 12th and 7th first, then 5th and 9th."],
     "server": "Option `weights` = rao_percent (default) | check_order | equal. All three are returned side by side by bnn_relationship_hierarchy."},
    {"id": "DIFF-2", "topic": "Friend / enemy table",
     "views": ["Basic Rules table (Jupiter's only enemy is the Moon; Moon's enemies include Mercury).",
               "Parashari natural friendship; Rao's own charts call Jupiter/Venus enemies and Mercury 'in enemy camp' next to Jupiter."],
     "server": "Option `friendship` = nadi_saptarishis (default) | parashari_natural."},
    {"id": "DIFF-3", "topic": "Marriage karakas",
     "views": ["Rao: Venus for marriages.", "Basic Rules: Venus wife, Mars husband.",
               "AstroIndus sutras: Jupiter-Venus (male), Venus-Mars (female), with Venus as female Jeeva."],
     "server": "bnn_marriage reports all three readings separately; the AstroIndus sutra gives the promise flag."},
    {"id": "DIFF-4", "topic": "Landed property karaka",
     "views": ["Basic Rules: Mercury.", "Rao's worked charts: Mars, with Sun/Saturn for inherited land."],
     "server": "Both are returned; no ranking."},
    {"id": "DIFF-5", "topic": "Node aspects",
     "views": ["Rahu/Ketu 5-7-9 (with 12th) aspects (forum quoting Saptarishis).", "Nodes taken as retrograde and read from the previous sign."],
     "server": "Nodes use the same sign relations as other planets plus the movement rule; no separate node aspect set is coded."},
    {"id": "DIFF-6", "topic": "Lagna",
     "views": ["Discarded (Rao, Basic Rules).", "Used cautiously for health/longevity context (AstroIndus)."],
     "server": "Lagna is never used in readings. bnn_build_chart returns it only as reference when latitude/longitude are given."},
    {"id": "DIFF-7", "topic": "Dasha",
     "views": ["BNN has no dasha (Rao, Lakshmi Varaha).", "Some commercial pages blend Vimshottari with BNN."],
     "server": "No dasha. Use the dasha or DBA MCP servers if a caller wants one."},
    {"id": "DIFF-8", "topic": "Bhrigu Bindu formula",
     "views": ["Midpoint of Rahu and Moon measured from Rahu to Moon (Rao-linked note).", "Venus-Sun midpoint (low-quality web pages)."],
     "server": "Only the Rahu-to-Moon midpoint is coded; the alternative is listed here only."},
    {"id": "DIFF-9", "topic": "Progression formula",
     "views": ["Jupiter 1 sign/year, Saturn about 2.5 years/sign (course description).", "Real transit positions from an ephemeris."],
     "server": "bnn_progression (chart-only estimate) and bnn_transit_* (ephemeris) are separate tools; the estimate can be a year or more away from real ingress dates."},
    {"id": "DIFF-11", "topic": "'Zodiacal aspect' axes by shared lordship",
     "views": ["A commercial page says BNN treats Aries-Scorpio, Taurus-Libra, Gemini-Virgo, Cancer-Leo, Sagittarius-Pisces, Capricorn-Aquarius as linked axes.",
               "Rao's text and the Basic Rules give position-based relations (1-5-9, 7, 3-11, 2-12) instead."],
     "server": "Only the position-based relations are coded. The axis claim was not found in Rao or the lineage notes read, so it is not implemented."},
    {"id": "DIFF-12", "topic": "House, D10, Atmakaraka and dasha blended into 'BNN'",
     "views": ["Several commercial pages describe BNN with 10th-house lords, D10, Darakaraka, yogas and dasha timing.",
               "Rao and the Basic Rules read planet to planet, with no dasha and no divisional charts."],
     "server": "None of those techniques is used. A caller who wants them should use the dasha / DBA / KP servers and say that it is a different method."},
    {"id": "DIFF-10", "topic": "Ayanamsa",
     "views": ["Lahiri is the working default in Indian practice; sign-based BNN makes a planet near a sign boundary ayanamsa-sensitive."],
     "server": "Default LAHIRI; bnn_sign_sensitivity shows which planets change sign under other ayanamsas."},
]

DISCLAIMER = ("Facts and stated rules only. No rule here has measured accuracy. Sources are tiered A-D and some conflict; "
              "a transit window is the time in which a stated rule is true, not a forecast. No longevity module.")

GLOSSARY = {
    "Jeeva karaka": "The planet that stands for the native: Jupiter (male chart), Venus (female chart) in lineage teaching.",
    "Karakatwa": "What a planet signifies (relations, work, body, things). In BNN more important than house lordship.",
    "Sambandha": "A link between two planets: same sign, trine, 7th, 3-11, or 2-12 (strength differs by school).",
    "Kartari": "Pinch: planets in the 2nd and 12th from a planet. Friendly = support, enemy = damage.",
    "Maraka": "Killing/damaging position; in the Basic Rules the 7th from a planet.",
    "Parivartana": "Exchange of signs between two planets; read as each planet in its own sign.",
    "Gochar": "Transit. Jupiter, Saturn, Rahu, Ketu (Mars to some extent) over natal planets time events.",
    "Bandhana": "Obstruction of a planet's significations by malefics in its 2nd and 12th, released by transit activation.",
    "Bhrigu Bindu": "Midpoint of Rahu to Moon; a sensitive point for transits.",
    "Rahu-Ketu axis": "Planets on the two sides are deemed separate; one lonely planet on one side stands apart.",
    "Sign behind / ahead": "12th sign = behind; 2nd sign = ahead in the zodiac. A direct planet moves toward the sign ahead, a retrograde one toward the sign behind.",
    "Vakri": "Retrograde. Nodes are always retrograde.",
    "Progression (Nadi)": "Chart-only age mapping: Jupiter advances one sign per year, Saturn one sign per about 2.5 years.",
}


def norm_sign(x) -> int:
    """Return sign index 0..11 from a name, alias, or number 1..12 (1 = Aries)."""
    if isinstance(x, bool):
        raise ValueError("sign must be a name or a number 1-12")
    if isinstance(x, (int, float)):
        n = int(x)
        if not 1 <= n <= 12:
            raise ValueError("sign number must be 1-12 (1 = Aries)")
        return n - 1
    s = str(x).strip().lower()
    if s.isdigit():
        return norm_sign(int(s))
    for i, name in enumerate(SIGNS):
        if s == name.lower() or (len(s) >= 3 and name.lower().startswith(s)):
            return i
    if s in SIGN_ALIASES:
        return SIGN_ALIASES[s]
    raise ValueError("unknown sign %r" % (x,))


def norm_planet(x) -> str:
    s = str(x).strip()
    low = s.lower()
    for p in PLANETS:
        if low == p.lower():
            return p
    if low in PLANET_ALIASES:
        return PLANET_ALIASES[low]
    raise ValueError("unknown planet %r; use one of %s" % (x, ", ".join(PLANETS)))


def pos_from(a_sign: int, b_sign: int) -> int:
    """Position of sign b counted from sign a, inclusive (same sign = 1)."""
    return ((b_sign - a_sign) % 12) + 1


def sign_from_position(a_sign: int, n: int) -> int:
    """Sign that is the n-th counted from a_sign (n = 1 is a_sign)."""
    return (a_sign + n - 1) % 12


def enemies_of(planet: str, school: str = DEFAULT_FRIENDSHIP):
    if school == "nadi_saptarishis":
        return list(NADI_ENEMIES[planet])
    if school == "parashari_natural":
        return list(PARASHARI_ENEMIES[planet])
    raise ValueError("friendship must be one of %s" % FRIENDSHIP_SCHOOLS)


def friends_of(planet: str, school: str = DEFAULT_FRIENDSHIP):
    if school == "nadi_saptarishis":
        en = set(NADI_ENEMIES[planet])
        return [p for p in PLANETS if p != planet and p not in en]
    if school == "parashari_natural":
        return list(PARASHARI_FRIENDS[planet])
    raise ValueError("friendship must be one of %s" % FRIENDSHIP_SCHOOLS)


def attitude(a: str, b: str, school: str = DEFAULT_FRIENDSHIP) -> str:
    """How planet a regards planet b: 'friend', 'enemy' or 'neutral' (neutral only under the Parashari table)."""
    if a == b:
        return "self"
    if b in enemies_of(a, school):
        return "enemy"
    if b in friends_of(a, school):
        return "friend"
    return "neutral"


def weights(profile: str) -> dict:
    if profile not in WEIGHT_PROFILES:
        raise ValueError("weights must be one of %s" % list(WEIGHT_PROFILES))
    return WEIGHT_PROFILES[profile]


def karakas_for(relation: str, gender: str | None = None) -> list:
    """Karaka rows for a relation name (aliases allowed). 'spouse' and 'self' depend on gender."""
    key = RELATION_ALIASES.get(relation.strip().lower(), relation.strip().lower())
    if key == "spouse":
        if gender == "male":
            key = "wife"
        elif gender == "female":
            key = "husband"
        else:
            rows = [r for r in RELATION_KARAKAS if r[0] in ("wife", "husband")]
            return rows
    if key == "self":
        if gender == "male":
            key = "self_male"
        elif gender == "female":
            key = "self_female"
        else:
            return [r for r in RELATION_KARAKAS if r[0] in ("self_male", "self_female")]
    rows = [r for r in RELATION_KARAKAS if r[0] == key]
    if not rows:
        raise ValueError("unknown relation %r; known: %s" % (relation, sorted({r[0] for r in RELATION_KARAKAS})))
    return rows
