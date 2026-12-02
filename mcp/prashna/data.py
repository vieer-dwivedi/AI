"""Static tables for the Prashna MCP: signs, planets, nakshatras, houses, Tajika constants.

Pure data, no imports from swisseph. Everything here is classical / widely attested; where schools differ the
variant is named in a comment or in the `variants` field so tools can surface it instead of hiding it.

Sign index 0..11 = Aries..Pisces. House numbers are 1..12.
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------------- signs
SIGN_NAMES = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio",
              "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGN_SANSKRIT = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika",
                 "Dhanus", "Makara", "Kumbha", "Meena"]
SIGN_LORDS = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars",
              "Jupiter", "Saturn", "Saturn", "Jupiter"]
SIGN_ELEMENT = ["fire", "earth", "air", "water"] * 3
SIGN_MODE = ["movable", "fixed", "dual"] * 4            # Chara / Sthira / Dwiswabhava
SIGN_GENDER = ["male", "female"] * 6                    # odd signs male (Aries=1)
SIGN_DIRECTION = ["East", "South", "West", "North"] * 3  # Aries/Leo/Sag E; Taurus/Virgo/Cap S; Gem/Lib/Aq W; Can/Sco/Pis N
# Rising mode (Brihat Jataka; Prasna Marga uses it for results of the Lagna).
SIGN_RISING = ["prishthodaya", "prishthodaya", "shirshodaya", "prishthodaya", "shirshodaya", "shirshodaya",
               "shirshodaya", "shirshodaya", "prishthodaya", "prishthodaya", "shirshodaya", "ubhayodaya"]
# Feet. Sagittarius: first half biped, second half quadruped. Capricorn: first half quadruped, second half footless.
SIGN_FEET = ["quadruped", "quadruped", "biped", "many-footed", "quadruped", "biped", "biped", "many-footed",
             "biped/quadruped", "quadruped/footless", "biped", "footless"]
# Body part per sign: the list Raman gives in his notes to Prasna Marga (Sprishtanga Rasi), after Varahamihira.
SIGN_BODY = ["head", "face", "chest", "heart", "belly", "waist", "abdomen (lower belly)", "sex organs",
             "thighs", "knees", "buttocks (some texts: calves/shanks)", "feet"]
# Dhatu / Moola / Jiva by mode (movable=Dhatu, fixed=Moola, dual=Jiva): the majority rule for Chinta (thought) prashna.
CHINTA_BY_MODE = {"movable": "Dhatu (mineral/metal/inanimate)", "fixed": "Moola (vegetable/root/plant)",
                  "dual": "Jiva (living being)"}

# --------------------------------------------------------------------------------------------- planets
PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
SEVEN = PLANETS[:7]
BENEFICS = ["Jupiter", "Venus", "Mercury", "Moon"]       # Mercury benefic when alone / with benefics; Moon waxing
MALEFICS = ["Sun", "Mars", "Saturn", "Rahu", "Ketu"]
PLANET_SANSKRIT = {"Sun": "Surya/Ravi", "Moon": "Chandra", "Mars": "Mangala/Kuja", "Mercury": "Budha",
                   "Jupiter": "Guru/Brihaspati", "Venus": "Shukra", "Saturn": "Shani", "Rahu": "Rahu", "Ketu": "Ketu"}

EXALT = {"Sun": (0, 10.0), "Moon": (1, 3.0), "Mars": (9, 28.0), "Mercury": (5, 15.0), "Jupiter": (3, 5.0),
         "Venus": (11, 27.0), "Saturn": (6, 20.0)}
DEBIL = {p: ((s + 6) % 12, d) for p, (s, d) in EXALT.items()}
# Moolatrikona: sign, from-degree, to-degree
MOOLA = {"Sun": (4, 0, 20), "Moon": (1, 4, 30), "Mars": (0, 0, 12), "Mercury": (5, 16, 20), "Jupiter": (8, 0, 10),
         "Venus": (6, 0, 15), "Saturn": (10, 0, 20)}
OWN = {"Sun": [4], "Moon": [3], "Mars": [0, 7], "Mercury": [2, 5], "Jupiter": [8, 11], "Venus": [1, 6],
       "Saturn": [9, 10]}
# Nodes: exaltation varies by school (Taurus/Gemini for Rahu). Reported, not used for strength by default.
NODE_EXALT_VARIANTS = {"Rahu": "Taurus (common) or Gemini (some)", "Ketu": "Scorpio (common) or Sagittarius (some)"}

# Natural (naisargika) friendship, Parashara.
FRIENDS = {
    "Sun": {"friend": ["Moon", "Mars", "Jupiter"], "neutral": ["Mercury"], "enemy": ["Venus", "Saturn"]},
    "Moon": {"friend": ["Sun", "Mercury"], "neutral": ["Mars", "Jupiter", "Venus", "Saturn"], "enemy": []},
    "Mars": {"friend": ["Sun", "Moon", "Jupiter"], "neutral": ["Venus", "Saturn"], "enemy": ["Mercury"]},
    "Mercury": {"friend": ["Sun", "Venus"], "neutral": ["Mars", "Jupiter", "Saturn"], "enemy": ["Moon"]},
    "Jupiter": {"friend": ["Sun", "Moon", "Mars"], "neutral": ["Saturn"], "enemy": ["Mercury", "Venus"]},
    "Venus": {"friend": ["Mercury", "Saturn"], "neutral": ["Mars", "Jupiter"], "enemy": ["Sun", "Moon"]},
    "Saturn": {"friend": ["Mercury", "Venus"], "neutral": ["Jupiter"], "enemy": ["Sun", "Moon", "Mars"]},
}

# Combustion orbs in degrees from the Sun (Parashara / Surya Siddhanta tradition). (direct, retrograde)
COMBUST_ORB = {"Moon": (12, 12), "Mars": (17, 17), "Mercury": (14, 12), "Jupiter": (11, 11), "Venus": (10, 8),
               "Saturn": (15, 15)}

# Prashna-specific planet significations. `gender`, `caste` follow Prasna Marga / Prasna Tantra usage.
PLANET_INFO = {
    "Sun": {"gender": "male", "direction": "East", "color": "red (dark)", "caste": "Kshatriya", "element": "fire",
            "taste": "pungent", "metal": "gold/copper", "body": "bones, head, right eye, heart", "age": "50",
            "persons": "father, king/ruler, government officer, authority, eminent person",
            "nature": "sattvic, hot, dry", "season": "Grishma (summer)"},
    "Moon": {"gender": "female", "direction": "North-West", "color": "white", "caste": "Vaishya", "element": "water",
             "taste": "salty", "metal": "silver/pearl", "body": "blood, fluids, mind, left eye, chest", "age": "70",
             "persons": "mother, women, the public, queen",
             "nature": "sattvic, cool, moist; mind of the querist", "season": "Varsha (rains)"},
    "Mars": {"gender": "male", "direction": "South", "color": "red (light/blood)", "caste": "Kshatriya",
             "element": "fire", "taste": "bitter", "metal": "copper", "body": "blood, marrow, muscles, skull",
             "age": "16", "persons": "brothers, soldier, surgeon, police, thief (violent), young man",
             "nature": "tamasic, hot, dry", "season": "Grishma"},
    "Mercury": {"gender": "neuter", "direction": "North", "color": "green", "caste": "Vaishya", "element": "earth",
                "taste": "mixed", "metal": "bronze/brass", "body": "skin, nerves, speech, throat", "age": "20",
                "persons": "youth, merchant, writer, accountant, messenger, maternal uncle",
                "nature": "rajasic, mixed", "season": "Sharad (autumn)"},
    "Jupiter": {"gender": "male", "direction": "North-East", "color": "yellow/golden", "caste": "Brahmin",
                "element": "ether", "taste": "sweet", "metal": "gold", "body": "fat, liver, thighs",
                "age": "30", "persons": "teacher, Brahmin, elder, husband, children, minister, judge",
                "nature": "sattvic", "season": "Hemanta"},
    "Venus": {"gender": "female", "direction": "South-East", "color": "variegated/white (some: blue)",
              "caste": "Brahmin", "element": "water", "taste": "sour", "metal": "silver",
              "body": "semen, eyes, face, genitals", "age": "7", "persons": "wife, woman, artist, courtesan",
              "nature": "rajasic", "season": "Vasanta (spring)"},
    "Saturn": {"gender": "neuter", "direction": "West", "color": "black", "caste": "Shudra", "element": "air",
               "taste": "astringent", "metal": "iron", "body": "sinews, legs, knees", "age": "100",
               "persons": "servant, labourer, old person, low caste, lame person, widow",
               "nature": "tamasic, cold, dry", "season": "Shishira"},
    "Rahu": {"gender": "female", "direction": "South-West", "color": "smoky", "caste": "outcaste/foreigner",
             "element": "air", "taste": "-", "metal": "lead", "body": "skin diseases, poison",
             "age": "100", "persons": "foreigner, outcaste, snake-catcher, thief (secret), maternal grandfather",
             "nature": "tamasic", "season": "-"},
    "Ketu": {"gender": "neuter", "direction": "-", "color": "variegated", "caste": "outcaste", "element": "fire",
             "taste": "-", "metal": "-", "body": "wounds, hidden diseases", "age": "-",
             "persons": "ascetic, hermit, mixed-caste person", "nature": "tamasic", "season": "-"},
}
# Dhatu / Moola / Jiva by planet: first opinion in astrobix's "Categories of Questions"; schools differ.
CHINTA_BY_PLANET = {"Sun": "Dhatu", "Mars": "Dhatu", "Rahu": "Dhatu", "Ketu": "Dhatu",
                    "Saturn": "Moola", "Mercury": "Moola", "Jupiter": "Jiva", "Venus": "Jiva",
                    "Moon": "Jiva (some assign Moola)"}

# Tajika constants
DEEPTAMSA = {"Sun": 15.0, "Moon": 12.0, "Mars": 8.0, "Mercury": 7.0, "Jupiter": 9.0, "Venus": 7.0, "Saturn": 9.0}
# Mean daily motion, used for "faster / slower" ordering in Tajika yogas (Moon fastest, Saturn slowest).
MEAN_SPEED = {"Moon": 13.176, "Mercury": 1.383, "Venus": 1.2, "Sun": 0.9856, "Mars": 0.524, "Jupiter": 0.083,
              "Saturn": 0.034}
TAJIKA_GENDER = {"Moon": "male", "Mercury": "male", "Venus": "male", "Saturn": "male",
                 "Sun": "female", "Mars": "female", "Jupiter": "female"}  # per Charak: Tajika genders differ

# --------------------------------------------------------------------------------------------- nakshatras
NAKSHATRAS = ["Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha",
              "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha",
              "Jyeshtha", "Moola", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha",
              "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"]
VIMSHOTTARI_ORDER = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
VIMSHOTTARI_YEARS = {"Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7, "Rahu": 18, "Jupiter": 16,
                     "Saturn": 19, "Mercury": 17}
NAK_LORDS = [VIMSHOTTARI_ORDER[i % 9] for i in range(27)]
NAK_NATURE = {
    "Dhruva (fixed)": ["Rohini", "Uttara Phalguni", "Uttara Ashadha", "Uttara Bhadrapada"],
    "Chara (movable)": ["Punarvasu", "Swati", "Shravana", "Dhanishta", "Shatabhisha"],
    "Ugra (fierce)": ["Bharani", "Magha", "Purva Phalguni", "Purva Ashadha", "Purva Bhadrapada"],
    "Mridu (soft)": ["Mrigashira", "Chitra", "Anuradha", "Revati"],
    "Kshipra (swift)": ["Ashwini", "Pushya", "Hasta"],
    "Tikshna (sharp)": ["Ardra", "Ashlesha", "Jyeshtha", "Moola"],
    "Mishra (mixed)": ["Krittika", "Vishakha"],
}
NAK_GANA = {
    "Deva": ["Ashwini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Swati", "Anuradha", "Shravana", "Revati"],
    "Manushya": ["Bharani", "Rohini", "Ardra", "Purva Phalguni", "Uttara Phalguni", "Purva Ashadha",
                 "Uttara Ashadha", "Purva Bhadrapada", "Uttara Bhadrapada"],
    "Rakshasa": ["Krittika", "Ashlesha", "Magha", "Chitra", "Vishakha", "Jyeshtha", "Moola", "Dhanishta",
                 "Shatabhisha"],
}


def nak_nature(name: str) -> str:
    for k, v in NAK_NATURE.items():
        if name in v:
            return k
    return "-"


def nak_gana(name: str) -> str:
    for k, v in NAK_GANA.items():
        if name in v:
            return k
    return "-"


# --------------------------------------------------------------------------------------------- houses
KENDRA = [1, 4, 7, 10]
PANAPHARA = [2, 5, 8, 11]
APOKLIMA = [3, 6, 9, 12]
TRIKONA = [1, 5, 9]
DUSTHANA = [6, 8, 12]
UPACHAYA = [3, 6, 10, 11]

HOUSE_INFO = {
    1: {"name": "Tanu (Lagna)", "meaning": "the querist, body, health, the matter in hand at its start",
        "prashna": "the querist and his state of mind; the question's beginning; Lagna lord = the querist."},
    2: {"name": "Dhana", "meaning": "wealth, speech, family, possessions, food",
        "prashna": "possessions and the lost article (nashta); money; family of the querist."},
    3: {"name": "Sahaja", "meaning": "siblings, courage, short journeys, messages, servants",
        "prashna": "brothers, messengers, short travel, effort/initiative; 3rd from lagna: reports and letters."},
    4: {"name": "Sukha", "meaning": "mother, home, land, vehicles, comfort, the end of the matter",
        "prashna": "home, the place the article was kept, hidden things, the conclusion of the matter."},
    5: {"name": "Putra", "meaning": "children, intelligence, mantra, speculation, past merit",
        "prashna": "progeny, pregnancy, exams/learning, advice and counsel, speculation."},
    6: {"name": "Ari", "meaning": "enemies, disease, debt, servants, theft, litigation",
        "prashna": "illness, opponent, debt, thieves; also service/employment and recovery by effort."},
    7: {"name": "Yuvati/Kalatra", "meaning": "spouse, partner, open enemy/opponent, trade, travel abroad",
        "prashna": "the other person: spouse, business partner, opponent in court, thief (as 'the other'); "
                   "the traveller who is away."},
    8: {"name": "Randhra/Ayu", "meaning": "longevity, death, obstacles, hidden matters, inheritance",
        "prashna": "danger, secrets, delays and sudden events, others' money; severity of disease."},
    9: {"name": "Dharma/Bhagya", "meaning": "fortune, father, teacher, dharma, long journeys",
        "prashna": "luck and divine grace, long travel, guru and father, success reaching you through merit."},
    10: {"name": "Karma", "meaning": "profession, authority, status, action, government",
         "prashna": "career, the outcome of action, rulers/authority, public standing."},
    11: {"name": "Labha", "meaning": "gains, fulfilment of desire, elder siblings, friends",
         "prashna": "fulfilment of the wish; gains; the house that says 'it will be obtained'."},
    12: {"name": "Vyaya", "meaning": "loss, expense, foreign lands, hospital/prison, bed pleasures, moksha",
         "prashna": "loss, expenditure, foreign residence, confinement, secret enemies; the lost article's fate "
                    "(gone far/spent)."},
}

# --------------------------------------------------------------------------------------------- week / hora
WEEKDAY_LORDS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"]  # Sunday=0
WEEKDAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
HORA_ORDER = ["Sun", "Venus", "Mercury", "Moon", "Saturn", "Jupiter", "Mars"]  # descending speed (Chaldean)

TITHI_NAMES = ["Pratipada", "Dwitiya", "Tritiya", "Chaturthi", "Panchami", "Shashthi", "Saptami", "Ashtami",
               "Navami", "Dashami", "Ekadashi", "Dwadashi", "Trayodashi", "Chaturdashi", "Purnima/Amavasya"]
# Nanda 1,6,11 ; Bhadra 2,7,12 ; Jaya 3,8,13 ; Rikta 4,9,14 ; Purna 5,10,15
TITHI_CLASS = ["Nanda", "Bhadra", "Jaya", "Rikta", "Purna"]
YOGA_NAMES = ["Vishkambha", "Priti", "Ayushman", "Saubhagya", "Shobhana", "Atiganda", "Sukarma", "Dhriti", "Shula",
              "Ganda", "Vriddhi", "Dhruva", "Vyaghata", "Harshana", "Vajra", "Siddhi", "Vyatipata", "Variyana",
              "Parigha", "Shiva", "Siddha", "Sadhya", "Shubha", "Shukla", "Brahma", "Indra", "Vaidhriti"]
KARANA_MOVABLE = ["Bava", "Balava", "Kaulava", "Taitila", "Gara", "Vanija", "Vishti (Bhadra)"]
KARANA_FIXED = ["Shakuni", "Chatushpada", "Naga", "Kimstughna"]
INAUSPICIOUS_YOGAS = {"Vishkambha", "Atiganda", "Shula", "Ganda", "Vyaghata", "Vajra", "Vyatipata", "Parigha",
                      "Vaidhriti"}

# Houses -> body parts (Kalapurusha as used by Prasna Marga). Handy for Roga prashna (touched/affected limb).
HOUSE_BODY = {h: SIGN_BODY[h - 1] for h in range(1, 13)}


def sign_index(name: str) -> int:
    n = name.strip().lower()
    for i, (e, s) in enumerate(zip(SIGN_NAMES, SIGN_SANSKRIT)):
        if n in (e.lower(), s.lower(), str(i + 1)):
            return i
    aliases = {"karka": 3, "kark": 3, "vrishchika": 7, "vrishchik": 7, "dhanu": 8, "mina": 11, "kumbh": 10, "makar": 9}
    if n in aliases:
        return aliases[n]
    raise ValueError(f"unknown sign: {name!r}")


def house_of(sign_idx: int, ref_sign_idx: int) -> int:
    """Whole-sign house number (1..12) of `sign_idx` counted from `ref_sign_idx`."""
    return (sign_idx - ref_sign_idx) % 12 + 1


def count_from(a_sign: int, b_sign: int) -> int:
    """Inclusive count from sign a to sign b (1..12): Aries->Aries = 1, Aries->Taurus = 2."""
    return (b_sign - a_sign) % 12 + 1
