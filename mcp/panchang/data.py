"""Static Panchang knowledge tables: names (English transliteration + Hindi), lords, natures, classical rule tables.

Pure data, no calculation. Every table is indexed 0-based except where a comment says otherwise.
Tables that classical authorities (or published panchangs) disagree about carry a note.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------
# Weekday (vara). Index 0 = Sunday.
# ----------------------------------------------------------------------------------------------------
VARA = ["Ravivara", "Somavara", "Mangalavara", "Budhavara", "Guruvara", "Shukravara", "Shanivara"]
VARA_EN = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
VARA_HI = ["रविवार", "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार"]
VARA_LORD = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"]

# ----------------------------------------------------------------------------------------------------
# Tithi (30). Number 1..15 Shukla, 16..30 Krishna (15 = Purnima, 30 = Amavasya)
# ----------------------------------------------------------------------------------------------------
TITHI_BASE = [
    "Pratipada", "Dwitiya", "Tritiya", "Chaturthi", "Panchami", "Shashthi", "Saptami", "Ashtami",
    "Navami", "Dashami", "Ekadashi", "Dwadashi", "Trayodashi", "Chaturdashi",
]
TITHI_BASE_HI = [
    "प्रतिपदा", "द्वितीया", "तृतीया", "चतुर्थी", "पंचमी", "षष्ठी", "सप्तमी", "अष्टमी",
    "नवमी", "दशमी", "एकादशी", "द्वादशी", "त्रयोदशी", "चतुर्दशी",
]
TITHI_DEITY = [
    "Agni", "Brahma", "Gauri", "Ganesha", "Naga", "Kartikeya", "Surya", "Shiva", "Durga", "Yama",
    "Vishvedeva", "Vishnu", "Kamadeva", "Shiva (Kali)", "Chandra",
]
# nature groups cycle every 5 tithis: 1,6,11 Nanda; 2,7,12 Bhadra; 3,8,13 Jaya; 4,9,14 Rikta; 5,10,15 Purna
TITHI_NATURE = ["Nanda", "Bhadra", "Jaya", "Rikta", "Purna"]


def tithi_name(n: int) -> str:
    """n = 1..30"""
    k = (n - 1) % 15
    if n == 15:
        return "Purnima"
    if n == 30:
        return "Amavasya"
    return TITHI_BASE[k]


def tithi_name_hi(n: int) -> str:
    if n == 15:
        return "पूर्णिमा"
    if n == 30:
        return "अमावस्या"
    return TITHI_BASE_HI[(n - 1) % 15]


def tithi_deity(n: int) -> str:
    if n == 30:
        return "Pitris"
    return TITHI_DEITY[(n - 1) % 15]


def tithi_nature(n: int) -> str:
    return TITHI_NATURE[((n - 1) % 15) % 5]


# ----------------------------------------------------------------------------------------------------
# Nakshatra (27)
# ----------------------------------------------------------------------------------------------------
NAKSHATRA = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha",
    "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha",
    "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha", "Purva Bhadrapada",
    "Uttara Bhadrapada", "Revati",
]
NAKSHATRA_HI = [
    "अश्विनी", "भरणी", "कृत्तिका", "रोहिणी", "मृगशिरा", "आर्द्रा", "पुनर्वसु", "पुष्य", "आश्लेषा",
    "मघा", "पूर्वा फाल्गुनी", "उत्तरा फाल्गुनी", "हस्त", "चित्रा", "स्वाति", "विशाखा", "अनुराधा", "ज्येष्ठा",
    "मूल", "पूर्वाषाढ़ा", "उत्तराषाढ़ा", "श्रवण", "धनिष्ठा", "शतभिषा", "पूर्वाभाद्रपद", "उत्तराभाद्रपद", "रेवती",
]
# Vimshottari lords (repeat Ketu, Venus, Sun, Moon, Mars, Rahu, Jupiter, Saturn, Mercury)
_VIM = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
NAKSHATRA_LORD = [_VIM[i % 9] for i in range(27)]
NAKSHATRA_DEITY = [
    "Ashwini Kumaras", "Yama", "Agni", "Brahma (Prajapati)", "Soma", "Rudra", "Aditi", "Brihaspati", "Sarpa (Nagas)",
    "Pitris", "Bhaga", "Aryaman", "Savitar", "Tvashtar (Vishvakarma)", "Vayu", "Indra-Agni", "Mitra", "Indra",
    "Nirriti", "Apas", "Vishvadevas", "Vishnu", "Vasus", "Varuna", "Aja Ekapada", "Ahir Budhnya", "Pushan",
]
NAKSHATRA_GANA = [
    "Deva", "Manushya", "Rakshasa", "Manushya", "Deva", "Manushya", "Deva", "Deva", "Rakshasa",
    "Rakshasa", "Manushya", "Manushya", "Deva", "Rakshasa", "Deva", "Rakshasa", "Deva", "Rakshasa",
    "Rakshasa", "Manushya", "Manushya", "Deva", "Rakshasa", "Rakshasa", "Manushya", "Manushya", "Deva",
]
# Muhurta classification (Muhurta Chintamani): Dhruva/Sthira, Chara, Ugra, Mishra, Kshipra, Mridu, Tikshna
NAKSHATRA_NATURE = {
    "Dhruva (fixed)": [3, 11, 20, 25],
    "Chara (movable)": [6, 14, 21, 22, 23],
    "Ugra (fierce)": [1, 9, 10, 19, 24],
    "Mishra (mixed)": [2, 15],
    "Kshipra (swift)": [0, 7, 12],
    "Mridu (soft)": [4, 13, 16, 26],
    "Tikshna (sharp)": [5, 8, 17, 18],
}
NAKSHATRA_NATURE_OF = {i: k for k, v in NAKSHATRA_NATURE.items() for i in v}
GANDMOOL = [0, 8, 9, 17, 18, 26]  # Ashwini, Ashlesha, Magha, Jyeshtha, Mula, Revati

# 28-nakshatra (Abhijit) boundaries, used for Anandadi yoga. Degrees.
ABHIJIT_START = 270.0 + 6.0 + 40.0 / 60.0  # 276 deg 40'
ABHIJIT_END = 280.0 + 53.0 / 60.0 + 20.0 / 3600.0  # 280 deg 53' 20"

# ----------------------------------------------------------------------------------------------------
# Yoga (27) and Karana (11)
# ----------------------------------------------------------------------------------------------------
YOGA = [
    "Vishkumbha", "Priti", "Ayushman", "Saubhagya", "Shobhana", "Atiganda", "Sukarma", "Dhriti", "Shula",
    "Ganda", "Vriddhi", "Dhruva", "Vyaghata", "Harshana", "Vajra", "Siddhi", "Vyatipata", "Variyana",
    "Parigha", "Shiva", "Siddha", "Sadhya", "Shubha", "Shukla", "Brahma", "Indra", "Vaidhriti",
]
YOGA_HI = [
    "विष्कम्भ", "प्रीति", "आयुष्मान", "सौभाग्य", "शोभन", "अतिगण्ड", "सुकर्मा", "धृति", "शूल",
    "गण्ड", "वृद्धि", "ध्रुव", "व्याघात", "हर्षण", "वज्र", "सिद्धि", "व्यतीपात", "वरीयान",
    "परिघ", "शिव", "सिद्ध", "साध्य", "शुभ", "शुक्ल", "ब्रह्म", "इन्द्र", "वैधृति",
]
# Inauspicious yogas (classical): Vishkumbha, Atiganda, Shula, Ganda, Vyaghata, Vajra, Vyatipata, Parigha, Vaidhriti
YOGA_INAUSPICIOUS = {0, 5, 8, 9, 12, 14, 16, 18, 26}
YOGA_LORD = ["Yama", "Vishnu", "Moon", "Brahma", "Jupiter", "Moon", "Indra", "Water", "Serpent", "Agni", "Sun", "Earth",
             "Wind", "Bhaga", "Varuna", "Ganesha", "Rudra", "Kubera", "Vishvakarma", "Parvati", "Kartikeya", "Savitri",
             "Lakshmi", "Parvati", "Ashwini Kumaras", "Pitris", "Diti"]

KARANA_MOVABLE = ["Bava", "Balava", "Kaulava", "Taitila", "Gara", "Vanija", "Vishti"]
KARANA_MOVABLE_HI = ["बव", "बालव", "कौलव", "तैतिल", "गर", "वणिज", "विष्टि (भद्रा)"]
KARANA_FIXED = ["Shakuni", "Chatushpada", "Naga"]
KARANA_FIXED_HI = ["शकुनि", "चतुष्पाद", "नाग"]


def karana_name(k: int) -> str:
    """k = 1..60 (half-tithi number counted from Shukla Pratipada first half)."""
    if k == 1:
        return "Kimstughna"
    if k >= 58:
        return KARANA_FIXED[k - 58]
    return KARANA_MOVABLE[(k - 2) % 7]


def karana_name_hi(k: int) -> str:
    if k == 1:
        return "किंस्तुघ्न"
    if k >= 58:
        return KARANA_FIXED_HI[k - 58]
    return KARANA_MOVABLE_HI[(k - 2) % 7]


def karana_is_vishti(k: int) -> bool:
    return 2 <= k <= 57 and (k - 2) % 7 == 6


# ----------------------------------------------------------------------------------------------------
# Signs, months, seasons, years
# ----------------------------------------------------------------------------------------------------
RASHI_HI = ["मेष", "वृषभ", "मिथुन", "कर्क", "सिंह", "कन्या", "तुला", "वृश्चिक", "धनु", "मकर", "कुंभ", "मीन"]
SIGN_LORD = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter"]

MASA = ["Chaitra", "Vaishakha", "Jyeshtha", "Ashadha", "Shravana", "Bhadrapada", "Ashwina", "Kartika", "Margashirsha", "Pausha", "Magha", "Phalguna"]
MASA_HI = ["चैत्र", "वैशाख", "ज्येष्ठ", "आषाढ़", "श्रावण", "भाद्रपद", "आश्विन", "कार्तिक", "मार्गशीर्ष", "पौष", "माघ", "फाल्गुन"]

RITU = ["Vasanta", "Grishma", "Varsha", "Sharad", "Hemanta", "Shishira"]
RITU_EN = ["Spring", "Summer", "Monsoon", "Autumn", "Pre-winter", "Winter"]
RITU_HI = ["वसंत", "ग्रीष्म", "वर्षा", "शरद", "हेमंत", "शिशिर"]

SAMVATSARA = [
    "Prabhava", "Vibhava", "Shukla", "Pramoda", "Prajapati", "Angirasa", "Shrimukha", "Bhava", "Yuva", "Dhata",
    "Ishvara", "Bahudhanya", "Pramathi", "Vikrama", "Vrisha", "Chitrabhanu", "Svabhanu", "Tarana", "Parthiva", "Vyaya",
    "Sarvajit", "Sarvadhari", "Virodhi", "Vikriti", "Khara", "Nandana", "Vijaya", "Jaya", "Manmatha", "Durmukhi",
    "Hevilambi", "Vilambi", "Vikari", "Sarvari", "Plava", "Shubhakrit", "Shobhakrit", "Krodhi", "Vishvavasu", "Parabhava",
    "Plavanga", "Kilaka", "Saumya", "Sadharana", "Virodhikrit", "Paridhavi", "Pramadicha", "Ananda", "Rakshasa", "Nala",
    "Pingala", "Kalayukti", "Siddharthi", "Raudra", "Durmati", "Dundubhi", "Rudhirodgari", "Raktakshi", "Krodhana", "Akshaya",
]

# Hindu solar months used by regional calendars, keyed by Sun's sidereal sign index (0 = Mesha)
TAMIL_MONTH = ["Chithirai", "Vaikasi", "Aani", "Aadi", "Aavani", "Purattasi", "Aippasi", "Karthigai", "Margazhi", "Thai", "Maasi", "Panguni"]
MALAYALAM_MONTH = ["Medam", "Edavam", "Mithunam", "Karkidakam", "Chingam", "Kanni", "Thulam", "Vrischikam", "Dhanu", "Makaram", "Kumbham", "Meenam"]
BENGALI_MONTH = ["Boishakh", "Joishtho", "Asharh", "Srabon", "Bhadro", "Ashwin", "Kartik", "Ogrohayon", "Poush", "Magh", "Falgun", "Choitro"]
ODIA_MONTH = ["Baisakha", "Jyestha", "Asadha", "Srabana", "Bhadraba", "Aswina", "Kartika", "Margasira", "Pausa", "Magha", "Phalguna", "Chaitra"]

# ----------------------------------------------------------------------------------------------------
# Muhurta rule tables
# ----------------------------------------------------------------------------------------------------
# Part of the day (1..8, counted from sunrise, day divided in eight) for each weekday (0 = Sunday).
RAHU_KALA_PART = [8, 2, 7, 5, 6, 4, 3]
YAMAGANDA_PART = [5, 4, 3, 2, 1, 7, 6]
GULIKA_PART = [7, 6, 5, 4, 3, 2, 1]

# Dur Muhurta: (day or night, muhurta number 1..15). Number of day-muhurtas counted from sunrise.
# Tradition note: published tables differ. This one follows the Muhurta Chintamani tradition as used by the
# Drik-style panchangs; Saturday is a single muhurta (checked against Drik Panchang for 19 Dec 2026).
DURMUHURTA = {
    0: [("day", 14)],
    1: [("day", 9), ("day", 12)],
    2: [("day", 4), ("night", 5)],
    3: [("day", 8)],
    4: [("day", 4), ("day", 7)],
    5: [("day", 2), ("day", 9)],
    6: [("day", 1)],
}

# Varjyam (Tyajya): ghati (out of 60 of the nakshatra) at which it begins; duration is 4 ghatis. Mula has two.
VARJYAM_GHATI = [
    50, 24, 30, 40, 14, 21, 30, 20, 32, 30, 20, 18, 21, 20, 14, 14, 10, 14, (20, 56), 24, 20, 10, 10, 18, 16, 24, 30,
]
# Amrita ghati: start ghati out of 60 of the nakshatra, duration 4 ghatis
AMRIT_GHATI = [
    42, 48, 54, 52, 38, 35, 54, 44, 56, 54, 44, 42, 45, 44, 38, 38, 34, 38, 44, 48, 44, 34, 34, 42, 40, 48, 54,
]

# Gauri / Choghadiya: 0 Udveg, 1 Chara, 2 Labh, 3 Amrit, 4 Kaal, 5 Shubh, 6 Rog
CHOGHADIYA_NAMES = ["Udveg", "Char", "Labh", "Amrit", "Kaal", "Shubh", "Rog"]
CHOGHADIYA_GOOD = {1, 2, 3, 5}
CHOGHADIYA_DAY = [
    [0, 1, 2, 3, 4, 5, 6, 0], [3, 4, 5, 6, 0, 1, 2, 3], [6, 0, 1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 0, 1, 2],
    [5, 6, 0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 0, 1], [4, 5, 6, 0, 1, 2, 3, 4],
]
CHOGHADIYA_NIGHT = [
    [5, 3, 1, 6, 4, 2, 0, 5], [1, 6, 4, 2, 0, 5, 3, 1], [4, 2, 0, 5, 3, 1, 6, 4], [0, 5, 3, 1, 6, 4, 2, 0],
    [3, 1, 6, 4, 2, 0, 5, 3], [6, 4, 2, 0, 5, 3, 1, 6], [2, 0, 5, 3, 1, 6, 4, 2],
]

# Hora: Chaldean order of lords starting from the weekday lord at sunrise.
HORA_ORDER = ["Sun", "Venus", "Mercury", "Moon", "Saturn", "Jupiter", "Mars"]
HORA_GOOD = {"Moon", "Mercury", "Jupiter", "Venus"}

# Anandadi yoga
ANANDADI = [
    "Ananda", "Kaladanda", "Dhumra", "Prajapati", "Saumya", "Dhwanksha", "Dhwaja", "Shrivatsa", "Vajra", "Mudgara",
    "Chhatra", "Mitra", "Manasa", "Padma", "Lumbaka", "Utpata", "Mrityu", "Kana", "Siddhi", "Shubha", "Amrita",
    "Musala", "Gada", "Matanga", "Rakshasa", "Chara", "Sthira", "Vardhamana",
]
ANANDADI_AUSPICIOUS = {"Ananda", "Prajapati", "Saumya", "Dhwaja", "Shrivatsa", "Mitra", "Manasa", "Padma", "Siddhi", "Shubha", "Amrita", "Chara", "Sthira", "Vardhamana", "Chhatra"}
# 28-list starting nakshatra index (0-based in the 28 list with Abhijit at 21) for each weekday.
# Classical: Sun-Ashwini, Mon-Mrigashira, Tue-Ashlesha, Wed-Hasta, Thu-Anuradha, Fri-Uttara Ashadha, Sat-Shatabhisha.
# (PyJHora starts Tuesday at Pushya; the classical start is Ashlesha, which is what published panchangs use.)
ANANDADI_START_28 = [0, 4, 8, 12, 16, 20, 24]  # indices into the 28-list (Abhijit inserted after Uttara Ashadha)

# Sarvartha Siddhi / Amrita Siddhi yogas: weekday -> nakshatra indices (0-based, 27 system)
SARVARTHA_SIDDHI = {
    0: {12, 18, 20, 11, 25, 0, 7},
    1: {21, 3, 4, 7, 16},
    2: {0, 25, 2, 8},
    3: {3, 16, 12, 2, 4},
    4: {26, 16, 0, 6, 7},
    5: {26, 16, 0, 6, 21},
    6: {21, 3, 14},
}
AMRIT_SIDDHI = {0: 12, 1: 4, 2: 0, 3: 16, 4: 7, 5: 26, 6: 3}
# Dwipushkar / Tripushkar: weekdays Sun, Tue, Sat with tithis 2, 7, 12 (of either paksha) and these nakshatras
PUSHKAR_WEEKDAYS = {0, 2, 6}
PUSHKAR_TITHIS = {2, 7, 12}
DWIPUSHKAR_NAK = {4, 13, 22}  # Mrigashira, Chitra, Dhanishta
TRIPUSHKAR_NAK = {2, 6, 11, 15, 20, 24}  # Krittika, Punarvasu, U.Phalguni, Vishakha, U.Ashadha, P.Bhadrapada
# Ravi yoga: Moon in these nakshatra counts from the Sun's nakshatra (Sun's own = 1)
RAVI_YOGA_COUNTS = {4, 6, 9, 10, 13, 20}

# Panchaka type by weekday on which Panchaka begins
PANCHAKA_TYPE = {0: "Rog", 1: "Raja", 2: "Agni", 3: None, 4: None, 5: "Chor", 6: "Mrityu"}

# Tara (nine-fold) from birth nakshatra: n = 1..9
TARA = [
    ("Janma", False), ("Sampat", True), ("Vipat", False), ("Kshema", True), ("Pratyak", False),
    ("Sadhana", True), ("Naidhana", False), ("Mitra", True), ("Parama Mitra", True),
]
# Chandrabala: houses counted from natal Moon sign that are favourable
CHANDRABALA_GOOD_HOUSES = {1, 3, 6, 7, 10, 11}

# Bhadra (Vishti) residence by Moon sign index (0 = Mesha)
BHADRA_LOKA = {
    0: "Swarga", 1: "Swarga", 2: "Swarga", 7: "Swarga",
    5: "Patala", 6: "Patala", 8: "Patala", 9: "Patala",
    3: "Prithvi", 4: "Prithvi", 10: "Prithvi", 11: "Prithvi",
}

TERMS = {
    "panchang": "Five limbs: tithi (lunar day), vara (weekday), nakshatra (Moon's star), yoga (Sun+Moon angle), karana (half tithi).",
    "tithi": "A lunar day: the time the Moon gains 12 degrees on the Sun. 30 per lunar month; 1-15 Shukla (waxing), 16-30 Krishna (waning). Length varies 19-26 hours.",
    "vara": "Weekday. The Panchang day runs from sunrise to the next sunrise.",
    "nakshatra": "One of 27 divisions of 13 deg 20 min of the sidereal zodiac that the Moon is in. Each has 4 padas of 3 deg 20 min.",
    "yoga": "One of 27 periods in which the sum of Sun and Moon longitudes advances by 13 deg 20 min.",
    "karana": "Half a tithi (6 degrees of Moon-Sun separation). 7 movable karanas repeat 8 times, then 4 fixed ones: 60 per month.",
    "vishti": "Karana number 7 of the movable cycle (Bhadra). Avoided for auspicious work; Bhadra is considered harmful mainly when the Moon is in Karka, Simha, Kumbha or Meena.",
    "adhika masa": "Leap lunar month: a lunar month in which the Sun does not enter a new sign. It is added about every 32.5 months and named after the following regular month.",
    "kshaya tithi": "A tithi that begins after one sunrise and ends before the next, so it never holds at sunrise (it is skipped in the calendar).",
    "vriddhi tithi": "A tithi that holds at two consecutive sunrises (it is longer than a day).",
    "amanta": "Lunar month reckoned new moon to new moon (Maharashtra, Gujarat, Karnataka, Andhra, Tamil Nadu...).",
    "purnimanta": "Lunar month reckoned full moon to full moon (North India). Krishna paksha belongs to the next month name versus amanta.",
    "ayanamsa": "Angle between the tropical and sidereal zodiac. Lahiri (Chitrapaksha) is the Indian standard.",
    "sankranti": "Moment the Sun enters a new sidereal sign.",
    "rahu kala": "About 1.5 hours each weekday (day divided into eight parts) considered inauspicious for starting new work.",
    "yamaganda": "Inauspicious eighth of the day, weekday dependent.",
    "gulika kala": "Inauspicious eighth of the day, ruled by Gulika (Saturn's son), weekday dependent.",
    "abhijit muhurta": "The 8th of the 15 daytime muhurtas, centred on local midday; considered auspicious for any work.",
    "brahma muhurta": "The muhurta before the one preceding sunrise (night divided into 15): ideal for meditation and study.",
    "durmuhurta": "Inauspicious muhurtas of the day by weekday.",
    "varjyam": "Inauspicious period inside each nakshatra (4 ghatis long, starting at a nakshatra-dependent point).",
    "amrit kalam": "Auspicious period inside each nakshatra (Amrita ghati), opposite of Varjyam.",
    "choghadiya": "Day and night each divided into 8 equal parts with qualities Amrit, Shubh, Labh, Char (good) and Udveg, Kaal, Rog (bad).",
    "hora": "Planetary hour: day and night each divided into 12 equal parts ruled in Chaldean order starting with the weekday lord.",
    "panchaka": "Period when the Moon is in Kumbha or Meena (Dhanishta second half to Revati). Avoided for certain activities such as cremation work and construction roofing.",
    "gandmool": "The six junction nakshatras (Ashwini, Ashlesha, Magha, Jyeshtha, Mula, Revati). Birth in them calls for a pacification rite.",
    "ghati": "24 minutes = 1/60 of the day. Pala = 24 seconds = 1/60 of a ghati. Traditional panchangs give times as ghati-pala from sunrise.",
    "chandrabalam": "Strength of the day's Moon sign relative to a person's natal Moon sign. Good in the 1st, 3rd, 6th, 7th, 10th, 11th house.",
    "tarabalam": "Strength of the day's nakshatra relative to a person's birth nakshatra, by the nine-fold Tara cycle.",
    "ekadashi": "11th tithi of each paksha. A fast day dedicated to Vishnu; 24 per year (26 with an adhika month).",
    "pradosh": "Twilight window after sunset when Trayodashi prevails; Shiva worship day.",
    "sankashti chaturthi": "Chaturthi of Krishna paksha dedicated to Ganesha; fast is broken after moonrise.",
}
