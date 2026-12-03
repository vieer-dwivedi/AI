"""Static tables for the Nadiamsa MCP: signs, the 150 Chandra Kala Nadi names, the D60 (Shashtiamsa) names, planet orders.

Nothing here is computed. Sources are listed in nadi_guide.py. Names follow the transliteration printed in P.V.R. Rayudu's
appendix (taken from R. Santhanam's Deva Keralam / Chandra Kala Nadi) with the doubled 'aa' written 'a'; the KAS / C.S. Patel table agrees except
for vowel length and a few misprints (other readings are in NAME_VARIANTS). NAMES ARE NOT UNIQUE (Kala, Durbhaga,
Sukhada, Shiva, Kokila, Sama, Preeta repeat), so the nadi NUMBER is always the key.
"""

from __future__ import annotations

SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGN_LORDS = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter"]
MODALITIES = ["Movable", "Fixed", "Dual"]  # sign index % 3
ELEMENTS = ["Fire", "Earth", "Air", "Water"]  # sign index % 4

PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"]
BODIES = ["Lagna"] + PLANETS + ["Rahu", "Ketu"]
NINE_GRAHAS = PLANETS + ["Rahu", "Ketu"]  # weekday order, then the nodes (Jaimini order used for ardha-nadiamsa rulership)

_NAMES = (
    "Vasudha|Vaishnavi|Brahmi|Kalakoota|Shankari|Sudhakari|Sama|Saumya|Sura|Maya|Manohara|Madhavi|Manjuswana|Ghora|Kumbhini|Kutila|"
    "Prabha|Para|Payasvini|Mala|Jagati|Jarjhara|Dhruva|Musala|Mudgara|Pasha|Champaka|Damaka|Mahi|Kulasha|Kamala|Kanta|Kala|Karikara|"
    "Kahama|Durdhara|Durbhaga|Vishwa|Visheerna|Vikata|Avila|Vibhrama|Sukhada|Snigdha|Sodara|Surasundari|Amritaplavini|Kala|Kamadhuk|"
    "Karaveerani|Gahvara|Kundini|Raudra|Vishakhya|Vishanashini|Narmada|Sheetala|Nimna|Preeta|Priyavardhini|Managhna|Durbhaga|Chira|"
    "Chitrini|Chiranjeevini|Bhoopa|Gakahara|Nala|Nalini|Nirmala|Nadi|Sudhamritamshu|Kalika|Kalushankura|Trailokyamohankari|Mahamari|"
    "Susheetala|Sukhada|Suprabha|Shobha|Shobhana|Shivada|Shiva|Bala|Jwala|Gada|Gadha|Nootana|Sumanohara|Somavalli|Somalata|Mangala|"
    "Mudrika|Kshudha|Mokshapavarga|Balaya|Navaneeta|Nishachari|Nirritti|Nigada|Sara|Sangeeta|Samada|Sama|Vishwambhara|Kumari|Kokila|"
    "Kunjarakriti|Aindra|Swaha|Swara|Vahni|Preeta|Rakshajalaplava|Varuni|Madira|Maitri|Haarini|Harini|Marut|Dhananjaya|Dhanakari|"
    "Dhanada|Kamchhapambuja|Mamshani|Shooeini|Raudri|Shiva|Shivakari|Kala|Kunda|Mukunda|Bharata|Harita|Kadalee|Smara|Kandala|Kokila|"
    "Papa|Kamini|Kalashodbhava|Veeraprasoo|Sangara|Shatayajna|Shatavari|Prahvi|Patalini|Naga|Pankaja|Parameshwari"
)
NADI_NAMES: list[str] = _NAMES.split("|")
assert len(NADI_NAMES) == 150, len(NADI_NAMES)

# Other spellings/readings met in the sources (number -> alternatives). Informational; lookups by name use these too.
NAME_VARIANTS: dict[int, list[str]] = {
    4: ["Kalakota", "Kalakuta"], 28: ["Damini"], 30: ["Kulisha"], 75: ["Tailokyamohanakari"], 76: ["Mahamaya", "Mahaamaayaa"],
    105: ["Viwhwambhara", "Viswambhara"], 135: ["Kadale"], 142: ["Veerapraso"], 150: ["Parmeshwari"],
}
# Doubtful printed readings (kept as printed above): 67 'Gakahara' (probably Gahvara), 126 'Shooeini' (probably Shoshini), 124 'Kamchhapambuja'.

# Shashtiamsa (D60) names for an ODD sign, part 1..60 from the sign's start (BPHS ch.6); even signs run the same list backwards.
# 'B' benefic / 'M' malefic follows the commentarial table used by the sibling `shodasha` server (a few entries are disputed).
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

# Houses systems offered for the bhava-cusp nadi tool (Swiss Ephemeris codes).
HOUSE_SYSTEMS = {"whole_sign": "W", "equal": "E", "sripati": "S", "porphyry": "O", "placidus": "P", "koch": "K", "campanus": "C",
                 "regiomontanus": "R", "meridian": "X"}

AYANAMSAS = {
    "LAHIRI": "SIDM_LAHIRI", "RAMAN": "SIDM_RAMAN", "KP": "SIDM_KRISHNAMURTI_VP291", "KP_OLD": "SIDM_KRISHNAMURTI",
    "TRUE_CITRA": "SIDM_TRUE_CITRA", "TRUE_PUSHYA": "SIDM_TRUE_PUSHYA", "TRUE_REVATI": "SIDM_TRUE_REVATI",
    "FAGAN_BRADLEY": "SIDM_FAGAN_BRADLEY", "YUKTESHWAR": "SIDM_YUKTESHWAR", "JN_BHASIN": "SIDM_JN_BHASIN",
    "SURYASIDDHANTA": "SIDM_SURYASIDDHANTA", "ARYABHATA": "SIDM_ARYABHATA", "LAHIRI_ICRC": "SIDM_LAHIRI_ICRC",
}
AYANAMSA_ALIASES = {"CHITRAPAKSHA": "LAHIRI", "KRISHNAMURTI": "KP", "KP_NEW": "KP", "TRUE_CHITRA": "TRUE_CITRA", "B_V_RAMAN": "RAMAN"}


# --- D60 recensions. The table above (shared with the sibling `shodasha` server) follows R. Santhanam's BPHS; other editions/commentators differ.
# Alternative readings met in: Wikipedia 'Shashtiamsa' (Santhanam-based list), SoulandSigns D60 notes (BS Rao / GK Ojha), astroword.in D60 table.
D60_ALT_NAMES: dict[int, list[str]] = {
    5: ["Rakshogana"], 12: ["Yama"], 13: ["Varuna"], 14: ["Indra"], 16: ["Ahibhaga"], 17: ["Amritamshu"], 18: ["Chandra"], 19: ["Madhu"],
    21: ["Padma"], 22: ["Vishnu"], 23: ["Vagesha", "Digambara"], 24: ["Dingchara"], 25: ["Dava"], 39: ["Purna Chandra"],
}
# number -> nature ('B'/'M') given by other sources where it conflicts with the table above (Wikipedia/Santhanam list: 16, 26; astroword: 26, 27)
D60_ALT_NATURE: dict[int, str] = {16: "B", 26: "B", 27: "B"}
# marked 'disputed' (no consensus) in astroword's table
D60_DISPUTED = {36, 41}

# --- Jaimini chara karakas (highest degree in sign first)
KARAKAS_7 = ["Atmakaraka", "Amatyakaraka", "Bhratrikaraka", "Matrikaraka", "Putrakaraka", "Gnatikaraka", "Darakaraka"]
KARAKAS_8 = ["Atmakaraka", "Amatyakaraka", "Bhratrikaraka", "Matrikaraka", "Pitrikaraka", "Putrakaraka", "Gnatikaraka", "Darakaraka"]
