"""Nakshatra data (27 lunar mansions): name, Vimshottari lord and the four name-syllables per pada (traditional table)."""

# name (IAST), plain name, lord, four syllables (IAST, short vowels normalised where tradition shows long)
NAKSHATRAS = [
    ("Aśvinī", "Ashwini", "Ketu", ["cu", "ce", "co", "lā"]),
    ("Bharaṇī", "Bharani", "Venus", ["li", "lu", "le", "lo"]),
    ("Kṛttikā", "Krittika", "Sun", ["a", "i", "u", "e"]),
    ("Rohiṇī", "Rohini", "Moon", ["o", "vā", "vi", "vu"]),
    ("Mṛgaśirā", "Mrigashira", "Mars", ["ve", "vo", "kā", "ki"]),
    ("Ārdrā", "Ardra", "Rahu", ["ku", "gha", "ṅa", "cha"]),
    ("Punarvasu", "Punarvasu", "Jupiter", ["ke", "ko", "hā", "hi"]),
    ("Puṣya", "Pushya", "Saturn", ["hu", "he", "ho", "ḍā"]),
    ("Āśleṣā", "Ashlesha", "Mercury", ["ḍi", "ḍu", "ḍe", "ḍo"]),
    ("Maghā", "Magha", "Ketu", ["mā", "mi", "mu", "me"]),
    ("Pūrva Phalgunī", "Purva Phalguni", "Venus", ["mo", "ṭā", "ṭi", "ṭu"]),
    ("Uttara Phalgunī", "Uttara Phalguni", "Sun", ["ṭe", "ṭo", "pā", "pi"]),
    ("Hasta", "Hasta", "Moon", ["pu", "ṣa", "ṇa", "ṭha"]),
    ("Citrā", "Chitra", "Mars", ["pe", "po", "rā", "ri"]),
    ("Svātī", "Swati", "Rahu", ["ru", "re", "ro", "tā"]),
    ("Viśākhā", "Vishakha", "Jupiter", ["ti", "tu", "te", "to"]),
    ("Anurādhā", "Anuradha", "Saturn", ["nā", "ni", "nu", "ne"]),
    ("Jyeṣṭhā", "Jyeshtha", "Mercury", ["no", "yā", "yi", "yu"]),
    ("Mūla", "Mula", "Ketu", ["ye", "yo", "bhā", "bhi"]),
    ("Pūrvāṣāḍhā", "Purva Ashadha", "Venus", ["bhu", "dhā", "phā", "ḍhā"]),
    ("Uttarāṣāḍhā", "Uttara Ashadha", "Sun", ["bhe", "bho", "jā", "ji"]),
    ("Śravaṇa", "Shravana", "Moon", ["khi", "khu", "khe", "kho"]),
    ("Dhaniṣṭhā", "Dhanishta", "Mars", ["gā", "gi", "gu", "ge"]),
    ("Śatabhiṣā", "Shatabhisha", "Rahu", ["go", "sā", "si", "su"]),
    ("Pūrva Bhādrapadā", "Purva Bhadrapada", "Jupiter", ["se", "so", "dā", "di"]),
    ("Uttara Bhādrapadā", "Uttara Bhadrapada", "Saturn", ["du", "thā", "jha", "ña"]),
    ("Revatī", "Revati", "Mercury", ["de", "do", "cā", "ci"]),
]

TARAS = [
    (1, "Janma", "neutral/mixed", False),
    (2, "Sampat", "wealth (favourable)", True),
    (3, "Vipat", "danger (unfavourable)", False),
    (4, "Kṣema", "well-being (favourable)", True),
    (5, "Pratyak (Pratyari)", "obstacle (unfavourable)", False),
    (6, "Sādhaka", "accomplishment (favourable)", True),
    (7, "Vadha", "harm (unfavourable)", False),
    (8, "Mitra", "friend (favourable)", True),
    (9, "Ati-mitra", "great friend (favourable)", True),
]
