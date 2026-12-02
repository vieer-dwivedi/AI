"""Yantras and mandalas."""
from .base import make

E = make("yantra")

# n, name, geometry, presiding, yogini_class, mudra, deities, note
AVARANAS = [
    (1, "Trailokyamohana", "Bhupura: three-lined square with four gates (outermost)", "Tripura", "Prakata Yogini", "Sarvasamkshobhini",
     "Three lines carry (outer) ten Siddhi-devis (Anima, Laghima, Mahima, Ishitva, Vashitva, Prakamya, Bhukti, Iccha, Prapti, Sarvakama), (middle) eight Matrikas (Brahmi, Maheshvari, Kaumari, Vaishnavi, Varahi, Mahendri, Chamunda, Mahalakshmi), (inner) ten Mudra-shaktis (Sarvasamkshobhini ... Sarvatrikhanda).",
     "The 'Enchanter of the three worlds'."),
    (2, "Sarvashaparipuraka", "Sixteen-petalled lotus", "Tripureshi", "Gupta Yogini", "Sarvavidravini",
     "Sixteen Nityakala-Shaktis of desire/attraction: Kamakarshini, Buddhyakarshini, Ahamkarakarshini, Shabdakarshini, Sparshakarshini, Rupakarshini, Rasakarshini, Gandhakarshini, Chittakarshini, Dhairyakarshini, Smrityakarshini, Namakarshini, Bijakarshini, Atmakarshini, Amritakarshini, Sharirakarshini.",
     "The 'Fulfiller of all hopes'."),
    (3, "Sarvasamkshobhana", "Eight-petalled lotus", "Tripurasundari", "Guptatara Yogini", "Sarvakarshini",
     "Eight Ananga-shaktis: Anangakusuma, Anangamekhala, Anangamadana, Anangamadanatura, Anangarekha, Anangavegini, Anangankusha, Anangamalini.",
     "The 'Agitator of all'."),
    (4, "Sarvasaubhagyadayaka", "Fourteen triangles (Chaturdashara)", "Tripuravasini", "Sampradaya Yogini", "Sarvavashankari",
     "Fourteen Shaktis: Sarvasamkshobhini, Sarvavidravini, Sarvakarshini, Sarvahladini, Sarvasammohini, Sarvastambhini, Sarvajrimbhini, Sarvavashankari, Sarvaranjani, Sarvonmadini, Sarvarthasadhini, Sarvasampattipurani, Sarvamantramayi, Sarvadvandvakshayankari.",
     "The 'Bestower of all good fortune'."),
    (5, "Sarvarthasadhaka", "Outer ten triangles (Bahirdashara)", "Tripurashri", "Kulottirna (Kulakaula) Yogini", "Sarvonmadini",
     "Ten Shaktis: Sarvasiddhiprada, Sarvasampatprada, Sarvapriyankari, Sarvamangalakarini, Sarvakamaprada, Sarvaduhkhavimochini, Sarvamrityuprashamani, Sarvavighnanivarini, Sarvangasundari, Sarvasaubhagyadayini.",
     "The 'Accomplisher of all aims'."),
    (6, "Sarvarakshakara", "Inner ten triangles (Antardashara)", "Tripuramalini", "Nigarbha Yogini", "Sarvamahankusha",
     "Ten Shaktis: Sarvajna, Sarvashakti, Sarvaishvaryaprada, Sarvajnanamayi, Sarvavyadhivinashini, Sarvadharasvarupa, Sarvapapahara, Sarvanandamayi, Sarvarakshasvarupini, Sarvepsitaphalaprada.",
     "The 'Protector of all'."),
    (7, "Sarvarogahara", "Eight triangles (Ashtakona)", "Tripurasiddha", "Rahasya Yogini", "Sarvakhechari",
     "Eight Vagdevatas: Vashini, Kameshvari, Modini, Vimala, Aruna, Jayini, Sarveshvari, Kaulini.",
     "The 'Remover of all disease'; the Vagdevatas author the Lalita Sahasranama."),
    (8, "Sarvasiddhiprada", "Central triangle (Trikona)", "Tripurambika", "Atirahasya Yogini", "Sarvabija",
     "Three Shaktis at the corners: Kameshvari, Vajreshvari, Bhagamalini (with the five arrows, bow, noose and goad as Ayudha-devis).",
     "The 'Giver of all attainments'."),
    (9, "Sarvanandamaya", "Bindu (the point) at the centre", "Maha Tripurasundari (Lalita)", "Parapara Rahasya Yogini", "Sarvayoni (and the concluding Trikhanda)",
     "Maha-Kameshvari / Kameshvara-Kameshvari in union; Lalita as the supreme Bindu-vasini.",
     "The 'Full of all bliss'."),
]

_AV = []
for n, name, geo, pres, yog, mud, dei, note in AVARANAS:
    _AV.append(E(f"sri-yantra-avarana-{n}", f"Sri Yantra, Avarana {n}: {name} Chakra", f"The {n}{'st' if n == 1 else 'nd' if n == 2 else 'rd' if n == 3 else 'th'} enclosure (counted from the outermost) of the Sri Chakra: {geo}; {note}",
        {"Number (outside to inside)": str(n), "Geometry": geo, "Presiding Chakreshvari": pres, "Yogini class": yog, "Mudra": mud, "Deities": dei,
         "Navavarana order": "Worship proceeds from the outermost avarana inward (srishti-krama is used by some for the inward-to-outward order of creation)."},
        aliases=[f"{name} Chakra", f"Avarana {n}"], tags=["sri-chakra", "navavarana", "avarana"], related=["sri-yantra", "navavarana-puja", "srividya"],
        sources=["brooks-1990", "bhaskararaya-lsn", "khanna-1979"], confidence="established" if n != 8 else "variant",
        notes="Names of the presiding goddesses and yoginis follow the Nityashodashikarnava/ Kaula tradition; Samaya and Kerala lineages vary in minor details."))

ENTRIES = _AV + [
    E("yantra-definition", "Yantra (the machine/instrument of a deity)",
      "A yantra is a geometric diagram, drawn or engraved, that functions as the abode (and body) of a deity or mantra: points, lines, triangles, circles and lotus petals within a square enclosure; it is consecrated (prana-pratishtha) and worshipped in the home or temple.",
      {"Etymology": "From 'yam' (to restrain) + 'tra' (instrument): 'that which holds the mind/deity'.", "Elements": "Bindu (point), trikona (triangle), vritta (circle), padma (lotus), bhupura (square with gates).",
       "Relationship to mantra": "The mantra is the deity's sound-body; the yantra is its geometric body; the murti its figured body.",
       "Materials": "Copper, silver, gold, bhojapatra (birch-bark), paper with ashtagandha ink, stone, crystal; relief (prastara) forms such as Meru.",
       "Kinds": "Rekha (line) yantra, Prastara (relief; e.g., Meru, Kurma, Kailasa), Bhu-prastara (flat).",
       "Study": "Khanna, Yantra (1979); Buhnemann, Mandalas and Yantras in the Hindu Traditions (2003)."},
      aliases=["yantra", "tantric diagram", "yantra meaning"], tags=["yantra"], related=["sri-yantra", "mandala-buddhist", "yantra-prastara-forms"], sources=["khanna-1979", "buhnemann-2003"]),

    E("sri-yantra", "Sri Yantra / Sri Chakra",
      "The principal yantra of Srividya: nine interlocking triangles (four pointing up, five pointing down) surrounding a central bindu, forming 43 triangles, enclosed by two lotus circles (8 and 16 petals) and a three-lined square (bhupura); it represents the cosmos, the body and the Goddess Lalita Tripurasundari.",
      {"Geometry": "9 interlocking triangles (4 upward = Shiva; 5 downward = Shakti) → 43 small triangles; 8-petal and 16-petal lotuses; three concentric circles; bhupura with 4 gates.",
       "Nine enclosures (avaranas) from outside": ["1 Trailokyamohana (bhupura)", "2 Sarvashaparipuraka (16 petals)", "3 Sarvasamkshobhana (8 petals)", "4 Sarvasaubhagyadayaka (14 triangles)", "5 Sarvarthasadhaka (outer 10 triangles)",
                                                      "6 Sarvarakshakara (inner 10 triangles)", "7 Sarvarogahara (8 triangles)", "8 Sarvasiddhiprada (central triangle)", "9 Sarvanandamaya (bindu)"],
       "Triangle counts": "14 + 10 + 10 + 8 + 1 = 43 triangles.",
       "Symbolism": "Union of Shiva (upward) and Shakti (downward); microcosm-macrocosm; also an image of the Goddess's body; the bindu = Lalita.",
       "Interpretation": "Outward (srishti) from bindu to bhupura = creation; inward (samhara) = dissolution; the inner journey = spiritual path.",
       "Forms": "Bhu-prastara (flat), Kurma-prastara (turtle-backed), Meru-prastara (pyramid), Kailasa-prastara (more complex relief).",
       "Worship": "Sri Chakra puja (navavarana puja), Lalita Sahasranama archana, the Khadgamala, Panchadashi/ Shodashi japa; specifics only under initiation.",
       "Stories": "Traditional attribution of Sri Chakra installation to Adi Shankara at Kanchi/ Sringeri is traditional, not historically verified."},
      aliases=["Shri Yantra", "Sri Chakra", "Shri Chakra", "Navayoni Chakra", "Nine triangles yantra"], tags=["yantra", "srividya"], related=["srividya", "navavarana-puja", "sri-yantra-avarana-1", "sri-yantra-avarana-9", "shodashi-mahavidya", "kamakala"],
      sources=["brooks-1990", "khanna-1979", "buhnemann-2003", "bhaskararaya-lsn"]),

    E("yantra-prastara-forms", "Yantra forms: Bhu, Kurma, Meru, Kailasa prastara",
      "Three-dimensional yantras (prastara = 'relief') are named by shape: Bhu-prastara (flat), Kurma-prastara (tortoise-back), Meru-prastara (stepped pyramid), Kailasa-prastara (terraced Kailasa); the Meru form is the best-known form of the Sri Chakra.",
      {"Meru": "Pyramid with terraces; the bindu at the summit; symbolises Mount Meru as the axis of the world.", "Kurma": "Domed form symbolising the tortoise supporting the world.", "Use": "Home worship and temple installations in Srividya."},
      aliases=["Meru Prastara", "Kurma Prastara", "Kailasa Prastara", "Bhu Prastara"], tags=["yantra"], related=["sri-yantra", "yantra-definition"], sources=["buhnemann-2003", "khanna-1979"], confidence="variant"),

    E("ganapati-yantra", "Ganapati Yantra", "A yantra of Ganapati, often with a bindu, eight-petalled lotus and the bija 'gaṃ' inscribed; used with the mool mantra for removal of obstacles.", {"Elements": "Central bindu with 'gaṃ'; triangle; eight petals with names of Ganapati; bhupura."}, aliases=["Ganesha Yantra"], tags=["yantra", "ganapati"], related=["ganapati", "gam-bija"], sources=["buhnemann-2003"], confidence="variant"),

    E("kali-yantra", "Kali Yantra", "A yantra of Dakshinakali with a downward-pointing triangle(s), a multi-petalled lotus and 'krīṃ'; uses include Kali Puja.", {"Elements": "Central bindu with krīṃ, triangle, eight-petalled lotus, circles, bhupura; inner triangle with Kali's bijas."}, tags=["yantra", "kali"], related=["kali-mahavidya", "krim-bija"], sources=["buhnemann-2003"], confidence="variant"),

    E("mrityunjaya-yantra", "Mahamrityunjaya Yantra", "A yantra for Tryambaka/Mrityunjaya Shiva, often with 'oṃ juṃ saḥ', used with the Mahamrityunjaya mantra for health and protection.", {"Elements": "Central bindu; eight-petalled lotus; inscribed mantra."}, tags=["yantra", "shiva", "healing"], related=["mahamrityunjaya-mantra"], sources=["buhnemann-2003"], confidence="variant"),

    E("navagraha-yantra", "Navagraha Yantra (planetary magic squares)", "A set of number-grid yantras, one per planet, used in Jyotisha remedial practice; Indian navagraha yantras commonly use 3x3 grids whose rows, columns and diagonals sum to a constant specific to each planet.", {"Note": "The constants and arrangements differ between almanacs and regional traditions; Western planetary 'magic squares' (3x3 to 9x9) are a separate, parallel system."}, aliases=["Planetary yantras", "Graha yantras"], tags=["yantra", "jyotisha", "graha"], related=["navagraha-mantras"], sources=["buhnemann-2003"], confidence="uncertain", notes="Constants and layouts differ among sources; treat any specific grid as one tradition's version."),

    E("vastu-purusha-mandala", "Vastu Purusha Mandala", "The square mandala of 64 or 81 cells (Manduka, Paramasayika) used in temple and house design, with the Vastu Purusha lying within and 45 deities placed on the grid; derived from Agamic and Vastu Shastra.", {"Variants": "64-pada (Manduka), 81-pada (Paramasayika), 1-pada to 1024-pada.", "Brahmasthana": "Central 9 squares (in the 81-grid) occupied by Brahma."}, aliases=["Vastu Mandala"], tags=["mandala", "architecture"], related=["yantra-definition"], sources=["buhnemann-2003"], confidence="established"),

    E("mandala-buddhist", "Buddhist mandala (kyil khor)",
      "A mandala is a sacred circle-and-square palace of a deity, used in Vajrayana for initiation and sadhana; Tibetan 'kyil khor' means 'centre and surround'; it contains the deity's celestial mansion with gates, a lotus seat and retinue.",
      {"Structure": "Outer ring of fire (wisdom), vajra fence, ring of lotus petals, charnel grounds (in Mother Tantras), palace with four gates, inner lotus; the central deity with retinue.", "Types": "Painted, sand (dul-tson), visualised, body-mandala, offering-mandala (mandala offering practice).",
       "Famous": "Kalachakra (722 deities), Chakrasamvara (62), Hevajra (9 or 15), Guhyasamaja (32), Vajradhatu and Garbhadhatu (Shingon), Medicine Buddha."},
      aliases=["kyil khor", "mandala", "sand mandala"], tags=["mandala", "buddhist"], related=["two-mandalas", "kalachakra-tantra", "chakrasamvara-tantra", "hevajra-tantra"], sources=["davidson-2002", "snellgrove-1987"]),

    E("two-mandalas", "The Two Mandalas of Shingon (Taizokai and Kongokai)",
      "Shingon's central paired mandalas: the Womb Realm (Taizokai/Garbhadhatu), based on the Mahavairocana Sutra and showing compassion and the world's growth, and the Diamond Realm (Kongokai/Vajradhatu), based on the Vajrasekhara Sutra and showing wisdom; the two are unified in practice.",
      {"Taizokai (Womb)": "Eight-petalled lotus at the centre; 414 deities (traditional counts vary); symbolises compassion (karuna), object/world, principle (ri).", "Kongokai (Diamond)": "Nine assemblies (kue) with 1,461 deities (traditional counts vary); symbolises wisdom (chi).", "Practice": "Kegon-like 'two-in-one' (ryobu) integration; Kukai brought them from China (806)."},
      aliases=["Ryokai Mandara", "Taizokai", "Kongokai", "Womb Mandala", "Diamond Mandala"], tags=["mandala", "japan", "shingon"], related=["shingon", "mahavairocana-sutra", "vajrasekhara-sutra", "mandala-buddhist"], sources=["abe-1999", "orzech-2011"], confidence="variant"),

    E("siddham-script", "Siddham (Bonji) script and seed-syllable meditation",
      "A form of Indic script (Siddhaṃ) used in East Asia to write Sanskrit mantras and seed syllables; in Shingon the Siddham letters (bonji) are objects of contemplation, e.g. the Ajikan ('A-syllable contemplation').",
      {"Practice": "Ajikan: meditating on the syllable 'A' (the first letter, symbol of the unborn) on a moon disc (gachirin).", "Importance": "Preserved Sanskrit mantric sounds in East Asia."},
      aliases=["Bonji", "Siddham", "Ajikan"], tags=["japan", "script"], related=["shingon", "matrika"], sources=["abe-1999"]),
]
