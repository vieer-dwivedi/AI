"""Bijaksharas (seed syllables) and mantra-terminals (namah, svaha, vashat, vausat, hum, phat)."""
from .base import make

_E = make("bija")


def B(id, syl, title, summary, composition=None, deity=None, tradition=None, associations=None, usage=None, source=None, aliases=(), related=(), sources=(), confidence="traditional", notes=None, kind="bija", extra=None):
    facts = {"Syllable (IAST)": syl}
    if composition:
        facts["Composition (traditional analysis)"] = composition
    if deity:
        facts["Deity / force"] = deity
    if tradition:
        facts["Tradition"] = tradition
    if associations:
        facts["Associations"] = associations
    if usage:
        facts["Usage"] = usage
    if source:
        facts["Textual source"] = source
    if extra:
        facts.update(extra)
    d = _E(id, title, summary, facts, aliases=aliases, tags=("bija", kind), related=related, sources=sources, confidence=confidence, notes=notes)
    d["syllable"] = syl
    return d


COMMON_NOTE = ("Bija 'meanings' are traditional analyses (each letter read as a Shakti or deity) and are not linguistic translations; "
               "different texts give different decompositions.")

ENTRIES = [
    B("pranava-om", "oṃ", "Om (Pranava, Omkara)",
      "The primordial syllable of Vedic and Tantric traditions, called Pranava ('that which resounds'), Omkara and Shabdabrahman; it opens and often closes mantras and is the root of all mantras.",
      "A + U + M + bindu/nada (ardhamatra): a-u-m = waking, dream, deep sleep (Mandukya Upanishad); the silence after = turiya; tantric: Brahma-Vishnu-Shiva, three gunas, three worlds, three Vedas.",
      "Brahman / Shiva / Shabdabrahman", "Pan-Indian (Vedic, Upanishadic, Tantric, Buddhist, Jain, Sikh)",
      {"Chakra": "Ajna (two-petalled lotus); in some systems Sahasrara", "Element": "Beyond elements (Akasha in some schemes)", "Sources": "Mandukya Upanishad (12 verses), Taittiriya Upanishad, Yoga Sutra 1.27-28 ('tasya vacakah pranavah')"},
      "Prefix to most Vedic and tantric mantras; chanted alone in Pranava japa; not given in the Panchakshara 'Namah Shivaya' without Om in some traditions (stri/shudra restrictions in orthodox texts, rejected by modern lineages).",
      "Mandukya Upanishad; Yoga Sutra 1.27", aliases=["Om", "Aum", "Omkara", "Pranava", "Udgitha"], related=["pranava-practice-notes", "mantra-definition", "nada-bindu-kala", "shabdabrahman"],
      sources=["padoux-1990", "woodroffe-garland"], confidence="established", notes=COMMON_NOTE),

    B("hrim-bija", "hrīṃ", "Hrīṃ (Māyā-bīja, Bhuvaneśvarī-bīja)",
      "The seed of the Great Goddess as Maya, Bhuvaneshvari and Shakti; considered the essence of all Shakta mantras and the 'bija of the heart' of Tripura Sundari.",
      "ha = Shiva; ra = Prakriti (Shakti, fire); ī = Mahamaya; nada = Vishvamata (Mother of the universe); bindu = remover of sorrow (duhkha-hara).",
      "Bhuvaneshvari / Mahamaya / Shakti", "Shakta; Srividya; Bengal Tantra",
      {"Element": "Fire/ether (variant)", "Chakra": "Anahata/Ajna (varies)", "Colour": "Red (variant)"},
      "Appears in the Panchadashi (hrīṃ closes each of its three kutas), Tara, Chinnamasta, Bhuvaneshvari and Durga mantras; also the root of Hrimkara-Tantra.",
      "Prapanchasara, Sharada Tilaka, Mantra Mahodadhi", aliases=["Maya Bija", "Hreem", "Hrim", "Bhuvaneshvari bija", "Shakti bija"], related=["bhuvaneshvari-mahavidya", "panchadashi-mantra", "navarna-mantra"], sources=["woodroffe-garland", "mantra-mahodadhi"], notes=COMMON_NOTE),

    B("shrim-bija", "śrīṃ", "Śrīṃ (Lakṣmī-bīja)",
      "The seed of Lakshmi/Mahalakshmi and of prosperity, beauty and auspiciousness ('Shri' = splendour); used in Kamala, Annapurna, Lalita and Kubera mantras.",
      "śa = Mahalakshmi; ra = wealth (dhana); ī = contentment (tushti); nada = Mother of the universe; bindu = remover of sorrow.",
      "Lakshmi / Kamala", "Vaishnava, Shakta, Srividya",
      {"Element": "Water (variant)", "Colour": "Gold/pink"}, "Shrim ends the Shodashi mantra (16th syllable); used with hrim and klim in the 'Shri-Hrim-Klim' triad.",
      "Shri Sukta tradition; Mantra Mahodadhi", aliases=["Shreem", "Lakshmi Bija", "Shri Bija"], related=["lakshmi-goddess", "kamala-mahavidya", "shodashi-mantra"], sources=["woodroffe-garland", "mantra-mahodadhi"], notes=COMMON_NOTE),

    B("klim-bija", "klīṃ", "Klīṃ (Kāma-bīja, Krishna/Kama bija)",
      "The seed of desire, attraction and magnetic power (Kama); the 'Kamabija' of Krishna's Gopala mantra, Kali tradition and Tripura Sundari's Bala mantra.",
      "ka = Kamadeva/Krishna; la = Indra; ī = contentment (tushti); nada-bindu = giver of happiness and remover of sorrow.",
      "Kama / Krishna / Kali (variant)", "Vaishnava (Gopala), Shakta",
      {"Element": "Fire (variant)", "Colour": "Red"}, "Opens Gopala mantra: klīṃ kṛṣṇāya govindāya gopījanavallabhāya svāhā; middle bija of Bala (aiṃ klīṃ sauḥ).", "Gopala Tapani Upanishad; Mantra Mahodadhi",
      aliases=["Kleem", "Kama Bija", "Krishna Bija"], related=["gopala-mantra", "bala-tripura-mantra"], sources=["woodroffe-garland", "mantra-mahodadhi"], notes=COMMON_NOTE),

    B("krim-bija", "krīṃ", "Krīṃ (Kālī-bīja)",
      "The seed of Kali, the root of Kali mantras (Dakshina Kali, Smashana Kali, Guhya Kali); the 'Kalikula' standard.",
      "ka = Kali; ra = Brahma; ī = Mahamaya; nada = Mother of the universe; bindu = remover of sorrow.",
      "Kali", "Kali-kula, Bengal Shakta, Kashmir Krama",
      {"Element": "Fire (variant)", "Colour": "Black/dark-blue"}, "Used 3× or 6× in Dakshinakali mantras (krīṃ krīṃ krīṃ).", "Kalikulakramarcana, Tantrasara", aliases=["Kreem", "Kali Bija"], related=["kali-mahavidya", "dakshinakali-mantra"], sources=["woodroffe-garland", "kinsley-1997"], notes=COMMON_NOTE),

    B("aim-bija", "aiṃ", "Aiṃ (Vāgbhava-bīja, Sarasvatī-bīja)",
      "The seed of speech, knowledge and Sarasvati ('Vagbhava'), the first bija of the Tripura Bala mantra and of Chamunda's Navarna.",
      "a + i (Shiva + Shakti) + bindu: 'union of Shiva and Shakti forming Vak'; Vagbhava = 'source of speech'.",
      "Sarasvati / Vak / Mahasarasvati", "Shakta, Srividya, Sarasvata",
      {"Element": "Akasha (variant)", "Colour": "White"}, "Used for study, speech and creative power; first kuta of the Panchadashi is the Vagbhava (ka-e-ī-la-hrīṃ).", "Prapanchasara; Mantra Mahodadhi",
      aliases=["Aim", "Aing", "Vagbhava Bija", "Sarasvati Bija"], related=["sarasvati-goddess", "bala-tripura-mantra", "navarna-mantra", "panchadashi-mantra"], sources=["woodroffe-garland", "padoux-1990"], notes=COMMON_NOTE),

    B("hum-bija", "hūṃ", "Hūṃ (Kavaca-bīja, Bhairava/Rudra bija)",
      "A fierce seed used as armour (kavaca) and anger/protection bija; also the Buddhist bija of Akshobhya and wrathful deities; part of the 'Phat' astra family.",
      "ha = Shiva; ū = Bhairava; nada = Para; bindu = remover of sorrow (traditional analysis).",
      "Bhairava / Rudra / Akshobhya (Buddhist)", "Shaiva, Shakta, Vajrayana",
      {"Element": "Fire/air (variant)", "Nyasa": "Kavacha (armour) limb in shadanga nyasa"},
      "Kavacha-nyasa; in Buddhist mantras: oṃ maṇi padme hūṃ; Vajrasattva; 'hūṃ' as the wrathful seed.", "Mantra Mahodadhi; Vajrayana sadhanas",
      aliases=["Hum", "Hoom", "Hung", "Kavacha bija"], related=["shadanga-nyasa", "phat-terminal", "om-mani-padme-hum"], sources=["woodroffe-garland", "padoux-2011"], notes=COMMON_NOTE),

    B("dum-bija", "dūṃ", "Dūṃ (Durgā-bīja)",
      "The seed of Durga as protectress: 'da' for Durga with long ū for protection and bindu for the Mother's grace.",
      "da = Durga; ū = protection (rakshana); bindu = Mahamaya (traditional).",
      "Durga", "Shakta", {"Colour": "Red/Gold (variant)"}, "Durga mantra: oṃ dūṃ durgāyai namaḥ; Durga Saptashati japa.", "Mantra Mahodadhi; Devi Mahatmya traditions",
      aliases=["Doom", "Dum", "Durga Bija"], related=["durga", "navarna-mantra"], sources=["woodroffe-garland"], notes=COMMON_NOTE),

    B("gam-bija", "gaṃ", "Gaṃ (Gaṇapati-bīja)",
      "The seed of Ganapati; 'Gam Ganapataye Namah' is his fundamental mantra; also associated with the Muladhara chakra by some modern authors.",
      "ga = Ganesha; anusvara = removal of obstacles (traditional).",
      "Ganapati", "Ganapatya, Shaiva, Shakta", {"Chakra": "Muladhara (modern association)", "Colour": "Red"}, "oṃ gaṃ gaṇapataye namaḥ; Ganapati's Shadakshara mantra: 'vakratuṇḍāya hūṃ' (Mudgala).", "Ganapati Atharvashirsha: 'gakāraḥ pūrvarūpam'",
      aliases=["Gam", "Gang", "Ganapati Bija"], related=["ganapati", "glaum-bija"], sources=["mantra-mahodadhi"], notes=COMMON_NOTE),

    B("glaum-bija", "glauṃ", "Glauṃ (Gaṇeśa-bīja variant)",
      "A powerful variant seed of Ganapati used in Tantric Ganesha mantras: Glaum Gam Ganapataye Namah.",
      "g + l + au + bindu: ga (Ganesha), la (earth-like stability), au (power) and bindu.", "Ganapati / Maha Ganapati", "Tantric Ganapatya",
      None, "Tantric Ganapati rites, Maha Ganapati mantras.", "Ganapati Tantra; Mantra Mahodadhi", aliases=["Glaum", "Glaum bija"], related=["gam-bija", "ganapati"], sources=["mantra-mahodadhi"], notes=COMMON_NOTE),

    B("strim-bija", "strīṃ", "Strīṃ (Tārā-bīja)",
      "The seed of Tara (as Ugra Tara/Nila Sarasvati); in some Tantras it refers to the feminine principle ('stri') and in Buddhist context 'Tāṃ' is Tara's bija.",
      "sa + ta + ra + ī + bindu (traditional: Tara's power to 'carry across'.)", "Tara", "Shakta (Tara cult), Buddhist (parallel)",
      None, "Tara mantra: oṃ hrīṃ strīṃ hūṃ phaṭ.", "Nila Tantra; Todala Tantra", aliases=["Streem", "Strim", "Tara bija"], related=["tara-mahavidya", "tara-mantra"], sources=["kinsley-1997"], notes=COMMON_NOTE),

    B("hlim-bija", "hlīṃ", "Hlīṃ (Bagalāmukhī-bīja)",
      "The seed of Bagalamukhi, associated with stambhana (stilling) and the power of speech-control; read inwardly, the stilling of the mind.",
      "ha + la + ī + bindu (traditional).", "Bagalamukhi", "Shakta", None, "Bagalamukhi mantra; recited with yellow articles and discipline.", "Mantra Mahodadhi; Bagalamukhi Tantra",
      aliases=["Hleem", "Hlim"], related=["bagalamukhi-mahavidya"], sources=["kinsley-1997"], notes=COMMON_NOTE),

    B("dhum-bija", "dhūṃ", "Dhūṃ (Dhūmāvatī-bīja)", "Seed of Dhumavati, the smoke-goddess of dissolution.", None, "Dhumavati", "Shakta", None, "Dhumavati mantra.", "Dhumavati Tantra", aliases=["Dhoom", "Dhum"], related=["dhumavati-mahavidya"], sources=["kinsley-1997"], notes=COMMON_NOTE),

    B("kshraum-bija", "kṣrauṃ", "Kṣrauṃ (Narasiṃha-bīja)",
      "The seed of Narasimha; fierce, protective, and associated with the lion-form of Vishnu; used in Narasimha mantra sets.",
      "kṣ + r + au + bindu: a conjunct of fierce consonants with 'au'.", "Narasimha", "Vaishnava Tantra", None, "Narasimha mantras and nyasa (shadanga).", "Narasimha Purana; Mantra Mahodadhi",
      aliases=["Kshraum", "Ksraum"], related=["narasimha"], sources=["mantra-mahodadhi"], notes=COMMON_NOTE),

    B("hraum-bija", "hrauṃ", "Hrauṃ (Śiva-bīja)",
      "A seed of Shiva in Tantra; appears in the Tantric Mrityunjaya mantra (oṃ hrauṃ jūṃ saḥ) and as the third bija in Tripura Bhairavi's mantra.",
      "ha + ra + au + bindu (Shiva with rajas-fire).", "Shiva / Mrityunjaya", "Shaiva, Shakta", None, "Mrityunjaya (tantric); Bhairavi.", "Netra Tantra; Mantra Mahodadhi",
      aliases=["Hraum", "Hroum", "Shiva bija"], related=["mahamrityunjaya-shiva", "bhairavi-mahavidya"], sources=["mantra-mahodadhi"], notes=COMMON_NOTE),

    B("haum-bija", "hauṃ", "Hauṃ (Śiva/Hanumān bīja)",
      "A seed associated with Shiva (also Hanuman in the Hanuman mantra 'oṃ hauṃ hanumate namaḥ').", None, "Shiva / Hanuman", "Shaiva, Vaishnava", None, "Hanuman and Shiva rites.", "Mantra Mahodadhi",
      aliases=["Haum", "Haum bija"], related=["hanuman"], sources=["mantra-mahodadhi"], notes=COMMON_NOTE),

    B("sauh-bija", "sauḥ", "Sauḥ (Parā-bīja)",
      "The Para (supreme) seed in Trika and Srividya: 'sauḥ' is the bija of Parabhattarika, the bija of Para Vak, and the third bija of the Bala mantra (aiṃ klīṃ sauḥ).",
      "sa + au + visarga: expresses the descent of Shiva-consciousness (visarga = emission).", "Para / Parabhattarika / Bala", "Trika, Srividya",
      {"Meaning (Trika)": "'Visarga' as the energy of emission from the subject (aham) into the world."}, "Used in Tripura Bala, Trika mantras and 'Sauh' as Parama-bija.", "Paratrimshika Vivarana; Tripura tantras",
      aliases=["Sauh", "Sau", "Para Bija", "Parabija"], related=["bala-tripura-mantra", "paratrimshika"], sources=["singh-paratrimshika", "padoux-1990"], notes=COMMON_NOTE),

    B("hsauh-bija", "hsauḥ", "Hsauḥ (Sadāśiva-bīja)", "In Shaiva Siddhanta and some Tantras, hsauḥ is the seed of Sadashiva; it forms part of Shaiva ritual formulae.", None, "Sadashiva", "Shaiva Siddhanta", None, "Used in Shaiva temple ritual.", None,
      aliases=["Hsauh", "Hsau"], related=["shiva-panchavaktra"], sources=["sanderson-1988"], notes=COMMON_NOTE, confidence="variant"),

    B("lam-bija", "laṃ", "Laṃ (Pṛthvī-bīja)", "Seed of earth (prithvi) in the six-chakra system, placed in the Muladhara lotus within a yellow square.",
      "la = earth; bindu = Indra? (Indra on Airavata at Muladhara in Shatchakra Nirupana).", "Indra/Earth; Brahma in Muladhara", "Kundalini Yoga / Shakta",
      {"Chakra": "Muladhara (4-petalled)", "Element": "Earth", "Colour": "Yellow", "Shape": "Square (bhupura)"}, "Chakra-bija meditation at the root; also the Shiva-tradition Panchabhuta seed.", "Shatchakranirupana",
      aliases=["Lam"], related=["muladhara-chakra", "five-element-bijas"], sources=["woodroffe-serpent"], notes=COMMON_NOTE),

    B("vam-bija", "vaṃ", "Vaṃ (Varuṇa/Āpas-bīja)", "Seed of water in Svadhisthana (six-petalled lotus), in a white crescent.", "va = water; Varuna-bija.", "Varuna / Vishnu", "Kundalini Yoga",
      {"Chakra": "Svadhisthana (6-petalled)", "Element": "Water", "Colour": "White", "Shape": "Crescent"}, "Chakra meditation.", "Shatchakranirupana", aliases=["Vam"], related=["svadhisthana-chakra", "five-element-bijas"], sources=["woodroffe-serpent"], notes=COMMON_NOTE),

    B("ram-bija", "raṃ", "Raṃ (Agni-bīja)", "Seed of fire in Manipura (ten-petalled lotus), within a red triangle.", "ra = fire (Agni).", "Agni / Rudra", "Kundalini Yoga",
      {"Chakra": "Manipura (10-petalled)", "Element": "Fire", "Colour": "Red", "Shape": "Triangle"}, "Chakra meditation; Agni mantras.", "Shatchakranirupana", aliases=["Ram"], related=["manipura-chakra", "five-element-bijas"], sources=["woodroffe-serpent"], notes=COMMON_NOTE),

    B("yam-bija", "yaṃ", "Yaṃ (Vāyu-bīja)", "Seed of air in Anahata (twelve-petalled lotus), within a smoky-grey hexagon.", "ya = air (Vayu).", "Vayu / Ishvara", "Kundalini Yoga",
      {"Chakra": "Anahata (12-petalled)", "Element": "Air", "Colour": "Smoke-grey / green", "Shape": "Hexagram"}, "Chakra meditation.", "Shatchakranirupana", aliases=["Yam"], related=["anahata-chakra", "five-element-bijas"], sources=["woodroffe-serpent"], notes=COMMON_NOTE),

    B("ham-bija", "haṃ", "Haṃ (Ākāśa-bīja)", "Seed of space/ether in Vishuddha (sixteen-petalled lotus), within a white circle.", "ha = space (akasha); also Shiva's initial.", "Sadashiva / Ardhanarishvara", "Kundalini Yoga",
      {"Chakra": "Vishuddha (16-petalled)", "Element": "Ether", "Colour": "White / blue", "Shape": "Circle"}, "Chakra meditation; 'Ham' is also half of 'Hamsa' (breath-mantra).", "Shatchakranirupana", aliases=["Ham"], related=["vishuddha-chakra", "five-element-bijas", "soham-hamsa"], sources=["woodroffe-serpent"], notes=COMMON_NOTE),

    B("five-element-bijas", "laṃ vaṃ raṃ yaṃ haṃ", "The five element bijas (Pancha-bhuta bijas)",
      "Lam (earth), Vam (water), Ram (fire), Yam (air) and Ham (ether) are the seed syllables of the five elements associated with the five lower chakras; they are the basis of Bhuta-shuddhi (purification of the elements) in worship.",
      "Each consonant ('la, va, ra, ya, ha') is the sound-form of its element; they are the last five letters of the semi-vowels and the aspirate (la-va-ra-ya-ha).", "Pancha-mahabhuta", "Shakta, Shaiva, Kundalini Yoga",
      {"Mapping": {"Lam": "Earth (Muladhara)", "Vam": "Water (Svadhisthana)", "Ram": "Fire (Manipura)", "Yam": "Air (Anahata)", "Ham": "Ether (Vishuddha)"}}, "Bhuta-shuddhi: dissolve each element into the next higher one; also Pancha-bhuta-dhyana.", "Shatchakranirupana; Sharada Tilaka", aliases=["Bhuta bijas", "Elemental seed syllables", "Lam Vam Ram Yam Ham"],
      related=["lam-bija", "vam-bija", "ram-bija", "yam-bija", "ham-bija", "bhuta-shuddhi"], sources=["woodroffe-serpent", "sharada-tilaka"], notes=COMMON_NOTE),

    B("hrih-bija", "hrīḥ", "Hrīḥ (Buddhist bīja of Amitabha/Avalokiteshvara)", "A Buddhist seed syllable (Hrih) of Amitabha and Avalokiteshvara (the heart-seed of Chenrezig); the form with visarga (hrīḥ) is the Buddhist counterpart of the Hindu hrīṃ.",
      None, "Avalokiteshvara / Amitabha", "Vajrayana", None, "Visualisation seed in Chenrezig and Amitabha sadhanas.", None, aliases=["Hri", "Hrih"], related=["avalokiteshvara", "hrim-bija"], sources=["snellgrove-1987"], notes=COMMON_NOTE, confidence="variant"),

    B("tam-bija", "tāṃ", "Tāṃ (Buddhist Tārā bīja)", "The seed of Green Tara in Vajrayana sadhanas, visualised at the heart; the Hindu Tara bija is Strīṃ.", None, "Tara (Buddhist)", "Vajrayana", None, "Green Tara sadhana visualisation.", None, aliases=["Tam", "Tam bija"], related=["tara-buddhist", "strim-bija"], sources=["snellgrove-1987"], notes=COMMON_NOTE, confidence="variant"),

    B("dhih-bija", "dhīḥ", "Dhīḥ (Mañjuśrī bīja)", "The seed of Manjushri, the wisdom Bodhisattva ('dhī' = intellect); the final syllable of his mantra Om A Ra Pa Ca Na Dhih.", None, "Manjushri", "Vajrayana", None, "Manjushri sadhana.", None, aliases=["Dhih", "Dhi"], related=["manjushri"], sources=["davidson-2002"], notes=COMMON_NOTE, confidence="variant"),

    B("jum-sah-bija", "juṃ saḥ", "Jūṃ Saḥ (Mṛtyuñjaya bījas)", "The Tantric bija pair of the Mrityunjaya mantra: oṃ hrauṃ jūṃ saḥ ('Juṃ' for the conquest over death, 'Saḥ' as amrita/ breath of life).", None, "Mrityunjaya Shiva", "Shaiva Tantra", None, "Tantric Mrityunjaya mantra: oṃ hrauṃ jūṃ saḥ oṃ bhūr bhuvaḥ svaḥ ... (long form).", "Netra Tantra", aliases=["Jum Sah", "Joom Sah"], related=["mahamrityunjaya-shiva", "hraum-bija"], sources=["sanderson-2009"], notes=COMMON_NOTE),

    B("ksham-bija", "kṣaṃ", "Kṣaṃ (Kṣetrapāla / Pratyaṅgirā bīja)", "A seed associated with Kshetrapala (field guardian), Pratyangira and Nrsimha-related protective mantras; 'ksha' is the last letter of the matrika.", None, "Kshetrapala / Pratyangira", "Shaiva, Shakta", None, "Protective mantras; matrika's last letter.", None,
      aliases=["Ksham", "Ksh"], related=["pratyangira", "matrika"], sources=["goudriaan-gupta-1981"], notes=COMMON_NOTE, confidence="variant"),

    # terminals
    B("namah-terminal", "namaḥ", "Namaḥ (salutation terminal)",
      "The salutation 'namaḥ' ('obeisance') ends most mantras of male and neuter deities and is the 'hridaya' (heart) limb in the shadanga nyasa; in Mantra Shastra it is a 'neuter' terminal.",
      "na = no, mama (mine) = 'not mine': renunciation; ma = mine → 'na-ma' = 'not mine' (traditional etymology).", None, "Pan-Indian", {"Gender (Woodroffe)": "Neuter (napumsaka)", "Nyasa limb": "Hridaya (heart)"},
      "Ends mantras of Shiva, Vishnu, Ganesha, Surya and others (Om Namah Shivaya).", "Tantrabhidhana (cited by Woodroffe)", aliases=["Namah", "Namo", "Namaha"], related=["mantra-gender-endings", "shadanga-nyasa"], sources=["woodroffe-garland"], kind="terminal", notes="Whether namah counts as an akshara in purascharana counting varies by school; see japa_calculator."),

    B("svaha-terminal", "svāhā", "Svāhā (offering terminal)",
      "The exclamation of oblation ('svāhā') used when offering into the fire (homa); it ends mantras of goddesses and fire offerings; in nyasa, it is the 'shiras' (head) limb; the goddess Svaha is Agni's consort.",
      "su + ā + ha: 'well-offered'; the sacred offering formula in Vedic yajna.", None, "Vedic / Tantric", {"Gender (Woodroffe)": "Feminine", "Nyasa limb": "Shiras (head)"},
      "Used at the end of Vedic oblation mantras and many goddess mantras (e.g. Dakshina Kali).", "Vedic Samhitas; Tantrabhidhana", aliases=["Svaha", "Swaha"], related=["mantra-gender-endings", "shadanga-nyasa", "homa"], sources=["woodroffe-garland"], kind="terminal", confidence="established"),

    B("vashat-terminal", "vaṣaṭ", "Vaṣaṭ / Vauṣaṭ (invocatory terminals)",
      "Vashat (vaṣaṭ) is the oblation-exclamation of the Hotr priest in Vedic sacrifice; 'vauṣaṭ' is its variant; in nyasa they correspond to the shikha (topknot) and netra (eyes) limbs respectively.",
      None, None, "Vedic / Tantric", {"Gender": "Feminine (as 'vauṣaṭ', per Woodroffe's rule)", "Nyasa limbs": "Vashat = shikha; Vaushat = netra"}, "Used in mantra terminals and shadanga nyasa.", "Brahmana texts; Shadanga nyasa", aliases=["Vashat", "Vausat", "Vaushat"],
      related=["shadanga-nyasa", "mantra-gender-endings"], sources=["woodroffe-garland"], kind="terminal", confidence="variant"),

    B("phat-terminal", "phaṭ", "Phaṭ (astra terminal)",
      "'Phat' is the 'weapon' (astra) syllable: it repels harm and is used as the 'astra' limb in shadanga nyasa; in Mantra Shastra it is masculine and often paired with hum (hūṃ phaṭ).",
      "'Phat' evokes the sound of a splitting, cutting action.", None, "Tantric", {"Gender (Woodroffe)": "Masculine", "Nyasa limb": "Astra (weapon)"}, "Used in Tara, Chinnamasta, Matangi mantras and in protective nyasa (astra mantra).", "Mantra Mahodadhi; Sharada Tilaka",
      aliases=["Phat", "Phut"], related=["shadanga-nyasa", "hum-bija", "mantra-gender-endings"], sources=["woodroffe-garland"], kind="terminal", confidence="established"),
]
