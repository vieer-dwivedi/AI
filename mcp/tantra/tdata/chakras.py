"""Subtle body: chakras (Shatchakranirupana scheme and others), nadis, granthis, vayus, kundalini."""
from .base import make

E = make("chakra")

# name, id, location, petals, letters, bija, element, shape/colour, deity, shakti, animal, notes
SHAT = [
    ("Mūlādhāra", "muladhara-chakra", "Base of the spine / perineum", 4, "vaṃ śaṃ ṣaṃ saṃ", "laṃ", "Earth (pṛthvī)", "Yellow square (bhupura) with a downward triangle",
     "Brahma (Ganesha in some systems)", "Dakini", "Elephant Airavata carrying the bija; Svayambhu linga with Kundalini coiled 3½ times around it",
     "Seat of the dormant Kundalini; four petals of deep crimson; ties to smell and the sense organs of the feet."),
    ("Svādhiṣṭhāna", "svadhisthana-chakra", "Base of the genitals (lower abdomen / sacral region)", 6, "baṃ bhaṃ maṃ yaṃ raṃ laṃ", "vaṃ", "Water (apas)", "White crescent moon within a white lotus",
     "Vishnu (Varuna)", "Rakini", "Makara (crocodile) carrying the bija", "Associated with taste; its sphere is 'Svadhisthana' ('own abode')."),
    ("Maṇipūra", "manipura-chakra", "Navel region / solar plexus", 10, "ḍaṃ ḍhaṃ ṇaṃ taṃ thaṃ daṃ dhaṃ naṃ paṃ phaṃ", "raṃ", "Fire (agni)", "Red (or blue-grey) downward-pointing triangle; dark-cloud lotus",
     "Rudra (Vriddha Rudra)", "Lakini", "Ram (male sheep) carrying the bija", "'City of jewels'; associated with sight and the digestive fire."),
    ("Anāhata", "anahata-chakra", "Heart region", 12, "kaṃ khaṃ gaṃ ghaṃ ṅaṃ caṃ chaṃ jaṃ jhaṃ ñaṃ ṭaṃ ṭhaṃ", "yaṃ", "Air (vāyu)", "Smoke-coloured hexagram (two interlaced triangles); vermilion lotus",
     "Isha (Rudra)", "Kakini", "Black antelope carrying the bija; Banalinga; Kalpavriksha (wish-fulfilling tree) below", "'Unstruck' sound (anahata nada) is heard here; associated with touch."),
    ("Viśuddha", "vishuddha-chakra", "Throat", 16, "aṃ āṃ iṃ īṃ uṃ ūṃ ṛṃ ṝṃ ḷṃ ḹṃ eṃ aiṃ oṃ auṃ aṃ aḥ", "haṃ", "Ether (ākāśa)", "White circle within a smoky-purple lotus",
     "Sadashiva (Ardhanarishvara)", "Shakini", "White elephant carrying the bija", "The 'purified' centre; sixteen petals carry the sixteen vowels; associated with hearing."),
    ("Ājñā", "ajna-chakra", "Between the eyebrows", 2, "haṃ kṣaṃ", "oṃ (praṇava)", "Mind (manas) / beyond the elements", "White lotus with two petals; inverted triangle (yoni) with an Itara linga",
     "Paramashiva (Itara-linga) with Hakini", "Hakini", "None; the Pranava is the seat", "'Command' centre; the end of the Kundalini's ascent in many systems; Guru-chakra."),
    ("Sahasrāra", "sahasrara-chakra", "Crown of the head (above the head)", 1000, "50 letters × 20", "visarga (aḥ) / none", "Beyond elements (mind-consciousness)", "Thousand-petalled lotus of all colours; moon disc; the Mahabindu",
     "Paramashiva", "Shakti (Kundalini united with Shiva)", "None", "Union of Shiva and Shakti; the 'Thousand-petalled lotus' where Kundalini unites with Shiva."),
]

_SH = []
for nm, cid, loc, pet, let, bij, ele, shape, dei, shk, ani, note in SHAT:
    _SH.append(E(cid, f"{nm} Chakra", f"The {nm} chakra of the Shatchakra-nirupana scheme: located at the {loc.lower()}; {pet} petals; seed syllable {bij}; element {ele}.",
        {"Location": loc, "Petals": str(pet), "Petal letters": let, "Seed syllable (bija)": bij, "Element": ele, "Yantra (shape/colour)": shape, "Deity": dei, "Shakti (Yogini)": shk, "Vahana / associated animal": ani, "Notes": note,
         "Source": "Purnananda's Shatchakranirupana (1577 CE) as translated by Woodroffe in The Serpent Power (1919)"},
        aliases=[nm, nm.split(" ")[0]], tags=["chakra", "shatchakra"], related=["chakra-system-overview", "kundalini", "chakra-petals-letters"] + (["lam-bija"] if nm.startswith("Mūl") else []),
        sources=["woodroffe-serpent", "flood-2006"], confidence="traditional",
        notes="Deity/Shakti names and colours differ between tantras (e.g. Kubjika, Buddhist, Kashmir Shaiva, Lalita Sahasranama schemes). Modern 'rainbow chakra' colours and psychological meanings are 20th-century developments (from Leadbeater, Johari and others)."))

ENTRIES = _SH + [
    E("chakra-system-overview", "Chakra systems: an overview",
      "The doctrine of 'cakras' (wheels/centres in the subtle body) appears in several tantric traditions with different numbers and structures; the 'six + Sahasrara' scheme of the Shatchakranirupana (1577) is the standard modern one, but older systems (Kubjika's 5-12, Buddhist's 3-5, Kashmir's 12) differ.",
      {"Systems": {"Shatchakra (Hindu Shakta/Hatha)": "Muladhara, Svadhisthana, Manipura, Anahata, Vishuddha, Ajna + Sahasrara (7 with the crown).",
                   "Kubjika": "Five cakras (system with the three granthis), with distinct names; some texts have 12 or more.", "Buddhist (Hevajra, Cakrasamvara)": "Four cakras (navel nirmanakaya, heart dharmakaya, throat sambhogakaya, crown mahasukha) in Anuttarayoga; 5 in some.",
                   "Kashmir Shaivism": "Twelve 'Kalis' (Krama) and the 'Bhairavi cakra'; the heart centre (hrdaya) is emphasised.", "Tibetan Dzogchen": "Channels and 'wheels' (khorlo) in the body with drops (thig-le)."},
       "Modern West": "The 'seven-chakra rainbow' system popularised by Charles Leadbeater's The Chakras (1927) and Western New Age sources differs from textual tradition (colours, psychological associations).",
       "Caution": "Treat colours and psychological claims as modern; the tantras give letters, bijas, elements, deities."},
      aliases=["chakras", "cakras", "subtle body", "sapta chakra", "seven chakras"], tags=["chakra", "subtle-body"], related=["muladhara-chakra", "sahasrara-chakra", "nadis-overview", "kundalini", "kubjika"],
      sources=["flood-2006", "white-1996", "woodroffe-serpent", "heilijgers-1994"], confidence="established"),

    E("chakra-petals-letters", "The 50 letters on the six chakras (and the thousand petals)",
      "The 50 letters of the Sanskrit alphabet are set on the petals of the six lower chakras (4+6+10+12+16+2 = 50), and repeated 20 times on the Sahasrara's thousand petals; each letter is a Shakti and the 'garland of letters' (varnamala) is kundalini in sound-form.",
      {"Muladhara (4)": "vaṃ śaṃ ṣaṃ saṃ", "Svadhisthana (6)": "baṃ bhaṃ maṃ yaṃ raṃ laṃ", "Manipura (10)": "ḍaṃ ḍhaṃ ṇaṃ taṃ thaṃ daṃ dhaṃ naṃ paṃ phaṃ", "Anahata (12)": "kaṃ khaṃ gaṃ ghaṃ ṅaṃ caṃ chaṃ jaṃ jhaṃ ñaṃ ṭaṃ ṭhaṃ",
       "Vishuddha (16)": "the 16 vowels aṃ āṃ iṃ īṃ uṃ ūṃ ṛṃ ṝṃ ḷṃ ḹṃ eṃ aiṃ oṃ auṃ aṃ aḥ", "Ajna (2)": "haṃ kṣaṃ", "Sahasrara (1000)": "the 50 letters × 20",
       "Direction": "The letters flow in two ways: ascending (the 'anuloma' sequence from Muladhara upward gives 'va-sha-sha-sa...') and descending (creation: letters as emanation from the Sahasrara).",
       "Tool": "Use get_varna(letter) to find a letter's chakra."},
      aliases=["letters on chakras", "chakra letters", "varna on petals"], tags=["chakra", "matrika"], related=["matrika", "matrika-nyasa", "shatchakra-nirupana"], sources=["woodroffe-serpent", "woodroffe-garland"], confidence="traditional"),

    E("kundalini", "Kuṇḍalinī",
      "The dormant spiritual energy coiled at the base of the spine, imagined as a serpent coiled 3½ times around the Svayambhu linga in the Muladhara; awakening and ascent through the Sushumna to the Sahasrara, where Shakti unites with Shiva, is the central process of Kundalini Yoga and many Tantric systems.",
      {"Names": "Kundalini, Kulakundalini, Bhujangi, Sarpini, Shakti, Para-Vak (as the 'sound' aspect).", "Shape": "Coiled three and a half times (three coils for the gunas or the three states; half coil for transcendence).",
       "Awakening methods": "Mantra (esp. bija), pranayama, mudra and bandha, asana, bhakti, grace (shaktipat), visualisation, Kriya Yoga; in Kashmir Shaivism: spontaneous shifts ('unmesha').",
       "Textual": "Shatchakranirupana; Hatha Pradipika 3; Goraksha Shataka; Kubjikamata; Tantraloka; Kularnava.",
       "Cautions": "Traditional and modern teachers warn of 'kundalini syndrome' (physical, emotional or perceptual disturbances); advanced practices should be learned from experienced teachers; people with psychiatric vulnerability should be cautious.",
       "Scholarship": "Silburn, Kundalini: The Energy of the Depths (1988); Flood, The Tantric Body; White, The Alchemical Body."},
      aliases=["kundalini shakti", "serpent power", "kundalini yoga", "kula-kundalini"], tags=["kundalini", "yoga"], related=["chakra-system-overview", "nadis-overview", "sushumna", "granthis-three", "bandhas-three", "kundalini-safety"],
      sources=["silburn-1988", "woodroffe-serpent", "flood-2006"], confidence="established"),

    E("kundalini-safety", "Kundalini practice: safety notes",
      "Classical and modern sources advise graded preparation (ethics, asana, pranayama, concentration), teacher guidance, moderation and rest; reports of distress after intense, unguided practice are described in clinical and transpersonal literature.",
      {"General guidance": ["Do not force breath retention (kumbhaka) or bandhas without instruction", "Maintain regular sleep, nutrition, and social life", "Stop intense practices if you experience persistent anxiety, insomnia, dissociation or other distress and consult a qualified clinician", "People with a history of psychosis, bipolar disorder or trauma should seek professional guidance before intensive practice"],
       "Note": "This server provides cultural and textual information, not medical advice."},
      aliases=["kundalini risks", "kundalini syndrome", "kundalini warnings"], tags=["safety", "kundalini"], related=["kundalini", "mantra-misuse-ethics"], sources=["silburn-1988", "flood-2006"], confidence="established"),

    E("nadis-overview", "Nāḍīs (channels of the subtle body)",
      "Nadis are the channels through which prana flows: textual counts range from 72,000 to 350,000; the three principal nadis are Ida (left, lunar, cooling), Pingala (right, solar, heating) and Sushumna (central), with Vajrini, Chitrini and Brahma-nadi as inner layers of the Sushumna.",
      {"Principal three": {"Ida": "Left channel; moon; feminine; ends in left nostril", "Pingala": "Right channel; sun; masculine; ends in right nostril", "Sushumna": "Central channel inside the spine; path of Kundalini; Brahma-randhra at crown"},
       "Fourteen principal nadis (Shiva Samhita)": "Ida, Pingala, Sushumna, Sarasvati, Varuna, Pusha, Hastijihva, Yashasvini, Alambusha, Kuhu, Vishvodara, Payasvini, Shankhini, Gandhari",
       "Count": "72,000 (Hatha Pradipika, Goraksha Shataka), 350,000 (Shiva Samhita), 101 (Prashna/Chandogya/Katha Upanishads).",
       "Practice": "Nadi shodhana pranayama (alternate nostril) purifies the channels."},
      aliases=["nadi", "ida pingala sushumna", "nadis", "72000 nadis"], tags=["nadi", "subtle-body"], related=["kundalini", "sushumna", "chakra-system-overview"], sources=["mallinson-singleton-2017", "white-1996"], confidence="variant"),

    E("sushumna", "Suṣumṇā (the central channel)",
      "The central nadi running from the Muladhara to the Brahmarandhra; the path by which Kundalini ascends; contains three inner layers (Vajrini, Chitrini, Brahma-nadi) and pierces the three granthis.",
      {"Description": "'Most gracious'; in the Shatchakranirupana it is likened to a 'thread within a thread'; Brahmarandhra at the crown.", "Practice": "Pranayama and bandhas aim to make prana flow in Sushumna; Hatha Yoga texts claim that Ida and Pingala's balance opens Sushumna."},
      aliases=["sushumna nadi", "central channel", "avadhuti"], tags=["nadi"], related=["nadis-overview", "kundalini"], sources=["woodroffe-serpent"], confidence="traditional"),

    E("granthis-three", "The three granthis (knots): Brahma, Vishnu, Rudra",
      "Three 'knots' that obstruct the ascent of Kundalini: Brahma-granthi (at Muladhara/ Svadhisthana, tied to attachment to the body and sensuality), Vishnu-granthi (Anahata/Manipura, attachment to emotion and the world), Rudra-granthi (Ajna, attachment to subtle experience); piercing them is a stage in Kundalini practice.",
      {"Lalita Sahasranama": "Names the Goddess as 'brahmagranthivibhedini', 'vishnugranthivibhedini', 'rudragranthivibhedini' (breaker of the knots).", "Bandhas": "Mula, Uddiyana and Jalandhara bandhas are said to help pierce the three knots (Hatha Pradipika)."},
      aliases=["granthi", "brahma granthi", "vishnu granthi", "rudra granthi"], tags=["granthi", "kundalini"], related=["kundalini", "bandhas-three"], sources=["woodroffe-serpent", "mallinson-singleton-2017"], confidence="traditional"),

    E("bandhas-three", "The three bandhas (locks): Mula, Uddiyana, Jalandhara",
      "Three internal muscular locks used with pranayama in Hatha and tantric yoga: Mula bandha (root, contraction of perineum), Uddiyana bandha (abdominal lift), Jalandhara bandha (chin lock); Maha bandha applies all three.",
      {"Mula bandha": "Contraction of the perineum/anal sphincter; raises apana.", "Uddiyana bandha": "Drawing the abdomen back and up after exhalation (advanced; avoid in pregnancy or abdominal conditions).", "Jalandhara bandha": "Chin pressed to the notch of the collarbones during retention.",
       "Safety": "Do not perform retention practices without instruction; avoid with hypertension or cardiac disease unless advised by a clinician."},
      aliases=["mula bandha", "uddiyana bandha", "jalandhara bandha", "maha bandha"], tags=["bandha", "hatha"], related=["kundalini", "granthis-three", "mudra-hatha"], sources=["mallinson-singleton-2017"], confidence="established"),

    E("pancha-vayu", "The five vāyus (pranas) and five upa-vayus",
      "Hatha and Tantric physiology describes five principal vital airs: prana (inhaling, upper chest/heart), apana (downward, below the navel), samana (balancing, navel), udana (upward, throat/head) and vyana (pervading); the five secondary (upa-prana) are naga (belching), kurma (blinking), krikara (sneezing), devadatta (yawning) and dhananjaya (remaining after death).",
      {"Prana": "Located in the heart; governs inhalation and sensory intake.", "Apana": "Pelvic region; elimination.", "Samana": "Navel; digestion, balance.", "Udana": "Throat/head; speech, upward motion; at death.", "Vyana": "Pervades the body; circulation.",
       "Upa-vayus": "Naga, Kurma, Krikara, Devadatta, Dhananjaya", "Source": "Hatha Pradipika, Shiva Samhita, Upanishads (Prashna 3)."},
      aliases=["prana apana samana udana vyana", "five pranas", "vayus"], tags=["prana", "subtle-body"], related=["nadis-overview", "bandhas-three"], sources=["mallinson-singleton-2017"], confidence="established"),

    E("mudra-hatha", "Hatha-yoga mudras (Mahamudra, Khechari, Shambhavi...)",
      "Mudras ('seals') in Hatha yoga are bodily postures with breath and bandhas that 'seal' energy: Maha-mudra, Maha-bandha, Maha-vedha, Khechari, Uddiyana, Mula-bandha, Jalandhara, Viparitakarani, Vajroli, Shakti-chalana; Shambhavi mudra is gazing between the eyebrows with open eyes and inner awareness.",
      {"Khechari": "Turning the tongue back into the nasopharynx; the Nath tradition describes gradual stretching and cutting of the frenulum over months; modern teachers advise caution (do not cut).", "Shambhavi": "Gaze at Ajna while remaining aware of the inner Self; 'Shambhavi Mudra' as a state in Tantra (Shambhavopaya).",
       "Others": "Maha mudra (heel at perineum, breath retention); Viparitakarani (inverted pose); Vajroli (urethral control, controversial)."},
      aliases=["khechari mudra", "shambhavi mudra", "maha mudra", "hatha mudras", "vajroli"], tags=["mudra", "hatha"], related=["bandhas-three", "kundalini", "mudra-puja-eight"], sources=["mallinson-singleton-2017", "mallinson-2007"], confidence="variant"),

    E("bindu-chakra", "Bindu, Soma-chakra and the 'nectar' tradition",
      "Besides the six cakras, texts describe a Bindu centre at the back of the head, Lalana chakra at the palate, and Soma-chakra above Ajna; they relate to the 'nectar' (amrita) that flows from the moon in the crown and is 'consumed' by the sun at the navel, with Khechari mudra to retain it.",
      {"Soma / Amrita": "Moon-nectar descends from the Sahasrara; the practice of Vipareeta karani reverses the flow.", "Bindu-chakra": "The back of the head (Brahma-randhra region); also bindu = seminal essence in Hatha."},
      aliases=["lalana chakra", "soma chakra", "amrita"], tags=["chakra", "hatha"], related=["mudra-hatha", "sahasrara-chakra"], sources=["white-1996", "mallinson-2007"], confidence="traditional"),

    E("dakini-chakra", "Dakini and the six Yoginis of the chakras",
      "In the Shatchakranirupana each chakra has a presiding Shakti with a Yogini name: Dakini (Muladhara), Rakini (Svadhisthana), Lakini (Manipura), Kakini (Anahata), Shakini (Vishuddha) and Hakini (Ajna), each with her own attributes and associated bodily 'dhatu' (substance).",
      {"List": ["Muladhara: Dakini", "Svadhisthana: Rakini", "Manipura: Lakini", "Anahata: Kakini", "Vishuddha: Shakini", "Ajna: Hakini"], "Note": "Other texts assign different yoginis (e.g., Lalita Sahasranama's dhatu-yoginis)."},
      aliases=["Dakini Rakini Lakini Kakini Shakini Hakini", "six yoginis"], tags=["chakra", "yogini"], related=["yogini-cult", "khandro-dakini", "muladhara-chakra"], sources=["woodroffe-serpent"], confidence="variant"),

    E("chakra-modern-western", "Modern Western chakra ideas vs textual tradition",
      "Modern 'rainbow' chakra systems (colour per chakra, psychological themes) derive from early 20th-century writers (Charles Leadbeater's The Chakras, 1927, and later Anodea Judith's Wheels of Life, 1987), not from the Sanskrit tantras, which specify letters, bijas, elements, deities and Yoginis rather than colours-as-rainbow.",
      {"Textual": "Colours given in the Shatchakranirupana (e.g., Muladhara yellow square; Svadhisthana white; Manipura blue or red; ...) are not the rainbow order.", "Development": "Rainbow sequence: red (Muladhara) through violet (Sahasrara) adopted in New Age circles from Theosophical and later Western sources."},
      aliases=["rainbow chakras", "chakra colours", "leadbeater chakras"], tags=["chakra", "modern"], related=["chakra-system-overview"], sources=["flood-2006", "white-1996"], confidence="established",
      notes="Authors differ about who first popularised which colour scheme; verify before citing."),
]
