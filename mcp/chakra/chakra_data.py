"""Core data: the seven chakras.

Two layers are kept strictly apart, because mixing them is the commonest error in chakra writing:

  * `traditional`  - what the Sanskrit source (chiefly the Ṣaṭ-cakra-nirūpaṇa, 'SCN', in Woodroffe's 1919 translation
                     with Kālīcaraṇa's commentary) actually says. SCN describes SIX centres plus the thousand-petalled
                     lotus; the 'seven chakras' count is a modern convention that treats Sahasrāra as the seventh.
  * `modern`       - the Western / New-Age layer: rainbow colours, plexus and gland correspondences, psychological
                     themes. Not found in the classical texts (see chakra_history.py for who added what and when).

`variants` lists places where schools or texts disagree. Nothing here is a physical or medical claim.
Sources are keys into chakra_refs.REFERENCES.
"""
from __future__ import annotations

# Sixteen Sanskrit vowels on the Viśuddha petals (SCN 29, commentary): a ā i ī u ū ṛ ṝ ḷ ḹ e ai o au aṃ aḥ
VOWELS_16 = ["a", "ā", "i", "ī", "u", "ū", "ṛ", "ṝ", "ḷ", "ḹ", "e", "ai", "o", "au", "aṃ", "aḥ"]
# Fifty letters (Mātṛkā) 'from A to Kṣa'; the thousand petals carry these repeated twenty times (50 x 20 = 1000)
MATRIKA_50 = VOWELS_16 + [
    "ka", "kha", "ga", "gha", "ṅa", "ca", "cha", "ja", "jha", "ña", "ṭa", "ṭha", "ḍa", "ḍha", "ṇa", "ta", "tha",
    "da", "dha", "na", "pa", "pha", "ba", "bha", "ma", "ya", "ra", "la", "va", "śa", "ṣa", "sa", "ha", "kṣa",
]

CHAKRAS: list[dict] = [
    dict(
        id="muladhara", order=1, name="Mūlādhāra", devanagari="मूलाधार",
        aliases=["root", "base", "root chakra", "muladhara", "mooladhara", "adhara", "adhara padma", "first chakra", "chakra 1"],
        meaning="'Root-support' (mūla = root, ādhāra = support/base).",
        traditional=dict(
            location="Perineal region between the anus and the genitals, at the lower mouth of the suṣumnā (SCN 4: 'below the genitals and above the anus').",
            petals=4, petal_letters=["va", "śa", "ṣa", "sa"], petal_letters_deva=["वं", "शं", "षं", "सं"],
            petal_colour="crimson / deep red lotus; letters golden (SCN 4)",
            bija="laṃ", bija_deva="लं", bija_note="Earth-bīja (Dharā/Pṛthivī-bīja) in the square yantra; Indra-bīja is the same syllable.",
            element="earth (pṛthivī)", tanmatra="smell (gandha)", jnanendriya="nose",
            yantra="yellow square (pṛthivī-maṇḍala) bordered by eight spears/thunderbolts",
            deity="Brahmā (shown as a child within the bindu of the bīja)", shakti="Ḍākinī",
            vahana="elephant Airāvata (carries the earth-bīja)",
            other_symbols="Svayambhū-liṅga encircled 3½ times by Kuṇḍalinī; Kāma-bīja klīṃ in a lightning-like triangle; Brahma-granthi region",
            loka="Bhūloka (Himalayan Academy / Śaiva Siddhānta presentation)",
            fruit="The text promises eloquence, freedom from disease and inner bliss for the one who meditates here (closing verses of the Mūlādhāra section) - a claim of the text, not a verified outcome.",
        ),
        modern=dict(
            location="Base of spine / pelvic floor (coccyx region)", colour="red", hex="#D32F2F",
            plexus="sacral / coccygeal plexus (Leadbeater 1927 style; Himalayan Academy: 'sacral or pelvic')",
            gland="adrenal glands (Judith 1987) — some systems say gonads",
            themes=["survival", "grounding", "safety and trust", "body and physical needs", "belonging"],
            balanced=["feels safe and at home in the body", "stable routines and finances", "steady energy"],
            excess=["rigidity, hoarding, resistance to change", "over-attachment to security"],
            deficient=["anxiety, spaciness, chronic insecurity", "difficulty settling or committing"],
            western_system="Judith (1987) names it 'Earth'; Brennan 1987: survival, will to live.",
        ),
        variants=[
            "Gorakṣaśataka 70 places an earth-concentration at the *heart region/ankles* rather than at the base (different map).",
            "Some Tāntric texts count the Mūlādhāra as the base of the suṣumnā (kanda) rather than the anus-genital perineum.",
            "Himalayan Academy lists deities Gaṇeśa and Brahmā; SCN names Brahmā (child) and Ḍākinī, and Gaṇeśa is a later devotional addition.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987", "leadbeater_1927"],
    ),
    dict(
        id="svadhisthana", order=2, name="Svādhiṣṭhāna", devanagari="स्वाधिष्ठान",
        aliases=["sacral", "sacral chakra", "swadhisthana", "svadhishthana", "svadhisthana", "second chakra", "chakra 2", "water chakra", "sex chakra"],
        meaning="'One's own dwelling-place' (sva = own, adhiṣṭhāna = abode).",
        traditional=dict(
            location="In the suṣumnā 'at the root of the genitals' (SCN 14).",
            petals=6, petal_letters=["ba", "bha", "ma", "ya", "ra", "la"], petal_letters_deva=["बं", "भं", "मं", "यं", "रं", "लं"],
            petal_colour="vermilion lotus; letters lightning-coloured, each with the bindu (SCN 14)",
            bija="vaṃ", bija_deva="वं", bija_note="Varuṇa-bīja riding a makara (crocodile-like sea creature).",
            element="water (āpas)", tanmatra="taste (rasa)", jnanendriya="tongue",
            yantra="white crescent moon within an eight-petalled lotus (jala-maṇḍala)",
            deity="Viṣṇu (Hari), on Garuḍa, in the bindu of the bīja", shakti="Rākiṇī",
            vahana="makara (Varuṇa's mount)",
            other_symbols="Six enemy-passions (kāma, krodha, lobha, moha, mada, mātsarya) named in the commentary as overcome through meditation here",
            loka="Bhuvarloka (Himalayan Academy presentation)",
            fruit="The text promises victory over the six passions and fluent verse-making (closing verses of the Svādhiṣṭhāna section) - a textual claim.",
        ),
        modern=dict(
            location="Lower abdomen / sacrum, below the navel", colour="orange", hex="#F57C00",
            plexus="hypogastric / sacral plexus (system-dependent; Himalayan Academy: 'prostatic')",
            gland="gonads (ovaries/testes)",
            themes=["pleasure", "emotion and flow", "sexuality", "creativity", "relationship to desire"],
            balanced=["comfortable with pleasure and emotion", "healthy boundaries in intimacy", "creative flow"],
            excess=["compulsive pleasure-seeking, emotional volatility", "boundary problems"],
            deficient=["numbness, guilt around pleasure", "creative stagnation"],
            western_system="Judith (1987) names it 'Water'.",
        ),
        variants=[
            "Many modern charts show orange; the SCN colour is vermilion (a red-orange), so 'orange' is a defensible but modern reading.",
            "Some Tāntric schools place Svādhiṣṭhāna at the genitals themselves; others (Bihar school) at the coccyx level behind the genitals, linked to the 'kshetram' trigger point at the pubis.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987"],
    ),
    dict(
        id="manipura", order=3, name="Maṇipūra", devanagari="मणिपूर",
        aliases=["solar plexus", "navel", "navel chakra", "manipura", "manipur", "nabhi", "third chakra", "chakra 3", "fire chakra"],
        meaning="'City of jewels' (maṇi = jewel, pūra = city) — also read 'filled with gems'.",
        traditional=dict(
            location="At the navel (nābhi-padma, SCN 20), in the suṣumnā.",
            petals=10, petal_letters=["ḍa", "ḍha", "ṇa", "ta", "tha", "da", "dha", "na", "pa", "pha"],
            petal_letters_deva=["डं", "ढं", "णं", "तं", "थं", "दं", "धं", "नं", "पं", "फं"],
            petal_colour="'colour of the rain-cloud' (dark blue/grey); letters lustrous blue (SCN 20)",
            bija="raṃ", bija_deva="रं", bija_note="Fire-bīja (Vahni-bīja) seated on a ram.",
            element="fire (tejas / agni)", tanmatra="form/colour (rūpa)", jnanendriya="eyes",
            yantra="red downward triangle with a svastika on each of three sides",
            deity="Rudra (smeared with ashes, hence appearing white), on a bull", shakti="Lākinī",
            vahana="ram",
            other_symbols="Fire region; the Vishnu-granthi is placed by some texts near here and the heart (see chakra_traditions.GRANTHIS)",
            loka="Svarloka (Himalayan Academy presentation)",
            fruit="The text promises power over the body's inner processes and the 'power to create and destroy' (closing verses of the Maṇipūra section) - a textual claim.",
        ),
        modern=dict(
            location="Upper abdomen (solar plexus), between navel and sternum", colour="yellow", hex="#FBC02D",
            plexus="coeliac (solar) plexus",
            gland="pancreas (also adrenals in some charts)",
            themes=["personal power", "will", "identity and self-esteem", "motivation", "digestion of experience"],
            balanced=["confident, self-directed, finishes what is started", "healthy sense of agency"],
            excess=["domineering, perfectionistic, angry"],
            deficient=["passive, low self-worth, indecisive"],
            western_system="Judith (1987) names it 'Fire'.",
        ),
        variants=[
            "SCN colour is blue/rain-cloud; the modern rainbow makes it yellow. This is a clear case of the Western system departing from the source.",
            "Tibetan systems often place the navel wheel (the 'emanation' or nirmāṇa cakra, 64 petals in some lineages) lower than the Hindu Maṇipūra's solar-plexus reading.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987", "gray_anatomy"],
    ),
    dict(
        id="anahata", order=4, name="Anāhata", devanagari="अनाहत",
        aliases=["heart", "heart chakra", "anahata", "anahat", "fourth chakra", "chakra 4", "air chakra", "hrit padma"],
        meaning="'Unstruck' — the anāhata nāda, the sound not made by two things striking.",
        traditional=dict(
            location="Heart, in the suṣumnā (SCN 24: 'the Heart Lotus').",
            petals=12, petal_letters=["ka", "kha", "ga", "gha", "ṅa", "ca", "cha", "ja", "jha", "ña", "ṭa", "ṭha"],
            petal_letters_deva=["कं", "खं", "गं", "घं", "ङं", "चं", "छं", "जं", "झं", "ञं", "टं", "ठं"],
            petal_colour="colour of the bandhūka flower (deep red); letters vermilion with the bindu (SCN 24)",
            bija="yaṃ", bija_deva="यं", bija_note="Air-bīja (Vāyu-bīja) seated on a black antelope.",
            element="air (vāyu)", tanmatra="touch (sparśa)", jnanendriya="skin",
            yantra="smoke-coloured six-pointed star (two interlaced triangles; ṣaṭkoṇa)",
            deity="Īśa (Īśvara/Rudra-form)", shakti="Kākinī",
            vahana="black antelope (kṛṣṇasāra)",
            other_symbols="Below the pericarp an eight-petalled red lotus with a kalpa-taru (wish-fulfilling tree) and an altar; Bāṇa-liṅga; flame-like Jīvātman; the unstruck sound (śabda-brahman)",
            loka="Maharloka (Himalayan Academy presentation)",
            fruit="The text promises eloquence, control of the senses and the siddhi of entering another body (closing verses of the Anāhata section) - a textual claim.",
        ),
        modern=dict(
            location="Centre of chest / sternum", colour="green (some systems pink)", hex="#388E3C",
            plexus="cardiac plexus",
            gland="thymus",
            themes=["love and compassion", "relationship", "balance between self and other", "grief and forgiveness", "acceptance"],
            balanced=["warm, open, able to give and receive", "forgives without losing boundaries"],
            excess=["codependency, jealousy, clinging"],
            deficient=["cold, withdrawn, bitter, lonely"],
            western_system="Judith (1987) names it 'Air'; the green colour comes from the 20th-century rainbow assignment.",
        ),
        variants=[
            "Green is a modern colour (the sequence is rainbow order, not SCN, which gives deep red/vermilion for the lotus).",
            "Sufi laṭā'if and Tibetan systems both give a heart-centre a distinct role (Dharma-wheel with 8 spokes in Tibetan; 'Qalb' in Sufi); parallels are structural, not historical identity.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987", "gray_anatomy"],
    ),
    dict(
        id="vishuddha", order=5, name="Viśuddha", devanagari="विशुद्ध",
        aliases=["throat", "throat chakra", "vishuddha", "vishuddhi", "visuddha", "fifth chakra", "chakra 5", "ether chakra", "space chakra", "akasha chakra"],
        meaning="'Especially pure' (vi-śuddha). Commentary: the sight of the haṃsa (swan, the breath/self) purifies the jīva.",
        traditional=dict(
            location="Throat (SCN 28-29: 'in the throat'; commentators say its base).",
            petals=16, petal_letters=list(VOWELS_16),
            petal_letters_deva=["अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ॠ", "ऌ", "ॡ", "ए", "ऐ", "ओ", "औ", "अं", "अः"],
            petal_colour="smoky purple lotus; the sixteen vowels red with bindu (SCN 29)",
            bija="haṃ", bija_deva="हं", bija_note="Ether/space-bīja (Nabho-bīja, Ambara) white, on a snow-white elephant.",
            element="ether / space (ākāśa)", tanmatra="sound (śabda)", jnanendriya="ears",
            yantra="white circle (the full moon) — the ethereal region (nabho-maṇḍala), often drawn within a downward triangle",
            deity="Sadāśiva (half-male/half-female: Ardhanārīśvara in the commentary)", shakti="Śākinī",
            vahana="white elephant",
            other_symbols="Lunar nectar region; Gorakṣaśataka and Haṭha texts connect it with khecarī-mudrā preservation of the moon's nectar",
            loka="Janaloka (Himalayan Academy presentation)",
            fruit="The text promises knowledge of the Self and freedom from sorrow and disease (closing verses of the Viśuddha section) - a textual claim.",
        ),
        modern=dict(
            location="Throat / base of neck", colour="sky blue / turquoise", hex="#1E88E5",
            plexus="pharyngeal plexus (some systems: cervical)",
            gland="thyroid (and parathyroids)",
            themes=["communication", "truthful expression", "listening", "voice", "creative expression through sound"],
            balanced=["clear, honest, listens as well as speaks"],
            excess=["talkative, interrupts, harsh or domineering speech"],
            deficient=["silent, afraid to speak up, hard to be heard"],
            western_system="Judith (1987) names it 'Sound'.",
        ),
        variants=[
            "SCN says smoky purple; modern systems show light blue.",
            "Gorakṣaśataka 70 maps a water-concentration at the throat — a different element/centre pairing from the SCN.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987"],
    ),
    dict(
        id="ajna", order=6, name="Ājñā", devanagari="आज्ञा",
        aliases=["third eye", "brow", "brow chakra", "ajna", "agya", "ajña", "sixth chakra", "chakra 6", "command chakra", "bhrumadhya", "eyebrow centre"],
        meaning="'Command' / 'authority' — the place where the guru's inner command is received.",
        traditional=dict(
            location="Between the eyebrows (bhrū-madhya) in the head; the nāḍīs iḍā and piṅgalā join suṣumnā here in the classical teaching.",
            petals=2, petal_letters=["ha", "kṣa"], petal_letters_deva=["हं", "क्षं"],
            petal_colour="moon-white lotus; letters white (SCN 32)",
            bija="praṇava (oṃ)", bija_deva="ॐ", bija_note="Praṇava sits within the triangle (SCN 33-35); Itara-liṅga and manas above/below in the commentary's ordering.",
            element="mind (manas) — no gross element; some schools say 'mahat / light'", tanmatra="—", jnanendriya="mind (the sixth sense in Sāṃkhya)",
            yantra="downward-pointing triangle (yoni) containing Itara-liṅga, with praṇava",
            deity="Paramaśiva / Śambhu (as Haṃsa-bīja) with Śakti; Ardhanārīśvara in Himalayan Academy", shakti="Hākinī (six faces, white)",
            vahana="(none in SCN); swan (haṃsa) in some presentations",
            other_symbols="Itara-liṅga; praṇava with nāda and bindu; manas, ahaṃkāra, buddhi, prakṛti placed 'one above the other' (Kaṅkālamālinī Tantra quoted by the commentary); Rudra-granthi (Lalitā Sahasranāma tradition)",
            loka="Tapoloka (Himalayan Academy presentation)",
            fruit="The text promises liberation from past karma and various siddhis (closing verses of the Ājñā section) - a textual claim.",
        ),
        modern=dict(
            location="Forehead between the eyebrows ('third eye')", colour="indigo", hex="#3F51B5",
            plexus="cavernous plexus / medulla (Himalayan Academy: cavernous); Leadbeater tied it to the pituitary body",
            gland="pituitary (Judith); some systems pineal",
            themes=["intuition", "insight", "imagination", "perception", "clarity of vision"],
            balanced=["perceptive, imaginative, sees the bigger picture"],
            excess=["delusion, fantasy, headaches in lore, over-intellectualising"],
            deficient=["lack of vision, poor intuition, rigid thinking"],
            western_system="Judith (1987) names it 'Light'.",
        ),
        variants=[
            "The 'third eye' idiom is a later (Theosophical and popular) overlay; the SCN speaks of the Ājñā lotus and its two petals.",
            "Gorakṣaśataka 72 places an air-concentration between the brows, again a different map.",
            "Whether Ājñā or the Soma/Lalāṭa centre is the true seat of mind differs between schools (see chakra_traditions.SECONDARY_CENTRES).",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987", "leadbeater_1927"],
    ),
    dict(
        id="sahasrara", order=7, name="Sahasrāra", devanagari="सहस्रार",
        aliases=["crown", "crown chakra", "sahasrara", "thousand petal", "thousand-petalled lotus", "seventh chakra", "chakra 7", "brahmarandhra", "shunya"],
        meaning="'Thousand-spoked / thousand-petalled' (sahasra = thousand).",
        traditional=dict(
            location="Above/at the top of the head (the brahmarandhra, 'door of Brahman'); not counted among the six in the SCN's title because it lies 'beyond' them.",
            petals=1000, petal_letters=list(MATRIKA_50), petal_letters_deva=[],
            petal_colour="whiter than the full moon; filaments tinged with the colour of the young sun (SCN 40-41)",
            bija="visarga / oṃ (the text speaks of the 'Great Void' and the Supreme Bindu, not a bīja per se)", bija_deva="ॐ",
            bija_note="'The fifty letters from A to Kṣa, repeated twenty times' fill the petals (so 50 × 20 = 1000).",
            element="beyond the elements (Śūnya / Great Void)", tanmatra="—", jnanendriya="—",
            yantra="full-moon region with a lightning-like triangle at the centre, within the thousand-petalled lotus; head turned downward",
            deity="Paramaśiva (with Parama-śakti / Kuṇḍalinī in union)", shakti="Mahāśakti / Nirvāṇa-śakti",
            vahana="—",
            other_symbols="Candra-maṇḍala, triangle, Śūnya (Void), Amā-kalā, Nirvāṇa-kalā, Nibodhikā, Bindu, Nāda; the 'ocean of nectar' dripping down",
            loka="Satyaloka (Himalayan Academy presentation)",
            fruit="Liberation in embodied life (jīvanmukti) in the Tāntric account, through union of Śiva and Śakti — a soteriological claim.",
        ),
        modern=dict(
            location="Top of head (crown)", colour="violet or white", hex="#8E24AA",
            plexus="cerebral cortex / cerebrum (system-dependent)",
            gland="pineal (Judith); some systems pituitary",
            themes=["awareness", "unity", "meaning", "transcendence", "spiritual connection"],
            balanced=["sense of belonging to something larger, open-minded"],
            excess=["spiritual bypassing, dissociation from daily life"],
            deficient=["cynicism, rigid materialism, feeling disconnected"],
            western_system="Judith (1987) names it 'Thought'; Leadbeater counted 960 + 12 = 972 'undulations' (not 1000).",
        ),
        variants=[
            "Petal count: SCN says 1000; some texts say 1008; Leadbeater (1927) draws 960 outer + 12 central = 972.",
            "SCN treats the six chakras as the body's ṣaṭ-cakra and the thousand-petalled lotus as the goal-place; the 'seven-chakra' count is a convention.",
            "Many Bihar School/Tantra schools add a Bindu (at the back-top of the head), Soma and Guru chakras between Ājñā and Sahasrāra.",
        ],
        sources=["scn_1577", "avalon_1919", "leadbeater_1927", "judith_1987"],
    ),
]

CHAKRA_BY_ID = {c["id"]: c for c in CHAKRAS}

# Common alias -> id, lower-cased, ascii-folded in chakra_engine.resolve()
ALIAS_INDEX: dict[str, str] = {}
for _c in CHAKRAS:
    for _a in [_c["id"], _c["name"], *_c["aliases"], str(_c["order"])]:
        ALIAS_INDEX[_a.lower()] = _c["id"]

# Quick-reference modern (Western) colour palette; conventions differ and none is a standard.
RAINBOW_PALETTE = {c["id"]: c["modern"]["hex"] for c in CHAKRAS}

# Traditional colour statements straight from SCN (lotus colour, mantra-letter colour, yantra colour)
SCN_COLOURS = {
    "muladhara": dict(lotus="crimson (red)", letters="golden", yantra="yellow (square)"),
    "svadhisthana": dict(lotus="vermilion (red-orange)", letters="lightning-coloured", yantra="white (crescent)"),
    "manipura": dict(lotus="dark blue (rain-cloud)", letters="lustrous blue", yantra="red (triangle)"),
    "anahata": dict(lotus="deep red (bandhūka flower)", letters="vermilion", yantra="smoky (hexagram)"),
    "vishuddha": dict(lotus="smoky purple", letters="red (vowels)", yantra="white (circle)"),
    "ajna": dict(lotus="white (moon-like)", letters="white", yantra="triangle with Itara-liṅga"),
    "sahasrara": dict(lotus="whiter than the full moon (filaments sun-coloured)", letters="the fifty letters ×20", yantra="full-moon region with a triangle"),
}
