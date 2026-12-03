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
            location="Attached to the mouth of the suṣumnā, below the genitals and above the anus; the lotus hangs head-downward (SCN 4).",
            petals=4, petal_letters=["va", "śa", "ṣa", "sa"], petal_letters_deva=["वं", "शं", "षं", "सं"],
            petal_colour="crimson / deep red lotus; letters golden (SCN 4)",
            bija="laṃ", bija_deva="लं", bija_note="Earth-bīja (Dharā/Pṛthivī-bīja) in the square yantra; Indra-bīja is the same syllable.",
            element="earth (pṛthivī)", tanmatra="smell (gandha)", jnanendriya="nose",
            yantra="yellow square (pṛthivī-maṇḍala) surrounded by eight shining spears (SCN 5)",
            deity="Brahmā, shown as the child Creator (four-armed, four-faced) carried in the lap of the elephant-borne earth-bīja (SCN 6)", shakti="Ḍākinī (four arms, red eyes, SCN 7)",
            vahana="elephant Airāvata (carries the earth-bīja)",
            other_symbols="Lightning-like triangle Traipura/Kāmarūpa with the vāyu Kandarpa (SCN 8); Svayambhū-liṅga (SCN 9); sleeping Kuṇḍalinī coiled 3½ times around it, covering the mouth of Brahma-dvāra (SCN 10); Brahma-granthi region",
            loka="Bhūloka (Himalayan Academy / Śaiva Siddhānta presentation)",
            fruit="SCN 13 promises that one who meditates here becomes lord of speech and king among men, adept in all learning, free from disease and full of gladness - a claim of the text, not a verified outcome.",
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
            "The Gorakṣa-paddhati teaches a different element map: earth at the heart, water at the throat, fire at the palate, air between the eyebrows, space at the brahmarandhra (per Himalayan Institute summary of Mallinson).",
            "Some Tāntric systems count a kanda (pelvic bulb) separately; Abhinavagupta's five-centre scheme lists base, kanda, heart, palate and crown.",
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
            petal_colour="vermilion lotus; the six letters Ba to La lightning-coloured with the bindu above (SCN 14)",
            bija="vaṃ", bija_deva="वं", bija_note="Varuṇa-bīja riding a makara (crocodile-like sea creature).",
            element="water (āpas)", tanmatra="taste (rasa)", jnanendriya="tongue",
            yantra="white crescent moon within an eight-petalled lotus (jala-maṇḍala)",
            deity="Viṣṇu (Hari): blue-bodied, yellow-robed, four-armed, in the water-bīja (SCN 16)", shakti="Rākiṇī (blue-lotus coloured, armed, SCN 17)",
            vahana="makara (Varuṇa's mount)",
            other_symbols="Water region of Varuṇa, half-moon shaped, white (SCN 15); the commentary on SCN 18 explains the 'enemies' (ahaṃkāra and so on) as inner faults",
            loka="Bhuvarloka (Himalayan Academy presentation)",
            fruit="SCN 18 promises freedom from 'enemies' such as ahaṃkāra, standing as a lord among yogis, and fluent prose and verse - a textual claim.",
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
            location="At the root of the navel, above Svādhiṣṭhāna (SCN 19).",
            petals=10, petal_letters=["ḍa", "ḍha", "ṇa", "ta", "tha", "da", "dha", "na", "pa", "pha"],
            petal_letters_deva=["डं", "ढं", "णं", "तं", "थं", "दं", "धं", "नं", "पं", "फं"],
            petal_colour="colour of heavy rain-clouds (dark blue-grey); letters Ḍa to Pha blue-lotus coloured with nāda and bindu above (SCN 19)",
            bija="raṃ", bija_deva="रं", bija_note="Fire-bīja (Vahni-bīja) seated on a ram.",
            element="fire (tejas / agni)", tanmatra="form/colour (rūpa)", jnanendriya="eyes",
            yantra="shining triangular fire-region like the rising sun, with three svastika marks outside (SCN 19)",
            deity="Rudra: vermilion in hue yet white with ash, ancient in aspect, three-eyed, seated in the lap of the ram-borne fire-bīja (SCN 20)", shakti="Lākinī (dark-complexioned, yellow-robed, four-armed, SCN 21)",
            vahana="ram",
            other_symbols="Fire region; the Vishnu-granthi is placed by some texts near here and the heart (see chakra_traditions.GRANTHIS)",
            loka="Svarloka (Himalayan Academy presentation)",
            fruit="SCN 21 promises the power to destroy and create (the world) and Vāṇī (speech) with all the wealth of knowledge in his face - a textual claim.",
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
            location="In the heart, above Maṇipūra (SCN 22).",
            petals=12, petal_letters=["ka", "kha", "ga", "gha", "ṅa", "ca", "cha", "ja", "jha", "ña", "ṭa", "ṭha"],
            petal_letters_deva=["कं", "खं", "गं", "घं", "ङं", "चं", "छं", "जं", "झं", "ञं", "टं", "ठं"],
            petal_colour="colour of the bandhūka flower (deep red); letters vermilion (SCN 22)",
            bija="yaṃ", bija_deva="यं", bija_note="Pavana/air-bīja, grey like a mass of smoke, four-armed, seated on a black antelope (SCN 23).",
            element="air (vāyu)", tanmatra="touch (sparśa)", jnanendriya="skin",
            yantra="smoke-coloured six-cornered Vāyu-maṇḍala (SCN 22)",
            deity="Īśa: the stainless Lord, lustrous like the Sun, whose two hands give boons and dispel fear (SCN 23; named Īśa in the commentary)", shakti="Kākinī (yellow like new lightning, three-eyed, noose and skull in hand, SCN 24)",
            vahana="black antelope (kṛṣṇasāra)",
            other_symbols="Below the pericarp an eight-petalled red lotus with a kalpa-taru (wish-fulfilling tree) and an altar; Bāṇa-liṅga inside a triangle of Śakti (SCN 25); the Haṃsa (jīvātman) like a steady lamp-flame (SCN 26); the unstruck sound (śabda-brahman)",
            loka="Maharloka (Himalayan Academy presentation)",
            fruit="SCN 26-27 promises eloquence, mastery of the senses, the ability to protect and destroy, and to enter another's body - a textual claim.",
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
            location="In the throat, above Anāhata (SCN 28-29).",
            petals=16, petal_letters=list(VOWELS_16),
            petal_letters_deva=["अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ॠ", "ऌ", "ॡ", "ए", "ऐ", "ओ", "औ", "अं", "अः"],
            petal_colour="smoky purple lotus; the sixteen vowels red with bindu (SCN 29)",
            bija="haṃ", bija_deva="हं", bija_note="Ether/space-bīja of Ambara, white, four-armed (noose, goad, boon and fear-dispelling gestures), seated on a snow-white elephant (SCN 29).",
            element="ether / space (ākāśa)", tanmatra="sound (śabda)", jnanendriya="ears",
            yantra="circular ethereal region white like the full moon (SCN 29); the pericarp holds a moon-region without the hare-mark (SCN 30)",
            deity="Sadāśiva: snow-white, three-eyed, five-faced, ten-armed, in a tiger skin, his body united with Girijā (the Ardhanārīśvara form; SCN 29)", shakti="Śākinī (yellow-robed, carrying bow, arrow, noose and goad, SCN 30)",
            vahana="white elephant",
            other_symbols="Full moon without the hare-mark in the pericarp, called the gateway of great liberation for the pure-sensed yogi (SCN 30); Haṭha texts connect the throat/palate with khecarī-mudrā and the moon's nectar",
            loka="Janaloka (Himalayan Academy presentation)",
            fruit="SCN 31 promises that one who has attained knowledge of the Self becomes a sage, eloquent and wise, sees the three times, and is free from disease and sorrow and long-lived - a textual claim.",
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
            "Gorakṣa-paddhati teaches water concentrated at the throat, not ether - a different element/centre pairing from the SCN.",
        ],
        sources=["scn_1577", "avalon_1919", "judith_1987"],
    ),
    dict(
        id="ajna", order=6, name="Ājñā", devanagari="आज्ञा",
        aliases=["third eye", "brow", "brow chakra", "ajna", "agya", "ajña", "sixth chakra", "chakra 6", "command chakra", "bhrumadhya", "eyebrow centre"],
        meaning="'Command' / 'authority' — the place where the guru's inner command is received.",
        traditional=dict(
            location="Between the eyebrows (bhrū-madhya) according to the Gorakṣaśataka (16) and the commentarial tradition; the SCN itself places the lotus above Viśuddha (SCN 32).",
            petals=2, petal_letters=["ha", "kṣa"], petal_letters_deva=["हं", "क्षं"],
            petal_colour="moon-white lotus; letters white (SCN 32)",
            bija="praṇava (oṃ)", bija_deva="ॐ", bija_note="Praṇava sits within the triangle (SCN 33-35); Itara-liṅga and manas above/below in the commentary's ordering.",
            element="mind (manas) — no gross element; some schools say 'mahat / light'", tanmatra="—", jnanendriya="mind (the sixth sense in Sāṃkhya)",
            yantra="downward-pointing triangle (yoni) containing Itara-liṅga, with praṇava",
            deity="Itara-Śiva in his liṅga form within the yoni-triangle, shining like a chain of lightning (SCN 33); Himalayan Academy names Ardhanārīśvara/Śambhu in later presentations", shakti="Hākinī (six faces like moons, six arms holding book, skull, drum and rosary with two in boon/fear gestures, SCN 32)",
            vahana="(none in SCN); swan (haṃsa) in some presentations",
            other_symbols="The subtle mind (manas) dwells within the lotus (SCN 33); praṇava in the triangle with the crescent, bindu (makāra) and nāda above (SCN 35); the Mahānāda above Ājñā (SCN 39); Rudra-granthi (Lalitā Sahasranāma and Haṭha tradition)",
            loka="Tapoloka (Himalayan Academy presentation)",
            fruit="SCN 34 promises the ability to enter another's body, mastery of all śāstras, unity with Brahman, unknown powers, long life and the power to create, protect and destroy the three worlds; SCN 36-38 describe the sight of a flame-like light and the yogi placing the breath here at the time of death - textual claims.",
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
            "Gorakṣa-paddhati places air between the brows; the earlier Gorakṣaśataka (15-16) already gives the six-lotus petal counts 4, 6, 10, 12, 16, 2 and a thousand-petalled lotus at the brahmarandhra.",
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
