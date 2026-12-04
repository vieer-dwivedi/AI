"""Subtle-body framework around the chakras: nāḍīs, prāṇa-vāyus, granthis, kuṇḍalinī, kośas, bandhas, mudrās,
secondary centres and parallel systems in other traditions.

Each entry carries `confidence`: high = directly in a primary text or consensus scholarship; medium = school-dependent
or secondary sources; low = popular/modern attribution. `sources` are keys into chakra_refs.REFERENCES.
"""
from __future__ import annotations

NADIS = {
    "overview": (
        "Nāḍīs ('channels, flows') are the conduits of prāṇa in the yogic subtle body; chakras are the nodes where they converge. "
        "Texts disagree on the count: Haṭha-yoga-pradīpikā (4.18) and Gorakṣa texts say 72,000; Śiva-saṃhitā says 350,000 arising from the navel "
        "with 14 principal; Kaṭha Upaniṣad 6.16 and Chāndogya 8.6.6 speak of 101 channels from the heart, one going up to the crown; "
        "Prapañcasāra Tantra gives 300,000."),
    "principal": [
        dict(name="Suṣumnā", meaning="very gracious", role="Central channel from Mūlādhāra to Sahasrāra through which kuṇḍalinī ascends; inside it are subtler channels Vajriṇī, Citriṇī and Brahma-nāḍī (SCN 1-3).",
             colour_or_quality="fire/moon/sun nature (candra-sūryāgni-rūpā)", confidence="high"),
        dict(name="Iḍā", meaning="comfort", role="Left channel, lunar, cooling, mental/receptive; associated with the left nostril in haṭha and svara-yoga.", colour_or_quality="lunar, pale", confidence="high"),
        dict(name="Piṅgalā", meaning="tawny/golden", role="Right channel, solar, heating, vital/active; associated with the right nostril.", colour_or_quality="solar, tawny", confidence="high"),
    ],
    "other_named": ["Gāndhārī", "Hastijihvā", "Yaśasvinī", "Pūṣā", "Alambuṣā", "Kuhū", "Śaṅkhinī"],
    "ten_principal_list_note": "Śiva-saṃhitā (ch. 2) and Haṭha texts list ten (or fourteen) principal nāḍīs; the seven above plus Iḍā, Piṅgalā and Suṣumnā make ten.",
    "modern_readings": [
        "Iḍā/piṅgalā as the two cerebral hemispheres or the two branches of the sympathetic/parasympathetic balance - popular, not in the texts and not supported by anatomy.",
        "Nasal-cycle link: the dominant nostril alternates every ~2-3 hours (the 'nasal cycle', a physiological fact); svara-yoga builds a symbolic system on it.",
    ],
    "sources": ["hyp", "shiva_samhita", "mallinson_singleton_2017", "scn_1577"],
    "confidence": "high (texts); modern anatomical identification: none",
}

PRANA_VAYUS = {
    "five_major": [
        dict(name="Prāṇa", direction="inward / upward", region="chest, heart; inhalation", function="intake, respiration, circulation, perception", linked_chakra="Anāhata (common modern pairing)"),
        dict(name="Apāna", direction="downward", region="pelvis, lower abdomen", function="elimination, reproduction, grounding", linked_chakra="Mūlādhāra / Svādhiṣṭhāna"),
        dict(name="Samāna", direction="balancing / centripetal", region="navel, abdomen", function="digestion, assimilation", linked_chakra="Maṇipūra"),
        dict(name="Udāna", direction="upward", region="throat, head", function="speech, exhalation, in some texts the exit of life at death", linked_chakra="Viśuddha"),
        dict(name="Vyāna", direction="pervasive / outward", region="whole body", function="circulation, distribution of energy and movement", linked_chakra="none specific (pervades)"),
    ],
    "five_minor": [
        dict(name="Nāga", function="belching"), dict(name="Kūrma", function="eyelid movement"), dict(name="Kṛkara", function="sneezing/hunger"),
        dict(name="Devadatta", function="yawning"), dict(name="Dhanañjaya", function="remains in the body after death"),
    ],
    "note": "Five-vāyu doctrine appears in the Praśna Upaniṣad 3; the vāyu-to-chakra pairings are school-dependent (Bihar School, Kriyā and Haṭha manuals differ), so treat the 'linked_chakra' column as one common modern table, not as a text-based rule.",
    "sources": ["prashna_up", "hyp"],
    "confidence": "high for the five vāyus; medium/low for chakra pairings",
}

GRANTHIS = [
    dict(name="Brahma-granthi", region="Mūlādhāra (to Svādhiṣṭhāna)", deity="Brahmā", binding="attachment to the body, sleep, inertia (tamas); the first knot to pierce",
         tradition="Haṭha texts (HYP 3.2: the lotuses and knots are pierced when kuṇḍalinī is awakened); Gorakṣaśataka names Brahmā's knot at the base of the suṣumnā; Lalitā Sahasranāma commentaries", confidence="high"),
    dict(name="Viṣṇu-granthi", region="Anāhata (heart)", deity="Viṣṇu", binding="emotional attachment, desire for relationships and possessions (rajas)", tradition="Haṭha and Tāntric yoga; Gorakṣaśataka places Viṣṇu's knot at the heart", confidence="high"),
    dict(name="Rudra-granthi", region="Ājñā (between brows)", deity="Rudra", binding="attachment to powers, ego-subtlety, spiritual pride (sattva-ego)", tradition="Lalitā Sahasranāma 39 and commentators; Gorakṣaśataka places Rudra's knot between the eyebrows", confidence="high"),
]

KUNDALINI = {
    "definition": "Kuṇḍalinī ('coiled one') is the dormant śakti, pictured as a serpent coiled three and a half times around the svayambhū-liṅga at the Mūlādhāra with her mouth closing the suṣumnā; in laya- and haṭha-yoga she is awakened and led upward through the chakras to unite with Śiva at the Sahasrāra.",
    "textual_anchors": [
        "SCN 10: the sleeping Kuṇḍalinī coils three and a half times round the Svayambhū-liṅga and covers the mouth of the Brahma-dvāra (verified in Avalon's translation).",
        "Haṭha-yoga-pradīpikā 3.1-3.2: Kuṇḍalinī is the support of all yoga; when awakened by the guru's grace the lotuses and knots are pierced.",
        "Haṭha-yoga-pradīpikā 3.105 (paraphrase): as a key opens a door, the yogi opens the gate of liberation by means of Kuṇḍalinī.",
    ],
    "ascent_description": "Described as rising through the six lotuses, dissolving each element and its bīja into the next, culminating in union (yoga) with Śiva in Sahasrāra and the descent of nectar (amṛta).",
    "psychology": (
        "C. G. Jung (1932 seminar) read kuṇḍalinī as a symbolic map of individuation, warning Westerners against literal 'awakening' without the Indian cultural frame; "
        "this is an interpretive, not empirical, account."),
    "risks": [
        "Contemplative-practice adverse effects are documented (Lindahl 2017; Farias 2020).",
        "Case-based literature describes 'Kundalini syndrome' / physio-kundalini experiences with somatic and psychiatric symptoms (Greyson 1993); this is not a recognised diagnosis.",
        "Forceful breath practices (bhastrikā, kapālabhāti, long retentions) have case reports of harm (Cramer 2013).",
    ],
    "sources": ["scn_1577", "hyp", "jung_1996", "lindahl_2017", "farias_2020", "greyson_1993", "cramer_2013_ae"],
    "confidence": "high for textual content; the physiological reality of 'awakening' is unestablished",
}

KOSHAS = [
    dict(name="Annamaya kośa", meaning="food sheath", description="the physical body"),
    dict(name="Prāṇamaya kośa", meaning="vital-energy sheath", description="breath and life-force; where nāḍīs/chakras are most often located in later syntheses"),
    dict(name="Manomaya kośa", meaning="mind sheath", description="sensory mind, emotion"),
    dict(name="Vijñānamaya kośa", meaning="wisdom/discernment sheath", description="intellect, insight"),
    dict(name="Ānandamaya kośa", meaning="bliss sheath", description="the subtlest layer, closest to the Self"),
]
KOSHA_NOTE = "Five-sheath model: Taittirīya Upaniṣad (Brahmānanda-valli). The chakras are not part of this early model; later Tāntric yoga layers them onto the prāṇamaya/subtle body."

BANDHAS = [
    dict(name="Mūla-bandha", region="perineum / pelvic floor", chakra="Mūlādhāra", description="Gentle contraction of the perineal region; HYP 3 treats it as redirecting apāna upward."),
    dict(name="Uḍḍīyāna-bandha", region="abdomen", chakra="Maṇipūra", description="Drawing the abdominal wall back and up after full exhalation (practised on an empty stomach)."),
    dict(name="Jālandhara-bandha", region="throat", chakra="Viśuddha", description="Chin-lock; compresses the throat during retention."),
    dict(name="Mahā-bandha", region="all three", chakra="Mūlādhāra-Maṇipūra-Viśuddha", description="The three locks applied together."),
]

MUDRAS_HYP = ["Mahā-mudrā", "Mahā-bandha", "Mahā-vedha", "Khecarī", "Uḍḍīyāna-bandha", "Mūla-bandha", "Jālandhara-bandha", "Viparīta-karaṇī", "Vajrolī", "Śakti-cālana"]
MUDRAS_HYP_NOTE = "Haṭha-yoga-pradīpikā 3.6 lists these ten mudrās; hand-gesture ('finger') mudrās per chakra are a later and largely modern convention."

HYP_KUMBHAKAS = ["Sūrya-bhedana", "Ujjāyī", "Sītkārī", "Śītalī", "Bhastrikā", "Bhrāmarī", "Mūrcchā", "Plāvinī"]
HYP_KUMBHAKAS_NOTE = "HYP 2.44 lists these eight kumbhakas; Nāḍī-śodhana is taught in HYP 2.7-10 as preparatory purification. Kapālabhāti is a śat-karma (cleansing), listed in HYP 2.35."

SECONDARY_CENTRES = [
    dict(name="Hṛdaya / Hṛt-padma (heart lotus)", description="An eight-petalled red lotus inside the Anāhata with the wish-fulfilling tree (kalpa-taru) and an altar; used in devotional (bhakti) meditation.", source="SCN 22-27", confidence="high"),
    dict(name="Bindu", description="A point at the back-top of the head (where the śikhā tuft is worn); in Bihar School practice a place of 'nectar' and moon-like subtle sound.", source="Bihar School / Kriyā", confidence="medium"),
    dict(name="Soma / Lalāṭa (forehead-top)", description="A centre above Ājñā, associated with the moon and nectar (soma/amṛta); Iyengar names a Lalāṭa chakra at the top of the forehead.", source="Iyengar (Light on Prāṇāyāma); Bihar/Kriyā", confidence="medium"),
    dict(name="Manas and Sūrya chakras", description="Lesser centres between navel and heart in Iyengar's account.", source="Iyengar", confidence="medium"),
    dict(name="Lalanā / tālu centre", description="Palatal/uvular centre linked with khecarī mudrā and nectar.", source="Haṭha/Tāntric manuals", confidence="medium"),
    dict(name="Seven lower worlds (pātālas) below Mūlādhāra", description="Atala, Vitala, Sutala, Rasātala, Talātala, Mahātala, Pātāla, taught in Śaiva Siddhānta-influenced presentations as lower states of consciousness.", source="Himalayan Academy", confidence="low-medium"),
    dict(name="Palm and sole chakras", description="Minor centres in the hands and feet used in Western energy-healing systems (Brennan and others); not part of the Sanskrit six-chakra scheme.", source="Western biofield literature (e.g. Brennan 1987)", confidence="low (modern)"),
    dict(name="'Eighth chakra', 'earth-star', 'soul-star'", description="Points above the crown or below the feet in New-Age systems; no classical source.", source="New-Age", confidence="low (modern)"),
]

# ---- parallels in other traditions (structural similarities, not historical identity) ----
OTHER_TRADITIONS = [
    dict(
        id="buddhist_tantra", name="Buddhist tantra (Indian Yoginī tantras, Tibetan Vajrayāna)",
        summary="Four to five (sometimes six or ten) 'wheels' (Tib. rtsa 'khor) along the central channel (avadhūtī). Earliest textual locus of cakras: Hevajra Tantra and Caryāgīti (8th c.). Systems differ from the Hindu seven.",
        details=[
            "Four-wheel system (Hevajra, Cakrasaṃvara; Gampopa): navel = emanation (nirmāṇa) wheel with 64 spokes, heart = Dharma wheel with 8 spokes, throat = enjoyment (saṃbhoga) wheel with 16 spokes, head/crown = great bliss wheel with 32 (some say 32 'petals').",
            "Five-wheel system (common in Tibetan medicine and Highest Yoga Tantra): crown, throat, heart, navel and secret place (genitals).",
            "Kālacakra Tantra (11th c.) describes six cakras mapped to six elements (space, water, fire, wind, earth, plus consciousness at the genital/'awareness' wheel) and ties the body to external cosmic cycles.",
            "Practices: tummo (inner heat), tsa-lung (channel-wind exercises), dream yoga. Tummo visualises syllables HAM (crown), OM (throat), HUM (heart) and AH (navel).",
            "Not the same as the Western 'rainbow body'; in Tibetan Dzogchen 'rainbow body' (jalus) names a death-related attainment.",
        ],
        confidence="high", sources=["white_1996", "hevajra", "samuel_2008"]),
    dict(
        id="kashmir_shaivism", name="Kashmir Śaivism / Kaula / Kubjikā traditions",
        summary="The Kubjikāmata Tantra (c. 10th c.) is cited by Sanderson as the earliest source to name and order the cakras roughly as later six-centre systems do. Abhinavagupta's Tantrāloka reads cakras as phases of consciousness-energy.",
        details=["Kaula and Kubjikā systems also include 'forty-nine' and 'sixteen-stage' schemes, and in some texts centres are not stacked linearly.",
                 "Early Śākta maps place several lotuses beyond the Ṣaṭ-cakra, e.g. the Sahasrāra complex with Śiva and Śakti."],
        confidence="high (scholarly consensus on the early role of Kubjikā sources)", sources=["sanderson_2009", "tantraloka", "kubjikamata", "flood_2006"]),
    dict(
        id="hatha_nath", name="Haṭha yoga and the Nāth Siddhas",
        summary="Gorakṣaśataka (c. 11th-12th c.) already lists the six lotuses with petal counts 4, 6, 10, 12, 16, 2 and a thousand-petalled lotus at the brahmarandhra; Haṭha-yoga-pradīpikā (15th c.) teaches kuṇḍalinī ascent, bandhas and kumbhakas; the Gorakṣa-paddhati teaches a different five-element concentration map.",
        details=["Gorakṣaśataka 15-16: Ādhāra four petals, Svādhiṣṭhāna six, navel ten, heart twelve, throat sixteen, brow two, brahmarandhra a thousand.",
                 "Gorakṣa-paddhati element map: earth (yellow square) at the heart, water (white half-moon) at the throat, fire (triangle) at the palate, air between the eyebrows, space at the brahmarandhra.",
                 "Siddha-Siddhānta-Paddhati describes nine chakras (per secondary sources).",
                 "Haṭha texts treat the chakras as stations for kuṇḍalinī to pierce rather than as 'qualities of personality'."],
        confidence="high (Gorakṣaśataka petals via a translation; Gorakṣa-paddhati and Siddha-Siddhānta-Paddhati via a secondary summary)", sources=["goraksa_sataka", "goraksa_paddhati", "mallinson_2012", "hyp", "mallinson_singleton_2017", "himalayan_institute_web"]),
    dict(
        id="upanishadic_yoga", name="Yoga Upaniṣads (post-Patañjali, common era)",
        summary="Yoga-kuṇḍalinī, Yogacūḍāmaṇi, Śāṇḍilya, Darśana, Yogaśikhā and Yogatattva Upaniṣads describe nāḍīs, vāyus, kuṇḍalinī and six chakras in a Vedāntic idiom.",
        details=["Yoga-kuṇḍalinī lists six chakras - Ājñā (between the brows), Viśuddhi (base of the neck), Anāhata (heart), Maṇipūraka (navel), Svādhiṣṭhāna (near the genitals), Mūlādhāra (base of the spine) - as centres of Śakti.",
                 "Yogacūḍāmaṇi begins with the six limbs of yoga and then describes six chakras, sixteen ādhāras, three lakṣyas and five vyomas.",
                 "Śāṇḍilya Upaniṣad teaches nāḍīs, vāyus, kuṇḍalinī and five-fold elemental dhāraṇā.",
                 "Dating: composed after the Yoga Sūtras; popular claims of c. 1400 BCE for Yoga-kuṇḍalinī are not supported. The earliest Upaniṣads (Chāndogya, Kaṭha) teach nāḍīs and the heart-lotus, not stacked chakras."],
        confidence="medium-high (via encyclopedia and edition summaries; verse numbers not checked)", sources=["yoga_upanishads", "yoga_sutra"]),
    dict(
        id="early_tantra_variants", name="Early tantra: different chakra counts",
        summary="Before the six-plus-one scheme settled, sources gave other counts and locations.",
        details=["Hevajra/Caryāgīti: four cakras (navel, heart, throat, head).",
                 "Netra Tantra (early 9th c., ch. 7, with Kṣemarāja's commentary): the first text to teach six bodily cakras for the yogi to pierce; Kṣemarāja's names (per a secondary summary) are nāḍī/'birth' (at the sexual organ), māyā (navel), yoga (heart), bhedana (palate), dīpti (between the eyebrows) and nāda (forehead), with sixteen ādhāras, three lakṣyas, five vyomas and twelve granthis.",
                 "Kubjikāmata: two schemes - five centres tied to the five elements, and a six-cakra series close to the later standard (Sanderson).",
                 "Siddha-Siddhānta-Paddhati: nine cakras - the six plus tālu, nirvāṇa and ākāśa - with sixteen ādhāras, three lakṣyas and five vyomas (SSP 2.31, per Mallik's summary); one summary gives its navel cakra five petals and heart cakra eight.",
                 "Vijñānabhairava: twelve successively higher centres (kramadvādaśaka) in Jaideva Singh's glossary, including mūla, kanda, nābhi, hṛd, kaṇṭha, tālu, bhrūmadhya, lalāṭa and brahmarandhra; Kālacakra: six.",
                 "Abhinavagupta: a five-centre scheme (base, kanda, heart, palate, crown) is reported by the Himalayan Institute; it was not located in the Tantrāloka text in this project, so treat it as secondary.",
                 "Hatley (2025): the navel 'wheel' and heart 'lotus' come first, from Āyurvedic and Upaniṣadic body-ideas, in the Pātañjalayogaśāstra (3.29, 3.34) and early Śaiva tantras (7th-9th c.)."],
        confidence="medium-high (Netra Tantra, Kubjikāmata, SSP and Vijñānabhairava confirmed in scholarly summaries; the Abhinavagupta count is secondary only)", sources=["hatley_2025", "white_1996", "netra_tantra", "mallik_1954", "jaideva_singh_1979", "enfolding_subtle", "sanderson_2009", "himalayan_institute_web", "hevajra"]),
    dict(
        id="daoist_neidan", name="Daoist inner alchemy (nèidān) - dāntián",
        summary="Three 'elixir fields' (dāntián): lower (below the navel; refining jīng into qì), middle (chest/solar plexus; qì into shén), upper (between brows/within the head; shén into emptiness). Together with the Governing and Conception vessels (the 'microcosmic orbit') they form a circuit rather than a stack of petals.",
        details=["Locations vary by lineage (e.g. lower dāntián 1.3 or 3 cùn below the navel).",
                 "Meridians (jīngluò) are a different framework from nāḍīs, and acupuncture does not use chakras."],
        confidence="medium (secondary summary; lineages differ)", sources=["samuel_johnston_2013"]),
    dict(
        id="sufi_lataif", name="Sufi laṭā'if (subtleties)",
        summary="Six (or five/seven/ten) subtle faculties - nafs, qalb, rūḥ, sirr, khafī, akhfā - located in the body in some orders (Naqshbandī-Mujaddidī, Chishtī, Kubrawī) with colours and prophetic associations; elaborated by Aḥmad Sirhindī (1564-1624).",
        details=["Locations differ by order: e.g. Mujaddidī qalb below the left breast, rūḥ below the right breast, sirr above the left breast, khafī above the right breast, akhfā at the sternum; Punjab Naqshbandī puts sirr at the solar plexus and khafī at the forehead.",
                 "The framework resembles chakra systems structurally; direct historical derivation is debated and not established.",
                 "Documented transmission exists in Bengal: Hatley (2007) shows Sufi authors of the 'Islamic yoga of Bengal' adopting the yogic subtle-body map."],
        confidence="medium (order-dependent)", sources=["samuel_johnston_2013", "hatley_2007"]),
    dict(
        id="western_occult", name="Western occult correspondences (Theosophy, Golden Dawn-type overlays)",
        summary="Chakras are mapped to Kabbalistic sefirot, planets, tarot, gemstones, runes, homeopathic remedies and Christian sacraments by 20th-c. authors; none are found in Indian sources.",
        details=["Examples: Leadbeater (Theosophy) layering of etheric/astral/mental planes; Alice Bailey's seven rays and glands; Dion Fortune's glandular emphasis.",
                 "Treat these as creative syncretism, not as historical teaching."],
        confidence="high (as history); none (as physical claims)", sources=["leland_2016", "leadbeater_1927"]),
]
