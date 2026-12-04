"""Bibliography for the Chakra MCP server.

Every entry with a `doi` is checked against Crossref by test/verify_refs.py (title, first author, year).
Books and primary texts carry no DOI. `kind` is one of: primary_text, scholarship, modern_western, clinical,
review, safety, tool. `year_alt` is an alternative year (online-first vs volume year).

Evidence for claims about chakras as *physical* structures is graded separately in chakra_evidence.py; being in
this list means a source exists and was checked, not that it supports a physical chakra.
"""
from __future__ import annotations

REFERENCES: dict[str, dict] = {
    # ---- primary texts (Sanskrit / Tibetan / Arabic-Persian) ----
    "scn_1577": dict(
        kind="primary_text", authors="Pūrṇānanda (Pūrṇānanda Svāmin)", year=1577,  # 1526 in some editions
        title="Ṣaṭ-cakra-nirūpaṇa (chapter 6 of the Śrī-tattva-cintāmaṇi)",
        venue="Sanskrit, Bengal/Assam; usually dated c. 1526 or 1577 CE depending on how the Śaka-year colophon is read",
        note="The source of the classical six-centre description used by most modern yoga schools."),
    "avalon_1919": dict(
        kind="primary_text", authors="Avalon, Arthur (Sir John Woodroffe)", year=1919,
        title="The Serpent Power: Being the Ṣaṭ-cakra-nirūpaṇa and Pādukā-pañcaka",
        venue="Ganesh & Co., Madras (Dover reprint 1974)",
        note="English translation + Kālīcaraṇa's commentary; the door through which the chakras entered Western literature. Full text read for the primary-text audit (chakra_audit)."),
    "hyp": dict(
        kind="primary_text", authors="Svātmārāma (ed. Mallinson, J.)", year=1450,
        title="Haṭha-yoga-pradīpikā (c. 15th century); critical edition in progress (Mallinson & Singleton 2017 give excerpts)",
        venue="Sanskrit", note="Nāḍīs, kuṇḍalinī, granthis, bandhas, kumbhakas (HYP 2.44 lists eight)."),
    "shiva_samhita": dict(
        kind="primary_text", authors="Anon. (ed. Mallinson, J. 2007)", year=1600,
        title="The Shiva Samhita: A Critical Edition and an English Translation",
        venue="YogaVidya.com", note="Dated roughly 16th-17th c.; gives 350,000 nāḍīs, 14 principal."),
    "goraksa_sataka": dict(
        kind="primary_text", authors="Attrib. Gorakṣanātha", year=1300,
        title="Gorakṣaśataka (c. 11th-12th c.; early Haṭhayoga)", venue="Sanskrit; see Mallinson 2012",
        note="Verses 13-16 list the six lotuses with petal counts 4, 6, 10, 12, 16, 2 and the thousand-petalled lotus at the brahmarandhra; names the three granthis (Brahmā at the suṣumnā base, Viṣṇu at the heart, Rudra between the brows)."),
    "goraksa_paddhati": dict(
        kind="primary_text", authors="Attrib. Gorakṣanātha", year=1400,
        title="Gorakṣa-paddhati (c. 14th-15th c.)", venue="Sanskrit",
        note="Teaches an element map different from the SCN: earth (yellow square) at the heart, water (white half-moon) at the throat, fire (triangle) at the palate, air between the eyebrows, space at the brahmarandhra (per Himalayan Institute summary)."),
    "mallinson_2012": dict(
        kind="scholarship", authors="Mallinson, J.", year=2012, title="The Original Gorakṣaśataka",
        venue="In: White, D. G. (ed.) Yoga in Practice, Princeton University Press, pp. 257-272"),
    "yoga_sutra": dict(
        kind="primary_text", authors="Patañjali (Pātañjalayogaśāstra, with Vyāsa's Bhāṣya)", year=400,
        title="Pātañjalayogaśāstra / Yoga Sūtras, esp. 3.29 (nābhicakra), 3.30 (well of the throat), 3.34 (heart)", venue="Sanskrit; c. 4th-5th c. CE (dating debated)",
        note="Only text of classical yoga philosophy to mention a 'wheel of the navel'; no six- or seven-chakra scheme."),
    "yoga_upanishads": dict(
        kind="primary_text", authors="Anon. (Yoga-kuṇḍalinī, Yogacūḍāmaṇi, Śāṇḍilya, Darśana, Yogaśikhā, Yogatattva Upaniṣads); ed. Ayyangar, T. R. S.", year=1938,
        title="The Yoga Upaniṣads (Adyar Library edition, 1938)", venue="Adyar Library, Madras",
        note="Composed after Patañjali (common era; exact dates uncertain). Yoga-kuṇḍalinī and Yogacūḍāmaṇi list six chakras with kuṇḍalinī; popular web claims of a 1400 BCE date are unsupported."),
    "hatley_2025": dict(
        kind="scholarship", authors="Hatley, S.", year=2025,
        title="The Wheel of the Navel and Lotus of the Heart: Metaphor, Medical Knowledge, and the Body of Early Yoga",
        venue="Journal of Yoga Studies 6:221-257", doi="10.34000/joys.2025.v6.005",
        note="Traces nābhicakra and hṛdayapuṇḍarīka from Āyurveda and early Upaniṣads through the Pātañjalayogaśāstra (1.36, 3.1, 3.29, 3.34) into early Śaiva tantra."),
    "hatley_2007": dict(
        kind="scholarship", authors="Hatley, S.", year=2007, title="Mapping the Esoteric Body in the Islamic Yoga of Bengal",
        venue="History of Religions 46(4):351-368", doi="10.1086/518813",
        note="How Sufi writers in Bengal adopted the yogic subtle-body scheme."),
    "mutze_2025": dict(
        kind="clinical", authors="Mütze C, Mitzinger D, Haller H", year=2025,
        title="Effectiveness of pranayama for mental disorders: a systematic review and meta-analysis of randomized controlled trials",
        venue="Frontiers in Psychiatry 16:1616996", doi="10.3389/fpsyt.2025.1616996",
        note="7 publications on 6 RCTs; symptom severity SMD about -0.27 (intention-to-treat) and -0.35 (per-protocol) versus passive controls; short-term effects only."),
    "netra_tantra": dict(
        kind="primary_text", authors="Anon. (with the Uddyota commentary of Kṣemarāja, early 11th c.)", year=850,
        title="Netratantra, esp. chapter 7 (sūkṣmadhyāna, subtle meditation)", venue="Sanskrit, Kashmir/Nepal; early 9th c. per the Oxford Centre for Hindu Studies seminar abstract",
        note="First text to teach six bodily cakras that the yogi pierces by his own śakti; also lists sixteen ādhāras, three lakṣyas, five vyomas and twelve granthis."),
    "mallik_1954": dict(
        kind="scholarship", authors="Mallik, K. (ed.)", year=1954, title="Siddha-Siddhānta-Paddhati and Other Works of the Nath Yogis",
        venue="Poona Oriental Book House (1953 in some citations)",
        note="Edition and summary: nine cakras (the six plus tālu, nirvāṇa, ākāśa), sixteen ādhāras, three lakṣyas, five vyomas (SSP 2.31)."),
    "jaideva_singh_1979": dict(
        kind="scholarship", authors="Singh, J.", year=1979, title="Vijñānabhairava or Divine Consciousness: A Treasury of 112 Types of Yoga",
        venue="Motilal Banarsidass", note="Glossary and commentary list twelve successively higher centres (kramadvādaśaka)."),
    "enfolding_subtle": dict(
        kind="web", authors="Enfolding.org", year=2023, title="Tantric Subtle Bodies - I (summary of Netratantra ch. 7 and Kṣemarāja)", venue="enfolding.org/tantric-subtle-bodies-i/",
        note="Secondary summary naming the six Netratantra cakras and twelve granthis."),
    "briggs_1938": dict(
        kind="scholarship", authors="Briggs, G. W.", year=1938, title="Gorakhnath and the Kanphata Yogis",
        venue="Y.M.C.A. Publishing House, Calcutta (public-domain scan on archive.org)",
        note="Describes the Śrī Cakra figure (interlocking triangles forming nine cakras, eight- and sixteen-petalled lotuses, a yellow field and four-gated fence) and the separate sense of 'cakra' as a ritual circle (cakra-pūjā); does not itself list the SSP's nine body cakras."),
    "himalayan_institute_web": dict(
        kind="web", authors="Himalayan Institute", year=2024, title="Chakra misconceptions (web article)",
        venue="himalayaninstitute.org/online/", note="Summarises the Gorakṣa-paddhati element map and systems with 3, 4, 5, 9, 11 or 12 centres (Netra Tantra, Abhinavagupta, Siddha-Siddhānta-Paddhati, Vijñāna Bhairava). Secondary source."),
    "wikipedia_chakra": dict(
        kind="web", authors="Wikipedia contributors", year=2026, title="Chakra (article and origins timeline)", venue="en.wikipedia.org/wiki/Chakra",
        note="Secondary, crowd-edited summary; used only for timeline items flagged as such."),
    "satyananda_1984": dict(
        kind="modern_western", authors="Saraswati, Swami Satyananda", year=1984, title="Kundalini Tantra", venue="Bihar School of Yoga, Munger",
        note="The Bihar School presentation that shaped much modern chakra teaching (adds Bindu, Soma and Guru chakras)."),
    "kubjikamata": dict(
        kind="primary_text", authors="Anon. (Kubjikā tradition)", year=1000,
        title="Kubjikāmata-tantra", venue="Sanskrit; c. 10th c.",
        note="Per Sanderson the earliest text to number and name the ādhāra/cakra sequence close to the later six-centre scheme."),
    "hevajra": dict(
        kind="primary_text", authors="Anon. (Buddhist Yoginī tantra)", year=800,
        title="Hevajra Tantra and Caryāgīti (8th c. onward)", venue="Sanskrit/Old Bengali",
        note="Per White (1996) the earliest accounts of cakras as inner energy centres; four cakras (navel, heart, throat, head)."),
    "tantraloka": dict(
        kind="primary_text", authors="Abhinavagupta", year=1000,
        title="Tantrāloka (c. 10th-11th c.)", venue="Sanskrit, Kashmir", note="Non-dual Śaiva synthesis; cakras as phases of consciousness/energy."),
    "prashna_up": dict(
        kind="primary_text", authors="Anon.", year=-400,
        title="Praśna Upaniṣad 3 (the five prāṇa-vāyus)", venue="Sanskrit", note="Early statement of prāṇa/apāna/vyāna/udāna/samāna."),
    "lalita_sahasranama": dict(
        kind="primary_text", authors="Anon.", year=1000,
        title="Lalitā Sahasranāma (name 39 onward places the three granthis)", venue="Sanskrit",
        note="Places Rudra-granthi at Ājñā per the commentarial tradition."),

    # ---- scholarship on history ----
    "white_1996": dict(
        kind="scholarship", authors="White, D. G.", year=1996, title="The Alchemical Body: Siddha Traditions in Medieval India",
        venue="University of Chicago Press"),
    "white_2003": dict(
        kind="scholarship", authors="White, D. G.", year=2003, title="Kiss of the Yoginī: 'Tantric Sex' in its South Asian Contexts",
        venue="University of Chicago Press"),
    "sanderson_2009": dict(
        kind="scholarship", authors="Sanderson, A.", year=2009, title="The Śaiva Age: The Rise and Dominance of Śaivism during the Early Medieval Period",
        venue="In: Einoo, S. (ed.) Genesis and Development of Tantrism, University of Tokyo, pp. 41-350"),
    "mallinson_singleton_2017": dict(
        kind="scholarship", authors="Mallinson, J.; Singleton, M.", year=2017, title="Roots of Yoga",
        venue="Penguin Classics", note="Translated source passages on nāḍīs, cakras, kuṇḍalinī, bandhas."),
    "flood_2006": dict(
        kind="scholarship", authors="Flood, G.", year=2006, title="The Tantric Body: The Secret Tradition of Hindu Religion",
        venue="I. B. Tauris"),
    "singleton_2010": dict(
        kind="scholarship", authors="Singleton, M.", year=2010, title="Yoga Body: The Origins of Modern Posture Practice",
        venue="Oxford University Press"),
    "samuel_2008": dict(
        kind="scholarship", authors="Samuel, G.", year=2008, title="The Origins of Yoga and Tantra: Indic Religions to the Thirteenth Century",
        venue="Cambridge University Press"),
    "samuel_johnston_2013": dict(
        kind="scholarship", authors="Samuel, G.; Johnston, J. (eds.)", year=2013, title="Religion and the Subtle Body in Asia and the West: Between Mind and Body",
        venue="Routledge"),
    "gray_anatomy": dict(
        kind="scholarship", authors="Standring, S. (ed.)", year=2020, title="Gray's Anatomy: The Anatomical Basis of Clinical Practice, 42nd ed.",
        venue="Elsevier", note="Standard reference for the autonomic plexuses (cardiac, coeliac, hypogastric, pharyngeal)."),

    # ---- modern Western chakra system ----
    "leadbeater_1927": dict(
        kind="modern_western", authors="Leadbeater, C. W.", year=1927, title="The Chakras", venue="Theosophical Publishing House, Adyar"),
    "leland_2016": dict(
        kind="scholarship", authors="Leland, K.", year=2016, title="Rainbow Body: A History of the Western Chakra System from Blavatsky to Brennan",
        venue="Ibis Press", note="Best single history of how the rainbow, gland and psychology layers were added."),
    "leland_2017_quest": dict(
        kind="scholarship", authors="Leland, K.", year=2017, title="The Rainbow Body: How the Western Chakra System Came to Be",
        venue="Quest 105(2):25-29 (Theosophical Society in America)"),
    "hills_1977": dict(
        kind="modern_western", authors="Hills, C.", year=1977, title="Nuclear Evolution: Discovery of the Rainbow Body", venue="University of the Trees Press"),
    "judith_1987": dict(
        kind="modern_western", authors="Judith, A.", year=1987, title="Wheels of Life: A User's Guide to the Chakra System", venue="Llewellyn"),
    "brennan_1987": dict(
        kind="modern_western", authors="Brennan, B. A.", year=1987, title="Hands of Light", venue="Bantam"),
    "myss_1996": dict(
        kind="modern_western", authors="Myss, C.", year=1996, title="Anatomy of the Spirit", venue="Harmony Books"),
    "jung_1996": dict(
        kind="modern_western", authors="Jung, C. G. (ed. Shamdasani, S.)", year=1996, title="The Psychology of Kundalini Yoga: Notes of the Seminar Given in 1932",
        venue="Princeton University Press"),
    "motoyama_1981": dict(
        kind="modern_western", authors="Motoyama, H.", year=1981, title="Theories of the Chakras: Bridge to Higher Consciousness",
        venue="Theosophical Publishing House", note="Instrument recordings at chakra sites; not independently replicated."),
    "hunt_1996": dict(
        kind="modern_western", authors="Hunt, V. V.", year=1996, title="Infinite Mind: Science of the Human Vibrations of Consciousness",
        venue="Malibu Publishing", note="Surface-electrode 'aura' recordings; not independently replicated."),
    "moga_2022": dict(
        kind="review", authors="Moga, M.", year=2022, title="Is there scientific evidence for chakras?",
        venue="International Journal of Healing and Caring 22(2):39-45",
        note="Narrative review (16 PubMed hits). Weak: relies on unreplicated instrument studies; low-tier venue."),

    # ---- clinical & physiology (all DOIs verified against Crossref) ----
    "kalyani_2011": dict(
        kind="clinical", authors="Kalyani BG, Venkatasubramanian G, Arasappa R, Rao NP, Kalmady SV, Behere RV, Rao H, Vasudev MK, Gangadhar BN",
        year=2011, title="Neurohemodynamic correlates of 'OM' chanting: A pilot functional magnetic resonance imaging study",
        venue="International Journal of Yoga 4(1):3-6", doi="10.4103/0973-6131.78171",
        note="n=12 pilot; reported limbic deactivation during OM chanting vs. a control sound."),
    "zaccaro_2018": dict(
        kind="clinical", authors="Zaccaro A, Piarulli A, Laurino M, Garbella E, Menicucci D, Neri B, Gemignani A", year=2018,
        title="How Breath-Control Can Change Your Life: A Systematic Review on Psycho-Physiological Correlates of Slow Breathing",
        venue="Frontiers in Human Neuroscience 12:353", doi="10.3389/fnhum.2018.00353"),
    "russo_2017": dict(
        kind="clinical", authors="Russo MA, Santarelli DM, O'Rourke D", year=2017,
        title="The physiological effects of slow breathing in the healthy human", venue="Breathe 13(4):298-309", doi="10.1183/20734735.009817"),
    "jayawardena_2020": dict(
        kind="clinical", authors="Jayawardena R, Ranasinghe P, Ranawaka H, Gamage N, Dissanayake D, Misra A", year=2020,
        title="Exploring the therapeutic benefits of Pranayama (yogic breathing): A systematic review",
        venue="International Journal of Yoga 13(2):99-110", doi="10.4103/ijoy.IJOY_37_19"),
    "gerritsen_band_2018": dict(
        kind="review", authors="Gerritsen RJS, Band GPH", year=2018,
        title="Breath of Life: The Respiratory Vagal Stimulation Model of Contemplative Activity",
        venue="Frontiers in Human Neuroscience 12:397", doi="10.3389/fnhum.2018.00397", note="A model/hypothesis paper, not a trial."),
    "bernardi_2001": dict(
        kind="clinical", authors="Bernardi L, Sleight P, Bandinelli G, Cencetti S, Fattorini L, Wdowczyc-Szulc J, Lagi A", year=2001,
        title="Effect of rosary prayer and yoga mantras on autonomic cardiovascular rhythms: comparative study",
        venue="BMJ 323(7327):1446-1449", doi="10.1136/bmj.323.7327.1446"),
    "weitzberg_2002": dict(
        kind="clinical", authors="Weitzberg E, Lundberg JON", year=2002, title="Humming Greatly Increases Nasal Nitric Oxide",
        venue="American Journal of Respiratory and Critical Care Medicine 166(2):144-145", doi="10.1164/rccm.200202-138BC"),
    "cramer_2018": dict(
        kind="clinical", authors="Cramer H, Lauche R, Anheyer D, Pilkington K, de Manincor M, Dobos G, Ward L", year=2018,
        title="Yoga for anxiety: A systematic review and meta-analysis of randomized controlled trials",
        venue="Depression and Anxiety 35(9):830-843", doi="10.1002/da.22762"),
    "vollbehr_2018": dict(
        kind="clinical", authors="Vollbehr NK, Bartels-Velthuis AA, Nauta MH, Castelein S, Steenhuis LA, Hoenders HJR, Ostafin BD", year=2018,
        title="Hatha yoga for acute, chronic and/or treatment-resistant mood and anxiety disorders: A systematic review and meta-analysis",
        venue="PLoS ONE 13(10):e0204925", doi="10.1371/journal.pone.0204925"),
    "simon_2021": dict(
        kind="clinical", authors="Simon NM, Hofmann SG, Rosenfield D, Hoeppner SS, Hoge EA, Bui E, Khalsa SBS", year=2021,
        title="Efficacy of Yoga vs Cognitive Behavioral Therapy vs Stress Education for the Treatment of Generalized Anxiety Disorder",
        venue="JAMA Psychiatry 78(1):13-20", doi="10.1001/jamapsychiatry.2020.2496",
        note="RCT n=226. Kundalini yoga 54% responders vs stress education 33% at 12 wk; CBT 71%; yoga not shown non-inferior to CBT."),
    "shannahoff_2004": dict(
        kind="clinical", authors="Shannahoff-Khalsa DS", year=2004,
        title="An Introduction to Kundalini Yoga Meditation Techniques That Are Specific for the Treatment of Psychiatric Disorders",
        venue="Journal of Alternative and Complementary Medicine 10(1):91-101", doi="10.1089/107555304322849011",
        note="Descriptive/clinical-experience paper; not a controlled trial."),
    "brown_gerbarg_2005": dict(
        kind="clinical", authors="Brown RP, Gerbarg PL", year=2005,
        title="Sudarshan Kriya Yogic Breathing in the Treatment of Stress, Anxiety, and Depression: Part I-Neurophysiologic Model",
        venue="Journal of Alternative and Complementary Medicine 11(1):189-201", doi="10.1089/acm.2005.11.189", note="Model paper."),
    "farb_2015": dict(
        kind="review", authors="Farb N, Daubenmier J, Price CJ, Gard T, Kerr C, Dunn BD, Klein AC, Paulus MP, Mehling WE", year=2015,
        title="Interoception, contemplative practice, and health", venue="Frontiers in Psychology 6:763", doi="10.3389/fpsyg.2015.00763"),
    "mehling_2012": dict(
        kind="tool", authors="Mehling WE, Price C, Daubenmier JJ, Acree M, Bartmess E, Stewart A", year=2012,
        title="The Multidimensional Assessment of Interoceptive Awareness (MAIA)", venue="PLoS ONE 7(11):e48230", doi="10.1371/journal.pone.0048230"),
    "jain_mills_2010": dict(
        kind="review", authors="Jain S, Mills PJ", year=2010, year_alt=2009,
        title="Biofield Therapies: Helpful or Full of Hype? A Best Evidence Synthesis",
        venue="International Journal of Behavioral Medicine 17(1):1-16", doi="10.1007/s12529-009-9062-4"),
    "rubik_2015": dict(
        kind="review", authors="Rubik B, Muehsam D, Hammerschlag R, Jain S", year=2015,
        title="Biofield Science and Healing: History, Terminology, and Concepts",
        venue="Global Advances in Health and Medicine 4(1_suppl)", doi="10.7453/gahmj.2015.038.suppl"),
    "rosa_1998": dict(
        kind="clinical", authors="Rosa L, Rosa E, Sarner L, Barrett S", year=1998, title="A Close Look at Therapeutic Touch",
        venue="JAMA 279(13):1005-1010", doi="10.1001/jama.279.13.1005",
        note="21 practitioners could not detect a hand held near theirs better than chance (44% correct vs 50% expected)."),
    "milan_2012": dict(
        kind="clinical", authors="Milán EG, Iborra O, Hochel M, Rodríguez Artacho MA, Delgado-Pastor LC, Salazar E, González-Hernández A", year=2012,
        title="Auras in mysticism and synaesthesia: A comparison", venue="Consciousness and Cognition 21(1):258-268",
        doi="10.1016/j.concog.2011.11.010", note="Compared aura reports of self-described mystics with synaesthesia; supports a perceptual (synaesthesia-type) account rather than a detected field."),
    "lindahl_2017": dict(
        kind="safety", authors="Lindahl JR, Fisher NE, Cooper DJ, Rosen RK, Britton WB", year=2017,
        title="The varieties of contemplative experience: A mixed-methods study of meditation-related challenges in Western Buddhists",
        venue="PLoS ONE 12(5):e0176239", doi="10.1371/journal.pone.0176239"),
    "farias_2020": dict(
        kind="safety", authors="Farias M, Maraldi E, Wallenkampf KC, Lucchetti G", year=2020,
        title="Adverse events in meditation practices and meditation-based therapies: a systematic review",
        venue="Acta Psychiatrica Scandinavica 142(5):374-393", doi="10.1111/acps.13225"),
    "cramer_2013_ae": dict(
        kind="safety", authors="Cramer H, Krucoff C, Dobos G", year=2013,
        title="Adverse Events Associated with Yoga: A Systematic Review of Published Case Reports and Case Series",
        venue="PLoS ONE 8(10):e75515", doi="10.1371/journal.pone.0075515"),
    "greyson_1993": dict(
        kind="safety", authors="Greyson B", year=1993, title="The Physio-Kundalini Syndrome and Mental Illness",
        venue="Journal of Transpersonal Psychology 25(1):43-58"),
    "dsm5_2013": dict(
        kind="safety", authors="American Psychiatric Association", year=2013, title="Diagnostic and Statistical Manual of Mental Disorders, 5th ed.",
        venue="APA Publishing", note="'Religious or spiritual problem' is a non-disorder clinical focus (Z-code) - relevant to spiritual-emergence distress."),
}

SCHOOL_BOOKS = {
    "bihar": "Saraswati, Swami Satyananda (1984) Kundalini Tantra, Bihar School of Yoga; Nityabodhananda (series on individual chakras), Yoga Publications Trust.",
    "himalayan": "Himalayan Academy, Merging with Śiva (Satguru Sivaya Subramuniyaswami) — Śaiva Siddhānta-influenced chakra list with lokas.",
}


def get_ref(key: str) -> dict:
    ref = REFERENCES.get(key)
    if ref is None:
        raise KeyError(f"unknown reference key {key!r}")
    return {"key": key, **ref}


def format_ref(key: str) -> str:
    r = REFERENCES[key]
    s = f"{r['authors']} ({r['year']}). {r['title']}. {r['venue']}"
    if r.get("doi"):
        s += f". doi:{r['doi']}"
    return s
