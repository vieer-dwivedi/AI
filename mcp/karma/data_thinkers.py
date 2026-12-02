"""Thinkers, teachers and researchers, with what each contributed on karma and rebirth. Dates are conventional/approximate where marked."""

from kb_engine import E


def P(slug, name, dates, summary, body, traditions, related, sources=(), tags=(), aliases=(), confidence="scholarly_consensus"):
    return E("person_" + slug, "thinker", f"{name} ({dates})", summary, body, traditions=traditions,
             tags=("person",) + tuple(tags), aliases=(name,) + tuple(aliases), related=related, sources=sources, confidence=confidence)


ENTRIES = [
    P("buddha", "The Buddha (Siddhartha Gautama)", "5th c. BCE; dates debated",
      "Taught kamma as intention, rebirth without a permanent self, and a path to end both.",
      """His discourses define kamma as volition, warn against determinism (Sivaka Sutta), classify typical results (MN 135-136), and teach dependent
      origination. The accounts of the night of awakening make recollection of past lives and the divine eye (beings reappearing by kamma)
      the first two knowledges. Dates: tradition 563-483 BCE; some scholars place his death a century or so later.""",
      ("buddhism_early",), ("buddhist_karma_intention", "kamma_not_determinism", "dependent_origination"), ("an_6_63", "sn_36_21", "gombrich1996"), ("buddha", "gautama"), "textual"),
    P("mahavira", "Mahavira", "traditionally 599-527 BCE; modern estimates later",
      "The 24th Jain tirthankara, systematiser of the doctrine of karma as matter and of ahimsa.",
      """A contemporary of the Buddha who taught that all living things have souls bound by karma and that liberation is by restraint and austerity;
      Parshva is held to be his predecessor. The Jain canon (Acaranga) preserves early teaching on non-violence. Buddhist texts report debates
      with the Niganthas about his teaching (MN 101).""",
      ("jainism",), ("jain_asrava_bandha", "mn_101_devadaha_critique", "jain_samvara_nirjara"), ("acaranga", "jaini1979", "dundas2002"), ("vardhamana", "mahavir")),
    P("yajnavalkya", "Yajnavalkya", "Upanishadic sage; legendary",
      "The Upanishadic sage who teaches that what survives death is karma and that the one without desire is liberated.",
      """Speaker of the Yajnavalkya cycle in the Brihadaranyaka Upanishad: his dialogue with Artabhaga (3.2.13), his teaching of the self to King Janaka and to his
      wife Maitreyi, and the passages on desire (4.4). A different, later Yajnavalkya is the author of the law-book Yajnavalkya Smriti.""",
      ("vedic", "advaita"), ("yajnavalkya_artabhaga", "jivanmukti"), ("bau", "britannica_upanishads")),
    P("patanjali", "Patanjali", "author of the Yoga Sutras; date uncertain (c. 200 BCE-400 CE)",
      "Systematised classical Yoga, including the kleshas and the karmashaya with its three fruits.",
      """Identity and date are uncertain; the Yoga Sutras are the root text of the Yoga school. They analyse the roots of karma in the afflictions and the
      ways in which impressions ripen, and teach that the yogi's action is of a fourth kind that leaves no seed.""",
      ("samkhya_yoga",), ("yoga_karmashaya_three_fruits", "yoga_kleshas", "samskara_vasana"), ("yogasutra", "yoga_sutra_bhasya"), ("patanjali",), "scholarly_consensus"),
    P("shankara", "Adi Shankara", "traditionally 788-820 CE; dates debated",
      "Advaita Vedanta's systematiser: karma belongs to ignorance, liberation by knowledge, the jivanmukta lives on by prarabdha.",
      """In his Brahmasutra commentary he defends scripture-based non-dualism, argues that action cannot produce moksha, and explains the liberated
      person's continued life by prarabdha karma. He treats the gods' and Ishvara's role in dispensing results as part of the empirical order.""",
      ("advaita",), ("advaita", "karma_three_kinds_hindu", "jivanmukti"), ("shankara_bs",), ("shankaracharya", "sankara")),
    P("ramanuja", "Ramanuja", "traditionally 1017-1137",
      "Founder of Vishishtadvaita: karma binds, God's grace releases; prapatti (surrender) is the means.",
      """His Sri Bhashya argues that the soul and matter are real attributes of God, that devotion (bhakti) is the means to release, and that God removes
      accumulated karma for those who surrender. His school's later split on the role of effort (monkey and cat) is a classic topic.""",
      ("vishishtadvaita",), ("karma_and_grace_theistic", "moksha_in_hindu_schools"), ("ramanuja",), ("ramanujacharya",)),
    P("madhva", "Madhva (Madhvacharya)", "traditionally 1238-1317; dates debated",
      "Founder of Dvaita: eternal difference of souls and God and a graded hierarchy of souls.",
      """His doctrine of three classes of souls, those fit for liberation, those who cycle eternally, and those fit for darkness, is a unique position in
      Indian thought and a test case for the theodicy of karma.""",
      ("dvaita",), ("dvaita", "problem_of_evil_and_karma"), ("madhva",), ("madhvacharya", "ananda tirtha"), "tradition_internal"),
    P("nagarjuna", "Nagarjuna", "c. 150-250 CE",
      "Madhyamaka philosopher who treated karma and its results as dependently arisen and empty.",
      """His Mulamadhyamakakarika devotes ch. 17 to karma, accepts it conventionally, and uses the 'unperishing' and the debt-note image to explain how
      deeds and results connect without an inherent self.""",
      ("mahayana",), ("karma_madhyamaka",), ("mmk",), ("nagarjuna",)),
    P("vasubandhu", "Vasubandhu", "4th-5th c. CE",
      "Wrote the Abhidharmakosa (karma, intermediate state) and later developed Yogacara thought.",
      """The Abhidharmakosa sets out the Sarvastivada system critically from a Sautrantika viewpoint, including its account of karma as intention
      and of the intermediate state; later works support the storehouse consciousness.""",
      ("mahayana",), ("abhidharma_karma_vasubandhu", "alaya_vijnana_seeds", "bardo_antarabhava_debate"), ("akb",), ("vasubandhu",)),
    P("buddhaghosa", "Buddhaghosa", "5th c. CE",
      "Sri Lankan commentator who systematised Theravada doctrine in the Visuddhimagga.",
      """The Visuddhimagga's chapter on kamma and its results gives the standard classification by function, weight, time and plane, and the three-life
      reading of dependent origination.""",
      ("theravada",), ("kamma_classification_theravada", "dependent_origination", "five_niyamas"), ("visuddhimagga",), ("buddhaghosa",)),
    P("umasvati", "Umasvati (Umaswami)", "c. 2nd-5th c. CE",
      "Author of the Tattvartha Sutra, the shared Jain doctrinal text.",
      """The Tattvartha Sutra summarises Jain metaphysics: the tattvas, the eight karmas, influx, bondage, stoppage and shedding. Digambaras and
      Svetambaras both claim it, though they differ on the author's affiliation.""",
      ("jainism",), ("jain_tattvas", "jain_eight_karmas"), ("tattvartha",), ("umaswami", "umasvami")),
    P("tsongkhapa", "Tsongkhapa", "1357-1419",
      "Founder of the Gelug school; his Lamrim Chenmo gives the standard Tibetan account of karma and the stages of the path.",
      """He follows Candrakirti's Madhyamaka and the four principles of karma, ten nonvirtues and the practice of purification; his teaching on a
      conventional 'mere' continuation of karma without a storehouse consciousness is a feature of Gelug thought.""",
      ("vajrayana",), ("lamrim_karma_four_principles", "karma_madhyamaka", "four_opponent_powers"), ("lamrim",), ("je tsongkhapa", "tsong kha pa")),
    P("karma_lingpa", "Karma Lingpa", "1326-1386",
      "The Tibetan treasure-revealer (terton) credited with revealing the Bardo Thodol.",
      """He is traditionally regarded as discovering the cycle of teachings containing the Bardo Thodol, attributed to Padmasambhava, in the
      14th century.""",
      ("vajrayana",), ("bardo_thodol_text", "six_bardos"), ("bardo", "cuevas2003"), ("karma lingpa",), "historical_fact"),
    P("guru_nanak", "Guru Nanak", "1469-1539",
      "Founder of Sikhism: karma under God's order, liberation by grace, honest work, sharing and remembrance of the Name.",
      """In the Japji and other hymns he places karma under hukam, rejects birth-status and ritual purity, and teaches liberation in life
      (jivanmukti).""",
      ("sikhism",), ("karma_and_grace_sikh", "sikh_seva_simran_practice"), ("ggs", "eos"), ("nanak",)),
    P("plato", "Plato", "c. 428-348 BCE",
      "Philosopher whose Phaedo, Republic, Phaedrus and Timaeus give the most influential Greek account of the soul's survival and rebirth.",
      """He supplies arguments (cyclical, recollection) and myths (Er) in which souls are judged and choose new lives, with the chooser responsible and
      forgetfulness at birth. Scholars debate how literally he held the details.""",
      ("greek",), ("plato_phaedo_arguments", "plato_myth_of_er"), ("plato_phaedo", "plato_republic", "plato_timaeus_phaedrus"), ("plato",)),
    P("origen", "Origen of Alexandria", "c. 184-253 CE",
      "Christian theologian who taught pre-existence of souls and rejected transmigration.",
      """In De Principiis he explains inequality of births by pre-existence and a fall; he explicitly rejects transmigration into bodies. His
      views on pre-existence and universal restoration were later condemned.""",
      ("christianity", "greek"), ("origen_preexistence", "myth_553_council"), ("origen", "schlesinger2016"), ("origen",)),
    P("luria", "Isaac Luria (the Ari)", "1534-1572",
      "Safed Kabbalist whose system, recorded by Hayyim Vital, made gilgul central.",
      """Teaching survives mainly through Vital's Sha'ar ha-Gilgulim. Souls return to repair sins and complete commandments, and Luria was said to know their
      past lives.""",
      ("judaism_kabbalah",), ("gilgul_lurianic", "ibbur_dybbuk"), ("shaar_gilgulim", "scholem1974"), ("ari", "hayyim vital", "arizal"), "tradition_internal"),
    P("blavatsky", "Helena P. Blavatsky", "1831-1891",
      "Co-founder of the Theosophical Society; made karma and reincarnation central to modern Western esotericism.",
      """Her early Isis Unveiled (1877) treats reincarnation as exceptional; The Secret Doctrine (1888) presents it as general law with karma.""",
      ("modern_esoteric",), ("theosophy_karma_reincarnation",), ("blavatsky",), ("blavatsky", "hpb"), "historical_fact"),
    P("kardec", "Allan Kardec (Hippolyte Rivail)", "1804-1869",
      "Founder of Spiritism, which teaches progressive reincarnation and is strongest in Brazil.",
      """The Spirits' Book (1857) systematises communications from spirits into a doctrine of repeated lives for moral progress.""",
      ("modern_esoteric",), ("spiritism_kardec",), ("kardec",), ("kardec", "rivail"), "historical_fact"),
    P("steiner", "Rudolf Steiner", "1861-1925",
      "Founder of Anthroposophy, which teaches repeated earth lives shaped by karma.",
      """His lecture cycles claim detailed karmic connections between lives; Waldorf education, anthroposophic medicine and the Christian Community reflect his ideas.""",
      ("modern_esoteric",), ("anthroposophy_steiner",), ("steiner",), ("steiner",), "modern_interpretation"),
    P("stevenson", "Ian Stevenson", "1918-2007",
      "Psychiatrist at the University of Virginia who spent four decades investigating children's reports of previous lives.",
      """He published the 1960 review, Twenty Cases (1966), the four-volume Cases of the Reincarnation Type, Reincarnation and Biology (1997) and European Cases
      (2003). Praised for documentation and criticised for method and interpretation.""",
      ("science_secular",), ("stevenson_cases_overview", "cases_critique_methodology", "birthmark_cases"), ("stevenson1960", "stevenson1966", "stevenson1975", "stevenson1997"), ("stevenson",), "empirical_claim"),
    P("tucker", "Jim B. Tucker", "child psychiatrist, University of Virginia",
      "Continued Stevenson's programme, with Life Before Life (2005) and Return to Life (2013).",
      """He summarises patterns in cases, studies American cases and works on the archive of more than 2,500 cases at the Division of Perceptual Studies.""",
      ("science_secular",), ("stevenson_cases_overview", "case_features_patterns", "american_cases_leininger"), ("tucker2005", "tucker2008", "tucker2013", "uva_dops"), ("tucker",), "empirical_claim"),
    P("edwards", "Paul Edwards", "1923-2004",
      "Philosopher whose Reincarnation: A Critical Examination (1996) is the most thorough sceptical critique.",
      """He argues that the empirical and conceptual case for reincarnation fails, and criticises Stevenson's methods and interpretations in detail.""",
      ("science_secular",), ("cases_critique_methodology", "mind_body_and_rebirth"), ("edwards1996",), ("edwards",), "empirical_critique"),
    P("parfit", "Derek Parfit", "1942-2017",
      "Philosopher of personal identity whose reductionism is often compared with the Buddhist no-self view.",
      """Reasons and Persons (1984) argues that personal identity is not what matters, which changes how rebirth questions are framed.""",
      ("science_secular",), ("personal_identity_problem", "anatta_and_rebirth"), ("parfit1984",), ("parfit",)),
    P("hick", "John Hick", "1922-2012",
      "Philosopher of religion who discussed rebirth and karma in a pluralist eschatology (Death and Eternal Life, 1976).",
      """He examined memory, identity and the moral logic of repeated lives and the problem of evil, and proposed that continuity may be maintained
      without memory.""",
      ("science_secular",), ("personal_identity_problem", "problem_of_memory_and_justice"), ("hick1976",), ("hick",)),
    P("weber", "Max Weber", "1864-1920",
      "Sociologist who described the karma-rebirth doctrine as a highly consistent theodicy in The Religion of India.",
      """He analysed how karma justified social order and served as a response to the problem of suffering.""",
      ("science_secular",), ("problem_of_evil_and_karma", "caste_and_karma_critique"), ("weber1958",), ("weber",)),
    P("ambedkar", "B. R. Ambedkar", "1891-1956",
      "Jurist and leader of the Dalit movement who rejected karma as justification of caste and reconstructed Buddhism (Navayana).",
      """Converted to Buddhism at Nagpur on 14 October 1956 with a mass following and wrote The Buddha and His Dhamma (1957). Scholars differ on how fully he
      rejected karma and rebirth, but he rejected their use to explain social suffering.""",
      ("modern_movements",), ("caste_and_karma_critique", "secular_buddhist_karma"), ("ambedkar1957",), ("ambedkar",), "modern_interpretation"),
    P("vivekananda", "Swami Vivekananda", "1863-1902",
      "Neo-Vedanta teacher who made karma-yoga (selfless work) a global teaching.",
      """His 1896 lectures on Karma-Yoga present work as worship and detachment as strength.""",
      ("modern_movements", "advaita"), ("karma_yoga_nishkama",), ("vivekananda_karma",), ("vivekananda",), "modern_interpretation"),
    P("aurobindo", "Sri Aurobindo", "1872-1950",
      "Philosopher-yogi who read rebirth as the soul's evolution through a psychic being.",
      """In The Problem of Rebirth he argues for evolution of the soul across lives and rejects the idea of a fixed escape from the world.""",
      ("modern_movements",), ("daiva_vs_purushartha",), ("aurobindo_rebirth",), ("aurobindo",), "modern_interpretation"),
    P("ramana", "Ramana Maharshi", "1879-1950",
      "South Indian sage who taught self-enquiry and discussed fate, free will and prarabdha.",
      """His recorded talks hold that the question of free will belongs to the one who thinks he is the doer.""",
      ("modern_movements", "advaita"), ("ramana_fate_free_will", "karma_three_kinds_hindu"), ("ramana",), ("ramana", "sri ramana"), "modern_interpretation"),
    P("dalai_lama", "The 14th Dalai Lama (Tenzin Gyatso)", "b. 1935",
      "Tibetan Buddhist leader who teaches karma and rebirth, supports dialogue with science and has stated plans for the succession.",
      """Author of The Universe in a Single Atom (2005) and Advice on Dying (2002); on 2 July 2025 he affirmed that the institution will continue and that the
      Gaden Phodrang Trust has sole authority to recognise his reincarnation.""",
      ("vajrayana", "modern_movements"), ("dalai_lama_science_and_rebirth", "tulku_system"), ("dalai_lama2005", "dalai_lama2002", "dalai_lama_statement2025"), ("dalai lama", "tenzin gyatso"), "historical_fact"),
    P("thich_nhat_hanh", "Thich Nhat Hanh", "1926-2022",
      "Vietnamese Zen teacher who taught continuation without a separate self.",
      """In No Death, No Fear (2002) he describes continuation in many forms and de-emphasises a transmigrating self.""",
      ("modern_movements", "mahayana"), ("secular_buddhist_karma", "anatta_and_rebirth"), ("nhat_hanh2002",), ("thich nhat hanh", "nhat hanh"), "modern_interpretation"),
]
