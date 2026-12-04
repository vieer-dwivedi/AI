"""Jyotiṣa (Hindu astrology) correlations with the three karmas.

EVERY mapping carries a `status`:
  classical     – a recognised doctrine or house/planet signification in the classical Jyotiṣa corpus
  interpretive  – widely taught as a reading of the triad, but not clearly stated in classical texts
  synthesis     – a mapping proposed in this server to line up Yoga Sūtra 2.13 with standard Jyotiṣa topics
These are traditional reading frames. They are not empirically validated predictions.
"""

DISCLAIMER = (
    "Jyotiṣa correlations here are traditional reading frames, not validated predictions. Do not use them to make medical, legal, "
    "financial or life-or-death decisions, and do not use them to tell anyone their suffering was 'deserved'. This server supplies the "
    "interpretive framework only; it does not compute charts (use a chart/daśā server for computation)."
)

MAPPINGS: list[dict] = [
    {"id": "natal-chart-prarabdha", "aspect": "Natal chart (D1/rāśi) as a whole", "maps_to": "prarabdha", "status": "interpretive",
     "how": "The chart cast for the moment of birth is read as a map of the conditions this embodiment starts with — the 'imprint of prārabdha' in modern teaching.",
     "classical_basis": "Jyotiṣa is described in some classical and modern introductions as the study of karma-phala; the identification chart = prārabdha is a pedagogical shorthand.",
     "caution": "Does not decide every event; kriyamāṇa still acts within it.",
     "sources": ["jyotisha-modern", "bphs"]},
    {"id": "yoga-sutra-2-13-mapping", "aspect": "Jāti–āyus–bhoga (YS 2.13) lined up with chart topics", "maps_to": "prarabdha", "status": "synthesis",
     "how": "Jāti (conditions of birth) ↔ lagna, Moon, 4th and 9th as family/background; āyus (span of life) ↔ the classical āyurdāya analysis (8th house/lord, Saturn as longevity karaka, lagna lord); bhoga (experience) ↔ house significations unfolding through daśā.",
     "classical_basis": "YS 2.13 is classical; āyurdāya is a classical Jyotiṣa topic; the line-up itself is a synthesis proposed by this server.",
     "caution": "Longevity predictions are ethically sensitive and unreliable; avoid stating lifespans.",
     "sources": ["yoga-sutra", "bphs"]},
    {"id": "dasha-timing", "aspect": "Daśā (e.g., Vimśottarī) as timing of ripening", "maps_to": "prarabdha", "status": "interpretive",
     "how": "Daśā sequences are taught as the order in which the chart's promises ripen, i.e. the unfolding of prārabdha through time.",
     "classical_basis": "BPHS emphasises Vimśottarī and other daśās; the 'prārabdha unfolding' language is interpretive.",
     "caution": "Timing windows are tendencies; how they are met is kriyamāṇa.",
     "sources": ["bphs", "jyotisha-modern"]},
    {"id": "d60-sanchita", "aspect": "Ṣaṣṭyaṃśa (D60) divisional chart", "maps_to": "sanchita", "status": "interpretive",
     "how": "Each sign is divided into sixty parts of 30 arc-minutes, each with a name and quality; the D60 is read as a fine-grained layer of 'past-life residue', i.e. sañcita.",
     "classical_basis": "BPHS gives the sixty names and weights the Ṣaṣṭyaṃśa in varga strength; the explicit 'D60 = sañcita' reading is a later tradition and the classical text does not use the triad vocabulary.",
     "caution": "Birth-time sensitivity: the ascendant advances about one degree per four minutes, so one D60 part (0°30′) corresponds to roughly two minutes of birth time; unrectified times make D60 readings unreliable.",
     "sources": ["bphs", "jyotisha-modern"]},
    {"id": "fifth-ninth-merit", "aspect": "5th and 9th houses and lords", "maps_to": "sanchita", "status": "classical",
     "how": "The 5th (pūrva-puṇya, accumulated merit, intelligence, children) and 9th (bhāgya, dharma, fortune) are read as showing the stored merit now available.",
     "classical_basis": "Standard house significations (pūrva-puṇya for the 5th; bhāgya/dharma for the 9th) across the classical corpus; linking them to sañcita is interpretive.",
     "caution": "House meanings are traditional; they do not quantify merit.",
     "sources": ["bphs", "jyotisha-modern"]},
    {"id": "saturn-karma", "aspect": "Saturn (Śani)", "maps_to": "prarabdha", "status": "classical",
     "how": "Śani is the karaka of karma, discipline, delay and duration; a Purāṇic tradition makes him lord of karma and justice. In practice Saturnine periods are read as times when stored results ripen and conduct is tested.",
     "classical_basis": "Śani as karma-kāraka is standard; Purāṇic role as lord of karma and justice noted in reference works.",
     "caution": "Saturn periods are not punishments; the reading is thematic.",
     "sources": ["wikipedia-karma-hinduism", "bphs"]},
    {"id": "nodes-karmic-axis", "aspect": "Rāhu–Ketu axis", "maps_to": "sanchita", "status": "interpretive",
     "how": "Ketu is read as what the soul already carries and tends to detach from (past skills, moksha); Rāhu as the appetite to be worked on in this life.",
     "classical_basis": "Ketu as mokṣa-kāraka is traditional; the 'past-life skills vs future hunger' wording is mostly modern.",
     "caution": "Popular 'past-life' narratives about nodes are not classical doctrine.",
     "sources": ["jyotisha-modern"]},
    {"id": "atmakaraka", "aspect": "Ātmakāraka and Kārakāṁśa (Jaimini)", "maps_to": "sanchita", "status": "classical",
     "how": "In the Jaimini system the planet with the highest degree is the ātmakāraka, indicating the soul's central lesson or desire; its navāṁśa position (kārakāṁśa) is used to read the soul's inclination.",
     "classical_basis": "Jaimini Sūtras; reading it as the sañcita 'theme' is interpretive.",
     "caution": "Jaimini and Parāśari methods differ; do not mix without care.",
     "sources": ["jyotisha-modern"]},
    {"id": "upachaya-effort", "aspect": "Upacaya houses (3, 6, 10, 11) and the 10th (karma-bhāva)", "maps_to": "kriyamana", "status": "classical",
     "how": "Upacaya houses are those said to improve with time and effort; the 10th is the house of action and vocation. They are read as the fields where kriyamāṇa/puruṣakāra pays.",
     "classical_basis": "Upacaya house classification is standard in classical Jyotiṣa.",
     "caution": "Improvement is a tendency, not a guarantee.",
     "sources": ["bphs", "jyotisha-modern"]},
    {"id": "poorvajanma-shapa", "aspect": "Past-life curses and their remedies (BPHS chapters)", "maps_to": "sanchita", "status": "classical",
     "how": "BPHS has chapters that read afflictions (childlessness, obstacles) as the results of past-life curses or neglect (e.g., of a serpent, ancestors, mother, brother, a brāhmaṇa or spouse) and prescribes expiations — an application of the 'karma as stored cause' idea.",
     "classical_basis": "BPHS (chapter numbers vary by edition; verify).",
     "caution": "Fear-based use of these chapters is a common abuse; counsel should be proportionate and not coercive.",
     "sources": ["bphs"]},
    {"id": "dridha-adridha-jyotisha", "aspect": "Dṛḍha / adṛḍha karma classification", "maps_to": "prarabdha", "status": "interpretive",
     "how": "Results are classed as firm (dṛḍha), soft (adṛḍha) or mixed; remedies and effort are said to act on the soft classes.",
     "classical_basis": "Presented in modern Jyotiṣa pedagogy; classical source not verified in this build.",
     "caution": "No way to verify the class of a given event in advance.",
     "sources": ["jyotisha-modern"]},
    {"id": "transits-triggers", "aspect": "Gocara (transits)", "maps_to": "kriyamana", "status": "interpretive",
     "how": "Transits are read as present conditions that trigger or colour what the daśā and chart already indicate; how one acts under them is kriyamāṇa.",
     "classical_basis": "Gocara is a classical system; the triad mapping is interpretive.",
     "caution": "Transits are not causes of events in any proven sense.",
     "sources": ["jyotisha-modern"]},
    {"id": "upaya-remedies", "aspect": "Upāyas (mantra, pūjā, dāna, vrata, seva)", "maps_to": "kriyamana", "status": "classical",
     "how": "Remedies are by definition present action; they are taught as acting on soft karma (and as shaping the mind's response to firm karma).",
     "classical_basis": "BPHS has remedial chapters; many are preceded by the same prāyaścitta idea in dharmaśāstra.",
     "caution": "Remedies should never replace medical or legal help or cost more than a person can afford.",
     "sources": ["bphs", "jyotisha-modern"]},
]

CHECKLIST: list[dict] = [
    {"step": 1, "title": "Check the birth time first", "detail": "The ascendant advances roughly one degree every four minutes. D60 parts are 30 arc-minutes, so about two minutes of error shifts the D60 lagna. If the time is uncertain, do not lean on D60 or on the exact daśā start dates."},
    {"step": 2, "title": "Read the frame (prārabdha)", "detail": "Look at the whole D1: lagna, lagna lord, Moon, the 4th and 9th for background, the 8th/lagna lord for the longevity topic — read as conditions, not as verdicts."},
    {"step": 3, "title": "Check merit indicators (sañcita-ish)", "detail": "5th and 9th houses and lords; Jupiter as natural karaka of fortune. Treat as tendencies to look for, not a measure of stored merit."},
    {"step": 4, "title": "Note the karmic themes", "detail": "Saturn's condition; Rāhu–Ketu axis; the ātmakāraka if you use Jaimini. Keep Parāśari and Jaimini methods separate."},
    {"step": 5, "title": "Locate the daśā", "detail": "Which period is running and what houses/planets it activates — the timing frame for ripening. Compute with a daśā server; do not estimate dates by hand."},
    {"step": 6, "title": "Identify the open fields (kriyamāṇa)", "detail": "Upacaya houses (3, 6, 10, 11) and the 10th: areas where effort tends to pay with time."},
    {"step": 7, "title": "Optional finer layer (D60)", "detail": "Only with a rectified birth time. Read as a nuance on the chart's indications, not as a past-life story."},
    {"step": 8, "title": "Counsel responsibly", "detail": "State possibilities rather than certainties, avoid predictions of death or serious illness, refrain from fear-based remedies, and refer medical/legal/financial questions to professionals."},
]

CROSS_REFERENCE_NOTE = (
    "This server provides the interpretive framework. For computation, use chart/daśā/transit servers (for example the dasha, kp, transit, shodasha and pastlife MCP "
    "servers that sit beside this one in /mcp, if you run them) and bring their output back here for reading in the karma lens."
)
