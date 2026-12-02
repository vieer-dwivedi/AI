"""Narratives from the tradition used to illustrate the three karmas. Each states its textual basis and confidence."""

STORIES: list[dict] = [
    {
        "id": "dasharatha-shravana", "title": "Daśaratha and the curse of Śravaṇa's parents", "source_work": "ramayana", "location": "Vālmīki Rāmāyaṇa, Ayodhyā-kāṇḍa 63–64",
        "summary": "Hunting at night in his youth, King Daśaratha shoots at a sound he takes for an elephant and mortally wounds Śravaṇa, the only support of his blind ascetic parents. The grieving father curses him to die of grief for a son. Decades later, as Rāma is exiled, Daśaratha recognises the curse ripening and dies broken-hearted.",
        "karma_reading": {
            "kriyamana": "The youthful act, done without intending harm to a human, is kriyamāṇa that became sañcita.",
            "sanchita": "The act and the curse lay stored for decades.",
            "prarabdha": "Its ripening in the last years of life shapes the frame of Daśaratha's final events.",
        },
        "lessons": ["Fruit may arrive decades later within the same life (dṛṣṭa-janma-vedanīya).", "Intention and negligence both matter; the result was grief, not a clean mirror of the act.", "The king's own recognition ('I reap what I did') models acceptance without denial."],
        "themes": ["delayed fruition", "acceptance", "same-life ripening"], "confidence": "high (story); interpretation is ours",
    },
    {
        "id": "mandavya-dharma", "title": "Māṇḍavya, the impalement and the rule of childhood acts", "source_work": "mahabharata", "location": "Mahābhārata, Ādi Parva (Sambhava Parva); section numbers vary by edition",
        "summary": "The sage Māṇḍavya is impaled by mistake for a theft he did not commit. He asks Dharma (Yama) which deed earned this and is told that as a child he pierced insects with a blade of grass. Māṇḍavya objects that punishment was out of proportion to a childhood act, lays down that acts before a certain age carry no sin, and curses Dharma to a human birth as Vidura.",
        "karma_reading": {
            "kriyamana": "Childhood action is kriyamāṇa whose weight depends on understanding.",
            "sanchita": "A small act, stored, can ripen disproportionately in this tradition's story.",
            "prarabdha": "The impalement is a ripened result that arrives as an unexpected event.",
        },
        "lessons": ["Raises the question of proportionality between act and result.", "Shows that even a sage can contest the karmic ledger in the epic's moral imagination.", "Shows the epic itself debating the mechanics of karma."],
        "themes": ["proportionality", "age and responsibility", "theodicy"], "confidence": "medium-high (story); the age limit named in the epic (commonly 14) varies by retelling",
    },
    {
        "id": "savitri-satyavan", "title": "Sāvitrī and Satyavān — fixed lifespan met by dharma and tapas", "source_work": "mahabharata", "location": "Mahābhārata, Vana Parva (Pativratā-māhātmya section)",
        "summary": "The sage Nārada tells Sāvitrī that her chosen husband Satyavān has only a year to live. She marries him anyway, keeps a rigorous vow, and when Yama comes to take Satyavān's life she follows and wins boons through wise speech until Yama restores him.",
        "karma_reading": {
            "prarabdha": "A foretold short lifespan (āyus) is the textbook picture of prārabdha's frame.",
            "kriyamana": "Sāvitrī's vow, courage and speech are kriyamāṇa that alter the outcome.",
        },
        "lessons": ["A tradition's own narrative lets tapas and dharma interact with a declared lifespan — often cited as the 'dṛḍha-adṛḍha' case.", "Effort here is not denial of destiny but an act within it."],
        "themes": ["effort vs destiny", "dharma", "tapas"], "confidence": "high (story); karma interpretation is modern",
    },
    {
        "id": "markandeya", "title": "Mārkaṇḍeya and Śiva's grace", "source_work": "puranic-tradition", "location": "Purāṇic tradition (e.g., Mārkaṇḍeya/Śiva Purāṇa tellings); details vary",
        "summary": "A child whose fixed lifespan is sixteen years clings to Śiva's linga when Yama's noose comes; Śiva appears, defeats Yama and grants the boy lasting youth.",
        "karma_reading": {"prarabdha": "A fixed lifespan.", "kriyamana": "Devotion at the critical moment.", "sanchita": "—"},
        "lessons": ["Grace as a second 'solvent' alongside knowledge.", "Theistic schools allow the dispenser to override the ledger."],
        "themes": ["grace", "lifespan", "devotion"], "confidence": "medium (details vary across retellings; verify the textual source before quoting)",
    },
    {
        "id": "parikshit-shringi", "title": "Parīkṣit's curse and how he met it", "source_work": "bhagavata-purana", "location": "Bhāgavata Purāṇa 1.18–1.19",
        "summary": "King Parīkṣit, tired and thirsty, places a dead snake round the neck of the meditating sage Śamīka. The sage's son Śṛṅgī curses him to die by Takṣaka's bite in seven days. Parīkṣit accepts, renounces the kingdom and spends the days listening to the Bhāgavata from Śuka.",
        "karma_reading": {
            "kriyamana": "The impulsive act and the curse are both kriyamāṇa.",
            "prarabdha": "The seven-day limit is the fixed frame; how the days are used remains free.",
        },
        "lessons": ["When the frame is fixed, the response is still open.", "Acceptance and use of the remaining time model equanimity (compare Pañcadaśī 7.174)."],
        "themes": ["acceptance", "response to fixed frame"], "confidence": "high (story)",
    },
    {
        "id": "yudhishthira-dice", "title": "Yudhiṣṭhira at the dice (icchā-prārabdha)", "source_work": "mahabharata", "location": "Mahābhārata, Sabhā Parva",
        "summary": "Yudhiṣṭhira, who knows gambling's dangers, accepts the dice game and loses everything. A modern note on Vidyāraṇya's classification uses him as an example of icchā-prārabdha — consequences met through one's own chosen act.",
        "karma_reading": {"kriyamana": "The chosen play.", "prarabdha": "Icchā-prārabdha: the loss arises through his own wish, with knowledge of its risk."},
        "lessons": ["Not all hardship is 'fate': some is our own willed act.", "Even the wise can act under vāsanā-pressure."],
        "themes": ["responsibility", "icchā prārabdha"], "confidence": "medium (the Vidyāraṇya–Yudhiṣṭhira pairing is a modern commentator's example)",
    },
    {
        "id": "ramakrishna-illness", "title": "Rāmakṛṣṇa's final illness", "source_work": "ramakrishna-tradition", "location": "Accounts in the Kathāmṛta and Līlā-prasaṅga traditions (not re-opened in this build)",
        "summary": "In his last year Rāmakṛṣṇa suffered a throat illness. Devotees urged him to pray to the Divine Mother for relief; in widely repeated accounts he said he could not, or was told that he was experiencing it through many mouths.",
        "karma_reading": {"prarabdha": "Often cited as an instance of a knower's body undergoing prārabdha while the knower stays unshaken."},
        "lessons": ["An illustration of the jīvanmukti structure: body suffers, knower is untroubled."],
        "themes": ["jivanmukti", "illness"], "confidence": "medium (well-known tradition, specifics not verified here)",
    },
    {
        "id": "ramana-illness", "title": "Ramaṇa Maharṣi's final illness", "source_work": "ramana-talks", "location": "Biographical literature (e.g., Godman); not re-opened in this build",
        "summary": "In 1948–50 Ramaṇa suffered a malignant arm tumour, accepted treatment calmly and passed away in April 1950. Devotees grieved; he is reported to have said that he was not going away. The episode is routinely used in debates about prārabdha for the jñānī.",
        "karma_reading": {"prarabdha": "Traditional readers: the body's prārabdha running out. Ramana's own teaching: from the Self's standpoint, no karma touches the jñānī."},
        "lessons": ["Shows both registers of the jñānī–prārabdha debate."],
        "themes": ["jivanmukti", "debate"], "confidence": "medium-high (broad facts); wording of recorded sayings varies by source",
    },
    {
        "id": "sivaka-sutta-story", "title": "The Buddha and Sīvaka: not everything is past karma", "source_work": "sivaka-sutta", "location": "Saṃyutta Nikāya 36.21",
        "summary": "A wanderer asks the Buddha about those who say everything one feels is due to past action. The Buddha replies that bile, phlegm, wind, climate, careless conduct and assault also give rise to feelings, and kamma-vipāka is one among them; the blanket view overshoots both experience and common agreement.",
        "karma_reading": {"prarabdha": "Even if prārabdha is real, it is not the sole cause of what we feel."},
        "lessons": ["A classical caution against over-attributing events to karma.", "Opens a space for medicine, prudence and action."],
        "themes": ["determinism", "causes of suffering"], "confidence": "high (verified online)",
    },
    {
        "id": "mahavira-equanimity", "title": "Mahāvīra's equanimity before ripening karma", "source_work": "wikipedia-karma-jainism", "location": "Ācārāṅga Sūtra tradition (as summarised in reference works)",
        "summary": "Jain narrative holds that even Mahāvīra bore twelve years of severe austerity and trials with detachment before attaining omniscience, showing karma being exhausted through equanimous endurance and tapas.",
        "karma_reading": {"prarabdha": "Karma in its rising (udaya) state met without fresh binding.", "kriyamana": "Equanimity prevents fresh bandha."},
        "lessons": ["Endurance without reaction as a way of shedding karma."],
        "themes": ["equanimity", "tapas"], "confidence": "medium",
    },
]
