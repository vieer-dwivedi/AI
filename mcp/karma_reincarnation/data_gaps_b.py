"""Gap-filling module B: research cases and critique, cognitive science, new movements, Jung, and care-oriented ethics entries."""

from kb_engine import E

SOURCES = {
    "gupta1936": {"title": "An Inquiry into the Case of Shanti Devi", "author": "L. D. Gupta, N. R. Sharma, T. C. Mathur; International Aryan League, Delhi, 1936", "type": "primary", "note": "Report of the committee that took Shanti Devi to Mathura in November 1935."},
    "psi_encyclopedia": {"title": "Psi Encyclopedia (Society for Psychical Research): reincarnation case studies", "author": "Society for Psychical Research", "type": "reference", "note": "Summaries of the Shanti Devi, Pollock twins, Imad Elawar and other cases; sympathetic to the research.", "url": "https://psi-encyclopedia.spr.ac.uk/articles/shanti-devi-reincarnation-case/"},
    "stevenson1974_xeno": {"title": "Xenoglossy: A Review and Report of a Case", "author": "Ian Stevenson, 1974", "type": "secondary", "note": "Report of a case of apparently unlearned language in trance."},
    "stevenson1984_unlearned": {"title": "Unlearned Language: New Studies in Xenoglossy", "author": "Ian Stevenson, 1984", "type": "secondary", "note": "Further xenoglossy cases."},
    "thomason1987": {"title": "Past tongues remembered? (Skeptical Inquirer, 1987) and related papers", "author": "Sarah G. Thomason", "type": "secondary", "note": "A linguist's critique of Stevenson's xenoglossy cases."},
    "bering2006": {"title": "The folk psychology of souls", "author": "Jesse M. Bering, Behavioral and Brain Sciences, 2006", "type": "secondary", "note": "Cognitive account of afterlife beliefs and intuitive dualism."},
    "bloom2004": {"title": "Descartes' Baby: How the Science of Child Development Explains What Makes Us Human", "author": "Paul Bloom, 2004", "type": "secondary", "note": "Intuitive dualism as a source of soul beliefs."},
    "slone2004": {"title": "Theological Incorrectness: Why Religious People Believe What They Shouldn't", "author": "D. Jason Slone, 2004", "type": "secondary", "note": "Gap between doctrinal and intuitive religious thinking, including Buddhist examples."},
    "meyersburg2009": {"title": "False memory propensity in people reporting recovered memories of past lives", "author": "C. A. Meyersburg, R. Bogdan, D. A. Gallo, R. J. McNally, J. Abnormal Psychology, 2009", "type": "secondary", "note": "People reporting past-life memories showed greater false-memory propensity in lab tasks."},
    "johnson1993": {"title": "Source monitoring", "author": "M. K. Johnson, S. Hashtroudi, D. S. Lindsay, Psychological Bulletin, 1993", "type": "secondary", "note": "Framework for how people attribute memories to sources, and misattribute them."},
    "garry1996": {"title": "Imagination inflation: imagining a childhood event inflates confidence that it occurred", "author": "M. Garry, C. G. Manning, E. F. Loftus, S. J. Sherman, Psychonomic Bulletin & Review, 1996", "type": "secondary", "note": "Imagining an event raises confidence it happened."},
    "jung_rebirth": {"title": "Concerning Rebirth (Collected Works vol. 9i)", "author": "C. G. Jung; essay 1940, rev. 1950", "type": "primary", "note": "Lists five forms of 'rebirth' and treats it as an archetype of transformation."},
    "jung_commentary": {"title": "Psychological Commentary on The Tibetan Book of the Dead", "author": "C. G. Jung; written 1935", "type": "primary", "note": "Reads the bardo journey as a psychological process; helped popularise the text."},
    "walliss2002": {"title": "The Brahma Kumaris as a 'Reflexive Tradition'", "author": "John Walliss, 2002", "type": "secondary", "note": "Study of the Brahma Kumaris movement, its cyclical time and karma accounts."},
    "prabhupada1972": {"title": "Bhagavad-gita As It Is", "author": "A. C. Bhaktivedanta Swami Prabhupada, 1972", "type": "primary", "note": "ISKCON's standard presentation of karma, transmigration and bhakti."},
    "hubbard1950": {"title": "Dianetics: The Modern Science of Mental Health", "author": "L. Ron Hubbard, 1950", "type": "primary", "note": "Origin of Dianetics; past-life 'engram' ideas developed in later Scientology texts."},
    "stearn1967": {"title": "The Sleeping Prophet (on Edgar Cayce)", "author": "Jess Stearn, 1967", "type": "popular", "note": "Popular biography of Edgar Cayce, whose 'life readings' endorsed reincarnation and karma."},
}

ENTRIES = [
    E("notable_child_cases", "research", "Famous child-memory cases: Shanti Devi, Pollock twins, Imad Elawar",
      "Shanti Devi (Delhi, b. 1926) led a committee to Lugdi Devi's family in Mathura in 1935; the Pollock twins (b. 1958) were born after two sisters died in 1957; Imad Elawar was a Lebanese Druze case recorded before verification. Each has been disputed.",
      """Shanti Devi: born 11 December 1926 in Delhi, she spoke from about age three of a life as Lugdi Devi of Mathura (who died in 1925); a committee of fifteen appointed after Gandhi took
      an interest accompanied her to Mathura in November 1935, and its 1936 report concluded she was Lugdi's reincarnation; Stevenson and K. S. Rawat interviewed her in 1986. Critics note that contact
      with Lugdi's family (the husband's visit to Delhi) came before independent verification, and that the committee was not a sceptical panel. Pollock twins: Joanna (11) and Jacqueline (6) were
      killed in a road accident on 7 May 1957 at Hexham, England; identical twins Gillian and Jennifer were born on 4 October 1958, and were reported to refer to events involving the
      dead girls and to show a birthmark parallel; sceptics point to the parents' belief in reincarnation. Imad Elawar: a Lebanese Druze case in which Stevenson recorded
      the child's statements before checking them (a reason it is cited as stronger). Stevenson's own classification puts weight on whether statements were recorded before the families met.""",
      traditions=("science_secular",), tags=("shanti devi", "pollock twins", "imad elawar", "cases", "gandhi", "lebanon"),
      aliases=("shanti devi", "lugdi devi", "pollock twins", "gillian and jennifer pollock", "imad elawar", "swarnlata mishra", "famous reincarnation cases"),
      related=("stevenson_cases_overview", "cases_critique_methodology", "american_cases_leininger", "druze_taqammus"),
      sources=("gupta1936", "psi_encyclopedia", "stevenson1975"), confidence="disputed"),
    E("cryptomnesia_source_monitoring", "research", "Cryptomnesia, source monitoring and imagination inflation: how false 'memories' arise",
      "Cognitive psychology shows that people can mistake forgotten reading, imagination or suggestion for personal memory; people reporting past-life memories scored higher on false-memory tests in one study.",
      """Cryptomnesia is the unconscious reuse of something once learned, experienced as new. The source-monitoring framework (Johnson, Hashtroudi and Lindsay, 1993) explains
      misattribution of the source of a mental content, and 'imagination inflation' (Garry and colleagues, 1996) shows that imagining an event increases belief that it happened. Hypnotic
      regression adds vivid imagery and demand to produce a narrative. Meyersburg and colleagues (2009) found that people who reported past-life memories were more prone to false memories in
      standard laboratory tasks. These findings explain how convincing past-life narratives can arise without a previous life; they do not by themselves rule out the child cases, which
      are collected differently.""",
      traditions=("science_secular",), tags=("cryptomnesia", "false memory", "source monitoring", "imagination inflation", "hypnosis"),
      aliases=("cryptomnesia", "source monitoring", "false memory past life", "imagination inflation", "memory errors", "confabulation"),
      related=("past_life_regression_critique", "cases_critique_methodology"), sources=("johnson1993", "garry1996", "meyersburg2009", "spanos1991"), confidence="empirical_critique"),
    E("xenoglossy_claims", "research", "Xenoglossy: claims of speaking an unlearned language, and the linguistic critique",
      "Stevenson reported 'responsive xenoglossy' cases (1974, 1984) in which a subject apparently conversed in a language never learned; linguist Sarah Thomason found the speakers' command minimal and explicable by limited exposure.",
      """Xenoglossy means speaking a language one has not learned; 'responsive' xenoglossy is conversation, 'recitative' is repeating words. Stevenson's Xenoglossy (1974) and Unlearned Language
      (1984) present trance cases in which people spoke Swedish and German with limited vocabulary. Thomason, a linguist, reanalysed the transcripts in the 1980s and argued that
      the vocabulary and grammar were minimal, often limited to words the subject could have picked up, and that the communication was not conversation in a real sense. The claim has not
      been established to the standard that would make it strong evidence, and most researchers consider the xenoglossy evidence weaker than the child case material.""",
      traditions=("science_secular",), tags=("xenoglossy", "language", "trance", "stevenson", "thomason"),
      aliases=("xenoglossy", "xenoglossia", "unlearned language", "speaking unknown language past life", "responsive xenoglossy", "glossolalia"),
      related=("stevenson_cases_overview", "cases_critique_methodology", "past_life_regression_critique"), sources=("stevenson1974_xeno", "stevenson1984_unlearned", "thomason1987"), confidence="empirical_critique"),
    E("cognitive_science_of_rebirth_belief", "research", "Why people believe: intuitive dualism, folk psychology of souls and 'theological incorrectness'",
      "Cognitive scientists propose that intuitive dualism (Bloom) and the difficulty of imagining the end of mental states (Bering) make soul and afterlife beliefs natural; people's practice can diverge from official doctrine (Slone).",
      """Paul Bloom argues that children are intuitive dualists, treating minds as separable from bodies, which makes ideas of souls and rebirth easy to learn. Jesse Bering's
      'folk psychology of souls' (2006) suggests the mind finds it hard to simulate its own non-existence, so continuity after death is a default. D. Jason Slone's
      'theological incorrectness' notes that ordinary believers often think and act differently from their tradition's official doctrine, as when Buddhists who profess no-self still speak of a
      continuing person. The research explains why the beliefs are widespread and varied, but cannot decide whether they are true.""",
      traditions=("science_secular",), tags=("cognitive science", "intuitive dualism", "afterlife belief", "folk psychology", "theological correctness"),
      aliases=("intuitive dualism", "why people believe in reincarnation", "psychology of religion", "folk psychology of souls", "theological incorrectness", "cognitive science of religion"),
      related=("pew_belief_surveys", "just_world_psychology", "anatta_and_rebirth"), sources=("bloom2004", "bering2006", "slone2004"), confidence="empirical_claim"),
    E("new_movements_karma", "concept", "New movements and karma: Brahma Kumaris, ISKCON, Scientology, Edgar Cayce",
      "Modern movements recast karma and rebirth: Brahma Kumaris (cyclical 5,000-year time and karma accounts), ISKCON (Gaudiya Vaishnava; bhakti frees from karma), Scientology (thetan lifetimes and auditing), Cayce's life readings.",
      """The Brahma Kumaris (founded 1936) teach a repeating five-thousand-year world cycle, rebirth of souls and 'karmic accounts' settled through Raja Yoga meditation (Walliss, 2002).
      ISKCON (founded 1966 by Prabhupada) presents Gaudiya Vaishnava teaching: karma binds, transmigration passes through many species, and devotion to Krishna releases. Scientology
      (L. Ron Hubbard, from 1950) holds that the individual (thetan) has lived many lives and that painful past experiences ('engrams') are addressed by auditing. Edgar Cayce (1877-1945)
      gave trance 'life readings' linking present problems to past lives, which made karma and reincarnation familiar to American audiences. These are modern interpretations that differ
      from classical doctrine and from each other.""",
      traditions=("modern_esoteric", "modern_movements"), tags=("brahma kumaris", "iskcon", "scientology", "edgar cayce", "new religious movements"),
      aliases=("brahma kumaris", "iskcon", "hare krishna", "scientology", "thetan", "edgar cayce", "life readings", "new religious movements karma"),
      related=("theosophy_karma_reincarnation", "past_life_regression_critique", "karma_and_grace_theistic"),
      sources=("walliss2002", "prabhupada1972", "hubbard1950", "stearn1967"), confidence="modern_interpretation"),
    E("jung_on_rebirth", "concept", "C. G. Jung on rebirth: five forms and the archetype of transformation",
      "In 'Concerning Rebirth' Jung distinguished metempsychosis, reincarnation, resurrection, rebirth as renewal and participation in transformation; he treated rebirth as an archetype and his commentary popularised the Bardo Thodol.",
      """Jung's essay lists five kinds of rebirth: metempsychosis (transmigration), reincarnation (the same personality returns), resurrection (the dead are raised), rebirth as
      renewal within life (renovatio) and participation in a transformation process (as in ritual). He regarded rebirth as an archetypal experience of psychological
      transformation rather than settling the literal question. His Psychological Commentary on the Tibetan Book of the Dead (1935) read the bardo journey as inner psychological events.
      Depth-psychology therapists continue to use rebirth imagery as a symbol of change, which is a different use from literal past-life claims.""",
      traditions=("modern_esoteric", "science_secular"), tags=("jung", "archetype", "rebirth", "psychology", "bardo"),
      aliases=("jung", "carl jung reincarnation", "concerning rebirth", "jung tibetan book of the dead", "archetype of rebirth", "depth psychology"),
      related=("bardo_thodol_text", "term_reincarnation", "past_life_regression_critique"), sources=("jung_rebirth", "jung_commentary"), confidence="scholarly_consensus"),
    E("karma_trauma_care", "problem", "Using karma language with people who are suffering: a trauma-aware guide",
      "Telling a hurting person 'it was your karma' can add blame; the Buddha's own teaching (Sivaka Sutta) rejects 'everything is karma'. Better: listen, avoid causal claims about their pain, and offer karma as a present-tense ethic of care.",
      """Practical guidance drawn from the texts and from just-world research. (1) The early texts say not all suffering is karma (SN 36.21), so a karmic explanation is not even the
      traditional default. (2) Just-world thinking (Lerner) leads people to blame victims; karmic explanations can supply that blame with religious authority. (3) Some people find karma comforting as a
      way to make sense of loss, so the response should follow the person's own framing rather than impose one. (4) Chaplains and teachers increasingly avoid any statement that a
      person's illness, abuse or bereavement was deserved. (5) Karma is best presented as present-tense responsibility ('what can I do now?') and compassion, not as an audit of the past. This is a modern
      ethical guide, not classical doctrine, and it is not a substitute for professional care.""",
      traditions=("modern_movements", "buddhism_early"), tags=("trauma", "chaplaincy", "victim blaming", "care", "ethics", "grief"),
      aliases=("karma and trauma", "karma victim blaming", "karma comfort grief", "what to say to someone suffering karma", "karma counselling", "karma chaplaincy"),
      related=("kamma_not_determinism", "just_world_psychology", "should_we_help_karma_objection", "caste_and_karma_critique"),
      sources=("sn_36_21", "lerner1980", "harvey2000"), confidence="modern_interpretation"),
    E("karma_disability_stigma", "problem", "Karma, disability and stigma",
      "In some communities disability and illness have been attributed to a parent's or the person's past deeds, which can add stigma; counter-voices cite the Sivaka Sutta, compassion duties and modern disability rights.",
      """Ethnographic and survey literature from South and Southeast Asia reports that karmic explanations of disability exist and can lead to blame, hiding of affected children, or
      acceptance, depending on the community and how the doctrine is taught; findings are mixed and context-dependent. Textual tools against stigma include the Buddhist rejection of
      'everything is karma' (SN 36.21), the Ayurvedic view that treatment and effort are required, and the compassion injunctions of every tradition. Disability advocates and
      reformist teachers argue that karma doctrine must never be used as an explanation of a person's worth. The entry notes that the MN 135 list of 'typical results' (e.g., sickness after harming)
      has been read as tending to stigma and is explained by the tradition as tendencies, not guarantees.""",
      traditions=("buddhism_early", "dharmashastra_puranic", "modern_movements"), tags=("disability", "stigma", "illness", "compassion", "ethics"),
      aliases=("karma disability", "disability and karma", "karma illness stigma", "karma and handicap", "karmic explanation of illness"),
      related=("ayurveda_karmaja_vyadhi", "kamma_not_determinism", "culakammavibhanga_results", "karma_trauma_care"),
      sources=("sn_36_21", "mn_135", "charaka"), confidence="disputed"),
]
