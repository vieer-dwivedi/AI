"""Cosmology and the passage between lives: realms, planes, bardo, intervals."""

from kb_engine import E

T = "theravada"
V = "vajrayana"

ENTRIES = [
    E("six_realms_buddhist", "cosmology", "The six realms of rebirth and the Wheel of Life",
      "Gods, demigods (asuras), humans, animals, hungry ghosts (pretas) and hell beings; earlier texts list five destinies. The Wheel of Life shows the realms held by impermanence, with greed, hatred and delusion at the hub.",
      """Buddhist cosmology places beings in one of six realms (gati) according to karma: the deva (gods) in pleasure and long life, the asuras in
      jealous conflict, humans in a mix of pleasure and pain that is best for practice, animals in ignorance and fear, pretas in hunger,
      and hell beings (naraka) in intense suffering. The early discourse MN 12 lists five destinies (without asuras), and the sixth appears in
      later texts. In the Tibetan Wheel of Life (bhavachakra), the realms are the middle ring, the twelve nidanas the outer rim, and a cock,
      snake and pig at the hub stand for greed, hatred and delusion; the whole wheel is held by a figure of impermanence. Modern
      teachers often read the realms psychologically as mental states, while traditional readings take them literally.""",
      traditions=("buddhism_early", T, V, "mahayana"), tags=("six realms", "bhavachakra", "wheel of life", "gati", "asura", "preta", "naraka"),
      aliases=("six realms", "six destinies", "gati", "bhavachakra", "wheel of life", "samsara wheel", "asuras", "devas", "naraka", "tiryagyoni"),
      related=("thirty_one_planes", "dependent_origination", "preta_hungry_ghost_realm", "buddhist_hells", "human_birth_rare_precious"),
      sources=("gethin1998", "abhidhammattha", "lamrim"), confidence="textual"),

    E("thirty_one_planes", "cosmology", "The 31 planes of existence (Theravada Abhidhamma)",
      "Eleven sense-sphere planes (4 woeful, human, 6 deva), sixteen fine-material (Brahma) planes tied to jhana, and four formless planes.",
      """The woeful planes: hell, animal, hungry ghost, asura. Then human, and six deva planes (Four Great Kings, Thirty-three, Yama, Tusita,
      Nimmanarati, Paranimmitavasavatti): together eleven sense-sphere (kamavacara) planes. Sixteen fine-material (rupavacara) planes correspond to
      the four jhanas (three each for the first three jhanas and seven for the fourth, including the five Pure Abodes where non-returners
      are reborn). Four formless planes: infinite space, infinite consciousness, nothingness, neither-perception-nor-non-perception. Rebirth in the
      higher planes depends on jhana attainment. All 31 are impermanent; liberation lies outside them. Beings on one plane can have the
      attributes of another (a god may be stingy and unwise).""",
      traditions=(T,), tags=("31 planes", "jhana", "pure abodes", "brahma", "abhidhamma", "cosmology"),
      aliases=("31 planes of existence", "thirty-one planes", "kamavacara", "rupavacara", "arupavacara", "pure abodes", "brahma worlds", "tavatimsa", "tusita"),
      related=("six_realms_buddhist", "kamma_classification_theravada", "hindu_heavens_hells", "jain_four_gatis"),
      sources=("abhidhammattha", "gethin1998"), confidence="tradition_internal"),

    E("preta_hungry_ghost_realm", "cosmology", "Pretas (hungry ghosts) and the dead",
      "Beings of intense craving, depicted with thin necks and huge bellies; offerings from the living can relieve them (Petavatthu, Ullambana).",
      """In the Petavatthu and the Tirokudda Kanda the dead who were greedy or stingy are reborn as pretas (Pali peta), tormented by hunger and
      thirst; relatives can help by giving offerings and dedicating the merit. In Chinese and Japanese Buddhism the story of Maudgalyayana
      (Mogallana) saving his mother in the Ullambana Sutra underlies the Ghost Festival (Yulan) and Obon. The Hindu preta (the newly dead
      before sapindikarana) is a different but related state. Psychologically, pretas are often taken as images of addictive craving.""",
      traditions=(T, "mahayana", "dharmashastra_puranic"), tags=("preta", "hungry ghost", "craving", "ghost festival", "ancestors"),
      aliases=("preta", "peta", "hungry ghost", "hungry ghosts", "petavatthu", "yulan", "obon", "ullambana", "maudgalyayana"),
      related=("merit_transfer", "six_realms_buddhist", "garuda_purana_afterlife"),
      sources=("tirokudda", "garuda", "gethin1998"), confidence="textual"),

    E("buddhist_hells", "cosmology", "Buddhist hells: eight hot, eight cold, and the temporary nature of punishment",
      "Graded hells (Avici the lowest) in which beings suffer for long but finite periods; no eternal damnation in Buddhism, as karma exhausts.",
      """The standard Indian-Buddhist list names eight hot hells (Sanjiva, Kalasutra, Samghata, Raurava, Maharaurava, Tapana, Pratapana, Avici) and, in
      Tibetan counting, eight cold hells, plus neighbouring and ephemeral hells. Each is linked to a type of wrong conduct. Unlike the
      Abrahamic hell, they are finite: when the karma that caused the rebirth is exhausted, the being can be reborn elsewhere. The Pali Devaduta
      Sutta (MN 130) has Yama question the dead, and the Buddhist hells are often read allegorically in modern teaching.""",
      traditions=(T, "mahayana", V), tags=("hells", "naraka", "avici", "punishment", "temporary"),
      aliases=("naraka", "avici", "eight hot hells", "eight cold hells", "buddhist hell", "hell realm"),
      related=("six_realms_buddhist", "hindu_heavens_hells", "jain_four_gatis"),
      sources=("abhidhammattha", "gethin1998", "lamrim"), confidence="textual"),

    E("human_birth_rare_precious", "concept", "The rarity of a human birth: the blind turtle",
      "A blind turtle surfacing once a century is unlikelier to put its neck through a floating yoke than a being is to be reborn human; the Tibetan 'precious human rebirth' makes this the base of practice.",
      """The Pali simile (SN 56.48) compares regaining a human birth to a blind turtle who rises every hundred years and might put its neck through a
      single yoke floating on the ocean. Tibetan lamrim teaching builds on this: 'freedoms and endowments' needed for practice are rarely
      combined, so use the life well. In Hinduism the 8.4 million births tradition has the same effect. The motive is a kind of urgency, which
      modern readers sometimes extend, secularly, to the rarity of conscious life.""",
      traditions=(T, V, "dharmashastra_puranic"), tags=("human birth", "precious", "urgency", "turtle simile", "lamrim"),
      aliases=("blind turtle", "precious human rebirth", "freedoms and endowments", "rare human birth", "sn 56.48"),
      related=("hindu_eight_point_four_million_births", "lamrim_karma_four_principles", "six_realms_buddhist"),
      sources=("lamrim", "access_to_insight", "gethin1998"), confidence="textual"),

    E("bardo_antarabhava_debate", "problem", "Is there an intermediate state between death and rebirth? Buddhist schools disagree",
      "Sarvastivada and Tibetan Buddhism teach an intermediate being (antarabhava, bardo); Theravada (Kathavatthu) denies it and holds that rebirth follows immediately. Early texts mention a 'gandhabba' needed for conception.",
      """Pali Theravada argues that death is immediately followed by rebirth-linking consciousness, so there is no gap (Kathavatthu 8.2). Sarvastivada and
      Sautrantika (Abhidharmakosa 3) hold an antarabhava lasting from a moment up to seven days or, in some views, up to 49 days; the Tibetan
      bardo teaching builds on that. MN 38 says conception needs the union of parents, a mother in season, and the presence of a gandhabba (a
      being-to-be-born), which later schools cited for the intermediate-state view. The dispute shows how a doctrine can be a
      scholastic solution to a problem of continuity and is not directly found in the earliest texts.""",
      traditions=(T, "mahayana", V), tags=("antarabhava", "intermediate state", "kathavatthu", "gandhabba", "debate"),
      aliases=("antarabhava", "intermediate state", "gandhabba", "kathavatthu", "between lives buddhism"),
      related=("six_bardos", "continuity_theories_buddhist", "anatta_and_rebirth", "interval_between_lives_compared"),
      sources=("akb", "mn_38", "gethin1998", "abhidhammattha"), confidence="scholarly_consensus"),

    E("six_bardos", "cosmology", "The six bardos (Tibetan Buddhism)",
      "Bardo of this life, of meditation, of dream (during life); of dying, of dharmata (luminous reality), and of becoming (after death); the post-death sequence is traditionally 49 days.",
      """The Tibetan 'between' states: (1) natural bardo of this life (shinay), (2) bardo of meditation (samten), (3) bardo of dream (milam), (4) bardo of the
      moment of dying (chikhai), including the clear light, (5) bardo of dharmata (chonyid): visions of peaceful and then wrathful deities, and (6) bardo of
      becoming (sidpa): the being is driven by karma, sees the Lord of Death's judgment image, and is drawn toward a womb. The sequence of the
      last three is said to take up to 49 days. The method is to recognise the visions as projections of one's own mind and so attain
      liberation, or at least a better rebirth. The first three bardos are practised while alive, which is why the teaching is
      meant for the living as well as the dying.""",
      traditions=(V,), tags=("bardo", "tibetan", "49 days", "clear light", "dharmata", "sidpa"),
      aliases=("bardo", "bardos", "six bardos", "chikhai bardo", "chonyid bardo", "sidpa bardo", "clear light", "49 days", "dharmata"),
      related=("bardo_thodol_text", "phowa_transference", "bardo_antarabhava_debate", "tulku_system"),
      sources=("bardo", "dorje2005", "dalai_lama2002", "cuevas2003"), confidence="textual"),

    E("bardo_thodol_text", "text", "The Bardo Thodol ('Tibetan Book of the Dead'): origins and reception",
      "A Nyingma 'treasure' text revealed by Karma Lingpa (1326-1386) and attributed to Padmasambhava, read to the dying and dead; its English title and framing come from Evans-Wentz (1927).",
      """The Tibetan title means 'liberation through hearing in the intermediate state'. Karma Lingpa found it as a terma (hidden treasure). It
      is a guide recited by a lama or friend at the bedside and after death, and it occurs together with practices for living meditators. The
      English title 'Tibetan Book of the Dead' was devised by W. Y. Evans-Wentz in 1927, after the Egyptian Book of the Dead, and his Theosophical
      framing and Lama Kazi Dawa Samdup's translation have been criticised (Cuevas, 2003). Later versions include Fremantle and Trungpa (1975),
      Thurman (1994), and the Dorje complete translation (2005). Jung's psychological commentary helped make it widely read.""",
      traditions=(V,), tags=("bardo thodol", "karma lingpa", "terma", "evans-wentz", "translation"),
      aliases=("tibetan book of the dead", "bardo thodol", "bardo todol", "karma lingpa", "evans-wentz", "liberation through hearing"),
      related=("six_bardos", "theosophy_karma_reincarnation", "phowa_transference"),
      sources=("bardo", "cuevas2003", "evanswentz1927", "fremantle_trungpa1975", "thurman1994", "dorje2005"), confidence="historical_fact"),

    E("phowa_transference", "practice", "Phowa: transference of consciousness at death",
      "A Tibetan practice for directing the mind at death to a pure realm, taught especially in Kagyu lineages and practised both by the living and as a ritual for the dying.",
      """Phowa trains the practitioner to eject consciousness through the crown at the time of death toward a buddha-field such as Amitabha's Sukhavati.
      It is related to Pure Land rebirth aspiration, and in practice it is taught with strict preparation and a teacher's guidance. The
      criterion of success in retreat contexts is a sign at the crown. Whether and how it affects what happens at death is a matter of
      faith and tradition and is not empirically tested.""",
      traditions=(V,), tags=("phowa", "death practice", "consciousness transference", "amitabha"),
      aliases=("powa", "phowa", "consciousness transference", "transference of consciousness"),
      related=("six_bardos", "pure_land_other_power"), sources=("dalai_lama2002", "bardo"), confidence="tradition_internal"),

    E("interval_between_lives_compared", "concept", "How long between death and rebirth? Traditions compared",
      "Immediate (Theravada, Jainism, Druze), up to 49 days (Tibetan), about 13 days of rites (Garuda Purana), centuries (Theosophy), a thousand years (Plato), a median of roughly one to two years in child-memory case reports.",
      """Theravada and the Jain Tattvartha (transit of up to three instants) have no pause; the Druze teach immediate rebirth; Sarvastivada and Tibetan texts say
      up to seven or 49 days; the Garuda Purana ritual runs 13 days and the shraddha year follows. Plato (Republic 10) has a thousand-year
      round of reward or punishment before choosing a new life; Theosophy, around 1,500 years. Researchers of children's cases report intervals
      that are typically a few years or less (a mean of about 16 months is often quoted for Stevenson's series, though figures differ by
      culture and sample) and shorter after violent death, which is a pattern but not evidence of any particular theory. The variability across systems
      shows the number comes from doctrine.""",
      traditions=(), tags=("interval", "comparison", "bardo", "time", "49 days"),
      aliases=("how long until rebirth", "time between lives", "interval between lives", "death to rebirth time"),
      related=("six_bardos", "bardo_antarabhava_debate", "garuda_purana_afterlife", "plato_myth_of_er", "stevenson_cases_overview"),
      sources=("tattvartha", "garuda", "plato_republic", "tucker2008", "sadeghi_timing"), confidence="disputed"),
]
