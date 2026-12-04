"""Gap-filling module A: East Asian retribution, Zoroastrian/Manichaean/Gnostic, other faiths, Shaiva/Tamil/bhakti, epics, Ayurveda, cosmic time."""

from kb_engine import E

SOURCES = {
    "teiser1994": {"title": "The Scripture on the Ten Kings and the Making of Purgatory in Medieval Chinese Buddhism", "author": "Stephen F. Teiser, 1994", "type": "secondary", "note": "How the Ten Kings cult and the seven-sevens funerary rites took shape in Tang China."},
    "brokaw1991": {"title": "The Ledgers of Merit and Demerit: Social Change and Moral Order in Late Imperial China", "author": "Cynthia J. Brokaw, 1991", "type": "secondary", "note": "Study of morality books that score good and bad deeds."},
    "ganying_pian": {"title": "Taishang Ganying Pian (Treatise of the Exalted One on Response and Retribution)", "author": "Daoist morality book; attested from the Song dynasty", "type": "primary", "note": "Heaven and spirit officials record deeds and adjust lifespan and fortune."},
    "taiping_jing": {"title": "Taiping jing (Scripture of Great Peace) and the idea of chengfu (inherited burden)", "author": "Han-dynasty Daoist tradition", "type": "primary", "note": "Ancestors' misdeeds burden descendants: collective, not individual, retribution."},
    "ksitigarbha_sutra": {"title": "Ksitigarbha Bodhisattva Purvapranidhana Sutra (Dizang jing)", "author": "East Asian Buddhist scripture; Chinese redaction (Tang)", "type": "primary", "note": "Vow to save beings in the hells; filial piety and hell rescue."},
    "genshin": {"title": "Ojoyoshu (Essentials of Birth in the Pure Land)", "author": "Genshin (942-1017), 985", "type": "primary", "note": "Vivid account of the six realms, especially hell, and the practice of nembutsu at death.", "url": "https://laits.utexas.edu/~mr56267/HIST_341K/Buddhism_pages/Ojoyoshu.html"},
    "hardacre1997": {"title": "Marketing the Menacing Fetus in Japan", "author": "Helen Hardacre, 1997", "type": "secondary", "note": "Study of mizuko kuyo and its commercial and ritual history.", "url": "https://ucpress.edu/books/marketing-the-menacing-fetus-in-japan/paper"},
    "lafleur1992": {"title": "Liquid Life: Abortion and Buddhism in Japan", "author": "William R. LaFleur, 1992", "type": "secondary", "note": "Buddhist and cultural framing of fetal loss in Japan."},
    "wilson2009": {"title": "Mourning the Unborn Dead: A Buddhist Ritual Comes to America", "author": "Jeff Wilson, 2009", "type": "secondary", "note": "Mizuko kuyo outside Japan.", "url": "https://academic.oup.com/book/25661"},
    "nichiren": {"title": "Writings of Nichiren (e.g., on lessening karmic retribution, tenju kyoju)", "author": "Nichiren; 13th c.", "type": "primary", "note": "Persecution for the Lotus Sutra read as lightening heavy karma from past slander of the Dharma."},
    "zaehner1961": {"title": "The Dawn and Twilight of Zoroastrianism", "author": "R. C. Zaehner, 1961", "type": "secondary", "note": "History and doctrine of Zoroastrianism, including death and judgment."},
    "boyce1979": {"title": "Zoroastrians: Their Religious Beliefs and Practices", "author": "Mary Boyce, 1979", "type": "secondary", "note": "Standard survey: Chinvat Bridge, judgment, Frashokereti."},
    "lieu1985": {"title": "Manichaeism in the Later Roman Empire and Medieval China", "author": "Samuel N. C. Lieu, 1985", "type": "secondary", "note": "History and doctrine of Manichaeism."},
    "irenaeus": {"title": "Irenaeus, Against Heresies 1.25 (Carpocratians)", "author": "Irenaeus; c. 180", "type": "primary", "note": "Hostile report that Carpocratians taught souls pass through bodies until all deeds are paid."},
    "apocryphon_john": {"title": "Apocryphon of John (Nag Hammadi Codex II) and Pistis Sophia", "author": "Gnostic texts; 2nd-3rd c.", "type": "primary", "note": "Describe souls cast into other bodies until they gain knowledge."},
    "poetic_edda": {"title": "Helgakvida Hundingsbana II (Poetic Edda), concluding prose note", "author": "Old Norse; written c. 13th c.", "type": "primary", "note": "Notes that people were once believed to be reborn, citing Helgi and Sigrun."},
    "saq": {"title": "Some Answered Questions (chapter on reincarnation)", "author": "Abdu'l-Baha; 1908", "type": "primary", "note": "Baha'i rejection of reincarnation and transmigration; 'return' as the return of qualities.", "url": "https://reference.bahai.org/en/t/ab/SAQ/saq-82.html"},
    "alma34": {"title": "Book of Mormon, Alma 34:32-35", "author": "Latter-day Saint scripture", "type": "primary", "note": "This life is the time to prepare to meet God; no second probation by reincarnation."},
    "sivajnanabodham": {"title": "Sivajnanabodham (Meykandar) and Tirumantiram (Tirumular)", "author": "Shaiva Siddhanta; 13th c. and earlier", "type": "primary", "note": "Pati, pasu, pasa; the three malas (anava, karma, maya) removed by grace."},
    "abhinavagupta": {"title": "Abhinavagupta, Tantraloka and Paratrimshika-vivarana (malas, shaktipata)", "author": "Abhinavagupta; c. 1000", "type": "primary", "note": "Kashmir Shaiva account of three malas and descent of grace."},
    "tirukkural": {"title": "Tirukkural, chs. 38 (Oozh, fate) and 62 (Aalvinai udaimai, effort)", "author": "Tiruvalluvar; c. 1st-5th c. CE (debated)", "type": "primary", "note": "Tamil ethical classic; fate is strong, yet effort can prevail."},
    "ramcharitmanas": {"title": "Ramcharitmanas (Ayodhya Kanda): 'the world is governed by karma'", "author": "Tulsidas; 16th c.", "type": "primary", "note": "Popular Hindi epic with a widely quoted karma couplet."},
    "kabir": {"title": "Kabir Granthavali and Bijak", "author": "Kabir; 15th c.", "type": "primary", "note": "Bhakti poet rejecting caste and ritual."},
    "ramayana": {"title": "Valmiki Ramayana, Ayodhya Kanda 63 (Dasharatha and Shravana)", "author": "Valmiki", "type": "primary", "note": "A curse of grief returns on the king."},
    "charaka": {"title": "Charaka Samhita (Vimana 3, Sharira 1: daiva and purushakara)", "author": "Charaka; early centuries CE", "type": "primary", "note": "Daiva = past-life action; purushakara = present effort; both matter in disease and treatment."},
    "satyarth_prakash": {"title": "Satyarth Prakash", "author": "Dayananda Saraswati, 1875", "type": "primary", "note": "Arya Samaj teaching on karma, rebirth and rites."},
    "vishnu_purana_time": {"title": "Vishnu Purana 1.3 and 6.3 (yugas, kalpas)", "author": "Puranic tradition", "type": "primary", "note": "The 4.32-million-year mahayuga and Brahma's day."},
    "spencer_gillen1899": {"title": "The Native Tribes of Central Australia", "author": "Baldwin Spencer and F. J. Gillen, 1899", "type": "secondary", "note": "Early ethnography of spirit-children and conception beliefs among the Arrernte."},
}

ENTRIES = [
    # ---------------------------------------------------------------- traditions (new)
    E("east_asian_retribution", "tradition", "East Asian moral retribution (Chinese, Daoist, Buddhist, Japanese)",
      "Chinese religion blends Buddhist karma (individual, across lives) with older ideas of Heaven's response and inherited burden; moral books, ten courts of hell and rites for the dead make retribution a bureaucratic and family matter.",
      """In China, ideas of retribution predate Buddhism: Heaven responds to conduct and a family's moral account passes down the generations (chengfu, 'inherited
      burden'). Buddhism added individual karma and rebirth; the two were combined in morality books (Ganying Pian), ledgers of merit and demerit,
      the Ten Kings of hell and merit-transfer rites for ancestors. Japanese Buddhism developed hell imagery (Genshin), Pure Land death-bed practice,
      Nichiren's teaching on lightening karma, and Jizo cults. The result is a view of karma that is social, ritual and bureaucratic rather than purely personal.""",
      tags=("china", "japan", "retribution", "syncretism"), traditions=("east_asian_retribution",),
      related=("ea_ganying_pian", "ea_chengfu_ancestral_burden", "ea_ledgers_merit_demerit", "ea_ten_kings_hell_diyu", "ksitigarbha_dizang_jizo", "genshin_ojoyoshu"),
      sources=("teiser1994", "brokaw1991", "ganying_pian"), confidence="scholarly_consensus"),
    E("ancient_dualist_gnostic", "tradition", "Zoroastrian, Manichaean and Gnostic views of the soul after death",
      "Zoroastrianism has judgment at the Chinvat Bridge and a final renovation but no reincarnation; Manichaeism and some Gnostic groups taught transmigration to free light or the soul from matter.",
      """Zoroastrian teaching: after death the soul is judged and either crosses the bridge to the House of Song or falls; at the end of time the dead are raised in
      Frashokereti. Manichaeism, a dualist religion founded by Mani (3rd c. CE), taught that light particles are trapped in matter and that souls that fail to be
      freed are reborn; some Gnostic texts (Apocryphon of John, Pistis Sophia) and hostile reports on Carpocratians describe rebirth until knowledge is gained.
      Sources are partly polemical, so details are uncertain.""",
      tags=("zoroastrian", "manichaean", "gnostic", "judgment", "dualism"), traditions=("ancient_dualist_gnostic",),
      related=("zoroastrian_afterlife", "manichaean_transmigration", "gnostic_hermetic_rebirth"),
      sources=("boyce1979", "lieu1985", "apocryphon_john"), confidence="disputed"),

    # ---------------------------------------------------------------- East Asia
    E("ea_ganying_pian", "text", "Taishang Ganying Pian: the Daoist book of response and retribution",
      "A Song-era Daoist morality book teaching that spirit officials record deeds and that merit or sin shortens or lengthens life and shapes fortune; widely printed and distributed as a work of merit.",
      """The Ganying Pian ('Treatise of the Exalted One on Response and Retribution') lists virtuous and vicious acts and says that celestial and household
      spirits report on a person's deeds so that lifespan and fortune are adjusted. It was distributed freely as an act of merit, and later commentaries and
      stories illustrated it. In contrast with Indian karma, retribution here is administered by spirit bureaucrats and can reach family members; the text is
      a bridge between native Chinese ideas of Heaven's response and Buddhist ideas of moral causation.""",
      traditions=("east_asian_retribution",), tags=("daoism", "morality book", "ganying pian", "spirit officials"),
      aliases=("ganying pian", "taishang ganying pian", "response and retribution", "morality books", "shanshu"),
      related=("ea_chengfu_ancestral_burden", "ea_ledgers_merit_demerit", "east_asian_retribution"), sources=("ganying_pian", "brokaw1991"), confidence="scholarly_consensus"),
    E("ea_chengfu_ancestral_burden", "concept", "Chengfu: the inherited burden of ancestors' deeds",
      "A Han-era Daoist idea that misdeeds are passed to descendants, so retribution is collective and family-based, in contrast with Buddhist karma, which belongs to the individual.",
      """The Taiping jing teaches chengfu, 'inheriting a burden': ancestors' wrongs weigh on descendants, who may suffer for them and can be relieved by moral
      repair or ritual. This makes retribution a family matter. When Buddhism arrived with individual karma, Chinese writers had to reconcile the two; the usual solution
      was merit-transfer (descendants' rites and good deeds help the dead) and the ledger of family merit. The idea also shows up in popular beliefs about
      family fortune and ancestor veneration.""",
      traditions=("east_asian_retribution",), tags=("chengfu", "ancestors", "collective", "han dynasty"),
      aliases=("chengfu", "inherited burden", "ancestral guilt", "taiping jing"),
      related=("ea_ganying_pian", "merit_transfer", "shraddha_pinda_dana", "shared_collective_karma"), sources=("taiping_jing", "ganying_pian"), confidence="scholarly_consensus"),
    E("ea_ledgers_merit_demerit", "practice", "Ledgers of merit and demerit (gongguoge)",
      "Late-imperial Chinese practice of scoring daily deeds in a ledger, with points for good and bad acts, to manage one's moral account and fortune.",
      """Ledgers (gongguoge) assign merit points to acts such as saving a life or helping the poor and demerit points to wrongs, so that a person can keep a
      moral account. Cynthia Brokaw's study shows how they flourished in the Ming and Qing as a Confucian-Daoist-Buddhist practice for self-cultivation,
      and how the same sources worry about hypocrisy (doing good for score). Yuan Liaofan's Four Lessons (c. 1600) is a famous related text. The ledger is the
      most literal 'karma accounting' practice and is criticised by thinkers who say that moral worth is not a currency.""",
      traditions=("east_asian_retribution",), tags=("ledger", "merit points", "ming", "qing", "self-cultivation"),
      aliases=("gongguoge", "ledger of merit and demerit", "yuan liaofan", "four lessons", "merit ledger"),
      related=("ea_ganying_pian", "merit_making_dana", "buddhist_ethics_theory"), sources=("brokaw1991",), confidence="scholarly_consensus"),
    E("ea_ten_kings_hell_diyu", "cosmology", "The Ten Kings of Hell (Diyu) and the funerary rites",
      "Chinese popular Buddhism pictures ten courts of judgment (Yama is the fifth) through which the dead pass in the first 49 days, then at 100 days, one year and three years; descendants' offerings and merit-making can help.",
      """The cult of the Ten Kings took shape in Tang-dynasty China (Teiser, 1994) in a scripture composed in China. Each court judges the dead at a fixed interval:
      seven times at seven-day intervals (the 'seven-sevens'), then at the hundredth day, one year and three years. The tenth king sends the soul to the wheel of
      rebirth. Relatives hold rites and make offerings to improve the verdict. In Japan the same system yielded the Ten Kings belief and later the Thirteen
      Buddhas rite. The scheme is a bureaucratic version of the Buddhist realms, matched to the pattern of Chinese government.""",
      traditions=("east_asian_retribution", "mahayana"), tags=("ten kings", "yama", "diyu", "hell", "49 days", "funeral"),
      aliases=("ten kings", "shiwang", "diyu", "ten courts of hell", "king yama chinese", "enma", "seven sevens"),
      related=("buddhist_hells", "six_bardos", "death_rites_compared", "ksitigarbha_dizang_jizo"), sources=("teiser1994",), confidence="scholarly_consensus"),
    E("ksitigarbha_dizang_jizo", "concept", "Ksitigarbha (Dizang, Jizo): the bodhisattva of the hells",
      "A bodhisattva who vowed to save beings in the hells; in East Asia he is the protector of the dead, travellers and, in Japan (Jizo), children.",
      """The Ksitigarbha Sutra tells how, in a past life, he saved his mother from hell and vowed not to become a Buddha until the hells are empty. In China he
      became the main figure of funerary rites; in Japan, as Jizo, he is also the guardian of travellers, and especially of children's souls (the legend of children
      piling stones at the river of the dead). Stone Jizo statues are dressed in bibs and hats by bereaved parents. The figure shows how compassion is built into the system:
      even the hells have a rescuer.""",
      traditions=("mahayana", "east_asian_retribution"), tags=("ksitigarbha", "dizang", "jizo", "hell", "compassion", "children"),
      aliases=("dizang", "jizo", "ksitigarbha", "jizo bosatsu", "earth store bodhisattva"),
      related=("mizuko_kuyo_japan", "ea_ten_kings_hell_diyu", "buddhist_hells", "merit_transfer"), sources=("ksitigarbha_sutra", "teiser1994"), confidence="tradition_internal"),
    E("genshin_ojoyoshu", "text", "Genshin's Ojoyoshu (985): hell, Pure Land and the deathbed",
      "A Tendai monk's manual on being reborn in the Pure Land, famous for vivid descriptions of the six realms (especially hell) and for the deathbed nembutsu; it shaped Japanese art and religion.",
      """Genshin (942-1017) compiled the Ojoyoshu in 985, gathering scriptural passages on the six realms, the joys of the Pure Land and methods of nembutsu
      recitation. Its hell descriptions influenced Japanese painting and popular fear of the realms; its instructions for a good death (holding a cord
      attached to a Buddha image and reciting the name) influenced the rites of the dying. It is a basis for later Pure Land teachers such as Honen and Shinran.""",
      traditions=("mahayana", "east_asian_retribution"), tags=("genshin", "pure land", "hell", "deathbed", "nembutsu", "japan"),
      aliases=("ojoyoshu", "genshin", "essentials of birth in the pure land", "rokudo"),
      related=("pure_land_other_power", "last_thoughts_at_death", "buddhist_hells"), sources=("genshin",), confidence="historical_fact"),
    E("nichiren_transforming_karma", "concept", "Nichiren: 'lessening karmic retribution' and transforming karma",
      "Nichiren read persecution suffered for the Lotus Sutra as heavy karma from past slander of the Dharma, brought to light in this life; modern Nichiren groups speak of transforming (not erasing) karma by chanting.",
      """In Nichiren's writings, the doctrine of tenju kyoju ('lessening of karmic retribution') holds that grave karma that would ripen in hell can be received in a lighter form in
      this life as a result of upholding the Lotus Sutra. Modern groups (e.g., Soka Gakkai) speak of 'changing poison into medicine' and transforming one's karma
      through chanting and 'human revolution'. This is a distinctive claim: karma is not just stored but converted by a practice. Outsiders note that it
      also provides an interpretation for hardship.""",
      traditions=("mahayana",), tags=("nichiren", "lotus sutra", "tenju kyoju", "soka gakkai", "transformation"),
      aliases=("nichiren", "tenju kyoju", "lessening karmic retribution", "change poison into medicine", "soka gakkai", "daimoku"),
      related=("four_opponent_powers", "salt_crystal_simile", "karma_trauma_care"), sources=("nichiren",), confidence="tradition_internal"),
    E("mizuko_kuyo_japan", "practice", "Mizuko kuyo: Japanese rites for miscarried, aborted and stillborn children",
      "Rites in which parents dedicate offerings and statues (often Jizo) to 'water children'; scholars discuss their consolation, commercialisation and fears of vengeful spirits.",
      """Mizuko kuyo ('memorial service for water children') became widespread in Japan from the 1970s. Parents offer prayers, small statues and clothing for fetuses lost to
      miscarriage, abortion or stillbirth, under the protection of Jizo. William LaFleur situates it within Buddhist views of life and loss; Helen Hardacre
      documents that some temples marketed fear of fetal spirits to sell services, while others offered gentle consolation. The ritual has spread abroad (Jeff Wilson).
      It illustrates how karma and rebirth ideas are used in grief rituals, with the question of consolation versus coercion debated by scholars.""",
      traditions=("mahayana", "east_asian_retribution"), tags=("mizuko kuyo", "jizo", "grief", "japan", "ritual"),
      aliases=("mizuko kuyo", "mizuko kuyō", "water children", "jizo children", "fetus memorial japan"),
      related=("ksitigarbha_dizang_jizo", "merit_transfer", "death_rites_compared"), sources=("hardacre1997", "lafleur1992", "wilson2009"), confidence="scholarly_consensus"),

    # ---------------------------------------------------------------- Zoroastrian, Manichaean, Gnostic
    E("zoroastrian_afterlife", "concept", "Zoroastrian judgment and renovation: a moral afterlife without reincarnation",
      "After death the soul waits three nights, meets its own conscience (daena) at the Chinvat Bridge, is weighed, and goes to the House of Song or the House of Lies; at the end of time all are renewed (Frashokereti).",
      """In the mainstream tradition, the soul stays near the body for three nights, and on the fourth dawn crosses the Chinvat Bridge, judged by Mithra, Sraosha and Rashnu;
      the righteous reach the House of Song, the wicked fall. A middle state (Hamistagan) exists for those with balanced accounts. At Frashokereti, the dead are
      raised and the world is purified. There is no reincarnation in orthodox Zoroastrianism, though some modern Parsis influenced by Theosophy adopted it. The scheme is
      a major moral-afterlife model that influenced Jewish, Christian and Islamic eschatology, as scholars (Boyce) discuss.""",
      traditions=("ancient_dualist_gnostic",), tags=("zoroastrian", "chinvat", "judgment", "frashokereti", "parsi"),
      aliases=("zoroastrianism", "chinvat bridge", "frashokereti", "parsi afterlife", "daena", "hamistagan", "zoroastrian reincarnation"),
      related=("christian_objections_to_reincarnation", "manichaean_transmigration"), sources=("boyce1979", "zaehner1961"), confidence="scholarly_consensus"),
    E("manichaean_transmigration", "concept", "Manichaeism: freeing light and the fate of souls",
      "Mani's dualism taught that light is imprisoned in matter; the Elect free it by their diet and conduct, Hearers support them and are reborn until they can become Elect, and sinners may be reborn in lower forms.",
      """Manichaeism (3rd c. CE) divided followers into the Elect (monastics) and the Hearers (laity). Hearers, by serving the Elect, can hope to be reborn as Elect;
      souls that fail may be reborn in other human bodies, in animals or plants, or be condemned. The religion spread from the Roman Empire to Central Asia and China; Augustine
      was a Hearer for nine years. The system shares features with Indian ideas but with a cosmic dualism, and our sources are partly polemical.""",
      traditions=("ancient_dualist_gnostic",), tags=("mani", "manichaean", "elect", "hearers", "light"),
      aliases=("manichaeism", "mani", "manichaean reincarnation", "elect and hearers"),
      related=("zoroastrian_afterlife", "gnostic_hermetic_rebirth", "cathars_bogomils"), sources=("lieu1985",), confidence="disputed"),
    E("gnostic_hermetic_rebirth", "concept", "Gnostic reports and texts on rebirth",
      "Irenaeus reports that Carpocratians taught souls pass through bodies until all deeds are paid; the Apocryphon of John and Pistis Sophia have souls cast into other bodies until they gain knowledge.",
      """Gnostic movements differ widely. In Against Heresies 1.25 Irenaeus (a hostile source) says the Carpocratians taught that souls must go through all kinds of
      actions and are sent into bodies until they have 'paid the last penny'. The Apocryphon of John (Nag Hammadi Codex II) says that souls that did not gain
      knowledge are cast into other flesh. Pistis Sophia describes souls punished and re-embodied. These texts are cited for early Christian-era reincarnation but are outside the
      mainstream Church and are heterogeneous.""",
      traditions=("ancient_dualist_gnostic", "christianity"), tags=("gnostic", "nag hammadi", "pistis sophia", "carpocrates", "irenaeus"),
      aliases=("gnosticism", "gnostic reincarnation", "pistis sophia", "apocryphon of john", "carpocratians", "nag hammadi"),
      related=("manichaean_transmigration", "origen_preexistence", "myth_553_council"), sources=("irenaeus", "apocryphon_john"), confidence="disputed"),
    E("norse_helgi_rebirth", "concept", "Norse sources: Helgi and Sigrun reborn",
      "A prose note ending Helgakvida Hundingsbana II says people were once believed to be reborn and that Helgi and Sigrun were; the rare explicit Norse statement.",
      """The Poetic Edda poem about Helgi Hundingsbane ends with a note that people believed in rebirth in ancient times, which is now called an old wives' tale, and
      that Helgi and Sigrun were said to have been reborn. It is one of the few explicit Old Norse references and is written down centuries after pre-Christian belief.
      Scholars debate whether it reflects authentic belief or a later literary idea; no wider Norse doctrine of rebirth can be established from it.""",
      traditions=("indigenous",), tags=("norse", "edda", "helgi", "sigrun"),
      aliases=("norse reincarnation", "viking reincarnation", "helgi sigrun", "edda rebirth"),
      related=("caesar_druids_claim", "indigenous_lineage_rebirth"), sources=("poetic_edda",), confidence="disputed"),
    E("bahai_view", "concept", "Baha'i teaching: the soul progresses after death; reincarnation is rejected",
      "Abdu'l-Baha's Some Answered Questions rejects transmigration and reincarnation; the soul continues to progress in spiritual worlds, and scriptural 'return' (e.g., Elijah as John) means return of qualities.",
      """Abdu'l-Baha argues that the soul does not return to the earthly body but advances in the divine worlds, and that texts speaking of 'return' refer to the
      reappearance of the same spiritual qualities in a new person (as with Elijah and John the Baptist). The Baha'i position is thus a clear modern religion with
      a developed afterlife and an explicit rejection of rebirth. The chapter number varies by edition.""",
      traditions=("heterodox_middle_east",), tags=("bahai", "abdul-baha", "soul", "progress", "return"),
      aliases=("bahai reincarnation", "baha'i", "bahá'í", "some answered questions", "abdul baha reincarnation"),
      related=("christian_objections_to_reincarnation", "sufi_rumi_evolution"), sources=("saq",), confidence="textual"),
    E("mormon_premortal_existence", "concept", "Latter-day Saint teaching: pre-mortal existence, one mortal life",
      "LDS doctrine holds that spirits lived before birth with God and that this life is the single probation (Alma 34:32-35); reincarnation is rejected, and vicarious ordinances for the dead are practised.",
      """Latter-day Saints believe in a pre-mortal existence, so the doctrine of pre-existence is present without rebirth. The Book of Mormon says this life is the time to prepare to meet
      God (Alma 34:32-35) and that there is no second earthly probation. The Church practises baptism and other ordinances on behalf of the dead (cf. 1 Corinthians 15:29), a
      form of vicarious help for the deceased that resembles merit transfer in its function.""",
      traditions=("christianity",), tags=("mormon", "lds", "premortal", "baptism for the dead"),
      aliases=("mormon reincarnation", "lds pre-existence", "baptism for the dead", "premortal existence", "latter-day saints"),
      related=("origen_preexistence", "christian_objections_to_reincarnation", "merit_transfer"), sources=("alma34",), confidence="textual"),
    E("aboriginal_spirit_child", "concept", "Central Australian spirit-child beliefs: conception and return",
      "Early ethnographers (Spencer and Gillen) described spirit-children associated with places who enter women at conception; whether this amounts to reincarnation is disputed and varies by group.",
      """Spencer and Gillen's The Native Tribes of Central Australia (1899) reported that Arrernte people explained conception by a spirit-child associated with a site entering a woman,
      which fixes the child's totemic identity. Later ethnographers (e.g., Strehlow) described the picture differently, and whether the spirit is 'recycled' from an earlier
      person is debated. Descriptions differ among Aboriginal groups and periods, so this entry is deliberately cautious and should not be generalised to all Aboriginal
      or Oceanic peoples.""",
      traditions=("indigenous",), tags=("aboriginal", "arrernte", "spirit child", "conception", "totem"),
      aliases=("aboriginal reincarnation", "spirit child", "arrernte", "conception site", "australian aboriginal rebirth"),
      related=("indigenous_lineage_rebirth", "caesar_druids_claim"), sources=("spencer_gillen1899",), confidence="disputed"),

    # ---------------------------------------------------------------- Hindu additions
    E("shaiva_karma_mala", "concept", "Shaiva Siddhanta and Kashmir Shaivism: karma as one of the three malas (impurities)",
      "The soul (pasu) is bound by three bonds: anava (primal ignorance and ego), karma, and maya; Shiva's grace (arul / shaktipata) matures and removes them.",
      """In Shaiva Siddhanta (Meykandar, Tirumular), pati (Lord), pasu (soul) and pasa (bonds) are eternal. The bonds are anava mala (inherent ignorance), karma mala (the action-residue that
      fuels rebirth) and maya mala (the material stuff of embodiment). Liberation comes when Shiva's grace, working through the guru, ripens the malas and releases the
      soul. Kashmir Shaivism (Abhinavagupta) also names three malas and teaches shaktipata, the descent of grace. Both are theistic grace-over-karma systems and are the
      Shaiva counterpart of Vishishtadvaita's prapatti.""",
      traditions=("dharmashastra_puranic", "vishishtadvaita"), tags=("shaiva", "mala", "anava", "grace", "shaktipata", "tamil"),
      aliases=("shaiva siddhanta", "three malas", "anava mala", "karma mala", "maya mala", "shaktipata", "kashmir shaivism", "pati pasu pasa", "arul"),
      related=("karma_and_grace_theistic", "karma_three_kinds_hindu", "moksha_in_hindu_schools"), sources=("sivajnanabodham", "abhinavagupta"), confidence="tradition_internal"),
    E("bhakti_saints_on_karma", "concept", "Bhakti poets on karma: grace, name and the critique of birth",
      "Alvars and Nayanars sing of grace that outweighs karma; Kabir rejects caste and ritual merit; Tulsidas affirms that the world is governed by karma, so both emphases coexist in bhakti.",
      """Tamil Alvars (Vishnu) and Nayanars (Shiva) present divine grace as the remedy for karma, a view later systematised by Sri Vaishnava and Shaiva theologians. Kabir (15th c.)
      rejected birth-status, pilgrimages and ritual as sources of merit, and taught remembrance of the divine name. Tulsidas's Ramcharitmanas has a widely quoted couplet that the
      world is governed by karma and everyone tastes what he does, showing that bhakti authors also affirm the law. The texts therefore combine moral causation with grace.""",
      traditions=("vishishtadvaita", "dharmashastra_puranic"), tags=("bhakti", "kabir", "tulsidas", "alvars", "nayanars", "grace"),
      aliases=("kabir karma", "tulsidas karma", "karma pradhan bishwa kari rakha", "alvars", "nayanars", "bhakti karma"),
      related=("karma_and_grace_theistic", "shaiva_karma_mala", "caste_and_karma_critique", "karma_and_grace_sikh"), sources=("kabir", "ramcharitmanas", "ramanuja"), confidence="scholarly_consensus"),
    E("tirukkural_fate_effort", "text", "Tirukkural on fate (oozh) and effort",
      "The Tamil ethical classic says fate is hard to avert (ch. 38) yet persistent effort can overcome even fate (ch. 62); it presents karma-like fate and human striving together.",
      """The Tirukkural (c. 1st-5th century CE, dating debated) devotes chapter 38 to Oozh (fate), which it describes as very powerful, and chapter 62 to the quality of
      effort, which says that even if fate does not favour, effort yields its wage and that unwearied striving can turn fate back. The paired chapters
      show the standard Indian compromise: past action shapes conditions, present effort still counts. The Tamil word vinai (action, karma) and the idea of a
      beginningless cycle are also found in Tamil Jain, Buddhist and Shaiva literature.""",
      traditions=("dharmashastra_puranic",), tags=("tirukkural", "tamil", "fate", "effort", "oozh", "vinai"),
      aliases=("tirukkural", "thirukkural", "kural", "tiruvalluvar", "oozh", "vinai", "tamil karma"),
      related=("daiva_vs_purushartha", "karma_vs_fate_determinism"), sources=("tirukkural",), confidence="textual"),
    E("mahabharata_karma_stories", "story", "Karma in the Mahabharata and Ramayana: Mandavya's curse, Dasharatha, Gandhari",
      "Epic stories of karma: the sage Mandavya curses Dharma to be born as Vidura, changing the age of moral responsibility; Dasharatha's accidental killing returns as a curse of grief; Gandhari's curse on the Yadavas.",
      """In the Mahabharata (Adi Parva) the sage Mandavya, impaled for a theft he did not commit, learns from Dharma that he had pierced insects as a child; he curses Dharma to be born as a
      Shudra (Vidura) and declares that acts before the age of fourteen do not count as sin, an early statement on responsibility. In the Ramayana (Ayodhya Kanda 63), Dasharatha unwittingly
      kills the young Shravana, and the boy's blind parents curse him to die of grief for a son, which is fulfilled when Rama goes into exile. In the Mahabharata's Mausala Parva, Gandhari's
      curse leads to the destruction of Krishna's Yadava clan. Popular retellings add many past-life explanations that are not in the critical editions.""",
      traditions=("dharmashastra_puranic",), tags=("mahabharata", "ramayana", "mandavya", "dasharatha", "curse", "epic"),
      aliases=("mandavya", "vidura birth", "dasharatha curse", "shravana kumara", "gandhari curse", "epic karma stories", "ramayana karma"),
      related=("karma_manu_three_doors", "prayashchitta_expiation", "savitri_satyavan_story"), sources=("mahabharata", "ramayana"), confidence="textual"),
    E("savitri_satyavan_story", "story", "Savitri and Satyavan: winning back life by dharma",
      "In the Mahabharata (Vana Parva) Savitri follows Yama, who is moved by her wisdom to grant boons and finally returns her husband's life; the story praises steadfast dharma against fated death.",
      """Savitri marries Satyavan knowing, from a sage's prediction, that he will die in a year. When Yama takes his life, she follows him; her wise replies win several boons,
      including the sight of her father-in-law, and a final boon of sons that implicitly requires Satyavan's life. The story is told as an example of the power of virtue and
      persistence over destiny, and thus belongs to the fate-versus-effort discussion. It is not a rebirth story.""",
      traditions=("dharmashastra_puranic",), tags=("savitri", "satyavan", "yama", "dharma", "fate"),
      aliases=("savitri", "satyavan", "savitri satyavan", "pativrata mahatmya", "yama and savitri"),
      related=("daiva_vs_purushartha", "katha_nachiketa_yama", "mahabharata_karma_stories"), sources=("mahabharata",), confidence="textual"),
    E("ayurveda_karmaja_vyadhi", "concept", "Ayurveda: karma, daiva and effort in the causes of disease",
      "Ayurvedic texts name past-life action (daiva) as one cause of illness and present effort (purushakara) as another, but stress that treatment and conduct work; Charaka also gives non-karmic causes of disease.",
      """The Charaka Samhita (Vimana 3 and elsewhere) defines daiva as action done in a previous body and purushakara as present effort, and teaches that both matter, with effort and
      treatment decisive in most cases. It lists other causes of disease: unsuitable contact of the senses, 'crimes against wisdom' (prajnaparadha) and the effect of time and season.
      Later traditions speak of 'karmaja' disease for conditions attributed to past deeds. The Ayurvedic position is practical: even if a condition has karmic roots, treatment and good conduct are called for.
      This parallels the Buddhist Sivaka Sutta's list of non-karmic causes of illness.""",
      traditions=("dharmashastra_puranic",), tags=("ayurveda", "disease", "charaka", "daiva", "purushakara", "karmaja"),
      aliases=("karmaja vyadhi", "ayurveda karma", "charaka daiva purushakara", "disease and karma", "prajnaparadha"),
      related=("daiva_vs_purushartha", "kamma_not_determinism", "karma_disability_stigma"), sources=("charaka", "sn_36_21"), confidence="tradition_internal"),
    E("arya_samaj_karma", "concept", "Arya Samaj: karma and rebirth without idols or ancestor rites",
      "Dayananda Saraswati's reform movement (founded 1875) affirms karma and rebirth with God as just dispenser, but rejects idol worship, pilgrimage, caste by birth and shraddha rites for the departed.",
      """Dayananda's Satyarth Prakash teaches three eternal entities (God, soul, matter), accepts karma and rebirth of souls, and rejects image worship, caste by birth, and ancestor rites for the dead,
      reinterpreting shraddha as service to living elders. The movement is an example of a modern Hindu reform that keeps the doctrine but removes the ritual economy that grew around it.""",
      traditions=("modern_movements", "dharmashastra_puranic"), tags=("arya samaj", "dayananda", "reform", "shraddha"),
      aliases=("arya samaj", "dayananda saraswati", "satyarth prakash", "hindu reform karma"),
      related=("shraddha_pinda_dana", "caste_and_karma_critique", "person_vivekananda"), sources=("satyarth_prakash",), confidence="historical_fact"),
    E("cosmic_time_cycles", "cosmology", "Cosmic time cycles: yugas, kalpas, Jain wheel of time and Buddhist aeons",
      "Hindu mahayuga = 4.32 million years, kalpa = 1,000 mahayugas (a day of Brahma); Jain time turns through ascending and descending halves of six ages; Buddhist kalpas are incalculably long; the Ajivika cycle was 8.4 million great aeons.",
      """Hindu tradition (Vishnu Purana) divides a mahayuga into Krita (1,728,000 years), Treta (1,296,000), Dvapara (864,000) and Kali (432,000), and says a thousand mahayugas make a kalpa, a day of Brahma
      (about 4.32 billion years); Kali Yuga is traditionally dated from 3102 BCE. Jainism describes time as a wheel with a descending (avasarpini) and an ascending (utsarpini)
      half, each of six ages, with 24 tirthankaras in each half; we are said to live in the fifth age of the descending half. Buddhist texts use kalpas so long that they are described
      by similes (a mountain worn away by silk), and our aeon is said to have five buddhas. The Ajivika scheme was 8.4 million great aeons. These scales give karma and rebirth their
      cosmological background: samsara has no discoverable beginning.""",
      traditions=("dharmashastra_puranic", "jainism", "theravada", "ajivika_materialist"), tags=("yuga", "kalpa", "time", "avasarpini", "aeon", "cosmology"),
      aliases=("yuga", "kali yuga", "kalpa", "mahayuga", "avasarpini", "utsarpini", "aeon", "cosmic cycles", "day of brahma", "mahakappa"),
      related=("ajivika_niyati", "jain_four_gatis", "thirty_one_planes", "origin_of_karma_doctrine"), sources=("vishnu_purana_time", "jaini1979", "gethin1998"), confidence="tradition_internal"),
]


TRADITIONS = {
    "east_asian_retribution": {"name": "East Asian moral retribution (Chinese, Daoist, Buddhist, Japanese)", "region": "China, Japan, Korea, Vietnam", "era": "Han dynasty onward",
        "summary": "Chinese ideas of Heaven's response and inherited family burden combined with Buddhist karma: morality books, ledgers, Ten Kings of hell and rites for the dead."},
    "ancient_dualist_gnostic": {"name": "Zoroastrian, Manichaean and Gnostic traditions", "region": "Iran, Roman Empire, Central Asia", "era": "c. 1000 BCE onward",
        "summary": "Judgment and renovation without reincarnation (Zoroastrian); transmigration to free light or the soul (Manichaean, some Gnostic texts)."},
}
