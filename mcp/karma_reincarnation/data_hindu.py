"""Hindu / Vedic / Vedantic concept, text, story and practice entries for the Karma & Reincarnation MCP."""

from kb_engine import E

H = "dharmashastra_puranic"

ENTRIES = [
    E("karma_meaning_and_usage", "concept", "Karma: what the word means (and does not mean)",
      "Sanskrit karman, from the root kr 'to do': action, deed, ritual act, and by extension the result of action. Popular 'karma = fate' or instant cosmic payback is not the classical doctrine.",
      """The word karma (neuter noun karman; Pali kamma) means 'action'. In the Vedas it mainly meant ritual action. In the Upanishads and later
      it becomes moral action with consequences that carry beyond death. Usage then splits into several senses: (1) the deed; (2) the unseen
      potency or residue left by the deed (apurva, adrishta, samskara, karmashaya); (3) the result (karma-phala, vipaka); (4) the general law that
      deeds have consequences; (5) in everyday Indian speech, one's lot ('it is my karma'). Western pop usage ('good karma', instant payback)
      mixes (4) and (5) and loses the central point of classical thought: the quality of the action, above all its intention, shapes later
      experience, and the system is meant to explain and then end suffering, not just to reward or punish. Neither the Buddhist nor the
      Hindu schools equate karma with strict predestination (see karma_vs_fate_determinism).""",
      traditions=("vedic", "advaita", "buddhism_early", "jainism"), tags=("definition", "etymology", "basics"),
      aliases=("karman", "kamma", "action", "deed", "law of karma"),
      related=("karma_vs_fate_determinism", "buddhist_karma_intention", "origin_of_karma_doctrine", "adrishta_apurva"),
      sources=("doniger1980", "halbfass2000", "reichenbach1990"), confidence="scholarly_consensus"),

    E("origin_of_karma_doctrine", "concept", "Where did the doctrine of karma and rebirth come from?",
      "Disputed. Rigveda has no clear rebirth; the Upanishads, Buddhism and Jainism state it c. 6th-5th c. BCE. Theories: Vedic development, eastern non-Vedic origin, or independent invention.",
      """Four main views. (1) Internal Vedic development (P. V. Kane; Doniger O'Flaherty): from the idea of 'redeath' in the Brahmanas, merit
      transfer and ancestor rites (shraddha) toward rebirth. (2) Kshatriya origin: Upanishadic narratives (Chandogya 5.3, Brihadaranyaka 6.2,
      Kaushitaki 1) present the teaching as a royal secret handed to Brahmins. (3) Greater Magadha thesis (Bronkhorst): karma and rebirth belong
      to the shramana milieu of eastern India (Buddhism, Jainism, Ajivikas) and entered Brahmanism from outside. (4) Comparative view
      (Obeyesekere): rebirth eschatologies are found independently in many cultures. The textual order is clear (the Brihadaranyaka is the first
      clear Sanskrit statement, and Yajnavalkya is the speaker), the causal history is not. Dating of all early texts is uncertain, so
      'earliest' claims are about the oldest surviving written witnesses.""",
      traditions=("vedic", "buddhism_early", "jainism", "ajivika_materialist"), tags=("history", "origins", "greater magadha", "debate"),
      related=("punarmrityu_redeath", "five_fires_two_paths", "yajnavalkya_artabhaga"),
      sources=("kane_dharmashastra", "doniger1980", "bronkhorst2007", "bronkhorst2011", "obeyesekere2002", "britannica_upanishads"), confidence="disputed"),

    E("punarmrityu_redeath", "concept", "Punarmrityu: 'redeath' in the Brahmanas",
      "The Vedic idea that one can die again in the next world after one's heavenly merit is used up; a precursor of rebirth.",
      """In the Brahmana literature, a person who has performed sacrifices attains heaven but there is a risk of 'dying again'
      (punarmrityu). Ritual knowledge is said to protect against it. This provides the conceptual step from a single afterlife to repeated
      existence: if the afterlife ends, something must follow. Doniger O'Flaherty states that the Vedas contain redeath but not rebirth; Kane
      points out that the Rigveda already knows the two paths (of the gods and the fathers) and that the doctrine takes shape in the Upanishads.""",
      traditions=("vedic",), tags=("brahmanas", "history", "afterlife"), aliases=("redeath", "punar mrityu"),
      related=("origin_of_karma_doctrine", "five_fires_two_paths"), sources=("doniger1980", "kane_dharmashastra"), confidence="scholarly_consensus"),

    E("five_fires_two_paths", "text", "The five-fires doctrine and the two paths (Chandogya 5.3-10; Brihadaranyaka 6.2)",
      "Early Upanishadic account: the dead go by the path of the gods (no return) or the path of the fathers (return via moon, rain, food, semen, womb); conduct fixes the kind of womb.",
      """Aruni asks King Pravahana Jaivali five questions he cannot answer and is taught the 'five fires' (heaven, rain-cloud, earth, man,
      woman) into which offerings of faith, soma, rain, food and semen are poured, so that the person comes to be. After death, those who know
      this and those who practise faith and austerity in the forest go by the path of the gods to light, the sun and ultimately Brahman, with no
      return (devayana). Those who give gifts and do rites go by the path of the fathers to the moon and then return through space, wind, rain,
      food, and are reborn; their conduct determines whether the womb is good (brahmin, kshatriya, vaishya) or foul (dog, pig, outcaste). A
      'third place' is for small creatures that neither path takes. Scholars read this as a key stage where karma, rebirth and
      the ritual cosmos are joined; the royal origin of the teaching (a king instructs a priest) is part of the evidence for the Kshatriya
      origin theory.""",
      traditions=("vedic",), tags=("upanishads", "devayana", "pitryana", "cosmology"), aliases=("panchagni vidya", "devayana", "pitryana"),
      related=("origin_of_karma_doctrine", "yajnavalkya_artabhaga", "moksha_in_hindu_schools"),
      sources=("chu", "bau", "kaushitaki", "kane_dharmashastra"), confidence="textual"),

    E("yajnavalkya_artabhaga", "text", "Yajnavalkya and Artabhaga: karma is what remains (Brihadaranyaka 3.2.13, 4.4)",
      "Asked what remains of a person at death, Yajnavalkya takes Artabhaga aside and says: karma. Elsewhere desire is the root: as one desires, so one acts and becomes.",
      """Britannica describes this passage as the first Sanskrit exposition of karma and rebirth. In 3.2.13, after the bodily parts return to
      their cosmic sources, Yajnavalkya says privately that what survives is karma: one becomes good by good action and bad by bad. In 4.4 he
      gives the psychology: a person is made of desire; as the desire, so the will; as the will, so the deed; as the deed, so the destination.
      Two similes explain the transition: a caterpillar at the end of a leaf draws itself to another, and a goldsmith takes a piece of gold and
      fashions a newer, finer form. The one without desire does not depart: 'being Brahman, he goes to Brahman' (4.4.6), the earliest statement of
      liberation in life. Hans Henrich Hock reads the Yajnavalkya cycle as showing that the doctrine had existed long enough by then
      to be quoted from earlier verses.""",
      traditions=("vedic", "advaita"), tags=("upanishads", "desire", "liberation", "yajnavalkya"), aliases=("yajnavalkya", "artabhaga", "caterpillar simile"),
      related=("origin_of_karma_doctrine", "five_fires_two_paths", "karma_three_kinds_hindu", "jivanmukti"),
      sources=("bau", "britannica_upanishads"), confidence="textual"),

    E("katha_nachiketa_yama", "story", "Nachiketa and Yama (Katha Upanishad)",
      "A boy asks Death what happens after we die; Yama teaches the Self, distinguishes the good (shreyas) from the pleasant (preyas), and says rebirth follows deeds and knowledge.",
      """Nachiketa, given by his father to Death, is granted three boons and uses the third to ask whether a person exists after dying. Yama tests him
      with wealth and long life, then teaches that the self is not born and does not die (1.2.18; echoed by Gita 2.20), that the choice of the good
      over the pleasant leads to wisdom, and (2.2.7) that some souls enter wombs and others stationary things 'according to their deeds and
      their knowledge'. The text is a frequently-taught 'death and meaning' story and a bridge between the ritual and the knowledge strands of
      the Upanishads.""",
      traditions=("vedic", "advaita"), tags=("upanishads", "death", "atman"), aliases=("nachiketa", "yama", "death teaches"),
      related=("yajnavalkya_artabhaga", "moksha_in_hindu_schools"), sources=("katha",), confidence="textual"),

    E("karma_three_kinds_hindu", "concept", "Sanchita, prarabdha, agami (kriyamana): the three kinds of karma",
      "Vedanta's classification: stored (sanchita), already-started and now ripening (prarabdha), and new (agami/kriyamana) karma. Knowledge burns the first and third; the second must run out.",
      """Sanchita is the accumulated store from all past lives. Prarabdha is the portion that has begun to bear fruit and gave this body, family
      and main circumstances. Agami (kriyamana) is the new karma being made now. Brahma Sutra 4.1.13-19 holds that knowledge of Brahman
      destroys the knower's stored and future karma but prarabdha is exhausted by experience; Gita 4.37 says the fire of knowledge reduces
      all karma to ashes. Hence Shankara's jivanmukta lives on until prarabdha is spent (arrow-already-shot, potter's wheel). Critics ask what
      the distinction means for a person who has no way to test whether a given event is 'prarabdha', and some devotional schools hold that
      grace can cancel even prarabdha. The three-fold classification is a systematisation by the commentators, not found in the earliest texts.""",
      traditions=("advaita", "vishishtadvaita", "dharmashastra_puranic"), tags=("classification", "sanchita", "prarabdha", "agami", "kriyamana"),
      aliases=("sanchita karma", "prarabdha karma", "agami karma", "kriyamana", "sanchit", "prarabdha"),
      related=("jivanmukti", "karma_and_grace_theistic", "karma_in_jyotisha", "yoga_karmashaya_three_fruits"),
      sources=("brahmasutra", "shankara_bs", "panchadashi", "gita"), confidence="tradition_internal"),

    E("karma_manu_three_doors", "text", "Manusmriti ch. 12: karma of mind, speech and body, and rebirth",
      "Manu divides action into three doors and links each class of wrong to a type of rebirth; births follow the guna that dominates.",
      """Manusmriti 12 begins from the premise that action springs from mind, speech and body, and rates mind the chief. It lists three
      mental wrongs (coveting another's goods, planning harm, holding false views), four of speech (harshness, lying, slander, idle talk) and three
      of body (theft, unsanctioned violence, adultery with another's wife). Following the text, bodily wrongs lead to rebirth as plants and
      other immobile beings, verbal wrongs to birds and beasts, and mental wrongs to the lowest human births (12.9). The next verses
      assign sattva, rajas and tamas to destinies from gods to animals. For scholars this is the normative Brahmanical statement and also
      the source of harder social uses of karma (low birth as result of past sin).""",
      traditions=(H,), tags=("dharmashastra", "mind speech body", "rebirth in animals"), aliases=("manu 12", "manusmriti"),
      related=("gunas_and_rebirth", "caste_and_karma_critique", "hindu_eight_point_four_million_births"),
      sources=("manu",), confidence="textual"),

    E("gunas_and_rebirth", "concept", "The three gunas and the quality of rebirth (Gita 14; Manu 12)",
      "Sattva, rajas and tamas colour action and, per Gita 14.14-15 and Manu, the state one is born into: wise, active, or deluded wombs.",
      """The Gita says that those who die when sattva prevails reach the pure worlds of the knowers, those who die in rajas are born among
      people attached to action, and those who die in tamas are born in deluded wombs. Gita 3.27 adds the key Vedantic correction: it is
      the gunas of nature that act; the one deluded by ego thinks 'I am the doer'. So the guna-karma-birth chain is not a punitive scheme but a
      psychological and cosmological classification. Samkhya gives the technical frame: the subtle body carries the impressions of past
      gunas and chooses its next body accordingly.""",
      traditions=(H, "advaita", "samkhya_yoga"), tags=("gunas", "sattva", "rajas", "tamas", "rebirth"),
      aliases=("guna", "sattva", "rajas", "tamas", "three modes"),
      related=("karma_manu_three_doors", "gita_five_factors_of_action", "karma_yoga_nishkama"),
      sources=("gita", "manu", "sankhyakarika"), confidence="textual"),

    E("gita_rebirth_garments", "text", "Gita 2.13 and 2.22: the self changes bodies like clothes",
      "Krishna's teaching that the embodied self passes through childhood, youth and age and then to another body, as a person puts on new clothes.",
      """In the second chapter Krishna argues that grief over death is misplaced because the self is not born and does not die, and that a
      new body follows an old one as new garments replace worn ones (2.22). Elsewhere (4.5) he says that his many births and Arjuna's are past,
      though only he remembers them; and (8.6) that the state of mind at death shapes what one reaches. The image of clothing has been criticised
      philosophically because it treats the body as external to the self; Advaita and Vishishtadvaita interpret it differently (the jiva
      versus the body of God).""",
      traditions=(H, "advaita", "vishishtadvaita"), tags=("gita", "death", "body", "atman"),
      aliases=("vasamsi jirnani", "worn garments", "gita 2.22"),
      related=("gita_fallen_yogi", "karma_yoga_nishkama"), sources=("gita",), confidence="textual"),

    E("karma_yoga_nishkama", "concept", "Karma yoga / nishkama karma: action without clinging to results",
      "The Gita's answer to the question of how to act without accumulating binding karma: do your duty, renounce the fruit, offer it to God (2.47, 3.9, 5.10, 9.27).",
      """Arjuna asks whether renouncing action or doing it is better; Krishna says that the choice is not between acting and not acting (nobody
      can avoid action: 3.5), but between bound and unbound action. 'You have a claim to action, not to its fruits' (2.47). Action done as
      sacrifice (3.9), without attachment, like a lotus leaf unaffected by water (5.10), and offered to God (9.27) does not bind. Interpretations
      vary: for Shankara it purifies the mind to prepare for knowledge; for Ramanuja it is a form of devotion; for Tilak it is an
      activist ethic; Vivekananda made 'selfless work' a global teaching. A common critique is that 'detachment from results' can be read to
      justify obedience or fatalism; defenders say it is an inner attitude, not indifference to outcomes.""",
      traditions=("advaita", "vishishtadvaita", "modern_movements", H), tags=("gita", "duty", "detachment", "service"),
      aliases=("nishkama karma", "karma yoga", "selfless action", "gita 2.47", "karmanye vadhikaraste"),
      related=("gita_five_factors_of_action", "karma_and_grace_theistic", "secular_buddhist_karma"),
      sources=("gita", "vivekananda_karma", "shankara_bs", "ramanuja"), confidence="textual"),

    E("gita_five_factors_of_action", "text", "Gita 18.14: the five factors of any action",
      "Every act has five causes: the seat (body), the agent, the instruments, the various efforts and 'daiva' (fate or the divine).",
      """Gita 18.13-16 lists five factors in the accomplishment of an action: the substrate (adhishthana, the body and its setting), the
      agent (karta), the various instruments (karana), the variety of efforts (cheshta), and daiva, translated 'fate' or 'the divine'. Krishna says that
      the person who sees himself as the sole agent does not see correctly. This list is cited to show that karma is not the only variable
      in what happens, which is the Hindu counterpart of the Buddhist Sivaka Sutta point that past deeds are only one cause among several.""",
      traditions=(H, "advaita"), tags=("gita", "agency", "daiva", "causation"), aliases=("five causes of action", "pancha karana"),
      related=("kamma_not_determinism", "daiva_vs_purushartha", "karma_yoga_nishkama"), sources=("gita",), confidence="textual"),

    E("gita_fallen_yogi", "text", "Gita 6.40-45: the unsuccessful yogi is not lost",
      "A yogi who falls short is reborn into a good family or a family of yogis and picks up the earlier practice; spiritual progress carries over.",
      """Arjuna asks what happens to one whose yoga fails; Krishna says such a person is not destroyed here or hereafter, and after dwelling in the
      worlds of the righteous is reborn into a pure and prosperous family or, rarely, a family of wise yogis, and regains the mental
      impressions from the previous body and tries again, 'carried by the former practice'. It is the Hindu answer to the question of what is
      the meaning of effort that does not finish in one life, and one of the textual bases for the idea of the 'old soul' later popularised in
      the West.""",
      traditions=(H, "vishishtadvaita"), tags=("gita", "yoga", "progress", "rebirth"), aliases=("yoga bhrashta", "unsuccessful yogi"),
      related=("gita_rebirth_garments", "samskara_vasana"), sources=("gita",), confidence="textual"),

    E("brahmasutra_cruelty_objection", "problem", "Is God cruel? Brahma Sutra 2.1.34-36 and the beginningless samsara",
      "Vedanta's reply to the charge that a creator would be partial or cruel: God acts in accordance with each being's karma, and since samsara has no beginning, there was never a first act to explain.",
      """Brahma Sutra 2.1.34 says God is not guilty of partiality or cruelty because he takes account of the beings' own actions. Objection:
      before creation there was no karma to explain differences. Answer (2.1.35-36): samsara is beginningless, so each karma has a prior
      karma. Critics note the regress and the fact that it explains inequality by pushing the explanation back indefinitely, an argument also
      used by Jains to deny a creator altogether. Madhva and Ramanuja make God's grace the extra factor; Mimamsa and Jain thinkers drop God and
      keep karma alone.""",
      traditions=("advaita", "vishishtadvaita", "dvaita", "mimamsa", "jainism"), tags=("theodicy", "God", "inequality", "problem"),
      aliases=("vaishamya nairghrinya", "beginningless samsara", "is god cruel"),
      related=("problem_of_evil_and_karma", "karma_and_grace_theistic", "jain_no_creator_karma_alone", "adrishta_apurva"),
      sources=("brahmasutra", "shankara_bs", "kaufman2005"), confidence="textual"),

    E("karma_and_grace_theistic", "concept", "Karma and divine grace in theistic Hinduism",
      "Devotional traditions hold that God can lift karmic consequences: prapatti (surrender), the divine name, or a guru's grace outweigh the ledger.",
      """Where a personal God is central, karma is not an impersonal machine but is administered by God (Nyaya, Ramanuja) and can be
      suspended by mercy. The Gita's 18.66 ('abandon all dharmas, take refuge in me alone; I shall release you from all sins') is the reference text.
      The Bhagavata Purana tells how Ajamila, a sinner, calls his son Narayana at death and is saved by the divine name. The Sri Vaishnava schools
      argue whether effort is needed (the monkey and cat analogies). In Shaiva Siddhanta, Shiva's grace (anugraha) removes the three
      impurities (mala) including karma. In Sikhism nadar plays the same role. Critics say grace reintroduces arbitrariness; defenders say it
      is what makes liberation possible at all.""",
      traditions=("vishishtadvaita", "dvaita", "sikhism"), tags=("grace", "bhakti", "prapatti", "ajamila"),
      aliases=("prapatti", "grace over karma", "divine name"),
      related=("ajamila_story", "karma_and_grace_sikh", "pure_land_other_power", "karma_three_kinds_hindu"),
      sources=("gita", "ramanuja", "bhagavata"), confidence="tradition_internal"),

    E("ajamila_story", "story", "Ajamila: the sinner saved by a name (Bhagavata Purana 6.1-3)",
      "A brahmin who had fallen into a wicked life calls out to his son 'Narayana' at death and is rescued from Yama's messengers by Vishnu's attendants.",
      """The Bhagavata Purana tells how Ajamila abandoned his dharma, took up robbery and lived with a courtesan. When death came, the messengers of
      Yama arrived, he cried out in terror for his youngest son, whose name was Narayana, and Vishnu's attendants intervened, saying that
      uttering the divine name, even unknowingly, outweighs vast sin. The story is the classic illustration of devotional grace overriding
      karmic debt, and is also the standard textual example in debates about whether sincerity or the mere word matters.""",
      traditions=("vishishtadvaita", H), tags=("bhakti", "grace", "death", "story"), aliases=("ajamila", "narayana name"),
      related=("karma_and_grace_theistic",), sources=("bhagavata",), confidence="textual"),

    E("jivanmukti", "concept", "Jivanmukti: liberation while living",
      "In Advaita, Yoga, Sikhism and some Buddhist readings, a person can be fully free while the body continues; the remaining karma runs out without producing new bondage.",
      """The Upanishads (Brihadaranyaka 4.4.7) already say that when all desires dwelling in the heart are given up, the mortal becomes immortal
      and attains Brahman here. Advaita (Shankara, Vidyaranya's Jivanmukti-viveka) holds that knowledge ends ignorance and the sense of agency, so
      no new binding karma arises, while prarabdha continues until the body falls (videhamukti). Yoga's 'neither white nor black' karma (4.7)
      and Sikhism's jivanmukti are close analogues, as is the Theravada arahant who has no rebirth-producing kamma. Dissenters (Ramanuja) say
      full liberation comes only after death. The question of whether a liberated person can still be morally responsible is a classical
      debate.""",
      traditions=("advaita", "samkhya_yoga", "sikhism"), tags=("moksha", "liberation", "advaita", "arahant"),
      aliases=("jivan mukta", "jivanmukta", "liberation in life", "videhamukti"),
      related=("karma_three_kinds_hindu", "moksha_in_hindu_schools", "buddhist_arahant_end_of_kamma", "karma_and_grace_sikh"),
      sources=("bau", "shankara_bs", "panchadashi", "yogasutra", "ggs"), confidence="tradition_internal"),

    E("moksha_in_hindu_schools", "concept", "What is liberation (moksha)? The schools compared",
      "Advaita: realisation of identity with Brahman. Vishishtadvaita: eternal service in Vaikuntha. Dvaita: eternal bliss with God but never identity. Samkhya-Yoga: isolation (kaivalya). Nyaya: end of pain. Mimamsa: heaven, later moksha.",
      """Hindu schools agree that the cycle of birth and death (samsara) ends in liberation, but not on what that is. Advaita: knowing the
      self to be Brahman; no further individual remains. Vishishtadvaita: a freed soul retains individuality and enjoys eternal service of God in
      Vaikuntha, without returning. Dvaita: bliss in graded closeness to God, never identity. Samkhya-Yoga: kaivalya, purusha's isolation from
      prakriti. Nyaya-Vaisheshika: absolute freedom from pain, with consciousness ceasing as a quality of the self. Mimamsa: originally
      heaven by rite (svarga); later Mimamsakas accept moksha. The Upanishads also distinguish the path of the gods (no return) from the path of
      the fathers (return).""",
      traditions=("advaita", "vishishtadvaita", "dvaita", "samkhya_yoga", "nyaya_vaisheshika", "mimamsa"),
      tags=("moksha", "liberation", "comparison", "kaivalya"), aliases=("moksha", "mukti", "kaivalya", "liberation"),
      related=("jivanmukti", "five_fires_two_paths", "buddhist_nirvana_end_of_kamma"),
      sources=("hiriyanna1932", "potter_encyclopedia", "shankara_bs", "ramanuja", "madhva"), confidence="scholarly_consensus"),

    E("yoga_karmashaya_three_fruits", "concept", "Patanjali: the karmashaya and its three fruits (YS 2.12-14)",
      "Karma is stored in the 'receptacle' rooted in the kleshas and ripens as the kind of birth, length of life and experience of pleasure or pain; virtue yields joy and vice distress.",
      """Yoga Sutra 2.12 says the store of karma (karmashaya) is rooted in the afflictions and is experienced in present or unseen births. 2.13 says that
      while the root remains, it ripens as birth (jati), lifespan (ayus) and experience (bhoga). 2.14 says the fruit is joy or suffering according to
      virtue or vice. 2.15 adds that for the discriminating person everything is suffering, since even pleasure brings change, anxiety and
      fresh impressions. 4.7 distinguishes a yogi's karma (neither white nor black) from the three-fold karma (white, black, mixed) of
      others. This is the most compact classical psychology of karma: root affliction → action → impressions → three kinds of fruit.""",
      traditions=("samkhya_yoga",), tags=("yoga", "patanjali", "karmashaya", "vipaka"),
      aliases=("karmashaya", "yoga sutra 2.13", "jati ayu bhoga", "karma vipaka"),
      related=("yoga_kleshas", "samskara_vasana", "karma_three_kinds_hindu"), sources=("yogasutra", "yoga_sutra_bhasya"), confidence="textual"),

    E("yoga_kleshas", "concept", "The five kleshas (afflictions) behind karma",
      "Avidya (ignorance), asmita (ego), raga (attachment), dvesha (aversion), abhinivesha (clinging to life): the roots from which binding action grows.",
      """Yoga Sutra 2.3-9 names five afflictions: ignorance (taking the impermanent, impure, painful and non-self for permanent, pure, pleasant and
      self), ego (identifying the seer with the instrument of seeing), attachment to pleasure, aversion to pain, and the instinctive clinging to
      life that even the wise feel. Ignorance is the field in which the other four grow. The sutra's claim is that the kleshas, not action as such,
      produce binding karma; subtle (latent) kleshas are burned by meditation and the yogi's discriminative knowledge. They correspond closely to
      the Buddhist triple poison (greed, hatred, delusion), and many scholars treat the parallel as evidence of a shared shramana-era psychology.""",
      traditions=("samkhya_yoga",), tags=("yoga", "klesha", "psychology", "ignorance"),
      aliases=("klesha", "kleshas", "afflictions", "avidya", "asmita", "raga", "dvesha", "abhinivesha"),
      related=("yoga_karmashaya_three_fruits", "buddhist_three_roots", "samskara_vasana"), sources=("yogasutra", "yoga_sutra_bhasya"), confidence="textual"),

    E("samskara_vasana", "concept", "Samskara and vasana: how karma leaves traces",
      "Samskara = impression left by experience or action; vasana = habitual tendency or 'perfume' made by repeated impressions; together they carry karma across moments and lives.",
      """In Yoga, each action leaves an impression (samskara) in the mind; repeated impressions form tendencies (vasana) that incline the
      person to similar actions. Sutra 4.8-9 argues that memory and samskaras are continuous even across lives and places, which explains
      why a being is born with 'fitting' tendencies (a spider's web, a child's talent). The idea is what makes karma psychological rather than
      mystical: the 'fruit' is partly a conditioned way of experiencing. Buddhism has near-equivalents (sankhara, anusaya, bija), and modern
      readers sometimes compare them with habit and implicit memory.""",
      traditions=("samkhya_yoga", "advaita"), tags=("yoga", "habit", "memory", "impressions"),
      aliases=("samskara", "sanskara", "vasana", "latent impression", "habit energy"),
      related=("yoga_karmashaya_three_fruits", "alaya_vijnana_seeds", "yoga_kleshas"), sources=("yogasutra", "yoga_sutra_bhasya"), confidence="tradition_internal"),

    E("adrishta_apurva", "concept", "Adrishta and apurva: the 'unseen' that carries action's result",
      "Nyaya-Vaisheshika's adrishta (quality of the self) and Mimamsa's apurva (potency of ritual) explain how a past act can produce a delayed result.",
      """If a sacrifice is finished and its performer dies, how can it later yield heaven? Mimamsa answers: the act produces an unseen,
      new (apurva) potency that stays until it fruits. Nyaya-Vaisheshika calls the unseen moral quality of the self adrishta and adds that it
      is inert, so a conscious agent (God, for Naiyayikas) is needed to link it to events; Mimamsa denies the need for God. Buddhist and Jain
      theories answer the same question in different ways (avipranasa, alaya seeds, pudgala particles). The shared problem of 'action at a
      distance in time' is the technical heart of classical Indian karma theory.""",
      traditions=("nyaya_vaisheshika", "mimamsa"), tags=("mechanism", "unseen force", "apurva", "adrishta"),
      aliases=("adrishta", "apurva", "unseen force", "mechanism of karma"),
      related=("karma_madhyamaka", "alaya_vijnana_seeds", "jain_asrava_bandha", "brahmasutra_cruelty_objection"),
      sources=("nyaya_sutra", "mimamsa_sutra", "hiriyanna1932"), confidence="scholarly_consensus"),

    E("arguments_for_rebirth_classical", "problem", "Classical Indian arguments for (and against) rebirth",
      "Nyaya's newborn-desire argument, the inequality argument, and the consciousness-is-not-a-body argument; Carvaka's rejection by 'intoxicant' emergence of mind from matter.",
      """Naiyayikas argue (1) newborns show desire and fear, which are learnt in life, so they must come from earlier experience; (2) at-birth
      differences of fortune would be unjust without prior deeds; (3) consciousness is a quality of the self, not of the body. Buddhists add that
      mental continuity requires a prior cause of the same kind (Dharmakirti). The Carvaka replied that consciousness arises from the elements
      like intoxicating power from fermenting ingredients, and perishes with the body. Modern scholars note that none of these arguments is
      empirical; they are inferences from experience that the opponent can contest, which is why the later empirical research (Stevenson) is
      historically notable.""",
      traditions=("nyaya_vaisheshika", "buddhism_early", "ajivika_materialist"), tags=("arguments", "rebirth", "carvaka", "dharmakirti"),
      aliases=("proof of rebirth", "argument from newborn", "carvaka intoxicant"),
      related=("carvaka_denial", "stevenson_cases_overview", "problem_of_evil_and_karma"),
      sources=("nyaya_sutra", "hiriyanna1932", "potter_encyclopedia"), confidence="scholarly_consensus"),

    E("daiva_vs_purushartha", "problem", "Fate (daiva) versus human effort (purushartha)",
      "Does past karma fix our lot, or can present effort override it? The Yoga Vasistha and Mahabharata argue that fate is only past effort and present effort is stronger.",
      """Several Hindu texts hold that 'fate' (daiva) is nothing but the result of earlier effort, so the present action can neutralise or
      outweigh it. Yoga Vasistha argues at length against passive fatalism: past karma is like a past action that no longer acts as a
      master; present effort (purushartha) makes the future. The Mahabharata presents both sides (Anushasana Parvan) and ends by saying that
      success depends on both. Ramana Maharshi's formula: fate is what the mind projects as given and free will is the power to turn inward;
      when the mind is turned to the Self, destiny loses hold. Gita 18.14 lists daiva as one of five factors, not the only one.""",
      traditions=(H, "advaita"), tags=("free will", "fate", "yoga vasistha", "agency"),
      aliases=("fate vs free will", "purushartha", "daiva", "prarabdha vs effort"),
      related=("karma_vs_fate_determinism", "gita_five_factors_of_action", "kamma_not_determinism"),
      sources=("yogavasistha", "mahabharata", "ramana", "gita"), confidence="tradition_internal"),

    E("hindu_eight_point_four_million_births", "concept", "The 8.4 million (84 lakh) forms of birth",
      "Puranic tradition counts 8.4 million species-kinds through which the soul passes before a human birth; a conventional number used also in Sikh and Jain texts.",
      """A Puranic verse divides the count: 0.9 million aquatic, 2.0 million plants, 1.1 million insects, 1.0 million birds, 3.0 million
      animals, 0.4 million humans (total 8.4 million). The number is conventional rather than a zoological census. The doctrine implies a long
      journey in which human birth is rare and precious, which is the basis of the 'precious human birth' theme in Hindu, Sikh
      and Buddhist teaching. Sikh scripture uses the 8.4 million as a poetic measure of the length of the cycle, which is why some
      modern Sikh writers treat it as a metaphor.""",
      traditions=(H, "sikhism"), tags=("species", "84 lakh", "rebirth", "animals"),
      aliases=("84 lakh yonis", "chaurasi lakh", "8.4 million births", "yoni"),
      related=("karma_manu_three_doors", "sikh_rebirth_debate", "six_realms_buddhist"), sources=("manu", "ggs", "eos"), confidence="tradition_internal"),

    E("hindu_heavens_hells", "cosmology", "Hindu heavens, hells and intermediate worlds",
      "Svarga (Indra's heaven), pitriloka (ancestors), Brahmaloka, divine abodes such as Vaikuntha and Kailasa, and the many narakas (28 in the Bhagavata Purana); all but moksha are temporary.",
      """In Puranic cosmology, merit takes one to a heaven (svarga) for a period proportional to merit, after which one falls back to
      earth (the Gita 9.21 says they 'return to the mortal world when merit is exhausted'). Demerit leads to a naraka, where the soul
      suffers for a period matched to the wrong; Bhagavata 5.26 lists 28, Manu names a few. The abodes of the personal God (Vaikuntha,
      Goloka, Kailasa) are held by the devotional schools to be beyond return. Ancestors (pitr) dwell in their own world and depend on
      funeral offerings. Advaitins treat all these worlds as realms within appearance. The hells are corrective, not eternal.""",
      traditions=(H,), tags=("heaven", "hell", "naraka", "svarga", "cosmology"),
      aliases=("svarga", "naraka", "pitriloka", "vaikuntha", "yamaloka"),
      related=("garuda_purana_afterlife", "thirty_one_planes", "jain_four_gatis", "five_fires_two_paths"),
      sources=("bhagavata", "gita", "manu"), confidence="textual"),

    E("garuda_purana_afterlife", "text", "Garuda Purana (Preta Khanda): the post-death journey",
      "Funerary text describing the preta state, the road to Yama, punishments by sin, and the rites over 13 days that provide a new subtle body.",
      """The Garuda Purana's Preta Khanda is read in many Hindu households during the mourning period. It presents Yama's court, the journey of the
      dead on a long road, and the punishments for particular sins. The funeral rites supply a ritual body: the daily pinda offerings build the
      new body limb by limb over ten days, and the rites of the eleventh to thirteenth day ease the departed's transit; the sapindikarana
      (usually at the end of the year or on the 12th day) merges the preta into the ancestors. The text has been much edited over time, and its
      graphic hell scenes are often used in preaching.""",
      traditions=(H,), tags=("funeral", "preta", "yama", "ritual"), aliases=("garuda purana", "preta khanda", "13 days", "terahvin"),
      related=("shraddha_pinda_dana", "hindu_heavens_hells", "prayashchitta_expiation"), sources=("garuda",), confidence="tradition_internal"),

    E("shraddha_pinda_dana", "practice", "Shraddha, pinda-dana and ancestor rites",
      "Offerings of rice balls and water to three generations of ancestors, linked to the old idea that merit can be transferred; Gaya is the best-known site, and Pitru Paksha the annual period.",
      """Shraddha is the rite of faith for departed ancestors: water (tarpana) and rice-balls (pinda) are offered to three generations of
      paternal ancestors, and Brahmins are fed. After death, the rites in the first year supply a new body for the deceased and at the sapindikarana
      the deceased is merged into the ancestors. Doniger O'Flaherty and others argue that the practice is where Vedic merit-transfer ideas
      meet karma, so that karma doctrine and funeral rites grew up together. Gaya in Bihar is the main pilgrimage for pinda-dana; Pitru Paksha
      (the fortnight in the lunar month of Bhadrapada) is the annual observance. Many Hindu reformers (Arya Samaj) and a few ascetic traditions
      reject the practice.""",
      traditions=(H,), tags=("ancestors", "merit transfer", "ritual", "gaya"), aliases=("shraddha", "pinda daan", "pitru paksha", "tarpana", "gaya"),
      related=("garuda_purana_afterlife", "merit_transfer", "origin_of_karma_doctrine"), sources=("garuda", "kane_dharmashastra", "doniger1980"), confidence="tradition_internal"),

    E("prayashchitta_expiation", "practice", "Prayashchitta: expiation and the removal of sin",
      "Dharmashastra rules for atonement (fasts, gifts, pilgrimage, penance, recitation) that neutralise the karmic effect of a wrong.",
      """Prayashchitta is the ritual repair of wrong. The Dharmashastras (Manu 11, Yajnavalkya Smriti 3) prescribe penance proportional to the
      offence, from fasts and gifts to the 'great sins' penance, and teach that sincere confession plus penance removes the karmic consequence
      or reduces the afterlife punishment. It is a thorough statement of the idea that karmic accounts are not fixed: they can be managed
      by action. It is also the point of contact between karma doctrine and law, because the king's punishment and the sage's penance were
      both held to clear the debt.""",
      traditions=(H,), tags=("atonement", "penance", "dharmashastra", "sin"), aliases=("prayaschitta", "expiation", "penance", "atonement"),
      related=("four_opponent_powers", "jain_pratikramana", "karma_and_grace_theistic"), sources=("manu", "yajnavalkya_smriti"), confidence="textual"),

    E("rina_three_debts", "concept", "The three (or four) debts a person is born with",
      "A Vedic idea that a person is born owing debts to the gods (sacrifice), the sages (study) and the ancestors (offspring); later a fourth to humans (hospitality).",
      """A Brahmana passage says a Brahmin is born with three debts: to the gods, to the seers and to the ancestors, repaid by sacrifice, Vedic
      study and offspring. Later texts add a debt to humanity (hospitality). The 'debt' model is one of the oldest Hindu images of
      moral obligation carried over from before birth, and it is a social, relational account of what is owed, in contrast with the more
      individual Upanishadic karma. In some Jyotisha traditions (and in Lal Kitab) karmic 'debts' (rina) are diagnosed from a chart and remedied.""",
      traditions=(H, "vedic"), tags=("debt", "obligation", "dharma", "ancestors"), aliases=("rina", "rina traya", "pitri rina", "debts"),
      related=("shraddha_pinda_dana", "karma_in_jyotisha"), sources=("kane_dharmashastra",), confidence="textual"),

    E("karma_in_jyotisha", "concept", "Karma in Jyotisha (Vedic astrology)",
      "Traditional claim that a birth chart shows prarabdha karma: the fruits ripe at birth, with timing (dasha), the nodes Rahu-Ketu as the karmic axis, and houses of past merit (5, 9) and of debts, disease and loss (6, 8, 12).",
      """Jyotisha textbooks present the horoscope as a map of the karma that has matured for this birth (prarabdha), with the dasha system giving
      its timeline. The 5th and 9th houses signal purva-punya (past merit) and bhagya (fortune); the 6th, 8th and 12th (dusthanas) debts,
      illness, loss and expense; Rahu and Ketu mark a karmic axis of unfinished tendencies; Saturn is the planet of the delayed results of action.
      Remedies (upaya) are meant to ease rather than cancel prarabdha. These are traditional claims; they have not been validated by
      controlled studies, and many Indian teachers (and Buddhist and Jain schools) reject astrological determinism as incompatible with karma
      understood as intention-based.""",
      traditions=(H,), tags=("astrology", "jyotisha", "dasha", "prarabdha"), aliases=("karmic astrology", "vedic astrology karma", "rahu ketu karmic axis", "dasha"),
      related=("karma_three_kinds_hindu", "rina_three_debts", "karma_vs_fate_determinism"), sources=("hiriyanna1932",), confidence="tradition_internal"),

    E("caste_and_karma_critique", "problem", "Karma, birth and caste: the social critique",
      "Karma doctrine has been used to justify birth-status as deserved; Buddhists, Sikhs, Bhakti poets, Ambedkar and others reject that use.",
      """Chandogya 5.10.7 and Manu 12 link the womb one is born in to past conduct, which can be read to justify hierarchy. The Buddha,
      in the Vasala and Vasettha suttas, says one is an outcaste or a brahmin by deeds, not by birth. Bhakti poets (Kabir, Ravidas) and Guru Nanak
      reject birth-hierarchy. Ambedkar (The Buddha and His Dhamma) argued that Hindu karma doctrine blamed the victims of social
      oppression, and he rejected the use of past karma to explain present social suffering; sources differ on how far he rejected karma
      and rebirth themselves (some say he reinterpreted them, others that he dropped them). Defenders reply that classical texts also say
      dharma binds the powerful, and that karma may be used as a call to ethical agency. The social use is historically documented and is
      a standing objection to karma as a theodicy.""",
      traditions=(H, "buddhism_early", "sikhism", "modern_movements"), tags=("caste", "social justice", "critique", "ambedkar"),
      aliases=("caste karma", "karma and caste", "victim blaming", "dalit critique"),
      related=("problem_of_evil_and_karma", "karma_manu_three_doors", "secular_buddhist_karma", "just_world_psychology"),
      sources=("manu", "chu", "snp_vasettha", "ambedkar1957", "obeyesekere2002"), confidence="disputed"),

    E("ramana_fate_free_will", "concept", "Ramana Maharshi on fate, free will and prarabdha",
      "Ramana taught that fate (prarabdha) governs what the body does, but the Self is not the doer; enquiry 'Who am I?' ends the sense of agency and with it the grip of fate.",
      """In recorded conversations Ramana Maharshi accepts that the body's course is determined by prarabdha but says that the question
      of free will arises only for one who thinks of himself as the doer; to find who it is that is asking is the way out. For one who
      has realised the Self, the actions of the body continue, while the sense of 'I am the doer' is gone. He also repeatedly redirected
      questions about past lives and future births to the present question of who is the one that is born. His position is a modern restatement
      of the Advaita view that karma and rebirth are real at the level of the jiva and not at the level of the Self.""",
      traditions=("advaita", "modern_movements"), tags=("advaita", "free will", "self-enquiry", "ramana"),
      aliases=("ramana maharshi", "who am i", "self enquiry", "fate and free will"),
      related=("daiva_vs_purushartha", "jivanmukti", "karma_three_kinds_hindu"), sources=("ramana",), confidence="modern_interpretation"),
]
