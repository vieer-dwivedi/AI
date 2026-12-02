"""Jain and Sikh concept entries."""

from kb_engine import E

J = "jainism"
S = "sikhism"

ENTRIES = [
    E("jain_tattvas", "concept", "Jain framework: the seven (or nine) tattvas",
      "Jiva (soul), ajiva (non-soul), asrava (influx of karma), bandha (bondage), samvara (stopping influx), nirjara (shedding) and moksha; with punya and papa, nine padarthas.",
      """The Tattvartha Sutra sets out the structure: souls (jiva) are eternal, conscious and many; non-souls (ajiva) include matter (pudgala), motion,
      rest, space and time. Karma enters the soul by asrava, becomes attached by bandha, is blocked by samvara, shed by nirjara, and when all
      karma is gone the soul attains moksha, living at the top of the universe as a siddha. Some lists add punya (merit) and papa (demerit) for
      nine. The whole of Jain ethics is organised around this ledger of inflow, block and shedding.""",
      traditions=(J,), tags=("tattva", "framework", "tattvartha", "jiva ajiva"),
      aliases=("tattvas", "nine padarthas", "jiva", "ajiva", "nine categories", "tattvartha sutra"),
      related=("jain_asrava_bandha", "jain_samvara_nirjara", "jain_eight_karmas"),
      sources=("tattvartha", "jaini1979", "dundas2002"), confidence="textual"),

    E("jain_asrava_bandha", "concept", "Asrava and bandha: how karma flows in and binds",
      "Activity of mind, speech and body (yoga) lets karmic matter flow in; passions (kashayas) make it stick. Five causes of bondage and four aspects of every bond.",
      """In Jainism karma is a fine form of matter (karmic pudgala) that fills space. Tattvartha Sutra 6 teaches that activity of mind, speech
      and body (yoga) causes the influx (asrava), while the passions (anger, pride, deceit, greed) are the 'glue' that cause bondage (bandha).
      Five causes of bondage are listed (wrong belief, non-restraint, negligence, passions, activity). Each bond has four aspects: its kind
      (prakriti), its duration (sthiti), its intensity (anubhaga), and its quantity (pradesha). Transformation processes exist
      (increase, decrease, transmutation, premature fruition), so karma is not a fixed script. Even unintentional acts bring influx
      (but with weak bondage when passions are absent), unlike the Buddhist emphasis on intention.""",
      traditions=(J,), tags=("karmic matter", "pudgala", "kashaya", "bondage", "mechanism"),
      aliases=("asrava", "asrav", "bandha", "karmic matter", "pudgala", "kashaya", "kashayas", "yoga influx", "karma particles"),
      related=("jain_eight_karmas", "jain_samvara_nirjara", "jain_karma_vs_buddhist_karma", "buddhist_three_roots"),
      sources=("tattvartha", "gommatasara", "jaini1979"), confidence="textual"),

    E("jain_eight_karmas", "concept", "The eight Jain karmas and their 148 sub-types",
      "Four 'destructive' (ghati) karmas: knowledge-obscuring (5), perception-obscuring (9), deluding (28), obstructive (5); four 'non-destructive' (aghati): feeling (2), life-span (4), body-making (93), status (2). Total 148.",
      """Ghati karmas (47 subtypes) obscure the soul's own attributes: jnanavaraniya (knowledge, 5), darshanavaraniya (perception incl. five kinds of
      sleep, 9), mohaniya (deluding, 28: 3 of faith and 25 of conduct, the most dangerous), antaraya (obstructing giving, gain, enjoyment, repeated
      enjoyment, energy, 5). Aghati karmas (101 subtypes) determine conditions of embodiment: vedaniya (pleasant or painful feeling, 2), ayu
      (life span in one of four realms, 4), nama (body, form and fame: 93 in the Digambara count of Gommatasara) and gotra (high or low
      family, 2). The Svetambara count lists 103 for nama (158 overall). When the four ghati karmas are destroyed, omniscience
      (kevalajnana) arises; the four aghati karmas are shed at death, and liberation follows.""",
      traditions=(J,), tags=("eight karmas", "148", "ghati", "aghati", "classification"),
      aliases=("ashtakarma", "ashta karma", "148 prakritis", "ghatiya karma", "aghatiya karma", "mohaniya", "jnanavaraniya", "antaraya", "gotra", "nama karma"),
      related=("jain_asrava_bandha", "jain_gunasthanas", "jain_four_gatis", "jain_digambara_svetambara_karma"),
      sources=("tattvartha", "gommatasara", "karmagrantha", "uttaradhyayana", "jaini1979"), confidence="textual"),

    E("jain_digambara_svetambara_karma", "problem", "Digambara and Svetambara differences on karma counts",
      "Both accept the eight karmas; the numbers of sub-types differ (Digambara 148 with 93 body-making; Svetambara counts 158 with 103) and details of the 14 stages vary little.",
      """The Tattvartha Sutra is accepted by both Jain sects, but the Karmagrantha tradition (Svetambara) and the Gommatasara (Digambara) reckon
      the sub-types of body-making karma differently (93 versus 103), so the total is 148 or 158. Some Svetambara authors count only 97 if the
      43 groups are used instead of subtypes. Doctrinal differences between the sects mainly involve the monastic life (clothes, women's
      liberation) and the nature of omniscient beings, not the structure of karma.""",
      traditions=(J,), tags=("sects", "digambara", "svetambara", "variation"),
      aliases=("158 prakritis", "148 vs 158", "digambara", "svetambara"),
      related=("jain_eight_karmas",), sources=("gommatasara", "karmagrantha", "jaini1979"), confidence="scholarly_consensus"),

    E("jain_samvara_nirjara", "concept", "Samvara and nirjara: stopping and shedding karma",
      "Stopping influx by restraint (three guptis, five samitis, ten virtues, reflections, endurance of hardships, conduct) and shedding existing karma by austerities (six external and six internal).",
      """Tattvartha 9 lists the means: guptis (control of mind, speech, body), samitis (care in walking, speaking, begging, handling,
      disposal), the ten dharmas (forbearance, humility, straightforwardness, contentment, truth, restraint, austerity, renunciation,
      non-possessiveness, celibacy), twelve contemplations, endurance of twenty-two hardships, and conduct. Nirjara has two forms: natural
      ripening (savipaka) when karma gives its result and falls away, and austerity-driven premature shedding (avipaka). Austerities include
      fasting, reduced food, restricted diet, giving up tastes, solitude, bodily mortification; and, internally, expiation, humility, service,
      study, abandonment and meditation. The doctrine is why Jains stress ascetic discipline, a point the Buddha criticised.""",
      traditions=(J,), tags=("samvara", "nirjara", "austerity", "tapas", "restraint"),
      aliases=("samvar", "nirjara", "tapas", "guptis", "samitis", "austerities", "anuprekshas"),
      related=("jain_asrava_bandha", "mn_101_devadaha_critique", "jain_sallekhana"),
      sources=("tattvartha", "jaini1979"), confidence="textual"),

    E("jain_gunasthanas", "concept", "The 14 gunasthanas: stages of spiritual development",
      "From wrong belief (1) through right faith (4), partial vows (5), full monastic restraint (6-7), and the destruction of passions (8-12) to omniscience with activity (13) and liberation (14).",
      """The fourteen stages: 1 Mithyadrishti (wrong belief); 2 Sasvadana (a brief fall from right belief); 3 Mishra (mixed); 4 Avirata
      samyagdrishti (right belief without vows); 5 Deshavirata (partial vows of a layperson); 6 Pramatta-samyata (monk with occasional
      negligence); 7 Apramatta-samyata (monk fully alert); 8 Apurvakarana (unprecedented purity); 9 Anivrittikarana; 10 Sukshmasamparaya
      (subtle greed); 11 Upashanta-kashaya (passions suppressed; a fall is possible); 12 Kshina-kashaya (passions destroyed); 13 Sayogi-kevali (omniscient
      with bodily activity); 14 Ayogi-kevali (activity stopped; liberation follows). The scheme maps karma-bound (and karma-shedding) levels onto a
      spiritual path, and the Gommatasara gives, for each stage, the karmas that are bound, in operation or removed.""",
      traditions=(J,), tags=("gunasthana", "stages", "path", "kevala"),
      aliases=("gunasthana", "gunasthan", "14 stages", "fourteen stages", "kevalajnana", "kevali"),
      related=("jain_eight_karmas", "jain_samvara_nirjara", "jivanmukti"),
      sources=("gommatasara", "jaini1979", "tattvartha"), confidence="textual"),

    E("jain_leshya", "concept", "Leshya: the six karmic colours of the soul",
      "Six tinges (black, blue, grey, yellow/fire, pink/lotus, white) reflecting mental state and its karmic consequence; the six men and the fruit tree parable illustrates them.",
      """Leshyas are subtle colourings of the soul by passion and activity. The first three (black, blue, grey) are inauspicious, the last three
      (yellow, pink, white) auspicious. In the parable, six travellers see a fruit tree: the first would cut down the whole tree, the second cut the
      trunk, the third the branches, the fourth the twigs, the fifth pick the fruit clusters and the sixth pick only the fallen fruit. It
      illustrates how the same hunger can be satisfied with increasing degrees of non-violence. The idea is related to Yoga's 'colours of karma' (white,
      black, mixed, neither) and has been compared to Ajivika colour classes of beings.""",
      traditions=(J,), tags=("leshya", "colours", "parable", "mind states"),
      aliases=("leshya", "lesya", "karmic colours", "six colours", "fruit tree parable", "jambu tree"),
      related=("jain_asrava_bandha", "yoga_karmashaya_three_fruits"),
      sources=("uttaradhyayana", "jaini1979"), confidence="textual"),

    E("jain_four_gatis", "cosmology", "The four (five) destinies in Jainism",
      "Heavenly (deva), human (manushya), animal/plant/microbe (tiryancha) and hellish (naraka) states; the siddha-state is the fifth, beyond rebirth.",
      """Ayu (life-span) karma fixes which state the soul enters and for how long. Gods enjoy long lives but are still within samsara; hell beings suffer
      intensely; humans have the opportunity to attain liberation because only human life allows full ascetic practice. Animals include one-sensed
      beings in earth, water, fire, air and plants, and 'nigoda' as the lowest group. Jain ethics extends non-violence (ahimsa) to all of them,
      since each has a jiva. Souls are classified as bhavya (capable of liberation) or abhavya (never); the latter category is
      a recognised doctrinal puzzle.""",
      traditions=(J,), tags=("gati", "realms", "ahimsa", "nigoda", "cosmology"),
      aliases=("gati", "four gatis", "nigoda", "deva manushya tiryancha naraka", "siddha", "bhavya abhavya"),
      related=("jain_eight_karmas", "hindu_heavens_hells", "six_realms_buddhist"),
      sources=("tattvartha", "jaini1979", "dundas2002"), confidence="textual"),

    E("jain_no_creator_karma_alone", "problem", "Jain argument: no creator is needed, karma suffices",
      "Jains reject a creator god and argue that karma, not divine will, explains inequality; they also criticise the idea that a creator-judge can be just.",
      """Jain philosophers (e.g., Jinasena, 9th c.) argue that a creator would be either cruel or not omnipotent, would have motives that a perfect being cannot have,
      and cannot logically be both a cause of the world and unaffected by it. The universe is eternal, and each soul's condition is set by its
      own karma. The same argument is the philosophical contrast with Nyaya (which needs God to administer adrishta) and with
      theistic Vedanta; it also anticipates the Western problem-of-evil debate. The result is a strict moral self-reliance: the soul is
      its own saviour, and no deity can remove karma.""",
      traditions=(J,), tags=("creator", "atheism", "self-reliance", "theodicy"),
      aliases=("jain atheism", "no creator", "jinasena", "karma alone", "self reliance"),
      related=("brahmasutra_cruelty_objection", "problem_of_evil_and_karma", "adrishta_apurva"),
      sources=("jaini1979", "dundas2002"), confidence="scholarly_consensus"),

    E("jain_karma_vs_buddhist_karma", "concept", "Jain versus Buddhist karma: matter and conduct versus intention",
      "Jain: karma is physical, binds even when unintended and must be shed by austerity. Buddhist: karma is intention, results are psychological and relative, and austerity is not the way.",
      """Both traditions reject a creator and teach liberation from rebirth by one's own effort. Differences: (1) nature: Jain karma is a material
      substance; Buddhist kamma is volition. (2) Role of intention: Jain thought gives intention weight (passions bond), but action
      without intention still brings influx; Buddhist thought makes intention the criterion. (3) Self: Jainism has an eternal soul; Buddhism
      denies a self. (4) Method: ascetic shedding versus the Middle Way. (5) Determinism: Jain karma allows transformation but the Buddha
      criticised the Jain claim that all present feeling is past action (MN 101). The two doctrines were developed in the same milieu and
      often use similar vocabulary, which makes contrasts easy to overstate.""",
      traditions=(J, "buddhism_early"), tags=("comparison", "jain", "buddhist", "intention"),
      aliases=("jain vs buddhist karma", "karmic matter vs intention"),
      related=("buddhist_karma_intention", "jain_asrava_bandha", "mn_101_devadaha_critique"),
      sources=("jaini1979", "gombrich1996", "mn_101"), confidence="scholarly_consensus"),

    E("jain_pratikramana", "practice", "Pratikramana and Samvatsari: repentance and forgiveness",
      "Daily and annual Jain ritual of reviewing one's faults, repenting and asking forgiveness of all beings; closes with 'Micchami Dukkadam'.",
      """Pratikramana ('stepping back') is a structured rite of examination, confession, resolve and (for the annual Samvatsari at the end of
      Paryushana) the mutual asking of forgiveness. It follows the same logic as the Hindu prayashchitta and the Tibetan four powers:
      acknowledging an act weakens its binding. The phrase 'Micchami Dukkadam' (a Prakrit formula) means roughly 'may my wrongdoing be
      in vain' and is said to friends and relatives, extending reconciliation beyond the ritual.""",
      traditions=(J,), tags=("repentance", "forgiveness", "paryushana", "ritual"),
      aliases=("pratikraman", "samvatsari", "paryushana", "micchami dukkadam", "kshamavani", "confession jain"),
      related=("prayashchitta_expiation", "four_opponent_powers", "jain_samvara_nirjara"),
      sources=("jaini1979", "dundas2002"), confidence="tradition_internal"),

    E("jain_sallekhana", "practice", "Sallekhana (santhara): the vow of fasting at the end of life",
      "A voluntary, gradual reduction of food and drink by a layperson or monastic facing inevitable death or old age, as a way to meet death with equanimity and shed karma; not considered suicide by Jains.",
      """Tattvartha 7 describes sallekhana as undertaken when life is nearing its end in conditions in which religious practice can no longer
      continue (old age, incurable illness, famine), with advice, supervision and absence of passion. Jains distinguish it from suicide, since it is
      free of anger and attachment. It has been subject to legal debate in India (a 2015 High Court ruling against it was later stayed on
      appeal). It shows how Jain doctrine links the moment of death to the quality of passions: a death without passion binds no new karma.""",
      traditions=(J,), tags=("sallekhana", "santhara", "death", "fasting", "law"),
      aliases=("santhara", "sallekhana", "sallekhana vow", "fast unto death jain"),
      related=("jain_samvara_nirjara", "jain_asrava_bandha"), sources=("tattvartha", "jaini1979"), confidence="tradition_internal"),

    E("karma_and_grace_sikh", "concept", "Sikh teaching: karma under hukam, overridden by nadar (grace)",
      "'By karma comes the body, by grace the door of liberation' (Japji 4). Karma operates within God's order (hukam) but grace (nadar) is the decisive factor; liberation is in life (jivanmukti).",
      """Guru Nanak places karma under hukam, the divine order, and says that while past action determines the kind of birth, liberation comes by
      God's glance of grace (nadar). The great obstacle is haumai (ego-centredness), which is overcome by nam simran (remembrance), the Guru's word,
      honest work (kirat karna), sharing (vand chhakna) and service (seva). The five khands of the Japji include 'karam khand', the realm of
      grace and effort, on the way to Sach Khand (realm of truth). The Encyclopaedia of Sikhism stresses that karma is not an immutable law
      but is subordinated to hukam and nadar. The jivanmukta continues to live and act but is no longer bound.""",
      traditions=(S,), tags=("hukam", "nadar", "haumai", "jivanmukti", "grace"),
      aliases=("nadar", "hukam", "haumai", "japji", "karam khand", "nam simran", "jivanmukti sikh", "gurmukh"),
      related=("karma_and_grace_theistic", "jivanmukti", "pure_land_other_power", "sikh_rebirth_debate"),
      sources=("ggs", "eos"), confidence="scholarly_consensus"),

    E("sikh_rebirth_debate", "problem", "Do Sikhs teach literal reincarnation? A live internal debate",
      "The majority tradition and the Encyclopaedia of Sikhism accept transmigration (through 8.4 million forms) as part of Sikh teaching; a modern minority reads the scripture's rebirth language as metaphor for the spiritual life.",
      """Verses in the Guru Granth Sahib speak of the cycle of 8.4 million births and of release from birth and death. Traditional commentators
      and the Encyclopaedia of Sikhism take them literally. Some contemporary Sikh writers argue that the Gurus rejected reincarnation,
      heaven and hell as man-made, and that 'birth and death' are metaphors for spiritual states; they point to passages
      that call the rebirth cycle a delusion of the unawakened. Surveys show Sikhs' own belief in reincarnation is a minority position
      (18% in Pew India 2021), which suggests that for many, 'karma and grace' matters more than a doctrine of rebirths. Both positions
      are present among scholars and practitioners.""",
      traditions=(S,), tags=("reincarnation", "interpretation", "metaphor", "debate"),
      aliases=("sikh reincarnation", "gurbani rebirth", "84 lakh sikh", "sikh view on rebirth"),
      related=("karma_and_grace_sikh", "hindu_eight_point_four_million_births", "pew_belief_surveys"),
      sources=("ggs", "eos", "pew2021india"), confidence="disputed"),
]
