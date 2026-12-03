"""Philosophical problems, objections and replies about karma and rebirth, plus psychology of karma belief."""

from kb_engine import E

SC = "science_secular"

ENTRIES = [
    E("problem_of_evil_and_karma", "problem", "Is karma a solution to the problem of evil (theodicy)?",
      "Karma and rebirth explain inequality and suffering by past deeds, so no creator is blamed; critics say it regresses, needs an unexplained moral law, and implies victims deserve their fate.",
      """Max Weber called karma among the most consistent theodicies in the history of religion: undeserved suffering is only apparent, because
      it is deserved by earlier lives, and the system is just. Objections: (1) infinite regress, since the first act has no explanation
      (replied: samsara is beginningless); (2) who or what enforces the law (God for Nyaya, no one for Jains and Buddhists; the nature of
      intention as a natural process); (3) memory: how is it just to punish someone who cannot recall the offence (replies: karma is a
      natural process like cause and effect, and the point is educative); (4) victims: the implication that child sufferers or victims of
      atrocity earned it is morally troubling and was socially used (caste); (5) the sheer scale and unequal distribution of natural disasters. Whitley
      Kaufman (2005) argues that karma fails as a theodicy for these reasons. Buddhist replies include the Sivaka Sutta (not everything is karma)
      and the claim that the doctrine is not an explanation of every case but an ethical orientation.""",
      traditions=(SC, "advaita", "buddhism_early", "jainism"), tags=("theodicy", "evil", "justice", "weber", "kaufman", "regress"),
      aliases=("theodicy", "problem of evil", "karma justice", "karma and suffering", "why do bad things happen karma", "victim blaming karma"),
      related=("brahmasutra_cruelty_objection", "kamma_not_determinism", "caste_and_karma_critique", "jain_no_creator_karma_alone", "problem_of_memory_and_justice", "should_we_help_karma_objection"),
      sources=("weber1958", "kaufman2005", "reichenbach1990", "obeyesekere2002"), confidence="disputed"),

    E("problem_of_memory_and_justice", "problem", "If we forget past lives, how can karma be just or educational?",
      "Classic objection: punishment without memory neither teaches nor is fair. Replies: karma is a natural process, character carries over (samskara), advanced beings recall, or the framework is ethical rather than judicial.",
      """If I cannot remember my earlier lives, what am I being rewarded or punished for, and what could I learn? Replies: (1) karma is not a court but
      a process like cause and effect, and habits and tendencies (samskara, vasana) carry over without narrative memory; (2) in the tradition, advanced
      meditators and yogis can recall past lives (the Buddha's recollection of former lives is the first of three knowledges); (3) Hick
      suggested that personal identity can be preserved without memory in a wider scheme of moral development; (4) others say the
      doctrine is meant to shape present conduct, not as an audit. Plato's Myth of Er answers differently: souls drink from Lethe but choose
      with the character they have built. Critics say that moral desert without memory is an uncomfortable notion of desert.""",
      traditions=(SC, "buddhism_early", "samkhya_yoga", "greek"), tags=("memory", "justice", "desert", "identity", "samskara"),
      aliases=("memory objection", "forgotten past lives", "why dont we remember past lives", "karma without memory"),
      related=("problem_of_evil_and_karma", "samskara_vasana", "plato_myth_of_er", "personal_identity_problem"),
      sources=("hick1976", "reichenbach1990", "plato_republic"), confidence="disputed"),

    E("karma_vs_fate_determinism", "problem", "Karma versus fate and determinism",
      "Karma is not predestination: classical schools disagree on how fixed it is, and Buddhist, Jain, Yoga and Hindu sources all provide for present effort changing the outcome.",
      """Common claim: 'karma means everything is fated'. Classical sources: Buddhist Sivaka Sutta rejects it; Jain karma allows transformation, premature
      ripening and decrease; Yoga treats karma as a seed that does not sprout without conditions and can be burned by knowledge; Hindu
      texts list daiva as only one of five factors (Gita 18.14) and some argue that fate is only past effort (Yoga Vasistha). The harder
      forms of determinism come from the Ajivikas (niyati) and in some astrological uses. The Pew India survey shows that 70% of Indians
      believe in fate, a different concept from karma as described in the sources. The correct summary: karma gives a tendency and context, not a script.""",
      traditions=(SC, "buddhism_early", "jainism", "advaita", "ajivika_materialist"), tags=("fate", "determinism", "free will", "agency"),
      aliases=("karma is fate", "karma and fate", "determinism", "predestination", "karma and free will", "karma fatalism"),
      related=("kamma_not_determinism", "daiva_vs_purushartha", "gita_five_factors_of_action", "ajivika_niyati", "karma_in_jyotisha", "myth_karma_is_fate"),
      sources=("sn_36_21", "gita", "yogavasistha", "pew2021india", "reichenbach1990"), confidence="scholarly_consensus"),

    E("personal_identity_problem", "problem", "What would make a later person 'you'? Personal identity and rebirth",
      "Locke's memory criterion, Parfit's reductionism, Hick's replica model and Buddhist no-self each give a different answer to what, if anything, is reborn; none gives a mechanism.",
      """Locke (Essay II.xxvii) held that personal identity is consciousness of one's past, so a cobbler waking with a prince's memories would be the
      prince, which would make memory the test; but rebirth cases usually involve no continuous memory. Parfit (Reasons and Persons, 1984) argued
      that what matters is psychological continuity and connectedness, not a further fact of identity, a view he found close to
      Buddhist reductionism, and which weakens the question 'is that me?'. Hick (1976) proposed that a later person might be a 'replica'
      or stage in a larger moral process. Indian schools answer with a soul (Hindu, Jain), a causal stream (Theravada), seeds (Yogacara) or conventional
      continuity (Madhyamaka). Critics (Edwards) argue that a mind without a brain is not a coherent subject of continuity; others reply that
      the brain-dependence of mind is itself an empirical assumption.""",
      traditions=(SC, "buddhism_early", "advaita"), tags=("identity", "parfit", "locke", "hick", "no-self"),
      aliases=("personal identity", "locke prince cobbler", "parfit reductionism", "what is reborn", "who is reborn", "identity and rebirth"),
      related=("anatta_and_rebirth", "milinda_rebirth_similes", "mind_body_and_rebirth", "problem_of_memory_and_justice", "palingenesis_vs_recurrence"),
      sources=("parfit1984", "hick1976", "edwards1996", "collins1982"), confidence="disputed"),

    E("mind_body_and_rebirth", "problem", "Mind, brain and rebirth: the core conceptual dependency",
      "Rebirth requires that something mental can continue without the brain; Indian arguments (consciousness needs a prior consciousness) face modern neuroscience, which ties mental function to the brain.",
      """Dharmakirti argued that consciousness arises from a prior moment of consciousness of the same kind, not from matter, so a mental continuum
      must precede birth. Nyaya argues that consciousness belongs to the self, not the body. Carvaka says consciousness is an emergent
      property of the body. Modern neuroscience finds mental functions strongly dependent on brain states, which is the central reason most
      scientists doubt rebirth. Defenders (Almeder, some Tibetan teachers) respond that dependence does not establish identity, or that the
      empirical child cases show something the brain model does not predict; critics say the cases are weak, and the philosophy of mind is open.
      Where one stands depends on prior commitments on the mind-body relation more than on any single argument.""",
      traditions=(SC, "buddhism_early", "nyaya_vaisheshika", "ajivika_materialist"), tags=("mind-body", "consciousness", "dharmakirti", "neuroscience"),
      aliases=("mind body problem rebirth", "consciousness and rebirth", "brain and reincarnation", "neuroscience reincarnation", "dharmakirti"),
      related=("arguments_for_rebirth_classical", "carvaka_denial", "personal_identity_problem", "cases_critique_methodology"),
      sources=("edwards1996", "almeder1992", "hiriyanna1932", "dalai_lama2005"), confidence="disputed"),

    E("population_objection", "problem", "The population objection: where do new souls come from?",
      "If human numbers rose from about one billion (c. 1800) to about eight billion, where did the extra souls come from? Replies invoke other realms, countless souls, souls from animals, or the point that the system never counted.",
      """A popular objection: if each human is a returning soul, increasing population requires new souls. Replies: (1) Indian cosmologies posit
      infinitely many beings and many realms, so humans can be drawn from animals, gods and hell beings (Buddhist, Jain); (2) Theosophy
      proposes souls progressing from animal to human; (3) Plato's and Kardec's souls are finite or created and so the objection
      applies strongly (some Spiritists answer with newly incarnating spirits from other worlds); (4) the Druze say the number of souls is fixed,
      which faces the objection directly. Critics note that the answer in each case is an auxiliary assumption not independently supported.
      The objection is strongest against single-world, fixed-soul-count models.""",
      traditions=(SC, "jainism", "buddhism_early", "modern_esoteric", "heterodox_middle_east"), tags=("population", "objection", "souls", "numbers"),
      aliases=("population problem reincarnation", "where do new souls come from", "population growth reincarnation"),
      related=("six_realms_buddhist", "jain_four_gatis", "druze_taqammus", "spiritism_kardec"),
      sources=("edwards1996", "gethin1998", "jaini1979"), confidence="disputed"),

    E("should_we_help_karma_objection", "problem", "If suffering is someone's karma, should we help? (The compassion objection)",
      "Traditions answer yes: a person's karma is no reason to refrain from compassion; helping is itself good karma and the Buddha's cases (e.g., tending the sick) are normative.",
      """The worry: if each person deserves what befalls them, intervening is pointless or interfering. Responses: Buddhist: the Buddha washed and
      nursed a sick monk (Vinaya), saying whoever serves the sick serves him; compassion (karuna) is an obligation and a result of understanding
      suffering, not of judging it. Hindu: seva and daya are duties (the Gita praises acting for the welfare of the world, e.g. 3.20 and 3.25). Jain: ahimsa and compassion are central. Sikh: seva and vand chhakna. Philosophically: the doctrine
      is not meant to determine whether you should help; it explains why people differ. Where communities have used karma to excuse neglect, the
      critique (Ambedkar) is that doctrine was misused, or that it permits misuse.""",
      traditions=("buddhism_early", "advaita", "jainism", "sikhism", "modern_movements"), tags=("compassion", "ethics", "seva", "social responsibility", "objection"),
      aliases=("karma compassion", "karma and charity", "should we help the suffering", "not interfering karma", "karma excuse"),
      related=("problem_of_evil_and_karma", "caste_and_karma_critique", "karma_yoga_nishkama", "karma_and_grace_sikh"),
      sources=("gita", "harvey2000", "ambedkar1957", "ggs"), confidence="scholarly_consensus"),

    E("karma_as_natural_or_moral_law", "problem", "Is karma a natural law or a moral law?",
      "Natural-process readings (Buddhism, Jainism, Mimamsa) treat karma like causality; moral-order readings (theistic schools, Plato) need a judge; each has trade-offs.",
      """Reichenbach (The Law of Karma, 1990) analyses karma as a moral causal law: actions causally produce experiences of corresponding moral
      quality in the agent. If karma is natural, it does not need a judge but must explain how a deed produces a distant, fitting result; if
      moral, it needs an administrator (God for Nyaya and Ramanuja, the divine judges of Plato and Yama). The
      Buddhist position is that karma is a natural process (kamma niyama) and not a moral court. Jain karma as matter is a literal natural mechanism. The
      choice matters for how one thinks of grace and forgiveness: natural law has no mercy to give, theistic karma does.""",
      traditions=(SC, "buddhism_early", "jainism", "nyaya_vaisheshika", "vishishtadvaita"), tags=("natural law", "moral law", "mechanism", "reichenbach", "grace"),
      aliases=("law of karma philosophy", "karma natural law", "moral causation", "reichenbach"),
      related=("adrishta_apurva", "five_niyamas", "karma_and_grace_theistic", "jain_asrava_bandha"),
      sources=("reichenbach1990", "gombrich1996", "jaini1979"), confidence="scholarly_consensus"),

    E("buddhist_ethics_theory", "problem", "What kind of ethics is karma? Virtue, consequences or duty?",
      "Scholars read Buddhist karma ethics as virtue ethics (Keown), a form of consequentialism (Goodman, in some arguments), or something else; Hindu karma ethics couples duty and consequence.",
      """Keown argues that Buddhist ethics is closest to Aristotelian virtue ethics: the aim is the cultivation of wholesome character, whose
      fruit is flourishing and ultimately nirvana. Others stress the importance of consequences or rule-like precepts. Harvey's survey describes
      the three roots as the key criterion, with intention above act. In Hindu thought the Gita makes duty and detached action central
      (deontic with a teleology of liberation). Debate persists because the texts speak in more than one register, so no single
      Western label fits.""",
      traditions=("buddhism_early", "theravada", "advaita"), tags=("ethics", "virtue ethics", "keown", "consequentialism", "intention"),
      aliases=("buddhist ethics", "virtue ethics buddhism", "karma ethics theory", "keown", "moral theory karma"),
      related=("buddhist_karma_intention", "karma_yoga_nishkama", "buddhist_three_roots"),
      sources=("keown2005", "harvey2000", "gita"), confidence="scholarly_consensus"),

    E("mctaggart_preexistence", "thinker", "J. M. E. McTaggart: pre-existence and a plurality of lives",
      "Idealist philosopher who argued, in Some Dogmas of Religion (1906), that if the self is immortal it likely pre-existed too and lives many lives, which makes the world's evils intelligible as stages of a moral process.",
      """McTaggart held that persons are eternal and that a sequence of lives is the most reasonable form of immortality, because it accounts for
      the evident incompleteness of a single life and allows moral and affective growth, and that love is the central value. He rejected the
      view that this requires a creator. His argument is philosophical and idealist, not evidential, and is regularly cited with Hume's essay
      and Hick's discussions in analytic philosophy of religion.""",
      traditions=(SC,), tags=("mctaggart", "idealism", "pre-existence", "philosophy"),
      aliases=("mctaggart", "some dogmas of religion", "pre-existence argument"),
      related=("hume_metempsychosis", "personal_identity_problem", "problem_of_evil_and_karma"),
      sources=("mctaggart1906", "hick1976"), confidence="scholarly_consensus"),

    E("just_world_psychology", "research", "Psychology of karma belief: just-world thinking and immanent justice",
      "Lerner's just-world research and Piaget's 'immanent justice' show that people everywhere tend to infer moral causes for misfortune; karma doctrine is a culturally elaborated form, with mixed evidence on whether it increases victim blaming.",
      """Lerner (1980) showed that people are motivated to believe that the world is just and may blame or derogate victims to preserve that
      belief. Piaget (1932) found that young children expect misfortune to follow wrongdoing automatically (immanent justice). Karma belief is a
      systematic version of this universal tendency, with the added belief that results can cross lives. Empirical work on
      whether karma belief increases victim blaming, fatalism, prosocial behaviour or coping with loss gives mixed results and depends on how
      karma is understood (personal moral causation versus fate); the question remains open. The doctrinal point that not everything is karma (Sivaka
      Sutta) exists in part to resist this tendency.""",
      traditions=(SC,), tags=("psychology", "just world", "immanent justice", "victim blaming", "attribution"),
      aliases=("just world belief", "just world hypothesis", "immanent justice", "psychology of karma", "karma belief psychology", "blaming the victim"),
      related=("problem_of_evil_and_karma", "caste_and_karma_critique", "kamma_not_determinism", "secular_buddhist_karma"),
      sources=("lerner1980", "piaget1932", "weber1958"), confidence="empirical_claim"),
]
