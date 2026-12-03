"""Practices and ways of living with karma and death, across traditions (additional to those in the tradition modules)."""

from kb_engine import E

ENTRIES = [
    E("five_subjects_for_recollection", "practice", "The five subjects for frequent recollection (AN 5.57), incl. 'I am the owner of my actions'",
      "Daily Buddhist reflection: I am subject to ageing, illness, death, separation from loved ones, and I am owner of my kamma, heir to it, born of it, related through it, supported by it.",
      """The Upajjhatthana Sutta (AN 5.57) recommends that every layperson and monk often reflect on five facts: ageing, illness, death, separation
      from what is dear, and that one is the owner and heir of one's kamma. The sutta says the reflection abates youthful pride, health pride and
      life pride, and calms craving and the root of wrong conduct. It is among the most direct statements of how the karma teaching is meant to
      be used: not as a cosmological claim to be proved but as a reflective habit that changes behaviour. The same reflection is used in
      Thai and Burmese chanting and in modern secular mindfulness contexts.""",
      traditions=("buddhism_early", "theravada"), tags=("reflection", "daily practice", "an 5.57", "death", "ownership of kamma"),
      aliases=("five remembrances", "upajjhatthana sutta", "an 5.57", "kammassakomhi", "i am the owner of my actions", "five recollections"),
      related=("buddhist_karma_intention", "maranasati_death_contemplation", "culakammavibhanga_results"),
      sources=("access_to_insight", "harvey2000"), confidence="textual"),

    E("rahula_advice_reflect_on_action", "practice", "The Buddha's advice to Rahula: reflect before, during and after acting (MN 61)",
      "Before an act ask if it will harm yourself or others; during, whether it is harming; after, whether it did; if harmful, stop or confess and resolve not to repeat; if harmless, continue with joy.",
      """In the Ambalatthika-Rahulovada Sutta the Buddha instructs his son Rahula, using the image of a mirror, to examine every bodily, verbal and mental
      action three times: before, while doing and after having done. If it leads to harm of oneself or others, do not do it; if it was harmful,
      confide in a wise friend, and resolve not to repeat. The sutta gives a practical procedure for working with intention (the definition of
      kamma) and is widely used in Buddhist ethics teaching and moral education.""",
      traditions=("buddhism_early", "theravada"), tags=("reflection", "ethics", "rahula", "mn 61", "practice", "intention"),
      aliases=("rahula", "ambalatthika rahulovada", "mn 61", "advice to rahula", "mirror reflection", "reflect before acting"),
      related=("buddhist_karma_intention", "four_opponent_powers", "five_subjects_for_recollection"),
      sources=("access_to_insight", "harvey2000", "keown2005"), confidence="textual"),

    E("maranasati_death_contemplation", "practice", "Contemplation of death (maranasati) and its Tibetan and Hindu parallels",
      "Practised in Theravada and Tibetan Buddhism to loosen clinging and prepare for the transition; echoed in the Katha Upanishad and in Hindu ideas of the last thought.",
      """Maranasati ('mindfulness of death') is one of the recommended meditations in the Visuddhimagga and in the Pali suttas: reflect that death
      is certain, its time uncertain, and that at death only one's deeds follow. Tibetan lamrim uses three roots and nine contemplations of
      death. The Katha Upanishad's story of Nachiketa and Yama and the Gita's teaching on the state of mind at death (8.5-6) belong to a
      related Hindu tradition. Practitioners and palliative-care educators have taken up the practice for modern use, so it is a place where
      karma doctrine and ordinary dying meet.""",
      traditions=("theravada", "vajrayana", "advaita"), tags=("death", "meditation", "maranasati", "palliative", "preparation"),
      aliases=("maranasati", "mindfulness of death", "death meditation", "nine contemplations of death", "contemplating death"),
      related=("last_thoughts_at_death", "five_subjects_for_recollection", "katha_nachiketa_yama", "six_bardos"),
      sources=("visuddhimagga", "lamrim", "dalai_lama2002", "katha"), confidence="tradition_internal"),

    E("last_thoughts_at_death", "concept", "The state of mind at death: a cross-traditional theme",
      "Gita 8.5-6, Abhidhamma 'death-proximate kamma', Tibetan bardo teaching and Jain sallekhana all say that the last moments weigh heavily on what follows.",
      """Gita 8.6: whatever state one thinks of at the end of the body, one reaches that state. In the Abhidhamma, death-proximate kamma (asanna) is
      the third in priority among kamma that can take hold at death, and the dying person's final mental object (kamma, a sign of kamma, or a sign
      of destination) conditions rebirth. Tibetan bardo practice instructs the dying and those present to keep the mind calm and recite
      guidance. Jain sallekhana aims at a death free of passions. Hindu and Buddhist families often have the dying hear scripture or the divine
      name (cf. Ajamila). Counter-balance: the Buddhist texts also say a lifetime of habit is what shapes the last thoughts, so deathbed
      measures are not substitutes for living well.""",
      traditions=("advaita", "theravada", "vajrayana", "jainism"), tags=("death", "last thoughts", "deathbed", "asanna", "gita 8.6"),
      aliases=("deathbed", "last thought", "state of mind at death", "dying moment", "asanna kamma", "antim smriti"),
      related=("kamma_classification_theravada", "six_bardos", "jain_sallekhana", "ajamila_story", "gita_rebirth_garments"),
      sources=("gita", "visuddhimagga", "bardo", "tattvartha"), confidence="tradition_internal"),

    E("sikh_seva_simran_practice", "practice", "Sikh practice: nam simran, kirat karni, vand chhakna and seva",
      "Remembrance of the Name, honest work, sharing and selfless service are the practical response to haumai and the means by which grace is invited.",
      """The Sikh path of three principles (attributed to Guru Nanak) is nam japna (remembering the Divine), kirat karna (earning honestly) and
      vand chhakna (sharing). Seva (selfless service), such as the langar community kitchen, is both an expression of equality and a practice
      against ego. In the doctrine of karma and grace these are the 'karma' of the Gurmukh: actions that do not earn liberation but align
      the person with hukam. The Gurmukh (God-oriented person) is contrasted with the manmukh (self-oriented).""",
      traditions=("sikhism",), tags=("seva", "simran", "langar", "gurmukh", "manmukh", "practice"),
      aliases=("seva", "langar", "nam simran", "nam japna", "kirat karna", "vand chhakna", "gurmukh", "manmukh"),
      related=("karma_and_grace_sikh", "should_we_help_karma_objection", "karma_yoga_nishkama"),
      sources=("ggs", "eos"), confidence="scholarly_consensus"),

    E("metta_as_antidote", "practice", "Loving-kindness (metta) as an antidote to ill will",
      "The Karaniya Metta Sutta and the brahmaviharas train goodwill toward all beings; in the three roots scheme, metta answers hatred as generosity answers greed and wisdom answers delusion.",
      """The Buddha's discourse on loving-kindness (Snp 1.8) tells the practitioner to wish all beings well as a mother protects her only child.
      Together with compassion, sympathetic joy and equanimity it forms the four brahmaviharas. In karma terms they weaken the root of ill will
      and are said to bring benefits such as sleeping well and being loved by others (AN 11.16). Metta practice is widely taught in
      secular mindfulness contexts, often without its rebirth framework.""",
      traditions=("theravada", "buddhism_early", "mahayana"), tags=("metta", "loving-kindness", "brahmaviharas", "antidote"),
      aliases=("metta", "loving kindness", "brahmaviharas", "karaniya metta sutta", "four immeasurables", "maitri"),
      related=("buddhist_three_roots", "four_opponent_powers", "buddhist_karma_intention"),
      sources=("access_to_insight", "harvey2000"), confidence="textual"),

    E("death_rites_compared", "practice", "Funeral and after-death rites across traditions",
      "Hindu cremation, 13-day mourning and annual shraddha; Buddhist chanting and merit dedication (49-day rites in East Asia and Tibet); Jain emphasis on equanimity; Sikh kirtan and cremation; Druze emphasis on immediate rebirth.",
      """Hindu: cremation within a day, pinda offerings, rites on the 10th to 13th day, and annual shraddha; Garuda Purana is read. Theravada:
      monastic chanting, offerings dedicated to the dead, anniversary merit-making. Tibetan: bardo recitations, powa, rites for up to 49 days,
      and sky or other burial. East Asian: seven-seven day offerings and the Ghost Festival. Jain: calm acceptance and the avoidance of grief that
      increases passion. Sikh: cremation, the reading of the Sohila and Guru Granth Sahib, no ancestor rites (the Gurus reject shraddha). Druze:
      mourning with little emphasis on the dead's afterlife because rebirth is immediate. The rites show how the same doctrine of rebirth
      produces different views of what the living owe the dead.""",
      traditions=("dharmashastra_puranic", "theravada", "vajrayana", "jainism", "sikhism", "heterodox_middle_east"), tags=("funeral", "rites", "mourning", "comparison", "ancestors"),
      aliases=("funeral rites", "mourning rites", "after death rituals", "antyeshti", "49 day rites", "sohila"),
      related=("shraddha_pinda_dana", "merit_transfer", "six_bardos", "druze_taqammus"),
      sources=("garuda", "keyes1983", "dalai_lama2002", "eos"), confidence="tradition_internal"),
]
