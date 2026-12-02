"""Additional entries: textual gaps, gender and rebirth, diet and rebirth."""

from kb_engine import E

ENTRIES = [
    E("dhammapada_twin_verses", "text", "Dhammapada 1-2 and 127: mind leads, and no place hides one from one's deeds",
      "Mind precedes all states; act or speak with a corrupted mind and suffering follows like the wheel behind the ox, with a pure mind happiness follows like a shadow; no place on earth escapes the result of an evil deed.",
      """The opening twin verses of the Dhammapada put the whole teaching in two images. The mind is the forerunner of states and the maker of them: with an
      impure mind, speech and action bring suffering that follows like the cartwheel follows the foot of the draught animal; with a pure mind they
      bring happiness that follows like a shadow that never leaves. Verse 127 says that neither in the sky, nor in the middle of the ocean, nor in a
      mountain cave is there a place on earth where one can stand and be free from an evil deed. These verses are the most widely quoted summary of kamma as
      psychological causation, and are memorised in Theravada countries.""",
      traditions=("buddhism_early", "theravada"), tags=("dhammapada", "twin verses", "mind", "verses"),
      aliases=("dhammapada", "twin verses", "manopubbangama dhamma", "mind is the forerunner", "dhammapada 1", "dhammapada 127"),
      related=("buddhist_karma_intention", "kamma_not_determinism"), sources=("dhammapada",), confidence="textual"),

    E("jain_nishchaya_vyavahara", "concept", "Two standpoints in Jain thought: absolute (nishchaya) and conventional (vyavahara)",
      "Kundakunda's Samayasara: from the absolute standpoint the pure soul is neither the doer of karma nor its experiencer; from the conventional one it binds and experiences karma.",
      """Digambara thinker Kundakunda (c. 2nd-5th c. CE) distinguishes the standpoint of ultimate reality (nishchaya naya), in which the soul is
      pure consciousness and only the doer of its own states, from the empirical standpoint (vyavahara naya), in which the soul is a bound agent
      who accumulates and experiences karma. The framework allows Jain ethics to demand effort while holding that the true nature of the soul is
      untouched, and resembles in structure the Advaita distinction between the Self and the jiva. Some Jains (the Kanji Swami movement) stress the
      absolute view; critics say it risks neglecting practice.""",
      traditions=("jainism",), tags=("kundakunda", "samayasara", "two truths", "standpoints"),
      aliases=("nishchaya naya", "vyavahara naya", "kundakunda", "samayasara", "two standpoints jain", "anekanta"),
      related=("jain_asrava_bandha", "advaita", "jain_tattvas"), sources=("samayasara", "jaini1979", "dundas2002"), confidence="tradition_internal"),

    E("gender_and_rebirth", "problem", "Gender and rebirth: is one sex better placed for liberation?",
      "Traditions differ: early Buddhism allows women to be arahants but not Buddhas (MN 115); Mahayana has sex-change stories and Pure Land vows; Digambara Jains hold women must first be reborn male, Svetambaras disagree; Gita 9.32 opens the highest goal to women.",
      """In the Pali canon, women attain arahantship (the Therigatha preserves their verses), while MN 115 says a woman cannot become a fully
      awakened Buddha. In the Lotus Sutra the dragon king's daughter changes sex and attains awakening, and Amitabha's 35th vow in the Larger
      Sukhavati-vyuha promises that women who rejoice in his name will not be reborn female. Digambara Jains hold that a woman must be reborn as a
      man to attain liberation; Svetambaras hold that women can, and name Malli (Mallinatha) as a woman tirthankara. Plato's Timaeus (42b) says that
      cowardly or unjust men are reborn as women. The Gita (9.32) says that women, merchants and labourers can reach the highest goal by taking refuge in
      God. Modern Buddhist and Jain women's movements dispute the traditional hierarchies, and rebirth as a woman is often treated as a
      matter of karma, a view with which modern readers frequently disagree.""",
      traditions=("buddhism_early", "mahayana", "jainism", "greek", "advaita"), tags=("gender", "women", "mn 115", "sex change", "mallinatha"),
      aliases=("women and rebirth", "female rebirth", "can women attain liberation", "reborn as a woman", "sex change rebirth", "mn 115", "malli", "mallinatha"),
      related=("jain_digambara_svetambara_karma", "plato_phaedo_arguments", "pure_land_other_power", "gita_fallen_yogi"),
      sources=("access_to_insight", "jaini1979", "plato_timaeus_phaedrus", "gita", "gethin1998"), confidence="disputed"),

    E("vegetarianism_and_rebirth", "concept", "Diet, non-violence and rebirth: why many rebirth traditions urge vegetarianism",
      "Because any animal may have been a relative or could house a soul, Jain, Pythagorean, many Hindu and East Asian Buddhist traditions avoid meat; the Pali canon permits meat not killed for the monk.",
      """Jain ahimsa is the strictest: no meat, and for many no root vegetables. Pythagoreans are reported to have abstained partly because souls may inhabit
      animals. Many Hindu communities are vegetarian, though Manu (5.56) says eating meat is not itself a fault while abstaining brings great reward.
      The Pali canon allows monks to eat meat that they did not see, hear or suspect was killed for them (MN 55, 'threefold purity'). Mahayana texts such as
      the Lankavatara Sutra urge vegetarianism, which is standard in Chinese monasticism; Tibetan Buddhism has traditionally eaten meat because of
      the climate. In Samyutta Nikaya 15 every being is said to have been one's relative over beginningless samsara, which is used as a reason for compassion.""",
      traditions=("jainism", "dharmashastra_puranic", "theravada", "mahayana", "greek"), tags=("vegetarianism", "diet", "ahimsa", "animals", "ethics"),
      aliases=("vegetarianism", "meat eating", "diet and karma", "ahimsa diet", "threefold purity", "vegetarian buddhism"),
      related=("hindu_eight_point_four_million_births", "jain_four_gatis", "pythagoras_metempsychosis", "myth_karmic_relationships"),
      sources=("manu", "jaini1979", "access_to_insight", "burkert1972"), confidence="tradition_internal"),
]
