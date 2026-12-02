"""Common misconceptions about karma and reincarnation, with corrections. Use the verify_claim tool to look these up."""

from kb_engine import E


def M(slug, title, claim, fact, body, related=(), sources=(), traditions=(), tags=(), aliases=()):
    return E("myth_" + slug, "myth", title, f"Claim: {claim} Correction: {fact}", body,
             traditions=traditions, tags=("myth",) + tuple(tags), aliases=aliases, related=related, sources=sources,
             confidence="myth_busting")


ENTRIES = [
    M("karma_is_fate", "'Karma means everything is fated'",
      "Karma means everything that happens is predestined by past deeds.",
      "No classical school says this; the Buddha explicitly rejects it, and Hindu, Jain and Yoga sources allow present effort to change outcomes.",
      """The Sivaka Sutta lists seven non-karmic causes of what we feel; Gita 18.14 lists fate as one of five factors; Jain karma has
      transformation and premature fruition; the Yoga Vasistha argues that present effort outweighs the past. Strict fate (niyati) was the
      Ajivika position, which Buddhists and Jains opposed. Popular usage ('it was my karma') and astrological fatalism drive the misconception;
      Pew India finds 70% belief in 'fate', a separate idea.""",
      related=("karma_vs_fate_determinism", "kamma_not_determinism", "ajivika_niyati"), sources=("sn_36_21", "gita", "yogavasistha", "pew2021india"),
      tags=("fate", "determinism"), aliases=("karma fate myth", "karma is destiny")),

    M("everything_is_karma", "'Everything that happens to you is karma'",
      "Every illness, accident or hardship is the result of one's past actions.",
      "The Buddha rejected this: past kamma is only one of eight causes of feeling, and disease and misfortune can have other causes.",
      """SN 36.21 names bile, phlegm, wind, their combination, seasonal change, careless conduct, assault and kamma-result. Commentaries add the five
      niyamas. Treating all misfortune as karma is the basis of victim-blaming critiques; the early texts prevent it.""",
      related=("kamma_not_determinism", "five_niyamas", "just_world_psychology"), sources=("sn_36_21",), tags=("causes", "victim blaming")),

    M("karma_instant_payback", "'What goes around comes around' (instant cosmic payback)",
      "Karma is a quick, tit-for-tat cosmic revenge system.",
      "Classical karma is mainly about intention and its psychological and long-term results; results ripen at very different times, and some never ripen.",
      """The Theravada system distinguishes kamma that ripens in this life, the next, later lives, or never (ahosi). Tibetan teaching says results
      are 'definite' but not immediate. Buddhist and Hindu sources do not frame it as retribution by a judge. The tit-for-tat image is largely a
      Western popularisation; the idea of delayed fruit is central to the original doctrine.""",
      related=("kamma_classification_theravada", "lamrim_karma_four_principles", "karma_meaning_and_usage"), sources=("visuddhimagga", "lamrim"), tags=("retribution", "popular")),

    M("good_karma_only", "'Karma' means bad luck (or only good deeds)",
      "'I must have bad karma'; karma is a stock of good or bad luck.",
      "Karma means action. It can be wholesome or unwholesome, and for liberation both good and bad karma bind unless freed from craving.",
      """In Advaita and Yoga, even meritorious action keeps one in samsara until knowledge ends the sense of agency; the yogi's karma is 'neither
      white nor black' (YS 4.7). In Buddhism the goal is to end all rebirth-producing kamma. Everyday usage turns it into luck.""",
      related=("karma_meaning_and_usage", "yoga_karmashaya_three_fruits", "buddhist_arahant_end_of_kamma"), sources=("yogasutra", "an_6_63")),

    M("553_council", "'The Church removed reincarnation from the Bible in 553'",
      "The Second Council of Constantinople (553) deleted reincarnation from the Bible or from Christian teaching.",
      "No such editing occurred; the council dealt with Origenist pre-existence (not reincarnation) and the Bible's text was not changed.",
      """The 543 synod under Justinian's edict and the 553 council addressed Origenism and the pre-existence of souls. Historians (e.g., Schlesinger's
      survey) found no evidence of a decree on reincarnation as such, nor of altering scripture, and note that the debates about the 553 anathemas'
      exact status are scholarly. Origen himself rejected transmigration into bodies. The claim comes from 19th-century esoteric
      writers and persists online.""",
      related=("origen_preexistence", "christian_objections_to_reincarnation", "cathars_bogomils"), sources=("schlesinger2016", "origen"),
      traditions=("christianity",), tags=("christianity", "council", "origen"), aliases=("553 council reincarnation", "church removed reincarnation", "constantinople 553")),

    M("buddhists_believe_soul", "'Buddhists believe a soul is reincarnated'",
      "A permanent soul passes from body to body in Buddhism.",
      "Early Buddhism denies a permanent self (anatta) and teaches rebirth as a causal continuity; the Buddha corrected the idea that the same consciousness transmigrates.",
      """MN 38: the monk Sati's view that the same consciousness runs on is rejected. Milinda's similes (flame, curds) explain 'neither the same nor
      another'. Tibetan and Yogacara schools use mindstream or storehouse consciousness, which are not a self but are sometimes misread as
      one. Pudgalavada is the school closest to a 'person' that is not the aggregates, and was criticised as a hidden self.""",
      related=("anatta_and_rebirth", "milinda_rebirth_similes", "continuity_theories_buddhist"), sources=("mn_38", "milinda", "collins1982"),
      traditions=("buddhism_early",), tags=("anatta", "soul")),

    M("all_hindus_reincarnation", "'All Hindus (or Indians) believe in reincarnation'",
      "Reincarnation is universally believed in India.",
      "Pew's 2021 survey: 77% of Hindus believe in karma, but only 40% of Hindus believe in reincarnation, and in no Indian religious community does a majority say so.",
      """Pew found Hindus 40%, Jains 23%, Buddhists 18%, Sikhs 18% (Christians 29%, Muslims 27%) say they believe in reincarnation, while
      karma belief is 75-77% in the major groups. Wording and interpretation matter: many believe in karma and moksha without literal rebirth, or
      take 'reincarnation' to mean something different. Regional variation is large (karma belief is lowest in the South, 51%).""",
      related=("pew_belief_surveys", "sikh_rebirth_debate"), sources=("pew2021india",), tags=("survey", "india")),

    M("tibetan_book_dead_ancient", "'The Tibetan Book of the Dead is an ancient text for corpses'",
      "It is an ancient Tibetan scripture read only after death, equivalent to the Egyptian Book of the Dead.",
      "It is a 14th-century 'treasure' text (Karma Lingpa), read to the dying as well as the dead and used by the living; the English title was devised by Evans-Wentz in 1927.",
      """Its Tibetan name means 'liberation through hearing in the intermediate state'. The 'Book of the Dead' title imitates the Egyptian text. Evans-Wentz
      worked from Theosophical assumptions and a translation by Kazi Dawa Samdup; Cuevas's 2003 history documents the text and its reception.""",
      related=("bardo_thodol_text", "six_bardos"), sources=("cuevas2003", "evanswentz1927", "bardo"), traditions=("vajrayana",), tags=("tibet", "bardo")),

    M("reincarnation_proven", "'Science has proven reincarnation'",
      "Research has scientifically established that people are reborn.",
      "No. Children's-case research is a small, contested field; its methods and conclusions are disputed, and mainstream science does not accept rebirth.",
      """The University of Virginia group reports thousands of cases but describes them as suggestive; critics cite cultural contamination, selection
      and lack of independent replication. Regression hypnosis produces narratives but not evidence. The accurate summary: unproven and unrefuted
      for believers, unsupported for sceptics, with a conceptual problem about mind and brain.""",
      related=("stevenson_cases_overview", "cases_critique_methodology", "past_life_regression_critique"), sources=("edwards1996", "tucker2005", "spanos1991"),
      traditions=("science_secular",), tags=("science", "evidence")),

    M("always_human_next", "'You are always reborn as a human (or can't become an animal)'",
      "Rebirth is only into human bodies, or never into animals.",
      "Most Indian traditions include animal and other realms; Druze and Spiritist teachings limit it to humans; Plato includes animals; Theosophy says no regression to animals.",
      """Buddhist six realms, Hindu 8.4 million births and Jain gatis include animal rebirth. The Druze and Kardec exclude it, Porphyry and Iamblichus rejected
      human-to-animal rebirth, and Theosophists hold that souls do not return to animal forms. The answer depends entirely on which tradition is meant.""",
      related=("six_realms_buddhist", "hindu_eight_point_four_million_births", "druze_taqammus", "spiritism_kardec", "plotinus_neoplatonism"), sources=("gethin1998", "manu", "plato_phaedo"), tags=("animals", "realms")),

    M("reincarnation_hindu_buddhist_only", "'Reincarnation is only an Eastern idea'",
      "Rebirth beliefs are confined to Hinduism and Buddhism.",
      "Rebirth appears in Greece, Kabbalah, the Druze, many African and Arctic peoples, Spiritism and Theosophy; Pew reports about a third of respondents in 35 countries believe in it.",
      """Greek philosophers (Pythagoras, Plato), Jewish mystics (gilgul), Druze (taqammus), West African lineage rebirth, Inuit and Tlingit
      traditions, and modern movements all hold forms of it. Pew 2025: median 33% belief across 35 countries; 31% in the US.""",
      related=("pew_belief_surveys", "plato_myth_of_er", "gilgul_lurianic", "druze_taqammus", "indigenous_lineage_rebirth"), sources=("pew2025", "obeyesekere2002"), tags=("global", "history")),

    M("enlightened_escape_karma", "'An enlightened person is exempt from karma'",
      "Awakening wipes out all karmic consequences immediately.",
      "Traditions differ: the arahant stops making rebirth-producing kamma but past kamma can still ripen (Angulimala); the Zen fox koan warns against 'not falling under causality'.",
      """Theravada commentary (Moggallana, Angulimala) and Advaita's prarabdha doctrine both say that the body's course continues. Pure Land and
      theistic schools say grace can cancel karma. So the claim is true only in particular traditions and in particular senses.""",
      related=("buddhist_arahant_end_of_kamma", "angulimala_story", "zen_fox_koan", "karma_three_kinds_hindu"), sources=("mn_86", "mumonkan", "brahmasutra"), tags=("enlightenment", "liberation")),

    M("karmic_relationships", "'Soulmates and karmic partners'",
      "Classical Hindu and Buddhist texts teach 'karmic relationships' and soulmates.",
      "The vocabulary is mostly modern Western and esoteric (Steiner, Theosophy, New Age); classical texts speak of beings having been each other's relatives (SN 15) and of debts to ancestors.",
      """The Samyutta Nikaya (SN 15) says that it is hard to find a being who has not been one's mother, father or relative in the long run of samsara. Rina
      (debts) appear in Vedic and Jyotisha traditions. The idea that particular partners were chosen across lives for lessons is popularised by Steiner's Karmic Relationships,
      Theosophy and 20th-century regression therapy.""",
      related=("anthroposophy_steiner", "rina_three_debts", "theosophy_karma_reincarnation", "past_life_regression_critique"), sources=("steiner", "access_to_insight"), tags=("relationships", "new age")),

    M("poverty_is_punishment", "'Being born poor or low-caste is punishment for past sins'",
      "Social position at birth is deserved karma.",
      "Some Brahmanical texts say so (Chandogya 5.10.7, Manu), but Buddhism and Sikhism deny birth-status as a moral category and the Pali texts present kamma results as tendencies, not social sentences.",
      """The Buddha says a person becomes a brahmin or an outcaste by deeds (Vasala, Vasettha Suttas), and MN 136 shows that visible fortune and virtue
      don't line up simply. Ambedkar argued that the Hindu use of karma to justify caste is a doctrine of oppression. The social
      reading is historically important but not the only reading.""",
      related=("caste_and_karma_critique", "culakammavibhanga_results", "mahakammavibhanga_four_persons"), sources=("snp_vasettha", "mn_136", "chu", "manu", "ambedkar1957"), tags=("caste", "poverty", "social")),

    M("children_always_remember", "'Every child remembers a past life until adulthood'",
      "Past-life memories are common to all children and fade only with age.",
      "Case researchers report that these reports are rare, begin about 2-4 and fade by 6-8; most children have no such memories.",
      """Statements about previous lives are reported in a small share of children in some communities; researchers (Tucker 2008) describe typical onset
      around two to four and fading by six to eight. The claim that everyone can recall earlier lives comes from regression-therapy
      culture, not from the case literature.""",
      related=("case_features_patterns", "stevenson_cases_overview"), sources=("tucker2008",), traditions=("science_secular",), tags=("children", "memory")),
]
