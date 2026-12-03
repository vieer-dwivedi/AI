"""Buddhist concept, text, story and practice entries (Early/Theravada/Mahayana/Vajrayana/modern)."""

from kb_engine import E

SOURCES = {
    "batchelor1997": {"title": "Buddhism Without Beliefs", "author": "Stephen Batchelor, 1997", "type": "popular", "note": "Secular reading: karma as ethical causation in this life; agnosticism about rebirth."},
    "dalai_lama2005": {"title": "The Universe in a Single Atom", "author": "Dalai Lama XIV, 2005", "type": "popular", "note": "States that where science refutes a Buddhist claim, the claim must be revised."},
    "dalai_lama_statement2025": {"title": "Statement Affirming the Continuation of the Institution of Dalai Lama (2 July 2025)", "author": "14th Dalai Lama / Gaden Phodrang Trust", "type": "primary", "note": "Says the Gaden Phodrang Trust has sole authority to recognise the next reincarnation.", "url": "https://www.dalailama.com/the-dalai-lama/biography-and-daily-life/reincarnation/statement-affirming-the-continuation-of-the-institution-of-dalai-lama-july-2-2025"},
    "npr_dalai_lama2025": {"title": "The Dalai Lama announces plans for a successor, signaling China won't have a say (NPR, 2 July 2025)", "author": "NPR", "type": "reference", "note": "China insists on the Golden Urn and central-government approval.", "url": "https://www.opb.org/article/2025/07/02/the-dalai-lama-announces-plans-for-a-successor"},
    "mn_86": {"title": "Angulimala Sutta (MN 86)", "author": "Pali Canon", "type": "primary", "note": "A murderer becomes a monk; his past deeds still have consequences."},
    "tirokudda": {"title": "Tirokudda Kanda (Khp 7 / Petavatthu 1.5)", "author": "Pali Canon", "type": "primary", "note": "Offerings dedicated to dead relatives reaching the hungry ghosts."},
    "itivuttaka": {"title": "Itivuttaka 44 and 51 (two nibbana-elements; bases of merit)", "author": "Pali Canon", "type": "primary", "note": "Nibbana with and without residue; the three bases of merit."},
    "dogen_inga": {"title": "Shinjin Inga (Deep Faith in Cause and Effect)", "author": "Dogen; 13th c.", "type": "primary", "note": "Soto Zen: denying causality is a grave error; discusses the fox koan."},
    "buddhadasa_do": {"title": "Paticcasamuppada: Practical Dependent Origination", "author": "Buddhadasa Bhikkhu", "type": "popular", "note": "Reads the twelve links as moment-to-moment psychology."},
}

T = "theravada"
EB = "buddhism_early"

ENTRIES = [
    E("buddhist_karma_intention", "concept", "Kamma is intention (cetana)",
      "The Buddha defined kamma as volition: intending, one acts by body, speech and mind. Moral quality comes from the mind state behind an act, not from the physical deed alone.",
      """AN 6.63 (Nibbedhika) has the Buddha say that intention is what he calls kamma; having intended, one acts by body, speech or mind. The same
      discourse analyses kamma into its source (contact), its variety (kamma that ripens in hell, as animals, ghosts, human or divine
      states), its results (ripening here and now, in the next life, or later), and its cessation (cessation of contact) by the Eightfold Path. This
      makes Buddhism distinct from Jain karma (where even unintended action binds) and from ritual Brahmanism (where the act's form matters).
      Consequences for ethics: unintentional harm is far weaker than deliberate harm; deeds of mind (greed, hatred, delusion, or their
      opposites) are the roots. There is no judge: results follow because of the nature of intention and the mind that formed it, as a
      natural process, not by decree. Scholars (Gombrich) see this as the Buddha's key departure from his contemporaries.""",
      traditions=(EB, T), tags=("cetana", "intention", "definition", "ethics"),
      aliases=("cetana", "cetanaham bhikkhave kammam vadami", "kamma is intention", "volition", "nibbedhika"),
      related=("kamma_not_determinism", "buddhist_three_roots", "kamma_classification_theravada", "jain_karma_vs_buddhist_karma"),
      sources=("an_6_63", "gombrich1996", "harvey2000", "keown2005", "bodhi_kamma"), confidence="textual"),

    E("kamma_not_determinism", "concept", "Kamma is not fate: the Sivaka Sutta and the rejection of determinism",
      "The Buddha lists eight causes of present feeling, of which past kamma is only one; he rejects the thesis that everything one experiences is due to past deeds.",
      """In SN 36.21 the wanderer Sivaka states the view that whatever a person experiences is caused by past deeds. The Buddha replies that
      feelings arise from bile, phlegm, wind, their combination, change of weather, careless behaviour, assault, and kamma-result, and that
      the thesis goes beyond both personal knowledge and common agreement. Elsewhere (AN 3.61) strict past-action determinism is listed among
      views that make effort pointless. Hence Buddhist kamma is one cause among several, and present effort can change outcomes. Thanissaro
      Bhikkhu notes that some of the other causes may themselves have kamma roots, but the sutta's practical point is that not all suffering
      should be called 'your karma'. This is the answer to the common modern complaint that karma doctrine blames the victim.""",
      traditions=(EB, T), tags=("determinism", "sivaka", "causes", "free will"),
      aliases=("sivaka sutta", "sn 36.21", "eight causes of feeling", "karma is not fate"),
      related=("karma_vs_fate_determinism", "gita_five_factors_of_action", "five_niyamas", "problem_of_evil_and_karma", "mn_101_devadaha_critique"),
      sources=("sn_36_21", "thanissaro_kamma", "access_to_insight"), confidence="textual"),

    E("mn_101_devadaha_critique", "text", "Devadaha Sutta (MN 101): the Buddha's critique of Jain karma doctrine",
      "The Buddha questions Jain ascetics who say all present pain is past karma that must be burnt away by austerity.",
      """The Buddha asks the Niganthas whether they know they existed in the past, that they did bad deeds, how much pain is already worn out and
      how much is left. They do not know. He then points out that if the pain they now endure from austerity is the result of past bad deeds,
      they must have been very wicked; and that their theory makes effort and ending suffering by the path pointless, because outcomes would be
      fixed by past kamma. This is the primary source for how early Buddhism distinguishes itself from Jainism: kamma is intention (not
      physical matter), not all pain is past kamma, and austerity as such does not purify.""",
      traditions=(EB, "jainism"), tags=("critique", "jain", "austerity", "dialogue"),
      aliases=("devadaha", "mn 101", "niganthas", "nigantha critique"),
      related=("kamma_not_determinism", "jain_karma_vs_buddhist_karma", "buddhist_karma_intention"),
      sources=("mn_101", "gombrich1996"), confidence="textual"),

    E("salt_crystal_simile", "text", "The salt crystal (Lonaphala Sutta, AN 3.99)",
      "The same small bad deed has different effects depending on a person's development: a crystal of salt spoils a cup of water but not the River Ganges.",
      """The Buddha says it is not true that whatever a person does, so he experiences. If it were, there would be no living the holy life.
      Rather, a small evil deed may send an undeveloped person (in body, virtue, mind and wisdom) to a woeful state, while the same deed by a
      developed person is felt only mildly in this very life. The images: a crystal of salt in a small cup makes the water undrinkable; in the
      Ganges it changes nothing. The point of the sutta is that results are relative to the mind receiving them, so the practitioner's
      growth changes the weight of past action, which is a core reason that kamma doctrine is compatible with spiritual progress.""",
      traditions=(EB, T), tags=("simile", "results", "development", "an 3.99"),
      aliases=("lonaphala", "salt crystal", "an 3.99", "ganges salt"),
      related=("kamma_not_determinism", "culakammavibhanga_results", "four_opponent_powers"),
      sources=("an_3_99", "access_to_insight"), confidence="textual"),

    E("culakammavibhanga_results", "text", "Culakammavibhanga Sutta (MN 135): typical results of deeds",
      "Seven pairs of deeds and tendencies: killing and short life, harming and illness, anger and ugliness, envy and low influence, stinginess and poverty, pride and low birth, refusing to learn and dullness, and their opposites.",
      """Subha asks why humans are unequal in lifespan, health, beauty, influence, wealth, birth and wisdom. The Buddha says beings own their
      kamma and are heirs, born of, bound to and supported by it. He then pairs each trait with a type of conduct: killing leads, if reborn
      as human, to a short life, and non-killing to a long one; harming beings, to sickness, and compassion, to health; irritable hostility, to
      ugliness, and gentleness, to beauty; envy, to being of little authority, and non-envy, to authority; stinginess, to poverty, and
      generosity, to wealth; arrogance and disrespect, to low birth, and humility and respect, to high; not asking the wise questions,
      to dullness, and asking, to wisdom. Modern scholars treat these as typical tendencies rather than guarantees. MN 136 immediately
      warns against reading them as one-to-one rules, and the social reading ('low birth deserved') is contradicted by the Vasettha Sutta.""",
      traditions=(EB, T), tags=("results", "vipaka", "inequality", "mn 135"),
      aliases=("culakammavibhanga", "mn 135", "cula-kammavibhanga", "kammassaka", "owner of kamma"),
      related=("mahakammavibhanga_four_persons", "caste_and_karma_critique", "salt_crystal_simile"),
      sources=("mn_135", "snp_vasettha"), confidence="textual"),

    E("mahakammavibhanga_four_persons", "text", "Mahakammavibhanga Sutta (MN 136): why simple reward-and-punishment fails",
      "Four kinds of persons: bad-doer reborn badly, bad-doer reborn well, good-doer reborn badly, good-doer reborn well. Explanations involve earlier and later kamma and the state of mind at death.",
      """A wanderer says that, with the divine eye, he has seen someone who did good being reborn in a bad place, which he takes to show that
      karma doesn't work. The Buddha says that a partial view of a case is not the whole: a bad-doer reborn well may have done good before or
      after, or may have had right view at death; a good-doer reborn badly may have done bad before or after or have held wrong view at death.
      So the sutta shows kamma as plural and layered, with mixed lives and no single deed deciding the outcome. It is the Buddhist
      counter-example to the objection that a visible mismatch between virtue and fortune disproves karma.""",
      traditions=(EB, T), tags=("mn 136", "complexity", "four persons"),
      aliases=("mahakammavibhanga", "mn 136", "four types of persons by kamma"),
      related=("culakammavibhanga_results", "kamma_classification_theravada", "problem_of_evil_and_karma"),
      sources=("mn_136", "access_to_insight"), confidence="textual"),

    E("buddhist_three_roots", "concept", "The three unwholesome roots (greed, hatred, delusion) and their opposites",
      "Lobha, dosa and moha are the roots of unwholesome kamma; non-greed, non-hatred and non-delusion are the roots of wholesome kamma.",
      """An action's moral quality is judged by its roots. Greed (lobha), hatred (dosa) and delusion (moha) condition unwholesome action; their absence
      (generosity, loving-kindness, wisdom) conditions wholesome action. Nirvana is described as the end of greed, hatred and delusion
      (SN 38.1). The scheme is close to Yoga's kleshas (raga, dvesha, avidya) and Jain kashayas and is the working psychology of Buddhist
      ethics. In practice a person can check a planned deed for its roots before and after acting.""",
      traditions=(EB, T), tags=("roots", "greed", "hatred", "delusion", "ethics", "triple poison"),
      aliases=("lobha dosa moha", "three poisons", "akusala mula", "kusala mula", "triple poison"),
      related=("buddhist_karma_intention", "ten_courses_of_action", "yoga_kleshas", "jain_asrava_bandha"),
      sources=("an_6_63", "harvey2000", "abhidhammattha"), confidence="textual"),

    E("ten_courses_of_action", "concept", "The ten courses of unwholesome and wholesome action",
      "Three of body (killing, stealing, sexual misconduct), four of speech (lying, divisive speech, harsh speech, idle talk) and three of mind (covetousness, ill will, wrong view), and their opposites.",
      """The standard Buddhist list of unwholesome 'paths of action' (akusala-kammapatha). Body: taking life, taking what is not given,
      sexual misconduct. Speech: false speech, divisive speech, harsh speech, frivolous speech. Mind: covetousness, ill will, wrong view (denying
      the efficacy of action and its results). The wholesome ten are abstaining from them. Commentaries state conditions that must be met for the
      course to be complete (for killing: a living being, knowledge that it is alive, intention to kill, effort, and death as a result). The first
      five of the list are the five precepts for laypeople.""",
      traditions=(EB, T, "mahayana"), tags=("precepts", "ethics", "ten", "kammapatha"),
      aliases=("ten unwholesome actions", "dasa kusala kammapatha", "ten nonvirtues", "ten virtues", "five precepts"),
      related=("buddhist_three_roots", "karma_manu_three_doors", "lamrim_karma_four_principles"),
      sources=("visuddhimagga", "abhidhammattha", "harvey2000"), confidence="textual"),

    E("kamma_classification_theravada", "concept", "Theravada classification of kamma (function, weight, timing, realm)",
      "Four types by function, four by priority of ripening, four by time of ripening, and three by realm: the Abhidhamma system of Visuddhimagga ch. 17.",
      """By function: productive (janaka, gives rise to a rebirth), supportive (upatthambhaka), obstructive (upapilaka) and destructive (upaghataka).
      By priority: weighty (garuka: the five heinous deeds of killing mother, father or an arahant, wounding a Buddha, and causing schism; and
      attainments of jhana), death-proximate (asanna), habitual (acinna) and reserve (katatta). By time: ripening in this life
      (ditthadhammavedaniya), in the next (upapajjavedaniya), in later lives (aparapariyayavedaniya), and defunct (ahosi, kamma that no longer
      can ripen, as when conditions never arise or after liberation). By realm: sense-sphere, fine-material and immaterial. Combined with
      wholesome/unwholesome, the commentaries speak of dozens of types. The scheme answers the question of what takes hold at death
      when a person has done many deeds: the heaviest, then the last, then the most habitual, then the reserve.""",
      traditions=(T,), tags=("abhidhamma", "classification", "janaka", "garuka", "ahosi"),
      aliases=("janaka kamma", "garuka kamma", "asanna", "acinna", "katatta", "ahosi kamma", "kamma by function", "kamma by time"),
      related=("buddhist_karma_intention", "thirty_one_planes", "five_niyamas", "buddhist_arahant_end_of_kamma"),
      sources=("visuddhimagga", "abhidhammattha", "gethin1998"), confidence="tradition_internal"),

    E("five_niyamas", "concept", "The five niyamas (orders of natural law)",
      "A commentarial scheme (Buddhaghosa) placing kamma niyama as only one of five natural orders: physical, biological, kammic, psychological and dhamma.",
      """Buddhaghosa's commentary lists five orders of natural law: utu-niyama (physical inorganic order: seasons, weather), bija-niyama (biological
      order: seeds, heredity), kamma-niyama (moral order of action and result), citta-niyama (mental order: how minds work) and dhamma-niyama
      (the order of things as they are, such as gravity and the general laws of arising). They are not in the earliest suttas as a list,
      but later writers (Narada, Buddhadasa-era modernists) use them to explain that not all events are kamma, a position anticipated by the Sivaka
      Sutta.""",
      traditions=(T,), tags=("niyama", "commentary", "natural law", "determinism"),
      aliases=("niyama", "kamma niyama", "utu niyama", "bija niyama", "citta niyama", "dhamma niyama"),
      related=("kamma_not_determinism", "kamma_classification_theravada"),
      sources=("visuddhimagga", "bodhi_kamma"), confidence="tradition_internal"),

    E("dependent_origination", "concept", "Dependent origination (paticca-samuppada): the twelve links",
      "Ignorance → formations → consciousness → name-and-form → six senses → contact → feeling → craving → clinging → becoming → birth → ageing-and-death: the engine of samsara and its reversal.",
      """In its classic form the chain explains how suffering and rebirth arise and cease: ignorance conditions volitional formations
      (sankhara, which are kamma); formations condition consciousness; and so on, through craving and clinging to becoming, birth, and ageing and
      death. When ignorance ceases, the whole chain ceases. Three readings exist: the traditional Theravada (Visuddhimagga) spreading the
      links across three lives (past causes, present effects, present causes, future effects); the psychological reading (Buddhadasa)
      applying it to each moment; and the Madhyamaka reading as the emptiness of all dependently arisen things. It explains rebirth with no
      permanent self by showing a conditioned process that continues as long as craving does.""",
      traditions=(EB, T, "mahayana"), tags=("twelve nidanas", "samsara", "craving", "formations"),
      aliases=("paticca samuppada", "pratityasamutpada", "twelve nidanas", "twelve links", "dependent arising", "nidana"),
      related=("anatta_and_rebirth", "buddhist_nirvana_end_of_kamma", "continuity_theories_buddhist", "six_realms_buddhist"),
      sources=("sn_12", "visuddhimagga", "buddhadasa_do", "gethin1998"), confidence="textual"),

    E("anatta_and_rebirth", "problem", "No self, yet rebirth: how can anything be reborn?",
      "Buddhism denies a permanent self yet teaches rebirth. Answer: a causal stream of mental and physical conditions continues, 'neither the same nor another'.",
      """Early Buddhism says that persons are made of five aggregates (form, feeling, perception, formations, consciousness), none of which is
      a self (anatta). Yet kamma bears fruit in future lives. In MN 38 the monk Sati says that it is the same consciousness that runs on and
      the Buddha corrects him: consciousness arises dependently on conditions and is named by them, like fire by its fuel. The standard
      Theravada answer: what is reborn is not a thing but a process, with rebirth-linking consciousness arising conditioned by the last
      thoughts of the dying person. Some early texts (MN 38) mention a 'gandhabba' that must be present for conception, which later
      schools used for the intermediate-state theory. Critics from within (Pudgalavada) and outside (Hindu Naiyayikas, modern philosophers such
      as Parfit's discussion of reductionism) ask whether this explains the moral claim that 'you' reap what you sowed.""",
      traditions=(EB, T, "mahayana"), tags=("anatta", "no-self", "identity", "continuity", "paradox"),
      aliases=("anatman", "no self", "not-self", "who is reborn", "rebirth without soul", "mn 38"),
      related=("continuity_theories_buddhist", "milinda_rebirth_similes", "personal_identity_problem", "dependent_origination"),
      sources=("mn_38", "collins1982", "gethin1998", "parfit1984"), confidence="textual"),

    E("continuity_theories_buddhist", "concept", "How Buddhist schools explain continuity between lives",
      "Theravada: rebirth-linking consciousness and life-continuum. Sarvastivada: intermediate being and 'possession'. Sautrantika: seeds in the stream. Pudgalavada: the ineffable person. Yogacara: storehouse consciousness. Madhyamaka: conventional continuum.",
      """Each school needs a bridge between a deed and its much later fruit. Theravada: the process of consciousness (bhavanga continuum, with
      rebirth-linking consciousness at conception). Sarvastivada: dharmas exist in the three times and acquisition (prapti) links them; an
      intermediate being (antarabhava) travels between death and rebirth. Sautrantika: no dharmas in the future; deeds plant 'seeds' (bija) in
      the mental stream (santana) which ripen later. Pudgalavada (Vatsiputriya): a 'person' neither identical nor different from the aggregates
      (rejected as a hidden self by most). Yogacara: the storehouse consciousness (alaya-vijnana). Madhyamaka: all is conventionally
      real; the mere continuum is enough. Tibetan teaching adds the subtle mind-and-wind that passes through the bardos.""",
      traditions=(T, "mahayana", "vajrayana", EB), tags=("continuity", "seeds", "alaya", "bhavanga", "antarabhava", "pudgalavada"),
      aliases=("bhavanga", "patisandhi", "rebirth-linking consciousness", "pudgalavada", "mindstream", "santana", "bija seeds"),
      related=("alaya_vijnana_seeds", "anatta_and_rebirth", "karma_madhyamaka", "abhidharma_karma_vasubandhu", "bardo_antarabhava_debate"),
      sources=("akb", "abhidhammattha", "collins1982", "gethin1998"), confidence="scholarly_consensus"),

    E("milinda_rebirth_similes", "text", "King Milinda's questions: the chariot, the flame, the milk",
      "Nagasena argues that rebirth without a soul is 'neither the same nor another' using the chariot (a name for parts), a lamp lit from a lamp, and milk turning to curd.",
      """In the Milindapanha (1st c. BCE-2nd c. CE) the Greek king Menander asks how, if there is no self, anyone is reborn or answerable for
      deeds. Nagasena says 'Nagasena' is a mere designation like a chariot's name for parts. A flame passed from one lamp to another is neither
      the same flame nor another; milk becomes curds, butter, ghee, not the same and not different. A man who steals mangoes cannot escape by
      saying the mangoes he took were not the ones planted, because the later fruit depended on the earlier. The similes are the classical
      Theravada template for 'identity in causal continuity'.""",
      traditions=(T,), tags=("milinda", "nagasena", "similes", "identity"),
      aliases=("milindapanha", "nagasena", "questions of king milinda", "chariot simile", "flame to flame", "menander"),
      related=("anatta_and_rebirth", "continuity_theories_buddhist", "personal_identity_problem"),
      sources=("milinda",), confidence="textual"),

    E("abhidharma_karma_vasubandhu", "concept", "Vasubandhu on karma: volition, intended action and the unmanifest",
      "Abhidharmakosa ch. 4: karma is volition (cetana) and the bodily and verbal action volition drives; Vaibhasikas add 'unmanifest form' persisting after the act; Sautrantikas replace it with seeds.",
      """The Abhidharmakosabhasya defines karma as intention (cetana) and what is done after intending (cetayitva): bodily and verbal action. The
      Sarvastivada-Vaibhasika school adds 'unmanifest form' (avijnapti-rupa), a subtle residue that continues after the act (as in the permanent
      effect of taking a vow). Sautrantikas reject that as unnecessary and say that the mental stream is perfumed by the act and later ripens
      like a seed. Vasubandhu criticises Vaibhasika views from the Sautrantika side. The debate shows how the field solved the problem of a
      persistent 'result-carrying' entity without a self.""",
      traditions=("mahayana", T), tags=("abhidharma", "avijnapti", "vasubandhu", "volition"),
      aliases=("avijnapti", "unmanifest form", "cetayitva", "vasubandhu karma", "sautrantika", "vaibhasika"),
      related=("continuity_theories_buddhist", "alaya_vijnana_seeds", "buddhist_karma_intention"),
      sources=("akb", "gethin1998"), confidence="scholarly_consensus"),

    E("karma_madhyamaka", "concept", "Nagarjuna on karma: dependent, empty, and conventionally real",
      "In MMK ch. 17 Nagarjuna accepts karma and results as conventional and dependently arisen, not inherently real; the 'unperishing' of the act works like a debt-note between act and fruit.",
      """Nagarjuna argues that if karma had inherent existence it could not change or produce results; if it did not exist at all, ethics
      would collapse. His middle way: karma and fruits are like illusions or dreams, empty of intrinsic nature and yet effective in dependent
      arising. He uses the 'unperishing' (avipranasa) as an image of how an act's potential persists, like a promissory note that
      remains payable. Candrakirti (and Tsongkhapa after him) accept a conventional continuation of the 'mere' act as sufficient and reject
      a separate storehouse consciousness as a real entity. This is the dominant Tibetan philosophical account, in sharp contrast with Yogacara
      seeds.""",
      traditions=("mahayana", "vajrayana"), tags=("madhyamaka", "emptiness", "nagarjuna", "avipranasa"),
      aliases=("nagarjuna", "mmk 17", "emptiness and karma", "avipranasa", "unperishing", "candrakirti"),
      related=("alaya_vijnana_seeds", "continuity_theories_buddhist", "adrishta_apurva", "lamrim_karma_four_principles"),
      sources=("mmk", "gethin1998", "lamrim"), confidence="scholarly_consensus"),

    E("alaya_vijnana_seeds", "concept", "Alaya-vijnana: the storehouse consciousness and karmic seeds",
      "Yogacara's eighth consciousness holds the seeds (bija) of past actions and carries them across lives; actions 'perfume' it.",
      """Yogacara (Asanga, Vasubandhu, Xuanzang) posits a base consciousness that is not accessible to introspection and stores 'seeds' of all
      past actions. Seeds ripen when conditions allow, which accounts for delayed results and for the continuity across rebirth. The model has been
      compared to modern notions of implicit memory and habit, but it is a metaphysical posit within an idealist system and was criticised
      by Madhyamaka thinkers as a disguised self. East Asian Buddhism (Faxiang school) developed it extensively; the Awakening of Faith and
      tathagatagarbha texts adapt it in other directions.""",
      traditions=("mahayana",), tags=("yogacara", "alaya", "seeds", "consciousness"),
      aliases=("alaya", "alayavijnana", "storehouse consciousness", "eighth consciousness", "bija", "seeds"),
      related=("continuity_theories_buddhist", "samskara_vasana", "karma_madhyamaka"),
      sources=("akb", "gethin1998"), confidence="scholarly_consensus"),

    E("buddhist_arahant_end_of_kamma", "concept", "The arahant: no new rebirth-producing kamma, but old kamma can still ripen",
      "A liberated person makes no more kamma that produces rebirth (actions are 'inoperative'), yet past kamma may still bear fruit until death.",
      """Theravada commentaries call the actions of an arahant kiriya (functional), since craving and ignorance are gone and so they do not
      lead to rebirth. Past kamma that has already ripened keeps going: the case of Angulimala, who is struck by thrown stones, and the
      commentarial account that Moggallana, a chief disciple, is beaten to death by bandits because of an earlier-life crime. When the body
      dies, there is parinibbana, the end of rebirth. The result is a position between 'karma is wiped out by awakening' and 'awakening is
      subject to every old debt'.""",
      traditions=(T, EB), tags=("arahant", "liberation", "parinibbana", "kiriya"),
      aliases=("arahant", "arhat", "kiriya", "parinirvana", "parinibbana", "enlightened being karma"),
      related=("angulimala_story", "buddhist_nirvana_end_of_kamma", "jivanmukti"),
      sources=("an_6_63", "itivuttaka", "visuddhimagga"), confidence="tradition_internal"),

    E("buddhist_nirvana_end_of_kamma", "concept", "Nirvana as the end of kamma-driven rebirth",
      "Nibbana is the end of greed, hatred and delusion; 'with remainder' during life and 'without remainder' at death, no rebirth follows.",
      """Itivuttaka 44 distinguishes the nibbana-element with residue (the arahant alive, whose senses still function) from the element without residue
      (after death, when all feeling cools). The Eightfold Path is the way to the cessation of kamma (AN 6.63). Theravada denies a self that
      persists in nibbana; Mahayana variants describe it differently (non-abiding nirvana, buddha-nature). Some scholars note that the early texts
      are guarded about what exists after parinibbana: the Buddha declines to say that the Tathagata 'exists, does not exist, both or neither'.""",
      traditions=(EB, T, "mahayana"), tags=("nirvana", "nibbana", "liberation", "cessation"),
      aliases=("nibbana", "nirvana", "cessation of kamma", "unconditioned", "parinirvana"),
      related=("buddhist_arahant_end_of_kamma", "dependent_origination", "moksha_in_hindu_schools"),
      sources=("itivuttaka", "an_6_63", "gethin1998"), confidence="textual"),

    E("angulimala_story", "story", "Angulimala: a murderer's past deeds and a monk's endurance (MN 86)",
      "A serial killer is converted by the Buddha, becomes an arahant, and is attacked by a crowd; the Buddha tells him to bear it, since it is the fruit of past action.",
      """Angulimala killed many people and wore their fingers as a garland. After the Buddha's teaching he became a monk and, in time, an arahant.
      While collecting alms, he was hit by clods and sticks and returned with a broken head. The Buddha told him to endure: he was undergoing in
      this life what would otherwise have cost him many years in hell. The story is also told to show that deeply harmful people can
      transform (and that conduct afterwards counts), and that even liberation does not erase every past consequence, though it changes how it
      is experienced. It has been used in prison chaplaincy and restorative-justice discussions.""",
      traditions=(EB, T), tags=("story", "redemption", "angulimala", "mn 86"),
      aliases=("angulimala", "angulimāla", "garland of fingers"),
      related=("buddhist_arahant_end_of_kamma", "salt_crystal_simile", "four_opponent_powers"),
      sources=("mn_86",), confidence="textual"),

    E("merit_making_dana", "practice", "Merit-making (punna): dana, sila, bhavana",
      "In lived Theravada, karma is tended by generosity (dana), ethics (sila) and meditation (bhavana); giving to monks and temples is the central practice in Thailand, Burma and Sri Lanka.",
      """The Itivuttaka lists three bases of meritorious action: giving, virtue and mental development; commentaries add more (reverence, service,
      sharing and rejoicing in merit, teaching, listening to the Dhamma, straightening one's views). Ethnographers (Keyes and others) show merit-making
      is the main way ordinary Theravada Buddhists address karma: feeding monks, supporting temples, festivals (e.g., Kathina), ordination of sons,
      and chanting. Intellectuals sometimes criticise this as 'karmic accounting', while defenders say the practice trains non-attachment and
      builds community. The same acts of merit are dedicated to the dead.""",
      traditions=(T,), tags=("merit", "dana", "thailand", "practice", "ethnography"),
      aliases=("punna", "puñña", "tham bun", "merit making", "dana", "kathina"),
      related=("merit_transfer", "kamma_classification_theravada", "buddhist_karma_intention"),
      sources=("itivuttaka", "keyes1983", "harvey2000"), confidence="tradition_internal"),

    E("merit_transfer", "practice", "Merit transfer (pattidana / parinamana)",
      "Dedicating the merit of good deeds to others, especially the dead; found in Theravada (Petavatthu), Mahayana (parinamana) and Chinese Ghost Festival practice.",
      """In the Tirokudda Kanda the Buddha explains that offerings made by relatives reach hungry ghosts who rejoice in them. In Theravada
      the transfer works through the recipient's rejoicing (anumodana). Mahayana develops 'dedication' (parinamana): practitioners dedicate
      merit to the enlightenment of all beings, and Chinese Buddhism's Yulan/Ullambana festival and Japan's Obon work with ghost offerings.
      Doctrinal puzzle: if kamma is individual intention, how can merit move? Standard answers: the dedication shapes the donor's intention and
      the recipient's own rejoicing is what benefits. Doniger and others note that merit transfer predates Buddhism in Vedic ancestor rites.""",
      traditions=(T, "mahayana", "vajrayana"), tags=("merit", "dedication", "ancestors", "ghost festival"),
      aliases=("pattidana", "parinamana", "dedicating merit", "anumodana", "ullambana", "yulan", "obon", "ghost festival"),
      related=("merit_making_dana", "shraddha_pinda_dana", "preta_hungry_ghost_realm"),
      sources=("tirokudda", "doniger1980", "gethin1998"), confidence="tradition_internal"),

    E("four_opponent_powers", "practice", "The four opponent powers: purifying negative karma (Tibetan Buddhism)",
      "Power of the support (refuge and bodhicitta), regret, resolve not to repeat, and the remedy (Vajrasattva, prostrations, mantra, good deeds).",
      """In Tibetan Buddhism, past negative karma is not fixed: it can be weakened by a complete 'confession' practice with four elements.
      (1) The support: taking refuge and generating the altruistic aim, so that the repair is directed to something. (2) Regret: honest
      remorse, without despair. (3) Resolve: commitment not to repeat, at least for a defined time. (4) The remedy: an antidote practice
      such as Vajrasattva mantra with visualisation, prostration, recitation, or merit-making. The scheme is the Tibetan counterpart to Hindu
      prayashchitta and Jain pratikramana, and it is the practical corollary to the doctrine that results can be modified (AN 3.99). Shame
      and fear are deliberately not the aim; the guideline is that guilt with no repair doesn't purify.""",
      traditions=("vajrayana",), tags=("purification", "vajrasattva", "confession", "regret"),
      aliases=("four powers", "vajrasattva", "purification practice", "confession", "four antidotes"),
      related=("prayashchitta_expiation", "jain_pratikramana", "salt_crystal_simile", "lamrim_karma_four_principles"),
      sources=("lamrim", "dalai_lama2002"), confidence="tradition_internal"),

    E("lamrim_karma_four_principles", "concept", "The four principles of karma in the Lamrim",
      "Karma is definite (good brings happiness, bad suffering); it grows (small causes, large results); you don't meet a result you haven't made; and what is made is not lost.",
      """Tsongkhapa's Lamrim Chenmo, summarising Indian sources, teaches four principles. Definiteness: virtuous action gives happiness, nonvirtuous
      suffering. Expansion: even a small cause can yield a large effect. No unmade results: one will not experience what one has not done. Not
      lost: a cause is not wasted even after many aeons unless counteracted by purification or by realising emptiness. It also classifies actions
      by weight (intention, object, motivation, completeness) and gives ten nonvirtues with their ripening, 'result like the cause' and
      'environmental' results. Karma teaching in this system is the foundation of the three levels of motivation along the path.""",
      traditions=("vajrayana", "mahayana"), tags=("lamrim", "tsongkhapa", "four principles", "gelug"),
      aliases=("lam rim", "lamrim", "tsongkhapa", "four laws of karma", "karma is definite", "karma increases"),
      related=("four_opponent_powers", "ten_courses_of_action", "karma_madhyamaka", "shared_collective_karma"),
      sources=("lamrim", "dalai_lama2002"), confidence="textual"),

    E("tulku_system", "concept", "Tulkus: recognised reincarnations in Tibetan Buddhism",
      "A tradition (from the 13th century) that high lamas deliberately return and are identified as children by signs, oracles and tests; the Dalai Lama and Karmapa lines are the best known.",
      """The first recognised tulku line is usually said to be the Karmapas, from the 13th century. The Dalai Lama lineage counts Gendun Drup
      (1391-1474) as the first. Recognition uses prophecy letters, oracle and dream signs, the visions at Lhamo Lhatso for Dalai Lamas, and tests where
      the child identifies the predecessor's possessions. The 14th Dalai Lama (born 1935) was identified as a child. In 1995 the Dalai Lama
      named a Panchen Lama who disappeared from public life, and Beijing installed another by golden-urn lot. On 2 July 2025 the Dalai Lama
      stated that the institution will continue and that the Gaden Phodrang Trust has sole authority to recognise his reincarnation; the
      Chinese government replied that it must be approved by Beijing and follow the Qing-era golden urn. The matter is a live political
      dispute, so it is described here as two stated positions, not as a settled fact.""",
      traditions=("vajrayana",), tags=("tulku", "dalai lama", "karmapa", "succession", "recognition"),
      aliases=("tulku", "trulku", "dalai lama reincarnation", "panchen lama", "golden urn", "gaden phodrang", "karmapa"),
      related=("six_bardos", "dalai_lama_science_and_rebirth", "stevenson_cases_overview"),
      sources=("dalai_lama_statement2025", "npr_dalai_lama2025", "cuevas2003"), confidence="historical_fact"),

    E("pure_land_other_power", "concept", "Pure Land: rebirth by Amitabha's vow, not by tallying one's own deeds",
      "In Pure Land Buddhism (Shinran) liberation comes through the other-power of Amitabha; 'even the evil person is received', so karmic merit is not the ground of rebirth in the Pure Land.",
      """Chinese and Japanese Pure Land teach rebirth in Sukhavati by faith and recitation of Amitabha's name, relying on his vow rather than the
      worshipper's own merit. In Shinran's Tannisho the paradox is stated: if the good person is received, how much more the evil person who
      cannot rely on his own deeds. In Chinese Pure Land thought, one may be reborn there 'with karma still carried', and the Pure Land
      is a place where further practice is easy. This is a major variant on the main Buddhist narrative: grace-like structure inside a tradition
      with no creator.""",
      traditions=("mahayana",), tags=("pure land", "shinran", "grace", "amitabha"),
      aliases=("pure land", "jodo shinshu", "nembutsu", "tariki", "other power", "amitabha", "sukhavati"),
      related=("karma_and_grace_theistic", "karma_and_grace_sikh", "four_opponent_powers"),
      sources=("shinran", "gethin1998"), confidence="tradition_internal"),

    E("zen_fox_koan", "story", "Hyakujo and the fox (Mumonkan case 2)",
      "An old man was reborn as a fox for 500 lifetimes for saying that a great practitioner 'does not fall under cause and effect'; the master says 'does not obscure cause and effect' and the fox is freed.",
      """A monk answering a question about whether a person of great practice falls under causality said he does not, and for that answer was
      reborn as a fox for five hundred lives. Hyakujo (Baizhang) teaches him the corrected answer, 'does not obscure cause and effect', and the
      fox dies and is given a monk's funeral. The koan has been read as a lesson on karma: enlightenment is not an exemption from ethical
      causation. Dogen (Shinjin Inga) takes the story literally; modern Zen writers debate whether the fox is metaphor and how karma, rebirth
      and non-duality fit together.""",
      traditions=("mahayana",), tags=("zen", "koan", "fox", "causality", "wild fox"),
      aliases=("wild fox koan", "hyakujo", "baizhang", "mumonkan case 2", "not falling into causality"),
      related=("buddhist_arahant_end_of_kamma", "karma_madhyamaka", "secular_buddhist_karma"),
      sources=("mumonkan", "dogen_inga"), confidence="textual"),

    E("secular_buddhist_karma", "concept", "Secular and modernist Buddhist readings of karma",
      "Karma as ethical causation in this life (and as the shaping of character), with rebirth left aside or reinterpreted as continuation or moment-to-moment 'rebirth'.",
      """Modernists (Batchelor, Ambedkar's Navayana, some Zen and Insight teachers) retain karma as the way intentions shape character and
      society, but treat literal rebirth as unverified or non-essential. Thich Nhat Hanh speaks of continuation in many forms rather than a
      transmigrating self. The Dalai Lama says Buddhist claims may be revised if science refutes them while holding rebirth as a Buddhist
      position. Traditionalists reply that dropping rebirth removes the cosmological scale on which Buddhist ethics and motivation depend, and
      Ambedkar-based critics added that karma used to explain suffering justifies social oppression. The position is a modern
      interpretation, not what the early texts say.""",
      traditions=("modern_movements", "mahayana"), tags=("secular buddhism", "modernism", "ambedkar", "batchelor"),
      aliases=("secular buddhism", "navayana", "buddhist modernism", "karma without rebirth", "stephen batchelor"),
      related=("caste_and_karma_critique", "dalai_lama_science_and_rebirth", "karma_yoga_nishkama", "just_world_psychology"),
      sources=("batchelor1997", "ambedkar1957", "nhat_hanh2002", "dalai_lama2005"), confidence="modern_interpretation"),

    E("dalai_lama_science_and_rebirth", "concept", "The Dalai Lama on rebirth and science",
      "Holds rebirth as a Buddhist doctrine supported by reasoning and reports, accepts that science could overturn Buddhist claims, and has supported dialogue with researchers.",
      """In The Universe in a Single Atom (2005) the Dalai Lama says that if scientific analysis conclusively contradicts Buddhist claims, the
      claims must be revised. On rebirth he cites arguments from continuity of consciousness, children who recall earlier lives, and the
      experience of meditators, and has encouraged study of the first. He does not treat the Tibetan system's details (e.g., recognition
      by oracle) as testable by science. This stance is why Mind & Life dialogues are widely cited and also why critics say the empirical
      question remains open.""",
      traditions=("vajrayana", "modern_movements"), tags=("science", "dialogue", "dalai lama", "mind and life"),
      aliases=("dalai lama science", "mind and life", "universe in a single atom"),
      related=("tulku_system", "secular_buddhist_karma", "stevenson_cases_overview"),
      sources=("dalai_lama2005", "dalai_lama2002"), confidence="modern_interpretation"),

    E("shared_collective_karma", "concept", "Shared (collective) karma: worlds as common results",
      "Abhidharma and Tibetan teaching: beings with similar karma experience a shared environment; the world itself is the result of common (shared) karma.",
      """Sarvastivada Abhidharma distinguishes personal karma (asadharana) and shared karma (sadharana). A shared deed (e.g., a society's
      practices) yields a shared environment, whereas personal karma yields individual experience. Tibetan teachers use the
      idea to explain why one's world has a common character, and modern writers extend it to ethics of climate and society. As a
      doctrine it is scholastic and not found in the earliest suttas; as an idea it opens an answer to 'is every misfortune due to the
      victim's own karma?', which the answer is no: a person is also affected by collective conditions.""",
      traditions=("vajrayana", "mahayana", T), tags=("collective", "environment", "society", "abhidharma"),
      aliases=("common karma", "sadharana karma", "collective karma", "shared karma", "environmental karma"),
      related=("lamrim_karma_four_principles", "kamma_not_determinism", "caste_and_karma_critique"),
      sources=("akb", "lamrim"), confidence="tradition_internal"),

    E("jataka_past_lives", "text", "Jataka tales: the Buddha's former births",
      "About 547 stories (Pali collection) of the Bodhisatta's earlier lives as animal, human and god, illustrating virtues and the working of kamma.",
      """The Jatakas are birth-stories used for teaching and ritual art across the Buddhist world. In them the Bodhisatta practises generosity (as the
      hare who offers himself, or Prince Vessantara), patience, truth-telling and others; other characters (including Devadatta and Ananda)
      recur, showing relationship across lives. The prose commentary frames each story with a present-day incident. Scholars consider the stories
      largely folk material adopted by the tradition. They provide the dominant popular picture of rebirth in Theravada countries, and the
      Vessantara Jataka is read at festivals.""",
      traditions=(T, "mahayana"), tags=("jataka", "stories", "bodhisatta", "past lives"),
      aliases=("jatakas", "jataka tales", "vessantara", "buddha's past lives", "bodhisattva stories"),
      related=("merit_making_dana", "buddhist_karma_intention"), sources=("jataka", "gethin1998"), confidence="textual"),
]
