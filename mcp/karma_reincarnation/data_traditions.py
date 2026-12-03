"""Tradition profiles. TRADITIONS is the id registry used by every other module; each also has a kind='tradition' entry
(same id) so it is searchable. Keep each profile to what the tradition itself teaches about karma and rebirth."""

from kb_engine import E

TRADITIONS = {
    "vedic": {"name": "Vedic and Upanishadic religion", "region": "North India", "era": "c. 1500-500 BCE",
              "summary": "Ritual religion of the Vedas that gives way, in the Upanishads, to the doctrines of karma, rebirth and liberation (moksha)."},
    "dharmashastra_puranic": {"name": "Smarta / Puranic Hinduism (Dharmashastra, Epics, Puranas)", "region": "India", "era": "c. 200 BCE onward",
              "summary": "Mainstream popular Hinduism: karma tied to dharma (caste and stage-of-life duties), heavens and hells, funeral and ancestor rites."},
    "advaita": {"name": "Advaita Vedanta", "region": "India", "era": "Shankara 8th c. CE onward",
              "summary": "Non-dual Vedanta: karma and rebirth belong to the empirical self; knowledge of the identity of atman and Brahman ends them."},
    "vishishtadvaita": {"name": "Vishishtadvaita Vedanta and Sri Vaishnava bhakti", "region": "South India", "era": "Ramanuja 11th-12th c.",
              "summary": "Qualified non-dualism: karma binds the soul, God (Narayana) administers the fruits, and surrender (prapatti) in devotion frees the soul."},
    "dvaita": {"name": "Dvaita Vedanta (Madhva)", "region": "Karnataka", "era": "13th c. onward",
              "summary": "Dualism: souls are eternally distinct from God and from each other, ranked by innate nature; karma works within that ranking."},
    "samkhya_yoga": {"name": "Samkhya and Classical Yoga", "region": "India", "era": "c. 400 BCE-500 CE",
              "summary": "Dualist analysis of purusha and prakriti; karma is stored as impressions in the mind and removed by discriminative knowledge."},
    "nyaya_vaisheshika": {"name": "Nyaya-Vaisheshika", "region": "India", "era": "c. 200 BCE onward",
              "summary": "Realist logic and atomism; moral merit and demerit (adrishta) are qualities of the self and are argued for rationally; God administers."},
    "mimamsa": {"name": "Purva Mimamsa", "region": "India", "era": "c. 300 BCE onward",
              "summary": "Ritual exegesis: action produces an unseen potency (apurva) that yields results; no creator god is needed."},
    "buddhism_early": {"name": "Early Buddhism (Pali discourses)", "region": "Ganges plain", "era": "5th c. BCE onward",
              "summary": "Karma is intentional action; rebirth without a permanent self, driven by craving and ignorance; ended by the Noble Eightfold Path."},
    "theravada": {"name": "Theravada Buddhism", "region": "Sri Lanka, Burma, Thailand, Laos, Cambodia", "era": "3rd c. BCE onward",
              "summary": "School of the elders: Pali canon plus Abhidhamma and commentaries; detailed classification of kamma and the 31 planes of existence."},
    "mahayana": {"name": "Mahayana Buddhism (incl. Madhyamaka, Yogacara, Zen, Pure Land)", "region": "India, Central and East Asia", "era": "c. 1st c. BCE onward",
              "summary": "Adds emptiness, the storehouse consciousness, the bodhisattva path and merit transfer; some schools relocate liberation from karma to grace or insight."},
    "vajrayana": {"name": "Vajrayana / Tibetan Buddhism", "region": "Tibet, Himalaya, Mongolia", "era": "7th c. onward",
              "summary": "Tantric Buddhism with the six bardos, powa, purification practices and the tulku (recognised rebirth) system."},
    "jainism": {"name": "Jainism (Digambara and Svetambara)", "region": "India", "era": "Mahavira 6th-5th c. BCE; Parshva earlier",
              "summary": "Karma is subtle matter that sticks to the soul (jiva); eight types, 148 sub-types; liberation by stopping influx and shedding what is bound."},
    "sikhism": {"name": "Sikhism", "region": "Punjab", "era": "Guru Nanak 1469-1539 onward",
              "summary": "Karma operates within God's order (hukam) but can be overridden by grace (nadar); liberation while living (jivanmukti) is the aim."},
    "ajivika_materialist": {"name": "Ajivika, Carvaka and other shramana rivals", "region": "Ganges plain", "era": "6th c. BCE onward",
              "summary": "Contemporary rival views: fate (niyati) with rebirth (Ajivika), or no afterlife at all (Carvaka/Lokayata); known mainly through opponents' reports."},
    "greek": {"name": "Greek metempsychosis (Pythagorean, Orphic, Platonic, Neoplatonic)", "region": "Greek world", "era": "6th c. BCE-5th c. CE",
              "summary": "Souls are punished and purified by successive embodiment; in Plato the soul chooses its next life by character."},
    "judaism_kabbalah": {"name": "Jewish thought and Kabbalah (gilgul)", "region": "Jewish diaspora, Safed", "era": "12th c. onward",
              "summary": "Rejected by most medieval philosophers but central to Kabbalah and Hasidism: souls return to complete commandments and repair sins."},
    "christianity": {"name": "Christianity (including Origen and the Cathars)", "region": "Mediterranean, Europe", "era": "1st c. onward",
              "summary": "Mainstream Christianity teaches one life then resurrection and judgment; pre-existence (Origen) and rebirth-like ideas appear at the margins."},
    "heterodox_middle_east": {"name": "Druze, Alawite, Yarsan and related Middle Eastern traditions (taqammus, tanasukh)", "region": "Levant, Iran, Iraq, Kurdistan", "era": "10th c. onward",
              "summary": "Ghulat and syncretic communities that hold transmigration of souls, against the position of mainstream Sunni and Shia Islam."},
    "indigenous": {"name": "Indigenous and traditional rebirth beliefs (Celtic, West African, Arctic)", "region": "Europe, Africa, North America", "era": "ancient onward",
              "summary": "Rebirth within the lineage or family, often without a moral-causal karma system; documented ethnographically."},
    "modern_esoteric": {"name": "Theosophy, Spiritism, Anthroposophy and the New Age", "region": "Europe, Americas, India, Brazil", "era": "19th c. onward",
              "summary": "Western adoptions of karma and reincarnation as progressive spiritual evolution, with past-life regression and 'life between lives' therapy."},
    "modern_movements": {"name": "Modern reformers and secular reinterpretations", "region": "Global", "era": "19th c. onward",
              "summary": "Vivekananda, Aurobindo, Ambedkar, secular Buddhism: karma recast as ethics, psychology or social responsibility; rebirth reinterpreted or set aside."},
    "science_secular": {"name": "Scientific, philosophical and sceptical study", "region": "Global", "era": "20th c. onward",
              "summary": "Empirical research on children's past-life reports, critiques of it, personal-identity philosophy, and psychology of karma beliefs."},
}


def _t(tid, title, summary, body, tags=(), aliases=(), related=(), sources=(), conf="scholarly_consensus"):
    return E(tid, "tradition", title, summary, body, traditions=(tid,), tags=tags, aliases=aliases, related=related, sources=sources, confidence=conf)


ENTRIES = [
    _t("vedic", "Vedic and Upanishadic religion",
       TRADITIONS["vedic"]["summary"],
       """The oldest Vedic hymns (Rigveda) picture ancestors in a heaven of the fathers and know two paths, of the gods (devayana) and of the
       fathers (pitryana), but no clear doctrine of rebirth. The Brahmanas worry about 'repeated death' (punarmrityu): even heaven ends, and one
       dies again. The earliest Upanishads (Brihadaranyaka, Chandogya) first state that one's future birth follows one's actions and desire, and
       that knowledge of the self frees one from the cycle. Scholars disagree on where the idea came from: P. V. Kane and Doniger read it as an
       internal Vedic development from re-death, merit transfer and ancestor rites; Bronkhorst argues it came from the non-Vedic culture of
       eastern India ('Greater Magadha') shared with Buddhists and Jains.""",
       tags=("origins", "upanishads", "history"),
       related=("origin_of_karma_doctrine", "five_fires_two_paths", "yajnavalkya_artabhaga"),
       sources=("bau", "chu", "kane_dharmashastra", "bronkhorst2011", "britannica_upanishads")),
    _t("dharmashastra_puranic", "Smarta / Puranic Hinduism: dharma, karma and the afterlife",
       TRADITIONS["dharmashastra_puranic"]["summary"],
       """In the Dharmashastras (Manusmriti ch. 12), Epics and Puranas, karma is folded into dharma: duties by varna and ashrama, with fruits in
       this life, in heavens and hells, and in the next birth. Manu ties births to the three gunas (sattva toward gods and sages, rajas toward
       humans, tamas toward animals) and to the three doors of action (mind, speech, body). The Puranas elaborate many hells (28 in the Bhagavata
       Purana) and the post-death journey, while the Garuda Purana is read at funerals. Expiations (prayashchitta), gifts, pilgrimage and
       ancestor rites (shraddha, pinda-dana) are the practical technology for managing karma. Karma here is also the most socially significant
       version, because it was used to explain birth status, which is the source of the modern caste critique.""",
       tags=("dharma", "hells", "funeral", "caste"),
       related=("karma_manu_three_doors", "garuda_purana_afterlife", "shraddha_pinda_dana", "prayashchitta_expiation", "caste_and_karma_critique"),
       sources=("manu", "bhagavata", "garuda", "yajnavalkya_smriti")),
    _t("advaita", "Advaita Vedanta",
       TRADITIONS["advaita"]["summary"],
       """For Shankara and his school the atman is identical with Brahman, unchanging and not an agent, so karma and rebirth belong to the
       apparent individual (jiva) under ignorance (avidya). Karma is a real feature of empirical life but does not touch the Self. Liberation is
       by knowledge (jnana), not by action; action can purify the mind but cannot produce moksha. The jivanmukta (one liberated while living)
       keeps living only because prarabdha karma (already started) must run out, 'like an arrow already released' or a potter's wheel that keeps
       turning; sanchita (stored) karma is burnt by knowledge and new agami karma does not accrue to one who knows he is not the doer.
       Ishvara is the dispenser of results, acting according to the karma itself.""",
       tags=("vedanta", "jnana", "jivanmukti", "prarabdha"),
       related=("karma_three_kinds_hindu", "jivanmukti", "moksha_in_hindu_schools", "karma_yoga_nishkama"),
       sources=("shankara_bs", "panchadashi", "hiriyanna1932")),
    _t("vishishtadvaita", "Vishishtadvaita and Sri Vaishnava bhakti",
       TRADITIONS["vishishtadvaita"]["summary"],
       """Ramanuja holds that souls and matter are real and form the body of God. Karma binds the soul in samsara, but God's mercy is the means
       of release: after bhakti becomes prapatti (self-surrender), God removes accumulated karma. The Tamil Sri Vaishnava split between the
       'monkey' school (Vadakalai, cooperation: the soul holds on like a young monkey clinging to its mother) and the 'cat' school (Tenkalai,
       the soul is carried like a kitten) is a famous debate on how much human effort counts. The Gita's 'abandon all dharmas and take refuge in
       Me' (18.66) is the charter verse for the idea that grace can override karmic accounts.""",
       tags=("bhakti", "grace", "prapatti"),
       related=("karma_and_grace_theistic", "karma_yoga_nishkama", "moksha_in_hindu_schools"),
       sources=("ramanuja", "gita", "hiriyanna1932")),
    _t("dvaita", "Dvaita Vedanta (Madhva)",
       TRADITIONS["dvaita"]["summary"],
       """Madhva teaches five eternal differences (God-soul, soul-soul, God-matter, soul-matter, matter-matter) and a graded hierarchy of souls by
       inherent nature (svarupa). Souls fall into three classes: those fit for liberation (mukti-yogya), those fated to cycle indefinitely
       (nitya-samsarin) and those fit for eternal darkness (tamo-yogya). This is a minority position within Hinduism, because it makes some
       souls' destinies fixed by nature; karma and grace operate within the ranking. It is a famous test case for the objection that a karma
       system with innate inequalities is hard to reconcile with a just God.""",
       tags=("vedanta", "hierarchy"),
       related=("moksha_in_hindu_schools", "problem_of_evil_and_karma"),
       sources=("madhva", "hiriyanna1932"), conf="tradition_internal"),
    _t("samkhya_yoga", "Samkhya and Classical Yoga",
       TRADITIONS["samkhya_yoga"]["summary"],
       """Samkhya counts two ultimates: purusha (conscious witness, many) and prakriti (matter, including mind). Dharma and adharma are
       dispositions of buddhi, the intellect; a 'subtle body' (linga) carrying them transmigrates until discrimination (viveka-khyati) dissolves
       the confusion between purusha and prakriti. In Patanjali's Yoga, karma is stored in the 'karmashaya' (store of karma) rooted in the five
       afflictions (kleshas: ignorance, ego, attachment, aversion, clinging to life) and ripens in three ways: birth, lifespan and experience of
       pleasure or pain (YS 2.12-13). A yogi's karma is 'neither white nor black' (4.7) because action no longer leaves seeds.""",
       tags=("yoga", "klesha", "samskara", "karmashaya"),
       related=("yoga_karmashaya_three_fruits", "yoga_kleshas", "samskara_vasana"),
       sources=("yogasutra", "yoga_sutra_bhasya", "sankhyakarika")),
    _t("nyaya_vaisheshika", "Nyaya-Vaisheshika",
       TRADITIONS["nyaya_vaisheshika"]["summary"],
       """These realist schools argue for rebirth with arguments: a newborn already shows desire (to suckle) and fear, which they treat as evidence
       of memory-traces from earlier life; unequal fortune at birth would be unjust unless explained by prior action. Merit and demerit are
       qualities (guna) of the self called adrishta ('the unseen'), and God, the eternal agent, administers their results in accordance with the
       acts. Later Naiyayikas (Udayana) wrote proofs of God's existence that include the need for someone to coordinate adrishta with
       the world's events. Liberation is the absolute cessation of pain, reached by right knowledge.""",
       tags=("adrishta", "arguments for rebirth", "God"),
       related=("adrishta_apurva", "arguments_for_rebirth_classical"),
       sources=("nyaya_sutra", "hiriyanna1932", "potter_encyclopedia")),
    _t("mimamsa", "Purva Mimamsa",
       TRADITIONS["mimamsa"]["summary"],
       """Mimamsa treats the Veda's injunctions as the source of dharma. Ritual action leaves an invisible potency, apurva, that ripens later as
       heaven or other results; this is why a sacrifice that is over can still give a fruit. Classical Mimamsa (Jaimini, Shabara, Kumarila,
       Prabhakara) needs no creator god; Jaimini explicitly argues against a God who gives the fruits (Brahma Sutra 3.2.38-41 reports the
       debate), because the action itself is sufficient. Mimamsa thereby supplies Indian thought with a 'law of action' model of karma, a
       mechanism without a judge.""",
       tags=("apurva", "ritual", "no creator"),
       related=("adrishta_apurva",),
       sources=("mimamsa_sutra", "brahmasutra", "hiriyanna1932")),
    _t("buddhism_early", "Early Buddhism (Pali discourses)",
       TRADITIONS["buddhism_early"]["summary"],
       """The discourses define kamma as intention (cetana) expressed through body, speech and mind (AN 6.63). Results (vipaka) ripen in this
       life, the next, or later; they depend on context (the salt-crystal simile, AN 3.99); and the Buddha rejects both determinism (Sivaka
       Sutta: past kamma is only one of eight causes of experience) and pure present-life accident. Rebirth is driven by craving and ignorance
       through the twelve links of dependent origination, and there is no permanent self that transmigrates (MN 38 corrects the idea that the
       same consciousness runs on). The path ends the process rather than merely improving one's destination: when craving ceases, kamma
       producing rebirth ceases. Detailed outcome-lists (MN 135, 136) are given as typical tendencies, not an exact ledger, and the full
       workings of kamma are declared an unconjecturable (AN 4.77).""",
       tags=("cetana", "intention", "dependent origination", "anatta"),
       related=("buddhist_karma_intention", "dependent_origination", "anatta_and_rebirth", "kamma_not_determinism", "culakammavibhanga_results"),
       sources=("an_6_63", "an_3_99", "sn_36_21", "mn_38", "mn_135", "mn_136", "an_4_77", "gombrich1996")),
    _t("theravada", "Theravada Buddhism",
       TRADITIONS["theravada"]["summary"],
       """Theravada preserves the Pali canon and adds the Abhidhamma and commentaries (Buddhaghosa's Visuddhimagga). Its scholastic system
       classifies kamma by function, weight, timing and realm; locates rebirth in 31 planes; explains continuity with 'rebirth-linking
       consciousness' (patisandhi-vinnana) and the life-continuum (bhavanga); and teaches that rebirth follows death immediately, without an
       intermediate state (a point on which it differs from Sarvastivada and Tibetan Buddhism). Lived Theravada centres on merit-making (dana,
       sila, bhavana) and transferring merit to the dead, so karma is both doctrine and a ritual economy.""",
       tags=("abhidhamma", "merit", "31 planes", "rebirth-linking consciousness"),
       related=("kamma_classification_theravada", "thirty_one_planes", "merit_making_dana", "merit_transfer"),
       sources=("visuddhimagga", "abhidhammattha", "gethin1998", "keyes1983")),
    _t("mahayana", "Mahayana Buddhism",
       TRADITIONS["mahayana"]["summary"],
       """Mahayana adds new tools to the karma doctrine. Madhyamaka (Nagarjuna) says actions and results exist conventionally but not inherently,
       and explains karmic continuity through the conventional 'unperishing' of the deed. Yogacara posits the storehouse consciousness
       (alaya-vijnana) holding karmic seeds. The bodhisattva ideal makes merit transferable (parinamana) and compassion central. Pure Land
       (Shinran) holds that rebirth in Amitabha's land comes by his vow, not by tally of one's own deeds. Zen's fox koan (Mumonkan case 2)
       debates 'not falling under cause and effect' versus 'not obscuring cause and effect'.""",
       tags=("emptiness", "alaya", "bodhisattva", "pure land", "zen"),
       related=("karma_madhyamaka", "alaya_vijnana_seeds", "merit_transfer", "pure_land_other_power", "zen_fox_koan"),
       sources=("mmk", "akb", "shinran", "mumonkan", "gethin1998")),
    _t("vajrayana", "Vajrayana / Tibetan Buddhism",
       TRADITIONS["vajrayana"]["summary"],
       """Tibetan Buddhism teaches the Gelug-style lam-rim account of karma (four principles: definiteness, increase, no result without a cause,
       what is done is not lost), purification by the four opponent powers (Vajrasattva practice), the six bardos, 49 days between death and
       rebirth, powa (transference of consciousness) and the recognition of tulkus. The Bardo Thodol, a 14th-century terma 'treasure' ascribed to
       Padmasambhava and revealed by Karma Lingpa, is a manual read to the dying and dead.""",
       tags=("bardo", "tulku", "powa", "lamrim"),
       related=("six_bardos", "bardo_thodol_text", "tulku_system", "four_opponent_powers", "lamrim_karma_four_principles"),
       sources=("lamrim", "bardo", "cuevas2003", "dalai_lama2002")),
    _t("jainism", "Jainism",
       TRADITIONS["jainism"]["summary"],
       """Jainism has the most literal karma doctrine: karma is fine matter (pudgala) that flows to (asrava) and binds (bandha) to the soul
       because of passions (kashayas: anger, pride, deceit, greed) and activity of body, speech and mind. It is classified into eight types
       with 148 sub-classes (Tattvartha Sutra; Digambara count; Svetambara counts differ: 158) and four aspects of every bond (nature, duration,
       intensity, quantity). The soul is eternal and the doer of its own states; there is no creator who gives results. Liberation (moksha) comes
       by stopping influx (samvara) and shedding bound karma (nirjara) through restraint, austerity and right knowledge, climbing 14 stages
       (gunasthanas). Jain karma doctrine is also the target of Buddhist criticism (Devadaha Sutta).""",
       tags=("pudgala", "bandha", "ahimsa", "gunasthana"),
       related=("jain_eight_karmas", "jain_asrava_bandha", "jain_gunasthanas", "jain_karma_vs_buddhist_karma", "jain_leshya"),
       sources=("tattvartha", "gommatasara", "karmagrantha", "jaini1979", "dundas2002", "mn_101")),
    _t("sikhism", "Sikhism",
       TRADITIONS["sikhism"]["summary"],
       """Guru Nanak and his successors accept karma and rebirth as the human condition ('the body is the field of karma') but put the law of
       karma under God's will (hukam) and mercy (nadar). Birth is by karma, liberation by grace: self-centred ego (haumai) is the real
       obstacle and is overcome by remembrance of the Name (nam simran), honest work, sharing and service. Mukti is attained in life as
       jivanmukti. A modern minority reads the Guru Granth Sahib as rejecting literal rebirth and treating it as metaphor; the majority
       tradition and the Encyclopaedia of Sikhism accept transmigration through 8.4 million forms of life as an image of the long cycle.""",
       tags=("hukam", "nadar", "haumai", "jivanmukti"),
       related=("karma_and_grace_sikh", "sikh_rebirth_debate"),
       sources=("ggs", "eos"), conf="scholarly_consensus"),
    _t("ajivika_materialist", "Ajivika, Carvaka and other shramana rivals",
       TRADITIONS["ajivika_materialist"]["summary"],
       """In the Buddha's time several schools offered opposing views. The Ajivikas (Makkhali Gosala) taught strict fate (niyati) and a fixed
       number of rebirths through which all beings must pass, regardless of conduct. Ajita Kesakambali taught that beings are only the four
       elements and are annihilated at death. Pakudha Kaccayana and Purana Kassapa held other views against moral causation. The Buddha's and
       Mahavira's insistence on karma as moral causation was a position against these. Our knowledge is second-hand from Buddhist and Jain texts,
       so details are uncertain.""",
       tags=("niyati", "carvaka", "fatalism", "materialism"),
       related=("ajivika_niyati", "carvaka_denial"),
       sources=("ajivika_sources", "gombrich1996"), conf="disputed"),
    _t("greek", "Greek metempsychosis",
       TRADITIONS["greek"]["summary"],
       """Metempsychosis appears in Pythagoras (6th c. BCE), Pindar, Empedocles and the Orphic tradition, and in Plato's Phaedo, Republic
       (Myth of Er), Phaedrus and Timaeus. In Plato souls are judged, spend time out of the body, then choose new lives, some animal, and the
       philosopher's soul may escape the cycle. Plato says the souls drink from Lethe so they do not remember. The Neoplatonists (Plotinus)
       developed the descent-and-return scheme; Porphyry and Iamblichus rejected rebirth into animals. Pythagoras left nothing in writing and
       the earliest evidence is thin, so what he held is a scholarly puzzle (Stanford Encyclopedia: later accounts are hagiographic).""",
       tags=("pythagoras", "plato", "orphism", "myth of er"),
       related=("plato_myth_of_er", "pythagoras_metempsychosis", "greek_vs_indian_rebirth"),
       sources=("plato_phaedo", "plato_republic", "empedocles", "burkert1972", "sep_pythagoras")),
    _t("judaism_kabbalah", "Jewish thought and Kabbalah (gilgul)",
       TRADITIONS["judaism_kabbalah"]["summary"],
       """Reincarnation (gilgul) is not found in the Hebrew Bible or the Talmud's mainstream; Saadia Gaon (933) argued against it, and
       Maimonides, Crescas and Albo are usually read as rejecting it. It is taken for granted in the earliest Kabbalah (Sefer ha-Bahir, 12th c.) and
       becomes systematic in Safed with Isaac Luria and Hayyim Vital (Sha'ar ha-Gilgulim): souls return to fix sins, fulfil missing commandments,
       and complete their 'root'. Related ideas include ibbur (a soul joining another temporarily) and dybbuk (possession). Gilgul became
       standard in Hasidism, though it is not an obligatory dogma of Judaism.""",
       tags=("gilgul", "ibbur", "luria", "safed"),
       related=("gilgul_lurianic", "gilgul_jewish_debate"),
       sources=("bahir_zohar", "shaar_gilgulim", "saadia", "je_transmigration", "ej_gilgul", "scholem1974")),
    _t("christianity", "Christianity and rebirth",
       TRADITIONS["christianity"]["summary"],
       """Mainstream Christianity holds a single earthly life followed by judgment and resurrection (Hebrews 9:27). Origen taught the
       pre-existence of souls but rejected transmigration into bodies. Pre-existence was condemned in sixth-century Constantinople (the 543
       synod, ratified with disputed details at the Fifth Ecumenical Council in 553), though the council did not address reincarnation as such.
       The claim that the Church 'removed reincarnation from the Bible in 553' has no historical basis. The medieval Cathars/Bogomils are
       commonly reported to have taught transmigration. Modern Christian reincarnationism (e.g., among Anthroposophists) is a minority
       position.""",
       tags=("origen", "553", "cathars", "resurrection"),
       related=("origen_preexistence", "myth_553_council", "christian_objections_to_reincarnation"),
       sources=("origen", "schlesinger2016")),
    _t("heterodox_middle_east", "Druze, Alawite, Yarsan and related traditions",
       TRADITIONS["heterodox_middle_east"]["summary"],
       """Mainstream Sunni and Shia Islam reject transmigration (tanasukh). Several syncretic communities hold it: the Druze (taqammus: souls
       reincarnate promptly into human bodies, and the number of souls is fixed), the Alawites/Nusayris, the Yarsan (Ahl-e Haqq) and, in Western
       summaries, the Yazidis. Details of each community's doctrine are often esoteric and differ between sources, so statements here are
       broad. Rumi's verses on 'dying as mineral, rising as plant' are widely read as evolution of the soul and are not accepted as
       reincarnation by most scholars of Sufism.""",
       tags=("druze", "taqammus", "tanasukh", "ghulat"),
       related=("druze_taqammus", "sufi_rumi_evolution"),
       sources=("obeyesekere2002",), conf="disputed"),
    _t("indigenous", "Indigenous and traditional rebirth beliefs",
       TRADITIONS["indigenous"]["summary"],
       """Rebirth appears in many non-Indian small-scale societies: ancestors returning into newborns in families of the same lineage (Akan, Yoruba
       'atunwa', Igbo), Arctic and Northwest Coast peoples (Inuit, Tlingit, Haida), and, according to Caesar, the Druids of Gaul. These systems are
       usually about lineage and identity, with little of the moral-causal logic of Indian karma. They matter for evidence debates, because the
       Tlingit, Igbo and Druze cases are those Stevenson drew on to argue that cases occur beyond Hindu-Buddhist settings.""",
       tags=("ancestors", "lineage", "tlingit", "yoruba", "igbo", "celtic"),
       related=("indigenous_lineage_rebirth", "caesar_druids_claim"),
       sources=("caesar_gallic", "obeyesekere2002", "tucker_stevenson_essay"), conf="disputed"),
    _t("modern_esoteric", "Theosophy, Spiritism, Anthroposophy and the New Age",
       TRADITIONS["modern_esoteric"]["summary"],
       """From the 19th century, Western occult movements adopted karma and reincarnation in a progressive form: souls advance over many lives
       toward perfection. Theosophy (Blavatsky, 1875 onward) mixed Hindu-Buddhist terms with Western esotericism; Kardec's Spiritism (1857) built a
       large following in Brazil; Steiner's Anthroposophy tied karma to destiny and spiritual science; 20th-century therapy and popular books
       (Weiss, Newton) added past-life regression. These forms differ from Asian doctrines: progress, individual continuity of personality, and
       positive purpose are stressed over escape from the cycle.""",
       tags=("theosophy", "spiritism", "anthroposophy", "new age", "regression"),
       related=("theosophy_karma_reincarnation", "spiritism_kardec", "past_life_regression_critique"),
       sources=("blavatsky", "kardec", "steiner", "newton1994", "weiss1988", "neufeldt1986"), conf="modern_interpretation"),
    _t("modern_movements", "Modern reformers and secular reinterpretations",
       TRADITIONS["modern_movements"]["summary"],
       """Neo-Vedanta (Vivekananda) recast karma-yoga as selfless service; Aurobindo read rebirth as the soul's evolution; Ambedkar rejected
       karma as an explanation of caste and social suffering and reconstructed Buddhism (Navayana); secular Buddhists (e.g., Stephen Batchelor)
       keep karma as ethical causation in this life while setting literal rebirth aside; Thich Nhat Hanh and the Dalai Lama stress continuation
       and, in the Dalai Lama's case, openness to revising Buddhist claims if science refutes them.""",
       tags=("neo-vedanta", "ambedkar", "secular buddhism", "navayana"),
       related=("karma_yoga_nishkama", "caste_and_karma_critique", "secular_buddhist_karma"),
       sources=("vivekananda_karma", "aurobindo_rebirth", "ambedkar1957", "neufeldt1986", "nhat_hanh2002"), conf="modern_interpretation"),
    _t("science_secular", "Scientific, philosophical and sceptical study",
       TRADITIONS["science_secular"]["summary"],
       """Research on children's past-life statements (Stevenson, Tucker, Haraldsson) is a small field on the edge of mainstream science,
       with strong methodological criticism (leading questions, cultural contamination, selection bias, lack of replication). Philosophers
       (Parfit, Hick, Edwards, Almeder, McTaggart) ask whether personal identity can survive without bodily or psychological continuity.
       Psychologists study just-world belief and immanent-justice reasoning. Hypnotic past-life regression is generally explained as
       imagination plus suggestion (Spanos). Surveys (Pew) show the beliefs are widespread and often more mixed than assumed.""",
       tags=("stevenson", "research", "skepticism", "survey"),
       related=("stevenson_cases_overview", "cases_critique_methodology", "pew_belief_surveys", "personal_identity_problem"),
       sources=("stevenson1975", "tucker2005", "edwards1996", "parfit1984", "spanos1991", "pew2025"), conf="empirical_claim"),
]
