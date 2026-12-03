"""Other traditions: shramana rivals, Greek, Jewish, Christian, Middle Eastern, indigenous, modern esoteric."""

from kb_engine import E

ENTRIES = [
    # ------------------------------------------------------------------ shramana rivals
    E("ajivika_niyati", "concept", "Ajivika fatalism: niyati and the fixed cycle",
      "Makkhali Gosala taught that all beings pass through a fixed number of births regardless of conduct; effort neither speeds nor delays release. Known only through Buddhist and Jain reports.",
      """Buddhist (Samannaphala Sutta) and Jain (Bhagavati) sources describe Gosala's teaching: beings are purified by a measureless cycle of
      rebirth (the Pali text mentions 8.4 million great aeons), fool and wise alike make an end of pain after running through it, and
      neither virtue nor austerity alters it. Niyati (fate) is the sole ruler. The Ajivikas survived as a sect for roughly two millennia
      (inscriptions to the 13th-14th centuries in South India), but none of their own texts survive. They are the main historical example of a
      rebirth-without-moral-causation doctrine, against which the Buddha and Mahavira defined their moral karma.""",
      traditions=("ajivika_materialist",), tags=("niyati", "fatalism", "gosala", "shramana"),
      aliases=("niyati", "makkhali gosala", "gosala", "ajivika", "ajivikas", "fatalism indian"),
      related=("kamma_not_determinism", "carvaka_denial", "origin_of_karma_doctrine"),
      sources=("ajivika_sources", "gombrich1996"), confidence="disputed"),

    E("carvaka_denial", "concept", "Carvaka / Lokayata and Ajita Kesakambali: no afterlife, no karmic fruit",
      "Materialist schools held that consciousness arises from the elements and ends at death, so there is neither rebirth nor moral retribution beyond this life.",
      """Ajita Kesakambali is reported as teaching that there is no fruit of good or bad deeds, no other world, and that fool and wise are
      alike annihilated at death. Later Carvaka/Lokayata (known from opponents' summaries, such as Madhava's Sarvadarshanasangraha) says perception is the only
      valid means of knowledge and consciousness emerges from the elements, like intoxicating power from fermenting ingredients. Their works
      are lost, so their position comes second-hand. They functioned as the standing objector against which other schools formulated arguments
      for rebirth.""",
      traditions=("ajivika_materialist",), tags=("materialism", "lokayata", "ajita", "annihilationism"),
      aliases=("carvaka", "lokayata", "charvaka", "ajita kesakambali", "annihilationism", "materialism indian"),
      related=("arguments_for_rebirth_classical", "ajivika_niyati"),
      sources=("ajivika_sources", "hiriyanna1932"), confidence="disputed"),

    # ------------------------------------------------------------------ Greek
    E("pythagoras_metempsychosis", "concept", "Pythagoras and metempsychosis",
      "Pythagoras is the first Greek thinker credited with teaching transmigration; he wrote nothing and our evidence is fragmentary: a story that he recognised a friend's soul in a beaten dog and later claims about his own past lives.",
      """Early evidence (Xenophanes, c. 500 BCE) reports that Pythagoras told someone to stop beating a puppy because he recognised the voice of a
      friend. Later tradition (Heraclides Ponticus, as reported by Diogenes Laertius) says he remembered being Euphorbus at Troy. Pythagoreans
      held that the soul keeps its identity through bodies and were noted for vegetarian-like restrictions, which is usually linked to the idea that
      animals may house souls. The Stanford Encyclopedia stresses that early evidence is meagre and heavily overlaid by later hagiography. Walter
      Burkert argued that Pythagoras may have introduced metempsychosis to Orphism rather than the other way around.""",
      traditions=("greek",), tags=("pythagoras", "metempsychosis", "vegetarianism", "history"),
      aliases=("pythagoras", "pythagorean", "euphorbus", "xenophanes dog"),
      related=("orphic_tradition", "plato_myth_of_er", "greek_vs_indian_rebirth"),
      sources=("sep_pythagoras", "burkert1972", "long1948", "empedocles"), confidence="disputed"),

    E("orphic_tradition", "concept", "Orphism and the wheel of births",
      "Orphic circles (and the gold tablets of South Italy) present the soul as divine, trapped in the body and required to be purified through a cycle of births; how organised or unified 'Orphism' was is debated.",
      """Pindar's second Olympian ode speaks of souls passing three times through lives of justice and reaching the Isles of the Blessed.
      The Orphic gold tablets, buried with the dead, give instructions for the underworld journey and claim divine ancestry. Later Greek writers
      link Orpheus with a doctrine of soul-body punishment and the 'wheel of birth'. Modern scholarship (Burkert, Edmonds and others) warns that the
      earlier picture of a single Orphic church is overdrawn and that the evidence is a patchwork of texts.""",
      traditions=("greek",), tags=("orphism", "pindar", "gold tablets", "purification"),
      aliases=("orphic", "orpheus", "orphism", "gold tablets", "wheel of birth", "pindar olympian 2"),
      related=("pythagoras_metempsychosis", "plato_myth_of_er"),
      sources=("burkert1972", "long1948"), confidence="disputed"),

    E("plato_myth_of_er", "text", "Plato's Myth of Er (Republic 10): souls choose their next lives",
      "Er returns from death to report that souls are judged, spend time in reward or punishment, then draw lots and choose new lives, human or animal; they drink from Lethe and forget. 'The responsibility lies with the chooser.'",
      """Plato's Republic ends with Er, a soldier who comes back to life twelve days after dying and describes the afterlife. After judgment, souls
      come to a meadow and draw lots for the order of choice among sample lives. Orpheus chooses a swan's life, Agamemnon an eagle's, Odysseus (last)
      chooses a quiet private man's life; foolish souls choose tyranny without seeing its consequences. The text says the responsibility
      belongs to the one who chooses and that god is blameless. Then the souls drink from the river of forgetfulness and are born. The myth
      is Plato's closest analogue to karma, because the chooser's past character determines choices; scholars debate how literally Plato held it
      (Ficino and other Platonists read it allegorically).""",
      traditions=("greek",), tags=("plato", "republic", "myth of er", "choice", "lethe", "responsibility"),
      aliases=("myth of er", "plato reincarnation", "republic 10", "lethe", "plato republic rebirth", "choosing lives"),
      related=("plato_phaedo_arguments", "greek_vs_indian_rebirth", "pythagoras_metempsychosis", "problem_of_evil_and_karma"),
      sources=("plato_republic", "long1948"), confidence="textual"),

    E("plato_phaedo_arguments", "text", "Plato's arguments for the soul's survival (Phaedo, Meno, Phaedrus, Timaeus)",
      "Cyclical argument (opposites come from opposites, so the living come from the dead), recollection (learning is remembering from before birth), and the soul's kinship with the Forms; punishments include rebirth as animals (Phaedo 81e-82b).",
      """In the Phaedo, Socrates argues that living and dead arise from each other in a cycle; that learning is recollection of what the soul knew
      before birth (also in the Meno); and that the soul resembles the changeless Forms. The unpurified soul is dragged back, and may be born
      in an animal fitting its vices (the greedy as donkeys, tyrants as wolves or hawks), while the philosopher escapes. The Phaedrus puts
      souls in a ten-thousand-year cycle with nine grades of life, and the Timaeus (42b) says that cowardly or unjust men may be reborn as
      women and, ultimately, animals. These are mixed argument and myth; Plato's modern readers differ on how seriously he took the details.""",
      traditions=("greek",), tags=("plato", "phaedo", "recollection", "anamnesis", "arguments"),
      aliases=("anamnesis", "recollection argument", "phaedo", "cyclical argument", "plato animals rebirth"),
      related=("plato_myth_of_er", "arguments_for_rebirth_classical", "personal_identity_problem"),
      sources=("plato_phaedo", "plato_timaeus_phaedrus", "long1948"), confidence="textual"),

    E("plotinus_neoplatonism", "concept", "Plotinus and the Neoplatonists on descent and return",
      "Souls descend into bodies and may rise again through philosophy; Plotinus allows degraded souls to pass into lower forms, while Porphyry and Iamblichus reject human-to-animal rebirth.",
      """In the Enneads (III.4, IV.3-4, IV.8) Plotinus describes the soul's descent as a free but flawed movement and its return as intellectual
      purification. He allows that souls that live like animals may be reborn as animals. Porphyry and Iamblichus rejected rebirth into animals, a
      position that later Christians such as Augustine knew from Porphyry. Neoplatonism is the main channel by which Greek rebirth ideas passed
      to the Renaissance Platonists (Ficino) and to Origen's world.""",
      traditions=("greek",), tags=("plotinus", "porphyry", "iamblichus", "neoplatonism"),
      aliases=("plotinus", "porphyry", "iamblichus", "enneads", "neoplatonism"),
      related=("plato_myth_of_er", "origen_preexistence"), sources=("plotinus", "long1948"), confidence="scholarly_consensus"),

    E("greek_vs_indian_rebirth", "problem", "Greek and Indian rebirth compared: what is similar and what is not",
      "Both link conduct to the next life; Greek versions (esp. Plato) stress purification and the soul's choice, with forgetting; Indian ones stress karma as an impersonal law and often liberation as ending the cycle. Historical contact is debated.",
      """Similarities: an immortal soul or continuity, reward and punishment, animal rebirth, ascetic purification, vegetarian ethics,
      escape for the wise. Differences: Plato's souls forget (Lethe) while Indian traditions often teach memory in advanced practitioners; Plato
      has a divine judge and a choice scene while Buddhism and Jainism have impersonal law; and the Greek mainstream never made rebirth central
      to civic religion. Scholars (Obeyesekere compares Buddhist, Greek and Amerindian systems) usually argue that independent invention or
      shared Indo-European background is more plausible than direct transmission; others note possible Persian and Indian contact in the 6th-5th c.
      BCE. This question is unresolved.""",
      traditions=("greek", "vedic"), tags=("comparison", "history", "contact", "plato", "karma"),
      aliases=("greek and indian rebirth", "pythagoras and india", "plato and karma"),
      related=("plato_myth_of_er", "pythagoras_metempsychosis", "origin_of_karma_doctrine"),
      sources=("obeyesekere2002", "burkert1972"), confidence="disputed"),

    E("herodotus_egypt_claim", "myth", "Did the Egyptians teach reincarnation? Herodotus' claim",
      "Herodotus (2.123) said the Egyptians first taught transmigration through all creatures over 3,000 years; Egyptologists find no support in Egyptian texts, which present judgment before Osiris and transformation spells instead.",
      """Herodotus says that the Egyptians were first to teach that the soul is immortal and passes through land, sea and air creatures before
      returning to a human body in 3,000 years, and that some Greeks adopted it. Egyptian sources (Book of the Dead, Coffin Texts) show an
      afterlife of judgment, the ba and ka, and the deceased's ability to transform into forms such as falcon or lotus, which is different from
      a cycle of rebirth. Modern consensus: the claim is Greek, not Egyptian.""",
      traditions=("greek",), tags=("egypt", "herodotus", "myth", "history"),
      aliases=("egyptian reincarnation", "herodotus 2.123", "ancient egypt rebirth"),
      related=("pythagoras_metempsychosis", "myth_553_council"), sources=("herodotus", "long1948"), confidence="myth_busting"),

    # ------------------------------------------------------------------ Celtic / indigenous
    E("caesar_druids_claim", "concept", "Caesar on the Druids: souls pass from one body to another",
      "Caesar (Gallic War 6.14) reports that the Druids' central teaching was that souls do not perish but pass at death into another body, which makes men fearless; later writers link this to Pythagoreanism.",
      """Caesar's remark is the main evidence for Celtic rebirth. Other classical writers (Diodorus, Lucan, Valerius Maximus) say Gauls even
      lent money repayable in the next world. Modern historians disagree on whether this is real Celtic belief or a Greek reading of Celtic
      ideas of afterlife in an Otherworld; later Irish and Welsh sources have shape-shifting and rebirth stories (e.g., Tuan mac Cairill) with
      different logic. The evidence is thin and hostile or foreign.""",
      traditions=("indigenous",), tags=("druids", "celtic", "caesar", "gaul"),
      aliases=("druids", "celtic reincarnation", "gallic war 6.14", "caesar druids", "tuan mac cairill"),
      related=("indigenous_lineage_rebirth", "pythagoras_metempsychosis"), sources=("caesar_gallic", "obeyesekere2002"), confidence="disputed"),

    E("indigenous_lineage_rebirth", "concept", "Rebirth in family and lineage: Akan, Yoruba, Igbo, Inuit, Tlingit",
      "Many peoples hold that a newborn is a returning ancestor or relative: Yoruba names such as Babatunde ('father returns'), Igbo ogbanje spirit children, Tlingit and Inuit name-soul traditions; usually no moral karma system.",
      """In West Africa, names such as Yoruba Babatunde and Yetunde record that a grandparent has returned; Igbo and Yoruba tradition also know
      the recurrent-death child (ogbanje, abiku). Among Tlingit and other Northwest Coast peoples, babies are identified as returning
      relatives by birthmarks and behaviour, and Inuit name-souls pass to newborns. These systems tie rebirth to lineage and
      social identity and have little of the Indian linkage between moral action and destiny. They matter for evidence debates, since
      Stevenson used cases from Tlingit and West African communities to argue that cases are not found only in Hindu-Buddhist societies.""",
      traditions=("indigenous",), tags=("africa", "yoruba", "igbo", "tlingit", "inuit", "lineage", "ancestors"),
      aliases=("babatunde", "ogbanje", "abiku", "atunwa", "african reincarnation", "tlingit reincarnation", "inuit name soul"),
      related=("caesar_druids_claim", "stevenson_cases_overview", "cases_critique_methodology"),
      sources=("obeyesekere2002", "tucker_stevenson_essay", "haraldsson2016"), confidence="scholarly_consensus"),

    # ------------------------------------------------------------------ Jewish
    E("gilgul_lurianic", "concept", "Gilgul in Lurianic Kabbalah (Sha'ar ha-Gilgulim)",
      "Souls are 'sparks' rooted in Adam's soul; they return to fix sins, fulfil unfulfilled commandments and complete their root, and can be traced from life to life by a master such as Luria.",
      """Hayyim Vital's Sha'ar ha-Gilgulim records Isaac Luria's teaching in 16th-century Safed: every soul traces to a spiritual 'limb' of Adam,
      has a root and sparks (nitzotzot), and returns until it fulfils all 613 commandments and rectifies (tikkun) its fault. Luria is said to have
      identified the past lives of disciples and historical figures, and even souls in animals; the Jewish Encyclopedia retells a story where
      he recognises a tax-collector's soul in a crow. The scheme works with ibbur (a righteous soul temporarily joins another) and dybbuk
      (a restless spirit clings to a living person). The system explains suffering of the innocent and gives a mystical meaning to levirate
      marriage.""",
      traditions=("judaism_kabbalah",), tags=("gilgul", "luria", "vital", "kabbalah", "tikkun"),
      aliases=("gilgul", "gilgulim", "shaar hagilgulim", "isaac luria", "ari", "tikkun", "nitzotzot", "soul sparks"),
      related=("ibbur_dybbuk", "gilgul_jewish_debate", "problem_of_evil_and_karma"),
      sources=("shaar_gilgulim", "bahir_zohar", "ej_gilgul", "je_transmigration", "scholem1974"), confidence="tradition_internal"),

    E("ibbur_dybbuk", "concept", "Ibbur and dybbuk: souls joining living persons",
      "Ibbur ('impregnation'): a righteous soul temporarily joins a living person to complete a task. Dybbuk: a restless or sinful soul clings to a living person, to be expelled by exorcism.",
      """In Kabbalistic literature ibbur differs from gilgul: the visiting soul does not take over, and it comes for a limited period (for example, to
      perform a commandment). Dybbuk accounts (17th century on) describe a possessing spirit; Hasidic and later folklore expanded this. Both
      show that Jewish tradition developed a graded vocabulary of soul-returns, beyond 'reincarnation'. Whether any of this is a doctrine that
      all Jews must hold is denied by most authorities.""",
      traditions=("judaism_kabbalah",), tags=("ibbur", "dybbuk", "possession", "kabbalah"),
      aliases=("ibbur", "dybbuk", "dibbuk", "soul impregnation", "possession jewish"),
      related=("gilgul_lurianic", "gilgul_jewish_debate"), sources=("ej_gilgul", "scholem1974"), confidence="tradition_internal"),

    E("gilgul_jewish_debate", "problem", "Is reincarnation a Jewish belief? The long debate",
      "Rejected by Saadia Gaon, Maimonides (usually read so), Crescas, Albo, Abraham ibn Daud and others; central to Kabbalah and Hasidism; not an obligatory dogma.",
      """Saadia Gaon (933) argued against metempsychosis as unscriptural and irrational and said that even those who call themselves Jews
      accept it only under foreign (Karaite and Islamic) influence. Hai Gaon, by contrast, defended gilgul. Maimonides, Crescas, Joseph Albo and
      Leon of Modena are listed among its opponents; Nachmanides and Abravanel, among others, see levirate marriage as a reason for it. Kabbalah
      assumes it from the Sefer ha-Bahir (late 12th c.) and it became standard in Hasidism. Modern Orthodox Jews hold mixed positions, and Reform
      and Conservative Judaism do not require it. So the accurate description is 'a minority doctrine that became mainstream through Kabbalah'.""",
      traditions=("judaism_kabbalah",), tags=("saadia", "maimonides", "hasidism", "debate", "dogma"),
      aliases=("reincarnation judaism", "does judaism believe reincarnation", "saadia gaon", "jewish view reincarnation"),
      related=("gilgul_lurianic", "christian_objections_to_reincarnation"), sources=("saadia", "je_transmigration", "ej_gilgul"), confidence="scholarly_consensus"),

    # ------------------------------------------------------------------ Christian
    E("origen_preexistence", "concept", "Origen: pre-existence of souls, not reincarnation",
      "Origen taught that souls pre-exist and fell by neglect, with bodies as a sort of discipline, and he rejected transmigration into other bodies; later centuries condemned his pre-existence teaching.",
      """In De Principiis, Origen argues that rational spirits were created first, cooled in love for God, and were embodied according to their
      fall, which would explain inequality at birth. His Commentary on Matthew (on Elijah and John the Baptist) and Contra Celsum reject
      transmigration into bodies as foreign to the Church. His universal-restoration idea (apokatastasis) was also condemned later. Some
      modern readers still count him as an early reincarnationist, on the strength of a few ambiguous passages; most scholars (Schlesinger's
      survey among them) hold that he explicitly did not.""",
      traditions=("christianity", "greek"), tags=("origen", "preexistence", "apokatastasis", "fall"),
      aliases=("origen", "de principiis", "pre-existence of souls", "apokatastasis", "origen reincarnation"),
      related=("myth_553_council", "christian_objections_to_reincarnation", "plotinus_neoplatonism"),
      sources=("origen", "schlesinger2016"), confidence="scholarly_consensus"),

    E("christian_objections_to_reincarnation", "problem", "Why mainstream Christianity rejects reincarnation",
      "Bodily resurrection, a single probation (Hebrews 9:27), the sufficiency of Christ's atonement, and each soul made for its own body (Aquinas); John 9:2-3 and Matthew 17 are the usual disputed passages.",
      """Christian arguments: (1) Hebrews 9:27 ties one death to one judgment; (2) the Church teaches resurrection of the body and the
      destiny of the whole person; (3) salvation by grace in Christ would be superfluous if one's own repeated lives were the remedy; (4) Augustine
      (City of God) attacks Platonist cycles and Porphyry's view; (5) Aquinas (Summa contra Gentiles II.83) argues each soul is made for its own body.
      Reincarnationist readers cite John 9:2 (the question whether a man born blind or his parents sinned), Matthew 11:14 and 17:10-13 (John as Elijah),
      and John 3 ('born again'). Mainstream exegesis reads these respectively as a question Jesus declines to accept, a prophetic role, and a
      spiritual rebirth. Polling shows that a quarter or more of self-identified Christians in some countries report belief in reincarnation (Pew),
      regardless of doctrine.""",
      traditions=("christianity",), tags=("resurrection", "hebrews", "john 9", "elijah", "debate", "aquinas"),
      aliases=("christianity reincarnation", "john 9:2", "born again", "hebrews 9:27", "bible reincarnation", "resurrection vs reincarnation"),
      related=("origen_preexistence", "myth_553_council", "pew_belief_surveys"), sources=("origen", "pew2025", "schlesinger2016"), confidence="scholarly_consensus"),

    E("cathars_bogomils", "concept", "Cathars and Bogomils: dualist Christians and transmigration",
      "Medieval dualists (Languedoc 12th-13th c.) are reported to have taught that souls are fallen spirits who pass through bodies until released by the consolamentum; evidence comes largely from hostile records.",
      """The Cathars of southern France held that the material world was evil and souls were trapped angels. Inquisition records and polemic report
      belief in successive bodies until the soul is freed through the consolamentum. How uniform this was and whether animal bodies were included is
      disputed, as is the extent to which the Crusade against them (from 1209) was about doctrine, politics or both. Popular books on 'lost
      reincarnation in Christianity' tend to overstate the reliability of the sources.""",
      traditions=("christianity",), tags=("cathars", "albigensians", "bogomils", "dualism", "inquisition"),
      aliases=("cathars", "albigensian", "bogomils", "consolamentum", "cathar reincarnation"),
      related=("origen_preexistence", "myth_553_council"), sources=("schlesinger2016",), confidence="disputed"),

    # ------------------------------------------------------------------ Middle East
    E("druze_taqammus", "concept", "Druze taqammus: immediate rebirth into a human body",
      "The Druze teach that souls are reborn immediately upon death into a new human body, that the number of souls is fixed, and that the cycle continues until the soul is reunited with the divine; the community also reports many child past-life memory cases.",
      """Druze doctrine (taqammus) holds that rebirth follows death at once and only in a human body (not animals), with no intermediate state.
      The community, concentrated in Lebanon, Syria, Israel and Jordan, treats claims by children of previous lives as unremarkable, and
      Lebanese Druze cases are among the best-documented in the research literature (Stevenson, Haraldsson). Doctrinal details come from
      esoteric texts the community does not publish, so outside summaries vary. The practice of reading cases in a society where rebirth
      is assumed is the key point for the 'cultural contamination' critique.""",
      traditions=("heterodox_middle_east",), tags=("druze", "taqammus", "lebanon", "immediate rebirth"),
      aliases=("druze", "taqammus", "druze reincarnation", "tanasukh"),
      related=("sufi_rumi_evolution", "stevenson_cases_overview", "cases_critique_methodology"),
      sources=("stevenson1975", "haraldsson2016", "obeyesekere2002"), confidence="disputed"),

    E("sufi_rumi_evolution", "problem", "Rumi's 'I died as a mineral': evolution of the soul, not reincarnation?",
      "Rumi's verses on dying as mineral, plant, animal and human are usually read as the soul's ascent toward God; scholars generally do not read them as endorsing transmigration, which mainstream Islam rejects.",
      """Mathnawi III's famous passage traces the self rising from mineral to plant to animal to human and beyond, with death as transformation. Popular
      readers cite it as evidence for Sufi reincarnation. Mainstream Islamic scholars and most scholars of Rumi (Nicholson) take the passage as a
      cosmic-evolutionary image and cite other Mathnawi passages and orthodox statements against tanasukh. The Qur'an teaches one earthly life,
      resurrection and judgment. Heterodox groups (Druze, Alawites, Ahl-e Haqq) do hold forms of transmigration, which is a separate lineage.""",
      traditions=("heterodox_middle_east",), tags=("rumi", "sufism", "islam", "evolution", "tanasukh"),
      aliases=("rumi", "i died as a mineral", "sufi reincarnation", "islam reincarnation", "mathnawi"),
      related=("druze_taqammus", "christian_objections_to_reincarnation"), sources=("obeyesekere2002",), confidence="disputed"),

    # ------------------------------------------------------------------ modern West
    E("theosophy_karma_reincarnation", "concept", "Theosophy: karma and reincarnation as evolutionary law",
      "Blavatsky's Theosophical Society (1875) brought karma and reincarnation to the West as laws of spiritual evolution; early writing treats reincarnation as rare, later (1888) as the rule, with post-death states such as kamaloka and devachan.",
      """Helena Blavatsky and Henry Olcott founded the Theosophical Society in New York (1875) and moved to India (1879-82). Isis Unveiled (1877)
      gave reincarnation little place; The Secret Doctrine (1888) made it, with karma, central. Annie Besant and others popularised
      structured teaching: after death the soul passes through kamaloka (desire world) and devachan (a heaven of fulfilled aspirations) before
      returning, in a cycle of centuries. Theosophy shaped Western reception of Indian ideas (Evans-Wentz was a Theosophist), and provided the
      'progressive' form: the soul learns lesson by lesson and is not trying to leave the cycle. The Theosophical form is
      criticised by Asian specialists as a Westernised system.""",
      traditions=("modern_esoteric",), tags=("theosophy", "blavatsky", "besant", "devachan", "kamaloka"),
      aliases=("theosophy", "blavatsky", "annie besant", "devachan", "kamaloka", "theosophical society", "evans-wentz"),
      related=("spiritism_kardec", "anthroposophy_steiner", "past_life_regression_critique", "bardo_thodol_text"),
      sources=("blavatsky", "neufeldt1986", "evanswentz1927"), confidence="historical_fact"),

    E("spiritism_kardec", "concept", "Spiritism: Allan Kardec and progressive reincarnation",
      "Kardec's Spirits' Book (1857) teaches successive lives toward perfection, with no return to animal forms; Spiritism is large in Brazil, where it has shaped research and public culture.",
      """Hippolyte Rivail, writing as Allan Kardec, collected communications from 'spirits' into Le Livre des Esprits (1857). Reincarnation is a law
      of progress: each life offers experience, past mistakes are corrected by trials chosen before birth, and souls do not regress to
      animal forms. Brazil is the stronghold (Chico Xavier, 20th century), with a broad cultural impact: hospitals and publishing, and
      public acceptance of past-life talk. Brazilian cases appear in the scholarly case literature, and researchers debate whether belief in the
      doctrine inflates reporting.""",
      traditions=("modern_esoteric",), tags=("spiritism", "kardec", "brazil", "progress"),
      aliases=("kardec", "spiritism", "allan kardec", "livre des esprits", "spirits book", "brazil reincarnation", "chico xavier", "espiritismo"),
      related=("theosophy_karma_reincarnation", "cases_critique_methodology"), sources=("kardec", "moraes2021"), confidence="historical_fact"),

    E("anthroposophy_steiner", "concept", "Anthroposophy: Steiner on karma and repeated earth lives",
      "Steiner taught that individuals live repeated earth lives, shaped by karma and by a structured life between death and rebirth, and that this was compatible with a Christ-centred view.",
      """In lecture cycles such as Karmic Relationships (1924), Steiner claims specific karmic patterns: biography, illness, vocation and
      relationships are the working-out of earlier lives. After death, the soul is said to pass through planetary spheres and prepares its next
      life. He presented this as spiritual-scientific research, and anthroposophical schools (Waldorf), medicine and the Christian Community
      reflect the teaching. No independent evidence supports the detailed claims; scholars treat the system as modern esotericism.""",
      traditions=("modern_esoteric",), tags=("steiner", "anthroposophy", "waldorf", "karmic relationships"),
      aliases=("steiner", "anthroposophy", "waldorf", "karmic relationships", "christian community"),
      related=("theosophy_karma_reincarnation", "spiritism_kardec"), sources=("steiner", "neufeldt1986"), confidence="modern_interpretation"),

    E("palingenesis_vs_recurrence", "concept", "Palingenesis and eternal recurrence: not the same as reincarnation",
      "Schopenhauer's 'palingenesis' (the will reappears, not the person) and Nietzsche's eternal recurrence (the identical life repeats) are philosophical cousins that differ from karmic rebirth.",
      """Schopenhauer admired the Upanishads and Buddhism and distinguished metempsychosis (a soul moving) from palingenesis (the
      will-to-live reappearing in a new individual without personal memory). Nietzsche's 'eternal return' is an exacting test of affirmation: would you
      will this life, unchanged, again and forever? Stoic cosmic cycles (palingenesia) also involve repetition. None includes the moral
      link of karma; recognising the difference prevents category mistakes in popular reading.""",
      traditions=("science_secular", "greek"), tags=("schopenhauer", "nietzsche", "palingenesis", "recurrence", "philosophy"),
      aliases=("schopenhauer rebirth", "nietzsche eternal recurrence", "eternal return", "palingenesia", "palingenesis"),
      related=("personal_identity_problem", "plato_myth_of_er"), sources=("hick1976", "obeyesekere2002"), confidence="scholarly_consensus"),

    E("hume_metempsychosis", "thinker", "David Hume: metempsychosis as the only afterlife doctrine philosophy could take seriously",
      "In his essay on the immortality of the soul, Hume argues that if the soul is immaterial and immortal it must also have pre-existed, so metempsychosis is the only reasonable form of an afterlife doctrine, while rejecting all such arguments.",
      """Hume's 'Of the Immortality of the Soul' (published 1777) argues from the philosophers' own premises: if the soul is immaterial, it is not
      destroyed by death, but then it also would not have begun at birth, so one must grant pre-existence, which leaves one with a cycle of
      transmigration as the only version consistent with such arguments. He then argues that the evidence of dependence of mind on brain is against
      survival altogether. The essay is often cited by both defenders and critics of reincarnation.""",
      traditions=("science_secular",), tags=("hume", "philosophy", "immortality", "pre-existence"),
      aliases=("hume", "hume immortality", "hume metempsychosis"),
      related=("personal_identity_problem", "mctaggart_preexistence"), sources=("hume_immortality",), confidence="textual"),
]
