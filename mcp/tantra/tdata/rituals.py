"""Rituals, practices, vows and spiritual disciplines of Tantra (Hindu and Buddhist).

Entries describe structure and meaning at the level scholars and lineage handbooks describe in public. They are not step-by-step authorisations;
many rites require initiation and a living teacher, and certain rites are physically or legally hazardous.
"""
from .base import make

E = make("ritual")

ENTRIES = [
    E("diksha-types", "Dīkṣā (initiation): types and classifications",
      "Diksha is the tantric initiation by a guru that destroys bonds (pasha), confers the right to practise and, in some systems, directly liberates; Shaiva texts classify it by method (Shambhavi, Shakti, Mantri, Anavi), by depth (Samaya, Vishesha, Nirvana) and by effect (Sabija, Nirbija).",
      {"By mode (Kashmir; Tantraloka 15)": {"Shambhavi": "By the guru's will, glance or presence alone (highest).", "Shakti (Shaktodeshi)": "By awakening the disciple's knowledge-power (jnana).", "Mantri": "By mantra-ritual (japa and mandala).", "Anavi": "By ritual with elaborate preparation (outer)."},
       "By stage (Siddhanta)": {"Samaya-diksha": "Entry as a follower; vows of the Shaiva (samaya).", "Vishesha-diksha (Putraka)": "Entitles to perform rites and to receive mantras for worship.", "Nirvana-diksha": "Liberating initiation, given at the time of final liberation.", "Acharya-abhisheka": "Consecration as a teacher."},
       "By effect": "Sabija ('with seed': leaves some karmic residue, yields powers) vs Nirbija ('seedless': leads to liberation).",
       "Srividya sequence (typical)": "Bala → Panchadashi → Shodashi → (Maha-)Shodashi → Purnabhisheka, then Samrajya/ Maha-samrajya and further stages in some lineages; the sequence and names vary.",
       "Vaishnava (Pancharatra)": "Pancha-samskara (tapa, pundra, nama, mantra, yaga) — five-fold sacrament in Sri Vaishnava tradition.",
       "Buddhist": "Abhisheka (empowerment) — see buddhist-abhisheka-four.",
       "Contents (generally)": "Preliminary rites (purification, nyasa), mandala worship, the guru's instruction, giving of the mantra (mantra-diksha) and instructions for practice."},
      aliases=["diksha", "initiation", "dikṣā", "shaktipat diksha", "samaya diksha", "nirvana diksha"], tags=["diksha", "initiation"], related=["somasambhupaddhati", "shaktipat", "buddhist-abhisheka-four", "guru-role", "diksha-pancharatra"],
      sources=["sanderson-1988", "brunner-somasambhupaddhati", "dupuche-2003", "brooks-1992"], confidence="variant"),

    E("diksha-pancharatra", "Pancharatra and Sri Vaishnava initiation (Pancha-samskara)",
      "In Sri Vaishnava tradition the five-fold initiation (pancha-samskara) comprises tapa (branding with the discus and conch), pundra (tilaka), nama (a new name with 'dasa'), mantra (the Ashtakshara) and yaga (worship), given by the acharya.",
      {"Mantras": "Ashtakshara, Dvaya, Charama shloka (three Rahasyas).", "Source": "Pancharatra Samhitas; Ramanuja lineage."},
      aliases=["samasrayana", "pancha samskara", "Vaishnava initiation"], tags=["diksha", "vaishnava"], related=["pancharatra", "diksha-types", "narayana-ashtakshara"], sources=["gonda-1977"], confidence="established"),

    E("buddhist-abhisheka-four", "Vajrayana empowerment (abhisheka) and the four initiations",
      "A Vajrayana empowerment authorises a student to practise a deity; in Anuttarayoga there are four: vase (kalasha), secret, wisdom-knowledge (prajna-jnana) and the word (fourth); lower tantras use five or more empowerments (water, crown, vajra, bell, name...).",
      {"Four initiations (Anuttarayoga)": {"Vase": "Purifies body; authorises generation stage.", "Secret": "Purifies speech; authorises subtle-wind practice.", "Wisdom-knowledge": "Purifies mind; authorises bliss-emptiness practice (in outer form with a consort or visualised consort).", "Fourth (word)": "Introduces the nature of mind; authorises Mahamudra/Dzogchen."},
       "Lower tantras": "Kriya: 5 (water, crown, vajra, bell, name); Charya/ Yoga: 5 + additional.",
       "Commitments": "Samaya vows (the 14 root downfalls etc.), daily recitation (sadhana), keeping lineage secrets.",
       "Public empowerments": "Some deities (Avalokiteshvara, Medicine Buddha, Tara) are given in public blessings (jenang, 'permission') that do not confer full empowerment."},
      aliases=["abhisheka", "empowerment", "wang", "vajrayana initiation", "four initiations"], tags=["buddhist", "initiation"], related=["vajrayana", "samaya-vows", "diksha-types"], sources=["snellgrove-1987", "davidson-2002"], confidence="established"),

    E("guru-role", "The guru in Tantra",
      "The guru is the indispensable transmitter of mantra, initiation and living practice; tantric texts say that the guru is the deity (and the teaching is the guru), qualify the teacher and the disciple, and warn against false teachers.",
      {"Qualities of the guru (traditional lists)": ["Learned in the scriptures and mantras", "Pure in conduct and self-controlled", "Compassionate, free from greed", "Able to initiate and guide (siddha or lineage-holder)"],
       "Qualities of the disciple": "Faith (shraddha), modesty, steadfastness, discernment, devotion to the teacher and practice.",
       "Lineage": "Guru-parampara; the teacher is a link in an unbroken chain (Kula-parampara).",
       "Warning signs (modern advice)": "Teachers who demand money for secrets, require secrecy about abuse, or pressure students to sexual or financial acts should be avoided; abuse of power is documented in many traditions.",
       "Texts": "Kularnava ch.12-13 (on guru), Tantraloka 13, Guru Gita (Skanda Purana)."},
      aliases=["guru", "teacher in tantra", "guru parampara", "sadguru"], tags=["guru", "lineage"], related=["guru-mantra-stotra", "diksha-types", "tantra-misconceptions"], sources=["kularnava", "padoux-2017", "urban-2003"], confidence="established"),

    E("puja-shodashopachara", "Ṣoḍaśopacāra (sixteen-fold worship) and Pañcopacāra (five-fold)",
      "Standard sequences of homage to a deity: pañcopacāra (five: gandha, pushpa, dhupa, dipa, naivedya) and ṣoḍaśopacāra (sixteen offerings), expanded forms (64 upacaras) are also taught.",
      {"Panchopachara": "Gandha (scent/sandal), Pushpa (flower), Dhupa (incense), Dipa (lamp), Naivedya (food offering).",
       "Shodashopachara (one version)": ["Avahana (invocation)", "Asana (seat)", "Padya (water for feet)", "Arghya (water for hands)", "Achamaniya (water to sip)", "Snana (bath)", "Vastra (cloth)", "Upavita/ Abharana (sacred thread/ ornaments)", "Gandha", "Pushpa", "Dhupa", "Dipa", "Naivedya", "Tambula (betel)", "Pradakshina (circumambulation)", "Namaskara / Mantrapushpa"],
       "Variants": "The Purusha Sukta (Vedic) version, Agamic lists and Tantric lists differ in items and order; Visarjana (dismissal) follows.",
       "Preliminaries": "Achamana, sankalpa (intention), Ganapati puja, asana-shuddhi, bhumi-shuddhi, kalasha-sthapana, bhuta-shuddhi, prana-pratishtha."},
      aliases=["shodashopachara", "panchopachara", "upachara puja", "16 upacharas"], tags=["puja"], related=["bhuta-shuddhi", "prana-pratishtha", "navavarana-puja", "mudra-puja-eight"], sources=["padoux-2017", "brunner-somasambhupaddhati"], confidence="variant"),

    E("bhuta-shuddhi", "Bhūta-śuddhi (purification of the elements)",
      "A preparatory visualisation in which the practitioner dissolves the body's five elements in sequence (earth into water, water into fire, fire into air, air into ether, ether into the ego/mind and finally into the Self) and then 're-creates' a divine body (deva-deha) for worship.",
      {"Steps (outline)": ["Concentrate on the Muladhara/ the bija 'laṃ' (earth) and dissolve it into 'vaṃ' (water), then 'raṃ', 'yaṃ', 'haṃ'", "Merge into the Absolute (para-tattva)", "Create a pure body with nectar from the Sahasrara; install the deity in it (nyasa)"],
       "Purpose": "Remove the identification with the mundane body so that worship is done as the deity; classical in Shaiva, Shakta and Pancharatra rites.", "Source": "Sharada Tilaka, Prapanchasara, Mahanirvana Tantra, Somasambhupaddhati."},
      aliases=["bhutashuddhi", "element purification", "bhuta suddhi"], tags=["purification", "ritual"], related=["five-element-bijas", "nyasa-types", "puja-shodashopachara"], sources=["sharada-tilaka", "woodroffe-mahanirvana", "brunner-somasambhupaddhati"], confidence="established"),

    E("prana-pratishtha", "Prāṇa-pratiṣṭhā (installing life in an image or yantra)",
      "A consecration rite that infuses life-force into an image (murti), yantra or lingam by mantra, nyasa and invocation of the deity, after which the object is treated as a living presence; the seed-mantra string typically draws on 'āṃ hrīṃ krauṃ' and the element-bijas 'yaṃ raṃ laṃ vaṃ śaṃ ṣaṃ saṃ haṃ' with 'saḥ'.",
      {"Stages": "Netronmilana (opening the eyes), Prana-pratishtha, Avahana, Sthapana, Sannidhapana, Nirodha (fixing), Sammukhi-karana, Avagunthana, Dhenu mudra... (the Mudra set used in puja).", "Maintenance": "Daily worship; if neglected, the presence is considered withdrawn (some traditions)."},
      aliases=["pranapratishtha", "consecration", "murti pratishtha", "yantra pratishtha"], tags=["consecration"], related=["puja-shodashopachara", "mudra-puja-eight", "yantra-definition", "tantrasamuccaya"], sources=["tantrasamuccaya", "brunner-somasambhupaddhati"], confidence="variant"),

    E("homa", "Homa (fire offering) in Tantra",
      "Homa is the oblation of ghee, grain, sesame and other substances into a consecrated fire (agni-kunda), accompanied by mantra and 'svaha'; in Tantra it forms the fifth limb of purascharana and has an inner counterpart (antar-homa) in which the senses and mind are 'offered' into the fire of awareness.",
      {"Kunda shapes (traditional)": "Square (chaturasra), circular (vritta), semicircular (ardhachandra), triangular (trikona), hexagonal, lotus-shaped (padma), octagonal, yoni-shaped, with different aims as per manuals.", "Offerings": "Ghee, samidh (sticks), sesame, rice, honey, flowers; items vary with deity and aim.", "Aims (classical)": "Shanti (pacification), pushti (prosperity), and others (some classical 'abhichara' rites are not described here).",
       "Ratio": "In purascharana, homa = 1/10 of the japa count.", "Safety": "Fire safety, ventilation; follow local regulations."},
      aliases=["havan", "agnihotra", "yajna", "fire ritual", "agni kunda"], tags=["homa", "ritual"], related=["purascharana-process", "svaha-terminal", "tarpana"], sources=["brunner-somasambhupaddhati", "padoux-2011"], confidence="established"),

    E("tarpana", "Tarpaṇa (libation) and Mārjana",
      "Tarpana is the satisfaction of deities and ancestors by pouring water (with sesame, milk, flowers) with the deity's mantra; Marjana is the sprinkling of oneself and the offerings with consecrated water; both are limbs of purascharana.",
      {"In purascharana": "Tarpana = 1/10 of homa count; marjana = 1/10 of tarpana.", "Variants": "Deva-tarpana, Rishi-tarpana, Pitri-tarpana (ancestors)."},
      aliases=["tarpan", "marjana", "abhisheka (sprinkling)"], tags=["ritual"], related=["purascharana-process", "homa"], sources=["woodroffe-garland"], confidence="established"),

    E("navavarana-puja", "Navāvaraṇa-pūjā (nine-enclosure worship of the Sri Chakra)",
      "The Srividya ritual of worshipping all deities of the Sri Chakra enclosure by enclosure, from outermost to innermost (or vice versa), offering flowers and kumkuma with mantras to each Yogini, Mudra and Shakti, culminating in the central Lalita.",
      {"Structure": "Preliminaries (guru, Ganapati, nyasa), Sri Chakra installation, avarana worship (nine stages), Lalita Sahasranama or Trishati, closing offerings, visarjana.", "Variants": "Srishti-krama (outward from the bindu), Samhara-krama (inward from the bhupura), Sthiti-krama.", "Music": "Muthuswami Dikshitar (1775-1835) composed nine kritis for the Navavarana of Kamalamba of Tiruvarur.",
       "Initiation": "Required for full ritual; recitation (e.g., Dikshitar's kritis) is open."},
      aliases=["navavarana", "sri chakra puja", "Sri Chakra worship", "avarana puja"], tags=["srividya", "puja"], related=["sri-yantra", "sri-yantra-avarana-1", "srividya", "agamic-temple-shaktism"], sources=["brooks-1992", "brooks-1990"], confidence="established"),

    E("mudra-puja-eight", "Mudras used in worship (Avahani, Sthapani, etc.)",
      "A set of hand-seals used at invocation and consecration: Avahani (invocation), Sthapani (establishment), Sannidhapani (presence), Sannirodhini (fixing), Sammukhi-karani (facing), Sakali-karana (completion), Avagunthana (veiling/protection), Dhenu (nectar/cow-mudra); these 'eight' recur across Shaiva, Pancharatra and Shakta handbooks.",
      {"Meaning": "Each mudra marks a stage in welcoming the deity into the image; the exact finger positions differ in manuals.", "Srividya set": "Ten Sri Chakra mudras (Sarvasamkshobhini ... Sarvatrikhanda).", "Other": "Linga mudra, Yoni mudra, Matsya, Kurma, Varaha etc. as iconographic seals."},
      aliases=["avahani mudra", "dhenu mudra", "puja mudras", "ashta mudra"], tags=["mudra", "puja"], related=["prana-pratishtha", "puja-shodashopachara", "sri-yantra-avarana-1"], sources=["brunner-somasambhupaddhati", "padoux-2017"], confidence="variant"),

    E("chakra-puja", "Cakra-pūjā (circle worship) and Kula-yāga",
      "A Kaula ritual performed by initiates seated in a circle (cakra) in which offerings consecrated as 'tattvas' are shared; Tantraloka 29 describes the Kula ritual; practices vary from symbolic to literal; historical accounts are often sensationalised.",
      {"Structure": "Consecration of the space, invocation of the deities and Yoginis, sharing of consecrated offerings among the circle, concluding with 'Kula-bhojana'.", "Interpretation": "Scholars describe it as ritual communion; Abhinavagupta treats it as a spiritual rite grounded in non-dual awareness.",
       "Substitution": "Many present-day lineages perform symbolic versions; 'Dakshinachara' households avoid literal forms.", "Source": "Tantraloka ch.29 (Dupuche), Kularnava."},
      aliases=["kula puja", "kula yaga", "cakra yaga", "ganachakra"], tags=["kaula", "ritual"], related=["kaula", "panchamakara", "dupuche-2003"], sources=["dupuche-2003", "white-2003", "muller-ortega-1989"], confidence="established",
      notes="Descriptions are scholarly summaries; this entry does not give operational instructions."),

    E("panchamakara", "Pañcamakāra (the five 'M's) and their interpretations",
      "The 'five Ms' of Kaula/Vama rites: madya (wine), mamsa (meat), matsya (fish), mudra (parched grain or gesture) and maithuna (sexual union); texts present literal, substituted and symbolic readings, and most contemporary practice is substitutive or inner.",
      {"Literal (Vamachara)": "Rare; historically associated with some Kaula circles; legal and ethical limits apply.", "Substitutes (Dakshinachara)": "Coconut water or red-coloured liquids for madya; ginger/red radish/ salt for mamsa; red or white radish, eggplant for matsya; parched rice or beans for mudra; flower/ offering for maithuna.",
       "Inner (Yogic) meanings": {"Madya": "The nectar flowing from the Sahasrara", "Mamsa": "Restraint of speech (mam = 'my', sa = 'for'... a pun) ", "Matsya": "The breaths in Ida and Pingala (two fish)", "Mudra": "Control of mind / the 'seal' of non-attachment", "Maithuna": "Union of Kundalini-Shakti with Shiva at the Sahasrara"},
       "Sources": "Kularnava, Mahanirvana (ch.5), Kaula Upanishad, Tantraloka; and Woodroffe's essays.",
       "Ethical note": "Consent, safety and legality are central; no practice here is endorsed or instructed; coercive or abusive practice under the name of Tantra is harmful and not sanctioned by the texts' own ethics."},
      aliases=["five Ms", "five makaras", "panchamakar", "pancha makara"], tags=["kaula", "vamachara", "symbolism"], related=["kaula", "vamachara", "acharas-seven", "chakra-puja"], sources=["woodroffe-principles", "white-2003", "padoux-2017"], confidence="established"),

    E("acharas-seven", "The seven Ācāras (paths of conduct) of Kularnava",
      "A ladder of modes of practice culminating in Kaula: Vedachara, Vaishnavachara, Shaivachara, Dakshinachara, Vamachara, Siddhantachara, Kaulachara; each is an ascending refinement of ritual and understanding.",
      {"Hierarchy": ["Vedachara (Vedic ritual)", "Vaishnavachara (devotion to Vishnu)", "Shaivachara (Shaiva practice)", "Dakshinachara (right-hand tantric worship)", "Vamachara (left-hand; transgressive/ symbolic)", "Siddhantachara (knowledge/ perfection)", "Kaulachara (the highest: spontaneous, non-dual)"],
       "Divisions": "Pashu (animal/bound), Vira (hero), Divya (divine) bhavas are applied to the middle and top levels.", "Source": "Kularnava Tantra (2.7-8), Mahanirvana, Kaulavalinirnaya."},
      aliases=["seven acharas", "sapta achara", "vedachara vaishnavachara"], tags=["achara", "kaula"], related=["kularnava-tantra", "bhavas-three", "vamachara"], sources=["kularnava", "woodroffe-principles"], confidence="variant"),

    E("bhavas-three", "Pashu, Vira and Divya bhava (three temperaments)",
      "A threefold classification of practitioners: pashu (bound, ordinary, following rules), vira (heroic, willing to face transgressive practices) and divya (divine, spontaneous and free); the schema is used in Kaula texts to define who may undertake which rites.",
      {"Pashu": "Ritual-bound; Dakshinachara (right-hand worship).", "Vira": "Heroic, disciplined; Vamachara (as defined by texts).", "Divya": "Realised; beyond injunction; Kaulachara.", "Use": "Traditional means of qualifying students; modern readers should treat it as a descriptive typology, not a status ranking."},
      aliases=["pashu bhava", "vira bhava", "divya bhava", "pashu vira divya"], tags=["bhava", "kaula"], related=["acharas-seven", "kaula"], sources=["woodroffe-principles", "padoux-2017"], confidence="variant"),

    E("vamachara", "Vāmācāra and Dakṣiṇācāra (left- and right-hand paths)",
      "Dakshinachara (right-hand) is orthodox Tantric worship avoiding transgressive substances; Vamachara (left-hand; 'vama' also = 'woman', 'reversed') uses transgressive elements (the five Ms) in controlled ritual; the terms are Kaula labels used mostly by outsiders in the colonial period.",
      {"Dakshinachara": "Worship with offerings of flowers, incense; permitted to householders; Brahmanical.", "Vamachara": "Ritual including the five Ms, cremation-ground practice; rare and secretive.", "Scholars' comment": "The 'left/right' dichotomy is simplified; many lineages combine both.", "Safety": "Not recommended for the untrained; legal limits apply."},
      aliases=["left hand path", "right hand path", "vama marga", "dakshina marga"], tags=["vamachara", "kaula"], related=["panchamakara", "acharas-seven", "bhavas-three"], sources=["white-2003", "urban-2003"], confidence="variant"),

    E("smashana-sadhana", "Śmaśāna-sādhanā and Śava-sādhanā (cremation-ground practices)",
      "Cremation-ground (smashana) practices appear in Kapalika, Bhairava and Kali traditions as a way of confronting death and transcending fear; descriptions in popular literature are heavily sensationalised, and real practice (where it exists) is typically symbolic, rare and legally sensitive.",
      {"History": "The Kapalika vow (mahavrata) and Vidyapitha texts include cremation-ground rites; Ramakrishna's Tantric sadhana is described in Kali's Child (Kripal).", "Modern context": "Some Bengali and Assamese lineages preserve symbolic forms; Aghori practice in Varanasi is also documented.",
       "Safety and legality": "Touching human remains, trespassing in burial grounds or harming animals is illegal and unsafe; this server does not provide procedures."},
      aliases=["shava sadhana", "smashan sadhana", "cremation ground sadhana"], tags=["smashana", "ethics"], related=["aghora", "kapalika", "kali-cults", "bhairava-tantras"], sources=["white-2003", "kripal-1995"], confidence="established"),

    E("kumari-puja", "Kumārī-pūjā (worship of a young girl as the Goddess)",
      "A ritual in Bengal and Nepal in which a prepubescent girl is worshipped as a living form of the Goddess; the Nepalese Kumari tradition and the Durga Puja Kumari rite (e.g. Belur Math's Kumari Puja) are well-known; contemporary debate concerns child welfare, education and consent.",
      {"Bengal": "Belur Math (Ramakrishna Mission) performs Kumari Puja on Navaratri's Ashtami/Navami.", "Nepal": "Royal Kumari of Kathmandu (Newar Buddhist-Shakta), chosen by Shakya caste; modern reforms ensure schooling.", "Principle": "Worship of the virgin Goddess; seen in Tantra as the Shakti in her purest form.", "Contemporary": "Child-protection standards require that children be safe, educated and not exploited."},
      aliases=["kumari worship", "kumari puja", "living goddess"], tags=["puja", "goddess"], related=["shakta-tantra", "navaratri", "bengal-tantra"], sources=["mcdaniel-2004"], confidence="established"),

    E("chandi-path", "Chandi Pāṭha (recitation of the Devi Mahatmya)",
      "The ritual recitation of the 700 verses of the Devi Mahatmya in 13 chapters, with preliminary limbs (Kavacha, Argala, Kilaka, Ratri Sukta, Navarna mantra) and concluding Rahasyas; performed in Navaratri and for protection.",
      {"Structure": ["Preliminary: Devi Kavacha, Argala Stotra, Kilaka Stotra, Navarna japa, Ratri Sukta", "Main: 13 chapters in three 'charitras' (Madhu-Kaitabha, Mahishasura, Shumbha-Nishumbha)", "Closing: Devi Sukta, Rahasya texts (Pradhanika, Vaikritika, Murti), Kshama prarthana"], "Alternate forms": "Sampata (with additional mantra), Satachandi (100 recitations) and Sahasrachandi (1000) with homa.",
       "Texts": "Devi Mahatmya (Markandeya Purana 81-93); Durga Saptashati commentaries (Bhaskararaya's Guptavati)."},
      aliases=["durga saptashati path", "chandi path", "saptashati recitation"], tags=["devi-mahatmya", "durga"], related=["devi-mahatmya", "navarna-mantra", "navaratri"], sources=["kinsley-1997", "mcdaniel-2004"], confidence="established"),

    E("vbt-dharanas", "The 112 dharanas of the Vijnana Bhairava Tantra",
      "A list of 112 techniques of attention (dharana) taught by Bhairava to Bhairavi, which include focusing on the breath's pauses, the sense of 'I', the space between thoughts, intense emotion, music, gaze, touch or the sound 'a'; widely used today as meditation instruction.",
      {"Examples": ["Attention to the gap between inhalation and exhalation (vv. 24-27)", "Pausing in the 'dvadashanta' (the point twelve fingers beyond the breath)", "Dwelling on the 'I' in the heart", "Attending to the origin of thought", "Sound: the sound of a drum, a bell, a river; the mantra 'Om' dissolving into silence", "Gazing at a flame; looking at an empty sky", "Experiencing extreme joy or sorrow as the form of consciousness"],
       "Principle": "Any experience can become a doorway to the Absolute; no ritual is required.",
       "Translations": "Singh (1979); Lakshmanjoo; Wallis, Tantra Illuminated (2012); others."},
      aliases=["112 dharanas", "vijnana bhairava techniques", "112 meditation techniques", "Bhairava dharanas"], tags=["meditation", "kashmir"], related=["vijnana-bhairava-tantra", "trika", "spanda"], sources=["singh-vbt", "lakshmanjoo-1985", "wallis-2012"], confidence="established"),

    E("samaya-vows", "Samaya vows in Vajrayana (14 root downfalls)",
      "A Vajrayana practitioner takes vows (samaya) at empowerment and seeks to avoid fourteen 'root downfalls' (Je Tsongkhapa's Gelug listing); breaking them is said to obstruct progress and can be repaired by Vajrasattva practice and confession.",
      {"The fourteen (paraphrased; wording varies)": ["1 Disparaging the vajra master", "2 Transgressing the Buddha's instructions", "3 Showing anger to vajra siblings", "4 Abandoning love for beings", "5 Abandoning bodhicitta", "6 Disparaging the doctrines of sutra or tantra (own or others')",
                                                    "7 Revealing secrets to the unripe", "8 Harming or despising one's own aggregates (body)", "9 Rejecting emptiness / the nature of reality", "10 Befriending malicious people", "11 Failing to remember emptiness", "12 Causing faithful ones to lose faith",
                                                    "13 Neglecting the tantric commitments", "14 Disparaging women"],
       "Repair": "Vajrasattva 100-syllable mantra (see hundred-syllable-mantra), confession, renewal of vows."},
      aliases=["samaya", "tantric vows", "fourteen downfalls", "root downfalls"], tags=["buddhist", "vows"], related=["buddhist-abhisheka-four", "vajrasattva", "hundred-syllable-mantra"], sources=["snellgrove-1987", "davidson-2002"], confidence="variant"),

    E("generation-completion-stage", "Generation stage and completion stage",
      "The two core phases of Anuttarayoga tantra: in the generation stage (utpattikrama; kyerim) the practitioner imagines the self as the deity in its mandala; in the completion stage (sampannakrama; dzogrim) the practitioner works with subtle winds, channels and drops to realise clear light and union.",
      {"Generation": "Emptiness meditation, appearance as the deity, divine pride, recitation of mantra, 'ordinary death, bardo and rebirth' transformed into the three bodies.", "Completion": "With signs (tummo, illusory body) and without signs (Mahamudra, Dzogchen).", "Source": "Guhyasamaja (Nagarjuna's five stages), Chakrasamvara, Hevajra, Kalachakra."},
      aliases=["utpattikrama", "sampannakrama", "kyerim", "dzogrim", "deity yoga"], tags=["buddhist", "practice"], related=["vajrayana", "guhyasamaja-tantra", "six-yogas-naropa"], sources=["snellgrove-1987", "wayman-1977"], confidence="established"),

    E("six-yogas-naropa", "The Six Yogas of Naropa",
      "A set of completion-stage practices transmitted from Tilopa through Naropa to the Kagyu tradition: tummo (inner heat), gyulu (illusory body), milam (dream yoga), osel (clear light), bardo (intermediate state), and phowa (transference of consciousness); sometimes with karmamudra.",
      {"Tummo": "Inner heat through breath and visualisation; basis for the 'Repa' cotton-clad yogis.", "Gyulu": "Illusory body: seeing the world as illusion.", "Milam": "Dream yoga: lucid awareness in dreams.", "Osel": "Clear light: deep sleep awareness.", "Bardo": "Training for the between-state after death.", "Phowa": "Transference at death; taught under a teacher's guidance.",
       "Sources": "Kagyu lineage texts; Tsongkhapa's Six Yogas; Garma Chang's translation of Milarepa; Glenn Mullin's translations."},
      aliases=["six yogas", "naropa six dharmas", "tummo", "dream yoga", "phowa"], tags=["buddhist", "completion-stage"], related=["naropa", "generation-completion-stage", "mahamudra"], sources=["snellgrove-1987", "davidson-2002"], confidence="established"),

    E("mahamudra", "Mahāmudrā ('Great Seal')",
      "The Kagyu and Gelug meditation of non-dual awareness: all phenomena are the 'seal' of emptiness-awareness; Tilopa's Ganges Mahamudra and Saraha's Doha are classics.",
      {"Three approaches": "Sutra Mahamudra, Tantra Mahamudra, Essence Mahamudra.", "Tradition": "Tilopa → Naropa → Marpa → Milarepa → Gampopa.", "Practice": "Calm-abiding (shamatha), insight (vipashyana), pointing-out instruction."},
      aliases=["mahamudra", "great seal", "phyag chen"], tags=["buddhist", "kagyu"], related=["six-yogas-naropa", "naropa", "dzogchen"], sources=["snellgrove-1987", "davidson-2002"], confidence="established"),

    E("dzogchen", "Dzogchen (the Great Perfection)",
      "The Nyingma and Bon teaching that the nature of mind is primordially pure and spontaneously present; practices are trekchö (cutting through) and tögal (leaping over), taught via direct introduction by a master.",
      {"Three series": "Mind series (sems sde), Space series (klong sde), Instruction series (man ngag sde).", "Texts": "Garab Dorje's 'Three Statements', Longchenpa's Seven Treasuries, Nyingma Gyubum.", "Lineage": "Garab Dorje → Manjushrimitra → Shri Singha → Padmasambhava/Vairotsana → Longchenpa...", "Link": "Parallel Bon Dzogchen tradition."},
      aliases=["dzogchen", "great perfection", "rdzogs chen", "trekchod", "togal"], tags=["buddhist", "nyingma", "bon"], related=["padmasambhava", "nyingma-gyubum", "mahamudra", "tibetan-bon"], sources=["snellgrove-1987"], confidence="established"),

    E("lamdre", "Lamdre ('Path and Fruit', Sakya)",
      "The central meditative system of the Sakya school, based on the Hevajra Tantra and transmitted from Virupa through Drogmi and Sachen Kunga Nyingpo; it unites the path (lam) with its fruition (dre) in a graded instruction.",
      {"Lineage": "Virupa → Krishnacharya → ... → Drogmi Shakya Yeshe → Sakya masters.", "Content": "Preliminaries, Hevajra empowerment, path of the 'three appearances', 'three continuums'."},
      aliases=["lam dre", "path and fruit"], tags=["buddhist", "sakya"], related=["hevajra-tantra", "virupa"], sources=["snellgrove-1987", "davidson-2002"], confidence="established"),

    E("ngondro", "Ngöndro (preliminary practices)",
      "The four foundations in Tibetan Vajrayana (especially Kagyu and Nyingma): refuge and prostrations, Vajrasattva purification, mandala offerings and guru yoga, each traditionally accumulated 100,000 times (111,111 in some counts).",
      {"Four preliminaries (after the 'four thoughts that turn the mind')": ["Refuge and bodhicitta with 100,000 prostrations", "Vajrasattva 100-syllable mantra (100,000 recitations)", "Mandala offering (100,000)", "Guru yoga (100,000 mantra)"], "Purpose": "Purify obstacles and prepare for deity yoga."},
      aliases=["ngondro", "preliminary practices", "four foundations"], tags=["buddhist", "preliminary"], related=["vajrasattva", "hundred-syllable-mantra", "buddhist-abhisheka-four"], sources=["snellgrove-1987"], confidence="established"),

    E("tsog-ganachakra", "Tsog / Ganachakra (tantric feast offering)",
      "A Vajrayana communal offering ritual with consecrated food and drink offered to the guru-deity and shared, with songs and prayers; a counterpart to Hindu chakra-puja but usually using ordinary food and drink in a monastic or lay setting.",
      {"Timing": "10th and 25th days of the Tibetan lunar month (Guru Rinpoche and Dakini days).", "Offerings": "Meat and alcohol in some lineages, vegetarian substitutes in others; consecrated as nectar.", "Purpose": "Restores samaya, accumulates merit and wisdom."},
      aliases=["tsok", "ganachakra", "tsog offering"], tags=["buddhist", "ritual"], related=["chakra-puja", "samaya-vows"], sources=["snellgrove-1987", "davidson-2002"], confidence="established"),

    E("guru-yoga", "Guru yoga",
      "A devotional practice common to Vajrayana and some Hindu tantras in which the practitioner visualises the guru as the deity and receives blessing through devotion and mantra; considered the quickest path in Kagyu and Nyingma.",
      {"Steps": "Visualisation, prayer, receiving four empowerments in the form of light, merging; recitation of the lineage prayer or mantra (e.g. Vajra Guru).", "Hindu counterpart": "Guru Gita; 'guru as Shiva' contemplation in Kashmir Shaivism."},
      aliases=["guru yoga", "lama yoga"], tags=["buddhist", "devotion"], related=["guru-role", "vajra-guru-mantra", "ngondro"], sources=["snellgrove-1987"], confidence="established"),

    E("tantric-daily-practice", "A typical day of tantric practice (nitya karma)",
      "A schematic 'nitya karma': pre-dawn awakening and japa, bathing, sandhya (Gayatri), worship of the chosen deity (ishta-devata) with nyasa, japa and puja, study (svadhyaya), evening sandhya and concluding japa; tantric households add Ganapati puja, Kula-deity worship and tantric nyasa.",
      {"Typical sequence": ["Brahma-muhurta (about 1.5 hours before sunrise): awakening, guru-smarana, mantra", "Bath, achamana, sankalpa", "Sandhya vandana (Gayatri)", "Ishta-devata puja (nyasa, dhyana, japa, stotra)", "Svadhyaya (reading of scripture)", "Evening: sandhya, aarti, japa", "Night: surrender and silence"],
       "Flexibility": "Householders adapt the structure to circumstances; consistency matters more than length."},
      aliases=["daily sadhana", "nitya karma", "nitya puja"], tags=["daily-practice"], related=["puja-shodashopachara", "japa-types", "gayatri-mantra"], sources=["padoux-2017"], confidence="variant"),

    E("pilgrimage-pithas-practice", "Tantric pilgrimage and the 'pitha' circuit",
      "Tantric traditions of pilgrimage circuits: the 51 Shakti Pithas, the 12 Jyotirlingas, the 24 Pithas of Chakrasamvara (Buddhist), the Shaiva-Bhairava 'Ashta-Bhairava' circuits; the pilgrim identifies the body as the sacred geography.",
      {"Hindu": "51 pithas; Jyotirlingas; Kashmir's Amarnath; Kamakhya; Kalighat.", "Buddhist": "24 Pithas of the Chakrasamvara cycle (internal and external).", "Meaning": "Internalisation of pilgrimage as 'body as sacred field' (kshetra)."},
      aliases=["pilgrimage", "pitha yatra", "tantric pilgrimage"], tags=["pilgrimage"], related=["shakti-pithas", "kamakhya"], sources=["padoux-2017", "gray-2007"], confidence="variant"),
]
