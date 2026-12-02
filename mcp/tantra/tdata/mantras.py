"""Published mantra texts with provenance. IAST text is stored in entry['text'] and analysed by the analysis tools.

All texts here are widely published (Vedic samhitas, Upanishads, Puranas, Tantric manuals, canonical liturgies). Tantric mantras are
traditionally received through initiation; the presence of a text here is documentation, not authorisation or instruction.
"""
from .base import make

_E = make("mantra")

INIT_OPEN = "Open: Vedic/Puranic/devotional text recited widely without formal tantric initiation (some traditions restrict Vedic mantra recitation by custom)."
INIT_TANTRIC = "Traditionally given by a guru through diksha; study of the text is separate from authorised practice."
INIT_BUDDHIST = "Commonly recited by lay practitioners; deity-yoga practices behind it need empowerment (abhisheka) from a lama."


def M(id, title, text, deity, tradition, source, meaning=None, purpose=None, initiation=INIT_OPEN, variants=None, aliases=(), related=(), sources=(), confidence="established", notes=None, tags=(), extra=None):
    facts = {"Text (IAST)": text, "Deity": deity, "Tradition": tradition, "Source": source}
    if meaning:
        facts["Meaning"] = meaning
    if purpose:
        facts["Traditional purpose"] = purpose
    facts["Initiation status"] = initiation
    if variants:
        facts["Variants"] = variants
    if extra:
        facts.update(extra)
    d = _E(id, title, meaning or f"{title}: a published mantra of {deity}.", facts, aliases=aliases, tags=("mantra",) + tuple(tags), related=related, sources=sources, confidence=confidence, notes=notes)
    d["text"] = text
    return d


ENTRIES = [
    # ---------------- Vedic
    M("gayatri-mantra", "Gāyatrī Mantra (Sāvitrī)", "oṃ bhūr bhuvaḥ svaḥ | tat savitur vareṇyaṃ | bhargo devasya dhīmahi | dhiyo yo naḥ pracodayāt ||",
      "Savitr (the Sun as stimulator) / Gayatri", "Vedic (Rig Veda 3.62.10) with the Vyahritis", "Rig Veda 3.62.10; Yajur Veda 36.3; Taittiriya Aranyaka",
      "'We meditate on the excellent splendour of the divine Savitr; may he stimulate our thoughts.'",
      "Daily sandhya (dawn, noon, dusk); 'mother of the Vedas'; invoked for clarity of mind.",
      variants="The 'Gayatri' formulae for other deities use the same meter with 'vidmahe ... dhimahi ... pracodayat' (see deity-gayatris).",
      aliases=["Gayatri", "Savitri Mantra"], related=["gayatri-devi", "deity-gayatris", "vyahritis"], sources=["padoux-2011"], tags=["vedic"]),

    M("mahamrityunjaya-mantra", "Mahāmṛtyuñjaya (Tryambaka) Mantra", "oṃ tryambakaṃ yajāmahe sugandhiṃ puṣṭivardhanam | urvārukam iva bandhanān mṛtyor mukṣīya māmṛtāt ||",
      "Rudra / Tryambaka (Shiva)", "Vedic (Rig Veda 7.59.12) and Shaiva", "Rig Veda 7.59.12; Yajur Veda 3.60; Taittiriya Samhita 1.8.6",
      "'We worship the Three-eyed fragrant one who nourishes; may he free us from death like a cucumber from its stalk, not from immortality.'",
      "Healing, protection, long life, spiritual liberation; used in Shaiva and Shakta contexts.",
      variants="Tantric form: oṃ hrauṃ jūṃ saḥ oṃ bhūr bhuvaḥ svaḥ oṃ tryambakaṃ ... svaḥ bhuvaḥ bhūḥ oṃ saḥ jūṃ hrauṃ oṃ (Mrityunjaya sandhi, various)",
      aliases=["Tryambaka Mantra", "Rudra Mantra", "MMJ"], related=["mahamrityunjaya-shiva", "jum-sah-bija", "netra-tantra"], sources=["sanderson-2009"], tags=["vedic", "shiva", "healing"]),

    M("namah-shivaya", "Namaḥ Śivāya (Pañcākṣara) and Oṃ Namaḥ Śivāya (Ṣaḍakṣara)", "oṃ namaḥ śivāya",
      "Shiva", "Vedic (Shri Rudram) and Shaiva", "Taittiriya Samhita 4.5.8 (Shri Rudram): 'namaḥ śivāya ca śivatarāya ca'; Shaiva Agamas; Tirumantiram",
      "'Salutations to Shiva'; each of the five syllables na-maḥ-śi-vā-ya is traditionally linked to the five elements (earth, water, fire, air, ether).",
      "Most widely used Shaiva mantra; Panchakshara = 5 syllables, with Om = Shadakshara.",
      variants="Panchakshara without Om: namaḥ śivāya; Tamil 'Namasivaya'; Tantric Panchakshari in Shaiva Siddhanta with bija prefixes.",
      aliases=["Panchakshari", "Panchakshara", "Shadakshara Shiva", "Om Namah Shivaya", "Namah Shivaya"], related=["pancha-bhuta-panchakshara", "shiva-panchavaktra"], sources=["sanderson-1988"], tags=["shiva", "vedic"]),

    M("narayana-ashtakshara", "Aṣṭākṣara (Oṃ Namo Nārāyaṇāya)", "oṃ namo nārāyaṇāya",
      "Vishnu / Narayana", "Vaishnava (Pancharatra, Sri Vaishnava)", "Narayana Upanishad; Ahirbudhnya Samhita; Sri Vaishnava mantra-rahasya",
      "'Obeisance to Narayana'; the eight syllables (counted with Om) are eight limbs of the Lord.",
      "Central Vaishnava mantra, given at initiation (samasrayana) in Sri Vaishnava tradition; Ramanuja's teaching.",
      aliases=["Ashtakshara", "Narayana Mantra", "Tirumantra"], related=["pancharatra", "dvadashakshara-vasudeva"], sources=["gonda-1977"], tags=["vaishnava"]),

    M("dvadashakshara-vasudeva", "Dvādaśākṣara (Oṃ Namo Bhagavate Vāsudevāya)", "oṃ namo bhagavate vāsudevāya",
      "Vishnu / Vasudeva", "Vaishnava (Bhagavata)", "Bhagavata Purana 4.8.54 (Dhruva's mantra); Pancharatra Samhitas",
      "'Obeisance to Lord Vasudeva' (12 syllables).", "Dhruva's mantra; Gaudiya, Pancharatra and Pushtimarga use.",
      aliases=["Dvadashakshara", "Vasudeva Mantra"], related=["narayana-ashtakshara", "pancharatra"], sources=["gonda-1977"], tags=["vaishnava"]),

    M("hare-krishna-mahamantra", "Hare Kṛṣṇa Mahāmantra", "hare kṛṣṇa hare kṛṣṇa kṛṣṇa kṛṣṇa hare hare | hare rāma hare rāma rāma rāma hare hare ||",
      "Krishna / Rama (Vishnu)", "Vaishnava (Gaudiya and others)", "Kali-Santarana Upanishad (Krishna Yajurveda); Chaitanya Charitamrita",
      "'O Hari (Radha), O Krishna, O Rama': 16 words/32 syllables; Gaudiya tradition understands it as invocation of Radha-Krishna.",
      "Sankirtana chanting in the Kali Yuga; Chaitanya movement.", aliases=["Maha Mantra", "Hare Krishna"], related=["rama-taraka"], sources=["gonda-1977"], tags=["vaishnava"]),

    M("rama-taraka", "Rāma Tāraka and Rāma Ṣaḍakṣara", "rāṃ rāmāya namaḥ",
      "Rama (Vishnu)", "Vaishnava / Rama cult", "Rama-Rahasya Upanishad; Rama Tapaniya Upanishad; Mantra Mahodadhi",
      "'Obeisance to Rama' with the seed 'Rāṃ'; Shadakshara (6 syllables).",
      "Tulsidas and Samartha Ramdas traditions; widely chanted; Taraka ('saving') mantra.", variants="Samartha Ramdas: 'śrī rāma jaya rāma jaya jaya rāma' (13 syllables).",
      aliases=["Rama Shadakshara", "Rama Mantra", "Taraka Mantra"], related=["hare-krishna-mahamantra"], sources=["gonda-1977"], tags=["vaishnava"]),

    M("gopala-mantra", "Gopāla Aṣṭādaśākṣara (18-syllable Krishna mantra)", "klīṃ kṛṣṇāya govindāya gopījanavallabhāya svāhā",
      "Krishna / Gopala", "Vaishnava (Gaudiya, Pushtimarga) and Tantric", "Gopalatapani Upanishad; Mantra Mahodadhi; Gautamiya Tantra",
      "Klīṃ (Kama-bija) + 'Krishna, Govinda, beloved of the gopis' + svāhā; 18 syllables.",
      "Primary initiation mantra of the Gaudiya tradition (Kama-gayatri accompanies it).", initiation=INIT_TANTRIC,
      aliases=["Ashtadashakshara", "Gopala Mantra", "Krishna Mantra"], related=["klim-bija", "hare-krishna-mahamantra"], sources=["mantra-mahodadhi"], tags=["vaishnava"]),

    M("ganapati-mantra", "Gaṇapati Mūla Mantra", "oṃ gaṃ gaṇapataye namaḥ",
      "Ganapati", "Pan-Hindu / Ganapatya", "Ganapati Atharvashirsha; Mudgala Purana; Mantra Mahodadhi",
      "'Om, obeisance to Ganapati' with the seed 'Gaṃ'.", "Removal of obstacles; opening of all rites and studies.",
      aliases=["Ganesha Mantra", "Gam Ganapataye Namah"], related=["ganapati", "gam-bija"], sources=["mantra-mahodadhi"], tags=["ganesha"]),

    M("hanuman-mantra", "Hanumān Mantra and Gāyatrī", "oṃ hanumate namaḥ",
      "Hanuman", "Vaishnava / Rama-bhakti", "Hanuman Tantra; Mantra Mahodadhi; Tulsidas's Hanuman Chalisa (devotional)",
      "'Obeisance to Hanuman'.", "Strength, courage, protection.",
      variants="Gayatri: oṃ āñjaneyāya vidmahe vāyuputrāya dhīmahi tanno hanumat pracodayāt",
      aliases=["Hanuman Mula Mantra"], related=["hanuman", "deity-gayatris"], sources=["mantra-mahodadhi"], tags=["hanuman"]),

    M("narasimha-mantra", "Narasiṃha Anuṣṭubh Mantra (Mantrarāja)", "ugraṃ vīraṃ mahāviṣṇuṃ jvalantaṃ sarvatomukham | nṛsiṃhaṃ bhīṣaṇaṃ bhadraṃ mṛtyumṛtyuṃ namāmyaham ||",
      "Narasimha", "Vaishnava (Pancharatra, Sri Vaishnava)", "Narasimha Purana; Narasimha Tapaniya Upanishad; Mantra Mahodadhi",
      "'I bow to Nrisimha, fierce, heroic, great Vishnu, blazing, facing all sides, terrible, auspicious, death of death.'",
      "Protection from fear and harm; this is the Mantraraja of Narasimha.",
      aliases=["Narasimha Mantraraja", "Ugram Viram"], related=["narasimha", "kshraum-bija"], sources=["mantra-mahodadhi"], tags=["vaishnava", "protection"]),

    M("dhanvantari-mantra", "Dhanvantari Mantra", "oṃ namo bhagavate vāsudevāya dhanvantaraye amṛtakalaśahastāya sarvāmayavināśanāya trailokyanāthāya śrīmahāviṣṇave svāhā",
      "Dhanvantari (Vishnu)", "Vaishnava / Ayurveda", "Bhagavata Purana (8.8); Ayurvedic tradition",
      "Invocation of Dhanvantari, holder of the pot of nectar, destroyer of all diseases.", "Health; used by Ayurvedic physicians.", aliases=["Dhanvantari Mula Mantra"], sources=["gonda-1977"], tags=["healing", "ayurveda"], confidence="variant"),

    M("deity-gayatris", "The Gāyatrī formulae of the deities", "oṃ tatpuruṣāya vidmahe mahādevāya dhīmahi tanno rudraḥ pracodayāt",
      "Various (Shiva, Vishnu, Durga, Lakshmi, Kali, Ganesha, Surya, Sarasvati, Hanuman)", "Puranic / Tantric", "Maha Narayana Upanishad; Gayatri Tantra; Puranic hymns",
      "Pattern 'X vidmahe Y dhimahi tanno Z pracodayat' ('We know X, we meditate on Y; may Z inspire us').", "Short, meditative deity invocations.",
      variants={"Shiva": "oṃ tatpuruṣāya vidmahe mahādevāya dhīmahi tanno rudraḥ pracodayāt", "Vishnu": "oṃ nārāyaṇāya vidmahe vāsudevāya dhīmahi tanno viṣṇuḥ pracodayāt", "Durga": "oṃ girijāyai vidmahe śivapriyāyai dhīmahi tanno durgā pracodayāt",
                "Lakshmi": "oṃ mahālakṣmyai vidmahe viṣṇupatnyai dhīmahi tanno lakṣmīḥ pracodayāt", "Kali": "oṃ kālikāyai vidmahe śmaśānavāsinyai dhīmahi tanno ghorā pracodayāt",
                "Ganesha": "oṃ ekadantāya vidmahe vakratuṇḍāya dhīmahi tanno dantiḥ pracodayāt", "Surya": "oṃ bhāskarāya vidmahe divākarāya dhīmahi tanno sūryaḥ pracodayāt",
                "Sarasvati": "oṃ sarasvatyai vidmahe brahmapatnyai dhīmahi tanno devī pracodayāt", "Hanuman": "oṃ āñjaneyāya vidmahe vāyuputrāya dhīmahi tanno hanumat pracodayāt"},
      aliases=["Gayatri variants", "Shiva Gayatri", "Vishnu Gayatri", "Durga Gayatri", "Kali Gayatri", "Lakshmi Gayatri", "Surya Gayatri"], related=["gayatri-mantra"], sources=["padoux-2011"], tags=["gayatri"], confidence="variant",
      notes="These are meter-based adaptations of the Gayatri pattern and not part of the Rig Veda."),

    M("vyahritis", "The Vyāhṛtis (bhūr bhuvaḥ svaḥ) and Pranava-Gayatri formula", "oṃ bhūḥ oṃ bhuvaḥ oṃ svaḥ oṃ mahaḥ oṃ janaḥ oṃ tapaḥ oṃ satyam",
      "The seven worlds / Brahma", "Vedic / Upanishadic", "Taittiriya Upanishad 1.5; Gayatri japa preliminaries",
      "The 'utterances' naming the worlds: Bhur (earth), Bhuvah (atmosphere), Svah (heaven), plus Mahah, Janah, Tapah, Satyam.", "Prefix to Gayatri; used in pranayama and tarpana.",
      aliases=["Vyahriti", "Bhur Bhuvah Svah", "Seven Vyahritis"], related=["gayatri-mantra"], sources=["padoux-2011"], tags=["vedic"]),

    M("shanti-mantras", "Śānti Mantras (Pūrṇam adaḥ; Saha nāv avatu)", "oṃ pūrṇam adaḥ pūrṇam idaṃ pūrṇāt pūrṇam udacyate | pūrṇasya pūrṇam ādāya pūrṇam evāvaśiṣyate || oṃ śāntiḥ śāntiḥ śāntiḥ ||",
      "Brahman", "Upanishadic", "Isha / Brihadaranyaka Upanishad invocation; Taittiriya and Katha invocations",
      "'That is whole, this is whole; from the whole the whole arises; taking the whole from the whole, the whole remains.'", "Opening/closing invocations for study and rites; peace in the three realms (adhidaivika, adhibhautika, adhyatmika).",
      aliases=["Peace Mantra", "Purnam adah"], related=["gayatri-mantra"], sources=["padoux-2011"], tags=["vedic", "peace"]),

    M("guru-mantra-stotra", "Guru Stotra (Gururbrahmā)", "gurur brahmā gurur viṣṇur gurur devo maheśvaraḥ | guruḥ sākṣāt paraṃ brahma tasmai śrī-gurave namaḥ ||",
      "The Guru", "Pan-Indian (Skanda Purana, Guru Gita)", "Guru Gita (Skanda Purana, Uttara Khanda)", "'The guru is Brahma, Vishnu and Maheshvara; the guru is the supreme Brahman itself; to that guru, salutations.'",
      "Opening of study and worship; honouring the teacher.", aliases=["Guru Stotram", "Gurur Brahma"], related=["guru-role"], sources=["padoux-2011"], tags=["guru"]),

    # ---------------- Shakta / Tantric
    M("navarna-mantra", "Navārṇa (Cāmuṇḍā Navākṣarī) Mantra", "aiṃ hrīṃ klīṃ cāmuṇḍāyai vicce",
      "Chamunda / Durga (Mahasarasvati-Mahalakshmi-Mahakali)", "Shakta (Chandi Path tradition)", "Devi Mahatmya commentaries (Navarna Vidhi); Durga Saptashati Kilaka; Mantra Mahodadhi",
      "Three bijas (Aim for Mahasarasvati, Hrim for Mahalakshmi, Klim for Mahakali) + 'Chamunda' + 'vicce' ('you discern/ may you split').",
      "Core mantra of the Chandi Path; Navaratri japa.", initiation=INIT_TANTRIC,
      aliases=["Navarna", "Navakshari", "Chamunda Mantra", "Nav Arna"], related=["chamunda", "durga", "aim-bija", "hrim-bija", "klim-bija", "chandi-path"], sources=["mantra-mahodadhi", "kinsley-1997"], tags=["shakta", "durga"]),

    M("dakshinakali-mantra", "Dakṣiṇakālī Mantra (22-syllable)", "krīṃ krīṃ krīṃ hūṃ hūṃ hrīṃ hrīṃ dakṣiṇe kālike krīṃ krīṃ krīṃ hūṃ hūṃ hrīṃ hrīṃ svāhā",
      "Dakshinakali", "Shakta (Bengal Kali cult)", "Tantrasara of Krishnananda; Kalikulakramarcana; Mantra Mahodadhi",
      "Invocation of Kali (Dakshina) with the seeds krīṃ, hūṃ, hrīṃ repeated; the 22-syllable mantra is the best-known Kali Vidya.", "Primary Kali mantra of the Dakshinachara tradition.", initiation=INIT_TANTRIC,
      aliases=["Dakshina Kali Vidya", "Kali Mantra 22"], related=["kali-mahavidya", "krim-bija", "hum-bija", "hrim-bija"], sources=["tantrasara-krishnananda", "kinsley-1997"], tags=["kali"]),

    M("tara-mantra", "Tārā Mantra (Hindu)", "oṃ hrīṃ strīṃ hūṃ phaṭ",
      "Tara (Ugra Tara)", "Shakta (Bengal, Assam)", "Nila Tantra; Todala Tantra; Tantrasara of Krishnananda", "Four seeds 'hrīṃ strīṃ hūṃ phaṭ' prefixed with Om; the 'Tāra-mantra' of Ugra Tara.",
      "Worship of Tara (Tarapith tradition).", initiation=INIT_TANTRIC, aliases=["Ugra Tara Mantra", "Nila Sarasvati Mantra"], related=["tara-mahavidya", "strim-bija"], sources=["kinsley-1997"], tags=["tara"]),

    M("panchadashi-mantra", "Pañcadaśī (Fifteen-syllable) Mantra of Srividya", "ka e ī la hrīṃ ha sa ka ha la hrīṃ sa ka la hrīṃ",
      "Lalita Tripurasundari", "Shakta (Srividya, Kadi tradition)", "Vamakeshvara Tantra; Tantraraja; Lalitatrishati (nitya-names)",
      "Three kutas: Vagbhava (ka-e-ī-la-hrīṃ), Kamaraja (ha-sa-ka-ha-la-hrīṃ), Shakti (sa-ka-la-hrīṃ), whose letters are said to encode creation, preservation and dissolution; correspond to the three parts of the Sri Chakra and the three bodies.",
      "The principal mantra of Srividya; deity: Tripurasundari as Shri Vidya; Sri Chakra worship.", initiation=INIT_TANTRIC,
      variants="Hadi (ha-sa-ka-la-hrim) and Kadi (ka-e-i-la-hrim) forms exist; the Kadi version is given here.",
      aliases=["Panchadashi", "Panchadasakshari", "Sri Vidya mantra", "Kadi Vidya"], related=["shodashi-mantra", "srividya", "shodashi-mahavidya", "hrim-bija", "aim-bija"], sources=["brooks-1992", "tigunait-1998"], tags=["srividya"]),

    M("shodashi-mantra", "Ṣoḍaśī (Sixteen-syllable) Mantra", "ka e ī la hrīṃ ha sa ka ha la hrīṃ sa ka la hrīṃ śrīṃ",
      "Lalita Tripurasundari", "Shakta (Srividya)", "Vamakeshvara Tantra; Tantraraja; Lalitopakhyana", "Panchadashi + śrīṃ (the 'sixteenth' syllable): the Pancadashi becomes Shodashi in the final stage of initiation (Shodashi diksha).",
      "Advanced Srividya japa after Panchadashi.", initiation=INIT_TANTRIC, aliases=["Shodashi", "Shodashakshari"], related=["panchadashi-mantra", "shrim-bija", "shodashi-mahavidya"], sources=["brooks-1992"], tags=["srividya"]),

    M("bala-tripura-mantra", "Bālā Tripurasundarī Mantra (Aiṃ Klīṃ Sauḥ)", "aiṃ klīṃ sauḥ",
      "Bala Tripurasundari (child form of Lalita)", "Shakta (Srividya)", "Bala Tripura Sundari Vidya; Nityashodashikarnava", "Three bijas: aiṃ (Vak), klīṃ (Kama), sauḥ (Para) — the 'Bala Trikuta'.",
      "Preliminary Srividya mantra given before Panchadashi; the 'Bala Mantra'.", initiation=INIT_TANTRIC, aliases=["Bala Mantra", "Bala Tripura Sundari", "Bala Vidya"], related=["aim-bija", "klim-bija", "sauh-bija", "srividya"], sources=["brooks-1992", "tigunait-1998"], tags=["srividya"]),

    M("sarasvati-bija-mantra", "Sarasvatī Mantra", "oṃ aiṃ sarasvatyai namaḥ",
      "Sarasvati", "Vedic/Puranic and Tantric", "Sarasvati Rahasya Upanishad; Mantra Mahodadhi", "'Obeisance to Sarasvati' with the Vagbhava seed.", "Study, speech, learning, arts.",
      aliases=["Saraswati Mantra", "Aim Sarasvatyai Namah"], related=["sarasvati-goddess", "aim-bija"], sources=["mantra-mahodadhi"], tags=["sarasvati"]),

    M("lakshmi-mantra", "Lakṣmī Mantra (Śrī Sūkta opening and bija form)", "oṃ śrīṃ hrīṃ śrīṃ kamale kamalālaye prasīda prasīda śrīṃ hrīṃ śrīṃ oṃ mahālakṣmyai namaḥ",
      "Lakshmi / Kamala", "Vaishnava / Shakta", "Shri Sukta (Rig Veda khila); Mantra Mahodadhi", "Invocation of Lakshmi seated on the lotus, to be gracious.", "Prosperity and auspiciousness.",
      aliases=["Mahalakshmi Mantra", "Kamala Mantra"], related=["kamala-mahavidya", "lakshmi-goddess", "shrim-bija"], sources=["mantra-mahodadhi"], tags=["lakshmi"]),

    M("navagraha-mantras", "Navagraha Bīja Mantras and traditional japa counts", "oṃ hrāṃ hrīṃ hrauṃ saḥ sūryāya namaḥ",
      "Nine planets (Surya, Chandra, Mangala, Budha, Guru, Shukra, Shani, Rahu, Ketu)", "Jyotisha-linked Mantra Shastra", "Navagraha Stotra; Brihat Parashara Hora Shastra (graha shanti); Mantra Mahodadhi",
      "Each planet has a three-seed (bija) mantra of the form 'X-ṃ X-ṃ X-ṃ saḥ'.", "Graha-shanti (pacification of planetary influence) in Jyotisha practice.",
      variants={"Surya (7000)": "oṃ hrāṃ hrīṃ hrauṃ saḥ sūryāya namaḥ", "Chandra (11000)": "oṃ śrāṃ śrīṃ śrauṃ saḥ candrāya namaḥ", "Mangala (10000)": "oṃ krāṃ krīṃ krauṃ saḥ bhaumāya namaḥ",
                "Budha (4000)": "oṃ brāṃ brīṃ brauṃ saḥ budhāya namaḥ", "Guru (19000)": "oṃ grāṃ grīṃ grauṃ saḥ gurave namaḥ", "Shukra (16000)": "oṃ drāṃ drīṃ drauṃ saḥ śukrāya namaḥ",
                "Shani (23000)": "oṃ prāṃ prīṃ prauṃ saḥ śanaiścarāya namaḥ", "Rahu (18000)": "oṃ bhrāṃ bhrīṃ bhrauṃ saḥ rāhave namaḥ", "Ketu (17000)": "oṃ strāṃ strīṃ strauṃ saḥ ketave namaḥ",
                "Total": "125,000 (the traditional graha-shanti total for all nine)"},
      aliases=["Navagraha Mantras", "Graha Bija Mantras", "Planet mantras"], related=["japa-counts-and-malas", "navagraha-table"], sources=["mantra-mahodadhi", "padoux-2011"], tags=["jyotisha", "graha"], confidence="variant",
      notes="Japa counts (e.g. Surya 7000) differ among almanacs; the 125,000 total is the common Jyotisha scheme."),

    M("murugan-shadakshara", "Ṣaḍakṣara of Subrahmaṇya/Murugan", "oṃ śaravaṇabhava",
      "Kartikeya / Murugan", "Tamil Shaiva", "Skanda Purana; Tamil Agamic tradition", "Six-syllable mantra (Sa-ra-va-ṇa-bha-va).", "Devotion to Murugan, protection.",
      aliases=["Saravana Bhava", "Shadakshara Skanda"], related=["kartikeya"], sources=["sanderson-1988"], tags=["skanda"]),

    M("dakshinamurti-mantra", "Medhā Dakṣiṇāmūrti Mantra", "oṃ namo bhagavate dakṣiṇāmūrtaye mahyaṃ medhāṃ prayaccha svāhā",
      "Dakshinamurti (Shiva)", "Shaiva (Agamic)", "Mantra Mahodadhi; Dakshinamurti Upanishad", "'Salutations to Lord Dakshinamurti; grant me intelligence.'", "Learning and wisdom.",
      aliases=["Medha Dakshinamurti"], related=["dakshinamurti"], sources=["mantra-mahodadhi"], tags=["shiva", "learning"], confidence="variant"),

    M("soham-hamsa", "Haṃsa / So'haṃ (ajapā mantra)", "so 'haṃ haṃsaḥ",
      "Self (Atman) as the breath", "Upanishadic, Tantric, Nath", "Isha Upanishad 16 ('so \'ham asmi'); Hamsa Upanishad; Goraksha Shataka and Hatha Yoga tradition",
      "So'ham = 'I am That'; Hamsa = 'swan' = breath: 'Ham' with exhalation, 'Sa' with inhalation (21,600 repetitions daily by the breath, Goraksha tradition).",
      "Ajapa japa: unrecited, continuous, breath-borne mantra.", variants="Reversal: 'Hamsa' (exhale ham, inhale sa) ↔ 'So'ham' (inhale so, exhale ham).",
      aliases=["Hamsa", "Soham", "Ajapa Mantra", "Hamsah"], related=["ajapa-japa", "ham-bija"], sources=["padoux-2011", "mallinson-singleton-2017"], tags=["breath", "ajapa"]),

    M("ham-kshah-etc", "Ṣaṭ-cakra bīja chain (Laṃ Vaṃ Raṃ Yaṃ Haṃ Oṃ)", "laṃ vaṃ raṃ yaṃ haṃ oṃ",
      "The chakras", "Kundalini Yoga", "Shatchakranirupana", "The six chakra seed syllables in ascending order: laṃ (Muladhara), vaṃ (Svadhisthana), raṃ (Manipura), yaṃ (Anahata), haṃ (Vishuddha), oṃ (Ajna).", "Chakra-bija japa and meditation.",
      aliases=["Chakra bija mantras", "Six chakra bijas"], related=["five-element-bijas", "chakra-system-overview"], sources=["woodroffe-serpent"], tags=["chakra"], confidence="traditional"),

    # ---------------- Buddhist and East Asian
    M("om-mani-padme-hum", "Oṃ Maṇi Padme Hūṃ", "oṃ maṇi padme hūṃ",
      "Avalokiteshvara (Chenrezig)", "Buddhist (Mahayana & Vajrayana)", "Karandavyuha Sutra; Mani Kabum (Tibetan)",
      "'Om, the jewel in the lotus, Hum'; the six syllables correspond to six realms, six perfections, six wisdoms (Tibetan tradition).",
      "Compassion; purification; the principal Tibetan mantra.", initiation=INIT_BUDDHIST, aliases=["Om Mani Padme Hum", "Mani Mantra", "Six-syllable mantra"], related=["avalokiteshvara", "hum-bija"], sources=["davidson-2002", "snellgrove-1987"], tags=["buddhist"]),

    M("om-tare-mantra", "Oṃ Tāre Tuttāre Ture Svāhā (Tara mantra)", "oṃ tāre tuttāre ture svāhā",
      "Tara (Buddhist)", "Buddhist (Vajrayana)", "Tara Tantra; Namastarya (21 Taras Praise)", "'Om, O Tara, liberator, swift one, hail!'; Tare frees from samsara, Tuttare from the eight fears, Ture grants true benefit.",
      "Compassionate protection; Green Tara practice.", initiation=INIT_BUDDHIST, aliases=["Tara Mantra", "Green Tara Mantra"], related=["tara-buddhist"], sources=["snellgrove-1987"], tags=["buddhist", "tara"]),

    M("vajra-guru-mantra", "Vajra Guru Mantra (Padmasambhava)", "oṃ āḥ hūṃ vajra guru padma siddhi hūṃ",
      "Padmasambhava (Guru Rinpoche)", "Vajrayana (Nyingma)", "Terma literature and Nyingma liturgies", "'Om Ah Hum' (body-speech-mind), 'Vajra Guru Padma' (the Master), 'Siddhi Hum' (accomplishment): the twelve-syllable mantra of the Guru.",
      "Devotion to Padmasambhava; removal of obstacles in the degenerate age.", initiation=INIT_BUDDHIST, aliases=["Guru Rinpoche Mantra", "Padmasambhava Mantra"], related=["padmasambhava"], sources=["snellgrove-1987"], tags=["buddhist", "nyingma"]),

    M("hundred-syllable-mantra", "Vajrasattva 100-syllable Mantra", "oṃ vajrasattva samayam anupālaya | vajrasattva tvenopatiṣṭha | dṛḍho me bhava | sutoṣyo me bhava | supoṣyo me bhava | anurakto me bhava | sarvasiddhiṃ me prayaccha | sarvakarmasu ca me cittaṃ śreyaḥ kuru hūṃ | ha ha ha ha hoḥ | bhagavan sarvatathāgata vajra mā me muñca vajrī bhava mahāsamayasattva āḥ hūṃ phaṭ",
      "Vajrasattva", "Vajrayana (all Tibetan schools)", "Guhyasamaja and Kriya/Yoga tantra liturgies; Ngondro practice", "A prayer for purification, restoration of samaya vows and keeping the deity's company.",
      "Purification practice in Ngondro (preliminaries); 100,000 recitations is standard.", initiation=INIT_BUDDHIST, aliases=["Vajrasattva Mantra", "Dorje Sempa 100 syllable"], related=["vajrasattva"], sources=["snellgrove-1987"], tags=["buddhist", "purification"]),

    M("heart-sutra-mantra", "Prajñāpāramitā Heart Sūtra Mantra", "oṃ gate gate pāragate pārasaṃgate bodhi svāhā",
      "Prajnaparamita", "Mahayana", "Heart Sutra (Prajñāpāramitāhṛdaya)", "'Gone, gone, gone beyond, gone altogether beyond: awakening, hail!'", "Recited widely across Mahayana traditions.",
      initiation=INIT_BUDDHIST, aliases=["Gate Gate", "Heart Sutra Mantra"], related=["vajrayana"], sources=["davidson-2002"], tags=["buddhist"]),

    M("manjushri-mantra", "Mañjuśrī Mantra", "oṃ a ra pa ca na dhīḥ",
      "Manjushri", "Vajrayana / Mahayana", "Manjushrimulakalpa; Namasamgiti traditions", "The syllables a-ra-pa-ca-na form the five-syllable Manjushri 'alphabet' (Arapacana) with Dhih (wisdom).", "Intelligence, debating, memory.",
      initiation=INIT_BUDDHIST, aliases=["Arapacana", "Arapachana Mantra"], related=["manjushri", "dhih-bija"], sources=["davidson-2002"], tags=["buddhist"]),

    M("medicine-buddha-mantra", "Medicine Buddha Mantra", "tadyathā oṃ bhaiṣajye bhaiṣajye mahābhaiṣajye bhaiṣajyasamudgate svāhā",
      "Bhaishajyaguru", "Mahayana / Vajrayana", "Bhaisajyaguru Sutra", "'Thus: Om, healing, healing, great healing, the arising of healing, hail!'", "Healing and relief from suffering.",
      initiation=INIT_BUDDHIST, aliases=["Bhaishajyaguru Mantra"], related=["medicine-buddha"], sources=["davidson-2002"], tags=["buddhist", "healing"]),

    M("shakyamuni-mantra", "Śākyamuni Mantra", "oṃ muni muni mahāmuniye svāhā",
      "Shakyamuni Buddha", "Vajrayana / Tibetan", "Tibetan sadhana tradition", "'Om, sage, sage, great sage, hail!'", "Devotion to the historical Buddha.",
      initiation=INIT_BUDDHIST, aliases=["Shakyamuni Buddha Mantra"], sources=["davidson-2002"], tags=["buddhist"]),

    M("kalachakra-mantra", "Kālacakra Daśākāra (ten-fold powerful) Mantra", "oṃ hāṃ kṣaḥ ma la va ra yaṃ svāhā",
      "Kalachakra", "Vajrayana (Kalachakra tradition)", "Kalachakra Tantra tradition; Tibetan liturgies", "The ten-syllable 'Dasakara' mantra; 'Namo Kalachakraya' versions exist.", "Kalachakra initiation and sadhana.",
      initiation=INIT_BUDDHIST, aliases=["Kalachakra Mantra", "Dashakara", "Ten Powerful"], related=["kalachakra-tantra"], sources=["davidson-2002"], tags=["buddhist"], confidence="variant",
      notes="Different sources give slightly different forms of this ten-fold mantra."),

    M("komyo-shingon", "Kōmyō Shingon (Mantra of Light)", "oṃ amogha vairocana mahāmudrā maṇi padma jvāla pravartaya hūṃ",
      "Mahavairocana / Amoghapasa (Fukukensaku)", "Shingon (Japan)", "Amoghapasa Kalparaja Sutra (Chinese/Japanese)", "'Om, unfailing Vairocana, Great Seal, jewel and lotus, set the light in motion, hum'; used to remove karmic obstacles and benefit the dead.",
      "Recited at funerals and memorial rites in Shingon.", initiation=INIT_BUDDHIST, variants="Japanese: On abokya beirochano makabodara mani handoma jinbara harabaritaya un",
      aliases=["Light Mantra", "Komyo Shingon"], related=["shingon"], sources=["abe-1999", "orzech-2011"], tags=["japan", "buddhist"]),

    M("dainichi-mantras", "Dainichi (Mahāvairocana) mantras of the two mandalas", "oṃ a vi ra hūṃ khaṃ",
      "Mahavairocana (Dainichi Nyorai)", "Shingon", "Mahavairocana Sutra (Garbhadhatu); Vajrasekhara (Vajradhatu)", "Taizokai: oṃ a vi ra hūṃ khaṃ (five-element seeds a-vi-ra-hūṃ-khaṃ); Kongokai: oṃ vajradhātu vaṃ.",
      "Core Shingon recitations.", initiation=INIT_BUDDHIST, variants={"Garbhadhatu (Taizokai)": "oṃ a vi ra hūṃ khaṃ (On abiraunken)", "Vajradhatu (Kongokai)": "oṃ vajradhātu vaṃ (On bazara datoban)"},
      aliases=["Dainichi Mantra", "On Abiraunken"], related=["two-mandalas", "shingon"], sources=["abe-1999"], tags=["japan"]),

    M("namokar-mantra", "Ṇamokāra / Navakāra Mantra (Jain)", "ṇamo arihaṃtāṇaṃ | ṇamo siddhāṇaṃ | ṇamo āiriyāṇaṃ | ṇamo uvajjhāyāṇaṃ | ṇamo loe savvasāhūṇaṃ",
      "The Five Supreme Beings (Arihants, Siddhas, Acharyas, Upadhyayas, Sadhus)", "Jain (Prakrit; Ardhamagadhi / Shauraseni)", "Shatkhandagama (invocation); Bhagavati Sutra; Mahanisitha",
      "'Salutations to the Arihants, the Siddhas, the Acharyas, the Upadhyayas, and all Sadhus.'", "The core Jain prayer; no deity is asked for favours.",
      aliases=["Navkar Mantra", "Panch Namaskar", "Namokar"], related=["jain-tantra"], sources=["goudriaan-gupta-1981"], tags=["jain"],
      notes="The text is in Prakrit; syllable counts will differ from Sanskrit-based analyses. Digambara and Svetambara versions differ slightly."),

    M("om-ah-hum", "Oṃ Āḥ Hūṃ (Three Vajras)", "oṃ āḥ hūṃ",
      "Buddha's Body, Speech and Mind", "Vajrayana", "Tantric liturgies; Nyingma and Kagyu practice", "The three syllables are the seeds of body (white Om at the forehead), speech (red Ah at the throat) and mind (blue Hum at the heart).",
      "Blessing and purification; part of many sadhanas.", initiation=INIT_BUDDHIST, aliases=["Om Ah Hum"], related=["pranava-om", "hum-bija"], sources=["snellgrove-1987"], tags=["buddhist"]),

    M("bon-mantra", "Bon Mantra (Oṃ Mātri Muye Sale Du)", "oṃ mātri muye sale du",
      "Tonpa Shenrab / Bon deities", "Bon", "Bon liturgical tradition", "The central Bon mantra, comparable in prominence to Om Mani Padme Hum; Bonpos chant it counterclockwise.", "Bon devotional recitation.",
      initiation=INIT_BUDDHIST, aliases=["Bon Mani"], related=["tibetan-bon"], sources=["snellgrove-1987"], tags=["bon"], confidence="variant"),
]
