"""Scriptures and treatises of Tantra (Shaiva, Shakta, Vaishnava, Buddhist, Jain, Nath, regional)."""
from .base import make

_E = make("text")


def T(id, title, tradition, period, summary, content=None, editions=None, importance=None, aliases=(), related=(), sources=(), confidence="established", notes=None, tags=()):
    facts = {"Tradition": tradition, "Date (approx.)": period}
    if content:
        facts["Content"] = content
    if editions:
        facts["Editions / translations"] = editions
    if importance:
        facts["Importance"] = importance
    return _E(id, title, summary, facts, aliases=aliases, tags=("text",) + tuple(tags) + (tradition.split()[0].lower(),), related=related, sources=sources, confidence=confidence, notes=notes)


ENTRIES = [
    # ---------------- Shaiva scriptural corpus
    T("agamas-28", "The 28 Siddhanta Agamas (Saivagama)", "Shaiva Siddhanta", "c. 6th-12th c.",
      "The core scriptural canon of Shaiva Siddhanta: ten Shivagamas and eighteen Rudragamas, transmitted (tradition) from Sadashiva through Shiva's five mouths.",
      "Ten Shiva Agamas: Kamika, Yogaja, Cintya, Karana, Ajita, Dipta, Sukshma, Sahasra, Amshuman, Suprabheda. Eighteen Rudra Agamas include Vijaya, Nishvasa, Svayambhuva, Anala, Vira, Raurava, Makuta, Vimala, Chandrajnana, Bimba, Prodgita, Lalita, Siddha, Santana, Sarvokta, Parameshvara, Kirana, Vatula (list varies by source).",
      "French Institute of Pondicherry (IFP) critical editions of Kiranatantra, Mrigendra, Matangaparameshvara, Nishvasa, Svayambhuva, Ajita and others.",
      "Basis of temple ritual in South India (Saiva Agamic priests) and of the Shaiva Siddhanta school.",
      aliases=["Siddhanta Agamas", "Shaivagamas", "28 Agamas"], related=["shaiva-siddhanta", "nishvasatattvasamhita", "kiranatantra", "somasambhupaddhati"], sources=["sanderson-1988", "brunner-somasambhupaddhati"], tags=["agama"],
      notes="Lists of the 18 Rudra Agamas vary; the number 28 is stable."),

    T("nishvasatattvasamhita", "Niśvāsatattvasaṃhitā", "Shaiva (Mantramarga)", "c. 450-700 CE (earliest datable Shaiva Tantra)",
      "The earliest surviving scripture of the Shaiva Mantramarga, preserved in a Nepalese palm-leaf manuscript (dated 810 CE); it teaches Pashupata-derived doctrine and tantric initiation.",
      "Mulasutra, Uttarasutra, Nayasutra, Guhyasutra, Dharmasutra; includes the Lokottara (supramundane) path.",
      "Critical edition by Dominic Goodall, Alexis Sanderson, Harunaga Isaacson et al. (IFP/EFEO, 2015, Vol. 1).",
      "Shows the transition from Atimarga to Mantramarga.",
      related=["shaivism-mantramarga", "pashupata"], sources=["sanderson-2009"], tags=["early"]),

    T("kiranatantra", "Kiraṇatantra", "Shaiva Siddhanta", "c. 8th-9th c.",
      "A Rudrabheda Siddhanta Agama in the form of Shiva's teaching to Garuda, with chapters on cosmology, temple construction and mantra; critically edited by Goodall.",
      None, "Goodall, Dominic. Bhatta Ramakantha's Commentary on the Kiranatantra, vol. 1 (IFP/EFEO, 1998).", None,
      related=["agamas-28"], sources=["sanderson-1988"], tags=["siddhanta"]),

    T("somasambhupaddhati", "Somaśambhupaddhati (Kriyakāṇḍakramāvalī)", "Shaiva Siddhanta", "11th c. (Somashambhu)",
      "The most important Siddhanta ritual manual (paddhati) in the Kashmiri tradition, with four volumes covering daily worship, initiation (diksha), installation and funeral rites.",
      "Volume I: nitya puja; II: diksha; III: pratishtha; IV: antyeshti.", "Brunner-Lachaux, Helene. Somasambhupaddhati, 4 vols., IFI Pondicherry, 1963-1998.",
      "The standard source for orthodox Saiva ritual; influenced South Indian Agamic manuals (Aghorashiva).",
      related=["shaiva-siddhanta", "agamas-28", "diksha-types"], sources=["brunner-somasambhupaddhati"], tags=["ritual", "manual"]),

    T("svacchanda-tantra", "Svacchandatantra (Svacchandabhairava)", "Shaiva (Mantrapitha/Bhairava)", "c. 7th-9th c.",
      "A major Shaiva Tantra centred on Svacchandabhairava (Aghora-Bhairava) with his consort Aghoreshvari; it is the source of the 'Aghora' and the nine-syllabled Svacchanda mantras and provides the basis for Kashmiri tantric ritual.",
      "Chapters (patalas) covering cosmology, mantra, mandala, initiation, yoga and the Kali-related cults.", "Kashmir Series of Texts and Studies edition with Kshemaraja's Uddyota commentary (1921-35).",
      "Mantra deity of Kashmiri Shaiva ritual; pivotal to Abhinavagupta's Tantraloka.",
      related=["shaivism-mantramarga", "bhairava-tantras", "netra-tantra"], sources=["sanderson-1988", "sanderson-2009"], tags=["bhairava"]),

    T("netra-tantra", "Netratantra (Mṛtyujit Bhaṭṭāraka)", "Shaiva (Mantrapitha)", "c. 9th c.",
      "The scripture of Amritesha/Mrityunjit (the 'conqueror of death'), with extensive mantra, healing and protective rituals; Kshemaraja wrote its main commentary (Uddyota).",
      "Mantra of the 'Triple-eyed' Amritesha-Bhairava; texts on netra (the eye of Shiva), kingship and protection.", "KSTS ed. with Uddyota (1926-39).",
      "Basis of Mahamrityunjaya-like worship in Kashmir Shaivism; includes the Mrityunjaya mantra tradition.",
      related=["svacchanda-tantra", "mahamrityunjaya-mantra"], sources=["sanderson-2009"], tags=["healing"]),

    T("malinivijayottara", "Mālinīvijayottara Tantra", "Shaiva (Trika)", "c. 7th-9th c.",
      "The scriptural authority most favoured by Abhinavagupta in the Tantraloka; a Trika text that teaches initiation, mantra, yoga and the rules of Malini; his Malinivijayavarttika comments on its first chapter.",
      "Chapters on initiation, yoga (including the 'Malinivijayottara yoga' of mantra, breath and the vyapti of Shiva), cosmology (tattvas) and the Trika goddesses.", "Vasudeva, Somadeva. The Yoga of the Malinivijayottaratantra (2004); KSTS edition (1922).",
      "Founding scripture of Trika for Abhinavagupta, who treats it as the highest authority.",
      aliases=["Malinivijaya Tantra", "Sri Purvasastra"], related=["trika", "tantraloka", "malini"], sources=["vasudeva-2004", "hanneder-1998"], tags=["trika"]),

    T("vijnana-bhairava-tantra", "Vijñānabhairava Tantra", "Shaiva (Trika/Kashmir)", "c. 8th c. (a fragment of the Rudrayamala, per tradition)",
      "A short text of 168 verses presenting 112 dharanas (centring techniques) for realising the Absolute by attending to breath, sense experience, the junction of states and mantra; widely read in modern Kashmir Shaivism.",
      "Dialogue of Bhairava and Bhairavi; 112 dharanas include: the pause between inhalation and exhalation (vv.24-27), sensory focus, space between thoughts, the sound of a bell, loving gaze, etc.", "Singh, Jaideva. Vijnanabhairava or Divine Consciousness (Motilal, 1979); Lakshmanjoo's commentary (Universal Shaiva Fellowship).",
      "The central practice manual of Trika as read today; basis of many modern meditation programmes.",
      aliases=["Vijnana Bhairava", "Bhairava-tantra (VBT)", "112 Dharanas"], related=["vbt-dharanas", "trika", "spanda"], sources=["singh-vbt", "lakshmanjoo-1985"], tags=["meditation", "dharana"]),

    T("tantraloka", "Tantrāloka (Abhinavagupta)", "Shaiva (Trika)", "c. 1000 CE",
      "Abhinavagupta's encyclopedic 37-chapter work on Trika Tantra: philosophy, mantra, upayas, initiation, the Kula ritual, Shaiva cosmology and yoga; Jayaratha's 13th-century commentary (Viveka) is essential.",
      "37 chapters (ahnikas): the opening chapters treat the Anupaya, Shambhava and Shakta means; later chapters cover Anava practices, time and space, tattvas, initiation, and the Kula ritual (ch. 29); the final chapters deal with festivals and conclusions.",
      "KSTS ed. Mukunda Rama Shastri, Madhusudan Kaul (1918-38); Gnoli's Italian translation (1972, 1999); partial English (Dupuche, Kula ritual ch.29, 2003); Lakshmanjoo recordings.",
      "The greatest synthesis of Shaiva tantra; defines Trika's 'Kaula' version.",
      aliases=["Tantraloka", "Tantraaloka", "Light on Tantra"], related=["abhinavagupta", "trika", "tantrasara", "four-upayas", "kaula"], sources=["abhinavagupta-tantraloka", "gnoli-1999", "dupuche-2003"], tags=["abhinavagupta"]),

    T("tantrasara", "Tantrasāra (Abhinavagupta)", "Shaiva (Trika)", "c. 1000 CE",
      "A prose summary of the Tantraloka by Abhinavagupta, in 22 chapters; it is the best introduction to his tantric system.",
      "22 chapters: introduction, cosmology, upayas, mantra, initiation, Kula, ritual.", "KSTS ed. (1918); English translations by H.N. Chakravarty and others.",
      "A concise manual of Trika.", related=["tantraloka", "abhinavagupta", "trika"], sources=["abhinavagupta-tantraloka", "muller-ortega-1989"], tags=["abhinavagupta"]),

    T("paratrimshika", "Parātrīśikā (Laghuvṛtti, Vivaraṇa)", "Shaiva (Trika)", "scripture + Abhinavagupta commentary c. 1000 CE",
      "A 36-verse section of the Rudrayamala with Abhinavagupta's long commentary (Paratrimshika Vivarana), explaining the goddess Para, the mantra 'Sauh' and the alphabet's divine order.",
      "A discourse on the 'Para' goddess: 'sauḥ' (Anuttara-bija), the Ardha-vimarsha of 'Aham', and the phonemes as Shakti.", "Singh, Jaideva. Paratrisika-Vivarana (Motilal, 1988).",
      "Key text for mantra-theory in Kashmir Shaivism.", related=["trika", "abhinavagupta", "matrika", "sauh-bija"], sources=["singh-paratrimshika", "padoux-1990"], tags=["mantra-theory"]),

    T("shiva-sutras", "Śiva Sūtras (Śivasūtra)", "Shaiva (Spanda/Trika)", "c. 9th c.",
      "77 (or 78) aphorisms revealed (tradition) to Vasugupta on Mahadeva mountain, in three chapters on the 'Shambhavopaya', 'Shaktopaya' and 'Anavopaya', ending 'Pratibhijnā'.",
      "Opening: 'Chaitanyam atma' (Consciousness is the Self). Well-known sutras: 1.1 'Chaitanyam atma', 1.2 'Jnanam bandhah' (limited knowledge is bondage), 2.1 'Chittam mantrah' (the mind is mantra).", "Singh, Jaideva. Siva Sutras (Motilal, 1979); Lakshmanjoo's Shiva Sutras: The Supreme Awakening (1977).",
      "Founding text of the Spanda school; widely read in Kashmir Shaivism.", aliases=["Shiva Sutra", "Siva Sutras"], related=["spanda", "spandakarikas", "trika"], sources=["singh-shivasutra", "dyczkowski-1987"], tags=["sutra"]),

    T("spandakarikas", "Spandakārikā (Spandakārikā of Vasugupta/Kallata)", "Shaiva (Spanda)", "c. 9th c.",
      "Roughly 50 verses on 'spanda': the subtle pulse of Shiva's creative consciousness, with practices of recognition at moments of intense emotion or transition.",
      None, "Singh, Jaideva. Spanda-Karikas (1980); Dyczkowski, The Doctrine of Vibration (1987).", "Core text of the Spanda school.", aliases=["Spanda Karikas", "Spanda Sutras"], related=["spanda", "shiva-sutras"], sources=["singh-spanda", "dyczkowski-1987"], tags=["spanda"]),

    T("shivadrishti", "Śivadṛṣṭi (Somananda)", "Shaiva (Pratyabhijna)", "c. 900-950 CE",
      "The first systematic treatise of the Pratyabhijna school, arguing for a monist Shaivism based on the 'recognition' of the world as Shiva; commented on by Utpaladeva.",
      None, "KSTS edition with Utpaladeva's Vrtti (ed. Madhusudan Kaul Shastri, 1934); see Torella and Nemec for studies.", None, related=["pratyabhijna", "somananda"], sources=["torella-2002"], tags=["pratyabhijna"]),

    T("ishvara-pratyabhijna", "Īśvarapratyabhijñākārikā (Utpaladeva)", "Shaiva (Pratyabhijna)", "c. 925-975 CE",
      "Utpaladeva's verses (with a vritti) on the recognition of the divine Self; the main philosophical text of Kashmir Shaivism; Abhinavagupta wrote two long commentaries (Vimarshini and Vivritivimarshini).",
      "Four chapters: Jnanadhikara, Kriyadhikara, Agamadhikara, Tattvasangrahadhikara.", "Torella, Raffaele. The Isvarapratyabhijnakarika of Utpaladeva (2002, Motilal).",
      "Seminal for Indian philosophy of consciousness.", aliases=["Isvarapratyabhijna", "IPK"], related=["pratyabhijna", "utpaladeva", "abhinavagupta"], sources=["torella-2002"], tags=["philosophy"]),

    T("pratyabhijnahrdayam", "Pratyabhijñāhṛdayam (Kṣemarāja)", "Shaiva (Pratyabhijna)", "early 11th c. (Kshemaraja, pupil of Abhinavagupta)",
      "Twenty sutras by Kshemaraja summarising the Pratyabhijna in prose, a classic introduction; 'Chitih svatantra vishvasiddhihetuh' is the first sutra.",
      None, "Singh, Jaideva. Pratyabhijnahrdayam: The Secret of Self-Recognition (Motilal, 1963); Lakshmanjoo's teaching on the text.", "The standard short introduction to Kashmir Shaiva philosophy.",
      related=["pratyabhijna", "kshemaraja"], sources=["singh-pratyabhijnahrdayam"], tags=["philosophy"]),

    T("kubjikamata", "Kubjikāmata Tantra", "Shaiva-Shakta (Kaula, Kubjika)", "c. 7th-10th c.",
      "The main scripture of the Western Kaula (Kubjika) tradition, teaching the goddess Kubjika, the 'crooked' form of kundalini, with a unique system of cakras and Kula lineage.",
      "Chapters on the cakras (including the 'five cakras' system, ch.14-16), the Kulakaulamantra, mandalas.", "Goudriaan and Schoterman, The Kubjikamatatantra: Kulalikamnaya Version (Leiden, 1988); Heilijgers-Seelen on the cakras (1994).",
      "Principal source of Kubjika's cult and the 'six aspects' (amnaya) doctrine.", related=["kubjika", "kaula"], sources=["dyczkowski-1988", "heilijgers-1994"], tags=["kaula"]),

    T("brahmayamala", "Brahmayāmala (Picumata)", "Shaiva (Vidyapitha)", "c. 7th c.",
      "A massive Yamala Tantra of the Vidyapitha, with Kapalika-Bhairava ritual and Yogini cults, among the earliest Kaula-like scriptures; influential on Tantric Buddhism, Tantrasadbhava, and the Kubjika tradition.",
      "Describes mandalas of Kali, Chandakapalini, the Nine Shaktis; vows of cremation grounds; rites with skulls.", "Hatley, The Brahmayamalatantra and Early Saiva Cult of Yoginis (PhD, 2007); critical edition in progress.",
      "Main early source of tantric Yogini worship.", aliases=["Picumata", "Brahma Yamala"], related=["bhairava-tantras", "yogini-cult"], sources=["hatley-brahmayamala"], tags=["yamala", "yogini"]),

    T("jayadrathayamala", "Jayadrathayāmala", "Shaiva-Shakta (Kali cults)", "c. 8th-10th c.",
      "A large Yamala text (four 'hexads' of 6000 verses each) of the Kali-cult (Kalikula) corpus; cited by Abhinavagupta and the Krama; central to understanding Kali worship in Kashmir.",
      None, "Partially edited; see Sanderson's articles on Kali cults.", None, related=["kali-cults", "bhairava-tantras"], sources=["sanderson-2009"], tags=["kali", "yamala"], confidence="established"),

    T("tantrasadbhava", "Tantrasadbhāva", "Shaiva-Shakta (Kula)", "c. 8th-10th c.",
      "A Vidyapitha-Kaula text concerned with Trika and Kali cult; a primary source on early Kali and Yogini worship.",
      None, None, None, related=["kali-cults", "kaula"], sources=["sanderson-2009"], tags=["kali"], confidence="variant"),

    T("kularnava-tantra", "Kulārṇava Tantra", "Shakta-Kaula", "c. 11th-14th c. (variable)",
      "The best-known Kaula Tantra in the Hindu Shakta tradition: 17 chapters in dialogue between Shiva and Devi on Kaula doctrine, guru, initiation, conduct, and the 'Kaula path' of enjoyment and liberation.",
      "Praise of the Kula Dharma; guru-disciple rules; 'kulachara' conduct; mantra; the ritual use of the five Ms; the 'Kaula way is difficult as walking on a sword's edge'.", "Taranatha Vidyaratna ed. (1917); Pandit, M.P. Kularnava Tantra (Ganesh & Co., 1965); Woodroffe's Tantrik Texts vol. 5.",
      "Often cited in Srividya, Kali, Kaula and Nath lineages.", aliases=["Kularnava"], related=["kaula", "panchamakara", "acharas-seven"], sources=["kularnava", "avalon-tantrik-texts"], tags=["kaula"]),

    T("mahanirvana-tantra", "Mahānirvāṇa Tantra", "Shakta (Bengal)", "late 18th c. (scholarly estimate)",
      "A popular Tantra in dialogue between Shiva and Devi on dharma for the Kali Yuga, stressing householder dharma, Brahman worship, mantra initiation and equal initiation of women; Woodroffe translated it in 1913.",
      "14 chapters: Brahman-worship, mantra initiation, Kula-worship, rules of marriage, dissolution of Kali Yuga.", "Avalon, Arthur (Woodroffe). Mahanirvana Tantra (1913); Rammohan Roy's circle used it for Brahmo-Tantra.",
      "A relatively late, 'reformed' Tantra that bridges Vedanta and Tantra, often misread as ancient.", aliases=["Mahanirvana", "Tantra of the Great Liberation"], related=["bengal-tantra", "woodroffe"], sources=["woodroffe-mahanirvana", "goudriaan-gupta-1981"], tags=["bengal"], confidence="variant"),

    T("tantrasara-krishnananda", "Bṛhat Tantrasāra (Kṛṣṇānanda Āgamavāgīśa)", "Shakta (Bengal)", "c. 16th-17th c.",
      "A compendium of Tantric ritual, mantra and rites compiled in Bengal by Krishnananda Agamavagisha; it quotes many Tantras and is the commonest handbook of Bengal Shakta practitioners.",
      "Chapters on diksha, mantra, puja (Kali, Tara, Chinnamasta and other Mahavidyas), yantras, mantra-purascharana.", "Many Bengali/Devanagari editions; no full critical English translation.",
      "A practical reference for Bengal Shakta ritual.", related=["bengal-tantra", "krishnananda-agamavagisha", "dasha-mahavidya"], sources=["tantrasara-krishnananda"], tags=["compendium"]),

    T("mantra-mahodadhi", "Mantramahodadhi (Mahīdhara)", "Mantra Shastra (Shakta/Vaishnava/Shaiva)", "1589 CE (Varanasi)",
      "A 25-chapter (taranga) encyclopedia of mantras and rites by Mahidhara, with his own commentary; it covers Ganapati, Surya, Vishnu, Hanuman, Narasimha, Shiva, Durga, Tripura, Bhairavi, Tara and Kali mantras with nyasa, yantra, japa, homa and the 'six rites'.",
      "25 tarangas (chapters) covering the mantras, nyasa, yantra, japa, homa and purascharana of many deities, with the opening chapters on mantra theory and the later ones on the six rites.",
      "Rai, Ram Kumar (trans.), Mantramahodadhi (Varanasi: Prachya Prakashan, 1992); Sanskrit editions with the Nauka commentary.",
      "A standard 16th-century Mantra Shastra compendium used widely by practitioners.", aliases=["Mantra Mahodadhi"], related=["mantra-theory-sources", "sharada-tilaka-text", "prapancasara-text"], sources=["mantra-mahodadhi"], tags=["compendium", "mantra"]),

    T("sharada-tilaka-text", "Śāradātilaka Tantra (Lakṣmaṇadeśikendra)", "Mantra Shastra", "c. 11th c.",
      "A 25-chapter manual of mantra, yantra and tantric worship, with theory of letters (Matrika), bija, mantra classification, nyasa, puja of Ganesha, Vishnu, Shiva, Surya, Durga, Tripura and others; Raghavabhatta's Padarthadarsha (1493 CE) is the main commentary.",
      "Opening chapters on the sound-cosmogony (Nada-Bindu-Kala), the letters (matrika) and mantra classification; later chapters give mantras, nyasa and puja for Ganapati, Vishnu, Shiva, Surya, Durga, Tripura and others.", "Avalon, Tantrik Texts vols. 16-17 (1933); Hindi translations; Sanskrit editions with Raghava Bhatta.",
      "A key theoretical and practical source of Mantra Shastra for the Shakta world.", aliases=["Sharada Tilaka", "Saradatilaka"], related=["mantra-mahodadhi", "matrika", "nada-bindu-kala"], sources=["sharada-tilaka", "avalon-tantrik-texts"], tags=["mantra-theory"]),

    T("prapancasara-text", "Prapañcasāra Tantra", "Mantra Shastra (Shakta)", "c. 10th-12th c. (attributed to Shankaracarya)",
      "A cosmogonic and ritual text attributed to Shankaracarya; it explains the cosmos as a manifestation of sound, the matrika and the mantras of Hrim, Shrim and Tripura, with a commentary by Padmapada (traditionally) and Raghava Bhatta.",
      "Chapters on creation from Shabda; letters of matrika; mantras of Hrim (Bhuvaneshvari), Tripura, Durga, Vishnu, Ganapati; yoga.", "Avalon, Tantrik Texts vols. 18-19 (1935); Hindi and Bengali translations.",
      "Important for Shakta mantra theory and the thought that Shankara was a tantric thinker (disputed).", aliases=["Prapancasara", "Prapanchasara"], related=["mantra-mahodadhi", "sharada-tilaka-text", "nada-bindu-kala"], sources=["prapancasara", "avalon-tantrik-texts"], tags=["mantra-theory"], confidence="variant",
      notes="Authorship by Adi Shankara is traditional; scholars doubt it."),

    T("nityashodashikarnava", "Nityāṣoḍaśikārṇava (Vāmakeśvarīmata)", "Shakta (Srividya)", "c. 10th-11th c.",
      "A foundational Srividya Tantra describing the Sri Chakra, the fifteen Nityas and the Panchadashi mantra; its second portion (Yoginihridaya) is a basic text of Srividya.",
      "Chapters on the Sri Chakra construction and worship, the fifteen Nityas, the mantra Sodashi, mudras.", "With commentaries of Shivananda (Rjuvimarshini) and Vidyananda (Artharatnavali).",
      "A canonical Srividya Tantra, the main source for the Kaula Srividya.", aliases=["Vamakeshvara Tantra", "Nityaṣoḍaśikārṇava", "Vamakeshvarimata"], related=["yoginihridaya", "srividya", "nityas-fifteen", "sri-yantra"], sources=["brooks-1990", "tigunait-1998"], tags=["srividya"]),

    T("yoginihridaya", "Yoginīhṛdaya", "Shakta (Srividya)", "c. 10th-11th c.",
      "The uttara (second) portion of the Vamakeshvara tantra, with the earliest detailed account of the Sri Chakra and its nine avaranas, Kamakala theory and the cosmology of the Goddess; commentary: Amritananda's Dipika.",
      "Three chapters: cakra-sanketa, mantra and its meaning, puja.", "Padoux, Andre. Le Coeur de la Yogini (1994) with Amritananda's Dipika; Sanskrit editions.",
      "Primary doctrinal source of Srividya.", aliases=["Yoginihrdaya", "Yoginī-hṛdaya"], related=["nityashodashikarnava", "srividya", "sri-yantra", "kamakala"], sources=["brooks-1990", "padoux-1990"], tags=["srividya"]),

    T("tripura-rahasya", "Tripurā Rahasya", "Shakta (Srividya, Advaita)", "c. 14th-15th c.",
      "A Shakta-Advaita dialogue-text (Jnana khanda) narrating how Princess Hemalekha gained liberation through knowledge in the tradition of Dattatreya-Parashurama, with emphasis on self-inquiry and the Goddess Tripura as consciousness.",
      "Mahatmya khanda (glory) and Jnana khanda (knowledge); the Jnana khanda is widely translated.", "Translation by Swami Sri Ramananda Saraswati (1962); Ramana Maharshi admired it.",
      "Bridges Advaita Vedanta and Srividya.", aliases=["Tripura Rahasya"], related=["srividya"], sources=["brooks-1990"], tags=["advaita"]),

    T("saundaryalahari", "Saundaryalaharī", "Shakta (Srividya)", "attributed to Adi Shankara; dating c. 8th c. traditional, probably later (compiled c. 10th-15th c.)",
      "A 100-verse hymn (41 'Ananda-lahari' + 59 'Saundarya-lahari') in praise of the Goddess's beauty with Sri Chakra and mantra code-verses; Lakshmidhara's Lakshmidhara-vyakhya and Kaivalyashrama's commentaries (Samaya school) are central.",
      "Verses 1-41 (Ananda-lahari): theology of Shiva-Shakti and kundalini; 42-100: head-to-toe praise of the Goddess; many verses assigned 'yantra and mantra'.", "Subrahmanya Sastri & Srinivasa Ayyangar (Adyar); Brown, W. Norman. The Saundaryalahari (Harvard Oriental Series, 1958).",
      "The most recited Srividya hymn; widely commented.", aliases=["Saundarya Lahari", "Waves of Beauty"], related=["srividya", "lakshmidhara", "adi-shankara"], sources=["brooks-1992", "tigunait-1998"], confidence="variant"),

    T("lalita-sahasranama", "Lalitāsahasranāma", "Shakta (Srividya)", "c. 7th-12th c. (as part of Brahmanda Purana, Lalitopakhyana)",
      "A thousand names of Goddess Lalita Tripurasundari, delivered by the Vagdevatas at Hayagriva's instruction; considered the most important stotra of Srividya and a key text for japa and puja.",
      "182 shlokas; 1,000 names; the opening 'Srimata Srimaharajni'; structure follows the body of the Goddess from feet to hair; Bhaskararaya's Saubhagyabhaskara commentary.", "Sastri, R. Ananthakrishna. Lalita Sahasranama with Bhaskararaya's commentary (Adyar, 1951).",
      "Daily recitation text in Tamil/Andhra Shakta households; used for ritual and meditation.", aliases=["Lalita Sahasranama", "LSN"], related=["srividya", "bhaskararaya", "lalita-trishati"], sources=["bhaskararaya-lsn", "brooks-1992"], tags=["stotra"]),

    T("lalita-trishati", "Lalitā Triśatī (Lalita Trishati)", "Shakta (Srividya)", "traditional; part of Brahmanda Purana",
      "A 300-name hymn to Lalita, each set of 20 names beginning with one of the fifteen letters of the Panchadashi mantra; the Trishati Bhashya attributed to Adi Shankara is the standard commentary.",
      None, None, None, aliases=["Trishati"], related=["panchadashi-mantra", "srividya"], sources=["brooks-1992"], tags=["stotra"], confidence="traditional"),

    T("devi-mahatmya", "Devī Māhātmya (Durgā Saptaśatī, Caṇḍī)", "Shakta (Purana, Markandeya)", "c. 5th-6th c. CE",
      "The earliest comprehensive Sanskrit text elevating the Goddess to supreme status; 700 verses in 13 chapters within the Markandeya Purana (chapters 81-93), describing Mahakali's slaying of Madhu-Kaitabha, Durga's victory over Mahishasura and Shumbha-Nishumbha.",
      "Three episodes (Madhu-Kaitabha; Mahishasura; Shumbha-Nishumbha); 'Ya devi sarvabhuteshu' hymn; Devi Sukta; Kavacha, Argala, Kilaka (three auxiliary hymns: Devi Kavacha, Argala Stotra, Kilaka Stotra).", "Coburn, Thomas. Devi-Mahatmya: The Crystallization of the Goddess Tradition (1984); Encountering the Goddess (1991).",
      "Recited in Navaratri; the base text for Durga worship and tantric adaptations (Chandi path).", aliases=["Devi Mahatmya", "Durga Saptashati", "Chandi Path", "Chandi"], related=["durga", "navaratri", "chandi-path"], sources=["kinsley-1997", "mcdaniel-2004"], tags=["purana", "durga"]),

    T("devi-bhagavata", "Devī Bhāgavata Purāṇa", "Shakta (Purana)", "c. 11th-12th c.",
      "A Shakta Mahapurana in 12 skandhas (18,000 verses) devoted to the Goddess (Bhagavati) as supreme; includes the Devi Gita, tantric elements (Shri Vidya, Navarna), and the Shakti Pitha accounts.",
      None, "Translated by Swami Vijnanananda (1922) and Hindi editions.", "Key Puranic source for Shakta thought.", aliases=["Devi Bhagavatam"], related=["shakta-tantra", "shakti-pithas"], sources=["kinsley-1997"], tags=["purana"]),

    T("kali-tantra-todala", "Todala Tantra", "Shakta (Bengal)", "c. 15th-16th c.",
      "A Bengali Tantra describing the ten Mahavidyas, their mantras and worship; includes the 'Tara-Kali' as important forms.",
      None, "Edited in Bengali and by Arthur Avalon.", None, related=["dasha-mahavidya", "bengal-tantra"], sources=["goudriaan-gupta-1981"], tags=["mahavidya"], confidence="variant"),

    T("rudrayamala", "Rudrayāmala Tantra", "Shaiva-Shakta (Bengal)", "c. 14th-17th c.",
      "A large Tantra in dialogue between Shiva and Parvati: the well-known version contains the Vamachara 'Kulachara' rules and the worship of Tara, Kali and Mahavidyas, with the Shatchakra and the 'Matrika-Kosha' sections.",
      None, "Bengali editions; summarised in Gupta et al. Hindu Tantrism.", None, related=["bengal-tantra", "dasha-mahavidya"], sources=["gupta-hoens-goudriaan-1979"], tags=["bengal"], confidence="variant"),

    T("nila-tantra", "Nīla Tantra", "Shakta (Tara)", "c. 15th-16th c.",
      "A Tara-centred Tantra (Nila Sarasvati) describing the worship of Tara, her mantra 'Strim hrim hum phat' and the Vama and Dakshina methods.",
      None, None, None, related=["tara-mahavidya", "dasha-mahavidya"], sources=["goudriaan-gupta-1981"], tags=["tara"], confidence="variant"),

    T("mundamala-tantra", "Muṇḍamālā Tantra", "Shakta (Kali)", "c. 16th c.", "A Kali-centred text (the 'Garland of Skulls') on Kali's mantras and the Vamachara worship of the ten Mahavidyas.", None, None, None,
      related=["kali-cults", "dasha-mahavidya"], sources=["goudriaan-gupta-1981"], tags=["kali"], confidence="variant"),

    T("gandharva-tantra", "Gandharva Tantra", "Shakta", "c. 15th-16th c.", "A Shakta Tantra dealing with the Mahavidyas and rituals of Tripura, Tara and Matangi.", None, None, None,
      related=["dasha-mahavidya"], sources=["goudriaan-gupta-1981"], tags=["shakta"], confidence="variant"),

    T("kaulavalinirnaya", "Kaulāvalīnirṇaya (Jñānānanda Paramahaṃsa)", "Shakta-Kaula (Bengal)", "c. 15th c.", "A Kaula ritual treatise from Bengal on the 'Kaula rules' (Kulacara), initiation and worship, by Jnananandanatha; also relates to Kamarupa tradition.", None, None, None,
      related=["kaula"], sources=["goudriaan-gupta-1981"], tags=["kaula"], confidence="variant"),

    T("kaulajnananirnaya", "Kaulajñānanirṇaya (Matsyendranātha)", "Nath/Kaula", "c. 10th-11th c.",
      "The earliest known work attributed to Matsyendranath, a Kaula text on the 'Yogini Kaula' tradition and subtle-body practice; it has been edited by P.C. Bagchi (1934).",
      None, "Bagchi, P.C. Kaulajnananirnaya (Calcutta Sanskrit Series, 1934).", None, related=["matsyendranath", "kaula", "nath-siddha"], sources=["white-1996"], tags=["nath"]),

    T("shatchakra-nirupana", "Ṣaṭcakranirūpaṇa (Pūrṇānanda)", "Shakta (Bengal)", "1577 CE (Purnananda Yati/Paramahamsa)",
      "A 55-verse description of the six chakras, the Sahasrara and the awakening of Kundalini by Purnananda (1577 CE, Bengal), from his Shri-tattva-chintamani; it is the source of the standard Western chakra model through Woodroffe's The Serpent Power (1919).",
      "Describes the Muladhara and Kundalini, then Svadhisthana, Manipura, Anahata, Vishuddha, Ajna and the Sahasrara, ending with the soul's union with Shiva; each chakra is given its lotus, petals, letters, bija, deity and Shakti.",
      "Woodroffe (Avalon), The Serpent Power (1919), with Kalicarana's commentary and Paduka-panchaka.", "The classic of chakra-yoga; basis of the 'seven chakra' system familiar worldwide.",
      aliases=["Shat Chakra Nirupana", "Sat-cakra-nirupana"], related=["chakra-system-overview", "woodroffe-serpent", "kundalini"], sources=["woodroffe-serpent", "flood-2006"], tags=["chakra"]),

    T("tantrasamuccaya", "Tantrasamuccaya (Nārāyaṇa)", "Kerala Tantric ritual", "c. 1427-1432 CE",
      "A Sanskrit manual of temple ritual composed by Chennas Narayanan Namboodiri, with ritual for Shiva, Vishnu, Ganapati, Shasta, Durga and Bhagavati; it is the basis of Kerala's Tantri tradition.",
      "Chapters on land, temple building, consecration, daily ritual, festival (utsava), purification.", "Ganapati Sastri's Trivandrum edition (1919), with Vimarshini commentary (Sankara).",
      "The authoritative text for Kerala temple Tantra.", related=["kerala-tantra"], sources=["tantrasamuccaya"], tags=["kerala", "temple"]),

    T("rajarajeshvari-tantras", "Tantraraja Tantra", "Shakta (Srividya)", "c. 11th-14th c.",
      "A major Srividya Tantra describing the Panchadashi and Shodashi, mantras for the fifteen Nityas, nyasa, purashcharana and the Sri Chakra; commented on by Subhagananda and Premanidhi.",
      None, "Avalon, Tantrik Texts vols. 8, 12 (1918, 1926).", None, aliases=["Tantraraja", "Tantra-raja"], related=["srividya", "panchadashi-mantra", "nityashodashikarnava"], sources=["avalon-tantrik-texts", "brooks-1992"], tags=["srividya"]),

    T("jnanarnava-tantra", "Jñānārṇava Tantra", "Shakta (Srividya)", "c. 11th-13th c.",
      "A Srividya-Kaula Tantra with a large part on Panchadashi, nyasa and mantra practice, as well as Kali and Bhairava rites.",
      None, None, None, related=["srividya"], sources=["brooks-1992"], tags=["srividya"], confidence="variant"),

    T("kamakalavilasa", "Kāmakalāvilāsa (Puṇyānanda)", "Shakta (Srividya)", "c. 12th-13th c.",
      "A 55-verse Srividya work by Punyananda on the Kamakala (the triangle of Shiva-Shakti-bindu) with commentary by Natananatha.",
      None, "Avalon (ed.) Kamakalavilasa, 1922 (Tantrik Texts vol. 10).", None, related=["kamakala", "srividya"], sources=["avalon-tantrik-texts"], tags=["srividya"]),

    T("varivasya-rahasya", "Varivasyā Rahasya and Setubandha (Bhāskararāya)", "Shakta (Srividya)", "c. 1700 CE",
      "Bhaskararaya's treatises: Varivasya-rahasya (a verse manual of Srividya doctrine), Setubandha (commentary on the Nityashodashikarnava) and Saubhagyabhaskara (on the Lalita Sahasranama).",
      None, "Varivasya Rahasya (Adyar edition); Setubandha (Anandashrama Sanskrit Series).", None, related=["bhaskararaya", "srividya"], sources=["bhaskararaya-lsn", "brooks-1992"], tags=["srividya"]),

    # ---------------- Vaishnava
    T("lakshmi-tantra", "Lakṣmī Tantra", "Pancharatra (Vaishnava)", "c. 9th-12th c.",
      "A Pancharatra Samhita (in Lakshmi-Narayana dialogue) emphasising Lakshmi as Shakti, her ontology, and 'Ahamta' (I-ness) doctrine; discusses the 36 tattvas and mantra theory.",
      None, "Gupta, Sanjukta. Laksmi Tantra: A Pancaratra Text (Leiden: Brill, 1972).", None, related=["pancharatra"], sources=["gonda-1977", "gupta-hoens-goudriaan-1979"], tags=["vaishnava"]),

    T("ahirbudhnya-samhita", "Ahirbudhnya Saṃhitā", "Pancharatra", "c. 6th-9th c.",
      "A Pancharatra Samhita on cosmology (Shaktis of Vishnu: Sudarshana, Shuddhavidya), mantra theory and the 'Sudarshana' mantra.", None, "Schrader, F. Otto. Introduction to the Pancaratra and the Ahirbudhnya Samhita (Adyar, 1916).", None,
      related=["pancharatra", "sudarshana"], sources=["gonda-1977"], tags=["vaishnava"]),

    T("jayakhya-samhita", "Jayākhya Saṃhitā", "Pancharatra", "c. 5th-7th c. (earliest of the 'three gems')",
      "One of the three 'gems' of Pancharatra; it teaches Vishnu worship, initiation and mantras; an important source of early Pancharatra ritual.", None, "Krishnamacharya, E. (ed.), Gaekwad's Oriental Series 54, 1931.", None,
      related=["pancharatra"], sources=["gonda-1977"], tags=["vaishnava"]),

    # ---------------- Buddhist
    T("guhyasamaja-tantra", "Guhyasamāja Tantra (Tathāgataguhyaka)", "Vajrayana (Anuttarayoga Father Tantra)", "c. 8th c. CE",
      "A foundational Buddhist tantra, the 'Assembly of Secrets', teaching the Guhyasamaja mandala with Akshobhyavajra and the 'Yoga of the Five Stages' (pañcakrama) of Nagarjuna; basic to Gelug and Sakya traditions.",
      "18 chapters (17 + explanatory); 'Thus have I heard...' begins in the 'secret' setting; use of vajra, bell, consort symbolism; the 'Five Stages' (speech isolation, mind isolation, illusory body, clear light, union).", "Fremantle, Francesca. A Critical Study of the Guhyasamaja Tantra (PhD, London, 1971); Wayman, Yoga of the Guhyasamajatantra (1977).",
      "The principal 'Father Tantra' of Tibetan Buddhism; central to Je Tsongkhapa's tradition.", aliases=["Guhyasamaja", "Assembly of Secrets", "Tathagataguhyaka"], related=["vajrayana", "nagarjuna-siddha", "six-yogas-naropa"], sources=["wayman-1977", "davidson-2002"], tags=["buddhist", "anuttarayoga"]),

    T("hevajra-tantra", "Hevajra Tantra", "Vajrayana (Mother Tantra)", "c. 8th-9th c.",
      "A Yoginitantra featuring the deity Hevajra and his consort Nairatmya, in two parts (Kalpa), describing the generation of the mandala, the 'dance of the Yoginis' and subtle-body doctrine; the Hevajra system is major in Sakya, Newar and Kagyu transmission.",
      "Part 1: 11 chapters; Part 2: 12 chapters; 'Four Joys' (ananda, paramananda, viramananda, sahajananda); the 'Four Moments'.", "Snellgrove, The Hevajra Tantra: A Critical Study (1959).",
      "Central text of Sakya's Lamdre ('Path and Fruit') tradition.", aliases=["Hevajra"], related=["vajrayana", "yogini-cult", "lamdre"], sources=["snellgrove-hevajra", "davidson-2002"], tags=["buddhist", "yoginitantra"]),

    T("chakrasamvara-tantra", "Cakrasaṃvara Tantra (Śrīherukābhidhāna)", "Vajrayana (Mother Tantra)", "c. 8th-9th c.",
      "The principal Mother Tantra of the Kagyu and Gelug (as 'Heruka' practice): the 'Discourse of Sri Heruka' teaching Chakrasamvara with his consort Vajravarahi and 62 deities; heavily shaped by Shaiva Kapalika cult imagery.",
      "51 chapters; 'twenty-four pilgrimage places' (pitha) cult; 'Vajrayogini' lineages of Naropa (Naro Khecari).", "Gray, David B. The Cakrasamvara Tantra (2007).",
      "Cornerstone of Anuttarayoga yoginitantra; Kagyu and Gelug Heruka cycles.", aliases=["Chakrasamvara", "Cakrasamvara", "Heruka Tantra", "Samvara"], related=["vajrayana", "vajrayogini", "naropa"], sources=["gray-2007", "davidson-2002"], tags=["buddhist"]),

    T("kalachakra-tantra", "Kālacakra Tantra", "Vajrayana (Non-dual Tantra)", "c. 1027 CE (traditional-historical)",
      "A late Indian Buddhist tantra ('Wheel of Time') with cosmology, astronomy, a 'Shambhala' myth, and the 'Six-Limbed Yoga' (sadangayoga); central to Jonang, Gelug and Sakya practice; the Dalai Lama gives Kalachakra empowerments.",
      "Chapters: Cosmos, Individual, Initiation, Practice (Sadhana), Wisdom (Jnana); 'Vimalaprabha' commentary on the Laghukalachakra.", "Newman, John R. 'The Outer Wheel of Time: Vajrayana Buddhist Cosmology in the Kalacakra Tantra' (PhD, Wisconsin, 1987); Wallace, Vesna. The Inner Kalacakratantra (2001).",
      "Includes complex calendrical-astronomical system.", aliases=["Kalachakra", "Wheel of Time"], related=["vajrayana", "shambhala"], sources=["davidson-2002", "snellgrove-1987"], tags=["buddhist"]),

    T("mahavairocana-sutra", "Mahāvairocana Sūtra (Mahāvairocanābhisaṃbodhi)", "Esoteric Buddhism (Kriya/Charya)", "c. 7th c. CE; Chinese trans. 724 CE (Shubhakarasimha & Yixing)",
      "The foundational Sutra of Japanese Shingon and Tendai-Taimitsu, teaching the Garbhadhatu mandala, Mahavairocana's 'three mysteries' (body, speech, mind) and the use of mudras and mantras.",
      "Chapters on the mind of awakening (bodhicitta), mandala, mantra, mudra and rites; commentary by Yixing (Da Piluzhena jing shu).", "Hodge, Stephen. The Mahavairocana-abhisambodhi Tantra (2003).",
      "Primary text of 'Taizokai' (Womb) tradition.", aliases=["Dainichi Kyo", "Mahavairocana Tantra"], related=["shingon", "two-mandalas"], sources=["abe-1999", "orzech-2011"], tags=["buddhist", "japan"]),

    T("vajrasekhara-sutra", "Vajraśekhara Sūtra (Sarvatathāgatatattvasaṃgraha)", "Esoteric Buddhism (Yoga Tantra)", "c. 7th-8th c.",
      "The Yoga Tantra that defines the Vajradhatu (Diamond Realm) mandala with the 'Five Buddhas' and the 'Thirty-seven deities'; foundational for Shingon's Kongokai.", None, "Giebel, Rolf W. Two Esoteric Sutras (BDK, 2001).", None,
      related=["shingon", "two-mandalas"], sources=["orzech-2011"], tags=["buddhist"]),

    T("manjushrimulakalpa", "Mañjuśrīmūlakalpa", "Vajrayana (Kriya)", "c. 7th-8th c.", "A vast Kriya Tantra on Manjushri, mantra, mudra, mandala and ritual astrology; also a source of historical lists of Indian kings.", None, "Lalou, Marcelle. Iconographie des étoffes peintes (pata) dans le Manjusrimulakalpa (Paris, 1930); Sanskrit ed. T. Ganapati Sastri (Trivandrum, 1920-25).", None,
      related=["vajrayana", "manjushri"], sources=["davidson-2002"], tags=["buddhist"], confidence="variant"),

    T("sadhanamala", "Sādhanamālā", "Vajrayana", "c. 11th-12th c. compilation",
      "A collection of about 312 sadhanas (meditation manuals for visualising deities) compiled in India, key for Buddhist iconography of Tara, Avalokiteshvara, Manjushri, Vajrayogini, etc.", None, "Bhattacharyya, Benoytosh. The Sadhanamala, 2 vols., Gaekwad's Oriental Series 26 & 41 (1925, 1928).", None,
      related=["vajrayana", "tara-buddhist"], sources=["davidson-2002"], tags=["buddhist", "sadhana"]),

    T("charyagiti", "Caryāgīti (Caryāpada)", "Buddhist Sahajiya", "c. 8th-12th c.", "Songs of Buddhist Siddhas (Luipa, Kanha, Saraha, etc.) in Old Bengali/Maithili-Apabhramsa, discovered in Nepal (Haraprasad Shastri, 1907) and key for Sahajayana and Bengali literature.", None, "Kvaerne, Per. An Anthology of Buddhist Tantric Songs (1977).", None,
      related=["sahajiya", "mahasiddhas"], sources=["davidson-2002", "dasgupta-1950"], tags=["buddhist", "songs"]),

    T("kangyur-tantra", "Tibetan Kangyur: Rgyud ('Tantra') section", "Vajrayana", "translated 8th-14th c.", "The Tantra division of the Tibetan Buddhist canon (Kangyur) contains some 300 tantras, translated from Sanskrit, with commentaries in the Tengyur.", None, "84000.co translations; BDRC catalog.", None,
      related=["vajrayana"], sources=["84000", "bdrc"], tags=["buddhist", "canon"]),

    T("nyingma-gyubum", "Nyingma Gyübum (Collected Tantras of the Nyingma)", "Vajrayana (Nyingma)", "compiled 8th-17th c.", "The collection of Nyingma tantras (Mahayoga, Anuyoga, Atiyoga/Dzogchen) compiled by Ratna Lingpa (1403-1479) and later; includes the Guhyagarbha Tantra.", None, None, None,
      related=["dzogchen", "vajrayana", "guhyagarbha"], sources=["snellgrove-1987"], tags=["buddhist", "nyingma"], confidence="variant"),

    T("guhyagarbha-tantra", "Guhyagarbha Tantra", "Vajrayana (Nyingma Mahayoga)", "c. 8th c. (Indian), Tibetan trans. Vairotsana/Padmasambhava period",
      "The principal Mahayoga tantra of the Nyingma, presenting the mandala of the 42 peaceful and 58 wrathful deities; Longchenpa and Mipham wrote major commentaries.", None, "Dorje, Gyurme. The Guhyagarbha Tantra and its commentary Phyogs bcu mun sel (translation with Longchenpa's commentary).", None,
      related=["nyingma-gyubum", "dzogchen"], sources=["snellgrove-1987"], tags=["buddhist"]),

    # ---------------- Jain & others
    T("bhairava-padmavati-kalpa", "Bhairava-Padmāvatī-Kalpa (Mallisena)", "Jain Tantra", "1057 CE (Saka 979)", "A Jain tantric manual on the goddess Padmavati (and Bhairava) with mantras, yantras and rites for protection, prosperity and spiritual aims.", None, None, None,
      related=["jain-tantra"], sources=["goudriaan-gupta-1981"], tags=["jain"], confidence="variant"),

    T("hatha-pradipika", "Haṭhapradīpikā (Svātmārāma)", "Nath/Hatha Yoga", "c. 15th c.", "The classic Hatha yoga manual in four chapters: asana, pranayama, mudra and bandha, samadhi/nada; with 'Kundalini' as central.", None, "Mallinson & Singleton, Roots of Yoga (2017) (excerpts); Digambaraji ed. (Lonavla).", None,
      related=["hatha-yoga-tantra", "nath-siddha", "kundalini"], sources=["mallinson-singleton-2017"], tags=["yoga"]),

    T("goraksha-shataka", "Gorakṣaśataka", "Nath", "c. 12th-13th c.", "A short Sanskrit work attributed to Gorakhnath on Yoga, the nature of the subtle body, and the six-limbed yoga.", None, "Mallinson (trans.) in Roots of Yoga (2017).", None,
      related=["gorakhnath", "nath-siddha"], sources=["mallinson-singleton-2017"], tags=["nath"]),

    T("tirumantiram", "Tirumantiram (Tirumūlar)", "Tamil Siddha / Siddhanta", "c. 5th-10th c. (disputed)", "A Tamil poetic work of ~3,000 verses attributed to Tirumular, treating Shaiva Siddhanta, yoga, kundalini, tantric practice and ethics; the 10th book of the Tirumurai.", None, "Tirumular, Tirumantiram (translated by B. Natarajan, 1991).", None,
      related=["siddha-tamil", "tamil-tantra-agamas"], sources=["white-1996"], tags=["tamil"], confidence="variant"),

    T("vamakeshvara-uttara", "Vāmakeśvarīmata", "Shakta (Srividya)", "c. 10th c.", "The collective name of the two sections Nityashodashikarnava and Yoginihridaya; the root text of the Kaula Srividya.", None, None, None,
      related=["nityashodashikarnava", "yoginihridaya"], sources=["brooks-1990"], tags=["srividya"]),

    T("sri-vidyarnava", "Śrīvidyārṇava Tantra (Vidyāraṇya)", "Shakta (Srividya)", "c. 14th c. (attribution)", "A large compendium of Srividya ritual and mantra, traditionally credited to Vidyaranya of Sringeri.", None, None, None,
      related=["srividya"], sources=["brooks-1992"], tags=["srividya"], confidence="variant"),

    T("agni-purana-tantra", "Agni Purāṇa (tantric portions)", "Purana / Tantra", "c. 9th c.", "A Mahapurana with large sections on tantric diksha, mantras, mandalas, Shakti and the 'Panchakshara'; evidence of the Puranic assimilation of Tantra.", None, None, None,
      related=["tantra-history"], sources=["gupta-hoens-goudriaan-1979"], tags=["purana"]),

    T("garuda-purana-mantra", "Garuḍa Purāṇa (mantra portions)", "Purana", "c. 9th-11th c.", "A Mahapurana containing Garuda mantras (snake-poison cures), Vishnu worship and Vastu; part of the Mantra-Vidya corpus.", None, None, None,
      related=["tantra-history"], sources=["gupta-hoens-goudriaan-1979"], tags=["purana"], confidence="variant"),
]
