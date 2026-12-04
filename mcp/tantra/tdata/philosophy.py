"""Philosophy: the 36 tattvas, shaktis, upayas, vak, malas and other doctrinal concepts."""
from .base import make

E = make("philosophy")

# number, name, group, role, sankhya note
_T = [
    (1, "Shiva", "Shuddha (pure)", "Absolute consciousness-light (prakasha); transcendent, free.", "Not in Samkhya; Shaiva addition."),
    (2, "Shakti", "Shuddha (pure)", "Power of consciousness (vimarsha); Shiva's inseparable self-awareness and creative freedom.", "Not in Samkhya."),
    (3, "Sadashiva (Sadakhya)", "Shuddha (pure)", "First stirring of 'I am this' (aham idam): emphasis on 'I' with the universe a faint idea.", "Not in Samkhya."),
    (4, "Ishvara", "Shuddha (pure)", "'This am I' (idam aham): universe emphasised, with 'I' in the background.", "Not in Samkhya."),
    (5, "Shuddhavidya (Sadvidya)", "Shuddha (pure)", "Balanced 'I am this, this is I' awareness; unity in diversity.", "Not in Samkhya."),
    (6, "Maya", "Shuddhashuddha (pure-impure)", "Power of self-limitation that makes difference appear; origin of the kanchukas.", "Not in Samkhya."),
    (7, "Kala", "Shuddhashuddha (pure-impure)", "Limitation of authorship/agency (kinchit-kartritva); the first kanchuka (veil).", "Kanchuka."),
    (8, "Vidya", "Shuddhashuddha (pure-impure)", "Limitation of knowledge (kinchij-jnatritva).", "Kanchuka."),
    (9, "Raga", "Shuddhashuddha (pure-impure)", "Limited fullness; attachment and desire (apurnatva).", "Kanchuka."),
    (10, "Kala (time)", "Shuddhashuddha (pure-impure)", "Limitation of eternity into past-present-future (anitya).", "Kanchuka; the Sanskrit name is also 'kala'."),
    (11, "Niyati", "Shuddhashuddha (pure-impure)", "Limitation of omnipresence: space and causal restriction (vyapakatva-hani).", "Kanchuka."),
    (12, "Purusha", "Shuddhashuddha (pure-impure)", "The experiencing subject, bound by the veils and Maya.", "Samkhya Purusha, but dependent on Shiva in Shaivism."),
    (13, "Prakriti", "Ashuddha (impure)", "Primal nature; unmanifest equilibrium of the three gunas (sattva, rajas, tamas).", "Samkhya Prakriti."),
    (14, "Buddhi", "Ashuddha (impure)", "Intellect, discernment, determination.", "Samkhya Mahat/Buddhi."),
    (15, "Ahamkara", "Ashuddha (impure)", "Ego-sense, 'I-maker'.", "Samkhya Ahamkara."),
    (16, "Manas", "Ashuddha (impure)", "Mind: coordinating sensory data, doubt and imagination.", "Samkhya Manas."),
    (17, "Shrotra", "Ashuddha (impure)", "Organ of hearing (jnanendriya).", "Samkhya."),
    (18, "Tvak", "Ashuddha (impure)", "Organ of touch.", "Samkhya."),
    (19, "Chakshus", "Ashuddha (impure)", "Organ of sight.", "Samkhya."),
    (20, "Rasana", "Ashuddha (impure)", "Organ of taste.", "Samkhya."),
    (21, "Ghrana", "Ashuddha (impure)", "Organ of smell.", "Samkhya."),
    (22, "Vak", "Ashuddha (impure)", "Organ of speech (karmendriya).", "Samkhya."),
    (23, "Pani", "Ashuddha (impure)", "Organ of grasping (hands).", "Samkhya."),
    (24, "Pada", "Ashuddha (impure)", "Organ of locomotion (feet).", "Samkhya."),
    (25, "Payu", "Ashuddha (impure)", "Organ of excretion.", "Samkhya."),
    (26, "Upastha", "Ashuddha (impure)", "Organ of generation/pleasure.", "Samkhya."),
    (27, "Shabda-tanmatra", "Ashuddha (impure)", "Subtle element of sound.", "Samkhya."),
    (28, "Sparsha-tanmatra", "Ashuddha (impure)", "Subtle element of touch.", "Samkhya."),
    (29, "Rupa-tanmatra", "Ashuddha (impure)", "Subtle element of form/colour.", "Samkhya."),
    (30, "Rasa-tanmatra", "Ashuddha (impure)", "Subtle element of taste.", "Samkhya."),
    (31, "Gandha-tanmatra", "Ashuddha (impure)", "Subtle element of smell.", "Samkhya."),
    (32, "Akasha", "Ashuddha (impure)", "Space/ether, gross element.", "Samkhya."),
    (33, "Vayu", "Ashuddha (impure)", "Air, gross element.", "Samkhya."),
    (34, "Agni (Tejas)", "Ashuddha (impure)", "Fire, gross element.", "Samkhya."),
    (35, "Jala (Apas)", "Ashuddha (impure)", "Water, gross element.", "Samkhya."),
    (36, "Prithvi", "Ashuddha (impure)", "Earth, gross element; the final tattva.", "Samkhya."),
]

TATTVAS = [{"n": n, "name": nm, "group": g, "role": r, "samkhya": s} for n, nm, g, r, s in _T]

_TAT_ENTRIES = []
for t in TATTVAS:
    slug = "tattva-%02d-%s" % (t["n"], t["name"].lower().split()[0].replace("(", "").replace(")", ""))
    _TAT_ENTRIES.append(E(slug, f"Tattva {t['n']}: {t['name']}", f"Tattva {t['n']} of the 36 ({t['group']}): {t['role']}",
        {"Number": str(t["n"]), "Group": t["group"], "Relation to Samkhya": t["samkhya"]},
        aliases=[t["name"]], tags=["tattva", "kashmir-shaivism", "cosmology"], related=["thirty-six-tattvas"],
        sources=["sanderson-1988", "singh-pratyabhijnahrdayam"],
        notes="Numbering is the standard Shaiva list from Shiva (1) down to Prithvi (36); Siddhanta and Kashmir Shaivism differ in interpretation, not in the list."))

ENTRIES = _TAT_ENTRIES + [
    E("thirty-six-tattvas", "The 36 Tattvas (Shaiva cosmology)",
      "The standard Shaiva description of reality as 36 principles from Shiva (1) down to Earth (36), grouped as five pure tattvas, seven pure-impure ones (Maya, five kanchukas and Purusha) and twenty-four impure ones (the Samkhya list).",
      {"Groups": {"Shuddha (1-5)": "Shiva, Shakti, Sadashiva, Ishvara, Shuddhavidya", "Shuddhashuddha (6-12)": "Maya, Kala, Vidya, Raga, Kala (time), Niyati, Purusha",
                  "Ashuddha (13-36)": "Prakriti, Buddhi, Ahamkara, Manas, 5 jnanendriyas, 5 karmendriyas, 5 tanmatras, 5 mahabhutas"},
       "Cosmic movement": "Descent (avarohana) from Shiva to Prithvi and ascent (arohana) through the same levels; spiritual practice reverses the descent.",
       "Mantra correspondence": "The 25 sparsha letters ka to ma correspond to tattvas 12-36 in the Kashmiri/Tantric varnamala doctrine (ka-varga = five mahabhutas, ca-varga = tanmatras, etc.); the semivowels, sibilants and vowels correspond to the higher tattvas.",
       "Compared with Samkhya": "Samkhya has 25 principles; Shaivism adds 11 above Purusha (Maya, kanchukas, five pure tattvas, Shakti/Shiva).",
       "Table": "Use list_entries(category='philosophy', tag='tattva') or get_tattva(n)."},
      aliases=["36 tattvas", "thirty six principles"], tags=["tattva", "cosmology", "shaiva"], related=["tattva-01-shiva", "tattva-36-prithvi", "trika", "shaiva-siddhanta", "matrika"],
      sources=["sanderson-1988", "padoux-1990", "singh-pratyabhijnahrdayam"]),

    E("shiva-shakti", "Shiva and Shakti (the two aspects of one reality)",
      "In Shaiva-Shakta thought, Shiva is pure consciousness (prakasha) and Shakti is its power of self-awareness, creation and manifestation (vimarsha); they are one, like fire and its heat, or word and meaning (Kalidasa's 'vagarthav iva').",
      {"Metaphors": "Fire and heat; moon and moonlight; word and meaning; seed and sprout.", "In practice": "Tantric practice unites Shiva and Shakti within the body (kundalini rising to sahasrara) and in ritual (mandala, Kula worship).",
       "Variants": "Advaita Shaiva (Kashmir): Shakti is Shiva's own freedom. Siddhanta: Shakti is the instrument of grace. Shakta traditions: Shakti is supreme; Shiva is inert without Her (Saundaryalahari v.1 'Shiva only when united with Shakti is able to create')."},
      tags=["shiva", "shakti", "duality"], related=["trika", "srividya", "kundalini"], sources=["padoux-1990", "woodroffe-shakti"]),

    E("para-vak-levels", "The four levels of Vak (Para, Pashyanti, Madhyama, Vaikhari)",
      "The Tantric theory of speech as descending from supreme consciousness to gross sound: Para (transcendent), Pashyanti (seeing, nascent), Madhyama (mental), Vaikhari (spoken). A mantra is effective because it can be 'ascended' through these levels.",
      {"Para": "Supreme, undifferentiated, the sphere of Shabdabrahman; 'I-consciousness' in itself (Muladhara in some Shakta texts).",
       "Pashyanti": "'Visual' level: undifferentiated yet beginning to see; in Kashmir Shaivism located with Ajna/Anahata.",
       "Madhyama": "Thought-form of speech inside the mind, in the heart; not yet audible.",
       "Vaikhari": "Audible, articulated speech from throat, tongue, lips, produced with prana.",
       "Origin": "Bhartrihari's Vakyapadiya (5th c.) with Pashyanti, Madhyama, Vaikhari; tantric systems added Para (Abhinavagupta's Tantraloka 3).",
       "Mantra practice": "Japa moves from vaikhari (loud) to upamshu (whisper) to manasika (mental) and ultimately to the silent ajapa 'inner repetition' (mantra at para level)."},
      aliases=["Para Pashyanti Madhyama Vaikhari", "four stages of speech", "four vak"], tags=["vak", "mantra", "sound", "bhartrihari"],
      related=["shabdabrahman", "matrika", "japa-types", "nada-bindu-kala"], sources=["padoux-1990", "woodroffe-garland", "padoux-2011"]),

    E("shabdabrahman", "Shabdabrahman (Brahman as Sound)",
      "The doctrine that ultimate reality manifests first as Sound (shabda): eternal, uncreated, and the source of all language and world; a core premise of Mantra Shastra, linking grammar, Vedic mantra and Tantric bija/matrika theory.",
      {"Sources": "Bhartrihari's Vakyapadiya (sphota theory; 5th c.), Shaiva-Shakta texts (Abhinavagupta), Shakta (Prapanchasara, Sharada Tilaka).", "Link to mantra": "Mantras are the 'body' of the deity; letters (varnas) are Shakti's powers; phoneme/world correspondence.",
       "Sphota": "The meaning-bearing whole that 'bursts forth' when phonemes are heard (Bhartrihari, Patanjali's Mahabhashya)."},
      aliases=["Shabda Brahman", "Sabdabrahman"], tags=["sound", "vak", "language"], related=["para-vak-levels", "matrika", "sphota", "mantra-definition", "nada-bindu-kala"],
      sources=["padoux-1990", "woodroffe-garland"]),

    E("sphota", "Sphota (grammarians' theory of meaning-bearing sound)",
      "A concept from Sanskrit grammarians (Patanjali, Bhartrihari) that meaning is carried by an indivisible whole ('sphota') revealed by successive sounds; it provided tantric theorists with a model for how mantra conveys meaning beyond its parts.",
      {"Levels": "Varna-sphota, pada-sphota, vakya-sphota (letter, word, sentence); Bhartrihari's 'Shabdatattva' as nondual ground.", "Critique": "Opposed by Mimamsa and Nyaya schools."},
      tags=["grammar", "language"], related=["shabdabrahman", "para-vak-levels"], sources=["padoux-1990"]),

    E("nada-bindu-kala", "Nada, Bindu and Kala (Tantric sound cosmology)",
      "In Shakta-Shaiva cosmogony, undifferentiated consciousness-power (Shabdabrahman, Para Bindu) differentiates into Nada (undifferentiated resonance), Bindu (point-seed, Shiva-Shakti union) and Kala (rays/parts, the powers behind letters), culminating in the material universe.",
      {"Graphic form": "The bindu is the dot above a letter (anusvara); nada is the crescent (ardhachandra) beneath; in 'Om' these are shown over the syllable.",
       "In bijas": "Hrim = h + r + ī + bindu; each part has a cosmological correlate (see bija entries).",
       "Sources": "Sharada Tilaka ch.1, Prapanchasara, Kamakalavilasa (for Kamakala), Woodroffe's Garland of Letters and Serpent Power."},
      tags=["bindu", "nada", "kala", "cosmogony"], related=["para-vak-levels", "kamakala", "pranava-om", "bija-theory"], sources=["woodroffe-garland", "woodroffe-serpent", "padoux-1990"]),

    E("kamakala", "Kamakala (the triangle of desire; Srividya cosmogony)",
      "In Srividya, Kamakala is the 'form of desire' consisting of the two bindus (Shiva-Shakti as the bright and red bindus) united with the hardha, forming a triangle from which the universe unfolds; the Kamakalavilasa (Punyananda) is its principal treatise.",
      {"Structure": "Three bindus (white = Shiva/Bindu; red = Shakti/Rajas; mixed = Hamsa/Harda) forming the triangle; the 'Ha-kara' = Shiva, 'Ra-kara' = Shakti.", "Link": "Also called Kamakalavilasa, with 51 verses and a commentary by Natananatha.", "Role": "Sri Chakra's central triangle encodes Kamakala."},
      tags=["srividya", "cosmogony"], related=["srividya", "sri-yantra", "nada-bindu-kala"], sources=["brooks-1990", "padoux-1990"], confidence="traditional"),

    E("matrika", "Matrika (the 'little mothers': the Sanskrit alphabet as Shakti)",
      "The tantric view that the Sanskrit alphabet (matrika, the 50 letters a to ksha, 16 vowels and 34 consonants) is the subtle form of Shakti, the 'garland of letters' (varnamala) from which all mantras, language and the cosmos arise.",
      {"Counts": "50 letters (16 vowels a-ah + 34 consonants ka-ksha) = petals of the six lower chakras (4+6+10+12+16+2 = 50), each petal bearing a letter; ×20 = 1,000 petals of the Sahasrara (50 letters repeated 20 times).",
       "Doctrine": "Each letter is a Shakti; the letter-groups (vargas) are assigned to the eight Matrika goddesses (assignments differ between texts). Matrika-nyasa installs the letters on the body.",
       "Matrika vs Malini": "Matrika: the ordinary order (a to ksha); Malini: a scrambled order used in the Trika cult where letters are named by 'cause and effect' (Malini = 'garlanded', Tantraloka ch.3, Malinivijayottara).",
       "Related": "Matrika-chakra, Matrika-nyasa, 'Varnamala' of Kali's skull garland (50 skulls).",
       "Letter classes": "Vowels = Shiva/bindu aspects (16 'kalas' of moon), consonants = Shakti/bhutas; ka-varga to pa-varga and ya-ra-la-va-sha-sha-sa-ha."},
      aliases=["Matrka", "varnamala", "garland of letters", "Matrika Shakti"], tags=["matrika", "letters", "alphabet", "nyasa"],
      related=["matrika-nyasa", "chakra-petals-letters", "matrikas-seven", "malini", "sanskrit-alphabet-tantric", "shabdabrahman"],
      sources=["woodroffe-garland", "padoux-1990", "dyczkowski-1987"]),

    E("malini", "Malini (the garlanded alphabet; Trika)",
      "In Trika (Malinivijayottara Tantra; Abhinavagupta), Malini is the alphabet taken in a non-linear, 'garlanded' order that expresses the dynamic interplay of Shakti; the goddess Malini gives her name to the Malinivijayottara Tantra, and Abhinavagupta discusses her in Tantraloka ch.3.",
      {"Concept": "Malini orders the phonemes by their conjunction and sound-type, not by simple place of articulation; her 'garland' is the sequence of the supreme goddess Malini.", "Application": "Malini Nyasa and Malini Vidya are used in Trika initiation; the Malinivijaya is named after her.", "Caution": "The exact order is given in the texts; reconstructions in popular sources are not reliable."},
      tags=["trika", "letters", "kashmir"], related=["matrika", "malinivijayottara", "trika"], sources=["padoux-1990", "dyczkowski-1987"], confidence="traditional"),

    E("pancha-shaktis", "Five Shaktis of Shiva (Chit, Ananda, Iccha, Jnana, Kriya)",
      "Five fundamental powers of Shiva in Kashmir Shaivism: Chit (consciousness), Ananda (bliss), Iccha (will), Jnana (knowledge) and Kriya (action); they generate creation and correspond to the five faces of Sadashiva and five acts.",
      {"List": ["Chit-shakti: light of consciousness", "Ananda-shakti: self-delight/bliss", "Iccha-shakti: will", "Jnana-shakti: knowledge", "Kriya-shakti: action"],
       "Correspondence": "Chit → Shiva tattva, Ananda → Shakti tattva, Iccha → Sadashiva, Jnana → Ishvara, Kriya → Shuddhavidya (Kashmir)."},
      aliases=["Five Shaktis", "Panca Sakti", "Pancha Shakti"], tags=["shakti", "kashmir"], related=["trika", "panchakritya", "thirty-six-tattvas"], sources=["singh-pratyabhijnahrdayam", "dyczkowski-1987"]),

    E("panchakritya", "Panchakritya (the five divine acts)",
      "Shiva's five cosmic functions: srishti (emission/creation), sthiti (maintenance), samhara (absorption/dissolution), vilaya or tirodhana (concealment) and anugraha (grace/revelation); the doctrinal basis of Natarāja iconography and of Shaiva ritual.",
      {"Natarāja": "The dancing Shiva embodies the five acts: drum (creation), fire (dissolution), raised hand (preservation), foot planted on the dwarf (concealment), lifted foot (grace).", "Role in practice": "Initiation (diksha) is an act of anugraha; mantra-japa enacts the five acts in microcosm."},
      aliases=["Five acts of Shiva", "Panchakrtya"], tags=["shaiva", "cosmology"], related=["pancha-shaktis", "trika"], sources=["sanderson-1988"]),

    E("three-malas", "Three Malas (impurities): Anava, Mayiya, Karma",
      "Shaiva doctrine of three impurities that bind the soul: anava (primordial smallness/limitation), mayiya (difference and duality through Maya), and karma (the residue of acts); initiation (diksha) removes these in Siddhanta, while Trika sees them as self-limitation of the One.",
      {"Anava": "Innate sense of limitation (apurnamanyata), the root mala.", "Mayiya": "Sense of difference; arises from Maya and the kanchukas.", "Karma": "Residue of past actions; leads to rebirth.", "Siddhanta": "Malas are real, beginningless and removed by grace-initiation; Pati-pashu-pasha.", "Trika": "Malas are Shiva's play of contraction (sankocha)."},
      aliases=["Mala", "Pasha", "Anava mala"], tags=["bondage", "shaiva"], related=["shaiva-siddhanta", "trika", "diksha-types"], sources=["sanderson-1988", "muller-ortega-1989"]),

    E("four-upayas", "Four Upayas (means to realisation)",
      "Abhinavagupta's fourfold method: Anupaya (no-means: immediate recognition), Shambhavopaya (will; direct awareness), Shaktopaya (knowledge; mantra and discrimination) and Anavopaya (individual means: breath, body, ritual, external worship).",
      {"Anupaya": "Direct recognition without effort; the highest, for the ripest.", "Shambhavopaya": "Awakening by a glance, word or will of the guru; 'iccha' (will); no practice needed.",
       "Shaktopaya": "Mantra, contemplation; using the thought-power (jnana) to dissolve duality; mantras are the main tools (e.g. Spanda).", "Anavopaya": "Gross practices: prana-based (uccara), dhyana, karana (postures), varna (letters), sthana-kalpana (place-meditation).",
       "Texts": "Tantraloka chapters 2-5 treat Anupaya, Shambhava, Shakta and the opening of Anava; later chapters cover Anava practices and the Kula ritual (ch. 29)."},
      aliases=["Four Upayas", "Anupaya", "Sambhavopaya", "Saktopaya", "Anavopaya"], tags=["upaya", "kashmir", "practice"], related=["trika", "tantraloka", "shaktipat"], sources=["muller-ortega-1989", "singh-pratyabhijnahrdayam"]),

    E("shaktipat", "Shaktipata (descent of power)",
      "The transmission of Shakti by the guru's glance, touch, word or will that awakens the disciple; in Trika it is graded in nine levels (intense, middling, mild, each in three degrees) and is the 'grace' that makes any practice possible.",
      {"Types (Abhinavagupta)": "Intense-intense, intense-middling, intense-mild; middling-intense, ... ; mild-mild (total nine; Tantraloka 13).", "Modes of transmission": "Sparsha (touch), drik (look), vacika (word), manasika (mind), shambhava (will), anupaya.", "Context": "Modern 'Shaktipat' in Siddha Yoga (Muktananda, 1908-1982) and others has this heritage."},
      aliases=["Saktipata", "Shaktipat diksha"], tags=["grace", "initiation"], related=["diksha-types", "four-upayas", "trika"], sources=["muller-ortega-1989", "dupuche-2003"]),

    E("svatantrya", "Svatantrya (absolute freedom)",
      "Central doctrine of Kashmir Shaivism: Shiva's essence is freedom (svatantrya), the capacity to manifest, conceal and reveal; liberation is recognition of this freedom as one's own.",
      {"Key": "Utpaladeva's Ishvarapratyabhijnakarika; the Pratyabhijnahrdayam's first sutra: 'Chitih svatantra vishvasiddhihetuh' (Consciousness, free, is the cause of the world's accomplishment)."},
      tags=["kashmir", "freedom"], related=["pratyabhijna", "trika"], sources=["torella-2002", "singh-pratyabhijnahrdayam"]),

    E("prakasha-vimarsha", "Prakasha and Vimarsha (light and self-awareness)",
      "Kashmir Shaivism's complementary pair: prakasha is the pure luminosity of consciousness, vimarsha is its reflexive awareness, expressed as 'aham' (I); unity of both is Shiva-Shakti.",
      {"Statement": "Without vimarsha, light would be like a crystal lacking self-awareness; vimarsha is Shakti.", "'Aham' as mantra": "The 'I' is the supreme mantra (a-ha, from first to last letter of the alphabet: A to HA contains all letters)."},
      tags=["kashmir", "consciousness"], related=["shiva-shakti", "pratyabhijna"], sources=["torella-2002", "padoux-1990"]),

    E("pramatri-seven", "Seven grades of experiencing subjects (Saptapramatri)",
      "In Trika, experiencers are graded in seven levels depending on the degree to which they know their divine nature: Sakala, Pralayakala, Vijnanakala, Mantra, Mantreshvara, Mantramaheshvara and Shiva.",
      {"Sakala": "Embodied, fully veiled (anava, mayiya, karma malas).", "Pralayakala": "Dissolution-state beings, still bound by anava and karma malas (Siddhanta account).", "Vijnanakala": "Only anava mala; pure cognitive.", "Mantra / Mantreshvara / Mantramaheshvara": "Subtler beings associated with mantra levels.", "Shiva": "Fully free."},
      tags=["kashmir", "soul"], related=["trika"], sources=["sanderson-1988"], confidence="variant"),

    E("kula-akula", "Kula and Akula",
      "Kula (clan, family, totality) is the integrated whole of manifest reality united with Shakti; Akula is Shiva's transcendent aspect; Kaula practice aims to know Kula as Akula, 'the family of Shakti' within oneself.",
      {"Kaula names": "Kula = bodily and cosmic 'family'; 'kula' also = group of 5 mahabhutas/body/senses; 'akula' = Shiva.", "In ritual": "Kula-yaga, kulacara (clan conduct), kula-guru, kula-shakti."},
      tags=["kaula", "kula"], related=["kaula", "kularnava-tantra"], sources=["muller-ortega-1989", "dyczkowski-1988"]),

    E("mantra-vs-vidya", "Mantra and Vidya (masculine and feminine mantras)",
      "In Tantric mantra theory, masculine (and neuter) formulae are called 'mantra' while feminine ones are called 'vidya'; Vidyas are female-deity mantras (e.g. Panchadashi, Shodashi), traditionally considered more potent and subtle.",
      {"Woodroffe": "Mantras are solar (masculine) or lunar (feminine), or neuter. Vidyas are those whose deity is feminine; 'Vidya' also means supreme knowledge.", "Ending marks": "Per Woodroffe (from the Tantrabhidhana): hum and phat masculine, svaha (and tham) feminine, namah neuter.", "Variants": "Different texts disagree on classification of endings; check the source commentary."},
      tags=["mantra", "vidya", "classification"], related=["mantra-gender-endings", "mantra-classification-syllables", "srividya"], sources=["woodroffe-garland", "woodroffe-shakti"], confidence="variant"),

    E("saguna-nirguna-mantra", "Mantra: with and without form",
      "Mantras may relate to a deity with form (saguna: Ganesha, Kali) or to the formless (nirguna: Om, 'So'ham', 'Aham Brahmasmi'); Tantra uses both with the deity's mantra considered the deity's sound-body (mantra-vigraha).",
      {"Examples": "Saguna: 'Om Dum Durgayai Namah'; Nirguna: 'Om', 'Hamsa/Soham'.", "Mantra-vigraha": "The mantra is the deity's embodied form in sound; images are visualised accordingly."},
      tags=["mantra", "deity"], related=["pranava-om", "ajapa-japa"], sources=["padoux-2011"]),

    E("jivanmukti", "Jivanmukti (liberation while living)",
      "A goal in tantric nondual traditions: freedom while embodied, with powers of enjoyment (bhoga) and freedom (moksha) united; the 'jivanmukta' lives in the world with awareness of identity with the Absolute.",
      {"Kashmir Shaivism": "Liberation is not postponed; abiding recognition (pratyabhijna) is jivanmukti.", "Srividya": "Union of bhoga and moksha (the 'Kaula formula': 'yatraiva bhogo moksha ca'): 'where there is enjoyment, there is liberation' (Kularnava Tantra 2.23)."},
      tags=["liberation", "goal"], related=["trika", "kaula", "bhukti-mukti"], sources=["muller-ortega-1989", "brooks-1990"]),

    E("bhukti-mukti", "Bhukti and Mukti (enjoyment and liberation)",
      "The twin aims of Tantra: bhukti (worldly enjoyment and powers, siddhis) and mukti (liberation); unlike renunciatory paths, many tantric systems claim to give both.",
      {"Statement": "Kularnava Tantra 2.23-24 (traditional rendering): 'Elsewhere there is enjoyment (bhoga) or liberation (moksha); in the Kula path both are obtained.'", "Methods": "Siddhi-oriented rites (kamya) vs liberation-oriented (nishkama) rites."},
      tags=["goal", "siddhi"], related=["jivanmukti", "siddhis-eight", "kularnava-tantra"], sources=["kularnava", "padoux-2017"]),

    E("siddhis-eight", "Ashta Siddhis (eight classical powers)",
      "Eight yogic or tantric powers named in Yoga and Tantra traditions: anima (becoming minute), mahima (great size), garima (heaviness), laghima (lightness), prapti (attainment), prakamya (irresistible will), ishitva (lordship), vashitva (control).",
      {"Texts": "Bhagavata Purana 11.15, Tantras (Sri Chakra first avarana 'Anima, Laghima...'), Patanjala Yoga Sutras (siddhis in Vibhuti pada).", "Tantric caution": "Siddhis are by-products; fixation on them obstructs liberation (Yoga Sutra 3.37)."},
      aliases=["Eight siddhis", "Ashtasiddhi"], tags=["siddhi", "powers"], related=["bhukti-mukti", "sri-yantra"], sources=["padoux-2017"]),

    E("turiya", "Turiya and the four states of consciousness",
      "The fourth state beyond waking (jagrat), dreaming (svapna) and deep sleep (sushupti); Tantra adds Turiyatita (beyond the fourth) as the integration of all states in Shiva-consciousness.",
      {"Kashmir": "Turiya pervades all states; recognising it is liberation.", "Srividya": "The nine avaranas of the Sri Chakra correspond to nine mental states from waking to savikalpa samadhi (Kamakoti tradition).", "Mantra": "AUM: A (waking), U (dream), M (sleep), silence (turiya)."},
      tags=["consciousness", "states"], related=["pranava-om", "sri-yantra"], sources=["lakshmanjoo-1985", "muller-ortega-1989"]),

    E("anuttara", "Anuttara (the Unsurpassed)",
      "The Absolute in Trika: 'that beyond which there is nothing' (an-uttara); symbolised by the first letter 'A' (the nondual source of the alphabet); also the name of Abhinavagupta's highest teaching ('Anuttara Trika').",
      {"In the alphabet": "a = anuttara, ā = ānanda, i = icchā, ī = īśānā, u = unmeṣa, ū = ūnatā (and so on through the sixteen vowels, per Abhinavagupta's Tantrasara/Paratrimshika): the vowels are phases of Shiva's self-manifestation.", "Texts": "Tantrasara, Paratrimshika Vivarana, Tantraloka ch.3."},
      tags=["kashmir", "alphabet"], related=["trika", "matrika", "paratrimshika"], sources=["singh-paratrimshika", "muller-ortega-1989"]),

    E("ahambhava", "Aham (I) as the supreme mantra",
      "In Kashmir Shaivism, 'aham' comprises the first letter 'a' and the last 'ha' plus bindu: the whole alphabet (hence all mantras and the universe) as the Self's 'I'; also the 'Ahamvimarsha' (self-awareness) of Shiva.",
      {"Form": "A + HA + anusvara = AHAM (a-ha-m), the alphabet from first to last letter.", "Application": "Meditation on 'I' as the all-containing awareness; 'So'ham/Hamsa' as breath-mantra (inhalation 'sa', exhalation 'ham')."},
      tags=["kashmir", "mantra", "aham"], related=["ajapa-japa", "anuttara", "matrika"], sources=["padoux-1990", "muller-ortega-1989"]),

    E("sat-karma-shatkarma", "Shatkarma (the six rites: shanti, vashikarana, stambhana, vidveshana, uccatana, marana)",
      "A classical medieval classification of the practical aims of tantric rites into six: pacification (shanti), subjugation or influence (vashikarana), immobilisation (stambhana), causing enmity (vidveshana), driving away (uccatana) and destruction (marana).",
      {"Historical note": "Found in Mantra Shastra manuals (Mantra Mahodadhi, Sharada Tilaka, Prapanchasara, Kularnava) and Buddhist tantras (four rites: shanti, pushti, vashya, abhichara).", "Ethical caution": "Coercive and harmful rites (vashikarana, vidveshana, uccatana, marana) are described in the manuals; tradition itself warns that misuse rebounds on the performer, and many lineages forbid them. This MCP gives no procedures for such rites.",
       "Peaceful categories": "Shanti (pacification), pushti (nourishment/prosperity), vashya (attracting favour), akarshana; the later Buddhist scheme: shanti, pushti, vashya, abhichara."},
      aliases=["Six rites", "Shat Karma", "Satkarma (tantric)"], tags=["shatkarma", "ritual", "ethics"], related=["mantra-for-purpose-guide", "mantra-misuse-ethics"], sources=["padoux-2011", "goudriaan-gupta-1981", "mantra-mahodadhi"], confidence="established",
      notes="Not to be confused with the Hatha Yoga shatkarma (six cleansing techniques)."),
]
