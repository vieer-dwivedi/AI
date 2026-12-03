"""Ethics, cautions, misconceptions, FAQ and study guidance."""
from .base import make

E = make("ethics")

ENTRIES = [
    E("tantra-misconceptions", "Common misconceptions about Tantra",
      "Popular culture often reduces Tantra to sex or black magic; scholarship shows a vast, mostly ritual, devotional and philosophical tradition, with sexual rites a small, contextual element in some Kaula lineages.",
      {"Myth 1: Tantra = sex": "Most Tantric texts concern worship, mantra, mandala, initiation, yoga, medicine, temple building and philosophy; sexual rites appear in a minority of texts and are often symbolic.",
       "Myth 2: Tantra = black magic": "Mantra Shastra includes protective, healing and prosperity rites; harmful rites are a small and ethically criticised portion.",
       "Myth 3: Tantra is ancient and unchanged": "Tantric traditions developed from c. 5th-7th century onward and have changed extensively; many texts (e.g. Mahanirvana) are late.",
       "Myth 4: Tantra is only Hindu": "Buddhist, Jain and folk Tantras exist.", "Myth 5: Tantra rejects morality": "Tantric texts stress guru-guidance, purity of intention and discipline.",
       "Myth 6: Mantras work like spells": "In the traditions, mantra effectiveness depends on initiation, devotion, ethics and practice; results are not guaranteed.", "Myth 7: Neo-tantra is the real Tantra": "Modern 'tantric sex' workshops are a 20th-century Western development."},
      aliases=["tantra myths", "tantra is not sex", "what tantra is not"], tags=["misconceptions", "ethics"], related=["tantra-definition", "neotantra", "mantra-misuse-ethics"], sources=["urban-2003", "white-2000", "padoux-2017"], confidence="established"),

    E("responsible-study-guide", "How to study Tantra and mantra responsibly",
      "A practical guide: begin with scholarly overviews, read translated primary texts, distinguish scholarship from practice, find a qualified teacher before any intensive practice, and check claims against reliable sources.",
      {"Steps": ["Read an overview (Padoux, The Hindu Tantric World; Flood, The Tantric Body; Wallis, Tantra Illuminated)", "Read a primary text in translation (Vijnana Bhairava; Spanda Karikas; Saundaryalahari)", "Study the Sanskrit alphabet and basic pronunciation", "Learn mantra pronunciation from a teacher or reliable recordings", "Join a lineage-based class for practice", "Cross-check online claims against peer-reviewed or lineage-based sources"],
       "Red flags": ["Promises of guaranteed wealth, love or revenge", "Demands for large payments for 'secret' mantras", "Pressure to break laws or harm yourself or others", "Teachers who isolate students or demand sex or obedience"],
       "Where to read": "See list_sources and the bibliography."},
      aliases=["study tantra", "learn tantra", "beginner guide", "where to start"], tags=["study", "guidance"], related=["learning-path-beginner", "guru-role", "tantra-misconceptions"], sources=["padoux-2017", "flood-2006", "wallis-2012"], confidence="established"),

    E("diksha-needed-faq", "Do I need initiation to chant a mantra?",
      "Traditions differ: strict lineages hold that Tantric mantras (especially seed and deity-vidya mantras) should be received from a guru; devotional, Vedic and Puranic mantras such as the Gayatri, Panchakshari, Mahamrityunjaya and Om Mani Padme Hum are widely chanted by lay people; Buddhist traditions often permit recitation of Avalokiteshvara, Tara and Medicine Buddha mantras as blessings.",
      {"Traditional orthodoxy": "Initiation (diksha) is required to give mantra full efficacy; uninitiated japa is considered ineffective or risky by some.", "Modern view": "Many teachers (Ramakrishna lineage, Gaudiya, Sri Vaishnava, Buddhist lay traditions) encourage devotional chanting of open mantras.",
       "Practical advice": "Start with open, devotional mantras; for advanced tantric mantras, seek a guru; do not chant demanding mantras in a state of distress without guidance.", "Honesty": "No server can authorise a mantra; this knowledge base documents texts and traditions."},
      aliases=["is diksha required", "mantra without guru", "can I chant bija mantras"], tags=["faq", "mantra", "initiation"], related=["diksha-types", "diksha-mantra-guidelines", "guru-role"], sources=["padoux-2011", "woodroffe-garland"], confidence="variant"),

    E("mantra-mental-health-note", "Mantra and meditation: wellbeing notes",
      "Mantra repetition and meditation are generally calming, but intense practice (long retreats, breath retention, fasting) can occasionally trigger anxiety, dissociation or other distress in vulnerable people; moderation, sleep and professional support matter.",
      {"General": ["Keep practice sessions moderate if new", "Maintain sleep, food and social contact", "Stop and seek professional help if you experience persistent distress, intrusive thoughts or loss of grounding", "Do not use practice to replace medical or psychiatric treatment"],
       "Research": "Studies on mindfulness and meditation (e.g., Britton, Lindahl) document adverse effects in a minority; see 'Varieties of Contemplative Experience' (Lindahl et al., 2017)."},
      aliases=["meditation adverse effects", "mantra anxiety", "tantra mental health"], tags=["safety", "wellbeing"], related=["kundalini-safety", "mantra-misuse-ethics"], sources=["flood-2006"], confidence="established",
      notes="This server provides cultural and textual information, not medical advice."),

    E("authenticity-and-sources", "Authenticity: how to judge a text, translation or claim",
      "Evaluate sources by: critical editions and academic translations over devotional paraphrases; dating by scholarship; whether a quoted verse is in the original; and whether claims about 'ancient secret' are historical.",
      {"Hierarchy": ["Critical editions (KSTS, IFP/EFEO, Gaekwad's Oriental Series)", "Scholarly translations (Brill, SUNY, Motilal, Routledge)", "Lineage commentaries (insider, valuable but doctrinal)", "Popular books and websites (variable)"],
       "Pitfalls": ["Woodroffe's era translations rely on Bengali pandits and may reflect their schools", "Attribution of texts to famous authors (e.g., Shankara) is often traditional rather than historical", "Mantra texts online may contain typos; compare with printed editions", "Some pseudo-tantric 'ancient' texts are modern compilations"],
       "Verification": "Use verify tools: analyze_mantra to check syllable counts and the bibliography for references."},
      aliases=["source criticism", "how to verify tantra texts", "reliable tantra sources"], tags=["sources", "methodology"], related=["responsible-study-guide"], sources=["goudriaan-gupta-1981", "sanderson-2009"], confidence="established"),

    E("gender-caste-in-tantra", "Women, caste and Tantra: tradition and critique",
      "Many Tantric traditions claim to be open to all castes and to both sexes (Mahanirvana Tantra, Kularnava), and women teachers (Bhairavis, Yoginis, Gurumas) are historically attested; yet orthodox lineages have restricted initiation, and ritual use of women has also been exploited; modern scholarship examines both liberation and abuse.",
      {"Claims of openness": "Kaula texts say the Kula path is open to all; Mahanirvana ch.8 permits women's initiation.", "Historical practice": "Brahmin-dominated South Indian Srividya and Kerala Tantra restrict many rites; Bengal and Nepal show greater diversity.",
       "Concerns": "Reports of abuse of women and disciples in some modern guru movements; scholars (Urban, Kripal) discuss power dynamics.", "Today": "Many lineages have women gurus and open initiation."},
      aliases=["women in tantra", "caste tantra", "tantra and equality"], tags=["gender", "caste", "ethics"], related=["guru-role", "kaula", "mahanirvana-tantra"], sources=["urban-2003", "white-2003", "mcdaniel-2004"], confidence="variant"),

    E("cultural-appropriation-respect", "Respect and context: learning Tantra across cultures",
      "Tantric practices are living religious traditions; respectful engagement involves learning from teachers, acknowledging sources, avoiding commercial exploitation of sacred symbols, and recognising that rituals and symbols (e.g., Sri Yantra, Mahavidya images) have devotional significance.",
      {"Suggestions": ["Credit lineages and teachers", "Avoid sexualised or trivial uses of deities", "Support community-based institutions", "Ask permission before photographing rites"], "Context": "Debates over 'neo-tantra' and commodification are discussed in Urban (2003)."},
      aliases=["respectful practice", "appropriation tantra", "tantra etiquette"], tags=["ethics"], related=["neotantra", "tantra-misconceptions"], sources=["urban-2003"], confidence="established"),

    E("legal-and-safety-notes", "Legal and safety notes for ritual practice",
      "Ritual practices should comply with local law and basic safety: fire (homa) requires ventilation and safety; cremation-ground practice is typically illegal; animal sacrifice is regulated in many places; substances (alcohol, intoxicants) are restricted; and nobody should be coerced into any rite.",
      {"Points": ["Fire safety for homa and lamps", "No trespass in cremation grounds", "Animal sacrifice laws vary (e.g., banned in several Indian states)", "Alcohol and drugs: follow laws; use substitutes", "Consent and age of consent are non-negotiable", "Respect the dead, avoid human remains"]},
      aliases=["legal safety tantra", "safe rituals"], tags=["safety", "legal"], related=["smashana-sadhana", "homa", "panchamakara"], sources=["padoux-2017"], confidence="established"),

    E("learning-path-beginner", "Learning path: beginner",
      "A suggested sequence for a first-time reader: (1) What is Tantra, (2) Shiva-Shakti, (3) Mantra theory, (4) Sanskrit alphabet and pronunciation, (5) The Sri Yantra or the chakra system overview, (6) Practice: simple open mantras (Gayatri, Panchakshari) with a teacher, (7) Primary text: Vijnana Bhairava.",
      {"Sequence": ["tantra-definition", "tantra-misconceptions", "shiva-shakti", "mantra-definition", "mantra-anatomy", "para-vak-levels", "sanskrit-alphabet-tantric", "chakra-system-overview", "sri-yantra", "vijnana-bhairava-tantra"], "Reading": "Padoux's The Hindu Tantric World (2017); Wallis's Tantra Illuminated (2012); Flood's The Tantric Body (2006)."},
      aliases=["beginner path", "start here", "intro to tantra"], tags=["learning-path"], related=["responsible-study-guide"], sources=["padoux-2017", "wallis-2012", "flood-2006"], confidence="established"),

    E("learning-path-intermediate", "Learning path: intermediate",
      "For students with the basics: study Sanderson's overview of Shaivism and Tantra, the Spanda Karikas, the Pratyabhijna Hrdayam, Kinsley on the Mahavidyas, Brooks on Srividya; learn nyasa, japa, purascharana theory; read Woodroffe critically; study basic Sanskrit.",
      {"Sequence": ["shaivism-mantramarga", "trika", "pratyabhijna", "spanda", "thirty-six-tattvas", "four-upayas", "nyasa-types", "purascharana-process", "dasha-mahavidya", "srividya"], "Primary": "Spanda Karikas, Pratyabhijnahrdayam, Shiva Sutras."},
      aliases=["intermediate path"], tags=["learning-path"], related=["learning-path-beginner", "learning-path-advanced"], sources=["sanderson-1988", "brooks-1990", "kinsley-1997"], confidence="established"),

    E("learning-path-advanced", "Learning path: advanced",
      "For advanced students: Abhinavagupta's Tantraloka and Tantrasara (with Jayaratha), Malinivijayottara, Svacchanda Tantra, Kubjikamata, Nityashodashikarnava and Yoginihridaya with commentaries; Sanskrit manuscripts; Sanderson's papers.",
      {"Sequence": ["tantraloka", "tantrasara", "malinivijayottara", "svacchanda-tantra", "kubjikamata", "nityashodashikarnava", "yoginihridaya", "brahmayamala"], "Resources": "Muktabodha, GRETIL, KSTS volumes, IFP editions."},
      aliases=["advanced path"], tags=["learning-path"], related=["learning-path-intermediate"], sources=["sanderson-2009", "abhinavagupta-tantraloka", "dyczkowski-1988"], confidence="established"),

    E("learning-path-buddhist", "Learning path: Vajrayana",
      "A path for students of Buddhist Tantra: Buddhist foundations (Lamrim), Vajrayana overview (Snellgrove, Davidson), Guhyasamaja/Hevajra/Chakrasamvara, the four initiations, generation and completion stages, mahamudra and dzogchen, Shingon for East Asia.",
      {"Sequence": ["vajrayana", "vajrayana-four-classes", "buddhist-abhisheka-four", "generation-completion-stage", "samaya-vows", "ngondro", "six-yogas-naropa", "mahamudra", "dzogchen", "shingon"], "Resources": "84000, BDRC, Orzech et al. (2011)."},
      aliases=["vajrayana path"], tags=["learning-path", "buddhist"], related=["vajrayana"], sources=["snellgrove-1987", "davidson-2002", "orzech-2011"], confidence="established"),

    E("learning-path-mantra", "Learning path: Mantra Shastra",
      "For mantra students: definitions and levels of speech, matrika, bijas, anatomy of a mantra, nyasa, japa and malas, purascharana, samskaras, siddhi, ethics; then Sharada Tilaka and Mantra Mahodadhi; Padoux's Tantric Mantras.",
      {"Sequence": ["mantra-definition", "para-vak-levels", "matrika", "mantra-anatomy", "mantra-classification-syllables", "nyasa-types", "japa-types", "purascharana-process", "mantra-samskaras-ten", "mantra-siddhi-stages", "mantra-misuse-ethics"], "Primary": "Sharada Tilaka, Mantra Mahodadhi, Prapanchasara."},
      aliases=["mantra path"], tags=["learning-path", "mantra"], related=["mantra-definition"], sources=["padoux-2011", "woodroffe-garland"], confidence="established"),
]
