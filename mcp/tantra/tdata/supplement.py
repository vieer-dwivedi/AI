"""Supplementary entries: concepts referenced elsewhere and topics added after gap analysis."""
from .base import make

Th = make("mantra-theory")
Tr = make("tradition")
Ca = make("calendar")
Et = make("ethics")

ENTRIES = [
    Th("bija-theory", "Bija theory: how seed syllables are built and read",
       "In Mantra Shastra a bija (seed) is a short syllable, typically consonant(s) + vowel + bindu (anusvara) or visarga, read by assigning a meaning to each component: consonant (the deity/force), vowel (its power or quality), nada/bindu (the sound's resonance and completion).",
       {"Parts": {"Consonant(s)": "Name the force or deity (e.g., ha = Shiva, ra = fire/Prakriti, ka = Kali/Kama).", "Vowel": "Gives mode or power (e.g., ī = Mahamaya, ū = protection/Bhairava).", "Bindu (ṃ)": "The point of manifestation/sorrow-remover; closes the seed with resonance.", "Visarga (ḥ)": "Emission or release (used in sauḥ, hrīḥ)."},
        "Example (hrīṃ)": "ha = Shiva; ra = Prakriti; ī = Mahamaya; nada = Mother of the universe; bindu = remover of sorrow.",
        "Method": "Traditional commentators decompose each bija letter-by-letter; different texts assign different deities to the same letter, so decompositions are interpretive not linguistic.",
        "Tools": "analyze_mantra reports the bijas detected; get_bija gives each seed's entry."},
       aliases=["seed syllable theory", "bijakshara", "how bija mantras are made"], tags=["bija", "theory"], related=["hrim-bija", "shrim-bija", "klim-bija", "krim-bija", "nada-bindu-kala", "matrika"], sources=["woodroffe-garland", "padoux-2011", "sharada-tilaka"], confidence="traditional"),

    Th("mantra-for-purpose-guide", "Mantras by traditional aim: a guide to the classical associations",
       "Mantra manuals pair aims with deities and mantra families; this guide lists the widely documented associations for peaceful, protective and spiritual aims (it deliberately omits harmful rites).",
       {"Removal of obstacles, beginnings": "Ganapati (ganapati-mantra, gam-bija)", "Learning, speech, arts": "Sarasvati (aim-bija, sarasvati-bija-mantra), Dakshinamurti, Manjushri",
        "Health, long life, healing": "Mahamrityunjaya, Dhanvantari, Medicine Buddha", "Protection, courage": "Narasimha, Hanuman, Durga (navarna-mantra), Sudarshana, Pratyangira",
        "Prosperity, auspiciousness": "Lakshmi/Kamala (shrim-bija, lakshmi-mantra)", "Devotion and liberation": "Panchakshara, Narayana Ashtakshara, Gayatri, Om, Soham", "Peace": "Shanti mantras",
        "Compassion": "Om Mani Padme Hum, Tara", "Transformation, fearlessness": "Kali, Bhairava, Tara (initiation-based)", "Planetary pacification": "Navagraha mantras",
        "Not covered": "Coercive, controlling or harmful rites (vashikarana, vidveshana, uccatana, marana) are not provided by this server."},
       aliases=["mantra for wealth", "mantra for health", "mantra for protection", "which mantra for"], tags=["purpose", "guide"], related=["mantra-misuse-ethics", "sat-karma-shatkarma", "diksha-needed-faq"], sources=["mantra-mahodadhi", "padoux-2011"], confidence="variant",
       notes="Traditional associations, not guarantees of outcomes; this is cultural information, not medical, legal or financial advice."),

    Th("mantra-theory-sources", "Primary and secondary sources for Mantra Shastra",
       "Core primary sources: Sharada Tilaka, Mantra Mahodadhi, Prapanchasara, Tantrasara (Krishnananda), Kularnava, Tantraloka ch.3, Paratrimshika Vivarana, Shiva Sutras; core scholarship: Padoux's Vac and Tantric Mantras, Woodroffe's Garland of Letters, Gonda's Medieval Religious Literature.",
       {"Primary": ["Sharada Tilaka", "Mantra Mahodadhi", "Prapanchasara", "Brihat Tantrasara", "Tantraloka (ch.3)", "Paratrimshika Vivarana", "Kularnava Tantra"], "Secondary": ["Padoux 1990, 2011", "Woodroffe 1922", "Gonda 1977", "Goudriaan & Gupta 1981"]},
       aliases=["mantra shastra books", "mantra bibliography"], tags=["sources", "mantra"], related=["sharada-tilaka-text", "mantra-mahodadhi", "prapancasara-text", "tantraloka"], sources=["padoux-1990", "padoux-2011", "woodroffe-garland", "gonda-1977"], confidence="established"),

    Ca("nitya-for-tithi", "Nitya for each waxing tithi (Srividya)",
       "The Srividya mapping of the fifteen Nityas to the tithis of the bright fortnight: Pratipada-Kameshvari, Dvitiya-Bhagamalini, Tritiya-Nityaklinna, Chaturthi-Bherunda, Panchami-Vahnivasini, Shashthi-Mahavajreshvari, Saptami-Shivaduti, Ashtami-Tvarita, Navami-Kulasundari, Dashami-Nitya, Ekadashi-Nilapataka, Dvadashi-Vijaya, Trayodashi-Sarvamangala, Chaturdashi-Jvalamalini, Purnima-Chitra.",
       {"Waxing (Shukla) table": {"1": "Kameshvari", "2": "Bhagamalini", "3": "Nityaklinna", "4": "Bherunda", "5": "Vahnivasini", "6": "Mahavajreshvari", "7": "Shivaduti", "8": "Tvarita", "9": "Kulasundari", "10": "Nitya", "11": "Nilapataka", "12": "Vijaya", "13": "Sarvamangala", "14": "Jvalamalini", "15": "Chitra"},
        "Waning (Krishna) fortnight": "The order is traditionally reversed through the dark half; sources differ, so this server reports it as a variant.", "Tool": "nitya_for_tithi(tithi, paksha)"},
       aliases=["nitya tithi", "tithi nitya table"], tags=["tithi", "srividya"], related=["nityas-fifteen", "tithis-fifteen"], sources=["brooks-1992", "tigunait-1998"], confidence="variant"),

    Tr("shambhala", "Shambhala (Kalachakra tradition)",
       "A legendary kingdom in the Kalachakra Tantra tradition, ruled by a lineage of Kalkin kings (starting with Suchandra) who preserve the tantra; its mythical geography has been identified with places in Central Asia by various traditions and writers, while scholars treat it as a symbolic and literary construct.",
       {"Role": "Origin myth of the Kalachakra; eschatological 'war of Shambhala'.", "Interpretation": "Both outer (geographical) and inner (meditative) readings are used by Tibetan teachers.", "Scholarship": "Newman (1987), Davidson (2002) on the Kalachakra context."},
       aliases=["Shambala", "Shangri-La (popular)"], tags=["buddhist", "kalachakra", "myth"], related=["kalachakra-tantra", "vajrayana"], sources=["davidson-2002"], confidence="traditional"),
]
