"""Sacred time: tithis, nights, festivals, weekday deities, planets, muhurta."""
from .base import make
from .nakshatras import NAKSHATRAS

E = make("calendar")

_nak_lines = [f"{i + 1}. {n[0]} (lord {n[2]}): {' '.join(n[3])}" for i, n in enumerate(NAKSHATRAS)]

ENTRIES = [
    E("tithis-fifteen", "Tithis: the lunar days",
      "A tithi is one-thirtieth of a lunar month (the time for the Moon to gain 12° on the Sun); there are 30 per month, 15 in the bright fortnight (Shukla paksha) and 15 in the dark (Krishna paksha), named Pratipada (1) to Chaturdashi (14), Purnima (15 of Shukla) and Amavasya (15 of Krishna).",
      {"Names": "1 Pratipada, 2 Dvitiya, 3 Tritiya, 4 Chaturthi, 5 Panchami, 6 Shashthi, 7 Saptami, 8 Ashtami, 9 Navami, 10 Dashami, 11 Ekadashi, 12 Dvadashi, 13 Trayodashi, 14 Chaturdashi, 15 Purnima/Amavasya",
       "Tantric uses": "Ashtami and Chaturdashi (Shaktas, Bhairava); Amavasya (Kali, Tara, Dhumavati); Purnima (Lalita, Satyanarayana); Chaturthi (Ganapati); Ekadashi (Vishnu); Trayodashi/Pradosha (Shiva).",
       "Srividya Nityas": "In the waxing fortnight each tithi is ruled by a Nitya (Kameshvari to Chitra); see nityas-fifteen and nitya_for_tithi.",
       "Caution": "Tithi boundaries depend on location and the almanac; consult a panchang for exact times."},
      aliases=["tithi", "panchang tithi", "lunar day"], tags=["calendar", "tithi"], related=["nityas-fifteen", "navaratri", "maha-shivaratri"], sources=["padoux-2017"], confidence="established"),

    E("navaratri", "Navaratri (the nine nights of the Goddess)",
      "Four Navaratris recur each year: Chaitra (Vasanta) and Ashvin (Sharada) are the 'Prakata' (public) ones, while Ashadha and Magha are the 'Gupta' (secret) Navaratris emphasised in Tantric traditions; Sharada Navaratri (Ashvin Shukla 1-9) ends with Vijayadashami.",
      {"Sharada Navaratri": "Ashvin Shukla Pratipada to Navami (Sept-Oct); Durga Puja in Bengal (Shashthi to Dashami); Nava Durga worship; Chandi Path.", "Chaitra (Vasanta) Navaratri": "Chaitra Shukla 1-9 (March-April), ending with Rama Navami.", "Gupta Navaratri": "Ashadha and Magha Shukla Pratipada to Navami; the ten Mahavidyas are the focus in Tantric lineages.",
       "Practice": "Fasting, Devi Mahatmya recitation, Navarna japa, Kumari puja, Kanya pujan, Sri Chakra navavarana puja (Srividya), garba and dandiya in Gujarat."},
      aliases=["navratri", "durga puja", "gupta navaratri"], tags=["calendar", "festival", "goddess"], related=["nava-durga", "chandi-path", "devi-mahatmya", "kumari-puja"], sources=["mcdaniel-2004", "kinsley-1997"], confidence="established"),

    E("maha-shivaratri", "Maha Shivaratri",
      "The great night of Shiva, observed on Krishna Chaturdashi of Magha (Phalguna in the Purnimanta calendar), usually February-March, with all-night vigil, abhisheka of the linga and Panchakshara japa; important in Kashmir Shaivism (Herath) and Shaiva Siddhanta.",
      {"Practice": "Fasting, four prahar puja, Rudram, Panchakshara japa, night vigil (jagarana).", "Kashmir": "Herath (Hara-ratri) is celebrated by Kashmiri Pandits as the day Shiva appeared as the vatuka (pot)."},
      aliases=["shivaratri", "mahashivratri", "herath"], tags=["calendar", "shiva"], related=["namah-shivaya", "mahamrityunjaya-mantra"], sources=["padoux-2017"], confidence="established"),

    E("amavasya-tantric", "Amavasya (new-moon night) in Tantra",
      "The new-moon night (Amavasya) is regarded as potent for Kali, Tara, Dhumavati and Bhairava worship, ancestors (pitri tarpana) and cremation-ground traditions; it is also associated with the 16th Nitya (Lalita) as the invisible kala.",
      {"Kali Puja": "Amavasya of Ashvin/Kartika (Diwali night in Bengal and Odisha).", "Pitri tarpana": "Offerings to ancestors on Amavasya (especially Mahalaya Amavasya, Pitri Paksha end).", "Caution": "Night-time and cremation-ground rites are not advised without a guide; this server does not provide procedures."},
      aliases=["new moon", "amavasya", "kali puja night"], tags=["calendar", "kali"], related=["kali-mahavidya", "tara-mahavidya", "tithis-fifteen"], sources=["mcdaniel-2004"], confidence="established"),

    E("jayanti-mahavidyas", "Mahavidya Jayantis (commonly given dates)",
      "Traditional 'birth anniversaries' of the Ten Mahavidyas are celebrated on particular tithis, though regional almanacs differ.",
      {"Commonly cited": {"Kali": "Bhadrapada Krishna Ashtami (variant)", "Tara": "Chaitra Shukla Navami (variant)", "Tripura Sundari (Shodashi)": "Magha Purnima (Lalita Jayanti)", "Bhuvaneshvari": "Bhadrapada Shukla Ashtami (variant)", "Tripura Bhairavi": "Margashirsha Purnima (variant)",
                          "Chinnamasta": "Vaishakha Shukla Chaturdashi", "Dhumavati": "Jyeshtha Shukla Ashtami", "Bagalamukhi": "Vaishakha Shukla Ashtami", "Matangi": "Vaishakha Shukla Tritiya (Akshaya Tritiya)", "Kamala": "Kartika Amavasya (Diwali)"}},
      aliases=["mahavidya jayanti", "mahavidya festival dates"], tags=["calendar", "mahavidya"], related=["dasha-mahavidya"], sources=["kinsley-1997"], confidence="variant",
      notes="These dates are popularly cited and vary by region and almanac; confirm with a local panchang."),

    E("weekday-deities", "Weekday (vāra) deities",
      "Traditional correspondences: Sunday - Surya; Monday - Shiva/Chandra; Tuesday - Hanuman, Kartikeya, Durga/Kali; Wednesday - Ganesha, Vishnu; Thursday - Vishnu, Dakshinamurti, Guru (Brihaspati); Friday - Lakshmi, Devi; Saturday - Shani, Hanuman, Bhairava.",
      {"Table": {"Sun": "Surya", "Mon": "Shiva, Chandra", "Tue": "Hanuman, Kartikeya, Durga/Kali, Mangala", "Wed": "Ganesha, Vishnu, Budha", "Thu": "Vishnu, Dakshinamurti, Brihaspati", "Fri": "Lakshmi, Devi, Shukra", "Sat": "Shani, Hanuman, Bhairava"}},
      aliases=["vara deities", "day of the week deity"], tags=["calendar"], related=["navagraha-table"], sources=["padoux-2017"], confidence="variant", notes="Regional traditions vary; e.g., Tuesday is for Hanuman in North India and Murugan in the South."),

    E("navagraha-table", "Navagraha table (day, gem, grain, direction)",
      "The nine planets (navagraha) with their traditional days, gems, grains and directions as used in Jyotisha remedial practice and graha-shanti rites.",
      {"Surya": "Sunday; ruby; wheat; East", "Chandra": "Monday; pearl; rice; Northwest", "Mangala": "Tuesday; red coral; toor/red lentil; South", "Budha": "Wednesday; emerald; green gram (moong); North", "Guru (Brihaspati)": "Thursday; yellow sapphire; chickpea (chana dal); Northeast",
       "Shukra": "Friday; diamond; white beans / rice; Southeast", "Shani": "Saturday; blue sapphire; sesame; West", "Rahu": "(Saturday) hessonite (gomed); black gram (urad); Southwest", "Ketu": "(Tuesday) cat's eye; horse gram (kulthi); no fixed direction (North-west in some)",
       "Mantras": "See navagraha-mantras."},
      aliases=["nine planets", "graha table", "graha gems"], tags=["calendar", "jyotisha", "graha"], related=["navagraha-mantras", "weekday-deities"], sources=["padoux-2017"], confidence="variant",
      notes="Gem and grain assignments are widely published but vary a little between almanacs. Gemstone use is a Jyotisha practice and is not a medical or financial recommendation."),

    E("nakshatras-twenty-seven", "The 27 Nakshatras with their name-syllables and lords",
      "The 27 lunar mansions with the four starting syllables (padas) traditionally used for names and for tara-bala mantra tests, and their Vimshottari dasha lords.",
      {"List": _nak_lines, "Note": "Each nakshatra spans 13°20′ of the zodiac; each pada 3°20′; the 108 padas map to the 108 beads of a mala in some traditions."},
      aliases=["nakshatra", "lunar mansions", "birth stars", "nakshatra syllables", "108 padas"], tags=["calendar", "nakshatra", "jyotisha"], related=["tara-bala-method", "tithis-fifteen"], sources=["padoux-2017"], confidence="established"),

    E("brahma-muhurta", "Brahma-muhurta and timing of japa",
      "The pre-dawn period roughly 96 minutes before sunrise (the 14th muhurta of the night), considered ideal for meditation, study and mantra practice; also the sandhya (dawn, noon, dusk) junctions.",
      {"Timing": "Brahma-muhurta ≈ 1 hour 36 minutes to 48 minutes before sunrise (variants: 4-6 AM).", "Sandhyas": "Dawn, noon and dusk are traditional japa times; midnight (Nisha) is also used for Kali and Tara in Tantra.", "Practical": "Regularity matters more than the exact clock time; adjust for health and family life."},
      aliases=["brahma muhurta", "auspicious time for japa", "muhurta"], tags=["calendar", "practice"], related=["tantric-daily-practice", "japa-types"], sources=["padoux-2017"], confidence="variant"),

    E("eclipse-mantra-tradition", "Eclipses (grahana) and mantra practice",
      "Traditional Hindu and Buddhist teaching holds that mantra repetition during solar and lunar eclipses is greatly multiplied in effect; practitioners observe fasting restrictions and perform bathing afterwards; temples close during the eclipse and reopen after purification.",
      {"Traditional claim": "Japa during an eclipse is said to give results equal to many multiples of ordinary japa (numbers vary widely).", "Caution": "Never look at a solar eclipse without proper eye protection; fasting is not advisable for people with medical needs."},
      aliases=["grahana", "eclipse japa", "surya grahan"], tags=["calendar"], related=["japa-types"], sources=["padoux-2017"], confidence="traditional"),
]
