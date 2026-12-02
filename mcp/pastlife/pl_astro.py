"""Past-life astrology: Jyotish (Vedic) and Western nodal lore.

IMPORTANT: this is traditional interpretive lore. It has no empirical validation as a method of learning about past lives; the best-known
controlled test of astrological chart matching (Carlson, Nature 318:419-425, 1985) found astrologers performed at chance. The server
reports what the traditions say, and the astro tool takes placements supplied by the user (it does not compute charts; use the
user's Jyotish MCP servers for that).
"""

from pl_kb import E

KARMA_TYPES = {
    "sanchita": "The accumulated store of karma from all past lives, not yet ripened; in the chart it is read as the overall potential (esp. the 'Janma' chart and natal yogas).",
    "prarabdha": "The portion of sanchita ripening in this life; read from the birth chart and the planetary periods (dashas) as the unfolding script.",
    "kriyamana": "Karma being created now by present choices (also called agami); this is where freewill and remedies are said to act.",
}

HOUSE_THEMES = {
    1: "Self, body and temperament as inherited tendency; the 'ascendant' is read as the soul's current vehicle.",
    2: "Family of origin, speech, values and wealth patterns carried forward.",
    3: "Courage, siblings, skills practised earlier (arts, writing, effort).",
    4: "Home, mother, emotional roots; ancestral land and inner security.",
    5: "Purva punya (merit from past lives): intelligence, creativity, mantra, children, devotion; the 5th and its lord show the 'store of merit' (classically, the trikona).",
    6: "Debts, enemies, service, illness; unresolved obligations (rina).",
    7: "Partners and contracts; relationships thought to have prior bonds ('karmic' partners).",
    8: "Transformation, hidden matters, inheritance, occult study; deep unresolved patterns and sudden events.",
    9: "Dharma and fortune (bhagya): the guru, merit and the results of earlier right action; classical 'past-life merit' house with the 5th.",
    10: "Vocation and public action; karma-yoga in the present life.",
    11: "Gains, networks, fulfilment of desires seeded earlier.",
    12: "Moksha, loss, foreign lands, retreat, subconscious; the traditional house of endings and of what is carried from previous lives into spiritual release.",
}

# Ketu = what is 'carried', mastered and ready to be released. Rahu (opposite house) = where hunger and growth are focused.
KETU_IN_HOUSE = {
    1: "Detachment from ego and body-identity; spontaneous spirituality; sense of being 'old' or apart; Rahu in the 7th pulls toward partnership lessons.",
    2: "Detachment from family wealth and speech; frugality; past mastery of oratory or tradition; Rahu in the 8th.",
    3: "Self-reliance and courage from earlier practice; little interest in self-promotion; Rahu in the 9th.",
    4: "Rootlessness, emotional detachment from home or mother; past-life settledness; Rahu in the 10th.",
    5: "Past-life learning and mantra/devotion; unusual or delayed relationship to children and romance; Rahu in the 11th.",
    6: "Service and healing skills carried over; reduced enemies; difficulties digesting conflict; Rahu in the 12th.",
    7: "Past-life partnership karma; detachment in marriage and contracts; Rahu in the 1st.",
    8: "Interest in the occult, research and death; past-life depth; Rahu in the 2nd.",
    9: "Past-life religious practice and philosophy; scepticism toward institutions; Rahu in the 3rd.",
    10: "Past-life authority; detachment from career status; Rahu in the 4th.",
    11: "Past-life networks and gains; indifference to social recognition; Rahu in the 5th.",
    12: "Strong moksha pull; past-life renunciation; liberation tendencies and dream-states; Rahu in the 6th. Classical lore calls Ketu in the 12th favourable for liberation.",
}

# Western south node by sign: pattern carried from past; north node: growth direction (opposite sign)
WESTERN_SOUTH_NODE = {
    "aries": "Habit of self-reliance and impulsive action; growth toward cooperation (north node Libra).",
    "taurus": "Security, possessions and comfort; growth toward transformation and shared resources (north node Scorpio).",
    "gemini": "Information and many-sided curiosity; growth toward meaning and faith (north node Sagittarius).",
    "cancer": "Family and emotional dependency; growth toward public responsibility (north node Capricorn).",
    "leo": "Self-display and drama; growth toward group service (north node Aquarius).",
    "virgo": "Analysis and perfectionism; growth toward faith and surrender (north node Pisces).",
    "libra": "People-pleasing and partnership; growth toward independence (north node Aries).",
    "scorpio": "Intensity and control of power; growth toward stability and self-worth (north node Taurus).",
    "sagittarius": "Belief and generalisation; growth toward curiosity and listening (north node Gemini).",
    "capricorn": "Duty and ambition; growth toward nurturing and vulnerability (north node Cancer).",
    "aquarius": "Detachment and group identity; growth toward heart-centred self-expression (north node Leo).",
    "pisces": "Escapism and sacrifice; growth toward discernment and practicality (north node Virgo).",
}

PLANET_NOTES = {
    "saturn": "In Jyotish and Western astrology Saturn carries the weight of past responsibilities (karmic debts, delays, discipline); its transits and the sade-sati are read as periods of settling accounts.",
    "jupiter": "Jupiter shows merit, wisdom and the guru principle; in the 5th/9th it is read as a sign of 'good deeds from earlier lives'.",
    "moon": "The Moon (and the 4th house) show emotional memory and the mother's line; Moon with the nodes is read as strong subconscious patterns.",
    "sun": "The Sun shows soul-purpose and father-line; afflicted Sun is read as unresolved authority issues.",
    "mars": "Mars shows courage and violence; strong Mars is sometimes read as warrior or conflict karma.",
    "venus": "Venus shows love and attachments; Venus with Ketu is read as detachment in love; with Rahu as intense longing.",
    "mercury": "Mercury shows learning; Mercury-Ketu is read as innate knowledge without effort.",
    "rahu": "Rahu is craving, foreign and unfamiliar experiences in this life; the 'north node'.",
    "ketu": "Ketu is release, past mastery and detachment; the 'south node'.",
}

ASTRO = [
    E("astro_overview", "astro", "Past-life astrology: overview and status",
      "Both Jyotish and Western astrology claim to read past-life patterns in the birth chart (nodes, 5th/9th/12th houses, Saturn).",
      ["Traditional Indian framework: karma classes (sanchita, prarabdha, kriyamana), the nodes Rahu and Ketu, 5th and 9th houses (purva punya and dharma), 12th (moksha), and divisional charts such as the Shashtiamsha (D-60), which classical texts treat as a chart for past-life karma. Parashari texts (Brihat Parashara Hora Shastra) also discuss curses (shapas) from earlier lives affecting children, and prescribe remedies.",
       "Western framework: south node by sign and house, Saturn, Chiron, Lilith, the 12th house; popularised by Evolutionary Astrology (Jeffrey Wolf Green, 1980s-90s) and others.",
       "Scientific status: no evidence that birth charts reveal past lives; controlled tests of astrologers' chart interpretation (e.g., Carlson 1985, Nature) found chance-level results. It is a symbolic framework, useful for reflection only if treated that way.",
       "Use in PLR: some practitioners compare chart themes with regression imagery; sceptics note this can reinforce expectation. Tools here report the traditional readings, not predictions."],
      ["astrology", "jyotish", "vedic", "karma", "nodes", "rahu", "ketu", "12th house", "past life astrology"],
      ["Brihat Parashara Hora Shastra (classical); Carlson S, Nature 318:419-425, 1985"], "tradition"),
    E("astro_karma_types", "astro", "Three kinds of karma in Indian thought",
      "Sanchita, prarabdha and kriyamana/agami.", [f"{k}: {v}" for k, v in KARMA_TYPES.items()],
      ["sanchita", "prarabdha", "kriyamana", "agami", "karma"], ["Vedanta and Jyotish teaching"], "tradition", {"karma_types": KARMA_TYPES}),
    E("astro_houses", "astro", "Houses most associated with past-life themes",
      "The 5th and 9th (merit), 12th (liberation), 8th (hidden depth), 6th (debts), 7th (relationship karma).", [f"House {h}: {t}" for h, t in HOUSE_THEMES.items()],
      ["houses", "5th house", "9th house", "12th house", "8th house", "purva punya"], ["BPHS; popular Jyotish texts"], "tradition", {"houses": HOUSE_THEMES}),
    E("astro_ketu_houses", "astro", "Ketu by house (traditional readings)",
      "Ketu is read as what is carried from earlier lives and ready to be released.", [f"Ketu in house {h}: {t}" for h, t in KETU_IN_HOUSE.items()],
      ["ketu", "south node", "rahu", "nodes", "house"], ["Popular Jyotish lore; varies by author"], "tradition", {"ketu_in_house": KETU_IN_HOUSE}),
    E("astro_western_south_node", "astro", "Western south node by sign",
      "The south node sign is read as a habitual pattern; the north node (opposite sign) as direction of growth.", [f"South node in {s.title()}: {t}" for s, t in WESTERN_SOUTH_NODE.items()],
      ["south node", "north node", "western", "evolutionary astrology", "sign"], ["Evolutionary-astrology lore; varies by author"], "tradition", {"south_node": WESTERN_SOUTH_NODE}),
    E("astro_planets", "astro", "Planets and past-life symbolism",
      "Traditional associations of planets with carried-over themes.", [f"{p.title()}: {t}" for p, t in PLANET_NOTES.items()],
      ["saturn", "jupiter", "moon", "sun", "mars", "venus", "mercury", "planets"], ["Popular Jyotish and Western lore"], "tradition", {"planets": PLANET_NOTES}),
    E("astro_shashtiamsha_d60", "astro", "D-60 (Shashtiamsha) and Nadi astrology",
      "Divisional chart D-60 divides each sign into 60 parts of 30 arc-minutes and is traditionally treated as the chart of past-life karma; Nadi leaves (palm-leaf manuscripts) are said to describe past lives.",
      ["D-60 reading is extremely sensitive to birth time: a few minutes' error changes the 60th part, so most astrologers use it only with rectified birth times (KP and Jaimini rectification methods exist).",
       "Nadi readings are performed in parts of Tamil Nadu (Vaitheeswaran Koil) from palm-leaf bundles; sceptics have studied them as cold reading. Treat as cultural tradition."],
      ["d60", "shashtiamsha", "nadi", "palm leaf", "birth time", "rectification"], ["Classical Jyotish; sceptical analyses of Nadi readings"], "tradition"),
]


def entries():
    return list(ASTRO)
