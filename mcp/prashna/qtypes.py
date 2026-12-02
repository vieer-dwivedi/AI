"""Question-type registry and traditional correspondence tables (omens, breath, remedies, dreams, disease).

All entries are traditional/classical material. The registry drives `judge.analyze`. Houses are counted from the
reference lagna (Udaya by default; Arudha, Moon or a derived house for another person).
"""

from __future__ import annotations

from typing import Any

# houses[0] is the primary karya (matter) house: its lord is the Karyesha for the Tajika yogas.
QTYPES: dict[str, dict[str, Any]] = {
    "general": {"label": "General yes/no question", "houses": [1, 11], "karakas": ["Moon"], "wants_change": False,
                "aliases": ["yes_no", "any", "default"], "texts": "Prasna Marga; Prasna Tantra",
                "note": "Use the Lagna lord (querist), the Moon (mind) and the 11th (fulfilment of the wish)."},
    "marriage": {"label": "Marriage (will it happen / when / with this person)", "houses": [7, 2, 11],
                 "karakas": ["Venus", "Jupiter"], "wants_change": True, "aliases": ["vivaha", "wedding", "spouse"],
                 "texts": "Prasna Marga; Shatpanchashika; Prasna Tantra", "handler": "marriage",
                 "note": "7th house and lord, Venus (for a male querist) or Jupiter (for a female querist), Moon and Venus in even signs."},
    "love": {"label": "Love affair / relationship", "houses": [7, 5, 11], "karakas": ["Venus", "Moon"],
             "wants_change": False, "aliases": ["relationship", "romance"], "texts": "traditional",
             "note": "5th (affection), 7th (partner), 11th (fulfilment); Venus and Moon."},
    "divorce": {"label": "Separation / divorce / reconciliation", "houses": [7, 6, 12], "karakas": ["Venus"],
                "wants_change": True, "aliases": ["separation", "reconciliation"], "texts": "traditional",
                "note": "Affliction of the 7th and its lord, 6th/12th involvement; reconciliation if the 7th lord applies to the Lagna lord."},
    "progeny": {"label": "Children: conception / birth of a child", "houses": [5, 2, 11], "karakas": ["Jupiter"],
                "wants_change": True, "aliases": ["santana", "conception", "child", "children"],
                "texts": "Prasna Marga; Shatpanchashika", "handler": "progeny",
                "note": "5th house and lord, Jupiter, Beeja/Kshetra sphutas."},
    "pregnancy": {"label": "Pregnancy: confirmation / sex of the child / delivery", "houses": [5, 1], "karakas": ["Jupiter"],
                  "wants_change": True, "aliases": ["garbha", "sex_of_child", "delivery"],
                  "texts": "Prasna Marga; Shatpanchashika", "handler": "pregnancy",
                  "note": "Shatpanchashika tests of odd/even signs and navamsas; 5th lord and Gulika for pregnancy."},
    "job": {"label": "Getting a job / employment", "houses": [10, 6, 2, 11], "karakas": ["Sun", "Saturn", "Mercury"],
            "wants_change": True, "aliases": ["employment", "service", "interview"], "texts": "traditional",
            "note": "10th (position), 6th (service), 11th (gain); 7th lord = the employer."},
    "promotion": {"label": "Promotion / transfer / authority", "houses": [10, 11, 6], "karakas": ["Sun", "Saturn"],
                  "wants_change": True, "aliases": ["transfer", "raja_sambandha", "government"],
                  "texts": "Prasna Marga (Raja Sambandha)", "note": "10th, Sun, favour of rulers."},
    "business": {"label": "Business / trade", "houses": [10, 7, 11, 2], "karakas": ["Mercury", "Jupiter"],
                 "wants_change": True, "aliases": ["trade", "vyapara", "shop"], "texts": "traditional",
                 "note": "10th and 7th for trade, 11th for profit, Mercury as karaka of commerce."},
    "partnership": {"label": "Partnership", "houses": [7, 10, 11], "karakas": ["Mercury"], "wants_change": False,
                    "aliases": ["joint_venture"], "texts": "traditional", "note": "7th and its lord; friendliness of lagna lord and 7th lord."},
    "wealth": {"label": "Money / gain / wealth", "houses": [2, 11, 5, 9], "karakas": ["Jupiter", "Venus"],
               "wants_change": True, "aliases": ["money", "dhana", "labha", "gain"], "texts": "traditional",
               "note": "2nd and 11th and their lords, Jupiter."},
    "loan": {"label": "Loan / debt / repayment", "houses": [6, 8, 11], "karakas": ["Saturn", "Mars"],
             "wants_change": True, "aliases": ["debt", "borrowing"], "texts": "traditional",
             "note": "6th house (debt), 11th (obtaining), 8th (others' money)."},
    "speculation": {"label": "Speculation / lottery / sudden gain", "houses": [5, 11, 8], "karakas": ["Jupiter", "Rahu"],
                    "wants_change": True, "aliases": ["lottery", "gambling", "shares"], "texts": "traditional",
                    "note": "5th (speculation), 11th (gain), 8th (sudden)."},
    "property": {"label": "Land / house / property purchase", "houses": [4, 11, 12], "karakas": ["Mars", "Saturn"],
                 "wants_change": True, "aliases": ["land", "house", "bhoomi", "griha", "construction"], "texts": "traditional",
                 "note": "4th house and lord, Mars (land), Saturn (building)."},
    "vehicle": {"label": "Vehicle purchase", "houses": [4, 11], "karakas": ["Venus"], "wants_change": True,
                "aliases": ["car", "vahana"], "texts": "traditional", "note": "4th, 11th, Venus."},
    "education": {"label": "Education / learning", "houses": [4, 5, 9], "karakas": ["Mercury", "Jupiter"],
                  "wants_change": False, "aliases": ["study", "vidya"], "texts": "traditional",
                  "note": "4th (basic), 5th (intellect), 9th (higher), Mercury, Jupiter."},
    "exam": {"label": "Examination / competition result", "houses": [5, 9, 11], "karakas": ["Mercury", "Jupiter"],
             "wants_change": False, "aliases": ["exam_result", "test"], "texts": "traditional",
             "note": "5th and 9th and their lords; 11th for success."},
    "foreign": {"label": "Foreign travel / settlement / visa", "houses": [12, 9, 3], "karakas": ["Rahu", "Saturn"],
                "wants_change": True, "aliases": ["abroad", "visa", "videsha", "foreign_travel"], "texts": "traditional",
                "note": "12th (foreign land), 9th (long journey), 3rd (departure); movable signs."},
    "journey": {"label": "Journey / travel (yatra)", "houses": [3, 9, 7], "karakas": ["Moon", "Mercury"],
                "wants_change": True, "aliases": ["travel", "yatra", "gaman"], "texts": "Prasna Marga; Brihat Yatra",
                "handler": "travel", "note": "Movable Lagna and Moon in movable signs favour travel; fixed signs keep one at home."},
    "return": {"label": "Return of a traveller / arrival of a person", "houses": [7, 4, 1], "karakas": ["Moon"],
               "wants_change": True, "aliases": ["agata", "arrival", "pravasi"], "texts": "Prasna Marga",
               "handler": "return", "note": "The traveller is the 7th lord (or the lord of the relation's house); Ithasala with the Lagna lord means return."},
    "missing_person": {"label": "Missing / runaway person", "houses": [7, 1, 4], "karakas": ["Moon"], "wants_change": True,
                       "aliases": ["gata", "runaway", "lost_person"], "texts": "Prasna Marga", "handler": "return",
                       "note": "Treat the person via their relation house (use `relation`)."},
    "lost_article": {"label": "Lost article (nashta)", "houses": [2, 4, 11], "karakas": ["Moon", "Mercury"],
                     "wants_change": True, "aliases": ["nashta", "lost", "misplaced"],
                     "texts": "Prasna Marga; Shatpanchashika; Prashna Chandeshwar", "handler": "lost",
                     "note": "Moon aspected by its own lord means recovery; direction from Moon/Lagna."},
    "theft": {"label": "Theft: will it be found / who is the thief (chora)", "houses": [7, 6, 12, 2], "karakas": ["Mars", "Rahu"],
              "wants_change": True, "aliases": ["chora", "thief", "robbery"], "texts": "Prasna Marga; Shatpanchashika",
              "handler": "lost", "note": "Fixed lagna/navamsa: a relative or the querist himself; movable: an outsider; dual: cannot be known."},
    "health": {"label": "Illness: nature, severity, recovery (roga)", "houses": [6, 1, 8, 12], "karakas": ["Sun", "Moon", "Mars", "Saturn"],
               "wants_change": True, "aliases": ["roga", "disease", "illness", "recovery", "surgery"],
               "texts": "Prasna Marga ch. on Roga; Shatpanchashika", "handler": "health",
               "note": "Lagna lord and Moon = the patient; 6th = the disease; 8th = severity; 12th = hospital."},
    "litigation": {"label": "Court case / dispute (vyavahara)", "houses": [7, 6, 10, 11], "karakas": ["Saturn", "Mars", "Sun"],
                   "wants_change": True, "aliases": ["court", "dispute", "case", "vyavahara"], "texts": "traditional",
                   "handler": "victory", "note": "Lagna = querist, 7th = opponent; the stronger side wins."},
    "victory": {"label": "Victory in contest / conflict / election (jaya)", "houses": [7, 6, 10, 11], "karakas": ["Mars", "Sun"],
                "wants_change": True, "aliases": ["jaya", "war", "election", "sport", "contest", "competition"],
                "texts": "Prasna Marga; Brihat Yatra", "handler": "victory",
                "note": "Compare the strength of the Lagna (and lord) with the 7th (and lord)."},
    "enemy": {"label": "Enemies / obstruction", "houses": [6, 7, 12], "karakas": ["Mars", "Saturn"],
              "wants_change": False, "aliases": ["shatru", "obstacle"], "texts": "traditional",
              "note": "6th (open enemies), 12th (hidden enemies)."},
    "rainfall": {"label": "Rainfall (vrishti) / weather", "houses": [4, 11], "karakas": ["Moon", "Venus", "Jupiter"],
                 "wants_change": False, "aliases": ["rain", "vrishti", "weather", "crops", "sasya"],
                 "texts": "Prasna Marga; Brihat Samhita", "handler": "rain",
                 "note": "Watery signs, benefic aspects to the Lagna/Moon, Venus/Moon/Jupiter."},
    "treasure": {"label": "Hidden treasure / buried wealth (nidhi)", "houses": [4, 2, 8, 11], "karakas": ["Saturn", "Jupiter", "Rahu"],
                 "wants_change": True, "aliases": ["nidhi", "buried"], "texts": "traditional",
                 "note": "4th (underground), 2nd (wealth), 8th (hidden), 11th (obtained)."},
    "spiritual": {"label": "Spiritual progress / guru / initiation / pilgrimage", "houses": [9, 5, 12], "karakas": ["Jupiter", "Ketu"],
                  "wants_change": True, "aliases": ["guru", "moksha", "pilgrimage", "tirtha", "dharma"], "texts": "traditional",
                  "note": "9th (guru, dharma), 5th (mantra), 12th (liberation), Jupiter and Ketu."},
    "chinta": {"label": "Thought/mind reading (chinta, mushti, muka)", "houses": [1], "karakas": ["Moon"], "wants_change": False,
               "aliases": ["mind", "mushti", "muka", "fist", "silent_question"], "texts": "Prasna Marga; Prasna Tantra; Prashna Chandeshwar",
               "handler": "chinta", "note": "Dhatu/Moola/Jiva classification; the Moon's house names the subject."},
    "death": {"label": "Longevity / danger to life (ayu, mrityu) - classical indications only", "houses": [8, 1], "karakas": ["Saturn", "Sun"],
              "wants_change": False, "aliases": ["ayu", "mrityu", "longevity"], "texts": "Prasna Marga ch. IX-X", "handler": "health",
              "note": "Handled with great care: read as a classical indication of danger, never as a pronouncement; see the ethics topic."},
}
_ALIASES: dict[str, str] = {}
for _k, _v in QTYPES.items():
    _ALIASES[_k] = _k
    for _a in _v.get("aliases", []):
        _ALIASES[_a] = _k


def resolve_qtype(name: str) -> str:
    k = name.strip().lower().replace(" ", "_").replace("-", "_")
    if k not in _ALIASES:
        raise ValueError(f"Unknown question type '{name}'. Known: {sorted(QTYPES)}")
    return _ALIASES[k]


# House of a relation counted from the querist's Lagna (derived-house method).
RELATION_HOUSE = {"self": 1, "wealth": 2, "younger_sibling": 3, "brother": 3, "sister": 3, "mother": 4, "child": 5,
                  "son": 5, "daughter": 5, "servant": 6, "maternal_uncle": 6, "spouse": 7, "wife": 7, "husband": 7,
                  "partner": 7, "father": 9, "boss": 10, "employer": 10, "elder_sibling": 11, "friend": 11,
                  "grandchild": 9, "in_laws": 8, "paternal_uncle": 9}

# Diseases by planet (Brihat Jataka / Prasna Marga ch. on 'Diseases indicated by Planets', traditional summary).
PLANET_DISEASE = {
    "Sun": "fevers, bile (pitta), heart, bones, eyes (right), headaches, burns, weak vitality",
    "Moon": "phlegm (kapha), mind and moods, blood and fluids, chest, left eye, digestive disorders, water-borne illness",
    "Mars": "wounds, accidents, surgery, blood and bile disorders, inflammation, fevers, piles",
    "Mercury": "nervous disorders, skin, speech, throat, mixed-humour (sannipata), anxiety",
    "Jupiter": "liver, fat and obesity, diabetes-type disorders, ear, tumours",
    "Venus": "urinary and genital disorders, kidneys, eyes, excess of pleasure, diabetes-type disorders",
    "Saturn": "chronic ailments, wind (vata), rheumatism, paralysis, legs and joints, depression, exhaustion",
    "Rahu": "poisoning, infections, mysterious or hard-to-diagnose illness, skin eruptions, allergy",
    "Ketu": "hidden wounds, sudden infections, ulcers, psychosomatic troubles"}

# Traditional material correspondences used in Mushti / lost-article description.
PLANET_THINGS = {
    "Sun": "gold, copper, wood, objects of a ruler or father, red things, medicinal herbs",
    "Moon": "pearls, silver, shells, milk products, white things, water vessels, women's articles",
    "Mars": "copper, coral, weapons and tools, red or fiery things, land documents",
    "Mercury": "bronze/brass, green things, books and writing, accounts, toys",
    "Jupiter": "gold, yellow things, scriptures, sweets, objects of a teacher or priest",
    "Venus": "silver, gems, ornaments, fine cloth, perfumes, vehicles",
    "Saturn": "iron, black things, oil, old or rusted objects, stones, tools of labour",
    "Rahu": "lead, mixed or foreign objects, things of doubtful origin",
    "Ketu": "mixed or broken things, small hidden items"}

# Thief by planet (Prasna Marga/Shatpanchashika tradition).
PLANET_THIEF = {
    "Sun": "a person of authority or standing, an elder male, a Kshatriya-type; honey/brown eyes; the father's side",
    "Moon": "a woman (or a young person), a Vaishya-type, one living near water; round face",
    "Mars": "a young, bold and red-complexioned man, a soldier-type; a brother; violent",
    "Mercury": "a youth, a servant or clerk, a eunuch or an effeminate person; a dealer",
    "Jupiter": "an educated, middle-aged or elderly person, a Brahmin-type; a teacher or elder",
    "Venus": "a woman, a courtesan, a beautiful or well-dressed person",
    "Saturn": "an old or lame person, a labourer or low-caste servant, dark-skinned",
    "Rahu": "an outsider, foreigner or outcaste, a person of secret habits",
    "Ketu": "a lowly or mixed-caste person, an ascetic type"}

# Shakuna / nimitta: traditional omen lore (Prasna Marga ch. on omens; Brihat Samhita; Shakuna Shastra).
# kind: good / bad / mixed. 'when': at the time of the question / on the way / on arrival.
OMENS: list[dict[str, str]] = [
    {"omen": "Water-filled pot, curd, milk, honey, ghee, fruits or flowers seen or brought", "kind": "good", "sphere": "any"},
    {"omen": "A cow or calf seen on the right, or a cow lowing contentedly", "kind": "good", "sphere": "any"},
    {"omen": "Elephant, horse, bull seen, or a Brahmin, a married woman or a girl seen at the start", "kind": "good", "sphere": "any"},
    {"omen": "Sound of conch, bells, drums or Vedic chanting", "kind": "good", "sphere": "any"},
    {"omen": "Peacock, parrot, mongoose, deer or swan seen on the right", "kind": "good", "sphere": "any"},
    {"omen": "Garuda/kite, blue jay (Pala) or chakora seen", "kind": "good", "sphere": "journeys, victory"},
    {"omen": "Lighted lamp, fire with no smoke, a banner, a mirror or gold seen", "kind": "good", "sphere": "any"},
    {"omen": "Fish or a bird of prey rising over water; a newborn's cry heard nearby", "kind": "good", "sphere": "any"},
    {"omen": "A cat crossing the path from left to right or sneezing at the start of an undertaking", "kind": "bad", "sphere": "any"},
    {"omen": "Empty pot, broken pot, or an empty vessel carried towards the querist", "kind": "bad", "sphere": "any"},
    {"omen": "A person with a dishevelled look, a widow, an oil-seller, a mendicant with a bare head, a one-eyed or lame person met first", "kind": "bad", "sphere": "any"},
    {"omen": "A crow cawing from the left or a dog howling at night near the house", "kind": "bad", "sphere": "any"},
    {"omen": "A snake crossing the path ahead (from right to left); a jackal calling at day; an owl hooting by day", "kind": "bad", "sphere": "journey, new ventures"},
    {"omen": "Tripping at the threshold or striking the head on departure; a falling lamp or the flame going out", "kind": "bad", "sphere": "any"},
    {"omen": "A donkey braying on the left; a bird dropping on the head; a clap of thunder from a clear sky", "kind": "bad", "sphere": "journey"},
    {"omen": "Smoke, ash, fire-brands or the smell of burning met at the start", "kind": "bad", "sphere": "any"},
    {"omen": "Quarrel, weeping or lamentation heard on the way", "kind": "bad", "sphere": "any"},
    {"omen": "Crow on the right side, or a lizard (gecko) chirping from the east or north of the house", "kind": "mixed",
     "sphere": "traditionally favourable from the right; direction and timing matter"},
    {"omen": "Lizard falling on the body: the part touched is traditionally read (head: loss; arms/chest: gain)", "kind": "mixed",
     "sphere": "traditional Gowli Shastra"},
    {"omen": "Sneezing once, at the moment of the question or departure", "kind": "bad", "sphere": "any (twice: auspicious)"},
]
OMEN_NOTES = [
    "In Prasna Marga the astrologer reads the omens seen by himself and the querist from the moment the question "
    "reaches him; a good omen adds weight to a favourable chart, a bad omen to an unfavourable one.",
    "Direction matters: omens on the right of the querist or in the east/north are generally favourable, on the left "
    "or in the south generally the reverse; many omens reverse by sphere (Brihat Samhita, Shakuna Shastra).",
    "Omens never override a clear chart; they confirm or caution. Do not frighten the querist with a single omen.",
]

# Swarodaya (science of breath). Dominant nostril and tattva at the moment of the question.
SWARA = {
    "nostrils": {
        "left": {"nadi": "Ida (Chandra)", "nature": "cool, lunar, gentle", "good_for": "peaceful, lasting, soft matters: marriage, "
                 "friendship, treatment, learning, starting a journey, asking favours", "bad_for": "harsh or hot undertakings"},
        "right": {"nadi": "Pingala (Surya)", "nature": "hot, solar, forceful", "good_for": "hard, active, heroic matters: "
                  "contests, travel on business, study of hard subjects, fire and metal work", "bad_for": "delicate, healing, peace-making matters"},
        "both": {"nadi": "Sushumna", "nature": "transitional, balanced, spiritual", "good_for": "meditation, worship, prayer",
                 "bad_for": "worldly undertakings (results do not last)"}},
    "tattvas": {
        "prithvi (earth)": {"flow": "12 finger-breadths, steady and level", "colour": "yellow", "reading": "stable, successful in lasting undertakings"},
        "apas (water)": {"flow": "16 finger-breadths, downward", "colour": "white", "reading": "successful, gentle gains, peace"},
        "tejas (fire)": {"flow": "4 finger-breadths, upward", "colour": "red", "reading": "agitating; success in aggressive acts, danger in peaceful ones"},
        "vayu (air)": {"flow": "8 finger-breadths, slanting", "colour": "green/dark", "reading": "unsteady, delays, travel and change"},
        "akasha (ether)": {"flow": "barely perceptible", "colour": "colourless", "reading": "neutral; not favourable for worldly acts, fine for spiritual ones"}},
    "rule_of_day": {
        "weekdays": "Ida (left, lunar) should be active at sunrise on Monday, Wednesday, Thursday and Friday; Pingala (right, "
                    "solar) on Sunday, Tuesday and Saturday (Shiva Swarodaya tradition).",
        "tithis": "Bright half: Ida at sunrise on tithis 1-3, 7-9 and 13-15, Pingala on 4-6 and 10-12; in the dark half the "
                  "order is reversed (Pingala on 1-3, 7-9, 13-15).",
        "warning": "If the 'wrong' nostril is active at sunrise, the tradition predicts trouble (illness, quarrel) for the period."},
    "for_questions": "The querist standing on the side of the active nostril (the 'full' side) is a good sign for the question; the 'empty' "
                     "side, or the astrologer's and querist's nostrils opposed, is unfavourable (Shiva Swarodaya; Prasna Marga ch. on breath).",
    "source": "Shiva Swarodaya tradition (Swara Shastra); the examination of the querist's breath is among the traditional preliminaries of the astrologer."}

# Dream timing (traditional rule: Brihat Samhita and Puranic/Smriti tradition).
DREAM_TIMING = [
    {"watch": "first watch of the night (dusk to ~9-10 pm)", "fruit": "in about a year"},
    {"watch": "second watch", "fruit": "in about eight months"},
    {"watch": "third watch", "fruit": "in about three months"},
    {"watch": "fourth watch (before dawn)", "fruit": "in about a month"},
    {"watch": "at dawn (Arunodaya)", "fruit": "in about ten days"},
    {"watch": "a dream seen in the day, or one forgotten, or one followed by sleep", "fruit": "no result"}]
DREAM_RULES = [
    "A good dream followed by waking and not sleeping again keeps its fruit; sleeping again dilutes a good dream; a bad dream is "
    "averted by sleeping again, bathing, and worship (traditional).",
    "Dreams of ascending (mountain, tree, elephant, throne), of white clothes, flowers, fruits, a bright sky or crossing water "
    "safely are traditionally good; of descending, being bound, falling, black clothes, oil bath or darkness, bad.",
    "Prasna Marga treats dreams (Swapna) as a distinct chapter: the time of the dream, its content and the chart of the "
    "moment of narration are combined."]

# Remedies (Parihara) by affliction: traditional Kerala/Prasna Marga categories. Practices vary by lineage and are
# offered as cultural/traditional information, not as medical or legal advice.
REMEDIES = {
    "planetary": {
        "Sun": "worship of Surya (Aditya Hridayam), offering water at sunrise, charity of wheat/jaggery on Sundays",
        "Moon": "worship of Shiva/Parvati, Chandra mantra, charity of rice/milk/white cloth on Mondays",
        "Mars": "worship of Subrahmanya/Hanuman, charity of red lentils/red cloth on Tuesdays",
        "Mercury": "worship of Vishnu (Vishnu Sahasranama), charity of green gram on Wednesdays",
        "Jupiter": "worship of the guru and Dakshinamurti/Brihaspati, charity of yellow lentils/turmeric on Thursdays",
        "Venus": "worship of Lakshmi/Durga, charity of rice/white cloth/ghee on Fridays",
        "Saturn": "worship of Shani/Shasta/Hanuman, service of the poor and aged, sesame/black cloth on Saturdays",
        "Rahu": "worship of Durga/Naga, Rahu mantra, charity of black gram on Saturdays/Wednesdays",
        "Ketu": "worship of Ganesha, Ketu mantra, feeding dogs, charity of multicoloured cloth"},
    "deva_badha": "Offering (pooja, abhisheka, lamps) at the displeased deity's shrine, as identified through the planets of the "
                  "Prashna chart (Prasna Marga ch. on 'Deities' / Deva Prashna).",
    "sarpa": "Naga worship: Nagaraja/ Sarpa pooja, milk and turmeric to the serpent shrine, Ayilyam-day worship (Kerala tradition).",
    "pitru": "Rites for ancestors: tarpana, shraddha, feeding of Brahmins, Pitru-paksha observances.",
    "drishti": "Evil-eye: waving of salt/chilli/camphor and discarding it, prayer, protective amulets (folk practice, not Prasna Marga proper).",
    "bhuta_preta": "Spirit afflictions: pooja at the family deity, recitation of protective stotras, in Kerala through ritual specialists. Seek medical help first for any "
                   "physical or mental symptoms.",
    "abhichara": "Counter-measures for spells: Narasimha, Durga, Sudarshana mantra recitation (traditional).",
    "general": "Daily worship, charity matched to the weak planet, truthfulness, service to elders; Prasna Marga ends diagnoses with "
               "prescribed remedial measures decided on the last day of the Prashna.",
    "disclaimer": "These are traditional practices. Remedies never replace medical, legal or financial advice."}

PRAYER_PROCEDURE = [
    "The astrologer bathes, wears clean clothes, worships Ganesha, the family deity and the guru (Prasna Marga ch. II).",
    "The querist comes with fruits/betel/coin as an offering (dakshina); the astrologer notes the exact time, the direction from "
    "which the querist came, how he stood and what he touched, and any omens.",
    "A single sincere question is taken; if several, they are read from the signs of Lagna, Moon, Sun, Jupiter and Mercury/Venus.",
    "The Prashna chart is cast and judged; the verdict is given with tact, with remedies where the matter is adverse."]
