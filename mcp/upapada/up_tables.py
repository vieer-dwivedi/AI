"""Structured lookup tables for the Upapada knowledge base.

Every entry carries a `tier`:
  classical  : stated in BPHS or the Jaimini Upadesa Sutras (as translated; translations differ - see sutra catalogue).
  tradition  : taught by recognised modern commentators of the Jaimini/Parasari school (P.V.R. Narasimha Rao, Sanjay Rath, K.N. Rao).
  derived    : follows by ordinary bhava/sign logic from the tradition; no direct textual statement.
  popular    : repeated by contemporary web/teaching material; treat as low-confidence heuristics.
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------------
# Planets in / aspecting the Upapada Lagna (UL sign itself)
# --------------------------------------------------------------------------------------------
PLANET_IN_UL = {
    "Sun": {"tier": "popular", "text": "Spouse with a dignified, authority-conscious, status-minded bearing; ego dynamics possible. Government/administrative flavour is commonly stated. The Sun is not treated as a malefic in the 2nd from UL (Jaimini 1.4)."},
    "Moon": {"tier": "popular", "text": "Nurturing, emotional, home-centred spouse. A waxing Moon is read as clearly benefic; a waning or afflicted Moon brings emotional fluctuation."},
    "Mars": {"tier": "popular", "text": "Energetic, assertive, passionate spouse; heat, impatience and quarrels are the usual cautions. Classical malefic influence on the UL (Jaimini 1.4.2) applies if unmitigated by benefic drishti."},
    "Mercury": {"tier": "popular", "text": "Intelligent, youthful, communicative spouse; trade/analytical aptitude. Mercury takes the nature of its company."},
    "Jupiter": {"tier": "tradition", "text": "Widely regarded as the most protective influence on the UL: wise, ethical, mature spouse; Jupiter's aspect on the UL is the standard mitigator of malefic afflictions. Benefic relation to the UL gives a beautiful, fortunate, virtuous spouse (BPHS 30)."},
    "Venus": {"tier": "popular", "text": "Attractive, artistic, refined, romantic spouse; benefic relation to UL/2nd gives beauty (Jaimini 1.4, 'shubha sambandhat sundari'). Venus is also the natural significator (sthira karaka) of spouse for men."},
    "Saturn": {"tier": "popular", "text": "Serious, responsible, often older or more mature spouse; delay in marriage; durable but 'heavy' bond. Saturn in the 2nd from UL (with Rahu) is the classical separation/scandal combination."},
    "Rahu": {"tier": "popular", "text": "Unconventional, foreign, or socially 'different' spouse; intensity and illusion; scandal/calumny when combined with Saturn in the 2nd from UL (BPHS 30.16)."},
    "Ketu": {"tier": "popular", "text": "Detached, spiritual, karmic or reserved spouse; with Venus in the 2nd from UL linked to blood-related complaints (Jaimini 1.4.13)."},
}

# --------------------------------------------------------------------------------------------
# Planets in the 2nd from UL (sustaining house)  - what the texts actually say
# --------------------------------------------------------------------------------------------
PLANET_IN_UL2 = {
    "Sun": {"tier": "classical", "text": "Jaimini 1.4: the Sun in the 2nd from UL is NOT counted as a malefic there. Secondary BPHS-ch.30 summaries add fever/bone complaints for the spouse and, when afflicted, separation."},
    "Moon": {"tier": "classical", "text": "BPHS ch.30 (as summarised): Moon in the 2nd from UL - break/death through lymphatic or fluid disorders; severe depression if Saturn afflicts the Moon. Waxing Moon with benefic influence is nourishing."},
    "Mars": {"tier": "classical", "text": "Malefic in the 2nd from UL: loss of the spouse or renunciation unless benefic yuti/drishti (Jaimini 1.4.2). Mars with Saturn in a Mercury sign gives nasal complaints (Jaimini)."},
    "Mercury": {"tier": "classical", "text": "Verbal friction with spouse (BPHS ch.30 summaries). Mercury+Ketu: bone ailments; Ketu+Mercury aspect/conjunction: corpulence (Jaimini 1.4); Mercury+Rahu: stout body; Mercury+Mars: dental complaints."},
    "Jupiter": {"tier": "classical", "text": "Benefic in the 2nd: same good results as for wife and sons (BPHS 30.7-12); Jupiter+Rahu: dental complaints; Jupiter+Saturn: eye/ear trouble for the spouse (BPHS/Jaimini 1.4.20)."},
    "Venus": {"tier": "classical", "text": "Benefic in the 2nd gives a beautiful, fortunate, virtuous spouse (BPHS 30). Venus+Ketu (occupying or aspecting): blood discharge/complaints (Jaimini 1.4.13)."},
    "Saturn": {"tier": "classical", "text": "Saturn and Rahu in/aspecting the 2nd from UL: wife dies or is deserted through calumny/scandal (BPHS 30.16; Jaimini 1.4). Saturn alone is a malefic influence on sustenance but not itself the stated combination."},
    "Rahu": {"tier": "classical", "text": "With Saturn: calumny, desertion or death (BPHS 30.16). With Jupiter: dental complaints. With Mercury: stout body. Malefic rule of Jaimini 1.4.2 applies."},
    "Ketu": {"tier": "classical", "text": "With Venus: blood complaints (1.4.13); with Mercury: bone/corpulence complaints (1.4). Malefic rule of Jaimini 1.4.2 applies."},
}

# --------------------------------------------------------------------------------------------
# UL by house from lagna - only 2,3,4,8,9,10 can occur when the exception rule is applied
# --------------------------------------------------------------------------------------------
UL_HOUSE_FROM_LAGNA = {
    1: {"possible": False, "text": "Impossible under the classical method: the count from the 12th always lands on an even-numbered house from lagna, and the exceptions only redirect to the 9th or 3rd. A calculator showing UL in the 1st has skipped the rule or counted wrongly."},
    2: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 1st or 7th house. Marriage is bound up with family, wealth and speech (2nd house matters); the spouse's resources/background colour the household. Kendra/trine-ness from AL should also be checked."},
    3: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 3rd or 9th house. Marriage comes through effort, initiative, siblings or communication; a 3rd-house (upachaya) UL is often described as a relationship that improves with time."},
    4: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 2nd or 8th house. UL in a kendra: domestic happiness, home and emotional security are the themes of marriage."},
    5: {"possible": False, "text": "Impossible under the classical method (odd houses 1,5,7,11 and 6,12 cannot occur once the exception is applied)."},
    6: {"possible": False, "text": "Impossible with the exception rule: a raw pada in the 6th (7th from the 12th) is moved to the 3rd house. Appears only if exceptions are ignored (K.N. Rao school)."},
    7: {"possible": False, "text": "Impossible under the classical method."},
    8: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 4th or 10th house. UL in the 8th (a dusthana): marriage is transformative, hidden, inherited or obstacle-laden; the 8th from lagna also shows a marital bond that carries secrets/ups and downs. Judge with AL and 2nd from UL."},
    9: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 6th or 12th house. UL in a trine: marriage as dharma/fortune; the spouse brings good luck and the union tends to be seen as 'ordained'. This is the most frequent outcome of the exception rule."},
    10: {"possible": True, "tier": "derived", "text": "Occurs when the 12th lord is in the 5th or 11th house. UL in a kendra of action: marriage linked to career, public standing and responsibility; spouse may be professionally active."},
    11: {"possible": False, "text": "Impossible under the classical method."},
    12: {"possible": False, "text": "Impossible with the exception rule: a raw pada in the 12th is the 'house itself' case and is moved to the 9th. Appears only if exceptions are ignored."},
}

# 12th lord house -> UL house (from ul_table, classical)
UL_FROM_12TH_LORD_HOUSE = {1: 2, 2: 4, 3: 3, 4: 8, 5: 10, 6: 9, 7: 2, 8: 4, 9: 3, 10: 8, 11: 10, 12: 9}

# --------------------------------------------------------------------------------------------
# UL sign texture: derived from the nature of the sign (element/modality/ruler). Interpretive.
# --------------------------------------------------------------------------------------------
UL_SIGN = {
    0: "Fiery, movable, Mars-ruled: spouse who is direct, energetic, initiating; quick starts, quarrels flare and fade. Marriage tends to begin impulsively.",
    1: "Earthy, fixed, Venus-ruled: spouse who is steady, sensual, comfort- and security-oriented; loyal, possessive; stable bond, slow to change.",
    2: "Airy, dual, Mercury-ruled: spouse who is communicative, curious, youthful, versatile; marriage rests on conversation; restlessness/duality is the caution.",
    3: "Watery, movable, Moon-ruled: spouse who is nurturing, emotional, family-centred; strong attachment; moodiness is the caution.",
    4: "Fiery, fixed, Sun-ruled: spouse who is proud, warm, dignified, leader-like; needs respect and recognition; ego is the caution.",
    5: "Earthy, dual, Mercury-ruled: spouse who is analytical, practical, service-minded, tidy; criticism/over-analysis is the caution.",
    6: "Airy, movable, Venus-ruled: spouse who is gracious, social, partnership-oriented, aesthetic; balance-seeking; indecision is the caution.",
    7: "Watery, fixed, Mars/Ketu-ruled: spouse who is intense, private, loyal, perceptive; deep but secretive; jealousy/control is the caution.",
    8: "Fiery, dual, Jupiter-ruled: spouse who is philosophical, honest, freedom-loving, optimistic; travel/higher learning; bluntness is the caution.",
    9: "Earthy, movable, Saturn-ruled: spouse who is disciplined, ambitious, responsible, reserved; slow-building durable bond; coldness is the caution.",
    10: "Airy, fixed, Saturn/Rahu-ruled: spouse who is independent, unconventional, humane, friendship-oriented; detachment is the caution.",
    11: "Watery, dual, Jupiter-ruled: spouse who is compassionate, imaginative, spiritual, self-sacrificing; boundaries/escapism is the caution.",
}

# --------------------------------------------------------------------------------------------
# House of the UL lord counted from the UL (general bhava logic + the 6/8/12 rule)
# --------------------------------------------------------------------------------------------
UL_LORD_FROM_UL = {
    1: ("derived", "UL lord in the UL itself (1st from UL): self-supporting marriage; the marriage 'owns' itself."),
    2: ("tradition", "In the 2nd from UL: lord sits in the sustaining house; strong for longevity of the bond if unafflicted (own-lord-in-2nd gives late loss of spouse per BPHS 30.7-12 when it is the 2nd's own lord)."),
    3: ("derived", "In the 3rd from UL: effort, courage and communication sustain the marriage; siblings of spouse prominent."),
    4: ("derived", "In the 4th from UL: domestic peace, shared home and emotional security."),
    5: ("derived", "In the 5th from UL: affection, children and shared creativity; trine support."),
    6: ("tradition", "In the 6th from UL: Rath teaches the UL lord in 6/8/12 from the UL weakens its significations - service, quarrels, illness or debt colour the marriage."),
    7: ("popular", "In the 7th from UL: the marriage is a central, fulfilling life theme; partnership focus (strength of the lord matters)."),
    8: ("tradition", "In the 8th from UL: weakening (6/8/12 rule); sudden changes, secrecy, in-law/inheritance issues; the 8th from UL is also the second-marriage point."),
    9: ("derived", "In the 9th from UL: dharma, fortune and elder support for the marriage."),
    10: ("derived", "In the 10th from UL: the marriage is tied to career/public standing; spouse is active in profession."),
    11: ("derived", "In the 11th from UL: gains through marriage; fulfilment of desires; friends/network."),
    12: ("tradition", "In the 12th from UL: classically unfavourable - loss/expenditure; Rath's illustrations read the family rejecting the marriage when the UL lord is 12th from UL."),
}

# --------------------------------------------------------------------------------------------
# UL vs AL (and A7 vs UL / AL) - relationships by axis. `contested` flags where schools disagree.
# --------------------------------------------------------------------------------------------
UL_AL_AXIS = {
    "1/1": ("derived", False, "UL and AL in the same sign: the world's image of you and your marriage are fused; spouse is highly visible in your public image."),
    "2/12": ("tradition", False, "UL and AL in 2/12: lack of understanding/compatibility between native and spouse; they tend to ignore or work against each other. (Rath school; also 'UL is 12th from AL = he is not comfortable with the relationship'.)"),
    "3/11": ("popular", False, "UL and AL in 3/11: workable, supportive; one grows through the other's effort; generally favourable."),
    "4/10": ("popular", False, "UL and AL in 4/10 (kendra): the marriage fits the life and image being built; stability."),
    "5/9": ("tradition", True, "UL and AL in trine: CONTESTED. One strand (Rath, marriage-matching notes) reads it as a marriage based on externalities - money, position, looks - rather than the real personality; the popular strand reads trines as good compatibility. Judge with other factors."),
    "6/8": ("tradition", False, "UL and AL in 6/8: misunderstanding and lack of support from the spouse; friction between the spouse and your public standing."),
    "1/7": ("derived", False, "UL and AL in opposition: spouse as your mirror/complement; the marriage and public image pull in opposite directions but balance each other; the 7th from AL is also the Darapada's natural zone."),
}

A7_RULES = [
    ("tradition", "Darapada (A7) in a kendra or trine from the Arudha Lagna: marital harmony, physical compatibility and prosperity (Parashara, as taught by PVR/Rath)."),
    ("tradition", "Darapada in the 6th, 8th or 12th from the Arudha Lagna: the couple is inimically disposed to each other (Parashara via Rath's marriage-matching notes)."),
    ("popular", "A7 in 6/8/12 from UL: physical relationship with spouse is negligible; A7 in a kendra/trine from UL or AL: good relationship (Dr. Rao's matching tools)."),
    ("popular", "UL and A7 conjunct or mutually aspecting: love materialises into marriage."),
    ("popular", "Malefics (Saturn, Rahu...) in the 2nd or 7th from UL: extramarital tendencies."),
]

# --------------------------------------------------------------------------------------------
# Jaimini Upadesa Sutras Adhyaya 1 Pada 4 (Upapada) - paraphrase catalogue.
# Numbering follows Rath's edition where I could confirm it; other editions (Suryanarain Rao, P.S. Sastri) differ in numbering
# and sometimes in meaning - differences are flagged.
# --------------------------------------------------------------------------------------------
SUTRAS = [
    {"ref": "1.4.1", "numbering": "confirmed (definition sutra)", "sanskrit": "upapadam padam pitraitucharat (Rao's reading)", "text": "Take the 12th house from lagna; its pada (arudha) is the Upapada.", "note": "Defines UL as A12."},
    {"ref": "1.4.2", "numbering": "confirmed (P.S. Sastri cites 1.4.2)", "text": "If the Upapada is conjoined or aspected by a malefic, or the 2nd from it contains a malefic, the native loses the wife or takes to renunciation.", "note": "Malefic = natural malefic; benefic yuti/drishti cancels (below). Rath's reading stresses the 2nd from UL."},
    {"ref": "~1.4.3-4", "numbering": "approximate - position only", "text": "The Sun in the 2nd from UL is not a malefic there. If benefic conjunctions/aspects are present in the combinations above, the evil results are not to be predicted.", "note": "Benefic mitigation is a standing Jaimini principle."},
    {"ref": "1.4.5", "numbering": "confirmed (Rath edition text 1.4.5)", "sanskrit": "nīche dāranāśaḥ", "text": "A debilitated planet in the 2nd from UL (or the 2nd in a debilitated navamsa / with a debilitated planet) destroys the spouse in the relevant period.", "note": "BPHS 30 states the same: graha in debilitation sign/navamsa or conjoined a debilitated/malefic graha."},
    {"ref": "1.4.6", "numbering": "confirmed (Rath edition)", "text": "Lord of the Upapada debilitated: spouse from a lower class. (Rath). Exalted: spouse from a high-status family.", "note": "Suryanarain Rao and Sastri attach this to the LORD OF THE 2nd FROM UL instead; translations differ."},
    {"ref": "~1.4.7", "numbering": "approximate - position only", "text": "An exalted planet in the 2nd from UL (or the 2nd in an exalted navamsa) - many wives (Rao); 2nd from UL in Gemini - many wives.", "note": "Interpretation flagged: modern readers take it as multiple relationships/partners rather than literal plurality."},
    {"ref": "~1.4.8-9", "numbering": "approximate - position only", "text": "2nd from UL conjoined by its own lord or its lord in own sign/exaltation: spouse lost only at an advanced age (Rath, matching BPHS 30.7-12). Rao's translation reads: if joined by the Atmakaraka or the 2nd's lord, no wife in later life.", "note": "Genuine translation conflict; the BPHS parallel supports Rath's longevity reading."},
    {"ref": "~1.4.10", "numbering": "approximate - position only", "text": "Benefic relation to the 2nd from UL (or UL): beautiful spouse ('shubha sambandhat sundari').", "note": ""},
    {"ref": "~1.4.11-12", "numbering": "approximate (Sastri cites Saturn/Rahu within 1.4.3-12)", "text": "Saturn and Rahu in or aspecting the 2nd from UL: the wife dies or is deserted on account of scandal/calamity.", "note": "Also BPHS 30.16."},
    {"ref": "1.4.13", "numbering": "confirmed (Rath edition)", "sanskrit": "śukra-ketubhyāṁ pradaraḥ", "text": "Venus and Ketu in or aspecting the 2nd from UL: blood discharge/complaints in the wife.", "note": ""},
    {"ref": "~1.4.14-17", "numbering": "approximate - position only", "text": "Mercury+Ketu: bone disease; Ketu+Mercury: corpulence; Saturn+Sun+Rahu: chronic low fever/wasting.", "note": "Health items of the spouse; read as vulnerability themes, not diagnoses."},
    {"ref": "~1.4.18-19", "numbering": "approximate - position only", "text": "2nd from UL in a Mercury sign (Gemini/Virgo) with Saturn and Mars: nasal complaints; in a Mercury/Mars sign with Jupiter and Rahu: dental complaints (see 1.4.20).", "note": ""},
    {"ref": "1.4.20", "numbering": "confirmed (Rath edition)", "sanskrit": "guru-rāhubhyāṁ dantarogaḥ", "text": "Jupiter and Rahu aspecting/occupying the 2nd from UL (in a sign of Mercury or Mars): dental disorders.", "note": ""},
    {"ref": "~1.4.21-36", "numbering": "approximate - position only", "text": "2nd from UL in Virgo or Libra with Saturn and Rahu aspect: defective limbs or vata (windy) complaints.", "note": ""},
    {"ref": "1.4.37", "numbering": "confirmed (Rath edition)", "text": "Rahu in the 2nd from the lord of the 7th from UL: grotesque dentition.", "note": "Cited from Rath's edition."},
    {"ref": "1.4 (closing)", "text": "If benefic conjunctions or aspects exist in the combinations above, the evils vanish.", "note": "Rule of cancellation; always check benefic drishti before declaring an affliction."},
    {"ref": "1.4 (Rao's notes)", "text": "The 7th from UL and its lord, the Kalatra Karakamsa and its lord: if aspected/conjoined by Mercury, Saturn and Venus together, no issue; 3rd and 11th from UL with Ketu: many sisters.", "note": "From S. Rao's commentary, not the sutra text itself; treat as low confidence."},
    {"ref": "1.1.28", "numbering": "confirmed (Rao edition SU.28)", "text": "Rasi dasa years = count from the sign to its lord (Scorpio/Aquarius: two lords, stronger chosen: one joined by planets; more planets; stronger sign - dual > fixed > movable; longer count).", "note": "The co-lord logic reused for the UL when the 12th is Scorpio/Aquarius."},
    {"ref": "1.1.29-31", "numbering": "confirmed (Rao edition SU.29-31)", "text": "Pada = count the lord's distance from the house, then the same again from the lord. Exceptions: lord in the 4th (from house) - pada is the 7th and so is moved on; lord in the 7th - the pada is the house itself and is moved on.", "note": "Interpretations of 1.1.30-31 differ in wording; BPHS 29.4-5 and PVR/Rath give the usable rule: house or its 7th -> take the 10th from there."},
]

BPHS_CH30 = [
    {"ref": "BPHS 30.1-6", "text": "Upapada = pada of the 12th; method as for other bhava padas (ch. 29). Examples of the calculation are given."},
    {"ref": "BPHS 30.7-12", "text": "2nd from UL a benefic sign / aspected or joined by a benefic: good results as for wife and sons. If the UL or its 2nd is occupied by its own lord, or the lord is in another own sign, the spouse dies only at an advanced age. If a graha in the 2nd is in debilitation sign/navamsa or with a debilitated or malefic graha, the spouse is lost. Malefic yuti/drishti on UL or malefic in 2nd: loss of wife or renunciation, unless a benefic is also present."},
    {"ref": "BPHS 30.13-15", "text": "If the constant significator of the wife (7th lord or Venus) is in its own house, the wife is lost only late."},
    {"ref": "BPHS 30.16", "text": "Saturn and Rahu in the 2nd from UL: loss of wife on account of calumny or through death. A Mars sign as the 2nd occupied by Mars and Saturn: nasal complaints for the wife."},
    {"ref": "BPHS 30.19-22", "text": "Further health/physique indications for the spouse by planets in the 2nd from UL: Sun - fever/bone complaints; Moon - fluid/lymphatic; Mercury - verbal quarrels; Mercury+Rahu - stout; Mercury+Mars - dental; Jupiter+Rahu - dental; Jupiter+Saturn - ears/eyes; Venus/Ketu - blood complaints.", "note": "Slokas as numbered in secondary summaries of Santhanam's translation; verify against the Sanskrit before quoting."},
    {"ref": "BPHS 30 (end)", "text": "A thief if the lord of the 2nd from UL is in the 2nd house from lagna with a malefic; the dasa periods of such planets inflict death.", "note": "Secondary-source summary; low confidence."},
]

GLOSSARY = {
    "Upapada": "Upa = secondary/subsidiary + pada = foot/arudha. The arudha pada of the 12th house; also Upapada Lagna (UL), A12, 'Gauna'-type secondary pada in some texts.",
    "Arudha": "'That which has ascended/manifested': the image of a house as the world perceives it (maya), computed by the double-count rule.",
    "Pada": "Foot: here, the arudha (reflection) of a bhava.",
    "Arudha Lagna (AL / A1)": "Pada of the 1st house: public image, status, perceived self.",
    "Darapada (A7)": "Pada of the 7th house: partners and business associates as perceived; associated with attraction and non-marital partnerships.",
    "Darakaraka (DK)": "Jaimini chara karaka with the lowest advancement in sign among the 7 (or 8) planets; significator of the spouse.",
    "Karakamsa": "Navamsa sign of the Atmakaraka.",
    "Rasi drishti": "Jaimini sign aspect: movable aspects fixed (except adjacent), fixed aspects movable (except adjacent), dual aspect other duals.",
    "Argala": "Intervention/obstruction: planets in the 2nd, 4th, 11th (5th secondary) from a reference give argala; planets in the 12th, 10th, 3rd (9th) obstruct it (virodha argala).",
    "Sthira karaka": "Fixed karaka: Venus for the husband-wife significations of a man, Jupiter for the husband of a woman.",
    "Chara dasa": "Jaimini's sign-based dasa system; sign periods activate UL, 7th, DK etc.",
    "Narayana dasa": "Sign-based dasa preferred by Rath/PVR for marriage timing alongside Chara dasa.",
    "UL2 / second UL": "The 8th from UL, read as the next relationship; some schools also derive a second UL from the 2nd marriage chart.",
    "Neecha bhanga": "Cancellation of debilitation; relevant to whether a debilitated planet in the 2nd from UL destroys the bond.",
    "Maraka": "Death-inflicting; the 2nd from any house is its natural 'maraka' sustainer-and-ender; hence the 2nd from UL is the longevity point of the marriage.",
}

SOURCES = [
    {"id": "JS-Rath", "title": "Jaimini Maharishi's Upadesa Sutras (translation & commentary by Sanjay Rath)", "tier": "primary translation", "note": "Numbering used for 1.4.x where cited."},
    {"id": "JS-Rao", "title": "Jaimini Sutras (English translation by B. Suryanarain Rao; reproduced widely online as 'Jaimini Sutras')", "tier": "primary translation", "note": "Readings of 1.4 differ from Rath in places."},
    {"id": "JS-Sastri", "title": "Jaimini Astrology (P.S. Sastri)", "tier": "primary translation", "note": "Cites 1.4.2, 1.4.5, 1.4.3-12."},
    {"id": "BPHS-Santhanam", "title": "Brihat Parasara Hora Sastra (R. Santhanam), ch. 29 Bhavapadas and ch. 30 Upapada", "tier": "primary translation", "note": "Slokas numbered as in the translation."},
    {"id": "PVR", "title": "P.V.R. Narasimha Rao, Vedic Astrology: An Integrated Approach (2000)", "tier": "tradition", "note": "Arudha chapter; strength of planets and rasis; stronger co-lord rule."},
    {"id": "Rath-Crux", "title": "Sanjay Rath, Crux of Vedic Astrology: Timing of Events (ch. 10 Marriage) and Narayana Dasa notes", "tier": "tradition", "note": "UL timing, second from UL, Jupiter transit over 2nd from UL."},
    {"id": "KN-Rao", "title": "K.N. Rao (as reported in the Jyotish community)", "tier": "tradition", "note": "Reported to ignore the arudha exception for houses whose lord is 1/4/7/10 from the house; reported second-hand."},
    {"id": "SecondaryWeb", "title": "Contemporary explainers (e.g. Jagannatha Hora blog articles, shrifreedom.org (Rath school), astroword, star-meet, astrosight, drapraoastrology)", "tier": "secondary", "note": "Used for modern heuristics; classified 'popular' unless corroborated."},
]
