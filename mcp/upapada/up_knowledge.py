"""Topic corpus for the Upapada Lagna knowledge base + simple ranked search.

Each topic: id, title, category, tier, tags, summary (1-2 lines), body (markdown), see_also.
Tiers: classical (BPHS/Jaimini text), tradition (PVR/Rath/KN Rao), derived (follows from the rules), popular (contemporary heuristics), computational.
"""

from __future__ import annotations

import re
from typing import Any

import up_tables as T

TOPICS: dict[str, dict[str, Any]] = {}


def _t(id: str, title: str, category: str, tier: str, tags: list[str], summary: str, body: str, see_also: list[str] | None = None) -> None:
    TOPICS[id] = {"id": id, "title": title, "category": category, "tier": tier, "tags": tags, "summary": summary, "body": body.strip(), "see_also": see_also or []}


# =============================================================================================
# FOUNDATIONS
# =============================================================================================
_t("definition", "What the Upapada Lagna is", "foundations", "classical", ["upapada", "ul", "a12", "definition", "pada", "arudha", "12th house", "jaimini"],
   "UL = the arudha pada of the 12th house (A12): the 'image' of the 12th, read as marriage, the spouse and the marital bond.",
   """
**Upapada** (upa = secondary/subordinate, pada = foot/arudha) is the **arudha pada of the 12th house**. Jaimini's Pada 4 of Adhyaya 1 opens with the definition: take the 12th house from lagna, find its pada; that is the Upapada (Jaimini Upadesa Sutras 1.4.1). BPHS devotes chapter 30 to it. It is also written **UL**, **Upapada Lagna**, **A12** or Upa-pada.

*Why the 12th?* The 12th is the house of the bed (shayana sukha), of union and loss of individual identity, and it is the house before the lagna (what you give up to the other). The 7th house is the partner as an *individual*; the **UL is the social/real-life fact of the marriage** - the bond, the spouse's family setting and how the marriage 'shows up'.

*What an arudha is:* the 'image' of a house as it is manifested in the world (maya). Arudha Lagna (AL/A1) is how *you* appear; the UL is how *your marital bond* appears; Darapada (A7) is how *partners/associations* appear.

**What the UL governs (tradition):** the spouse's nature (planets in/aspecting UL), the spouse's family status (UL lord dignity), the *longevity and sustenance of the marriage* (the 2nd from UL and its lord), the arrival of a second relationship (the 8th from UL), in-laws, and timing (signs activating the UL).
""", ["calculation", "ul_vs_7th_a7", "second_from_ul"])

_t("etymology_history", "Origin and textual history", "foundations", "classical", ["history", "bphs", "jaimini", "parashara", "sutra", "source", "texts"],
   "UL appears in Jaimini's Upadesa Sutras (1.4) and in BPHS ch.30; the two agree on the core rules, Jaimini adds mitigation and specifics.",
   """
* **BPHS (Brihat Parasara Hora Sastra)** - ch. 29 'Bhavapadas' (method of calculating padas and the exceptions) and ch. 30 'Upapada' (calculation, effects of the 2nd from UL).
* **Jaimini Upadesa Sutras** - Adhyaya 1 Pada 1: the definition of pada/arudha (1.1.28-31); Pada 3: results of planets from the arudha lagna; **Pada 4: Upapada and its results**.
* Commentators: Neelakantha ('Subodhini'), Raghavabhatta, Pantha; modern: B. Suryanarain Rao (1930s), P.S. Sastri, **Sanjay Rath** (Upadesa Sutras translation; Crux of Vedic Astrology), **P.V.R. Narasimha Rao** (Vedic Astrology: An Integrated Approach), K.N. Rao.
* PVR stresses that arudhas, argalas and chara karakas appear in *both* Parasara and Jaimini, so 'Jaimini vs Parasara' is a false split; UL is a shared tool.
* Translations of Jaimini 1.4 differ in numbering and, at points, in meaning (see topic *sutra_catalogue*). Where they conflict this MCP flags it instead of silently choosing.
""", ["sutra_catalogue", "bphs_ch30"])

_t("ul_vs_7th_a7", "UL vs 7th house vs Darapada (A7) vs Navamsa", "foundations", "tradition", ["7th house", "a7", "darapada", "compare", "navamsa", "difference", "dating", "marriage"],
   "7th house = partner as an individual; A7 = how partners/associations appear; UL = the marriage/spouse as a social bond; D9 = the inner promise.",
   """
| Pillar | Reads | Typical question |
|---|---|---|
| 7th house + lord (+Venus/Jupiter) | the partner as a person; partnerships | Who is the partner? What kind of partnerships? |
| **Darapada (A7)** | partners as *perceived*; attraction, non-marital/business ties | Who attracts me? Public view of my partnerships? |
| **Upapada Lagna (UL)** | the **marriage** as a lasting social bond; spouse's family; longevity of the bond | Will it be sustained? Spouse's family status? |
| Navamsa (D9), 7th and its lord, Darakaraka | the inner/dharmic promise of marriage | Does the marriage fulfil the soul's agenda? |

Parashara (cited by PVR/Rath): the effects of the spouse are to be judged from **lagna, Arudha Lagna, the 7th from UL and their lords together**. Popular formula: *A7 brings you to the bedroom; UL brings you to the altar.* (popular heuristic, not a sutra.)
""", ["ul_al_relations", "a7_rules"])

# =============================================================================================
# CALCULATION
# =============================================================================================
_t("calculation", "How to calculate the Upapada Lagna", "calculation", "classical", ["calculate", "formula", "count", "12th lord", "double count", "arudha", "method", "steps"],
   "Count from the 12th sign to its lord, count the same number again from the lord; apply the 1st/7th exception.",
   """
1. Find the **12th house sign** from the (sidereal) lagna.
2. Find its **lord** and the sign the lord occupies. (Scorpio and Aquarius have two lords - see *dual_lordship*.)
3. Count the signs from the 12th sign to the lord's sign, **both inclusive** = *n*.
4. From the lord's sign count the **same n again** (inclusive). That is the raw pada.
5. **Exception:** if the raw pada is the 12th sign itself, or the 7th from it, take the **10th from the raw pada** (see *arudha_exceptions*).

*Example (BPHS-style)*: Aries lagna, 12th = Pisces, lord Jupiter in Sagittarius (9th house). Pisces->Sagittarius = 10 signs. Ten from Sagittarius = Virgo, the 7th from Pisces -> exception -> 10th from Virgo = **Gemini** (3rd house).

*Shortcut by the house of the 12th lord (classical lordship):*

| 12th lord in house | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UL falls in house | 2 | 4 | 3 | 8 | 10 | 9 | 2 | 4 | 3 | 8 | 10 | 9 |

(computed by this MCP's engine and verified against PyJHora; same table for every lagna). The calculation is **sidereal**; the lagna comes from an exact birth time and place, so UL is only as reliable as the birth time (see *birth_time_sensitivity*).
""", ["arudha_exceptions", "dual_lordship", "ul_house_positions"])

_t("arudha_exceptions", "The arudha exception rule (1st and 7th)", "calculation", "classical", ["exception", "10th", "4th", "1st", "7th", "swasthe", "bphs 29", "jaimini 1.1.30", "same house"],
   "If the raw pada lands in the house itself or its 7th, take the 10th from it - equivalently: lord in house 1/7 -> pada is 10th from the house; lord in 4/10 -> pada is 4th from the house.",
   """
*Principle (BPHS 29.4-5; Jaimini 1.1.30-31 'swasthe daaraha / sutasthe janma'; PVR; Rath):* an arudha can never rest in the house itself or in the house opposite it, because then the 'image' would coincide with or be the mirror of the reality it is meant to reflect.

| Lord of the house is in (from the house) | Raw pada falls in | Final pada |
|---|---|---|
| 1st (same house) | 1st (house itself) | **10th** from the house |
| 7th | 1st (house itself) | **10th** from the house |
| 4th | 7th | 10th from the 7th = **4th** from the house |
| 10th | 7th | 10th from the 7th = **4th** from the house |
| any other | not 1/7 | no exception |

For the UL (12th house): lord in the 12th/6th (houses from lagna) -> UL in the **9th**; lord in the 3rd/9th -> UL in the **3rd**.

**School difference:** K.N. Rao is reported to ignore the exception for lords in the 1st/4th/7th/10th from the house, which would let UL fall in the 6th or 12th and AL/A7 fall in mutual odd houses. PVR points out that Parasara and Jaimini both state the exception, so it cannot be ignored. The engine's `exceptions` option: `classical` (default) or `none`.
Translations of the Jaimini wording (e.g. S. Rao: 'lord in 4th -> 7th becomes pada') differ; the *outcome* tabulated above is the BPHS/PVR/Rath usage and matches PyJHora and Jagannatha Hora.
""", ["calculation", "school_differences"])

_t("dual_lordship", "Scorpio and Aquarius: which lord for the UL?", "calculation", "tradition", ["scorpio", "aquarius", "ketu", "rahu", "co-lord", "stronger lord", "dual lordship", "mars", "saturn", "sagittarius lagna", "pisces lagna"],
   "When the 12th is Scorpio (Sagittarius lagna) or Aquarius (Pisces lagna) the 'stronger of Mars/Ketu' or 'Saturn/Rahu' counts; strict-classical schools use Mars/Saturn only.",
   """
Only **Sagittarius lagna (12th = Scorpio)** and **Pisces lagna (12th = Aquarius)** are affected for the UL (and any other pada whose house falls in those signs).

**Jaimini / PVR / Rath:** Scorpio has two lords (Mars, Ketu); Aquarius has two (Saturn, Rahu). The stronger one acts as lord for the arudha count. Rule order implemented here (PVR's list; verified in the tests against PyJHora's independent implementation on 4,000+ random charts):
0. *Basic rule:* if exactly one co-lord sits in the sign itself, the **other** is the lord.
1. The co-lord **joined by more planets** (all grahas counted).
2. Tie: the co-lord **conjoined or rasi-aspected by more of Jupiter, Mercury and the lord of the sign it occupies** (three separate factors).
3. Tie: the co-lord in **exaltation** while the other is not (Rahu exalted in Taurus/Gemini, Ketu in Scorpio/Sagittarius, per PVR's table).
4. Tie: **dual sign > fixed > movable**.
5. Tie: **greater advancement in sign** (Rahu/Ketu measured from the *end* of the sign).
6. Still tied: the classical lord.
If both co-lords are in the sign the count to the lord is 1 either way, so the pada is unaffected.

**Strict-classical:** nodes never rule signs; Mars rules Scorpio and Saturn Aquarius. Option `lordship='classical'`.
**Caveat:** published rule lists differ slightly (e.g. one reading adds own sign next to exaltation in step 3; an earlier version of this MCP ordered dignity before the aspect test and disagreed with PyJHora in ~10% of random charts, which is why the order above was adopted). The engine returns a full `lord_selection` trace so the decision is auditable, and `colord_override` lets you force either lord. Also note that mean-vs-true node can flip a close decision.
""", ["calculation", "school_differences"])

_t("school_differences", "Where schools differ (read before comparing outputs)", "calculation", "tradition", ["school", "difference", "ayanamsa", "node", "exception", "lordship", "7 karaka", "8 karaka", "conflict", "translation"],
   "Output can differ across software by: arudha exception, Scorpio/Aquarius lord, mean vs true node, ayanamsa, 7 vs 8 karakas, and translation of 1.4 sutras.",
   """
* **Arudha exception**: applied (BPHS, Jaimini, PVR, Rath, Jagannatha Hora, PyJHora) or ignored (K.N. Rao, as reported). -> `exceptions`.
* **Co-lords of Scorpio/Aquarius**: stronger co-lord (Rath, PVR) vs Mars/Saturn only. -> `lordship`.
* **Nodes**: mean vs true Rahu/Ketu affects the stronger-co-lord decision and Rahu/Ketu positions near sign boundaries. -> `node`.
* **Ayanamsa**: Lahiri is the default; Raman/KP/etc. can move the lagna or a planet across a sign boundary. -> `ayanamsa`.
* **Karakas**: 7-karaka (Parasara/Rath default here) vs 8-karaka (Jaimini with Rahu; DK may differ). -> `karaka_scheme`.
* **Translation conflicts in 1.4**: whether 'lord debilitated -> low class' refers to the UL's lord (Rath) or the 2nd's lord (Rao); whether 2nd-from-UL combined by its own lord means long life (Rath, matching BPHS) or 'no wife in later life' (Rao).
* **Interpretation of trine UL-AL**: harmonious (popular) vs 'marriage based on externalities' (Rath-school notes) - flagged `contested` in analysis.
""", ["arudha_exceptions", "dual_lordship", "sutra_catalogue"])

_t("ul_house_positions", "Where the UL can fall from lagna", "calculation", "computational", ["houses", "which house", "ul in 2nd", "impossible", "never falls", "ul in 1st", "ul in 7th"],
   "With the exception rule UL can only fall in houses 2, 3, 4, 8, 9 or 10 from lagna; 1, 5, 6, 7, 11, 12 are impossible.",
   """
The double count puts the raw pada at an even-numbered house from lagna (2, 4, 6, 8, 10 or 12); the exception then moves a raw pada in the 12th (house itself) to the 9th and one in the 6th (7th from the 12th) to the 3rd. Result, verified by exhaustive enumeration of all 144 lagna x lord-position cases: **UL in {2, 3, 4, 8, 9, 10}**. A tool that reports UL in the 1st, 5th, 6th, 7th, 11th or 12th has skipped the exception (K.N. Rao-style) or made an error.
Use the tool `ul_in_house_from_lagna` for an explanation of each possible house.
""", ["calculation"])

# =============================================================================================
# INTERPRETATION CORE
# =============================================================================================
_t("second_from_ul", "The 2nd from UL: sustenance and longevity of the marriage", "interpretation", "classical", ["2nd from ul", "second house", "sustenance", "longevity", "maraka", "separation", "loss of spouse", "divorce"],
   "The 2nd from UL (and its lord) shows how long the marriage lasts and why it ends; it is the most quoted house in BPHS 30 and Jaimini 1.4.",
   """
The 2nd from any house is its sustainer (and, being a maraka, also its ender). For the UL:
* **Benefic sign, or benefic conjunct/aspect on the 2nd:** good results as for wife and sons; beautiful, fortunate, virtuous spouse (BPHS 30.7-12).
* **Malefic conjunct/aspect on the UL or malefic in the 2nd:** loss of spouse or renunciation (Jaimini 1.4.2) - **unless** benefic conjunction/aspect is also present (cancellation).
* **Own lord in the 2nd (or UL), or its lord in own sign/exaltation:** loss of spouse, if at all, only at an advanced age.
* **Debilitated planet** in the 2nd (rasi/navamsa) or with a debilitated/malefic planet: destruction of the bond in that planet's period (1.4.5).
* **Saturn + Rahu** in/aspecting the 2nd: death/desertion through calumny or scandal (BPHS 30.16; 1.4).
* **Sun** in the 2nd from UL is *not* treated as a malefic there (Jaimini).
Rath: the length of married life is seen from the planet in the 2nd from UL and its lord; 'destruction of the spouse' should be read as destruction of the marital bond/separation unless other death indications agree.
Use `analyze_upapada` to see which of these conditions hold in a chart.
""", ["planets_in_ul2", "sutra_catalogue", "bphs_ch30"])

_t("planets_in_ul2", "Planets in the 2nd from UL", "interpretation", "classical", ["planet in 2nd from ul", "sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "ketu", "health of spouse"],
   "Per-planet statements from BPHS 30 and Jaimini 1.4 for the 2nd from UL (see tool explain_planet_in_ul2).",
   "\n".join(f"* **{k}**: {v['text']}" for k, v in T.PLANET_IN_UL2.items()), ["second_from_ul"])

_t("planets_in_ul", "Planets in or aspecting the UL (spouse's nature)", "interpretation", "popular", ["planet in ul", "spouse nature", "spouse appearance", "sun in ul", "jupiter in ul"],
   "Classical texts stress malefic/benefic influence; planet-by-planet spouse traits are largely modern teaching.",
   "Classical: the nature of the spouse is seen from the planets in the UL and those aspecting it (Rath, Crux 10.4.1). Planet-wise descriptions below are mostly contemporary and labelled by tier:\n\n"
   + "\n".join(f"* **{k}** ({v['tier']}): {v['text']}" for k, v in T.PLANET_IN_UL.items()), ["ul_sign_texture", "second_from_ul"])

_t("ul_sign_texture", "UL sign texture (spouse temperament by sign)", "interpretation", "derived", ["ul sign", "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces", "spouse temperament"],
   "Derived from sign nature (element, modality, ruler); useful as colour, not as a classical rule.",
   "Interpretive colour derived from the nature of the sign; no direct sutra. Combine with planets in/aspecting the UL and the UL lord.\n\n"
   + "\n".join(f"* **{T_s}**: {txt}" for T_s, txt in zip(["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"], [T.UL_SIGN[i] for i in range(12)])),
   ["planets_in_ul"])

_t("ul_lord", "The lord of the UL", "interpretation", "tradition", ["ul lord", "lord of upapada", "dignity", "exalted", "debilitated", "12th from ul", "denial of marriage", "family status"],
   "UL lord dignity shows the spouse's status (Jaimini 1.4.6); its placement (esp. 12th from lagna or 6/8/12 from UL) shows obstruction.",
   """
* **Exalted UL lord:** spouse from a high-status family; **debilitated:** from a lower background (Jaimini 1.4.6, Rath's reading).
* **UL lord in the 12th house from lagna:** marriage may not occur at all (Rath, Crux 10.4.1) - look for Jupiter/benefic support, and check whether the relationship exists without legal formalisation.
* **UL lord in 6/8/12 from the UL:** the marriage's significations are weakened (Rath school). Rath's case studies read the UL lord in the 12th from UL as the *family rejecting* the marriage.
* **UL lord in the 2nd from UL / strong:** supports longevity; in kendra/trine from UL it supports the bond.
* **UL lord and Navamsa:** check the lord's navamsa dignity and its relation to the D9 7th house.
Placement by house from UL (general logic, tier in brackets):
""" + "\n".join(f"* {h}th from UL ({v[0]}): {v[1]}" for h, v in T.UL_LORD_FROM_UL.items()), ["second_from_ul", "navamsa_dk"])

_t("ul_house_meaning", "UL by house from lagna: what each position means", "interpretation", "derived", ["ul in 2nd house", "ul in 3rd", "ul in 4th", "ul in 8th", "ul in 9th", "ul in 10th", "house position"],
   "Interpretive reading of the six possible UL houses (2,3,4,8,9,10) derived from bhava significations.",
   "\n".join(f"* **{h}th house** - {v['text']}" for h, v in T.UL_HOUSE_FROM_LAGNA.items()), ["ul_house_positions"])

_t("ul_al_relations", "UL and Arudha Lagna relationship", "interpretation", "tradition", ["al", "arudha lagna", "ul al", "2/12", "6/8", "trine", "compatibility", "externalities", "12th from al"],
   "How the marriage point sits relative to the public-image point: 2/12 and 6/8 are the classic friction axes; trines are contested.",
   "\n".join(f"* **{k}** ({v[0]}{'; CONTESTED' if v[1] else ''}): {v[2]}" for k, v in T.UL_AL_AXIS.items()) +
   "\n\nThe AL is the *pradhana* (chief) arudha; the UL is the second most important (Rath). 'UL 12th from AL' = the native is uncomfortable committing time/energy; 'AL 12th from UL' = the UL 'rejects' the native's image.", ["ul_vs_7th_a7", "a7_rules"])

_t("a7_rules", "Darapada (A7) rules for relationships", "interpretation", "tradition", ["a7", "darapada", "physical relationship", "attraction", "6/8/12", "ul a7"],
   "A7 relative to AL and UL: kendra/trine good, 6/8/12 enmity or weak physical bond.",
   "\n".join(f"* ({t}) {x}" for t, x in T.A7_RULES), ["ul_vs_7th_a7"])

_t("argala_ul", "Argala on the UL and the 2nd from UL", "interpretation", "classical", ["argala", "virodha", "intervention", "obstruction", "2nd 4th 11th", "jaimini 1.1.5"],
   "Planets in the 2nd, 4th, 11th (5th secondary) from the UL intervene in the marriage; planets in the 12th, 10th, 3rd (9th) obstruct them.",
   """
Jaimini 1.1.5-10 (and BPHS ch. 31): planets in the **2nd, 4th and 11th** from a reference sign produce *argala* (intervention); **malefics in the 3rd** give a bad argala only when numerous ('more than two' in Rao's translation); planets in the **12th, 10th and 3rd** respectively *obstruct* (virodha argala) the 2nd, 4th and 11th; trines (**5th/9th**) work as secondary argala/obstruction. If the obstructors are *fewer or weaker* than the argala planets the argala stands (1.1.8). **Ketu (Jaimini 1.1.10):** for a sign occupied by Ketu the order is reversed - the 12th, 10th and 3rd give argala, obstructed by the 2nd, 4th and 11th, and the 9th is the secondary argala countered by the 5th. The engine applies this automatically when Ketu occupies the reference sign (UL or 2nd from UL); only Ketu is reversed, Jaimini names no other planet.
Applied to the UL: benefic argala on the UL (e.g. Jupiter/Venus in the 2nd/4th/11th from UL) supports the marriage; malefic unobstructed argala interferes. The tool `argala_on_upapada` lists them and states which are obstructed.
""", ["second_from_ul"])

_t("navamsa_dk", "Navamsa, 7th lord, Darakaraka and the UL", "interpretation", "tradition", ["navamsa", "d9", "darakaraka", "dk", "karakamsa", "7th lord", "venus", "jupiter", "sthira karaka"],
   "Marriage is read from lagna, UL and Navamsa together; the Darakaraka and the D9 7th house refine timing and quality.",
   """
* **Darakaraka (DK):** planet with the lowest advancement in sign among the 7 (or 8) chara karaka planets - significator of the spouse; its dignity, sign and relation to the UL (house from UL) describe the spouse.
* **Navamsa:** the 7th house/lord in D9 and the Navamsa position of the UL lord and DK show the inner promise; Rath times marriage with the **Navamsa Narayana dasa** keeping Ketu, Venus, Jupiter, lagna lord and Upapada in view.
* **Sthira karakas:** Venus for the husband/wife of a man, **Jupiter for a woman** (Rath; BPHS 30.13-15: if the constant significator of the wife - 7th lord or Venus - is in its own house, loss of wife is late).
* **Early death of the UL partner** is indicated by combinations for spouse death from the 7th lord and in navamsa, with the 2nd from UL connected to the 3rd from the sthira karaka for the spouse (Rath school).
""", ["timing_overview"])

_t("second_marriage", "Second marriage, multiple partners and UL2", "interpretation", "tradition", ["second marriage", "8th from ul", "ul2", "multiple marriage", "third marriage", "6th from ul", "polygamy", "remarriage", "next relationship"],
   "The 8th from UL marks the next marriage; the UL is 'reborn' there when the first bond ends or does not occur. Simultaneous partners are seen in the 6th from UL.",
   """
* **8th from UL = UL2 = the second marriage** (8th from that = third, etc.) - Rath school (shrifreedom.org, Sanjay Rath's lectures; widely taught).
* If the UL and its 2nd are afflicted, the native cannot keep the marriage; the person continues with another relationship with a UL counted **8th from the previous UL** (Rath school).
* **Multiple simultaneous partners:** the second UL is seen **6th from the first UL** (Rath school reading of polygamous/co-habiting arrangements).
* Classical text: exalted planet in the 2nd from UL, or the 2nd from UL in Gemini, gives 'many wives' (Jaimini 1.4, Rao's translation) - read modernly as multiple significant partnerships.
* The 8th from UL also colours the **in-laws** (their wealth/standing) in popular teaching (popular tier).
* Timing of the second marriage: Chara/Narayana dasa of the 8th-from-UL sign and its lord, with Jupiter's transit as for the first marriage.
""", ["timing_overview", "divorce_separation"])

_t("divorce_separation", "Separation, divorce, widowhood", "interpretation", "classical", ["divorce", "separation", "widow", "death of spouse", "renunciation", "sanyasa", "break", "afflicted ul"],
   "Classical indicators: malefics on UL/2nd, debilitation in the 2nd, Saturn+Rahu; mitigation by benefic drishti; 'destruction' read as loss of the bond unless death indications corroborate.",
   """
* **Triggers (classical):** malefic on UL or in the 2nd -> loss of wife or renunciation; debilitated planet/navamsa in the 2nd; Saturn + Rahu in/aspecting the 2nd.
* **Mitigation:** benefic conjunction/aspect cancels (Jaimini). Jupiter's aspect on the UL is the standard modern mitigator. Neecha bhanga must be checked for debilitation.
* **Reading 'death':** the text says destruction of the *wife*; practitioners read it as destruction of the marital bond/separation unless the 7th lord/navamsa show actual death combinations.
* **Renunciation:** if UL and its 2nd are afflicted and other sannyasa indications exist, the person renounces rather than remarries; otherwise a new UL arises 8th from the old.
* **Widowhood (women):** Parasara/Jaimini give separate female-chart rules (e.g. Mars and Ketu aspecting the 8th); this MCP only handles the UL structure.
* **Timing:** dasa/antardasa of planets afflicting the 2nd from UL (the text says 'in that evil period').
""", ["second_from_ul", "timing_overview"])

_t("delay_denial", "Delay or denial of marriage", "interpretation", "tradition", ["delay", "denial", "no marriage", "late marriage", "12th lord", "saturn", "ul lord in 12th", "unmarried"],
   "UL lord in the 12th from lagna, strong 2/12 or 6/8 relations, or malefic-laden UL/2nd with no benefic relief are the classic delay/denial patterns.",
   """
* **UL lord in the 12th from lagna:** 'the native may not marry at all' (Rath, Crux 10.4.1).
* **Saturn on/aspecting the UL** (popular): delay, older/mature spouse; durable once formed.
* **UL and AL in 2/12 or 6/8**; A7 in 6/8/12 from AL/UL: relationship difficulty (tradition/popular).
* **Marriage vs sannyasa:** if indications for renunciation are present the person does not remarry after a break.
* Always check Jupiter's aspect on the UL/2nd, the D9 7th, Venus (men) / Jupiter (women), and the running dasa before concluding.
""", ["ul_lord", "timing_overview"])

_t("in_laws_family", "In-laws and the spouse's family", "interpretation", "popular", ["in-laws", "father-in-law", "mother-in-law", "spouse family", "12th from ul", "7th from ul", "8th from ul"],
   "Popular rules: Sun 12th from UL (father-in-law), Moon 7th from UL (mother-in-law); UL lord dignity shows family status (classical).",
   """
* **Family status of spouse:** exaltation/debilitation of the UL lord (Jaimini 1.4.6, Rath) or the 2nd's lord (Rao).
* **Father-in-law:** Sun in the 12th from UL -> deceased before marriage or strained (teaching reported from the Rath/Rao school; popular).
* **Mother-in-law:** Moon in the 7th from UL -> inimical, may try to break the marriage (same source; popular).
* **8th from UL:** in-laws' resources/standing (contemporary teaching).
""", ["ul_lord"])

_t("children_issue_note", "Children and the UL (limited classical basis)", "interpretation", "popular", ["children", "issue", "7th from ul", "putra"],
   "Jaimini 1.4 notes in Rao's translation link the 7th from UL and its lord, and Kalatra Karakamsa, to 'no issue' under Mercury+Saturn+Venus aspects - low confidence.",
   "The Suryanarain Rao commentary to Jaimini 1.4 states that if the 7th from UL, its lord, the Kalatra Karakamsa and its lord are all aspected/conjoined by Mercury, Saturn and Venus there will be no issue. This is a commentary note, not a firmly numbered sutra; children are normally judged from the 5th house, Jupiter, Putrakaraka and the Saptamsa. This MCP exposes it only as a historical note.", [])

# =============================================================================================
# TIMING
# =============================================================================================
_t("timing_overview", "Timing marriage with the UL: overview", "timing", "tradition", ["timing", "marriage timing", "when marriage", "dasa", "chara dasa", "narayana", "transit", "jupiter", "saturn"],
   "Marriage is timed by sign-dasas (Chara/Narayana) activating the UL, its lord, 7th from UL, DK etc., confirmed by Jupiter and Saturn transits and by Vimshottari.",
   """
Rath's checklist (Crux of Vedic Astrology 10.5; Narayana Dasa notes):
1. **Dasa:** the Narayana (or Chara) dasa sign should connect to the UL, 7th, Ketu/Venus; marriage is expected in a dasa sign that *connects* to the UL (the UL itself, a sign aspecting it, the 7th/2nd from it, or the sign of its lord).
2. **Jupiter transit** over or rasi-aspecting the **2nd from UL**, with the 2nd lord from UL strong in transit; Jupiter over the **7th house, 7th lord or the navamsa sign of the 7th lord** also favours marriage.
3. **Saturn transit** on/aspecting the UL or lagna lord (and Darakaraka) - Saturn gives the maturing/commitment phase.
4. **Navamsa dasa/Narayana dasa** with Ketu, Venus, Jupiter, the lagna lord and the Upapada in view (Rath).
5. Parashari cross-check: Vimshottari dasa of the 7th lord, Venus (men) / Jupiter (women), lords related to the UL.
This MCP computes the *activation signs*, the Jupiter/Saturn transit timeline with double-transit windows (`upapada_timing`), the **Chara dasa** (`chara_dasha`) and Chara antardasha marriage candidates (`chara_marriage_windows`). Narayana dasa is not computed here: use the Dasha MCP for that and intersect.
""", ["transit_timing", "chara_dasa_timing"])

_t("chara_dasa_timing", "Chara dasa and marriage", "timing", "tradition", ["chara dasa", "jaimini dasa", "sign dasa", "antardasa", "marriage in dasa"],
   "Marriage tends to occur when the operative Chara-dasa sign activates the UL, its lord, the 7th from UL or a sign aspecting it.",
   "Taught widely (Rath school): the Chara dasha (or antardasha) sign that **is** the UL, **aspects** the UL by rasi drishti, contains the UL lord, is the **7th from UL** or the 2nd from it is a marriage window; the **8th-from-UL sign's** dasa is the typical second-marriage window. Combine with Jupiter/Saturn transit confirmation. The list of such signs is returned by `marriage_activation_signs`.", ["timing_overview", "second_marriage"])

_t("transit_timing", "Jupiter, Saturn and Mars transits for marriage", "timing", "tradition", ["transit", "gochara", "jupiter transit", "saturn transit", "mars", "double transit"],
   "Jupiter over/aspecting the 2nd from UL (or 7th/7th lord/navamsa 7th lord); Saturn on/aspecting UL or lagna lord; both together = strongest window.",
   """
* **Jupiter:** transit over or by rasi drishti on the 2nd from UL (Rath 10.5.3), the 7th house, 7th lord or navamsa sign of the 7th lord; 'simultaneously the 2nd lord from UL should be strong in transit'.
* **Saturn:** transit aspecting/occupying the UL, the lagna lord and the Darakaraka (contemporary Jaimini teaching).
* **Mars** (popular): activates the 7th/2nd from UL for marriage ceremony triggers; not modelled.
* **Double transit** (Jupiter + Saturn both activating the marriage points) is the most selective filter.
""", ["timing_overview"])

# =============================================================================================
# OTHER USES, EXTENSIONS, METHOD
# =============================================================================================
_t("upapada_for_women", "UL for a woman's chart (husband)", "interpretation", "tradition", ["female", "woman", "husband", "jupiter", "sthira karaka"],
   "The same UL method applies; the sthira karaka for a woman's husband is Jupiter (Venus for a man's wife).",
   "The calculation of the UL is gender-neutral. For a woman use Jupiter as the sthira (fixed) karaka of the husband and look at the 8th house/Mars-Ketu rules for widowhood separately; the Darakaraka remains the chara karaka for the spouse for both. Texts phrase the results as 'wife' because they address a male native; modern practice reads 'spouse'.", ["navamsa_dk"])

_t("other_upapadas", "Upapada from other bases (Surya/Chandra arudhas)", "extensions", "tradition", ["chandra arudha", "surya arudha", "moon", "sun", "arudha base", "pada from moon"],
   "Arudhas can be taken from the Moon or Sun as the base (PyJHora/JH: Chandra/Surya arudhas). This MCP's classical UL is lagna-based; Chandra/Surya versions are offered by `alternate_upapadas`.",
   "Besides the lagna-based pada set (A1-A12) some software offers Surya and Chandra arudhas (the same count from the Sun/Moon sign as house 1). They are used for specific refinements and are not required for the classical UL. The tool `alternate_upapadas` returns the UL counted from the lagna (classical), from the Moon and from the Sun; the Chandra/Surya versions are cross-checked against PyJHora in the tests. The Navamsa (D9) UL is available through `navamsa_upapada`.", [])

_t("navamsa_upapada", "UL computed in the Navamsa chart", "extensions", "tradition", ["d9 ul", "navamsa upapada", "ul in navamsa", "varga arudha"],
   "The UL can also be computed inside D9 (arudha of D9's 12th house); used as a refinement to the rasi UL.",
   "Arudhas are computed for any divisional chart by the same rule inside that chart. The tool `navamsa_upapada` returns the D9 lagna, D9 UL and D9 A7. Treat it as a refinement; the classical texts give the rules for the rasi chart.", ["navamsa_dk"])

_t("birth_time_sensitivity", "Birth-time sensitivity and rectification", "method", "computational", ["birth time", "rectification", "accuracy", "lagna change", "uncertain", "ul changes"],
   "The UL depends on the lagna, so it can change within minutes; verify by scanning nearby birth times.",
   "The 12th house, its lord's relation to it and thus the UL are anchored on the lagna sign. When the birth time is within a few minutes of a lagna boundary (or when the 12th lord is the Moon, which changes sign roughly every 2.3 days), the UL may flip. The tool `birth_time_sensitivity` scans +/- N minutes and reports the segments. Use known events (marriage date, spouse traits) to rectify.", ["calculation"])

_t("interpretation_method", "A disciplined way to read the UL", "method", "tradition", ["method", "procedure", "how to read", "checklist", "workflow", "jaimini approach"],
   "Seven-step workflow: calculate -> relationships -> 2nd from UL -> lord -> Jupiter/benefic relief -> D9/DK -> dasa+transit.",
   """
1. Calculate UL (state the lordship/exception convention used) and sanity-check the birth time.
2. Locate UL from lagna and from AL; locate A7 from AL and UL.
3. Examine the **2nd from UL** (occupants, aspects, lord) - sustenance.
4. Examine the **UL lord** (dignity, house from lagna and from UL, navamsa).
5. Look for **classical triggers and their cancellation** (malefic vs benefic drishti).
6. Cross-check with 7th house/lord, Venus/Jupiter, Darakaraka and D9.
7. Time with sign-dasa + Jupiter/Saturn transit + Vimshottari. Prefer tradition/classical rules over popular heuristics; treat popular items as colour.
Parasara's guidance as relayed by PVR/Rath: judge spouse matters from lagna, Arudha Lagna and the UL (and their lords) **together**, not from one factor alone.
""", ["analysis_tools_guide"])

_t("analysis_tools_guide", "How to use this MCP's tools", "method", "computational", ["tools", "usage", "guide", "state", "manual chart", "examples"],
   "Every chart tool takes a `state` with birth data (or a manual chart). Knowledge tools need no chart.",
   """
Chart tools (send `state`): `calculate_upapada`, `all_arudha_padas`, `analyze_upapada`, `upapada_house_map`, `argala_on_upapada`, `marriage_activation_signs`, `upapada_timing`, `chara_dasha`, `chara_marriage_windows`, `navamsa_upapada`, `alternate_upapadas`, `birth_time_sensitivity`, `compare_upapadas`.
Chart-free tools: `upapada_from_signs` (pure arithmetic), `ul_in_house_from_lagna`, `list_topics`, `get_topic`, `search_knowledge`, `explain_ul_sign`, `explain_planet_in_ul`, `explain_planet_in_ul2`, `explain_ul_lord_placement`, `explain_ul_al_relation`, `sutra_catalogue`, `bphs_chapter30`, `glossary`, `list_sources`, `list_conventions`.
Manual chart example: `{"manual_lagna":"Leo","manual_planets":{"Sun":"Aries","Moon":"Cancer","Mars":"Libra","Mercury":"Pisces","Jupiter":"Sagittarius","Venus":"Taurus","Saturn":"Capricorn","Rahu":"Gemini"}}` (Ketu derived).
""", [])

_t("limitations", "Limitations and responsible use", "method", "tradition", ["limitations", "disclaimer", "accuracy", "ethics", "fatalism"],
   "Rules are symbolic traditions, not validated predictions; findings are conditions to weigh, never verdicts.",
   "Jyotisha rules are interpretive traditions whose predictive validity has not been established by controlled studies. This MCP reports which textual conditions hold in a chart and with what source authority; it does not predict outcomes, and 'destruction of spouse' type phrases must not be communicated as fact about a real person. PVR himself includes chapters on rational thinking and the ethical behaviour of a jyotishi. Use judgement and care when discussing marriage, health or longevity with a client.", [])

_t("bphs_ch30", "BPHS chapter 30 - Upapada", "texts", "classical", ["bphs", "parasara", "chapter 30", "slokas", "santhanam"],
   "Summary of what BPHS says about the Upapada (see tool bphs_chapter30).",
   "\n".join(f"* **{v['ref']}** - {v['text']}" + (f" _({v['note']})_" if v.get('note') else "") for v in T.BPHS_CH30), ["sutra_catalogue"])

_t("sutra_catalogue", "Jaimini Upadesa Sutras on Upapada (1.4) - paraphrased catalogue", "texts", "classical", ["jaimini", "sutra", "upadesa", "1.4", "pada 4", "catalogue"],
   "Paraphrase of the Upapada sutras with notes on translation conflicts and numbering confidence.",
   "\n".join(f"* **{v['ref']}** ({v.get('numbering','')}) - {v['text']}" + (f" _Note: {v['note']}_" if v.get('note') else "") for v in T.SUTRAS), ["bphs_ch30", "school_differences"])

_t("faq", "Frequently asked questions", "faq", "tradition", ["faq", "questions", "common", "does ul change", "can ul be in 1st", "ketu", "rahu", "7th house vs ul"],
   "Short answers to the questions people ask most about the UL.",
   """
* **Can UL be in the 1st/7th house?** Not under the classical exception rule (only 2,3,4,8,9,10 from lagna).
* **Is UL the same as the 7th house?** No - see *ul_vs_7th_a7*.
* **Does Rahu/Ketu rule Aquarius/Scorpio for UL?** Depends on convention: Jaimini/PVR/Rath use the stronger co-lord; strict-classical uses Mars/Saturn. Only Sagittarius and Pisces lagnas are affected.
* **Which ayanamsa?** Lahiri by default (sidereal); other ayanamsas can change the result near boundaries.
* **Is a debilitated planet in the 2nd always bad?** The sutra says destruction in its period, but neecha bhanga and benefic drishti mitigate.
* **Do malefics on the UL always spoil marriage?** No: benefic conjunction/aspect cancels the classical 'loss of spouse' reading, and the Sun in the 2nd is exempt.
* **Does the UL describe the *first* marriage only?** Yes - the 8th from UL (UL2) describes the next.
* **UL for same-sex or unmarried partnerships?** The UL is read for committed partnership/marriage-type bonds; rules are phrased for a husband-wife pair but the structure applies to any committed union (modern practice).
""", [])



_t("chara_dasa_conventions", "Chara dasa: computation and where schools differ", "timing", "tradition", ["chara dasa", "jaimini dasa", "k.n. rao", "years", "direction", "antardasha order", "exaltation", "cycles", "conventions"],
   "K.N. Rao's Chara dasa as implemented here: start at lagna; direction by the 9th house; years = count to lord minus one; sub-periods start from the next sign.",
   """
* **Start:** the dasa begins at birth with the lagna sign (no balance of the first period).
* **Direction of the sequence:** forward if the 9th house from lagna is Aries, Taurus, Gemini, Libra, Scorpio or Sagittarius; otherwise backward.
* **Years of a sign:** count from the sign to its lord (**backward** for Cancer, Leo, Virgo, Capricorn, Aquarius, Pisces; forward for the other six) and subtract one; a lord in its own sign gives **12**. Scorpio/Aquarius use the stronger-co-lord logic of the UL calculation.
* **Exaltation/debilitation (source conflict):** PyJHora and some authors add 1 year for an exalted lord and subtract 1 for a debilitated one; other sources report that K.N. Rao omits it. `exaltation_adjustment` selects (default True). A sign that is both the lord's exaltation and own sign (Mercury in Virgo) is treated as own: no adjustment. Periods are kept within 1-12 years.
* **Sub-periods (antardasha):** 12 equal parts; they run in the direction the parent sign would have as a lagna, starting from the **next** sign, with the parent sign last (K.N. Rao). Parashara-style sub-period orders that start with the parent sign are a different convention.
* **Cycles:** `cycles=2` adds a second round in which each sign gets 12 minus its first-round years (documented variant); `cycles=1` stops after one round.
* **Verification:** sequence, sub-period order and years (single-lord signs) match PyJHora's K.N. Rao variant on thousands of random charts; the year length used for dates is 365.25 days.
""", ["timing_overview", "rao_marriage_checklist"])

_t("rao_marriage_checklist", "K.N. Rao's checklist for marriage in Chara dasa", "timing", "tradition", ["k.n. rao", "marriage", "chara antardasha", "darakaraka", "dkn", "darapada", "upapada", "7th lord", "double transit", "saturn jupiter dk"],
   "Marriage tends to fall in a Chara antardasha whose sign contains or aspects the Darakaraka, its Navamsa sign, A7, UL or the 7th lord, with Saturn and Jupiter aspecting the DK in transit.",
   """
K.N. Rao's practice (Predicting through Jaimini's Chara Dasa) looks for the Chara **antardasha sign** (inside a connected mahadasha) to **connect** - by occupation or Jaimini aspect - with:
1. the **Darakaraka (DK)** in the rasi chart;
2. the **DK in the Navamsa (DKN)**;
3. the **Darapada (A7)**;
4. the **Upapada (UL)**;
5. the **7th lord** of the rasi chart;
6. the 7th house from the Navamsa lagna (appears in his worked examples).
Rath's school adds that signs which are the UL, aspect it, or are the 2nd/7th from it activate marriage; Karakamsa-based timing (7th from Karakamsa) is taught in contemporary Jaimini-Navamsa notes (lower confidence).
**Transit confirmation (K.N. Rao):** Saturn and Jupiter in transit aspecting the natal DK (Jaimini aspect or the 1/7 axis). `upapada_timing` flags windows where both planets activate the DK with `rao_dk_rule: true`.
**How the tool uses it:** `chara_marriage_windows` lists antardashas in a date range whose sign connects to at least `min_antardasha_score` of these points while the mahadasha connects to at least one. The checklist deliberately over-generates (many signs connect to several points): treat it as a candidate filter, then intersect with transit windows and Vimshottari.
""", ["chara_dasa_conventions", "transit_timing"])

_t("karakamsa_navamsa_timing", "Karakamsa and Navamsa points in marriage timing", "timing", "popular", ["karakamsa", "atmakaraka", "navamsa lagna", "7th from karakamsa", "d9 7th"],
   "Contemporary Jaimini notes also watch the 7th from Karakamsa and the 7th from the Navamsa lagna; the latter appears in K.N. Rao's examples.",
   "The **Karakamsa** is the Navamsa sign of the Atmakaraka. Contemporary Jaimini-Navamsa timing notes count the 7th from Karakamsa as a marriage point; K.N. Rao's worked examples use the 7th house of the Navamsa lagna. Both are included in `chara_marriage_windows`, the first at 'popular' tier. The `navamsa_upapada` tool exposes the D9 lagna, UL and A7.", ["rao_marriage_checklist"])

# =============================================================================================
# SEARCH
# =============================================================================================
_STOP = {"the", "a", "an", "of", "in", "to", "for", "and", "or", "is", "are", "what", "how", "does", "do", "my", "me", "with", "from", "on", "by", "it", "be"}


def _tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9/]+", s.lower()) if w not in _STOP]


def search(query: str, limit: int = 8) -> list[dict[str, Any]]:
    q = _tok(query)
    if not q:
        return []
    out = []
    for t in TOPICS.values():
        tags = " ".join(t["tags"]).lower()
        title = t["title"].lower()
        summ = t["summary"].lower()
        body = t["body"].lower()
        score = 0.0
        for w in q:
            if w in tags:
                score += 4
            if w in title:
                score += 3
            if w in summ:
                score += 2
            n = body.count(w)
            if n:
                score += min(n, 5) * 0.6
        if " ".join(q) in body:
            score += 4
        if score > 0:
            idx = body.find(q[0])
            snippet = t["body"][max(0, idx - 60): idx + 220].replace("\n", " ") if idx >= 0 else t["summary"]
            out.append({"id": t["id"], "title": t["title"], "category": t["category"], "tier": t["tier"], "score": round(score, 2), "summary": t["summary"], "snippet": snippet.strip()})
    out.sort(key=lambda r: -r["score"])
    return out[:limit]
