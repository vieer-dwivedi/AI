"""Knowledge base for the Ashtakavarga MCP server: topics, glossary, rule library, interpretations, variants, example.

Content is written in our own words from: BPHS (Ashtakavarga chapters; Sanskrit consulted for the Ekadhipatya rules),
B.V. Raman's classic exposition, PVR Narasimha Rao's conventions (via the cross-checked implementation in PyJHora),
and modern practitioner notes (e.g. the sample statistics published by Jagannatha Hora). Each rule carries a `source`
and a `confidence` tag so a client can tell classical text from modern convention or thumb rule.
"""

from __future__ import annotations

from typing import Any, Optional

import av_core as C
import av_data as D
from av_core import AshtakavargaError

# =================================================================================================== topics
TOPICS: dict[str, dict[str, str]] = {
    "overview": {
        "title": "What Ashtakavarga is",
        "body": (
            "Ashtakavarga ('eight-fold division') is the Parashari system that scores every sign of a chart by asking eight reference points - "
            "the Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn and the Lagna - whether a planet standing in that sign would be well placed "
            "relative to them. Each reference point supports a fixed set of houses counted from its own position (the 'contribution tables'). "
            "Each of the seven planets gets its own table of 12 numbers (Bhinnashtakavarga, BAV, 0-8 per sign), and the seven tables added "
            "sign by sign give the Sarvashtakavarga (SAV, always 337 in total, about 28 per sign). BAV judges how a particular planet fares as it "
            "passes through each sign (transits, placement strength); SAV judges how well supported a sign or house is overall. Rahu and Ketu "
            "have no ashtakavarga. The system is numerical, self-checking (fixed totals) and is used mainly for transit timing, house strength and "
            "auspicious-time selection, never in isolation from the natal chart and dasha."),
    },
    "history_sources": {
        "title": "Classical sources and numbering",
        "body": (
            "The foundational text is Brihat Parashara Hora Shastra (BPHS), which devotes a run of chapters to Ashtakavarga: the BAV contribution "
            "tables, Trikona Shodhana, Ekadhipatya Shodhana, Pinda Sadhana, the effects chapter, longevity from Ashtakavarga and the Samudaya "
            "(aggregate) Ashtakavarga. Chapter numbers differ between editions (R. Santhanam's translation: roughly ch. 66-72; Girish Chand Sharma's: "
            "roughly ch. 68-73; the Ashtakavarga, Trikona, Ekadhipatya, Pinda, Results and Longevity chapters in that order). Mantreswara's Phaladeepika also has a chapter on Ashtakavarga (chapter 23 in Subrahmanya Sastri's edition). B.V. Raman's 'Ashtakavarga System of Prediction' is the standard modern exposition in English; PVR Narasimha Rao "
            "and Jagannatha Hora popularised computational conventions. Translations of BPHS are known to be inconsistent on a few points (the "
            "Rasimana multiplier of Virgo, the Ekadhipatya rule for one occupied and one empty sign, some longevity figures), which is why this "
            "server exposes the documented variants instead of hiding them. Where the English was ambiguous, the Sanskrit verses were consulted."),
    },
    "terminology": {
        "title": "Rekha, bindu and other terms",
        "body": (
            "In BPHS the auspicious contribution is a 'rekha' (a line, drawn as 1) and the inauspicious one a 'bindu' (a dot, 0); the contributing "
            "planet is the 'karana', the house it supports the 'sthana'. Modern usage reverses the vocabulary: a 'bindu' is the benefic point (1) and "
            "a 'rekha' the blank. Always check which convention a source follows. This server uses the modern 'bindu = benefic point' wording and "
            "calls BPHS's rekhas 'bindus'. 'Sodhana/Shodhana' means reduction; 'Pinda' means the aggregate strength figure; 'Prastara' is the "
            "8-row working chart; 'Kakshya' is a 3°45' subdivision of a sign."),
    },
    "eight_contributors": {
        "title": "The eight contributors and the tables",
        "body": (
            "For the Sun's BAV, each of the eight (Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Lagna) gives a bindu in certain houses counted from "
            "itself (e.g. Sun gives to the Sun's table in houses 1,2,4,7,8,9,10,11 from the Sun, Saturn gives in 1,2,4,7,8,9,10,11 from Saturn...). "
            "The same is done for the other six planets. The Lagna contributes but has no standard table. The tables sum to 48 (Sun), 49 (Moon), "
            "39 (Mars), 54 (Mercury), 56 (Jupiter), 52 (Venus), 39 (Saturn) = 337. Use get_bav_contribution_rules for the full tables."),
    },
    "bhinnashtakavarga": {
        "title": "Bhinnashtakavarga (BAV)",
        "body": (
            "The individual planet's chart. For planet P, for each of the 12 signs, count how many of the eight contributors give P a bindu there: "
            "0 to 8. Because the totals are fixed (see eight_contributors) any computed BAV can be checked instantly. A planet's BAV is used to judge "
            "(1) how it delivers where it stands at birth, (2) how its transits through each sign will go (5+ good, 4 average, 3 or fewer difficult), "
            "(3) the matters it signifies from its karaka house (e.g. Jupiter's 5th for progeny)."),
    },
    "prastara": {
        "title": "Prastarashtakavarga",
        "body": (
            "The working chart of a planet's BAV: an 8 x 12 grid whose rows are the eight contributors and columns the signs; each cell is 1 if that "
            "contributor gives the bindu in that sign. Column sums are the BAV. The prastara is what reveals WHICH contributor supports a sign, "
            "which is needed for kakshya timing and for judging relationships (e.g. whether Saturn's bindus in a sign come from Jupiter or from the Lagna)."),
    },
    "sarvashtakavarga": {
        "title": "Sarvashtakavarga (SAV / Samudaya)",
        "body": (
            "The aggregate chart: for each sign the sum of the seven planets' BAV values. Total 337, mean 28.08. BPHS bands: more than 30 favourable, "
            "25-30 medium, below 25 adverse; above 40 exceptional. Viewed from the Lagna it gives bhava strength; some practitioners also read it from "
            "the Moon (Chandra ashtakavarga view). Empirically the 11th, 10th and 6th houses score highest and the 7th and 12th lowest in most charts "
            "(a 20,000-chart sample: 11th ~31.3, 10th ~30.4, 6th ~30.3, 7th ~25.3, 12th ~25.4), so compare a house with its own usual level."),
    },
    "trikona_shodhana": {
        "title": "Trikona Shodhana (trine reduction)",
        "body": (
            "Applied to each planet's BAV on the four trines of signs: Aries-Leo-Sagittarius, Taurus-Virgo-Capricorn, Gemini-Libra-Aquarius, "
            "Cancer-Scorpio-Pisces. If any sign of the trine holds 0, nothing changes. If all three are equal, all become 0. Otherwise the smallest value "
            "is subtracted from each of the three. The idea is to remove the part of the strength that is 'common' to a trine and keep only the excess."),
    },
    "ekadhipatya_shodhana": {
        "title": "Ekadhipatya Shodhana (same-lord reduction)",
        "body": (
            "Applied after Trikona Shodhana to the five planets that own two signs: Mars (Aries, Scorpio), Venus (Taurus, Libra), Mercury (Gemini, Virgo), "
            "Jupiter (Sagittarius, Pisces), Saturn (Capricorn, Aquarius). Sun (Leo) and Moon (Cancer) are untouched. For a pair holding values a and b: "
            "(1) if either is 0, no reduction; (2) both occupied by planets: no reduction; (3) both empty: equal values both become 0, unequal values "
            "both take the smaller; (4) one occupied, one empty: if the empty sign has more, it is lowered to the occupied value; if it has the same "
            "or less, it becomes 0. The occupied/empty reading of the Sanskrit (BPHS Ekadhipatya chapter, vv. 3-5) is the one implemented; the English "
            "of some translations ('deduct the smaller from the bigger') is a mistranslation. Whether the Lagna and the nodes count as occupants is "
            "not stated in BPHS: the default counts only the seven planets; PVR's worked examples reproduce only when the lagna sign counts as occupied."),
    },
    "shodhita_ashtakavarga": {
        "title": "Shodhita (reduced) Ashtakavarga",
        "body": (
            "The BAV table after both reductions. It is not used for ordinary transit reading (use the raw tables) but is the input to pinda calculations "
            "and the classical strength/longevity-type techniques. Shodhita SAV is the sum of the seven shodhita tables."),
    },
    "pinda": {
        "title": "Pinda: Rasi Pinda, Graha Pinda, Sodhya Pinda",
        "body": (
            "After shodhana each planet's table yields a single strength number. Rasi Pinda = sum over the 12 signs of (shodhita bindus x sign multiplier "
            "[Aries 7, Taurus 10, Gemini 8, Cancer 4, Leo 10, Virgo 5, Libra 7, Scorpio 8, Sagittarius 9, Capricorn 5, Aquarius 11, Pisces 12]). "
            "Graha Pinda = sum over the seven planets of (shodhita bindus in the sign the planet occupies x planet multiplier [Sun 5, Moon 5, Mars 8, "
            "Mercury 5, Jupiter 10, Venus 7, Saturn 5]). Sodhya (also Yoga) Pinda = Rasi + Graha pinda. Variant: PVR Narasimha Rao's book prints Virgo = 6; "
            "most other sources and the BPHS multiplier chart as commonly printed give 5. The pinda is used in BPHS to derive sensitive nakshatras/signs "
            "(see get_pinda_nakshatra_rasi) and in the longevity chapter."),
    },
    "transit": {
        "title": "Ashtakavarga and gochara (transits)",
        "body": (
            "The most used application. For a transiting planet look at its own BAV in the sign it is passing: 5-8 bindus, the matters of the house "
            "(counted from the Moon or Lagna) go well; 4 is middling; 0-3 brings effort, delay or loss. BPHS reasons in the opposite vocabulary (dots = "
            "inauspicious signs, lines = auspicious) but the logic is identical. The sign's SAV gives the background: low planet bindus in a high-SAV "
            "sign are cushioned; low in both is the hardest. The slow planets (Saturn, Jupiter) matter most, Saturn having only 39 bindus to distribute "
            "so that it is thin in most signs. Transits operate on top of the dasha: the dasha promises, the transit times it, the bindus tell how smoothly."),
    },
    "kakshya": {
        "title": "Kakshya (sub-division timing)",
        "body": (
            "Each sign is cut into eight kakshyas of 3°45', ruled in order by Saturn, Jupiter, Mars, Sun, Venus, Mercury, Moon and the Lagna. A transiting "
            "planet gives the good results of the sign while it passes through a kakshya whose lord contributed a bindu to that sign in the planet's own "
            "BAV; otherwise the stretch is muted. For Saturn (months per kakshya) and Mars/Sun (days) this narrows a long transit into usable windows."),
    },
    "samudaya_rules": {
        "title": "Reading the Sarvashtakavarga (BPHS rules)",
        "body": (
            "BPHS (Samudaya chapter): a sign or house above 30 gives favourable results, 25-30 medium, below 25 damages; commentators note that for 6th, 8th "
            "and 12th fewer rekhas make their (negative) matters easier. Prosperity is promised when the Lagna has the most rekhas, the 12th fewer than "
            "the 11th. Raman adds the progressive ordering 11th > 10th > 1st > 12th. The 12 houses are split into three groups (1-4 early life, 5-8 middle, "
            "9-12 later life); the stretch with more rekhas is the happier one. Auspicious acts are best timed when the Sun (month), Jupiter (year) and the "
            "Moon (day) transit signs with more than 30 rekhas; a sign with more than 40 is exceptional."),
    },
    "karaka_effects": {
        "title": "Planet-wise effects from the BAV (BPHS effects chapter)",
        "body": (
            "Each planet's own BAV is used for its significations: Sun - self, vitality, father (9th from Sun); Moon - mind, mother (4th from Moon); Mars - "
            "brothers, valour, land (3rd from Mars); Mercury - livelihood, friends, family (4th from Mercury); Jupiter - children, learning, wealth (5th from "
            "Jupiter); Venus - marriage, comforts (7th from Venus); Saturn - longevity, sorrow, losses (8th from Saturn). Many bindus in the significator house "
            "mean prosperity in that area. BPHS also multiplies the rekhas by the Yoga Pinda and divides by 27 and 12 to find the nakshatra and sign whose "
            "Saturn transit hurts the matter (see get_pinda_nakshatra_rasi)."),
    },
    "longevity": {
        "title": "Longevity (Ayurdaya) from Ashtakavarga - status in this server",
        "body": (
            "BPHS has a chapter assigning spans of life to signs by their rekha counts (0 rekhas through 8 rekhas, growing from days to years) summed over "
            "all tables and halved, followed by reductions (single-sign, enemy-sign, etc.). The English translations print these figures inconsistently "
            "(units and several values are corrupted), and responsible modern practitioners do not use Ashtakavarga to predict lifespan. This server therefore "
            "does NOT compute a lifespan number. It does provide every ingredient the chapter uses (BAV, shodhita tables, pindas) and the derived sensitive "
            "nakshatra/sign from get_pinda_nakshatra_rasi. Nothing here is a statement about how long anyone will live."),
    },
    "dasha_integration": {
        "title": "Combining with dashas",
        "body": (
            "Read order: natal promise, running dasha, transit, bindus for smoothness. A dasha lord with 5+ bindus in its own BAV where it stands, ruling houses "
            "with high SAV and with its own bindus there, is expected to deliver; a thinly supported lord needs effort. The antardasha lord can also be judged by "
            "the bindus of its sign in the mahadasha lord's BAV. get_dasha_ashtakavarga applies this to the running Vimshottari periods."),
    },
    "muhurta": {
        "title": "Muhurta (auspicious timing) with Ashtakavarga",
        "body": (
            "BPHS holds the Ashtakavarga status of a sign to be paramount when choosing times: if the sign is auspicious in the Samudaya chart the transit "
            "need not be checked. In practice: prefer the Sun's solar month, Jupiter's sign, the Moon's day and the rising sign to fall in signs with more than 30 "
            "SAV and avoid those below 25. get_muhurta_support, get_muhurta_windows, get_sun_month_ratings and get_moon_day_ratings automate this for a given chart."),
    },
    "varga_ashtakavarga": {
        "title": "Ashtakavarga in divisional charts",
        "body": (
            "The same tables can be applied to a divisional chart (D9, D10, ...) by using that chart's signs for the eight contributors. Classical emphasis is on "
            "the Rasi chart; modern practitioners use D9 and D10 for marriage/career refinements. In this server set options.divisional_chart_factor (birth data) "
            "or type in the divisional chart's signs with `placements`. Transits are always read on the Rasi zodiac."),
    },
    "variants": {
        "title": "Documented textual variants",
        "body": (
            "1) Moon table: the standard (Raman/Santhanam) gives the Moon a bindu 9th from Mars and 12th from Jupiter; PVR/JHora's default gives it 9th from the "
            "Moon and 2nd from Jupiter (both 49 bindus). 2) Virgo Rasimana multiplier 5 vs 6. 3) Whether the Lagna and the nodes count as occupants in Ekadhipatya. "
            "4) Some authors also build a Lagna table (49 bindus), not part of the standard 337. 5) Rekha/bindu vocabulary reversal. "
            "Use compare_variants on a chart to see how much (usually little) the choice changes."),
    },
    "limitations": {
        "title": "Limits and good practice",
        "body": (
            "Ashtakavarga measures support, not destiny: it must be read with the natal chart, dashas and transits. Birth-time accuracy matters (the Lagna "
            "contributes to every table and changes houses). A low SAV in a house that is normally low (7th, 12th) is not a warning. Rules from different "
            "traditions are not additive; prefer the classical rules and state which source a statement rests on. The outputs of this server are computational "
            "aids for study and consultation, not medical, legal or financial predictions."),
    },
    "gochara_connection": {
        "title": "Classical gochara and Ashtakavarga are the same table",
        "body": (
            "The classical gochara rule (Phaladeepika and BPHS) lists the houses from the natal Moon in which each planet's transit is favourable: Sun 3,6,10,11; "
            "Moon 1,3,6,7,10,11; Mars 3,6,11; Mercury 2,4,6,8,10,11; Jupiter 2,5,7,9,11; Venus 1,2,3,4,5,8,9,11,12; Saturn 3,6,11. These are exactly the houses "
            "that the Moon contributes in each planet's Ashtakavarga (the 'Moon row' of the tables), and the Lagna's row gives the same rule counted from the Lagna. "
            "Ashtakavarga therefore generalises gochara: instead of one reference point (the Moon), it polls all eight, so a transit that is classically "
            "unfavourable from the Moon can still carry 5+ bindus (supported by the other seven) and vice versa. get_transit_ashtakavarga shows both views side by side."),
    },
    "event_timing": {
        "title": "Timing events with Ashtakavarga-filtered transits",
        "body": (
            "Common modern practice: pick the natal significators of the topic (marriage: 7th, 2nd, 11th, Venus, Jupiter; career: 10th, 6th, 11th, Sun, Saturn; "
            "children: 5th, Jupiter; ...), then look for Jupiter and Saturn transiting over or aspecting those signs while their own bindus in the transit sign "
            "are 4-5 or more and the sign's SAV is healthy. Jupiter and Saturn influencing the same significator at the same time is the popular 'double transit'. "
            "get_event_timing automates this and lists the reasons for every window. It must be combined with the natal promise (get_bhava_report) and the running "
            "dasha (get_dasha_ashtakavarga): transit without dasha support, or against a weak natal promise, is only an indication."),
    },
    "special_points": {
        "title": "Sarvashtakavarga of arudhas and Karakamsa",
        "body": (
            "Jaimini-oriented astrologers read the SAV of the Arudha Lagna (status/image), the Upapada Lagna (arudha of the 12th: marriage), A7, A10, A11 and "
            "the Karakamsa (Navamsa sign of the Atmakaraka) to judge how strongly those matters are supported. This is not part of BPHS's Ashtakavarga chapters; "
            "treat it as a modern convention and compare each value with the usual SAV level of the house the point falls in (get_special_points_sav)."),
    },
    "compatibility": {
        "title": "Ashtakavarga and compatibility (status)",
        "body": (
            "Some modern books compare partners' bindu counts in the 7th house or overlay the two SAV charts. There is no classical method for this in BPHS, so this "
            "server deliberately offers no compatibility score; use the Upapada/7th-house tools on each chart and the classical matching systems instead."),
    },
    "ashtakavarga_dasha_status": {
        "title": "Ashtakavarga Dasa - status in this server",
        "body": (
            "BPHS lists 'Ashtakavarga Dasa' among the many dasa systems Parashara names (it is no. 29 in Santhanam's list and no. 40 in Harihara Majumdar's), but "
            "the same chapters state a clear preference for Vimshottari, and no reliably transmitted calculation rule for an Ashtakavarga dasa exists in the accessible "
            "translations. Software that offers one (period lengths weighted by BAV totals, by SAV per sign, or by Sodhya Pinda) labels these as optional variants, "
            "not classical rules. This server therefore does not compute an Ashtakavarga dasa. What it does offer is the standard, well-attested combination: "
            "Vimshottari periods read through the lords' bindus, house SAV and Sodhya Pinda (get_dasha_ashtakavarga)."),
    },
    "workflow": {
        "title": "Suggested reading workflow",
        "body": (
            "1) get_bhinnashtakavarga and get_sarvashtakavarga (verify totals 337). 2) get_sav_analysis for house strength and BPHS rules. 3) get_planet_analysis "
            "and get_bhava_report for natal support. 4) get_dasha_ashtakavarga for the running periods. 5) get_transit_ashtakavarga for today, then "
            "get_planet_transit_timeline / get_strong_transit_windows for Saturn and Jupiter, with kakshya for finer timing. 6) get_sade_sati_ashtakavarga where "
            "relevant. 7) get_muhurta_support for event timing. 8) compare_variants if a conclusion looks borderline."),
    },
}

# =================================================================================================== glossary
GLOSSARY = {
    "Ashtakavarga": "Eight-fold division; the system of bindu scoring from the seven planets and the Lagna.",
    "Bhinnashtakavarga (BAV)": "A single planet's 12-sign table (0-8 per sign).",
    "Sarvashtakavarga (SAV)": "Sum of the seven BAV tables per sign; total 337. Also Samudaya Ashtakavarga.",
    "Prastarashtakavarga": "8 x 12 working chart showing each contributor's bindus for one planet.",
    "Bindu": "Modern term: a benefic point (1). In BPHS 'bindu' is the dot of an inauspicious place.",
    "Rekha": "Modern term: blank. In BPHS 'rekha' is the auspicious line (1).",
    "Karana": "BPHS term for a contributor place marked inauspicious (dot).",
    "Sthana": "BPHS term for a place marked auspicious (line).",
    "Shodhana": "Reduction. Trikona Shodhana and Ekadhipatya Shodhana are applied in that order.",
    "Trikona Shodhana": "Reduction across the four trines of signs.",
    "Ekadhipatya Shodhana": "Reduction between the two signs of a planet that owns two signs.",
    "Shodhita Ashtakavarga": "Ashtakavarga after both shodhanas (Sodhya).",
    "Rasi Pinda": "Sum of shodhita bindus x sign multiplier.",
    "Graha Pinda": "Sum of shodhita bindus in planet-occupied signs x planet multiplier.",
    "Sodhya Pinda / Yoga Pinda": "Rasi Pinda + Graha Pinda of a planet.",
    "Rasimana": "The 12 sign multipliers for Rasi Pinda.",
    "Grahamana": "The 7 planet multipliers for Graha Pinda.",
    "Kakshya": "One of eight 3°45' divisions of a sign, ruled by Saturn, Jupiter, Mars, Sun, Venus, Mercury, Moon, Lagna in that order.",
    "Gochara": "Transit of planets over the natal chart.",
    "Sade Sati": "Saturn's 7.5-year passage through the 12th, 1st and 2nd signs from the natal Moon.",
    "Ashtama Shani": "Saturn in the 8th sign from the natal Moon.",
    "Kantaka Shani": "Saturn in the 4th from the natal Moon (also Ardhashtama).",
    "Chandra bala": "Strength of the day by the Moon's sign relative to the natal Moon (and, with SAV, by the sign's support).",
    "Trikona (trine)": "Signs 1-5-9 from each other: fire, earth, air, water groups.",
    "Purushartha trikonas": "Dharma (1,5,9), Artha (2,6,10), Kama (3,7,11), Moksha (4,8,12) house groups.",
    "Upachaya": "Houses 3, 6, 10, 11 which improve with time and are favoured by the tables.",
    "Dusthana": "Houses 6, 8, 12.",
    "Yoga Pinda": "Synonym for Sodhya Pinda in BPHS commentary.",
    "Lagna": "The rising sign / ascendant, the eighth contributor.",
    "Muhurta": "Auspicious time selection.",
    "Varga": "Divisional chart (D9 etc.).",
    "Samvatsara": "The Jupiter year; in BPHS auspicious events are timed by the sign Jupiter occupies.",
    "Nakshatra remainder": "BPHS method: rekhas x Yoga Pinda mod 27 gives a nakshatra sensitive to Saturn's transit.",
}

# =================================================================================================== rules library
RULES: list[dict[str, str]] = [
    # structure
    {"id": "S1", "category": "structure", "rule": "Each planet's BAV total is fixed: Sun 48, Moon 49, Mars 39, Mercury 54, Jupiter 56, Venus 52, Saturn 39; SAV = 337.", "source": "BPHS contribution tables", "confidence": "classical"},
    {"id": "S2", "category": "structure", "rule": "Rahu and Ketu have no ashtakavarga.", "source": "BPHS", "confidence": "classical"},
    {"id": "S3", "category": "structure", "rule": "Contributions are counted by whole sign from each contributor's own sign (inclusive: the sign itself is the 1st).", "source": "BPHS", "confidence": "classical"},
    # SAV
    {"id": "V1", "category": "sav_signs", "rule": "A sign/house with more than 30 SAV gives favourable results, 25-30 medium, below 25 adverse.", "source": "BPHS Samudaya chapter", "confidence": "classical"},
    {"id": "V2", "category": "sav_signs", "rule": "More than 40 SAV in a sign: great increase of wealth, property, children and reputation (in its month/year).", "source": "BPHS Samudaya chapter", "confidence": "classical"},
    {"id": "V3", "category": "sav_signs", "rule": "The average sign scores 28.08; use 28 as the working dividing line.", "source": "arithmetic (337/12)", "confidence": "arithmetic"},
    {"id": "V4", "category": "sav_houses", "rule": "Prosperity: Lagna with the most rekhas of all houses and the 12th with fewer than the 11th.", "source": "BPHS Samudaya chapter", "confidence": "classical"},
    {"id": "V5", "category": "sav_houses", "rule": "Progressive ordering 11th > 10th > 1st > 12th indicates wealth and growth.", "source": "B.V. Raman / widely taught", "confidence": "modern-classical"},
    {"id": "V6", "category": "sav_houses", "rule": "For the dusthanas 6, 8, 12 fewer than 25 makes their troubles lighter; more than 25 strengthens the trouble.", "source": "commentary on BPHS Samudaya", "confidence": "commentary"},
    {"id": "V7", "category": "sav_houses", "rule": "Divide the houses into 1-4, 5-8, 9-12: the group with more SAV is the better period of life (youth/middle/later).", "source": "BPHS Samudaya chapter", "confidence": "classical"},
    {"id": "V8", "category": "sav_houses", "rule": "Compare each house with its usual level (11th ~31.3, 10th ~30.3, 6th ~30.3, 2nd ~27.3, 7th ~25.3, 12th ~25.3), not only with 28.", "source": "sample statistics, Jagannatha Hora article", "confidence": "empirical"},
    {"id": "V9", "category": "sav_houses", "rule": "Houses 1,4,5,7,9,10 together exceeding 2,3,6,8,11,12 is read as a prosperous chart.", "source": "popular thumb rule", "confidence": "thumb-rule"},
    {"id": "V10", "category": "sav_houses", "rule": "Compare the four purushartha trines (Dharma 1,5,9; Artha 2,6,10; Kama 3,7,11; Moksha 4,8,12): the highest shows where life's effort pays.", "source": "modern convention", "confidence": "modern"},
    # BAV placement
    {"id": "B1", "category": "bav_placement", "rule": "A planet's rekhas in the sign it occupies in its own BAV measure how well it delivers there: 5+ strong, 4 average, 3 or fewer weak.", "source": "BPHS effects chapter / standard practice", "confidence": "classical"},
    {"id": "B2", "category": "bav_placement", "rule": "Judge each planet's significations from its karaka house: Sun 9th, Moon 4th, Mars 3rd, Mercury 4th, Jupiter 5th, Venus 7th, Saturn 8th, counted from the planet.", "source": "BPHS effects chapter", "confidence": "classical"},
    {"id": "B3", "category": "bav_placement", "rule": "Number of children correlates with Jupiter's bindus in its 5th, unless that sign is Jupiter's debilitation or an enemy sign.", "source": "BPHS effects chapter", "confidence": "classical"},
    {"id": "B4", "category": "bav_placement", "rule": "Mars's benefic transit through signs with many Mars bindus gives land, spouse happiness and brothers' welfare; none gives distress to brothers.", "source": "BPHS effects chapter", "confidence": "classical"},
    {"id": "B5", "category": "bav_placement", "rule": "Venus transiting signs rich in Venus bindus gives wealth, land, marriage, from the direction of the 7th from Venus and its trines.", "source": "BPHS effects chapter", "confidence": "classical"},
    # transit
    {"id": "T1", "category": "transit", "rule": "A planet transiting a sign with many of its own bindus gives favourable effects; through a sign with few it gives unfavourable ones.", "source": "BPHS Ashtakavarga + effects chapters", "confidence": "classical"},
    {"id": "T2", "category": "transit", "rule": "Practical bands for the transiting planet's own bindus: 5-8 good, 4 average, 0-3 weak.", "source": "standard practice (e.g. JHora notes)", "confidence": "modern-classical"},
    {"id": "T3", "category": "transit", "rule": "Read the transit sign's SAV as background: low bindus in a high-SAV sign are cushioned, low in both is hardest.", "source": "standard practice", "confidence": "modern-classical"},
    {"id": "T4", "category": "transit", "rule": "Saturn (and Mars) have only 39 bindus to spread: on average only about 5 of the 12 signs carry 4+ bindus, so their transits are heavy in most signs and the signs with 5+ are noteworthy.", "source": "arithmetic of the tables", "confidence": "arithmetic"},
    {"id": "T5", "category": "transit", "rule": "Saturn's results are read from Saturn's own BAV in the transit sign; harm to a significator occurs when Saturn crosses the nakshatra/sign derived by rekhas x Yoga Pinda (mod 27 / mod 12) or its trines.", "source": "BPHS effects chapter", "confidence": "classical"},
    {"id": "T6", "category": "transit", "rule": "Consult the dasha first: favourable dasha softens a bad transit, unfavourable dasha deepens it.", "source": "BPHS effects chapter / standard practice", "confidence": "classical"},
    {"id": "T7", "category": "transit", "rule": "Sade Sati: judge the three Saturn BAV counts in the 12th, 1st and 2nd signs from the natal Moon; 5+ in a phase's sign makes that phase productive.", "source": "modern application of T1", "confidence": "modern"},
    {"id": "T8", "category": "transit", "rule": "If the sign Saturn transits has more than 30 SAV bindus its harm is negligible; with fewer than 25 the harm is at its greatest.", "source": "Raman's Ashtakavarga practice (widely quoted)", "confidence": "modern-classical"},
    {"id": "T9", "category": "transit", "rule": "Classical gochara favourable houses from the Moon equal the Moon's contribution houses in each planet's Ashtakavarga; the BAV count refines that rule with the other seven contributors.", "source": "identity of the tables (verified in this server)", "confidence": "arithmetic"},
    {"id": "T10", "category": "transit", "rule": "Event timing: Jupiter/Saturn transiting over or aspecting the topic's significator signs with 4-5+ own bindus; Jupiter and Saturn together on the same significator is the 'double transit'.", "source": "modern practice", "confidence": "modern"},
    {"id": "T11", "category": "transit", "rule": "Career context: the SAV of the 10th sign of 32+ is read as a supportive foundation; marriage context: Venus's and Jupiter's BAV in the transit sign take precedence.", "source": "modern practitioner guides", "confidence": "thumb-rule"},
    {"id": "A1", "category": "special_points", "rule": "Read the SAV of Arudha Lagna, Upapada (A12), A7, A10, A11 and the Karakamsa as the strength of those matters' public image.", "source": "Jaimini + Ashtakavarga convention", "confidence": "modern"},
    # kakshya
    {"id": "K1", "category": "kakshya", "rule": "Kakshya order within every sign: Saturn, Jupiter, Mars, Sun, Venus, Mercury, Moon, Lagna, each 3°45'.", "source": "classical", "confidence": "classical"},
    {"id": "K2", "category": "kakshya", "rule": "A planet transiting a kakshya whose lord gave it a bindu in that sign yields the sign's good results during that stretch; otherwise results are muted.", "source": "classical kakshya method", "confidence": "classical"},
    # shodhana / pinda
    {"id": "P1", "category": "shodhana", "rule": "Trikona Shodhana is applied before Ekadhipatya Shodhana.", "source": "BPHS", "confidence": "classical"},
    {"id": "P2", "category": "shodhana", "rule": "Trikona: any zero in the trine -> unchanged; all equal -> all zero; else subtract the least.", "source": "BPHS Trikona chapter", "confidence": "classical"},
    {"id": "P3", "category": "shodhana", "rule": "Ekadhipatya: not for Sun or Moon; not if either sign is 0; not if both signs are occupied; both empty: equal -> 0, unequal -> smaller; one occupied: empty > occupied -> equals occupied, else 0.", "source": "BPHS Ekadhipatya chapter (Sanskrit vv. 1-6)", "confidence": "classical"},
    {"id": "P4", "category": "pinda", "rule": "Sodhya Pinda = sum(shodhita x Rasimana) + sum(shodhita in planet-occupied sign x Grahamana).", "source": "BPHS Pinda chapter", "confidence": "classical"},
    {"id": "P5", "category": "pinda", "rule": "Rasimana: Ar 7, Ta 10, Ge 8, Cn 4, Le 10, Vi 5 (6 in PVR), Li 7, Sc 8, Sg 9, Cp 5, Aq 11, Pi 12. Grahamana: Su 5, Mo 5, Ma 8, Me 5, Ju 10, Ve 7, Sa 5.", "source": "BPHS Rasiman/Grahaman chakra", "confidence": "classical (Virgo disputed)"},
    # muhurta
    {"id": "M1", "category": "muhurta", "rule": "Prosperity, children and enjoyments come in the year, month and nakshatra of the sign that has more than 30 rekhas; more than 40 brings great increase of wealth, property, children and reputation.", "source": "BPHS Samudaya chapter, v. 29", "confidence": "classical"},
    {"id": "M2", "category": "muhurta", "rule": "Practical extension: read the year by Jupiter's sign, the month by the Sun's sign, the day by the Moon's sign (Chandra bala) and the rising sign for the hour, preferring signs above 30 and avoiding those below 25.", "source": "standard practice built on BPHS v. 29", "confidence": "modern-classical"},
    {"id": "M3", "category": "muhurta", "rule": "Check Ashtakavarga before any auspicious function such as marriage; if the sign is auspicious in the Samudaya its transit need not be checked, if not, check the transit effects. The Ashtakavarga status is paramount.", "source": "BPHS Samudaya chapter, vv. 30-31", "confidence": "classical"},
    # caveats
    {"id": "C1", "category": "caveat", "rule": "BPHS longevity figures are corrupt in translations; do not derive lifespan from Ashtakavarga.", "source": "this server's research notes", "confidence": "editorial"},
    {"id": "C2", "category": "caveat", "rule": "A low SAV in a naturally low house (7th, 12th) is ordinary, not an alarm.", "source": "sample statistics", "confidence": "empirical"},
    {"id": "C3", "category": "caveat", "rule": "Use an accurate birth time: the Lagna contributes to every table.", "source": "method", "confidence": "method"},
]

# =================================================================================================== interpretation text
PLANET_DOMAIN = {
    "Sun": "vitality, authority, status, government, father, health",
    "Moon": "mind, mood, public/popularity, mother, daily fortunes",
    "Mars": "energy, courage, property/land, siblings, conflict, surgery",
    "Mercury": "intellect, trade, communication, skills, friends, short travel",
    "Jupiter": "wealth, children, wisdom, teachers, dharma, expansion, advice",
    "Venus": "relationships, marriage, comforts, vehicles, arts, income through pleasure/luxury",
    "Saturn": "work and discipline, responsibilities, delays, longevity, hardship, structure",
}

BINDU_MEANING = {
    0: "No support at all: the planet's results in this sign are at their most obstructed; the matters of the house suffer.",
    1: "Nearly unsupported: severe effort, delays or loss in the matters concerned.",
    2: "Poor: results come with strain; difficult transit (especially Saturn, Mars).",
    3: "Weak to mixed: modest results, effort needed.",
    4: "Average: neither help nor hindrance; the dasha and other factors decide.",
    5: "Good: matters of the house tend to go well.",
    6: "Very good: strong results and easy progress.",
    7: "Excellent: all-round gains, ease in the matters signified.",
    8: "Exceptional: every contributor supports; the best a sign can offer.",
}

HOUSE_MATTERS = {
    1: "self, body, vitality, personality", 2: "wealth, speech, family, food", 3: "courage, siblings, effort, skills, short journeys",
    4: "home, mother, property, comforts, education", 5: "children, intellect, creativity, merit (purva punya)",
    6: "enemies, debts, disease, service, competition", 7: "spouse, partnerships, public dealings",
    8: "longevity, obstacles, research, inheritance, transformation", 9: "fortune, dharma, father, guru, long journeys",
    10: "career, status, action in the world", 11: "gains, income, networks, fulfilment of desires",
    12: "losses, expenses, foreign lands, moksha, sleep, isolation",
}


def interpret_bindus(planet: str, bindus: int, house: Optional[int] = None) -> dict[str, Any]:
    p = _pl(planet)
    if not 0 <= bindus <= 8:
        raise AshtakavargaError("bindus must be between 0 and 8")
    total = D.EXPECTED_TOTALS[p]
    out = {"planet": p, "bindus": bindus, "band": D.bindu_band(bindus), "meaning": BINDU_MEANING[bindus],
           "planet_domain": PLANET_DOMAIN[p], "average_bindus_per_sign": round(total / 12, 2),
           "relative_to_this_planet": ("above its own average" if bindus > total / 12 else "at/below its own average")}
    if p == "Saturn":
        out["saturn_note"] = "Saturn averages only 3.25 bindus per sign, so 3 is ordinary for Saturn; 5+ is a notably supported transit."
    if p == "Mars":
        out["mars_note"] = "Mars also averages 3.25; 5+ is notably good."
    if house is not None:
        if not 1 <= house <= 12:
            raise AshtakavargaError("house must be 1..12")
        out["house"] = house
        out["house_matters"] = HOUSE_MATTERS[house]
        out["reading"] = (f"{p} transiting the {house}th house ({HOUSE_MATTERS[house]}) with {bindus} bindus: {BINDU_MEANING[bindus].lower()}"
                          f" Its own themes ({PLANET_DOMAIN[p]}) colour how it shows.")
    return out


def interpret_sav(sav: int, house: Optional[int] = None) -> dict[str, Any]:
    if not 0 <= sav <= 56 * 0 + 7 * 8:
        raise AshtakavargaError("sav must be between 0 and 56")
    out = {"sav": sav, "band": D.sav_band(sav), "vs_average": round(sav - D.SAV_AVERAGE, 1)}
    out["meaning"] = ("exceptional support: the sign/house flourishes, especially in its month/year of transit" if sav > 40 else
                      "favourable: matters of the house tend to prosper" if sav > 30 else
                      "medium: ordinary results, depends on the lord, aspects and dasha" if sav >= 25 else
                      "adverse: the house needs strong support from its lord, aspects and dasha")
    if house is not None:
        if not 1 <= house <= 12:
            raise AshtakavargaError("house must be 1..12")
        out["house"] = house
        out["house_matters"] = HOUSE_MATTERS[house]
        if house in (6, 8, 12):
            out["dusthana_note"] = "For houses 6/8/12 a LOW score eases their troubles; a high score strengthens the house's own (difficult) matters."
        typical = {1: 29.3, 2: 27.3, 3: 29.3, 4: 29.3, 5: 26.3, 6: 30.3, 7: 25.3, 8: 26.3, 9: 26.3, 10: 30.3, 11: 31.3, 12: 25.3}[house]
        out["typical_level"] = typical
        out["vs_typical"] = sav - typical
    return out


def _pl(name: str) -> str:
    k = name.strip().lower()
    for p in D.PLANETS:
        if p.lower() == k or D.PLANET_SANSKRIT[p].lower() == k:
            return p
    raise AshtakavargaError(f"unknown planet '{name}'. Use: {', '.join(D.PLANETS)}")


# =================================================================================================== lookups
def list_topics() -> dict[str, Any]:
    return {"topics": [{"key": k, "title": v["title"]} for k, v in TOPICS.items()], "count": len(TOPICS)}


def get_topic(key: str) -> dict[str, Any]:
    k = key.strip().lower().replace(" ", "_").replace("-", "_")
    if k in TOPICS:
        return {"key": k, **TOPICS[k]}
    hits = [t for t, v in TOPICS.items() if k in t or k in v["title"].lower() or k in v["body"].lower()]
    if not hits:
        raise AshtakavargaError(f"unknown topic '{key}'. Available: {', '.join(TOPICS)}")
    return {"key": None, "matches": [{"key": t, "title": TOPICS[t]["title"]} for t in hits],
            "first_match": {"key": hits[0], **TOPICS[hits[0]]}}


def glossary(term: Optional[str] = None) -> dict[str, Any]:
    if not term:
        return {"glossary": GLOSSARY, "count": len(GLOSSARY)}
    t = term.strip().lower()
    hits = {k: v for k, v in GLOSSARY.items() if t in k.lower() or t in v.lower()}
    if not hits:
        raise AshtakavargaError(f"no glossary entry matches '{term}'")
    return {"matches": hits}


def rules(category: Optional[str] = None) -> dict[str, Any]:
    cats = sorted({r["category"] for r in RULES})
    if category is None or category.strip().lower() in ("", "all"):
        return {"categories": cats, "rules": RULES, "count": len(RULES)}
    c = category.strip().lower()
    sel = [r for r in RULES if r["category"] == c]
    if not sel:
        raise AshtakavargaError(f"unknown category '{category}'. Available: {', '.join(cats)}")
    return {"category": c, "rules": sel, "count": len(sel), "categories": cats}


def contribution_rules(planet: Optional[str] = None, moon_table: str = "standard") -> dict[str, Any]:
    tables = D.contrib_tables(moon_table)
    names = [_pl(planet)] if planet else D.PLANETS
    out = {}
    for p in names:
        row = tables[p]
        out[p] = {"houses_from_each_contributor": row, "bindus_given_by_each": {s: len(h) for s, h in row.items()},
                  "total_bindus": sum(len(h) for h in row.values()), "expected_total": D.EXPECTED_TOTALS[p]}
    res: dict[str, Any] = {"moon_table": moon_table, "tables": out}
    if not planet:
        res["sarvashtakavarga_total"] = sum(v["total_bindus"] for v in out.values())
        res["check"] = "all totals as expected" if all(v["total_bindus"] == v["expected_total"] for v in out.values()) and res["sarvashtakavarga_total"] == 337 else "MISMATCH"
        res["lagna_table_supplementary"] = D.LAGNA_CONTRIB
    return res


def constants() -> dict[str, Any]:
    return {
        "signs": [{"number": i + 1, "name": D.SIGNS[i], "abbr": D.SIGN_ABBR[i], "sanskrit": D.SIGN_SANSKRIT[i], "lord": D.SIGN_LORDS[i]} for i in range(12)],
        "trikona_groups": {D.TRIKONA_GROUP_NAMES[i]: [D.SIGNS[j] for j in g] for i, g in enumerate(D.TRIKONA_GROUPS)},
        "ekadhipatya_pairs": {p: [D.SIGNS[i], D.SIGNS[j]] for p, (i, j) in D.EKADHIPATYA_PAIRS.items()},
        "rasimana_multipliers": {k: dict(zip(D.SIGNS, v)) for k, v in D.RASIMANA.items()},
        "grahamana_multipliers": D.GRAHAMANA, "kakshya_lords_in_order": D.KAKSHYA_LORDS, "kakshya_size_degrees": D.KAKSHYA_SIZE,
        "expected_bav_totals": D.EXPECTED_TOTALS, "expected_sav_total": D.EXPECTED_SAV_TOTAL,
        "sav_thresholds": {"favourable_above": D.SAV_STRONG, "medium_from": D.SAV_MEDIUM_LOW, "average": round(D.SAV_AVERAGE, 2), "exceptional_above": 40},
        "karaka_house_from_planet": D.KARAKA_HOUSE, "karaka_matters": D.KARAKA_MATTERS, "purushartha_trikonas": D.PURUSHARTHA, "house_groups": D.HOUSE_KINDS,
        "vimshottari_years": D.VIM_YEARS,
    }


def variants_info() -> dict[str, Any]:
    return {
        "default": "standard (BPHS / Raman / Santhanam)",
        "variants": [
            {"name": "moon_table", "values": D.MOON_TABLE_VARIANTS, "affects": "Moon BAV, SAV, everything downstream", "disputed": True},
            {"name": "rasimana", "values": {"standard": "Virgo 5 (used here by default)", "virgo6": "Virgo 6 (PVR Narasimha Rao's printed table)"},
             "affects": "Rasi Pinda and Sodhya Pinda only", "disputed": True},
            {"name": "lagna_occupies", "values": {"False": "only the seven planets are occupants (BPHS wording)", "True": "lagna sign also counts (reproduces PVR's published example)"},
             "affects": "Ekadhipatya Shodhana, shodhita tables and pindas"},
            {"name": "nodes_occupy", "values": {"False": "Rahu/Ketu do not occupy (default)", "True": "Rahu/Ketu count as occupants"},
             "affects": "Ekadhipatya Shodhana (needs nodes in the chart)"},
            {"name": "tradition", "values": {"standard": "all defaults above", "pvr": "moon_table=pvr + lagna_occupies=True"},
             "note": "Verified: with tradition='pvr' the published PVR chart-7 SAV (27,24,25,26,34,35,31,28,26,26,34,21) and pindas (233,140,95,128,124,208,225) are reproduced exactly."},
        ],
    }


# =================================================================================================== self-checks & example
def verify_tables() -> dict[str, Any]:
    probs: list[str] = []
    for mt in ("standard", "pvr"):
        t = D.contrib_tables(mt)
        tot = 0
        for p in D.PLANETS:
            n = sum(len(h) for h in t[p].values())
            tot += n
            if n != D.EXPECTED_TOTALS[p]:
                probs.append(f"[{mt}] {p}: {n} != {D.EXPECTED_TOTALS[p]}")
            for s, h in t[p].items():
                if h != sorted(set(h)) or any(not 1 <= x <= 12 for x in h):
                    probs.append(f"[{mt}] {p}/{s}: invalid house list {h}")
        if tot != 337:
            probs.append(f"[{mt}] SAV table total {tot} != 337")
    lagna_total = sum(len(h) for h in D.LAGNA_CONTRIB.values())
    if lagna_total != 49:
        probs.append(f"lagna table totals {lagna_total}")
    if sum(D.RASIMANA["standard"]) != 96 or sum(D.RASIMANA["virgo6"]) != 97:
        probs.append("rasimana sums unexpected")
    return {"ok": not probs, "problems": probs, "checked": ["BAV totals 48/49/39/54/56/52/39 for both Moon variants", "SAV 337", "lagna table 49",
                                                            "house lists sorted/unique/1..12", "rasimana sums 96 (standard) / 97 (virgo6)"]}


EXAMPLE_CHART = {"Lagna": 7, "Sun": 9, "Moon": 0, "Mars": 8, "Mercury": 8, "Jupiter": 6, "Venus": 10, "Saturn": 0, "Rahu": 0, "Ketu": 6}


def worked_example(planet: str = "Sun", tradition: str = "standard") -> dict[str, Any]:
    p = _pl(planet)
    pvr = tradition == "pvr"
    opts = C.AVOptions(moon_table="pvr" if pvr else "standard", lagna_occupies=pvr)
    ch = EXAMPLE_CHART
    rep = C.full_report(ch, opts)
    tables = D.contrib_tables(opts.moon_table)
    steps = [
        "Step 1 - Chart: " + ", ".join(f"{b} in {D.SIGNS[ch[b]]}" for b in D.SOURCES + ["Rahu", "Ketu"]),
        f"Step 2 - For {p}, each contributor gives a bindu in these houses counted from itself: " +
        "; ".join(f"{s}: {tables[p][s]}" for s in D.SOURCES),
        f"Step 3 - Convert to signs (contributor's sign + house - 1) and mark 1 in the prastara; add columns for the BAV of {p}: {rep['bav'][p]} (total {sum(rep['bav'][p])}, expected {D.EXPECTED_TOTALS[p]}).",
        f"Step 4 - Add the seven BAVs sign by sign for the SAV: {rep['sav']} (total {sum(rep['sav'])}).",
        "Step 5 - Trikona Shodhana on " + p + ": " + "; ".join(f"{s['trine'].split(' ')[0]} {s['before']}->{s['after']}" for s in rep['shodhana']['trikona_steps'][p]),
        "Step 6 - Ekadhipatya Shodhana: " + "; ".join(f"{s['lord']} {s['before']}->{s['after']} ({s['rule']})" for s in rep['shodhana']['ekadhipatya_steps'][p]),
        f"Step 7 - Shodhita {p} BAV: {rep['shodhana']['ekadhipatya'][p]}",
        f"Step 8 - Pindas of {p}: Rasi {rep['pinda'][p]['rasi_pinda']}, Graha {rep['pinda'][p]['graha_pinda']}, Sodhya {rep['pinda'][p]['sodhya_pinda']}.",
    ]
    return {"example_chart": {b: D.SIGNS[i] for b, i in ch.items()}, "tradition": tradition, "planet": p, "steps": steps,
            "prastara": {s: rep["prastara"][p][s] for s in D.SOURCES}, "bav": rep["bav"], "sav": rep["sav"],
            "shodhita": rep["shodhana"]["ekadhipatya"], "sodhya_pindas": {q: rep["pinda"][q]["sodhya_pinda"] for q in D.PLANETS},
            "provenance": ("This is Chart 7 of PVR Narasimha Rao's Ashtakavarga exercises. With tradition='pvr' the SAV and Rasi/Graha/Sodhya pindas "
                           "match the published results exactly; with the standard tradition the Moon table (and hence SAV in 4 signs) differs by design.")}
