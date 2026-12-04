"""Static methodology reference returned by the `arudha_guide` tool (no birth data needed)."""

GUIDE = {
    "overview": "Arudha (pada) = the image of a house, reflected through its lord (Jaimini Upadesa Sutras 1.1; BPHS ch. 29). "
                "Arudha Lagna (AL, A1) is the image of the self; Upapada (UL, A12) is the image of the 12th and is read for marriage.",
    "core_method": [
        "1. Take the house (sign) and find its lord.",
        "2. Count the signs from the house to the lord (both inclusive).",
        "3. Count the same number again from the lord. The sign reached is the pada.",
        "4. Exceptions: a pada can never be the house itself or its 7th. Raw result = house -> take the 10th from it; "
        "raw result = 7th from the house -> take the 10th from that (the 4th from the house).",
        "Equivalent table (lord in house k from the house -> pada house from the house): 1:10, 2:3, 3:5, 4:4, 5:9, 6:11, 7:10, 8:3, 9:5, 10:4, 11:9, 12:11.",
        "So AL can only be the 3rd, 4th, 5th, 9th, 10th or 11th from the lagna, and UL only the 2nd, 3rd, 4th, 8th, 9th or 10th.",
    ],
    "padas": {
        "A1": "Arudha Lagna / Pada Lagna", "A2": "Dhana Pada", "A3": "Vikrama (Bhratri) Pada", "A4": "Matri Pada", "A5": "Mantra (Putra) Pada",
        "A6": "Shatru Pada", "A7": "Dara Pada", "A8": "Mrityu / Randhra Pada", "A9": "Bhagya (Pitri) Pada", "A10": "Rajya Pada",
        "A11": "Labha Pada", "A12": "Upapada Lagna (UL)",
    },
    "lordship_of_scorpio_and_aquarius": {
        "jaimini (default)": "Scorpio = stronger of Mars/Ketu, Aquarius = stronger of Saturn/Rahu (Jaimini, Rath, K.N. Rao, PVR).",
        "classical": "Mars and Saturn only.",
        "rules_in_order": [
            "If one co-lord sits in the sign itself and the other does not, the one outside is the lord.",
            "The one joined by more planets.",
            "The one with more of Mercury, Jupiter and its dispositor conjoining or aspecting (rashi drishti).",
            "The exalted one.",
            "The one in the stronger sign type (dual > fixed > movable).",
            "The one more advanced in its sign (Rahu/Ketu: 30 minus degrees).",
        ],
        "tools": "Every pada result reports `sensitivity` against the classical lordship and against no-exception counting.",
    },
    "graha_arudhas": "From the planet count to the sign it owns (the stronger sign when it owns two: BPHS 29.6-7), then the same distance again; "
                     "same 1st/7th exceptions. Rahu uses Aquarius and Ketu Scorpio, so their padas always share a sign.",
    "rashi_drishti": "Movable signs aspect the fixed signs except the adjacent one; fixed aspect movable except the adjacent one; dual aspect the other dual signs.",
    "argala": "Planets in the 2nd, 4th, 11th (and 5th) from a reference cause argala; planets in the 12th, 10th, 3rd (and 9th) obstruct. "
              "Malefics in the 3rd also cause argala. The causing house must hold more planets than the obstructing one. "
              "Counting is reversed for a sign occupied by Ketu (Jaimini 1.1.10). Options exist for the contested points.",
    "upapada": "UL = A12. Read: the UL sign and lord, the 2nd from UL (continuity), the 8th from UL (longevity; 7th from the 2nd, used for a second marriage in Rath's school), "
               "A7 (Dara Pada) and the Darakaraka.",
    "chara_karakas": "Planets ranked by degrees advanced in their sign: AK, AmK, BK, MK, (PiK), PK, GK, DK. 7 or 8 karaka scheme. Karakamsa = AK's navamsa sign.",
    "pada_longitudes": "PVR Narasimha Rao's degree-refined pada (A = 2 x lord longitude - house cusp longitude) is available as an informational extra; the classical answer is the sign-based pada.",
    "divisional_charts": "Arudhas can be computed in any supported Parashara varga (D2, 3, 4, 7, 9, 10, 12, 16, 20, 24, 27, 30, 40, 45, 60).",
    "special_lagnas": "Bhava, Hora, Ghati (from Sun at sunrise), Sri, Indu and Varnada lagna; any can be used as the `base` of a pada set.",
    "timing_support": "get_arudha_transits relates transiting grahas to AL/UL/A7/A10 (conjunction, rashi drishti, Jupiter+Saturn together); "
                      "analyze_dasha_vs_arudha relates any dasha sign or lord (from the Dasha MCP) to AL/UL/A7.",
    "birth_time_check": "get_birth_time_sensitivity scans minutes around the birth time and reports when lagna, AL, A7, UL or any pada would change.",
    "dashas": "Narayana Dasa (Rath/PVR: seed = stronger of lagna and 7th; movable sign by sign, fixed every 6th, dual in trines; direction by the 9th from the seed; "
              "Saturn/Ketu exceptions; length = count to lord minus 1, exalted +1, debilitated -1; second cycle = 12 minus first; antardasa seed = stronger of dasa sign and its 7th) "
              "and K.N. Rao's Chara Dasa, each read against Lagna/AL/UL/A7. Other dashas (Vimshottari, Sthira, Mandooka ...) belong to the separate Dasha MCP; feed their signs/lords to analyze_dasha_vs_arudha.",
    "yogas": "get_arudha_yogas lists classical AL conditions (JS 1.3: 11th from AL and means of income, Moon/Jupiter/Venus in the 2nd and 5th from AL, benefics in the 9th, AL-A7 raja yoga, Kemadruma from lagna/AL, argala on AL/lagna/7th, equal-planet pairs) with holds true/false.",
    "ashtakavarga": "Standard BPHS Bhinna/Sarva tables; bindus in lagna, each pada and the houses from AL. shodhana=true adds trikona and ekadhipatya reductions and the rasi/graha/sodhya pindas.",
    "upapada_conditions": "get_upapada also reports BPHS ch. 30 combinations in the 2nd from UL (Saturn+Rahu, Venus+Ketu, Mercury+Rahu, Jupiter+Rahu, Mercury+Mars), Rahu/Ketu in the 2nd from the lord of the 7th from UL, and Ketu linked to UL or its lord (Rath's observation).",
    "sutras": "Yogas follow Jaimini 1.3 and the Upapada 1.4 and Karakamsa 1.2 rules (Suryanarain Rao translation numbering, Rath school where noted); health, bodily-defect and wife-defect sutras are not mechanised. The 1st/7th exception is Rath's reading; the Rao translation of 1.1.30-31 omits it (use_exceptions=false).",
    "not_included": "Predictions are not generated: outputs are chart facts and attributed classical conditions. Not covered: Jaimini rashi-bala tables, Sthira/Mandooka/Vimshottari dashas.",
    "tools": {
        "calculate_arudhas_from_signs": "No birth time needed: give lagna and planet signs.",
        "get_chart": "Sidereal positions, nakshatras, dignities, karakas, houses.",
        "get_arudha_lagna": "AL with full working, alternatives and warnings.",
        "get_bhava_padas": "A1-A12 from lagna (or any base: planet, Karakamsa, special lagna, sign), optional pada longitudes.",
        "get_graha_arudhas": "Planet padas.",
        "get_upapada": "Upapada study.",
        "get_arudha_relationships": "Pada-to-pada relations, houses from AL/UL, AL-based classical facts.",
        "get_argala": "Argala/virodhargala on AL, UL, lagna, any pada, planet or sign.",
        "get_rashi_drishti": "Jaimini sign aspects on/from any reference.",
        "get_chara_karakas": "Karakas, Karakamsa and its surroundings.",
        "get_arudha_vargas": "AL/A7/UL (or all padas) in several divisional charts.",
        "get_special_lagnas": "Bhava, Hora, Ghati, Sri, Indu, Varnada lagna.",
        "get_arudha_transits": "Transits against AL/UL/A7/A10/lagna.",
        "analyze_dasha_vs_arudha": "Dasha signs/lords against AL/UL/A7.",
        "get_birth_time_sensitivity": "Birth-time stability of the padas.",
        "get_arudha_yogas": "Classical AL conditions and a benefic/malefic influence screen of the padas.",
        "get_narayana_dasha": "Narayana Dasa with dates, paka rasi, bhoga arudha and links to AL/UL/A7.",
        "get_chara_dasha": "K.N. Rao Chara Dasa with dates and links to AL/UL/A7.",
        "get_arudha_ashtakavarga": "Bhinna/Sarva bindus at lagna, padas and houses from AL.",
        "get_arudha_report": "Everything above in one call.",
    },
    "sources": [
        "Jaimini Upadesa Sutras 1.1 (padas, rashi drishti, argala) and 1.3 (raja yoga and income from AL), with Sanjay Rath's commentary",
        "Brihat Parashara Hora Shastra ch. 29 (padas), 30 (upapada), 31 (argala)",
        "P.V.R. Narasimha Rao, Vedic Astrology: An Integrated Approach (stronger co-lord rules, padamsa)",
        "K.N. Rao and P.S. Sastri on Jaimini astrology (Scorpio/Aquarius lordship)",
    ],
    "schools_differ_on": [
        "Applying the 1st/7th exception (K.N. Rao is quoted as ignoring it; option use_exceptions=false).",
        "Rahu/Ketu as co-lords of Aquarius/Scorpio (option lordship).",
        "Secondary argala from the 5th/8th and the treatment of Ketu (argala options).",
        "Mean versus true node and the ayanamsa (options node_type, ayanamsa).",
    ],
}
