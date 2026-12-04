"""Methodology reference returned by the `nadiamsa_guide` tool: what is computed, which tradition says what, sources and known errata."""

from __future__ import annotations

GUIDE: dict = {
    "overview": (
        "Nadiamsa (D150, also Chandra-Kala-Amsa) is the 150th division of a sign - the finest classical varga, used in the South-Indian Nadi "
        "texts (Chandra Kala Nadi of Achyuta, Deva Keralam) and for birth-time rectification. Ardha-Nadiamsa (D300) halves each part. This server "
        "builds them beside the D60 (Shashtiamsa), the finest varga of BPHS, because both are used together for rectification and karma reading."),
    "divisions": {
        "uniform": "30 deg / 150 = 0.2 deg = 12 arc-minutes per nadiamsa (about 48 s of Lagna time on average). Used by Rayudu, Santhanam's presentation of "
                   "Chandra Kala Nadi, web calculators and most software charts.",
        "chandra_kala_non_uniform": (
            "Superimpose the boundaries of the sixteen Parashari vargas (D1,2,3,4,7,9,10,12,16,20,24,27,30,40,45,60): 285 divisions, of which 135 repeat, "
            "leaving exactly 150 distinct parts of 1'40\" to 30' ('Chandra' = Moon, 16 kalas = 16 vargas). Derived here exactly with fractions and "
            "verified: the result is the same whether Trimshamsa is taken as 30 equal degrees or as the Parashari unequal 5 parts. The nadis per degree "
            "number 3 (2 degrees), 4 (6), 5 (14), 6 (6), 7 (2), as printed in the KAS / C.S. Patel table."),
        "ardha": "D300: 0.1 deg (6') parts; the first half of a nadiamsa in counting order is Purva, the second Uttara.",
        "sub_parts": "Satyacharya's finer split (as reported): each nadi into Purva/Uttara halves (24 s each) and each half into four (6 s): returned as `eighth` 1-8.",
    },
    "numbering": {
        "movable": "Aries, Cancer, Libra, Capricorn: nadi 1 at the sign start ... 150 at its end (Vasudha first, Parameshwari last).",
        "fixed": "Taurus, Leo, Scorpio, Aquarius: counted from the end: nadi 1 is the last part, nadi 150 the first (number = 151 - position).",
        "dual": "Gemini, Virgo, Sagittarius, Pisces: number 76 at the sign start, 150 at the middle (15 deg), 1 just after it, 75 at the end.",
        "identity": "At the same degree the three signs of a triplet carry numbers n, 151-n and (n+74) mod 150 + 1.",
        "names": "The 150 names (Vasudha, Vaishnavi, Brahmi, Kalakota ... Parameshwari) repeat (Kala, Durbhaga, Sukhada, Shiva, Kokila, Sama, Preeta): "
                 "the NUMBER identifies a nadi. JHora also lists the C.G. Rajan naming; it is not reproduced here.",
    },
    "sign_charts": {
        "why_many": ("The Nadi texts give nadi names/numbers, not a rule for casting a D150 sign chart. Practitioners and software therefore use "
                     "different placement rules; each is offered by name and labelled by how well it is documented."),
        "methods": "see tool nadiamsa_traditions; default: rayudu, odd_even, self",
        "rayudu": "Only rule published with a method and a worked chart (Rayudu 2009). Reproduced exactly (12 placements + a 10-body chart).",
        "parivritti": ("cyclic / cyclic_even_reversed are PyJHora's Parivritti rules for other divisions, extended to D150 by formula; PyJHora is not "
                       "documented to use them for D150. Treat as experimental."),
        "unequal_sign_charts": "Applying a rule to the non-uniform parts (position index 1..150) is a derived option, not published.",
    },
    "d60_relation": (
        "D60 (BPHS 6.33-41): sign = natal sign + floor(degrees x 2); the 60 names run forward in odd signs and reversed in even signs; benefic/"
        "malefic nature from the commentarial table (a few disputed). Every D60 boundary is a nadiamsa boundary, so each 0.5 deg D60 part holds 1 to 7 "
        "whole non-uniform nadiamsas (tool get_d60_nadiamsa_map). The 'self' rule for D150 is the same count-from-the-sign principle as the D60."),
    "ardha_rulership": (
        "Nine grahas in weekday order (Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu) rule the 300 parts (Jaimini order). 300 = 33 x 9 + 3, "
        "so three grahas rule 34 parts: Sun, Moon, Mars in movable signs (counted from the start); Saturn, Rahu, Ketu in fixed signs (counted from the end); "
        "hence Mercury, Jupiter, Venus in dual signs (counted from the middle), giving each graha exactly 100 parts across a triplet. The source text gives "
        "the movable and fixed starts; the dual start is inferred from the 100-each rule. For fixed signs two orderings fit the wording, selectable "
        "as fixed_reading: forward_from_saturn (default) or reverse_from_ketu."),
    "d60_traditions": (
        "(1) BPHS/Santhanam: D60 sign = natal sign + floor(degrees x 2); names forward in odd signs, reversed in even signs. (2) 'Even signs reversed': in even signs "
        "the calculation as well as the deities are reversed, so the sign follows the deity's serial number (JHora option; reading of user descriptions). (3) Literal "
        "'remainder + 1' counted from Aries (not usual practice). The graha ruling a Shashtiamsa is the lord of its D60 sign (BPHS). Recensions differ: other lists "
        "name parts 5, 12-14, 16-19, 21-25 and 39 differently, and natures of #16 (Sarpa/Ahibhaga), #26 (Ardra) and #27 (Kalinasa) are given as benefic in some "
        "sources and malefic in the table used here; #36 Kantaka and #41 Kulanasa are disputed. These show as recension_notes. Jaimini practice reads the D60 through "
        "the Atmakaraka (tool get_karaka_nadiamsa). Verification status: Santhanam's wording (as quoted on Wikipedia 'Shashtyamsha') confirms the lord-of-the-D60-sign "
        "rule and the reversal of the NAME order in even signs, and states the sign as 'remainder + 1' without saying from where, which is why the from_aries reading is kept; "
        "the even_reversed SIGN rule rests on user descriptions of JHora and could not be confirmed against code or text. A DEV Community comparison also found two "
        "published name readings for one part among 16-18 (Sarpa/Ahibhaga region), consistent with the recension notes."),
    "special_lagnas": (
        "BPHS ch.4: Bhava Lagna = Sun at sunrise + elapsed ghatis/5 signs; Hora Lagna = + elapsed ghatis/2.5 signs; Ghati Lagna = + one sign per ghati and half a degree "
        "per vighati (0.25, 0.5 and 1.25 deg/min). Santhanam's example (Sun 132 deg at sunrise, birth 12 gh 30 vi) gives 207 deg and 282 deg for BL and HL and is a test. "
        "Chandra Kala Nadi's contents also treat Chandra Lagna, Hora and Ghatika Lagnas. The sunrise convention (upper limb with refraction by default) is selectable."),
    "deva_keralam_lookup": (
        "Deva Keralam (Chandra Kala Nadi, R. Santhanam, Ranjan Publications 2004, three volumes) lists Lagna-nadiamsa effects by ascendant class (movable / immovable / "
        "common, with separate rules for some signs) and nadiamsa name, with Purva and Uttara halves. get_nadiamsa_chart returns that key for the Lagna "
        "(deva_keralam_lookup_key). The translated text is copyrighted and is not reproduced."),
    "rectification": (
        "Lagna crosses a uniform nadiamsa in roughly 48 s (varies with sign and latitude; non-uniform ones can be only a few seconds). get_birth_time_sensitivity "
        "scans the real ascendant to give the exact seconds before and after the recorded time at which the rasi, D60, nadiamsa or D300 part changes, "
        "and estimates the same for the other bodies from their speeds. KAS/Nadi practice also reads the nadi at each bhava cusp (get_house_cusp_nadis)."),
    "what_is_not_included": (
        "No per-nadi predictive text: none could be verified against a primary source, and inventing it would be misleading. The tools return the nadi "
        "number, name, bounds and the D60/D300 context so the printed Nadi texts (Chandra Kala Nadi, C.S. Patel, Rayudu) can be consulted."),
    "errata_found_while_verifying": [
        "KAS table 1, part 34: '6°45'08\"' should read 6°45'00\" (Khavedamsa boundary); part 102: '20°37'20\"' should be 20°37'30\" (Shodashamsa); part 141: "
        "'28°17'30\"' should be 28°07'30\" (Shodashamsa). The other 147 entries agree with the exact computation to 3 arc-seconds.",
        "KAS and Rayudu number columns: fixed-sign column for Mangala (92) prints '9'; the series gives 59.",
        "Saptamsa boundaries in the sources are truncated to whole arc-seconds (e.g. 12°51'24\" for 12°51'25.7\").",
        "dekhopanchang D-150 page: its worked example (Sun 15°23'45\" Taurus) prints nadi 78 / Libra in the prose, but its own formula and calculator give "
        "nadi 77 / Scorpio; the formula is followed here.",
        "Some popular pages divide the zodiac into 2.4 deg 'nadi amsas' or use 15' parts for dual signs: not what Chandra Kala Nadi describes.",
    ],
    "sources": [
        "KAS Corner, 'Nadi Astrology - secret of Nadi Amsha' (tables of the 150 non-uniform parts and of names/numbers by modality; after C.S. Patel, Nadi Astrology): https://kascorner.com/nadi-astrology/",
        "P.V.R. Rayudu, 'Nadi Amsha Chart' (Saptarishis Astrology, 2009; table from Deva Keralam / Astrological Magazine): https://saptarishisshop.com/nadi-amsha-chart-pemmaraju-vr-rayudu/",
        "R. Santhanam, Deva Keralam (Chandra Kala Nadi), as described by its publisher; Wikipedia 'Nadi astrology' (285 divisions, 135 repeated, 150 distinct).",
        "Steve Hora, 'NadiAmsa' (Jagannatha Hora output, numbering by modality): https://stevehora.com/articles/nadiamsa/ ; Jagannatha Hora feature list (uniform and non-uniform CKN, custom D-N start options): https://www.vedicastrologer.org/jh/features.htm",
        "Sanjay Rath, 'Principles of Divisional Charts' (D150 Nadiamsa/Chandra-Kala Amsa, D300 Ardha-Nadiamsa): https://srath.com/jyotiṣa/principles-of-divisional-charts/",
        "'Ardha Nadiamsa' rulership note (after Jaimini, C.S. Patel p.34) as circulated on the Sri Jagannatha Jyotish list: https://www.indiadivine.org/content/topic/1485769-ardha-nadiamsa-graha/",
        "dekhopanchang.com D-150 page (odd/even rule, worked examples): https://dekhopanchang.com/en/learn/nadi-amsha",
        "arthainsight/brighu.code PR #262 (Parivritti rules as in PyJHora: cyclic, even reversed, alternate/Somanatha): https://github.com/arthainsight/brighu.code/pull/262",
        "Brihat Parashara Hora Shastra ch.6-7 (shodasha vargas, Shashtiamsa names and results), R. Santhanam translation.",
        "USA Panchawati, 'Nadi Astrology 4 - Tantra Nadi' (12' = 48 s; Satyacharya's Purva/Para halves): https://www.usapanchawati.org/post/2019/04/07/nadi-astrology-4-tantra-nadi",
    ],
    "tools": {
        "nadiamsa_traditions": "list every placement rule with its documentation status",
        "nadiamsa_of_point": "one longitude or sign+degrees, no birth data",
        "get_nadiamsa_chart": "full chart: Lagna, planets, nodes, all divisions, D150 sign charts",
        "get_d60_nadiamsa_chart": "D60 name/nature beside nadiamsa, D300 ruler, D60-vs-D150 agreement",
        "get_ardha_nadiamsa": "D300 with rulers and signs",
        "compare_nadiamsa_traditions": "all rules side by side for a point or a chart",
        "get_nadi_table": "the 150 rows of a sign (bounds, number, name)",
        "find_nadi": "where a nadi number/name lies in a sign",
        "get_d60_nadiamsa_map": "how the 60 D60 parts hold the 150 nadis",
        "get_house_cusp_nadis": "nadi at each bhava cusp",
        "get_birth_time_sensitivity": "seconds either side of birth time before the Lagna part changes",
        "get_d60_traditions": "D60 under BPHS / even-reversed / from-Aries, with D60 lords and recension notes",
        "get_karaka_nadiamsa": "Jaimini chara karakas (7/8) with nadi, D60, D300, D150",
        "get_special_lagna_nadiamsa": "Bhava, Hora, Ghati and Chandra lagna nadiamsa",
        "get_rectification_slots": "candidate birth-time slots (Lagna nadiamsa by clock time) around the recorded time",
        "compare_births": "twin differentiation",
    },
}
