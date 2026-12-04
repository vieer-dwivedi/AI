"""Human-readable rule text, glossary and references for the knowledge tools."""

from __future__ import annotations

import varga_tables as T

CALC_RULES = {
    1: "Whole 30° sign. The sign itself.",
    2: ("Each sign splits into two 15° horas. Odd signs: 0-15° Sun's hora (Leo), 15-30° Moon's hora (Cancer). Even signs reversed: 0-15° Moon (Cancer), "
        "15-30° Sun (Leo). So a D2 chart only ever has Leo and Cancer. (BPHS 6.5-6)"),
    3: "Three 10° parts: 1st part = the sign itself, 2nd = 5th sign from it, 3rd = 9th sign from it. (BPHS 6.7-8)",
    4: "Four 7°30' parts: signs 1st, 4th, 7th, 10th from the natal sign (the kendras). (BPHS 6.9)",
    5: ("Five 6° parts. Odd signs map to Aries, Aquarius, Sagittarius, Gemini, Libra; even signs to Taurus, Virgo, Pisces, Capricorn, Scorpio "
        "(the signs of Mars, Saturn, Jupiter, Mercury, Venus). Later-text varga, not in BPHS's 16."),
    6: "Six 5° parts. Odd signs count from Aries, even signs from Libra (Jagannatha Hora / P.V.R. Narasimha Rao rule). Later-text varga.",
    7: ("Seven parts of 4°17'08.57\". Odd signs count from the sign itself, even signs from the 7th sign from it. (BPHS 6.10-11)"),
    8: "Eight 3°45' parts. Movable signs count from Aries, fixed from Sagittarius, dual from Leo (Jagannatha Hora). Later-text varga.",
    9: ("Nine 3°20' parts. Movable signs count from the sign itself, fixed from the 9th, dual from the 5th (equivalently: fire from Aries, earth from "
        "Capricorn, air from Libra, water from Cancer). (BPHS 6.12)"),
    10: "Ten 3° parts. Odd signs count from the sign itself, even signs from the 9th sign from it. (BPHS 6.13-14)",
    11: ("Eleven parts of 2°43'38.18\". Rath/Jagannatha Hora rule: count the natal sign's distance from Aries, go that many signs backwards from Aries, "
         "and run the eleven parts forward from there. Later-text varga; schools differ."),
    12: "Twelve 2°30' parts counted from the natal sign itself. (BPHS 6.15)",
    16: "Sixteen 1°52'30\" parts. Movable signs count from Aries, fixed from Leo, dual from Sagittarius. (BPHS 6.16)",
    20: "Twenty 1°30' parts. Movable signs count from Aries, fixed from Sagittarius, dual from Leo. (BPHS 6.17-21)",
    24: "Twenty-four 1°15' parts. Odd signs count from Leo, even signs from Cancer. (BPHS 6.22-23)",
    27: ("Twenty-seven 1°06'40\" parts (one per nakshatra). Fire signs count from Aries, earth from Cancer, air from Libra, water from Capricorn "
         "(i.e. from the movable signs). (BPHS 6.24-26)"),
    30: ("Unequal 5 parts. Odd signs: Mars 0-5° (Aries), Saturn 5-10° (Aquarius), Jupiter 10-18° (Sagittarius), Mercury 18-25° (Gemini), Venus 25-30° "
         "(Libra). Even signs reversed: Venus 0-5° (Taurus), Mercury 5-12° (Virgo), Jupiter 12-20° (Pisces), Saturn 20-25° (Capricorn), Mars 25-30° "
         "(Scorpio). (BPHS 6.27-28)"),
    40: "Forty 0°45' parts. Odd signs count from Aries, even signs from Libra. (BPHS 6.29-30)",
    45: "Forty-five 0°40' parts. Movable signs count from Aries, fixed from Leo, dual from Sagittarius. (BPHS 6.31-32)",
    81: "Nava-Navamsa: apply the Navamsa rule twice (the Navamsa position of the Navamsa position). Mathematically equals the absolute 81st harmonic. Jagannatha Hora.",
    108: "Ashtottaramsa: the Dwadasamsa rule applied to the Navamsa position (D12 of D9), Jagannatha Hora's traditional-Parasara method.",
    144: "Dwadas-Dwadasamsa: the Dwadasamsa rule applied twice (D12 of D12). Jagannatha Hora.",
    150: "Nadiamsa (uniform): 150 parts of 12 arc-minutes counted forward from the sign itself (Jagannatha Hora / PVR). The classical unequal Chandra-Kala-Nadi table is not implemented.",
    60: ("Sixty 0°30' parts. Ignore the sign; take the degrees, multiply by 2, and count that many signs from the natal sign itself (so the first "
         "part is the natal sign). Each part has a name; names run forward in odd signs and reverse in even signs. (BPHS 6.33-41)"),
}

READING_TIPS = {
    1: "Foundation chart. Every other varga is judged relative to what D1 promises.",
    2: "Check whether wealth planets (2nd/11th lords, Jupiter, Venus) fall in the Sun's or Moon's hora favourable to them (hora_analysis).",
    3: "Read the 3rd house, its lord and Mars (karaka of siblings/courage) here; BPHS ties the Drekkana to happiness through co-born.",
    4: "Read the 4th house and lord with the Moon and Mars for property and general fortune.",
    5: "Read the 5th house/lord and the Sun for authority and fame.",
    6: "Read the 6th house/lord and Mars/Saturn for disease, debts and enemies.",
    7: "Read the 5th house/lord and Jupiter (putrakaraka) for children.",
    8: "Read the 8th house/lord and Saturn for sudden events and obstacles.",
    9: "Read the 7th house/lord and Venus (Jupiter for women) for spouse; read planets' dignity here to judge their real strength; check vargottama.",
    10: "Read the 10th house/lord, Sun, Saturn and Mercury for career and status.",
    11: "Read the 11th house/lord for gains from effort.",
    12: "Read the 4th/9th and Moon/Sun (mother/father) for parents and heritage.",
    16: "Read the 4th house/lord and Venus for vehicles and comforts; BPHS says a bhava whose lord is in a benefic Shodashamsa flourishes.",
    20: "Read the 5th/9th/12th houses and Jupiter/Ketu for upasana and spiritual inclination; the Vimshamsa deities show the form of worship.",
    24: "Read the 4th/5th houses/lords, Jupiter and Mercury for education and learning.",
    27: "Read the Lagna and its lord and Mars for innate strength; planets in good D27 signs give stamina and resilience.",
    30: "Read the Trimshamsa lord and its nature for evils. Mars/Saturn Trimsamsas indicate harsher results (accidents, sufferings), Jupiter/Venus/Mercury milder. Sun reads like Mars, Moon like Venus.",
    40: "Read for overall auspicious/inauspicious effects, traditionally maternal-line legacy.",
    45: "Read for character, conduct and paternal-line legacy.",
    81: "Research chart: compare each graha's D81 sign with its D9 sign to judge how firmly the Navamsa promise is held.",
    108: "Research chart used for spiritual inclination; needs a birth time accurate to a few seconds.",
    144: "Research chart; needs a birth time accurate to a few seconds.",
    150: "Research chart; extremely sensitive to birth time (parts are 12 arc-minutes).",
    60: "Read the Shashtiamsa name and nature of every planet and house lord; a benefic Shashtiamsa supports good results, a malefic one spoils them even for strong planets.",
}

GLOSSARY = {
    "varga": "Division of a sign (Sanskrit: class/group). A divisional chart (Dn) divides each 30° sign into n parts and re-assigns each part to a sign.",
    "shodashavarga": "The sixteen-fold division: D1, D2, D3, D4, D7, D9, D10, D12, D16, D20, D24, D27, D30, D40, D45, D60 (BPHS ch.6).",
    "shadvarga": "Six-fold: D1, D2, D3, D9, D12, D30.",
    "saptavarga": "Seven-fold: Shadvarga plus D7.",
    "dashavarga": "Ten-fold: Saptavarga plus D10, D16, D60.",
    "vimshopaka bala": "'Twenty-point strength' (BPHS 7.9-27): a planet's score out of 20 from its dignity in the vargas of a scheme, weighted by varga importance.",
    "vargottama": "A planet in the same sign in D1 and D9 (extended: same sign in D1 and another varga). Classically a strong placement.",
    "swavarga": "Own varga: the planet is in its own/exalted/moolatrikona sign in the division. Scores the full 20 vishwas.",
    "varga vishwa": "Dignity points: own 20, adhimitra (Pramudita) 18, mitra (Shanta) 15, sama (Swastha) 10, shatru (Duhkhita) 7, adhishatru (Khala) 5.",
    "panchadha maitri": "Five-fold relationship: natural (naisargika) x temporary (tatkalika) friendship combine into adhimitra, mitra, sama, shatru, adhishatru.",
    "saptavargaja bala": "A Shadbala component: virupa points for a planet's dignity in D1, D2, D3, D7, D9, D12, D30 (moolatrikona 45 ... adhishatru 1.875).",
    "hora": "Half-sign (15°). Sun's hora vs Moon's hora (D2).",
    "drekkana": "Third of a sign (10°). D3.",
    "parivritti": "'Turning round' schemes (Jaimini school): the parts of consecutive signs run on continuously round the zodiac rather than restarting in each sign.",
    "somanatha": "Commentator on Jaimini (Kalpalatha): odd signs count forward from Aries, even signs backward from Pisces.",
    "kimshuka etc.": "Named states for the count of good vargas: Shadvarga/Saptavarga Kimshuka(2), Vyanjana(3), Chamara(4), Chatra(5), Kundala(6), Mukuta(7 in Saptavarga).",
}

SOURCES = [
    "Brihat Parashara Hora Shastra, ch.6 'The Sixteen Divisions of a Rasi' and ch.7 'Divisional Considerations' (Santhanam and G.C. Sharma translations; "
    "full English text at archive.org 'ParasharaHoraSastra').",
    "Jagannatha Hora / P.V.R. Narasimha Rao conventions for D5, D6, D8, D11 and the Parivritti options (jagannathahora.com; PyJHora).",
    "Jaimini Upadesa Sutras commentary (Somanatha's Kalpalatha, Parivrittitraya Drekkana) as summarised by G.V. Prabhakara Murthy and Iranganti Rangacharya.",
    "Shashtiamsa benefic/malefic classification: commentarial tradition (B.P. Lama table of BPHS ch.6; Venkatesa variants and PyJHora differences noted per entry).",
    "Swiss Ephemeris (pyswisseph) for planetary longitudes and Lagna.",
]

LIMITS = [
    "Sources differ on details (D60 benefic/malefic labels, D9 deity order for dual signs, D11 start rule, Parivritti variants). Defaults follow BPHS "
    "and Jagannatha Hora; alternates are available via the `method` argument where defined (see explain_varga / compare_varga_methods).",
    "Rahu/Ketu are shown in every varga but have no classical dignity score.",
    "Not implemented: Kalachakra Navamsa, Raman/Kashinatha hora (D2), the classical unequal Chandra-Kala-Nadi D150, other upagrahas (Kaala, Mrityu, "
    "Yama, Artha Praharaka), the BPHS 'good varga via kendra lord from Arudha' extension, and graha-yuddha/avastha exclusions. Only exaltation/"
    "moolatrikona/own signs and combustion are applied to good-varga counts.",
    "Gulika/Mandi need a birth time and place (sunrise/sunset); they are unavailable with manual_longitudes. Night births follow the BPHS "
    "rule (portions from the 5th weekday lord, sunset to next sunrise).",
    "D81, D108, D144 and D150 are research charts from Jagannatha Hora; D16 and finer need a birth time accurate to the minute (D108+: seconds).",
    "Results are calculations and classical rules, not predictions.",
]


def reference_for(n: int) -> dict:
    """Deity/name reference lists for one varga (Parashara)."""
    from varga_tables import (D3_DEITIES, D4_DEITIES, D7_DEITIES, D9_DEITY_BY_QUALITY, D10_DEITIES, D12_DEITIES, D16_DEITIES, D20_ODD, D20_EVEN,
                              D24_ODD, D27_DEITIES, D30_ODD, D30_EVEN, D40_DEITIES, D45_DEITIES, D60, SHASHTIAMSA_DISPUTED)
    if n == 2:
        return {"odd_signs": ["Surya (Sun hora): 0-15°", "Chandra (Moon hora): 15-30°"], "even_signs": ["Chandra: 0-15°", "Surya: 15-30°"]}
    if n == 3:
        return {"parts": D3_DEITIES}
    if n == 4:
        return {"parts": D4_DEITIES}
    if n == 7:
        return {"odd_signs": D7_DEITIES, "even_signs": list(reversed(D7_DEITIES))}
    if n == 9:
        return {"by_sign_quality": D9_DEITY_BY_QUALITY, "note": "G.C. Sharma translation of BPHS 6.12; some translations order the dual-sign cycle differently."}
    if n == 10:
        return {"odd_signs": D10_DEITIES, "even_signs": list(reversed(D10_DEITIES))}
    if n == 12:
        return {"cycle_repeated_3_times": D12_DEITIES}
    if n == 16:
        return {"odd_signs_repeated_4_times": D16_DEITIES, "even_signs_repeated_4_times": list(reversed(D16_DEITIES))}
    if n == 20:
        return {"odd_signs": D20_ODD, "even_signs": D20_EVEN}
    if n == 24:
        return {"odd_signs_cycle_twice": D24_ODD, "even_signs": "the same list reversed from Bhima, twice"}
    if n == 27:
        return {"odd_signs": D27_DEITIES, "even_signs": "reverse order"}
    if n == 30:
        return {"odd_signs": [{"planet": p, "degrees": d, "deity": g} for p, d, g in D30_ODD],
                "even_signs": [{"planet": p, "degrees": d, "deity": g} for p, d, g in D30_EVEN]}
    if n == 40:
        return {"cycle": D40_DEITIES}
    if n == 45:
        return {"by_sign_quality": D45_DEITIES, "each_repeated_15_times": True}
    if n == 60:
        return {"odd_signs_in_order": [{"number": i + 1, "name": nm, "nature": "benefic" if nt == "B" else "malefic"} for i, (nm, nt) in enumerate(D60)],
                "even_signs": "same list in reverse (part 1 = #60)", "benefic_count": sum(1 for _, nt in D60 if nt == "B"),
                "malefic_count": sum(1 for _, nt in D60 if nt == "M"), "disputed_entries": SHASHTIAMSA_DISPUTED}
    return {"note": "No presiding-deity list is given in BPHS for this division."}
