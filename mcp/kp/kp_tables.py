"""Pure KP tables and arithmetic: no swisseph, no MCP, no I/O.

Everything here is deterministic and testable offline.

  * Zodiac division: sign -> star (nakshatra) -> sub -> sub-sub -> sookshma, all proportional to Vimshottari years.
  * The 249 numbered KP sub-divisions (243 subs, 6 of them split by a sign boundary), built from integer arc-seconds.
  * House-group (event) table: favourable and denial houses per matter (textbook KP convention; schools differ).

Planet names used in the API: Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Any, Optional

SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio",
         "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
SIGN_LORDS = ["Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars",
              "Jupiter", "Saturn", "Saturn", "Jupiter"]
PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
NAKSHATRAS = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya",
    "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati",
    "Vishakha", "Anuradha", "Jyeshtha", "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana",
    "Dhanishta", "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]
VIM_ORDER = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
VIM_YEARS = {"Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7, "Rahu": 18,
             "Jupiter": 16, "Saturn": 19, "Mercury": 17}
VIM_TOTAL = 120

# Day lord by Python weekday() (Monday = 0).
DAY_LORD_BY_WEEKDAY = ["Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Sun"]

NAK_ARC = 48000          # arc-seconds in one nakshatra (13d20m)
SIGN_ARC = 108000        # arc-seconds in one sign (30d)
FULL_ARC = 1296000       # arc-seconds in the circle

HOUSE_THEMES = {
    1: "self, body, personality, start of things",
    2: "family, speech, accumulated wealth, income",
    3: "siblings, courage, short journeys, communication, writing",
    4: "home, mother, vehicles, property, basic education, peace of mind",
    5: "children, intelligence, speculation, romance, creativity",
    6: "debts, disease, enemies, service, litigation, daily work",
    7: "spouse, partnerships, marriage, business partners, open enemies",
    8: "longevity, obstacles, sudden events, legacy, death, others' money",
    9: "fortune, father, long journeys, higher education, dharma",
    10: "profession, status, authority, karma, government",
    11: "gains, fulfilment of desires, friends, elder siblings, income",
    12: "loss, expenses, isolation, foreign lands, hospitalisation, moksha",
}


# --------------------------------------------------------------------------------------
# 243 subs (integer arc-seconds) and the 249 numbered divisions
# --------------------------------------------------------------------------------------
def _build_subs() -> list[tuple[int, int, int, str, str]]:
    """[(start_arc, end_arc, nakshatra_index, star_lord, sub_lord)] for all 243 subs."""
    out = []
    for n in range(27):
        star = VIM_ORDER[n % 9]
        i0 = VIM_ORDER.index(star)
        pos = n * NAK_ARC
        for k in range(9):
            sub = VIM_ORDER[(i0 + k) % 9]
            span = 400 * VIM_YEARS[sub]  # 48000 * years / 120
            out.append((pos, pos + span, n, star, sub))
            pos += span
    return out


SUBS = _build_subs()
_SUB_STARTS = [s[0] for s in SUBS]


def _build_numbered() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b, n, star, sub in SUBS:
        cuts = [a]
        k = a // SIGN_ARC + 1
        while k * SIGN_ARC < b:
            cuts.append(k * SIGN_ARC)
            k += 1
        cuts.append(b)
        for x, y in zip(cuts, cuts[1:]):
            sign = x // SIGN_ARC
            out.append({"start_arc": x, "end_arc": y, "sign_index": sign, "nakshatra_index": n,
                        "star_lord": star, "sub_lord": sub, "split_by_sign": len(cuts) > 2})
    for i, row in enumerate(out, start=1):
        row["number"] = i
    return out


NUMBERED = _build_numbered()
_NUM_STARTS = [r["start_arc"] for r in NUMBERED]


def dms(deg: float) -> str:
    """12.5 -> '12°30′00″' (rounded to the second)."""
    total = int(round(deg * 3600.0))
    d, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{d}°{m:02d}′{s:02d}″"


def arc_to_deg(arc: int) -> float:
    return arc / 3600.0


def division_row(number: int) -> dict[str, Any]:
    """Public row for KP number 1..249."""
    if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= 249:
        raise ValueError("KP horary number must be an integer from 1 to 249.")
    r = NUMBERED[number - 1]
    return {
        "number": number,
        "start": round(arc_to_deg(r["start_arc"]), 6), "end": round(arc_to_deg(r["end_arc"]), 6),
        "start_dms": dms(arc_to_deg(r["start_arc"])), "end_dms": dms(arc_to_deg(r["end_arc"])),
        "sign": SIGNS[r["sign_index"]], "sign_index": r["sign_index"], "sign_lord": SIGN_LORDS[r["sign_index"]],
        "nakshatra": NAKSHATRAS[r["nakshatra_index"]], "star_lord": r["star_lord"], "sub_lord": r["sub_lord"],
        "split_by_sign": r["split_by_sign"],
    }


def division_number(lon: float) -> int:
    """KP number (1..249) containing a sidereal longitude."""
    arc = int((lon % 360.0) * 3600.0)
    return bisect_right(_NUM_STARTS, min(arc, FULL_ARC - 1)) 


def kp_lords(lon: float) -> dict[str, Any]:
    """Sign / star / sub / sub-sub / sookshma lords of a sidereal longitude (degrees)."""
    lon = lon % 360.0
    arc = lon * 3600.0
    iarc = min(int(arc), FULL_ARC - 1)
    sign = iarc // SIGN_ARC
    idx = bisect_right(_SUB_STARTS, iarc) - 1
    start, end, nak, star, sub = SUBS[idx]
    # sub-sub and sookshma: same proportions, starting from the parent lord
    frac = (arc - start) / (end - start)
    frac = min(max(frac, 0.0), 1.0 - 1e-12)
    chain = []
    parent = sub
    for _ in range(2):
        i0 = VIM_ORDER.index(parent)
        acc = 0.0
        chosen = None
        for k in range(9):
            lord = VIM_ORDER[(i0 + k) % 9]
            w = VIM_YEARS[lord] / VIM_TOTAL
            if frac < acc + w or k == 8:
                chosen = lord
                frac = (frac - acc) / w
                frac = min(max(frac, 0.0), 1.0 - 1e-12)
                break
            acc += w
        chain.append(chosen)
        parent = chosen
    return {
        "longitude": round(lon, 6), "dms": dms(lon),
        "sign": SIGNS[sign], "sign_index": sign, "sign_lord": SIGN_LORDS[sign],
        "degree_in_sign": round(lon - sign * 30.0, 6),
        "nakshatra": NAKSHATRAS[nak], "nakshatra_index": nak + 1,
        "pada": int(((arc - nak * NAK_ARC) // (NAK_ARC / 4)) % 4) + 1,
        "star_lord": star, "sub_lord": sub, "sub_sub_lord": chain[0], "sookshma_lord": chain[1],
        "kp_number": division_number(lon),
    }


def sign_index_of(lon: float) -> int:
    return int((lon % 360.0) // 30.0)


def owned_signs(planet: str) -> list[str]:
    return [SIGNS[i] for i, lord in enumerate(SIGN_LORDS) if lord == planet]


def badhaka_house(lagna_sign_index: int) -> int:
    """Badhaka house: movable signs -> 11th, fixed -> 9th, dual -> 7th (classical rule used in KP texts)."""
    kind = lagna_sign_index % 3  # 0 movable, 1 fixed, 2 dual
    return (11, 9, 7)[kind]


# --------------------------------------------------------------------------------------
# Event / house-group table (textbook KP convention; sources and schools differ)
# --------------------------------------------------------------------------------------
def _e(label: str, cusp: int, fav: list[int], denial: list[int], note: str = "") -> dict[str, Any]:
    return {"label": label, "primary_cusp": cusp, "favourable": fav, "denial": denial, "note": note}


EVENTS: dict[str, dict[str, Any]] = {
    "marriage": _e("Marriage", 7, [2, 7, 11], [1, 6, 10], "12 also points to separation or a foreign spouse."),
    "engagement": _e("Marriage engagement", 7, [3, 9, 11], [1, 6, 10], "Reader 3/4 grouping for engagement."),
    "love_marriage": _e("Love marriage", 5, [5, 7, 11], [1, 6, 10], "Judge the 5th cusp sub lord, then the 7th."),
    "second_marriage": _e("Second marriage", 9, [7, 9, 11], [1, 6, 10], "9th is the 3rd from the 7th."),
    "divorce": _e("Separation or divorce", 7, [1, 6, 10], [2, 7, 11], "1, 6, 10 are the 12th from 2, 7, 11. Also read 12."),
    "child_birth": _e("Birth of a child", 5, [2, 5, 11], [1, 4, 10], "1, 4, 10 are the 12th from 2, 5, 11."),
    "pregnancy": _e("Pregnancy", 5, [2, 5, 11], [1, 4, 10]),
    "second_child": _e("Second child", 7, [2, 7, 11], [4, 10]),
    "third_child": _e("Third child", 9, [2, 9, 11], [4, 10]),
    "education": _e("Basic education", 4, [4, 9, 11], [3, 8, 12], "3 and 8 show completion / negation of studies."),
    "higher_education": _e("Higher education", 9, [4, 9, 11], [3, 8, 12], "9th primary; 4th for the study itself."),
    "service": _e("Service / employment", 10, [2, 6, 10, 11], [1, 5, 9], "1, 5, 9 are the 12th from 2, 6, 10."),
    "government_job": _e("Government job", 10, [2, 6, 10, 11], [1, 5, 9], "Check a strong Sun in the chain."),
    "business": _e("Own business", 10, [2, 7, 10, 11], [6], "Most texts: avoid 6 (service)."),
    "promotion": _e("Promotion / rise in career", 10, [2, 6, 10, 11], [5, 9, 12]),
    "change_of_job": _e("Change of job or profession", 10, [1, 5, 9], [],
                        "1, 5, 9 end the current job (12th from 2, 6, 10); a new job still needs 2, 6, 10, 11."),
    "gain_of_money": _e("Gain of money", 2, [2, 6, 11], [5, 8, 12]),
    "speculation": _e("Gain from speculation", 5, [2, 5, 6, 11], [8, 12]),
    "loan": _e("Obtaining a loan", 6, [2, 6, 11], [5, 12]),
    "name_and_fame": _e("Status and respect", 10, [1, 10, 11], [12]),
    "foreign_travel": _e("Foreign travel / long journey", 9, [3, 9, 12], [4], "3 away from home (12th from 4), 9 long journey, 12 unfamiliar place."),
    "settle_abroad": _e("Settling abroad", 12, [9, 12], [4], "Schools vary; some add 3 and 7."),
    "return_home": _e("Returning home", 4, [3, 9, 11], [12]),
    "property_purchase": _e("Purchase of property / vehicle", 4, [4, 11, 12], [3, 5, 10]),
    "property_sale": _e("Sale of property", 4, [3, 5, 10], [4, 11, 12], "Reader 6 example uses the 3, 5, 10 group."),
    "cure_of_disease": _e("Cure / recovery from disease", 6, [1, 5, 11], [6, 8, 12]),
    "disease": _e("Proneness to disease", 6, [1, 6, 8, 12], []),
    "accident": _e("Accident", 8, [1, 8, 12], [], "Reader grouping 1 / 8, 12."),
    "longevity": _e("Long life", 8, [1, 5, 8, 11], ["badhaka", 2, 7], "Short life: 2, 7 and the badhaka house."),
    "litigation_success": _e("Success in litigation", 6, [1, 6, 11], [5, 8, 12]),
    "competition_success": _e("Success in competition", 6, [1, 6, 11], [5, 8, 12]),
    "partnership": _e("Business partnership", 7, [5, 7, 11], [6, 12]),
    "spiritual_progress": _e("Success in spiritual discipline", 9, [6, 9, 11], [], "Often read with 12."),
    # --- research round 6 (2026-12): the KP "House Grouping" master table (P. P. Mitra / AstroSage KP learning pages) and KP horary lists ---
    "signing_contract": _e("Signing a contract", 3, [3, 6, 9, 11], [], "House Grouping table: primary 3, supporting 6, 9, 11."),
    "bank_overdraft": _e("Meeting a bank officer for an overdraft", 3, [3, 6, 9, 11], [], "House Grouping table: primary 3, supporting 6, 9, 11."),
    "filing_court_case": _e("Filing a court case", 3, [3, 6, 11], [], "House Grouping table: primary 3, supporting 6, 11. Success of the case itself: litigation_success."),
    "passport_or_visa": _e("Getting a passport, green card or visa", 3, [3, 9, 11, 12], [], "House Grouping table: primary 3, supporting 9, 11, 12."),
    "start_of_journey": _e("Starting a journey", 3, [3, 5, 9, 11], [], "House Grouping table: primary 3, supporting 5, 9, 11."),
    "transfer_of_place": _e("Change of place / transfer", 3, [3, 10, 11], [], "House Grouping table: primary 3, supporting 10, 11."),
    "publication_profession": _e("Publication as a profession", 3, [2, 3, 11], [], "House Grouping table: primary 3, supporting 2, 11 (10 optional)."),
    "possession_of_flat": _e("Taking possession of a flat or quarters", 4, [4, 9, 11], [], "House Grouping table: primary 4, supporting 9, 11."),
    "foundation_of_house": _e("Laying the foundation of a house", 4, [4, 11], [], "House Grouping table: primary 4, supporting 11."),
    "occupying_new_house": _e("Occupying a new house", 4, [4, 11], [], "House Grouping table: primary 4, supporting 11."),
    "inherited_property": _e("Property or vehicle from inheritance", 8, [4, 8, 11], [], "House Grouping table: primary 8, supporting 4, 11."),
    "surgery": _e("Undergoing surgery", 8, [6, 8, 12], [], "KP textbook: 8th CSL connected with 6 (sickness), 8 (surgery), 12 (hospital); done in the joint period of 6, 8, 12."),
    "imprisonment": _e("Imprisonment", 12, [3, 8, 12], [], "House Grouping table: primary 12, supporting 3, 8."),
    "release_from_confinement": _e("Discharge from hospital / release from jail", 4, [2, 4, 11], [], "KP rules lists: 4th CSL signifies 2, 4, 11."),
    "good_health": _e("Good health", 1, [1, 11], [], "House Grouping table: primary 1, supporting 11."),
    "success_by_own_effort": _e("Success in self efforts", 1, [1, 11], [], "House Grouping table: primary 1, supporting 11 (6 optional)."),
    "lost_property_recovery": _e("Recovery of lost or stolen property (horary)", 11, [2, 6, 11], [8, 12],
                                 "11th CSL signifies 2, 6, 11 (astrogle KP notes, JHora KP horary); one KP rules list reads the 2nd CSL for the same "
                                 "houses; the ruling planets of the moment of judgment should agree with the horary 2, 6, 11 significators."),
    "missing_person_return": _e("Return of a missing person (horary)", 11, [2, 8, 11], [],
                                "11th CSL signifies 2, 8, 11 and the person returns in the joint period of 2, 8, 11 (KP Ezine July 2017). Sources "
                                "conflict: see missing_person_return_alt (2, 4, 6, 11); a JHora note calls 8 and 12 unfavourable for recovery."),
    "missing_person_return_alt": _e("Return of a missing person (horary, variant)", 11, [2, 4, 6, 11], [],
                                    "Variant: 11th CSL signifies 2, 4, 6, 11 (astrogle KP notes); do not apply to a missing son (same note)."),
    "arrival_of_person": _e("Arrival of an expected person (horary)", 7, [3, 7, 9, 11], [4, 8, 10, 12],
                            "Source reads the STAR lord of the 7th CSL: 3, 5 or 9 with 7 or 11 = early arrival, 4, 8, 10, 12 = does not come. This "
                            "entry judges the CSL's own signification (its first level is its star lord's houses); read the star lord line too."),
    # --- remaining House Grouping rows (research round 6). Not encoded on purpose: death, suicide and rape groups (a predictive tool should not time them) ---
    "financial_status": _e("Financial status", 2, [2, 6, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 2, supporting 6, 11."),
    "obtaining_jewellery": _e("Obtaining jewellery", 2, [2, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 2, supporting 11."),
    "insurance_claims": _e("Insurance claims", 2, [2, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 2, supporting 8, 11."),
    "medical_claims": _e("Medical claims", 2, [2, 6, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 2, supporting 6, 8, 11."),
    "opening_bank_account": _e("Opening a bank account", 2, [2, 6, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 2, supporting 6, 11."),
    "younger_sibling_illness": _e("Illness of a younger sibling", 3, [2, 3, 8, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 3, supporting 8, 10, 2."),
    "mother_illness": _e("Illness of the mother", 4, [3, 4, 9, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 4, supporting 9, 11, 3."),
    "father_illness": _e("Illness of the father", 9, [2, 4, 8, 9], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 9, supporting 2, 4, 8."),
    "study_engineering": _e("Engineering study", 4, [4, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 4, supporting 10."),
    "study_medicine": _e("Medical study", 4, [4, 6], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 4, supporting 6."),
    "study_fine_arts": _e("Study of fine arts", 4, [4, 5], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 4, supporting 5."),
    "caesarean_delivery": _e("Caesarean delivery", 5, [2, 5, 8], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 5, supporting 2, 8 (the scanned table is garbled here; read as 5 with 2, 8)."),
    "sports_success": _e("Success in sports", 5, [5, 6, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 5, supporting 6, 11."),
    "partner_secret_activities": _e("Secret activities of the partner", 6, [5, 6], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 6, supporting 5."),
    "theft_loss": _e("Loss by theft", 7, [2, 7, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 7, supporting 2, 12."),
    "danger_from_opponents": _e("Danger from opponents", 7, [7, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 7, supporting 8, 12."),
    "unexpected_gain": _e("Unexpected gains", 8, [2, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 8, supporting 2, 11."),
    "unexpected_loss": _e("Unexpected loss", 8, [5, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 8, supporting 5, 12."),
    "gift_received": _e("Receipt of gifts", 8, [6, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 8, supporting 6, 11."),
    "inherited_cash": _e("Inherited cash or ornaments", 8, [2, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 8, supporting 2, 11."),
    "lost_property_recovery_8th": _e("Recovery of lost article (8th-house reading)", 8, [2, 6, 8, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 8, supporting 2, 6, 11. A variant of lost_property_recovery (11th CSL) and lost_property_recovery_12th; sources disagree on the cusp."),
    "lost_property_recovery_12th": _e("Recovery of lost article (12th-house reading)", 12, [2, 6, 11, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 2, 6, 11. A variant of lost_property_recovery (11th CSL) and lost_property_recovery_8th; sources disagree on the cusp."),
    "commission_business": _e("Commission business", 10, [3, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 3, 11."),
    "retirement": _e("Retirement", 10, [5, 9, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 9."),
    "break_in_service": _e("Break in service", 10, [5, 9, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 9."),
    "trouble_in_job_or_business": _e("Problems in business or service", 10, [5, 8, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 8."),
    "suspension_in_service": _e("Suspension in service", 10, [5, 6, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 6 (8 optional)."),
    "compulsory_retirement": _e("Compulsory retirement", 10, [5, 9, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 9 (8 optional)."),
    "voluntary_retirement": _e("Voluntary retirement", 10, [1, 5, 9, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 1, 5, 9."),
    "removal_from_service": _e("Removal from service", 10, [5, 9, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 5, 9 (8 optional)."),
    "export_business": _e("Export business", 10, [2, 6, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 2, 6, 11 (12 optional)."),
    "profession_medical": _e("Profession: medical practitioner", 10, [2, 6, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 2, 6, 11 (8 optional)."),
    "profession_publishing": _e("Profession: publishing", 10, [2, 3, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10 with 2, 11 and 3."),
    "profession_legal": _e("Profession: law", 10, [2, 6, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10, supporting 2, 6, 11 (9 optional)."),
    "profession_politics": _e("Profession: politics", 10, [2, 6, 9, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10 or 9, supporting 2, 6, 11."),
    "profession_teaching": _e("Profession: teaching", 10, [2, 4, 6, 10], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 4 or 10, supporting 2, 6 (9 optional)."),
    "profession_computer": _e("Profession: computer programming", 10, [2, 3, 6, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 10 or 3, supporting 2, 6, 11."),
    "profession_sports_arts": _e("Profession: sports, arts, film", 5, [2, 5, 10, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 5, supporting 2, 11 (10 optional)."),
    "winning_in_love": _e("Success in love", 11, [5, 7, 11], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 11, supporting 5, 7."),
    "loan_repayment": _e("Repayment of a loan", 12, [5, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12 (the scanned table leaves it blank), supporting 5, 8."),
    "investment_gain": _e("Gain in investments", 12, [2, 6, 11, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 2, 6, 11."),
    "investment_loss": _e("Loss in investments", 12, [5, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 5, 8."),
    "secret_activities_profession": _e("Profession: secret / background activities", 12, [2, 11, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 2, 11 (10 optional)."),
    "danger_from_secret_activities": _e("Danger from secret activities", 12, [7, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 7, 8."),
    "receipt_of_secret_documents": _e("Receipt of secret documents", 12, [4, 11, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 4, 11."),
    "absconding": _e("Absconding", 12, [3, 8, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 3, 8."),
    "success_in_research": _e("Success in research", 12, [6, 11, 12], [], "House Grouping table (P. P. Mitra / AstroSage KP learning pages): primary 12, supporting 6, 11."),
}


def event_info(name: str) -> dict[str, Any]:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if key not in EVENTS:
        raise ValueError(f"Unknown event '{name}'. Known events: {sorted(EVENTS)}. "
                         "Or pass your own houses with `custom_favourable` / `custom_denial`.")
    return {"key": key, **EVENTS[key]}


# --------------------------------------------------------------------------------------
# Name helpers
# --------------------------------------------------------------------------------------
_ALIASES = {
    "sun": "Sun", "surya": "Sun", "ravi": "Sun", "moon": "Moon", "chandra": "Moon", "mars": "Mars",
    "mangal": "Mars", "kuja": "Mars", "mercury": "Mercury", "budha": "Mercury", "jupiter": "Jupiter",
    "guru": "Jupiter", "venus": "Venus", "shukra": "Venus", "saturn": "Saturn", "shani": "Saturn",
    "rahu": "Rahu", "ketu": "Ketu",
}


def planet_name(value: Any) -> str:
    text = str(value).strip().lower()
    if text in _ALIASES:
        return _ALIASES[text]
    raise ValueError(f"Unknown planet '{value}'. Use one of {PLANETS} (or Sanskrit names like Shani, Guru).")


def sign_name_index(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 11:
        return value
    text = str(value).strip().lower()
    for i, s in enumerate(SIGNS):
        if s.lower() == text or (len(text) >= 3 and s.lower().startswith(text)):
            return i
    raise ValueError(f"Unknown sign '{value}'.")
