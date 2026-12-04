"""KP 7th-cusp partnership facts (research round 6). Facts of published rules only; no prediction about a marriage or a partner.

Rules (KP teaching lists: "KP Astrology Rules" notes and KP Jyotish seventh-bhava rules, KP Ezine; schools differ; each line below is auditable):
* promise: the 7th CSL signifies 2, 7, 11 (1, 6, 10, 12 against) - same as the `marriage` event group, repeated here for the one-page listing;
* happy marital life: the 7th CSL is Venus or Jupiter and signifies 2 and 11;
* more than one marriage / partner: the 7th CSL is Mercury, or a planet in a dual sign, or a planet in the star of Mercury standing in a dual sign
  (with 2 and 11 signified);
* business partnership: the 7th CSL stands in the star of a planet signifying 6 and 11; the partnership breaks if that star lord signifies 6 and 12;
  one-sided benefit if the CSL signifies 5, 8, 12; a powerful opponent if the CSL signifies 7, 8, 12 and 5;
* direction the partner comes from: the sign on the 7th cusp by its element (fire east, earth south, air west, water north) - a traditional reading
  that practitioners themselves call unreliable.
Not included on purpose: partner appearance, profession and temperament tables. The sources contradict each other (some read them from the CSL's star
lord, one KP author states that KP cannot describe a spouse's character), and none is vetted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import kp_chart as ch
from kp_tables import kp_lords

DUAL = {2, 5, 8, 11}  # Gemini, Virgo, Sagittarius, Pisces (0-based sign index)
ELEMENT_DIRECTION = {0: "east", 1: "south", 2: "west", 3: "north"}  # fire, earth, air, water: sign_index % 4
ELEMENT_NAME = {0: "fire", 1: "earth", 2: "air", 3: "water"}
SOURCE = "KP teaching lists (KP Astrology Rules notes, KP Jyotish seventh-bhava rules, KP Ezine); schools differ"


def partnership_facts(chart: SimpleNamespace, levels: Optional[str] = None) -> dict[str, Any]:
    c7 = kp_lords(chart.cusps[6])
    csl = c7["sub_lord"]
    p = chart.planets[csl]
    sig = set(ch.signified(chart, csl, levels))
    star = p["star_lord"]
    star_sig = set(ch.signified(chart, star, levels))
    in_dual = p["sign_index"] in DUAL
    star_is_mercury = star == "Mercury"
    promise = {"houses_for": [2, 7, 11], "signified": sorted(sig & {2, 7, 11}), "houses_against": [1, 6, 10, 12], "against_signified": sorted(sig & {1, 6, 10, 12}),
               "all_three_for": {2, 7, 11} <= sig}
    happy = {"csl_is_venus_or_jupiter": csl in ("Venus", "Jupiter"), "signifies_2_and_11": {2, 11} <= sig,
             "rule_met": csl in ("Venus", "Jupiter") and {2, 11} <= sig}
    multi = {"csl_is_mercury": csl == "Mercury", "csl_in_dual_sign": in_dual, "csl_sign": p["sign"],
             "csl_in_star_of_mercury_and_in_dual_sign": star_is_mercury and in_dual, "signifies_2_and_11": {2, 11} <= sig}
    multi["rule_met"] = (multi["csl_is_mercury"] or multi["csl_in_dual_sign"] or multi["csl_in_star_of_mercury_and_in_dual_sign"]) and multi["signifies_2_and_11"]
    business = {"star_lord": star, "star_lord_signifies": sorted(star_sig),
                "partnership_indicated_star_lord_6_and_11": {6, 11} <= star_sig,
                "breaks_star_lord_6_and_12": {6, 12} <= star_sig,
                "one_sided_benefit_csl_5_8_12": {5, 8, 12} <= sig,
                "powerful_opponent_csl_7_8_12_5": {7, 8, 12, 5} <= sig,
                "more_than_one_partner_csl_mercury": csl == "Mercury"}
    sign_idx = c7["sign_index"]
    direction = {"sign_on_7th_cusp": c7["sign"], "element": ELEMENT_NAME[sign_idx % 4], "direction": ELEMENT_DIRECTION[sign_idx % 4],
                 "note": "Traditional reading by the sign's element; practitioners call it less reliable for direction."}
    return {"source": SOURCE,
            "seventh_cusp": {"dms": c7["dms"], "sign": c7["sign"], "sign_lord": c7["sign_lord"], "star_lord": c7["star_lord"], "sub_lord": csl,
                             "sub_sub_lord": c7["sub_sub_lord"]},
            "csl": {"planet": csl, "signifies": sorted(sig), "star_lord": star, "sign": p["sign"], "retrograde_check": ch.csl_report(chart, 7, levels)["retrograde_check"]},
            "promise_2_7_11": promise, "happy_marital_life": happy, "more_than_one_marriage_or_partner": multi, "business_partnership": business,
            "partner_direction": direction,
            "not_included": ["partner appearance, profession and temperament tables (sources contradict; one KP author says KP cannot describe a spouse's character)"],
            "note": "Facts of published rules only: no prediction that a marriage or partnership will or will not happen. For timing use find_event_periods(marriage)."}
