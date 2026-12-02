"""KP career facts (research round 5). Facts only: no prediction of a job, income or success.

Rules used (KP teaching sources; Krishnamurti Reader 3 as summarised in KP study pages, schools differ; each line is auditable):
* The sub lord of the 10th cusp is the main indicator of the profession (its star lord shows the field, see `field_pointer`).
* Service or business: the 10th CSL (or the star lord it stands in) connected with the 6th house = service; connected with the 7th (with the 2nd)
  = independent business / trade; both = a mixed picture.
* Earning by one's own effort: the 10th CSL a significator of the 2nd, 6th and 10th.
* Cross-checks quoted in KP career notes: the 11th CSL a significator through its star lord of 2 / 6 / 10 / 11; the 6th CSL through its star lord
  of 2 / 10 / 11; the 10th CSL through its star lord of 2 / 11 / 6.
* Field of work: the star lord of the 10th CSL and its houses are named; beside them the TRADITIONAL natural significations of the planets (Parashari
  karakatva, shared by all Vedic schools, wording varies) are listed as a reading aid. They are not a KP-specific table and are not ranked.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import kp_chart as ch
from kp_tables import kp_lords

SOURCE = "Krishnamurti Reader 3 (Predictive Stellar Astrology) as summarised in KP career notes; schools differ"
TRADITIONAL_FIELDS = {
    "Sun": ["government and administration", "authority and politics", "medicine and healing", "gold and leadership roles"],
    "Moon": ["public dealing", "nursing and care", "food, hospitality and dairy", "water, liquids and travel"],
    "Mars": ["armed forces and police", "surgery", "engineering and machinery", "sports, land and real estate"],
    "Mercury": ["trade and commerce", "accounts and banking", "writing, teaching and media", "communication and information technology"],
    "Jupiter": ["teaching and advisory work", "law and judiciary", "finance and banking", "religion and counselling"],
    "Venus": ["arts and entertainment", "fashion, beauty and luxury goods", "hospitality", "vehicles and comforts"],
    "Saturn": ["labour and manual work", "mining, oil and iron", "agriculture and construction", "industry and long-term institutions"],
    "Rahu": ["foreign dealings", "technology and electronics", "chemicals and aviation", "unconventional and mass-media work"],
    "Ketu": ["research and investigation", "spiritual and occult work", "software and technical detail", "work done in the background"],
}
TRADITIONAL_NOTE = ("Traditional natural significations of the planet (Parashari karakatva; every Vedic school lists them, wording varies). A reading aid, "
                    "not a KP-specific table and not a ranking.")
CROSS_CHECKS = [(11, [2, 6, 10, 11]), (6, [2, 10, 11]), (10, [2, 11, 6])]
JUDGED = ("service", "government_job", "business", "promotion", "change_of_job", "gain_of_money", "name_and_fame")


def _via_star(chart: SimpleNamespace, planet: str) -> list[int]:
    """Houses a planet signifies through its star lord: the houses the star lord occupies and owns (nodes: and their agents')."""
    star = chart.planets[planet]["star_lord"]
    houses = set(chart.sig[planet]["A"]) | set(chart.sig[planet]["C"])
    if star in ch.NODES:
        houses |= set(chart.agent_houses.get(star, []))
    return sorted(houses)


def career_facts(chart: SimpleNamespace, levels: Optional[str] = None) -> dict[str, Any]:
    rep = ch.csl_report(chart, 10, levels)
    sub = rep["sub_lord"]
    star = chart.planets[sub]["star_lord"]
    sig = sorted(set(rep["sub_lord_signifies"]))
    via = _via_star(chart, sub)
    s_all, b_all = 6 in sig, 7 in sig
    s_star, b_star = 6 in via, 7 in via
    if (s_all or s_star) and (b_all or b_star):
        lean = "both service and business houses (6 and 7) are connected"
    elif s_all or s_star:
        lean = "service (6 connected, 7 not)"
    elif b_all or b_star:
        lean = "business / trade (7 connected, 6 not)"
    else:
        lean = "neither 6 nor 7 is connected"
    checks = []
    for cusp, need in CROSS_CHECKS:
        r = kp_lords(chart.cusps[cusp - 1])
        v = _via_star(chart, r["sub_lord"])
        checks.append({"cusp": cusp, "sub_lord": r["sub_lord"], "star_lord": chart.planets[r["sub_lord"]]["star_lord"], "via_star_lord": v,
                       "required_any_of": sorted(need), "hits": sorted(set(v) & set(need)), "passed": bool(set(v) & set(need))})
    c10 = kp_lords(chart.cusps[9])
    ssl = c10["sub_sub_lord"]
    out: dict[str, Any] = {
        "source": SOURCE,
        "tenth_cusp": {"dms": c10["dms"], "sign": c10["sign"], "sign_lord": c10["sign_lord"], "star_lord": c10["star_lord"],
                       "sub_lord": sub, "sub_sub_lord": ssl},
        "csl": {"planet": sub, "signifies": sig, "via_star_lord": via, "star_lord": star, "retrograde_check": rep["retrograde_check"]},
        "service_or_business": {"service_house_6": {"signified": s_all, "via_star_lord": s_star},
                                "business_house_7": {"signified": b_all, "via_star_lord": b_star},
                                "reading_by_rule": lean,
                                "rule": "10th CSL (or the star lord it stands in) connected with 6 = service; with 7 (and 2) = independent business."},
        "own_effort_income": {"houses_needed": [2, 6, 10], "hits": sorted({2, 6, 10} & set(sig)), "all_three": {2, 6, 10} <= set(sig),
                              "rule": "Earning by one's own exertion: the 10th CSL signifies 2, 6 and 10."},
        "field_pointer": {"star_lord_of_10th_csl": star, "star_lord_houses": sorted(set(ch.signified(chart, star, "BD"))),
                          "star_lord_sign": chart.planets[star]["sign"],
                          "traditional_fields": {"star_lord": {"planet": star, "fields": TRADITIONAL_FIELDS[star]},
                                                 "csl_planet": {"planet": sub, "fields": TRADITIONAL_FIELDS[sub]}, "note": TRADITIONAL_NOTE},
                          "note": "KP reads the field from the star lord the 10th CSL stands in (its houses and nature); the traditional significations are listed beside it as a reading aid."},
        "cross_checks": {"items": checks, "passed": sum(1 for c in checks if c["passed"]), "total": len(checks),
                         "rule": "11th CSL through its star lord: 2 / 6 / 10 / 11; 6th CSL through its star lord: 2 / 10 / 11; 10th CSL through its star lord: 2 / 11 / 6 (any one)."},
        "sub_sub_lord": {"planet": ssl, "signifies": sorted(set(ch.signified(chart, ssl, levels))), "note": "Khullar's cuspal sub-sub reading; shown beside the CSL, not part of the rule above."},
        "event_verdicts": {k: ch.judge_event(chart, event=k, levels=levels)["verdict"] for k in JUDGED},
        "note": ("Facts of the rules only: no prediction of a job, income or success. Use find_event_periods for timing and verify_event_day "
                 "for a given day."),
    }
    return out
