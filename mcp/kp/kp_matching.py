"""KP matching of two charts by ruling planets and 7th cusps (research round 5). Facts only; one author's rule.

Source: V.S.N. Murthy, "Matching rule in KP", KP Ezine April 2015 (editor Kanak Bosmia). Rule: when the ruling planets of each person at birth are the
co-rulers (sign lord, star lord, sub lord) of the 7th cusp of the other, and the other way round, the marriage takes place between them. His worked
pair (boy 16 Mar 1985 13:04:30 Kurnool, girl 30 May 1989 22:13 Bethamcherla) is reproduced in the tests. This is not Krishnamurti's own rule and no
claim is made that a pair that fails will not marry or that a pair that passes will.
"""

from __future__ import annotations

from typing import Any

RULE_TEXT = ("Murthy's KP matching rule (KP Ezine April 2015): the ruling planets of each person at birth (day lord, Moon and Lagna sign / star / sub lords) "
             "should appear as co-rulers (sign / star / sub lord) of the other person's 7th cusp, in both directions. Shown as the facts of the rule; "
             "one author's rule, not Krishnamurti's, and not a verdict on a pair.")


def _direction(seventh: dict[str, str], other_rp: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for role in ("sign_lord", "star_lord", "sub_lord"):
        p = seventh[role]
        roles = [e["role"] for e in other_rp if e["planet"] == p]
        rows.append({"cusp_lord": role, "planet": p, "appears_in_other_rp_as": roles, "matched": bool(roles)})
    return {"seventh_cusp_lords": {k: seventh[k] for k in ("sign_lord", "star_lord", "sub_lord")}, "rows": rows,
            "matched_count": sum(1 for r in rows if r["matched"]), "sub_lord_matched": rows[2]["matched"]}


def match(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """`a` and `b`: {'rp': [{'role','planet'}...], 'seventh': {'sign_lord','star_lord','sub_lord'}, 'name': str}."""
    ab = _direction(a["seventh"], b["rp"])
    ba = _direction(b["seventh"], a["rp"])
    return {"rule": RULE_TEXT,
            "a_seventh_cusp_in_b_ruling_planets": ab, "b_seventh_cusp_in_a_ruling_planets": ba,
            "summary": {"a_cusp_lords_found_in_b_rp": ab["matched_count"], "b_cusp_lords_found_in_a_rp": ba["matched_count"],
                        "both_directions_have_a_match": ab["matched_count"] > 0 and ba["matched_count"] > 0,
                        "both_sub_lords_matched": ab["sub_lord_matched"] and ba["sub_lord_matched"],
                        "note": "Counts of the rule's matches only; not a verdict on the pair."}}
