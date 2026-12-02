"""KP child-sex indicators (research round 5). Facts of each rule, side by side; NEVER a combined verdict or a prediction.

Why side by side: KP literature has no agreed rule. Krishnamurti Reader 4 is quoted as saying a general rule was not found, the CSL-based rules
below are variants of each other that cannot all be right, and C. Kadirvelu reports the simplest one (5th CSL in a male / female sign) failing on
over a thousand charts with birth times known to a minute. The tool lists what each published rule reads from the chart so the caller can show
the disagreement honestly. It is not a way to learn the sex of a child (ultrasound and medicine do that), and it makes no claim about one.

Rules listed (sources: KP teaching pages and KP Ezine articles; schools differ):
* r1  Sign of the CSL planet of the child's cusp (5th for the first child, 7th second, 9th third): odd sign = male, even sign = female.
* r2  The same test for the SUB lord of that CSL planet (the sub it stands in).
* r3  The same test for the STAR lord of that sub lord.
* r4  Tally of male / female planets among the cusp's sign, star and sub lords and the star and sub lords of each (Sun, Mars, Jupiter = male;
      Moon, Venus = female; Mercury, Saturn, Rahu, Ketu = neutral), as used in KP horary notes; and the signs those three lords stand in.
Not coded: Kadirvelu's arithmetic rule (its steps are not readable in the available copies) and Khullar's sub-sub arc halves (not readable).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from kp_core import KPError
from kp_tables import SIGNS, kp_lords

CUSP_FOR_CHILD = {1: 5, 2: 7, 3: 9}
MALE = {"Sun", "Mars", "Jupiter"}
FEMALE = {"Moon", "Venus"}
SOURCE_NOTE = ("No agreed KP rule: Krishnamurti Reader 4 is quoted as saying a general rule was not found; the rules below are variants from teaching "
               "pages and KP Ezine articles; C. Kadirvelu reports the simple CSL-sign rule failing on over a thousand charts with birth times known to "
               "a minute. Read the lines as what each rule says, not as what will happen.")


def sign_gender(sign_index: int) -> str:
    return "male (odd sign)" if sign_index % 2 == 0 else "female (even sign)"


def planet_gender(p: str) -> str:
    return "male" if p in MALE else "female" if p in FEMALE else "neutral"


def _placed(chart: SimpleNamespace, planet: str) -> dict[str, Any]:
    d = chart.planets[planet]
    return {"planet": planet, "sign": d["sign"], "sign_index": d["sign_index"], "sign_gender": sign_gender(d["sign_index"])}


def child_sex_indicators(chart: SimpleNamespace, child_number: int = 1) -> dict[str, Any]:
    if child_number not in CUSP_FOR_CHILD:
        raise KPError("child_number must be 1, 2 or 3 (cusps 5, 7 and 9).")
    cusp = CUSP_FOR_CHILD[child_number]
    c = kp_lords(chart.cusps[cusp - 1])
    csl = c["sub_lord"]
    sub_of_csl = chart.planets[csl]["sub_lord"]
    star_of_sub = chart.planets[sub_of_csl]["star_lord"]
    r1, r2, r3 = _placed(chart, csl), _placed(chart, sub_of_csl), _placed(chart, star_of_sub)
    joint = [("sign lord", c["sign_lord"]), ("star lord", c["star_lord"]), ("sub lord", c["sub_lord"])]
    members: list[dict[str, str]] = []
    for role, p in joint:
        members.append({"role": f"cusp {role}", "planet": p, "gender": planet_gender(p)})
        for sub_role, q in (("star lord", chart.planets[p]["star_lord"]), ("sub lord", chart.planets[p]["sub_lord"])):
            members.append({"role": f"{sub_role} of the cusp {role}", "planet": q, "gender": planet_gender(q)})
    tally = {g: sum(1 for m in members if m["gender"] == g) for g in ("male", "female", "neutral")}
    placed = [_placed(chart, p) for _, p in joint]
    sign_tally = {"male": sum(1 for x in placed if x["sign_gender"].startswith("male")), "female": sum(1 for x in placed if x["sign_gender"].startswith("female"))}
    rules = [
        {"rule": "r1", "reads": f"the CSL planet {csl} stands in {r1['sign']}", "result": r1["sign_gender"], "detail": r1},
        {"rule": "r2", "reads": f"the sub lord {sub_of_csl} of the CSL planet stands in {r2['sign']}", "result": r2["sign_gender"], "detail": r2},
        {"rule": "r3", "reads": f"the star lord {star_of_sub} of that sub lord stands in {r3['sign']}", "result": r3["sign_gender"], "detail": r3},
        {"rule": "r4", "reads": "male / female planets among the cusp's sign, star and sub lords and their star and sub lords",
         "result": ("male planets outnumber female" if tally["male"] > tally["female"] else "female planets outnumber male" if tally["female"] > tally["male"]
                    else "equal"), "tally": tally, "members": members,
         "signs_of_the_three_lords": {"placements": placed, "tally": sign_tally}},
    ]
    kinds = [r["result"] for r in rules[:3]]
    return {"child_number": child_number, "cusp": cusp, "cusp_dms": c["dms"],
            "cusp_lords": {"sign_lord": c["sign_lord"], "star_lord": c["star_lord"], "sub_lord": csl, "sub_sub_lord": c["sub_sub_lord"]},
            "rules": rules,
            "agreement": {"r1_r2_r3_results": kinds, "r1_r2_r3_all_same": len(set(kinds)) == 1,
                          "note": "Shown only so the disagreement between rules is visible; it is not a verdict."},
            "sources_note": SOURCE_NOTE,
            "disclaimer": ("Astrological facts of published rules only. Not a prediction of a child's sex and not medical information; the rules "
                           "disagree with each other and at least one has been reported failing in a large sample."),
            "not_coded": ["Kadirvelu's arithmetic rule (steps unreadable)", "Khullar sub-sub arc halves (unreadable)", "twins and other conditions (no vetted rule)"]}
