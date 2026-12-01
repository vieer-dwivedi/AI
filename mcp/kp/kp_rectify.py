"""Rectification helpers (progress.md backlog item 12): Lagna-Moon lord link and event weights. Facts only.

KP rectification rule used as a pre-filter (R20 / R12): the star lord and sub lord of the Lagna must connect with the star lord and
sub lord of the Moon. 'Connect' = the same planet, or two of these lords in the same sign (association), or one aspecting the other
(sign-based house aspects: 7th for all; Mars 4/8, Jupiter 5/9, Saturn 3/10; Rahu/Ketu only associate).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from kp_chart import ASPECTS, NODES
from kp_core import KPError
from kp_tables import kp_lords

MAX_WEIGHT = 10.0
MOON_LINK_MODES = ("report", "require")
ORIGIN_MODES = ("report", "require")
ORIGIN_RULE_TEXT = ("'Rule of Origin' (astrogle, 'Birth Time Rectification through K.P Astrology'; one author's rule, not Krishnamurti's): the "
                    "Lagna must link with the 9th cusp. Passes when (1) the Lagna star lord is the 9th star lord or sub lord, or (2) the "
                    "Lagna sub lord is the 9th star lord or sub lord, or (3) the Lagna star / sub lord is linked to the 9th star / sub "
                    "lord only through a third planet. 'Linked' here = the two planets are in each other's star or sub (as placed in "
                    "the chart); the source does not define 'through a third planet' more closely, so this is one reading of it.")
ANCHOR_EVENTS = ("accident", "marriage", "child_birth", "second_child", "service", "promotion", "foreign_travel", "property_purchase")
ANCHOR_NOTE = ("Events usually treated as anchors in KP rectification: accident, marriage, child birth, service / promotion, foreign "
               "travel, property purchase; the death of a parent has no event key here, so use `custom_favourable` houses "
               "(father: 9 with 8 / 12 from it, mother: 4 with 3 / 5) if you need it.")


def _relation(chart: SimpleNamespace, a: str, b: str) -> str | None:
    sa, sb = int(chart.planets[a]["sign_index"]), int(chart.planets[b]["sign_index"])
    if sa == sb:
        return "association (same sign)"
    if a in NODES:
        return None
    for off in ASPECTS.get(a, (7,)):
        if (sa + off - 1) % 12 == sb:
            return f"{a} aspects ({off})"
    return None


def lagna_moon_link(chart: SimpleNamespace) -> dict[str, Any]:
    lag = kp_lords(chart.asc)
    moon = chart.planets["Moon"]
    lg = {"star": lag["star_lord"], "sub": lag["sub_lord"]}
    mn = {"star": moon["star_lord"], "sub": moon["sub_lord"]}
    shared = sorted(set(lg.values()) & set(mn.values()))
    links: list[dict[str, str]] = []
    for ln, lp in lg.items():
        for mnn, mp in mn.items():
            if lp == mp:
                links.append({"lagna": f"{ln} lord {lp}", "moon": f"{mnn} lord {mp}", "kind": "same planet"})
                continue
            rel = _relation(chart, lp, mp) or _relation(chart, mp, lp)
            if rel:
                links.append({"lagna": f"{ln} lord {lp}", "moon": f"{mnn} lord {mp}", "kind": rel})
    return {"linked": bool(links), "lagna_lords": lg, "moon_lords": mn, "shared_planets": shared, "links": links}


def event_weight(ev: dict[str, Any]) -> float:
    w = ev.get("weight", 1.0)
    try:
        w = float(w)
    except (TypeError, ValueError) as exc:
        raise KPError("event `weight` must be a number.") from exc
    if not 0 < w <= MAX_WEIGHT:
        raise KPError(f"event `weight` must be above 0 and at most {MAX_WEIGHT:g}.")
    return w


def _ss_related(chart: SimpleNamespace, a: str, b: str) -> str | None:
    """Star / sub relation between two planets as placed in the chart (a in the star or sub of b, or the reverse)."""
    pa, pb = chart.planets[a], chart.planets[b]
    if pa["star_lord"] == b:
        return f"{a} is in the star of {b}"
    if pa["sub_lord"] == b:
        return f"{a} is in the sub of {b}"
    if pb["star_lord"] == a:
        return f"{b} is in the star of {a}"
    if pb["sub_lord"] == a:
        return f"{b} is in the sub of {a}"
    return None


def rule_of_origin(chart: SimpleNamespace) -> dict[str, Any]:
    """Facts for the Rule of Origin (see ORIGIN_RULE_TEXT): Lagna star / sub lord against the 9th cusp's star / sub lord."""
    lag = kp_lords(chart.asc)
    nin = kp_lords(chart.cusps[8])
    ls, lb = lag["star_lord"], lag["sub_lord"]
    ns, nb = nin["star_lord"], nin["sub_lord"]
    r1 = {"rule": "Lagna star lord appears as the 9th star lord or sub lord", "passed": ls in (ns, nb),
          "detail": f"Lagna star lord {ls}; 9th star lord {ns}, 9th sub lord {nb}"}
    r2 = {"rule": "Lagna sub lord appears as the 9th star lord or sub lord", "passed": lb in (ns, nb),
          "detail": f"Lagna sub lord {lb}; 9th star lord {ns}, 9th sub lord {nb}"}
    via: list[dict[str, str]] = []
    for lname, lp in (("star", ls), ("sub", lb)):
        for nname, npl in (("star", ns), ("sub", nb)):
            if lp == npl:
                continue
            for t in chart.planets:
                if t in (lp, npl):
                    continue
                r_a, r_b = _ss_related(chart, lp, t), _ss_related(chart, t, npl)
                if r_a and r_b:
                    via.append({"lagna": f"{lname} lord {lp}", "ninth": f"{nname} lord {npl}", "third_planet": t,
                                "links": f"{r_a}; {r_b}"})
    r3 = {"rule": "Lagna star / sub lord linked to the 9th star / sub lord through a third planet", "passed": bool(via), "via": via}
    return {"passed": r1["passed"] or r2["passed"] or r3["passed"], "lagna_star_lord": ls, "lagna_sub_lord": lb,
            "ninth_star_lord": ns, "ninth_sub_lord": nb, "checks": [r1, r2, r3]}
