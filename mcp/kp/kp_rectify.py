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
ORIGIN_RULE_TEXT = ("'Rule of Origin' (Dr. Andrew Dutta, astrogle.com 'Birth Time Rectification through K.P Astrology'; one author's rule, "
                    "not Krishnamurti's): the rectified Lagna must link with the 9th cusp. Stated conditions: (1) the Lagna star lord is "
                    "the 9th star lord or sub lord, (2) the Lagna sub lord is the 9th star lord or sub lord, (3) the Lagna star / sub lord "
                    "is linked to the 9th star / sub lord through a third planet only. Both worked examples in the article also accept "
                    "(4) the Lagna sub lord linked DIRECTLY to the 9th sub lord (same planet, or in each other's star / sub / sign, "
                    "Dutta's linkage kinds 1-4), so check 4 is included. 'Through a third planet' is read as star / sub chains in the "
                    "chart (one reading; the article defines it only through linkage kind 5).")
DUTTA_LINK_TEXT = ("Dutta linkage between planets X and Z (as placed in the chart): 1 X and Z are the same planet; 2 X is in the sub of Z "
                   "or Z in the sub of X; 3 X is in the star of Z or Z in the star of X; 4 X is in a sign owned by Z or Z in a sign "
                   "owned by X; 5 X is in the star / sub of a third planet that is also the star lord or sub lord of Z. "
                   "Source: astrogle.com, Dr. Andrew Dutta; one author's rule.")
DUTTA_LEVEL_TEXT = ("Three-level one-to-one linkage (Dutta): X1-Z1 sign lords, X2-Z2 star lords, X3-Z3 sub lords, where X = the Lagna's "
                    "sign / star / sub lord at the birth time and Z = the Moon's sign / star / sub lord at the moment of judgment "
                    "(RP Moon). If a level has no linkage the time is changed until it has; the sign level is settled first, then star, "
                    "then sub. The article builds the linkage from the natal chart's planet positions. Nemani's variant uses the chart "
                    "of the judgment moment instead.")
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
    direct = dutta_link(chart, lb, nb)
    r4 = {"rule": "Lagna sub lord linked directly to the 9th sub lord (worked examples of the article; Dutta linkage kinds 1-4)",
          "passed": any(k["kind"] <= 4 for k in direct), "links": [k for k in direct if k["kind"] <= 4]}
    return {"passed": r1["passed"] or r2["passed"] or r3["passed"] or r4["passed"], "lagna_star_lord": ls, "lagna_sub_lord": lb,
            "ninth_star_lord": ns, "ninth_sub_lord": nb, "checks": [r1, r2, r3, r4]}


def dutta_link(chart: SimpleNamespace, x: str, z: str) -> list[dict[str, Any]]:
    """Dutta's five linkage kinds between planets x and z as placed in `chart` (see DUTTA_LINK_TEXT). Empty list = no linkage."""
    px, pz = chart.planets[x], chart.planets[z]
    out: list[dict[str, Any]] = []
    if x == z:
        out.append({"kind": 1, "text": f"{x} and {z} are the same planet"})
    if px["sub_lord"] == z and x != z:
        out.append({"kind": 2, "text": f"{x} is in the sub of {z}"})
    if pz["sub_lord"] == x and x != z:
        out.append({"kind": 2, "text": f"{z} is in the sub of {x}"})
    if px["star_lord"] == z and x != z:
        out.append({"kind": 3, "text": f"{x} is in the star of {z}"})
    if pz["star_lord"] == x and x != z:
        out.append({"kind": 3, "text": f"{z} is in the star of {x}"})
    if px["sign_lord"] == z and x != z:
        out.append({"kind": 4, "text": f"{x} is in a sign owned by {z}"})
    if pz["sign_lord"] == x and x != z:
        out.append({"kind": 4, "text": f"{z} is in a sign owned by {x}"})
    if x != z:
        for t in sorted({px["star_lord"], px["sub_lord"]} & {pz["star_lord"], pz["sub_lord"]} - {x, z}):
            out.append({"kind": 5, "text": f"{x} (star {px['star_lord']}, sub {px['sub_lord']}) and {z} (star {pz['star_lord']}, "
                                           f"sub {pz['sub_lord']}) both lean on {t}", "third_planet": t})
    return out


def dutta_levels(chart: SimpleNamespace, z_lords: dict[str, str]) -> dict[str, Any]:
    """Three-level one-to-one linkage of the chart's Lagna lords (X) with the given RP Moon lords (Z: keys sign / star / sub)."""
    lag = kp_lords(chart.asc)
    x_lords = {"sign": lag["sign_lord"], "star": lag["star_lord"], "sub": lag["sub_lord"]}
    levels: dict[str, Any] = {}
    first_fail: str | None = None
    for lvl in ("sign", "star", "sub"):
        links = dutta_link(chart, x_lords[lvl], z_lords[lvl])
        levels[lvl] = {"lagna_lord": x_lords[lvl], "rp_moon_lord": z_lords[lvl], "linked": bool(links), "links": links}
        if not links and first_fail is None:
            first_fail = lvl
    return {"all_levels_linked": first_fail is None, "first_level_without_link": first_fail, "levels": levels,
            "levels_linked": sum(1 for v in levels.values() if v["linked"]),
            "next_step": (None if first_fail is None else
                          f"No linkage at the {first_fail} level: per the method, change the birth time until it appears at that "
                          f"level (sign first, then star, then sub).")}


# --------------------------------------------------------------------------------------
# Kanak Bosmia's ruling-planet method (RP Moon lords against the Lagna's lords)
# --------------------------------------------------------------------------------------
LORD_LEVELS = ("sign", "star", "sub", "sub_sub", "sookshma")
_LEVEL_KEY = {"sign": "sign_lord", "star": "star_lord", "sub": "sub_lord", "sub_sub": "sub_sub_lord", "sookshma": "sookshma_lord"}
BOSMIA_PRESETS = {
    "book_fine": {"asc": ["sub", "sub_sub"], "moon": ["sign", "star", "sub", "sub_sub"],
                  "text": "Few minutes' correction (Bosmia, 'Easy Way to Learn KP Birth Time Rectification'): the Lagna's sub lord and sub-sub lord "
                          "must each match one of the RP Moon's sign / star / sub / sub-sub lords. Within about 2 minutes the Lagna sign and star "
                          "lords do not change, so only the sub levels are matched."},
    "ezine_fine": {"asc": ["sub", "sub_sub"], "moon": ["sub_sub", "sookshma"],
                   "text": "Few minutes' correction (Bosmia, KP Ezine April 2015, 'Birth time rectification - date unknown - 9'): the Lagna's sub lord and "
                           "sub-sub lord must match the RP Moon's sub-sub or sub-sub-sub lord (sub-sub is stronger than sub)."},
    "book_coarse": {"asc": ["star", "sub"], "moon": ["sign", "star", "sub"],
                    "text": "Correction of 15-20 minutes (Bosmia book): the Lagna's star lord and sub lord must each match one of the RP Moon's "
                            "sign / star / sub lords."},
}
BOSMIA_NOTE = ("Kanak Bosmia's RP method as far as it could be read: the sources are scanned PDFs whose text is fragmentary, so the level sets of the "
               "three presets are the best reading, not a verified quotation; pass `asc_levels` and `moon_levels` to use your own sets. The RP "
               "Moon is the Moon at the moment you sit down to rectify. His worked example takes the middle of the matching Lagna sub-sub-sub "
               "stretch as the corrected time (06:01:49-06:01:52 -> 06:01:51); `suggested_time` does the same. Rahu / Ketu are matched as "
               "themselves unless `node_agents` is on, when they also stand for the planets they represent in the chart (KP agents). Event checks come after this step: use rectify_birth_time.")


def node_agents(chart: SimpleNamespace) -> dict[str, set[str]]:
    """Planets Rahu / Ketu represent in a chart: the chart's own KP agents (planets conjoined or aspecting, star lord, sign lord)."""
    return {n: {a["planet"] for a in chart.agents[n]} for n in ("Rahu", "Ketu")}


def bosmia_match(asc: dict[str, str], moon: dict[str, str], asc_levels: list[str], moon_levels: list[str],
                 asc_agents: dict[str, set[str]] | None = None, moon_agents: dict[str, set[str]] | None = None) -> dict[str, Any]:
    """Each Lagna level in `asc_levels` must match (same planet) at least one RP Moon lord in `moon_levels`.
    With agents given, Rahu / Ketu also stand for the planets they represent, each on its own side."""
    for lv in list(asc_levels) + list(moon_levels):
        if lv not in LORD_LEVELS:
            raise KPError(f"Unknown level '{lv}'. Use: {list(LORD_LEVELS)}.")
    if not asc_levels or not moon_levels:
        raise KPError("asc_levels and moon_levels need at least one level each.")
    def stand(p: str, agents: dict[str, set[str]] | None) -> set[str]:
        return {p} | (agents.get(p, set()) if agents else set())

    hits: dict[str, Any] = {}
    for al in asc_levels:
        planet = asc[al]
        sa = stand(planet, asc_agents)
        hits[al] = {"lagna_lord": planet, "matched_moon_levels": [ml for ml in moon_levels if sa & stand(moon[ml], moon_agents)]}
        if asc_agents and planet in asc_agents:
            hits[al]["lagna_lord_represents"] = sorted(asc_agents[planet])
    return {"passed": all(h["matched_moon_levels"] for h in hits.values()), "levels": hits}
