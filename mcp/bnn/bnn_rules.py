"""BNN relational engine. Pure functions on a Chart; no ephemeris calls.

Everything returns plain dicts with the rule ids used, so a caller can trace each statement to bnn_data.RULES.
Nothing here predicts: it reports which stated rules are true for the chart.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import bnn_astro as A
import bnn_data as D
from bnn_chart import Chart, Placement


@dataclass
class Opt:
    weights: str = D.DEFAULT_WEIGHTS
    friendship: str = D.DEFAULT_FRIENDSHIP
    node_dignity: str = "none"
    use_parivartana: bool = False
    node_aspects: str = "uniform"

    def validate(self) -> "Opt":
        D.weights(self.weights)
        if self.friendship not in D.FRIENDSHIP_SCHOOLS:
            raise ValueError("friendship must be one of %s" % D.FRIENDSHIP_SCHOOLS)
        if self.node_dignity not in D.NODE_DIGNITY_SCHOOLS:
            raise ValueError("node_dignity must be one of %s" % list(D.NODE_DIGNITY_SCHOOLS))
        if self.node_aspects not in D.NODE_ASPECT_MODES:
            raise ValueError("node_aspects must be one of %s" % D.NODE_ASPECT_MODES)
        return self

    def as_dict(self) -> dict:
        return {"weights": self.weights, "friendship": self.friendship, "node_dignity": self.node_dignity,
                "use_parivartana": self.use_parivartana, "node_aspects": self.node_aspects}


def eff_weight(opt: Opt, a: str, b: str, n: int) -> float:
    """Weight of position n between planets a and b. Option no_seventh_for_nodes removes the 7th link when either planet is Rahu or Ketu (BNN-N05)."""
    w = D.weights(opt.weights)[n]
    if opt.node_aspects == "no_seventh_for_nodes" and n == 7 and (a in D.NODES or b in D.NODES):
        return 0
    return w


def sname(i: int) -> str:
    return D.SIGNS[i]


# ------------------------------------------------------------------------------------------ dignity
def dignity_in_sign(planet: str, sign: int, node_school: str = "none") -> str:
    if planet in D.EXALT:
        ex = D.EXALT[planet][0]
        if sign == ex:
            return "exalted"
        if sign == (ex + 6) % 12:
            return "debilitated"
        return "own_sign" if sign in D.OWN[planet] else "neutral_sign"
    sch = D.NODE_DIGNITY_SCHOOLS[node_school].get(planet)
    if sch:
        return "exalted" if sign == sch["exalt"] else "debilitated" if sign == sch["debil"] else "neutral_sign"
    return "neutral_sign"


def dignity(chart: Chart, planet: str, node_school: str = "none") -> dict:
    sign = chart.sign(planet)
    lord = D.SIGN_LORD[sign]
    state = "neutral_sign"
    if planet in D.EXALT:
        ex = D.EXALT[planet][0]
        if sign == ex:
            state = "exalted"
        elif sign == (ex + 6) % 12:
            state = "debilitated"
        elif sign in D.OWN[planet]:
            state = "own_sign"
    else:
        sch = D.NODE_DIGNITY_SCHOOLS[node_school].get(planet)
        if sch:
            state = "exalted" if sign == sch["exalt"] else "debilitated" if sign == sch["debil"] else "neutral_sign"
    return {"state": state, "sign_lord": lord, "in_own_sign": planet == lord}


def sign_lord_attitude(planet: str, sign: int, school: str) -> str:
    lord = D.SIGN_LORD[sign]
    return "own sign" if lord == planet else D.attitude(planet, lord, school)


# ------------------------------------------------------------------------------------------ parivartana
def parivartana(chart: Chart, friendship: str = D.DEFAULT_FRIENDSHIP) -> list[dict]:
    """Exchanges of signs, analysed before and after the swap (S15): dignity, companions, and closeness by degree."""
    out = []
    ps = [p for p in D.SEVEN if chart.has(p)]
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if D.SIGN_LORD[chart.sign(a)] == b and D.SIGN_LORD[chart.sign(b)] == a:
                debil = [p for p in (a, b) if dignity(chart, p)["state"] == "debilitated"]
                third = [p for p in chart.planets if p not in (a, b) and chart.sign(p) in (chart.sign(a), chart.sign(b))]
                sa, sb = chart.sign(a), chart.sign(b)       # a sits in b's sign; after the swap a goes to sb... see below
                comp_now = {a: [p for p in chart.in_sign(sa) if p not in (a,)], b: [p for p in chart.in_sign(sb) if p not in (b,)]}
                # after the swap a occupies the sign b occupies now (a's own sign) and b the sign a occupies now
                comp_after = {a: [p for p in chart.in_sign(sb) if p != b], b: [p for p in chart.in_sign(sa) if p != a]}
                att = lambda owner, lst: {q: D.attitude(owner, q, friendship) for q in lst}
                row = {"planets": [a, b], "signs": [sname(sa), sname(sb)],
                       "both_debilitated_neecha_bhanga": len(debil) == 2,
                       "third_planets_joined": third,
                       "third_planet_note": ("their karakatwas suffer (rule BNN-P02)" if third else None),
                       "dignity_before": {a: dignity_in_sign(a, sa), b: dignity_in_sign(b, sb)},
                       "dignity_after_swap": {a: dignity_in_sign(a, sb), b: dignity_in_sign(b, sa)},
                       "companions_before": {k: {"planets": v, "attitudes": att(k, v)} for k, v in comp_now.items()},
                       "companions_after_swap": {k: {"planets": v, "attitudes": att(k, v)} for k, v in comp_after.items()},
                       "rule_ids": ["BNN-P01", "BNN-P02", "BNN-P03", "BNN-P04"]}
                if chart.placements[a].lon is not None and chart.placements[b].lon is not None:
                    da, db = chart.placements[a].deg, chart.placements[b].deg
                    row["degrees_in_sign"] = {a: round(da, 3), b: round(db, 3)}
                    row["degree_gap_within_sign"] = round(abs(da - db), 3)
                    row["close_by_degree"] = abs(da - db) <= 3.0
                out.append(row)
    return out


def nakshatra_exchange(chart: Chart) -> list[dict]:
    """Planets that sit in each other's nakshatras (A in a nakshatra ruled by B, B in one ruled by A). Needs degrees. Source S15 (tier C)."""
    if not chart.has_degrees:
        raise ValueError("nakshatra exchange needs degrees (birth data, or manual positions with `degree`/`longitude`)")
    out = []
    ps = chart.planets
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            na, nb = A.nakshatra_of(chart.lon(a)), A.nakshatra_of(chart.lon(b))
            if na["lord"] == b and nb["lord"] == a:
                out.append({"planets": [a, b], "nakshatras": {a: na["name"], b: nb["name"]}, "rule_ids": ["BNN-P03"], "source": "S15", "tier": "C"})
    return out


def effective_chart(chart: Chart) -> Chart:
    """Chart with exchange pairs swapped, so each planet is read as if in its own sign (BNN-P01)."""
    pl = {p: Placement(v.planet, v.sign, v.lon, v.retro, v.speed) for p, v in chart.placements.items()}
    for pair in parivartana(chart):
        a, b = pair["planets"]
        sa, sb = pl[a].sign, pl[b].sign
        pl[a].sign, pl[b].sign = sb, sa
        pl[a].lon = pl[b].lon = None
    meta = dict(chart.meta)
    meta["parivartana_applied"] = True
    return Chart(pl, chart.gender, chart.source, meta)


def working(chart: Chart, opt: Opt) -> Chart:
    return effective_chart(chart) if opt.use_parivartana else chart


# ------------------------------------------------------------------------------------------ relations
def relations(chart: Chart, planet: str, opt: Opt) -> list[dict]:
    out = []
    ps = chart.sign(planet)
    for other in chart.planets:
        if other == planet:
            continue
        n = D.pos_from(ps, chart.sign(other))
        back = D.pos_from(chart.sign(other), ps)
        out.append({
            "planet": other, "sign": sname(chart.sign(other)), "position_from": n, "position_class": D.POSITION_CLASS[n],
            "role": D.POSITION_ROLE[n], "weight": eff_weight(opt, planet, other, n), "reverse_position": back,
            "attitude_of_studied": D.attitude(planet, other, opt.friendship),
            "attitude_of_other": D.attitude(other, planet, opt.friendship),
            "related": n in D.RELATED_POSITIONS and eff_weight(opt, planet, other, n) > 0,
        })
    out.sort(key=lambda r: (-r["weight"], D.PLANETS.index(r["planet"])))
    return out


def matrix(chart: Chart, opt: Opt) -> dict:
    """position of column planet counted from row planet."""
    ps = chart.planets
    return {a: {b: D.pos_from(chart.sign(a), chart.sign(b)) for b in ps if b != a} for a in ps}


def linked_pairs(chart: Chart, opt: Opt, min_weight: float = 1) -> list[dict]:
    """Unordered planet pairs that are related, strongest first. A pair's weight uses the position of b from a."""
    out = []
    ps = chart.planets
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            n = D.pos_from(chart.sign(a), chart.sign(b))
            wt = eff_weight(opt, a, b, n)
            if wt >= min_weight:
                out.append({"pair": [a, b], "position_of_second_from_first": n, "position_of_first_from_second": D.pos_from(chart.sign(b), chart.sign(a)),
                            "class": D.POSITION_CLASS[n], "weight": wt})
    out.sort(key=lambda r: (-r["weight"], r["pair"]))
    return out


# ------------------------------------------------------------------------------------------ kartari
def _group(planet: str, members: list[str], school: str) -> dict:
    att = {m: D.attitude(planet, m, school) for m in members}
    if not members:
        state = "empty"
    elif all(v == "friend" for v in att.values()):
        state = "friends"
    elif all(v == "enemy" for v in att.values()):
        state = "enemies"
    elif all(v == "neutral" for v in att.values()):
        state = "neutral"
    else:
        state = "mixed"
    return {"planets": members, "attitudes": att, "state": state}


def kartari(chart: Chart, planet: str, opt: Opt) -> dict:
    s = chart.sign(planet)
    front = _group(planet, chart.in_sign((s + 1) % 12), opt.friendship)
    rear = _group(planet, chart.in_sign((s - 1) % 12), opt.friendship)
    seventh = _group(planet, chart.in_sign((s + 6) % 12), opt.friendship)
    fs, rs = front["state"], rear["state"]
    if fs == "empty" and rs == "empty":
        overall = "no planets in the 2nd or 12th (nothing adjoining)"
        tone = "none"
    elif {fs, rs} <= {"friends", "empty"}:
        overall = "friendly kartari" if fs == rs == "friends" else "partial support (friend on one side only)"
        tone = "support"
    elif {fs, rs} <= {"enemies", "empty"}:
        overall = "enemy kartari (damage to the karakatwas)" if fs == rs == "enemies" else "partial damage (enemy on one side only)"
        tone = "damage"
    else:
        overall = "mixed (friends and enemies, or neutral planets, around it)"
        tone = "mixed"
    support_positions = {2: front, 12: rear, 7: seventh,
                         5: _group(planet, chart.in_sign((s + 4) % 12), opt.friendship),
                         9: _group(planet, chart.in_sign((s + 8) % 12), opt.friendship)}
    friends_in_set = {n: g["planets"] for n, g in support_positions.items() if any(v == "friend" for v in g["attitudes"].values())}
    seventh_flag = None
    if seventh["state"] in ("enemies", "mixed") and any(v == "enemy" for v in seventh["attitudes"].values()):
        seventh_flag = "enemy in the 7th: maximum damage position (BNN-K02)"
    elif seventh["state"] == "friends":
        seventh_flag = "friend in the 7th: supportive"
    dg = dignity(chart, planet, opt.node_dignity)
    notes = []
    near = [g for g in (front, rear, seventh) if g["planets"]]
    if dg["state"] == "exalted":
        if not near:
            notes.append("exalted but nothing in the 2nd, 7th or 12th: exaltation gives little (BNN-K04)")
        elif any(v == "enemy" for g in near for v in g["attitudes"].values()):
            notes.append("exalted with enemies around: exaltation results are restricted (BNN-K04)")
        else:
            notes.append("exalted with friends/neutrals around: exaltation can show its results (BNN-K04)")
    if dg["state"] == "debilitated":
        if any(v == "enemy" for g in near for v in g["attitudes"].values()):
            notes.append("debilitated with enemies around: bad results magnified (BNN-K05)")
        elif any(v == "friend" for g in near for v in g["attitudes"].values()):
            notes.append("debilitated with friends around: bad results reduced (BNN-K05)")
    return {"front_2nd": front, "rear_12th": rear, "seventh": seventh, "overall": overall, "tone": tone,
            "seventh_note": seventh_flag, "friend_in_2_12_7_5_9": friends_in_set,
            "has_friend_support": bool(friends_in_set),
            "friend_support_note": (None if friends_in_set else "no friendly planet in the 2nd, 12th, 7th, 5th or 9th: the planet cannot give good results by this rule (BNN-K03)"),
            "dignity_notes": notes, "rule_ids": ["BNN-K01", "BNN-K02", "BNN-K03", "BNN-K04", "BNN-K05"]}


# ------------------------------------------------------------------------------------------ node axis
def node_side(chart: Chart, planet: str) -> str:
    """'rahu_side' = from Rahu forward to Ketu; 'ketu_side' = from Ketu forward to Rahu; 'in_rahu_sign'/'in_ketu_sign' if sign-only."""
    chart.need("Rahu")
    pl = chart.placements[planet]
    if pl.lon is not None and chart.placements["Rahu"].lon is not None:
        off = (pl.lon - chart.placements["Rahu"].lon) % 360.0
        return "rahu_side" if off < 180.0 else "ketu_side"
    off = (pl.sign - chart.sign("Rahu")) % 12
    if off == 0:
        return "in_rahu_sign"
    if off == 6:
        return "in_ketu_sign"
    return "rahu_side" if off < 6 else "ketu_side"


def rk_axis(chart: Chart, pairs: Optional[list] = None, orb: float = 3.0) -> dict:
    chart.need("Rahu", "Ketu")
    base = [p for p in D.SEVEN if chart.has(p)]
    sides = {p: node_side(chart, p) for p in base}
    a = [p for p, s in sides.items() if s == "rahu_side"]
    b = [p for p, s in sides.items() if s == "ketu_side"]
    on = [p for p, s in sides.items() if s in ("in_rahu_sign", "in_ketu_sign")]
    lonely = None
    if len(a) == 1 and not b and not on:
        lonely = a[0]
    elif len(b) == 1 and not a and not on:
        lonely = b[0]
    elif len(a) == 1 and len(b) >= 2:
        lonely = a[0]
    elif len(b) == 1 and len(a) >= 2:
        lonely = b[0]
    all_one = (not a or not b) and not on and len(base) >= 7
    pairs = pairs or [("Sun", "Moon"), ("Jupiter", "Venus"), ("Venus", "Mars"), ("Jupiter", "Saturn"), ("Sun", "Saturn")]
    sep = []
    for x, y in pairs:
        if chart.has(x) and chart.has(y):
            sx, sy = sides[x], sides[y]
            sep.append({"pair": [x, y], "sides": [sx, sy], "separated": {sx, sy} == {"rahu_side", "ketu_side"}})
    out = {"rahu_sign": sname(chart.sign("Rahu")), "ketu_sign": sname(chart.sign("Ketu")), "rahu_side": a, "ketu_side": b,
           "in_node_signs_sign_only": on, "all_planets_on_one_side": all_one,
           "lonely_planet": lonely,
           "lonely_note": (("%s stands alone on one side of the Rahu-Ketu axis (Rao chart 60 reading: wandering, impediments in education, foreign link)" % lonely) if lonely else None),
           "separated_pairs": sep, "rule_ids": ["BNN-N01", "BNN-N02"]}
    if chart.has_degrees:
        out["degree_school"] = node_degree_notes(chart, orb)
    return out


def node_degree_notes(chart: Chart, orb: float = 3.0) -> dict:
    """Source S6 (Selva Ganesh, Saptarishis): planets within about 3 degrees of Rahu/Ketu suffer; near Jupiter prosper;
    a planet at the midpoint of the axis loses beneficence. School-specific; heuristic."""
    r = chart.placements["Rahu"].lon
    k = chart.placements["Ketu"].lon
    near_nodes, near_jup, mid = [], [], []
    for p in D.SEVEN:
        if not chart.has(p):
            continue
        lon = chart.placements[p].lon
        dn = min(abs(A.angle_diff(lon, r)), abs(A.angle_diff(lon, k)))
        if dn <= orb:
            near_nodes.append({"planet": p, "orb_deg": round(dn, 2)})
        if p != "Jupiter" and chart.has("Jupiter"):
            dj = abs(A.angle_diff(lon, chart.placements["Jupiter"].lon))
            if dj <= orb:
                near_jup.append({"planet": p, "orb_deg": round(dj, 2)})
        dm = min(abs(A.angle_diff(lon, (r + 90) % 360)), abs(A.angle_diff(lon, (r + 270) % 360)))
        if dm <= orb:
            mid.append({"planet": p, "orb_deg": round(dm, 2)})
    return {"orb_deg": orb, "near_rahu_or_ketu": near_nodes, "near_jupiter": near_jup, "near_axis_midpoint": mid,
            "rule_ids": ["BNN-N03"], "source": "S6", "tier": "B",
            "caution": "degree-school rule; the orb is the article's figure (about 3 degrees), not a measured threshold"}


# ------------------------------------------------------------------------------------------ movement
def _gap(chart: Chart, p: str, q: str, direction: int) -> Optional[float]:
    lp, lq = chart.placements[p].lon, chart.placements[q].lon
    if lp is None or lq is None:
        return None
    return round(((lq - lp) * direction) % 360.0, 3)


def movement(chart: Chart) -> dict:
    """Which planets each planet is moving toward: direct planets move to the next sign, retrograde ones and the nodes to the previous."""
    out = {}
    for p in chart.planets:
        pl = chart.placements[p]
        d = -1 if pl.retro else 1
        target = (pl.sign + d) % 12
        toward = [{"planet": q, "sign": sname(target), "gap_deg": _gap(chart, p, q, d)} for q in chart.in_sign(target)]
        same = []
        for q in chart.in_sign(pl.sign, exclude=(p,)):
            g = _gap(chart, p, q, d)
            if g is None:
                same.append({"planet": q, "order": "unknown (no degrees)"})
            elif g < 30:
                same.append({"planet": q, "order": "ahead in its direction of motion", "gap_deg": g})
        out[p] = {"direction": "retrograde (toward the previous sign)" if d < 0 else "direct (toward the next sign)",
                  "moving_toward_sign": sname(target), "moving_toward": toward, "same_sign_ahead": same}
    approach = {"toward_ketu": [], "toward_rahu": []}
    for p in chart.planets:
        if p in D.NODES:
            continue
        for node, key in (("Ketu", "toward_ketu"), ("Rahu", "toward_rahu")):
            if chart.has(node) and any(t["planet"] == node for t in out[p]["moving_toward"]):
                approach[key].append({"planet": p, "gap_deg": next(t["gap_deg"] for t in out[p]["moving_toward"] if t["planet"] == node)})
    return {"per_planet": out, "approaching_nodes": approach,
            "retro_enemy_note": "A retrograde enemy in the 2nd of a planet moves toward it (speeds the effect); in the 12th it moves away (BNN-D01).",
            "rule_ids": ["BNN-D01", "BNN-D02", "BNN-D03", "BNN-D04"]}


# ------------------------------------------------------------------------------------------ sequences
def sequence(chart: Chart, planet: str) -> dict:
    """Planets in zodiac order starting from `planet`'s sign. offset 0 = same sign; offset 11 = the sign behind."""
    s = chart.sign(planet)
    groups = []
    for k in range(12):
        sign = (s + k) % 12
        members = chart.in_sign(sign, exclude=(planet,))
        if k == 0 and chart.placements[planet].lon is not None:
            lp = chart.placements[planet].lon
            ahead = [q for q in members if chart.placements[q].lon > lp]
            behind = [q for q in members if chart.placements[q].lon <= lp]
            members = sorted(ahead, key=lambda q: chart.placements[q].lon)
            groups.append({"offset": 0, "sign": sname(sign), "planets": members, "same_sign_behind_by_degree": behind})
            continue
        if chart.has_degrees:
            members = sorted(members, key=lambda q: chart.placements[q].lon)
        groups.append({"offset": k, "sign": sname(sign), "planets": members})
    flat = []
    for g in groups:
        for q in g["planets"]:
            flat.append({"planet": q, "offset_signs": g["offset"], "sign": g["sign"]})
    behind_sign = groups[11]["planets"]
    behind_real = [q for q in behind_sign if q not in D.NODES]
    return {"planet": planet, "sign": sname(s), "groups": groups, "ahead_order": flat,
            "planets_in_sign_behind": behind_sign, "planets_in_sign_behind_excluding_nodes": behind_real,
            "no_planet_behind": not behind_real,
            "rule_ids": ["BNN-Q01"]}


# ------------------------------------------------------------------------------------------ pair themes
_PAIR_NOTES = {
    frozenset(["Saturn", "Rahu", "Venus"]): ("arts / film / media signature when the three are linked (Subramanya example)", "S3"),
    frozenset(["Jupiter", "Saturn"]): ("Jupiter = free will, Saturn = fate: close together the native rises early; in 6/8 or 2/12 a sudden fall; opposed, not good for health", "S2"),
    frozenset(["Sun", "Saturn"]): ("government link (Rao charts 5, 27: Sun-Saturn indicates Government); also friction, both are enemies of each other", "S1x"),
    frozenset(["Saturn", "Mars"]): ("machinery / technical profession; obstructions in getting a job when they are in conjunction (Rao charts 9, 61); enemies", "S1x"),
    frozenset(["Saturn", "Ketu"]): ("start of life difficult; religion, medicine, law or machinery fields (Rao charts 50, 52, 53)", "S1x"),
    frozenset(["Saturn", "Mercury"]): ("mercantile / accounts / educational-institution work (Rao charts 1, 56, 48)", "S1x"),
    frozenset(["Saturn", "Venus"]): ("finance, treasury, drinks or costly goods (Rao charts 16, 84)", "S1x"),
    frozenset(["Jupiter", "Ketu"]): ("soft, devotional, spiritual leaning (Rao charts 42, 94)", "S1x"),
    frozenset(["Mars", "Mercury"]): ("educational breaks and trials; Mercury shares a sign with an enemy (Rao charts 20, 40)", "S1x"),
    frozenset(["Mercury", "Ketu"]): ("sharp intellect with worry; may hold learning in religion or medicine (Rao charts 79, 81)", "S1x"),
    frozenset(["Sun", "Ketu"]): ("father in a decent government or learned position (Rao charts 76, 90)", "S1x"),
    frozenset(["Moon", "Rahu"]): ("mother's health or temper under strain (Rao charts 70, 76)", "S1x"),
    frozenset(["Moon", "Saturn"]): ("trouble in the education career when near Mercury (Rao chart 85)", "S1x"),
    frozenset(["Mars", "Rahu"]): ("bravery, dogged and daring nature (Rao chart 8, 3)", "S1x"),
    frozenset(["Venus", "Mercury"]): ("learned, keen intellect, trade in costly goods (Rao charts 26, 50, 86)", "S1x"),
    frozenset(["Jupiter", "Venus"]): ("enemies in Rao's charts: strain on the relationship the two stand for (Rao chart 3, 18)", "S1x"),
    frozenset(["Sun", "Venus"]): ("father with wealth or government favour; enemies in the Nadi table (Rao charts 1, 11)", "S1x"),
}


# Tier C (S13, S7): consistent with the karakatwas; used only as extra notes, never to override a tier A/B note.
_PAIR_NOTES_C = {
    frozenset(["Saturn", "Jupiter"]): ("law, banking, advisory or teaching fields", "S13"),
    frozenset(["Saturn", "Rahu"]): ("foreign trade, technology, speculation or other unconventional fields", "S13"),
    frozenset(["Saturn", "Moon"]): ("public-facing, hospitality, liquids or property-type work", "S13"),
    frozenset(["Saturn", "Venus"]): ("arts, design, luxury or entertainment sectors", "S13"),
    frozenset(["Saturn", "Ketu"]): ("research, medicine or spiritual work", "S13"),
    frozenset(["Venus", "Rahu"]): ("income, relationships and media/cinema themes are taught for this pair (course topic list; no rule text read)", "S7"),
    frozenset(["Venus", "Ketu"]): ("income, relationships and spirituality themes are taught for this pair (course topic list; no rule text read)", "S7"),
}


def pair_themes(chart: Chart, opt: Opt, min_weight: float = 15, planets: Optional[list] = None) -> list[dict]:
    out = []
    ps = chart.planets
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if planets and a not in planets and b not in planets:
                continue
            n = D.pos_from(chart.sign(a), chart.sign(b))
            wt = eff_weight(opt, a, b, n)
            if wt < min_weight or wt == 0:
                continue
            note = _PAIR_NOTES.get(frozenset([a, b]))
            extra = _PAIR_NOTES_C.get(frozenset([a, b]))
            ta, tb = D.PLANET_THEMES[a], D.PLANET_THEMES[b]
            out.append({
                "pair": [a, b], "position_of_second_from_first": n, "class": D.POSITION_CLASS[n], "weight": wt,
                "attitudes": {"%s_to_%s" % (a, b): D.attitude(a, b, opt.friendship), "%s_to_%s" % (b, a): D.attitude(b, a, opt.friendship)},
                "documented_note": ({"text": note[0], "source": note[1], "tier": D.SOURCES[note[1]]["tier"]} if note else None),
                "extra_tier_c_note": ({"text": extra[0], "source": extra[1], "tier": D.SOURCES[extra[1]]["tier"]} if extra else None),
                "composed_karakatwas": {"work_fields": ta["work_fields"][:3] + tb["work_fields"][:3],
                                        "relations": [r[0] for r in D.RELATION_KARAKAS if r[1] in (a, b)],
                                        "body": ta["body"][:2] + tb["body"][:2]},
                "rule_ids": ["BNN-F09"]})
    out.sort(key=lambda r: (-r["weight"], r["pair"]))
    return out


# ------------------------------------------------------------------------------------------ reading a planet
def read_planet(chart: Chart, planet: str, opt: Opt, jupiter_transit_sign: Optional[int] = None) -> dict:
    """Rao's five factors plus the Basic Rules checks, for one planet."""
    base = chart
    chart = working(chart, opt)
    s = chart.sign(planet)
    lord = D.SIGN_LORD[s]
    lord_info = {"lord": lord}
    if lord == planet:
        lord_info["position"] = "the planet is in its own sign"
    elif chart.has(lord):
        n = D.pos_from(s, chart.sign(lord))
        lord_info.update({"lord_sign": sname(chart.sign(lord)), "lord_position_from_planet": n,
                          "class": D.POSITION_CLASS[n], "lord_dignity": dignity(chart, lord, opt.node_dignity)["state"],
                          "attitude": D.attitude(planet, lord, opt.friendship)})
    ex = [p for p in parivartana(base) if planet in p["planets"]]
    rel = relations(chart, planet, opt)
    by_pos = {n: [r["planet"] for r in rel if r["position_from"] == n] for n in (1, 2, 3, 5, 7, 9, 11, 12)}
    kt = kartari(chart, planet, opt)
    out = {
        "planet": planet, "sign": sname(s), "sign_number": s + 1,
        "degree": (None if chart.placements[planet].lon is None else A.dms(chart.placements[planet].deg)),
        "retrograde": chart.retro(planet),
        "dignity": dignity(chart, planet, opt.node_dignity),
        "sign_lord_factor": lord_info,
        "same_sign_planets": by_pos[1],
        "front_2nd": by_pos[2], "rear_12th": by_pos[12], "seventh": by_pos[7],
        "trine_5th": by_pos[5], "trine_9th": by_pos[9], "third": by_pos[3], "eleventh": by_pos[11],
        "parivartana": ex or None,
        "rahu_ketu_side": (node_side(chart, planet) if chart.has("Rahu") and planet not in D.NODES else None),
        "relations": rel,
        "kartari": kt,
        "themes": D.PLANET_THEMES[planet],
        "relation_karakatwas": [{"relation": r[0], "note": r[3], "source": r[2], "tier": D.SOURCES[r[2]]["tier"]} for r in D.RELATION_KARAKAS if r[1] == planet],
        "options_used": opt.as_dict(),
        "rule_ids": ["BNN-F01", "BNN-F02", "BNN-F03", "BNN-K01", "BNN-K02", "BNN-K03"],
    }
    if jupiter_transit_sign is not None:
        n = D.pos_from(s, jupiter_transit_sign)
        out["jupiter_transit"] = {"sign": sname(jupiter_transit_sign), "position_from_planet": n, "class": D.POSITION_CLASS[n],
                                  "linked": n in D.RELATED_POSITIONS}
    if opt.use_parivartana:
        out["note"] = "exchange pairs were swapped before reading (BNN-P01); degrees of swapped planets are unknown"
    return out


def summary_line(r: dict) -> str:
    bits = ["%s in %s" % (r["planet"], r["sign"])]
    if r["same_sign_planets"]:
        bits.append("with " + ", ".join(r["same_sign_planets"]))
    if r["front_2nd"]:
        bits.append("2nd: " + ", ".join(r["front_2nd"]))
    if r["rear_12th"]:
        bits.append("12th: " + ", ".join(r["rear_12th"]))
    if r["seventh"]:
        bits.append("7th: " + ", ".join(r["seventh"]))
    bits.append(r["kartari"]["overall"])
    return "; ".join(bits)


def describe_chart(chart: Chart, opt: Opt) -> dict:
    rows = []
    for p in chart.planets:
        pl = chart.placements[p]
        d = dignity(chart, p, opt.node_dignity)
        row = {"planet": p, "sign": sname(pl.sign), "sign_number": pl.sign + 1, "retrograde": pl.retro,
               "dignity": d["state"], "sign_lord": d["sign_lord"],
               "sign_lord_attitude": sign_lord_attitude(p, pl.sign, opt.friendship), "modality": D.MODALITY[pl.sign],
               "element": D.ELEMENT[pl.sign]}
        row["sign_gender"] = D.SIGN_GENDER[pl.sign]
        if pl.lon is not None:
            row.update({"longitude": round(pl.lon, 4), "degree_in_sign": A.dms(pl.deg), "nakshatra": A.nakshatra_of(pl.lon)})
            if pl.speed is not None:
                row["speed_deg_per_day"] = round(pl.speed, 4)
                if p in D.STATIONARY_SPEED:
                    row["stationary"] = abs(pl.speed) < D.STATIONARY_SPEED[p]
            if chart.has("Sun") and chart.placements["Sun"].lon is not None and p not in ("Sun",) + tuple(D.NODES):
                dist = abs(A.angle_diff(pl.lon, chart.placements["Sun"].lon))
                row["distance_from_sun_deg"] = round(dist, 2)
                row["combust"] = dist <= D.COMBUST_ORB[p]
        rows.append(row)
    return {"planets": rows, "signs": {sname(i): chart.in_sign(i) for i in range(12) if chart.in_sign(i)},
            "parivartana": parivartana(chart) or None}
