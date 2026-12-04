"""Prashna judgement engine.

Every conclusion is a list of `Evidence` items (factor, signed weight, note, source) so the reasoning is visible and
can be disputed. The weights are a transparent heuristic scale chosen for this server: they are NOT classical
numbers. The classical content is in the rules (which factor, which direction); the sum only orders the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional

import arudha as R
import astro as A
import data as D
import qtypes as Q
import tajika as T


@dataclass
class Ev:
    factor: str
    weight: float
    note: str
    source: str = "traditional"

    def d(self) -> dict[str, Any]:
        return asdict(self)


def lean(score: float) -> str:
    """Absolute fallback labels (used only when no calibration table exists for the question type)."""
    if score >= 5:
        return "strongly favourable"
    if score >= 2:
        return "favourable"
    if score > -2:
        return "mixed / uncertain"
    if score > -5:
        return "unfavourable"
    return "strongly unfavourable"


def percentile_of(qtype: str, score: float) -> Optional[float]:
    """Percentage of random charts (calibration.py) whose score for this question type is below `score`."""
    try:
        from calibration import QUANTILES
    except Exception:
        return None
    q = QUANTILES.get(qtype)
    if not q:
        return None
    if score <= q[0]:
        return 0.0
    if score >= q[-1]:
        return 100.0
    for i in range(len(q) - 1):
        if q[i] <= score <= q[i + 1]:
            span = q[i + 1] - q[i]
            frac = 0.0 if span == 0 else (score - q[i]) / span
            return round(5.0 * (i + frac), 1)
    return None


def lean_from_percentile(p: float) -> str:
    if p >= 90:
        return "strongly favourable"
    if p >= 70:
        return "favourable"
    if p > 30:
        return "mixed / uncertain"
    if p > 10:
        return "unfavourable"
    return "strongly unfavourable"


# ------------------------------------------------------------------------------------ reference sign
def reference_sign(ch: A.Chart, reference: str = "udaya", arudha_sign: Optional[int] = None,
                   relation: Optional[str] = None) -> tuple[int, str]:
    """Sign used as the 'lagna' of the matter. A relation (e.g. 'father') switches to the derived-house method:
    that relation's house is taken as the lagna for the matter that concerns that person."""
    ref = reference.strip().lower()
    if ref == "udaya":
        base, label = ch.lagna_sign, "Udaya Lagna"
    elif ref == "arudha":
        if arudha_sign is None:
            raise A.PrashnaError("reference='arudha' needs `arudha_sign` (name or 1-12 index).")
        base, label = arudha_sign, "Arudha"
    elif ref == "moon":
        base, label = ch.p("Moon").sign, "Moon (Chandra Lagna)"
    else:
        raise A.PrashnaError("reference must be 'udaya', 'arudha' or 'moon'.")
    if relation:
        key = relation.strip().lower().replace(" ", "_")
        if key not in Q.RELATION_HOUSE:
            raise A.PrashnaError(f"Unknown relation '{relation}'. Known: {sorted(Q.RELATION_HOUSE)}")
        h = Q.RELATION_HOUSE[key]
        return (base + h - 1) % 12, f"{label} -> house {h} for the {key} (derived-house method)"
    return base, label


# ------------------------------------------------------------------------------------ building blocks
def _house(ch: A.Chart, planet: str, ref: int) -> int:
    return D.house_of(ch.p(planet).sign, ref)


def lord_evidence(ch: A.Chart, ref: int, house: int, label: str) -> list[Ev]:
    lord = D.SIGN_LORDS[(ref + house - 1) % 12]
    b = ch.p(lord)
    h = D.house_of(b.sign, ref)
    st = A.strength(ch, lord, ref)
    w = round((st["score"] - 5.0) * 0.4, 2)
    notes = f"{lord} (lord of house {house}) in {D.SIGN_NAMES[b.sign]}, house {h}; strength {st['score']}/10 ({'; '.join(st['notes'][:3])})"
    return [Ev(f"{label} lord {lord}", w, notes, "Prasna Marga / Parashara: the lord's dignity and placement")]


def occupant_evidence(ch: A.Chart, ref: int, house: int, label: str) -> list[Ev]:
    s = (ref + house - 1) % 12
    out = []
    occ = [n for n, b in ch.planets.items() if b.sign == s]
    for n in occ:
        if n in ("Jupiter", "Venus") or (n == "Mercury" and A.is_benefic(ch, "Mercury")) or (n == "Moon" and A.ch_moon_waxing(ch)):
            out.append(Ev(f"{n} in {label}", 1.0, f"benefic {n} occupies house {house}", "Parashara"))
        elif n in D.MALEFICS or n == "Moon":
            if house in D.UPACHAYA:
                out.append(Ev(f"{n} in {label}", 0.5, f"malefic {n} in an upachaya house ({house}) does well", "Parashara"))
            else:
                out.append(Ev(f"{n} in {label}", -1.0, f"malefic {n} occupies house {house}", "Parashara"))
    for n in A.aspects_on_sign(ch, s):
        if n in ("Jupiter", "Venus") or (n == "Mercury" and A.is_benefic(ch, "Mercury")):
            out.append(Ev(f"{n} aspects {label}", 0.5, f"benefic aspect on house {house}", "Parashara"))
        elif n in ("Saturn", "Mars", "Rahu", "Ketu", "Sun"):
            if house not in D.UPACHAYA:
                out.append(Ev(f"{n} aspects {label}", -0.5, f"malefic aspect on house {house}", "Parashara"))
    return out


def moon_evidence(ch: A.Chart, ref: int, rule: str = "half_sum") -> list[Ev]:
    """The Moon is the mind of the querist and the universal witness of a Prashna (Prasna Marga; Tajika)."""
    m = ch.p("Moon")
    h = D.house_of(m.sign, ref)
    out = []
    if h in D.KENDRA + [5, 9]:
        out.append(Ev("Moon placement", 1.0, f"Moon in house {h} (kendra/trikona)", "Prasna Marga"))
    elif h in D.DUSTHANA:
        out.append(Ev("Moon placement", -1.5, f"Moon in house {h} (dusthana)", "Prasna Marga"))
    dig = m.dignity.get("state")
    if dig in ("exalted", "own"):
        out.append(Ev("Moon dignity", 1.0, f"Moon {dig}", "Parashara"))
    elif dig == "debilitated":
        out.append(Ev("Moon dignity", -1.0, "Moon debilitated", "Parashara"))
    if A.ch_moon_waxing(ch):
        out.append(Ev("Moon phase", 0.5, "waxing Moon (bright half)", "Prasna Marga"))
    else:
        out.append(Ev("Moon phase", -0.5, "waning Moon (dark half)", "Prasna Marga"))
    mr = T.moon_relations(ch, rule)
    if mr["applying"]:
        first = mr["applying"][0]
        good = first["planet"] in ("Jupiter", "Venus", "Mercury", "Sun") and first["kind"] != "hostile"
        bad = first["planet"] in ("Saturn", "Mars") or first["kind"] == "hostile"
        w = 1.0 if good and not bad else -1.0 if bad and not good else 0.0
        out.append(Ev("Moon's next Ithasala", w, f"Moon applies to {first['planet']} ({first['aspect']}, "
                      f"{first['degrees_to_perfect']}° to go)", "Tajika Neelakantha: the Moon carries the matter"))
    else:
        out.append(Ev("Moon void (Tajika)", -1.0, "the Moon has no applying link to any planet: no support for the matter",
                      "Tajika Neelakantha"))
    # Moon afflicted by conjunction/aspect of Saturn, Mars, Rahu, Ketu
    mal = [x for x in A.planet_aspects(ch, "Moon") if x in ("Saturn", "Mars", "Rahu", "Ketu")]
    mal += [n for n, b in ch.planets.items() if n in ("Saturn", "Mars", "Rahu", "Ketu") and b.sign == m.sign]
    if mal:
        out.append(Ev("Moon afflicted", -1.0, f"Moon joined/aspected by {sorted(set(mal))}", "Parashara"))
    return out


def radicality(ch: A.Chart) -> list[dict[str, Any]]:
    """Sincerity of the question and fitness of the chart. Conditions from Prasna Tantra (Prashna Vichara, 'About the
    Querist'), read with Tajika aspects:
      insincere: (a) Moon in the Lagna, Saturn in a kendra and Mercury combust; (b) Mars and Mercury aspect the Moon in
      the Lagna; (c) a malefic joins the Lagna; (d) Jupiter or Mercury cast a hostile aspect on the 7th lord.
      sincere: (a) a benefic joins the Lagna; (b) Mars, or the full Moon and Jupiter, aspect the Lagna; (c) Jupiter or
      Mercury cast a friendly aspect on the 7th lord."""
    out = []
    lag = ch.lagna_sign
    moon = ch.p("Moon")
    occ_l = [n for n, b in ch.planets.items() if b.sign == lag]

    def tk(p: str, sign: int) -> str:
        return T.tajika_aspect(ch.p(p).sign, sign)["kind"]

    ins_a = moon.sign == lag and D.house_of(ch.p("Saturn").sign, lag) in D.KENDRA and ch.p("Mercury").combust
    ins_b = moon.sign == lag and tk("Mars", moon.sign) in ("friendly", "hostile") and tk("Mercury", moon.sign) in ("friendly", "hostile")
    mal_in = [n for n in occ_l if n in D.MALEFICS]
    seventh = ch.lord_of_house(7)
    ins_d = any(tk(p, ch.p(seventh).sign) == "hostile" for p in ("Jupiter", "Mercury") if p != seventh)
    out.append({"check": "insincere (a): Moon in Lagna, Saturn in a kendra, Mercury combust", "flag": bool(ins_a), "source": "Prasna Tantra"})
    out.append({"check": "insincere (b): Mars and Mercury both aspect the Moon in the Lagna", "flag": bool(ins_b), "source": "Prasna Tantra"})
    out.append({"check": "insincere (c): a malefic joins the Lagna", "flag": bool(mal_in), "detail": mal_in, "source": "Prasna Tantra"})
    out.append({"check": "insincere (d): Jupiter or Mercury hostile to the 7th lord", "flag": bool(ins_d), "source": "Prasna Tantra"})
    ben_in = [n for n in occ_l if n in ("Jupiter", "Venus") or (n == "Mercury" and A.is_benefic(ch, "Mercury")) or (n == "Moon" and A.ch_moon_waxing(ch))]
    full_moon = A.norm360(moon.lon - ch.p("Sun").lon) > 150.0 and A.norm360(moon.lon - ch.p("Sun").lon) < 210.0
    sin_b = tk("Mars", lag) in ("friendly", "hostile") or (full_moon and tk("Jupiter", lag) in ("friendly", "hostile"))
    sin_c = any(tk(p, ch.p(seventh).sign) == "friendly" for p in ("Jupiter", "Mercury") if p != seventh)
    out.append({"check": "sincere (a): a benefic joins the Lagna", "flag": bool(ben_in), "detail": ben_in, "source": "Prasna Tantra"})
    out.append({"check": "sincere (b): Mars (or the full Moon with Jupiter) aspects the Lagna", "flag": bool(sin_b), "source": "Prasna Tantra"})
    out.append({"check": "sincere (c): Jupiter or Mercury friendly to the 7th lord", "flag": bool(sin_c), "source": "Prasna Tantra"})
    dg = A.deg_in_sign(ch.lagna)
    out.append({"check": f"Lagna at {dg:.1f}° of its sign", "flag": dg < 1.0 or dg > 29.0,
                "note": "a Lagna in the first or last degree of a sign is a junction position; many astrologers distrust such a Prashna lagna (traditional caution)",
                "source": "traditional"})
    out.append({"check": "Moon at a sign junction (first/last degrees)", "flag": A.deg_in_sign(moon.lon) > 29.0 or A.deg_in_sign(moon.lon) < 0.5,
                "source": "traditional"})
    return out


# ------------------------------------------------------------------------------------ generic analysis
def analyze(ch: A.Chart, qtype: str, reference: str = "udaya", arudha_sign: Optional[int] = None,
            relation: Optional[str] = None, orb_rule: str = "half_sum",
            houses_override: Optional[list[int]] = None, querist_gender: Optional[str] = None) -> dict[str, Any]:
    qt = Q.resolve_qtype(qtype)
    spec = Q.QTYPES[qt]
    ref, ref_label = reference_sign(ch, reference, arudha_sign, relation)
    houses = houses_override or spec["houses"]
    karya = houses[0]
    ev: list[Ev] = []

    # 1. Lagna and its lord (the querist / the person concerned)
    ev += lord_evidence(ch, ref, 1, "Lagna")
    ev += occupant_evidence(ch, ref, 1, "Lagna")
    mode = D.SIGN_MODE[ref]
    if spec["wants_change"]:
        w = {"movable": 0.5, "fixed": -0.5, "dual": 0.0}[mode]
        ev.append(Ev("Lagna mode", w, f"{mode} Lagna: " + {"movable": "change/the desired movement is likely",
                                                          "fixed": "things stay as they are; the matter is slow to change",
                                                          "dual": "success after effort / a mixed outcome"}[mode],
                     "Prasna Marga on movable/fixed/dual Lagnas"))
    # 2. The matter's houses and lords
    for h in houses:
        ev += lord_evidence(ch, ref, h, f"house {h}")
        ev += occupant_evidence(ch, ref, h, f"house {h}")
    # lord exchange / mutual placement between Lagna lord and karya lord
    L = D.SIGN_LORDS[ref]
    K = D.SIGN_LORDS[(ref + karya - 1) % 12]
    if L != K:
        hl, hk = _house(ch, L, ref), _house(ch, K, ref)
        if hl == karya and hk == 1:
            ev.append(Ev("Parivartana", 2.0, f"{L} and {K} exchange houses: querist and matter are united", "Parashara/Prasna Marga"))
        elif ch.p(L).sign == ch.p(K).sign:
            ev.append(Ev("Lagnesha with Karyesha", 1.0, f"{L} and {K} occupy the same sign", "Prasna Marga"))
    # 3. Karakas
    for k in spec["karakas"]:
        if k in ("Rahu", "Ketu"):
            continue
        st = A.strength(ch, k, ref)
        ev.append(Ev(f"Karaka {k}", round((st["score"] - 5.0) * 0.2, 2),
                     f"{k} strength {st['score']}/10 ({'; '.join(st['notes'][:2])})", "natural karaka"))
    # 4. Moon
    ev += moon_evidence(ch, ref, orb_rule)
    # 5. Tajika yogas between Lagnesha and Karyesha
    tj = T.sixteen_yogas(ch, L, K, orb_rule)
    formed = [y for y in tj["yogas"] if y["formed"]]
    tot = max(-4.0, min(4.0, sum(y["weight"] for y in formed)))
    for y in formed:
        ev.append(Ev(f"Tajika: {y['yoga']}", y["weight"], y["detail"], "Tajika Neelakantha / Prasna Tantra"))
    # 6. Udaya-Arudha relation
    rel = None
    if arudha_sign is not None and reference == "udaya":
        rel = R.udaya_arudha_relation(ch.lagna_sign, arudha_sign)
        ev.append(Ev("Udaya-Arudha relation", 1.0 if rel["favourable"] else -0.5, rel["reading"], rel["source"]))
    # 7. Handler extras
    extras: dict[str, Any] = {}
    handler = spec.get("handler")
    if handler:
        fn = HANDLERS.get(handler)
        if fn:
            hx, hev = fn(ch, ref, orb_rule, querist_gender=querist_gender)
            extras[handler] = hx
            ev += hev
    score = round(sum(e.weight for e in ev), 2)
    ev_sorted = sorted(ev, key=lambda e: -abs(e.weight))
    pct = percentile_of(qt, score)
    return {
        "question_type": qt, "label": spec["label"], "reference": ref_label,
        "reference_sign": D.SIGN_NAMES[ref], "houses_examined": houses, "karya_house": karya,
        "lagnesha": L, "karyesha": K, "score": score,
        "percentile": pct, "lean": lean_from_percentile(pct) if pct is not None else lean(score),
        "lean_basis": ("percentile of the raw score among 1200 random charts for this question type (calibration.py): "
                       ">=90 strongly favourable, 70-90 favourable, 30-70 mixed, 10-30 unfavourable, <10 strongly unfavourable")
                      if pct is not None else "absolute thresholds on the raw score (no calibration table)",
        "evidence": [e.d() for e in ev_sorted],
        "tajika": {"pair": tj["pair"], "formed_yogas": [{"yoga": y["yoga"], "weight": y["weight"], "detail": y["detail"],
                                                          "meaning": y["meaning"]} for y in formed],
                   "moon": tj["moon"]},
        "udaya_arudha": rel, "handler_results": extras, "radicality": radicality(ch),
        "how_to_read": ("Raw scores run negative on average (many small cautions), so the label is a percentile against random charts. Weights are a transparent ordering heuristic, not classical numbers. Read the evidence list: the "
                        "Lagna lord/Karyesha relation (Tajika), the Moon, and the karya house usually decide; a strong "
                        "contrary Moon or an Ithasala/Easarapha overrides small positives."),
        "caveat": spec.get("note", ""),
    }


# ------------------------------------------------------------------------------------ handlers
def _is_odd_sign(s: int) -> bool:
    return s % 2 == 0


def _hlp_strong_moon(ch: A.Chart) -> bool:
    m = ch.p("Moon")
    return m.dignity.get("state") in ("exalted", "own", "moolatrikona", "friend sign") and A.ch_moon_waxing(ch)


def handle_lost(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    moon = ch.p("Moon")
    mh = D.house_of(moon.sign, ref)
    lord_moon = D.SIGN_LORDS[moon.sign]
    # recovery rules
    if lord_moon != "Moon" and lord_moon in A.planet_aspects(ch, "Moon"):
        ev.append(Ev("Moon aspected by its sign lord", 2.0,
                     f"Moon in {D.SIGN_NAMES[moon.sign]} is aspected by its lord {lord_moon}: the lost article is recovered",
                     "Prashna Chandeshwar / Shatpanchashika"))
    # Mercury-Moon mutual aspect in kendra
    merc = ch.p("Mercury")
    mh2 = D.house_of(merc.sign, ref)
    if mh in D.KENDRA and mh2 in D.KENDRA and (D.count_from(moon.sign, merc.sign) == 7 or merc.sign == moon.sign):
        ev.append(Ev("Mercury and Moon in kendras", 2.0, "Mercury and the Moon aspect each other from kendras: the article is found",
                     "Prasna Marga (stolen/lost article yogas, via Astrobix)"))
    seventh_lord = D.SIGN_LORDS[(ref + 6) % 12]
    if mh == 7 and _hlp_strong_moon(ch):
        ev.append(Ev("Strong Moon in the 7th", -2.0, "a strong, auspicious Moon in the 7th: the article will not be found", "Prasna Marga"))
    sun_sign = ch.p("Sun").sign
    if moon.sign == sun_sign or ch.p(seventh_lord).sign == sun_sign:
        ev.append(Ev("Moon or 7th lord with the Sun", -2.0, "the Moon or the 7th lord is conjunct the Sun: not found", "Prasna Marga"))
    third_mal = [n for n in ch.occupants(3, ref) if n in D.MALEFICS]
    fifth_ben = [n for n in ch.occupants(5, ref) if n in ("Jupiter", "Venus", "Mercury")]
    if third_mal and fifth_ben:
        ev.append(Ev("Malefics in 3rd, benefics in 5th", 1.5, "the thief returns the property of his own accord", "Prasna Marga"))
    second_lord = D.SIGN_LORDS[(ref + 1) % 12]
    h2 = _house(ch, second_lord, ref)
    if h2 in (1, 2, 4, 7, 10, 11):
        ev.append(Ev("2nd lord placement", 1.0, f"lord of possessions ({second_lord}) in house {h2}: recoverable", "astrosight/Prasna Marga"))
    elif h2 in D.DUSTHANA:
        ev.append(Ev("2nd lord placement", -1.5, f"lord of possessions ({second_lord}) in house {h2}: hard to recover or lost for good",
                     "astrosight/Prasna Marga"))
    # direction
    dirs: dict[str, Any] = {}
    moon_dir = {1: "East", 10: "South", 7: "West", 4: "North"}
    dirs["by_moon_kendra"] = moon_dir.get(mh)
    dirs["moon_house"] = mh
    dirs["by_lagna_sign"] = D.SIGN_DIRECTION[ref]
    dirs["by_second_lord_sign"] = D.SIGN_DIRECTION[ch.p(second_lord).sign]
    kendra_planets = [n for n, b in ch.planets.items() if D.house_of(b.sign, ref) in D.KENDRA]
    dirs["by_kendra_planets"] = {n: D.PLANET_INFO[n]["direction"] for n in kendra_planets}
    dirs["rule"] = ("Moon in the 1st: East; 10th: South; 7th: West; 4th: North (Prashna Chandeshwar). Otherwise read the "
                    "Lagna sign's quarter, the 2nd lord's sign, and the natural direction of the planet in a kendra "
                    "(Hora-vritti).")
    # distance & place
    dist = ("near (within the premises)" if h2 in D.KENDRA else "moderate" if h2 in (5, 9, 2, 11) else "far / out of reach")
    place = {"fire": "near heat or fire: kitchen, hearth, a sunny or high place", "earth": "on the ground, in cupboards, boxes or fields",
             "air": "in an open, windy or upper place, among papers or clothing", "water": "near water: bathroom, well, tank, river or a damp place"}
    where = {"element_of_lagna": D.SIGN_ELEMENT[ref], "place_hint": place[D.SIGN_ELEMENT[ref]],
             "house_hint": ("4th house strong and 7th uninvolved: still within the querist's home" if
                            (len([n for n in ch.occupants(4, ref) if n in ("Jupiter", "Venus", "Moon", "Mercury")]) > 0 and not ch.occupants(7, ref))
                            else "see the houses occupied by the Moon and the 2nd lord"),
             "distance": dist}
    # thief
    lag_mode = D.SIGN_MODE[ref]
    nav = A.navamsa_sign(ch.lagna)
    vargottama = nav == ch.lagna_sign
    nav_mode = D.SIGN_MODE[nav]
    if lag_mode == "fixed" or nav_mode == "fixed" or vargottama:
        who = "a close relative of the querist, or the article was simply misplaced by the querist himself"
    elif lag_mode == "movable":
        who = "an outsider"
    else:
        who = "the thief cannot be identified (dual Lagna)"
    seventh_occ = ch.occupants(7, ref)
    key = [n for n in seventh_occ if n in Q.PLANET_THIEF] or [seventh_lord]
    thief = {"type_by_lagna_and_navamsa": who, "lagna_mode": lag_mode, "navamsa_mode": nav_mode, "vargottama": vargottama,
             "thief_significators": key,
             "description_by_planet": {p: Q.PLANET_THIEF[p] for p in key},
             "thief_house_rule": f"The thief's dwelling is read from where the Moon stands relative to the Lagna: house {mh} from the Lagna",
             "thief_class_by_moon_sign_lord": f"lord of the Moon's sign is {lord_moon}: caste {D.PLANET_INFO[lord_moon]['caste']}",
             "gender_hint": ("male" if _is_odd_sign((ref + 6) % 12) else "female") + " (odd/even nature of the 7th sign)",
             "article_nature": Q.PLANET_THINGS.get(D.SIGN_LORDS[(ref + 1) % 12], ""),
             "source": "Prashna Chandeshwar (nashta/chora chapters); Shatpanchashika via 'Use of Navamsa in Horary Astrology'"}
    return {"direction": dirs, "location": where, "thief": thief}, ev


def sex_of_child(ch: A.Chart) -> dict[str, Any]:
    """Shatpanchashika tests for the sex of the child, with the full tally shown."""
    male, female, rows = 0, 0, []
    lag = ch.lagna_sign
    if _is_odd_sign(lag):
        male += 1
        rows.append("Lagna in an odd (male) sign: male")
    else:
        female += 1
        rows.append("Lagna in an even (female) sign: female")
    nv = A.navamsa_sign(ch.lagna)
    if _is_odd_sign(nv):
        male += 1
        rows.append("Lagna navamsa odd: male")
    else:
        female += 1
        rows.append("Lagna navamsa even: female")
    for p in ("Sun", "Jupiter", "Mars"):
        b = ch.p(p)
        if _is_odd_sign(b.sign) and _is_odd_sign(A.navamsa_sign(b.lon)):
            male += 1
            rows.append(f"{p} in an odd sign and odd navamsa: male")
        elif (not _is_odd_sign(b.sign)) and (not _is_odd_sign(A.navamsa_sign(b.lon))):
            female += 1
            rows.append(f"{p} in an even sign and even navamsa: female")
    for p in ("Moon", "Venus"):
        b = ch.p(p)
        if (not _is_odd_sign(b.sign)) and (not _is_odd_sign(A.navamsa_sign(b.lon))):
            female += 1
            rows.append(f"{p} in an even sign and even navamsa: female")
        elif _is_odd_sign(b.sign) and _is_odd_sign(A.navamsa_sign(b.lon)):
            male += 1
            rows.append(f"{p} in an odd sign and odd navamsa: male (weaker indication)")
    sat = ch.p("Saturn")
    if (not _is_odd_sign(sat.sign)) and (not _is_odd_sign(A.navamsa_sign(sat.lon))):
        female += 1
        rows.append("Saturn in an even sign and even division: a girl")
    elif _is_odd_sign(sat.sign) and _is_odd_sign(A.navamsa_sign(sat.lon)):
        male += 1
        rows.append("Saturn in an odd sign and odd division: a son")
    for p in ch.occupants(1, lag):
        if p in ("Sun", "Mars", "Jupiter", "Saturn"):
            male += 1
            rows.append(f"{p} in the Lagna: a son")
        elif p in ("Moon", "Venus", "Mercury"):
            female += 1
            rows.append(f"{p} in the Lagna: a daughter")
    res = "male" if male > female else "female" if female > male else "indeterminate"
    return {"indication": res, "male_points": male, "female_points": female, "tally": rows,
            "source": "Shatpanchashika (Prithuyashas) via Prashna Chandeshwar; Prasna Marga",
            "caveat": "Where both sides score evenly the chart does not decide; Prasna Marga also draws on Beeja/Kshetra sphutas and the Arudha."}


def handle_pregnancy(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    lord5 = D.SIGN_LORDS[(ref + 4) % 12]
    b5 = ch.p(lord5)
    nav5 = A.navamsa_sign(b5.lon)
    res: dict[str, Any] = {"fifth_lord": lord5, "fifth_lord_navamsa": D.SIGN_NAMES[nav5]}
    g = A.gulika_positions(ch)
    if g.get("available"):
        gl = g["end"]["longitude"]
        gh = D.house_of(A.sign_of(gl), b5.sign)  # Gulika counted from the 5th lord
        in_kendra = D.count_from(b5.sign, A.sign_of(gl)) in (1, 4, 7, 10)
        if (_is_odd_sign(b5.sign) or _is_odd_sign(nav5)) and in_kendra:
            ev.append(Ev("5th lord odd and in kendra to Mandi", 2.0, "5th lord in an odd sign/navamsa and in a kendra to Gulika/Mandi: pregnancy is indicated",
                         "Shatpanchashika via 'Use of Navamsa in Horary Astrology'"))
        res["gulika"] = g["end"]["position"]
    # Moon or Rahu occupy/aspect the navamsa sign of the 5th lord -> no pregnancy yet
    occ = [n for n in ("Moon", "Rahu") if ch.p(n).sign == nav5]
    asp = [n for n in A.aspects_on_sign(ch, nav5) if n in ("Moon", "Rahu")]
    if occ or asp:
        ev.append(Ev("Moon/Rahu on the 5th lord's navamsa sign", -2.0, "Moon or Rahu occupies/aspects the navamsa sign of the 5th lord: no sign of pregnancy so far",
                     "Shatpanchashika via 'Use of Navamsa in Horary Astrology'"))
    own_nav = [p for p in ("Sun", "Moon", "Mars", "Venus") if A.navamsa_sign(ch.p(p).lon) == D.OWN[p][0] or A.navamsa_sign(ch.p(p).lon) in D.OWN[p]]
    if own_nav:
        ev.append(Ev("Planets in own navamsa", 1.0, f"{own_nav} in their own navamsa: pregnancy indicated", "Shatpanchashika"))
    res["sex_of_child"] = sex_of_child(ch)
    # Beeja/Kshetra sphuta
    sun, ven, jup, moon, mars = (ch.p(x).lon for x in ("Sun", "Venus", "Jupiter", "Moon", "Mars"))
    beeja = A.norm360(sun + ven + jup)
    kshetra = A.norm360(moon + mars + jup)
    res["beeja_sphuta"] = {"position": A.fmt_lon(beeja), "odd_sign": _is_odd_sign(A.sign_of(beeja)),
                           "meaning": "husband's fertility; odd sign and odd navamsa is the favourable reading"}
    res["kshetra_sphuta"] = {"position": A.fmt_lon(kshetra), "odd_sign": not _is_odd_sign(A.sign_of(kshetra)),
                             "meaning": "wife's fertility; even sign and even navamsa is the favourable reading"}
    return res, ev


def handle_progeny(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    res = {}
    jup = ch.p("Jupiter")
    h = D.house_of(jup.sign, ref)
    if h in (1, 5, 9, 2, 11):
        ev.append(Ev("Jupiter placement", 1.0, f"Jupiter (putra karaka) in house {h}", "Parashara"))
    elif h in D.DUSTHANA:
        ev.append(Ev("Jupiter placement", -1.0, f"Jupiter in house {h}", "Parashara"))
    mal5 = [n for n in ch.occupants(5, ref) if n in D.MALEFICS]
    if mal5:
        ev.append(Ev("Malefic in the 5th", -1.5, f"{mal5} in the 5th: obstruction/miscarriage risk in traditional reading", "Prasna Marga"))
    res["pregnancy_and_sex"] = handle_pregnancy(ch, ref, rule)[0]
    return res, ev


def handle_marriage(ch: A.Chart, ref: int, rule: str, querist_gender: Optional[str] = None, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    moon, ven = ch.p("Moon"), ch.p("Venus")
    asp_l = A.aspects_on_sign(ch, ref)
    even = lambda s: not _is_odd_sign(s)  # noqa: E731
    res: dict[str, Any] = {}
    strong_mv = (moon.dignity.get("score", 0) >= 3 and ven.dignity.get("score", 0) >= 3)
    if even(moon.sign) and even(ven.sign) and even(A.navamsa_sign(moon.lon)) and even(A.navamsa_sign(ven.lon)) and strong_mv and \
            ("Moon" in asp_l or "Venus" in asp_l or moon.sign == ref or ven.sign == ref):
        ev.append(Ev("Strong Moon and Venus in even signs/navamsas on the Lagna", 2.5, "early marriage with the girl in view", "Shatpanchashika via 'Use of Navamsa in Horary Astrology'"))
    nav = A.navamsa_sign(ch.lagna)
    if even(nav) and "Venus" in asp_l and "Moon" in asp_l:
        ev.append(Ev("Lagna in even navamsa aspected by Venus and Moon", 2.0, "marriage will take place soon", "Shatpanchashika via 'Use of Navamsa in Horary Astrology'"))
    ben_nav = [A.navamsa_sign(ch.lagna), A.navamsa_sign(moon.lon)]
    if all(D.SIGN_LORDS[s] in ("Jupiter", "Venus", "Mercury", "Moon") for s in ben_nav):
        ev.append(Ev("Lagna and Moon in navamsas of benefics", 1.5, "a happy and favourable marriage", "Shatpanchashika"))
    k = {"male": "Venus", "female": "Jupiter"}.get((querist_gender or "").lower())
    if k:
        st = A.strength(ch, k, ref)
        ev.append(Ev(f"Marriage karaka {k}", round((st["score"] - 5) * 0.3, 2), f"{k} strength {st['score']}/10", "traditional"))
    lord7 = D.SIGN_LORDS[(ref + 6) % 12]
    nav7 = A.navamsa_sign(ch.p(lord7).lon)
    res["timing_hint"] = {"rule": "Marriage takes place when the Moon transits the navamsa sign occupied by the 7th lord",
                          "seventh_lord": lord7, "its_navamsa_sign": D.SIGN_NAMES[nav7],
                          "source": "Shatpanchashika via 'Use of Navamsa in Horary Astrology'"}
    return res, ev


def handle_travel(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    lm, mm = D.SIGN_MODE[ref], D.SIGN_MODE[ch.p("Moon").sign]
    if lm == "movable" and mm == "movable":
        ev.append(Ev("Movable Lagna and Moon", 2.0, "Lagna and Moon in movable signs: the journey will be undertaken", "Brihat Yatra / Prasna Marga"))
    elif lm == "fixed" and mm == "fixed":
        ev.append(Ev("Fixed Lagna and Moon", -2.0, "Lagna and Moon in fixed signs: the querist stays where he is", "Brihat Yatra / Prasna Marga"))
    elif "movable" in (lm, mm):
        ev.append(Ev("Movable element", 0.5, "one of Lagna/Moon is movable: the journey is possible but not certain", "Brihat Yatra"))
    for pr in (3, 9, 12):
        lord = D.SIGN_LORDS[(ref + pr - 1) % 12]
        L = D.SIGN_LORDS[ref]
        if lord != L and T.pair(ch, L, lord, rule)["status"] == "ithasala":
            ev.append(Ev(f"Ithasala Lagna lord - lord of {pr}", 1.0, f"{L} applies to {lord}: movement towards the journey", "Tajika"))
    mal8 = [n for n in ch.occupants(8, ref) if n in D.MALEFICS]
    if mal8:
        ev.append(Ev("Malefics in the 8th", -1.0, "malefics in the 8th: danger/obstacle on the way", "traditional"))
    four = [n for n in ch.occupants(4, ref) if n in ("Jupiter", "Venus", "Mercury")]
    if four and lm == "fixed":
        ev.append(Ev("Benefics in the 4th", -0.5, "benefics in the 4th hold the querist at home", "traditional"))
    return {"direction_of_journey_by_moon_sign": D.SIGN_DIRECTION[ch.p("Moon").sign],
            "direction_by_lagna": D.SIGN_DIRECTION[ref],
            "note": "Direction of travel: the quarter of the Lagna sign, the 3rd/9th lord's sign or the Moon (variant)."}, ev


def handle_return(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    L = D.SIGN_LORDS[ref]
    lord7 = D.SIGN_LORDS[(ref + 6) % 12]
    h7 = _house(ch, lord7, ref)
    if L != lord7:
        pr = T.pair(ch, L, lord7, rule)
        if pr["status"] == "ithasala":
            ev.append(Ev("Ithasala Lagna lord - traveller's lord", 2.0, "the traveller's lord and the querist's lord are linked: he returns", "Prasna Marga"))
        elif pr["status"] == "easarapha":
            ev.append(Ev("Easarapha Lagna lord - traveller's lord", -1.5, "the link is separating: he has gone / is not coming back soon", "Tajika"))
    if h7 in (1, 4):
        ev.append(Ev("Traveller's lord in 1st/4th", 1.5, f"traveller's lord in house {h7}: coming home", "Prasna Marga"))
    elif h7 in D.DUSTHANA:
        ev.append(Ev("Traveller's lord in a dusthana", -1.5, f"traveller's lord in house {h7}: detained, ill or in difficulty", "Prasna Marga"))
    mr = T.moon_relations(ch, rule)
    if any(x["planet"] == lord7 for x in mr["applying"]):
        ev.append(Ev("Moon applies to traveller's lord", 1.5, "news or arrival is near", "Tajika"))
    elif any(x["planet"] == lord7 for x in mr["separating"]):
        ev.append(Ev("Moon separating from traveller's lord", -1.0, "the Moon has just parted from the traveller's lord", "Tajika"))
    kendra = h7 in D.KENDRA
    return {"traveller_lord": lord7, "its_house": h7, "direction_he_is_in": D.SIGN_DIRECTION[ch.p(lord7).sign],
            "distance": "near" if kendra else "moderate" if h7 in D.PANAPHARA + [5, 9] else "far",
            "note": "For a specific relative use `relation` (e.g. spouse, son, father): the derived-house method re-centres the chart on that person."}, ev


def _side_strength(ch: A.Chart, sign: int) -> dict[str, Any]:
    return R.sign_strength(ch, sign)


def handle_victory(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    me, opp = _side_strength(ch, ref), _side_strength(ch, (ref + 6) % 12)
    diff = round(me["score"] - opp["score"], 2)
    w = max(-3.0, min(3.0, diff * 0.5))
    ev.append(Ev("Querist vs opponent strength", round(w, 2),
                 f"Lagna side {me['score']} vs 7th side {opp['score']} (lord strength, occupants, aspects)", "Prasna Marga / Brihat Yatra"))
    mal1 = [n for n in ch.occupants(1, ref) if n in D.MALEFICS]
    mal7 = [n for n in ch.occupants(7, ref) if n in D.MALEFICS]
    note = ""
    if mal1 and mal7:
        note = "malefics occupy both the Lagna and the 7th: the dispute is protracted; success goes to the side whose malefic is stronger"
        ev.append(Ev("Malefics in 1st and 7th", 0.0, note, "Iranganti Rangacharya, 'Specialty of Prasna Lagna'"))
    return {"querist_side": me, "opponent_side": opp, "difference": diff,
            "likely_winner": "the querist" if diff > 0.5 else "the opponent" if diff < -0.5 else "evenly matched / settlement",
            "note": note}, ev


def handle_rain(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    water = {3, 7, 11}
    if ch.lagna_sign in water:
        ev.append(Ev("Lagna in a watery sign", 2.0, "Cancer/Scorpio/Pisces rising", "Brihat Samhita / Prasna Marga"))
    if ch.p("Moon").sign in water:
        ev.append(Ev("Moon in a watery sign", 1.5, "Moon in Cancer/Scorpio/Pisces", "Brihat Samhita"))
    if ch.p("Venus").sign in water:
        ev.append(Ev("Venus in a watery sign", 1.0, "Venus (rain-giver) in water", "Brihat Samhita"))
    ben_on_moon = [n for n in A.planet_aspects(ch, "Moon") if n in ("Jupiter", "Venus", "Mercury")]
    ben_on_lag = [n for n in A.aspects_on_sign(ch, ch.lagna_sign) if n in ("Jupiter", "Venus", "Mercury")]
    if ben_on_moon or ben_on_lag:
        ev.append(Ev("Benefic aspects", 1.0, f"benefics aspect the Moon {ben_on_moon} or Lagna {ben_on_lag}", "Prasna Marga"))
    hot = [n for n in ("Sun", "Mars") if ch.p(n).sign in (0, 4, 8) and D.house_of(ch.p(n).sign, ch.lagna_sign) in D.KENDRA]
    if hot:
        ev.append(Ev("Fiery planets strong in kendras", -1.0, f"{hot} in fire signs in kendras: dry heat", "traditional"))
    return {"watery_signs": ["Cancer", "Scorpio", "Pisces"],
            "note": "A rough traditional reading; for rain in a given season combine with the season's Sun-Moon positions."}, ev


def handle_chinta(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    """Dhatu / Moola / Jiva and the subject on the mind (Moon's house)."""
    votes: dict[str, int] = {"Dhatu": 0, "Moola": 0, "Jiva": 0}
    detail = []
    cat = {"movable": "Dhatu", "fixed": "Moola", "dual": "Jiva"}
    for lab, sign in (("Lagna sign", ref), ("Moon sign", ch.p("Moon").sign), ("Lagna navamsa", A.navamsa_sign(ch.lagna))):
        c = cat[D.SIGN_MODE[sign]]
        votes[c] += 1
        detail.append(f"{lab} {D.SIGN_NAMES[sign]} ({D.SIGN_MODE[sign]}): {c}")
    L = D.SIGN_LORDS[ref]
    c = D.CHINTA_BY_PLANET[L].split(" ")[0]
    votes[c] += 1
    detail.append(f"Lagna lord {L}: {D.CHINTA_BY_PLANET[L]}")
    best = max(votes, key=lambda k: votes[k])
    mh = D.house_of(ch.p("Moon").sign, ref)
    subject = {1: "himself: health, body, his own affairs", 2: "money, family or food", 3: "brothers, a short journey, courage, letters",
               4: "home, mother, land, vehicle or peace of mind", 5: "children, speculation, studies or mantra",
               6: "illness, an enemy, a debt or a servant", 7: "spouse, partner, business or a journey abroad",
               8: "a death, a loss, hidden matters or others' money", 9: "father, guru, fortune, religion or a long journey",
               10: "career, status or government", 11: "gain, a friend or fulfilment of a desire", 12: "loss, expenditure, a foreign land or bed pleasures"}[mh]
    dom = [n for n in ch.occupants(1, ref)]
    return {"category": best, "votes": votes, "detail": detail,
            "meaning": {"Dhatu": "the thought concerns something inanimate: metal, minerals, money-objects, vessels",
                        "Moola": "the thought concerns a plant, root, food, wood or an agricultural matter",
                        "Jiva": "the thought concerns a living being: a person, an animal or a bird"}[best],
            "subject_on_the_mind": f"Moon in house {mh}: {subject}",
            "planets_in_lagna": dom,
            "things_by_lagna_lord": Q.PLANET_THINGS.get(L, ""),
            "directions_note": "In the fist/mind-reading tradition the querist's facing direction also counts: East = mineral, South = living being, "
                               "North = vegetation, West = mixed (Prashna Chandeshwar commentary).",
            "source": "Prasna Marga; Prasna Tantra; Prashna Chandeshwar; astrobix 'Categories of Questions' (schools differ)"}, []


def handle_health(ch: A.Chart, ref: int, rule: str, **kw: Any) -> tuple[dict[str, Any], list[Ev]]:
    ev: list[Ev] = []
    L = D.SIGN_LORDS[ref]
    bl = ch.p(L)
    hl = D.house_of(bl.sign, ref)
    st = A.strength(ch, L, ref)
    severity = 0
    flags = []
    if hl in D.DUSTHANA:
        severity += 2
        flags.append(f"Lagna lord in house {hl}")
        ev.append(Ev("Lagna lord in a dusthana", -2.0, f"Lagna lord {L} in house {hl}: the patient's vitality is low", "Prasna Marga (Roga)"))
    if bl.combust or bl.dignity.get("state") == "debilitated":
        severity += 1
        flags.append("Lagna lord combust/debilitated")
        ev.append(Ev("Lagna lord afflicted", -1.0, f"{L} combust or debilitated", "Parashara"))
    mal1 = [n for n in ch.occupants(1, ref) if n in D.MALEFICS]
    if mal1:
        severity += min(2, len(mal1))
        ev.append(Ev("Malefics in the Lagna", -1.0 * min(2, len(mal1)), f"{mal1} in the Lagna", "Prasna Marga"))
        flags.append(f"malefics in Lagna {mal1}")
    mal8 = [n for n in ch.occupants(8, ref) if n in D.MALEFICS]
    if mal8:
        severity += 1
        flags.append(f"malefics in 8th {mal8}")
        ev.append(Ev("Malefics in the 8th", -1.0, f"{mal8} in the 8th", "Prasna Marga"))
    if (not A.ch_moon_waxing(ch)) and any(x in A.planet_aspects(ch, "Moon") + [n for n, b in ch.planets.items() if b.sign == ch.p("Moon").sign and n != "Moon"] for x in ("Saturn", "Mars", "Rahu", "Ketu")):
        severity += 1
        flags.append("waning Moon afflicted")
    # recovery indicators
    rec = 0
    if hl in D.KENDRA + [5, 9, 11]:
        rec += 1
        ev.append(Ev("Lagna lord well placed", 1.5, f"{L} in house {hl}", "Prasna Marga"))
    if [n for n in A.aspects_on_sign(ch, ref) if n in ("Jupiter", "Venus")]:
        rec += 1
        ev.append(Ev("Benefics aspect the Lagna", 1.0, "Jupiter/Venus aspect the Lagna: recovery", "Prasna Marga"))
    lord6 = D.SIGN_LORDS[(ref + 5) % 12]
    if _house(ch, lord6, ref) in D.DUSTHANA:
        rec += 1
        ev.append(Ev("6th lord in a dusthana", 1.0, f"6th lord {lord6} in 6/8/12: the disease exhausts itself", "Parashara (Viparita)"))
    mode = D.SIGN_MODE[ref]
    duration = {"movable": "short, quickly changing course",
                "fixed": "prolonged, slow to leave",
                "dual": "fluctuating, with relapses"}[mode]
    # limbs and diseases
    limbs = {"lagna_sign": D.SIGN_BODY[ref], "sixth_sign": D.SIGN_BODY[(ref + 5) % 12], "moon_sign": D.SIGN_BODY[ch.p("Moon").sign]}
    afflicting = []
    for h in (6, 8, 12):
        afflicting += [n for n in ch.occupants(h, ref) if n in Q.PLANET_DISEASE]
    afflicting.append(lord6)
    diseases = {p: Q.PLANET_DISEASE[p] for p in dict.fromkeys(afflicting) if p in Q.PLANET_DISEASE}
    g = A.gulika_positions(ch)
    sph = A.sphutas(ch, g["end"]["longitude"]) if g.get("available") else None
    tri = None
    if sph:
        t = sph["trisphuta"]
        tri = {"position": t["position"], "nakshatra": t["nakshatra"], "nakshatra_lord": t["nakshatra_lord"],
               "sign": t["sign"], "meaning": "Prasna Marga reads the Trisphuta's nakshatra and the dasa from its lord for the onset and course of illness",
               "prana": sph["prana"]["position"], "deha": sph["deha"]["position"], "mrityu": sph["mrityu"]["position"]}
    level = "mild" if severity <= 1 else "moderate" if severity <= 3 else "serious concern (consult a physician promptly)"
    return {"indicated_severity": level, "severity_points": severity, "flags": flags, "recovery_points": rec,
            "course_by_lagna_mode": duration, "limb_indications": limbs, "diseases_by_planets_involved": diseases,
            "trisphuta": tri, "gulika": g.get("end", {}).get("position") if g.get("available") else None,
            "important": "Prashna gives a traditional indication only. It never replaces a physician; for danger to life, tradition counsels "
                         "great tact and remedial prayer, not a pronouncement."}, ev


HANDLERS = {"lost": handle_lost, "pregnancy": handle_pregnancy, "progeny": handle_progeny, "marriage": handle_marriage,
            "travel": handle_travel, "return": handle_return, "victory": handle_victory, "rain": handle_rain,
            "chinta": handle_chinta, "health": handle_health}
