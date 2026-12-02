"""BNN event modules: natal findings per life area, and transit signatures for timing.

Each module returns `findings` (statement, rule ids, source, tier, polarity) plus raw facts. Polarity is
'support', 'damage', 'info' or 'caution': it says which way the stated rule points, not how likely an event is.
Nothing here gives a verdict, a probability or a date of death.
"""
from __future__ import annotations

from typing import Optional

import bnn_data as D
import bnn_rules as R
from bnn_chart import Chart


def F(text: str, rules: list, source: str, polarity: str = "info", **extra) -> dict:
    d = {"finding": text, "rule_ids": rules, "source": source, "tier": D.SOURCES[source]["tier"], "polarity": polarity}
    d.update(extra)
    return d


def _pos(chart: Chart, a: str, b: str) -> int:
    return D.pos_from(chart.sign(a), chart.sign(b))


def _list(x):
    return ", ".join(x) if x else "none"


def _planet_block(chart: Chart, planet: str, opt: R.Opt) -> dict:
    r = R.read_planet(chart, planet, opt)
    return {"planet": planet, "sign": r["sign"], "retrograde": r["retrograde"], "dignity": r["dignity"]["state"],
            "same_sign": r["same_sign_planets"], "front_2nd": r["front_2nd"], "rear_12th": r["rear_12th"],
            "seventh": r["seventh"], "trine_5th": r["trine_5th"], "trine_9th": r["trine_9th"],
            "kartari": r["kartari"]["overall"], "friend_support": r["kartari"]["has_friend_support"],
            "summary": R.summary_line(r)}


def _kartari_findings(chart: Chart, planet: str, opt: R.Opt, label: str) -> list[dict]:
    k = R.kartari(chart, planet, opt)
    out = []
    pol = {"support": "support", "damage": "damage", "mixed": "caution", "none": "caution"}[k["tone"]]
    out.append(F("%s (%s): %s" % (label, planet, k["overall"]), ["BNN-K01"], "S2", pol))
    if k["seventh_note"]:
        out.append(F("%s: %s" % (planet, k["seventh_note"]), ["BNN-K02"], "S2", "damage" if "damage" in k["seventh_note"] else "support"))
    if k["friend_support_note"]:
        out.append(F("%s: %s" % (planet, k["friend_support_note"]), ["BNN-K03"], "S2", "caution"))
    for n in k["dignity_notes"]:
        out.append(F("%s: %s" % (planet, n), ["BNN-K04", "BNN-K05"], "S2", "caution"))
    return out


# ------------------------------------------------------------------------------------------ marriage
def marriage(chart: Chart, opt: R.Opt) -> dict:
    g = chart.require_gender("the marriage reading")
    chart.need("Jupiter", "Venus", "Mars")
    out: dict = {"gender": g, "findings": [], "readings": {}}
    f = out["findings"]
    allowed = D.RELATED_POSITIONS
    if g == "male":
        n = _pos(chart, "Jupiter", "Venus")
        out["readings"]["astroindus_sutra"] = {
            "text": "Male chart: Venus in the 1, 2, 3, 5, 7, 9, 11 or 12th from Jupiter = marriage promised", "position_of_venus_from_jupiter": n,
            "promised": n in allowed, "rule_ids": ["BNN-M01"], "source": "S4", "tier": "C"}
        f.append(F("Venus is the %sth sign from Jupiter: %s" % (n, "inside" if n in allowed else "outside") + " the promised set (1,2,3,5,7,9,11,12)",
                   ["BNN-M01"], "S4", "support" if n in allowed else "caution", position=n))
        wife = "Venus"
        out["karaka_planets"] = {"native": "Jupiter", "spouse": "Venus"}
        if _pos(chart, "Venus", "Jupiter") == 12:
            f.append(F("Jupiter is in the 12th to Venus: unhappy first marriage in Rao's charts (chart 17)", ["BNN-M03"], "S1x", "damage"))
        if n == 12:
            f.append(F("Venus is in the 12th to Jupiter: trouble from women in Rao's chart 79", ["BNN-M03"], "S1x", "damage"))
    else:
        n = _pos(chart, "Venus", "Mars")
        out["readings"]["astroindus_sutra"] = {
            "text": "Female chart: Mars in the 1, 2, 3, 5, 7, 9, 11 or 12th from Venus = marriage promised", "position_of_mars_from_venus": n,
            "promised": n in allowed, "rule_ids": ["BNN-M02"], "source": "S4", "tier": "C"}
        f.append(F("Mars is the %sth sign from Venus: %s" % (n, "inside" if n in allowed else "outside") + " the promised set (1,2,3,5,7,9,11,12)",
                   ["BNN-M02"], "S4", "support" if n in allowed else "caution", position=n))
        wife = "Mars"
        out["karaka_planets"] = {"native": "Venus", "spouse": "Mars"}
    spouse = out["karaka_planets"]["spouse"]
    out["readings"]["basic_rules_spouse_karaka"] = _planet_block(chart, spouse, opt)
    f.extend(_kartari_findings(chart, spouse, opt, "Spouse karaka"))
    rk = R.node_side(chart, "Venus"), R.node_side(chart, spouse)
    native = out["karaka_planets"]["native"]
    if chart.has("Rahu"):
        a, b = R.node_side(chart, native), R.node_side(chart, spouse)
        if {a, b} == {"rahu_side", "ketu_side"}:
            f.append(F("%s and %s are on opposite sides of the Rahu-Ketu axis: deemed separate" % (native, spouse), ["BNN-N01", "BNN-M05"], "S2", "caution"))
    if g == "male":
        ven = R.read_planet(chart, "Venus", opt)
        if not ven["front_2nd"] and not ven["rear_12th"]:
            f.append(F("No planet in the 2nd or 12th to Venus: domestic discord in Rao's reading (chart 276 note)", ["BNN-K06"], "S1x", "damage"))
        if D.MODALITY[chart.sign("Venus")] == "dual":
            f.append(F("Venus is in a dual sign: second marriage possible in Rao's chart 35 (weak, example-derived)", ["BNN-M04"], "S1x", "caution"))
    # Saturn as delay marker (S4, commercial)
    for k in (native, spouse):
        n2 = _pos(chart, k, "Saturn")
        if n2 in (1, 5, 9):
            f.append(F("Saturn is in conjunction or trine (%sth) with %s: read as a delay marker in modern BNN teaching" % (n2, k),
                       ["BNN-T04"], "S4", "caution", position=n2))
    ex = [p for p in R.parivartana(chart) if "Venus" in p["planets"] or spouse in p["planets"]]
    if ex:
        f.append(F("Exchange of signs involving a marriage karaka: %s" % ", ".join("-".join(e["planets"]) for e in ex), ["BNN-P01"], "S2", "info"))
    out["timing_signatures"] = event_signatures(chart, "marriage")
    out["rule_ids"] = ["BNN-M01", "BNN-M02", "BNN-M03", "BNN-M04", "BNN-M05", "BNN-T04"]
    out["note"] = ("Three karaka readings exist (Rao: Venus; Basic Rules: Venus wife, Mars husband; AstroIndus sutra: Jupiter-Venus / Venus-Mars). "
                   "They are given separately; none outranks the others (DIFF-3).")
    return out


# ------------------------------------------------------------------------------------------ children
def children(chart: Chart, opt: R.Opt) -> dict:
    chart.need("Jupiter", "Sun", "Venus")
    out: dict = {"findings": [], "readings": {}}
    f = out["findings"]
    j = R.read_planet(chart, "Jupiter", opt)
    out["readings"]["jupiter"] = _planet_block(chart, "Jupiter", opt)
    fifth = j["trine_5th"]
    f.append(F("Planets in the 5th from Jupiter: %s (a planet in the 5th shows promise in this life)" % _list(fifth), ["BNN-F08", "BNN-C01"], "S2",
               "support" if fifth else "info"))
    f.extend(_kartari_findings(chart, "Jupiter", opt, "Children karaka"))
    sun = R.kartari(chart, "Sun", opt)
    out["readings"]["sun_sons"] = _planet_block(chart, "Sun", opt)
    out["readings"]["venus_daughters"] = _planet_block(chart, "Venus", opt)
    enemy_front = any(v == "enemy" for v in sun["front_2nd"]["attitudes"].values())
    enemy_rear = any(v == "enemy" for v in sun["rear_12th"]["attitudes"].values())
    if enemy_front and enemy_rear:
        f.append(F("Sun (son karaka in Rao's examples) has enemies in both its 2nd and 12th: male issue denied in Rao's 'Essence' example",
                   ["BNN-C01"], "S1x", "damage", planets_front=sun["front_2nd"]["planets"], planets_rear=sun["rear_12th"]["planets"]))
    n = _pos(chart, "Jupiter", "Venus")
    f.append(F("Venus is the %sth from Jupiter; Jupiter's contact with Venus gives a daughter in Rao's chart 1" % n, ["BNN-C02"], "S1x", "info", position=n))
    if chart.has("Ketu"):
        nk = _pos(chart, "Jupiter", "Ketu")
        if nk in (1, 5, 7, 9, 2, 12):
            f.append(F("Ketu is linked to Jupiter (%sth): a karmic modifier on children in modern teaching, not in Rao's text" % nk, ["BNN-C01"], "S4", "caution", position=nk))
    out["timing_signatures"] = event_signatures(chart, "children")
    out["rule_ids"] = ["BNN-C01", "BNN-C02", "BNN-F08"]
    return out


# ------------------------------------------------------------------------------------------ career
def career(chart: Chart, opt: R.Opt, assume_degree: float = 15.0) -> dict:
    chart.need("Saturn")
    out: dict = {"findings": [], "readings": {}}
    f = out["findings"]
    s = R.read_planet(chart, "Saturn", opt)
    out["readings"]["saturn"] = _planet_block(chart, "Saturn", opt)
    adj = s["same_sign_planets"] + s["front_2nd"] + s["rear_12th"] + s["seventh"]
    if not s["front_2nd"] and not s["rear_12th"]:
        f.append(F("No planet in the 2nd or 12th to Saturn: no settled career, frequent change in Rao's chart 18", ["BNN-K06", "BNN-E01"], "S1x", "damage"))
    fields = {}
    for p in dict.fromkeys(adj):
        if p in D.PLANET_THEMES:
            fields[p] = D.PLANET_THEMES[p]["work_fields"]
    out["field_hints_from_linked_planets"] = {p: {"where": [k for k, lst in (("with Saturn", s["same_sign_planets"]), ("2nd", s["front_2nd"]),
                                                                              ("12th", s["rear_12th"]), ("7th", s["seventh"])) if p in lst],
                                                  "work_fields": v} for p, v in fields.items()}
    dg = R.dignity(chart, "Saturn", opt.node_dignity)["state"]
    if dg == "exalted" and any(p in s["front_2nd"] + s["rear_12th"] for p in ("Sun", "Mercury")):
        f.append(F("Saturn exalted with Sun/Mercury adjoining: government post in Rao's charts 1 and 37", ["BNN-E02"], "S1x", "support"))
    f.extend(_kartari_findings(chart, "Saturn", opt, "Profession karaka"))
    for p in s["same_sign_planets"]:
        if p in ("Sun", "Moon", "Mars", "Mercury"):
            f.append(F("Saturn is in the same sign as %s: profession type through %s's karakatwas (%s)" % (p, p, "; ".join(D.PLANET_THEMES[p]["work_fields"][:2])),
                       ["BNN-E01"], "S4", "info"))
    seq = R.sequence(chart, "Saturn")
    phases = []
    seen = set()
    for item in seq["ahead_order"]:
        p = item["planet"]
        if p in seen:
            continue
        seen.add(p)
        yrs = D.YEARS_PER_SIGN["Saturn"]
        deg = chart.placements["Saturn"].deg
        rem = ((30.0 - (deg if deg is not None else assume_degree)) / 30.0) * yrs
        k = item["offset_signs"]
        age = 0.0 if k == 0 else rem + (k - 1) * yrs
        phases.append({"planet": p, "sign": item["sign"], "signs_ahead_of_Saturn": k, "estimated_age_when_Saturn_arrives": round(age, 1),
                       "work_fields": D.PLANET_THEMES[p]["work_fields"][:2]})
    out["saturn_contact_order_career_phases"] = {"note": "Order in which Saturn meets the planets (BNN-Q03). Ages are a mean-motion estimate (about 2.45 years per sign), not ephemeris dates.",
                                                 "phases": phases}
    out["timing_signatures"] = event_signatures(chart, "career")
    out["rule_ids"] = ["BNN-E01", "BNN-E02", "BNN-Q03", "BNN-K06"]
    return out


# ------------------------------------------------------------------------------------------ education
def education(chart: Chart, opt: R.Opt) -> dict:
    chart.need("Mercury")
    out: dict = {"findings": [], "readings": {}}
    f = out["findings"]
    m = R.read_planet(chart, "Mercury", opt)
    out["readings"]["mercury"] = _planet_block(chart, "Mercury", opt)
    for p in ("Mars", "Saturn"):
        if p in m["front_2nd"] or p in m["rear_12th"]:
            where = "2nd" if p in m["front_2nd"] else "12th"
            f.append(F("%s is in the %s to Mercury: breaks or impediments in education (Rao charts 41, 79)" % (p, where), ["BNN-U01"], "S1x", "damage"))
        if p in m["same_sign_planets"]:
            f.append(F("%s shares Mercury's sign: trials and disappointments in the educational career in Rao's chart 20/40" % p, ["BNN-U01"], "S1x", "damage"))
    if "Rahu" in m["front_2nd"] or "Rahu" in m["rear_12th"]:
        f.append(F("Rahu adjoins Mercury: breaks in studies in Rao's charts 14, 60, 78", ["BNN-U01"], "S1x", "damage"))
    if "Jupiter" in m["front_2nd"]:
        f.append(F("Jupiter is in the 2nd to Mercury: learned, Vedic or scriptural learning in Rao's chart 21", ["BNN-U01"], "S1x", "support"))
    f.extend(_kartari_findings(chart, "Mercury", opt, "Education karaka"))
    out["timing_signatures"] = event_signatures(chart, "education")
    out["rule_ids"] = ["BNN-U01", "BNN-T09"]
    return out


# ------------------------------------------------------------------------------------------ siblings
def siblings(chart: Chart, opt: R.Opt, first_round_offsets: Optional[int] = 10) -> dict:
    chart.need("Jupiter")
    seq = R.sequence(chart, "Jupiter")
    behind = seq["planets_in_sign_behind_excluding_nodes"]
    out: dict = {"findings": [], "rule_ids": ["BNN-Q02", "BNN-Q01"]}
    f = out["findings"]
    out["planets_behind_jupiter"] = seq["planets_in_sign_behind"]
    if not behind:
        f.append(F("No planet (nodes ignored) in the sign behind Jupiter: the native is the eldest (Rao charts 15, 27, 44)", ["BNN-Q02"], "S1x", "info"))
    else:
        elder = []
        for p in behind:
            rel = [r[0] for r in D.RELATION_KARAKAS if r[1] == p and "brother" in r[0] or r[1] == p and "sister" in r[0]]
            elder.append({"planet": p, "karakatwa_for_siblings": rel})
        out["elder_sibling_indicators"] = elder
        f.append(F("Planets behind Jupiter show elder siblings: %s (Moon = elder sister, Saturn = elder brother in the Basic Rules)" % _list(behind), ["BNN-Q02"], "S1x", "info"))
    limit = first_round_offsets if first_round_offsets is not None else 10
    younger = [x for x in seq["ahead_order"] if 0 <= x["offset_signs"] <= limit and x["planet"] not in D.NODES]
    out["planets_jupiter_meets_in_first_round_in_order"] = younger
    brothers = [x["planet"] for x in younger if x["planet"] not in D.FEMININE]
    sisters = [x["planet"] for x in younger if x["planet"] in D.FEMININE]
    # Rao chart 1 also counted Rahu among the planets Jupiter crosses (five brothers: Mars, Rahu, Sun, Saturn, Mercury)
    rahu_crossed = [x for x in seq["ahead_order"] if x["planet"] == "Rahu" and 0 <= x["offset_signs"] <= limit]
    brothers_rao = brothers + (["Rahu"] if rahu_crossed else [])
    out["younger_sibling_count_rao_chart1_method"] = {"brothers": len(brothers_rao), "brother_planets": brothers_rao, "sisters": len(sisters),
                                                      "sister_planets": sisters,
                                                      "caution": "Rao's chart 1 counted Mars, Rahu, Sun, Saturn, Mercury as five brothers and Venus as one sister; chart 8 counted only Mars and Saturn. Heuristic, not a settled rule."}
    f.append(F("Jupiter meets, in its first round and in order: %s" % _list([x["planet"] for x in younger]), ["BNN-Q02"], "S1x", "info"))
    return out


# ------------------------------------------------------------------------------------------ parents
def parents(chart: Chart, opt: R.Opt) -> dict:
    chart.need("Sun", "Moon")
    out: dict = {"findings": [], "readings": {}}
    f = out["findings"]
    out["readings"]["father_sun"] = _planet_block(chart, "Sun", opt)
    out["readings"]["mother_moon"] = _planet_block(chart, "Moon", opt)
    n = _pos(chart, "Sun", "Moon")
    f.append(F("Moon is the %sth sign from the Sun" % n, ["BNN-A01"], "S1x", "info", position=n))
    if n not in (2, 7):
        f.append(F("Moon is neither in the 2nd nor the 7th from the Sun: mother lives apart or the pair are not close in Rao's chart 76", ["BNN-A01"], "S1x", "caution"))
    if chart.has("Rahu"):
        a, b = R.node_side(chart, "Sun"), R.node_side(chart, "Moon")
        if {a, b} == {"rahu_side", "ketu_side"}:
            f.append(F("Sun and Moon are on opposite sides of the Rahu-Ketu axis: father and mother are not close (Basic Rules example)", ["BNN-N01"], "S2", "caution"))
    f.extend(_kartari_findings(chart, "Sun", opt, "Father karaka"))
    f.extend(_kartari_findings(chart, "Moon", opt, "Mother karaka"))
    out["timing_signatures"] = event_signatures(chart, "father") + event_signatures(chart, "mother")
    out["rule_ids"] = ["BNN-A01", "BNN-N01", "BNN-K01"]
    out["note"] = "Statements about a parent's length of life are not produced."
    return out


# ------------------------------------------------------------------------------------------ pilgrimage
def pilgrimage(chart: Chart, opt: R.Opt) -> dict:
    chart.need("Ketu")
    out = {"ketu_sign": D.SIGNS[chart.sign("Ketu")], "rule_ids": ["BNN-T03"],
           "rule": "Jupiter's transit over the sign occupied by Ketu gives religious travel or pilgrimage (Rao, introduction).",
           "findings": [F("Ketu is in %s; transit Jupiter in %s is the stated trigger" % (D.SIGNS[chart.sign("Ketu")], D.SIGNS[chart.sign("Ketu")]), ["BNN-T03"], "S1", "info")]}
    if chart.has("Moon") and chart.sign("Moon") == chart.sign("Ketu") or (chart.has("Moon") and _pos(chart, "Moon", "Ketu") == 2):
        out["findings"].append(F("Moon with Ketu or just behind it: foreign travel in Rao's chart 16 (example-derived)", ["BNN-T03"], "S1x", "info"))
    out["timing_signatures"] = event_signatures(chart, "pilgrimage")
    return out


# ------------------------------------------------------------------------------------------ wealth / property
def wealth_property(chart: Chart, opt: R.Opt) -> dict:
    chart.need("Venus", "Mercury", "Mars")
    out: dict = {"findings": [], "readings": {}}
    f = out["findings"]
    out["readings"]["venus_livelihood_vehicles"] = _planet_block(chart, "Venus", opt)
    out["readings"]["mercury_landed_property"] = _planet_block(chart, "Mercury", opt)
    out["readings"]["mars_land_alt"] = _planet_block(chart, "Mars", opt)
    f.extend(_kartari_findings(chart, "Venus", opt, "Livelihood / vehicles karaka"))
    f.extend(_kartari_findings(chart, "Mercury", opt, "Landed-property karaka (Subramanya list)"))
    f.extend(_kartari_findings(chart, "Mars", opt, "Land karaka (Rao's worked charts)"))
    out["note"] = "Landed property has two karaka traditions (DIFF-4); both are shown."
    out["timing_signatures"] = event_signatures(chart, "property")
    out["rule_ids"] = ["BNN-K01", "BNN-F02"]
    return out


# ------------------------------------------------------------------------------------------ body signatures
def body_signatures(chart: Chart, opt: R.Opt) -> dict:
    """Which planets' body areas are under strain by the Basic Rules (enemy kartari, enemy in 7th, debilitated among enemies).
    Descriptive karakatwa mapping only: not a diagnosis and not medical advice."""
    rows = []
    for p in chart.planets:
        k = R.kartari(chart, p, opt)
        markers = []
        if k["tone"] == "damage":
            markers.append("enemy kartari: " + k["overall"])
        if k["seventh_note"] and "damage" in k["seventh_note"]:
            markers.append(k["seventh_note"])
        markers += [n for n in k["dignity_notes"] if "magnified" in n]
        enemies = [q for side in ("front_2nd", "rear_12th", "seventh") for q, a in k[side]["attitudes"].items() if a == "enemy"]
        th = D.PLANET_THEMES[p]
        rows.append({"planet": p, "body_areas_by_karakatwa": th["body"], "strained": bool(markers), "strain_markers": markers,
                     "enemy_planets_around": sorted(set(enemies)), "rule_ids": ["BNN-K01", "BNN-K02", "BNN-K05"]})
    rows.sort(key=lambda r: (not r["strained"], D.PLANETS.index(r["planet"])))
    return {"planets": rows, "strained_planets": [r["planet"] for r in rows if r["strained"]],
            "scope": ("Descriptive only. BNN texts tie planets to body areas and show strain through enemy planets in the 2nd, 12th and 7th; this is not a diagnosis, "
                      "does not predict illness, and is not medical advice. Anyone with a health concern should see a qualified clinician."),
            "rule_ids": ["BNN-K01", "BNN-K02", "BNN-K05"]}


# ------------------------------------------------------------------------------------------ relation reading
def read_relation(chart: Chart, opt: R.Opt, relation: str) -> dict:
    rows = D.karakas_for(relation, chart.gender)
    out = {"relation": relation, "karaka_rows": [{"relation": r[0], "planet": r[1], "source": r[2], "tier": D.SOURCES[r[2]]["tier"], "note": r[3]} for r in rows],
           "readings": []}
    seen = set()
    for r in rows:
        if r[1] in seen:
            continue
        seen.add(r[1])
        rp = R.read_planet(chart, r[1], opt)
        out["readings"].append({"karaka": r[1], "summary": R.summary_line(rp), "reading": rp})
    out["rule_ids"] = ["BNN-F04", "BNN-F05"]
    return out


# ------------------------------------------------------------------------------------------ timing signatures
PLANET_MULT = {"Jupiter": 1.0, "Saturn": 0.7, "Rahu": 0.5, "Ketu": 0.5, "Mars": 0.4}
POS_PRIMARY = [1, 5, 9]
POS_PRIMARY_7 = [1, 5, 9, 7]


def _sig(label, transit, natal, positions, rules, source, role="primary"):
    return {"label": label, "transit_planet": transit, "natal_planet": natal, "positions": positions,
            "rule_ids": rules, "source": source, "tier": D.SOURCES[source]["tier"], "role": role}


def event_signatures(chart: Chart, event: str) -> list[dict]:
    """Transit signatures (transit planet over/trine/opposite a natal planet) for an event. Source-tagged; no scoring here."""
    ev = event.strip().lower()
    g = chart.gender
    sigs: list[dict] = []
    have = chart.has
    if ev == "marriage":
        if g == "female":
            targets = [("Mars", "husband karaka (Basic Rules / AstroIndus)", "S4"), ("Venus", "female Jeeva and Rao's marriage planet", "S1")]
        else:
            targets = [("Venus", "wife karaka (Rao / Basic Rules / AstroIndus)", "S1")]
        for nat, why, src in targets:
            if have(nat):
                sigs.append(_sig("Jupiter over/trine %s (%s)" % (nat, why), "Jupiter", nat, POS_PRIMARY, ["BNN-T04", "BNN-T05"], src))
                sigs.append(_sig("Saturn over/trine %s (fine-tuning)" % nat, "Saturn", nat, POS_PRIMARY, ["BNN-T04"], "S4", "fine_tune"))
    elif ev == "children":
        if have("Jupiter"):
            sigs.append(_sig("Jupiter returns to its natal sign (every 12 years)", "Jupiter", "Jupiter", [1], ["BNN-C02"], "S1x"))
            sigs.append(_sig("Jupiter trine natal Jupiter", "Jupiter", "Jupiter", [5, 9], ["BNN-C02"], "S4", "secondary"))
        for nat, src in (("Venus", "S1x"), ("Sun", "S1x")):
            if have(nat):
                sigs.append(_sig("Jupiter over/trine %s" % nat, "Jupiter", nat, POS_PRIMARY, ["BNN-C02", "BNN-T05"], src))
    elif ev == "career":
        for nat in ("Saturn", "Sun"):
            if have(nat):
                sigs.append(_sig("Jupiter over/trine %s" % nat, "Jupiter", nat, POS_PRIMARY, ["BNN-E01", "BNN-T05"], "S1x" if nat == "Saturn" else "S4"))
        if have("Saturn"):
            sigs.append(_sig("Saturn returns / trines its natal sign", "Saturn", "Saturn", POS_PRIMARY, ["BNN-E01"], "S4", "fine_tune"))
            s = chart.sign("Saturn")
            for p in chart.planets:
                if p not in ("Saturn",) + tuple(D.NODES) and D.pos_from(s, chart.sign(p)) in (1, 2, 12):
                    sigs.append(_sig("Saturn over %s (a planet adjoining Saturn: career phase)" % p, "Saturn", p, [1], ["BNN-Q03"], "S1x", "secondary"))
    elif ev == "education":
        if have("Mercury"):
            sigs.append(_sig("Jupiter over/trine Mercury (education turns upward)", "Jupiter", "Mercury", POS_PRIMARY, ["BNN-T09"], "S1"))
            sigs.append(_sig("Saturn over Mercury", "Saturn", "Mercury", [1], ["BNN-T09"], "S1x", "fine_tune"))
            sigs.append(_sig("Rahu over Mercury (break in studies in Rao's examples)", "Rahu", "Mercury", [1], ["BNN-U01"], "S1x", "caution"))
    elif ev == "pilgrimage":
        if have("Ketu"):
            sigs.append(_sig("Jupiter over Ketu's sign (religious travel)", "Jupiter", "Ketu", [1], ["BNN-T03"], "S1"))
            sigs.append(_sig("Jupiter trine Ketu's sign", "Jupiter", "Ketu", [5, 9], ["BNN-T03"], "S4", "secondary"))
    elif ev == "property":
        for nat in ("Mercury", "Mars", "Venus"):
            if have(nat):
                sigs.append(_sig("Jupiter over/trine %s" % nat, "Jupiter", nat, POS_PRIMARY, ["BNN-T02"], "S1x"))
                sigs.append(_sig("Saturn over %s" % nat, "Saturn", nat, [1], ["BNN-T02"], "S1x", "fine_tune"))
    elif ev in ("father", "mother", "sun", "moon"):
        nat = "Sun" if ev in ("father", "sun") else "Moon"
        if have(nat):
            sigs.append(_sig("Jupiter over/trine %s" % nat, "Jupiter", nat, POS_PRIMARY, ["BNN-T02"], "S1x"))
            sigs.append(_sig("Saturn over/trine %s" % nat, "Saturn", nat, POS_PRIMARY, ["BNN-T02"], "S1x", "fine_tune"))
    else:
        # generic: karaka planet(s) of a relation or a planet name
        try:
            rows = D.karakas_for(ev, g)
            nats = list(dict.fromkeys(r[1] for r in rows))
        except ValueError:
            try:
                nats = [D.norm_planet(event)]
            except ValueError:
                raise ValueError("unknown event %r; use marriage, children, career, education, pilgrimage, property, father, mother, a relation name or a planet" % event)
        for nat in nats:
            if have(nat):
                sigs.append(_sig("Jupiter over/trine %s" % nat, "Jupiter", nat, POS_PRIMARY, ["BNN-T02"], "S1"))
                sigs.append(_sig("Saturn over/trine %s" % nat, "Saturn", nat, POS_PRIMARY, ["BNN-T02"], "S1x", "fine_tune"))
    return sigs


EVENTS = ["marriage", "children", "career", "education", "pilgrimage", "property", "father", "mother"]
