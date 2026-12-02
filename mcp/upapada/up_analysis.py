"""Chart analysis around the Upapada Lagna: structure, rule engine, relationships, argala, karaka links.

Every finding carries: rule id, source, tier (classical/tradition/derived/popular), text and the chart facts that triggered it.
Nothing here is a verdict: it states which textual conditions hold in the chart.
"""

from __future__ import annotations

from typing import Any, Optional

import up_core as c
import up_tables as T

SEVERE_MALEFICS = {"Saturn", "Rahu", "Ketu", "Mars"}


def _infl(ch: c.Chart, sign: int) -> dict[str, Any]:
    inf = c.planets_influencing_sign(ch, sign)
    occ, asp = inf["occupying"], inf["aspecting"]
    return {
        "occupying": occ,
        "aspecting": asp,
        "benefics": sorted({p for p in occ + asp if c.is_benefic(ch, p)}),
        "malefics": sorted({p for p in occ + asp if not c.is_benefic(ch, p)}),
    }


def _planet_row(ch: c.Chart, name: str, ul: int) -> dict[str, Any]:
    p = ch.planets[name]
    return {
        "planet": name,
        "sign": c.SIGNS_EN[p.sign],
        "dignity": c.dignity(name, p.sign),
        "house_from_lagna": c.house_from(p.sign, ch.lagna),
        "house_from_ul": c.house_from(p.sign, ul),
        "navamsa_sign": c.SIGNS_EN[c.navamsa_sign(p.sign, p.deg)],
        "navamsa_dignity": c.dignity(name, c.navamsa_sign(p.sign, p.deg)),
    }


def house_map_from_ul(ch: c.Chart, ul: int, lordship: str, override: Optional[dict[str, str]] = None) -> list[dict[str, Any]]:
    rows = []
    for h in range(1, 13):
        s = c.sign_at(ul, h)
        lord = c.resolve_lord(ch, s, lordship, (override or {}).get(c.SIGNS_EN[s]) or (override or {}).get(c.SIGNS_SA[s]))["lord"]
        inf = _infl(ch, s)
        rows.append({
            "house_from_ul": h,
            "sign": c.SIGNS_EN[s],
            "house_from_lagna": c.house_from(s, ch.lagna),
            "lord": lord,
            "lord_sign": c.SIGNS_EN[ch.sign_of(lord)],
            "occupants": inf["occupying"],
            "aspected_by": inf["aspecting"],
            "benefic_influence": inf["benefics"],
            "malefic_influence": inf["malefics"],
        })
    return rows


def analyze(ch: c.Chart, lordship: str = "stronger_colord", exceptions: str = "classical", karaka_scheme: int = 7,
            override: Optional[dict[str, str]] = None) -> dict[str, Any]:
    ov = lambda s: (override or {}).get(c.SIGNS_EN[s]) or (override or {}).get(c.SIGNS_SA[s])  # noqa: E731
    ul_calc = c.bhava_pada(ch, 12, lordship, exceptions, ov(c.sign_at(ch.lagna, 12)))
    ul = ul_calc["pada"]["index"]
    ul_calc["name"] = c.ARUDHA_NAMES[12]
    al_calc = c.bhava_pada(ch, 1, lordship, exceptions, ov(ch.lagna))
    a7_calc = c.bhava_pada(ch, 7, lordship, exceptions, ov(c.sign_at(ch.lagna, 7)))
    al, a7 = al_calc["pada"]["index"], a7_calc["pada"]["index"]

    ul2 = c.sign_at(ul, 2)
    ul7 = c.sign_at(ul, 7)
    ul8 = c.sign_at(ul, 8)
    l_ul = c.resolve_lord(ch, ul, lordship, ov(ul))["lord"]
    l_ul2 = c.resolve_lord(ch, ul2, lordship, ov(ul2))["lord"]
    l_ul7 = c.resolve_lord(ch, ul7, lordship, ov(ul7))["lord"]
    l7 = c.resolve_lord(ch, c.sign_at(ch.lagna, 7), lordship, ov(c.sign_at(ch.lagna, 7)))["lord"]

    ul_inf, ul2_inf, ul7_inf = _infl(ch, ul), _infl(ch, ul2), _infl(ch, ul7)
    karakas = c.chara_karakas(ch, karaka_scheme)
    dk = next(k for k in karakas if k["karaka"] == "Darakaraka")["planet"]
    ak = karakas[0]["planet"]
    nav = c.navamsa_chart(ch)
    dk_nav = nav.sign_of(dk)

    findings: list[dict[str, Any]] = []

    def add(rid: str, tier: str, source: str, text: str, facts: Any = None, contested: bool = False, polarity: str = "mixed"):
        f = {"rule": rid, "tier": tier, "source": source, "polarity": polarity, "text": text}
        if facts is not None:
            f["facts"] = facts
        if contested:
            f["contested"] = True
        findings.append(f)

    benefic_on_ul = bool(set(ul_inf["benefics"]))
    benefic_on_ul2 = bool(set(ul2_inf["benefics"]))
    mal_ul2_occ = [p for p in ul2_inf["occupying"] if not c.is_benefic(ch, p) and p != "Sun"]

    # --- R1: malefic on UL / 2nd (Jaimini 1.4.2, BPHS 30)
    trig = bool(ul_inf["malefics"] or mal_ul2_occ)
    if trig:
        cancel = bool(ul_inf["benefics"] or ul2_inf["benefics"])
        add("JS-1.4.2", "classical", "Jaimini 1.4.2; BPHS 30.7-12",
            "Malefic conjoining/aspecting the UL, or occupying the 2nd from UL: classical indication of loss of spouse or renunciation."
            + (" Benefic conjunction/aspect is also present, which classically cancels the evil (do not predict it)." if cancel else " No benefic relief found among occupants/aspects."),
            {"malefics_on_UL": ul_inf["malefics"], "malefics_in_2nd_from_UL": mal_ul2_occ, "benefics_on_UL_or_2nd": sorted(set(ul_inf["benefics"]) | set(ul2_inf["benefics"]))},
            polarity="mitigated" if cancel else "adverse")
    else:
        add("JS-1.4.2", "classical", "Jaimini 1.4.2; BPHS 30.7-12",
            "No malefic conjoins/aspects the UL and none (other than the Sun, which is exempt) occupies the 2nd from UL: the classical loss/renunciation condition is NOT met.", polarity="favourable")

    # --- R2: debilitated planet in 2nd from UL (1.4.5)
    deb = []
    for p in ul2_inf["occupying"]:
        pl = ch.planets[p]
        if c.dignity(p, pl.sign) == "debilitated" or c.dignity(p, c.navamsa_sign(pl.sign, pl.deg)) == "debilitated":
            deb.append(p)
    if deb:
        add("JS-1.4.5", "classical", "Jaimini 1.4.5; BPHS 30",
            "A planet in the 2nd from UL is debilitated (rasi or navamsa): destruction of the marital bond/spouse in that planet's period unless neecha bhanga or benefic aspect applies.",
            {"debilitated_planets_in_2nd": deb}, polarity="adverse")

    # --- R3: exalted planet / Gemini in 2nd
    exl = [p for p in ul2_inf["occupying"] if c.dignity(p, ch.sign_of(p)) == "exalted"]
    if exl or ul2 == 2:
        add("JS-1.4.7", "classical", "Jaimini 1.4 (Rao/Rath, numbering approximate)",
            "Exalted planet in the 2nd from UL, or the 2nd from UL in Gemini: classically 'many wives'. Modern reading: multiple significant relationships/marriages possible, or a rich, populous marital life.",
            {"exalted_in_2nd": exl, "2nd_from_UL_is_Gemini": ul2 == 2}, contested=True)

    # --- R4: own-lord in 2nd/UL => spouse lost only at advanced age (BPHS 30.7-12)
    own_in_ul2 = l_ul2 in ul2_inf["occupying"]
    lord_own_sign = c.dignity(l_ul2, ch.sign_of(l_ul2)) in ("own", "exalted", "moolatrikona")
    own_in_ul = l_ul in ul_inf["occupying"]
    if own_in_ul2 or own_in_ul or lord_own_sign:
        add("BPHS-30.7-12", "classical", "BPHS 30.7-12; Jaimini 1.4",
            "The UL or its 2nd is occupied by its own lord, or the 2nd's lord is in an own sign/exaltation: loss of spouse, if at all, only at an advanced age (marriage sustained).",
            {"lord_of_2nd_from_UL": l_ul2, "in_2nd_from_UL": own_in_ul2, "lord_in_own_or_exalted_sign": lord_own_sign, "lord_of_UL_in_UL": own_in_ul}, polarity="favourable")

    # --- R5: benefic on UL / 2nd => beautiful, fortunate spouse
    if benefic_on_ul or benefic_on_ul2:
        add("JS-1.4.10/BPHS-30", "classical", "Jaimini 1.4 'shubha sambandhat sundari'; BPHS 30",
            "Benefic related to the UL or its 2nd: spouse beautiful, fortunate and virtuous; good results as for wife and sons.",
            {"benefics_on_UL": ul_inf["benefics"], "benefics_on_2nd": ul2_inf["benefics"]}, polarity="favourable")

    # --- R6: Saturn + Rahu on 2nd
    sr_pair = {"Saturn", "Rahu"} <= set(ul2_inf["occupying"] + ul2_inf["aspecting"])
    if sr_pair:
        add("JS-1.4.11/BPHS-30.16", "classical", "Jaimini 1.4; BPHS 30.16",
            "Saturn and Rahu in or aspecting the 2nd from UL: the wife is lost or deserted because of calumny/scandal or calamity.",
            {"occupying": ul2_inf["occupying"], "aspecting": ul2_inf["aspecting"]}, polarity="adverse")

    # --- R7: Venus + Ketu
    if {"Venus", "Ketu"} <= set(ul2_inf["occupying"] + ul2_inf["aspecting"]):
        add("JS-1.4.13", "classical", "Jaimini 1.4.13", "Venus and Ketu in/aspecting the 2nd from UL: blood discharge/complaints for the spouse.", polarity="adverse")
    if {"Mercury", "Ketu"} <= set(ul2_inf["occupying"] + ul2_inf["aspecting"]):
        add("JS-1.4.14", "classical", "Jaimini 1.4 (approx. numbering)", "Mercury and Ketu in/aspecting the 2nd from UL: bone ailments / corpulence for the spouse.", polarity="adverse")
    if {"Jupiter", "Rahu"} <= set(ul2_inf["occupying"] + ul2_inf["aspecting"]):
        add("JS-1.4.20", "classical", "Jaimini 1.4.20; BPHS 30.19-22", "Jupiter and Rahu in/aspecting the 2nd from UL: dental disorders for the spouse.", polarity="adverse")

    # --- R8: UL lord dignity => spouse family status
    d_ul = c.dignity(l_ul, ch.sign_of(l_ul))
    if d_ul == "exalted":
        add("JS-1.4.6", "classical", "Jaimini 1.4.6 (Rath)", "Lord of the UL is exalted: spouse from a high-status family.", {"lord": l_ul}, polarity="favourable")
    elif d_ul == "debilitated":
        add("JS-1.4.6", "classical", "Jaimini 1.4.6 (Rath)", "Lord of the UL is debilitated: spouse from a lower-status background than the native (check neecha bhanga).", {"lord": l_ul}, polarity="adverse")
    d_l2 = c.dignity(l_ul2, ch.sign_of(l_ul2))
    if d_l2 == "exalted":
        add("JS-1.4.9", "classical", "Jaimini 1.4 (Rao: lord of 2nd from UL)", "Lord of the 2nd from UL is exalted: spouse from a respectable family.", {"lord": l_ul2}, polarity="favourable")
    elif d_l2 == "debilitated":
        add("JS-1.4.9", "classical", "Jaimini 1.4 (Rao: lord of 2nd from UL)", "Lord of the 2nd from UL is debilitated: the reverse - lower family background; weak sustenance.", {"lord": l_ul2}, polarity="adverse")

    # --- R9: UL lord in 12th from lagna (Rath)
    h_l_ul_lag = c.house_from(ch.sign_of(l_ul), ch.lagna)
    if h_l_ul_lag == 12:
        add("RATH-10.4.1", "tradition", "Sanjay Rath, Crux of Vedic Astrology 10.4.1",
            "Lord of the UL is in the 12th house from lagna: marriage may be denied or delayed to the point of not occurring ('the native may not marry at all'); Jupiter's aspect/other support must be checked.",
            {"lord": l_ul}, polarity="adverse")
    h_l_ul_ul = c.house_from(ch.sign_of(l_ul), ul)
    if h_l_ul_ul in (6, 8, 12):
        add("RATH-ULlord-6812", "tradition", "Rath school (UL lord in 6/8/12 from UL)",
            f"Lord of the UL is in the {h_l_ul_ul}th from the UL itself: its significations (the marriage) are weakened; family/spouse support is compromised.", {"lord": l_ul}, polarity="adverse")

    # --- R10: UL vs lagna & AL
    rel_lag = c.house_from(ul, ch.lagna)
    rel_al = c.pair_relation(al, ul)
    if rel_lag in (6, 8, 12):
        add("UL-from-lagna-dusthana", "derived", "general", f"UL is the {rel_lag}th from lagna (dusthana-type placement): marriage rubs against the life being built.", polarity="adverse")
    else:
        add("UL-from-lagna", "derived", "general", f"UL is the {rel_lag}th from lagna.", polarity="mixed")
    axis_info = T.UL_AL_AXIS[rel_al["axis"]]
    add(f"UL-AL-{rel_al['axis']}", axis_info[0], "Rath school / contemporary teaching", axis_info[2],
        {"UL_from_AL": rel_al["house_of_b_from_a"], "AL_from_UL": rel_al["house_of_a_from_b"]}, contested=axis_info[1])

    # --- R11: A7 relations
    a7_from_al = c.house_from(a7, al)
    a7_from_ul = c.house_from(a7, ul)
    if a7_from_al in (6, 8, 12):
        add("A7-from-AL-6812", "tradition", "Parashara (via PVR/Rath marriage-matching notes)", "Darapada is in the 6th/8th/12th from the Arudha Lagna: the couple is inimically disposed to each other.", {"A7_from_AL": a7_from_al}, polarity="adverse")
    elif a7_from_al in (1, 4, 5, 7, 9, 10):
        add("A7-from-AL-good", "tradition", "Parashara (via PVR/Rath)", "Darapada in a kendra/trine from the Arudha Lagna: marital harmony and physical compatibility.", {"A7_from_AL": a7_from_al}, polarity="favourable")
    if a7_from_ul in (6, 8, 12):
        add("A7-from-UL-6812", "popular", "Dr. Rao's matching notes", "A7 is in the 6th/8th/12th from the UL: physical relationship with the spouse is said to be weak/negligible.", {"A7_from_UL": a7_from_ul}, polarity="adverse")

    # --- R12: Saturn/Rahu in 2nd or 7th from UL (popular)
    for hn, sgn in ((2, ul2), (7, ul7)):
        bad = [p for p in ch.in_sign(sgn) if p in ("Saturn", "Rahu")]
        if bad:
            add(f"popular-extramarital-{hn}", "popular", "contemporary teaching", f"Saturn/Rahu in the {hn}th from UL ({', '.join(bad)}): said to indicate extramarital involvement or a strained marital bond.", {"planets": bad}, polarity="adverse")

    # --- R13: Jupiter on UL
    if "Jupiter" in ul_inf["occupying"] + ul_inf["aspecting"]:
        add("Jup-on-UL", "tradition", "Jaimini principle of benefic drishti; contemporary emphasis", "Jupiter occupies or aspects the UL: the strongest standard mitigator of other afflictions; spouse wise/dignified.", polarity="favourable")

    # --- R14: Rahu in 2nd from lord of 7th from UL
    s_l_ul7 = ch.sign_of(l_ul7)
    if ch.sign_of("Rahu") == c.sign_at(s_l_ul7, 2):
        add("JS-1.4.37", "classical", "Jaimini 1.4.37 (Rath)", "Rahu is in the 2nd from the lord of the 7th from UL: grotesque/irregular dentition.", polarity="adverse")

    # --- R15: in-laws (popular)
    if "Sun" in ch.in_sign(c.sign_at(ul, 12)):
        add("popular-FIL", "popular", "teaching attributed to Rath/Rao school", "Sun in the 12th from UL: father-in-law absent before marriage or relations strained.", polarity="adverse")
    if "Moon" in ch.in_sign(c.sign_at(ul, 7)):
        add("popular-MIL", "popular", "teaching attributed to Rath/Rao school", "Moon in the 7th from UL: mother-in-law inimical / interferes.", polarity="adverse")

    # --- DK link
    dk_house_from_ul = c.house_from(ch.sign_of(dk), ul)
    dk_nav_house_from_ul = c.house_from(dk_nav, ul)

    argala = c.argala_on(ch, ul)
    argala2 = c.argala_on(ch, ul2)

    return {
        "upapada": ul_calc,
        "arudha_lagna": {"sign": al_calc["pada"], "lord": al_calc["lord"], "house_from_lagna": al_calc["pada_house_from_lagna"]},
        "darapada_A7": {"sign": a7_calc["pada"], "lord": a7_calc["lord"], "house_from_lagna": a7_calc["pada_house_from_lagna"]},
        "relations": {
            "UL_from_lagna": rel_lag,
            "UL_vs_AL": rel_al,
            "A7_from_AL": a7_from_al,
            "A7_from_UL": a7_from_ul,
        },
        "key_signs": {
            "UL": c.sgd(ul),
            "2nd_from_UL (sustenance/longevity of marriage)": c.sgd(ul2),
            "7th_from_UL": c.sgd(ul7),
            "8th_from_UL (second marriage / in-laws)": c.sgd(ul8),
        },
        "lords": {
            "lord_of_UL": _planet_row(ch, l_ul, ul),
            "lord_of_2nd_from_UL": _planet_row(ch, l_ul2, ul),
            "lord_of_7th_from_UL": _planet_row(ch, l_ul7, ul),
            "lord_of_7th_house_from_lagna": _planet_row(ch, l7, ul),
        },
        "influences": {"on_UL": ul_inf, "on_2nd_from_UL": ul2_inf, "on_7th_from_UL": ul7_inf},
        "darakaraka": {"planet": dk, "sign": c.SIGNS_EN[ch.sign_of(dk)], "house_from_UL": dk_house_from_ul, "navamsa_sign": c.SIGNS_EN[dk_nav], "navamsa_house_from_UL": dk_nav_house_from_ul},
        "atmakaraka": {"planet": ak, "sign": c.SIGNS_EN[ch.sign_of(ak)], "karakamsa": c.SIGNS_EN[nav.sign_of(ak)]},
        "argala_on_UL": argala,
        "argala_on_2nd_from_UL": argala2,
        "findings": findings,
        "finding_counts": {"adverse": sum(1 for f in findings if f["polarity"] == "adverse"), "favourable": sum(1 for f in findings if f["polarity"] == "favourable"),
                           "mitigated": sum(1 for f in findings if f["polarity"] == "mitigated"), "mixed": sum(1 for f in findings if f["polarity"] == "mixed")},
        "reading_notes": [
            "Findings state which textual conditions hold; they are not predictions. Weigh tier: classical > tradition > derived > popular.",
            "UL depends on the lagna and the 12th lord: re-check if birth time is uncertain (see birth_time_sensitivity).",
            "Marriage is judged with the 7th house, Navamsa, Venus/Jupiter and the dasa timing - UL is one pillar (Jaimini: judge from lagna, pada and UL together).",
        ],
    }
