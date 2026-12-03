"""Classical conditions around Arudha Lagna and the padas (Jaimini Upadesa Sutras Adhyaya 1 Pada 3, Karakamsa pada, Parashara/Gautama notes).

Each entry states a classical condition, whether it holds in the chart, and the factual detail. Nothing here is a prediction.
Sutra numbers follow the commentaries consulted (Suryanarain Rao translation; Rath's school); numbering varies by edition.
"""

from __future__ import annotations

from typing import Any, Optional

import arudha_core as C
from arudha_core import Chart, PLANETS, house_from, sign_at, sign_ref

JS = "Jaimini Upadesa Sutras"


def _pl(ps) -> list[str]:
    return [PLANETS[p] for p in sorted(set(ps))]


def influences(chart: Chart, sign: int) -> list[int]:
    inf = C.influences_on_sign(chart, sign)
    return sorted(set(inf["occupying"] + inf["aspecting"]))


def pada_influence(chart: Chart, sign: int, label: str, lordkw: dict[str, Any], argala_opts: C.ArgalaOptions) -> dict[str, Any]:
    """Benefic/malefic weight on a pada sign: occupants, rashi-drishti aspects, argala and the lord's condition."""
    occ = chart.occupants(sign)
    asp = C.planets_aspecting_sign(chart, sign)
    lord = C.resolve_lord(chart, sign, **lordkw).planet
    ls = chart.sign_of(lord)
    arg = C.argala_on(chart, sign, argala_opts)
    ben = [p for p in set(occ + asp) if C.is_benefic(chart, p)]
    mal = [p for p in set(occ + asp) if not C.is_benefic(chart, p)]
    eff = [r for r in arg["argalas"] if str(r["status"]).startswith("effective")]
    ben_arg = sum(len(r["causing"]) for r in eff if r.get("benefic_argala"))
    mal_arg = sum(len(r["causing"]) for r in eff if r.get("malefic_argala"))
    dig = C.dignity(lord, ls)
    weight = len(ben) - len(mal) + ben_arg - mal_arg
    return {
        "pada": label, "sign": sign_ref(sign), "occupants": _pl(occ), "rashi_drishti_from": _pl(asp),
        "benefic_influences": _pl(ben), "malefic_influences": _pl(mal),
        "effective_benefic_argala_planets": ben_arg, "effective_malefic_argala_planets": mal_arg,
        "lord": PLANETS[lord], "lord_sign": sign_ref(ls), "lord_dignity": dig, "lord_house_from_pada": house_from(sign, ls),
        "lord_in_dusthana_from_pada": house_from(sign, ls) in (6, 8, 12),
        "net_weight": weight,
        "reading": "benefic-leaning" if weight > 0 else "malefic-leaning" if weight < 0 else "balanced",
        "note": "Counts of benefic minus malefic influences (occupation + rashi drishti + effective argala); a screening aid, not a verdict.",
    }


def arudha_yogas(chart: Chart, rows: list[dict[str, Any]], lordkw: dict[str, Any], argala_opts: C.ArgalaOptions, ak_planet: Optional[int] = None,
                 extras: Optional[dict[str, int]] = None) -> dict[str, Any]:
    ps = {r["label"]: r["_final"] for r in rows}
    al, a7, ul = ps["A1"], ps["A7"], ps["A12"]
    al_lord = C.resolve_lord(chart, al, **lordkw).planet
    a7_lord = C.resolve_lord(chart, a7, **lordkw).planet
    lagna_lord = C.resolve_lord(chart, chart.lagna, **lordkw).planet
    out: list[dict[str, Any]] = []

    def add(id_: str, source: str, rule: str, met: bool, detail: dict[str, Any], note: str = "") -> None:
        out.append({"id": id_, "source": source, "condition": rule, "holds": bool(met), "detail": detail, **({"note": note} if note else {})})

    # --- income from the 11th from AL (JS 1.3.2-5)
    e11 = sign_at(al, 11)
    inf11 = influences(chart, e11)
    ben11 = [p for p in inf11 if C.is_benefic(chart, p)]
    mal11 = [p for p in inf11 if not C.is_benefic(chart, p)]
    kind = "fair means (benefics)" if ben11 and not mal11 else "questionable means (malefics)" if mal11 and not ben11 else "both fair and questionable means" if ben11 and mal11 else None
    strong = [PLANETS[p] for p in inf11 if C.dignity(p, chart.sign_of(p)) in ("exalted", "own")]
    add("AL-11-influence", f"{JS} 1.3.2-1.3.3", "11th from AL occupied or aspected by planets: prosperity; benefics = fair means, malefics = questionable means, mixed = both",
        bool(inf11), {"sign": sign_ref(e11), "influencing": _pl(inf11), "benefics": _pl(ben11), "malefics": _pl(mal11), "means": kind})
    add("AL-11-strong", f"{JS} 1.3.5", "The 11th from AL joined/aspected by planets in exaltation or own sign (moolatrikona etc.) gives plenty of wealth by justifiable means",
        bool(strong) and not mal11, {"strong_influencers": strong, "malefic_influencers": _pl(mal11)})
    six = sign_at(al, 6)
    mal6 = [p for p in influences(chart, six) if not C.is_benefic(chart, p)]
    both = [p for p in mal11 if p in mal6]
    add("AL-11-and-6-malefic", f"{JS} 1.3 (Rath's commentary)", "A malefic influencing both the 11th and the 6th from AL: income from questionable sources", bool(both), {"planets": _pl(both)})
    # --- 2nd from AL (1.3.15)
    s2 = sign_at(al, 2)
    in2 = [p for p in chart.occupants(s2) if p in (C.MOON, C.JUPITER, C.VENUS)]
    add("AL-2-MoJuVe", f"{JS} 1.3.15", "Moon, Jupiter and/or Venus in the 2nd from AL: blessed with comfort and wealth (Srimanta)", bool(in2), {"sign": sign_ref(s2), "planets": _pl(in2)})
    # --- 5th from AL / A7 / their lords (1.3.35)
    refs = {"AL": al, "A7": a7, "lord of AL (its sign)": chart.sign_of(al_lord), "lord of A7 (its sign)": chart.sign_of(a7_lord)}
    royal = {}
    for nm, s in refs.items():
        f5 = sign_at(s, 5)
        hit = [p for p in chart.occupants(f5) if p in (C.JUPITER, C.VENUS, C.MOON)]
        if hit:
            royal[nm] = {"fifth_sign": sign_ref(f5), "planets": _pl(hit)}
    add("5th-from-AL-family", f"{JS} 1.3.35", "Jupiter, Venus and/or Moon in the 5th from AL, from A7, or from the lord of AL / lord of A7: association with authority (rajakiya)", bool(royal), {"hits": royal})
    # --- 9th from AL / lagna lord / AK occupied by benefics
    nine_refs = {"AL": al, "lagna lord": chart.sign_of(lagna_lord)}
    if ak_planet is not None:
        nine_refs["Atmakaraka"] = chart.sign_of(ak_planet)
    nine = {}
    for nm, s in nine_refs.items():
        n9 = sign_at(s, 9)
        hit = [p for p in chart.occupants(n9) if C.is_benefic(chart, p)]
        if hit:
            nine[nm] = {"ninth_sign": sign_ref(n9), "benefics": _pl(hit)}
    add("9th-benefics", f"{JS} 1.3 (Raja yoga set, as quoted by Rath's school)", "Benefics in the 9th from AL, from the lagna lord or from the Atmakaraka: Raja yoga", bool(nine), {"hits": nine})
    # --- AL / A7 mutual
    rel = C.mutual_relation(al, a7)
    ok = any(k in rel["kinds"] for k in ("kendra", "trikona", "3/11 (upachaya link)"))
    add("AL-A7-mutual", "Jaimini (Raja yoga from padas; Rath)", "AL and Dara Pada in mutual kendras/trikonas or 3rd/11th from each other: Raja yoga", ok, {"relation": rel["pair"], "kinds": rel["kinds"]},
        "With the 1st/7th exceptions applied AL and A7 can never be 6/8 from each other (Rath).")
    # --- AL position from lagna
    hl = house_from(chart.lagna, al)
    al_asp_lagna = chart.lagna in C.rashi_drishti_targets(al)
    add("AL-kendra-trikona", "Jaimini Marga / J. Mani Manjusha (Srimanta yoga)", "AL in a kendra or trikona from the lagna, or AL aspecting the lagna", hl in (1, 4, 5, 7, 9, 10) or al_asp_lagna,
        {"AL_house_from_lagna": hl, "AL_aspects_lagna": al_asp_lagna})
    # --- kemadruma from lagna / AL
    kem = {}
    for nm, ref in (("Lagna", chart.lagna), ("AL", al)):
        m2 = [p for p in chart.occupants(sign_at(ref, 2)) if not C.is_benefic(chart, p)]
        m8 = [p for p in chart.occupants(sign_at(ref, 8)) if not C.is_benefic(chart, p)]
        if m2 and m8:
            kem[nm] = {"2nd": _pl(m2), "8th": _pl(m8)}
    add("Kemadruma-from-Lagna-AL", f"{JS} 1.2 (Kemadruma yoga from lagna or pada lagna)", "Malefics in both the 2nd and the 8th from the lagna or from AL", bool(kem), {"hits": kem})
    # --- argala on AL, lagna and 7th (1.1.5-9 with 1.3)
    seven_al = sign_at(al, 7)
    targets = {"AL": al, "Lagna": chart.lagna, "7th from AL": seven_al}
    ben_good, mal_bad = {}, {}
    for nm, s in targets.items():
        arg = C.argala_on(chart, s, argala_opts)
        eff = [r for r in arg["argalas"] if str(r["status"]).startswith("effective")]
        bp = [c["planet"] for r in eff if r.get("benefic_argala") for c in r["causing"]]
        mp = [c["planet"] for r in eff if r.get("malefic_argala") for c in r["causing"]]
        if bp:
            ben_good[nm] = bp
        if mp:
            mal_bad[nm] = mp
    add("benefic-argala-on-AL-Lagna-7th", f"{JS} 1.1.5-9 and 1.3 (J. Mani Manjusha)", "Benefic argala, not neutralised, on AL, the lagna or the 7th: fortunate and wealthy", bool(ben_good), {"benefic_argala": ben_good, "malefic_argala": mal_bad})
    add("no-malefic-argala-on-AL-and-7th", f"{JS} 1.3 (zacek translation: 'no obstructive argalas')", "No malefic argala on AL and the 7th from it: fortunate (reading of 'obstructive' as malefic is an interpretation)",
        "AL" not in mal_bad and "7th from AL" not in mal_bad, {"malefic_argala": mal_bad})
    # --- grahasamya pairs (1.3.42)
    pairs = []
    for a, b in ((2, 12), (3, 11), (4, 10), (5, 9), (6, 8)):
        na, nb = len(chart.occupants(sign_at(al, a))), len(chart.occupants(sign_at(al, b)))
        pairs.append({"houses": f"{a}/{b}", "planets_in_first": na, "planets_in_second": nb, "equal_and_nonzero": na == nb and na > 0})
    add("AL-equal-planet-pairs", f"{JS} 1.3.42", "Equal numbers of planets in opposed pairs of houses from AL (2-12, 3-11, 4-10, 5-9, 6-8)", any(p["equal_and_nonzero"] for p in pairs), {"pairs": pairs},
        "The sutra assigns different outcomes to each pair; they are not reproduced here because renderings differ.")
    # --- 12th (expenditure)
    t12 = {nm: _pl(chart.occupants(sign_at(ref, 12))) for nm, ref in (("Lagna", chart.lagna), ("AL", al))}
    add("12th-from-Lagna-AL", f"{JS} 1.3 (commentaries)", "Planets in the 12th from the lagna or AL show where wealth is spent", any(t12.values()), {"occupants": t12})

    # ===== further Pada 3 sutras (Suryanarain Rao translation numbering) =====
    SR = f"{JS} (Suryanarain Rao translation)"
    # 12th from Lagna / AL (1.3.6-1.3.12)
    spec = []
    for nm, ref in (("Lagna", chart.lagna), ("AL", al)):
        s12 = sign_at(ref, 12)
        inf12 = set(influences(chart, s12))
        occ12 = set(chart.occupants(s12))
        notes = []
        if occ12:
            notes.append("planets in the 12th: spending exceeds earning (1.3.6)")
        if {C.SUN, C.RAHU, C.VENUS} <= inf12:
            notes.append("Sun, Rahu and Venus all involved: losses through authority (1.3.7)" + ("; Moon also aspects (1.3.8)" if C.MOON in inf12 else ""))
        if C.MERCURY in inf12:
            notes.append("Mercury involved: losses through relatives or litigation (1.3.9)")
        if C.JUPITER in inf12:
            notes.append("Jupiter involved: taxes/levies (1.3.10)")
        if {C.MARS, C.SATURN} <= inf12:
            notes.append("Mars and Saturn involved: losses through brothers (1.3.11)")
        if notes:
            spec.append({"from": nm, "sign": sign_ref(s12), "occupants": _pl(occ12), "influencing": _pl(inf12), "readings": notes})
    add("12th-from-Lagna-AL-detail", f"{SR} 1.3.6-1.3.12", "Planets in or aspecting the 12th from Lagna or AL, read by planet; the same planets in the 11th give gains from those sources", bool(spec), {"hits": spec})
    # 2nd / 6th from AL (1.3.14, 1.3.16)
    s6 = sign_at(al, 6)
    ben2 = [p for p in chart.occupants(s2) if C.is_benefic(chart, p)]
    ben6 = [p for p in chart.occupants(s6) if C.is_benefic(chart, p)]
    mal_asp = [p for p in set(C.planets_aspecting_sign(chart, s2) + C.planets_aspecting_sign(chart, s6)) if not C.is_benefic(chart, p)]
    add("2nd-and-6th-from-AL-benefics", f"{SR} 1.3.14", "Benefics in both the 2nd and 6th from AL without malefic aspect: authority over many lands (governor)", bool(ben2 and ben6 and not mal_asp),
        {"second": _pl(ben2), "sixth": _pl(ben6), "malefic_aspects": _pl(mal_asp)})
    ex2 = [p for p in chart.occupants(s2) if C.is_exalted_strict(p, s2)]
    add("exalted-in-2nd-from-AL", f"{SR} 1.3.16", "A planet exalted in the 2nd from AL makes one rich", bool(ex2), {"planets": _pl(ex2)})
    # AL position from Lagna / Karakamsa (1.3.18-1.3.19)
    pos = {"Lagna": al}
    kam = (extras or {}).get("karakamsa")
    refs_kp = {"Lagna": chart.lagna}
    if kam is not None:
        refs_kp["Karakamsa"] = kam
    good, bad = {}, {}
    for nm, ref in refs_kp.items():
        h = house_from(ref, al)
        if h in (1, 4, 5, 7, 9, 10):
            good[nm] = h
        elif h in (6, 8, 12):
            bad[nm] = h
    add("AL-kendra-trikona-from-Lagna-Karakamsa", f"{SR} 1.3.18", "AL in the 7th, a kendra or a trikona from Lagna or Karakamsa: great wealth", bool(good), {"AL_house_from": good})
    add("AL-dusthana-from-Lagna-Karakamsa", f"{SR} 1.3.19", "AL in the 6th, 8th or 12th from Lagna: results are poor", bool(bad), {"AL_house_from": bad})
    h7 = house_from(chart.lagna, a7)
    add("A7-kendra-trikona-upachaya", f"{SR} 1.3.20", "A7 in a kendra, trikona or upachaya (3, 10, 11) from Lagna: agreement between spouses", h7 in (1, 3, 4, 5, 7, 9, 10, 11), {"A7_house_from_lagna": h7})
    dus = {k: house_from(chart.lagna, v) for k, v in ps.items() if house_from(chart.lagna, v) in (6, 8, 12)}
    add("padas-in-6-8-12", f"{SR} 1.3.21", "Padas falling in the 6th, 8th or 12th from Lagna harm the matters of those padas", bool(dus), {"padas_and_house_from_lagna": dus})
    # rashi drishti to special lagnas (1.3.24-1.3.27)
    if extras and all(k in extras for k in ("hora", "ghati")):
        trio = {"Lagna": chart.lagna, "Hora Lagna": extras["hora"], "Ghatika Lagna": extras["ghati"]}
        asp = [set(C.planets_aspecting_sign(chart, t)) for t in trio.values()]
        common = set.intersection(*asp)
        add("planet-aspects-Lagna-Hora-Ghati", f"{SR} 1.3.24", "One planet aspecting Janma, Hora and Ghatika lagnas: ruler or equal", bool(common), {"signs": {k: sign_ref(v) for k, v in trio.items()}, "planets": _pl(common)})
        if all(k in extras for k in ("navamsa_lagna", "drekkana_lagna")):
            moon = chart.sign_of(C.MOON)
            six = {"Lagna": chart.lagna, "Ghatika": extras["ghati"], "Hora": extras["hora"], "Chandra": moon, "Navamsa": extras["navamsa_lagna"], "Drekkana": extras["drekkana_lagna"]}
            trio2 = [moon, extras["navamsa_lagna"], extras["drekkana_lagna"]]
            targets = trio2 + [(t + 6) % 12 for t in trio2]
            c2 = set.intersection(*[set(C.planets_aspecting_sign(chart, t)) for t in targets])
            add("planet-aspects-Chandra-Navamsa-Drekkana-lagnas-and-7ths", f"{SR} 1.3.25", "One planet aspecting the Moon, Navamsa and Drekkana lagnas and the 7ths from them: a great ruler", bool(c2), {"planets": _pl(c2)})
            counts = {PLANETS[p]: sum(1 for t in six.values() if p in C.planets_aspecting_sign(chart, t)) for p in range(9)}
            five = [k for k, v in counts.items() if v == 5]
            sixc = [k for k, v in counts.items() if v == 6]
            add("planet-aspects-5-or-6-of-six-lagnas", f"{SR} 1.3.26-1.3.27", "A planet aspecting all six lagnas (Lagna, Ghatika, Hora, Chandra, Navamsa, Drekkana) gives raja yoga; five of six gives ordinary raja yoga", bool(five or sixc),
                {"aspecting_all_six": sixc, "aspecting_five": five, "counts": counts})
    # Venus / Moon / Mars / Ketu (1.3.28-1.3.29)
    def mutual(a_: int, b_: int) -> bool:
        sa, sb = chart.sign_of(a_), chart.sign_of(b_)
        return sb in C.rashi_drishti_targets(sa) or house_from(sa, sb) in (3, 11)
    add("Venus-Moon-mutual", f"{SR} 1.3.28", "Venus and Moon aspecting each other or in the 3rd from each other: conveyances", mutual(C.VENUS, C.MOON), {})
    add("Venus-Mars-Ketu-mutual", f"{SR} 1.3.29", "Venus, Mars and Ketu mutually aspecting or in the 3rd from each other: aristocratic surroundings from ancestors", mutual(C.VENUS, C.MARS) and mutual(C.VENUS, C.KETU) and mutual(C.MARS, C.KETU), {})
    # Rahu in 5th from AL aspected by Sun (1.3.43)
    r5 = sign_at(al, 5)
    add("Rahu-5th-from-AL-Sun-aspect", f"{SR} 1.3.43", "Rahu in the 5th from AL with the Sun aspecting it: the classical sign of eyesight trouble", chart.sign_of(C.RAHU) == r5 and chart.sign_of(C.RAHU) in C.rashi_drishti_targets(chart.sign_of(C.SUN)),
        {"fifth_from_AL": sign_ref(r5)})
    return {"count_holding": sum(1 for y in out if y["holds"]), "yogas": out,
            "pada_influences": {k: pada_influence(chart, ps[k], k, lordkw, argala_opts) for k in ("A1", "A2", "A7", "A10", "A11", "A12")},
            "caveat": "Classical conditions as reported in the cited commentaries; schools word several sutras differently. Facts, not predictions."}


def upapada_js14(chart: Chart, ul: int, lordkw: dict[str, Any], ak_planet: Optional[int]) -> list[dict[str, Any]]:
    """Jaimini Upadesa Sutras 1.4 (Suryanarain Rao translation numbering) conditions around the Upapada. Classical statements, not predictions."""
    SR = f"{JS} 1.4 (Suryanarain Rao translation)"
    out: list[dict[str, Any]] = []

    def add(sut: str, cond: str, holds: bool, det: Optional[dict[str, Any]] = None) -> None:
        out.append({"sutra": f"1.4.{sut}", "source": SR, "condition": cond, "holds": bool(holds), "detail": det or {}})

    s2 = sign_at(ul, 2)
    ul_inf = influences(chart, ul)
    ul_mal = [p for p in ul_inf if not C.is_benefic(chart, p)]
    occ2 = chart.occupants(s2)
    mal2 = [p for p in occ2 if not C.is_benefic(chart, p) and p != C.SUN]  # Sun is not a malefic there (1.4.3)
    ben_aspect = any(C.is_benefic(chart, p) for p in set(influences(chart, ul)) | set(influences(chart, s2)))
    add("2", "Malefic conjunction/aspect on the UL, or a malefic in the 2nd from it (Sun excepted, 1.4.3): danger to the spouse or a renunciate life; cancelled by benefic aspect or conjunction (1.4.4)",
        bool(ul_mal or mal2), {"malefics_on_UL": _pl(ul_mal), "malefics_in_2nd": _pl(mal2), "benefic_influence_present_which_cancels": ben_aspect})
    deb2 = [p for p in occ2 if chart.sign_of(p) in C.DEBIL_SIGNS.get(p, [])]
    add("5", "2nd from UL a debilitation sign or holding a debilitated planet", bool(deb2), {"planets": _pl(deb2), "sign": sign_ref(s2)})
    ex2 = [p for p in occ2 if C.is_exalted_strict(p, s2)]
    add("6", "An exalted planet in the 2nd from UL: more than one marriage indicated", bool(ex2), {"planets": _pl(ex2)})
    add("7", "2nd from UL is Gemini: more than one marriage indicated", s2 == 2)
    lord2 = C.resolve_lord(chart, s2, **lordkw).planet
    with_ak = ak_planet is not None and ak_planet in occ2
    with_lord = lord2 in occ2
    add("8", "2nd from UL joined by the Atmakaraka or by its own lord: no spouse in the latter part of life", with_ak or with_lord, {"atmakaraka_there": with_ak, "own_lord_there": with_lord})
    ls = chart.sign_of(lord2)
    add("9", "Lord of the 2nd from UL exalted: spouse from a respected family; debilitated: the reverse (1.4.10)", C.is_exalted_strict(lord2, ls) or ls in C.DEBIL_SIGNS.get(lord2, []),
        {"lord": PLANETS[lord2], "dignity": C.dignity(lord2, ls)})
    ben_on_2 = [p for p in influences(chart, s2) if C.is_benefic(chart, p)]
    add("11", "Benefic conjunction or aspect on the 2nd from UL: a handsome, well-regarded spouse", bool(ben_on_2), {"benefics": _pl(ben_on_2)})
    inf2 = set(influences(chart, s2))
    for sut, planets, txt in (("12", {C.SATURN, C.RAHU}, "Saturn and Rahu occupying/aspecting the 2nd from UL: loss of the spouse or social scandal"),
                              ("13", {C.VENUS, C.KETU}, "Venus and Ketu occupying/aspecting the 2nd from UL: blood disorders for the spouse"),
                              ("14", {C.MERCURY, C.KETU}, "Mercury and Ketu on the 2nd from UL: bone disorders for the spouse; also corpulence (1.4.16)"),
                              ("15", {C.SATURN, C.SUN, C.RAHU}, "Saturn, Sun and Rahu on the 2nd from UL: persistent low fever for the spouse")):
        add(sut, txt + "; cancelled by benefic conjunction or aspect (1.4.22)", planets <= inf2, {"present": _pl(planets & inf2), "benefic_cancellation": bool(ben_on_2)})
    s7 = sign_at(ul, 7)
    add("39-40", "Rahu (1.4.39) or Ketu (1.4.40) in the 2nd from the 7th from UL (the 8th from UL): speech defects or indistinct speech indicated", chart.sign_of(C.RAHU) == sign_at(s7, 2) or chart.sign_of(C.KETU) == sign_at(s7, 2),
        {"sign": sign_ref(sign_at(s7, 2))})
    l7 = C.resolve_lord(chart, s7, **lordkw).planet
    add("41", "Saturn in the 2nd from the lord of the 7th from UL", chart.sign_of(C.SATURN) == sign_at(chart.sign_of(l7), 2), {"lord_of_7th_from_UL": PLANETS[l7]})
    s3, s11 = sign_at(ul, 3), sign_at(ul, 11)
    sib = set(chart.occupants(s3) + chart.occupants(s11))
    add("32", "Saturn and Rahu in the 3rd and 11th from UL (elder/younger brothers affected, as read by Jaimini)", {C.SATURN, C.RAHU} <= sib, {"present": _pl({C.SATURN, C.RAHU} & sib)})
    add("-", "Note", False, {"omitted": "Sutras on disease, bodily defects and children from the 5th of the 7th from UL are not mechanised here; read them in the source."})
    return out


def karakamsa_readings(d1: Chart, d9: Chart, ak: int, kam: int) -> list[dict[str, Any]]:
    """Curated Karakamsa readings from Jaimini Upadesa Sutras 1.2 (Suryanarain Rao translation). Health, bodily-defect and wife-defect sutras are deliberately not mechanised."""
    SR = f"{JS} 1.2 (Suryanarain Rao translation)"
    out: list[dict[str, Any]] = []

    def add(sut: str, cond: str, reading: str, holds: bool, det: Optional[dict[str, Any]] = None) -> None:
        out.append({"sutra": f"1.2.{sut}", "source": SR, "condition": cond, "reading": reading, "holds": bool(holds), "detail": det or {}})

    with_ak9 = [p for p in d9.occupants(kam) if p != ak]
    livelihood = {C.SUN: "public service / political activity (1.2.14)", C.MARS: "medicinal preparations, arms, fire-related work (1.2.16)", C.MERCURY: "trade, weaving, clothing, arts (1.2.17)",
                  C.JUPITER: "Vedic ritual, religious learning, Vedanta (1.2.18)", C.VENUS: "officialdom / political service (1.2.19)", C.SATURN: "renown in one's own line of work (1.2.20)",
                  C.RAHU: "weapons, poisons, metal machinery (1.2.21)", C.KETU: "trade in large animals (1.2.22)"}
    add("14-22", "Planets joining the Atmakaraka in the Navamsa (Karakamsa)", "livelihood indications", bool(with_ak9), {"planets": {PLANETS[p]: livelihood[p] for p in with_ak9 if p in livelihood}})
    if C.MOON in with_ak9 and C.VENUS in with_ak9:
        add("15", "Full Moon and Venus with the Atmakaraka in the Navamsa", "wealth and comforts; livelihood through education", d9.is_waxing_moon())
    k_occ = d1.occupants(kam)
    devata = {C.SUN: "Shiva (with Ketu)", C.MOON: "Gauri", C.VENUS: "Lakshmi", C.MARS: "Skanda", C.MERCURY: "Vishnu (with Saturn)", C.SATURN: "Vishnu (with Mercury)", C.JUPITER: "Sambasiva",
              C.RAHU: "Durga / tamasic deities", C.KETU: "Ganesa and Kumaraswami"}
    add("72-79", "Planets in the Karakamsa sign (rasi chart): ishta devata", "worship tendencies", bool(k_occ), {"planets": {PLANETS[p]: devata[p] for p in k_occ}})
    s1, s5 = kam, sign_at(kam, 5)
    learn = {C.MERCURY: "Mimamsa (1.2.110)", C.MARS: "logic (1.2.111)", C.MOON: "Sankhya, literature, music (1.2.112)", C.SUN: "Vedanta and music (1.2.113)", C.KETU: "mathematics (1.2.114)",
             C.VENUS: "poetry and eloquence (1.2.105)", C.JUPITER: "many branches of knowledge, grammar, Vedic literature (1.2.106-108)"}
    in15 = {p for p in d1.occupants(s1) + d1.occupants(s5)}
    add("102-115", "Planets in the 1st or 5th from Karakamsa: learning and expression", "fields of learning", bool(in15 & set(learn)), {"planets": {PLANETS[p]: learn[p] for p in in15 if p in learn},
         "authorship_Moon_and_Jupiter": C.MOON in in15 and C.JUPITER in in15})
    s4 = sign_at(kam, 4)
    mat = {C.JUPITER: "wooden houses (1.2.46)", C.SUN: "thatch (1.2.47)"}
    o4 = d1.occupants(s4)
    desc = {PLANETS[p]: mat[p] for p in o4 if p in mat}
    if C.RAHU in o4 and C.SATURN in o4:
        desc["Rahu+Saturn"] = "rough stone houses (1.2.44)"
    if C.MARS in o4 and C.KETU in o4:
        desc["Mars+Ketu"] = "brick or earth houses (1.2.45)"
    ex4 = [p for p in o4 if C.is_exalted_strict(p, s4)]
    if ex4:
        desc["exalted planet"] = "fine and splendid houses (1.2.43)"
    add("43-47", "Planets in the 4th from Karakamsa: homes", "house materials", bool(desc), {"readings": desc})
    s9 = sign_at(kam, 9)
    inf9 = set(influences(d1, s9))
    ben9 = [p for p in inf9 if C.is_benefic(d1, p)]
    mal9 = [p for p in inf9 if not C.is_benefic(d1, p)]
    add("48-49", "9th from Karakamsa occupied/aspected by benefics (righteous, devoted to teachers) or by malefics (the reverse)", "character and dharma", bool(inf9), {"benefics": _pl(ben9), "malefics": _pl(mal9)})
    s12 = sign_at(kam, 12)
    inf12 = set(d1.occupants(s12))
    add("68-71", "Planets in the 12th from Karakamsa; benefics point to superior worlds, malefics the reverse; a benefic in Karakamsa in Aries or Sagittarius indicates liberation (1.2.69-70)", "spiritual direction", bool(inf12) or (kam in (0, 8) and any(C.is_benefic(d1, p) for p in k_occ)),
        {"twelfth_sign": sign_ref(s12), "occupants": _pl(inf12), "benefics_in_karakamsa_in_Aries_or_Sagittarius": kam in (0, 8) and any(C.is_benefic(d1, p) for p in k_occ)})
    o3 = d1.occupants(sign_at(kam, 3))
    add("64-65", "3rd from Karakamsa holding malefics (bold, a warrior type) or benefics (timid)", "courage", bool(o3), {"planets": _pl(o3), "malefic_present": any(not C.is_benefic(d1, p) for p in o3)})
    return out
