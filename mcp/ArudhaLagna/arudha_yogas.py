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


def arudha_yogas(chart: Chart, rows: list[dict[str, Any]], lordkw: dict[str, Any], argala_opts: C.ArgalaOptions, ak_planet: Optional[int] = None) -> dict[str, Any]:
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
    return {"count_holding": sum(1 for y in out if y["holds"]), "yogas": out,
            "pada_influences": {k: pada_influence(chart, ps[k], k, lordkw, argala_opts) for k in ("A1", "A2", "A7", "A10", "A11", "A12")},
            "caveat": "Classical conditions as reported in the cited commentaries; schools word several sutras differently. Facts, not predictions."}
