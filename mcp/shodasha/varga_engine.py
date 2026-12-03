"""Analysis layer: varga charts, dignities, Vimshopaka, Saptavargaja, Vargottama, BPHS ch.7 checks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import varga_core as C
import varga_tables as T
from chart import Chart, dms


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def r(x: float, n: int = 4) -> float:
    return round(x, n)


def sign_info(sign: int) -> Dict[str, Any]:
    return {"index": sign, "name": T.SIGNS[sign], "sanskrit": T.SIGNS_SA[sign], "lord": T.SIGN_LORDS[sign],
            "quality": T.QUALITIES[C.quality(sign)], "element": T.ELEMENTS[C.element(sign)], "polarity": "odd" if C.is_odd(sign) else "even"}


def bodies(chart: Chart, with_lagna: bool = True) -> List[str]:
    out = [b for b in T.BODIES if b in chart.lon]
    if not with_lagna:
        out = [b for b in out if b != "Lagna"]
    return out


def divide_body(chart: Chart, body: str, n: int, method: str = "parashara") -> C.Division:
    if body not in chart.lon:
        raise C.VargaError(f"{body} is not in this chart" + (" (no Lagna was supplied)" if body == "Lagna" else ""))
    return C.divide(chart.lon[body], n, method)


def d1_signs(chart: Chart) -> Dict[str, int]:
    return {b: C.sign_of(chart.lon[b]) for b in chart.lon}


# --------------------------------------------------------------------------------------------------------------------
# dignity and relationships
# --------------------------------------------------------------------------------------------------------------------
def basic_dignity(planet: str, sign: int, deg: Optional[float] = None) -> Optional[str]:
    """exalted / debilitated / moolatrikona / own (None otherwise or for nodes). Moolatrikona only when `deg` is known (D1)."""
    if planet not in T.EXALT_SIGN:
        return None
    if sign == T.EXALT_SIGN[planet]:
        return "exalted"
    if sign == T.DEBIL_SIGN[planet]:
        return "debilitated"
    mt = T.MOOLATRIKONA[planet]
    if deg is not None and sign == mt[0] and mt[1] <= deg < mt[2]:
        return "moolatrikona"
    if sign in T.OWN_SIGNS[planet]:
        return "own"
    return None


def natural_relation(planet: str, other: str) -> str:
    if planet == other:
        return "self"
    if other in T.NAT_FRIENDS.get(planet, []):
        return "friend"
    if other in T.NAT_ENEMIES.get(planet, []):
        return "enemy"
    return "neutral"


def temporal_relation(planet: str, other: str, signs: Dict[str, int]) -> str:
    """BPHS 3.56: a graha in the 2nd, 3rd, 4th, 10th, 11th or 12th from another is a (temporary) friend."""
    dist = (signs[other] - signs[planet]) % 12 + 1
    return "friend" if dist in (2, 3, 4, 10, 11, 12) else "enemy"


_COMPOUND = {("friend", "friend"): "adhimitra", ("neutral", "friend"): "mitra", ("enemy", "friend"): "sama", ("friend", "enemy"): "sama",
             ("neutral", "enemy"): "shatru", ("enemy", "enemy"): "adhishatru"}


def compound_relation(planet: str, other: str, signs: Dict[str, int]) -> str:
    """Panchadha maitri: adhimitra / mitra / sama / shatru / adhishatru. `signs` = chart used for temporal friendship."""
    if planet == other:
        return "own"
    return _COMPOUND[(natural_relation(planet, other), temporal_relation(planet, other, signs))]


def sign_category(planet: str, sign: int, basis: Dict[str, int], deg: Optional[float] = None, debilitation_lowest: bool = True,
                  exalted_as_own: bool = True) -> Dict[str, Any]:
    """Dignity category of `planet` in `sign` for Vimshopaka: own (20) / adhimitra / mitra / sama / shatru / adhishatru.
    Exalted counts as a 'good' varga always; it scores the full 20 only if `exalted_as_own` (BPHS 7.9-12), otherwise it is scored by the
    relation to the sign lord (Jagannatha Hora convention)."""
    dig = basic_dignity(planet, sign, deg)
    lord = T.SIGN_LORDS[sign]
    if dig == "exalted" and not exalted_as_own:
        return {"category": compound_relation(planet, lord, basis), "dignity": dig, "sign_lord": lord, "good": True}
    if dig in ("exalted", "moolatrikona", "own"):
        return {"category": "own", "dignity": dig, "sign_lord": lord, "good": True}
    if dig == "debilitated" and debilitation_lowest:
        return {"category": "adhishatru", "dignity": "debilitated", "sign_lord": lord, "good": False}
    rel = compound_relation(planet, lord, basis)
    return {"category": rel, "dignity": dig, "sign_lord": lord, "good": False}


def is_combust(chart: Chart, planet: str) -> bool:
    if planet not in T.COMBUST_ORB or "Sun" not in chart.lon:
        return False
    diff = abs(chart.lon[planet] - chart.lon["Sun"]) % 360.0
    diff = min(diff, 360.0 - diff)
    orb = T.COMBUST_ORB[planet][1 if chart.retro.get(planet) else 0]
    return diff < orb


def basis_signs(chart: Chart, friendship_basis: str, n: int, method: str) -> Dict[str, int]:
    if friendship_basis == "rasi":
        return d1_signs(chart)
    if friendship_basis == "varga":
        return {b: divide_body(chart, b, n, method).sign for b in chart.lon}
    raise C.VargaError("friendship_basis must be 'rasi' (default, temporal friendship from the birth chart) or 'varga'")


# --------------------------------------------------------------------------------------------------------------------
# chart outputs
# --------------------------------------------------------------------------------------------------------------------
def body_row(chart: Chart, body: str, n: int, method: str = "parashara", with_deity: bool = True) -> Dict[str, Any]:
    d = divide_body(chart, body, n, method)
    row: Dict[str, Any] = {
        "body": body, "natal": dms(chart.lon[body]), "natal_sign": T.SIGNS[d.natal_sign],
        f"d{n}_sign": T.SIGNS[d.sign], "varga_sign_index": d.sign, "part": d.part + 1, "of_parts": n if n != 30 else 5,
        "degree_in_varga_sign": r(d.varga_degree, 2), "phase": d.phase, "sign_lord": T.SIGN_LORDS[d.sign],
        "vargottama": d.sign == d.natal_sign,
    }
    if body in T.EXALT_SIGN:
        dig = basic_dignity(body, d.sign)
        row["dignity"] = dig
    if with_deity and method == "parashara":
        dt = C.deity(d)
        if dt:
            row["deity"] = dt
        if n == 60:
            name, nat, idx = C.d60_entry(d)
            row["shashtiamsa"] = {"part_number": d.part + 1, "bphs_list_position": idx, "name": name,
                                  "nature": "benefic" if nat == "B" else "malefic"}
        if n == 30:
            row["trimsamsa_lord"] = C.d30_lord(d)
        if n == 2:
            row["hora_lord"] = C.hora_lord(d)
    if body in chart.retro and body != "Lagna":
        row["retrograde"] = chart.retro[body]
    return row


def varga_chart(chart: Chart, n: int, method: str = "parashara") -> Dict[str, Any]:
    v = T.VARGAS[n]
    rows = [body_row(chart, b, n, method) for b in bodies(chart)]
    out: Dict[str, Any] = {"varga": f"D{n}", "name": v["name"], "method": method, "arc": v["arc"], "themes": v["themes"], "bodies": rows}
    sign_groups: Dict[str, List[str]] = {}
    for row in rows:
        sign_groups.setdefault(row[f"d{n}_sign"], []).append(row["body"])
    out["by_sign"] = sign_groups
    return out


def varga_houses(chart: Chart, n: int, method: str = "parashara") -> Dict[str, Any]:
    if not chart.has_lagna:
        raise C.VargaError("This chart has no Lagna; houses need a varga lagna.")
    divs = {b: divide_body(chart, b, n, method) for b in bodies(chart)}
    lag = divs["Lagna"].sign
    houses = []
    for h in range(12):
        s = (lag + h) % 12
        occ = [b for b in T.PLANETS if divs[b].sign == s]
        houses.append({"house": h + 1, "sign": T.SIGNS[s], "lord": T.SIGN_LORDS[s], "occupants": occ})
    lagna_lord = T.SIGN_LORDS[lag]
    lord_house = (divs[lagna_lord].sign - lag) % 12 + 1 if lagna_lord in divs else None
    return {"varga": f"D{n}", "name": T.VARGAS[n]["name"], "method": method, "lagna": T.SIGNS[lag], "lagna_lord": lagna_lord,
            "lagna_lord_house": lord_house, "lagna_lord_sign": T.SIGNS[divs[lagna_lord].sign], "houses": houses,
            "planet_houses": {b: (divs[b].sign - lag) % 12 + 1 for b in T.PLANETS}}


def shodashavarga_table(chart: Chart, vargas: Optional[List[int]] = None, method: str = "parashara") -> Dict[str, Any]:
    vargas = vargas or T.CORE_VARGAS
    table = {}
    for b in bodies(chart):
        table[b] = {f"D{n}": T.SIGNS[divide_body(chart, b, n, method).sign] for n in vargas}
    return {"vargas": [f"D{n}" for n in vargas], "method": method, "table": table}


# --------------------------------------------------------------------------------------------------------------------
# vargottama
# --------------------------------------------------------------------------------------------------------------------
def vargottama(chart: Chart, vargas: Optional[List[int]] = None) -> Dict[str, Any]:
    vargas = [n for n in (vargas or T.CORE_VARGAS) if n != 1]
    out = {}
    for b in bodies(chart):
        s0 = C.sign_of(chart.lon[b])
        same = [f"D{n}" for n in vargas if divide_body(chart, b, n).sign == s0]
        out[b] = {"d1_sign": T.SIGNS[s0], "vargottama_navamsa": divide_body(chart, b, 9).sign == s0, "same_sign_in": same, "count": len(same)}
    strong = [b for b, v in out.items() if v["vargottama_navamsa"]]
    return {"definition": "Vargottama = same sign in D1 and D9 (classical). `same_sign_in` lists every other varga repeating the D1 sign.",
            "navamsa_vargottama": strong, "bodies": out}


# --------------------------------------------------------------------------------------------------------------------
# dignities across vargas
# --------------------------------------------------------------------------------------------------------------------
def varga_dignities(chart: Chart, vargas: Optional[List[int]] = None, friendship_basis: str = "rasi", method: str = "parashara") -> Dict[str, Any]:
    vargas = vargas or T.CORE_VARGAS
    out: Dict[str, Any] = {}
    for p in T.SEVEN:
        row = {}
        for n in vargas:
            d = divide_body(chart, p, n, method)
            basis = basis_signs(chart, friendship_basis, n, method)
            deg = chart.lon[p] % 30 if n == 1 else None
            cat = sign_category(p, d.sign, basis, deg)
            row[f"D{n}"] = {"sign": T.SIGNS[d.sign], "dignity": cat["dignity"], "relation_to_sign_lord": cat["category"], "sign_lord": cat["sign_lord"],
                            "good_varga": cat["good"]}
        out[p] = row
    return {"friendship_basis": friendship_basis, "method": method, "note": "Rahu/Ketu have no classical varga dignity and are omitted.", "planets": out}


# --------------------------------------------------------------------------------------------------------------------
# Vimshopaka
# --------------------------------------------------------------------------------------------------------------------
def _tier(score: float) -> str:
    if score < 5:
        return "below 5: not capable of giving auspicious results"
    if score < 10:
        return "5-10: gives some good effects"
    if score < 15:
        return "10-15: mediocre effects"
    return "above 15: wholly favourable"


def vimshopaka(chart: Chart, scheme: str = "shodashavarga", friendship_basis: str = "rasi", method: str = "parashara",
               debilitation_lowest: bool = True, detail: bool = True, exalted_as_own: bool = True) -> Dict[str, Any]:
    scheme = scheme.lower()
    if scheme not in T.VIMSHOPAKA_SCHEMES:
        raise C.VargaError(f"scheme must be one of {list(T.VIMSHOPAKA_SCHEMES)}")
    weights = T.VIMSHOPAKA_SCHEMES[scheme]
    res: Dict[str, Any] = {}
    for p in T.SEVEN:
        total = 0.0
        good = 0
        rows = []
        for n, w in weights.items():
            d = divide_body(chart, p, n, method)
            basis = basis_signs(chart, friendship_basis, n, method)
            deg = chart.lon[p] % 30 if n == 1 else None
            cat = sign_category(p, d.sign, basis, deg, debilitation_lowest, exalted_as_own)
            vishwa = T.VARGA_VISHWA[cat["category"]]
            pts = w * vishwa / 20.0
            total += pts
            good += 1 if cat["good"] else 0
            rows.append({"varga": f"D{n}", "weight": w, "sign": T.SIGNS[d.sign], "sign_lord": cat["sign_lord"], "dignity": cat["dignity"],
                         "state": T.VARGA_VISHWA_NAMES[cat["category"]], "relation": cat["category"], "vishwa": vishwa, "points": r(pts, 3)})
        combust = is_combust(chart, p)
        classical_count = 0 if combust else good
        names = T.VARGA_VISESHA[scheme]
        entry = {"score": r(total, 2), "out_of": 20, "assessment": _tier(total), "good_vargas": good, "good_varga_name": names.get(good),
                 "combust": combust, "classical_good_vargas": classical_count, "classical_name": names.get(classical_count)}
        if combust:
            entry["note"] = "Combust: BPHS 6.53 says divisions of a combust graha are not counted as good, so classical_good_vargas is 0."
        if detail:
            entry["vargas"] = rows
        res[p] = entry
    ranking = sorted(res, key=lambda k: -res[k]["score"])
    return {"scheme": scheme, "weights": {f"D{n}": w for n, w in weights.items()}, "friendship_basis": friendship_basis,
            "method": method, "debilitation_lowest": debilitation_lowest, "exalted_as_own": exalted_as_own, "ranking": ranking,
            "planets": res,
            "source": "BPHS 7.17-27. Dignity points (varga vishwa): own/exalted 20, adhimitra 18, mitra 15, sama 10, shatru 7, adhishatru 5."}


def vimshopaka_all(chart: Chart, friendship_basis: str = "rasi", method: str = "parashara") -> Dict[str, Any]:
    table = {p: {} for p in T.SEVEN}
    for sc in T.VIMSHOPAKA_SCHEMES:
        v = vimshopaka(chart, sc, friendship_basis, method, detail=False)
        for p in T.SEVEN:
            table[p][sc] = v["planets"][p]["score"]
    return {"friendship_basis": friendship_basis, "scores_out_of_20": table}


# --------------------------------------------------------------------------------------------------------------------
# Saptavargaja bala (Shadbala component)
# --------------------------------------------------------------------------------------------------------------------
def saptavargaja(chart: Chart, friendship_basis: str = "rasi", method: str = "parashara", moolatrikona_by_degree: bool = True) -> Dict[str, Any]:
    res = {}
    for p in T.SEVEN:
        total = 0.0
        rows = []
        for n in T.SAPTAVARGAJA_VARGAS:
            d = divide_body(chart, p, n, method)
            basis = basis_signs(chart, friendship_basis, n, method)
            dig = basic_dignity(p, d.sign, chart.lon[p] % 30 if n == 1 else None)
            lord = T.SIGN_LORDS[d.sign]
            mt_sign_only = (not moolatrikona_by_degree) and n == 1 and d.sign == T.MOOLATRIKONA[p][0]
            if dig == "moolatrikona" or mt_sign_only:
                cat = "moolatrikona"
            elif p == lord:
                cat = "own"
            else:
                cat = compound_relation(p, lord, basis)
            pts = T.SAPTAVARGAJA_POINTS[cat]
            total += pts
            rows.append({"varga": f"D{n}", "sign": T.SIGNS[d.sign], "sign_lord": lord, "state": cat, "virupas": pts})
        res[p] = {"virupas": r(total, 3), "rupas": r(total / 60, 3), "vargas": rows}
    return {"friendship_basis": friendship_basis, "method": method, "moolatrikona_by_degree": moolatrikona_by_degree,
            "vargas": [f"D{n}" for n in T.SAPTAVARGAJA_VARGAS],
            "points": T.SAPTAVARGAJA_POINTS,
            "note": ("Moolatrikona (45) is recognised by degree in D1 only; in other vargas a moolatrikona sign is scored as own sign (30) "
                     "because it is always also the planet's own sign. Exaltation has no separate score here: the sign-lord relation is used."),
            "planets": res}


# --------------------------------------------------------------------------------------------------------------------
# specific varga analyses
# --------------------------------------------------------------------------------------------------------------------
def shashtiamsa_analysis(chart: Chart) -> Dict[str, Any]:
    rows = []
    for b in bodies(chart):
        d = divide_body(chart, b, 60)
        name, nat, idx = C.d60_entry(d)
        rows.append({"body": b, "natal": dms(chart.lon[b]), "d60_sign": T.SIGNS[d.sign], "part_number": d.part + 1, "bphs_list_position": idx,
                     "name": name,
                     "nature": "benefic" if nat == "B" else "malefic", "natal_sign_polarity": "odd" if C.is_odd(d.natal_sign) else "even",
                     "degrees_to_next_boundary": r(d.part_size - d.deg_in_part, 4), "disputed": T.SHASHTIAMSA_DISPUTED.get(idx)})
    ben = [x["body"] for x in rows if x["nature"] == "benefic"]
    mal = [x["body"] for x in rows if x["nature"] == "malefic"]
    return {"rule": ("Degrees x 2 counted from the natal sign gives the D60 sign (BPHS 6.33-41); names run forward in odd signs and reverse in even signs. "
                     "part_number = which half-degree part of the natal sign (1-60); bphs_list_position = the name's place in the BPHS odd-sign list "
                     "(equal to part_number in odd signs, 61 - part_number in even signs)."),
            "bodies": rows, "benefic": ben, "malefic": mal,
            "caveat": ("Names are from BPHS; the benefic/malefic classification is the commentarial tradition and a few entries are disputed. "
                       "Each D60 part is only 0.5° (about 2 minutes of Lagna time) so verify birth time."),
            "reading": "BPHS 6.41/7.5: grahas in benefic Shashtiamsas give auspicious, in malefic ones inauspicious results."}


def trimsamsa_analysis(chart: Chart) -> Dict[str, Any]:
    rows = []
    for b in bodies(chart):
        d = divide_body(chart, b, 30)
        lord = C.d30_lord(d)
        row = {"body": b, "natal": dms(chart.lon[b]), "d30_sign": T.SIGNS[d.sign], "trimsamsa_lord": lord, "deity": C.deity(d),
               "segment_degrees": d.part_size, "lord_is_natural_malefic": lord in ("Mars", "Saturn")}
        if b == "Sun":
            row["reads_like"] = "Mars (BPHS 7.16: Surya akin to Mangala in Trimshamsa)"
        if b == "Moon":
            row["reads_like"] = "Venus (BPHS 7.16: Chandra akin to Shukra in Trimshamsa)"
        rows.append(row)
    return {"rule": "Unequal division. Odd signs: Mars 5, Saturn 5, Jupiter 8, Mercury 7, Venus 5 (degrees); even signs reversed.",
            "bodies": rows, "theme": T.VARGAS[30]["themes"]}


def hora_analysis(chart: Chart) -> Dict[str, Any]:
    rows = []
    for p in T.SEVEN:
        d = divide_body(chart, p, 2)
        lord = C.hora_lord(d)
        if p == "Mercury":
            favourable = True
        elif p in T.HORA_SUN_PLANETS:
            favourable = lord == "Sun"
        else:
            favourable = lord == "Moon"
        first_half = d.part == 0
        rows.append({"planet": p, "natal": dms(chart.lon[p]), "hora_lord": lord, "d2_sign": T.SIGNS[d.sign], "in_favourable_hora": favourable,
                     "hora_powerful_by_polarity": first_half, "phase": d.phase})
    return {"rule": ("BPHS 7.13-16: Jupiter, Sun, Mars give pronounced effects in the Sun's hora; Moon, Venus, Saturn in the Moon's hora; "
                     "Mercury in both. The Sun's hora is powerful in odd signs, the Moon's in even signs (i.e. the first half of any sign)."),
            "planets": rows}


def planet_report(chart: Chart, planet: str, vargas: Optional[List[int]] = None, method: str = "parashara") -> Dict[str, Any]:
    planet = planet.strip().capitalize()
    if planet not in chart.lon:
        raise C.VargaError(f"Unknown body '{planet}'. Use one of {bodies(chart)}")
    vargas = vargas or T.CORE_VARGAS
    rows = [body_row(chart, planet, n, method) for n in vargas]
    s0 = C.sign_of(chart.lon[planet])
    same = [f"D{n}" for n in vargas if n != 1 and divide_body(chart, planet, n, method).sign == s0]
    out = {"body": planet, "natal": dms(chart.lon[planet]), "vargas": rows, "repeats_d1_sign_in": same}
    if planet in T.SEVEN:
        out["vimshopaka"] = {sc: vimshopaka(chart, sc, detail=False)["planets"][planet]["score"] for sc in T.VIMSHOPAKA_SCHEMES}
        out["combust"] = is_combust(chart, planet)
    return out


def bhava_lord_check(chart: Chart) -> Dict[str, Any]:
    """BPHS 7.7-8: a bhava whose lord is in a malefic Shashtiamsa diminishes; one whose lord is in a good Shodashamsa flourishes."""
    if not chart.has_lagna:
        raise C.VargaError("Needs a Lagna.")
    lag = C.sign_of(chart.lon["Lagna"])
    rows = []
    for h in range(12):
        s = (lag + h) % 12
        lord = T.SIGN_LORDS[s]
        d60 = divide_body(chart, lord, 60)
        name, nat, idx = C.d60_entry(d60)
        d16 = divide_body(chart, lord, 16)
        basis = d1_signs(chart)
        cat = sign_category(lord, d16.sign, basis)
        rows.append({"house": h + 1, "sign": T.SIGNS[s], "lord": lord, "lord_d60_sign": T.SIGNS[d60.sign], "lord_d60_name": name,
                     "lord_d60_nature": "benefic" if nat == "B" else "malefic", "bhava_effect": "diminishes (BPHS 7.7)" if nat == "M" else "no diminishing from D60",
                     "lord_d16_sign": T.SIGNS[d16.sign], "lord_d16_good_varga": cat["good"], "lord_d16_relation": cat["category"]})
    return {"houses": rows,
            "note": ("D60 rule is explicit in BPHS. BPHS does not define 'benefic Shodashamsa' in the verses; here it is read as the lord being in a good "
                     "D16 sign (own/exalted/moolatrikona), an interpretive proxy shown with its relation so you can judge it yourself.")}


def topic_vargas(topic: str) -> Dict[str, Any]:
    t = topic.strip().lower()
    hits = {k: v for k, v in T.TOPIC_VARGAS.items() if t in k or k in t}
    if not hits:
        words = [w for w in t.replace(",", " ").split() if len(w) > 2]
        hits = {k: v for k, v in T.TOPIC_VARGAS.items() if any(w in k or k in w for w in words)}
    out = []
    for k, v in hits.items():
        out.append({"topic": k, "vargas": [{"varga": f"D{n}", "name": T.VARGAS[n]["name"], "themes": T.VARGAS[n]["themes"]} for n in v]})
    return {"query": topic, "matches": out, "available_topics": sorted(T.TOPIC_VARGAS)}


def compare_methods(chart: Chart, n: int) -> Dict[str, Any]:
    out = {}
    for m in C.methods_for(n):
        out[m] = {b: T.SIGNS[divide_body(chart, b, n, m).sign] for b in bodies(chart)}
    differing = [m for m in out if m != "parashara" and out[m] != out["parashara"]]
    return {"varga": f"D{n}", "methods": out, "method_notes": {m: C.SPECIAL[m][n] for m in out if m in C.SPECIAL},
            "methods_that_differ_from_parashara": differing,
            "note": ("parashara = BPHS rule (default; for D81/D108/D144 the nested Jagannatha Hora rule). cyclic / even_reversed / somanatha are "
                     "Parivritti (Jaimini-school) schemes; the other names are single-division variants from Jagannatha Hora. D11 parashara "
                     "uses the Sanjay Rath rule.")}


# --------------------------------------------------------------------------------------------------------------------
# Pushkara Navamsa and Pushkara Bhaga
# --------------------------------------------------------------------------------------------------------------------
def pushkara_arcs() -> List[Dict[str, Any]]:
    """The 24 Pushkara Navamsa arcs."""
    out = []
    for s in range(12):
        for part in T.PUSHKARA_PARTS[C.element(s)]:
            lo = part * 30 / 9
            nav = C.divide(s * 30 + lo + 0.01, 9)
            out.append({"sign": T.SIGNS[s], "from": r(lo, 4), "to": r(lo + 30 / 9, 4), "from_dms": f"{int(lo)}°{round((lo % 1) * 60):02d}'",
                        "to_dms": f"{int(lo + 30 / 9)}°{round(((lo + 30 / 9) % 1) * 60):02d}'", "navamsa_number": part + 1,
                        "navamsa_sign": T.SIGNS[nav.sign], "navamsa_lord": T.SIGN_LORDS[nav.sign], "vargottama": nav.sign == s})
    return out


def pushkara_analysis(chart: Chart, bhaga_scheme: str = "element") -> Dict[str, Any]:
    if bhaga_scheme not in T.PUSHKARA_BHAGA:
        raise C.VargaError(f"bhaga_scheme must be one of {list(T.PUSHKARA_BHAGA)}")
    rows = []
    for b in bodies(chart):
        lon = chart.lon[b]
        s = C.sign_of(lon)
        d = lon - 30 * s
        nav = C.divide(lon, 9)
        in_nav = nav.part in T.PUSHKARA_PARTS[C.element(s)]
        schemes = {}
        for name, tbl in T.PUSHKARA_BHAGA.items():
            bh = tbl[s]
            schemes[name] = {"bhaga_degree": bh, "arc": f"{bh - 1}°-{bh}°", "in_bhaga": bh - 1 <= d < bh, "distance_deg": r(abs(d - (bh - 0.5)), 3)}
        rows.append({"body": b, "natal": dms(lon), "navamsa_sign": T.SIGNS[nav.sign], "navamsa_part": nav.part + 1,
                     "in_pushkara_navamsa": in_nav, "pushkara_navamsa_lord": T.SIGN_LORDS[nav.sign] if in_nav else None,
                     "pushkara_and_vargottama": bool(in_nav and nav.sign == s), "in_pushkara_bhaga": schemes[bhaga_scheme]["in_bhaga"],
                     "bhaga": schemes[bhaga_scheme], "other_scheme_in_bhaga": {k: v["in_bhaga"] for k, v in schemes.items()}})
    return {"bhaga_scheme": bhaga_scheme,
            "rule": ("Each sign has two Pushkara Navamsas (24 in all): fire signs 7th and 9th navamsa, earth 3rd and 5th, air 6th and 8th, water 1st "
                     "and 3rd. Eighteen are in Venus/Jupiter navamsa signs, six in Moon/Mercury ones; three are also vargottama (Taurus in Taurus, "
                     "Cancer in Cancer, Sagittarius in Sagittarius). Pushkara Bhaga is a single degree (the arc ending at the listed degree); two "
                     "tables exist: 'element' (21/14/24/7 by element) and 'jataka_parijata' (per sign)."),
            "in_pushkara_navamsa": [x["body"] for x in rows if x["in_pushkara_navamsa"]],
            "in_pushkara_bhaga": [x["body"] for x in rows if x["in_pushkara_bhaga"]], "bodies": rows}


# --------------------------------------------------------------------------------------------------------------------
# Jaimini Chara Karakas, Karakamsa and Swamsa
# --------------------------------------------------------------------------------------------------------------------
def _karaka_order(chart: Chart, scheme: str):
    """Returns (list of (role index, planet|None, value used), notes)."""
    seven = [(p, chart.lon[p] % 30) for p in T.SEVEN]
    s7 = sorted(seven, key=lambda x: x[1], reverse=True)
    eight = list(seven) + [("Rahu", 30.0 - chart.lon["Rahu"] % 30)]
    s8 = sorted(eight, key=lambda x: x[1], reverse=True)
    notes = []
    if scheme == "mixed":
        degs = [int(v) for _, v in seven]
        scheme = "eight" if len(set(degs)) != len(degs) else "seven_pk_merged_mk"
        notes.append(f"mixed rule resolved to the '{scheme}' scheme ({'a shared whole degree exists' if scheme == 'eight' else 'no shared whole degree'}).")
    if scheme == "eight":
        order = s8
    elif scheme == "seven":
        order = s7[:4] + [None] + s7[4:]
    elif scheme == "seven_pk_merged_mk":
        order = s7[:5] + [s7[3]] + s7[5:]
    else:
        raise C.VargaError(f"scheme must be one of {list(T.KARAKA_SCHEMES)}")
    return order, scheme, notes


def chara_karakas(chart: Chart, scheme: str = "eight") -> Dict[str, Any]:
    scheme = scheme.lower()
    order, used, notes = _karaka_order(chart, scheme)
    roles = []
    for (abbr, name), item in zip(T.KARAKA_ROLES, order):
        if item is None:
            roles.append({"role": abbr, "name": name, "planet": None, "note": "not used in this scheme"})
            continue
        p, v = item
        roles.append({"role": abbr, "name": name, "planet": p, "degree_in_sign": r(chart.lon[p] % 30, 4),
                      "value_used": r(v, 4), "natal": dms(chart.lon[p])})
    ak = roles[0]["planet"]
    d9 = divide_body(chart, ak, 9)
    kara_sign = d9.sign
    in_d9 = {b: C.divide(chart.lon[b], 9).sign for b in bodies(chart)}
    from_k_d9 = {b: (in_d9[b] - kara_sign) % 12 + 1 for b in T.PLANETS}
    from_k_d1 = {b: (C.sign_of(chart.lon[b]) - kara_sign) % 12 + 1 for b in T.PLANETS}
    twelfth_sign = (kara_sign + 11) % 12
    ishta = [b for b in T.PLANETS if in_d9[b] == twelfth_sign]
    out = {"scheme": used, "scheme_description": T.KARAKA_SCHEMES[used], "notes": notes, "karakas": roles,
           "atmakaraka": ak, "karakamsa": {"sign": T.SIGNS[kara_sign], "lord": T.SIGN_LORDS[kara_sign], "definition":
           "Karakamsa = the Navamsa sign of the Atmakaraka; Swamsa is the same sign read in the Rasi chart."},
           "houses_from_karakamsa_in_navamsa": {h + 1: [b for b in T.PLANETS if from_k_d9[b] == h + 1] for h in range(12)},
           "houses_from_karakamsa_in_rasi": {h + 1: [b for b in T.PLANETS if from_k_d1[b] == h + 1] for h in range(12)},
           "ishta_devata_indicator": {"twelfth_from_karakamsa_sign": T.SIGNS[twelfth_sign], "grahas_there_in_navamsa": ishta,
                                      "else_lord_of_that_sign": T.SIGN_LORDS[twelfth_sign] if not ishta else None,
                                      "note": "Jaimini: the graha in the 12th from Karakamsa (else its lord) indicates the Ishta Devata; the deity assigned to each graha varies by school and is not given here."}}
    if chart.has_lagna:
        out["lagna_navamsa_sign"] = T.SIGNS[in_d9["Lagna"]]
    return out
