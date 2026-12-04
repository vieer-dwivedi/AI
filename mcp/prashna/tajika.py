"""Tajika (Neelakantha) machinery for Prashna: aspects, deeptamsa orbs, Ithasala/Easarapha and the sixteen yogas.

Sources: Tajika Neelakantha (Neelakantha, c. 1587 CE) via its Prasna Tantra compilation, Charak's Textbook of
Varshaphala, the Mandhata/Medium 'Tajik Yogas in Prasna Shastra' notes, Sanketa Nidhi. Where schools differ the
choice is stated in `note`/`variant` fields.
"""

from __future__ import annotations

from typing import Any, Optional

import astro as A
import data as D

SEVEN = D.SEVEN


# ------------------------------------------------------------------------------------ aspects
def tajika_aspect(sign_a: int, sign_b: int) -> dict[str, Any]:
    """Tajika aspect between two signs (symmetric): conjunction; friendly (sextile 3/11, trine 5/9); hostile (square
    4/10, opposition 7); none for 2/12 and 6/8 (no aspect between planets so placed)."""
    n = D.count_from(sign_a, sign_b)
    if n == 1:
        return {"type": "conjunction", "kind": "conjunction", "count": n,
                "strength": "full strength (Neelakantha calls the 1st/7th 'secretly hostile'; many Tajika writers treat the conjunction as neutral)"}
    if n in (3, 11):
        return {"type": "sextile", "kind": "friendly", "count": n, "strength": "friendly (mitra)"}
    if n in (5, 9):
        return {"type": "trine", "kind": "friendly", "count": n, "strength": "friendly, strongest (mitra)"}
    if n in (4, 10):
        return {"type": "square", "kind": "hostile", "count": n, "strength": "hostile (shatru)"}
    if n == 7:
        return {"type": "opposition", "kind": "hostile", "count": n, "strength": "hostile (shatru)"}
    return {"type": "none", "kind": "none", "count": n}


def orb_between(p: str, q: str, rule: str = "half_sum") -> float:
    """Mutual orb (degrees). 'half_sum' = (deeptamsa_p + deeptamsa_q)/2 (default, the standard Tajika reading);
    'each_within_other' = the smaller of the two deeptamsas (Mandhata-style strict reading)."""
    dp, dq = D.DEEPTAMSA[p], D.DEEPTAMSA[q]
    return (dp + dq) / 2.0 if rule == "half_sum" else min(dp, dq)


def faster(p: str, q: str) -> str:
    """Faster of two planets by mean speed (Moon > Mercury > Venus > Sun > Mars > Jupiter > Saturn)."""
    return p if D.MEAN_SPEED[p] >= D.MEAN_SPEED[q] else q


def pair(ch: A.Chart, p: str, q: str, rule: str = "half_sum") -> dict[str, Any]:
    """Relationship between two of the seven planets: aspect, applying (Ithasala) / separating (Easarapha)."""
    if p == q:
        raise A.PrashnaError("A planet cannot form a yoga with itself.")
    bp, bq = ch.p(p), ch.p(q)
    f = faster(p, q)
    s = q if f == p else p
    bf, bs = ch.p(f), ch.p(s)
    asp = tajika_aspect(bf.sign, bs.sign)
    orb = orb_between(p, q, rule)
    out: dict[str, Any] = {"faster": f, "slower": s, "aspect": asp, "orb": round(orb, 2),
                           "faster_degree": round(bf.deg, 3), "slower_degree": round(bs.deg, 3),
                           "faster_retrograde": bf.true_retro, "slower_retrograde": bs.true_retro,
                           "status": "none", "difference": None}
    # Rashyanta (sign-end) approach counts as Tambira, handled separately; here only aspected pairs.
    if asp["kind"] == "none":
        out["note"] = "no Tajika aspect between these signs (2nd/12th or 6th/8th)"
        return out
    diff = bs.deg - bf.deg   # advancement of slower minus faster (degrees within sign)
    out["difference"] = round(diff, 3)
    if 0 <= diff <= orb:
        out["status"] = "ithasala"
        out["subtype"] = ("poorna (complete: within about one arc-minute; Prasna Tantra)" if diff <= 1.0 / 60.0
                          else "vartamana (present, in orb)")
        out["degrees_to_perfect"] = round(diff, 3)
    elif orb < diff <= orb + 1.0:
        out["status"] = "ithasala"
        out["subtype"] = "bhavishya (about to enter orb: future)"
        out["degrees_to_perfect"] = round(diff, 3)
    elif -orb <= diff < 0:
        out["status"] = "easarapha"
        out["subtype"] = "separating: the faster planet has passed the slower one"
        out["degrees_past"] = round(-diff, 3)
    return out


def applies_to(ch: A.Chart, fast: str, slow: str, rule: str = "half_sum") -> bool:
    """Is `fast` (less advanced) in Ithasala with `slow`, regardless of which is naturally faster?"""
    bf, bs = ch.p(fast), ch.p(slow)
    if tajika_aspect(bf.sign, bs.sign)["kind"] == "none":
        return False
    diff = bs.deg - bf.deg
    return 0 <= diff <= orb_between(fast, slow, rule) + 1.0 and D.MEAN_SPEED[fast] > D.MEAN_SPEED[slow]


def strong(ch: A.Chart, p: str) -> bool:
    return ch.p(p).dignity.get("state") in ("exalted", "own", "moolatrikona") and not ch.p(p).combust


def weak(ch: A.Chart, p: str) -> bool:
    b = ch.p(p)
    return (b.dignity.get("state") in ("debilitated", "enemy sign") or b.combust
            or D.house_of(b.sign, ch.lagna_sign) in D.DUSTHANA)


# ------------------------------------------------------------------------------------ Moon
def moon_relations(ch: A.Chart, rule: str = "half_sum") -> dict[str, Any]:
    """Moon's applying (Ithasala) and separating (Easarapha) links to the other six planets."""
    applying, separating = [], []
    for q in SEVEN:
        if q == "Moon":
            continue
        r = pair(ch, "Moon", q, rule)
        if r["status"] == "ithasala":
            applying.append({"planet": q, "aspect": r["aspect"]["type"], "kind": r["aspect"]["kind"],
                             "degrees_to_perfect": r["degrees_to_perfect"], "subtype": r["subtype"]})
        elif r["status"] == "easarapha":
            separating.append({"planet": q, "aspect": r["aspect"]["type"], "degrees_past": r["degrees_past"]})
    applying.sort(key=lambda x: x["degrees_to_perfect"])
    return {"applying": applying, "separating": separating, "void_of_course_tajika": not applying,
            "note": "Moon with no Ithasala to any planet is 'void' in the Tajika sense (no support for the matter)."}


# ------------------------------------------------------------------------------------ sixteen yogas
def _y(name: str, formed: bool, detail: str, meaning: str, weight: float, **extra: Any) -> dict[str, Any]:
    d = {"yoga": name, "formed": formed, "detail": detail, "meaning": meaning, "weight": weight if formed else 0.0}
    d.update(extra)
    return d


def sixteen_yogas(ch: A.Chart, lagnesha: str, karyesha: str, rule: str = "half_sum") -> dict[str, Any]:
    """Evaluate all sixteen Tajika yogas between the Lagnesha (querist) and the Karyesha (lord of the house of
    the matter). Nodes cannot be lagnesha/karyesha in Tajika (only the seven planets); if the lord is one of
    them it is used as is. Returns each yoga with `formed`, a plain explanation and a signed weight used by the
    judgement engine (positive = the matter is promised, negative = denied/obstructed)."""
    L, K = lagnesha, karyesha
    out: list[dict[str, Any]] = []
    if L == K:
        # a single planet rules both: its own strength and the Moon's support decide
        mr = moon_relations(ch, rule)
        same = {"yoga": "Lagnesha = Karyesha", "formed": True,
                "detail": f"{L} rules both the Lagna and the house of the matter",
                "meaning": "Querist and matter are one: judge from that planet's strength and the Moon's applying links",
                "weight": 1.0 if strong(ch, L) else (-1.0 if weak(ch, L) else 0.0)}
        out.append(same)
        return {"lagnesha": L, "karyesha": K, "pair": None, "moon": mr, "yogas": out}
    pr = pair(ch, L, K, rule)
    ith = pr["status"] == "ithasala"
    eas = pr["status"] == "easarapha"
    f, s = pr["faster"], pr["slower"]
    mr = moon_relations(ch, rule)
    house = {n: D.house_of(ch.p(n).sign, ch.lagna_sign) for n in SEVEN}

    # 1 Ikkabala
    ik = all(house[n] in D.KENDRA + D.PANAPHARA for n in SEVEN)
    out.append(_y("Ikkabala", ik, "all seven planets in kendras and panaparas (1,2,4,5,7,8,10,11)",
                  "strong, prosperous: success in the undertaking", 2.0))
    # 2 Induvara
    iv = all(house[n] in D.APOKLIMA for n in SEVEN)
    out.append(_y("Induvara", iv, "all seven planets in apoklimas (3,6,9,12)",
                  "failure, loss of hope", -2.0))
    # 3 Ithasala
    w = 0.0
    if ith:
        sub = pr["subtype"]
        w = 3.0 if sub.startswith("poorna") else 2.5 if sub.startswith("vartamana") else 1.5
        if pr["aspect"]["kind"] == "hostile":
            w -= 1.0
        if pr["faster_retrograde"] or pr["slower_retrograde"]:
            w -= 0.5
    out.append(_y("Ithasala (Muthashila)", ith,
                  f"{f} (faster) applies to {s}: {pr['aspect']['type']} aspect, {pr.get('subtype', '')}, "
                  f"{pr.get('degrees_to_perfect', '')}° to perfect (orb {pr['orb']}°)" if ith else "no applying link between lagnesha and karyesha",
                  "the matter will be accomplished; friendly aspect = easily, hostile aspect = with obstruction. "
                  "Distance in degrees measures the time to fulfilment.", w, status=pr["status"]))
    # 4 Easarapha
    out.append(_y("Easarapha (Ishrafa)", eas,
                  f"{f} has already passed {s} by {pr.get('degrees_past', '')}°" if eas else "no separating link",
                  "the matter is past its moment: it was possible earlier but is now slipping away / already decided",
                  -2.0, status=pr["status"]))
    # 5 Nakta (translation of light)
    nak = None
    for T in SEVEN:
        if T in (L, K):
            continue
        if D.MEAN_SPEED[T] > max(D.MEAN_SPEED[L], D.MEAN_SPEED[K]):
            bf_, bs_, bt = ch.p(f), ch.p(s), ch.p(T)
            if (tajika_aspect(bt.sign, bf_.sign)["kind"] != "none" and tajika_aspect(bt.sign, bs_.sign)["kind"] != "none"
                    and bf_.deg < bt.deg < bs_.deg
                    and abs(bt.deg - bf_.deg) <= orb_between(T, f, rule) and abs(bs_.deg - bt.deg) <= orb_between(T, s, rule)
                    and pr["aspect"]["kind"] == "none"):
                nak = T
                break
    out.append(_y("Nakta", nak is not None,
                  f"{nak} (faster than both) lies between and carries light from {f} to {s}" if nak else
                  "needs: no direct aspect between lagnesha and karyesha, and a planet faster than both, in aspect with both, between them",
                  "the matter is accomplished through a go-between (a third person or agency)", 1.5, via=nak))
    # 6 Yamaya (collection of light)
    yam = None
    for T in SEVEN:
        if T in (L, K):
            continue
        if D.MEAN_SPEED[T] < min(D.MEAN_SPEED[L], D.MEAN_SPEED[K]):
            if applies_to(ch, L, T, rule) and applies_to(ch, K, T, rule) and pr["aspect"]["kind"] == "none":
                yam = T
                break
    out.append(_y("Yamaya", yam is not None,
                  f"both apply to the slower {yam}, which collects their light" if yam else
                  "needs: no direct aspect lagnesha-karyesha, and a slower planet to which both apply",
                  "success through the help of an elder or a person of authority represented by the collecting planet",
                  1.0, via=yam))
    # 7 Manahoo
    man = None
    if ith:
        for T in ("Mars", "Saturn"):
            if T in (L, K):
                continue
            bt = ch.p(T)
            bfast = ch.p(f)
            a = tajika_aspect(bt.sign, bfast.sign)
            if a["kind"] != "none" and abs(bt.deg - bfast.deg) <= orb_between(T, f, rule):
                man = T
                break
    out.append(_y("Manahoo", man is not None,
                  f"{man} is in aspect/conjunction with the faster planet {f} within orb" if man else
                  "needs an Ithasala between lagnesha/karyesha and Mars or Saturn within the orb of the faster planet",
                  "the promised result is spoiled or turns to loss/quarrel (variant: Mars/Saturn 'carry off' the light)",
                  -2.0, via=man, variant="Definitions of Manahoo differ between texts"))
    # 8-10 Kamboola / Gairikamboola / Khallasara
    moon_links = [m["planet"] for m in mr["applying"]]
    moon_with_LK = [p for p in (L, K) if p != "Moon" and p in moon_links]
    moon_other = [p for p in moon_links if p not in (L, K)]
    mdig = ch.p("Moon").dignity.get("state")
    kam_class = ("exalted (superior)" if mdig in ("exalted", "own", "moolatrikona") else
                 "debilitated (inferior)" if mdig == "debilitated" else "mediocre")
    out.append(_y("Kamboola", ith and bool(moon_with_LK) or (L == "Moon" or K == "Moon") and ith,
                  f"Ithasala L-K together with the Moon applying to {moon_with_LK}" if moon_with_LK else
                  "needs Ithasala between lagnesha and karyesha, and the Moon in Ithasala with either of them",
                  "the best yoga: the matter is accomplished with ease and good fortune; stronger if the Moon is "
                  "well placed (own/exalted/kendra). Prasna Tantra names three grades by the Moon: exalted, mediocre, debilitated",
                  3.0, moon_with=moon_with_LK, kamboola_class=kam_class))
    gk = ith and not moon_with_LK and bool(moon_other) and "Moon" not in (L, K)
    out.append(_y("Gairikamboola", gk,
                  f"Ithasala L-K; the Moon applies to {moon_other} but not to lagnesha/karyesha" if gk else
                  "needs Ithasala L-K and the Moon linked to some other planet only",
                  "accomplished, but through unexpected/indirect channels or with delay (variant definition)", 1.0,
                  variant="Charak and Mandhata differ on the exact definition"))
    kh = ith and not moon_with_LK and not moon_other and "Moon" not in (L, K)
    out.append(_y("Khallasara", kh,
                  "Ithasala L-K but the Moon has no applying link to anyone" if kh else
                  "needs Ithasala L-K and a Moon that is unconnected (void) in the Tajika sense",
                  "negation of the Ithasala: the Moon does not endorse; results fall short", -1.5))
    # 11 Radda
    bad = []
    for p in (L, K):
        b = ch.p(p)
        if b.combust:
            bad.append(f"{p} combust")
        if b.true_retro:
            bad.append(f"{p} retrograde")
        if b.dignity.get("state") == "debilitated":
            bad.append(f"{p} debilitated")
        if house[p] in D.DUSTHANA:
            bad.append(f"{p} in house {house[p]}")
    rad = ith and bool(bad)
    out.append(_y("Radda", rad, "; ".join(bad) if rad else "needs Ithasala with a weakened lagnesha or karyesha",
                  "the Ithasala is damaged: success only after great trouble, or not at all", -1.5, afflictions=bad))
    # 12 Duphali-Kuttha
    dk = ith and strong(ch, s) and not strong(ch, f)
    out.append(_y("Duphali-Kuttha", dk,
                  f"slower {s} is strong, faster {f} is not; Ithasala between them" if dk else
                  "needs Ithasala with the slower planet strong (own/exalted) and the faster planet not",
                  "success, the strength coming from the slower planet (a senior or stable supporter)", 1.5))
    # 13 Dutthottha-Davira
    dd = None
    if weak(ch, L) and weak(ch, K):
        for T in SEVEN:
            if T in (L, K) or not strong(ch, T):
                continue
            if applies_to(ch, L, T, rule) or applies_to(ch, K, T, rule) or applies_to(ch, T, L, rule) or applies_to(ch, T, K, rule):
                dd = T
                break
    out.append(_y("Dutthottha-Davira", dd is not None,
                  f"L and K both weak, but strong {dd} links to one of them" if dd else
                  "needs both lagnesha and karyesha weak and a strong third planet linked to one of them",
                  "though the principals are weak, a strong third party brings success", 1.5, via=dd))
    # 14 Tambira
    tam = False
    b1, b2 = ch.p(f), ch.p(s)
    if (b2.sign - b1.sign) % 12 == 1 and (30 - b1.deg) + b2.deg <= orb_between(L, K, rule):
        tam = True
    out.append(_y("Tambira", tam,
                  f"{f} at {b1.deg:.2f}° is about to leave its sign towards {s} at {b2.deg:.2f}° in the next sign" if tam
                  else "needs the faster planet at the end of its sign approaching the slower in the next sign",
                  "Ithasala across the sign boundary (Rashyanta): the result comes if the faster planet is strong",
                  1.0 if strong(ch, f) else 0.0))
    # 15 Kuttha
    ku = None
    for P in SEVEN:
        if house[P] != 1:
            continue
        for Q in SEVEN:
            if Q == P:
                continue
            if house[Q] in D.KENDRA + D.PANAPHARA and strong(ch, Q) and tajika_aspect(ch.p(Q).sign, ch.p(P).sign)["kind"] in ("friendly", "hostile"):
                ku = (P, Q)
                break
        if ku:
            break
    out.append(_y("Kuttha", ku is not None,
                  f"{ku[0]} in the Lagna is aspected by {ku[1]} (strong, in a kendra/panapara)" if ku else
                  "needs a planet in the Lagna aspected by a strong planet in a kendra or panapara",
                  "fulfilment of desires; honour", 1.5))
    # 16 Durupha
    dur = house[L] in D.DUSTHANA and house[K] in D.DUSTHANA and weak(ch, L) and weak(ch, K)
    out.append(_y("Durupha", dur,
                  f"{L} in house {house[L]} and {K} in house {house[K]}, both weak" if dur else
                  "needs lagnesha and karyesha both in 6/8/12 and weak",
                  "powerless: the matter cannot be had; sorrow", -3.0))
    return {"lagnesha": L, "karyesha": K, "pair": pr, "moon": mr, "yogas": out}


# ------------------------------------------------------------------------------------ sahams (Arabic parts)
def sahams(ch: A.Chart) -> dict[str, Any]:
    """Punya, Yashas and Putra sahams (formulas on which the sources agree). Others vary between sources and are
    not computed."""
    L, S, M, J = ch.lagna, ch.p("Sun").lon, ch.p("Moon").lon, ch.p("Jupiter").lon
    if ch.is_day:
        punya = A.norm360(L + M - S)
        putra = A.norm360(L + J - M)
    else:
        punya = A.norm360(L + S - M)
        putra = A.norm360(L + M - J)
    yashas = A.norm360(L + J - punya) if ch.is_day else A.norm360(L + punya - J)

    def row(v: float) -> dict[str, Any]:
        return {"longitude": round(v, 4), "position": A.fmt_lon(v), "house": D.house_of(A.sign_of(v), ch.lagna_sign),
                "sign_lord": D.SIGN_LORDS[A.sign_of(v)]}

    return {"day_chart": ch.is_day, "punya": row(punya), "yashas": row(yashas), "putra": row(putra),
            "note": "Punya = Asc + Moon - Sun (day), Asc + Sun - Moon (night); Yashas = Asc + Jupiter - Punya; "
                    "Putra = Asc + Jupiter - Moon (day, reversed at night in Tajika Neelakantha). Formulas for the "
                    "remaining sahams disagree between sources, so they are not computed."}
