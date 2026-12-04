"""DBA C.15: yoga activation. Pure (uses dba_context.Context), no ephemeris.

Facts only. A yoga here is a STRUCTURAL pattern of the natal chart that can be tested exactly. The module lists which of
these patterns the chart contains and which of their participants are running dasha lords, because the usual principle
(progress.md R7) is that a yoga's results are expected in the periods of its participants. The one classical statement of
that principle found so far is BPHS (Sanskrit numbering) 41.16: the lords of the 2nd and 9th and the planets joined with
them give wealth in their own periods. This module says nothing about whether results follow: no source gives evidence,
and a chart with many yogas will have a participant running at almost any time.

Whole-sign logic only: conjunction = same sign (no orb), kendra = houses 1/4/7/10, trikona = 1/5/9.

SOURCE STATUS PER YOGA (see STATUS). Four rules were read in the Devanagari of BPHS on 2026-12-01 (text and verse numbers
from enjoylearningsanskrit.com; its English glosses are machine-style and sometimes wrong, so the rule wording below is
my own reading of the Sanskrit). The rest are written from memory of the common modern formulation.
  GAJA-KESARI  BPHS 36.3: `kendre devagurau lagnAc candrAd vA shubha-dRg-yute / nIcAsta-ari-gRhair hIne yogo 'yaM gajakesarI`
               = Jupiter in a kendra from the lagna OR the Moon, joined or aspected by benefics, and not debilitated,
               combust or in an enemy's sign. Three readings are offered (option `gajakesari`):
                 bphs         (default) the full verse
                 position     Jupiter in a kendra from lagna or Moon; the verse's other conditions are REPORTED, not enforced
                 moon_kendra  the popular short form: Jupiter in a kendra from the Moon, nothing else (earlier default)
               My conventions inside the verse: benefics = Venus, Mercury and the Moon when waxing (Moon 0-180 deg ahead
               of the Sun); Jupiter itself is the subject, so it is not its own benefic; enemy sign = the dignity state of
               dba_context (compound or natural relation per `compound_relations`); combust = the dossier's orb table;
               debilitated = Jupiter in Capricorn. A Mercury that is joined by a malefic is flagged, not excluded.
  MAHAPURUSHA  BPHS 75.1-2: Mars, Mercury, Jupiter, Venus, Saturn (in that order Ruchaka, Bhadra, Hamsa, Malavya, Shasha)
               in own or exaltation sign, in a kendra, AND STRONG (balibhiH). The verse names no moolatrikona and no
               reference point other than the kendras; the lagna is used. STRENGTH IS NOT TESTED (no Shadbala yet);
               the entry says so in `untested_conditions`. A planet in an own sign is tested by SIGN, so a moolatrikona
               degree band inside an own sign counts (the dignity state is reported next to it).
  KENDRA-TRIKONA  BPHS 41.28: kendras are Vishnu's places and trikonas Lakshmi's; from the connection (sambandha) of their
               lords a Raja Yoga is declared. The verse does not list the kinds of connection; the `links` option
               (conjunction, exchange, mutual_aspect default, aspect optional) is a convention. The lagna lord counts as
               both a kendra and a trikona lord.
  DHANA        BPHS 41.2-15 (read 2026-12-01), fourteen combinations, all structural:
               41.2-8   the 5th house is the own sign of X, X sits in it, and the 11th house holds Y (Venus: Mars; Mercury: Moon,
                        Mars and Jupiter; Sun: Saturn, Moon and Jupiter; Saturn: Sun and Moon; Jupiter: Mercury; Mars: Venus;
                        Moon: Saturn). Where several planets are named, all must be in the 11th (`-AaDhye` = rich in them).
               41.9-15  the lagna is the own sign of X, X sits in it (the lagna lord in the lagna), and each of the named
                        planets conjoins or aspects the lagna sign (Sun: Mars, Jupiter; Moon: Mercury, Jupiter; Mars: Mercury,
                        Venus, Saturn; Mercury: Saturn, Jupiter; Jupiter: Mercury, Mars; Venus: Saturn, Mercury; Saturn: Mars,
                        Jupiter). `yukte drishte` is read as "conjoins or aspects" for EACH named planet; aspects are the
                        whole-sign graha drishti of dba_context (7th for all, Mars 4/8, Jupiter 5/9, Saturn 3/10).
               BPHS 41.17 adds that results are to be judged by benefic / malefic and strength; not done here.
  More BPHS ch.36 yogas, all read in the Devanagari on 2026-12-02, built only where no strength test is needed (benefic =
  Venus, Mercury, Jupiter, and the Moon when waxing; every other planet incl. the nodes and a waning Moon is "not benefic"):
    AMALA 36.5      the 10th house from the lagna (or from the Moon) is joined or aspected ONLY by benefics (at least one)
    KALANIDHI 36.31 Jupiter in the 2nd or 5th from the lagna and (Mercury and Venus both join or aspect it, or it is in a
                    sign of Mercury or Venus)
    HARI / HARA / BRAHMA 36.35-36  benefics occupy ALL of: the 2nd, 12th and 8th from the 2nd lord (Hari); the 4th, 9th and 8th
                    from the 7th lord (Hara); the 4th, 10th and 11th from the lagna lord (Brahma). "All" is the usual reading of
                    the plural; the Sanskrit compound does not say it.
    LAGNADHI 36.37  benefics in both the 7th and the 8th from the lagna, and no malefic joins or aspects either house
    KUSUMA 36.29    lagna a fixed sign, Venus in a kendra, the Moon in a trikona (1/5/9) joined by a benefic, Saturn in the 10th
    SRINATHA 36.18  the 7th lord exalted in the 10th house and the 10th lord joined with the 9th lord. The printed text reads
                    `kImeshe` (corrupt); `kAmesha` = 7th lord is the standard reading. Because the 7th lord must be exalted in the
                    10th SIGN, this can only occur for a Sagittarius lagna (Mercury in Virgo with the Sun): rare by construction.
  Not built from ch.36 (they need a strength test or divisional charts): Kahala, Chamara, Shankha, Bheri, Mrigangka, Sarada,
  Matsya (the `caturasra` houses are ambiguous), Kurma (needs amsas), Lakshmi, Kalpadruma, Parvata (`shuddha` ambiguous), 36.38-39.
  KHADGA       BPHS 36.25: the 9th lord in the 2nd house, the 2nd lord in the 9th house, and the lagna lord in a kendra or
               trikona. Fully structural (whole-sign houses).
Written from memory, NOT checked against a text: BUDHA-ADITYA, CHANDRA-MANGALA, PARIVARTANA (the Maha / Khala / Dainya
classes are not built), YOGAKARAKA-SINGLE (one planet owning a kendra 4/7/10 and a trikona 5/9; same test as the dossier tag).
Not built: the Dhana yogas of other texts and the 2nd/9th-lord rule of BPHS 41.16 (which every chart has), Viparita Raja, Neecha Bhanga, Kemadruma,
Sunapha / Anapha / Durudhara, Kalasarpa, Nabhasa yogas, the other BPHS 36 yogas (several need a strength test or a
division chart); no strength scoring (participant facts are given as flags, no number).
"""
import dba_context as ctx

STATUS_MEMORY = "written from memory of the common formulation; not checked against a classical text; schools differ"
STATUS_GAJA_BPHS = ("checked against the Devanagari of BPHS 36.3 (Sanskrit numbering, read 2026-12-01); the benefic and "
                    "waxing-Moon conventions are mine; schools also use the shorter Moon-only form")
STATUS_GAJA_SHORT = ("the popular Moon-only short form, NOT the verse (BPHS 36.3 also allows the lagna as reference and "
                     "adds benefic contact and three exclusions); not an independent source")
STATUS = {
    "GAJA-KESARI": STATUS_GAJA_BPHS,
    "BUDHA-ADITYA": STATUS_MEMORY,
    "CHANDRA-MANGALA": STATUS_MEMORY,
    "MAHAPURUSHA": ("checked against the Devanagari of BPHS 75.1-2 (read 2026-12-01) for planets, signs and kendra; the verse "
                    "also requires the planet to be strong, which is not tested here"),
    "PARIVARTANA": STATUS_MEMORY,
    "KENDRA-TRIKONA": ("the principle is BPHS 41.28 (read 2026-12-01); the kinds of connection counted are a convention "
                       "(the verse does not list them)"),
    "YOGAKARAKA-SINGLE": STATUS_MEMORY,
    "KHADGA": "checked against the Devanagari of BPHS 36.25 (read 2026-12-01); structural reading, whole-sign houses",
    "AMALA": "checked against the Devanagari of BPHS 36.5 (read 2026-12-02); benefic convention is mine",
    "KALANIDHI": "checked against the Devanagari of BPHS 36.31 (read 2026-12-02); how the two clauses combine follows the usual reading",
    "HARI": "checked against the Devanagari of BPHS 36.35 (read 2026-12-02); `all three houses occupied` is the usual reading",
    "HARA": "checked against the Devanagari of BPHS 36.35 (read 2026-12-02); `all three houses occupied` is the usual reading",
    "BRAHMA": "checked against the Devanagari of BPHS 36.36 (read 2026-12-02); `all three houses occupied` is the usual reading",
    "LAGNADHI": "checked against the Devanagari of BPHS 36.37 (read 2026-12-02); benefic convention is mine",
    "KUSUMA": "checked against the Devanagari of BPHS 36.29 (read 2026-12-02); Moon `in a trikona` read from the lagna",
    "SRINATHA": "BPHS 36.18 (read 2026-12-02): the printed text is corrupt (`kImeshe`); 7th-lord reading is the standard emendation",
    "DHANA-5-11": "checked against the Devanagari of BPHS 41.2-8 (read 2026-12-01); structural reading, whole-sign houses",
    "DHANA-LAGNA": ("checked against the Devanagari of BPHS 41.9-15 (read 2026-12-01); `yukte drishte` read as conjoins or aspects "
                    "for each named planet, whole-sign graha drishti"),
}
# BPHS 41.2-8: (verse, planet X owning and holding the 5th, planets that must all be in the 11th)
DHANA_5_11 = ((2, "Venus", ("Mars",)), (3, "Mercury", ("Moon", "Mars", "Jupiter")), (4, "Sun", ("Saturn", "Moon", "Jupiter")),
              (5, "Saturn", ("Sun", "Moon")), (6, "Jupiter", ("Mercury",)), (7, "Mars", ("Venus",)), (8, "Moon", ("Saturn",)))
# BPHS 41.9-15: (verse, planet X owning and holding the lagna, planets that must each conjoin or aspect the lagna)
DHANA_LAGNA = ((9, "Sun", ("Mars", "Jupiter")), (10, "Moon", ("Mercury", "Jupiter")), (11, "Mars", ("Mercury", "Venus", "Saturn")),
               (12, "Mercury", ("Saturn", "Jupiter")), (13, "Jupiter", ("Mercury", "Mars")), (14, "Venus", ("Saturn", "Mercury")),
               (15, "Saturn", ("Mars", "Jupiter")))
KENDRA = (1, 4, 7, 10)
TRIKONA = (1, 5, 9)
LINKS = ("conjunction", "exchange", "mutual_aspect", "aspect")
DEFAULT_LINKS = ("conjunction", "exchange", "mutual_aspect")
GAJAKESARI_READINGS = ("bphs", "position", "moon_kendra")
DEFAULT_GAJAKESARI = "bphs"
MAHAPURUSHA = {"Mars": "Ruchaka", "Mercury": "Bhadra", "Jupiter": "Hamsa", "Venus": "Malavya", "Saturn": "Shasha"}
UNTESTED_MAHAPURUSHA = ["the planet is strong (balibhiH, BPHS 75.1): needs Shadbala, not built"]
DEFINITIONS = {
    "GAJA-KESARI": "Jupiter in a kendra from the lagna or the Moon, joined or aspected by a benefic, and not debilitated, "
                   "combust or in an enemy's sign (BPHS 36.3)",
    "GAJA-KESARI/position": "Jupiter in a kendra from the lagna or the Moon (the verse's other conditions are reported, not enforced)",
    "GAJA-KESARI/moon_kendra": "Jupiter in a kendra (1/4/7/10) from the Moon, no other condition",
    "BUDHA-ADITYA": "Sun and Mercury in the same sign",
    "CHANDRA-MANGALA": "Moon and Mars in the same sign",
    "MAHAPURUSHA": "Mars / Mercury / Jupiter / Venus / Saturn in a sign it owns or is exalted in, and in a kendra from the lagna",
    "PARIVARTANA": "two planets in each other's signs",
    "KENDRA-TRIKONA": "a kendra lord and a trikona lord (different planets) linked by the chosen link types",
    "YOGAKARAKA-SINGLE": "one planet owns both a kendra (4/7/10) and a trikona (5/9)",
    "DHANA-5-11": "the 5th house is the own sign of X and holds X, and the 11th house holds the planets BPHS 41.2-8 names for X",
    "DHANA-LAGNA": "the lagna is the own sign of X and holds X, and each planet BPHS 41.9-15 names for X conjoins or aspects the lagna",
    "AMALA": "the 10th house from the lagna or the Moon is joined or aspected only by benefics (BPHS 36.5)",
    "KALANIDHI": "Jupiter in the 2nd or 5th, joined or aspected by Mercury and Venus or in a sign of either (BPHS 36.31)",
    "HARI": "benefics in the 2nd, 12th and 8th from the 2nd lord (BPHS 36.35)",
    "HARA": "benefics in the 4th, 9th and 8th from the 7th lord (BPHS 36.35)",
    "BRAHMA": "benefics in the 4th, 10th and 11th from the lagna lord (BPHS 36.36)",
    "LAGNADHI": "benefics in the 7th and 8th from the lagna with no malefic joining or aspecting either (BPHS 36.37)",
    "KUSUMA": "fixed lagna, Venus in a kendra, Moon in a trikona with a benefic, Saturn in the 10th (BPHS 36.29)",
    "SRINATHA": "7th lord exalted in the 10th house, 10th lord joined with the 9th lord (BPHS 36.18)",
    "KHADGA": "9th lord in the 2nd house, 2nd lord in the 9th house, lagna lord in a kendra or trikona (BPHS 36.25)",
}


def _flags(cx, planets):
    out = {}
    for p in planets:
        f = cx.facts(p)
        out[p] = {"sign": f["sign"], "house_from_lagna": f["house_from_lagna"], "dignity": f["dignity"].get("state"),
                  "combust": (f["combust"] or {}).get("is_combust"), "retrograde": f["retrograde"]}
    return out


def _yoga(cx, rule_id, name, participants, detail, definition=None, status=None, untested=None):
    out = {"rule_id": rule_id, "name": name, "participants": list(participants), "detail": detail,
           "participant_flags": _flags(cx, participants), "definition": definition or DEFINITIONS[rule_id],
           "status": status or STATUS[rule_id]}
    if untested:
        out["untested_conditions"] = list(untested)
    return out


def _links(cx, a, b, wanted):
    p = cx.pair(a, b)
    have = []
    if cx.sign[a] == cx.sign[b]:
        have.append("conjunction")
    if p["exchange_of_signs"]:
        have.append("exchange")
    if p["mutual_aspect"]:
        have.append("mutual_aspect")
    one_way = (a in cx.aspects_on_sign(cx.sign[b])) or (b in cx.aspects_on_sign(cx.sign[a]))
    if one_way:
        have.append("aspect")
    return [x for x in have if x in wanted], have


def moon_is_waxing(cx):
    """Convention: the Moon is waxing when it is 0-180 deg ahead of the Sun (Shukla paksha)."""
    return 0 < (cx.pos["Moon"]["lon"] - cx.pos["Sun"]["lon"]) % 360 < 180


def _benefic_set(cx):
    """Benefics of the BPHS 36 conventions here: Jupiter, Venus, Mercury and the Moon when waxing."""
    return {"Jupiter", "Venus", "Mercury"} | ({"Moon"} if moon_is_waxing(cx) else set())


def gajakesari_check(cx):
    """Every component of BPHS 36.3 for Jupiter, as facts. `meets_bphs_verse` is true only if the verse holds in full."""
    j = "Jupiter"
    sj = cx.sign[j]
    from_lagna, from_moon = ctx.count_from(cx.lagna, sj), ctx.count_from(cx.moon_sign, sj)
    waxing = moon_is_waxing(cx)

    def is_benefic(q):
        return q in ("Venus", "Mercury") or (q == "Moon" and waxing)
    contact = [{"planet": q, "via": "conjunction"} for q in ctx.SEVEN + ctx.NODES if q != j and cx.sign[q] == sj and is_benefic(q)]
    contact += [{"planet": q, "via": "aspect"} for q in cx.aspects_on_sign(sj) if is_benefic(q)]
    dig = cx.dignity(j)
    comb = cx.facts(j)["combust"]
    rel = dig.get("relation_to_sign_lord")
    malefics = ("Sun", "Mars", "Saturn", "Rahu", "Ketu")
    flags = []
    if any(c["planet"] == "Mercury" and any(cx.sign[m] == cx.sign["Mercury"] for m in malefics) for c in contact):
        flags.append("Mercury counted as a benefic is joined by a malefic in its sign")
    out = {
        "jupiter_from_lagna": from_lagna, "jupiter_from_moon": from_moon,
        "kendra_from_lagna": from_lagna in KENDRA, "kendra_from_moon": from_moon in KENDRA,
        "benefic_contact": contact, "moon_waxing": waxing,
        "not_debilitated": dig.get("state") != "debilitated",
        "not_combust": not comb["is_combust"], "jupiter_combust_separation_deg": comb["separation_from_sun_deg"],
        "not_in_enemy_sign": rel not in ("enemy", "great enemy"), "jupiter_dignity": dig.get("state"),
        "flags": flags,
    }
    out["conditions_met"] = bool(contact) and out["not_debilitated"] and out["not_combust"] and out["not_in_enemy_sign"]
    out["meets_bphs_verse"] = (out["kendra_from_lagna"] or out["kendra_from_moon"]) and out["conditions_met"]
    return out


def find_yogas(cx, links=DEFAULT_LINKS, gajakesari=DEFAULT_GAJAKESARI):
    """All yogas of the chart in a fixed order (rule order above, then planet order)."""
    links = tuple(links)
    bad = set(links) - set(LINKS)
    if bad or not links:
        raise ValueError("links must be a non-empty subset of %s" % (LINKS,))
    if gajakesari not in GAJAKESARI_READINGS:
        raise ValueError("gajakesari must be one of %s" % (GAJAKESARI_READINGS,))
    out = []
    # Gaja Kesari
    gk = gajakesari_check(cx)
    if gajakesari == "moon_kendra":
        formed, definition, status = gk["kendra_from_moon"], DEFINITIONS["GAJA-KESARI/moon_kendra"], STATUS_GAJA_SHORT
    elif gajakesari == "position":
        formed = gk["kendra_from_lagna"] or gk["kendra_from_moon"]
        definition, status = DEFINITIONS["GAJA-KESARI/position"], STATUS_GAJA_BPHS
    else:
        formed, definition, status = gk["meets_bphs_verse"], DEFINITIONS["GAJA-KESARI"], STATUS_GAJA_BPHS
    if formed:
        parts = ("Jupiter", "Moon") if (gk["kendra_from_moon"] or gajakesari == "moon_kendra") else ("Jupiter",)
        out.append(_yoga(cx, "GAJA-KESARI", "Gaja Kesari", parts, {"reading": gajakesari, **gk},
                         definition=definition, status=status))
    # Budha-Aditya, Chandra-Mangala
    if cx.sign["Sun"] == cx.sign["Mercury"]:
        out.append(_yoga(cx, "BUDHA-ADITYA", "Budha-Aditya", ("Sun", "Mercury"), {"sign": ctx.SIGNS[cx.sign["Sun"]]}))
    if cx.sign["Moon"] == cx.sign["Mars"]:
        out.append(_yoga(cx, "CHANDRA-MANGALA", "Chandra-Mangala", ("Moon", "Mars"), {"sign": ctx.SIGNS[cx.sign["Moon"]]}))
    # Pancha Mahapurusha
    for p, name in MAHAPURUSHA.items():
        house = ctx.count_from(cx.lagna, cx.sign[p])
        sign = cx.sign[p]
        own = ctx.SIGN_LORD[sign] == p
        exalted = ctx.EXALT_SIGN[p] == sign
        if house in KENDRA and (own or exalted):
            out.append(_yoga(cx, "MAHAPURUSHA", name, (p,), {
                "planet": p, "house_from_lagna": house, "sign_basis": "exaltation sign" if exalted else "own sign",
                "dignity": cx.dignity(p)["state"]}, untested=UNTESTED_MAHAPURUSHA))
    # Parivartana (each pair once)
    seen = set()
    for a in ctx.SEVEN:
        for b in ctx.SEVEN:
            if a < b and (a, b) not in seen and cx.sign[a] != cx.sign[b] \
                    and ctx.SIGN_LORD[cx.sign[a]] == b and ctx.SIGN_LORD[cx.sign[b]] == a:
                seen.add((a, b))
                out.append(_yoga(cx, "PARIVARTANA", "Parivartana", (a, b), {
                    "houses_from_lagna": {a: ctx.count_from(cx.lagna, cx.sign[a]), b: ctx.count_from(cx.lagna, cx.sign[b])},
                    "signs": {a: ctx.SIGNS[cx.sign[a]], b: ctx.SIGNS[cx.sign[b]]}}))
    # Kendra-trikona lords
    owned = {p: sorted({hh for _, hh in cx.owned(p)}) for p in ctx.SEVEN}
    k_lords = {p for p, hs in owned.items() if any(x in KENDRA for x in hs)}
    t_lords = {p for p, hs in owned.items() if any(x in TRIKONA for x in hs)}
    for p in ctx.SEVEN:
        if p in k_lords and p in t_lords and any(x in (4, 7, 10) for x in owned[p]) and any(x in (5, 9) for x in owned[p]):
            out.append(_yoga(cx, "YOGAKARAKA-SINGLE", "Yogakaraka (one planet owns kendra and trikona)", (p,),
                             {"houses_owned": owned[p]}))
    done = set()
    for a in ctx.SEVEN:
        for b in ctx.SEVEN:
            if a >= b or (a, b) in done:
                continue
            if not ((a in k_lords and b in t_lords) or (a in t_lords and b in k_lords)):
                continue
            chosen, have = _links(cx, a, b, links)
            if chosen:
                done.add((a, b))
                out.append(_yoga(cx, "KENDRA-TRIKONA", "Kendra-trikona lord link", (a, b), {
                    "houses_owned": {a: owned[a], b: owned[b]}, "links": chosen, "all_links_present": have,
                    "kendra_lord": [x for x in (a, b) if x in k_lords], "trikona_lord": [x for x in (a, b) if x in t_lords]}))
    # Dhana yogas of BPHS 41.2-15
    sign5, sign11 = (cx.lagna + 4) % 12, (cx.lagna + 10) % 12
    for verse, x, need in DHANA_5_11:
        if ctx.SIGN_LORD[sign5] == x and cx.sign[x] == sign5 and all(cx.sign[y] == sign11 for y in need):
            out.append(_yoga(cx, "DHANA-5-11", "Dhana (BPHS 41.%d)" % verse, (x,) + need, {
                "verse": "41.%d" % verse, "fifth_sign": ctx.SIGNS[sign5], "eleventh_sign": ctx.SIGNS[sign11]}))
    aspecting = cx.aspects_on_sign(cx.lagna)
    for verse, x, need in DHANA_LAGNA:
        if ctx.SIGN_LORD[cx.lagna] == x and cx.sign[x] == cx.lagna and all(y in aspecting or cx.sign[y] == cx.lagna for y in need):
            out.append(_yoga(cx, "DHANA-LAGNA", "Dhana (BPHS 41.%d)" % verse, (x,) + need, {
                "verse": "41.%d" % verse, "lagna_sign": ctx.SIGNS[cx.lagna],
                "named_planets": {y: ("conjunction" if cx.sign[y] == cx.lagna else "aspect") for y in need}}))
    # Further BPHS ch.36 yogas (no strength test needed)
    ben = _benefic_set(cx)

    def occupants(sign):
        return [q for q in ctx.SEVEN + ctx.NODES if cx.sign[q] == sign]

    def contact(sign):
        return occupants(sign) + cx.aspects_on_sign(sign)
    for ref_name, ref_sign in (("lagna", cx.lagna), ("moon", cx.moon_sign)):
        s10 = (ref_sign + 9) % 12
        cs = contact(s10)
        if cs and all(q in ben for q in cs):
            out.append(_yoga(cx, "AMALA", "Amala (10th from %s)" % ref_name, tuple(dict.fromkeys(cs)), {
                "reference": ref_name, "tenth_sign": ctx.SIGNS[s10], "joined_by": occupants(s10), "aspected_by": cx.aspects_on_sign(s10)}))
    sj = cx.sign["Jupiter"]
    hj = ctx.count_from(cx.lagna, sj)
    if hj in (2, 5):
        cs = contact(sj)
        via_contact = "Mercury" in cs and "Venus" in cs
        via_sign = ctx.SIGN_LORD[sj] in ("Mercury", "Venus")
        if via_contact or via_sign:
            parts = ("Jupiter", "Mercury", "Venus") if via_contact else ("Jupiter", ctx.SIGN_LORD[sj])
            out.append(_yoga(cx, "KALANIDHI", "Kalanidhi", parts, {
                "jupiter_house": hj, "via_mercury_and_venus_contact": via_contact, "via_sign_of_mercury_or_venus": via_sign}))
    for rid, name, lord_house, houses in (("HARI", "Hari", 2, (2, 12, 8)), ("HARA", "Hara", 7, (4, 9, 8)), ("BRAHMA", "Brahma", 1, (4, 10, 11))):
        lord = cx.house_lord(lord_house)
        found_b = {}
        for h in houses:
            sg = (cx.sign[lord] + h - 1) % 12
            found_b[h] = [q for q in occupants(sg) if q in ben]
        if all(found_b[h] for h in houses):
            parts = tuple(dict.fromkeys([lord] + [q for h in houses for q in found_b[h]]))
            out.append(_yoga(cx, rid, name, parts, {"lord": lord, "lord_house": lord_house,
                                                     "benefics_by_house_from_lord": {str(h): found_b[h] for h in houses}}))
    s7, s8 = (cx.lagna + 6) % 12, (cx.lagna + 7) % 12
    b7, b8 = [q for q in occupants(s7) if q in ben], [q for q in occupants(s8) if q in ben]
    if b7 and b8 and all(q in ben for q in contact(s7) + contact(s8)):
        out.append(_yoga(cx, "LAGNADHI", "Lagnadhi", tuple(dict.fromkeys(b7 + b8)), {"benefics_7th": b7, "benefics_8th": b8}))
    if cx.lagna in (1, 4, 7, 10) and ctx.count_from(cx.lagna, cx.sign["Venus"]) in KENDRA \
            and ctx.count_from(cx.lagna, cx.sign["Moon"]) in TRIKONA + (5, 9) and ctx.count_from(cx.lagna, cx.sign["Saturn"]) == 10:
        joiners = [q for q in occupants(cx.sign["Moon"]) if q != "Moon" and q in ben]
        if joiners:
            out.append(_yoga(cx, "KUSUMA", "Kusuma", tuple(dict.fromkeys(["Venus", "Moon", "Saturn"] + joiners)), {
                "lagna_sign": ctx.SIGNS[cx.lagna], "moon_house": ctx.count_from(cx.lagna, cx.sign["Moon"]), "moon_joined_by": joiners}))
    l7, l10, l9 = cx.house_lord(7), cx.house_lord(10), cx.house_lord(9)
    if cx.sign[l7] == (cx.lagna + 9) % 12 and ctx.EXALT_SIGN.get(l7) == cx.sign[l7] and l9 != l10 and cx.sign[l10] == cx.sign[l9]:
        out.append(_yoga(cx, "SRINATHA", "Srinatha", tuple(dict.fromkeys((l7, l10, l9))), {
            "seventh_lord": l7, "tenth_lord": l10, "ninth_lord": l9, "sign": ctx.SIGNS[cx.sign[l9]]}))
    # Khadga (BPHS 36.25)
    l9, l2, l1 = cx.house_lord(9), cx.house_lord(2), cx.house_lord(1)
    h1 = ctx.count_from(cx.lagna, cx.sign[l1])
    if cx.sign[l9] == (cx.lagna + 1) % 12 and cx.sign[l2] == (cx.lagna + 8) % 12 and h1 in KENDRA + (5, 9):
        parts = tuple(dict.fromkeys((l9, l2, l1)))
        out.append(_yoga(cx, "KHADGA", "Khadga", parts, {
            "ninth_lord": l9, "second_lord": l2, "lagna_lord": l1, "lagna_lord_house": h1}))
    return out


def activation(yogas, running, only_running=True):
    """Attach the running lords that are participants. `running` = [(level name, lord), ...].

    Returns {"yogas": [...], "n_in_chart": int, "n_with_running_participant": int}. A yoga entry gets
    `running_participants` = [{"level", "lord"}]; with only_running=True the yogas without one are left out (counted).
    """
    out = []
    for y in yogas:
        hit = [{"level": lv, "lord": lord} for lv, lord in running if lord in y["participants"]]
        e = dict(y)
        e["running_participants"] = hit
        if hit or not only_running:
            out.append(e)
    return {"yogas": out, "n_in_chart": len(yogas),
            "n_with_running_participant": sum(1 for y in yogas if any(lord in y["participants"] for _, lord in running))}
