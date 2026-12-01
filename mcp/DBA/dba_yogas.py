"""DBA C.15: yoga activation. Pure (uses dba_context.Context), no ephemeris.

Facts only. A yoga here is a STRUCTURAL pattern of the natal chart that can be tested exactly. The module lists which of
these patterns the chart contains and which of their participants are running dasha lords, because the usual principle
(progress.md R7) is that a yoga's results are expected in the periods of its participants. It says nothing about whether
that happens: no source gives evidence, and a chart with many yogas will have a participant running at almost any time.
EVERY definition below is written from memory of the common modern formulation and is NOT checked against a classical
text; schools differ in details (options below name the ones that matter). The output repeats this status per yoga.
Whole-sign logic only: conjunction = same sign (no orb), kendra = houses 1/4/7/10, trikona = 1/5/9.

Yogas built (rule_id: pattern):
  GAJA-KESARI      Jupiter in a kendra (1/4/7/10) counted from the Moon (the Moon's own sign counts).
  BUDHA-ADITYA     Sun and Mercury in the same sign.
  CHANDRA-MANGALA  Moon and Mars in the same sign.
  MAHAPURUSHA      Mars (Ruchaka), Mercury (Bhadra), Jupiter (Hamsa), Venus (Malavya) or Saturn (Shasha) in a sign it
                   owns or is exalted in (tested by SIGN, so a moolatrikona degree band inside an own sign counts)
                   AND in a kendra from the lagna. The dignity state is reported next to it.
  PARIVARTANA      Two planets in each other's signs (sign exchange); the houses of the two signs are reported, the
                   Maha / Khala / Dainya classification is NOT built (no checked source).
  KENDRA-TRIKONA   A lord of a kendra (1/4/7/10) and a lord of a trikona (1/5/9), two different planets, linked by one of
                   `links`: conjunction, exchange, mutual_aspect (default) and optionally aspect (one planet aspects the
                   other's sign). The lagna lord counts as both. A single planet owning both is reported as
                   YOGAKARAKA-SINGLE (one planet owning a kendra 4/7/10 and a trikona 5/9; the same test as the dossier tag).
Not built: Dhana, Viparita Raja, Neecha Bhanga, Kemadruma, Sunapha / Anapha / Durudhara, Kalasarpa, Nabhasa yogas and the rest
of the long classical lists; no strength scoring (participant facts are given as flags, no number).
"""
import dba_context as ctx

STATUS = "written from memory of the common formulation; not checked against a classical text; schools differ"
KENDRA = (1, 4, 7, 10)
TRIKONA = (1, 5, 9)
LINKS = ("conjunction", "exchange", "mutual_aspect", "aspect")
DEFAULT_LINKS = ("conjunction", "exchange", "mutual_aspect")
MAHAPURUSHA = {"Mars": "Ruchaka", "Mercury": "Bhadra", "Jupiter": "Hamsa", "Venus": "Malavya", "Saturn": "Shasha"}
DEFINITIONS = {
    "GAJA-KESARI": "Jupiter in a kendra (1/4/7/10) from the Moon",
    "BUDHA-ADITYA": "Sun and Mercury in the same sign",
    "CHANDRA-MANGALA": "Moon and Mars in the same sign",
    "MAHAPURUSHA": "Mars / Mercury / Jupiter / Venus / Saturn in a sign it owns or is exalted in, and in a kendra from the lagna",
    "PARIVARTANA": "two planets in each other's signs",
    "KENDRA-TRIKONA": "a kendra lord and a trikona lord (different planets) linked by the chosen link types",
    "YOGAKARAKA-SINGLE": "one planet owns both a kendra (4/7/10) and a trikona (5/9)",
}


def _flags(cx, planets):
    out = {}
    for p in planets:
        f = cx.facts(p)
        out[p] = {"sign": f["sign"], "house_from_lagna": f["house_from_lagna"], "dignity": f["dignity"].get("state"),
                  "combust": (f["combust"] or {}).get("is_combust"), "retrograde": f["retrograde"]}
    return out


def _yoga(cx, rule_id, name, participants, detail):
    return {"rule_id": rule_id, "name": name, "participants": list(participants), "detail": detail,
            "participant_flags": _flags(cx, participants), "definition": DEFINITIONS[rule_id], "status": STATUS}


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


def find_yogas(cx, links=DEFAULT_LINKS):
    """All yogas of the chart in a fixed order (rule order above, then planet order)."""
    links = tuple(links)
    bad = set(links) - set(LINKS)
    if bad or not links:
        raise ValueError("links must be a non-empty subset of %s" % (LINKS,))
    out = []
    moon_sign = cx.sign["Moon"]
    # Gaja Kesari
    h = ctx.count_from(moon_sign, cx.sign["Jupiter"])
    if h in KENDRA:
        out.append(_yoga(cx, "GAJA-KESARI", "Gaja Kesari", ("Jupiter", "Moon"), {"jupiter_from_moon": h}))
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
                "dignity": cx.dignity(p)["state"]}))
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
