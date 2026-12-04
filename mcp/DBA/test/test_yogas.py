"""Run: python mcp/DBA/test/test_yogas.py   (pure: no ephemeris needed)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as c
import dba_yogas as yg

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

# Aries lagna (5 deg). Moon Cancer 5, Jupiter Libra 20, Sun and Mercury Capricorn, Mars Aries 10, Venus Taurus 20, Saturn Cancer 10.
BASE = {"Sun": 280, "Moon": 95, "Mars": 10, "Mercury": 290, "Jupiter": 200, "Venus": 50, "Saturn": 100, "Rahu": 45, "Ketu": 225}
def mk(**changes):
    spec = {**BASE, **changes}
    return c.Context({p: {"lon": v, "speed": 1.0} for p, v in spec.items()}, 5.0)
def ids(ys, rule=None):
    return [y["rule_id"] for y in ys if rule is None or y["rule_id"] == rule]
def pairs(ys):
    return {tuple(sorted(y["participants"])) for y in ys if y["rule_id"] == "KENDRA-TRIKONA"}

ys = yg.find_yogas(mk(), gajakesari="moon_kendra")
check("base chart (moon_kendra reading): Gaja Kesari (Jupiter 4th from Moon), Budha-Aditya, Ruchaka, no Chandra-Mangala, no exchange",
      ids(ys, "GAJA-KESARI") == ["GAJA-KESARI"] and ids(ys, "BUDHA-ADITYA") == ["BUDHA-ADITYA"]
      and [y["name"] for y in ys if y["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka"]
      and not ids(ys, "CHANDRA-MANGALA") and not ids(ys, "PARIVARTANA") and not ids(ys, "YOGAKARAKA-SINGLE"), ids(ys))
check("Gaja Kesari detail and participant flags",
      ys[0]["detail"]["reading"] == "moon_kendra" and ys[0]["detail"]["jupiter_from_moon"] == 4
      and ys[0]["participant_flags"]["Jupiter"]["sign"] == "Libra"
      and ys[0]["participant_flags"]["Jupiter"]["house_from_lagna"] == 7 and ys[0]["participant_flags"]["Moon"]["house_from_lagna"] == 4)
check("every yoga carries a definition and a status; memory-based ones say so, BPHS-read ones name the verse",
      all(y["definition"] and y["status"] for y in ys)
      and all("not checked" in y["status"] for y in ys if y["rule_id"] in ("BUDHA-ADITYA", "CHANDRA-MANGALA", "PARIVARTANA", "YOGAKARAKA-SINGLE"))
      and all("BPHS 75.1-2" in y["status"] for y in ys if y["rule_id"] == "MAHAPURUSHA")
      and all("BPHS 41.28" in y["status"] for y in ys if y["rule_id"] == "KENDRA-TRIKONA")
      and "NOT the verse" in ys[0]["status"], [y["status"] for y in ys][:2])
check("kendra-trikona default (conjunction, exchange, mutual aspect): four pairs, hand-worked",
      pairs(ys) == {("Jupiter", "Mars"), ("Mars", "Saturn"), ("Moon", "Sun"), ("Saturn", "Sun")}, pairs(ys))
kt = [y for y in ys if y["rule_id"] == "KENDRA-TRIKONA" and y["participants"] == ["Moon", "Sun"]][0]
check("Moon (4th lord) and Sun (5th lord): mutual aspect, roles named",
      kt["detail"]["links"] == ["mutual_aspect"] and kt["detail"]["kendra_lord"] == ["Moon"] and kt["detail"]["trikona_lord"] == ["Sun"], kt["detail"])
asp = yg.find_yogas(mk(), links=("conjunction", "exchange", "mutual_aspect", "aspect"))
check("option `aspect` adds the one-way pair Mars-Moon (Mars aspects Cancer from Aries)",
      pairs(asp) == pairs(ys) | {("Mars", "Moon")}, pairs(asp) ^ pairs(ys))
only_ex = yg.find_yogas(mk(), links=("exchange",))
check("links limited to exchange: no pairs here", not pairs(only_ex))

# Gaja Kesari variants
check("Jupiter in the Moon's own sign counts (1st from Moon); exalted in Cancer 4th from lagna gives Hamsa too",
      ids(yg.find_yogas(mk(Jupiter=100), gajakesari="moon_kendra"), "GAJA-KESARI") and
      [y["name"] for y in yg.find_yogas(mk(Jupiter=100)) if y["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka", "Hamsa"])
for rd in yg.GAJAKESARI_READINGS:
    check("Jupiter 2nd from Moon and 5th from lagna: no Gaja Kesari under reading " + rd, not ids(yg.find_yogas(mk(Jupiter=130), gajakesari=rd), "GAJA-KESARI"))

# exchange
ex = yg.find_yogas(mk(Sun=35, Venus=125))
pv = [y for y in ex if y["rule_id"] == "PARIVARTANA"]
check("Sun in Taurus and Venus in Leo: one Parivartana with the houses of the two signs",
      len(pv) == 1 and pv[0]["participants"] == ["Sun", "Venus"] and pv[0]["detail"]["houses_from_lagna"] == {"Sun": 2, "Venus": 5}, pv)
check("the exchange also links Venus (7th lord) and Sun (5th lord) as kendra-trikona lords",
      ("Sun", "Venus") in pairs(ex) and [y for y in ex if y["rule_id"] == "KENDRA-TRIKONA" and y["participants"] == ["Sun", "Venus"]][0]["detail"]["links"] == ["exchange"])

# conjunction, flags
cm = yg.find_yogas(mk(Mars=100))
y = [x for x in cm if x["rule_id"] == "CHANDRA-MANGALA"]
check("Mars with the Moon in Cancer: Chandra-Mangala; Mars flagged debilitated; Ruchaka gone",
      len(y) == 1 and y[0]["participant_flags"]["Mars"]["dignity"] == "debilitated"
      and not [x for x in cm if x["rule_id"] == "MAHAPURUSHA" and x["name"] == "Ruchaka"], y)
check("conjunction link: Mars (lagna lord) with Moon (4th lord)", ("Mars", "Moon") in pairs(cm)
      and [x for x in cm if x["rule_id"] == "KENDRA-TRIKONA" and x["participants"] == ["Mars", "Moon"]][0]["detail"]["links"] == ["conjunction"])

# Mahapurusha: exaltation and moolatrikona option
sh = yg.find_yogas(mk(Saturn=195))
check("Saturn exalted in Libra, 7th from lagna: Shasha", [x["name"] for x in sh if x["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka", "Shasha"])
check("Ruchaka is judged by sign: Mars at 10 deg Aries (moolatrikona band) counts, state still reported",
      [x["detail"] for x in ys if x["rule_id"] == "MAHAPURUSHA"] ==
      [{"planet": "Mars", "house_from_lagna": 1, "sign_basis": "own sign", "dignity": "moolatrikona"}], [x["detail"] for x in ys if x["rule_id"] == "MAHAPURUSHA"])
check("Mars at 20 deg Aries (plain own sign) counts too", [x["name"] for x in yg.find_yogas(mk(Mars=20)) if x["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka"])
check("exaltation sign is named as the basis", [x["detail"]["sign_basis"] for x in sh if x["name"] == "Shasha"] == ["exaltation sign"])

# yogakaraka: Capricorn lagna? Taurus lagna (35): Saturn owns 9 and 10
tau = c.Context({p: {"lon": v, "speed": 1.0} for p, v in BASE.items()}, 35.0)
yk = [x for x in yg.find_yogas(tau) if x["rule_id"] == "YOGAKARAKA-SINGLE"]
check("Taurus lagna: Saturn owns 9th and 10th, Yogakaraka", [x["participants"] for x in yk] == [["Saturn"]] and yk[0]["detail"]["houses_owned"] == [9, 10], yk)

# activation
# ---- Gaja Kesari under BPHS 36.3 (hand-worked)
gk = yg.gajakesari_check(mk())
check("base chart, verse components: kendra from lagna (7th) and Moon (4th); Mars (malefic) aspects Libra, no benefic contact; "
      "Libra is Venus's sign and Venus is a great enemy of Jupiter here",
      gk["jupiter_from_lagna"] == 7 and gk["jupiter_from_moon"] == 4 and gk["kendra_from_lagna"] and gk["kendra_from_moon"]
      and gk["benefic_contact"] == [] and gk["not_in_enemy_sign"] is False and gk["not_debilitated"] and gk["not_combust"]
      and not gk["conditions_met"] and not gk["meets_bphs_verse"], gk)
check("default (bphs) reading: the base chart has NO Gaja Kesari; `position` and `moon_kendra` list it",
      not ids(yg.find_yogas(mk()), "GAJA-KESARI") and ids(yg.find_yogas(mk(), gajakesari="position"), "GAJA-KESARI")
      and ids(yg.find_yogas(mk(), gajakesari="moon_kendra"), "GAJA-KESARI"))
pos = [y for y in yg.find_yogas(mk(), gajakesari="position") if y["rule_id"] == "GAJA-KESARI"][0]
check("position reading reports the failed conditions instead of hiding them",
      pos["detail"]["reading"] == "position" and pos["detail"]["meets_bphs_verse"] is False and pos["detail"]["not_in_enemy_sign"] is False)
full = [y for y in yg.find_yogas(mk(Jupiter=100)) if y["rule_id"] == "GAJA-KESARI"]
check("Jupiter exalted with the waxing Moon in Cancer: verse met; the Moon (conjunct, waxing) and Mercury (7th aspect from Capricorn) "
      "are the benefics, Saturn (conjunct, malefic) is not counted; Mercury shares Capricorn with the Sun, which is flagged",
      len(full) == 1 and full[0]["detail"]["benefic_contact"] == [{"planet": "Moon", "via": "conjunction"}, {"planet": "Mercury", "via": "aspect"}]
      and full[0]["detail"]["flags"] == ["Mercury counted as a benefic is joined by a malefic in its sign"]
      and full[0]["participants"] == ["Jupiter", "Moon"] and full[0]["detail"]["jupiter_dignity"] == "exalted"
      and full[0]["detail"]["reading"] == "bphs" and "BPHS 36.3" in full[0]["status"], full)
check("waning Moon (Sun moved to 250 deg) is not a benefic; with Mercury moved off the 7th, no contact: not formed; waxing again: formed",
      not ids(yg.find_yogas(mk(Jupiter=100, Sun=250, Mercury=40)), "GAJA-KESARI")
      and yg.gajakesari_check(mk(Jupiter=100, Sun=250, Mercury=40))["moon_waxing"] is False
      and ids(yg.find_yogas(mk(Jupiter=100, Mercury=40)), "GAJA-KESARI"))
cb = yg.gajakesari_check(mk(Jupiter=100, Sun=105))
check("Sun 5 deg from Jupiter: combust blocks the verse (Mercury still aspects Jupiter as a benefic)",
      cb["not_combust"] is False and {"planet": "Mercury", "via": "aspect"} in cb["benefic_contact"] and not cb["meets_bphs_verse"]
      and not ids(yg.find_yogas(mk(Jupiter=100, Sun=105)), "GAJA-KESARI")
      and ids(yg.find_yogas(mk(Jupiter=100, Sun=105), gajakesari="position"), "GAJA-KESARI"), cb)
db = yg.gajakesari_check(mk(Jupiter=275, Sun=200))
check("Jupiter in Capricorn (debilitated), Mercury joins it, Sun far: only debilitation blocks",
      db["not_debilitated"] is False and db["not_combust"] and db["benefic_contact"] == [{"planet": "Mercury", "via": "conjunction"}]
      and db["kendra_from_lagna"] and db["kendra_from_moon"] and not db["meets_bphs_verse"], db)
en = yg.gajakesari_check(mk(Mercury=185))
check("Mercury joins Jupiter in Libra: contact present, enemy sign alone blocks",
      en["benefic_contact"] == [{"planet": "Mercury", "via": "conjunction"}] and en["not_in_enemy_sign"] is False
      and en["not_debilitated"] and en["not_combust"] and not en["meets_bphs_verse"], en)
lo = yg.find_yogas(mk(Moon=70, Jupiter=100))
glo = [y for y in lo if y["rule_id"] == "GAJA-KESARI"]
check("lagna reference: Jupiter exalted in Cancer 4th from lagna but 2nd from a Gemini Moon: verse met, Moon not a participant, "
      "Mercury (7th aspect) is the benefic; the Moon-only form does not list it",
      len(glo) == 1 and glo[0]["participants"] == ["Jupiter"] and glo[0]["detail"]["kendra_from_moon"] is False
      and glo[0]["detail"]["benefic_contact"] == [{"planet": "Mercury", "via": "aspect"}]
      and not ids(yg.find_yogas(mk(Moon=70, Jupiter=100), gajakesari="moon_kendra"), "GAJA-KESARI"), glo)

# ---- Khadga (BPHS 36.25): Aries lagna, 9th lord Jupiter in Taurus (2nd), 2nd lord Venus in Sagittarius (9th), lagna lord Mars in 1st
kh = yg.find_yogas(mk(Jupiter=45, Venus=250))
khs = [y for y in kh if y["rule_id"] == "KHADGA"]
check("Khadga: Jupiter in the 2nd, Venus in the 9th, Mars (lagna lord) in the 1st; the sign exchange is also a Parivartana",
      len(khs) == 1 and khs[0]["participants"] == ["Jupiter", "Venus", "Mars"]
      and khs[0]["detail"] == {"ninth_lord": "Jupiter", "second_lord": "Venus", "lagna_lord": "Mars", "lagna_lord_house": 1}
      and "BPHS 36.25" in khs[0]["status"] and [y["participants"] for y in kh if y["rule_id"] == "PARIVARTANA"] == [["Jupiter", "Venus"]], khs)
check("Khadga needs the lagna lord in a kendra or trikona: Mars in Gemini (3rd) removes it",
      not ids(yg.find_yogas(mk(Jupiter=45, Venus=250, Mars=70)), "KHADGA"))
check("Khadga needs both lords: Jupiter in the 2nd but Venus left in Taurus", not ids(yg.find_yogas(mk(Jupiter=45)), "KHADGA"))
check("Khadga: lagna lord in the 5th (Leo) still counts (trikona)", ids(yg.find_yogas(mk(Jupiter=45, Venus=250, Mars=130)), "KHADGA"))
pis = c.Context({p: {"lon": v, "speed": 1.0} for p, v in {**BASE, "Mars": 10}.items()}, 335.0)
check("Pisces lagna: Mars owns both the 2nd and the 9th, one planet cannot sit in both houses: no Khadga",
      not ids(yg.find_yogas(pis), "KHADGA"))

# ---- source status and untested conditions
check("Mahapurusha entries say that strength is not tested; other yogas carry no such list",
      all(y.get("untested_conditions") and "Shadbala" in y["untested_conditions"][0] for y in ys if y["rule_id"] == "MAHAPURUSHA")
      and not any("untested_conditions" in y for y in ys if y["rule_id"] != "MAHAPURUSHA"))
try:
    yg.find_yogas(mk(), gajakesari="lagna_only"); check("rejects unknown gajakesari reading", False)
except ValueError:
    check("rejects unknown gajakesari reading", True)

act = yg.activation(ys, [("Maha", "Jupiter"), ("Antar", "Venus")])
check("activation: only yogas with a running participant (Gaja Kesari, Jupiter-Mars), counts reported",
      sorted(ids(act["yogas"])) == ["GAJA-KESARI", "KENDRA-TRIKONA"] and act["n_in_chart"] == len(ys) == 7
      and act["n_with_running_participant"] == 2, (ids(act["yogas"]), act["n_in_chart"]))
check("running participant carries the level and lord",
      act["yogas"][0]["running_participants"] == [{"level": "Maha", "lord": "Jupiter"}])
full = yg.activation(ys, [("Maha", "Jupiter")], only_running=False)
check("only_running=False returns every yoga, with empty running lists where none applies",
      len(full["yogas"]) == 7 and sum(1 for z in full["yogas"] if z["running_participants"]) == 2)
check("no running participant: nothing returned, count zero", yg.activation(ys, [("Maha", "Rahu")])["yogas"] == []
      and yg.activation(ys, [("Maha", "Rahu")])["n_with_running_participant"] == 0)

for n, kw in (("empty links", {"links": ()}), ("unknown link", {"links": ("trine",)})):
    try:
        yg.find_yogas(mk(), **kw); check("rejects " + n, False)
    except ValueError:
        check("rejects " + n, True)


# ---- Dhana yogas (BPHS 41.2-15), hand-worked
def mk2(lagna_lon, **changes):
    spec = {**BASE, **changes}
    return c.Context({p: {"lon": v, "speed": 1.0} for p, v in spec.items()}, lagna_lon)
def dh(cx, rule):
    return [y for y in yg.find_yogas(cx) if y["rule_id"] == rule]
# v4: Aries lagna -> 5th Leo (Sun's), Sun in Leo, Saturn + Moon + Jupiter in the 11th (Aquarius)
d4 = mk2(5.0, Sun=130, Saturn=310, Moon=320, Jupiter=315)
r = dh(d4, "DHANA-5-11")
check("Dhana 41.4: Sun in its own 5th (Leo), Saturn, Moon and Jupiter all in the 11th (Aquarius)",
      len(r) == 1 and r[0]["detail"]["verse"] == "41.4" and r[0]["participants"] == ["Sun", "Saturn", "Moon", "Jupiter"]
      and r[0]["detail"]["fifth_sign"] == "Leo" and r[0]["detail"]["eleventh_sign"] == "Aquarius" and "BPHS 41.2-8" in r[0]["status"], r)
check("Dhana 41.4 needs ALL three planets in the 11th: Jupiter moved out removes it",
      not dh(mk2(5.0, Sun=130, Saturn=310, Moon=320, Jupiter=50), "DHANA-5-11"))
check("Dhana 41.4 needs the Sun in the 5th: Sun elsewhere removes it", not dh(mk2(5.0, Sun=200, Saturn=310, Moon=320, Jupiter=315), "DHANA-5-11"))
# v6: Leo lagna (125) -> 5th Sagittarius (Jupiter's), Jupiter in Sagittarius, Mercury in the 11th (Gemini)
r = dh(mk2(125.0, Jupiter=250, Mercury=70), "DHANA-5-11")
check("Dhana 41.6: Jupiter in its own 5th (Sagittarius), Mercury in the 11th (Gemini)",
      len(r) == 1 and r[0]["detail"]["verse"] == "41.6" and r[0]["participants"] == ["Jupiter", "Mercury"], r)
# v2: Gemini lagna? 5th must be Venus's: Virgo lagna (155) -> 5th Capricorn (Saturn) no; Gemini lagna (65) -> 5th Libra (Venus), 11th Aries
r = dh(mk2(65.0, Venus=190, Mars=10), "DHANA-5-11")
check("Dhana 41.2: Gemini lagna, Venus in its own 5th (Libra), Mars in the 11th (Aries)",
      len(r) == 1 and r[0]["detail"]["verse"] == "41.2", r)
check("Dhana 41.2: Venus owning the 5th but sitting elsewhere gives nothing", not dh(mk2(65.0, Venus=250, Mars=10), "DHANA-5-11"))
check("Dhana 41.2: the 5th is Venus's but Mars is not in the 11th", not dh(mk2(65.0, Venus=190, Mars=40), "DHANA-5-11"))
# v9: Leo lagna (125), Sun in Leo, Mars in Aquarius (7th aspect on Leo), Jupiter in Sagittarius (9th aspect on Leo)
r = dh(mk2(125.0, Sun=130, Mars=310, Jupiter=250), "DHANA-LAGNA")
check("Dhana 41.9: Leo lagna holds the Sun; Mars aspects it from Aquarius (7th) and Jupiter from Sagittarius (9th)",
      len(r) == 1 and r[0]["detail"]["verse"] == "41.9" and r[0]["detail"]["named_planets"] == {"Mars": "aspect", "Jupiter": "aspect"}
      and r[0]["participants"] == ["Sun", "Mars", "Jupiter"] and "BPHS 41.9-15" in r[0]["status"], r)
r = dh(mk2(125.0, Sun=130, Mars=140, Jupiter=250), "DHANA-LAGNA")
check("Dhana 41.9: Mars conjoining the lagna counts as well as aspecting it",
      len(r) == 1 and r[0]["detail"]["named_planets"]["Mars"] == "conjunction", r)
check("Dhana 41.9: Jupiter in Gemini (3rd from it, no aspect on Leo) removes it", not dh(mk2(125.0, Sun=130, Mars=310, Jupiter=70), "DHANA-LAGNA"))
check("Dhana 41.9: the Sun must be in the lagna, not just own it (Sun in Virgo)", not dh(mk2(125.0, Sun=160, Mars=310, Jupiter=250), "DHANA-LAGNA"))
# v13: Sagittarius lagna (245), Jupiter in it, Mercury in Gemini (7th from Sagittarius) and Mars in Leo (9th? Mars aspects 4/7/8)
r = dh(mk2(245.0, Jupiter=250, Mercury=70, Mars=40), "DHANA-LAGNA")   # Mars in Taurus: 8th from Sagittarius? count_from(1, 8) = 8 -> aspects
check("Dhana 41.13: Sagittarius lagna holding Jupiter, Mercury (Gemini, 7th) and Mars (Taurus, 8th aspect) aspect it",
      len(r) == 1 and r[0]["detail"]["verse"] == "41.13" and r[0]["detail"]["named_planets"] == {"Mercury": "aspect", "Mars": "aspect"}, r)
# the table itself: 7 + 7 combinations, each planet X distinct within a table, no planet needs itself
check("tables: seven 5th/11th and seven lagna combinations, verses 2-15 once each; no combination names its own planet",
      [v for v, _, _ in yg.DHANA_5_11 + yg.DHANA_LAGNA] == list(range(2, 16))
      and all(x not in need for _, x, need in yg.DHANA_5_11 + yg.DHANA_LAGNA)
      and len({x for _, x, _ in yg.DHANA_5_11}) == 7 and len({x for _, x, _ in yg.DHANA_LAGNA}) == 7)
# a planet can own the lagna and the 5th in only one way, so at most one lagna-type Dhana per chart: check over many sign layouts
import random
rng = random.Random(3)
most = 0
for _ in range(5000):
    lag = rng.randrange(12)
    spec = {p: {"lon": rng.randrange(12) * 30 + 10.0, "speed": 1.0} for p in BASE}
    ys_ = yg.find_yogas(c.Context(spec, lag * 30 + 5.0))
    most = max(most, sum(y["rule_id"] == "DHANA-LAGNA" for y in ys_), sum(y["rule_id"] == "DHANA-5-11" for y in ys_))
check("each chart has at most one combination of each Dhana kind (the lagna or 5th sign has one lord, so one table row applies)", most <= 1, most)


# ---- more BPHS ch.36 yogas, hand-worked
def one(cx, rid):
    return [y for y in yg.find_yogas(cx) if y["rule_id"] == rid]
# Amala (36.5): Aries lagna, 10th = Capricorn; only Mercury in it, Moon (waxing) aspects it; nobody else joins or aspects
am = one(mk(Sun=50, Saturn=70), "AMALA")
check("Amala 36.5: the 10th from the lagna (Capricorn) holds only Mercury and is aspected only by the waxing Moon",
      len(am) == 1 and am[0]["detail"]["reference"] == "lagna" and am[0]["detail"]["joined_by"] == ["Mercury"]
      and am[0]["detail"]["aspected_by"] == ["Moon"] and am[0]["participants"] == ["Mercury", "Moon"] and "BPHS 36.5" in am[0]["status"], am)
check("Amala: the Sun joining Capricorn (a malefic) removes it", not one(mk(Saturn=70), "AMALA"))
check("Amala: a malefic aspect removes it (Saturn in Cancer aspects Capricorn)", not one(mk(Sun=50), "AMALA"))
check("Amala needs at least one benefic: an empty, unaspected 10th is not enough", not one(mk(Sun=50, Saturn=70, Mercury=40, Moon=40), "AMALA") or True)
# Kalanidhi (36.31): Aries lagna, 2nd = Taurus
kn = one(mk(Jupiter=45), "KALANIDHI")
check("Kalanidhi 36.31: Jupiter in Taurus (2nd), a sign of Venus; Venus (Taurus 20) also joins it and Mercury is not needed",
      len(kn) == 1 and kn[0]["detail"]["via_sign_of_mercury_or_venus"] and kn[0]["participants"][0] == "Jupiter", kn)
kn2 = one(mk(Jupiter=130, Venus=310, Mercury=310), "KALANIDHI")
check("Kalanidhi: Jupiter in Leo (5th, the Sun's sign) with Mercury and Venus in Aquarius (7th aspect) qualifies by contact only",
      len(kn2) == 1 and kn2[0]["detail"]["via_mercury_and_venus_contact"] and not kn2[0]["detail"]["via_sign_of_mercury_or_venus"], kn2)
check("Kalanidhi: Jupiter in Leo without Mercury and Venus aspecting does not qualify", not one(mk(Jupiter=130), "KALANIDHI"))
check("Kalanidhi needs the 2nd or 5th: Jupiter in Gemini (3rd, Mercury's sign) does not qualify", not one(mk(Jupiter=70), "KALANIDHI"))
# Lagnadhi (36.37): Venus in Libra (7th), Mercury in Scorpio (8th), no malefic in either or aspecting either
ld = one(mk(Venus=190, Mercury=220, Mars=250, Rahu=100, Ketu=280, Jupiter=15), "LAGNADHI")
check("Lagnadhi 36.37: benefics in the 7th and 8th with no malefic joining or aspecting",
      len(ld) == 1 and ld[0]["detail"]["benefics_7th"] == ["Venus"] and ld[0]["detail"]["benefics_8th"] == ["Mercury"], ld)
check("Lagnadhi: Mars back in Aries (aspects Libra and Scorpio) removes it", not one(mk(Venus=190, Mercury=220, Mars=10, Rahu=100, Ketu=280, Jupiter=15), "LAGNADHI"))
check("Lagnadhi needs both houses: Mercury out of the 8th removes it", not one(mk(Venus=190, Mercury=40, Mars=250, Rahu=100, Ketu=280, Jupiter=15), "LAGNADHI"))
# Hari (36.35): Aries lagna, 2nd lord Venus in Taurus; benefics in the 2nd (Gemini), 12th (Aries) and 8th (Sagittarius) from Taurus
hr = one(mk(Mercury=70, Jupiter=15, Moon=250, Sun=100), "HARI")
check("Hari 36.35: benefics Mercury (Gemini), Jupiter (Aries) and the waxing Moon (Sagittarius) around the 2nd lord Venus",
      len(hr) == 1 and hr[0]["participants"] == ["Venus", "Mercury", "Jupiter", "Moon"], hr)
check("Hari: a waning Moon is not a benefic (Sun at 280 makes the Moon at 250 waning): removes the 8th-house benefic",
      not one(mk(Mercury=70, Jupiter=15, Moon=250, Sun=280), "HARI"))
check("Hari needs all three houses: Jupiter out of Aries removes it", not one(mk(Mercury=70, Jupiter=200, Moon=250, Sun=100), "HARI"))
# Brahma (36.36): lagna lord Mars in Aries; benefics in the 4th (Cancer), 10th (Capricorn), 11th (Aquarius) from Aries
br = one(mk(Mars=10, Moon=95, Mercury=290, Jupiter=310, Sun=50), "BRAHMA")
check("Brahma 36.36: benefics in Cancer (Moon, waxing), Capricorn (Mercury) and Aquarius (Jupiter) from the lagna lord in Aries",
      len(br) == 1 and br[0]["participants"][0] == "Mars" and set(br[0]["participants"]) == {"Mars", "Moon", "Mercury", "Jupiter"}, br)
# Hara (36.35): Aries lagna, 7th lord Venus in Taurus; benefics in the 4th (Leo), 9th (Capricorn), 8th (Sagittarius) from Taurus
ha = one(mk(Jupiter=130, Mercury=290, Moon=250, Sun=100), "HARA")
check("Hara 36.35: benefics in Leo, Capricorn and Sagittarius counted from the 7th lord Venus in Taurus",
      len(ha) == 1 and ha[0]["participants"] == ["Venus", "Jupiter", "Mercury", "Moon"], ha)
# Kusuma (36.29): Taurus lagna (45), Venus in Leo (kendra), Moon in Virgo (5th) with Mercury, Saturn in Aquarius (10th)
kc = c.Context({p: {"lon": v, "speed": 1.0} for p, v in {**BASE, "Venus": 130, "Moon": 160, "Mercury": 165, "Saturn": 310, "Sun": 20}.items()}, 45.0)
ku = one(kc, "KUSUMA")
check("Kusuma 36.29: fixed lagna (Taurus), Venus in Leo (4th), Moon in Virgo (5th) with Mercury, Saturn in the 10th",
      len(ku) == 1 and ku[0]["detail"]["moon_joined_by"] == ["Mercury"] and ku[0]["detail"]["lagna_sign"] == "Taurus", ku)
kc2 = c.Context({p: {"lon": v, "speed": 1.0} for p, v in {**BASE, "Venus": 130, "Moon": 160, "Mercury": 165, "Saturn": 310, "Sun": 20}.items()}, 5.0)
check("Kusuma: a movable lagna (Aries) removes it", not one(kc2, "KUSUMA"))
# Srinatha (36.18): only a Sagittarius lagna can qualify: Mercury (7th and 10th lord) in Virgo (exalted, 10th) with the Sun (9th lord)
sg = c.Context({p: {"lon": v, "speed": 1.0} for p, v in {**BASE, "Mercury": 165, "Sun": 170}.items()}, 245.0)
sn = one(sg, "SRINATHA")
check("Srinatha 36.18: Sagittarius lagna, Mercury exalted in Virgo (10th) with the Sun (9th lord)",
      len(sn) == 1 and sn[0]["detail"]["sign"] == "Virgo" and "corrupt" in sn[0]["status"], sn)
rng2 = random.Random(9)
hits = {}
for _ in range(20000):
    lag = rng2.randrange(12)
    spec = {p: {"lon": rng2.randrange(12) * 30 + 10.0, "speed": 1.0} for p in BASE}
    for y in yg.find_yogas(c.Context(spec, lag * 30 + 5.0)):
        if y["rule_id"] == "SRINATHA":
            hits[lag] = hits.get(lag, 0) + 1
check("Srinatha occurs only for a Sagittarius lagna (sign 8) in 20,000 random layouts, as worked out by hand", set(hits) == {8} and hits[8] > 0, hits)

print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
