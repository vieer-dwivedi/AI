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

print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
