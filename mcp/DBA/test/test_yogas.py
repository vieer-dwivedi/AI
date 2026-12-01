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

ys = yg.find_yogas(mk())
check("base chart: Gaja Kesari (Jupiter 4th from Moon), Budha-Aditya, Ruchaka, no Chandra-Mangala, no exchange",
      ids(ys, "GAJA-KESARI") == ["GAJA-KESARI"] and ids(ys, "BUDHA-ADITYA") == ["BUDHA-ADITYA"]
      and [y["name"] for y in ys if y["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka"]
      and not ids(ys, "CHANDRA-MANGALA") and not ids(ys, "PARIVARTANA") and not ids(ys, "YOGAKARAKA-SINGLE"), ids(ys))
check("Gaja Kesari detail and participant flags",
      ys[0]["detail"] == {"jupiter_from_moon": 4} and ys[0]["participant_flags"]["Jupiter"]["sign"] == "Libra"
      and ys[0]["participant_flags"]["Jupiter"]["house_from_lagna"] == 7 and ys[0]["participant_flags"]["Moon"]["house_from_lagna"] == 4)
check("every yoga carries definition and the unverified status",
      all(y["definition"] and "not checked" in y["status"] for y in ys))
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
      ids(yg.find_yogas(mk(Jupiter=100)), "GAJA-KESARI") and
      [y["name"] for y in yg.find_yogas(mk(Jupiter=100)) if y["rule_id"] == "MAHAPURUSHA"] == ["Ruchaka", "Hamsa"])
check("Jupiter 2nd from Moon: no Gaja Kesari", not ids(yg.find_yogas(mk(Jupiter=130)), "GAJA-KESARI"))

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
