"""Run: .venv/bin/python mcp/DBA/test/test_context.py   (pure: no ephemeris needed)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as c

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

def mk(spec, lagna=0.0, **opts):
    """spec: planet -> (lon, speed); missing planets are parked in Aries at 1 deg."""
    pos = {p: {"lon": 1.0, "speed": 1.0} for p in c.SEVEN + c.NODES}
    for p, v in spec.items():
        pos[p] = {"lon": v[0], "speed": v[1] if len(v) > 1 else 1.0}
    return c.Context(pos, lagna, **opts)

# ---- basic geometry
check("sign_of", c.sign_of(0) == 0 and c.sign_of(359.99) == 11 and c.sign_of(30) == 1)
check("navamsa: Cancer 0 -> Cancer, Taurus 0 -> Capricorn, Gemini 0 -> Libra, 3d21m Aries -> Taurus",
      [c.navamsa_sign(x) for x in (90, 30, 60, 3.34, 0)] == [3, 9, 6, 1, 0])
check("navamsa covers 108 parts", sorted({c.navamsa_sign(i * 10 / 3 + 0.01) for i in range(108)}) == list(range(12)))
check("nakshatra/pada", c.nakshatra_of(0) == (0, 1) and c.nakshatra_of(13.34)[0] == 1 and c.nakshatra_of(359.99) == (26, 4))
check("star lords repeat Ketu..Mercury x3", [c.NAK_LORDS[i % 9] for i in (0, 1, 9, 26)] == ["Ketu", "Venus", "Ketu", "Mercury"])
check("count_from", c.count_from(0, 0) == 1 and c.count_from(0, 6) == 7 and c.count_from(11, 0) == 2)

# ---- natural / temporary / compound relations
check("Sun-Venus enemies both ways", c.natural_relation("Sun", "Venus") == "enemy" and c.natural_relation("Venus", "Sun") == "enemy")
check("natural friendship is not symmetric (Moon->Mercury friend, Mercury->Moon enemy)",
      c.natural_relation("Moon", "Mercury") == "friend" and c.natural_relation("Mercury", "Moon") == "enemy")
check("Moon has no natural enemy; Jupiter-Saturn neutral",
      all(c.natural_relation("Moon", x) != "enemy" for x in c.SEVEN if x != "Moon") and c.natural_relation("Jupiter", "Saturn") == "neutral")
check("nodes have no natural table", c.natural_relation("Rahu", "Sun") is None and c.natural_relation("Sun", "Ketu") is None)
check("every planet has 7 distinct others, friends and enemies disjoint",
      all(not set(c.NAT_FRIENDS[p]) & set(c.NAT_ENEMIES[p]) and p not in c.NAT_FRIENDS[p] for p in c.SEVEN))
check("temporary friend in 2nd, enemy in 5th/1st-as-same-excluded", c.temporary_relation(0, 1) == "friend" and c.temporary_relation(0, 4) == "enemy" and c.temporary_relation(0, 11) == "friend")
check("compound table", c.compound_relation("Jupiter", "Mars", 0, 1) == "great friend"      # nat friend + temp friend
      and c.compound_relation("Jupiter", "Mars", 0, 6) == "neutral"                           # friend + temp enemy
      and c.compound_relation("Saturn", "Jupiter", 0, 1) == "friend"                          # neutral + temp friend
      and c.compound_relation("Saturn", "Jupiter", 0, 4) == "enemy"                           # neutral + temp enemy
      and c.compound_relation("Sun", "Saturn", 0, 1) == "neutral"                             # enemy + temp friend
      and c.compound_relation("Sun", "Saturn", 0, 4) == "great enemy")                        # enemy + temp enemy

# ---- ownership, houses, functional tags
def tags(lagna_sign, planet):
    cx = mk({}, lagna_sign * 30 + 5)
    return cx.functional_tags(planet)
check("Taurus lagna: Saturn yogakaraka", any("yogakaraka" in t for t in tags(1, "Saturn")[1]), tags(1, "Saturn"))
check("Cancer lagna: Mars yogakaraka (5 and 10)", sorted(tags(3, "Mars")[0]) == [5, 10] and any("yogakaraka" in t for t in tags(3, "Mars")[1]))
check("Leo lagna: Mars yogakaraka (4 and 9)", sorted(tags(4, "Mars")[0]) == [4, 9] and any("yogakaraka" in t for t in tags(4, "Mars")[1]))
check("Libra lagna: Saturn yogakaraka (4 and 5)", sorted(tags(6, "Saturn")[0]) == [4, 5] and any("yogakaraka" in t for t in tags(6, "Saturn")[1]))
check("Aries lagna: Jupiter is not yogakaraka (9 and 12)", not any("yogakaraka" in t for t in tags(0, "Jupiter")[1]))
check("badhaka house: movable 11, fixed 9, dual 7", [mk({}, s * 30 + 1).badhaka_house() for s in (0, 1, 2, 3, 4, 5)] == [11, 9, 7, 11, 9, 7])
check("badhaka lords: Aries Saturn, Taurus Saturn, Gemini Jupiter",
      [mk({}, s * 30 + 1).house_lord(mk({}, s * 30 + 1).badhaka_house()) for s in (0, 1, 2)] == ["Saturn", "Saturn", "Jupiter"])
check("Taurus lagna: Venus is lagna lord and owns 6th (dusthana)", tags(1, "Venus")[0] == [1, 6] and "lagna lord" in tags(1, "Venus")[1]
      and "owns dusthana (6/8/12)" in tags(1, "Venus")[1])
check("nodes own no sign", mk({}).owned("Rahu") == [] and mk({}).owned("Ketu") == [])
check("each luminary owns one sign, others two", [len(mk({}).owned(p)) for p in c.SEVEN] == [1, 1, 2, 2, 2, 2, 2])

# ---- dignity
d = lambda p, lon, **o: mk({p: (lon,)}, **o).dignity(p)["state"]
check("Sun 10 Aries exalted, orb 0", d("Sun", 10) == "exalted" and mk({"Sun": (10,)}).dignity("Sun")["orb_from_exact_deg"] == 0)
check("Moon Taurus exalted", d("Moon", 40) == "exalted")
check("Mars Cancer debilitated, Saturn Aries debilitated, Venus Virgo debilitated",
      d("Mars", 100) == "debilitated" and d("Saturn", 10) == "debilitated" and d("Venus", 160) == "debilitated")
check("Mars Aries 5 moolatrikona, Aries 15 own sign, Scorpio own", d("Mars", 5) == "moolatrikona" and d("Mars", 15) == "own sign" and d("Mars", 220) == "own sign")
check("Sun Leo 10 moolatrikona, Leo 25 own", d("Sun", 130) == "moolatrikona" and d("Sun", 145) == "own sign")
check("Saturn Aquarius 5 moolatrikona, Aquarius 25 own", d("Saturn", 305) == "moolatrikona" and d("Saturn", 325) == "own sign")
check("Jupiter Sagittarius 5 moolatrikona, Pisces own", d("Jupiter", 245) == "moolatrikona" and d("Jupiter", 345) == "own sign")
check("Venus Libra 10 moolatrikona, Taurus own", d("Venus", 190) == "moolatrikona" and d("Venus", 40) == "own sign")
check("Mercury Virgo exalted, Pisces debilitated, Gemini own", d("Mercury", 170) == "exalted" and d("Mercury", 340) == "debilitated" and d("Mercury", 70) == "own sign")
dg = mk({"Jupiter": (15,), "Mars": (40,)}).dignity("Jupiter")      # Jupiter in Aries, Mars in Taurus (2nd from Jupiter)
check("Jupiter in Mars's sign, Mars 2nd from it: great friend (compound)", dg["relation_to_sign_lord"] == "great friend" and dg["relation_kind"] == "compound", dg)
dg = mk({"Jupiter": (15,), "Mars": (40,)}, compound_relations=False).dignity("Jupiter")
check("same with natural option: friend", dg["relation_to_sign_lord"] == "friend" and dg["relation_kind"] == "natural", dg)
check("nodes: no dignity assigned", mk({"Rahu": (100,)}).dignity("Rahu")["state"] is None)

# ---- combustion, retrograde, vargottama
sun = {"Sun": (100.0,)}
f = lambda planet, lon, speed: mk({**sun, planet: (lon, speed)}).facts(planet)["combust"]
check("Mercury 10 deg from Sun combust; 13 deg direct combust, 13 deg retro not", f("Mercury", 110, 1)["is_combust"] and f("Mercury", 113, 1)["is_combust"]
      and not f("Mercury", 113, -1)["is_combust"] and f("Mercury", 113, -1)["orb_deg"] == 12)
check("Venus 9 deg direct combust, 9 deg retro not (orb 8), 11 deg direct not", f("Venus", 109, 1)["is_combust"] and not f("Venus", 109, -1)["is_combust"] and not f("Venus", 111, 1)["is_combust"])
check("Saturn 14 combust, 16 not; Moon 11 combust; separation wraps around 360",
      f("Saturn", 114, 1)["is_combust"] and not f("Saturn", 116, 1)["is_combust"] and f("Moon", 111, 1)["is_combust"]
      and mk({"Sun": (355.0,), "Mercury": (3.0, 1)}).facts("Mercury")["combust"]["separation_from_sun_deg"] == 8.0)
check("Sun and nodes have no combustion entry", mk({}).facts("Sun")["combust"] is None and mk({}).facts("Rahu")["combust"] is None)
check("retrograde from speed sign; Sun/Moon None; nodes labelled", mk({"Mars": (10, -0.2)}).facts("Mars")["retrograde"] is True
      and mk({"Mars": (10, 0.5)}).facts("Mars")["retrograde"] is False and mk({}).facts("Sun")["retrograde"] is None
      and "node" in mk({}).facts("Rahu")["retrograde"])
check("vargottama: Aries 1 deg yes; Aries 10 deg no", mk({"Mars": (1,)}).facts("Mars")["vargottama"] and not mk({"Mars": (10,)}).facts("Mars")["vargottama"])
check("vargottama: Cancer 0.5 deg (movable sign, first navamsa) yes",
      mk({"Mars": (90.5,)}).facts("Mars")["vargottama"])

# ---- aspects
asp = lambda planet, sign: mk({planet: (sign * 30 + 5,)}).aspects_on_sign
a = mk({"Saturn": (5,), "Mars": (35,), "Jupiter": (65,)})
check("Saturn in Aries aspects 3rd, 7th, 10th = Gemini, Libra, Capricorn", all("Saturn" in a.aspects_on_sign(s) for s in (2, 6, 9)) and "Saturn" not in a.aspects_on_sign(4))
check("Mars in Taurus aspects 4th, 7th, 8th = Leo, Scorpio, Sagittarius", all("Mars" in a.aspects_on_sign(s) for s in (4, 7, 8)))
check("Jupiter in Gemini aspects 5th, 7th, 9th = Libra, Sagittarius, Aquarius", all("Jupiter" in a.aspects_on_sign(s) for s in (6, 8, 10)))
check("a planet does not aspect its own sign; nodes cast none by default", "Saturn" not in a.aspects_on_sign(0) and "Rahu" not in mk({"Rahu": (5,)}).aspects_on_sign(4))
check("node_aspects jupiter_like: Rahu in Aries hits 5th, 7th, 9th", all("Rahu" in mk({"Rahu": (5,)}, node_aspects="jupiter_like").aspects_on_sign(s) for s in (4, 6, 8)))

# ---- dispositors
cx = mk({"Sun": (130,), "Moon": (10,), "Mars": (100,)})                        # Sun Leo; Moon Aries; Mars Cancer
check("Sun in Leo: own sign", cx.dispositor_chain("Sun")["end"] == "own sign: Sun")
ch = cx.dispositor_chain("Mars")                                              # Mars -> Moon (Cancer lord) -> Mars (Aries lord)
check("Mars in Cancer, Moon in Aries: cycle", ch["chain"] == ["Mars", "Moon", "Mars"] and ch["end"] == "cycle", ch)

# ---- facts and pair
cx = mk({"Moon": (10,), "Mars": (100, 1)}, lagna=95.0)           # lagna Cancer
fm = cx.facts("Mars")
check("facts: sign, house from lagna and from Moon", fm["sign"] == "Cancer" and fm["house_from_lagna"] == 1 and fm["house_from_moon"] == 4, fm)
check("facts: nakshatra Ashlesha / Mercury / pada 1-4", fm["nakshatra"] == "Pushya" and 1 <= fm["pada"] <= 4 and fm["star_lord"] == "Saturn", fm)
p = cx.pair("Mars", "Moon")
check("pair: exchange of signs (Mars in Cancer, Moon in Aries)", p["exchange_of_signs"] and p["same_sign_lord"] is False)
check("pair: counts from each other 10th/4th and house relation 4/10", p["Moon_counted_from_Mars"] == 10 and p["Mars_counted_from_Moon"] == 4 and p["house_relation"] == "4/10", p)
check("pair: Moon is neutral to Mars naturally, Mars friend to Moon", p["natural"]["Moon_to_Mars"] == "neutral" and p["natural"]["Mars_to_Moon"] == "friend")
pn = cx.pair("Rahu", "Sun")
check("pair with a node: natural/compound null, counts still given", pn["natural"]["Rahu_to_Sun"] is None and pn["compound"]["Sun_to_Rahu"] is None and pn["Sun_counted_from_Rahu"] >= 1)
check("pair same sign", mk({"Sun": (10,), "Mars": (20,)}).pair("Sun", "Mars")["house_relation"] == "same sign")

# ---- guards
for bad, kw in (("unknown option", dict(foo=1)), ("bad node_aspects", dict(node_aspects="x"))):
    try:
        mk({}, **kw); check(bad + " rejected", False)
    except ValueError:
        check(bad + " rejected", True)
try:
    c.Context({"Sun": {"lon": 1, "speed": 1}}, 0); check("missing planets rejected", False)
except ValueError:
    check("missing planets rejected", True)
print("ALL PASSED" if not F else "FAILED %d: %s" % (len(F), F))
sys.exit(1 if F else 0)
