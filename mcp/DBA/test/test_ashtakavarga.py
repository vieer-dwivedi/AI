"""Run: python mcp/DBA/test/test_ashtakavarga.py   (pure)"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as c
import dba_ashtakavarga as av

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

for v in av.VARIANTS:
    t = av.places(v)
    check("[%s] per-planet totals are Sun 48, Moon 49, Mars 39, Mercury 54, Jupiter 56, Venus 52, Saturn 39 (sum 337)" % v,
          {p: sum(len(h) for h in t[p].values()) for p in t} == av.BAV_TOTALS and sum(av.BAV_TOTALS.values()) == av.SAV_TOTAL)
    check("[%s] houses are 1..12, sorted, no repeats, eight contributors per planet" % v,
          all(list(h) == sorted(set(h)) and all(1 <= x <= 12 for x in h) and set(d) == set(av.CONTRIBUTORS) for d in t.values() for h in d.values()))
std, pvr = av.places("standard"), av.places("pvr_rao")
diff = [(p, w) for p in std for w in std[p] if std[p][w] != pvr[p][w]]
check("the two variants differ in exactly the four known entries",
      sorted(diff) == [("Moon", "Jupiter"), ("Moon", "Mars"), ("Moon", "Moon"), ("Venus", "Mars")], diff)
try:
    av.places("bphs"); check("rejects an unknown variant", False)
except ValueError:
    check("rejects an unknown variant", True)

# hand-worked chart: every contributor in Aries (sign 0) -> a bindu lands in sign (h-1) for each benefic house h
pos = {p: {"lon": 10.0, "speed": 1.0} for p in c.SEVEN + c.NODES}
cx = c.Context(pos, 5.0)
r = av.ashtakavarga(cx)
sun = r["bav"]["Sun"]
expected_sun = [0] * 12
for who in av.CONTRIBUTORS:
    for h in av.BENEFIC_PLACES["Sun"][who]:
        expected_sun[h - 1] += 1
check("all contributors in Aries: the Sun's BAV in sign h-1 counts the contributors that list house h",
      sun == expected_sun and sun[0] == 3 and sun[10] == 7 and sum(sun) == 48, sun)
check("same chart, Sun's BAV by hand: house 1 = Sun, Mars, Saturn (3); house 11 = Sun, Moon, Mars, Mercury, Jupiter, Saturn, Lagna (7)",
      sun[0] == 3 and sun[10] == 7)
check("Sarvashtakavarga is the sum of the seven BAVs and totals 337", r["sav"] == [sum(r["bav"][p][s] for p in c.SEVEN) for s in range(12)] and sum(r["sav"]) == 337)
# a second layout: totals hold wherever the planets are (the table is only shifted by each contributor's sign)
import random
rng = random.Random(11)
ok = True
for _ in range(500):
    spec = {p: {"lon": rng.randrange(12) * 30 + 10.0, "speed": 1.0} for p in c.SEVEN + c.NODES}
    for v in av.VARIANTS:
        a = av.ashtakavarga(c.Context(spec, rng.randrange(12) * 30 + 5.0), v)
        ok = ok and {p: sum(a["bav"][p]) for p in c.SEVEN} == av.BAV_TOTALS and sum(a["sav"]) == 337 and all(0 <= x <= 8 for p in c.SEVEN for x in a["bav"][p])
check("500 random layouts x 2 variants: BAV totals constant, SAV 337, no sign above 8 bindus", ok)
print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
