"""Run: python mcp/DBA/test/test_transit.py   (the first part is pure; the last part needs pyswisseph)"""
import math
import os
import sys
from fractions import Fraction
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_transit as tr
from dba_algebra import Window

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

def brute(f, t0, t1, dt):
    """Reference: sample densely and record sign changes."""
    out, t, cur, start = [], t0, tr._sign(f(t0)), t0
    while t <= t1:
        s = tr._sign(f(t))
        if s != cur:
            out.append((cur, start, t)); cur, start = s, t
        t += dt
    out.append((cur, start, t1))
    return out

def same(a, b, tol):
    return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) <= tol and abs(x[2] - y[2]) <= tol for x, y in zip(a, b))

# ---- sign_visits on synthetic motions
lin = lambda t: 10 + 0.1 * t            # 30 deg at t = 200, 60 deg at t = 500
v = tr.sign_visits(lin, 0, 800)
check("linear mover: boundaries at 200 and 500; a boundary exactly at the range end (800) adds no empty visit",
      [x[0] for x in v] == [0, 1, 2] and abs(v[0][2] - 200) < 1e-5 and abs(v[1][2] - 500) < 1e-5 and abs(v[2][2] - 800) < 1e-5, v)
loop = lambda t: 28 + 3 * math.sin(2 * math.pi * t / 100)       # leaves sign 0 upward and comes back, every 100 days
v = tr.sign_visits(loop, 0, 300)
check("retrograde-style loop: every re-entry is its own visit, equal to a 0.001-day brute-force scan",
      same(v, brute(loop, 0, 300, 0.001), 0.002) and len(v) > 5, v)
tight = lambda t: 29.995 + 0.01 * math.sin(2 * math.pi * t / 10)   # pokes 0.005 deg over the boundary for ~1.7 days per 10
v = tr.sign_visits(tight, 0, 60)
check("tight excursion that a 2-day coarse sample would miss is still found (matches brute force)",
      same(v, brute(tight, 0, 60, 0.0005), 0.002) and len(v) >= 11, len(v))
wrap = lambda t: (358 + 0.1 * t) % 360
v = tr.sign_visits(wrap, 0, 60)
check("longitude wrap at 360: sign 11 to sign 0 at t = 20", [x[0] for x in v] == [11, 0] and abs(v[0][2] - 20) < 1e-5, v)
still = lambda t: 15.0
check("a planet that never moves gives one visit", tr.sign_visits(still, 0, 1000) == [(0, 0, 1000)])
check("a boundary exactly at the start does not create an empty visit before it",
      [x[0] for x in tr.sign_visits(lambda t: 30 + 0.1 * t, 0, 10)] == [1])
for bad in ((lin, 5, 5),):
    try:
        tr.sign_visits(*bad); check("rejects empty range", False)
    except ValueError:
        check("rejects empty range", True)

# ---- occupancy
vis = [(0, 0.0, 10.0), (1, 10.0, 20.5), (2, 20.5, 30.0), (1, 30.0, 40.0)]
w = tr.occupancy(vis, {0, 1})
check("occupancy merges touching visits of different signs in the set",
      [(x.start, x.end) for x in w] == [(Fraction(0), Fraction(41, 2))] or
      [(x.start, x.end) for x in w] == [(Fraction(0), Fraction(41, 2)), (Fraction(30), Fraction(40))], [(x.start, x.end) for x in w])
check("occupancy: the later visit of sign 1 after sign 2 is a separate window",
      [(x.start, x.end) for x in w] == [(Fraction(0), Fraction(41, 2)), (Fraction(30), Fraction(40))])
check("occupancy times are whole seconds as Fractions of a day",
      tr.occupancy([(0, 0.123456, 1.0)], {0})[0].start == Fraction(round(0.123456 * 86400), 86400))

# ---- influence signs (hand-worked for target Leo = 4)
check("Jupiter occupies or aspects Leo from Aries (5th), Leo, Sagittarius (5th), Aquarius (7th): {0, 4, 8, 10}",
      sorted(tr.influencing_signs("Jupiter", 4)) == [0, 4, 8, 10], tr.influencing_signs("Jupiter", 4))
check("Saturn: Gemini (3rd from it), Leo, Scorpio (10th), Aquarius (7th): {2, 4, 7, 10}",
      sorted(tr.influencing_signs("Saturn", 4)) == [2, 4, 7, 10], tr.influencing_signs("Saturn", 4))
check("an influence set is never empty and always contains the target itself",
      all(t in tr.influencing_signs(p, t) and len(tr.influencing_signs(p, t)) == 4 for p in ("Jupiter", "Saturn") for t in range(12)))
try:
    tr.influencing_signs("Mars", 0); check("rejects Mars", False)
except ValueError:
    check("rejects Mars", True)

# ---- sade sati phases and extras
sat = [(8, 0.0, 100.0), (9, 100.0, 300.0), (10, 300.0, 350.0), (9, 350.0, 400.0), (10, 400.0, 900.0), (11, 900.0, 1000.0)]
ss = tr.sade_sati_windows(sat, 9)           # Moon in Capricorn
lab = list(ss)
check("Sade Sati phases for a Capricorn Moon: rising = Sagittarius, peak = Capricorn (two visits), setting = Aquarius (two)",
      [(w.start, w.end) for w in ss[lab[0]]] == [(Fraction(0), Fraction(100))]
      and [(w.start, w.end) for w in ss[lab[1]]] == [(Fraction(100), Fraction(300)), (Fraction(350), Fraction(400))]
      and [(w.start, w.end) for w in ss[lab[2]]] == [(Fraction(300), Fraction(350)), (Fraction(400), Fraction(900))], {k: [(w.start, w.end) for w in v] for k, v in ss.items()})
ex = tr.sade_sati_windows(sat, 9, extras=("ashtama", "kantaka"))
check("extras add Ashtama (Moon + 7 = Cancer for Capricorn) and three Kantaka signs; phases unchanged",
      len(ex) == 3 + 1 + 3 and [k for k in ex if k.startswith("Ashtama")] and ex[lab[1]] == ss[lab[1]])
try:
    tr.sade_sati_windows(sat, 9, extras=("dhaiya",)); check("rejects an unknown extra", False)
except ValueError:
    check("rejects an unknown extra", True)

# ---- double transit, hand-worked
# target Leo (4): Jupiter signs {0, 4, 8, 10}, Saturn signs {2, 4, 7, 10}
jup = [(0, 0.0, 100.0), (1, 100.0, 200.0), (4, 200.0, 300.0), (5, 300.0, 400.0)]
sat2 = [(2, 0.0, 50.0), (3, 50.0, 250.0), (4, 250.0, 350.0), (7, 350.0, 400.0)]
dt = tr.double_transit_windows(jup, sat2, [4])
check("double transit: Jupiter in {0,4}: [0,100) and [200,300); Saturn in {2,4,7}: [0,50), [250,350), [350,400) merged; both = [0,50), [250,300)",
      [(w.start, w.end) for w in dt["jupiter"]] == [(Fraction(0), Fraction(100)), (Fraction(200), Fraction(300))]
      and [(w.start, w.end) for w in dt["saturn"]] == [(Fraction(0), Fraction(50)), (Fraction(250), Fraction(400))]
      and [(w.start, w.end) for w in dt["both"]] == [(Fraction(0), Fraction(50)), (Fraction(250), Fraction(300))],
      {k: [(w.start, w.end) for w in v] for k, v in dt.items()})
dt2 = tr.double_transit_windows(jup, sat2, [4, 11])      # adding a second target sign widens each planet's set
check("two target signs: each planet's windows only grow and 'both' contains the one-target 'both'",
      all(sum(w.duration for w in dt2[k]) >= sum(w.duration for w in dt[k]) for k in dt)
      and all(any(o.start <= w.start and w.end <= o.end for o in dt2["both"]) for w in dt["both"]))

# ---- real ephemeris
try:
    import swisseph as swe
except ImportError:
    swe = None
if swe is None:
    print("pyswisseph not installed: ephemeris checks skipped")
else:
    jd0 = swe.julday(2000, 1, 1, 0.0, swe.GREG_CAL)
    day = lambda y, m, d: swe.julday(y, m, d, 0.0, swe.GREG_CAL) - jd0
    sat_f = tr.planet_longitude_fn("Saturn", jd0)
    v = tr.sign_visits(sat_f, day(2018, 1, 1), day(2026, 1, 1))
    signs = [s for s, _, _ in v]
    check("Saturn 2018-2025 (Lahiri): Sagittarius, Capricorn, Aquarius, back to Capricorn, Aquarius, Pisces (the 2022 retrograde step back)",
          signs == [8, 9, 10, 9, 10, 11], signs)
    expected = [day(2020, 1, 24), day(2022, 4, 29), day(2022, 7, 12), day(2023, 1, 17), day(2025, 3, 29)]
    got = [a for _, a, _ in v[1:]]
    check("ingress dates agree with published tables (Drik / astromitra / findyourfate) within one day: "
          "24 Jan 2020, 29 Apr 2022, 12 Jul 2022, 17 Jan 2023, 29 Mar 2025",
          all(abs(g - e) < 1.0 for g, e in zip(got, expected)), [round(g - e, 3) for g, e in zip(got, expected)])
    # consistency of the visit table with direct daily longitudes, both planets, 2000-2040
    for name in ("Saturn", "Jupiter"):
        f = tr.planet_longitude_fn(name, jd0)
        vv = tr.sign_visits(f, 0, 14610)
        j, bad = 0, 0
        for t in range(0, 14610):
            while vv[j][2] <= t:
                j += 1
            if tr._sign(f(t)) != vv[j][0]:
                bad += 1
        check("%s 2000-2040: the sign on each of 14,610 days equals the sign of its visit (%d visits)" % (name, len(vv)), bad == 0, bad)
    # Sade Sati for a Capricorn Moon: the exact windows from the same visits
    ss = tr.sade_sati_windows(v, 9)
    peak = ss[list(ss)[1]]
    check("Capricorn Moon, Saturn over the Moon: 24 Jan 2020 to 29 Apr 2022 and 12 Jul 2022 to 17 Jan 2023",
          len(peak) == 2 and abs(float(peak[0].start) - expected[0]) < 1 and abs(float(peak[0].end) - expected[1]) < 1
          and abs(float(peak[1].start) - expected[2]) < 1 and abs(float(peak[1].end) - expected[3]) < 1)
    try:
        tr.planet_longitude_fn("Pluto", jd0); check("rejects an unknown planet", False)
    except ValueError:
        check("rejects an unknown planet", True)

print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
