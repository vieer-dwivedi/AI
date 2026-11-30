"""Run: python test/test_events.py  (pure, synthetic charts; checks the machinery, NOT astrological accuracy)."""
import os, sys
from fractions import Fraction as Q
from math import comb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_algebra as alg
import dba_context as ctx
import dba_events as E
import dba_rectify as R

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False

def chart(lagna=1):
    signs = dict(Sun=0, Moon=1, Mars=2, Mercury=3, Jupiter=4, Venus=5, Saturn=6, Rahu=7, Ketu=1)
    return ctx.Context({p: {"lon": s * 30 + 10, "speed": 1} for p, s in signs.items()}, lagna)

# Aries lagna: 7th = Libra: Venus owns it (and is karaka), Saturn sits in it
q = E.qualifying_lords(chart(), E.rule_of("marriage"))
check("marriage lords for the synthetic chart", set(q) == {"Venus", "Saturn"}, q)
check("supporting houses and extra karaka widen the set",
      set(q) < set(E.qualifying_lords(chart(), E.rule_of("marriage", True, ["Jupiter"]))))
for e in E.EVENTS:
    r = E.rule_of(e)
    check(e + ": rule has sources and a grade", r["sources"] and r["evidence_grade"] and r["houses"])
check("unknown event / karaka / link refused", raises(lambda: E.rule_of("death"))
      and raises(lambda: E.rule_of("marriage", extra_karakas=["X"])) and raises(lambda: E.rule_of("marriage", links=["x"])))

Y = Q("365.25")
for mode in ("all", "any"):
    r = E.event_windows("vimshottari", 100, ("Venus", "Saturn"), 2, mode, 18 * Y, 60 * Y, "julian")
    ref = alg.lord_set_windows(100, [["Venus", "Saturn"]] * 2, mode, 18 * Y, 60 * Y)["windows"]
    check("windows equal the period algebra (%s)" % mode, [(w.start, w.end) for w in r["windows"]] == [(w.start, w.end) for w in ref])
    check("chance block enumerates every same-size set (%s)" % mode, r["chance"]["n_sets"] == comb(9, 2)
          and r["chance"]["min_coverage"] <= r["coverage"] <= r["chance"]["max_coverage"])
r = E.event_windows("vimshottari", 0, ("Venus",), 1, "all", 0, 120 * Y, "julian")
check("over one full cycle the mean 1-lord coverage is exactly 1/9", r["chance"]["mean_coverage"] == Q(1, 9)
      and r["coverage"] == Q(20, 120))
r = E.event_windows("yogini", 0, ("Ketu", "Venus"), 1, "last", 0, 36 * Y, "julian")
check("lords the system lacks are reported", r["qualifying_but_not_in_system"] == ["Ketu"] and r["lords_used"] == ["Venus"])
r = E.event_windows("vimshottari", 0, (), 2, "all", 0, 40 * Y, "julian")
check("empty lord set gives no windows", r["windows"] == [] and r["coverage"] == 0)

# ---- rectification on a synthetic sky: the Moon moves, the lagna changes sign at +10 minutes
def chart_at(off):
    return Q(100) + Q("13.2") * Q(off) / 1440, chart(1 if off < 10 else 31)

offs = R.offsets_for(30, 2)
check("candidate grid symmetric", len(offs) == 31 and offs[0] == -30 and offs[15] == 0 and offs[-1] == 30)
check("grid guards", raises(lambda: R.offsets_for(30, 0)) and raises(lambda: R.offsets_for(10000, 1)))
w = E.event_windows("vimshottari", chart_at(0)[0], tuple(q), 2, "all", 0, 80 * Y, "julian", with_chance=False)["windows"]
inside = next(x for x in w if x.start > 20 * Y)
ev = [{"type": "marriage", "start": inside.start + 1, "end": inside.start + 2}]
c = R.scan(chart_at, ev, offs, 0, 80 * Y)
z = c[15]
check("true candidate: event fully inside, positive points", z["events"][0]["share_in_window"] == 1 and z["score"] > 0)
check("score formula", abs(z["score"] - __import__("math").log(2 / (1 + z["events"][0]["coverage"]))) < 1e-12)
check("weight scales the score", abs(R.scan(chart_at, [dict(ev[0], weight=3)], [0], 0, 80 * Y)[0]["score"] - 3 * z["score"]) < 1e-12)
# an event 1 minute inside a boundary: a candidate whose clock has moved past it loses the hit
edge = [{"type": "marriage", "start": inside.start + Q(1, 10), "end": inside.start + Q(2, 10)}]
c = R.scan(chart_at, edge, offs, 0, 80 * Y)
check("moving the birth time moves the boundary", {x["events"][0]["share_in_window"] for x in c} >= {0.0, 1.0})
g = R.group(c)
check("groups partition the candidates, ranked by score", sum(x["n_candidates"] for x in g) == 31
      and [x["score_max"] for x in g] == sorted((x["score_max"] for x in g), reverse=True))
check("lagna sign change splits groups", all(not (x["from_min"] < 10 <= x["to_min"]) for x in g))
e = R.estimate(c)
check("estimate reports the tie", e["n_tied_at_top"] >= 1 and e["tied_span_min"][0] <= e["offset_min"] <= e["tied_span_min"][1])
check("event outside range / bad weight / no events refused", raises(lambda: R.scan(chart_at, [dict(ev[0], end=90 * Y)], offs, 0, 80 * Y))
      and raises(lambda: R.scan(chart_at, [dict(ev[0], weight=0)], offs, 0, 80 * Y)) and raises(lambda: R.scan(chart_at, [], offs, 0, 80 * Y)))

case = {"id": "a", "chart_at": chart_at, "events": ev, "lo": 0, "hi": 80 * Y}
b1 = R.blind_recovery([case, dict(case, id="b")], 30, 2, seed=3)
check("blind test reproducible, reports baseline", b1 == R.blind_recovery([case, dict(case, id="b")], 30, 2, seed=3)
      and all(x["baseline_error_min"] == abs(x["hidden_error_min"]) for x in b1["cases"]))
# with a flat score (empty rule outcome identical everywhere) the estimate is the middle of the grid = no information
flat = lambda off: (Q(100), chart())
b2 = R.blind_recovery([dict(case, chart_at=flat, events=[{"type": "marriage", "start": 30 * Y, "end": 50 * Y}])], 30, 2, seed=1)
x = b2["cases"][0]
check("blind test bookkeeping: error = |hidden + estimate|", x["recovery_error_min"] <= 60 and x["hidden_error_min"] % 2 == 0, x)
print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
