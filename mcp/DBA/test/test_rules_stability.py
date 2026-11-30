"""Run: .venv/bin/python mcp/DBA/test/test_rules_stability.py   (pure: no ephemeris needed)"""
import os, sys
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_algebra as alg
import dba_stability as stab
import dba_vimshottari as vim

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

YD = vim.year_days_from("julian")
LO, HI = Fr(0), 120 * YD
MOON = 14                      # Bharani: Venus Maha, 1/20 elapsed (1 year of 20)

# ---- lord_set_windows
r = alg.lord_set_windows(MOON, [["Venus"]], "all", LO, HI, "julian")
cov = alg.coverage_fraction(r["windows"], LO, HI)
check("Venus Maha over one 120-year cycle covers exactly 20 of 120 years", cov == Fr(1, 6) and not r["truncated"], cov)
check("two Venus windows: [0, 19y) and [119y, 120y)", [(w.start, w.end) for w in r["windows"]] == [(Fr(0), 19 * YD), (119 * YD, 120 * YD)])
a = alg.lord_set_windows(MOON, [["Venus"], ["Venus"]], "all", LO, HI, "julian")["windows"]
check("Venus-Venus: first Antar is [0, 1/12... ] = 20*20/120 y minus the elapsed year", a[0].start == 0 and a[0].end == (Fr(20 * 20, 120) - 1) * YD, a[0])
b_any = alg.lord_set_windows(MOON, [["Venus"], ["Venus"]], "any", LO, HI, "julian")["windows"]
check("'any' covers at least 'all'", alg.coverage_fraction(b_any, LO, HI) >= alg.coverage_fraction(a, LO, HI))
allm = alg.lord_set_windows(MOON, [list(vim.LORDS)], "all", LO, HI, "julian")["windows"]
check("all nine Maha lords cover the whole range", alg.coverage_fraction(allm, LO, HI) == 1 and len(allm) == 1)
for bad, args in (("mode", ([["Venus"]], "xor")), ("empty", ([], "all")), ("empty set", ([[]], "all")), ("unknown lord", ([["Pluto"]], "all"))):
    try:
        alg.lord_set_windows(MOON, args[0], args[1], LO, HI, "julian"); check("rejects bad " + bad, False)
    except ValueError:
        check("rejects bad " + bad, True)
t = alg.lord_set_windows(MOON, [["Venus"], ["Sun", "Moon"], ["Mars"]], "all", LO, HI, "julian", max_results=1)
check("truncated flag set when max_results is hit", t["truncated"])

# ---- combine_windows
A = alg.lord_set_windows(MOON, [["Venus", "Sun"]], "all", LO, HI, "julian")["windows"]
B = alg.lord_set_windows(MOON, [list(vim.LORDS), ["Venus", "Moon"]], "all", LO, HI, "julian")["windows"]
ci = alg.combine_windows([A, B], "intersect", LO, HI)
cu = alg.combine_windows([A, B], "union", LO, HI)
ca, cb = alg.coverage_fraction(A, LO, HI), alg.coverage_fraction(B, LO, HI)
check("inclusion-exclusion is exact: cov(A) + cov(B) = cov(A and B) + cov(A or B)", ca + cb == ci["coverage"] + cu["coverage"])
check("intersection <= each rule <= union", ci["coverage"] <= min(ca, cb) and cu["coverage"] >= max(ca, cb))
check("expected_by_chance: product for intersect, 1-prod(1-c) for union", ci["expected_by_chance"] == ca * cb and cu["expected_by_chance"] == 1 - (1 - ca) * (1 - cb))
check("coverage_by_rule reported", ci["coverage_by_rule"] == [ca, cb])
same = alg.combine_windows([A, A], "intersect", LO, HI)
check("rule with itself: intersection = rule, ratio = 1/coverage (tied, not independent)", same["coverage"] == ca and same["ratio_to_expected"] == 1 / ca)
none = alg.combine_windows([A, alg.lord_set_windows(MOON, [["Mars"]], "all", Fr(0), Fr(10), "julian")["windows"]], "intersect", LO, HI)
check("disjoint rules: coverage 0 and empty windows", none["coverage"] == 0 and none["windows"] == [])
for bad in ("xor",):
    try:
        alg.combine_windows([A], bad, LO, HI); check("rejects bad combine", False)
    except ValueError:
        check("rejects bad combine", True)
try:
    alg.combine_windows([], "union", LO, HI); check("rejects no rules", False)
except ValueError:
    check("rejects no rules", True)

# ---- minutes_to_boundaries / stability_report
back, fwd = stab.minutes_to_boundaries(14, 13.2, vim.NAK_SPAN)
check("Moon 14 deg: 0.667 deg into Bharani = 72.7 min since entered", abs(float(back) - 72.73) < 0.05 and abs(float(back + fwd) - 40 / 3 / 13.2 * 1440) < 0.05, (back, fwd))
try:
    stab.minutes_to_boundaries(14, -1, 30); check("rejects negative speed", False)
except ValueError:
    check("rejects negative speed", True)

r = stab.stability_report(14, 13.2, lagna_deg=29.9, lagna_speed_deg_per_day=360, sigma_min=15, t_days=3000, depth=4)
nak = next(x for x in r["moon"]["boundaries"] if x["division"] == "nakshatra")
check("Moon mid-nakshatra: not within sigma, first Maha lord stable", not nak["within_sigma"] and not r["first_maha_lord_may_change"])
lag = {x["division"]: x for x in r["lagna"]["boundaries"]}
check("lagna 0.1 deg before a sign end at 0.25 deg/min: 0.4 min, within sigma", abs(lag["lagna sign (D1)"]["minutes_until_leaves"] - 0.4) < 0.01 and lag["lagna sign (D1)"]["within_sigma"])
check("lagna D9 boundary 0.0333 deg away: 0.13 min", abs(lag["lagna D9"]["minutes_until_leaves"] - (30 / 9 - 29.9 % (30 / 9)) / 0.25) < 0.01)
check("facts_that_change_within_sigma lists the lagna sign", "lagna sign (D1)" in r["facts_that_change_within_sigma"])
check("Maha lord stays the same at both shifts", "Maha" not in r["running_lords"]["levels_that_change_within_sigma"] and "Maha" in r["running_lords"]["levels_stable_within_sigma"])
check("two shift scenarios reported, with lords", [s["shift_min"] for s in r["running_lords"]["under_birth_time_shift"]] == [-15.0, 15.0] and all("lords" in s for s in r["running_lords"]["under_birth_time_shift"]))

m_edge = 40 / 3 + 0.005          # 0.005 deg after the Ashwini/Bharani boundary: ~0.55 min
r2 = stab.stability_report(m_edge, 13.2, sigma_min=15, t_days=0.5, depth=2)
check("Moon just past a nakshatra boundary: first Maha lord may change", r2["first_maha_lord_may_change"], r2["running_lords"])
sc2 = {s["shift_min"]: s for s in r2["running_lords"]["under_birth_time_shift"]}
check("-15 min puts the Moon back in Ashwini: first Maha lord Ketu, running Maha at birth changes",
      sc2[-15.0]["first_maha_lord"] == "Ketu" and "Maha" in sc2[-15.0]["changed_levels"] and sc2[15.0]["first_maha_lord"] == "Venus", sc2)
r2b = stab.stability_report(m_edge, 13.2, sigma_min=15, t_days=5000, depth=2)
check("a flipped first lord need not change the running Maha years later (Ketu balance is tiny)", r2b["first_maha_lord_may_change"] and "Maha" not in r2b["running_lords"]["levels_that_change_within_sigma"])
check("no lagna given: lagna None", r2["lagna"] is None)
r3 = stab.stability_report(14, 13.2, sigma_min=0, t_days=100, depth=3)
check("sigma 0: no scenarios, everything stable", r3["running_lords"]["under_birth_time_shift"] == [] and r3["running_lords"]["levels_that_change_within_sigma"] == [])
r4 = stab.stability_report(14, 13.2, sigma_min=15, t_days=0, depth=2)
check("t = 0 with a +sigma shift is before the shifted birth: reported, not an error", any(s.get("ladder", 1) is None for s in r4["running_lords"]["under_birth_time_shift"]))
try:
    stab.stability_report(14, 13.2, lagna_deg=10, sigma_min=5); check("lagna without speed rejected", False)
except ValueError:
    check("lagna without speed rejected", True)
try:
    stab.stability_report(14, 13.2, sigma_min=-1); check("negative sigma rejected", False)
except ValueError:
    check("negative sigma rejected", True)
print("ALL PASSED" if not F else "FAILED %d: %s" % (len(F), F))
sys.exit(1 if F else 0)
