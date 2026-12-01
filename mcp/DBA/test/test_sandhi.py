"""Run: python mcp/DBA/test/test_sandhi.py   (pure: no ephemeris needed)"""
import os, sys
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as ctx
import dba_sandhi as sd
import dba_vimshottari as vim

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

def raises(n, **kw):
    try:
        sd.sandhi_zones(0, **kw); check("rejects " + n, False)
    except ValueError:
        check("rejects " + n, True)

YD = vim.year_days_from("julian")          # 365.25 = 1461/4
M = 6 * YD / 12                           # six months on each side = 1461/8 = 182.625 d
HI = 120 * YD
MOON = 0                                  # Moon at 0 deg: Ketu Maha starts exactly at birth, no elapsed part

# ---- level 1, fixed_months (default 6)
r = sd.sandhi_zones(MOON)
z = r["zones"]
check("moon 0: nine Maha boundaries at 7, 27, 33, 43, 50, 68, 84, 103, 120 years",
      [x["boundary"] for x in z] == [YD * y for y in (7, 27, 33, 43, 50, 68, 84, 103, 120)], [float(x["boundary"] / YD) for x in z])
check("default rule is six months on each side, one month = year / 12",
      r["options"]["rule"] == "fixed_months" and r["options"]["value"] == 6 and Fr(r["options"]["month_days"]) == YD / 12)
check("first zone is exactly boundary +- 182.625 d", z[0]["start"] == 7 * YD - M and z[0]["end"] == 7 * YD + M and M == Fr(1461, 8), z[0])
check("pairs are labelled outgoing then incoming", z[0]["outgoing"] == ("Ketu",) and z[0]["incoming"] == ("Venus",))
check("zones are half-open: the boundary itself is inside, the end is not",
      z[0]["start"] <= z[0]["boundary"] < z[0]["end"])
# coverage: 8 full zones of width 2M, the last one cut at the end of the range (width M)
check("exact coverage: 17 M out of 120 years", r["coverage"] == 17 * M / HI, (r["coverage"], 17 * M / HI))
check("windows are disjoint and clipped to the range", r["windows"][-1].end == HI and len(r["windows"]) == 9)
check("natural relation recorded both ways, None for nodes",
      z[0]["natural_relation"] == {"outgoing_to_incoming": ctx.natural_relation("Ketu", "Venus"),
                                   "incoming_to_outgoing": ctx.natural_relation("Venus", "Ketu")}
      and ctx.natural_relation("Rahu", "Sun") is None and not r["truncated"])

# ---- clipped at birth: Moon 14 deg (Bharani, Venus, 1 of 20 years elapsed) -> first boundary at 19 years: no clip.
#      Moon 40/3*1 - tiny: last 1 day of Ketu? Use fraction elapsed 0.99 of Ashwini -> Ketu ends after 0.07 y.
lateK = sd.sandhi_zones(Fr(40, 3) * Fr(99, 100))        # Ketu has 7 x 0.01 = 0.07 years left
zk = lateK["zones"][0]
check("boundary 0.07 y after birth: zone starts at birth, flagged clipped_at_birth",
      zk["start"] == 0 and zk["clipped_at_birth"] and zk["boundary"] == Fr(7, 100) * YD, zk)
check("boundary before or at birth is not reported",
      all(x["boundary"] > 0 for x in lateK["zones"]) and lateK["zones"][0]["outgoing"] == ("Ketu",))

# ---- pct
p = sd.sandhi_zones(MOON, rule="pct")
check("pct default 10: 10% of the outgoing before, 10% of the incoming after",
      p["zones"][0]["days_before"] == Fr(1, 10) * 7 * YD and p["zones"][0]["days_after"] == Fr(1, 10) * 20 * YD, p["zones"][0])
check("pct fractions reported", abs(p["zones"][0]["pct_of_outgoing"] - 0.1) < 1e-12 and abs(p["zones"][0]["pct_of_incoming"] - 0.1) < 1e-12)
p100 = sd.sandhi_zones(MOON, rule="pct", value=100)
check("pct 100 = both whole periods", p100["zones"][0]["start"] == 0 and p100["zones"][0]["end"] == 27 * YD)
check("pct has no clipping at 10", not any(x["clipped_by_period"] for x in p["zones"]))

# ---- table: only supplied pairs get zones
t = sd.sandhi_zones(MOON, rule="table", pair_months={"Ketu>Venus": 9, "Sun>Moon": 9})
check("table: only pairs with a figure get a zone", [(x["outgoing"][0], x["incoming"][0]) for x in t["zones"]] ==
      [("Ketu", "Venus"), ("Sun", "Moon")], [(x["outgoing"][0], x["incoming"][0]) for x in t["zones"]])
check("table: 9 months each side", t["zones"][0]["days_before"] == 9 * YD / 12 and t["zones"][0]["days_after"] == 9 * YD / 12)
check("table: pairs without a figure are listed, not invented",
      "Venus>Sun" in t["pairs_without_figure"] and "Ketu>Venus" not in t["pairs_without_figure"], t["pairs_without_figure"])
check("table: with moon 0 the Maha order Sun>Moon occurs", ("Sun", "Moon") in {(x["outgoing"][0], x["incoming"][0]) for x in t["zones"]})

# ---- level 2
a2 = sd.sandhi_zones(MOON, level=2, t_to=7 * YD)
ket_antars = vim.children(vim.mahadashas(MOON, "julian", 1)[0])
check("level 2: eight Antar boundaries inside the Ketu Maha (the Maha boundary is level 1)",
      [x["boundary"] for x in a2["zones"] if x["incoming"][0] == "Ketu"][:8] == [c.start for c in ket_antars[1:]], len(a2["zones"]))
f = a2["zones"][0]
check("level 2: first Antar (Ketu-Ketu, 49/120 y = 149.1 d) is shorter than 6 months: zone clipped to it",
      f["outgoing"] == ("Ketu", "Ketu") and f["clipped_by_period"] and f["start"] == 0 and f["days_before"] == ket_antars[0].duration, f)
check("level 2: boundary at a Maha change is not an Antar boundary",
      all(x["outgoing"][0] == x["incoming"][0] for x in a2["zones"]))

# ---- lords filter and range
v_ = sd.sandhi_zones(MOON, lords=["Venus"])
check("lords filter keeps boundaries touching Venus (Ketu>Venus and Venus>Sun)",
      [(x["outgoing"][0], x["incoming"][0]) for x in v_["zones"]] == [("Ketu", "Venus"), ("Venus", "Sun")], v_["options"])
rng = sd.sandhi_zones(MOON, t_from=30 * YD, t_to=40 * YD)
check("range limits the zones (boundary 33 y only)", [x["boundary"] for x in rng["zones"]] == [33 * YD])
near = sd.sandhi_zones(MOON, t_from=7 * YD + M, t_to=10 * YD)
check("a zone ending exactly at t_from is outside the range (half-open)", near["n_zones"] == 0, near["n_zones"])
touch = sd.sandhi_zones(MOON, t_from=7 * YD + M - 1, t_to=10 * YD)
check("one day before the zone end it is still inside", touch["n_zones"] == 1)

# ---- truncation, uncertainty flag
tr = sd.sandhi_zones(MOON, max_zones=3)
check("truncated flag when max_zones is hit", tr["truncated"] and tr["n_zones"] == 3)
u = sd.sandhi_zones(MOON, rule="pct", value=0.1, moon_speed_deg_per_day=13.2, birth_sigma_min=60)
want = Fr("13.2") / 1440 / vim.NAK_SPAN * 7 * YD
check("boundary shift per minute = speed/1440/13.33 x Ketu 7 y x year", abs(u["boundary_shift_days_per_minute"] - float(want)) < 1e-9, u["boundary_shift_days_per_minute"])
check("a zone narrower than the boundary uncertainty is flagged",
      all("narrower_than_boundary_uncertainty" in x for x in u["zones"]) and u["zones"][0]["narrower_than_boundary_uncertainty"] is True
      and sd.sandhi_zones(MOON, moon_speed_deg_per_day=13.2, birth_sigma_min=1)["zones"][0]["narrower_than_boundary_uncertainty"] is False)

# ---- at_status
s = sd.at_status(r["zones"], 7 * YD)
check("at_status: at the boundary we are inside the first zone", len(s["inside"]) == 1 and s["inside"][0]["incoming"] == ("Venus",))
s2 = sd.at_status(r["zones"], 10 * YD)
check("at_status: outside any zone gives the next one", not s2["inside"] and s2["next_zone"]["boundary"] == 27 * YD
      and s2["days_to_next_zone"] == 27 * YD - M - 10 * YD)

# ---- sun-arc style time map is respected (a linear map stands in for it)
class Lin:
    nominal = Fr(360)
    def days(self, tau): return tau * 360
m360 = sd.sandhi_zones(MOON, year_days=Lin(), t_to=Fr(120 * 360))
check("time-map year option works; month = nominal/12 = 30 d", m360["options"]["month_days"] == 30.0
      and m360["zones"][0]["boundary"] == 7 * 360 and m360["zones"][0]["days_before"] == 180, m360["zones"][0])

# ---- bad input
raises("unknown rule", rule="weekly")
raises("level 3", level=3)
raises("value 0", value=0)
raises("negative value", value=-1)
raises("pct above 100", rule="pct", value=101)
raises("table without pair_months", rule="table")
raises("pair_months with a non-table rule", pair_months={"Sun>Moon": 9})
raises("table with value", rule="table", pair_months={"Sun>Moon": 9}, value=3)
raises("bad pair key", rule="table", pair_months={"Sun-Moon": 9})
raises("same lord pair", rule="table", pair_months={"Sun>Sun": 9})
raises("unknown lord in pair", rule="table", pair_months={"Sun>Pluto": 9})
raises("non-positive months", rule="table", pair_months={"Sun>Moon": 0})
raises("unknown lord filter", lords=["Pluto"])
raises("empty lord filter", lords=[])
raises("negative sigma", birth_sigma_min=-1)
raises("empty range", t_from=5, t_to=5)

print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
