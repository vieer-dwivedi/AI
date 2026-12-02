"""Differential test: DBA native nakshatra dashas (dba_systems.py) vs PyJHora (via mcp/dasha).
Run from mcp/DBA:  python test/diff_systems.py [N charts, default 25] [fixed | solararc]
  fixed      (default) fixed MEAN_TROPICAL_YEAR on both sides; sub-period LENGTHS are compared too
  solararc   PyJHora's default TRUE_TROPICAL_YEAR vs DBA `true_solar_arc`; boundaries only (PyJHora chains and clamps its
             sub-periods in this mode, so lengths differ by a few days and are not compared)

Compared per chart and system (fixed MEAN_TROPICAL_YEAR on both sides, Moon from Swiss Ephemeris, Lahiri):
  1. first Mahadasha lord                         (a mismatch is a real problem: wrong start star or wrong lord order)
  2. Maha boundaries over the first cycle         (agree to ~0.1 d = Moon-longitude noise)
  3. sub-periods of Maha 1 and Maha 2             (lord sequence and lengths; shows which `sub_start` PyJHora uses)
Agreement shows that two implementations read the rule the same way; it does not show that the rule is right.
Systems PyJHora does not implement natively (Ashtottari and Shashtihayani have no native DBA timeline) are not compared.
PyJHora has no Chaturashiti-sama under that name ('karana_chaturaaseethi_sama' is another system), so it is skipped.
"""
import os
import random
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dasha"))
import swisseph as swe
import dasha_engine as e
from state import BirthState
import dba_systems as sysm
import dba_solararc as sa
from dba_core import render

PJ_NAME = {"yogini": "yogini", "shodashottari": "shodasottari", "dwadashottari": "dwadasottari",
           "panchottari": "panchottari", "shatabdika": "satabdika", "dwisaptati_sama": "dwisatpathi",
           "shat_trimsha_sama": "shattrimsa_sama"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
MODE = sys.argv[2] if len(sys.argv) > 2 else "fixed"
if MODE not in ("fixed", "solararc"):
    sys.exit("mode must be fixed or solararc")
YEAR = "fixed:365.24219" if MODE == "fixed" else "true_solar_arc"
PJ_YEAR = "MEAN_TROPICAL_YEAR" if MODE == "fixed" else "TRUE_TROPICAL_YEAR"
BOUNDARY_TOL = 0.5 if MODE == "fixed" else 0.5
swe.set_sid_mode(swe.SIDM_LAHIRI)
rng = random.Random(20261201)
tz = ZoneInfo("Asia/Kolkata")


def moon_sidereal(local):
    utc = local.astimezone(ZoneInfo("UTC"))
    jd = swe.julday(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60.0 + utc.second / 3600.0, swe.GREG_CAL)
    return swe.calc_ut(jd, swe.MOON, swe.FLG_SWIEPH | swe.FLG_SIDEREAL)[0][0]


def name_of(label):
    return label.rstrip("☉☾♂☿♃♀♄☊☋").strip()


stats = {s: {"charts": 0, "first_lord_bad": 0, "md_worst": 0.0, "sub_bad_own": 0, "sub_bad_next": 0, "sub_len_worst": 0.0,
             "errors": 0, "examples": []} for s in PJ_NAME}
for n in range(N):
    y, mth, d = rng.randint(1950, 2015), rng.randint(1, 12), rng.randint(1, 28)
    hh, mm = rng.randint(0, 23), rng.randint(0, 59)
    lat, lon = rng.uniform(8, 32), rng.uniform(70, 90)
    local = datetime(y, mth, d, hh, mm, tzinfo=tz)
    moon = moon_sidereal(local)
    birth = local.replace(tzinfo=None)
    utc_naive = local.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
    yd = YEAR if MODE == "fixed" else sa.resolve_year_mode("true_solar_arc", utc_naive)
    st = BirthState(date_of_birth="%04d-%02d-%02d" % (y, mth, d), time_of_birth="%02d:%02d" % (hh, mm), latitude=lat,
                    longitude=lon, timezone="Asia/Kolkata", options={"year_type": PJ_YEAR})
    for ours_name, pj_name in PJ_NAME.items():
        s = stats[ours_name]
        try:
            pj = e.get_mahadashas(st, pj_name)["mahadashas"]
            ours = sysm.mahadashas(ours_name, moon, yd, len(pj))
            s["charts"] += 1
            if name_of(pj[0]["lord"]) != ours[0].lord:
                s["first_lord_bad"] += 1
                if len(s["examples"]) < 3:
                    s["examples"].append("%s %s moon %.4f: PyJHora first %s, ours %s" % (
                        local.date(), ours_name, moon, name_of(pj[0]["lord"]), ours[0].lord))
                continue
            for p, row in zip(ours, pj):
                s["md_worst"] = max(s["md_worst"],
                                    abs((render(birth, p.start) - datetime.fromisoformat(row["start"])).total_seconds()) / 86400,
                                    abs((render(birth, p.end) - datetime.fromisoformat(row["end"])).total_seconds()) / 86400)
            for k in (1, 2):
                sp = e.get_sub_periods(st, pj_name, maha=str(k), levels_below=1)["sub_periods"]
                want = [(name_of(r["lord"]), r["duration_days"]) for r in sp]
                for mode, key in (("own", "sub_bad_own"), ("next", "sub_bad_next")):
                    kids = sysm.children(ours_name, ours[k - 1], mode)
                    got = [(c.lord, float(c.duration)) for c in kids]
                    same_seq = [a for a, _ in got] == [a for a, _ in want]
                    if not same_seq:
                        s[key] += 1
                    elif mode == "own":
                        if MODE == "fixed":
                            s["sub_len_worst"] = max(s["sub_len_worst"], max(abs(a[1] - b[1]) for a, b in zip(got, want)))
                        else:
                            for c, row in zip(kids, sp):
                                s["sub_len_worst"] = max(
                                    s["sub_len_worst"],
                                    abs((render(birth, c.start) - datetime.fromisoformat(row["start"])).total_seconds()) / 86400,
                                    abs((render(birth, c.end) - datetime.fromisoformat(row["end"])).total_seconds()) / 86400)
        except Exception as ex:
            s["errors"] += 1
            if len(s["examples"]) < 3:
                s["examples"].append("%s %s ERROR %r" % (local.date(), ours_name, ex))

print("charts per system: up to %d; mode %s (DBA %s vs PyJHora %s)" % (N, MODE, YEAR, PJ_YEAR))
print("%-18s %6s %10s %10s %14s %15s %12s %6s" % ("system", "charts", "first-lord", "MD max d", "sub seq bad:own", "sub seq bad:next", "sub max d", "errors"))
ok = True
for name, s in stats.items():
    print("%-18s %6d %10d %10.4f %14d %15d %12.4f %6d" % (name, s["charts"], s["first_lord_bad"], s["md_worst"], s["sub_bad_own"],
                                                         s["sub_bad_next"], s["sub_len_worst"], s["errors"]))
    for ex in s["examples"]:
        print("     ", ex)
    ok = ok and s["first_lord_bad"] == 0 and s["errors"] == 0 and s["md_worst"] < BOUNDARY_TOL and s["sub_bad_own"] == 0 and s["sub_len_worst"] < (0.05 if MODE == "fixed" else BOUNDARY_TOL)
print("PASS" if ok else "CHECK (see rows above: a first-lord or sub-sequence mismatch is a real disagreement)")
sys.exit(0 if ok else 1)
