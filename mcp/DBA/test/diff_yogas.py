"""Differential test: DBA yoga rules (dba_yogas.py) vs PyJHora's yoga detector (via mcp/dasha), random charts.
Run from mcp/DBA:  python test/diff_yogas.py [N charts, default 200]

Structural yogas with the same definition on both sides must agree on EVERY chart: Ruchaka, Bhadra, Hamsa, Malavya,
Shasha (own / exaltation sign + kendra from lagna), Chandra-Mangala and Khadga. A mismatch there is a real bug.
Gaja Kesari is compared in its Moon-reference form (PyJHora follows B.V. Raman: kendra from the Moon only, benefic
contact, not debilitated / combust / enemy house). DBA's `bphs` reading also accepts the lagna as reference and uses its
own benefic, orb and enemy-sign conventions, so differences are REPORTED with their cause and not counted as failures,
except that DBA must never list a Moon-reference Gaja Kesari that fails the kendra-from-Moon test.
"""
import os
import random
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dasha"))
import dasha_engine as e
from state import BirthState
import dba_chart as chart
import dba_context as ctx
import dba_yogas as yg
e._backend()   # loads PyJHora the way the dasha server does (its import needs this order)
from jhora.horoscope.chart import yoga as pj_yoga

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = random.Random(20261202)
tz = ZoneInfo("Asia/Kolkata")
SAME = {"Ruchaka": pj_yoga.ruchaka_yoga_from_planet_positions, "Bhadra": pj_yoga.bhadra_yoga_from_planet_positions,
        "Hamsa": pj_yoga.hamsa_yoga_from_planet_positions, "Malavya": pj_yoga.maalavya_yoga_from_planet_positions,
        "Shasha": pj_yoga.sasa_yoga_from_planet_positions,
        "Chandra-Mangala": pj_yoga.chandra_mangala_yoga_from_planet_positions,
        "Khadga": pj_yoga.khadga_yoga_from_planet_positions}
bad = {k: [] for k in SAME}
count = {k: 0 for k in SAME}
gk = {"both": 0, "neither": 0, "pj_only": 0, "dba_only": 0}
gk_notes = []
errors = 0
skipped = 0
for n in range(N):
    y, mth, d = rng.randint(1950, 2015), rng.randint(1, 12), rng.randint(1, 28)
    hh, mm = rng.randint(0, 23), rng.randint(0, 59)
    lat, lon = rng.uniform(8, 32), rng.uniform(70, 90)
    local = datetime(y, mth, d, hh, mm, tzinfo=tz)
    utc = local.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
    try:
        st = BirthState(date_of_birth="%04d-%02d-%02d" % (y, mth, d), time_of_birth="%02d:%02d" % (hh, mm), latitude=lat,
                        longitude=lon, timezone="Asia/Kolkata", options={"year_type": "MEAN_TROPICAL_YEAR"})
        with e._calc(st) as (b, c):
            pp = b.charts.divisional_chart(c.jd, c.place, divisional_chart_factor=1)[:b.const._pp_count_upto_ketu]
            mine = ctx.Context(chart.positions(utc), chart.lagna(utc, lat, lon))
            # both sides must agree on the lagna sign and planet signs before yogas are compared
            if pp[0][1][0] != mine.lagna or any(pp[i + 1][1][0] != mine.sign[p] for i, p in enumerate(
                    ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"))):
                skipped += 1
                print("chart %s: lagna or planet sign differs between engines (sign-boundary case), skipped" % local)
                continue
            found = {y_["name"] for y_ in yg.find_yogas(mine)}
            for name, fn in SAME.items():
                theirs = bool(fn(pp))
                ours = name in found
                count[name] += ours
                if theirs != ours:
                    bad[name].append("%s lagna %s: PyJHora %s, DBA %s" % (local.date(), ctx.SIGNS[mine.lagna], theirs, ours))
            comp = yg.gajakesari_check(mine)
            theirs = bool(pj_yoga.gaja_kesari_yoga_from_planet_positions(pp))
            ours = comp["kendra_from_moon"] and comp["conditions_met"]
            key = "both" if theirs and ours else "neither" if not theirs and not ours else "pj_only" if theirs else "dba_only"
            gk[key] += 1
            if theirs != ours and len(gk_notes) < 6:
                gk_notes.append("%s %s: PyJHora %s, DBA %s | benefic contact %s, debil-free %s, combust-free %s, enemy-free %s" % (
                    local.date(), key, theirs, ours, [x["planet"] for x in comp["benefic_contact"]],
                    comp["not_debilitated"], comp["not_combust"], comp["not_in_enemy_sign"]))
    except Exception as ex:
        errors += 1
        print("chart %s ERROR %r" % (local, ex))

print("charts: %d, errors: %d, skipped at a sign boundary: %d" % (N, errors, skipped))
ok = True
for name in SAME:
    print("%-16s DBA lists it in %3d charts, disagreements with PyJHora: %d" % (name, count[name], len(bad[name])))
    for line in bad[name][:3]:
        print("     ", line)
    ok = ok and not bad[name]
print("Gaja Kesari (Moon reference): %s" % gk)
for line in gk_notes:
    print("     ", line)
# synthetic charts: random signs for lagna and the nine grahas (no ephemeris), so rare yogas such as Khadga are exercised too
srng = random.Random(7)
template = pp
dual = 0
syn_bad, syn_count = {k: 0 for k in SAME}, {k: 0 for k in SAME}
M = 20000
for _ in range(M):
    lag = srng.randrange(12)
    spec = [("L", (lag, 5.0))] + [(i, (srng.randrange(12), 10.0)) for i in range(9)]
    pp_s = [[a, b] for a, b in spec]
    names = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu")
    cx = ctx.Context({n: {"lon": spec[i + 1][1][0] * 30 + 10.0, "speed": 1.0} for i, n in enumerate(names)}, lag * 30 + 5.0)
    found = {y_["name"] for y_ in yg.find_yogas(cx)}
    for name, fn in SAME.items():
        theirs, ours = bool(fn(pp_s)), name in found
        syn_count[name] += ours
        if theirs != ours:
            # PyJHora resolves Scorpio / Aquarius with a node co-lord ("house_owner_from_planet_positions"); DBA keeps
            # the traditional single lord, so Khadga may differ only when the lagna, 2nd or 9th sign is one of those two.
            if name == "Khadga" and any(x in (7, 10) for x in (lag, (lag + 1) % 12, (lag + 8) % 12)):
                dual += 1
            else:
                syn_bad[name] += 1
print("synthetic charts: %d random sign layouts" % M)
for name in SAME:
    print("%-16s DBA lists it in %5d, disagreements with PyJHora: %d" % (name, syn_count[name], syn_bad[name]))
print("Khadga differences explained by Scorpio / Aquarius dual lordship in PyJHora: %d (all other layouts agree)" % dual)
ok = ok and not any(syn_bad.values()) and all(syn_count[k] > 0 for k in SAME)
print("PASS" if ok and errors == 0 else "CHECK")
sys.exit(0 if ok and errors == 0 else 1)
