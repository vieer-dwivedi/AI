"""Independent cross-check against PyJHora (needs the project venv that has it):

    /workspaces/AI/.venv/bin/python mcp/ashtakavarga/test/crosscheck_pyjhora.py

Checks (exit code 1 on any mismatch):
  1. 300 random charts x 2 Moon variants: BAV, SAV, Trikona, Ekadhipatya (lagna+nodes as occupants, as PyJHora does) and Sodhya Pinda.
  2. Sidereal longitudes, ascendant and the divisional charts D3..D60 for 8 births (D2 is excluded: PyJHora's default D2 is a different
     method; boundary cases within 0.005 deg are tolerated, they come from sub-arcsecond ephemeris/time rounding).
Not compared: Vimshottari dates (PyJHora's default dasha year follows true solar returns, ours is a fixed 365.25-day year; Moon longitudes agree to <1 arcsec).
"""

import io
import random
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with redirect_stdout(io.StringIO()):
    from jhora import utils
    from jhora.horoscope.chart import ashtakavarga as J
    from jhora.horoscope.chart import charts
    drik = utils.hora_engine_proxy
    drik.set_ayanamsa_mode("LAHIRI")

import av_astro as A  # noqa: E402
import av_core as C  # noqa: E402
import av_data as D  # noqa: E402
from state import ChartState  # noqa: E402

fails = 0


def part1():
    global fails
    rng = random.Random(7)
    for _ in range(300):
        ch = {p: rng.randrange(12) for p in D.SOURCES}
        ch["Rahu"] = rng.randrange(12)
        ch["Ketu"] = (ch["Rahu"] + 6) % 12
        c1d = [""] * 12
        for p in D.PLANETS:
            c1d[ch[p]] += ("/" if c1d[ch[p]] else "") + str(D.PLANETS.index(p))
        for nm, idx in (("L", ch["Lagna"]), ("7", ch["Rahu"]), ("8", ch["Ketu"])):
            c1d[idx] += ("/" if c1d[idx] else "") + nm
        for mt in ("standard", "pvr"):
            pv = mt == "pvr"
            flags = dict(moon_benefic_9_from_moon=pv, moon_malefic_9_from_mars=pv, moon_benefic_2_from_jupiter=pv, moon_malefic_12_from_jupiter=pv)
            bavj, savj, _ = J.get_ashtaka_varga(c1d, **flags)
            r = C.full_report(ch, C.AVOptions(moon_table=mt, lagna_occupies=True, nodes_occupy=True))
            bavj = [list(map(int, x)) for x in bavj]
            raw = [list(x) for x in bavj]  # PyJHora's _trikona_sodhana mutates its argument, so pass copies
            tj = J._trikona_sodhana([list(x) for x in bavj])
            ej = J._ekadhipatya_sodhana([list(x) for x in tj], c1d)
            _, _, sp = J.sodhaya_pindas([list(x) for x in raw], c1d, rasimana_option=2)
            ok = (all(raw[i] == r["bav"][p] for i, p in enumerate(D.PLANETS)) and list(map(int, savj)) == r["sav"]
                  and all(list(map(int, tj[i])) == r["shodhana"]["trikona"][p] for i, p in enumerate(D.PLANETS))
                  and all(list(map(int, ej[i])) == r["shodhana"]["ekadhipatya"][p] for i, p in enumerate(D.PLANETS))
                  and [int(x) for x in sp] == [r["pinda"][p]["sodhya_pinda"] for p in D.PLANETS])
            if not ok:
                fails += 1
                print("MISMATCH part1", mt, ch)
    print("part 1 (ashtakavarga maths, 600 comparisons): mismatches so far", fails)


def part2():
    global fails
    rng = random.Random(3)
    cases = [((1990, 5, 15), (10, 30, 0), 19.07, 72.87, 5.5), ((1975, 12, 3), (4, 15, 0), 28.61, 77.2, 5.5),
             ((2001, 8, 21), (22, 45, 0), 13.08, 80.27, 5.5), ((1960, 2, 29), (13, 5, 0), 51.5, -0.12, 0.0)]
    for _ in range(4):
        cases.append(((rng.randint(1950, 2010), rng.randint(1, 12), rng.randint(1, 28)), (rng.randint(0, 23), rng.randint(0, 59), 0),
                      rng.uniform(8, 30), rng.uniform(70, 88), 5.5))
    names = {0: "Sun", 1: "Moon", 2: "Mars", 3: "Mercury", 4: "Jupiter", 5: "Venus", 6: "Saturn", "L": "Lagna"}
    n_cmp = soft = 0
    for dob, tob, lat, lon, tz in cases:
        st = ChartState(date_of_birth="%04d-%02d-%02d" % dob, time_of_birth="%02d:%02d" % tob[:2], latitude=lat, longitude=lon,
                        timezone_offset_hours=tz)
        nat = A.natal(st)
        jd = utils.julian_day_number(dob, tob)
        place = drik.Place("x", lat, lon, tz)
        for n in A.SUPPORTED_VARGAS:
            if n == 2:
                continue
            with redirect_stdout(io.StringIO()):
                res = charts.divisional_chart(jd, place, divisional_chart_factor=n)
            for k, (sg, deg) in res:
                if k not in names:
                    continue
                nm = names[k]
                mine_lon = nat["longitudes"][nm]
                if n == 1 and abs(sg * 30 + deg - mine_lon) > 0.02:
                    fails += 1
                    print("LONGITUDE mismatch", nm, dob, sg * 30 + deg, mine_lon)
                n_cmp += 1
                if A.varga_sign(mine_lon, n) != sg:
                    part = (mine_lon % 30) / (30 / n)
                    near = min(part - int(part), int(part) + 1 - part) * (30 / n)
                    if near < 0.005:
                        soft += 1
                    else:
                        fails += 1
                        print("VARGA mismatch", f"D{n}", nm, dob, "mine", A.varga_sign(mine_lon, n), "pyjhora", sg)
    print(f"part 2 (positions + vargas, {n_cmp} comparisons): boundary-tolerated {soft}")


part1()
part2()
print("RESULT:", "ALL MATCH" if not fails else f"{fails} MISMATCHES")
sys.exit(1 if fails else 0)
