"""Optional cross-validation of Pushkara, Chara Karakas, solar upagrahas and Gulika/Mandi against PyJHora (not a dependency).
Run with a Python that has PyJHora: /path/to/venv/bin/python tests/crosscheck_extras.py
Gulika/Mandi are compared for DAY births only: PyJHora's night-birth handling is simplified (it reuses the next sunrise hour for the span)."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jhora import const, utils
from jhora.panchanga import drik
from jhora.horoscope.chart import charts
import upagrahas as U, varga_engine as E, varga_tables as T
from chart import ChartState, build_chart

drik.set_ayanamsa_mode("LAHIRI")
rnd = random.Random(21)
PL = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu"]

def random_chart():
    lon = {p: rnd.uniform(0, 360) for p in PL}; lon["Lagna"] = rnd.uniform(0, 360)
    return build_chart(ChartState(manual_longitudes=lon))

def pp_of(ch):
    return [('L', (int(ch.lon["Lagna"] // 30), ch.lon["Lagna"] % 30))] + [(i, (int(ch.lon[p] // 30), ch.lon[p] % 30)) for i, p in enumerate(T.PLANETS)]

if __name__ == "__main__":
    # Pushkara navamsa and bhaga
    bad = 0
    for _ in range(400):
        ch = random_chart(); mine = E.pushkara_analysis(ch)
        pa, pb = charts.planets_in_pushkara_navamsa_bhaga(pp_of(ch))
        bad += {T.PLANETS[i] for i in pa} != {x["body"] for x in mine["bodies"] if x["in_pushkara_navamsa"] and x["body"] != "Lagna"}
        bad += {T.PLANETS[i] for i in pb} != {x["body"] for x in mine["bodies"] if x["in_pushkara_bhaga"] and x["body"] != "Lagna"}
    print("pushkara: 400 charts x 2 checks, mismatches:", bad)
    # Chara karakas, four schemes
    ABBR = dict(zip(const.chara_karaka_names, [a for a, _ in T.KARAKA_ROLES])); bad = n = 0
    for _ in range(600):
        ch = random_chart(); pp = pp_of(ch)
        for scheme, m in {"eight": 1, "seven": 2, "seven_pk_merged_mk": 3, "mixed": 4}.items():
            th = {T.PLANETS[pid]: [ABBR[x] for x in names] for pid, names in charts.chara_karakas(pp, m).items()}
            mine = {}
            for row in E.chara_karakas(ch, scheme)["karakas"]:
                if row["planet"]: mine.setdefault(row["planet"], []).append(row["role"])
            n += 1; bad += th != mine
    print(f"chara karakas: {n} comparisons, mismatches: {bad}")
    # solar upagrahas
    M = {"dhuma": "Dhuma", "vyatipaata": "Vyatipata", "parivesha": "Parivesha", "indrachaapa": "Indrachapa", "upaketu": "Upaketu"}; worst = 0
    for _ in range(500):
        sun = rnd.uniform(0, 360); mine = U.solar_upagrahas(sun)
        for name in const._solar_upagraha_list:
            th = drik.solar_upagraha_longitudes(sun, name); their = th[0] * 30 + (th[1][1] if isinstance(th[1], (list, tuple)) else th[1])
            worst = max(worst, abs((their - mine[M[name]] + 180) % 360 - 180) * 3600)
    print("solar upagrahas: 2500 comparisons, max diff (arcsec):", round(worst, 4))
    # Gulika / Mandi (day births)
    cases = [("1990-05-15", "10:30", 19.076, 72.8777), ("1990-05-16", "08:10", 19.076, 72.8777), ("1975-11-02", "13:15", 28.6139, 77.209),
             ("1984-03-21", "09:05", 13.0827, 80.2707), ("2001-08-09", "11:45", 19.076, 72.8777), ("1968-12-30", "12:00", 22.5726, 88.3639),
             ("2010-06-21", "07:30", 12.9716, 77.5946), ("1999-12-31", "15:59", 17.385, 78.4867), ("2005-01-12", "14:20", 19.076, 72.8777),
             ("1992-09-03", "10:05", 26.9124, 75.7873), ("1980-07-27", "16:10", 13.0827, 80.2707), ("1996-02-14", "07:15", 28.6139, 77.209)]
    wg = wm = 0.0
    for date, time, la, lo in cases:
        y, m, d = map(int, date.split("-")); hh, mm = map(int, time.split(":"))
        ch = build_chart(ChartState(date=date, time=time, latitude=la, longitude=lo, utc_offset=5.5)); mine = U.gulika_mandi(ch)
        place = drik.Place("X", la, lo, 5.5); dob = drik.Date(y, m, d); tob = (hh, mm, 0)
        conv = lambda t: t[0] * 30 + (t[1][1] if isinstance(t[1], (list, tuple)) else t[1])
        g = conv(drik.upagraha_longitude(dob, tob, place, 6, upagraha_part="Begin")); md = conv(drik.upagraha_longitude(dob, tob, place, 6, upagraha_part="Middle"))
        wg = max(wg, abs((g - mine["Gulika"]["longitude"] + 180) % 360 - 180)); wm = max(wm, abs((md - mine["Mandi"]["longitude"] + 180) % 360 - 180))
    print(f"gulika/mandi: {len(cases)} day births, max diff Gulika {wg:.4f} deg, Mandi {wm:.4f} deg")
