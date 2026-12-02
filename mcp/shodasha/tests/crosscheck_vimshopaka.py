"""Optional cross-validation of Vimshopaka scores against PyJHora (not a dependency). Run with a Python that has PyJHora:
   /path/to/venv/bin/python tests/crosscheck_vimshopaka.py
Aligns PyJHora with classical conventions: traditional Parasara D2 (Leo/Cancer), Mars/Saturn as Scorpio/Aquarius lords, no debilitation floor,
exaltation scored by sign-lord relation (JHora convention)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jhora import utils, const
from jhora.panchanga import drik
from jhora.horoscope.chart import charts
from chart import ChartState, build_chart
import varga_engine as E, varga_tables as T

const.d2_chart_method_default = const.D2_CHART_METHOD.TRADITIONA_PARASARA_WITH_Le_Cn_ONLY
const.scorpio_owner_for_dhasa_calculations = const.MARS_ID
const.aquarius_owner_for_dhasa_calculations = const.SATURN_ID
drik.set_ayanamsa_mode("LAHIRI")

CASES = [("1990-05-15", "10:30", 19.076, 72.8777), ("1975-11-02", "23:15", 28.6139, 77.209), ("1984-03-21", "04:05", 13.0827, 80.2707),
         ("2001-08-09", "16:45", 19.076, 72.8777), ("1968-12-30", "12:00", 22.5726, 88.3639), ("1955-02-24", "19:15", 37.7749, -122.4194 + 0),
         ("2010-06-21", "06:30", 12.9716, 77.5946), ("1999-12-31", "23:59", 17.385, 78.4867)]

if __name__ == "__main__":
    bad = 0; n = 0; mx = 0.0
    for date, time, la, lo in CASES:
        y, m, d = map(int, date.split("-")); hh, mm = map(int, time.split(":"))
        off = 5.5
        jd = utils.julian_day_number(drik.Date(y, m, d), (hh, mm, 0)); place = drik.Place("X", la, lo, off)
        ch = build_chart(ChartState(date=date, time=time, latitude=la, longitude=lo, utc_offset=off, true_positions=True))
        for scheme, fn in [("shadvarga", charts.vimsopaka_shadvarga_of_planets), ("saptavarga", charts.vimsopaka_sapthavarga_of_planets),
                           ("dashavarga", charts.vimsopaka_dhasavarga_of_planets), ("shodashavarga", charts.vimsopaka_shodhasavarga_of_planets)]:
            th = fn(jd, place)
            v = E.vimshopaka(ch, scheme, debilitation_lowest=False, exalted_as_own=False, detail=False)
            for i, p in enumerate(T.SEVEN):
                n += 1
                diff = abs(th[i][2] - v["planets"][p]["score"]); mx = max(mx, diff)
                if diff > 0.011 or th[i][0] != v["planets"][p]["good_vargas"]:
                    bad += 1; print("DIFF", date, scheme, p, "jhora", round(th[i][2], 3), th[i][0], "ours", v["planets"][p]["score"], v["planets"][p]["good_vargas"])
    print(f"comparisons: {n}  mismatches: {bad}  max |score diff|: {mx:.4f}")
