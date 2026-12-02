"""Optional cross-validation of Saptavargaja Bala against PyJHora (not a dependency). Run with a Python that has PyJHora."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jhora import utils, const
from jhora.panchanga import drik
from jhora.horoscope.chart import strength
from chart import ChartState, build_chart
import varga_engine as E, varga_tables as T, varga_core as C
from crosscheck_vimshopaka import CASES
const.d2_chart_method_default = const.D2_CHART_METHOD.TRADITIONA_PARASARA_WITH_Le_Cn_ONLY
const.scorpio_owner_for_dhasa_calculations = const.MARS_ID
const.aquarius_owner_for_dhasa_calculations = const.SATURN_ID
drik.set_ayanamsa_mode("LAHIRI")
if __name__ == "__main__":
    n = bad = 0; explained = 0
    for date, time, la, lo in CASES:
        y, m, d = map(int, date.split("-")); hh, mm = map(int, time.split(":"))
        jd = utils.julian_day_number(drik.Date(y, m, d), (hh, mm, 0)); place = drik.Place("X", la, lo, 5.5)
        th = strength._sapthavargaja_bala1(jd, place)
        ch = build_chart(ChartState(date=date, time=time, latitude=la, longitude=lo, utc_offset=5.5, true_positions=True))
        ours = E.saptavargaja(ch, moolatrikona_by_degree=False)["planets"]
        for i, p in enumerate(T.SEVEN):
            n += 1
            if abs(th[i] - ours[p]["virupas"]) > 0.01:
                # known convention difference: PyJHora scores the D1 moolatrikona SIGN as 45 regardless of degree
                sign = C.sign_of(ch.lon[p]); mt = T.MOOLATRIKONA[p]
                in_sign_not_in_range = sign == mt[0] and E.basic_dignity(p, sign, ch.lon[p] % 30) != "moolatrikona"
                if in_sign_not_in_range and abs((th[i] - ours[p]["virupas"]) - 15.0) < 0.01:
                    explained += 1
                else:
                    bad += 1; print("DIFF", date, p, "jhora", th[i], "ours", ours[p]["virupas"])
    print(f"comparisons: {n}  unexplained mismatches: {bad}  mismatches explained by degree-vs-sign moolatrikona: {explained}")
