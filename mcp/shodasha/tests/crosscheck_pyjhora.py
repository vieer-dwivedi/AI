"""Optional cross-validation against PyJHora (an independent port of Jagannatha Hora). Run with a Python that has PyJHora:
   /path/to/venv/bin/python tests/crosscheck_pyjhora.py
Not part of the pytest suite (PyJHora is not a dependency)."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import varga_core as C
from jhora.horoscope.chart import charts

def ref_sign(lon, n, method=None):
    if method is None:
        method = 2 if n == 2 else 1   # D2: method 2 = traditional Parasara (Leo/Cancer); PyJHora's default 1 is a Parivritti scheme
    s = int(lon // 30); d = lon - 30 * s
    res = charts.divisional_positions_from_rasi_positions([('L', (s, d))], n, chart_method=method)
    return res[0][1][0]

if __name__ == "__main__":
    rnd = random.Random(42)
    lons = [rnd.uniform(0, 360) for _ in range(2000)]
    summary = {}
    for n in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 24, 27, 30, 40, 45, 60]:
        bad = []
        for lon in lons:
            try:
                r = ref_sign(lon, n)
            except Exception as e:
                bad = [("ERR", repr(e))]; break
            m = C.divide(lon, n).sign
            if r != m: bad.append((round(lon, 4), m, r))
        summary[n] = bad
        print(f"D{n:<3} mismatches: {len(bad):4d}", bad[:3])
