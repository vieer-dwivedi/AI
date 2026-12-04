"""Optional cross-validation of named variants and extended vargas against PyJHora (not a dependency).
Run with a Python that has PyJHora: /path/to/venv/bin/python tests/crosscheck_variants.py"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import varga_core as C
from jhora.horoscope.chart import charts

def ref(lon, n, method):
    s = int(lon // 30); d = lon - 30 * s
    return charts.divisional_positions_from_rasi_positions([('L', (s, d))], n, chart_method=method)[0][1][0]

# (my varga, my method, PyJHora chart_method)
CASES = [
    (2, "parashara", 2), (2, "even_reversed", 1), (2, "cyclic", 4), (2, "somanatha", 6),
    (3, "jagannatha", 4), (3, "cyclic", 2), (3, "somanatha", 3),
    (7, "parashara", 1), (7, "even_backward", 2), (7, "even_backward_end_7th", 3), (7, "cyclic", 4), (7, "even_reversed", 5), (7, "somanatha", 6),
    (10, "parashara", 1), (10, "even_backward", 2), (10, "even_reverse_9th", 3), (10, "cyclic", 4), (10, "even_reversed", 5), (10, "somanatha", 6),
    (11, "parashara", 1), (11, "raman", 2), (11, "cyclic", 3), (11, "even_reversed", 4), (11, "somanatha", 5),
    (12, "parashara", 1), (12, "even_backward", 2), (12, "cyclic", 3), (12, "even_reversed", 4), (12, "somanatha", 5),
    (9, "parashara", 1), (9, "even_reversed", 2), (9, "krishna_mishra", 4), (9, "cyclic", 5), (9, "somanatha", 6),
    (30, "parashara", 1), (30, "cyclic", 2), (30, "from_sign", 3), (30, "even_reversed", 4), (30, "somanatha", 5),
    (60, "parashara", 1), (60, "from_aries", 2), (60, "somanatha", 3), (60, "even_backward", 4),
    (81, "parashara", 1), (81, "even_reversed", 2), (81, "somanatha", 3),
    (108, "parashara", 1), (108, "cyclic", 2), (108, "even_reversed", 3), (108, "somanatha", 4),
    (144, "parashara", 1), (144, "cyclic", 2), (144, "even_reversed", 3), (144, "somanatha", 4),
    (150, "parashara", 1), (150, "cyclic", 4),
]
if __name__ == "__main__":
    rnd = random.Random(2024); lons = [rnd.uniform(0, 360) for _ in range(3000)]
    total = 0
    for n, m, jm in CASES:
        bad = []
        for l in lons:
            r = ref(l, n, jm); mine = C.divide(l, n, m).sign
            if r != mine: bad.append((round(l, 4), mine, r))
        total += len(bad)
        print(f"D{n:<4}{m:22s} (PyJHora method {jm}) mismatches: {len(bad):4d}", bad[:2] if bad else "")
    # generic Parivritti schemes for every division
    gen = {"cyclic": getattr(charts, "__parivritti_cyclic"), "even_reversed": getattr(charts, "__parivritti_even_reverse"),
           "somanatha": getattr(charts, "__parivritti_alternate")}
    gtotal = 0; pairs = 0
    for n in sorted(k for k in C.SUPPORTED if k != 1):
        for m, fn in gen.items():
            pairs += 1
            bad = sum(1 for l in lons[:1500] if fn([('L', (int(l // 30), l - 30 * int(l // 30)))], dvf=n)[0][1][0] != C.divide(l, n, m).sign)
            gtotal += bad
            if bad: print("GENERIC MISMATCH", n, m, bad)
    print("generic Parivritti pairs:", pairs, "mismatches:", gtotal)
    print("TOTAL mismatches (named variants):", total, "over", len(CASES), "variant/division pairs")
