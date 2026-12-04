"""Differential test: DBA Ashtakavarga (dba_ashtakavarga.py) vs PyJHora's get_ashtaka_varga, random sign layouts.
Run from mcp/DBA with the interpreter that has PyJHora:  /workspaces/AI/.venv/bin/python test/diff_ashtakavarga.py [N]
`standard` must equal PyJHora with its six Moon / Venus flags off; `pvr_rao` must equal PyJHora's defaults.
Agreement shows two implementations of the same table; it does not show which variant the BPHS verses give."""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dasha"))
import dasha_engine as e
e._backend()
from jhora import const
from jhora.horoscope.chart import ashtakavarga as pj
import dba_context as c
import dba_ashtakavarga as av

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = random.Random(5)
FLAGS_OFF = dict(moon_benefic_9_from_moon=False, moon_malefic_9_from_mars=False, moon_benefic_2_from_jupiter=False,
                 moon_malefic_12_from_jupiter=False, venus_benefic_4_from_mars=False, venus_malefic_5_from_mars=False)
bad = {"standard": 0, "pvr_rao": 0}
for _ in range(N):
    lag = rng.randrange(12)
    signs = [rng.randrange(12) for _ in range(9)]
    cells = [[] for _ in range(12)]
    for i, s in enumerate(signs):
        cells[s].append(str(i))
    cells[lag].append(const._ascendant_symbol)
    chart = ["/".join(x) for x in cells]
    names = c.SEVEN + c.NODES
    cx = c.Context({n: {"lon": signs[i] * 30 + 10.0, "speed": 1.0} for i, n in enumerate(names)}, lag * 30 + 5.0)
    for variant, kw in (("standard", FLAGS_OFF), ("pvr_rao", {})):
        b, sav, _ = pj.get_ashtaka_varga(chart, **kw)
        mine = av.ashtakavarga(cx, variant)
        if [list(map(int, b[i])) for i in range(7)] != [mine["bav"][p] for p in c.SEVEN] or list(map(int, sav)) != mine["sav"]:
            bad[variant] += 1
print("layouts: %d; disagreements with PyJHora: standard %d, pvr_rao %d" % (N, bad["standard"], bad["pvr_rao"]))
print("PASS" if not any(bad.values()) else "CHECK")
sys.exit(1 if any(bad.values()) else 0)
