import random, sys
sys.path.insert(0, '/workspaces/AI/mcp/upapada')
import up_core as c, up_dasa as D
from jhora import const
from jhora.horoscope.dhasa.raasi import chara
from jhora.horoscope.chart import house

random.seed(3)
seq_bad = ant_bad = dur_bad = dur_n = 0
colord_n = colord_bad = 0
bad_examples = []
for it in range(1500):
    lagna = random.randrange(12)
    pl = {p: (random.randrange(12), random.uniform(0, 30)) for p in c.PLANETS[:8]}
    ch = c.chart_from_signs(lagna, pl)
    pp = [['L', (lagna, random.uniform(0, 30))]] + [[i, (ch.sign_of(p), ch.planets[p].deg)] for i, p in enumerate(c.PLANETS)]
    if chara._dhasa_progression_knrao_method(pp) != D.chara_sequence(lagna):
        seq_bad += 1
    for s in range(12):
        if chara._antardhasa_order_knrao(s) != D.antardasha_order(s):
            ant_bad += 1
        mine = D.sign_years(ch, s, "stronger_colord", None, True)
        theirs = chara._dhasa_duration_knrao_method(pp, s)
        if s in (7, 10):
            colord_n += 1
            pj_lord = house.house_owner_from_planet_positions(pp, s)
            my_lord = mine["lord"]
            if c.PLANETS[pj_lord] != my_lord:
                colord_bad += 1
                if len(bad_examples) < 6:
                    bad_examples.append((lagna, s, my_lord, c.PLANETS[pj_lord], {p: (c.SIGNS_EN[v.sign], round(v.deg, 1)) for p, v in ch.planets.items()}))
        if mine["lord"] in ("Rahu", "Ketu"):
            continue
        dur_n += 1
        if mine["years"] != theirs:
            dur_bad += 1
            if dur_bad < 4:
                print("DUR MISMATCH", lagna, s, mine["years"], theirs, mine["note"])
print("sequence mismatches", seq_bad, "antardasha mismatches", ant_bad)
print("durations compared", dur_n, "mismatches", dur_bad)
print("co-lord decisions compared", colord_n, "disagreements", colord_bad, f"({100*colord_bad/colord_n:.1f}%)")
for e in bad_examples:
    print(e)
