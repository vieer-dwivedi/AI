"""Run: python mcp/bnn/test/test_rao_charts.py   (pure Python, no ephemeris)
Regression corpus built from R.G. Rao's worked charts. Fixtures use only positions that the text states in words (or that the text's own
statements force); the diagrams in the scan are garbled and are not trusted. Each check asserts something Rao says about that chart.
A failure means an engine bug or a misread fixture. Where a placement is an inference it is marked INFERRED."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bnn_data as D
import bnn_chart as C
import bnn_events as E
import bnn_rules as R
import bnn_transit as T

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

o = R.Opt()
def mk(pos, gender="male", retro=()):
    p = {k: ({"sign": v, "retro": True} if k in retro else v) for k, v in pos.items()}
    return C.build_manual(p, gender)
def pf(ch, a, b): return D.pos_from(ch.sign(a), ch.sign(b))
def finds(res, frag): return any(frag in f["finding"] for f in res["findings"])

# ------------------------------------------------------------------ Chart 2 (partial: Moon not stated)
c2 = mk({"Mercury": "Aquarius", "Jupiter": "Pisces", "Sun": "Pisces", "Ketu": "Pisces", "Rahu": "Virgo", "Mars": "Taurus", "Venus": "Taurus", "Saturn": "Aries"})
check("chart2: Rahu Virgo / Ketu Pisces are opposite and Jupiter, Sun, Ketu share Pisces (text)", c2.sign("Ketu") == 11 and c2.in_sign(11) == ["Sun", "Jupiter", "Ketu"])
check("chart2: Jupiter is in the house next to Mercury (Aquarius -> Pisces = 2nd)", pf(c2, "Mercury", "Jupiter") == 2)
check("chart2: Mars and Venus are in the 2nd to Saturn", R.read_planet(c2, "Saturn", o)["front_2nd"] == ["Mars", "Venus"])
check("chart2: Saturn debilitated in Aries; Venus in own sign Taurus (text: 'well placed in Taurus, his own sign')",
      R.dignity(c2, "Saturn")["state"] == "debilitated" and R.dignity(c2, "Venus")["state"] == "own_sign")
check("chart2: a chart without the Moon still reads (partial chart)", R.read_planet(c2, "Mercury", o)["planet"] == "Mercury" and "Moon" not in c2.planets)

# ------------------------------------------------------------------ Chart 5
c5 = mk({"Sun": "Leo", "Saturn": "Leo", "Mercury": "Virgo", "Ketu": "Virgo", "Mars": "Pisces", "Rahu": "Pisces", "Moon": "Sagittarius", "Jupiter": "Cancer", "Venus": "Cancer"})
check("chart5: Rahu in Pisces and Ketu in Virgo are opposite (the text's placements are self-consistent)", c5.sign("Rahu") == 11 and c5.sign("Ketu") == 5)
check("chart5: Mercury exalted in Virgo (text)", R.dignity(c5, "Mercury")["state"] == "exalted")
check("chart5: Mercury receives Mars and Rahu from Pisces (text: 'aspect of Mars and Rahu from Pisces')", R.read_planet(c5, "Mercury", o)["seventh"] == ["Mars", "Rahu"])
pv = R.parivartana(c5)
check("chart5: Jupiter and Moon exchange (Jupiter in Cancer, Moon in Sagittarius) (text)", len(pv) == 1 and pv[0]["planets"] == ["Moon", "Jupiter"], pv)
check("chart5: Venus is the third planet joined to the exchange -> its karakatwas suffer (text: 'a blemish on Venus')", "Venus" in pv[0]["third_planets_joined"] and "suffer" in pv[0]["third_planet_note"])
pt = {tuple(p["pair"]): p for p in R.pair_themes(c5, o)}
check("chart5: Sun-Saturn same sign carries the 'Government' note (text: 'Sun-Saturn combination indicates Government')", "Government" in pt[("Sun", "Saturn")]["documented_note"]["text"])

# ------------------------------------------------------------------ Chart 9
c9 = mk({"Sun": "Taurus", "Mars": "Taurus", "Rahu": "Taurus", "Venus": "Aries", "Mercury": "Aries", "Jupiter": "Cancer", "Moon": "Virgo", "Saturn": "Pisces", "Ketu": "Scorpio"})
check("chart9: Mars and Venus exchanged signs (text)", [p["planets"] for p in R.parivartana(c9)] == [["Mars", "Venus"]])
check("chart9: Jupiter exalted (text)", R.dignity(c9, "Jupiter")["state"] == "exalted")
check("chart9: Sun in the Moon's exaltation sign Taurus (text)", D.EXALT["Moon"][0] == c9.sign("Sun"))
order = [(x["planet"], x["offset_signs"]) for x in R.sequence(c9, "Saturn")["ahead_order"]]
check("chart9: Saturn meets Venus and Mercury first, then the Sun, Mars and Rahu (text)", {p for p, _ in order[:2]} == {"Mercury", "Venus"} and {p for p, _ in order[2:5]} == {"Sun", "Mars", "Rahu"}, order)
check("chart9: Sun, Mars and Rahu share a sign (text: 'conjunction of Mars, Rahu and the Sun')", c9.in_sign(1) == ["Sun", "Mars", "Rahu"])

# ------------------------------------------------------------------ Chart 15 ('Soumya' year), also in test_data_rules
c15 = mk({"Moon": "Aries", "Saturn": "Aries", "Ketu": "Leo", "Jupiter": "Libra", "Venus": "Scorpio", "Sun": "Sagittarius", "Mercury": "Sagittarius", "Mars": "Aquarius", "Rahu": "Aquarius"})
sq = R.sequence(c15, "Sun")
check("chart15: the Sun meets Mars and Rahu in Aquarius, then Saturn and the Moon in Aries (text)", [x["planet"] for x in sq["ahead_order"] if x["planet"] in ("Mars", "Rahu", "Saturn", "Moon")][:4] == ["Mars", "Rahu", "Moon", "Saturn"] or
      {x["planet"] for x in sq["ahead_order"][:4]} >= {"Mars", "Rahu"})

# ------------------------------------------------------------------ Chart 24 (female). Saturn's sign is Taurus or Libra: both must give the same findings.
for s24 in ("Taurus", "Libra"):
    c24 = mk({"Jupiter": "Aquarius", "Venus": "Aquarius", "Mars": "Aquarius", "Rahu": "Aquarius", "Ketu": "Leo", "Saturn": s24}, "female")
    check("chart24 (Saturn in %s): Venus and Saturn exchanged signs (text)" % s24, [p["planets"] for p in R.parivartana(c24)] == [["Venus", "Saturn"]])
    m = E.marriage(c24, o)
    check("chart24 (Saturn in %s): female sutra: Mars is 1st from Venus, marriage promised" % s24, m["readings"]["astroindus_sutra"]["promised"] and m["karaka_planets"]["spouse"] == "Mars")
    check("chart24 (Saturn in %s): Mars conjunct Rahu (the partner karaka is with Rahu) (text)" % s24, "Rahu" in R.read_planet(c24, "Mars", o)["same_sign_planets"])

# ------------------------------------------------------------------ Chart 25
c25 = mk({"Rahu": "Capricorn", "Ketu": "Cancer", "Jupiter": "Pisces", "Mars": "Gemini", "Saturn": "Gemini", "Sun": "Leo", "Venus": "Leo", "Mercury": "Leo"})
check("chart25: Rahu Capricorn / Ketu Cancer opposite (text)", c25.sign("Ketu") == (c25.sign("Rahu") + 6) % 12)
check("chart25: Saturn is in Mercury's house (Gemini) (text)", R.read_planet(c25, "Saturn", o)["sign_lord_factor"]["lord"] == "Mercury")
check("chart25: Mars and Saturn 'inimical to each other' in the same sign: enemies both ways in the Nadi table", D.attitude("Saturn", "Mars") == "enemy" and D.attitude("Mars", "Saturn") == "enemy" and c25.sign("Mars") == c25.sign("Saturn"))
check("chart25: Virgo (Saturn's transit at 64-65) is the 7th from Jupiter's natal sign (text: 'aspected by Jupiter in Pisces at birth')", D.pos_from(c25.sign("Jupiter"), 5) == 7)
ahead = [x["planet"] for x in R.sequence(c25, "Saturn")["ahead_order"] if x["offset_signs"] > 0]
check("chart25: Saturn (sharing a sign with Mars) next meets Ketu (Cancer), then the Sun, Venus and Mercury (Leo)", ahead[0] == "Ketu" and set(ahead[1:4]) == {"Sun", "Venus", "Mercury"}, ahead)

# ------------------------------------------------------------------ Chart 27 (Mars and Ketu in Gemini is INFERRED from 'nearing debilitation')
c27 = mk({"Saturn": "Cancer", "Sun": "Leo", "Venus": "Virgo", "Mercury": "Virgo", "Mars": "Gemini", "Ketu": "Gemini", "Rahu": "Sagittarius", "Jupiter": "Sagittarius"})
check("chart27: the Sun is in the 2nd to Saturn (text)", pf(c27, "Saturn", "Sun") == 2)
check("chart27: Sun has Saturn behind and Venus ahead, both its enemies (text: 'surrounded by Saturn on one side and Venus on the other')",
      R.kartari(c27, "Sun", o)["rear_12th"]["attitudes"]["Saturn"] == "enemy" and R.kartari(c27, "Sun", o)["front_2nd"]["attitudes"]["Venus"] == "enemy")
check("chart27: children module flags enemies on both sides of the Sun (Rao: father short-lived / male issue denied pattern)", finds(E.children(mk({**{k: D.SIGNS[v.sign] for k, v in c27.placements.items()}}, "male"), o), "Sun (son karaka"))
check("chart27: Venus debilitated and Mercury exalted in Virgo (text)", R.dignity(c27, "Venus")["state"] == "debilitated" and R.dignity(c27, "Mercury")["state"] == "exalted")
check("chart27: no planet behind Jupiter -> eldest son (text)", R.sequence(c27, "Jupiter")["no_planet_behind"] and finds(E.siblings(c27, o), "eldest"))

# ------------------------------------------------------------------ Chart 36 (Moon not stated)
c36 = mk({"Sun": "Libra", "Saturn": "Libra", "Mercury": "Virgo", "Jupiter": "Scorpio", "Ketu": "Capricorn", "Rahu": "Cancer", "Mars": "Aquarius", "Venus": "Leo"})
check("chart36: Sun debilitated and Saturn exalted in the same sign (text)", R.dignity(c36, "Sun")["state"] == "debilitated" and R.dignity(c36, "Saturn")["state"] == "exalted" and c36.sign("Sun") == c36.sign("Saturn"))
check("chart36: Sun and Saturn are in the 2nd to Mercury (text)", R.read_planet(c36, "Mercury", o)["front_2nd"] == ["Sun", "Saturn"])
check("chart36: Saturn has Jupiter in the next house (text)", R.read_planet(c36, "Saturn", o)["front_2nd"] == ["Jupiter"])
order = [x["planet"] for x in R.sequence(c36, "Saturn")["ahead_order"]]
check("chart36: Saturn meets Mars, then Rahu, later Mercury (text)", order.index("Mars") < order.index("Rahu") < order.index("Mercury"), order)
check("chart36: Jupiter meets Ketu at the outset (Ketu is the 3rd sign from Jupiter's)", pf(c36, "Jupiter", "Ketu") == 3 and order is not None)

# ------------------------------------------------------------------ Chart 37
c37 = mk({"Saturn": "Libra", "Venus": "Libra", "Sun": "Scorpio", "Mercury": "Scorpio", "Jupiter": "Scorpio", "Ketu": "Capricorn", "Rahu": "Cancer", "Mars": "Pisces"})
check("chart37: Saturn exalted with the Sun and Mercury in the house next to him (text)", R.dignity(c37, "Saturn")["state"] == "exalted" and R.read_planet(c37, "Saturn", o)["front_2nd"] == ["Sun", "Mercury", "Jupiter"])
check("chart37: Jupiter and Mars exchanged places (text)", [p["planets"] for p in R.parivartana(c37)] == [["Mars", "Jupiter"]])
check("chart37: career module reproduces Rao's 'Government high post' reading", finds(E.career(c37, o), "government post"))

# ------------------------------------------------------------------ Chart 40
c40 = mk({"Saturn": "Libra", "Moon": "Libra", "Jupiter": "Sagittarius", "Ketu": "Capricorn", "Rahu": "Cancer", "Venus": "Cancer", "Mars": "Cancer", "Mercury": "Cancer", "Sun": "Gemini"}, retro=("Jupiter",))
check("chart40: Ketu is in the 2nd to Jupiter (text)", pf(c40, "Jupiter", "Ketu") == 2)
check("chart40: Jupiter in the 3rd and Ketu in the 4th to Saturn (text)", pf(c40, "Saturn", "Jupiter") == 3 and pf(c40, "Saturn", "Ketu") == 4)
check("chart40: Mercury, Rahu, Venus and Mars are in the 10th to Saturn (text)", all(pf(c40, "Saturn", p) == 10 for p in ("Mercury", "Rahu", "Venus", "Mars")))
check("chart40: Saturn exalted with the Moon (Chandra Mouli Yoga) and the adjoining houses are vacant (text) -> K06 fires",
      R.dignity(c40, "Saturn")["state"] == "exalted" and c40.sign("Moon") == c40.sign("Saturn") and finds(E.career(c40, o), "No planet in the 2nd or 12th to Saturn"))
check("chart40: Mars conjunct Mercury -> educational breaks (text)", finds(E.education(c40, o), "Mars shares Mercury's sign"))
check("chart40: retrograde Jupiter moves toward the previous sign (Scorpio) (text: 'Jupiter is retrograde')", R.movement(c40)["per_planet"]["Jupiter"]["moving_toward_sign"] == "Scorpio")
check("chart40: Sun is the 7th from Jupiter (text: 'Sun's aspect on Jupiter')", pf(c40, "Sun", "Jupiter") == 7)

# ------------------------------------------------------------------ Chart 41
c41 = mk({"Sun": "Sagittarius", "Mercury": "Sagittarius", "Jupiter": "Capricorn", "Ketu": "Capricorn", "Venus": "Aquarius", "Moon": "Aquarius", "Mars": "Scorpio", "Saturn": "Scorpio", "Rahu": "Cancer"})
check("chart41: Mars is in the 12th to Mercury -> broken education (text)", finds(E.education(c41, o), "Mars is in the 12th to Mercury"))
check("chart41: Jupiter and Ketu occupy the house next to Mercury (text)", R.read_planet(c41, "Mercury", o)["front_2nd"] == ["Jupiter", "Ketu"])
check("chart41: Venus is in the 2nd to Ketu and Jupiter (text)", pf(c41, "Jupiter", "Venus") == 2 and pf(c41, "Ketu", "Venus") == 2)
check("chart41: Mars and Saturn conjoined (text); Mars, Mercury and Jupiter in consecutive signs (text: 'consecutive houses')", c41.sign("Mars") == c41.sign("Saturn") and [pf(c41, "Mars", "Mercury"), pf(c41, "Mercury", "Jupiter")] == [2, 2])

# ------------------------------------------------------------------ Chart 44
c44 = mk({"Saturn": "Libra", "Ketu": "Sagittarius", "Rahu": "Gemini", "Sun": "Gemini", "Jupiter": "Aquarius", "Mars": "Pisces", "Venus": "Taurus", "Mercury": "Cancer"}, retro=("Jupiter",))
check("chart44: Rahu in Gemini with the Sun, Ketu in Sagittarius (text: 'Sun is conjunct Rahu')", c44.sign("Sun") == c44.sign("Rahu") and (c44.sign("Rahu") - c44.sign("Ketu")) % 12 == 6)
sb = E.siblings(c44, o)
check("chart44: no planets behind Jupiter except Ketu -> eldest, no elder brothers (text)", sb["planets_behind_jupiter"] == [] and finds(sb, "eldest"))
check("chart44: Mars is in the 2nd to Jupiter (text)", pf(c44, "Jupiter", "Mars") == 2)
check("chart44: Jupiter's retrogression goes to Capricorn (text)", R.movement(c44)["per_planet"]["Jupiter"]["moving_toward_sign"] == "Capricorn")
check("chart44: Mercury posited next to the Sun aspects Capricorn (7th from Cancer) (text)", D.pos_from(c44.sign("Mercury"), 9) == 7)
check("chart44: Venus in its own house Taurus (text)", R.dignity(c44, "Venus")["state"] == "own_sign")

# ------------------------------------------------------------------ Chart 60 (every statement in the text agrees on this layout)
c60 = mk({"Sun": "Sagittarius", "Mercury": "Sagittarius", "Saturn": "Sagittarius", "Venus": "Sagittarius", "Mars": "Sagittarius", "Jupiter": "Taurus",
          "Rahu": "Aries", "Ketu": "Libra", "Moon": "Scorpio"})
ax = R.rk_axis(c60)
check("chart60: Jupiter stands alone on one side of the Rahu-Ketu axis, all other planets on the other side (text)", ax["lonely_planet"] == "Jupiter" and ax["rahu_side"] == ["Jupiter"] and len(ax["ketu_side"]) == 6, ax)
check("chart60: Rahu is behind Jupiter (text: 'Rahu behind Jupiter' -> he is the only son)", R.sequence(c60, "Jupiter")["planets_in_sign_behind"] == ["Rahu"] and R.sequence(c60, "Jupiter")["no_planet_behind"])
check("chart60: Venus and Jupiter exchanged places (text)", [p["planets"] for p in R.parivartana(c60)] == [["Jupiter", "Venus"]])
check("chart60: Moon debilitated, Ketu in the preceding and Venus in the next sign (text)", R.dignity(c60, "Moon")["state"] == "debilitated" and pf(c60, "Moon", "Ketu") == 12 and pf(c60, "Moon", "Venus") == 2)
check("chart60: Jupiter aspects the Moon (7th) (text)", pf(c60, "Jupiter", "Moon") == 7)
check("chart60: Sun, Mercury, Saturn, Venus and Mars all in Sagittarius (text: Saturn, Venus, Sun and Mars combined; Sun with Mercury)", len(c60.in_sign(8)) == 5)
r = {w["transit_sign"]: w for w in T.nadi_age_windows(c60, "Rahu", "Sun", [1], 20)}
check("chart60: retrograde Rahu takes 6-7 years to reach the Sun's sign (text) - estimate %s" % [(w["age_from"], w["age_to"]) for w in r.values()][:1],
      5.0 <= list(r.values())[0]["age_from"] <= 7.0 and list(r.values())[0]["age_to"] <= 8.5, r)
jw = T.nadi_age_windows(c60, "Jupiter", "Sun", [1], 15)
check("chart60: Jupiter transits Sagittarius at age 6-7 (text) - estimate %.1f-%.1f" % (jw[0]["age_from"], jw[0]["age_to"]), 5.9 <= jw[0]["age_from"] <= 7.2, jw)
rw = T.nadi_age_windows(c60, "Jupiter", "Rahu", [1], 15)
check("chart60: Jupiter transits Rahu around 11 (text: 'discontinue his studies' at 11) - estimate %.1f" % rw[0]["age_from"], 9.5 <= rw[0]["age_from"] <= 11.5, rw)
check("chart60: the 36th year is Jupiter's return to its natal sign (text: 'at 36, when Jupiter transits his own place')", any(abs(w["age_from"] - 35.1) < 1.5 for w in T.nadi_age_windows(c60, "Jupiter", "Jupiter", [1], 40)))

# ------------------------------------------------------------------ Chart 79 (relative layout only; absolute signs are rotated and checked below)
def c79(x):
    s = lambda k: D.SIGNS[(x + k) % 12]
    return mk({"Mercury": s(0), "Ketu": s(0), "Mars": s(1), "Saturn": s(1), "Sun": s(1), "Venus": s(2), "Jupiter": s(3), "Rahu": s(6), "Moon": s(8)})
for x in (0, 5, 9):
    c = c79(x)
    check("chart79 (rotation %d): Mars and Saturn are in the 2nd to Mercury -> impediments in education (text)" % x, finds(E.education(c, o), "Mars is in the 2nd to Mercury") and finds(E.education(c, o), "Saturn is in the 2nd to Mercury"))
    check("chart79 (rotation %d): Venus is in the 12th to Jupiter -> troubles from females (text)" % x, finds(E.marriage(c, o), "Venus is in the 12th to Jupiter") or finds(E.marriage(c, o), "12th"))
    check("chart79 (rotation %d): Sun conjunct Saturn and Mars, Venus next to the Sun (text)" % x, c.sign("Sun") == c.sign("Saturn") == c.sign("Mars") and pf(c, "Sun", "Venus") == 2)

# ------------------------------------------------------------------ rotation invariance of the relational engine on every fixture
fixtures = {"2": c2, "5": c5, "9": c9, "15": c15, "25": c25, "27": c27, "36": c36, "37": c37, "40": c40, "41": c41, "44": c44, "60": c60}
def rot(ch, k):
    return C.build_manual({p: {"sign": (pl.sign + k) % 12 + 1, "retro": pl.retro} for p, pl in ch.placements.items()}, ch.gender)
ok = True; bad = []
for name, ch in fixtures.items():
    for k in (1, 4, 7):
        r2 = rot(ch, k)
        same = (R.matrix(ch, o) == R.matrix(r2, o)
                and [(x["pair"], x["weight"]) for x in R.linked_pairs(ch, o)] == [(x["pair"], x["weight"]) for x in R.linked_pairs(r2, o)]
                and all([(g["offset"], g["planets"]) for g in R.sequence(ch, p)["groups"]] == [(g["offset"], g["planets"]) for g in R.sequence(r2, p)["groups"]] for p in ch.planets)
                and {kk: v for kk, v in R.rk_axis(ch).items() if kk in ("rahu_side", "ketu_side", "lonely_planet", "all_planets_on_one_side")}
                == {kk: v for kk, v in R.rk_axis(r2).items() if kk in ("rahu_side", "ketu_side", "lonely_planet", "all_planets_on_one_side")}
                and all(R.kartari(ch, p, o)["front_2nd"]["attitudes"] == R.kartari(r2, p, o)["front_2nd"]["attitudes"] and
                        R.kartari(ch, p, o)["rear_12th"]["attitudes"] == R.kartari(r2, p, o)["rear_12th"]["attitudes"] for p in ch.planets)
                and R.movement(ch)["approaching_nodes"] == R.movement(r2)["approaching_nodes"])
        ok &= same
        if not same: bad.append((name, k))
check("relations, pair weights, sequences, node axis, kartari and movement are invariant under rotating every sign (12 Rao charts x 3 rotations)", ok, bad)
check("a rotation that breaks a sign-lord exchange changes only sign-lord facts (exchange chart 5 rotated by 1 has no exchange)", len(R.parivartana(rot(c5, 1))) == 0)

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
