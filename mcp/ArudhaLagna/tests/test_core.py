"""Exact tests of the pure arudha logic (no ephemeris). Run: python -m unittest discover -s tests -v  (from the ArudhaLagna folder)."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import arudha_core as C  # noqa: E402
import arudha_dasha as D  # noqa: E402
import arudha_yogas as Y  # noqa: E402
import arudha_ashtaka as AV  # noqa: E402

# expected pada house (from the house) for a lord in house k, with exceptions (derived in Jaimini 1.1.28-32 / BPHS 29)
EXPECTED = {1: 10, 2: 3, 3: 5, 4: 4, 5: 9, 6: 11, 7: 10, 8: 3, 9: 5, 10: 4, 11: 9, 12: 11}


def chart(lagna, **signs):
    base = dict(Sun="Aries", Moon="Aries", Mars="Aries", Mercury="Aries", Jupiter="Aries", Venus="Aries", Saturn="Aries", Rahu="Aries")
    base.update(signs)
    return C.chart_from_signs(lagna, base)


class ArudhaMath(unittest.TestCase):
    def test_table_all_144(self):
        for house in range(12):
            for k in range(1, 13):
                lord_sign = (house + k - 1) % 12
                res = C.arudha_from(house, lord_sign, True)
                self.assertEqual(res["pada_house_from_house"], EXPECTED[k], (house, k))

    def test_possible_houses(self):
        got = {C.house_from(h, C.arudha_from(h, l, True)["_final"]) for h in range(12) for l in range(12)}
        self.assertEqual(got, {3, 4, 5, 9, 10, 11})

    def test_without_exceptions_raw(self):
        # lord in the 1st -> raw = house itself; lord in 7th -> raw = house itself; lord in 4th -> 7th
        self.assertEqual(C.arudha_from(0, 0, False)["_final"], 0)
        self.assertEqual(C.arudha_from(0, 6, False)["_final"], 0)
        self.assertEqual(C.arudha_from(0, 3, False)["_final"], 6)

    def test_upapada_houses_from_lagna(self):
        got = set()
        for lagna in range(12):
            for ls in range(12):
                a12 = C.arudha_from((lagna + 11) % 12, ls, True)["_final"]
                got.add(C.house_from(lagna, a12))
        self.assertEqual(got, {2, 3, 4, 8, 9, 10})

    def test_literature_examples(self):
        # Rath/Narasimha: Gemini lagna, Mercury in Aries -> AL Aquarius; 4th (Virgo) lord Mercury -> Matri pada Scorpio
        rows = C.bhava_padas(chart("Gemini", Mercury="Aries"))
        self.assertEqual(rows[0]["_final"], C.parse_sign("Aquarius"))
        self.assertEqual(rows[3]["_final"], C.parse_sign("Scorpio"))
        # Capricorn lagna with Saturn in the lagna -> Libra
        self.assertEqual(C.bhava_padas(chart("Capricorn", Saturn="Capricorn"))[0]["_final"], C.parse_sign("Libra"))
        # Gemini lagna with Mercury in the 7th (Sagittarius) -> Pisces
        self.assertEqual(C.bhava_padas(chart("Gemini", Mercury="Sagittarius"))[0]["_final"], C.parse_sign("Pisces"))
        # Lagna lord in 5th -> 9th
        self.assertEqual(C.bhava_padas(chart("Aries", Mars="Leo"))[0]["_final"], C.parse_sign("Sagittarius"))
        # Aries lagna, Sun in Aquarius: 5th (Leo) lord Sun is 7th from Leo -> raw Leo -> exception -> Taurus
        self.assertEqual(C.bhava_padas(chart("Aries", Sun="Aquarius"))[4]["_final"], C.parse_sign("Taurus"))

    def test_json_clean(self):
        rows = C.strip_private(C.bhava_padas(chart("Leo")))
        self.assertNotIn("_final", str(rows))


class Lordship(unittest.TestCase):
    def test_one_inside_one_outside(self):
        ch = chart("Aries", Mars="Scorpio", Ketu="Taurus", Rahu="Scorpio")  # Mars inside, Ketu outside
        self.assertEqual(C.resolve_lord(ch, 7).planet, C.KETU)
        ch = chart("Aries", Mars="Leo", Rahu="Taurus")  # Ketu goes to Scorpio, Mars outside
        self.assertEqual(C.resolve_lord(ch, 7).planet, C.MARS)

    def test_more_conjuncts(self):
        ch = chart("Aries", Mars="Leo", Rahu="Cancer", Sun="Cancer", Moon="Cancer")  # Ketu in Capricorn alone, Mars alone... Ketu w/ nobody
        # Mars in Leo with Venus/Mercury/Jupiter/Saturn (default Aries!) - set explicitly
        ch = C.chart_from_signs("Aries", {"Sun": "Gemini", "Moon": "Virgo", "Mars": "Leo", "Mercury": "Leo", "Jupiter": "Aries", "Venus": "Aries", "Saturn": "Aries", "Rahu": "Pisces"})
        # Ketu in Virgo with Moon (1); Mars in Leo with Mercury (1) -> tie on count, decided later; check count rule alone
        ch = C.chart_from_signs("Aries", {"Sun": "Gemini", "Moon": "Virgo", "Mars": "Leo", "Mercury": "Virgo", "Jupiter": "Aries", "Venus": "Virgo", "Saturn": "Aries", "Rahu": "Pisces"})
        # Ketu in Virgo with Moon, Mercury, Venus (3); Mars in Leo alone
        self.assertEqual(C.resolve_lord(ch, 7).planet, C.KETU)
        self.assertIn("more planets conjoined", C.resolve_lord(ch, 7).rule)

    def test_classical_mode_and_forced(self):
        ch = chart("Aries", Mars="Scorpio", Ketu="Taurus", Rahu="Scorpio")
        self.assertEqual(C.resolve_lord(ch, 7, "classical").planet, C.MARS)
        self.assertEqual(C.resolve_lord(ch, 7, "jaimini", scorpio=C.MARS).planet, C.MARS)
        with self.assertRaises(C.ArudhaError):
            C.resolve_lord(ch, 7, "jaimini", scorpio=C.SATURN)

    def test_degree_tiebreak_and_node_reversal(self):
        base = {"Sun": "Gemini", "Moon": "Gemini", "Jupiter": "Gemini", "Mercury": "Gemini", "Venus": "Gemini"}
        # Mars and Ketu in different movable signs, nobody else around: modality equal, so degrees decide
        pl = {"Sun": "Aries", "Moon": "Aries", "Mercury": "Aries", "Jupiter": "Aries", "Venus": "Aries", "Saturn": "Aries", "Mars": "Cancer", "Rahu": "Aries"}
        ch = C.chart_from_signs("Aries", pl, {"Mars": 10.0, "Ketu": 25.0})  # Ketu in Libra (opposite Aries) at 25 deg -> advancement 5
        # Ketu in Libra: movable, Mars in Cancer: movable. Mars advancement 10 > Ketu 30-25=5 -> Mars
        self.assertEqual(C.resolve_lord(ch, 7).planet, C.MARS)
        ch = C.chart_from_signs("Aries", pl, {"Mars": 10.0, "Ketu": 5.0})
        self.assertEqual(C.resolve_lord(ch, 7).planet, C.KETU)  # 30-5 = 25 > 10


class Aspects(unittest.TestCase):
    def test_rashi_drishti(self):
        self.assertEqual(C.rashi_drishti_targets(0), [4, 7, 10])
        self.assertEqual(C.rashi_drishti_targets(1), [3, 6, 9])
        self.assertEqual(C.rashi_drishti_targets(2), [5, 8, 11])
        for s in range(12):
            self.assertEqual(len(C.rashi_drishti_targets(s)), 3)
            for t in C.rashi_drishti_targets(s):
                self.assertIn(s, C.rashi_drishti_targets(t))  # aspect is mutual


class Argala(unittest.TestCase):
    def test_basic(self):
        # reference Aries; Jupiter in Taurus (2nd), Saturn in Gemini ... 12th empty
        pl = {"Sun": "Virgo", "Moon": "Virgo", "Mars": "Virgo", "Mercury": "Virgo", "Venus": "Virgo", "Jupiter": "Taurus", "Saturn": "Virgo", "Rahu": "Leo"}
        ch = C.chart_from_signs("Aries", pl)
        res = C.argala_on(ch, 0)
        first = [r for r in res["argalas"] if r["argala_house"] == 2][0]
        self.assertEqual(first["status"], "effective")
        self.assertTrue(first["benefic_argala"])

    def test_obstruction_and_equal(self):
        pl = {"Sun": "Virgo", "Moon": "Virgo", "Mars": "Pisces", "Mercury": "Virgo", "Venus": "Virgo", "Jupiter": "Taurus", "Saturn": "Virgo", "Rahu": "Leo"}
        ch = C.chart_from_signs("Aries", pl)
        first = [r for r in C.argala_on(ch, 0)["argalas"] if r["argala_house"] == 2][0]
        self.assertTrue(first["status"].startswith("contested"))
        pl["Saturn"] = "Pisces"
        ch = C.chart_from_signs("Aries", pl)
        first = [r for r in C.argala_on(ch, 0)["argalas"] if r["argala_house"] == 2][0]
        self.assertEqual(first["status"], "obstructed")

    def test_third_malefic_special_and_obstructs_eleventh(self):
        pl = {"Sun": "Virgo", "Moon": "Virgo", "Mars": "Gemini", "Mercury": "Virgo", "Venus": "Virgo", "Jupiter": "Aquarius", "Saturn": "Virgo", "Rahu": "Cancer"}
        ch = C.chart_from_signs("Aries", pl)
        res = C.argala_on(ch, 0)
        eleven = [r for r in res["argalas"] if r.get("argala_house") == 11][0]
        self.assertEqual(eleven["status"], "contested (equal numbers)")  # Jupiter vs Mars
        self.assertTrue(any(r["kind"].startswith("special") for r in res["argalas"]))

    def test_ketu_reverse(self):
        pl = {"Sun": "Virgo", "Moon": "Virgo", "Mars": "Virgo", "Mercury": "Virgo", "Venus": "Virgo", "Jupiter": "Pisces", "Saturn": "Virgo", "Rahu": "Libra"}  # Ketu in Aries
        ch = C.chart_from_signs("Aries", pl)
        res = C.argala_on(ch, 0)
        self.assertTrue(res["direction"].startswith("reverse"))
        # reverse counting: 2nd house is Pisces, which holds Jupiter
        two = [r for r in res["argalas"] if r.get("argala_house") == 2][0]
        self.assertEqual(two["causing"][0]["planet"], "Jupiter")
        res2 = C.argala_on(ch, 0, C.ArgalaOptions(ketu_reverse=False))
        self.assertTrue(res2["direction"] == "forward")


class Karakas(unittest.TestCase):
    def test_order_and_rahu(self):
        pl = {"Sun": "Aries", "Moon": "Aries", "Mars": "Aries", "Mercury": "Aries", "Jupiter": "Aries", "Venus": "Aries", "Saturn": "Aries", "Rahu": "Aries"}
        deg = {"Sun": 5, "Moon": 25, "Mars": 3, "Mercury": 10, "Jupiter": 15, "Venus": 20, "Saturn": 1, "Rahu": 4}  # Rahu 30-4=26
        ch = C.chart_from_signs("Aries", pl, deg)
        k7 = C.chara_karakas(ch, 7)
        self.assertEqual([r["planet"] for r in k7], ["Moon", "Venus", "Jupiter", "Mercury", "Sun", "Mars", "Saturn"])
        k8 = C.chara_karakas(ch, 8)
        self.assertEqual(k8[0]["planet"], "Rahu")
        self.assertEqual(len(k8), 8)


class Vargas(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(C.varga_sign(0.0, 9), 0)        # Aries 0 -> Aries
        self.assertEqual(C.varga_sign(30.0, 9), 9)       # Taurus 0 -> Capricorn
        self.assertEqual(C.varga_sign(60.0, 9), 6)       # Gemini 0 -> Libra
        self.assertEqual(C.varga_sign(90.0, 9), 3)       # Cancer 0 -> Cancer
        self.assertEqual(C.varga_sign(35.0, 10), 10)     # Taurus 5 deg (even sign): start 9th = Capricorn, k=1 -> Aquarius
        self.assertEqual(C.varga_sign(3.0, 10), 1)       # Aries 3 deg odd sign -> start Aries, k=1 -> Taurus
        self.assertEqual(C.varga_sign(10.0, 2), 4)       # Aries first half -> Leo
        self.assertEqual(C.varga_sign(20.0, 2), 3)
        self.assertEqual(C.varga_sign(40.0, 2), 3)       # Taurus first half -> Cancer
        self.assertEqual(C.varga_sign(12.0, 12), 4)      # Aries 12 deg: k=4 -> Leo
        self.assertEqual(C.varga_sign(2.0, 30), 0)       # Aries 0-5 Mars -> Aries
        self.assertEqual(C.varga_sign(31.0, 30), 1)      # Taurus 1 deg: Venus -> Taurus
        self.assertEqual(C.varga_sign(0.4, 60), 0)
        self.assertEqual(C.varga_sign(0.6, 60), 1)

    def test_all_vargas_in_range_and_unsupported(self):
        rnd = random.Random(1)
        for n in C.SUPPORTED_VARGAS:
            for _ in range(500):
                self.assertIn(C.varga_sign(rnd.uniform(0, 360), n), range(12))
        with self.assertRaises(C.ArudhaError):
            C.varga_sign(10, 5)

    def test_boundary_floats(self):
        for k in range(36):  # exact navamsa boundaries
            self.assertEqual(C.varga_sign(k * 10 / 3.0, 9), k % 12)


class GrahaArudha(unittest.TestCase):
    def test_rahu_ketu_share_sign(self):
        rnd = random.Random(3)
        for _ in range(300):
            signs = {n: rnd.randrange(12) + 1 for n in ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu"]}
            ch = C.chart_from_signs(rnd.randrange(12) + 1, signs)
            g = C.graha_arudhas(ch)
            self.assertEqual(g[C.RAHU]["_final"], g[C.KETU]["_final"])

    def test_rath_example(self):
        # Sun in Leo owns Leo: raw = Leo, exception -> 10th from Leo = Taurus
        ch = chart("Aries", Sun="Leo")
        self.assertEqual(C.graha_arudhas(ch)[C.SUN]["_final"], C.parse_sign("Taurus"))
        # Sun in Gemini: count Gemini->Leo = 3, +3 -> Libra (7th from Gemini? Gemini->Libra = 5th) fine
        ch = chart("Aries", Sun="Gemini")
        self.assertEqual(C.graha_arudhas(ch)[C.SUN]["_final"], C.parse_sign("Libra"))


class SpecialLagna(unittest.TestCase):
    def test_indu_basic(self):
        # Aries lagna: 9th Sagittarius, lord Jupiter (10); Moon in Taurus: 9th Capricorn, lord Saturn (1): 11 -> 11th from Moon = Aquarius
        res = C.indu_lagna(0, 1)
        self.assertEqual(res["sign"]["name"], "Pisces")  # 11th from Taurus

    def test_sri_lagna(self):
        # Moon at exactly a nakshatra start: fraction 0 -> Sri lagna = lagna
        self.assertAlmostEqual(C.sri_lagna_lon(100.0, 13 * 360 / 27), 100.0, places=6)
        self.assertAlmostEqual(C.sri_lagna_lon(100.0, 13 * 360 / 27 + 360 / 54), 280.0, places=6)

    def test_parse_helpers(self):
        self.assertEqual(C.parse_sign("Dhanu"), 8)
        self.assertEqual(C.parse_sign(1), 0)
        self.assertEqual(C.parse_planet("shani"), C.SATURN)
        with self.assertRaises(C.ArudhaError):
            C.parse_sign("Foo")
        with self.assertRaises(C.ArudhaError):
            C.parse_sign(13)


class Dashas(unittest.TestCase):
    KW = {"mode": "classical"}

    def test_progression_rules(self):
        self.assertEqual(D._sequence(0, 1), list(range(12)))                       # Aries, 9th Sagittarius odd-footed: forward
        self.assertEqual(D._sequence(1, -1), [1, 8, 3, 10, 5, 0, 7, 2, 9, 4, 11, 6])  # Taurus: backward, every 6th
        self.assertEqual(D._sequence(11, 1), [11, 3, 7, 8, 0, 4, 5, 9, 1, 2, 6, 10])  # Pisces: forward trines
        self.assertEqual(D._sequence(2, -1), [2, 10, 6, 5, 1, 9, 8, 4, 0, 11, 7, 3])  # Gemini: backward trines
        for s in range(12):
            self.assertEqual(sorted(D._sequence(s, 1)), list(range(12)))
            self.assertEqual(sorted(D._sequence(s, -1)), list(range(12)))

    def test_sign_years(self):
        # Aries lord Mars in Leo: count 5 -> 4 years (Rath/K.N. Rao example)
        ch = chart("Aries", Mars="Leo")
        self.assertEqual(D.sign_years(ch, 0, self.KW)["years"], 4)
        # lord in own sign: 12
        ch = chart("Aries", Mars="Aries")
        self.assertEqual(D.sign_years(ch, 0, self.KW)["years"], 12)
        # Capricorn (even-footed) lord Saturn in Libra (exalted): count reverse Cp->Li = 4 -> 3, +1 exalted = 4
        ch = chart("Aries", Saturn="Libra")
        self.assertEqual(D.sign_years(ch, 9, self.KW)["years"], 4)
        # Mars debilitated in Cancer: Aries -> Cancer count 4 -> 3, -1 = 2
        ch = chart("Aries", Mars="Cancer")
        self.assertEqual(D.sign_years(ch, 0, self.KW)["years"], 2)

    def test_narayana_cycle_and_exceptions(self):
        ch = chart("Aries", Mars="Leo", Saturn="Pisces")
        n = D.narayana(ch, self.KW)
        self.assertEqual(len(n["periods"]), 24)
        for a, b in zip(n["periods"][:12], n["periods"][12:]):
            self.assertAlmostEqual(a["years"] + b["years"], 12.0 if a["years"] <= 12 else a["years"])
        for p in n["periods"]:
            self.assertEqual(len(p["antardasas"]), 12)
            self.assertEqual(sorted(a["sign"]["index"] for a in p["antardasas"]), list(range(12)))
            self.assertAlmostEqual(sum(a["years"] for a in p["antardasas"]), p["years"])
        # Saturn in the seed sign: zodiacal order
        ch2 = chart("Taurus", Saturn="Taurus", Mars="Scorpio", Rahu="Scorpio")
        seed = D.narayana_seed(ch2, self.KW)["seed"]
        prog = D.narayana_progression(ch2, seed)
        if ch2.sign_of(C.SATURN) == seed:
            self.assertEqual(prog["order"], [(seed + i) % 12 for i in range(12)])
        with self.assertRaises(C.ArudhaError):
            D.narayana(ch, self.KW, "bogus")

    def test_chara_order(self):
        ch = chart("Cancer")  # 9th = Pisces (even-footed) -> backward
        self.assertEqual([p["sign"]["index"] for p in D.chara_knrao(ch, self.KW)["periods"]][:4], [3, 2, 1, 0])
        ch = chart("Aries")   # 9th = Sagittarius (odd-footed) -> forward
        self.assertEqual([p["sign"]["index"] for p in D.chara_knrao(ch, self.KW)["periods"]][:3], [0, 1, 2])
        self.assertEqual(D.chara_antardasa_order(0)[-1], 0)   # ends at the parent sign
        self.assertEqual(D.chara_antardasa_order(1)[-1], 1)


class AlYogas(unittest.TestCase):
    def setUp(self):
        self.kw = {"mode": "classical"}
        self.ao = C.ArgalaOptions()

    def run_y(self, ch):
        rows = C.bhava_padas(ch, **self.kw)
        return rows, {y["id"]: y for y in Y.arudha_yogas(ch, rows, self.kw, self.ao, C.SUN)["yogas"]}

    def test_second_and_eleventh_from_al(self):
        # Gemini lagna, Mercury in Aries -> AL Aquarius. 2nd from AL = Pisces, 11th = Sagittarius
        ch = chart("Gemini", Mercury="Aries", Jupiter="Pisces", Venus="Sagittarius")
        _, y = self.run_y(ch)
        self.assertTrue(y["AL-2-MoJuVe"]["holds"])
        self.assertIn("Jupiter", y["AL-2-MoJuVe"]["detail"]["planets"])
        self.assertTrue(y["AL-11-influence"]["holds"])
        self.assertEqual(y["AL-11-influence"]["detail"]["means"].split()[0], "fair")

    def test_malefic_income(self):
        ch = chart("Gemini", Mercury="Aries", Saturn="Sagittarius", Jupiter="Taurus", Venus="Taurus", Moon="Taurus")
        _, y = self.run_y(ch)
        self.assertEqual(y["AL-11-influence"]["detail"]["means"], "questionable means (malefics)")

    def test_pair_and_influence_structure(self):
        ch = chart("Leo", Sun="Gemini")
        rows, y = self.run_y(ch)
        self.assertEqual(len(y["AL-equal-planet-pairs"]["detail"]["pairs"]), 5)
        res = Y.arudha_yogas(ch, rows, self.kw, self.ao)
        self.assertEqual(set(res["pada_influences"]), {"A1", "A2", "A7", "A10", "A11", "A12"})
        for v in res["pada_influences"].values():
            self.assertIn(v["reading"], ("benefic-leaning", "malefic-leaning", "balanced"))


class SutraRules(unittest.TestCase):
    def test_js14_known_cases(self):
        # Saturn and Rahu in the 2nd from UL -> sutra 1.4.12 holds; a benefic aspect is reported as cancelling
        ch = chart("Aries", Saturn="Taurus", Rahu="Taurus", Jupiter="Virgo")  # Ketu in Scorpio
        res = {r["sutra"]: r for r in Y.upapada_js14(ch, 0, {"mode": "classical"}, C.SUN)}
        self.assertTrue(res["1.4.12"]["holds"])
        self.assertTrue(res["1.4.2"]["holds"])
        self.assertTrue(res["1.4.7"]["holds"] is False)
        ch2 = chart("Aries", Moon="Gemini")  # UL Aries -> 2nd from it is Taurus; Gemini case needs UL in Aquarius
        res2 = {r["sutra"]: r for r in Y.upapada_js14(ch2, 10, {"mode": "classical"}, None)}
        self.assertTrue(res2["1.4.7"]["holds"] is False)   # 2nd from Aquarius is Pisces
        res3 = {r["sutra"]: r for r in Y.upapada_js14(ch2, 0, {"mode": "classical"}, None)}
        self.assertFalse(res3["1.4.7"]["holds"])           # 2nd from Aries is Taurus
        res4 = {r["sutra"]: r for r in Y.upapada_js14(ch2, 1, {"mode": "classical"}, None)}
        self.assertTrue(res4["1.4.7"]["holds"])            # 2nd from Taurus is Gemini

    def test_karakamsa_readings(self):
        d1 = chart("Aries", Jupiter="Leo")
        d9 = C.chart_from_signs("Aries", {"Sun": "Leo", "Moon": "Aries", "Mars": "Aries", "Mercury": "Aries", "Jupiter": "Leo", "Venus": "Aries", "Saturn": "Aries", "Rahu": "Aries"})
        out = Y.karakamsa_readings(d1, d9, C.SUN, C.parse_sign("Leo"))
        by = {r["sutra"]: r for r in out}
        self.assertTrue(by["1.2.14-22"]["holds"])
        self.assertIn("Jupiter", by["1.2.14-22"]["detail"]["planets"])
        self.assertTrue(by["1.2.72-79"]["holds"])


class Ashtaka(unittest.TestCase):
    def test_standard_totals_for_any_chart(self):
        rnd = random.Random(9)
        for _ in range(50):
            signs = {n: rnd.randrange(12) + 1 for n in ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu"]}
            ch = C.chart_from_signs(rnd.randrange(12) + 1, signs)
            bav = AV.bhinna(ch)
            self.assertEqual({t: sum(v) for t, v in bav.items()}, AV.STANDARD_TOTALS)
            self.assertEqual(sum(AV.sarva(bav)), 337)
            self.assertEqual(sum(AV.lagna_bhinna(ch)), 49)
        for t in range(7):
            self.assertEqual(sum(len(x) for x in AV.TABLE[t]), AV.STANDARD_TOTALS[t])


if __name__ == "__main__":
    unittest.main()
