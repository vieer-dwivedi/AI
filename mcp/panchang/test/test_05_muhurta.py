"""Muhurtas and time divisions: Drik references, structural invariants, tables vs PyJHora, lagna table."""

import unittest
from datetime import date, timedelta

from common import *  # noqa: F401,F403
import data
import muhurta as mu

try:
    from jhora import const as jconst
except Exception:  # pragma: no cover
    jconst = None


def win(rows, name):
    return [r for r in rows if r["name"] == name]


class TestDrikReferences(PanchangTestCase):
    def test_mumbai_sunday_18_oct_2026(self):
        d = date(2026, 10, 18)
        f = astro.day_frame(d, MUMBAI, OPT)
        cases = [
            (mu.brahma_muhurta(f), (4, 55), (5, 44)),
            (mu.sandhyas(f)[0], (5, 19), (6, 33)),
            (mu.abhijit(f), (12, 0), (12, 47)),
            (mu.vijaya_muhurta(f), (14, 20), (15, 7)),
            (mu.godhuli(f), (18, 14), (18, 38)),
            (mu.sandhyas(f)[2], (18, 14), (19, 28)),
            (mu.rahu_kala(f), (16, 46), (18, 14)),
        ]
        for w, s, e in cases:
            self.assertClock(w["start_jd"], MUMBAI, d, *s, tol=1.5, msg=w["name"] + " start")
            self.assertClock(w["end_jd"], MUMBAI, d, *e, tol=1.5, msg=w["name"] + " end")
        n = mu.nishita_muhurta(f)
        self.assertClock(n["start_jd"], MUMBAI, d, 23, 59, tol=1.5)
        self.assertClock(n["end_jd"], MUMBAI, d, 0, 48, extra_days=1, tol=1.5)

    def test_delhi_saturday_19_dec_2026(self):
        d = date(2026, 12, 19)
        f = astro.day_frame(d, DELHI, OPT)
        b = mu.brahma_muhurta(f)
        self.assertClock(b["start_jd"], DELHI, d, 5, 19, tol=1.5)
        self.assertClock(b["end_jd"], DELHI, d, 6, 14, tol=1.5)
        self.assertClock(mu.sandhyas(f)[0]["start_jd"], DELHI, d, 5, 46, tol=1.5)
        dm = mu.dur_muhurta(f)
        self.assertEqual(len(dm), 1)
        self.assertClock(dm[0]["start_jd"], DELHI, d, 7, 9, tol=1.5)
        self.assertClock(dm[0]["end_jd"], DELHI, d, 7, 50, tol=1.5)

    def test_mumbai_tuesday_1_dec_2026_rahu(self):
        d = date(2026, 12, 1)
        r = mu.rahu_kala(astro.day_frame(d, MUMBAI, OPT))
        self.assertClock(r["start_jd"], MUMBAI, d, 15, 14, tol=2.0)
        self.assertClock(r["end_jd"], MUMBAI, d, 16, 37, tol=2.0)

    def test_abhijit_formula_other_city(self):
        # Friday 18 Dec 2026, sunrise 07:10 sunset 18:01 city: Abhijit = 8th of 15 muhurtas -> 12:14-12:58
        f = astro.day_frame(date(2026, 12, 18), MUMBAI, OPT)
        a = mu.abhijit(f)
        self.assertAlmostEqual((a["start_jd"] + a["end_jd"]) / 2, f.midday, places=9)
        self.assertAlmostEqual(a["end_jd"] - a["start_jd"], f.day_len / 15, places=9)


class TestStructure(PanchangTestCase):
    def frames(self):
        for loc in (MUMBAI, DELHI, LONDON, SYDNEY):
            for k in range(0, 14):
                yield loc, astro.day_frame(date(2026, 12, 1) + timedelta(days=k), loc, OPT)

    def test_weekday_parts_are_permutation_and_equal(self):
        for loc, f in self.frames():
            r, y, g = mu.rahu_kala(f), mu.yamaganda(f), mu.gulika_kala(f)
            for w in (r, y, g):
                self.assertAlmostEqual(w["end_jd"] - w["start_jd"], f.day_len / 8, places=9)
                self.assertGreaterEqual(w["start_jd"], f.sunrise - 1e-9)
                self.assertLessEqual(w["end_jd"], f.sunset + 1e-9)
            starts = sorted(round((w["start_jd"] - f.sunrise) / (f.day_len / 8)) for w in (r, y, g))
            self.assertEqual(len(set(starts)), 3, "Rahu, Yama, Gulika must occupy different parts")

    def test_rahu_by_weekday_table(self):
        # Sunday 8th, Monday 2nd, Tuesday 7th, Wednesday 5th, Thursday 6th, Friday 4th, Saturday 3rd
        expect = {0: 8, 1: 2, 2: 7, 3: 5, 4: 6, 5: 4, 6: 3}
        for k in range(7):
            f = astro.day_frame(date(2026, 12, 6) + timedelta(days=k), MUMBAI, OPT)  # 6 Dec 2026 is Sunday
            self.assertEqual(f.weekday, k)
            self.assertEqual(round((mu.rahu_kala(f)["start_jd"] - f.sunrise) / (f.day_len / 8)) + 1, expect[k])

    def test_sunday_rahu_ends_at_sunset(self):
        f = astro.day_frame(date(2026, 12, 6), MUMBAI, OPT)
        self.assertAlmostEqual(mu.rahu_kala(f)["end_jd"], f.sunset, places=9)

    def test_day_and_night_muhurtas_tile_exactly(self):
        for loc, f in self.frames():
            d = [mu.day_muhurta(f, i) for i in range(1, 16)]
            n = [mu.night_muhurta(f, i, "following") for i in range(1, 16)]
            self.assertAlmostEqual(d[0][0], f.sunrise, places=9)
            self.assertAlmostEqual(d[-1][1], f.sunset, places=9)
            self.assertAlmostEqual(n[0][0], f.sunset, places=9)
            self.assertAlmostEqual(n[-1][1], f.next_sunrise, places=9)
            for a, b in zip(d, d[1:]):
                self.assertAlmostEqual(a[1], b[0], places=9)

    def test_brahma_before_sunrise(self):
        for loc, f in self.frames():
            b = mu.brahma_muhurta(f)
            m = f.prev_night_len / 15
            self.assertAlmostEqual(b["end_jd"], f.sunrise - m, places=9)
            self.assertAlmostEqual(b["end_jd"] - b["start_jd"], m, places=9)

    def test_wednesday_abhijit_not_effective(self):
        f = astro.day_frame(date(2026, 12, 2), MUMBAI, OPT)
        self.assertFalse(mu.abhijit(f)["effective"])
        self.assertTrue(mu.abhijit(astro.day_frame(date(2026, 12, 3), MUMBAI, OPT))["effective"])

    def test_dur_muhurta_table_shape(self):
        for wd, rows in data.DURMUHURTA.items():
            self.assertTrue(1 <= len(rows) <= 2)
            for part, n in rows:
                self.assertIn(part, ("day", "night"))
                self.assertTrue(1 <= n <= 15)

    def test_pradosh_two_hours_24(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        p = mu.pradosh_kala(f)
        self.assertAlmostEqual((p["end_jd"] - p["start_jd"]) * 1440, 144.0, places=6)
        self.assertEqual(p["start_jd"], f.sunset)


class TestNakshatraWindows(PanchangTestCase):
    def test_lengths_and_containment(self):
        for k in range(10):
            f = astro.day_frame(date(2026, 12, 1) + timedelta(days=k), MUMBAI, OPT)
            w = mu.nakshatra_windows(E, f)
            segs = {s["index"]: s for s in mu.elements.timeline(E, "nakshatra", f.sunrise, f.next_sunrise)}
            for v in w["varjyam"] + w["amrit_kalam"]:
                idx = data.NAKSHATRA.index(v["nakshatra"])
                s = segs[idx]
                self.assertAlmostEqual(v["end_jd"] - v["start_jd"], (s["end_jd"] - s["start_jd"]) * 4 / 60, places=9)
                self.assertGreaterEqual(v["start_jd"], s["start_jd"] - 1e-9)
                self.assertLessEqual(v["end_jd"], s["end_jd"] + 1e-9)
                self.assertTrue(v["end_jd"] > f.sunrise and v["start_jd"] < f.next_sunrise)

    def test_dec1_mumbai_values(self):
        d = date(2026, 12, 1)
        f = astro.day_frame(d, MUMBAI, OPT)
        w = mu.nakshatra_windows(E, f)
        self.assertEqual({v["nakshatra"] for v in w["varjyam"]}, {"Purva Phalguni"})
        v = w["varjyam"][0]  # P.Phalguni 09:00 - 08:55(+1): varjyam starts at 20/60
        self.assertClock(v["start_jd"], MUMBAI, d, 17, 0, tol=3)
        self.assertEqual({v["nakshatra"] for v in w["amrit_kalam"]}, {"Magha", "Purva Phalguni"})

    @unittest.skipIf(jconst is None, "PyJHora not installed")
    def test_tables_equal_pyjhora(self):
        tbl = jconst.amrita_gadiya_varjyam_star_map
        for i in range(27):
            amrit, varj = tbl[i]
            self.assertAlmostEqual(data.AMRIT_GHATI[i] * 24 / 60, amrit, places=6, msg=data.NAKSHATRA[i])
            v = data.VARJYAM_GHATI[i]
            if isinstance(v, tuple):
                self.assertEqual([x * 24 / 60 for x in v], list(varj), data.NAKSHATRA[i])
            else:
                self.assertAlmostEqual(v * 24 / 60, varj, places=6, msg=data.NAKSHATRA[i])


class TestChoghadiya(PanchangTestCase):
    def test_known_sequences(self):
        f = astro.day_frame(date(2026, 12, 6), MUMBAI, OPT)  # Sunday
        c = mu.choghadiya(f)
        self.assertEqual([x["name"] for x in c["day"]], ["Udveg", "Char", "Labh", "Amrit", "Kaal", "Shubh", "Rog", "Udveg"])
        self.assertEqual([x["name"] for x in c["night"]], ["Shubh", "Amrit", "Char", "Rog", "Kaal", "Labh", "Udveg", "Shubh"])
        f = astro.day_frame(date(2026, 12, 7), MUMBAI, OPT)  # Monday
        self.assertEqual([x["name"] for x in mu.choghadiya(f)["day"]][:3], ["Amrit", "Kaal", "Shubh"])

    def test_tiling_and_quality(self):
        for k in range(7):
            f = astro.day_frame(date(2026, 12, 6) + timedelta(days=k), DELHI, OPT)
            c = mu.choghadiya(f)
            self.assertEqual(len(c["day"]), 8)
            self.assertEqual(len(c["night"]), 8)
            self.assertAlmostEqual(c["day"][0]["start_jd"], f.sunrise, places=9)
            self.assertAlmostEqual(c["day"][-1]["end_jd"], f.sunset, places=9)
            self.assertAlmostEqual(c["night"][-1]["end_jd"], f.next_sunrise, places=9)
            for x in c["day"] + c["night"]:
                self.assertEqual(x["good"], x["name"] in ("Amrit", "Shubh", "Labh", "Char"))

    @unittest.skipIf(jconst is None, "PyJHora not installed")
    def test_tables_equal_pyjhora(self):
        self.assertEqual(data.CHOGHADIYA_DAY, jconst.gauri_choghadiya_day_table)
        self.assertEqual(data.CHOGHADIYA_NIGHT, jconst.gauri_choghadiya_night_table)


class TestHora(PanchangTestCase):
    def test_first_hora_is_weekday_lord(self):
        for k in range(7):
            f = astro.day_frame(date(2026, 12, 6) + timedelta(days=k), MUMBAI, OPT)
            self.assertEqual(mu.hora(f)["day"][0]["name"], data.VARA_LORD[f.weekday])

    def test_chaldean_continuity_between_days(self):
        for k in range(7):
            f1 = astro.day_frame(date(2026, 12, 6) + timedelta(days=k), MUMBAI, OPT)
            f2 = astro.day_frame(date(2026, 12, 7) + timedelta(days=k), MUMBAI, OPT)
            h1, h2 = mu.hora(f1), mu.hora(f2)
            order = data.HORA_ORDER
            last = h1["night"][-1]["name"]
            self.assertEqual(order[(order.index(last) + 1) % 7], h2["day"][0]["name"])

    def test_counts_and_tiling(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        h = mu.hora(f)
        self.assertEqual((len(h["day"]), len(h["night"])), (12, 12))
        self.assertAlmostEqual(h["day"][-1]["end_jd"], f.sunset, places=9)
        self.assertAlmostEqual(h["night"][-1]["end_jd"], f.next_sunrise, places=9)
        self.assertEqual([x["number"] for x in h["day"] + h["night"]], list(range(1, 25)))
        self.assertEqual(mu.hora(f)["day"][0]["name"], "Mars")  # Tuesday


class TestLagna(PanchangTestCase):
    def test_table_mumbai(self):
        d = date(2026, 12, 1)
        f = astro.day_frame(d, MUMBAI, OPT)
        rows = mu.lagna_table(E, MUMBAI, f.sunrise, f.next_sunrise)
        self.assertGreaterEqual(len(rows), 12)
        self.assertEqual(rows[0]["index"], astro.sign_of(astro.ascendant(E, f.sunrise, MUMBAI)))
        for a, b in zip(rows, rows[1:]):
            self.assertAlmostEqual(a["end_jd"], b["start_jd"], places=9)
            self.assertEqual((a["index"] + 1) % 12, b["index"])
            h = (a["end_jd"] - a["start_jd"]) * 24
        for r in rows[1:-1]:
            h = (r["end_jd"] - r["start_jd"]) * 24
            self.assertTrue(1.0 < h < 3.2, (r["name"], h))

    def test_ascendant_at_boundaries(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        rows = mu.lagna_table(E, MUMBAI, f.sunrise, f.next_sunrise)
        for r in rows[:-1]:
            asc = astro.ascendant(E, r["end_jd"], MUMBAI)
            self.assertAlmostEqual(astro.wrap180(asc - ((r["index"] + 1) * 30.0) % 360.0), 0.0, places=3)

    def test_full_cycle_duration(self):
        f = astro.day_frame(date(2026, 12, 1), DELHI, OPT)
        rows = mu.lagna_table(E, DELHI, f.sunrise, f.next_sunrise)
        self.assertIn(len(rows), (12, 13))  # 12 signs rise in a sidereal day; start/end mid-sign adds one
        whole = sum(r["end_jd"] - r["start_jd"] for r in rows[1:-1])
        self.assertTrue(0.75 < whole < 0.99, whole)  # the whole signs fill most of the 24 hours
        self.assertAlmostEqual(rows[0]["start_jd"], f.sunrise, places=9)
        self.assertGreaterEqual(rows[-1]["end_jd"], f.next_sunrise)

    def test_northern_vs_southern_signs_differ_in_length(self):
        f = astro.day_frame(date(2026, 12, 1), LONDON, OPT)
        rows = mu.lagna_table(E, LONDON, f.sunrise, f.next_sunrise)
        lens = [(r["end_jd"] - r["start_jd"]) * 24 for r in rows[1:-1]]
        self.assertGreater(max(lens) - min(lens), 1.0)  # at 51 deg N signs differ a lot in rising time


if __name__ == "__main__":
    unittest.main(verbosity=2)
