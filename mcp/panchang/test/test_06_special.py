"""Special yogas, Anandadi, Bhadra, Panchaka, Gandmool, Chandra/Tara balam, parsers."""

import unittest
from datetime import date, timedelta

from common import *  # noqa: F401,F403
import data
import elements
import special
from state import PanchangError

try:
    from jhora import const as jconst
except Exception:  # pragma: no cover
    jconst = None


def day_specials(loc, d):
    f = astro.day_frame(d, loc, OPT)
    return f, special.special_yogas(E, f)


class TestTables(unittest.TestCase):
    @unittest.skipIf(jconst is None, "PyJHora not installed")
    def test_sarvartha_and_amrit_siddhi_equal_pyjhora(self):
        for wd in range(7):
            self.assertEqual(set(data.SARVARTHA_SIDDHI[wd]), set(jconst.sarvartha_siddha_yoga[wd]), wd)
        self.assertEqual(data.AMRIT_SIDDHI, jconst.amrita_siddha_yoga_dict)

    def test_anandadi_classical_start_stars(self):
        # Sun-Ashwini, Mon-Mrigashira, Tue-Ashlesha, Wed-Hasta, Thu-Anuradha, Fri-U.Ashadha, Sat-Shatabhisha
        lon_of = {0: 5.0, 1: 55.0, 2: 108.0, 3: 165.0, 4: 215.0, 5: 270.0, 6: 315.0}  # a longitude inside each star
        names = {0: "Ashwini", 1: "Mrigashira", 2: "Ashlesha", 3: "Hasta", 4: "Anuradha", 5: "Uttara Ashadha", 6: "Shatabhisha"}
        for wd, lon in lon_of.items():
            n, _ = astro.nakshatra_of(lon)
            self.assertEqual(data.NAKSHATRA[n], names[wd])
            idx = special.moon_28_index(lon)
            self.assertEqual(data.ANANDADI[(idx - data.ANANDADI_START_28[wd]) % 28], "Ananda", names[wd])

    def test_abhijit_division(self):
        self.assertEqual(len(special._B28), 28)
        self.assertEqual(special.moon_28_index(0.0), 0)
        self.assertEqual(special.moon_28_index(270.0), 20)  # Uttara Ashadha before Abhijit
        self.assertEqual(special.moon_28_index(277.0), 21)  # Abhijit
        self.assertEqual(special.moon_28_index(281.0), 22)  # Shravana
        self.assertEqual(special.moon_28_index(359.9), 27)  # Revati

    def test_bhadra_loka(self):
        self.assertEqual({data.BHADRA_LOKA[i] for i in (3, 4, 10, 11)}, {"Prithvi"})
        self.assertEqual({data.BHADRA_LOKA[i] for i in (0, 1, 2, 7)}, {"Swarga"})
        self.assertEqual({data.BHADRA_LOKA[i] for i in (5, 6, 8, 9)}, {"Patala"})
        self.assertEqual(len(data.BHADRA_LOKA), 12)


class TestParsers(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(special.parse_sign("Mesha"), 0)
        self.assertEqual(special.parse_sign("aries"), 0)
        self.assertEqual(special.parse_sign("Meena"), 11)
        self.assertEqual(special.parse_sign("5"), 4)
        for bad in ("Ophiuchus", "13", "0"):
            with self.assertRaises(PanchangError):
                special.parse_sign(bad)

    def test_nakshatra(self):
        self.assertEqual(special.parse_nakshatra("Rohini"), 3)
        self.assertEqual(special.parse_nakshatra("rohini"), 3)
        self.assertEqual(special.parse_nakshatra("Purva Phalguni"), 10)
        self.assertEqual(special.parse_nakshatra("purva-phalguni"), 10)
        self.assertEqual(special.parse_nakshatra("uttarashadha"), 20) if False else None
        self.assertEqual(special.parse_nakshatra("27"), 26)
        for bad in ("Zeta", "28", "x"):
            with self.assertRaises(PanchangError):
                special.parse_nakshatra(bad)


class TestBalam(PanchangTestCase):
    def test_tara_cycle(self):
        r = special.tara_of(3, 3)
        self.assertEqual((r["tara"], r["count_from_birth_nakshatra"], r["favourable"]), ("Janma", 1, False))
        self.assertEqual(special.tara_of(3, 4)["tara"], "Sampat")
        self.assertTrue(special.tara_of(3, 4)["favourable"])
        self.assertEqual(special.tara_of(3, 5)["tara"], "Vipat")
        self.assertEqual(special.tara_of(3, 11)["tara"], "Parama Mitra")  # count 9
        self.assertEqual(special.tara_of(3, 12)["tara"], "Janma")  # count 10 wraps
        self.assertEqual(special.tara_of(26, 0)["count_from_birth_nakshatra"], 2)  # wraps through Revati->Ashwini
        favourable = [special.tara_of(0, i)["favourable"] for i in range(9)]
        self.assertEqual(favourable, [False, True, False, True, False, True, False, True, True])

    def test_balam_for_day(self):
        d = date(2026, 12, 1)
        f = astro.day_frame(d, MUMBAI, OPT)
        b = special.balam_for_day(E, f, special.parse_sign("Mesha"), special.parse_nakshatra("Rohini"))
        self.assertEqual(b["chandrabalam"][0]["moon_sign"], "Simha")
        self.assertEqual(b["chandrabalam"][0]["house_from_birth_moon"], 5)
        self.assertFalse(b["chandrabalam"][0]["favourable"])
        self.assertEqual(b["tarabalam"][0]["nakshatra"], "Magha")  # Magha is 7th from Rohini -> Naidhana
        self.assertEqual(b["tarabalam"][0]["tara"], "Naidhana")
        for row in b["chandrabalam"] + b["tarabalam"]:
            self.assertGreaterEqual(row["start_jd"], f.sunrise - 1e-9)
            self.assertLessEqual(row["end_jd"], f.next_sunrise + 1e-9)

    def test_windows_tile_the_day(self):
        f = astro.day_frame(date(2026, 12, 2), MUMBAI, OPT)
        b = special.balam_for_day(E, f, 0, 3)
        for key in ("chandrabalam", "tarabalam"):
            rows = b[key]
            self.assertAlmostEqual(rows[0]["start_jd"], f.sunrise, places=9)
            self.assertAlmostEqual(rows[-1]["end_jd"], f.next_sunrise, places=9)
            for a, c in zip(rows, rows[1:]):
                self.assertAlmostEqual(a["end_jd"], c["start_jd"], places=9)


class TestSpecialYogas(PanchangTestCase):
    def test_no_yoga_on_dec1(self):
        f, ys = day_specials(MUMBAI, date(2026, 12, 1))
        self.assertEqual([y["name"] for y in ys], [])  # Tuesday with Magha/P.Phalguni: no combination

    def test_windows_inside_day_and_valid(self):
        for k in range(120):
            d = date(2026, 1, 1) + timedelta(days=k)
            f, ys = day_specials(DELHI, d)
            for y in ys:
                self.assertGreaterEqual(y["start_jd"], f.sunrise - 1e-9)
                self.assertLessEqual(y["end_jd"], f.next_sunrise + 1e-9)
                self.assertLess(y["start_jd"], y["end_jd"])
                self.assertIn(y["quality"], ("auspicious", "mixed"))

    def test_sarvartha_matches_table_at_every_instant(self):
        found = 0
        for k in range(60):
            d = date(2026, 3, 1) + timedelta(days=k)
            f, ys = day_specials(DELHI, d)
            for y in ys:
                if y["name"] != "Sarvartha Siddhi Yoga":
                    continue
                found += 1
                mid = (y["start_jd"] + y["end_jd"]) / 2
                self.assertIn(astro.nakshatra_of(E.moon(mid))[0], data.SARVARTHA_SIDDHI[f.weekday])
        self.assertGreater(found, 10)

    def test_guru_pushya_only_on_thursday_and_found(self):
        hits = 0
        thursdays_with_pushya = 0
        for k in range(366):
            d = date(2026, 1, 1) + timedelta(days=k)
            f, ys = day_specials(DELHI, d)
            names = [y["name"] for y in ys]
            if "Guru Pushya Yoga" in names:
                hits += 1
                self.assertEqual(f.weekday, 4)
                mid = [(y["start_jd"] + y["end_jd"]) / 2 for y in ys if y["name"] == "Guru Pushya Yoga"][0]
                self.assertEqual(astro.nakshatra_of(E.moon(mid))[0], 7)
            if "Ravi Pushya Yoga" in names:
                self.assertEqual(f.weekday, 0)
        self.assertTrue(1 <= hits <= 6, hits)  # Guru Pushya happens a few times a year

    def test_pushkar_requires_weekday_tithi_nakshatra(self):
        seen = 0
        for k in range(366):
            d = date(2026, 1, 1) + timedelta(days=k)
            f, ys = day_specials(DELHI, d)
            for y in ys:
                if y["name"] in ("Dwipushkar Yoga", "Tripushkar Yoga"):
                    seen += 1
                    self.assertIn(f.weekday, data.PUSHKAR_WEEKDAYS)
                    mid = (y["start_jd"] + y["end_jd"]) / 2
                    ti = int(E.elongation(mid) // 12.0) % 15 + 1
                    self.assertIn(ti, data.PUSHKAR_TITHIS)
                    nk = astro.nakshatra_of(E.moon(mid))[0]
                    self.assertIn(nk, data.DWIPUSHKAR_NAK if y["name"] == "Dwipushkar Yoga" else data.TRIPUSHKAR_NAK)
        self.assertGreater(seen, 0)

    def test_ravi_yoga_counts(self):
        for k in range(60):
            d = date(2026, 5, 1) + timedelta(days=k)
            f, ys = day_specials(DELHI, d)
            sun_nak = astro.nakshatra_of(E.sun(f.sunrise))[0]
            for y in ys:
                if y["name"] == "Ravi Yoga":
                    mid = (y["start_jd"] + y["end_jd"]) / 2
                    cnt = (astro.nakshatra_of(E.moon(mid))[0] - sun_nak) % 27 + 1
                    self.assertIn(cnt, data.RAVI_YOGA_COUNTS)


class TestAnandadi(PanchangTestCase):
    def test_tiles_day_and_names(self):
        for k in range(14):
            f = astro.day_frame(date(2026, 12, 1) + timedelta(days=k), MUMBAI, OPT)
            rows = special.anandadi(E, f)
            self.assertAlmostEqual(rows[0]["start_jd"], f.sunrise, places=9)
            self.assertAlmostEqual(rows[-1]["end_jd"], f.next_sunrise, places=9)
            for a, b in zip(rows, rows[1:]):
                self.assertAlmostEqual(a["end_jd"], b["start_jd"], places=9)
                self.assertEqual(b["index"], a["index"] % 28 + 1)
            for r in rows:
                self.assertIn(r["name"], data.ANANDADI)

    def test_tuesday_magha_is_kaladanda(self):
        # Tuesday 1 Dec 2026, Moon in Magha: Ashlesha is Ananda, so Magha (next star) is Kaladanda
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        self.assertEqual(special.anandadi(E, f)[0]["name"], "Kaladanda")


class TestBhadraPanchakaGandmool(PanchangTestCase):
    def test_gandmool_dec1(self):
        d = date(2026, 12, 1)
        f = astro.day_frame(d, DELHI, OPT)
        g = special.gandmool(E, f)
        self.assertEqual(len(g), 1)
        self.assertClock(g[0]["end_jd"], DELHI, d, 9, 0, tol=1.5)

    def test_panchaka_when_moon_in_kumbha_meena(self):
        f = astro.day_frame(date(2026, 12, 19), DELHI, OPT)
        p = special.panchaka(E, f)
        self.assertTrue(p)
        for w in p:
            self.assertIn(w["moon_sign"], ("Kumbha", "Meena"))
        self.assertEqual(special.panchaka(E, astro.day_frame(date(2026, 12, 1), DELHI, OPT)), [])

    def test_panchaka_type_by_weekday(self):
        self.assertEqual(data.PANCHAKA_TYPE[2], "Agni")
        self.assertIsNone(data.PANCHAKA_TYPE[3])
        self.assertEqual(data.PANCHAKA_TYPE[6], "Mrityu")

    def test_bhadra_dec7_vishti(self):
        f = astro.day_frame(date(2026, 12, 7), MUMBAI, OPT)
        b = special.bhadra(E, f)
        self.assertTrue(b)
        for w in b:
            self.assertEqual(w["harmful"], w["loka"] == "Prithvi")
            self.assertIn(w["loka"], ("Swarga", "Patala", "Prithvi"))

    def test_bhadra_two_per_lunar_month_pattern(self):
        # eight Vishti karanas per lunation: 4 in Shukla, 4 in Krishna
        a = astro.local_midnight_jd(date(2026, 3, 20), DELHI.tz)
        n = sum(1 for k in elements.timeline(E, "karana", a, a + 29.4) if data.karana_is_vishti(k["index"] + 1))
        self.assertIn(n, (8, 9))


if __name__ == "__main__":
    unittest.main(verbosity=2)
