"""Hindu calendar: new moons vs eclipses, adhika masa in known years, month names, years, ritu, sankranti, regional calendars."""

import unittest
from datetime import date, timedelta

import swisseph as swe

from common import *  # noqa: F401,F403
import data
import hindu_calendar as hc
import panchang_day as pdy
from festivals import month_chain


def cal(loc, d):
    f = astro.day_frame(d, loc, OPT)
    tn = int(E.elongation(f.sunrise) // 12.0) + 1
    return hc.calendar_for_day(E, loc, OPT, d, f, tn), tn


def months_between(a: date, b: date, loc=DELHI):
    return month_chain(E, astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b, loc.tz))


class TestMoonPhases(unittest.TestCase):
    def test_new_moon_matches_solar_eclipses(self):
        for y, m in ((2026, 2), (2026, 8), (2027, 2), (2027, 8)):
            ecl_max = swe.sol_eclipse_when_glob(swe.julday(y, m, 1, 0.0), swe.FLG_SWIEPH, 0, False)[1][0]
            nm = hc.new_moon_after(E, ecl_max - 3.0)
            self.assertLess(abs(nm - ecl_max) * 24, 1.0, (y, m))

    def test_full_moon_matches_lunar_eclipses(self):
        for y, m in ((2026, 3), (2026, 8)):
            ecl_max = swe.lun_eclipse_when(swe.julday(y, m, 1, 0.0), swe.FLG_SWIEPH, 0, False)[1][0]
            fm = hc.full_moon_after(E, ecl_max - 3.0)
            self.assertLess(abs(fm - ecl_max) * 24, 1.0, (y, m))

    def test_lunation_length(self):
        t, prev = astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz), None
        for _ in range(26):
            nm = hc.new_moon_after(E, t)
            if prev:
                self.assertTrue(29.2 < nm - prev < 29.9, nm - prev)
            prev, t = nm, nm + 1.0

    def test_new_and_full_in_year(self):
        a, b = astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz), astro.local_midnight_jd(date(2027, 1, 1), DELHI.tz)
        kinds = [e["kind"] for e in hc.new_and_full_moons(E, a, b)]
        self.assertIn(kinds.count("new"), (12, 13))
        self.assertIn(kinds.count("full"), (12, 13))
        for x, y in zip(kinds, kinds[1:]):
            self.assertNotEqual(x, y)


class TestAdhikaMasa(PanchangTestCase):
    CASES = [
        (2012, "Bhadrapada", date(2012, 8, 18), date(2012, 9, 16)),
        (2015, "Ashadha", date(2015, 6, 17), date(2015, 7, 16)),
        (2018, "Jyeshtha", date(2018, 5, 16), date(2018, 6, 14)),
        (2020, "Ashwina", date(2020, 9, 18), date(2020, 10, 17)),
        (2023, "Shravana", date(2023, 7, 18), date(2023, 8, 17)),
        (2026, "Jyeshtha", date(2026, 5, 16), date(2026, 6, 16)),
    ]

    def test_known_leap_months(self):
        for year, name, start, end in self.CASES:
            ms = [m for m in months_between(date(year, 1, 1), date(year + 1, 1, 1)) if m["adhika"]]
            self.assertEqual(len(ms), 1, year)
            m = ms[0]
            self.assertEqual(data.MASA[m["number0"]], name, year)
            s = astro.jd_to_dt(m["start_jd"], DELHI.tz).date()
            e = astro.jd_to_dt(m["end_jd"], DELHI.tz).date()
            self.assertLessEqual(abs((s - start).days), 1, (year, s))
            self.assertLessEqual(abs((e - end).days), 1, (year, e))

    def test_years_without_leap_month(self):
        for year in (2013, 2014, 2016, 2017, 2019, 2021, 2022, 2024, 2025):
            self.assertEqual([m for m in months_between(date(year, 1, 1), date(year + 1, 1, 1)) if m["adhika"]], [], year)

    def test_adhika_frequency(self):
        found = [astro.jd_to_dt(m["start_jd"], DELHI.tz).date() for m in months_between(date(2010, 1, 1), date(2040, 1, 1)) if m["adhika"]]
        self.assertTrue(10 <= len(found) <= 13, len(found))
        for a, b in zip(found, found[1:]):
            self.assertTrue(18 <= (b - a).days / 30.44 <= 40, (a, b))

    def test_month_sequence_regular(self):
        ms = [m for m in months_between(date(2026, 1, 1), date(2028, 1, 1)) if not m["adhika"]]
        for a, b in zip(ms, ms[1:]):
            self.assertEqual((b["number0"] - a["number0"]) % 12, 1)

    def test_adhika_labels(self):
        lm = cal(DELHI, date(2026, 6, 1))[0]["lunar_month"]
        self.assertTrue(lm["adhika"])
        self.assertEqual((lm["amanta"], lm["purnimanta"]), ("Adhika Jyeshtha", "Adhika Jyeshtha"))
        lm = cal(DELHI, date(2026, 6, 20))[0]["lunar_month"]
        self.assertFalse(lm["adhika"])
        self.assertEqual((lm["amanta"], lm["purnimanta"]), ("Jyeshtha", "Jyeshtha"))


class TestMonthNames(PanchangTestCase):
    def test_amanta_purnimanta(self):
        rows = [
            (date(2026, 12, 1), "Kartika", "Margashirsha", "Krishna"),
            (date(2026, 3, 3), "Phalguna", "Phalguna", "Shukla"),
            (date(2026, 3, 20), "Chaitra", "Chaitra", "Shukla"),
            (date(2026, 4, 10), "Chaitra", "Vaishakha", "Krishna"),
            (date(2026, 9, 14), "Bhadrapada", "Bhadrapada", "Shukla"),
            (date(2026, 9, 4), "Shravana", "Bhadrapada", "Krishna"),
            (date(2026, 2, 15), "Magha", "Phalguna", "Krishna"),
            (date(2026, 11, 8), "Ashwina", "Kartika", "Krishna"),
        ]
        for d, am, pu, pk in rows:
            c, _ = cal(DELHI, d)
            lm = c["lunar_month"]
            self.assertEqual((lm["amanta"], lm["purnimanta"], c["paksha"]), (am, pu, pk), d)

    def test_primary_follows_option(self):
        f = astro.day_frame(date(2026, 12, 1), DELHI, OPT)
        a = hc.calendar_for_day(E, DELHI, PanchangOptions(month_system="amanta"), date(2026, 12, 1), f, 23)
        p = hc.calendar_for_day(E, DELHI, PanchangOptions(month_system="purnimanta"), date(2026, 12, 1), f, 23)
        self.assertEqual((a["lunar_month"]["primary"], p["lunar_month"]["primary"]), ("Kartika", "Margashirsha"))

    def test_hindi_names(self):
        lm = cal(DELHI, date(2026, 12, 1))[0]["lunar_month"]
        self.assertEqual((lm["amanta_hi"], lm["purnimanta_hi"]), ("कार्तिक", "मार्गशीर्ष"))


class TestYears(PanchangTestCase):
    def test_dec_2026(self):
        y = cal(DELHI, date(2026, 12, 1))[0]["years"]
        self.assertEqual((y["vikram_samvat"], y["vikram_samvat_gujarati"], y["shaka_samvat"], y["kali_yuga_year"]), (2083, 2083, 1948, 5127))
        self.assertEqual((y["samvatsara_north"], y["samvatsara_south"]), ("Siddharthi", "Parabhava"))

    def test_rollover_at_chaitra(self):
        before, after = cal(DELHI, date(2026, 3, 10))[0]["years"], cal(DELHI, date(2026, 3, 25))[0]["years"]
        self.assertEqual((before["vikram_samvat"], after["vikram_samvat"]), (2082, 2083))
        self.assertEqual((before["shaka_samvat"], after["shaka_samvat"]), (1947, 1948))
        self.assertEqual(before["samvatsara_south"], "Vishvavasu")

    def test_gujarati_new_year_after_diwali(self):
        before, after = cal(DELHI, date(2026, 11, 8))[0]["years"], cal(DELHI, date(2026, 11, 12))[0]["years"]
        self.assertEqual((before["vikram_samvat_gujarati"], after["vikram_samvat_gujarati"], before["vikram_samvat"]), (2082, 2083, 2083))

    def test_across_gregorian_new_year(self):
        self.assertEqual(cal(DELHI, date(2026, 12, 25))[0]["years"]["vikram_samvat"], cal(DELHI, date(2027, 1, 10))[0]["years"]["vikram_samvat"])

    def test_south_samvatsara_history(self):
        self.assertEqual(cal(DELHI, date(2024, 5, 1))[0]["years"]["samvatsara_south"], "Krodhi")
        self.assertEqual(cal(DELHI, date(2025, 5, 1))[0]["years"]["samvatsara_south"], "Vishvavasu")
        self.assertEqual(cal(MUMBAI, date(1990, 5, 15))[0]["years"]["samvatsara_south"], "Pramoda")

    def test_samvatsara_cycle(self):
        n = [hc.year_info(0, date(y, 6, 1))["samvatsara_south_number"] for y in range(2020, 2090)]
        self.assertEqual(n[0], n[60])
        for a, b in zip(n, n[1:]):
            self.assertEqual(b, a % 60 + 1)


class TestRituAyana(PanchangTestCase):
    def test_ritu(self):
        rows = [(date(2026, 12, 1), "Hemanta"), (date(2026, 6, 11), "Grishma"), (date(2026, 8, 15), "Varsha"),
                (date(2026, 10, 15), "Sharad"), (date(2026, 2, 1), "Shishira"), (date(2026, 4, 20), "Vasanta")]
        for d, name in rows:
            c, _ = cal(DELHI, d)
            self.assertEqual((c["ritu"]["vedic"]["name"], c["ritu"]["drik"]["name"]), (name, name), d)

    def test_ayana(self):
        self.assertEqual(cal(DELHI, date(2026, 12, 1))[0]["ayana"]["vedic"], "Dakshinayana")
        self.assertEqual(cal(DELHI, date(2026, 2, 1))[0]["ayana"]["vedic"], "Uttarayana")
        a = cal(DELHI, date(2026, 12, 28))[0]["ayana"]
        self.assertEqual((a["vedic"], a["drik"]), ("Dakshinayana", "Uttarayana"))

    def test_flip_at_makar_sankranti(self):
        s = hc.sankrantis(E, astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz), astro.local_midnight_jd(date(2026, 2, 1), DELHI.tz))[0]
        self.assertEqual(s["sign_index"], 9)
        self.assertEqual(hc.ayana_info(E, s["jd"] - 0.01)["vedic"], "Dakshinayana")
        self.assertEqual(hc.ayana_info(E, s["jd"] + 0.01)["vedic"], "Uttarayana")


class TestSankranti(PanchangTestCase):
    def test_2026_dates(self):
        a, b = astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz), astro.local_midnight_jd(date(2027, 1, 1), DELHI.tz)
        got = {astro.SIGNS[s["sign_index"]]: astro.jd_to_dt(s["jd"], DELHI.tz) for s in hc.sankrantis(E, a, b)}
        expect = {"Makara": (1, 14), "Kumbha": (2, 13), "Meena": (3, 15), "Mesha": (4, 14), "Vrishabha": (5, 15), "Mithuna": (6, 15),
                  "Karka": (7, 16), "Simha": (8, 17), "Kanya": (9, 17), "Tula": (10, 17), "Vrischika": (11, 16), "Dhanu": (12, 16)}
        self.assertEqual(len(got), 12)
        for name, (m, d) in expect.items():
            self.assertEqual((got[name].month, got[name].day), (m, d), name)

    def test_sun_longitude_at_sankranti(self):
        a = astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz)
        for s in hc.sankrantis(E, a, a + 370):
            self.assertAlmostEqual(astro.wrap180(E.sun(s["jd"]) - s["sign_index"] * 30.0), 0.0, places=5)

    def test_spacing(self):
        a = astro.local_midnight_jd(date(2026, 1, 1), DELHI.tz)
        s = hc.sankrantis(E, a, a + 740)
        for x, y in zip(s, s[1:]):
            self.assertTrue(29.3 < y["jd"] - x["jd"] < 31.5)
            self.assertEqual((x["sign_index"] + 1) % 12, y["sign_index"])

    def test_last_sankranti_before(self):
        r = hc.last_sankranti_before(E, astro.local_midnight_jd(date(2026, 12, 1), DELHI.tz))
        self.assertEqual(astro.SIGNS[r["sign_index"]], "Vrischika")
        self.assertEqual(astro.jd_to_dt(r["jd"], DELHI.tz).date(), date(2026, 11, 16))


class TestRegionalSolar(PanchangTestCase):
    def _sd(self, loc, d):
        return hc.solar_dates(E, loc, OPT, d, astro.day_frame(d, loc, OPT))

    def test_new_year_day_one(self):
        for loc in (DELHI, MUMBAI):
            s13, s14, s15 = (self._sd(loc, date(2026, 4, k)) for k in (13, 14, 15))
            self.assertEqual((s14["tamil"]["month"], s14["tamil"]["day"]), ("Chithirai", 1))
            self.assertEqual(s13["tamil"]["month"], "Panguni")
            self.assertEqual((s14["malayalam"]["month"], s14["malayalam"]["day"]), ("Medam", 1))
            self.assertEqual((s14["odia"]["month"], s14["odia"]["day"]), ("Baisakha", 1))
            self.assertEqual(s14["bengali"]["month"], "Choitro")
            self.assertEqual((s15["bengali"]["month"], s15["bengali"]["day"]), ("Boishakh", 1))

    def test_year_numbers(self):
        s = self._sd(DELHI, date(2026, 12, 1))
        self.assertEqual((s["malayalam"]["kollam_year"], s["bengali"]["bangabda_year"]), (1202, 1433))

    def test_ranges(self):
        for k in range(0, 400, 3):
            t = self._sd(DELHI, date(2026, 1, 1) + timedelta(days=k))["tamil"]
            self.assertTrue(1 <= t["day"] <= 32, t)
            self.assertIn(t["month"], data.TAMIL_MONTH)

    def test_daily_increment(self):
        days = [self._sd(DELHI, date(2026, 12, 1) + timedelta(days=k))["tamil"]["day"] for k in range(12)]
        for a, b in zip(days, days[1:]):
            self.assertTrue(b == a + 1 or b <= 3, (a, b))


class TestFullDayRecord(PanchangTestCase):
    def test_summary_text(self):
        s = pdy.full_day(E, MUMBAI, OPT, date(2026, 12, 1))["summary"]
        for key in ("Tuesday 2026-12-01", "Kartika (amanta)", "Margashirsha (purnimanta)", "Krishna Ashtami", "Magha till 09:00", "Vaidhriti", "Rahu Kala 15:1"):
            self.assertIn(key, s)

    def test_sections(self):
        r = pdy.full_day(E, MUMBAI, OPT, date(2026, 12, 1))
        for k in ("date", "weekday", "location", "ayanamsa", "sun_moon", "panchang", "moon_sign", "calendar", "timings", "special", "summary"):
            self.assertIn(k, r)
        self.assertEqual((r["weekday"]["name"], r["weekday"]["lord"]), ("Tuesday", "Mars"))
        self.assertTrue(r["panchang"]["tithi"]["list"][0]["holds_at_sunrise"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
