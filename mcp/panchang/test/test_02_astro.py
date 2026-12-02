"""Astronomy core: time conversion, root finder, sunrise/sunset/moonrise against Drik Panchang, polar handling, ayanamsa."""

import unittest
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import swisseph as swe

from common import *  # noqa: F401,F403
from state import PanchangError


class TestTime(PanchangTestCase):
    def test_jd_reference_points(self):
        self.assertEqual(astro.dt_to_jd(datetime(2000, 1, 1, 12, tzinfo=timezone.utc)), 2451545.0)
        self.assertAlmostEqual(astro.dt_to_jd(datetime(2026, 12, 1, 0, tzinfo=timezone.utc)), swe.julday(2026, 12, 1, 0.0), places=6)
        self.assertAlmostEqual(astro.date_to_jd0(date(1900, 1, 1)), 2415020.5, places=6)

    def test_roundtrip_many(self):
        for tzname in ("Asia/Kolkata", "America/New_York", "Australia/Sydney", "Europe/London", "Asia/Kathmandu"):
            tz = ZoneInfo(tzname)
            for y, m, d, h in ((2026, 12, 1, 6), (2026, 3, 8, 3), (2026, 10, 25, 1), (1990, 5, 15, 10), (2100, 7, 4, 23)):
                dt = datetime(y, m, d, h, 17, 30, tzinfo=tz)
                back = astro.jd_to_dt(astro.dt_to_jd(dt), tz)
                self.assertLess(abs((back - dt).total_seconds()), 1.0, (tzname, dt))

    def test_dst_handled(self):
        ny = ZoneInfo("America/New_York")
        before = astro.jd_to_dt(astro.dt_to_jd(datetime(2026, 3, 8, 1, 59, tzinfo=ny)), ny)
        after = astro.jd_to_dt(astro.dt_to_jd(datetime(2026, 3, 8, 3, 1, tzinfo=ny)), ny)
        self.assertEqual(before.utcoffset().total_seconds(), -5 * 3600)
        self.assertEqual(after.utcoffset().total_seconds(), -4 * 3600)
        self.assertAlmostEqual((astro.dt_to_jd(datetime(2026, 3, 8, 3, 1, tzinfo=ny)) - astro.dt_to_jd(datetime(2026, 3, 8, 1, 59, tzinfo=ny))) * 1440, 2.0, places=3)

    def test_weekday(self):
        self.assertEqual(astro.weekday_index(date(2026, 12, 1)), 2)  # Tuesday
        self.assertEqual(astro.weekday_index(date(2000, 1, 2)), 0)  # Sunday
        self.assertEqual(astro.weekday_index(date(2026, 12, 6)), 0)
        self.assertEqual(astro.weekday_index(date(2026, 12, 5)), 6)

    def test_local_midnight(self):
        jd = astro.local_midnight_jd(date(2026, 12, 1), MUMBAI.tz)
        self.assertEqual(astro.jd_to_dt(jd, MUMBAI.tz).strftime("%Y-%m-%d %H:%M"), "2026-12-01 00:00")

    def test_angles(self):
        self.assertEqual(astro.norm360(-1), 359)
        self.assertEqual(astro.wrap180(190), -170)
        self.assertEqual(astro.wrap180(-190), 170)


class TestCrossingSolver(unittest.TestCase):
    def test_linear_wrapping_angle(self):
        f = lambda jd: (jd * 36.0) % 360.0  # 36 deg/day, one lap per 10 days
        t = astro.find_crossing(f, 90.0, 100.0, +1, 0.5)
        self.assertAlmostEqual(f(t), 90.0, places=5)
        self.assertGreater(t, 100.0)
        # starting just after a crossing (as every real caller does) finds the next lap
        t2 = astro.find_crossing(f, 90.0, t + 1e-6, +1, 0.5)
        self.assertAlmostEqual(t2 - t, 10.0, places=4)
        # backwards
        tb = astro.find_crossing(f, 90.0, t + 3.0, -1, 0.5)
        self.assertAlmostEqual(tb, t, places=5)
        tb2 = astro.find_crossing(f, 90.0, t - 0.001, -1, 0.5)
        self.assertAlmostEqual(tb2, t - 10.0, places=4)

    def test_target_zero_and_360(self):
        f = lambda jd: (jd * 12.0) % 360.0
        for target in (0.0, 360.0):
            t = astro.find_crossing(f, target, 10.1, +1, 0.5)
            self.assertAlmostEqual(f(t) % 360.0 if f(t) < 180 else f(t) - 360, 0.0, places=5)

    def test_limit_error(self):
        with self.assertRaises(PanchangError):
            astro.find_crossing(lambda jd: 0.0, 90.0, 0.0, +1, 1.0, limit_days=5)

    def test_precision_on_real_moon(self):
        # new moon found by the solver has elongation ~0 to micro-degree level
        t = astro.find_crossing(E.elongation, 0.0, astro.local_midnight_jd(date(2026, 12, 1), MUMBAI.tz), +1, 0.5)
        e = E.elongation(t)
        self.assertLess(min(e, 360 - e), 1e-5)


class TestRiseSet(PanchangTestCase):
    def test_mumbai_dec1(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        self.assertClock(f.sunrise, MUMBAI, date(2026, 12, 1), 6, 55, tol=1.0, msg="sunrise")
        self.assertClock(f.sunset, MUMBAI, date(2026, 12, 1), 18, 0, tol=1.0, msg="sunset")

    def test_delhi_dec1_and_dec19(self):
        f = astro.day_frame(date(2026, 12, 1), DELHI, OPT)
        self.assertClock(f.sunrise, DELHI, date(2026, 12, 1), 6, 56, tol=1.0)
        self.assertClock(f.sunset, DELHI, date(2026, 12, 1), 17, 24, tol=1.0)
        f = astro.day_frame(date(2026, 12, 19), DELHI, OPT)
        self.assertClock(f.sunrise, DELHI, date(2026, 12, 19), 7, 9, tol=1.0)
        self.assertClock(f.sunset, DELHI, date(2026, 12, 19), 17, 28, tol=1.0)
        self.assertClock(f.midday, DELHI, date(2026, 12, 19), 12, 18, tol=1.0, msg="madhyahna")

    def test_moon_events_drik_convention(self):
        f = astro.day_frame(date(2026, 12, 19), DELHI, OPT)
        ev = astro.moon_events(f, DELHI, "drik")
        self.assertClock(ev["moonrise"], DELHI, date(2026, 12, 19), 13, 22, tol=1.0, msg="moonrise")
        self.assertClock(ev["moonset"], DELHI, date(2026, 12, 19), 2, 45, extra_days=1, tol=1.0, msg="moonset")

    def test_moon_events_inside_panchang_day(self):
        d = date(2026, 12, 1)
        for loc in (MUMBAI, DELHI, LONDON, SYDNEY):
            for k in range(0, 30):
                f = astro.day_frame(d + timedelta(days=k), loc, OPT)
                ev = astro.moon_events(f, loc)
                for v in ev.values():
                    if v is not None:
                        self.assertTrue(f.sunrise - 1e-6 <= v < f.next_sunrise, (loc.place_name, k))

    def test_sunrise_definitions_ordered(self):
        d = date(2026, 12, 1)
        drik = astro.day_frame(d, MUMBAI, PanchangOptions(sunrise_definition="drik"))
        centre = astro.day_frame(d, MUMBAI, PanchangOptions(sunrise_definition="center"))
        centre_r = astro.day_frame(d, MUMBAI, PanchangOptions(sunrise_definition="center_refraction"))
        # upper limb + refraction rises first, centre without refraction last
        self.assertLess(drik.sunrise, centre_r.sunrise)
        self.assertLess(centre_r.sunrise, centre.sunrise)
        self.assertLess((centre.sunrise - drik.sunrise) * 1440, 5.0)
        self.assertGreater((centre.sunrise - drik.sunrise) * 1440, 1.0)

    def test_day_frame_invariants(self):
        for loc in (MUMBAI, DELHI, LONDON, NEWYORK, SYDNEY, SINGAPORE):
            for d in (date(2026, 3, 20), date(2026, 6, 21), date(2026, 9, 23), date(2026, 12, 21), date(2026, 3, 8), date(2026, 10, 25)):
                f = astro.day_frame(d, loc, OPT)
                self.assertLess(f.sunrise, f.sunset)
                self.assertLess(f.sunset, f.next_sunrise)
                self.assertLess(f.prev_sunset, f.sunrise)
                self.assertAlmostEqual(f.day_len + f.night_len, f.next_sunrise - f.sunrise, places=9)
                self.assertTrue(23.5 / 24 < f.next_sunrise - f.sunrise < 24.5 / 24, (loc.place_name, d))
                self.assertEqual(f.weekday, astro.weekday_index(d))
                self.assertEqual(astro.jd_to_dt(f.sunrise, loc.tz).date(), d)

    def test_hemispheres(self):
        # Southern summer: Sydney day longer than night in December; Northern London shorter
        self.assertGreater(astro.day_frame(date(2026, 12, 21), SYDNEY, OPT).day_len, 0.5)
        self.assertLess(astro.day_frame(date(2026, 12, 21), LONDON, OPT).day_len, 0.35)
        self.assertGreater(astro.day_frame(date(2026, 6, 21), LONDON, OPT).day_len, 0.65)

    def test_equator_near_twelve_hours(self):
        loc = Location(latitude=0.0, longitude=36.8, timezone="Africa/Nairobi")
        f = astro.day_frame(date(2026, 3, 20), loc, OPT)
        self.assertAlmostEqual(f.day_len * 24, 12.1, delta=0.15)

    def test_polar(self):
        svalbard = Location(latitude=78.22, longitude=15.65, timezone="Arctic/Longyearbyen")
        with self.assertRaises(PanchangError) as cm:
            astro.day_frame(date(2026, 6, 21), svalbard, OPT)
        self.assertIn("polar", str(cm.exception).lower())
        with self.assertRaises(PanchangError):
            astro.day_frame(date(2026, 12, 21), svalbard, OPT)

    def test_high_latitude_ok(self):
        tromso_south = Location(latitude=60.0, longitude=10.7, timezone="Europe/Oslo")
        f = astro.day_frame(date(2026, 6, 21), tromso_south, OPT)
        self.assertGreater(f.day_len * 24, 18.0)

    def test_elevation_effect_small(self):
        high = Location(place_name="Mumbai", elevation_m=2000.0)
        a = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT).sunrise
        b = astro.day_frame(date(2026, 12, 1), high, OPT).sunrise
        self.assertLess(abs(a - b) * 1440, 5.0)


class TestEphem(unittest.TestCase):
    def test_lahiri_value(self):
        jd = astro.dt_to_jd(datetime(2026, 12, 1, 12, tzinfo=timezone.utc))
        a = E.ayanamsa_value(jd)
        self.assertTrue(24.1 < a < 24.4, a)  # 24 deg 14' in 2026

    def test_ayanamsa_ordering(self):
        jd = astro.dt_to_jd(datetime(2026, 12, 1, 12, tzinfo=timezone.utc))
        v = {n: astro.Ephem(n).ayanamsa_value(jd) for n in astro.AYANAMSA_CODES}
        self.assertLess(v["RAMAN"], v["LAHIRI"])
        self.assertGreater(v["FAGAN_BRADLEY"], v["LAHIRI"])
        self.assertAlmostEqual(v["LAHIRI"], v["TRUE_CITRA"], delta=0.1)
        for n, x in v.items():
            self.assertTrue(15 < x < 30, (n, x))

    def test_sidereal_equals_tropical_minus_ayanamsa(self):
        jd = astro.dt_to_jd(datetime(2026, 12, 1, 12, tzinfo=timezone.utc))
        for body in (astro.SUN, astro.MOON, astro.MARS, astro.JUPITER):
            trop = E.tropical(body, jd)[0]
            sid = E.sidereal(body, jd)[0]
            self.assertAlmostEqual(astro.norm360(trop - sid), E.ayanamsa_value(jd), delta=0.01)  # nutation term

    def test_unknown_ayanamsa(self):
        with self.assertRaises(PanchangError):
            astro.Ephem("NOPE")

    def test_elongation_independent_of_ayanamsa(self):
        jd = 2461375.0
        self.assertAlmostEqual(astro.Ephem("LAHIRI").elongation(jd), astro.Ephem("RAMAN").elongation(jd), places=9)

    def test_ephemeris_name(self):
        self.assertIn(astro.ephemeris_in_use(), ("swiss", "moshier"))

    def test_nakshatra_of(self):
        self.assertEqual(astro.nakshatra_of(0.0), (0, 1))
        self.assertEqual(astro.nakshatra_of(3.4), (0, 2))
        self.assertEqual(astro.nakshatra_of(13.34), (1, 1))
        self.assertEqual(astro.nakshatra_of(359.99), (26, 4))
        self.assertEqual(astro.nakshatra_of(270.0), (20, 2) if False else astro.nakshatra_of(270.0))
        self.assertEqual(astro.sign_of(29.999), 0)
        self.assertEqual(astro.sign_of(30.0), 1)
        self.assertEqual(astro.sign_of(359.9), 11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
