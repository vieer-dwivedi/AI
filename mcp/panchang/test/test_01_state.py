"""State models, gazetteer, date parsing."""

import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from common import *  # noqa: F401,F403
from places import known_places, lookup_place
from state import Location, PanchangError, PanchangOptions, date_range, parse_date, parse_datetime


class TestLocation(unittest.TestCase):
    def test_place_name_only(self):
        loc = Location(place_name="Mumbai")
        self.assertAlmostEqual(loc.latitude, 19.076, places=2)
        self.assertAlmostEqual(loc.longitude, 72.8777, places=3)
        self.assertEqual(loc.timezone, "Asia/Kolkata")
        self.assertEqual(loc.resolved_from, "gazetteer")

    def test_plain_string_accepted(self):
        self.assertEqual(Location.model_validate("Pune").timezone, "Asia/Kolkata")

    def test_aliases_and_suffixes(self):
        for name in ("Bombay", "mumbai", "MUMBAI", "Mumbai, India", "Mumbai, Maharashtra, India"):
            self.assertEqual(Location(place_name=name).latitude, Location(place_name="Mumbai").latitude, name)
        self.assertEqual(Location(place_name="Calcutta").timezone, "Asia/Kolkata")
        self.assertEqual(Location(place_name="Delhi").latitude, Location(place_name="New Delhi").latitude)
        self.assertEqual(Location(place_name="Goa").latitude, Location(place_name="Panaji").latitude)

    def test_overseas(self):
        self.assertEqual(Location(place_name="Edison, NJ, USA").timezone, "America/New_York")
        self.assertEqual(Location(place_name="London").timezone, "Europe/London")
        self.assertEqual(Location(place_name="Sydney").timezone, "Australia/Sydney")
        self.assertEqual(Location(place_name="Singapore").timezone, "Asia/Singapore")
        self.assertEqual(Location(place_name="Kathmandu").timezone, "Asia/Kathmandu")

    def test_gazetteer_size_and_sanity(self):
        names = known_places()
        self.assertGreater(len(names), 150)
        for n in names:
            name, lat, lon = lookup_place(n)
            self.assertTrue(-90 <= lat <= 90 and -180 <= lon <= 180, n)
            Location(place_name=n)  # every entry resolves to a timezone

    def test_indian_places_in_india(self):
        # every Indian pilgrimage/metro entry must fall in India's bounding box and the Kolkata zone
        for n in ("Ujjain", "Varanasi", "Ayodhya", "Dwarka", "Puri", "Tirupati", "Haridwar", "Rameswaram", "Shirdi"):
            loc = Location(place_name=n)
            self.assertTrue(6 < loc.latitude < 36 and 68 < loc.longitude < 98, n)
            self.assertEqual(loc.timezone, "Asia/Kolkata", n)

    def test_coordinates_find_timezone(self):
        self.assertEqual(Location(latitude=51.5, longitude=-0.12).timezone, "Europe/London")
        loc = Location(latitude=19.07, longitude=72.87)
        self.assertEqual(loc.place_name, "19.0700, 72.8700")

    def test_explicit_timezone_and_offset(self):
        loc = Location(latitude=19.07, longitude=72.87, timezone="Asia/Kolkata")
        self.assertIsInstance(loc.tz, ZoneInfo)
        loc2 = Location(latitude=0.0, longitude=-30.0, timezone_offset_hours=-2.0)  # mid-Atlantic
        self.assertIsNotNone(loc2.tz)

    def test_errors(self):
        with self.assertRaises(ValueError) as cm:
            Location(place_name="Atlantis")
        self.assertIn("gazetteer", str(cm.exception))
        with self.assertRaises(ValueError):
            Location(latitude=19.0)  # longitude missing
        with self.assertRaises(ValueError):
            Location()
        with self.assertRaises(ValueError):
            Location(latitude=91.0, longitude=0)
        with self.assertRaises(ValueError):
            Location(latitude=10, longitude=200)
        with self.assertRaises(ValueError):
            Location(latitude=19.0, longitude=72.0, timezone="Not/AZone")
        with self.assertRaises(ValueError):
            Location(place_name="Mumbai", surprise=1)  # extra fields are rejected

    def test_summary_and_fingerprint(self):
        a, b = Location(place_name="Mumbai"), Location(place_name="Bombay")
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertNotEqual(a.fingerprint(), Location(place_name="Pune").fingerprint())
        s = a.summary()
        self.assertEqual(set(s), {"place", "latitude", "longitude", "timezone", "elevation_m"})


class TestOptions(unittest.TestCase):
    def test_defaults(self):
        o = PanchangOptions()
        self.assertEqual((o.ayanamsa, o.month_system, o.sunrise_definition), ("LAHIRI", "amanta", "drik"))

    def test_ayanamsa_normalisation(self):
        self.assertEqual(PanchangOptions(ayanamsa="lahiri").ayanamsa, "LAHIRI")
        self.assertEqual(PanchangOptions(ayanamsa="Krishnamurti").ayanamsa, "KP")
        self.assertEqual(PanchangOptions(ayanamsa="fagan-bradley").ayanamsa, "FAGAN_BRADLEY")
        self.assertEqual(PanchangOptions(ayanamsa="true citra").ayanamsa, "TRUE_CITRA")

    def test_invalid(self):
        for bad in ({"ayanamsa": "nonsense"}, {"month_system": "solar"}, {"sunrise_definition": "x"}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                PanchangOptions(**bad)


class TestDates(unittest.TestCase):
    def test_parse_date(self):
        tz = ZoneInfo("Asia/Kolkata")
        self.assertEqual(parse_date("2026-12-01", tz), date(2026, 12, 1))
        self.assertEqual(parse_date("2026-1-5", tz), date(2026, 1, 5))
        self.assertEqual(parse_date("2026-12-01T23:59:00", tz), date(2026, 12, 1))
        self.assertEqual(parse_date(None, tz), datetime.now(tz).date())
        self.assertEqual(parse_date("", tz), datetime.now(tz).date())
        for bad in ("01/12/2026", "2026-13-01", "yesterday", "2026-02-30"):
            with self.assertRaises(PanchangError):
                parse_date(bad, tz)

    def test_parse_datetime(self):
        tz = ZoneInfo("Asia/Kolkata")
        dt = parse_datetime("2026-12-01T10:30", tz)
        self.assertEqual((dt.hour, dt.minute, dt.utcoffset().total_seconds()), (10, 30, 19800))
        self.assertEqual(parse_datetime("2026-12-01 10:30:15", tz).second, 15)
        self.assertEqual(parse_datetime("2026-12-01", tz).hour, 12)  # date only = local noon
        utc = parse_datetime("2026-12-01T00:00:00Z", tz)
        self.assertEqual((utc.hour, utc.minute), (5, 30))  # converted to local time
        with self.assertRaises(PanchangError):
            parse_datetime("noon", tz)

    def test_date_range(self):
        self.assertEqual(len(date_range(date(2026, 1, 1), date(2026, 1, 31), 31)), 31)
        with self.assertRaises(PanchangError):
            date_range(date(2026, 1, 2), date(2026, 1, 1), 10)
        with self.assertRaises(PanchangError):
            date_range(date(2026, 1, 1), date(2026, 12, 31), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
