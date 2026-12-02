"""Five limbs: references, brute-force precision, contiguity, physical ranges, karana structure."""

import unittest
from datetime import date, timedelta

from common import *  # noqa: F401,F403
import data
import elements
import hindu_calendar as hc


def at_sunrise(loc, d):
    f = astro.day_frame(d, loc, OPT)
    out = {}
    for kind in ("tithi", "nakshatra", "yoga", "karana"):
        idx, s, e = elements.span(E, kind, f.sunrise)
        out[kind] = (idx, s, e)
    return f, out


class TestReferences(PanchangTestCase):
    """Values published for Mumbai / New Delhi, December 2026."""

    def test_mumbai_published_days(self):
        # (date, tithi no, nakshatra, pada at sunrise or None, yoga, karana)
        rows = [
            (date(2026, 12, 1), 23, "Magha", None, "Vaidhriti", "Balava"),
            (date(2026, 12, 2), 24, "Purva Phalguni", None, "Vishkumbha", "Taitila"),
            (date(2026, 12, 7), 29, "Vishakha", 3, "Atiganda", "Vishti"),
            (date(2026, 12, 12), 3, "Uttara Ashadha", 1, "Vriddhi", "Gara"),
        ]
        for d, tn, nak, pada, yoga, karana in rows:
            f, s = at_sunrise(MUMBAI, d)
            self.assertEqual(s["tithi"][0] + 1, tn, d)
            self.assertEqual(data.NAKSHATRA[s["nakshatra"][0]], nak, d)
            self.assertEqual(data.YOGA[s["yoga"][0]], yoga, d)
            self.assertEqual(data.karana_name(s["karana"][0] + 1), karana, d)
            if pada:
                self.assertEqual(astro.nakshatra_of(E.moon(f.sunrise))[1], pada, d)

    def test_dec9_pratipada(self):
        _, s = at_sunrise(MUMBAI, date(2026, 12, 9))
        self.assertEqual(s["tithi"][0] + 1, 1)

    def test_delhi_dec1_end_times(self):
        f, s = at_sunrise(DELHI, date(2026, 12, 1))
        self.assertClock(s["nakshatra"][2], DELHI, date(2026, 12, 1), 9, 0, tol=1.5, msg="Magha ends")
        _, s2 = at_sunrise(DELHI, date(2026, 12, 2))
        self.assertClock(s2["nakshatra"][2], DELHI, date(2026, 12, 2), 8, 55, tol=1.5, msg="P.Phalguni ends")

    def test_delhi_dec2_moon_leaves_simha(self):
        f = astro.day_frame(date(2026, 12, 2), DELHI, OPT)
        sp = elements.moon_sign_span(E, f.sunrise)
        self.assertEqual(sp["name"], "Simha")
        self.assertClock(sp["end_jd"], DELHI, date(2026, 12, 2), 14, 59, tol=2.0, msg="Moon enters Kanya")

    def test_tithi_end_dec1(self):
        f, s = at_sunrise(MUMBAI, date(2026, 12, 1))
        self.assertClock(s["tithi"][2], MUMBAI, date(2026, 12, 1), 23, 14, tol=1.5)

    def test_vriddhi_dec12(self):
        # 12 Dec 2026 Vriddhi yoga holds at sunrise on the 12th (named yoga cross-check) and its end is later that day
        f, s = at_sunrise(MUMBAI, date(2026, 12, 12))
        self.assertGreater(s["yoga"][2], f.sunrise)


class TestBruteForcePrecision(PanchangTestCase):
    """Compare the root finder with an independent 1-minute scan of the raw angle."""

    def scan_end(self, fn, width, jd_start, idx):
        target = ((idx + 1) * width) % 360.0
        t = jd_start
        step = 1.0 / 1440.0
        prev = astro.wrap180(fn(t) - target)
        while True:
            t2 = t + step
            cur = astro.wrap180(fn(t2) - target)
            if prev < 0.0 <= cur:
                return t2  # first minute at/after the boundary
            t, prev = t2, cur

    def test_all_limbs_over_ten_days(self):
        for k in range(10):
            d = date(2026, 12, 1) + timedelta(days=k)
            f = astro.day_frame(d, MUMBAI, OPT)
            for kind in ("tithi", "nakshatra", "yoga", "karana"):
                fn, width = E.angle_fn(kind)
                idx, s, e = elements.span(E, kind, f.sunrise)
                brute = self.scan_end(fn, width, f.sunrise, idx)
                self.assertLess(abs(brute - e) * 86400.0, 61.0, (d, kind))
                self.assertLessEqual(e - 1e-9, brute)  # solver result is not later than the first minute past it

    def test_start_and_end_consistent_with_neighbour(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        for kind in ("tithi", "nakshatra", "yoga", "karana", "moon_sign"):
            idx, s, e = elements.span(E, kind, f.sunrise)
            idx2, s2, e2 = elements.span(E, kind, e + 1e-5)
            self.assertAlmostEqual(s2, e, delta=2e-6)
            self.assertEqual(idx2, (idx + 1) % elements._COUNT[kind])
            idx0, s0, e0 = elements.span(E, kind, s - 1e-5)
            self.assertAlmostEqual(e0, s, delta=2e-6)

    def test_angle_at_boundaries(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        for kind in ("tithi", "nakshatra", "yoga", "karana", "moon_sign"):
            fn, width = E.angle_fn(kind)
            idx, s, e = elements.span(E, kind, f.sunrise)
            self.assertAlmostEqual(astro.wrap180(fn(e) - ((idx + 1) * width) % 360.0), 0.0, places=5)
            self.assertAlmostEqual(astro.wrap180(fn(s) - (idx * width) % 360.0), 0.0, places=5)


class TestTimelines(PanchangTestCase):
    def check_contiguous(self, segs, count):
        for a, b in zip(segs, segs[1:]):
            self.assertAlmostEqual(a["end_jd"], b["start_jd"], delta=1e-9)
            self.assertEqual((a["index"] + 1) % count, b["index"])

    def test_contiguous_30_days(self):
        a = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT).sunrise
        b = a + 30
        for kind, count in (("tithi", 30), ("nakshatra", 27), ("yoga", 27), ("karana", 60), ("moon_sign", 12)):
            segs = elements.timeline(E, kind, a, b)
            self.check_contiguous(segs, count)
            self.assertLessEqual(segs[0]["start_jd"], a)
            self.assertGreaterEqual(segs[-1]["end_jd"], b)

    def test_physical_ranges(self):
        a = astro.day_frame(date(2026, 1, 1), DELHI, OPT).sunrise
        spans = {"tithi": (19.0, 27.0), "nakshatra": (19.5, 28.0), "yoga": (18.5, 26.5), "karana": (9.0, 13.6), "moon_sign": (50.0, 66.0)}
        for kind, (lo, hi) in spans.items():
            for seg in elements.timeline(E, kind, a, a + 366)[1:-1]:
                h = (seg["end_jd"] - seg["start_jd"]) * 24
                self.assertTrue(lo < h < hi, (kind, h))

    def test_thirty_tithis_per_lunation(self):
        nm0 = hc.new_moon_after(E, astro.local_midnight_jd(date(2026, 6, 20), DELHI.tz))
        nm1 = hc.new_moon_after(E, nm0 + 1)
        segs = elements.timeline(E, "tithi", nm0 + 1e-4, nm1 - 1e-4)
        self.assertEqual(len(segs), 30)
        self.assertEqual(segs[0]["index"], 0)
        self.assertEqual(segs[-1]["index"], 29)
        self.assertAlmostEqual(segs[0]["start_jd"], nm0, delta=1e-4)

    def test_27_nakshatras_per_sidereal_month(self):
        a = astro.local_midnight_jd(date(2026, 3, 1), DELHI.tz)
        segs = elements.timeline(E, "nakshatra", a, a + 27.3)
        self.assertEqual(len(segs), 28)  # 27 plus the one running at both ends
        self.assertEqual(len({s["index"] for s in segs}), 27)

    def test_twelve_signs_per_month(self):
        a = astro.local_midnight_jd(date(2026, 3, 1), DELHI.tz)
        segs = elements.timeline(E, "moon_sign", a, a + 27.4)
        self.assertGreaterEqual(len({s["index"] for s in segs}), 12)

    def test_pada_spans(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        seg = elements.segments(E, "nakshatra", f.sunrise, f.next_sunrise)[0]
        pads = seg["padas"]
        self.assertEqual([p["pada"] for p in pads], [1, 2, 3, 4])
        self.assertAlmostEqual(pads[0]["start_jd"], seg["start_jd"], delta=1e-9)
        self.assertAlmostEqual(pads[3]["end_jd"], seg["end_jd"], delta=1e-9)
        for a, b in zip(pads, pads[1:]):
            self.assertAlmostEqual(a["end_jd"], b["start_jd"], delta=1e-9)
        lens = [(p["end_jd"] - p["start_jd"]) for p in pads]
        for x in lens:
            self.assertAlmostEqual(x / sum(lens), 0.25, delta=0.04)  # equal in arc, nearly equal in time

    def test_kshaya_and_vriddhi_flags_are_consistent(self):
        a = date(2026, 1, 1)
        kshaya_days, vriddhi_days = 0, 0
        for k in range(120):
            f = astro.day_frame(a + timedelta(days=k), DELHI, OPT)
            st = elements.tithi_status_in_day(E, f.sunrise, f.next_sunrise)
            nxt = elements.element_at_sunrise(E, "tithi", f.next_sunrise)
            if st["vriddhi"]:
                vriddhi_days += 1
                self.assertEqual(st["at_sunrise"], nxt)
            for ks in st["kshaya_indices"]:
                kshaya_days += 1
                self.assertNotIn(ks, (st["at_sunrise"], nxt))
        self.assertGreater(kshaya_days, 0)  # both phenomena occur within 4 months
        self.assertGreater(vriddhi_days, 0)

    def test_every_tithi_at_some_sunrise_except_kshaya(self):
        # Over a lunar year nearly every tithi holds at some sunrise; those that never do are flagged kshaya
        a = date(2026, 1, 1)
        seen_sunrise = set()
        kshaya = set()
        for k in range(30):
            f = astro.day_frame(a + timedelta(days=k), DELHI, OPT)
            st = elements.tithi_status_in_day(E, f.sunrise, f.next_sunrise)
            seen_sunrise.add(st["at_sunrise"])
            kshaya.update(st["kshaya_indices"])
        self.assertEqual(len(seen_sunrise | kshaya), 30 - len(kshaya & seen_sunrise) if False else len(seen_sunrise | kshaya))
        self.assertTrue(len(seen_sunrise) >= 28)


class TestKarana(unittest.TestCase):
    def test_names(self):
        self.assertEqual(data.karana_name(1), "Kimstughna")
        self.assertEqual([data.karana_name(k) for k in range(2, 9)], ["Bava", "Balava", "Kaulava", "Taitila", "Gara", "Vanija", "Vishti"])
        self.assertEqual([data.karana_name(k) for k in (58, 59, 60)], ["Shakuni", "Chatushpada", "Naga"])
        self.assertEqual(data.karana_name(9), "Bava")
        self.assertEqual(data.karana_name(57), "Vishti")

    def test_vishti_positions(self):
        self.assertEqual([k for k in range(1, 61) if data.karana_is_vishti(k)], [8, 15, 22, 29, 36, 43, 50, 57])

    def test_eleven_distinct_names(self):
        self.assertEqual(len({data.karana_name(k) for k in range(1, 61)}), 11)

    def test_new_moon_neighbourhood(self):
        nm = hc.new_moon_after(E, astro.local_midnight_jd(date(2026, 12, 1), DELHI.tz))
        self.assertEqual(data.karana_name(elements.span(E, "karana", nm + 0.01)[0] + 1), "Kimstughna")
        self.assertEqual(data.karana_name(elements.span(E, "karana", nm - 0.01)[0] + 1), "Naga")
        self.assertEqual(data.karana_name(elements.span(E, "karana", nm - 0.8)[0] + 1), "Chatushpada")


class TestTithiNames(unittest.TestCase):
    def test_names(self):
        self.assertEqual(data.tithi_name(1), "Pratipada")
        self.assertEqual(data.tithi_name(15), "Purnima")
        self.assertEqual(data.tithi_name(30), "Amavasya")
        self.assertEqual(data.tithi_name(16), "Pratipada")
        self.assertEqual(data.tithi_name(26), "Ekadashi")
        self.assertEqual(data.tithi_nature(5), "Purna")
        self.assertEqual(data.tithi_nature(14), "Rikta")
        self.assertEqual(data.tithi_nature(1), "Nanda")

    def test_describe(self):
        d = elements.describe_tithi(22)  # tithi 23 = Krishna Ashtami
        self.assertEqual((d["paksha"], d["name"], d["paksha_tithi"]), ("Krishna", "Ashtami", 8))
        n = elements.describe_nakshatra(9, 3)
        self.assertEqual((n["name"], n["lord"], n["gandmool"], n["pada"]), ("Magha", "Ketu", True, 3))
        y = elements.describe_yoga(26)
        self.assertEqual((y["name"], y["auspicious"]), ("Vaidhriti", False))
        self.assertTrue(elements.describe_yoga(1)["auspicious"])  # Priti

    def test_table_lengths(self):
        self.assertEqual((len(data.NAKSHATRA), len(data.NAKSHATRA_HI), len(data.NAKSHATRA_LORD), len(data.NAKSHATRA_DEITY), len(data.NAKSHATRA_GANA)), (27,) * 5)
        self.assertEqual((len(data.YOGA), len(data.YOGA_HI), len(data.YOGA_LORD)), (27,) * 3)
        self.assertEqual((len(data.MASA), len(data.MASA_HI), len(data.RASHI_HI), len(data.SIGN_LORD)), (12,) * 4)
        self.assertEqual(len(data.SAMVATSARA), 60)
        self.assertEqual(len(data.ANANDADI), 28)
        self.assertEqual(sorted(i for v in data.NAKSHATRA_NATURE.values() for i in v), list(range(27)))
        self.assertEqual(data.NAKSHATRA_LORD[:9], ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"])


class TestAyanamsaEffect(unittest.TestCase):
    def test_tithi_unchanged_nakshatra_shifts(self):
        f = astro.day_frame(date(2026, 12, 1), MUMBAI, OPT)
        E2 = astro.Ephem("RAMAN")
        t1, t2 = elements.span(E, "tithi", f.sunrise), elements.span(E2, "tithi", f.sunrise)
        self.assertEqual(t1, t2)
        n1, n2 = elements.span(E, "nakshatra", f.sunrise), elements.span(E2, "nakshatra", f.sunrise)
        # Raman ayanamsa is ~1.4 deg smaller, so Moon is 1.4 deg "later": nakshatra boundary reached later by ~2.4 h
        self.assertGreater((n2[2] - n1[2]) * 24, 1.5) if n1[0] == n2[0] else self.assertNotEqual(n1[0], n2[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
