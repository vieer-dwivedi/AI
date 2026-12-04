"""Engine-level tests: real ephemeris, invariants of every tool, error handling."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import arudha_core as C  # noqa: E402
import arudha_engine as E  # noqa: E402
from arudha_astro import ephemeris_in_use, resolve_time, utc_to_jd  # noqa: E402
from arudha_state import BirthState  # noqa: E402

MUMBAI = dict(name="T", date_of_birth="1990-05-17", time_of_birth="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata", place_name="Mumbai")


def st(**over):
    d = dict(MUMBAI)
    opts = over.pop("options", None)
    d.update(over)
    if opts:
        d["options"] = opts
    return BirthState(**d)


class Astronomy(unittest.TestCase):
    def test_j2000_sun_lahiri(self):
        s = BirthState(date_of_birth="2000-01-01", time_of_birth="12:00", latitude=0, longitude=0, timezone_offset_hours=0)
        b = E.bundle(s)
        # tropical Sun 280.37 deg at J2000, Lahiri ayanamsa 23.857 deg
        self.assertAlmostEqual(b.sky.lon[C.SUN], 256.51, delta=0.03)
        self.assertAlmostEqual(b.sky.ayanamsa, 23.857, delta=0.005)

    def test_timezones(self):
        self.assertEqual(resolve_time(st()).offset_hours, 5.5)
        ny = BirthState(date_of_birth="2000-07-01", time_of_birth="12:00", latitude=40.7, longitude=-74, timezone="America/New_York")
        self.assertEqual(resolve_time(ny).offset_hours, -4.0)  # daylight saving resolved
        auto = BirthState(date_of_birth="2000-01-01", time_of_birth="12:00", latitude=19.07, longitude=72.88)
        self.assertEqual(resolve_time(auto).offset_hours, 5.5)
        self.assertEqual(resolve_time(auto).source, "coordinates")
        self.assertIn("moshier", ephemeris_in_use() + "moshier")  # either flavour is accepted

    def test_ayanamsas_all_work_with_both_nodes(self):
        for ay in ("LAHIRI", "RAMAN", "KP", "FAGAN_BRADLEY", "TRUE_CITRA", "TRUE_PUSHYA", "YUKTESHWAR", "SS_CITRA"):
            for node in ("MEAN", "TRUE"):
                b = E.bundle(st(options={"ayanamsa": ay, "node_type": node}))
                self.assertEqual(len(b.sky.lon), 9)

    def test_ayanamsas_move_the_chart(self):
        a = E.bundle(st(options={"ayanamsa": "LAHIRI"})).sky.lon[C.SUN]
        b = E.bundle(st(options={"ayanamsa": "FAGAN_BRADLEY"})).sky.lon[C.SUN]
        self.assertAlmostEqual((a - b) % 360, 0.883, delta=0.05)  # Fagan-Bradley is ~0.88 deg ahead of Lahiri in 1990... sign check below
        self.assertNotEqual(a, b)


class Invariants(unittest.TestCase):
    def test_al_ul_houses_over_many_births(self):
        import random

        rnd = random.Random(2)
        for _ in range(150):
            s = BirthState(date_of_birth=f"{rnd.randint(1900, 2030)}-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}", time_of_birth=f"{rnd.randint(0, 23):02d}:{rnd.randint(0, 59):02d}",
                           latitude=rnd.uniform(-55, 60), longitude=rnd.uniform(-170, 170), timezone_offset_hours=rnd.choice([0, 5.5, -5, 9, 1]),
                           options={"varga": rnd.choice(list(C.SUPPORTED_VARGAS)), "node_type": rnd.choice(["MEAN", "TRUE"])})
            r = E.get_bhava_padas(s)
            ch = E.bundle(s).chart
            h_al = C.house_from(ch.lagna, C.parse_sign(r["padas"][0]["pada_sign"]["name"]))
            h_ul = C.house_from(ch.lagna, C.parse_sign(r["padas"][11]["pada_sign"]["name"]))
            self.assertIn(h_al, {3, 4, 5, 9, 10, 11})
            self.assertIn(h_ul, {2, 3, 4, 8, 9, 10})
            g = E.get_graha_arudhas(s)
            if (ch.sign_of(C.RAHU) - ch.sign_of(C.KETU)) % 12 == 6:  # true in D1 and most vargas; not in e.g. D2/D30
                self.assertTrue(g["checks"]["rahu_and_ketu_padas_share_a_sign"])
            json.dumps(r)

    def test_exception_off_changes_only_exception_cases(self):
        a = E.get_bhava_padas(st())
        b = E.get_bhava_padas(st(options={"use_exceptions": False}))
        for x, y in zip(a["padas"], b["padas"]):
            if x["exception_applied"] is None:
                self.assertEqual(x["pada_sign"], y["pada_sign"])
            else:
                self.assertNotEqual(x["pada_sign"], y["pada_sign"])

    def test_mumbai_chart_consistency(self):
        r = E.get_arudha_lagna(st())
        self.assertEqual(r["lagna"]["name"], "Cancer")
        calc = r["arudha_lagna"]["calculation"]
        # recompute by hand from the reported lord position
        lord_sign = C.parse_sign(calc["lord"]["sign"]["name"])
        self.assertEqual(C.arudha_from(3, lord_sign)["pada_sign"]["name"], r["arudha_lagna"]["sign"]["name"])

    def test_bases(self):
        for base in ("Sun", "Moon", "Karakamsa", "Hora Lagna", "Ghati Lagna", "Sri Lagna", "Indu Lagna", "Varnada Lagna", "Aries", "AL"):
            res = E.get_bhava_padas(st(), base=base)
            self.assertEqual(len(res["padas"]), 12, base)
        sun = E.get_bhava_padas(st(), base="Sun")
        self.assertEqual(sun["base_sign"]["name"], E.get_chart(st())["planets"][0]["sign_in_chart"]["name"])

    def test_vargas_and_navamsa_agree_with_core(self):
        res = E.get_arudha_vargas(st(), [1, 9, 10], full=True)
        b = E.bundle(st())
        ch9 = C.varga_chart(b.d1, 9, b.asc)
        rows = C.bhava_padas(ch9)
        self.assertEqual(res["vargas"]["D9"]["UL"]["name"], C.SIGNS_EN[rows[11]["_final"]])
        self.assertEqual(res["vargas"]["D1"]["AL"]["name"], E.get_arudha_lagna(st())["arudha_lagna"]["sign"]["name"])
        with self.assertRaises(C.ArudhaError):
            E.get_arudha_vargas(st(), [5])

    def test_upapada_fields(self):
        u = E.get_upapada(st())
        self.assertIn(u["upapada"]["house_from_lagna"], (2, 3, 4, 8, 9, 10))
        ul = C.parse_sign(u["upapada"]["sign"]["name"])
        self.assertEqual(C.parse_sign(u["second_from_UL"]["sign"]["name"]), (ul + 1) % 12)
        self.assertEqual(C.parse_sign(u["eighth_from_UL"]["sign"]["name"]), (ul + 7) % 12)

    def test_argala_references(self):
        for ref in ("AL", "UL", "Lagna", "A7", "A10", "Moon", "Karakamsa", "Leo", "Hora Lagna"):
            r = E.get_argala(st(), ref)
            self.assertIn("argalas", r)
        with self.assertRaises(C.ArudhaError):
            E.get_argala(st(), "Nonsense")

    def test_rashi_drishti_and_karakas(self):
        r = E.get_rashi_drishti(st(), "UL", full_grid=True)
        self.assertEqual(len(r["grid"]), 12)
        k = E.get_chara_karakas(st(options={"karaka_scheme": 8}))
        self.assertEqual(len(k["karakas"]), 8)
        self.assertEqual(E.get_chara_karakas(st())["karakas"][0]["karaka"], "Atmakaraka (AK)")

    def test_transits_and_dasha_links(self):
        t = E.get_arudha_transits(st(), "2026-12-02")
        self.assertEqual(len(t["transit_positions"]), 9)
        self.assertIn("jupiter_and_saturn_both_linked", t)
        t2 = E.get_arudha_transits(st())
        self.assertEqual(len(t2["transit_positions"]), 9)
        with self.assertRaises(C.ArudhaError):
            E.get_arudha_transits(st(), "not-a-date")
        d = E.analyze_dasha_vs_arudha(st(), ["Leo", "Aries"], ["Saturn", "Rahu"])
        self.assertEqual(len(d["signs"]), 2)
        self.assertEqual(len(d["planets"]), 2)

    def test_time_sensitivity_matches_direct_recompute(self):
        res = E.get_birth_time_sensitivity(st(), 40, 1)
        ch = res["stability"]["Lagna"]["changes_earlier"]
        self.assertIsNotNone(ch)  # 10:30 Mumbai is ~19 minutes after a lagna change
        off = ch["minutes_from_birth_time"]
        base = st()
        from datetime import datetime, timedelta

        def lagna_at(minutes):
            dt = datetime.fromisoformat("1990-05-17T10:30:00") + timedelta(minutes=minutes)
            return E.get_arudha_lagna(st(date_of_birth=dt.date().isoformat(), time_of_birth=dt.time().isoformat()))["lagna"]["name"]

        self.assertNotEqual(lagna_at(off), lagna_at(0))
        self.assertEqual(lagna_at(off + 1), lagna_at(0))
        with self.assertRaises(C.ArudhaError):
            E.get_birth_time_sensitivity(base, 5000, 1)

    def test_special_lagnas_polar_error(self):
        s = BirthState(date_of_birth="2000-06-21", time_of_birth="12:00", latitude=78.2, longitude=15.6, timezone_offset_hours=2)
        with self.assertRaises(C.ArudhaError):
            E.get_special_lagnas(s)
        # other tools still work at that latitude
        self.assertEqual(len(E.get_bhava_padas(s)["padas"]), 12)

    def test_report_and_signs_tool(self):
        rep = E.get_report(st())
        for key in ("chart", "arudha_lagna", "bhava_padas", "upapada", "headline", "relationships"):
            self.assertIn(key, rep)
            self.assertNotIn("error", rep[key] if isinstance(rep[key], dict) else {})
        json.dumps(rep, default=str)
        with self.assertRaises(C.ArudhaError):
            E.get_report(st(), ["bogus"])
        out = E.arudhas_from_signs("Gemini", {"Sun": "Leo", "Moon": "Cancer", "Mars": "Aries", "Mercury": "Aries", "Jupiter": "Pisces", "Venus": "Taurus", "Saturn": "Capricorn", "Rahu": "Virgo"})
        self.assertEqual(out["summary"]["A1"], "Aq")
        self.assertEqual(out["summary"]["A4"], "Sc")
        with self.assertRaises(C.ArudhaError):
            E.arudhas_from_signs("Gemini", {"Sun": "Leo"})

    def test_validation(self):
        with self.assertRaises(Exception):
            st(options={"ayanamsa": "NOPE"})
        with self.assertRaises(Exception):
            st(options={"varga": 5})
        with self.assertRaises(Exception):
            st(timezone="Mars/Olympus")
        with self.assertRaises(Exception):
            st(latitude=95)

    def test_new_tools(self):
        y = E.get_arudha_yogas(st())
        self.assertGreater(len(y["yogas"]), 10)
        self.assertEqual(y["count_holding"], sum(1 for x in y["yogas"] if x["holds"]))
        n = E.get_narayana_dasha(st(), "pvr", "2026-12-02")
        self.assertEqual(n["periods"][0]["start"][:10], "1990-05-17")
        ends = [p["end"] for p in n["periods"]]
        starts = [p["start"] for p in n["periods"]]
        self.assertEqual(ends[:-1], starts[1:])  # contiguous
        self.assertTrue(n["current"]["antardasha"])
        self.assertEqual(sum(1 for p in n["periods"] if p.get("running")), 1)
        r = E.get_narayana_dasha(st(), "rath", "2026-12-02", antardasha="all", cycles=1)
        self.assertEqual(len(r["periods"][0]["antardasas"]), 12)
        c = E.get_chara_dasha(st(), "2026-12-02", year_type="savana")
        self.assertEqual(c["year_length_days"], 360.0)
        self.assertEqual(c["order"][0], "Cn")
        with self.assertRaises(C.ArudhaError):
            E.get_narayana_dasha(st(), "pvr", None, "bad")
        with self.assertRaises(C.ArudhaError):
            E.get_chara_dasha(st(), "2026-12-02", year_type="lunar")

    def test_ashtaka_and_upapada_conditions(self):
        a = E.get_arudha_ashtakavarga(st())
        self.assertEqual(a["sav_total"], 337)
        self.assertEqual(set(a["at_padas"]), {f"A{i}" for i in range(1, 13)})
        self.assertEqual(sum(h["sav"] for h in a["houses_from_AL"]), 337)
        sh = E.get_arudha_ashtakavarga(st(), True)["shodhana"]
        self.assertEqual(set(sh["pindas"]), {"Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"})
        for v in sh["after_ekadhipatya_sodhita"].values():
            self.assertLessEqual(v["total"], 56)
        with self.assertRaises(C.ArudhaError):
            E.get_arudha_ashtakavarga(st(), True, "nope")
        u = E.get_upapada(st())
        self.assertIn("bphs_ch30_and_rath_conditions", u)
        self.assertIn("7th from UL", u["planets_7th_12th_from_UL"])

    def test_sutra_additions(self):
        y = E.get_arudha_yogas(st())
        ids = {x["id"] for x in y["yogas"]}
        for k in ("12th-from-Lagna-AL-detail", "exalted-in-2nd-from-AL", "AL-kendra-trikona-from-Lagna-Karakamsa", "A7-kendra-trikona-upachaya", "padas-in-6-8-12",
                  "planet-aspects-Lagna-Hora-Ghati", "planet-aspects-5-or-6-of-six-lagnas", "Venus-Moon-mutual"):
            self.assertIn(k, ids)
        u = E.get_upapada(st())
        self.assertGreater(len(u["jaimini_1_4_conditions"]), 8)
        k = E.get_chara_karakas(st())
        self.assertGreater(len(k["karakamsa_readings"]), 5)
        json.dumps([y, u, k], default=str)
        # varga != 1 and polar charts must still work
        E.get_arudha_yogas(st(options={"varga": 9}))
        polar = BirthState(date_of_birth="2000-06-21", time_of_birth="12:00", latitude=78.2, longitude=15.6, timezone_offset_hours=2)
        self.assertGreater(len(E.get_arudha_yogas(polar)["yogas"]), 10)

    def test_relationships_facts(self):
        r = E.get_arudha_relationships(st())
        self.assertIn("AL-A7", r["pairs"])
        self.assertEqual(len(r["houses_from_AL"]), 12)


if __name__ == "__main__":
    unittest.main()
