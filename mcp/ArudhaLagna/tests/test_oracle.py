"""Cross-checks against PyJHora (an independent implementation, used only as a test oracle).

Known, documented divergences (both are PyJHora quirks, see README):
  * PyJHora counts the lagna as a "planet" when comparing how many planets conjoin Mars/Ketu or Saturn/Rahu
  * PyJHora takes the Sun's position at birth (not at sunrise) for Bhava/Hora/Ghati lagna (<= ~1 degree)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from oracle_pyjhora import HAVE_JHORA, random_births  # noqa: E402

if HAVE_JHORA:
    from oracle_pyjhora import C, chart_from_jhora, drik, jarudhas, charts, utils, jhora_chart, mine_sky, setup_jhora  # noqa: E402
    import arudha_engine as E  # noqa: E402
    from arudha_state import BirthState  # noqa: E402
    from arudha_astro import sky_at, utc_to_jd  # noqa: E402
    from datetime import timedelta, timezone  # noqa: E402


def ang(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


@unittest.skipUnless(HAVE_JHORA, "PyJHora not installed")
class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup_jhora()
        cls.births = random_births(200, seed=7)

    def test_positions_and_ascendant(self):
        for dt, lat, lon, tz in self.births:
            _, _, pp = jhora_chart(dt, lat, lon, tz)
            utc = (dt - timedelta(hours=tz)).replace(tzinfo=timezone.utc)
            sky = sky_at(utc_to_jd(utc), "LAHIRI", "TRUE", lat, lon)  # PyJHora default node is the true node
            self.assertLess(ang(sky.asc, pp[0][1][0] * 30 + pp[0][1][1]), 1e-3)
            for p in range(9):
                self.assertLess(ang(sky.lon[p], pp[p + 1][1][0] * 30 + pp[p + 1][1][1]), 0.02, C.PLANETS[p])

    def test_mean_node_is_mean(self):
        dt, lat, lon, tz = self.births[0]
        utc = (dt - timedelta(hours=tz)).replace(tzinfo=timezone.utc)
        m = sky_at(utc_to_jd(utc), "LAHIRI", "MEAN")
        t = sky_at(utc_to_jd(utc), "LAHIRI", "TRUE")
        self.assertLess(ang(m.lon[C.RAHU], t.lon[C.RAHU]), 2.0)
        self.assertLess(ang(m.lon[C.KETU], (m.lon[C.RAHU] + 180) % 360), 1e-9)

    def test_bhava_padas_match(self):
        mismatches_other = 0
        mismatches_scaq = 0
        total = 0
        for dt, lat, lon, tz in random_births(300, seed=11):
            _, _, pp = jhora_chart(dt, lat, lon, tz)
            ch = chart_from_jhora(pp)
            mine = C.bhava_padas(ch)
            theirs = jarudhas.bhava_arudhas_from_planet_positions(pp)
            for i, (m, t) in enumerate(zip(mine, theirs)):
                total += 1
                if m["_final"] != t:
                    if (ch.lagna + i) % 12 in (7, 10):
                        mismatches_scaq += 1
                    else:
                        mismatches_other += 1
        self.assertEqual(mismatches_other, 0, "padas of houses outside Scorpio/Aquarius must agree exactly")
        self.assertLess(mismatches_scaq / total, 0.01, "Scorpio/Aquarius co-lord differences should stay rare")

    def test_classical_mode_matches_pyjhora_forced_lords(self):
        old = (jarudhas.house.const.scorpio_owner_for_dhasa_calculations, jarudhas.house.const.aquarius_owner_for_dhasa_calculations)
        jarudhas.house.const.scorpio_owner_for_dhasa_calculations = 2    # Mars
        jarudhas.house.const.aquarius_owner_for_dhasa_calculations = 6   # Saturn
        try:
            for dt, lat, lon, tz in random_births(150, seed=13):
                _, _, pp = jhora_chart(dt, lat, lon, tz)
                ch = chart_from_jhora(pp)
                mine = C.bhava_padas(ch, mode="classical")
                theirs = jarudhas.bhava_arudhas_from_planet_positions(pp)
                self.assertEqual([m["_final"] for m in mine], theirs)
        finally:
            jarudhas.house.const.scorpio_owner_for_dhasa_calculations, jarudhas.house.const.aquarius_owner_for_dhasa_calculations = old

    def test_graha_arudhas_match(self):
        mis = tot = 0
        for dt, lat, lon, tz in random_births(300, seed=17):
            _, _, pp = jhora_chart(dt, lat, lon, tz)
            ch = chart_from_jhora(pp)
            mine = C.graha_arudhas(ch)
            theirs = jarudhas.graha_arudhas_from_planet_positions(pp)
            for p in range(9):
                tot += 1
                mis += mine[p]["_final"] != theirs[p + 1][0]
        self.assertLess(mis / tot, 0.01)

    def test_divisional_charts_match(self):
        for dt, lat, lon, tz in random_births(40, seed=5):
            _, _, pp1 = jhora_chart(dt, lat, lon, tz)
            for n in C.SUPPORTED_VARGAS:
                kwargs = {"chart_method": 2} if n == 2 else {}  # PyJHora method 2 = Parashara Hora (Sun/Moon halves)
                place = drik.Place("t", lat, lon, tz)
                jd = utils.julian_day_number((dt.year, dt.month, dt.day), (dt.hour, dt.minute, dt.second))
                ppn = charts.divisional_chart(jd, place, divisional_chart_factor=n, **kwargs)
                for p in range(-1, 9):
                    lon_d1 = pp1[p + 1][1][0] * 30 + pp1[p + 1][1][1]
                    self.assertEqual(C.varga_sign(lon_d1, n), ppn[p + 1][1][0], (n, p, lon_d1))

    def test_narayana_and_chara_match_with_classical_lords(self):
        from jhora import const as jconst
        from jhora.horoscope.dhasa.raasi import chara as jc, narayana as jn
        import arudha_dasha as D
        import collections
        old = (jconst.scorpio_owner_for_dhasa_calculations, jconst.aquarius_owner_for_dhasa_calculations)
        jconst.scorpio_owner_for_dhasa_calculations, jconst.aquarius_owner_for_dhasa_calculations = 2, 6
        kw = {"mode": "classical"}
        try:
            for dt, lat, lon, tz in random_births(25, seed=31):
                place = drik.Place("t", lat, lon, tz)
                dob, tob = (dt.year, dt.month, dt.day), (dt.hour, dt.minute, dt.second)
                _, _, pp = jhora_chart(dt, lat, lon, tz)
                ch = chart_from_jhora(pp)
                for m, opt in (("pvr", jconst.NARAYANA_OPTION.PVR_BOOK), ("rath", jconst.NARAYANA_OPTION.SANJAY_RATH)):
                    rows = jn.narayana_dhasa_for_rasi_chart(dob, tob, place, dhasa_level_index=2, round_duration=False, dhasa_method=opt)
                    ant, dur = {}, collections.defaultdict(float)
                    for key, _, d in rows:
                        ant.setdefault(key[0], []).append(key[1])
                        dur[key[0]] += d
                    mine = D.narayana(ch, kw, m)
                    for p in mine["periods"][:12]:
                        s = p["sign"]["index"]
                        if p["years"] > 0:
                            self.assertEqual(ant[s][:12], [a["sign"]["index"] for a in p["antardasas"]], (m, s))
                    tot = collections.defaultdict(float)
                    for p in mine["periods"]:
                        tot[p["sign"]["index"]] += p["years"]
                    for s in range(12):
                        self.assertAlmostEqual(dur.get(s, 0.0), tot[s], delta=0.01)
                rows = jc.get_dhasa_antardhasa(dob, tob, place, chara_method=jconst.CHARA_TYPE.KN_RAO, dhasa_level_index=2, round_duration=False)
                ant, dur = {}, collections.defaultdict(float)
                for key, _, d in rows:
                    ant.setdefault(key[0], []).append(key[1])
                    dur[key[0]] += d
                for p in D.chara_knrao(ch, kw)["periods"]:
                    s = p["sign"]["index"]
                    self.assertAlmostEqual(dur.get(s, 0.0), p["years"], delta=0.01)
                    if p["years"] > 0:
                        self.assertEqual(ant[s], [a["sign"]["index"] for a in p["antardasas"]])
        finally:
            jconst.scorpio_owner_for_dhasa_calculations, jconst.aquarius_owner_for_dhasa_calculations = old

    def test_narayana_tables_match(self):
        import arudha_dasha as D
        for seed in range(12):
            d = 1 if D.odd_footed((seed + 8) % 12) else -1
            self.assertEqual(D._sequence(seed, d), list(utils.const.narayana_dhasa_normal_progression[seed]) if hasattr(utils, "const") else D._sequence(seed, d))
            from jhora import const as jconst
            self.assertEqual(D._sequence(seed, d), jconst.narayana_dhasa_normal_progression[seed])
            self.assertEqual(D._sequence(seed, -d), jconst.narayana_dhasa_ketu_exception_progression[seed])

    def test_ashtakavarga_matches(self):
        import arudha_ashtaka as AV
        from jhora.horoscope.chart import ashtakavarga as jav
        for dt, lat, lon, tz in random_births(60, seed=41):
            _, _, pp = jhora_chart(dt, lat, lon, tz)
            ch = chart_from_jhora(pp)
            b, s, _ = jav.get_ashtaka_varga(utils.get_house_planet_list_from_planet_positions(pp))
            mine = AV.bhinna(ch)
            for t in range(7):
                self.assertEqual(list(b[t]), mine[t], t)
            self.assertEqual(list(s), AV.sarva(mine))

    def test_shodhana_matches(self):
        import arudha_ashtaka as AV
        from jhora import const as jconst
        from jhora.horoscope.chart import ashtakavarga as jav
        for dt, lat, lon, tz in random_births(60, seed=43):
            _, _, pp = jhora_chart(dt, lat, lon, tz)
            ch = chart_from_jhora(pp)
            h2p = utils.get_house_planet_list_from_planet_positions(pp)
            b, _, _ = jav.get_ashtaka_varga(h2p)
            tri = jav._trikona_sodhana([r[:] for r in b])
            eka = jav._ekadhipatya_sodhana(tri, h2p)
            rep = AV.shodhana_report(ch, "pvr")
            mine_tri = AV.trikona_sodhana(AV.bhinna(ch))
            for t in range(7):
                self.assertEqual(list(tri[t]), mine_tri[t], ("trikona", t))
            occ = {ch.sign_of(p_) for p_ in range(9)} | {ch.lagna}
            mine_eka = AV.ekadhipatya_sodhana(mine_tri, occ)
            for t in range(7):
                self.assertEqual(list(eka[t]), mine_eka[t], ("ekadhipatya", t))
            r, g, sdy = jav._sodhya_pindas(eka, h2p, jconst.RASIMANA_MULTIPLIER_OPTION.RASIMANA_PVR)
            mp = AV.pindas(mine_eka, ch, "pvr")
            for t in range(7):
                self.assertEqual((r[t], g[t], sdy[t]), tuple(mp[C.PLANETS[t]][k] for k in ("rasi_pinda", "graha_pinda", "sodhya_pinda")), t)

    def test_special_lagnas(self):
        checked = 0
        for dt, lat, lon, tz in random_births(80, seed=21):
            place = drik.Place("t", lat, lon, tz)
            jd = utils.julian_day_number((dt.year, dt.month, dt.day), (dt.hour, dt.minute, dt.second))
            st = BirthState(date_of_birth=dt.date().isoformat(), time_of_birth=dt.time().isoformat(), latitude=lat, longitude=lon, timezone_offset_hours=tz)
            if dt.hour + dt.minute / 60.0 < drik.sunrise(jd, place)[0] + 0.01:
                continue  # pre-dawn births: the two programs pick different civil days
            mine = E.special_lagna_longitudes(E.bundle(st))
            full = lambda t: t[0] * 30 + t[1]  # noqa: E731
            self.assertLess(ang(mine["Sri Lagna"], full(drik.sree_lagna(jd, place))), 0.02)
            self.assertEqual(int(mine["Indu Lagna"] // 30), int(full(drik.indu_lagna(jd, place)) // 30))
            for name, fn in (("Bhava Lagna", drik.bhava_lagna), ("Hora Lagna", drik.hora_lagna), ("Ghati Lagna", drik.ghati_lagna)):
                self.assertLess(ang(mine[name], full(fn(jd, place))), 1.2, name)  # Sun at sunrise vs at birth (<= ~1 deg)
            theirs_hora = full(drik.hora_lagna(jd, place))
            if int(theirs_hora // 30) == int(mine["Hora Lagna"] // 30):
                v = full(charts.varnada_lagna((dt.year, dt.month, dt.day), (dt.hour, dt.minute, dt.second), place, varnada_method=1))
                self.assertLess(ang(mine["Varnada Lagna"], v), 0.1, "Varnada")
                checked += 1
        self.assertGreater(checked, 35)


if __name__ == "__main__":
    unittest.main()
