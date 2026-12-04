"""Engine-level tests (every tool function, error paths, constructed charts for each classical rule).

    /workspaces/AI/.venv/bin/python mcp/upapada/test/test_engine.py
"""

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import up_astro as A  # noqa: E402
import up_core as c  # noqa: E402
import up_engine as E  # noqa: E402
import up_knowledge as K  # noqa: E402
import up_tables as T  # noqa: E402

BIRTH = dict(date_of_birth="1990-05-15", time_of_birth="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")


def birth(**kw):
    return A.ChartState(**{**BIRTH, **kw})


def manual(lagna, planets, **kw):
    return A.ChartState(manual_lagna=lagna, manual_planets=planets, **kw)


BASE = {"Sun": "Aries", "Moon": "Cancer", "Mars": "Libra", "Mercury": "Pisces", "Jupiter": "Sagittarius", "Venus": "Taurus", "Saturn": "Capricorn", "Rahu": "Gemini"}


def mp(**over):
    d = dict(BASE)
    d.update(over)
    return d


def rules(res):
    return {f["rule"]: f for f in res["findings"]}


class StateValidation(unittest.TestCase):
    def test_needs_something(self):
        with self.assertRaises(Exception):
            A.ChartState()

    def test_birth_incomplete(self):
        with self.assertRaises(Exception):
            A.ChartState(date_of_birth="1990-05-15")

    def test_birth_and_manual_mixed(self):
        with self.assertRaises(Exception):
            A.ChartState(**BIRTH, manual_lagna="Aries", manual_planets=BASE)

    def test_bad_timezone(self):
        with self.assertRaises(Exception):
            birth(timezone="Mars/Olympus")

    def test_bad_options(self):
        for kw in ({"ayanamsa": "foo"}, {"node": "x"}, {"lordship": "y"}, {"exceptions": "z"}, {"karaka_scheme": 6}):
            with self.assertRaises(Exception, msg=str(kw)):
                birth(**kw)

    def test_offset_only(self):
        st = A.ChartState(**{**BIRTH, "timezone": None}, timezone_offset_hours=5.5)
        self.assertEqual(E.calculate_upapada(st)["upapada"]["pada"]["name"], E.calculate_upapada(birth())["upapada"]["pada"]["name"])

    def test_manual_missing_planet(self):
        with self.assertRaises(c.UpapadaError):
            E.calculate_upapada(manual("Aries", {"Sun": "Aries"}))


class ChartTools(unittest.TestCase):
    def test_get_chart(self):
        r = E.get_chart(birth())
        self.assertEqual(len(r["planets"]), 9)
        self.assertEqual(r["ephemeris"][:3], r["ephemeris"][:3])
        self.assertAlmostEqual(r["ayanamsa_value_deg"], 23.74, delta=0.1)  # Lahiri 1990 ~23.74

    def test_known_planet_signs_1990_05_15(self):
        r = E.get_chart(birth())
        sign = {p["planet"]: p["sign"] for p in r["planets"]}
        # tropical Sun ~54.1 deg on 1990-05-15 minus Lahiri 23.74 = ~30.4 -> Taurus 0.4 deg
        self.assertEqual(sign["Sun"], "Taurus")
        sun = [p for p in r["planets"] if p["planet"] == "Sun"][0]
        self.assertLess(sun["degree"], 1.5)

    def test_calculate_upapada_steps(self):
        r = E.calculate_upapada(birth())
        self.assertIn("Upapada Lagna", r["steps"][-1])
        self.assertIn(r["upapada"]["pada"]["name"], c.SIGNS_EN)
        self.assertEqual(c.SIGNS_EN[(c.sign_index(r["second_from_ul"]["name"]))], r["second_from_ul"]["name"])

    def test_manual_chart_leo_moon_cancer(self):
        # Leo lagna, 12th = Cancer, lord Moon in Cancer -> UL Aries
        r = E.calculate_upapada(manual("Leo", mp(Moon="Cancer")))
        self.assertEqual(r["upapada"]["pada"]["name"], "Aries")
        self.assertEqual(r["upapada"]["exception_applied"], "raw pada fell in the house itself")

    def test_all_padas(self):
        r = E.all_arudha_padas(manual("Leo", BASE))
        self.assertEqual([p["label"] for p in r["padas"]], [f"A{i}" for i in range(1, 13)])
        self.assertTrue(all(p["pada_house_from_lagna"] in range(1, 13) for p in r["padas"]))

    def test_exceptions_none_changes_result(self):
        a = E.calculate_upapada(manual("Leo", mp(Moon="Cancer")))["upapada"]["pada"]["name"]
        b = E.calculate_upapada(manual("Leo", mp(Moon="Cancer"), exceptions="none"))["upapada"]["pada"]["name"]
        self.assertEqual(a, "Aries")
        self.assertEqual(b, "Cancer")

    def test_scorpio_12th_override(self):
        # Sagittarius lagna: 12th Scorpio. Mars in Capricorn, Ketu (Rahu in Cancer -> Ketu Capricorn too)
        pl = mp(Mars="Capricorn", Rahu="Aries")  # Ketu Libra
        a = E.calculate_upapada(manual("Sagittarius", pl, colord_override={"Scorpio": "Mars"}))["upapada"]
        b = E.calculate_upapada(manual("Sagittarius", pl, colord_override={"Scorpio": "Ketu"}))["upapada"]
        self.assertEqual(a["lord"], "Mars")
        self.assertEqual(b["lord"], "Ketu")
        self.assertNotEqual(a["pada"]["name"], b["pada"]["name"])

    def test_house_map(self):
        r = E.upapada_house_map(manual("Leo", BASE))
        self.assertEqual(len(r["houses_from_ul"]), 12)
        self.assertEqual(r["houses_from_ul"][0]["sign"], r["upapada"]["name"])

    def test_argala_tool(self):
        r = E.argala_on_upapada(manual("Leo", BASE))
        self.assertIn("argala_on_UL", r)

    def test_navamsa_upapada(self):
        r = E.navamsa_upapada(birth())
        self.assertIn(r["navamsa_upapada"]["sign"], c.SIGNS_EN)

    def test_alternate_upapadas(self):
        r = E.alternate_upapadas(manual("Leo", mp(Moon="Cancer")))
        self.assertEqual(set(r["upapadas"]), {"lagna", "moon", "sun"})
        self.assertEqual(r["upapadas"]["lagna"]["upapada"], E.calculate_upapada(manual("Leo", mp(Moon="Cancer")))["upapada"]["pada"]["name"])
        self.assertEqual(r["upapadas"]["moon"]["base_sign"], "Cancer")
        # Moon base: 12th from Cancer = Gemini, lord Mercury in Pisces (BASE) -> count 11 -> raw Aquarius? verify arithmetically
        a = c.arudha_sign(2, 11)
        self.assertEqual(r["upapadas"]["moon"]["upapada"], c.SIGNS_EN[a["pada"]])

    def test_chara_dasha_tool(self):
        r = E.chara_dasha(birth())
        self.assertEqual(r["sequence"][0], r["lagna"])
        self.assertEqual(len(r["sequence"]), 12)
        self.assertTrue(all(1 <= v <= 12 for v in r["years_per_sign_first_cycle"].values()))
        p0 = r["periods"][0]
        self.assertEqual(p0["start_offset_years"], 0.0)
        self.assertEqual(p0["start"], "1990-05-15")  # starts at birth (UTC date of 10:30 IST)
        self.assertEqual(len(p0["antardashas"]), 12)
        # contiguous
        for x, y in zip(r["periods"], r["periods"][1:]):
            self.assertAlmostEqual(x["end_offset_years"], y["start_offset_years"], places=5)
        one = E.chara_dasha(birth(), cycles=1, with_antardashas=False)
        self.assertEqual(len(one["periods"]), 12)
        self.assertNotIn("antardashas", one["periods"][0])
        with self.assertRaises(c.UpapadaError):
            E.chara_dasha(birth(), cycles=3)

    def test_chara_dasha_manual_chart_offsets_only(self):
        r = E.chara_dasha(manual("Leo", BASE))
        self.assertNotIn("start", r["periods"][0])
        self.assertIn("start_offset_years", r["periods"][0])

    def test_exaltation_option_changes_years(self):
        # Moon exalted in Taurus rules Cancer: Cancer years change by 1 with the option (unless clamped)
        pl = mp(Moon="Taurus")
        a = E.chara_dasha(manual("Aries", pl), exaltation_adjustment=True)["years_per_sign_first_cycle"]["Cancer"]
        b = E.chara_dasha(manual("Aries", pl), exaltation_adjustment=False)["years_per_sign_first_cycle"]["Cancer"]
        self.assertEqual(a - b, 1)

    def test_chara_marriage_windows(self):
        r = E.chara_marriage_windows(birth(), date(2005, 1, 1), date(2025, 12, 31))
        self.assertIn("Darakaraka (DK) sign", r["marriage_points"])
        self.assertIn("Darapada (A7)", r["marriage_points"])
        for row in r["candidates"]:
            self.assertGreaterEqual(row["antardasha_score"], 2)
            self.assertGreaterEqual(row["mahadasha_score"], 1)
            self.assertTrue("2005-01-01" <= row["to"] and row["from"] <= "2025-12-31")
        strict = E.chara_marriage_windows(birth(), date(2005, 1, 1), date(2025, 12, 31), min_antardasha_score=5)
        self.assertLessEqual(strict["total_candidates_found"], r["total_candidates_found"])
        with self.assertRaises(c.UpapadaError):
            E.chara_marriage_windows(manual("Leo", BASE), date(2005, 1, 1), date(2010, 1, 1))
        with self.assertRaises(c.UpapadaError):
            E.chara_marriage_windows(birth(), date(2010, 1, 1), date(2005, 1, 1))
        with self.assertRaises(c.UpapadaError):
            E.chara_marriage_windows(birth(), date(2005, 1, 1), date(2010, 1, 1), min_antardasha_score=0)

    def test_timing_has_rao_dk_flag_and_new_targets(self):
        r = E.upapada_timing(birth(), date(2026, 12, 2), date(2034, 12, 2))
        reasons = " ".join(" ".join(v) for v in r["marriage_activation_signs"].values())
        self.assertIn("Darapada (A7)", reasons)
        self.assertIn("Darakaraka in Navamsa (DKN)", reasons)
        self.assertTrue(all("rao_dk_rule" in w for w in r["double_transit_windows"]))

    def test_activation_signs_include_a7_and_dkn(self):
        r = E.marriage_activation_signs(birth())
        txt = " ".join(" ".join(v) for v in r["activation_signs"].values())
        self.assertIn("Darapada (A7)", txt)
        self.assertIn("DKN", txt)

    def test_activation_signs(self):
        r = E.marriage_activation_signs(birth())
        self.assertIn(r["upapada"]["name"], r["activation_signs"])

    def test_sensitivity_stable_and_unstable(self):
        st = birth()
        r = E.birth_time_sensitivity(st, 5, 1)
        self.assertIn("stable", r)
        with self.assertRaises(c.UpapadaError):
            E.birth_time_sensitivity(manual("Aries", BASE))
        with self.assertRaises(c.UpapadaError):
            E.birth_time_sensitivity(st, 0, 1)

    def test_sensitivity_detects_change(self):
        r = E.birth_time_sensitivity(birth(), 60, 1)  # known lagna boundary at ~-10 min
        self.assertFalse(r["stable"])
        self.assertGreaterEqual(len(r["segments"]), 2)

    def test_timing(self):
        r = E.upapada_timing(birth(), date(2026, 12, 2), date(2029, 12, 2))
        self.assertTrue(r["jupiter_timeline"])
        # contiguous timeline
        tl = r["jupiter_timeline"]
        for x, y in zip(tl, tl[1:]):
            self.assertEqual(x["to"], y["from"])
        self.assertEqual(tl[0]["from"], "2026-12-02")
        with self.assertRaises(c.UpapadaError):
            E.upapada_timing(birth(), date(2029, 1, 1), date(2028, 1, 1))
        with self.assertRaises(c.UpapadaError):
            E.upapada_timing(birth(), date(2000, 1, 1), date(2060, 1, 1))

    def test_timing_jupiter_known_ingress(self):
        # Jupiter's sidereal (Lahiri) ingress to Cancer was in June 2025 and to Leo in late 2026
        r = E.upapada_timing(birth(), date(2025, 1, 1), date(2027, 6, 1))
        seq = [(x["from"][:7], x["transit_sign"]) for x in r["jupiter_timeline"]]
        self.assertIn("Cancer", [s for _, s in seq])
        self.assertIn("Leo", [s for _, s in seq])

    def test_compare(self):
        r = E.compare_upapadas(birth(name="A"), birth(name="B", date_of_birth="1992-03-02"))
        self.assertEqual(len(r["relations"]), 5)


class RuleEngine(unittest.TestCase):
    """Construct charts so each classical rule triggers (or is cancelled)."""

    def analyze(self, lagna, pl, **kw):
        return E.analyze_upapada(manual(lagna, pl, **kw))

    def test_malefic_on_ul_unmitigated(self):
        # Leo lagna, Moon in Cancer -> UL Aries. Put Mars in Aries (conjunct UL), no benefic on UL/2nd(Taurus) -> adverse
        # Venus/Jupiter kept in dual signs (they only rasi-aspect other duals), so neither touches Aries/Taurus
        pl = mp(Moon="Cancer", Mars="Aries", Venus="Virgo", Jupiter="Virgo", Mercury="Leo", Sun="Leo", Saturn="Scorpio", Rahu="Virgo")
        r = self.analyze("Leo", pl)
        self.assertEqual(r["upapada"]["pada"]["name"], "Aries")
        f = rules(r)["JS-1.4.2"]
        self.assertEqual(f["polarity"], "adverse")

    def test_benefic_aspecting_2nd_cancels(self):
        # Venus in Libra rasi-aspects Taurus (2nd from UL Aries): the classical cancellation applies
        pl = mp(Moon="Cancer", Mars="Aries", Venus="Libra", Jupiter="Virgo", Mercury="Leo", Sun="Leo", Saturn="Scorpio", Rahu="Virgo")
        self.assertEqual(rules(self.analyze("Leo", pl))["JS-1.4.2"]["polarity"], "mitigated")

    def test_malefic_cancelled_by_benefic(self):
        pl = mp(Moon="Cancer", Mars="Aries", Jupiter="Aries", Venus="Libra", Mercury="Leo", Sun="Leo", Saturn="Scorpio", Rahu="Virgo")
        f = rules(self.analyze("Leo", pl))["JS-1.4.2"]
        self.assertEqual(f["polarity"], "mitigated")

    def test_no_malefic(self):
        pl = mp(Moon="Cancer", Mars="Libra", Jupiter="Taurus", Venus="Virgo", Mercury="Leo", Sun="Leo", Saturn="Scorpio", Rahu="Virgo")
        # Rahu Virgo -> Ketu Pisces ; 2nd from UL = Taurus has Jupiter (benefic)
        f = rules(self.analyze("Leo", pl))
        self.assertIn("JS-1.4.10/BPHS-30", f)
        self.assertEqual(f["JS-1.4.10/BPHS-30"]["polarity"], "favourable")

    def test_sun_in_2nd_not_malefic(self):
        # Sun alone in 2nd from UL (Taurus): rule must NOT flag malefic occupation
        pl = mp(Moon="Cancer", Sun="Taurus", Mars="Libra", Jupiter="Gemini", Venus="Gemini", Mercury="Gemini", Saturn="Scorpio", Rahu="Virgo")
        r = self.analyze("Leo", pl)
        f = rules(r)["JS-1.4.2"]
        self.assertNotIn("Sun", f.get("facts", {}).get("malefics_in_2nd_from_UL", []))

    def test_saturn_rahu_in_2nd(self):
        pl = mp(Moon="Cancer", Saturn="Taurus", Rahu="Taurus", Mars="Libra", Jupiter="Gemini", Venus="Gemini", Mercury="Gemini", Sun="Leo")
        r = self.analyze("Leo", pl)
        self.assertIn("JS-1.4.11/BPHS-30.16", rules(r))

    def test_debilitated_in_2nd(self):
        # Saturn debilitated in Aries; make 2nd from UL = Aries -> UL must be Pisces. Leo lagna 12th Cancer lord Moon: need pada Pisces? use Aries lagna
        # Aries lagna, 12th Pisces, lord Jupiter. UL possibilities: choose Jupiter in Gemini (3rd) => count Pisces->Gemini =4 -> raw 4th from Gemini = Virgo (7th from Pisces) -> exception -> 10th from Virgo = Gemini?? compute dynamically
        base = mp(Jupiter="Gemini", Saturn="Aries", Moon="Leo", Mars="Leo", Venus="Leo", Mercury="Leo", Sun="Leo", Rahu="Libra")
        r = self.analyze("Aries", base)
        ul = r["upapada"]["pada_index"]
        # relocate Saturn into the sign 2nd from UL where it is debilitated? Instead test generic: find lagna/placement that puts Saturn(Aries) as 2nd from UL
        found = False
        for lg in c.SIGNS_EN:
            for jup in c.SIGNS_EN:
                pl = mp(Jupiter=jup, Saturn="Aries", Moon="Leo", Mars="Leo", Venus="Leo", Mercury="Leo", Sun="Leo", Rahu="Libra")
                res = self.analyze(lg, pl)
                if c.sign_at(res["upapada"]["pada_index"], 2) == 0 and lg not in ("Sagittarius", "Pisces"):
                    # 12th lord must be Jupiter (12th sign Pisces or Sagittarius) - only Aries/Gemini lagnas qualify; just assert rule when 2nd=Aries
                    if "JS-1.4.5" in rules(res):
                        found = True
        self.assertTrue(found)

    def test_ul_lord_exalted(self):
        # Leo lagna: UL lord depends on UL sign; build UL Aries (lord Mars). Mars exalted in Capricorn
        pl = mp(Moon="Cancer", Mars="Capricorn")
        f = rules(self.analyze("Leo", pl))
        self.assertIn("JS-1.4.6", f)
        self.assertEqual(f["JS-1.4.6"]["polarity"], "favourable")

    def test_ul_lord_debilitated(self):
        pl = mp(Moon="Cancer", Mars="Cancer")
        f = rules(self.analyze("Leo", pl))
        self.assertEqual(f["JS-1.4.6"]["polarity"], "adverse")

    def test_ul_lord_12th_from_lagna_rule(self):
        # need UL lord in 12th from lagna. Leo lagna: 12th = Cancer. UL Aries (Moon in Cancer). Lord Mars in Cancer?-> debilitated also
        pl = mp(Moon="Cancer", Mars="Cancer")
        self.assertIn("RATH-10.4.1", rules(self.analyze("Leo", pl)))

    def test_ul_al_axis_present(self):
        r = self.analyze("Leo", BASE)
        self.assertTrue(any(k.startswith("UL-AL-") for k in rules(r)))

    def test_finding_schema(self):
        for f in self.analyze("Leo", BASE)["findings"]:
            self.assertIn(f["tier"], ("classical", "tradition", "derived", "popular"))
            self.assertIn(f["polarity"], ("adverse", "favourable", "mitigated", "mixed"))
            self.assertTrue(f["text"] and f["source"])


class ChartFree(unittest.TestCase):
    def test_from_signs_matches_manual(self):
        r = E.upapada_from_signs("Aries", "Sagittarius")
        self.assertEqual(r["upapada"], "Gemini")
        self.assertEqual(r["upapada_house_from_lagna"], 3)

    def test_from_signs_errors(self):
        with self.assertRaises(c.UpapadaError):
            E.upapada_from_signs("Foo", "Aries")
        with self.assertRaises(c.UpapadaError):
            E.upapada_from_signs("Aries", "Aries", "bad")

    def test_ul_in_house(self):
        for h in range(1, 13):
            r = E.ul_in_house_from_lagna(h)
            self.assertEqual(r["possible_with_exception_rule"], h in (2, 3, 4, 8, 9, 10))
            self.assertEqual(bool(r["occurs_when_12th_lord_is_in_houses"]), r["possible_with_exception_rule"])
        with self.assertRaises(c.UpapadaError):
            E.ul_in_house_from_lagna(13)

    def test_tables_complete(self):
        self.assertEqual(set(T.PLANET_IN_UL), set(c.PLANETS))
        self.assertEqual(set(T.PLANET_IN_UL2), set(c.PLANETS))
        self.assertEqual(set(T.UL_SIGN), set(range(12)))
        self.assertEqual(set(T.UL_LORD_FROM_UL), set(range(1, 13)))
        self.assertEqual(T.UL_FROM_12TH_LORD_HOUSE, c.ul_table())

    def test_explainers(self):
        self.assertEqual(E.explain_ul_sign("Scorpio")["co_lord"], "Ketu")
        self.assertEqual(E.explain_ul_sign("Aquarius")["co_lord"], "Rahu")
        self.assertIsNone(E.explain_ul_sign("Aries")["co_lord"])
        self.assertEqual(E.explain_planet_in_ul("guru")["planet"], "Jupiter")
        self.assertIn("text", E.explain_planet_in_ul2("Saturn"))
        self.assertEqual(E.explain_ul_lord_placement(12)["tier"], "tradition")
        self.assertTrue(E.explain_ul_al_relation(5)["contested"])
        self.assertEqual(E.explain_ul_al_relation(6)["axis"], "6/8")
        for fn, arg in ((E.explain_planet_in_ul, "Pluto"), (E.explain_ul_lord_placement, 0), (E.explain_ul_al_relation, 13)):
            with self.assertRaises(c.UpapadaError):
                fn(arg)

    def test_catalogues(self):
        self.assertGreaterEqual(len(E.sutra_catalogue()["sutras"]), 15)
        self.assertGreaterEqual(len(E.bphs_chapter30()["verses"]), 5)
        self.assertIn("Upapada", E.glossary()["entries"])
        self.assertEqual(list(E.glossary("arudha")["entries"])[0][:7], "Arudha")
        with self.assertRaises(c.UpapadaError):
            E.glossary("zzzz")
        self.assertIn("tiers", E.list_sources())
        self.assertIn("lordship", E.list_conventions())


class Knowledge(unittest.TestCase):
    def test_topics_wellformed(self):
        self.assertGreaterEqual(len(K.TOPICS), 30)
        for t in K.TOPICS.values():
            for k in ("id", "title", "category", "tier", "tags", "summary", "body"):
                self.assertTrue(t[k], f"{t['id']} missing {k}")
            self.assertIn(t["tier"], ("classical", "tradition", "derived", "popular", "computational"))
            for s in t["see_also"]:
                self.assertIn(s, K.TOPICS, f"{t['id']} -> unknown see_also {s}")

    def test_no_unverified_claims_left(self):
        blob = " ".join(t["body"] for t in K.TOPICS.values())
        for bad in ("14 Sep 1980", "sutra 1.1.18", "Birthtime Error", "2nd/12th from both"):
            self.assertNotIn(bad, blob)

    def test_search_relevance(self):
        def top(q):
            return [r["id"] for r in E.search_knowledge(q)["results"]][:3]
        self.assertIn("second_marriage", top("second marriage 8th from UL"))
        self.assertIn("dual_lordship", top("rahu ketu aquarius lord"))
        self.assertIn("arudha_exceptions", top("exception 10th from"))
        self.assertIn("timing_overview", top("when will marriage happen dasa transit"))
        self.assertIn("birth_time_sensitivity", top("birth time rectification"))
        self.assertIn("argala_ul", top("argala"))
        with self.assertRaises(c.UpapadaError):
            E.search_knowledge("  ")

    def test_get_and_list(self):
        self.assertEqual(E.get_topic("calculation")["id"], "calculation")
        with self.assertRaises(c.UpapadaError):
            E.get_topic("nope")
        self.assertTrue(E.list_topics("timing")["topics"])
        with self.assertRaises(c.UpapadaError):
            E.list_topics("bogus")

    def test_new_topics_present_and_searchable(self):
        for tid in ("chara_dasa_conventions", "rao_marriage_checklist", "karakamsa_navamsa_timing"):
            self.assertIn(tid, K.TOPICS)
        top = [r["id"] for r in E.search_knowledge("chara dasa antardasha order")["results"]][:3]
        self.assertIn("chara_dasa_conventions", top)
        self.assertIn("rao_marriage_checklist", [r["id"] for r in E.search_knowledge("k.n. rao marriage darakaraka")["results"]][:3])

    def test_dual_lordship_text_matches_engine_order(self):
        body = K.TOPICS["dual_lordship"]["body"]
        self.assertIn("exaltation", body)
        self.assertNotIn("moolatrikona / own sign", body)
        self.assertIn("Jupiter, Mercury", body)
        self.assertIn("Ketu (Jaimini 1.1.10)", K.TOPICS["argala_ul"]["body"])
        self.assertNotIn("not modelled here", K.TOPICS["argala_ul"]["body"])

    def test_documented_table_matches_engine(self):
        self.assertIn("| UL falls in house | 2 | 4 | 3 | 8 | 10 | 9 | 2 | 4 | 3 | 8 | 10 | 9 |", K.TOPICS["calculation"]["body"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
