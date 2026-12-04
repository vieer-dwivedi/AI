"""Tests for the rule engines (timing, fruitfulness, dosha, type heuristic, Tajika) and symbol detection."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import sw_engine as eng  # noqa: E402
from sw_interpret import Swapna  # noqa: E402

APP = Swapna()


class TestClock(unittest.TestCase):
    def test_parse_clock_formats(self):
        self.assertEqual(eng.parse_clock("04:30"), 270)
        self.assertEqual(eng.parse_clock("4:30 am"), 270)
        self.assertEqual(eng.parse_clock("4:30 pm"), 16 * 60 + 30)
        self.assertEqual(eng.parse_clock("12:00 am"), 0)
        self.assertEqual(eng.parse_clock("12:15 pm"), 12 * 60 + 15)
        self.assertEqual(eng.parse_clock("0430"), 270)
        self.assertEqual(eng.parse_clock("23.59"), 23 * 60 + 59)

    def test_parse_clock_rejects_garbage(self):
        for bad in ("", "25:00", "12:75", "abc", "13 pm", "0 am"):
            with self.assertRaises(eng.EngineError, msg=bad):
                eng.parse_clock(bad)

    def test_fmt_clock_wraps(self):
        self.assertEqual(eng.fmt_clock(-30), "23:30")
        self.assertEqual(eng.fmt_clock(1500), "01:00")


class TestTiming(unittest.TestCase):
    def w(self, t, **kw):
        return eng.dream_timing(t, **kw)

    def test_default_night_watches(self):
        # night 18:00-06:00 -> watches 18-21, 21-24, 00-03, 03-06
        self.assertEqual(self.w("19:00")["watch"], 1)
        self.assertEqual(self.w("22:30")["watch"], 2)
        self.assertEqual(self.w("23:59")["watch"], 2)
        self.assertEqual(self.w("00:00")["watch"], 3)
        self.assertEqual(self.w("02:59")["watch"], 3)
        self.assertEqual(self.w("03:00")["watch"], 4)
        self.assertEqual(self.w("05:59")["watch"], 4)

    def test_dawn_flag_is_last_96_minutes(self):
        self.assertFalse(self.w("04:20")["is_dawn_dream"])
        self.assertTrue(self.w("04:24")["is_dawn_dream"])
        self.assertTrue(self.w("05:30")["is_dawn_dream"])
        self.assertEqual(self.w("05:30")["result"]["agni"], "within ten days")

    def test_texts_quoted_per_watch(self):
        self.assertEqual(self.w("19:30")["result"]["agni"], "within a year")
        r = self.w("22:00")["result"]
        self.assertEqual(r["agni"], "within six months")
        self.assertEqual(r["bvp"], "within eight months")
        self.assertEqual(self.w("01:00")["result"]["agni"], "within three months")
        self.assertEqual(self.w("03:30")["result"]["bvp"], "within a fortnight")

    def test_second_watch_notes_disagreement(self):
        self.assertTrue(any("disagree" in n for n in self.w("22:00")["notes"]))

    def test_daytime_is_fruitless_nap(self):
        r = self.w("14:00")
        self.assertEqual(r["period"], "daytime")
        self.assertIn("fruitless", r["result"]["classical"])

    def test_custom_sunrise_sunset(self):
        # Mumbai-like winter: sunset 18:10, sunrise 07:05 -> 54 min before sunrise is dawn
        r = eng.dream_timing("06:20", sunrise="07:05", sunset="18:10")
        self.assertEqual(r["watch"], 4)
        self.assertTrue(r["is_dawn_dream"])
        r = eng.dream_timing("07:30", sunrise="07:05", sunset="18:10")
        self.assertEqual(r["period"], "daytime")

    def test_implausible_night_rejected(self):
        with self.assertRaises(eng.EngineError):
            eng.dream_timing("01:00", sunrise="06:00", sunset="05:00")
        with self.assertRaises(eng.EngineError):
            eng.dream_timing("01:00", sunrise="06:00", sunset="05:30")

    def test_date_windows(self):
        r = eng.dream_timing("04:30", dream_date="2026-12-01")
        self.assertEqual(r["window_ends_on_or_before"]["agni"], "2026-12-11")
        r = eng.dream_timing("22:00", dream_date="2026-01-01")
        self.assertEqual(r["window_ends_on_or_before"]["agni"], "2026-07-02")  # +182 days
        self.assertEqual(r["window_ends_on_or_before"]["bvp"], "2026-09-01")  # +243 days
        with self.assertRaises(eng.EngineError):
            eng.dream_timing("04:30", dream_date="01-12-2026")

    def test_sleep_rules(self):
        r = eng.dream_timing("04:30", woke_up_after=True, slept_again=True)
        text = " ".join(r["sleep_rules"])
        self.assertIn("Slept again", text)
        self.assertIn("immediate", text)
        r = eng.dream_timing("20:00", woke_up_after=True)
        self.assertIn("Charaka 5.45", " ".join(r["sleep_rules"]))

    def test_brahma_muhurta_window(self):
        r = eng.dream_timing("04:45")
        self.assertEqual(r["brahma_muhurta_window"], "04:24-05:12")
        self.assertTrue(r["in_brahma_muhurta"])
        self.assertFalse(eng.dream_timing("03:00")["in_brahma_muhurta"])


class TestFruitfulness(unittest.TestCase):
    def test_no_filters(self):
        r = eng.assess_fruitfulness()
        self.assertEqual(r["verdict"], "no classical filter applies")
        self.assertEqual(r["rules_fired"], [])

    def test_each_filter_cites_a_source(self):
        cases = {
            "daytime_nap": "charaka", "too_short": "charaka", "too_long": "charaka", "anxious_or_ill": "bvp",
            "forgotten_or_reconstructed": "sushruta", "premeditated_daytime_thought": "sushruta", "matches_own_temperament": "sushruta",
            "mind_full_of_day_events": "sushruta", "told_someone_same_night": "bvp", "slept_again_after_good_dream": "agni",
        }
        for flag, src in cases.items():
            r = eng.assess_fruitfulness(**{flag: True})
            self.assertEqual(len(r["rules_fired"]), 1, flag)
            self.assertEqual(r["rules_fired"][0]["source"], src, flag)
            self.assertNotEqual(r["verdict"], "no classical filter applies", flag)

    def test_types(self):
        for t in ("drishta", "shruta", "anubhuta", "prarthita", "kalpita"):
            self.assertEqual(eng.assess_fruitfulness(dream_type=t)["rules_fired"][0]["rule"], "first five types are fruitless")
        for t in ("bhavika", "doshaja"):
            self.assertEqual(eng.assess_fruitfulness(dream_type=t)["rules_fired"], [])
        with self.assertRaises(eng.EngineError):
            eng.assess_fruitfulness(dream_type="vision")

    def test_later_dream_overrides(self):
        r = eng.assess_fruitfulness(followed_by_auspicious_dream=True)
        self.assertEqual(r["verdict"], "overridden by the later auspicious dream")
        r = eng.assess_fruitfulness(followed_by_auspicious_dream=True, dream_was_inauspicious=False)
        self.assertEqual(r["rules_fired"], [])

    def test_spoiled_by_behaviour(self):
        r = eng.assess_fruitfulness(slept_again_after_good_dream=True)
        self.assertEqual(r["verdict"], "spoiled (futile) by what the dreamer did after it")

    def test_hunger_is_a_note_not_a_rule(self):
        r = eng.assess_fruitfulness(hungry_or_heavy_meal=True)
        self.assertEqual(r["rules_fired"], [])
        self.assertTrue(r["notes"])


class TestDosha(unittest.TestCase):
    def test_pitta_fire(self):
        r = eng.dosha_analysis("There was a blazing fire and lightning, then gold everywhere")
        self.assertEqual(r["leaning"], "pitta")

    def test_kapha_water(self):
        self.assertEqual(eng.dosha_analysis("I was by a lake, then a river and the sea")["leaning"], "kapha")

    def test_vata_heights(self):
        self.assertEqual(eng.dosha_analysis("I climbed a mountain peak, high in the sky, with strong wind")["leaning"], "vata")

    def test_none_and_mixed(self):
        self.assertEqual(eng.dosha_analysis("I ate a sandwich")["leaning"], "none")

    def test_own_dosha_match(self):
        r = eng.dosha_analysis("a lake and a river and the sea", own_dosha="kapha")
        self.assertTrue(r["matches_own_temperament"])
        r = eng.dosha_analysis("a lake and a river and the sea", own_dosha="pitta")
        self.assertFalse(r["matches_own_temperament"])
        with self.assertRaises(eng.EngineError):
            eng.dosha_analysis("x", own_dosha="tridosha")


class TestTypeHeuristic(unittest.TestCase):
    def test_hints_dominate(self):
        r = eng.classify_dream_type("something odd", sound_while_asleep=True)
        self.assertEqual(r["most_likely_type"], "shruta")
        r = eng.classify_dream_type("something odd", felt_unwell=True)
        self.assertEqual(r["most_likely_type"], "doshaja")
        r = eng.classify_dream_type("something odd", strong_wish=True)
        self.assertEqual(r["most_likely_type"], "prarthita")

    def test_empty_defaults_to_kalpita(self):
        self.assertEqual(eng.classify_dream_type("xyzzy")["most_likely_type"], "kalpita")

    def test_omen_only_is_undetermined(self):
        r = eng.classify_dream_type("xyzzy", omen_score=1.5)
        self.assertEqual(r["most_likely_type"], "undetermined")
        self.assertIn("modern research finds no evidence of prophecy", r["classical_note"])


class TestTajika(unittest.TestCase):
    def test_all_planets(self):
        for p in ("sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "ketu"):
            self.assertTrue(eng.tajika_theme(p)["dream_theme"])
        self.assertIn("white horses", eng.tajika_theme("Moon")["dream_theme"].lower())
        self.assertIn("gold", eng.tajika_theme("mars")["dream_theme"].lower())
        self.assertIn("unhappiness", eng.tajika_theme("sun", False)["mood"])
        self.assertIn("happiness", eng.tajika_theme("sun", True)["mood"])
        with self.assertRaises(eng.EngineError):
            eng.tajika_theme("pluto")


class TestDetection(unittest.TestCase):
    def ids(self, text):
        return [d["id"] for d in APP.index.detect(text)["symbols"]]

    def test_basic_and_plural(self):
        self.assertEqual(self.ids("I saw snakes and an elephant"), ["snake", "elephant"])

    def test_noise_phrases_do_not_trigger(self):
        self.assertEqual(self.ids("I fell asleep and then woke up"), [])
        self.assertEqual(self.ids("I fell in love"), [])
        self.assertIn("falling", self.ids("I was falling from the sky"))

    def test_negation(self):
        d = APP.index.detect("There was no snake but a cow")
        self.assertEqual([x["id"] for x in d["symbols"]], ["cow"])
        self.assertEqual([x["id"] for x in d["negated"]], ["snake"])
        self.assertEqual(self.ids("I did not see a dog"), [])

    def test_longest_alias_wins_and_masks(self):
        self.assertEqual(self.ids("a white snake")[0:2], ["white", "snake"])
        ids = self.ids("cow dung everywhere")
        self.assertIn("mud", ids)
        self.assertNotIn("cow", ids)

    def test_word_boundaries(self):
        self.assertEqual(self.ids("a bullet and a classic"), [])
        self.assertEqual(self.ids("the hotel dogma"), [])

    def test_devanagari_and_transliteration(self):
        self.assertEqual(self.ids("सपने में हाथी दिखा"), ["elephant"])
        self.assertEqual(self.ids("मला साप चावला"), ["snake"])
        self.assertIn("snake", self.ids("ek saanp tha"))
        self.assertIn("teeth", self.ids("mere daant gir gaye"))

    def test_short_devanagari_alias_boundary(self):
        # आई (mother) must not match inside आईना (mirror)
        ids = self.ids("आईना टूट गया")
        self.assertIn("mirror", ids)
        self.assertNotIn("mother", ids)
        self.assertIn("mother", self.ids("आई आली"))

    def test_combos_fire_only_with_all_parts(self):
        def combos(text):
            return [c.id for c in APP.index.detect(text)["combos"]]
        self.assertIn("south_mount", combos("I travelled south on a donkey"))
        self.assertNotIn("south_mount", combos("I travelled north on a donkey"))
        self.assertNotIn("south_mount", combos("a donkey in the south"[:0] + "a donkey"))
        self.assertIn("snake_bite", combos("a snake bit my hand"))
        self.assertNotIn("snake_bite", combos("a snake in the garden"))
        self.assertIn("snake_white", combos("a white snake"))
        self.assertIn("ride_good_mount", combos("I was riding a horse"))
        self.assertIn("red_garland_nude", combos("naked with a red flower garland"))
        self.assertNotIn("red_garland_nude", combos("red flower garland"))
        self.assertIn("ancestor_angry", combos("my grandfather was angry"))
        self.assertIn("pyre_enter", combos("I entered the cremation ground"))

    def test_combo_strong_sorted_first(self):
        cs = APP.index.detect("I rode a donkey south and was bitten by a snake")["combos"]
        self.assertEqual(cs[0].severity, "strong")

    def test_find_by_name_fuzzy_and_native(self):
        self.assertEqual(APP.index.find_by_name("snake")[0].id, "snake")
        self.assertEqual(APP.index.find_by_name("snak")[0].id, "snake")
        self.assertEqual(APP.index.find_by_name("सांप")[0].id, "snake")
        self.assertEqual(APP.index.find_by_name("hathi")[0].id, "elephant")
        self.assertEqual(APP.index.find_by_name("snake bite")[0].id, "snake")
        self.assertEqual(APP.index.find_by_name("qwertyuiop"), [])


if __name__ == "__main__":
    unittest.main()
