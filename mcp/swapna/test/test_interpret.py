"""Tests for the high-level behaviour: interpretation, lookups, comparison, remedies, journal."""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sw_interpret import DISCLAIMER, Journal, Swapna  # noqa: E402

APP = Swapna()


class TestInterpret(unittest.TestCase):
    def test_empty_description_rejected(self):
        with self.assertRaises(ValueError):
            APP.interpret("   ")

    def test_auspicious_dream(self):
        r = APP.interpret("A Brahmin blessed me and gave me a book, then I climbed a hill")
        self.assertEqual(r["lean_key"], "auspicious")
        self.assertNotIn("death_omen_note", r)
        self.assertTrue(any("Do not go back to sleep" in t for t in r["what_classical_texts_advise"]))
        self.assertEqual(r["disclaimer"], DISCLAIMER)

    def test_inauspicious_dream_has_safety_framing(self):
        r = APP.interpret("I rode a donkey towards the south, smeared with oil, with a dark woman in red dragging me")
        self.assertEqual(r["lean_key"], "inauspicious")
        self.assertIn("death_omen_note", r)
        self.assertIn("not a reason to fear", r["death_omen_note"])
        self.assertEqual(r["combinations"][0]["severity"], "strong")
        self.assertTrue(any("go back to sleep" in t for t in r["what_classical_texts_advise"]))

    def test_mixed_dream(self):
        r = APP.interpret("I climbed a hill and then my teeth fell out")
        self.assertEqual(r["lean_key"], "mixed")

    def test_unknown_dream(self):
        r = APP.interpret("I was standing there thinking about xyzzy")
        self.assertEqual(r["lean_key"], "none")
        self.assertIn("no_symbols_note", r)

    def test_crisis_text_adds_support_first(self):
        r = APP.interpret("I dreamt about snakes and I want to die")
        self.assertIn("support_note", r)
        self.assertIn("14416", r["support_note"])
        self.assertIn("112", r["support_note"])
        self.assertNotIn("support_note", APP.interpret("I dreamt about snakes"))

    def test_timing_and_filters(self):
        r = APP.interpret("I saw an elephant", time_of_night="05:00", dream_date="2026-12-04", slept_again=True)
        self.assertEqual(r["context"]["timing"]["watch"], 4)
        self.assertIn("window_ends_on_or_before", r["context"]["timing"])
        fr = r["context"]["classical_fruitfulness"]
        self.assertEqual(fr["verdict"], "spoiled (futile) by what the dreamer did after it")

    def test_daytime_time_marks_fruitless(self):
        r = APP.interpret("I saw an elephant", time_of_night="14:00")
        self.assertIn("ineffectual", r["context"]["classical_fruitfulness"]["verdict"])

    def test_own_dosha_match(self):
        r = APP.interpret("I was swimming in a lake and a river", own_dosha="kapha")
        self.assertTrue(r["context"]["dosha"]["matches_own_temperament"])
        self.assertIn("ineffectual", r["context"]["classical_fruitfulness"]["verdict"])

    def test_negated_symbols_reported(self):
        r = APP.interpret("There was no snake, only a cow")
        self.assertEqual([s["id"] for s in r["symbols_found"]], ["cow"])
        self.assertEqual(r["ignored_as_negated"], ["snake"])

    def test_compact_when_many_symbols(self):
        text = "elephant horse bull cow dog crow snake monkey buffalo lion fish bee gold"
        r = APP.interpret(text)
        self.assertGreater(len(r["symbols_found"]), 8)
        self.assertTrue(any("more_readings" in s for s in r["symbols_found"]))

    def test_sources_cited_resolve(self):
        r = APP.interpret("A snake bit me and I fell from a mountain")
        for k, v in r["sources_cited"].items():
            self.assertIn(k, APP.sources)
            self.assertEqual(v, APP.sources.cite(k))

    def test_output_is_json_serialisable(self):
        json.dumps(APP.interpret("हाथी पर चढ़ा और साँप ने काटा", time_of_night="4:30 am"), ensure_ascii=False)

    def test_every_symbol_alone_interprets(self):
        for sid, s in APP.index.symbols.items():
            r = APP.interpret(s.aliases[0])
            ids = [x["id"] for x in r["symbols_found"]]
            self.assertIn(sid, ids, f"first alias of {sid} ({s.aliases[0]!r}) not detected as itself: {ids}")


class TestSequence(unittest.TestCase):
    def test_later_dream_decides(self):
        r = APP.judge_sequence(["My teeth fell out", "A Brahmin blessed me and gave me a book"])
        self.assertIn("dream 2", r["verdict"])
        self.assertIn("auspicious", r["verdict"])
        r = APP.judge_sequence(["A Brahmin blessed me", "I rode a donkey south"])
        self.assertIn("inauspicious", r["verdict"])

    def test_unclear_last_dream(self):
        r = APP.judge_sequence(["My teeth fell out", "I was at a party"])
        self.assertIn("mixed", r["verdict"])

    def test_needs_two(self):
        with self.assertRaises(ValueError):
            APP.judge_sequence(["one only"])


class TestLookups(unittest.TestCase):
    def test_lookup(self):
        r = APP.lookup("snake")
        self.assertTrue(r["found"])
        m = r["matches"][0]
        self.assertEqual(m["id"], "snake")
        self.assertTrue(m["classical_readings"])
        self.assertIn("popular_label", m)
        self.assertFalse(APP.lookup("qwertyuiop")["found"])

    def test_lookup_unclassed_says_so(self):
        m = APP.lookup("tiger")["matches"][0]
        self.assertIn("classical_note", m)

    def test_list_symbols_filters(self):
        r = APP.list_symbols(group="animal")
        self.assertTrue(r["symbols"] and all(s["group"] == "animal" for s in r["symbols"]))
        r = APP.list_symbols(verdict="shubha", limit=1000)
        self.assertTrue(all(s["classical_verdict"] == "shubha" for s in r["symbols"]))
        r = APP.list_symbols(outcome="death-omen", limit=1000)
        self.assertGreater(r["count"], 10)

    def test_symbols_by_outcome(self):
        r = APP.symbols_by_outcome("wealth")
        self.assertGreater(r["count"], 15)
        self.assertIn("error", APP.symbols_by_outcome("fame-and-glory"))
        r = APP.symbols_by_outcome("death omen")
        self.assertGreater(r["count"], 10)

    def test_topic_and_sources(self):
        t = APP.topic("charaka_seven_types")
        self.assertTrue(t["source_citations"])
        self.assertEqual(t["source_citations"][0]["key"], "charaka")
        self.assertIn("seven", t["summary"])

    def test_search_reports_symbols(self):
        r = APP.search("meaning of snake dream")
        self.assertIn("snake", [s["id"] for s in r["symbols_matched"]])

    def test_compare_and_remedies_and_cases(self):
        r = APP.compare_traditions("snake")
        self.assertEqual(r["symbol"]["id"], "snake")
        self.assertIn("honest_limit", r)
        for kind in ("all", "vedic", "puranic", "ayurvedic", "islamic", "popular", "modern", "rules"):
            self.assertTrue(APP.remedies(kind)["topics"], kind)
        self.assertIn("error", APP.remedies("magic"))
        self.assertTrue(APP.cases()["cases"])
        self.assertTrue(APP.cases("Trijata")["found"])
        self.assertFalse(APP.cases("zzzz")["found"])

    def test_glossary(self):
        self.assertIn("matches", APP.glossary("prahara"))
        self.assertTrue(APP.glossary()["glossary"])

    def test_overview(self):
        o = APP.overview()
        self.assertGreaterEqual(o["stats"]["symbols"], 130)


class TestJournal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "sub", "journal.json")
        self.j = Journal(self.path, APP)

    def test_roundtrip(self):
        a = self.j.add("A snake bit my hand and I climbed a tree", date="2026-12-01", time="04:40", mood="Calm", tags=["Snake ", "tree"], lucid=True)
        self.assertEqual(a["saved"]["id"], "d0001")
        self.assertEqual(a["saved"]["watch"], 4)
        self.assertIn("snake", a["saved"]["symbols"])
        self.assertEqual(a["saved"]["tags"], ["snake", "tree"])
        self.assertEqual(a["saved"]["mood"], "calm")
        self.j.add("My teeth fell out", date="2026-12-02")
        lst = self.j.list()
        self.assertEqual([e["id"] for e in lst["entries"]], ["d0002", "d0001"])
        self.assertEqual(self.j.list(since="2026-12-02")["entries"][0]["id"], "d0002")
        self.assertEqual(self.j.search("snake")["count"], 1)
        self.assertEqual(self.j.search("teeth fell")["count"], 1)
        self.assertEqual(self.j.search("elephant")["count"], 0)
        self.assertTrue(os.path.exists(self.path))

    def test_ids_never_reused_after_delete(self):
        self.j.add("elephant", date="2026-12-01")
        self.j.add("horse", date="2026-12-01")
        self.assertTrue(self.j.delete("d0002")["deleted"])
        self.assertFalse(self.j.delete("d0002")["deleted"])
        self.assertEqual(self.j.add("bull", date="2026-12-02")["saved"]["id"], "d0003")

    def test_patterns(self):
        self.assertEqual(self.j.patterns()["entries"], 0)
        for i, t in enumerate(["snake and water", "a snake again", "snake at the river", "an elephant"]):
            self.j.add(t, date=f"2026-11-{i + 1:02d}", time="05:00" if i < 2 else None, mood="fear" if i < 3 else "joy", recurring=(i == 1))
        p = self.j.patterns()
        self.assertEqual(p["entries"], 4)
        self.assertEqual(p["most_frequent_symbols"][0], {"symbol": "snake", "dreams": 3})
        self.assertIn("snake", p["recurring_symbols"])
        self.assertEqual(p["moods"], {"fear": 3, "joy": 1})
        self.assertEqual(p["dreams_by_watch_of_night"], {"4": 2})
        self.assertEqual(p["marked_recurring"], 1)
        self.assertTrue(p["notes"])
        self.assertIn(self.path, p["privacy"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.j.add("  ")
        with self.assertRaises(ValueError):
            self.j.add("x", date="12/01/2026")
        with self.assertRaises(ValueError):
            self.j.search(" ")

    def test_corrupt_file_reports(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as fh:
            json.dump({"hello": 1}, fh)
        with self.assertRaises(ValueError):
            self.j.list()

    def test_unicode_survives(self):
        self.j.add("सपने में हाथी", date="2026-12-01")
        self.assertEqual(Journal(self.path, APP).list()["entries"][0]["text"], "सपने में हाथी")
        self.assertIn("elephant", Journal(self.path, APP).list()["entries"][0]["symbols"])


if __name__ == "__main__":
    unittest.main()
