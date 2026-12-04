"""Data integrity tests: every file loads, every reference resolves, and key facts match what the sources say.

Run all tests:   cd mcp/swapna && python -m unittest discover -s test -v
"""

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sw_core import CATEGORIES, STANCES, KnowledgeError, Sources, parse_blocks, tokenize, normalize  # noqa: E402
from sw_interpret import Swapna  # noqa: E402
from sw_symbols import OUTCOMES, VERDICTS  # noqa: E402

APP = Swapna()
DATA = os.path.join(os.path.dirname(HERE), "data")


class TestLoading(unittest.TestCase):
    def test_health_ok(self):
        h = APP.health()
        self.assertTrue(h["ok"], h["problems"])

    def test_minimum_coverage(self):
        h = APP.health()
        self.assertGreaterEqual(h["topics"], 120)
        self.assertGreaterEqual(h["symbols"], 130)
        self.assertGreaterEqual(h["combo_rules"], 30)
        self.assertGreaterEqual(h["sources"], 55)
        for cat in ("foundations", "vedic", "purana", "ayurveda", "jyotish", "timing", "remedy", "world", "psychology", "science", "lucid", "case", "safety", "glossary", "faq", "practice"):
            self.assertIn(cat, h["topic_categories"], cat)

    def test_every_topic_has_content_and_valid_labels(self):
        for e in APP.kb.all():
            self.assertIn(e.category, CATEGORIES, e.id)
            self.assertIn(e.stance, STANCES, e.id)
            self.assertGreater(len(e.summary), 40, e.id)
            self.assertTrue(e.title, e.id)

    def test_topic_ids_unique_and_slugged(self):
        ids = [e.id for e in APP.kb.all()]
        self.assertEqual(len(ids), len(set(ids)))
        for i in ids:
            self.assertRegex(i, r"^[a-z0-9][a-z0-9_\-]*$")

    def test_related_ids_resolve(self):
        problems = [p for p in APP.kb.validate(APP.sources) if not any(f"related id {t!r}" in p for t in APP.TOOL_NAMES)]
        self.assertEqual(problems, [])

    def test_text_stance_topics_cite_sources(self):
        # a topic claiming to report a text must name at least one source
        for e in APP.kb.all():
            if e.stance in ("text", "science") and e.category != "glossary":
                self.assertTrue(e.sources, f"{e.id} has stance {e.stance} but no sources")

    def test_all_source_keys_valid_and_checked(self):
        s = APP.sources
        for k in s.keys():
            item = s.items[k]
            self.assertIn(item["check"], ("registry", "web", "reference"), k)
            self.assertGreater(len(item["citation"]), 30, k)
        # registry-level entries must carry a DOI
        for k in s.keys():
            if s.items[k]["check"] == "registry":
                self.assertIn("doi:", s.items[k]["citation"], k)

    def test_every_source_is_used_somewhere(self):
        used = set()
        for e in APP.kb.all():
            used.update(e.sources)
        for sym in APP.index.symbols.values():
            used.update(k for k, _ in sym.classical)
        for c in APP.index.combos:
            used.update(c.sources)
        unused = [k for k in APP.sources.keys() if k not in used]
        self.assertEqual(unused, [], f"unused sources: {unused}")

    def test_no_lookalike_or_odd_characters_in_data(self):
        pat = re.compile(r"[\u0400-\u04FF\u0370-\u03FF\u200b\ufeff]")
        for root, _, files in os.walk(DATA):
            for f in files:
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    for n, line in enumerate(fh, 1):
                        self.assertIsNone(pat.search(line), f"{f}:{n} has a Cyrillic/Greek/zero-width character")

    def test_malformed_blocks_rejected(self):
        with self.assertRaises(KnowledgeError):
            parse_blocks("=== Bad ID\ntitle: x\ncategory: faq\nstance: text\n\nbody", "t")
        with self.assertRaises(KnowledgeError):
            parse_blocks("=== ok\ntitle: x\ncategory: nonsense\nstance: text\n\nbody text here that is long enough", "t")
        with self.assertRaises(KnowledgeError):
            parse_blocks("=== ok\ntitle: x\ncategory: faq\nstance: wrong\n\nbody text here that is long enough", "t")
        with self.assertRaises(KnowledgeError):
            parse_blocks("=== ok\ntitle: x\ncategory: faq\n\nbody", "t")


class TestSymbolData(unittest.TestCase):
    def test_verdict_and_outcome_vocab(self):
        for s in APP.index.symbols.values():
            self.assertIn(s.verdict, VERDICTS, s.id)
            for o in s.outcomes:
                self.assertIn(o, OUTCOMES, s.id)

    def test_classical_symbols_have_sources(self):
        for s in APP.index.symbols.values():
            if s.verdict != "unclassed":
                self.assertTrue(s.classical, s.id)
            for k, t in s.classical:
                self.assertIn(k, APP.sources, f"{s.id}: {k}")
                self.assertGreater(len(t), 15, f"{s.id}: short reading")

    def test_popular_and_psych_present_for_most(self):
        n = len(APP.index.symbols)
        self.assertGreater(sum(1 for s in APP.index.symbols.values() if s.popular), n * 0.9)
        self.assertGreater(sum(1 for s in APP.index.symbols.values() if s.psych), n * 0.9)

    def test_alias_collisions_absent(self):
        self.assertEqual([p for p in APP.index.validate(APP.sources) if p.startswith("alias")], [])

    def test_hindi_and_marathi_coverage(self):
        dev = [s for s in APP.index.symbols.values() if any("\u0900" <= ch <= "\u097F" for a in s.aliases for ch in a)]
        self.assertGreater(len(dev), 100)

    def test_key_classical_facts(self):
        """Spot-check that central statements are present with the right source (guards against accidental edits)."""
        def readings(sid):
            return {k: t for k, t in APP.index.get(sid).classical}
        self.assertIn("riding", readings("elephant")["agni"])
        self.assertIn("south", readings("buffalo")["bvp"])
        self.assertIn("teeth", readings("teeth")["charaka"])
        self.assertIn("always fatal", readings("teeth")["sushruta"])
        self.assertIn("wealth", readings("snake")["bvp"])
        self.assertEqual(APP.index.get("snake").verdict, "mixed")
        self.assertEqual(APP.index.get("teeth").verdict, "ashubha")
        self.assertEqual(APP.index.get("elephant").verdict, "shubha")
        self.assertIn("death", readings("death")["agni"].lower() + " ")
        self.assertIn("donkey", readings("donkey")["valm-ayodhya"])
        self.assertIn("oil", readings("oil")["valm-sundara"])
        self.assertIn("auspicious", readings("death")["agni"])

    def test_combo_rules_reference_real_symbols(self):
        self.assertEqual([p for p in APP.index.validate(APP.sources) if p.startswith("combo")], [])


class TestSearchTokenising(unittest.TestCase):
    def test_normalize_folds_iast(self):
        self.assertEqual(normalize("Svapna Śāstra, Ṛgveda"), "svapna sastra, rgveda")
        self.assertEqual(tokenize("स्वप्न shastra"), ["स्वप्न", "shastra"])

    def test_search_finds_expected_topics(self):
        cases = {
            "seven types of dreams": "charaka_seven_types",
            "prahar results of dreams": "prahar_timing",
            "rigveda bad dream hymn": "rigveda_10_164",
            "trijata": "case_trijata",
            "lucid dreaming techniques": "lucid_dreaming_techniques",
            "death omen fear": "death_omen_caution",
            "nightmare treatment": "remedies_modern",
            "tajika planets dream": "tajika_dream_judgement",
            "jain fourteen dreams": "jain_dreams",
            "continuity hypothesis": "continuity_hypothesis",
        }
        for q, want in cases.items():
            ids = [e.id for _, e in APP.kb.search(q, limit=5)]
            self.assertIn(want, ids, f"{q!r} -> {ids}")


    def test_hindi_marathi_queries(self):
        cases = {
            "स्वप्न शास्त्र क्या है": "swapna_shastra_overview",
            "सपने का समय प्रहर": "prahar_timing",
            "बुरा सपना उपाय": "sushruta_remedy",
            "पितर सपना": "faq_dead_relatives",
            "सपना सच होता है": "faq_do_dreams_come_true",
        }
        for q, want in cases.items():
            ids = [e.id for _, e in APP.kb.search(q, limit=5)]
            self.assertIn(want, ids, f"{q!r} -> {ids}")

    def test_typo_tolerance(self):
        for q, want in {"charka seven tipes of dreams": "charaka_seven_types", "nightmair treetment": "remedies_modern",
                        "lusid dreaming tecniques": "lucid_dreaming_techniques"}.items():
            ids = [e.id for _, e in APP.kb.search(q, limit=5)]
            self.assertIn(want, ids, f"{q!r} -> {ids}")

    def test_search_filters(self):
        res = APP.kb.search("dream", category="science", limit=30)
        self.assertTrue(res and all(e.category == "science" for _, e in res))
        res = APP.kb.search("dream", stance="critique", limit=30)
        self.assertTrue(res and all(e.stance == "critique" for _, e in res))
        self.assertEqual(APP.kb.search("zzzzqqqq"), [])

    def test_get_topic_forgiving_ids(self):
        self.assertEqual(APP.kb.get("Charaka Seven Types").id, "charaka_seven_types")
        with self.assertRaises(KnowledgeError):
            APP.kb.get("no_such_topic")


if __name__ == "__main__":
    unittest.main()
