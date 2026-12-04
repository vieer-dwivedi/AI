"""Integrity tests for the knowledge-base data."""
import re

import pytest

from karma_analogies import ANALOGIES
from karma_compare import DIMENSIONS, TYPES
from karma_concepts1 import CONCEPTS_1
from karma_concepts2 import CONCEPTS_2
from karma_faq import FAQS
from karma_glossary import GLOSSARY
from karma_jyotisha import CHECKLIST, MAPPINGS
from karma_practices import PRACTICES, SITUATIONS, STUDY_PATHS, THINKERS
from karma_schools import COMPARISON_QUESTIONS, DEBATES, SCHOOLS
from karma_sources import SOURCE_BY_ID, SOURCES
from karma_stories import STORIES
from karma_texts import TEXTS

from karma_extra2 import EXTRA_CONCEPTS

CONCEPTS = CONCEPTS_1 + CONCEPTS_2 + EXTRA_CONCEPTS
CONCEPT_IDS = {c["id"] for c in CONCEPTS}
TEXT_IDS = {t["id"] for t in TEXTS}
VALID_VER = {"verified_online", "recalled_standard", "fragment_online"}


def unique(items, key="id"):
    ids = [i[key] for i in items]
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]


def test_unique_ids():
    for coll in (CONCEPTS, TEXTS, FAQS, STORIES, ANALOGIES, SCHOOLS, DEBATES, PRACTICES, SITUATIONS, MAPPINGS, THINKERS, SOURCES):
        unique(coll)


def test_core_concepts_present():
    for cid in ("sanchita", "prarabdha", "kriyamana", "agami", "vartamana"):
        assert cid in CONCEPT_IDS


@pytest.mark.parametrize("c", CONCEPTS, ids=lambda c: c["id"])
def test_concept_fields(c):
    for f in ("term", "devanagari", "english", "category", "summary", "confidence"):
        assert c[f].strip(), f
    assert c["explanation"], "needs explanation"
    assert all(len(p) > 40 for p in c["explanation"])
    for r in c["see_also"]:
        assert r in CONCEPT_IDS, r
    for s in c["sources"]:
        assert s in SOURCE_BY_ID, s
    for t in c["texts"]:
        assert t in TEXT_IDS, t


@pytest.mark.parametrize("t", TEXTS, ids=lambda t: t["id"])
def test_text_fields(t):
    assert t["work"] in SOURCE_BY_ID
    assert t["verification"] in VALID_VER
    assert t["paraphrase"].strip()
    if t["language"] in ("sanskrit", "pali"):
        assert t["original"].strip()
    assert t["topics"]


def test_core_triad_texts_are_verified():
    for tid in ("tattvabodha-prarabdha", "tattvabodha-sancita", "tattvabodha-agami", "ys-2-13", "bs-4-1-15", "bs-4-1-19", "bg-4-37"):
        t = next(x for x in TEXTS if x["id"] == tid)
        assert t["verification"] == "verified_online", tid


def test_sources_shape():
    kinds = {"scripture", "smriti", "commentary", "treatise", "teacher", "modern", "reference"}
    for s in SOURCES:
        assert s["kind"] in kinds, s["id"]
        assert s["title"] and s["note"]
        if "url" in s:
            assert s["url"].startswith("https://"), s["id"]


@pytest.mark.parametrize("o", FAQS, ids=lambda o: o["id"])
def test_faq(o):
    assert o["q"].endswith("?") and len(o["a"]) > 60
    for c in o["concepts"]:
        assert c in CONCEPT_IDS, c
    for s in o["sources"]:
        assert s in SOURCE_BY_ID, s


def test_stories_analogies_practices():
    for s in STORIES:
        assert s["source_work"] in SOURCE_BY_ID, s["id"]
        assert s["summary"] and s["lessons"] and s["karma_reading"]
    for a in ANALOGIES:
        assert a["mapping"] and a["image"]
        for s in a["sources"]:
            assert s in SOURCE_BY_ID
        for t in a["texts"]:
            assert t in TEXT_IDS
    for p in PRACTICES:
        for t in p["targets"]:
            assert t in TYPES
        for s in p["sources"]:
            assert s in SOURCE_BY_ID
        for t in p["texts"]:
            assert t in TEXT_IDS


def test_schools_and_matrix():
    ids = {s["id"] for s in SCHOOLS}
    for s in SCHOOLS:
        for src in s["sources"]:
            assert src in SOURCE_BY_ID, (s["id"], src)
        for f in ("sanchita", "prarabdha", "kriyamana", "mechanism", "liberation_and_karma", "caveats"):
            assert s[f].strip(), (s["id"], f)
    for q in COMPARISON_QUESTIONS:
        assert set(q["answers"]) == ids, (q["id"], ids ^ set(q["answers"]))
    for d in DEBATES:
        assert len(d["positions"]) >= 2 and d["assessment"]
        for p in d["positions"]:
            for s in p["sources"]:
                assert s in SOURCE_BY_ID, (d["id"], s)


def test_compare_dimensions_complete():
    for d in DIMENSIONS:
        assert set(d["values"]) == set(TYPES), d["id"]


def test_jyotisha_flags():
    for m in MAPPINGS:
        assert m["status"] in {"classical", "interpretive", "synthesis"}, m["id"]
        assert m["maps_to"] in TYPES
        assert m["caution"].strip()
        for s in m["sources"]:
            assert s in SOURCE_BY_ID
    assert [c["step"] for c in CHECKLIST] == list(range(1, len(CHECKLIST) + 1))


def test_situations_have_cautions():
    for s in SITUATIONS:
        assert s["cautions"] and s["lenses"]


def test_study_paths_reference_real_tools():
    import karma_server

    tool_names = {t.name for t in __import__("asyncio").run(karma_server.mcp.list_tools())}
    for p in STUDY_PATHS:
        for st in p["steps"]:
            assert st["tool"] in tool_names, st["tool"]


def test_glossary():
    seen = set()
    for g in GLOSSARY:
        assert g["term"] and g["meaning"]
        assert g["term"] not in seen
        seen.add(g["term"])
        for c in g["concepts"]:
            assert c in CONCEPT_IDS, c


def test_no_placeholder_text():
    pat = re.compile(r"\b(TODO|FIXME|lorem ipsum|XXX)\b", re.I)
    from karma_util import flatten
    for coll in (CONCEPTS, TEXTS, FAQS, STORIES, ANALOGIES, SCHOOLS, DEBATES, PRACTICES, MAPPINGS):
        for o in coll:
            assert not pat.search(flatten(o)), o["id"]
