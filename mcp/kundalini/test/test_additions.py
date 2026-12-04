"""Tests for topics added in the second research pass (2026-12-03)."""
import re
import pytest
from conftest import call

NEW = ["lalleshwari", "amrit-desai", "swami-rama", "ramana-maharshi", "osho-kundalini-meditation",
       "ecstatic-seizures-and-epilepsy", "voluntary-controls-research", "faq-common-questions"]


@pytest.mark.parametrize("tid", NEW)
def test_new_topic_loads_and_has_sources(kb, tid):
    t = kb.topics[tid]
    assert t.sources and len(t.body) > 200
    assert call("get_topic", topic_id=tid)["id"] == tid


@pytest.mark.parametrize("query,expected", [
    ("Lal Ded vakhs", "lalleshwari"),
    ("Kripalu Amrit Desai", "amrit-desai"),
    ("Swami Rama Menninger", "swami-rama"),
    ("Osho kundalini meditation shaking", "osho-kundalini-meditation"),
    ("ecstatic seizures epilepsy", "ecstatic-seizures-and-epilepsy"),
    ("Ramana Maharshi heart centre", "ramana-maharshi"),
])
def test_new_topics_findable(kb, query, expected):
    ids = [t.id for _, t in kb.search(query, limit=3)]
    assert expected in ids, f"{query!r} -> {ids}"


def test_osho_meditation_is_low_risk_with_cautions(kb):
    t = kb.topics["osho-kundalini-meditation"]
    assert t.risk == "low" and t.cautions
    assert "modern invention" in t.body


def test_desai_wording_attributed(kb):
    b = kb.topics["amrit-desai"].body
    assert "admitting sexual contact" in b and "1994" in b


def test_epilepsy_topic_does_not_equate_with_kundalini(kb):
    b = kb.topics["ecstatic-seizures-and-epilepsy"].body
    assert "does not show that kundalini experiences are seizures" in b
    assert "11 patients" in b


def test_voluntary_controls_not_overclaimed(kb):
    b = kb.topics["voluntary-controls-research"].body
    assert "not evidence about kundalini" in b and "no control group" in b


def test_new_sources_are_flagged_by_check(kb):
    assert kb.sources["hansen2003"]["check"] == "registry" and kb.sources["hansen2003"].get("pmid")
    assert "doi" not in kb.sources["hansen2003"]       # DOI not confirmed, so not recorded
    for sid in ("lalleshwari-wiki", "desai-wiki", "kripalu-timeline", "green-beyond-biofeedback",
                "osho-kundalini-meditation", "devinsky2008", "ramana-talks"):
        assert kb.sources[sid]["check"] == "web"


def test_third_pass_topics(kb):
    for tid in ("modern-kundalini-three-trends", "kularnava-tantra", "paramahansa-yogananda"):
        assert tid in kb.topics and kb.topics[tid].sources
    assert "no composition date" in kb.topics["kularnava-tantra"].body
    ids = [t.id for _, t in kb.search("physicalisation psychologisation Foxen", limit=3)]
    assert "modern-kundalini-three-trends" in ids


def test_enriched_topics(kb):
    assert "five chapters" in kb.topics["shiva-samhita"].body and "before 1500" in kb.topics["shiva-samhita"].body
    assert "389 verses" in kb.topics["hatha-yoga-pradipika"].body
    g = kb.topics["gorakhnath"].body
    assert "Guy Beck" in g and "Mallinson" in g
    j = kb.topics["jnaneshwar"].body
    assert "1275-1296" in j and "not confirmed" in j
    for t in ("shiva-samhita", "hatha-yoga-pradipika", "svatmarama", "gorakhnath", "jnaneshwar"):
        assert len(kb.topics[t].body) > 300, t


def test_fifth_pass_enrichments(kb):
    assert "8 September 1887" in kb.topics["sivananda"].body
    assert "1 July 1931" in kb.topics["stanislav-and-christina-grof"].body
    assert "Z code" in kb.topics["david-lukoff"].body and "personal testimony" in kb.topics["david-lukoff"].body
    assert "Boden Professor" in kb.topics["james-mallinson"].body
    for t in ("sivananda", "stanislav-and-christina-grof", "david-lukoff", "james-mallinson"):
        assert len(kb.topics[t].body) > 350, t


def test_vivekananda_and_ramakrishna(kb):
    v = kb.topics["vivekananda"].body
    assert "lotus of the kundalini" in v and "nineteenth-century reading" in v
    r = kb.topics["ramakrishna"].body
    assert "18 February 1836" in r and "should be checked" in r
    assert kb.sources["vivekananda1896"]["check"] == "web"


def test_last_thin_topics_enriched(kb):
    assert "over 3,000 verses" in kb.topics["tirumantiram"].body
    assert "22 chapters" in kb.topics["netra-tantra"].body and "700-850" in kb.topics["netra-tantra"].body
    y = kb.topics["yogayajnavalkya"].body
    assert "504 verses" in y and "David Gordon White" in y
    assert "eighteen" in kb.topics["tamil-siddha"].body


def test_final_enrichments(kb):
    assert "15 December 1865" in kb.topics["john-woodroffe"].body
    m = kb.topics["muktananda"].body
    assert "allegations, not adjudicated findings" in m and "1983" in m and "1994" in m
    assert "Subhash Shetty" in kb.topics["siddha-yoga"].body
    assert "Bhaskararaya" in kb.topics["shri-vidya"].body
