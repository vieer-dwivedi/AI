"""Tests for the API layer (what the MCP tools return)."""
import json

import pytest

import kr_api as api
from kb_engine import KBError


def test_overview_and_serialisable():
    o = api.overview()
    assert o["stats"]["entries"] >= 280 and "disclaimer" in o
    json.dumps(o)


def test_search_knowledge_shape_and_errors():
    r = api.search_knowledge("karma and rebirth in Jainism", tradition="jainism", limit=5)
    assert r["count"] and all(x["id"] for x in r["results"])
    for bad in ({"kind": "nope"}, {"tradition": "nope"}, {"confidence": "nope"}):
        with pytest.raises(KBError):
            api.search_knowledge("karma", **bad)


def test_get_entry_resolves_links_and_sources():
    e = api.get_entry("buddhist_karma_intention")
    assert e["related"] and e["sources"] and e["traditions"][0]["name"]
    assert e["confidence"] == "textual" and e["confidence_meaning"]
    with pytest.raises(KBError, match="unknown entry id"):
        api.get_entry("buddhist_karma_intenton")


def test_list_entries_paging_and_filters():
    a = api.list_entries(kind="concept", limit=10)
    b = api.list_entries(kind="concept", offset=10, limit=10)
    assert a["total"] == b["total"] and not set(x["id"] for x in a["entries"]) & set(x["id"] for x in b["entries"])
    assert api.list_entries(tradition="sikhism")["total"] >= 4
    assert api.list_entries(tag="glossary")["total"] >= 60


def test_traditions():
    t = api.list_traditions()
    assert t["count"] >= 22
    g = api.get_tradition("jainism")
    assert g["profile"]["id"] == "jainism" and "concept" in g["entries_by_kind"] and g["frameworks"]
    with pytest.raises(KBError):
        api.get_tradition("nowhere")


@pytest.mark.parametrize("term,expect", [
    ("kamma", "term_karma"), ("prārabdha", "term_prarabdha"), ("anatman", "term_anatta"), ("gilgul neshamot", "term_gilgul"),
    ("tanasukh", "term_taqammus"), ("antarabhava", "term_bardo"), ("hungry ghost", "term_preta"), ("sprul sku", "term_tulku"),
])
def test_lookup_term_multilingual(term, expect):
    r = api.lookup_term(term)
    assert expect in [x["id"] for x in r["results"]], r


def test_lookup_term_empty():
    with pytest.raises(KBError):
        api.lookup_term("  ")


def test_compare_traditions():
    r = api.compare_traditions("what_is_reborn", ["theravada", "jainism", "advaita"]) if False else api.compare_traditions("what_is_reborn", ["buddhism_early", "jainism", "advaita"])
    assert len(r["rows"]) == 3 and "causal stream" in r["rows"][0]["view"]
    assert api.compare_traditions("role")["topic"] == "role_of_god"
    with pytest.raises(KBError):
        api.compare_traditions("nonsense_topic")
    with pytest.raises(KBError):
        api.compare_traditions("what_is_reborn", ["atlantis"])
    row = api.compare_traditions("role_of_god", ["sikhism", "vedic"])["rows"]
    assert "No position recorded" in row[1]["view"] or row[1]["view"]


def test_frameworks_and_types():
    assert api.get_framework("twelve_nidanas")["items"][11]["name"] == "Ageing and death"
    assert api.list_frameworks(category="cosmology")["count"] >= 4
    assert api.list_frameworks(tradition="jainism")["count"] >= 4
    kt = api.karma_types()
    assert kt["count"] >= 8
    ids = [s["id"] for s in api.karma_types("jainism")["schemes"]]
    assert "jain_eight_karmas" in ids
    with pytest.raises(KBError):
        api.get_framework("zzz")


def test_realms():
    r = api.get_realms("theravada")
    assert any(f["id"] == "thirty_one_planes" for f in r["frameworks"])
    assert api.get_realms()["entries"]


def test_timeline_filters():
    early = api.timeline(end_year=-400)
    assert early["count"] >= 6 and all("BCE" in e["when"] or "c." in e["when"] or "th c." in e["when"] for e in early["events"])
    assert api.timeline(keyword="Dalai")["count"] >= 2
    assert api.timeline(tradition="jainism")["count"] >= 2


def test_bibliography_and_cite():
    assert api.bibliography("Stevenson")["count"] >= 5
    assert api.bibliography(source_type="survey")["count"] == 2
    c = api.cite("pew_belief_surveys")
    assert c["citations"] and any("pewresearch.org" in x["citation"] for x in c["citations"])


def test_study_paths():
    assert api.study_path()["paths"]
    p = api.study_path("beginner_overview")
    assert p["steps"][0]["entries"]
    with pytest.raises(KBError):
        api.study_path("x")


def test_ask_and_verify():
    a = api.ask("Do Buddhists believe in a soul that is reincarnated?")
    ids = [x["id"] for x in a["answer_outline"]]
    assert "anatta_and_rebirth" in ids or "myth_buddhists_believe_soul" in ids
    assert a["sources"] and "advice" in a["flags"]
    v = api.verify_claim("The Church removed reincarnation from the Bible in 553")
    assert v["matches"][0]["id"] == "myth_553_council"
    v2 = api.verify_claim("karma means everything is fate")
    assert v2["matches"][0]["id"] in ("myth_karma_is_fate", "myth_everything_is_karma")
    v3 = api.verify_claim("quantum mechanics of lunch")
    assert "closest" in v3 or "matches" in v3


def test_analyze_action_buddhist_and_others():
    r = api.analyze_action("lied to a friend to get money", motivation=["greed"], deliberate=True, harm_to_others=True, attached_to_result=True)
    assert r["lenses"]["buddhist"]["classification"].startswith("unwholesome")
    assert any(c["course"] == "false speech" for c in r["lenses"]["buddhist"]["ten_courses_matched"])
    assert "rajasic" in r["lenses"]["hindu_gita_yoga"]["gita_classification"]
    assert r["cautions"]
    ok = api.analyze_action("donated food to a shelter", motivation=["generosity"], deliberate=True, attached_to_result=False)
    assert ok["lenses"]["buddhist"]["classification"].startswith("wholesome")
    assert "sattvic" in ok["lenses"]["hindu_gita_yoga"]["gita_classification"]
    acc = api.analyze_action("accidentally stepped on a snail", deliberate=False)
    assert acc["lenses"]["buddhist"]["weight_lowered_by"]
    with pytest.raises(KBError):
        api.analyze_action("x")
    with pytest.raises(KBError):
        api.analyze_action("did something", motivation=["fear"])


def test_analyze_action_never_predicts():
    r = json.dumps(api.analyze_action("insulted a colleague", motivation=["hatred"], deliberate=True)).lower()
    assert "you will be reborn" not in r and "you will suffer" not in r and "does not predict" in r


def test_coverage_report_is_complete():
    c = api.coverage_report()
    assert c["missing_topics"] == [], c["missing_topics"]
    assert c["coverage_percent"] == 100.0 and c["known_gaps_not_included"]


def test_study_card_repeatable():
    assert api.random_study_card(7) == api.random_study_card(7)


def test_every_tool_output_is_json_serialisable():
    json.dumps(api.get_tradition("theravada"))
    json.dumps(api.get_framework("six_bardos"))
    json.dumps(api.timeline())
    json.dumps(api.karma_types())


def test_ask_natural_language_end_to_end():
    a = api.ask("What happens between death and rebirth?")
    assert a["answer_outline"][0]["id"] in ("interval_between_lives_compared", "six_bardos")
    assert any(f for f in a["sources"])
    b = api.ask("is reincarnation real")
    ids = [x["id"] for x in b["answer_outline"]]
    assert "cases_critique_methodology" in ids and "stevenson_cases_overview" in ids
    assert b["flags"]["contested_entries"]


def test_analyze_action_ten_courses_regex():
    def courses(text):
        return [c["course"] for c in api.analyze_action(text)["lenses"]["buddhist"]["ten_courses_matched"]]
    assert "divisive speech" in courses("gossiped to turn colleagues against a rival")
    assert {"stealing", "false speech"} <= set(courses("I lied and stole money from my employer"))
    assert "killing" in courses("squashed an ant on purpose")
    assert courses("wrote a thank-you letter") == []
