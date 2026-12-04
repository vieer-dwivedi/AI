"""Behavioural tests for the engine (search, resolution, tools' logic)."""
import pytest

from karma_engine import KINDS, get_kb
from karma_util import normalize, tokenize

kb = get_kb()


@pytest.mark.parametrize("spelling", ["prarabdha", "Prārabdha", "prArabdha", "praarabdha", "prarabdh", "प्रारब्ध", "Prarabdha karma", "fructifying karma", "fate", "destiny"])
def test_prarabdha_spellings(spelling):
    assert kb.resolve_concept(spelling) == "prarabdha"


@pytest.mark.parametrize("spelling", ["sanchita", "Sañcita", "sanchit", "सञ्चित", "stored karma", "karmic storehouse", "Sanchita Karma"])
def test_sanchita_spellings(spelling):
    assert kb.resolve_concept(spelling) == "sanchita"


@pytest.mark.parametrize("spelling", ["kriyamana", "Kriyamāṇa", "kriyaman", "क्रियमाण", "present karma", "kriyamana karma"])
def test_kriyamana_spellings(spelling):
    assert kb.resolve_concept(spelling) == "kriyamana"


@pytest.mark.parametrize("spelling", ["agami", "Āgāmi", "आगामि", "future karma", "agaami"])
def test_agami_spellings(spelling):
    assert kb.resolve_concept(spelling) == "agami"


def test_unknown_concept_gives_help():
    r = kb.get_concept("zzzzqqq")
    assert "error" in r and "available" in r


def test_depths_grow():
    b = kb.get_concept("prarabdha", "brief")
    s = kb.get_concept("prarabdha", "standard")
    d = kb.get_concept("prarabdha", "deep")
    assert "explanation" not in b and "explanation" in s and "deep" in d
    assert len(str(d)) > len(str(s)) > len(str(b))
    assert any(p.get("original") for p in d["scripture"])
    assert "error" in kb.get_concept("prarabdha", "bogus")


def test_normalize_idempotent_and_ascii():
    for w in ["Śaṅkara", "jīvanmukti", "ज्ञानाग्नि", "Sañcita"]:
        n = normalize(w)
        assert n.isascii() and normalize(n) == n


@pytest.mark.parametrize("query,expected", [
    ("arrow already shot", ("analogy", "archer-arrow")),
    ("potter's wheel", ("analogy", "potters-wheel")),
    ("water on a lotus leaf", ("analogy", "lotus-leaf")),
    ("burnt seed husk rice", ("text", "vyasa-husk")),
    ("does a jnani have prarabdha", ("faq", "faq-jnani-prarabdha")),
    ("jivanmukti", ("concept", "jivanmukti")),
    ("Brahma Sutra 4.1.15", ("text", "bs-4-1-15")),
    ("jati ayu bhoga", ("text", "ys-2-13")),
    ("Buddha and Sivaka", ("story", "sivaka-sutta-story")),
    ("D60 shashtiamsha past life", ("jyotisha", "d60-sanchita")),
    ("kriyamana vs agami", ("debate", "kriyamana-vs-agami")),
    ("icchā anicchā parecchā", ("concept", "ichha-anichha-parechha")),
])
def test_search_finds_expected_in_top3(query, expected):
    top = [(r["kind"], r["id"]) for r in kb.search(query, limit=3)["results"]]
    assert expected in top, top


def test_search_filters_and_limits():
    r = kb.search("karma", kinds=["text"], limit=4)
    assert r["count"] <= 4 and all(x["kind"] == "text" for x in r["results"])
    assert "error" in kb.search("karma", kinds=["nonsense"])
    assert kb.search("")["results"] == []
    assert kb.search("xqzvwk")["count"] == 0
    assert set(KINDS) >= {x["kind"] for x in kb.search("karma", limit=30)["results"]}


def test_answer_question():
    a = kb.answer_question("Can prarabdha be changed?")
    assert a["best_answers"][0]["id" if False else "question"].lower().startswith("can prarabdha")
    assert a["supporting_scripture"] and a["caution"]
    a2 = kb.answer_question("Why do good people suffer?")
    assert "good people" in a2["best_answers"][0]["question"].lower()


def test_compare_types():
    t = kb.compare_karma_types()
    assert {r["dimension"] for r in t["table"]} >= {"definition", "exhaustion", "knowledge_effect"}
    only = kb.compare_karma_types(dimensions=["analogy"], types=["prarabdha", "kriyamana"])
    assert list(only["table"][0]) == ["dimension", "label", "prarabdha", "kriyamana"]
    assert "error" in kb.compare_karma_types(types=["nonsense"])
    assert "error" in kb.compare_karma_types(dimensions=["nonsense"])


def test_scripture_lookup_variants():
    assert kb.get_scripture("bs-4-1-15")["id"] == "bs-4-1-15"
    assert kb.get_scripture("BS 4.1.15")["id"] == "bs-4-1-15"
    assert kb.get_scripture("Yoga Sutra 2.13")["id"] == "ys-2-13"
    assert "error" in kb.get_scripture("nothing here at all qqq")
    assert "kṣapayitvā" in kb.get_scripture("bs-4-1-19")["original"]
    lst = kb.list_scriptures(work="tattvabodha")
    assert lst["count"] >= 6
    assert kb.list_scriptures(topic="arrow")["count"] >= 2
    assert kb.list_scriptures(work="nonexistent")["count"] == 0


def test_schools_debates():
    assert kb.get_school_view("Advaita Vedanta")["id"] == "advaita"
    assert kb.get_school_view("jain")["id"] == "jainism"
    assert "error" in kb.get_school_view("zzz")
    cmp = kb.compare_schools("after_knowledge", ["advaita", "buddhism", "jainism"])
    assert set(cmp["comparisons"][0]["answers"]) == {"advaita", "buddhism", "jainism"}
    assert len(kb.compare_schools()["comparisons"]) == 7
    assert kb.compare_schools("does ripening karma still run after liberation")["comparisons"][0]["id"] == "after_knowledge"
    assert kb.get_debate("jnani-prarabdha")["positions"][0]["sources"][0]["id"]
    assert kb.get_debate("does a jnani still have prarabdha")["id"] == "jnani-prarabdha"
    assert "error" in kb.get_debate("zzzqqq")


def test_analogies_stories_practices_situations():
    assert all("prarabdha" in a["mapping"] for a in kb.get_analogies("prarabdha")["analogies"])
    assert kb.get_analogies(origin="classical")["count"] >= 6
    assert kb.get_stories(story="dasharatha-shravana")["id"] == "dasharatha-shravana"
    assert kb.get_stories(theme="grace")["count"] >= 1
    assert all("kriyamana" in p["targets"] for p in kb.get_practices("kriyamana")["practices"])
    ill = kb.apply_framework("illness")
    assert ill["cautions"] and "disclaimer" in ill
    assert kb.apply_framework("sickness and illness")["id"] == "illness"
    assert "situations" in kb.apply_framework()
    assert "error" in kb.apply_framework("zzzqqq")


def test_jyotisha_flags_and_checklist():
    j = kb.get_jyotisha_framework()
    assert "disclaimer" in j and all("status" in m for m in j["mappings"])
    assert kb.get_jyotisha_framework("checklist")["checklist"][0]["step"] == 1
    assert all(m["maps_to"] == "sanchita" for m in kb.get_jyotisha_framework("sanchita")["mappings"])
    assert kb.get_jyotisha_framework("d60")["mappings"][0]["id"] == "d60-sanchita"


def test_glossary_sources_thinkers_paths():
    assert kb.lookup_term("prārabdha")["terms"][0]["term"] == "prārabdha"
    assert kb.lookup_term("प्रारब्ध")["count"] >= 1
    assert kb.lookup_term("sattā")["terms"][0]["concept_entries"] == ["sanchita"]
    assert "error" in kb.lookup_term("zzzzzqqq")
    assert kb.get_sources(with_url=True)["count"] >= 10
    assert kb.get_source("tattvabodha")["used_by"]["passages"]
    assert "error" in kb.get_source("nope")
    assert kb.get_thinkers("shankara")["count"] == 1
    assert len(kb.study_path()["paths"]) == 4
    assert kb.study_path("beginner")["steps"]
    assert "error" in kb.study_path("guru")


def test_report_and_overview():
    r = kb.verification_report()
    assert r["scripture_verification"]["verified_online"] > 10 and r["known_gaps"]
    o = kb.overview()
    assert o["counts"]["concepts"] >= 30 and "ethical_note" in o and "terminology_warning" in o


def test_ramana_five_examples_searchable():
    top = [(r["kind"], r["id"]) for r in kb.search("fan keeps turning burnt rope roasted seed", limit=4)["results"]]
    assert ("analogy", "ramana-five-examples") in top or ("text", "ramana-annamalai-1939") in top, top
    assert kb.get_scripture("ramana-annamalai-1939")["verification"] == "verified_online"


def test_second_pass_content_searchable():
    cases = [
        ("caterpillar goldsmith death", ("analogy", "caterpillar-goldsmith")),
        ("heaven merit exhausted return", ("concept", "punya-kshaya")),
        ("action does not cling lotus leaf", ("concept", "alepa")),
        ("daiva is past karma definition", ("faq", "faq-daiva-past-karma")),
        ("Ajivika niyati fatalism", ("concept", "niyati-ajivika")),
        ("Jain aghatiya prarabdha", ("concept", "jain-eight-karmas")),
        ("is God unjust karma partiality", ("faq", "faq-ishvara-just")),
        ("jnana karma samuccaya", ("concept", "jnana-karma-samuccaya")),
        ("chariot one wheel effort destiny", ("analogy", "chariot-wheel")),
    ]
    for q, exp in cases:
        top = [(r["kind"], r["id"]) for r in kb.search(q, limit=5)["results"]]
        assert exp in top, (q, top)
    assert kb.get_debate("jnana-karma-samuccaya-debate")["id"] == "jnana-karma-samuccaya-debate"
    assert kb.get_scripture("Yoga Vasistha II.6.1")["id"] == "yv-2-6-1"
    assert kb.get_scripture("isha-2")["verification"] == "verified_online"
    assert "error" not in kb.get_concept("death and karma")


def test_reading_list():
    r = kb.get_reading_list()
    assert set(r["groups"]) == {"scholarship_and_translations", "primary_texts_with_online_copies", "online_discussions_and_studies"}
    assert len(r["groups"]["scholarship_and_translations"]) >= 6
    assert list(kb.get_reading_list("scholarship")["groups"]) == ["scholarship_and_translations"]
    assert "error" in kb.get_reading_list("zzz")
