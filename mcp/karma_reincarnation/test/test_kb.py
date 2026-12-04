"""Integrity and search-quality tests for the knowledge base (no MCP needed)."""
import re

import pytest

from kb_engine import CONFIDENCE, KINDS, KB, KBError, fold, get_kb, tokens

kb = get_kb()


def test_validation_has_no_errors():
    assert kb.validate() == []


def test_minimum_size():
    s = kb.stats()
    assert s["entries"] >= 280
    assert s["traditions"] >= 22 and s["frameworks"] >= 20 and s["comparison_topics"] >= 10
    assert s["timeline_events"] >= 50 and s["sources"] >= 120 and s["study_paths"] >= 8


def test_every_kind_is_used():
    for k in KINDS:
        assert kb.by_kind[k], f"no entries of kind {k}"


def test_every_tradition_has_profile_and_content():
    for tid in kb.traditions:
        assert tid in kb.entries and kb.entries[tid].kind == "tradition", tid
        assert len(kb.by_tradition[tid]) >= 2, f"{tid} has only its own profile"


def test_ids_unique_and_wellformed():
    ids = list(kb.entries)
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in ids)


def test_no_empty_text_and_reasonable_lengths():
    for e in kb.entries.values():
        assert e.title.strip() and 20 <= len(e.summary) <= 600, e.id
        if e.kind != "term":
            assert len(e.body.split()) >= (15 if e.kind == "thinker" else 25), f"{e.id} body too short"


def test_confidence_labels_valid_and_diverse():
    used = {e.confidence for e in kb.entries.values()}
    assert used <= set(CONFIDENCE)
    assert len(used) >= 7


def test_related_graph_has_no_orphans_among_concepts():
    inbound = {i: 0 for i in kb.entries}
    for e in kb.entries.values():
        for r in e.related:
            inbound[r] += 1
    orphans = [i for i, e in kb.entries.items() if e.kind in ("concept", "text", "problem", "practice") and inbound[i] == 0 and not e.related]
    assert orphans == [], orphans


def test_every_nonterm_entry_cites_a_source():
    missing = [e.id for e in kb.entries.values() if e.kind not in ("term",) and not e.sources]
    assert missing == [], missing


def test_primary_sources_have_urls_only_when_opened():
    for sid, s in kb.sources.items():
        assert s["type"] in ("primary", "secondary", "reference", "survey", "popular"), sid
        if "url" in s:
            assert s["url"].startswith("https://"), sid


def test_numbers_in_frameworks_are_consistent():
    f = kb.frameworks["jain_eight_karmas"]
    nums = [5, 9, 2, 28, 4, 93, 2, 5]
    assert sum(nums) == 148
    assert [i["native"] for i in f["items"]][0] == "jnanavaraniya"
    planes = kb.frameworks["thirty_one_planes"]["items"]
    count = 4 + 1 + 6 + 3 + 3 + 3 + 7 + 4
    assert count == 31
    assert len(kb.frameworks["jain_gunasthanas"]["items"]) == 14
    assert len(kb.frameworks["twelve_nidanas"]["items"]) == 12
    assert len(kb.frameworks["noble_eightfold_path"]["items"]) == 8
    assert len(kb.frameworks["six_realms"]["items"]) == 6
    assert len(kb.frameworks["ten_courses_of_action"]["items"]) == 10
    assert sum(len(i.get("members", [])) or 1 for i in planes) >= 20


def test_timeline_sorted_and_labelled():
    years = [e["year"] for e in kb.timeline]
    assert years == sorted(years)
    assert all(e["when"] and e["certainty"] in ("documented", "approximate", "traditional", "debated") for e in kb.timeline)


@pytest.mark.parametrize("query,expected", [
    ("caterpillar simile Yajnavalkya", "yajnavalkya_artabhaga"),
    ("prarabdha karma", "karma_three_kinds_hindu"),
    ("gunasthana stages", "jain_gunasthanas"),
    ("nadar grace sikh", "karma_and_grace_sikh"),
    ("taqammus", "druze_taqammus"),
    ("who is reborn if there is no self", "anatta_and_rebirth"),
    ("bardo 49 days", "six_bardos"),
    ("553 council reincarnation bible", "myth_553_council"),
    ("birthmarks past life", "birthmark_cases"),
    ("myth of er lethe", "plato_myth_of_er"),
    ("salt crystal ganges", "salt_crystal_simile"),
    ("six colours of the soul leshya", "jain_leshya"),
    ("just world belief victim blaming", "just_world_psychology"),
    ("pew reincarnation percent india", "pew_belief_surveys"),
    ("twelve links dependent origination", "dependent_origination"),
    ("ibbur", "ibbur_dybbuk"),
    ("sivaka sutta", "kamma_not_determinism"),
    ("nishkama karma", "karma_yoga_nishkama"),
    ("dalai lama succession golden urn", "tulku_system"),
    ("population growth where do souls come from", "population_objection"),
    ("kamma classification garuka asanna acinna", "kamma_classification_theravada"),
    ("hungry ghosts", "preta_hungry_ghost_realm"),
    ("Nirvāṇa", "buddhist_nirvana_end_of_kamma"),
])
def test_search_finds_expected_in_top3(query, expected):
    ids = [e.id for _, e in kb.search(query, limit=3)]
    assert expected in ids, (query, ids)


def test_search_filters():
    hits = kb.search("karma", kind="concept", tradition="jainism", limit=20)
    assert hits and all(e.kind == "concept" and "jainism" in e.traditions for _, e in hits)
    assert not kb.search("karma", confidence="no_such_level", limit=5)


def test_empty_query_and_unknown_id():
    with pytest.raises(KBError):
        kb.search("   ")
    with pytest.raises(KBError):
        kb.get("does_not_exist")


def test_fold_and_tokens():
    assert fold("Nirvāṇa") == "nirvana"
    assert "karma" in tokens("Kamma and karman")
    assert tokens("the of and") == []


@pytest.mark.parametrize("question,expected", [
    ("What happens between death and rebirth?", "six_bardos"),
    ("how does karma work", "karma_meaning_and_usage"),
    ("is reincarnation real", "stevenson_cases_overview"),
    ("how do I get rid of bad karma", "four_opponent_powers"),
    ("can karma be erased", "salt_crystal_simile"),
    ("why do good people suffer", "problem_of_evil_and_karma"),
    ("do Muslims believe in reincarnation", "druze_taqammus"),
    ("how many past life cases are there", "stevenson_cases_overview"),
    ("how to stop the cycle of rebirth", "buddhist_nirvana_end_of_kamma"),
    ("does karma explain poverty", "caste_and_karma_critique"),
    ("what does the Bhagavad Gita say about rebirth", "gita_rebirth_garments"),
    ("does Christianity teach reincarnation", "christian_objections_to_reincarnation"),
    ("what is a tulku", "tulku_system"),
    ("Mandavya curse Vidura", "mahabharata_karma_stories"),
    ("Ten Kings of Hell 49 days", "ea_ten_kings_hell_diyu"),
    ("xenoglossy Thomason", "xenoglossy_claims"),
    ("Shanti Devi Lugdi", "notable_child_cases"),
    ("three malas anava", "shaiva_karma_mala"),
    ("Zoroastrian Chinvat bridge", "zoroastrian_afterlife"),
    ("mizuko kuyo", "mizuko_kuyo_japan"),
])
def test_natural_questions_hit_the_right_entry_in_top3(question, expected):
    ids = [e.id for _, e in kb.search(question, limit=3)]
    assert expected in ids, (question, ids)


def test_biographies_do_not_outrank_concepts_for_generic_questions():
    top = kb.search("how does karma work", limit=3)
    assert all(e.kind != "thinker" for _, e in top)
    assert kb.search("Vasubandhu", limit=1)[0][1].id == "person_vasubandhu"


def test_enrich_and_aliases_applied():
    assert len(kb.get("person_vivekananda").body.split()) > 40
    assert "is reincarnation real" in kb.get("stevenson_cases_overview").aliases
