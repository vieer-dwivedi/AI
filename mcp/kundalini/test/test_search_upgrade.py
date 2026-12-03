"""Search upgrades: typo tolerance, everyday-word expansion and match snippets."""
import pytest
from conftest import call


@pytest.mark.parametrize("query,expected", [
    ("kundalni awakning", "kundalini-awakening-meaning"),
    ("sushmna nadi", "sushumna"),
    ("my spine feels hot and burning", "heat-and-cold"),
    ("body keeps shaking by itself", "spontaneous-movements"),
    ("I am afraid after a retreat", "after-effects"),
    ("is it a cult", "abuse-and-high-control-groups"),
    ("fits and seizures", "ecstatic-seizures-and-epilepsy"),
    ("pregnant and want to do breathwork", "pregnancy-and-body"),
    ("took mushrooms and feel strange", "psychedelics-and-kundalini"),
])
def test_everyday_and_typo_queries(kb, query, expected):
    ids = [t.id for _, t in kb.search(query, limit=5)]
    assert expected in ids, f"{query!r} -> {ids}"


def test_search_results_carry_snippet():
    out = call("search_topics", query="heat in the spine")
    assert out["results"] and all(r["match_snippet"] for r in out["results"])
    assert len(out["results"][0]["match_snippet"]) <= 221


def test_old_golden_queries_unharmed(kb):
    ids = [t.id for _, t in kb.search("what is kundalini", limit=3)]
    assert "what-is-kundalini" in ids
