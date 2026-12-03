"""Hindi / Sanskrit-script queries reach the Latin-script topics."""
import pytest
from kundalini_data import devanagari_to_latin


@pytest.mark.parametrize("deva,latin", [
    ("कुण्डलिनी", "kundalini"), ("सुषुम्ना", "sushumna"), ("समाधि", "samadhi"), ("शक्ति", "shakti"), ("नाडी", "nadi"),
])
def test_romanisation(deva, latin):
    assert devanagari_to_latin(deva) == latin


@pytest.mark.parametrize("query,expected", [
    ("कुण्डलिनी", "what-is-kundalini"),
    ("सुषुम्ना नाडी", "sushumna"),
    ("चक्र", "chakras-overview"),
    ("शक्तिपात", "shaktipat"),
    ("समाधि", "samadhi-absorption"),
    ("योग", "yoga"),
])
def test_devanagari_search(kb, query, expected):
    ids = [t.id for _, t in kb.search(query, limit=5)]
    assert any(expected in i for i in ids), f"{query!r} -> {ids}"


def test_mixed_script_and_latin_unchanged(kb):
    a = [t.id for _, t in kb.search("kundalini awakening", limit=3)]
    b = [t.id for _, t in kb.search("कुण्डलिनी awakening", limit=3)]
    assert a[0] == b[0]
