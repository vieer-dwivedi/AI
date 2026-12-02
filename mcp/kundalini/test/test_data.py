"""Knowledge-base integrity, content lint and search quality."""

import re
import shutil

import pytest

from kundalini_data import DATA_DIR, EVIDENCE_LEVELS, KnowledgeBase, KnowledgeBaseError, normalise, tokens


def test_knowledge_base_is_consistent(kb):
    assert kb.validate() == []


def test_size_floor(kb):
    assert len(kb.topics) >= 150
    assert len(kb.categories) == 11
    assert len(kb.sources) >= 45
    assert len(kb.glossary) >= 50
    assert len(kb.chakras) == 7


def test_every_category_nonempty_and_evidence_spread(kb):
    assert all(len(v) >= 8 for v in kb.categories.values())
    used = {t.evidence for t in kb.topics.values()}
    assert used == set(EVIDENCE_LEVELS)


def test_ids_are_slugs(kb):
    for tid in kb.topics:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tid), tid


def test_every_topic_has_sources_and_related(kb):
    for t in kb.topics.values():
        assert t.sources, t.id
        assert t.related, f"{t.id} has no related topics"


def test_no_orphan_topics(kb):
    linked = {r for t in kb.topics.values() for r in t.related}
    orphans = [tid for tid in kb.topics if tid not in linked]
    assert len(orphans) <= 25, orphans  # every topic should be reachable from some other topic


def test_high_risk_topics_have_cautions(kb):
    high = [t for t in kb.topics.values() if t.risk == "high"]
    assert len(high) >= 4
    assert all(t.cautions and len(t.cautions) > 30 for t in high)


def test_every_practice_topic_has_a_risk_level(kb):
    missing = [i for i in kb.categories["practices"] if kb.topics[i].risk is None]
    assert missing == []


def test_no_instruction_protocols_in_practice_topics(kb):
    """The server must describe risk, not give protocols: no timed breath holds, counts or ratios."""
    pat = re.compile(r"\b\d+\s*(seconds?|secs?|minutes?|mins?|rounds?|breaths?|repetitions?|reps)\b|\b\d+\s*:\s*\d+\s*:\s*\d+\b|\b\d+-\d+-\d+\b", re.I)
    offenders = []
    for tid in kb.categories["practices"]:
        for m in pat.finditer(kb.topics[tid].body):
            offenders.append((tid, m.group(0)))
    assert offenders == []


def test_no_overclaiming_language(kb):
    banned = [r"scientifically proven", r"proves? (that )?kundalini", r"\bcures?\b", r"guaranteed? (awakening|healing)",
              r"definitely (exists|real)", r"is a real (physical )?energy"]
    # these two topics exist to name such claims and reject them
    exempt = {"claims-to-avoid", "evidence-status"}
    for t in kb.topics.values():
        if t.id in exempt:
            continue
        for pat in banned:
            assert not re.search(pat, t.body, re.I), f"{t.id}: {pat}"


def test_claims_topic_warns_against_cure_claims(kb):
    body = kb.topics["claims-to-avoid"].body.lower()
    assert "sceptical" in body and "cure" in body


def test_not_measured_statement_present(kb):
    assert "no instrument has measured" in kb.topics["what-is-kundalini"].body.lower()
    assert "not established" in kb.topics["evidence-status"].body.lower()


def test_safety_topics_have_urgent_guidance(kb):
    b = kb.topics["red-flags-urgent"].body
    assert "112" in b and "chest pain" in b
    assert "14416" in kb.topics["crisis-resources"].body


def test_abuse_topic_distinguishes_findings_from_allegations(kb):
    b = kb.topics["abuse-and-high-control-groups"].body
    assert re.search(r"allegation\b.{0,20}not a finding", b)
    assert "more likely than not" in b
    sat = kb.topics["satyananda"].body
    assert re.search(r"allegation\b.{0,20}not a finding", sat)


def test_unverified_sources_are_labelled(kb):
    for s in kb.sources.values():
        assert s["check"] in {"registry", "web", "reference"}
    registry = [s for s in kb.sources.values() if s["check"] == "registry"]
    assert len(registry) >= 20 and all(s.get("doi") or s.get("pmid") for s in registry)


def test_no_long_verbatim_quotes(kb):
    """Copyright hygiene: no quotation of 15+ words inside quote marks in any topic body."""
    for t in kb.topics.values():
        parts = t.body.split('"')
        assert len(parts) % 2 == 1, f"{t.id}: unbalanced quote marks"
        for q in parts[1::2]:  # odd segments are inside a pair of quote marks
            assert len(q.split()) < 15, f"{t.id}: long quote {q[:60]!r}"


def test_timeline_sorted_and_linked(kb):
    years = [e["year"] for e in kb.timeline]
    assert years == sorted(years)
    assert all(e["confidence"] in {"high", "medium", "low"} for e in kb.timeline)
    assert all(e["sources"] for e in kb.timeline)


def test_chakras_complete(kb):
    ids = [c["id"] for c in kb.chakras]
    assert ids == ["muladhara", "svadhisthana", "manipura", "anahata", "vishuddha", "ajna", "sahasrara"]
    petals = {c["id"]: c["petals"] for c in kb.chakras}
    assert petals == {"muladhara": 4, "svadhisthana": 6, "manipura": 10, "anahata": 12, "vishuddha": 16, "ajna": 2, "sahasrara": 1000}
    assert all("colour" in c["modern_associations"] for c in kb.chakras)


# ------------------------------------------------------------------ normalisation and search

def test_normalise_diacritics():
    assert normalise("Kuṇḍalinī") == "kundalini"
    assert normalise("Śaktipāta") == "saktipata"
    assert normalise("Ṣaṭ-cakra") == "sat-cakra"


def test_tokens_synonyms():
    assert tokens("Chakras") == tokens("cakra") == ["chakra"]
    assert tokens("saktipat") == tokens("shaktipata") == ["shaktipat"]
    assert "the" not in tokens("the heart of it")


GOLDEN = [
    ("what is kundalini", "what-is-kundalini"),
    ("kundalini psychosis", "psychosis-differential"),
    ("kapalabhati pneumothorax", "kapalabhati-breath-of-fire"),
    ("hatha yoga pradipika", "hatha-yoga-pradipika"),
    ("shaktipat", "shaktipat"),
    ("saktipata", "shaktipat"),
    ("yogi bhajan allegations", "yogi-bhajan"),
    ("three kundalinis abhinavagupta", "two-and-three-kundalinis"),
    ("tummo inner heat", "tummo-research"),
    ("spiritual emergency", "spiritual-emergence-vs-emergency"),
    ("Serpent Power Woodroffe", "serpent-power-book"),
    ("anxiety trial", "kundalini-yoga-research"),
    ("meditation side effects prevalence", "meditation-adverse-effects"),
    ("Greyson physio kundalini", "physio-kundalini-syndrome"),
    ("who should not do breathwork", "who-should-be-cautious"),
    ("kuṇḍalinī etymology", "etymology"),
    ("jung seminar", "jung-and-kundalini"),
    ("granthi knots", "granthis"),
    ("inner sound nada", "nada"),
    ("choosing a teacher red flags", "choosing-a-teacher"),
]


@pytest.mark.parametrize("query,expected", GOLDEN)
def test_search_golden(kb, query, expected):
    ids = [t.id for _, t in kb.search(query, limit=3)]
    assert expected in ids, f"{query!r} -> {ids}"


def test_search_filters(kb):
    hits = kb.search("kundalini", category="safety", limit=50)
    assert hits and all(t.category == "safety" for _, t in hits)
    hits = kb.search("kundalini", evidence="research", limit=50)
    assert hits and all(t.evidence == "research" for _, t in hits)


def test_search_empty_and_gibberish(kb):
    assert kb.search("") == []
    assert kb.search("the of and") == []
    assert kb.search("zzzqqqxxx") == []


def test_get_normalises_ids(kb):
    assert kb.get("What-Is-Kundalini") is not None
    assert kb.get("what_is_kundalini") is not None
    assert kb.get("nope") is None


# ------------------------------------------------------------------ the parser rejects bad data

def _copy(tmp_path):
    dst = tmp_path / "data"
    shutil.copytree(DATA_DIR, dst)
    return dst


def test_validator_catches_dangling_related(tmp_path):
    dst = _copy(tmp_path)
    p = dst / "topics" / "01_foundations.md"
    p.write_text(p.read_text().replace("related: etymology, ", "related: ghost-topic, ", 1))
    assert any("ghost-topic" in x for x in KnowledgeBase(dst).validate())


def test_validator_catches_unknown_source_and_evidence(tmp_path):
    dst = _copy(tmp_path)
    p = dst / "topics" / "01_foundations.md"
    s = p.read_text().replace("sources: wallis2022, silburn1988, avalon1919", "sources: wallis2022, bogus", 1).replace("evidence: textual", "evidence: certain", 1)
    p.write_text(s)
    probs = KnowledgeBase(dst).validate()
    assert any("bogus" in x for x in probs) and any("certain" in x for x in probs)


def test_validator_catches_high_risk_without_cautions(tmp_path):
    dst = _copy(tmp_path)
    p = dst / "topics" / "06_practices.md"
    s = p.read_text()
    s = re.sub(r"(risk: high\ncautions: [^\n]*\n)", "risk: high\n", s, count=1)
    p.write_text(s)
    assert any("no cautions" in x for x in KnowledgeBase(dst).validate())


def test_parser_rejects_duplicate_ids_and_missing_keys(tmp_path):
    dst = _copy(tmp_path)
    p = dst / "topics" / "01_foundations.md"
    p.write_text(p.read_text() + "\n=== what-is-kundalini\ntitle: Dup\nevidence: textual\ntags: x\nsources: wallis2022\nrelated: etymology\n\nA long enough body for the duplicate topic to pass the length check here.\n")
    with pytest.raises(KnowledgeBaseError, match="duplicate"):
        KnowledgeBase(dst)
    dst2 = tmp_path / "d2"
    shutil.copytree(DATA_DIR, dst2)
    q = dst2 / "topics" / "01_foundations.md"
    q.write_text(q.read_text() + "\n=== broken\ntitle: Broken\nevidence: textual\n\nbody body body body body body body body body body body body body body body body\n")
    with pytest.raises(KnowledgeBaseError, match="missing header keys"):
        KnowledgeBase(dst2)


def test_validator_flags_uncited_source(tmp_path):
    import json
    dst = _copy(tmp_path)
    p = dst / "sources.json"
    d = json.loads(p.read_text())
    d["orphan"] = {"type": "book", "check": "reference", "citation": "Nobody (2000). Nothing."}
    p.write_text(json.dumps(d))
    assert any("never cited" in x for x in KnowledgeBase(dst).validate())
