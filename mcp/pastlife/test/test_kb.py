import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pytest
from pl_kb import KnowledgeBase, E, KnowledgeBaseError, tokens, norm


def make():
    kb = KnowledgeBase()
    kb.add([
        E("person_a", "person", "Helen Wambach", "Psychologist who ran group regressions.", ["1,088 subjects"], ["wambach", "group"], stance="claim"),
        E("tech_affect", "technique", "Affect bridge", "Follow a feeling back to an earlier scene.", ["Netherton"], ["bridge", "feeling"], stance="method"),
        E("sci_false", "science", "False memory", "Imagination inflation and pseudomemory.", ["Loftus"], ["confabulation"], stance="critique"),
    ])
    return kb


def test_duplicate_and_bad_stance():
    kb = make()
    with pytest.raises(KnowledgeBaseError):
        kb.add([E("person_a", "person", "x", "y")])
    with pytest.raises(KnowledgeBaseError):
        kb.add([E("z", "person", "x", "y", stance="nope")])


def test_search_and_find():
    kb = make()
    assert kb.search("affect bridge")[0]["id"] == "tech_affect"
    assert kb.search("false memories")[0]["id"] == "sci_false"
    assert kb.search("zzzzqq") == []
    assert kb.find("wambach").id == "person_a"
    assert kb.find("Helen Wambach").id == "person_a"
    assert kb.find("nobody-here") is None
    assert kb.search("bridge", category="person") == []


def test_helpers():
    assert "the" not in tokens("the bridge")
    assert norm("Affect-Bridge!") == "affect bridge"
    assert kb_len() == 3


def kb_len():
    return len(make())
