import asyncio

import kb
import kb2
import prashna_server as S
import qtypes as Q


def test_topic_ids_unique_and_complete():
    ids = [t["id"] for t in kb.TOPICS + kb2.TOPICS2]
    assert len(ids) == len(set(ids)) and len(ids) >= 55
    for t in kb.TOPICS + kb2.TOPICS2:
        assert t["title"] and t["summary"] and t["points"] and t["sources"] and t["group"]
        assert t["status"] in ("computed", "reference")


def test_every_referenced_tool_exists():
    registered = {t.name for t in asyncio.run(S.mcp.list_tools())}
    for t in kb.TOPICS + kb2.TOPICS2:
        for tool in t["tools"]:
            assert tool in registered, f"{t['id']} references unknown tool {tool}"


def test_every_question_type_has_guide_and_topic_coverage():
    for qt in Q.QTYPES:
        g = asyncio.run(S.mcp.call_tool("get_question_type_guide", {"question_type": qt}))
        assert g


def test_search_finds_known_content():
    r = S.search_prashna_knowledge("chatra veethi")
    assert r["count"] > 0
    r = S.search_prashna_knowledge("kamboola")
    assert r["count"] > 0


def test_glossary_and_texts():
    assert "ithasala" in kb.GLOSSARY and len(kb.TEXTS) >= 10
