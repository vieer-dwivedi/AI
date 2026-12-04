"""End-to-end tests over the real MCP protocol (stdio subprocess and streamable-http server)."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(HERE, "main.py")

EXPECTED_TOOLS = {
    "karma_overview", "list_topics", "list_concepts", "get_concept", "compare_karma_types", "search_knowledge", "answer_question",
    "get_scripture", "list_scriptures", "list_schools", "get_school_view", "compare_schools", "list_debates", "get_debate",
    "get_analogies", "get_stories", "get_practices", "apply_framework", "get_jyotisha_framework", "lookup_term", "get_sources",
    "get_source", "get_thinkers", "study_path", "verification_report", "get_reading_list",
}

CALLS = [
    ("karma_overview", {}),
    ("list_topics", {}),
    ("list_concepts", {"category": "triad"}),
    ("get_concept", {"concept": "प्रारब्ध", "depth": "deep"}),
    ("compare_karma_types", {"dimensions": ["definition", "exhaustion"]}),
    ("search_knowledge", {"query": "arrow already shot", "limit": 3}),
    ("answer_question", {"question": "Is prarabdha fate?"}),
    ("get_scripture", {"ref": "BS 4.1.15"}),
    ("list_scriptures", {"work": "tattvabodha"}),
    ("list_schools", {}),
    ("get_school_view", {"school": "advaita"}),
    ("compare_schools", {"question": "after_knowledge"}),
    ("list_debates", {}),
    ("get_debate", {"debate": "jnani-prarabdha"}),
    ("get_analogies", {"karma_type": "prarabdha"}),
    ("get_stories", {"theme": "grace"}),
    ("get_practices", {"karma_type": "kriyamana"}),
    ("apply_framework", {"situation": "recurring-patterns"}),
    ("get_jyotisha_framework", {"aspect": "checklist"}),
    ("lookup_term", {"term": "udaya"}),
    ("get_sources", {"with_url": True}),
    ("get_source", {"source_id": "tattvabodha"}),
    ("get_thinkers", {"name": "vidyaranya"}),
    ("study_path", {"level": "beginner"}),
    ("verification_report", {}),
    ("get_reading_list", {}),
]


def parse(result):
    assert not result.isError, result
    text = "".join(c.text for c in result.content if getattr(c, "text", None))
    return json.loads(text)


async def exercise(session: ClientSession):
    await session.initialize()
    tools = await session.list_tools()
    names = {t.name for t in tools.tools}
    assert EXPECTED_TOOLS <= names, EXPECTED_TOOLS - names
    for t in tools.tools:
        assert t.description and len(t.description) > 30, t.name
    for name, args in CALLS:
        data = parse(await session.call_tool(name, args))
        assert isinstance(data, dict) and "error" not in data, (name, data if len(str(data)) < 400 else list(data))
    # content spot checks through the protocol
    c = parse(await session.call_tool("get_concept", {"concept": "sanchita", "depth": "brief"}))
    assert c["id"] == "sanchita" and "store" in c["summary"].lower() or "stock" in c["summary"].lower()
    s = parse(await session.call_tool("get_scripture", {"ref": "bs-4-1-19"}))
    assert "bhogena" in s["original"]
    err = parse(await session.call_tool("get_concept", {"concept": "zzzzqqq"}))
    assert "error" in err
    # prompts and resources
    prompts = await session.list_prompts()
    assert {"explain_triad", "research_question"} <= {p.name for p in prompts.prompts}
    p = await session.get_prompt("explain_triad", {"audience": "a student"})
    assert "student" in p.messages[0].content.text
    res = await session.read_resource("karma://concept/prarabdha")
    assert "prārabdha" in res.contents[0].text
    res = await session.read_resource("karma://overview")
    assert "concepts" in res.contents[0].text


def test_stdio_protocol():
    async def run():
        params = StdioServerParameters(command=sys.executable, args=[MAIN], cwd=HERE)
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                await exercise(session)
    asyncio.run(asyncio.wait_for(run(), 90))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http_protocol():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, MAIN, "--http", "--port", str(port)], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            with socket.socket() as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            assert proc.poll() is None, proc.stdout.read()
            time.sleep(0.3)
        else:
            pytest.fail("server did not start")

        async def run():
            async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (r, w, _):
                async with ClientSession(r, w) as session:
                    await exercise(session)
        asyncio.run(asyncio.wait_for(run(), 90))
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
