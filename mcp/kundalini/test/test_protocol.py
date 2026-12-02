"""Real-protocol tests: launch main.py as a subprocess and talk MCP to it.

Covers stdio and streamable-http transports. Run: python -m pytest test/test_protocol.py
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

ROOT = Path(__file__).resolve().parent.parent
MAIN = str(ROOT / "main.py")

EXPECTED_TOOLS = {
    "server_info", "list_categories", "list_topics", "search_topics", "get_topic",
    "get_related", "compare_topics", "list_chakras", "get_chakra", "glossary_lookup",
    "get_timeline", "get_sources", "list_sources", "evidence_guide", "crisis_resources",
    "safety_check", "practice_safety",
}


def _payload(res):
    if res.structuredContent is not None:
        return res.structuredContent
    return json.loads(res.content[0].text)


async def _exercise(session):
    await session.initialize()
    tools = {t.name for t in (await session.list_tools()).tools}
    assert tools == EXPECTED_TOOLS

    calls = {
        "server_info": {},
        "list_categories": {},
        "list_topics": {},
        "search_topics": {"query": "kundalini syndrome"},
        "get_topic": {"topic_id": "physio-kundalini-syndrome"},
        "get_related": {"topic_id": "physio-kundalini-syndrome"},
        "compare_topics": {"topic_ids": ["physio-kundalini-syndrome", "spiritual-emergence-vs-emergency"]},
        "list_chakras": {},
        "get_chakra": {"name": "heart"},
        "glossary_lookup": {"term": "shakti"},
        "get_timeline": {},
        "get_sources": {"topic_id": "physio-kundalini-syndrome"},
        "list_sources": {},
        "evidence_guide": {},
        "crisis_resources": {},
        "safety_check": {"description": "I feel shaking and heat after meditation and cannot sleep"},
        "practice_safety": {"practice": "pranayama"},
    }
    for name, args in calls.items():
        res = await session.call_tool(name, args)
        if res.isError:
            # tolerate argument-name differences by reporting them clearly
            pytest.fail(f"{name} errored: {res.content[0].text}")
        assert _payload(res) is not None, name

    # safety triage must escalate over the wire
    res = await session.call_tool("safety_check", {"description": "I want to kill myself after practice"})
    assert "emergency" in json.dumps(_payload(res)).lower()

    # unknown topic is an error, not a crash
    res = await session.call_tool("get_topic", {"topic_id": "no-such-topic"})
    assert res.isError

    res_list = await session.list_resources()
    uris = {str(r.uri) for r in res_list.resources}
    assert {"kundalini://index", "kundalini://sources"} <= uris
    for u in ("kundalini://index", "kundalini://sources", "kundalini://topic/physio-kundalini-syndrome"):
        out = await session.read_resource(u)
        assert out.contents and out.contents[0].text

    prompts = {p.name for p in (await session.list_prompts()).prompts}
    assert {"explain_kundalini", "safety_conversation", "compare_traditions"} <= prompts
    for p, a in (("explain_kundalini", {}), ("safety_conversation", {"situation": "heat and shaking after meditation"}), ("compare_traditions", {"first": "hatha yoga", "second": "kashmir shaivism"})):
        got = await session.get_prompt(p, a)
        assert got.messages


def test_stdio():
    async def run():
        params = StdioServerParameters(command=sys.executable, args=[MAIN], cwd=str(ROOT))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await _exercise(s)
    asyncio.run(asyncio.wait_for(run(), 60))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, MAIN, "--http", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("server did not start")

        async def run():
            async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (r, w, _):
                async with ClientSession(r, w) as s:
                    await _exercise(s)
        asyncio.run(asyncio.wait_for(run(), 60))
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
