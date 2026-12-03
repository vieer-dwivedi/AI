"""End-to-end: launch main.py over stdio and call tools through a real MCP client."""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).resolve().parent.parent / "main.py")


async def _run(calls):
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    out = {}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            out["tools"] = {t.name for t in tools.tools}
            res = await s.list_resources()
            tpl = await s.list_resource_templates()
            out["templates"] = {t.uriTemplate for t in tpl.resources} if hasattr(tpl, "resources") else {t.uriTemplate for t in tpl.resourceTemplates}
            prompts = await s.list_prompts()
            out["prompts"] = {p.name for p in prompts.prompts}
            out["results"] = {}
            for name, args in calls:
                r_ = await s.call_tool(name, args)
                out["results"][name] = (r_.isError, "".join(c.text for c in r_.content if hasattr(c, "text")))
            rr = await s.read_resource("karma-reincarnation://entry/dependent_origination")
            out["resource"] = rr.contents[0].text
    return out


def test_protocol_round_trip():
    calls = [
        ("karma_reincarnation_overview", {}),
        ("ask", {"question": "what happens between death and rebirth in Tibetan Buddhism?"}),
        ("lookup_term", {"term": "prarabdha"}),
        ("compare_traditions", {"topic": "goal_liberation", "traditions": ["advaita", "jainism"]}),
        ("verify_claim", {"claim": "the church removed reincarnation in 553"}),
        ("get_entry", {"entry_id": "no_such_entry"}),
    ]
    out = asyncio.run(_run(calls))
    expected = {"ask", "search_knowledge", "get_entry", "lookup_term", "compare_traditions", "get_framework", "karma_types", "analyze_action",
                "verify_claim", "timeline", "bibliography", "study_path", "coverage_report", "list_traditions", "get_tradition"}
    assert expected <= out["tools"], expected - out["tools"]
    assert "karma-reincarnation://entry/{entry_id}" in out["templates"]
    assert {"explain_karma", "compare_views", "study_plan"} <= out["prompts"]
    err, text = out["results"]["ask"]
    assert not err and "six_bardos" in text
    err, text = out["results"]["lookup_term"]
    assert not err and "term_prarabdha" in text
    err, text = out["results"]["verify_claim"]
    assert not err and "myth_553_council" in text
    err, text = out["results"]["get_entry"]
    assert err and "unknown entry id" in text
    assert json.loads(out["resource"])["id"] == "dependent_origination"
