"""End-to-end MCP protocol test: launches main.py over stdio like a real client and calls every tool."""

import asyncio
import json
import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE = {"date": "1990-05-17", "time": "10:30:15", "latitude": 19.076, "longitude": 72.8777, "timezone": "Asia/Kolkata"}
TWIN = {**STATE, "time": "10:30:55"}
MANUAL = {"manual_longitudes": {"Sun": 140.85, "Moon": 290.15, "Mars": 126.55, "Mercury": 125.98, "Jupiter": 302.12, "Venus": 187.07, "Saturn": 353.85, "Rahu": 207.27}}

EXPECTED = {
    "nadiamsa_guide", "nadiamsa_traditions", "nadiamsa_of_point", "get_nadiamsa_chart", "get_d60_nadiamsa_chart", "get_ardha_nadiamsa",
    "compare_nadiamsa_traditions", "get_nadi_table", "find_nadi", "get_d60_nadiamsa_map", "get_house_cusp_nadis", "get_birth_time_sensitivity",
    "compare_births", "get_rectification_slots",
    "get_d60_traditions", "get_karaka_nadiamsa", "get_special_lagna_nadiamsa",
}

CALLS = {
    "nadiamsa_guide": {}, "nadiamsa_traditions": {},
    "nadiamsa_of_point": {"sign": "Scorpio", "degrees": "25:44", "methods": ["all"]},
    "get_nadiamsa_chart": {"state": STATE}, "get_d60_nadiamsa_chart": {"state": STATE}, "get_ardha_nadiamsa": {"state": STATE},
    "compare_nadiamsa_traditions": {"state": STATE}, "get_nadi_table": {"sign": "Gemini"}, "find_nadi": {"sign": "Scorpio", "name": "Kala"},
    "get_d60_nadiamsa_map": {}, "get_house_cusp_nadis": {"state": STATE, "house_system": "placidus"},
    "get_birth_time_sensitivity": {"state": STATE, "window_seconds": 300}, "compare_births": {"state_a": STATE, "state_b": TWIN},
    "get_rectification_slots": {"state": STATE, "minutes_before": 2, "minutes_after": 2},
    "get_d60_traditions": {"state": STATE}, "get_karaka_nadiamsa": {"state": STATE, "scheme": 8},
    "get_special_lagna_nadiamsa": {"state": STATE, "sunrise": "disc_center"},
}


def payload(result):
    if result.structuredContent is not None:
        sc = result.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(result.content[0].text)


async def run_all():
    params = StdioServerParameters(command=sys.executable, args=[os.path.join(ROOT, "main.py")], cwd=ROOT)
    out = {}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            out["tools"] = {t.name: t for t in (await s.list_tools()).tools}
            out["results"] = {n: await s.call_tool(n, a) for n, a in CALLS.items()}
            out["manual"] = await s.call_tool("get_nadiamsa_chart", {"state": MANUAL, "methods": ["rayudu"]})
            out["bad_sign"] = await s.call_tool("nadiamsa_of_point", {"sign": "Foo", "degrees": 1})
            out["bad_method"] = await s.call_tool("get_nadiamsa_chart", {"state": STATE, "methods": ["zzz"]})
            out["bad_state"] = await s.call_tool("get_nadiamsa_chart", {"state": {**STATE, "latitude": 200}})
            out["bad_topic"] = await s.call_tool("nadiamsa_guide", {"topic": "nope"})
            out["manual_sens"] = await s.call_tool("get_birth_time_sensitivity", {"state": MANUAL})
            out["topic"] = await s.call_tool("nadiamsa_guide", {"topic": "numbering"})
    return out


@pytest.fixture(scope="module")
def out():
    return asyncio.run(run_all())


def test_tool_list(out):
    assert set(out["tools"]) == EXPECTED
    assert all(t.description and len(t.description) > 40 for t in out["tools"].values())


def test_every_tool_succeeds(out):
    for name, res in out["results"].items():
        assert not res.isError, (name, res.content[0].text[:300])
        assert payload(res)


def test_payload_spot_checks(out):
    R = {n: payload(r) for n, r in out["results"].items()}
    assert R["nadiamsa_of_point"]["nadiamsa_chandra_kala_non_uniform"]["nadi_name"] == "Mala"
    assert set(R["nadiamsa_of_point"]["d150_sign_by_method"]["equal"]) >= {"rayudu", "odd_even", "self", "cyclic"}
    assert set(R["get_nadiamsa_chart"]["bodies"]) == {"Lagna", "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"}
    assert R["get_nadi_table"]["rows"][0]["nadi_number"] == 76 and len(R["get_nadi_table"]["rows"]) == 150
    assert [m["nadi_number"] for m in R["find_nadi"]["matches"]] == [33, 48, 130]
    assert R["get_d60_nadiamsa_map"]["total_nadiamsas"] == 150
    assert len(R["get_house_cusp_nadis"]["houses"]) == 12
    assert R["get_birth_time_sensitivity"]["lagna_stability"]["nadi_uniform"]["part_ends_seconds_after_birth"] > 0
    assert R["compare_births"]["bodies_in_different_nadiamsa"]
    assert len(R["nadiamsa_traditions"]["all_methods"]) == 9
    assert [k["karaka"] for k in R["get_karaka_nadiamsa"]["karakas"]][0] == "Atmakaraka" and len(R["get_karaka_nadiamsa"]["karakas"]) == 8
    assert len(R["get_special_lagna_nadiamsa"]["lagnas"]) == 4 and len(R["get_d60_traditions"]["bodies"]) == 10
    assert sum(x["contains_recorded_time"] for x in R["get_rectification_slots"]["slots"]) == 1
    assert "errata_found_while_verifying" in R["nadiamsa_guide"] and "sources" in R["nadiamsa_guide"]


def test_manual_chart_and_errors(out):
    m = payload(out["manual"])
    assert m["meta"]["source"] == "manual" and "Lagna" not in m["bodies"]
    assert payload(out["topic"])["numbering"]["fixed"]
    for key in ("bad_sign", "bad_method", "bad_state", "bad_topic", "manual_sens"):
        assert out[key].isError, key
    assert "Unknown sign" in out["bad_sign"].content[0].text
    assert "Unknown method" in out["bad_method"].content[0].text
