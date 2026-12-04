"""End-to-end test over the real MCP protocol (stdio subprocess). Calls EVERY tool, checks results and error handling.

    /workspaces/AI/.venv/bin/python mcp/upapada/test/test_mcp_e2e.py
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).resolve().parent.parent / "main.py")
BIRTH = {"name": "Test", "date_of_birth": "1990-05-15", "time_of_birth": "10:30", "latitude": 19.076, "longitude": 72.8777, "timezone": "Asia/Kolkata"}
MANUAL = {"manual_lagna": "Leo", "manual_planets": {"Sun": "Aries", "Moon": "Cancer", "Mars": "Libra", "Mercury": "Pisces", "Jupiter": "Sagittarius",
                                                    "Venus": "Taurus", "Saturn": "Capricorn", "Rahu": "Gemini"}}

EXPECTED_TOOLS = {
    "get_chart", "calculate_upapada", "all_arudha_padas", "analyze_upapada", "upapada_house_map", "argala_on_upapada", "marriage_activation_signs",
    "upapada_timing", "chara_dasha", "chara_marriage_windows", "navamsa_upapada", "alternate_upapadas", "birth_time_sensitivity", "compare_upapadas", "upapada_from_signs", "ul_in_house_from_lagna", "explain_ul_sign",
    "explain_planet_in_ul", "explain_planet_in_ul2", "explain_ul_lord_placement", "explain_ul_al_relation", "list_topics", "get_topic", "search_knowledge",
    "sutra_catalogue", "bphs_chapter30", "glossary", "list_sources", "list_conventions",
}

OK_CALLS = [
    ("get_chart", {"state": BIRTH}),
    ("calculate_upapada", {"state": BIRTH}),
    ("calculate_upapada", {"state": MANUAL}),
    ("all_arudha_padas", {"state": BIRTH}),
    ("analyze_upapada", {"state": BIRTH}),
    ("analyze_upapada", {"state": {**BIRTH, "lordship": "classical", "exceptions": "none", "node": "true", "ayanamsa": "RAMAN", "karaka_scheme": 8}}),
    ("upapada_house_map", {"state": MANUAL}),
    ("argala_on_upapada", {"state": BIRTH}),
    ("marriage_activation_signs", {"state": BIRTH}),
    ("upapada_timing", {"state": BIRTH, "start": "2026-12-02", "end": "2030-12-02"}),
    ("navamsa_upapada", {"state": BIRTH}),
    ("alternate_upapadas", {"state": BIRTH}),
    ("chara_dasha", {"state": BIRTH}),
    ("chara_dasha", {"state": MANUAL, "cycles": 1, "with_antardashas": False}),
    ("chara_marriage_windows", {"state": BIRTH, "start": "2005-01-01", "end": "2025-12-31"}),
    ("birth_time_sensitivity", {"state": BIRTH, "window_minutes": 30}),
    ("compare_upapadas", {"state_a": BIRTH, "state_b": MANUAL}),
    ("upapada_from_signs", {"lagna": "Aries", "twelfth_lord_sign": "Sagittarius"}),
    ("ul_in_house_from_lagna", {"house": 9}),
    ("explain_ul_sign", {"sign": "Scorpio"}),
    ("explain_planet_in_ul", {"planet": "Jupiter"}),
    ("explain_planet_in_ul2", {"planet": "Saturn"}),
    ("explain_ul_lord_placement", {"house_from_ul": 12}),
    ("explain_ul_al_relation", {"ul_house_from_al": 6}),
    ("list_topics", {}),
    ("list_topics", {"category": "timing"}),
    ("get_topic", {"topic_id": "dual_lordship"}),
    ("search_knowledge", {"query": "second marriage"}),
    ("sutra_catalogue", {}),
    ("bphs_chapter30", {}),
    ("glossary", {}),
    ("glossary", {"term": "argala"}),
    ("list_sources", {}),
    ("list_conventions", {}),
]

ERROR_CALLS = [
    ("calculate_upapada", {"state": {"name": "x"}}),
    ("calculate_upapada", {"state": {**BIRTH, "timezone": "Nowhere/City"}}),
    ("upapada_from_signs", {"lagna": "Foo", "twelfth_lord_sign": "Aries"}),
    ("ul_in_house_from_lagna", {"house": 0}),
    ("get_topic", {"topic_id": "zzz"}),
    ("explain_planet_in_ul", {"planet": "Pluto"}),
    ("upapada_timing", {"state": BIRTH, "start": "2030-01-01", "end": "2029-01-01"}),
    ("birth_time_sensitivity", {"state": MANUAL}),
    ("chara_marriage_windows", {"state": MANUAL, "start": "2005-01-01", "end": "2010-01-01"}),
    ("chara_dasha", {"state": BIRTH, "cycles": 5}),
]


def parse(res):
    text = res.content[0].text if res.content else ""
    try:
        return json.loads(text)
    except Exception:
        return text


async def main() -> int:
    fails = 0
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            tools = {t.name: t for t in (await s.list_tools()).tools}
            missing = EXPECTED_TOOLS - set(tools)
            extra = set(tools) - EXPECTED_TOOLS
            print(f"tools registered: {len(tools)}  missing={sorted(missing)} extra={sorted(extra)}")
            fails += bool(missing)
            for t in tools.values():
                if not (t.description or "").strip():
                    print("  no description:", t.name)
                    fails += 1
            for name, args in OK_CALLS:
                res = await s.call_tool(name, args)
                data = parse(res)
                ok = (not res.isError) and bool(data)
                print(f"{'OK  ' if ok else 'FAIL'} {name} {json.dumps(args)[:70]}  ({len(res.content[0].text) if res.content else 0} chars)")
                if not ok:
                    print("     ", str(data)[:300])
                    fails += 1
            for name, args in ERROR_CALLS:
                res = await s.call_tool(name, args)
                ok = bool(res.isError)
                print(f"{'OK  ' if ok else 'FAIL'} (expected error) {name} {json.dumps(args)[:60]} -> {(res.content[0].text if res.content else '')[:90]!r}")
                fails += (not ok)

            # semantic spot checks
            r = parse(await s.call_tool("upapada_from_signs", {"lagna": "Aries", "twelfth_lord_sign": "Sagittarius"}))
            assert r["upapada"] == "Gemini", r
            r = parse(await s.call_tool("calculate_upapada", {"state": MANUAL}))
            assert r["upapada"]["pada"]["name"] == "Aries", r
            r = parse(await s.call_tool("search_knowledge", {"query": "dual lordship scorpio"}))
            assert r["results"][0]["id"] in ("dual_lordship", "school_differences"), r["results"][0]["id"]
            r = parse(await s.call_tool("analyze_upapada", {"state": BIRTH}))
            assert r["findings"] and r["upapada"]["pada"]["name"] == "Aquarius", r["upapada"]["pada"]["name"]
            r = parse(await s.call_tool("chara_dasha", {"state": BIRTH}))
            assert r["sequence"][0] == r["lagna"] and r["periods"][0]["start"] == "1990-05-15", r["periods"][0]
            r = parse(await s.call_tool("chara_marriage_windows", {"state": BIRTH, "start": "2005-01-01", "end": "2025-12-31"}))
            assert r["candidates"] and all(x["antardasha_score"] >= 2 for x in r["candidates"])
            print("semantic spot checks passed")
    print("FAILURES:", fails)
    return fails


if __name__ == "__main__":
    sys.exit(1 if asyncio.run(main()) else 0)
