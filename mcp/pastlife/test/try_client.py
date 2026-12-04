"""End-to-end smoke test: launch the server over stdio exactly as an MCP client would, list tools and call every one.

    python mcp/pastlife/test/try_client.py
"""

import asyncio
import json
import pathlib
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = pathlib.Path(__file__).resolve().parent.parent

CALLS = [
    ("plr_topic_map", {}),
    ("search_knowledge", {"query": "affect bridge"}),
    ("search_knowledge", {"query": "false memories hypnosis", "category": "science", "limit": 3}),
    ("get_entry", {"entry": "sci_spanos_1991"}),
    ("get_entry", {"entry": "Helen Wambach"}),
    ("list_entries", {"category": "case"}),
    ("get_timeline", {"start_year": 1900, "end_year": 1960}),
    ("get_person", {"name": "Ian Stevenson"}),
    ("get_tradition", {"name": "Tibetan"}),
    ("compare_traditions", {"names": ["Hinduism", "Buddhism", "Druze"]}),
    ("get_technique", {"name": "affect bridge"}),
    ("list_techniques", {"kind": "school"}),
    ("compare_approaches", {"a": "Netherton Method", "b": "Deep Memory Process"}),
    ("get_session_scripts", {"name": "observer_stance"}),
    ("get_question_bank", {"phase": "orientation"}),
    ("analyze_question", {"question": "Were you a soldier in the war when you were killed?"}),
    ("review_transcript", {"transcript": "Therapist: What do you notice?\nClient: Sand and a river. I think it is 1500 BC.", "year": -1500}),
    ("build_verification_plan", {"story": "I was a miller called Henry near Delhi. My wife Anna died in 1823.", "year": 1823}),
    ("build_session_plan", {"goal": "fear of water", "approach": "standard", "duration_minutes": 120, "screening_level": "green"}),
    ("screen_client", {"answers": {"pregnancy": True}}),
    ("screen_client", {"answers": {}}),
    ("get_safety_guidance", {"topic": "contraindications"}),
    ("get_crisis_resources", {"country": "India"}),
    ("get_evidence", {"topic": "Stevenson criticisms"}),
    ("get_hypotheses", {}),
    ("get_case", {"name": "Bridey Murphy"}),
    ("list_cases", {}),
    ("assess_claim", {"recorded_before_verification": True, "verified_specific_details": 4, "details_unavailable_by_normal_means": True}),
    ("list_eras", {}),
    ("get_era", {"name": "Roman Empire"}),
    ("check_era_plausibility", {"text": "I ate potatoes and drank tea from a cup", "year": 1200, "region": "europe"}),
    ("population_history", {"year": 1500}),
    ("get_symptom_theme", {"theme": "fear of water"}),
    ("astro_past_life_indicators", {"ketu_house": 12, "south_node_sign": "Leo", "planets_in_houses": {"5": ["Jupiter"]}}),
    ("get_glossary", {"term": "cryptomnesia"}),
    ("get_faq", {"question": "is it dangerous"}),
    ("get_reading_list", {"orientation": "sceptical"}),
    ("get_organizations", {}),
    ("kb_stats", {}),
]


async def main() -> int:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "main.py")], cwd=str(ROOT))
    failures = 0
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            names = {t.name for t in tools}
            print(f"{len(tools)} tools registered")
            for t in tools:
                assert t.description, f"{t.name} has no description"
            tested = set()
            for name, args in CALLS:
                res = await session.call_tool(name, args)
                tested.add(name)
                payload = res.structuredContent if getattr(res, "structuredContent", None) is not None else None
                if payload is None and res.content:
                    try:
                        payload = json.loads(res.content[0].text)
                    except Exception:
                        payload = {"raw": res.content[0].text}
                if isinstance(payload, dict) and "result" in payload and len(payload) == 1:
                    payload = payload["result"]
                bad = res.isError or (isinstance(payload, dict) and "error" in payload)
                print(f"{'FAIL' if bad else 'ok  '} {name:28s} {json.dumps(args)[:60]:60s} -> {len(json.dumps(payload))} bytes")
                if bad:
                    failures += 1
                    print("     ", json.dumps(payload)[:300])
            missing = names - tested
            if missing:
                print("UNTESTED TOOLS:", sorted(missing))
                failures += 1
    print("FAILURES:", failures)
    return failures


if __name__ == "__main__":
    sys.exit(1 if asyncio.run(main()) else 0)
