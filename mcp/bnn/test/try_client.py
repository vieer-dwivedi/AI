"""Smoke test with a real MCP client against the BNN server.

    python mcp/bnn/test/try_client.py            # stdio: the client launches the server itself
    python mcp/bnn/test/try_client.py --http     # streamable-http: start `python mcp/bnn/main.py --http` first (port 8004)

Exits 0 when every call answers and the key facts match.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

SERVER = str(Path(__file__).resolve().parent.parent / "main.py")
URL = "http://127.0.0.1:8004/mcp"
BIRTH = {"birth": "1990-05-15T10:30", "timezone": "Asia/Kolkata", "gender": "male"}
RAO1 = {"gender": "male", "positions": {"Sun": "Virgo", "Moon": "Sagittarius", "Mars": "Aries", "Mercury": "Libra", "Jupiter": "Capricorn",
                                        "Venus": "Virgo", "Saturn": "Libra", "Rahu": "Gemini", "Ketu": "Sagittarius"}}
CALLS = [
    ("bnn_overview", {}, lambda r: "evidence_tiers" in r),
    ("bnn_karakatwas", {"relation": "profession"}, lambda r: r["karakas"][0]["planet"] == "Saturn"),
    ("bnn_build_chart", {"chart": BIRTH}, lambda r: len(r["planets"]) == 9),
    ("bnn_read_planet", {"chart": RAO1, "planet": "Jupiter"}, lambda r: r["rear_12th"] == ["Moon", "Ketu"]),
    ("bnn_siblings", {"chart": RAO1}, lambda r: r["younger_sibling_count_rao_chart1_method"]["brothers"] == 5),
    ("bnn_marriage", {"chart": RAO1}, lambda r: r["readings"]["astroindus_sutra"]["promised"]),
    ("bnn_transit_snapshot", {"chart": BIRTH, "on_date": "2026-12-02"}, lambda r: len(r["transits"]) == 5),
    ("bnn_event_windows", {"chart": BIRTH, "event": "marriage", "from_age": 25, "to_age": 40, "max_windows": 3}, lambda r: r["windows_by_score"]),
]


async def session_run(read, write) -> int:
    bad = 0
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        print("tools:", len(tools))
        if len(tools) != 41:
            bad += 1
            print("FAIL expected 41 tools")
        for name, args, pred in CALLS:
            res = await session.call_tool(name, args)
            text = res.content[0].text if res.content else ""
            try:
                data = json.loads(text)
                good = (not res.isError) and bool(pred(data))
            except Exception:
                good = False
            print(("ok   " if good else "FAIL ") + name, "" if good else text[:300])
            bad += 0 if good else 1
        res = await session.call_tool("bnn_marriage", {"chart": {"positions": RAO1["positions"]}})
        err_ok = res.isError and "gender" in res.content[0].text.lower()
        print(("ok   " if err_ok else "FAIL ") + "tool errors surface as isError with a clear message")
        bad += 0 if err_ok else 1
    return bad


async def main() -> int:
    if "--http" in sys.argv:
        async with streamablehttp_client(URL) as (read, write, _):
            return await session_run(read, write)
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        return await session_run(read, write)


if __name__ == "__main__":
    bad = asyncio.run(main())
    print("ALL PASSED" if not bad else "FAILED %d" % bad)
    sys.exit(1 if bad else 0)
