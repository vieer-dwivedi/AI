"""End-to-end smoke test: launch the Ashtakavarga MCP server over stdio and call EVERY tool through a real MCP client.

Run:  python mcp/ashtakavarga/test/try_client.py            (prints a one-line verdict per tool; exit code 1 on any failure)
      python mcp/ashtakavarga/test/try_client.py -v          (also prints the start of each result)
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).resolve().parent.parent / "main.py")
BIRTH = {"name": "Test", "date_of_birth": "1990-05-15", "time_of_birth": "10:30", "place_name": "Mumbai, IN",
         "latitude": 19.07, "longitude": 72.87, "timezone": "Asia/Kolkata"}
MANUAL = {"name": "PVR chart 7", "placements": {"Lagna": "Scorpio", "Sun": "Capricorn", "Moon": "Aries", "Mars": "Sagittarius",
                                               "Mercury": "Sagittarius", "Jupiter": "Libra", "Venus": "Aquarius", "Saturn": "Aries",
                                               "Rahu": "Aries", "Ketu": "Libra"},
          "options": {"tradition": "pvr"}}
NOW = "2026-12-02"

# (tool, args, expectation) expectation: "ok" or "error"
CALLS = [
    ("ashtakavarga_overview", {}, "ok"), ("list_topics", {}, "ok"), ("explain_topic", {"topic": "ekadhipatya_shodhana"}, "ok"),
    ("explain_topic", {"topic": "kakshya"}, "ok"), ("explain_topic", {"topic": "no such topic xyz"}, "error"),
    ("get_glossary", {}, "ok"), ("get_glossary", {"term": "pinda"}, "ok"), ("get_rules", {}, "ok"), ("get_rules", {"category": "transit"}, "ok"),
    ("get_rules", {"category": "bogus"}, "error"), ("get_bav_contribution_rules", {}, "ok"),
    ("get_bav_contribution_rules", {"planet": "Moon", "moon_table": "pvr"}, "ok"), ("get_reference_constants", {}, "ok"),
    ("list_variants", {}, "ok"), ("verify_tables", {}, "ok"), ("get_worked_example", {"planet": "Saturn", "tradition": "pvr"}, "ok"),
    ("interpret_bindus", {"planet": "Saturn", "bindus": 5, "house": 10}, "ok"), ("interpret_bindus", {"planet": "Saturn", "bindus": 9}, "error"),
    ("interpret_sav", {"sav": 34, "house": 7}, "ok"), ("list_supported_vargas", {}, "ok"), ("get_kakshya_table", {}, "ok"),
]
for st_name, st in (("birth", BIRTH), ("manual", MANUAL)):
    CALLS += [
        ("get_chart_positions", {"state": st}, "ok"), ("get_bhinnashtakavarga", {"state": st}, "ok"),
        ("get_bhinnashtakavarga", {"state": st, "planet": "Jupiter"}, "ok"), ("get_prastarashtakavarga", {"state": st, "planet": "Venus"}, "ok"),
        ("get_sarvashtakavarga", {"state": st}, "ok"), ("get_sarvashtakavarga", {"state": st, "reference": "moon"}, "ok"),
        ("render_ashtakavarga_chart", {"state": st}, "ok"), ("render_ashtakavarga_chart", {"state": st, "what": "bav", "planet": "Sun"}, "ok"),
        ("get_lagna_ashtakavarga", {"state": st}, "ok"), ("get_trikona_shodhana", {"state": st}, "ok"),
        ("get_ekadhipatya_shodhana", {"state": st, "planet": "Mars"}, "ok"), ("get_shodhita_ashtakavarga", {"state": st}, "ok"),
        ("get_sodhya_pinda", {"state": st}, "ok"), ("get_pinda_nakshatra_rasi", {"state": st}, "ok"),
        ("get_sav_analysis", {"state": st}, "ok"), ("get_planet_analysis", {"state": st}, "ok"), ("get_bhava_report", {"state": st}, "ok"),
        ("get_karaka_readings", {"state": st}, "ok"), ("get_full_report", {"state": st, "when": NOW}, "ok"),
        ("get_transit_ashtakavarga", {"state": st, "when": NOW}, "ok"),
        ("get_kakshya_for_position", {"state": st, "planet": "Saturn", "sign": "Pisces", "degree": 12.5}, "ok"),
        ("get_planet_transit_timeline", {"state": st, "planet": "Saturn", "start": NOW, "end": "2029-12-02"}, "ok"),
        ("get_planet_transit_timeline", {"state": st, "planet": "Sun", "start": NOW, "end": "2027-01-15", "include_kakshya": True}, "ok"),
        ("get_strong_transit_windows", {"state": st, "planet": "Jupiter", "start": NOW, "end": "2030-01-01"}, "ok"),
        ("get_slow_planet_outlook", {"state": st, "when": NOW, "months": 24}, "ok"),
        ("get_sade_sati_ashtakavarga", {"state": st, "when": NOW}, "ok"),
        ("get_dasha_ashtakavarga", {"state": st, "when": NOW}, "ok" if st_name == "birth" else "error"),
        ("get_muhurta_support", {"state": st, "when": "2026-12-10T09:30", "latitude": 19.07, "longitude": 72.87}, "ok"),
        ("get_muhurta_windows", {"state": st, "date": "2026-12-10", "latitude": 19.07, "longitude": 72.87}, "ok"),
        ("get_sun_month_ratings", {"state": st, "year": 2027}, "ok"), ("get_moon_day_ratings", {"state": st, "start": NOW, "days": 14}, "ok"),
        ("compare_variants", {"state": st}, "ok"), ("get_special_points_sav", {"state": st}, "ok"),
        ("get_event_timing", {"state": st, "topic": "marriage", "start": NOW, "end": "2029-12-02"}, "ok"),
        ("get_event_timing", {"state": st, "topic": "career", "planets": ["Jupiter"], "min_bindus": 5}, "ok"),
    ]
# input-validation checks
CALLS += [
    ("get_sarvashtakavarga", {"state": {"name": "x"}}, "error"),
    ("get_event_timing", {"state": BIRTH, "topic": "health"}, "error"),
    ("get_sarvashtakavarga", {"state": {"placements": {"Sun": "Leo"}}}, "error"),
    ("get_bhinnashtakavarga", {"state": BIRTH, "planet": "Rahu"}, "error"),
    ("get_planet_transit_timeline", {"state": BIRTH, "planet": "Moon", "start": NOW, "end": "2030-01-01"}, "error"),
    ("get_transit_ashtakavarga", {"state": BIRTH, "when": "not-a-date"}, "error"),
    ("get_chart_positions", {"state": {**BIRTH, "options": {"divisional_chart_factor": 9}}}, "ok"),
    ("get_chart_positions", {"state": {**BIRTH, "options": {"divisional_chart_factor": 5}}}, "error"),
    ("get_chart_positions", {"state": {**BIRTH, "timezone": "Mars/Olympus"}}, "error"),
]


async def main(verbose: bool) -> int:
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    bad = 0
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            print("tools exposed:", len(tools))
            called = set()
            for name, args, expect in CALLS:
                called.add(name)
                try:
                    res = await session.call_tool(name, args)
                    is_err = bool(res.isError)
                    text = res.content[0].text if res.content else ""
                except Exception as exc:  # protocol-level failure
                    is_err, text = True, f"EXC {exc}"
                good = (is_err == (expect == "error"))
                if not good:
                    bad += 1
                short = text[:110].replace("\n", " ")
                print(f"{'PASS' if good else 'FAIL'}  {name:<32} expect={expect:<5} len={len(text):>6}  {short if (verbose or not good or is_err) else ''}")
                if good and not is_err:
                    try:
                        json.loads(text)
                    except Exception:
                        print("   (note: result is not JSON)")
            missing = tools - called
            if missing:
                bad += 1
                print("FAIL  tools never called:", sorted(missing))
    print(f"\n{len(CALLS)} calls, {bad} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main("-v" in sys.argv)))
