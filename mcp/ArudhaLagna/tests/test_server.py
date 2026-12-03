"""End-to-end MCP protocol test: launches main.py over stdio like a real client and calls every tool."""

import asyncio
import json
import os
import sys
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE = {"name": "T", "date_of_birth": "1990-05-17", "time_of_birth": "10:30", "latitude": 19.076, "longitude": 72.8777,
         "timezone": "Asia/Kolkata", "place_name": "Mumbai"}

EXPECTED_TOOLS = {
    "arudha_guide", "calculate_arudhas_from_signs", "get_chart", "get_arudha_lagna", "get_bhava_padas", "get_graha_arudhas", "get_upapada",
    "get_arudha_relationships", "get_argala", "get_rashi_drishti", "get_chara_karakas", "get_arudha_vargas", "get_special_lagnas",
    "get_arudha_transits", "analyze_dasha_vs_arudha", "get_birth_time_sensitivity", "get_arudha_report",
    "get_arudha_yogas", "get_narayana_dasha", "get_chara_dasha", "get_arudha_ashtakavarga",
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
            tools = await s.list_tools()
            out["tools"] = {t.name: t for t in tools.tools}
            calls = {
                "arudha_guide": {},
                "calculate_arudhas_from_signs": {"lagna": "Gemini", "planets": {"Sun": "Leo", "Moon": "Cancer", "Mars": "Aries", "Mercury": "Aries", "Jupiter": "Pisces", "Venus": "Taurus", "Saturn": "Capricorn", "Rahu": "Virgo"}},
                "get_chart": {"state": STATE}, "get_arudha_lagna": {"state": STATE}, "get_bhava_padas": {"state": STATE, "include_longitudes": True},
                "get_graha_arudhas": {"state": STATE}, "get_upapada": {"state": STATE}, "get_arudha_relationships": {"state": STATE},
                "get_argala": {"state": STATE, "reference": "UL"}, "get_rashi_drishti": {"state": STATE, "reference": "AL"},
                "get_chara_karakas": {"state": STATE}, "get_arudha_vargas": {"state": STATE, "vargas": [1, 9]}, "get_special_lagnas": {"state": STATE},
                "get_arudha_transits": {"state": STATE, "on_date": "2026-12-02"}, "analyze_dasha_vs_arudha": {"state": STATE, "signs": ["Leo"], "planets": ["Saturn"]},
                "get_birth_time_sensitivity": {"state": STATE, "window_minutes": 20}, "get_arudha_report": {"state": STATE},
                "get_arudha_yogas": {"state": STATE}, "get_arudha_ashtakavarga": {"state": STATE}, "get_narayana_dasha": {"state": STATE, "on_date": "2026-12-02"}, "get_chara_dasha": {"state": STATE, "on_date": "2026-12-02"},
            }
            res = {}
            for name, args in calls.items():
                res[name] = await s.call_tool(name, args)
            out["results"] = res
            out["bad_sign"] = await s.call_tool("calculate_arudhas_from_signs", {"lagna": "Foo", "planets": {}})
            out["bad_state"] = await s.call_tool("get_chart", {"state": {**STATE, "latitude": 200}})
            out["bad_option"] = await s.call_tool("get_chart", {"state": {**STATE, "options": {"ayanamsa": "NOPE"}}})
    return out


class ServerProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = asyncio.run(asyncio.wait_for(run_all(), 120))

    def test_tool_list(self):
        self.assertEqual(set(self.out["tools"]), EXPECTED_TOOLS)
        for t in self.out["tools"].values():
            self.assertTrue(t.description and len(t.description) > 20, t.name)
            self.assertEqual(t.inputSchema["type"], "object")

    def test_every_call_succeeds(self):
        for name, r in self.out["results"].items():
            self.assertFalse(r.isError, f"{name}: {r.content[0].text if r.content else ''}")
            self.assertTrue(payload(r), name)

    def test_values(self):
        r = self.out["results"]
        self.assertEqual(payload(r["calculate_arudhas_from_signs"])["summary"]["A1"], "Aq")
        al = payload(r["get_arudha_lagna"])
        self.assertEqual(al["lagna"]["name"], "Cancer")
        self.assertEqual(al["arudha_lagna"]["sign"]["name"], "Aries")
        rep = payload(r["get_arudha_report"])
        self.assertEqual(rep["headline"]["AL"], "Aries")
        self.assertEqual(rep["headline"]["UL"], "Aquarius")
        self.assertEqual(len(payload(r["get_bhava_padas"])["pada_longitudes_pvr"]), 12)
        self.assertEqual(set(payload(r["get_arudha_vargas"])["vargas"]), {"D1", "D9"})

    def test_errors_are_clean(self):
        for key in ("bad_sign", "bad_state", "bad_option"):
            r = self.out[key]
            self.assertTrue(r.isError, key)
            self.assertNotIn("Traceback", r.content[0].text, key)


if __name__ == "__main__":
    unittest.main()
