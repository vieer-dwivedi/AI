"""Server-level tests: every tool is registered, callable through the MCP layer, and returns sensible output.

Also runs one real stdio round trip (spawns main.py and talks MCP to it).
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

os.environ["SWAPNA_JOURNAL"] = os.path.join(tempfile.mkdtemp(), "journal.json")

import swapna_server as srv  # noqa: E402
from sw_interpret import Swapna  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def call(_tool, **args):
    res = run(srv.mcp.call_tool(_tool, args))
    # FastMCP returns (content, structured) in recent versions, or a content list in older ones
    if isinstance(res, tuple):
        content, structured = res
        if isinstance(structured, dict):
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        res = content
    text = res[0].text
    return json.loads(text)


class TestRegistration(unittest.TestCase):
    def test_all_tools_registered(self):
        names = {t.name for t in run(srv.mcp.list_tools())}
        self.assertEqual(names, set(Swapna.TOOL_NAMES), names ^ set(Swapna.TOOL_NAMES))

    def test_tools_have_descriptions(self):
        for t in run(srv.mcp.list_tools()):
            self.assertGreater(len(t.description or ""), 30, t.name)

    def test_prompts_and_resources(self):
        self.assertEqual({p.name for p in run(srv.mcp.list_prompts())}, {"interpret_my_dream", "review_my_dream_journal"})
        uris = {str(r.uri) for r in run(srv.mcp.list_resources())}
        self.assertIn("swapna://overview", uris)
        templates = {t.uriTemplate for t in run(srv.mcp.list_resource_templates())}
        self.assertIn("swapna://topic/{topic_id}", templates)


class TestToolCalls(unittest.TestCase):
    def test_orientation(self):
        self.assertIn("what_it_covers", call("swapna_overview"))
        self.assertTrue(call("server_health")["ok"])
        r = call("list_topics", category="vedic")
        self.assertEqual(r["count"], 7)
        self.assertIn("error", call("list_topics", category="nope"))
        self.assertEqual(call("get_topic", topic_id="prahar_timing")["id"], "prahar_timing")
        self.assertIn("error", call("get_topic", topic_id="nope"))
        r = call("search_knowledge", query="seven kinds of dreams charaka", limit=3)
        self.assertEqual(r["results"][0]["id"], "charaka_seven_types")
        self.assertGreater(call("list_sources")["count"], 50)
        self.assertEqual(call("list_sources", check="registry")["count"], sum(1 for v in srv.APP.sources.items.values() if v["check"] == "registry"))
        self.assertEqual(call("get_source", key="agni")["check"], "web")
        self.assertIn("error", call("get_source", key="zzz"))

    def test_symbols(self):
        self.assertEqual(call("lookup_symbol", name="teeth")["matches"][0]["id"], "teeth")
        self.assertGreater(call("list_symbols", group="animal")["count"], 20)
        self.assertGreater(call("symbols_by_outcome", outcome="wealth")["count"], 10)

    def test_interpretation_tools(self):
        r = call("interpret_dream", description="A white snake bit my hand while I rode an elephant", time_of_night="4:45 am", own_dosha="vata")
        self.assertEqual(r["lean_key"], "auspicious")
        self.assertEqual(r["context"]["timing"]["watch"], 4)
        self.assertIn("error", call("interpret_dream", description=""))
        self.assertIn("error", call("interpret_dream", description="x", time_of_night="99:99"))
        self.assertTrue(call("interpretation_checklist")["questions"])
        self.assertEqual(call("assess_fruitfulness", daytime_nap=True)["rules_fired"][0]["source"], "charaka")
        self.assertIn("error", call("assess_fruitfulness", dream_type="vision"))
        self.assertIn("most_likely_type", call("classify_dream_type", description="I heard a bell", sound_while_asleep=True))
        self.assertEqual(call("dream_timing", local_time="22:30")["watch"], 2)
        self.assertEqual(call("dosha_dream_analysis", description="fire and lightning")["leaning"], "pitta")
        self.assertIn("white horses", call("tajika_dream_theme", planet="moon")["dream_theme"].lower())
        self.assertIn("verdict", call("judge_sequence", dreams=["teeth fell out", "a Brahmin blessed me"]))
        self.assertIn("error", call("judge_sequence", dreams=["only one"]))

    def test_guidance_tools(self):
        self.assertIn("after_a_good_dream", call("what_to_do_after", kind="good"))
        self.assertIn("after_a_bad_dream", call("what_to_do_after", kind="frightening"))
        self.assertIn("error", call("what_to_do_after", kind="weird"))
        self.assertTrue(call("remedies", kind="vedic")["topics"])
        self.assertIn("symbol", call("compare_traditions", query="snake"))
        self.assertTrue(call("scriptural_dreams")["cases"])
        self.assertTrue(call("scriptural_dreams", name="Bharata")["found"])
        self.assertTrue(call("lucid_dreaming_guide")["topics"])
        self.assertTrue(call("lucid_dreaming_guide", topic="yoga sutra")["topics"])
        r = call("nightmare_and_sleep_safety", concern="sleep paralysis")
        self.assertIn("14416", r["help"])
        self.assertTrue(r["search"]["results"])
        self.assertTrue(call("glossary", term="turiya")["matches"])

    def test_journal_tools(self):
        self.assertEqual(call("journal_patterns")["entries"], 0)
        r = call("journal_add", text="An elephant at the river", date="2026-12-01", time="05:00", tags=["river"])
        self.assertEqual(r["saved"]["id"], "d0001")
        self.assertIn("error", call("journal_add", text="x", date="bad"))
        self.assertEqual(call("journal_list")["total_entries"], 1)
        self.assertEqual(call("journal_search", query="elephant")["count"], 1)
        self.assertEqual(call("journal_patterns")["entries"], 1)
        self.assertTrue(call("journal_delete", entry_id="d0001")["deleted"])


class TestStdioRoundTrip(unittest.TestCase):
    def test_real_process(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def go():
            params = StdioServerParameters(command=sys.executable, args=[os.path.join(ROOT, "main.py")],
                                           env={**os.environ, "SWAPNA_JOURNAL": os.path.join(tempfile.mkdtemp(), "j.json")})
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    init = await s.initialize()
                    tools = await s.list_tools()
                    res = await s.call_tool("interpret_dream", {"description": "My teeth fell out in a dream at 3 am", "time_of_night": "03:00"})
                    return init, tools, res

        init, tools, res = run(go())
        self.assertEqual(init.serverInfo.name, "swapna")
        self.assertIn("Swapna Shastra", init.instructions)
        self.assertEqual(len(tools.tools), len(Swapna.TOOL_NAMES))
        payload = json.loads(res.content[0].text)
        self.assertEqual(payload["symbols_found"][0]["id"], "teeth")
        self.assertEqual(payload["context"]["timing"]["watch"], 4)


class TestHttpAndCheck(unittest.TestCase):
    def test_check_flag(self):
        import subprocess
        r = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["ok"])

    def test_streamable_http(self):
        import socket
        import subprocess
        import time
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "main.py"), "--http", "--port", str(port)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "SWAPNA_JOURNAL": os.path.join(tempfile.mkdtemp(), "j.json")})
        try:
            for _ in range(60):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                self.fail("http server did not start")

            async def go():
                async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (r, w, _):
                    async with ClientSession(r, w) as s:
                        await s.initialize()
                        tools = await s.list_tools()
                        res = await s.call_tool("lookup_symbol", {"name": "सांप"})
                        return tools, res
            tools, res = run(go())
            self.assertEqual(len(tools.tools), len(Swapna.TOOL_NAMES))
            self.assertEqual(json.loads(res.content[0].text)["matches"][0]["id"], "snake")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
