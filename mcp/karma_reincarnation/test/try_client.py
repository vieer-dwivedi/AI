"""Smoke client for a RUNNING server:  python test/try_client.py [http://127.0.0.1:8006/mcp]"""
import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8006/mcp"


async def main():
    async with streamablehttp_client(URL) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print(f"{len(tools.tools)} tools:", ", ".join(t.name for t in tools.tools))
            for name, args in [
                ("ask", {"question": "What happens between death and rebirth?", "limit": 3}),
                ("lookup_term", {"term": "gilgul"}),
                ("compare_traditions", {"topic": "role_of_god", "traditions": ["jainism", "sikhism", "buddhism_early"]}),
                ("verify_claim", {"claim": "Reincarnation was removed from the Bible in 553"}),
                ("analyze_action", {"action": "gossiped to turn colleagues against a rival", "motivation": ["hatred"], "deliberate": True}),
                ("coverage_report", {}),
            ]:
                res = await s.call_tool(name, args)
                text = "".join(c.text for c in res.content if hasattr(c, "text"))
                data = json.loads(text)
                print(f"\n== {name} (error={res.isError})")
                print(json.dumps(data, ensure_ascii=False)[:420], "...")


asyncio.run(main())
