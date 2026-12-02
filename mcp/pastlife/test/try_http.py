"""Start the server in --http mode on a spare port and call a few tools over streamable HTTP.

    python mcp/pastlife/test/try_http.py
"""

import asyncio
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

ROOT = pathlib.Path(__file__).resolve().parent.parent
PORT = 8923


def payload(res):
    if getattr(res, "structuredContent", None) is not None:
        d = res.structuredContent
        return d["result"] if isinstance(d, dict) and set(d) == {"result"} else d
    return json.loads(res.content[0].text)


async def run() -> int:
    url = f"http://127.0.0.1:{PORT}/mcp"
    async with streamablehttp_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("tools over http:", len(tools))
            r = await session.call_tool("search_knowledge", {"query": "Bridey Murphy", "limit": 2})
            top = payload(r)["results"][0]["id"]
            print("top hit:", top)
            r2 = await session.call_tool("check_era_plausibility", {"text": "tomato sauce on pasta", "year": 1000, "region": "europe"})
            flagged = [a["item"] for a in payload(r2)["anachronisms"]]
            print("flagged:", flagged)
            r3 = await session.call_tool("screen_client", {"answers": {"suicidal_thoughts": True}})
            print("screen level:", payload(r3)["level"])
            ok = top == "case_bridey_murphy" and "Tomato" in flagged and payload(r3)["level"] == "red" and len(tools) >= 30
            print("HTTP TEST", "PASSED" if ok else "FAILED")
            return 0 if ok else 1


def main() -> int:
    proc = subprocess.Popen([sys.executable, str(ROOT / "main.py"), "--http", "--port", str(PORT)], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(60):
            time.sleep(0.5)
            if proc.poll() is not None:
                print(proc.stdout.read())
                return 1
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=1)
            except urllib.error.HTTPError:
                break  # server answered (404 etc.)
            except Exception:
                continue
            break
        return asyncio.run(run())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
