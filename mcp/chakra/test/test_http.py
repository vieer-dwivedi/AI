"""End-to-end transport tests: starts main.py as a real subprocess and talks MCP over streamable-HTTP and stdio.
Run: python mcp/chakra/test/test_http.py   (no internet; binds 127.0.0.1:18004 temporarily)"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MAIN = os.path.join(ROOT, "main.py")
PORT = 18004
F: list[str] = []


def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c:
        F.append(n)


def wait_port(port, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


async def exercise(session, label):
    await session.initialize()
    tools = await session.list_tools()
    names = {t.name for t in tools.tools}
    check(f"{label}: 22 tools over the wire", len(names) == 22, len(names))
    r = await session.call_tool("chakra_get", {"chakra": "anahata", "sections": ["petals", "bija"]})
    data = json.loads(r.content[0].text)
    check(f"{label}: chakra_get over the wire", data["traditional"]["petals"] == 12 and data["traditional"]["bija"] == "yaṃ")
    r = await session.call_tool("chakra_get", {"chakra": "nonsense"})
    check(f"{label}: error returned as isError", r.isError and "unknown chakra" in r.content[0].text)
    r = await session.call_tool("chakra_build_session", {"goal": "calm", "minutes": 15})
    check(f"{label}: session over the wire", sum(s["minutes"] for s in json.loads(r.content[0].text)["segments"]) == 15)
    r = await session.call_tool("chakra_evidence", {"grade": "X"})
    check(f"{label}: evidence grade X over the wire", json.loads(r.content[0].text)["count"] >= 4)
    res = await session.read_resource("chakra://chakra/ajna")
    check(f"{label}: resource over the wire", "Ājñā" in res.contents[0].text)
    p = await session.get_prompt("chakra_fact_check", {"claim": "chakras are glands"})
    check(f"{label}: prompt over the wire", "chakra_search" in p.messages[0].content.text)
    return names


async def run_http():
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    async with streamablehttp_client(f"http://127.0.0.1:{PORT}/mcp") as (read, write, _):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            check("http: server name + instructions", init.serverInfo.name == "chakra" and "traditional" in (init.instructions or ""))
            await exercise(session, "http")


async def run_stdio():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable, args=[MAIN], cwd=ROOT)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await exercise(session, "stdio")


proc = subprocess.Popen([sys.executable, MAIN, "--http", "--port", str(PORT)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    check("http server starts and binds", wait_port(PORT), "port not open")
    if not F:
        asyncio.run(asyncio.wait_for(run_http(), 60))
finally:
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
asyncio.run(asyncio.wait_for(run_stdio(), 60))

print()
print("FAILED:" if F else "all passed", F if F else "")
sys.exit(1 if F else 0)
