"""List and fetch prompts and resources over a real stdio client.   python mcp/pastlife/test/try_prompts.py"""
import asyncio, pathlib, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = pathlib.Path(__file__).resolve().parent.parent


async def main() -> int:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "main.py")], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            prompts = {p.name for p in (await s.list_prompts()).prompts}
            resources = {str(x.uri) for x in (await s.list_resources()).resources}
            print("prompts:", sorted(prompts)); print("resources:", sorted(resources))
            ok = {"evaluate_regression_story", "plan_ethical_session", "explain_past_life_regression"} <= prompts
            ok = ok and {"plr://topic-map", "plr://safety/overview", "plr://glossary"} <= resources
            p = await s.get_prompt("evaluate_regression_story", {"story": "I was a monk in 1300", "claimed_year": "1300"})
            text = p.messages[0].content.text
            ok = ok and "check_era_plausibility" in text and "I was a monk" in text
            g = await s.read_resource("plr://glossary")
            ok = ok and "cryptomnesia" in g.contents[0].text
            sres = await s.read_resource("plr://safety/overview")
            ok = ok and "Contraindications" in sres.contents[0].text
            print("PROMPT/RESOURCE TEST", "PASSED" if ok else "FAILED")
            return 0 if ok else 1


sys.exit(asyncio.run(main()))
