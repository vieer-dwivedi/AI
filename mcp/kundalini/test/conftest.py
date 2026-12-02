import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kundalini_server import mcp  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402


def call(tool_name: str, /, **args):
    """Call a tool in-process through the FastMCP dispatcher; returns the structured result."""

    async def go():
        content, structured = await mcp.call_tool(tool_name, args)
        return structured["result"] if set(structured) == {"result"} else structured

    return asyncio.run(go())


def call_error(tool_name: str, /, **args) -> str:
    try:
        call(tool_name, **args)
    except ToolError as exc:
        return str(exc)
    raise AssertionError(f"{tool_name}({args}) did not raise")


@pytest.fixture(scope="session")
def kb():
    from kundalini_data import load_kb
    return load_kb()
