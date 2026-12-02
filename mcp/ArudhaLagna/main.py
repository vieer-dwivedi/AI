"""Entry point for the Arudha Lagna MCP server.

    python mcp/ArudhaLagna/main.py --http                  # http://127.0.0.1:8010/mcp
    python mcp/ArudhaLagna/main.py --http --port 9000
    python mcp/ArudhaLagna/main.py                         # stdio

Defaults can come from ARUDHA_MCP_HOST / ARUDHA_MCP_PORT. With --host 0.0.0.0 there is no authentication: trusted networks only.
Run as a script (not `python -m`) so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from arudha_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Arudha Lagna MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("ARUDHA_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("ARUDHA_MCP_PORT", "8010")))
    args = parser.parse_args()
    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Arudha Lagna MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
