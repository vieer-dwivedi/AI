"""Entry point for the Karma & Reincarnation MCP server.

    python mcp/karma_reincarnation/main.py --http                  # separate server: http://127.0.0.1:8006/mcp
    python mcp/karma_reincarnation/main.py --http --port 9006      # other port
    python mcp/karma_reincarnation/main.py                         # stdio (for MCP clients that launch the server themselves)

Defaults can also come from the environment: KARMA_REINCARNATION_MCP_HOST, KARMA_REINCARNATION_MCP_PORT.
Note: with --host 0.0.0.0 the server has no authentication; only do that on a trusted network.

Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from kr_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Karma & Reincarnation knowledge MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("KARMA_REINCARNATION_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("KARMA_REINCARNATION_MCP_PORT", "8006")), help="port (http only)")
    args = parser.parse_args()

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Karma & Reincarnation MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
