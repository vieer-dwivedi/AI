"""Entry point for the Karma MCP server (Sanchita, Prarabdha, Kriyamana/Agami karma knowledge base).

    python mcp/karma/main.py --http                     # separate server: http://127.0.0.1:8060/mcp (agents connect here)
    python mcp/karma/main.py --http --port 9000         # other port
    python mcp/karma/main.py --http --host 0.0.0.0      # reachable from other machines (no authentication; trusted networks only)
    python mcp/karma/main.py                            # stdio (for MCP clients that launch the server themselves)

Defaults can also come from the environment: KARMA_MCP_HOST, KARMA_MCP_PORT.

Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from karma_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Karma MCP server (Sanchita / Prarabdha / Kriyamana)")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http (separate server) instead of stdio")
    parser.add_argument("--host", default=os.getenv("KARMA_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("KARMA_MCP_PORT", "8060")), help="port (http only)")
    args = parser.parse_args()

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Karma MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
