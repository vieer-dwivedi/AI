"""Entry point for the Ashtakavarga MCP server.

    python mcp/ashtakavarga/main.py --http                 # separate server: http://127.0.0.1:8005/mcp (agents connect here)
    python mcp/ashtakavarga/main.py --http --port 9005     # other port
    python mcp/ashtakavarga/main.py --http --host 0.0.0.0  # reachable from other machines (no authentication!)
    python mcp/ashtakavarga/main.py                        # stdio (for MCP clients that launch the server themselves)

Defaults can also come from the environment: ASHTAKAVARGA_MCP_HOST, ASHTAKAVARGA_MCP_PORT.
Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from av_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Ashtakavarga MCP server (Swiss Ephemeris, no PyJHora needed)")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("ASHTAKAVARGA_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("ASHTAKAVARGA_MCP_PORT", "8005")), help="port (http only)")
    args = parser.parse_args()

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Ashtakavarga MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
