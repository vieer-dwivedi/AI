"""Entry point for the Swapna Shastra MCP server.

    python mcp/swapna/main.py --http                 # http://127.0.0.1:8010/mcp (agents connect here)
    python mcp/swapna/main.py --http --port 9000
    python mcp/swapna/main.py --check                # validate the data files
    python mcp/swapna/main.py                        # stdio (for clients that launch the server themselves)

Environment: SWAPNA_MCP_HOST, SWAPNA_MCP_PORT, SWAPNA_JOURNAL (path of the local dream journal file).
With --host 0.0.0.0 the server has no authentication; only do that on a trusted network.
Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from swapna_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Swapna Shastra (dream interpretation) MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("SWAPNA_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SWAPNA_MCP_PORT", "8010")))
    parser.add_argument("--check", action="store_true", help="validate the knowledge base and exit (non-zero if there are problems)")
    args = parser.parse_args()
    if args.check:
        import json
        import sys
        from swapna_server import APP
        report = APP.health()
        print(json.dumps(report, ensure_ascii=False, indent=1))
        sys.exit(0 if report["ok"] else 1)
    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Swapna MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
