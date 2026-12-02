"""Entry point for the Kundalini MCP server.

    python mcp/kundalini/main.py --http                  # separate server: http://127.0.0.1:8004/mcp
    python mcp/kundalini/main.py --http --port 9004      # other port
    python mcp/kundalini/main.py                         # stdio (for MCP clients that launch the server themselves)
    python mcp/kundalini/main.py --check                 # validate the knowledge base and exit

Defaults can also come from the environment: KUNDALINI_MCP_HOST, KUNDALINI_MCP_PORT.
Note: with --host 0.0.0.0 the server has no authentication; only do that on a trusted network.

Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Kundalini MCP server: sourced offline knowledge base")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http (separate server) instead of stdio")
    parser.add_argument("--host", default=os.getenv("KUNDALINI_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("KUNDALINI_MCP_PORT", "8004")), help="port (http only)")
    parser.add_argument("--check", action="store_true", help="validate the knowledge base and exit")
    args = parser.parse_args()

    from kundalini_data import KnowledgeBase

    kb = KnowledgeBase()
    problems = kb.validate()
    if problems:
        print("Knowledge base problems:", *problems, sep="\n  - ", file=sys.stderr)
        raise SystemExit(1)
    if args.check:
        print(f"OK: {len(kb.topics)} topics, {len(kb.categories)} categories, {len(kb.sources)} sources")
        return

    from kundalini_server import mcp

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Kundalini MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
