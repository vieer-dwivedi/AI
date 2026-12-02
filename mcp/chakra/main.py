"""Entry point for the Chakra MCP server.

    python mcp/chakra/main.py --http                    # separate server: http://127.0.0.1:8040/mcp (agents connect here)
    python mcp/chakra/main.py --http --port 9004        # other port
    python mcp/chakra/main.py --http --host 0.0.0.0     # reachable from other machines (no authentication; trusted networks only)
    python mcp/chakra/main.py                           # stdio (for MCP clients that launch the server themselves)

Defaults can also come from the environment: CHAKRA_MCP_HOST, CHAKRA_MCP_PORT.
Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from chakra_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Chakra science MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http (separate server) instead of stdio")
    parser.add_argument("--host", default=os.getenv("CHAKRA_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("CHAKRA_MCP_PORT", "8040")), help="port (http only)")
    args = parser.parse_args()

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Chakra MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
