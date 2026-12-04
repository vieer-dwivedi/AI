"""Entry point for the Tantra & Mantra Shastra MCP server.

    python mcp/tantra/main.py --http                     # separate server: http://127.0.0.1:8070/mcp (agents connect here)
    python mcp/tantra/main.py --http --port 9070         # other port
    python mcp/tantra/main.py --http --host 0.0.0.0      # reachable from other machines (no authentication: trusted networks only)
    python mcp/tantra/main.py                            # stdio (for MCP clients that launch the server themselves)

Defaults can also come from the environment: TANTRA_MCP_HOST, TANTRA_MCP_PORT.

Run it as a script (not `python -m`), so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os
import sys
from pathlib import Path

# make sibling modules importable regardless of the working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tantra_server import mcp  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Tantra & Mantra Shastra MCP server (offline knowledge base + Sanskrit tools)")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("TANTRA_MCP_HOST", "127.0.0.1"), help="bind address (http only)")
    parser.add_argument("--port", type=int, default=int(os.getenv("TANTRA_MCP_PORT", "8070")), help="port (http only)")
    args = parser.parse_args()

    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Tantra MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
