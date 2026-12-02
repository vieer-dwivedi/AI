"""Entry point for the Nadiamsa MCP server.

    python "mcp/Nadiamsa chart (D60-related traditions)/main.py" --http              # http://127.0.0.1:8030/mcp
    python "mcp/Nadiamsa chart (D60-related traditions)/main.py" --http --port 9030
    python "mcp/Nadiamsa chart (D60-related traditions)/main.py"                     # stdio

Defaults can come from NADIAMSA_MCP_HOST / NADIAMSA_MCP_PORT. With --host 0.0.0.0 there is no authentication: trusted networks only.
Run as a script (not `python -m`) so the folder name `mcp` does not shadow the MCP SDK.
"""

import argparse
import os

from nadi_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Nadiamsa (D150/D300) MCP server with D60 context")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("NADIAMSA_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("NADIAMSA_MCP_PORT", "8030")))
    args = parser.parse_args()
    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"Nadiamsa MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
