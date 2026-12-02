"""Entry point for the BNN (Bhrigu Nandi Nadi) MCP server.

    python mcp/bnn/main.py --http                # http://127.0.0.1:8004/mcp
    python mcp/bnn/main.py --http --port 9004
    python mcp/bnn/main.py                       # stdio

Defaults from the environment: BNN_MCP_HOST, BNN_MCP_PORT. Run as a script, not `python -m`.
The server has no authentication: keep it on 127.0.0.1.
"""
import argparse
import os

from bnn_server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="BNN MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable-http instead of stdio")
    parser.add_argument("--host", default=os.getenv("BNN_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("BNN_MCP_PORT", "8004")))
    args = parser.parse_args()
    if args.http:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        print(f"BNN MCP server: http://{args.host}:{args.port}{mcp.settings.streamable_http_path}", flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
