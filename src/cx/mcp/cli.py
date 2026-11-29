"""cx-mcp-support: run the support tools MCP server.

CX_BACKEND_URL=http://127.0.0.1:8100 CX_BACKEND_TOKEN=dev-ai-agent cx-mcp-support
cx-mcp-support --http --port 8200     # Streamable HTTP on 127.0.0.1:8200/mcp
"""

import argparse
import os
import sys

from cx.mcp.backend_client import BackendClient
from cx.mcp.support_server import create_support_server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-mcp-support", description=__doc__.splitlines()[0])
    p.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8200)
    args = p.parse_args(argv)

    url = os.environ.get("CX_BACKEND_URL", "http://127.0.0.1:8100")
    token = os.environ.get("CX_BACKEND_TOKEN")
    if not token:
        sys.exit("cx-mcp-support: set CX_BACKEND_TOKEN (an ai_agent caller's token)")
    server = create_support_server(BackendClient.connect(url, token))
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
