"""CLI entry point for MTUI-MCP server (`stdio`, `streamable-http`, `sse`)."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import get_runtime_settings
from .server import mcp
from .worker.client import get_worker_client


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mtui-mcp",
        description="MCP Server for manga-translator-ui (Antigravity, Codex, Claude Code)",
    )
    parser.add_argument(
        "--mtui-root",
        default=None,
        help="Path to manga-translator-ui root directory (overrides MTUI_ROOT env var).",
    )
    parser.add_argument(
        "--mtui-python",
        default=None,
        help="Path to manga-translator-ui Python executable (overrides MTUI_PYTHON env var).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--warm-up",
        action="store_true",
        help="Warm up the manga-translator-ui Qt6/PyTorch worker immediately at startup.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Stderr logging level (never writes to stdout).",
    )
    args = parser.parse_args()

    # Strictly log to stderr so MCP stdio stdout stream remains 100% pure JSON-RPC
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        stream=sys.stderr,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    settings = get_runtime_settings()
    if args.mtui_root or args.mtui_python:
        settings.refresh(mtui_root=args.mtui_root, mtui_python=args.mtui_python)

    if args.warm_up and settings.is_engine_available:
        try:
            get_worker_client().ensure_started()
        except Exception as exc:
            logging.getLogger("mtui_mcp").warning("Initial worker warm-up failed: %s", exc)

    try:
        mcp.run(transport=args.transport)
    finally:
        get_worker_client().shutdown()


if __name__ == "__main__":
    main()
