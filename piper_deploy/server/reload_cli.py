from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from piper_deploy import __version__
from piper_deploy.common.logging_utils import log_ok, setup_logging
from piper_deploy.transport.ws_client import PiperWSClient

logger = logging.getLogger("piper_deploy.reload")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piper-reload",
        description="Atomically hot-reload Stage 2 RL weights across a live multi-GPU inference server.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the target Stage 2 .pt checkpoint accessible to the inference server.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Inference server WebSocket URL (overrides PIPER_SERVER_URL; default ws://127.0.0.1:8010).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="WebSocket reload RPC timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Console log level: DEBUG | INFO | WARNING | ERROR.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    ws_url = args.url or os.environ.get("PIPER_SERVER_URL") or "ws://127.0.0.1:8010"
    if not str(args.checkpoint).strip():
        logger.error("Empty checkpoint path provided. Pass --checkpoint <path/to/stage2.pt>.")
        return 2

    logger.info("Connecting to inference server at %s", ws_url)
    client: PiperWSClient | None = None
    try:
        client = PiperWSClient(ws_url, recv_timeout=float(args.timeout))
        resp = client.reload_stage2(args.checkpoint)
    except Exception as exc:
        logger.error(
            "Stage 2 hot-reload failed on %s: %s. Verify the server is running and the checkpoint path is valid.",
            ws_url,
            exc,
        )
        return 1
    finally:
        if client is not None:
            client.close()

    log_ok(
        "Reloaded Stage 2 checkpoint (version=%s, total_ms=%.1f)",
        resp.get("stage2_version"),
        float(resp.get("total_ms", 0.0)),
        logger=logger,
    )
    # 结构化输出走 stdout，与 stderr 日志严格隔离
    print(json.dumps(resp, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
