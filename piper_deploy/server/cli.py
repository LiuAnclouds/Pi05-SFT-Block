"""Command-line entrypoint for the multi-GPU Pi-RLT inference server."""
from __future__ import annotations

import argparse
import asyncio
import logging

import cv2

from piper_deploy import __version__
from piper_deploy.common.logging_utils import setup_logging
from piper_deploy.config import ServerConfig
from piper_deploy.server.service import MultiGPUPolicyService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``piper-serve``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(description="Multi-GPU Pi0.5 WebSocket inference server (Base / Pi-RLT / DAgger).")
    parser.add_argument("--config", type=str, default=None, help="Path to server YAML/JSON config file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Stage 1 actor checkpoint path.")
    parser.add_argument("--norm-stats", type=str, default=None, help="OpenPI norm_stats.json path.")
    parser.add_argument("--stage2-ckpt", type=str, default=None, help="Stage 2 RLT-AC .pt checkpoint path.")
    parser.add_argument("--config-name", type=str, default=None, help="OpenPI config name.")
    parser.add_argument("--host", type=str, default=None, help="WebSocket bind host.")
    parser.add_argument("--port", type=int, default=None, help="WebSocket bind port.")
    parser.add_argument("--devices", type=str, default=None, help="GPU list (e.g. '0,1,2') or 'auto'.")
    parser.add_argument("--min-free-gb", type=float, default=None, help="Minimum free VRAM for auto selection.")
    parser.add_argument("--compile-mode", choices=["none", "default", "hybrid", "reduce-overhead"], default=None)
    parser.add_argument(
        "--stage2-num-steps",
        "--num-steps",
        dest="stage2_num_steps",
        type=int,
        default=None,
        help="Stage 2 RL denoising steps (default 5; --num-steps is a backward-compatible alias).",
    )
    parser.add_argument("--stage1-num-steps", type=int, default=None, help="Pure Stage 1 VLA steps (default 10).")
    parser.add_argument("--exec-horizon", type=int, default=None, help="Executed action chunk length.")
    parser.add_argument("--save-dir", type=str, default=None, help="Runtime save directory.")
    parser.add_argument("--log-dir", type=str, default=None, help="Log directory.")
    parser.add_argument("--compile-cache-dir", type=str, default=None, help="TorchInductor cache directory.")
    parser.add_argument("--allow-stage1-mismatch", action="store_true", help="Allow mismatched Stage 1 ckpt path.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI overrides, initialize multi-GPU workers, and run the server loop.

    Args:
        argv: Optional explicit argument list for programmatic testing.
    """
    args = build_parser().parse_args(argv)
    cfg = ServerConfig.from_file(args.config) if args.config else ServerConfig()

    overrides = {
        "stage1_checkpoint": args.checkpoint,
        "norm_stats_path": args.norm_stats,
        "stage2_checkpoint": args.stage2_ckpt,
        "config_name": args.config_name,
        "host": args.host,
        "port": args.port,
        "devices": args.devices,
        "min_free_gb": args.min_free_gb,
        "compile_mode": args.compile_mode,
        "stage2_num_steps": args.stage2_num_steps,
        "stage1_num_steps": args.stage1_num_steps,
        "exec_horizon": args.exec_horizon,
        "save_dir": args.save_dir,
        "log_dir": args.log_dir,
        "compile_cache_dir": args.compile_cache_dir,
    }
    for attr, val in overrides.items():
        if val is not None:
            setattr(cfg, attr, val)
    if args.allow_stage1_mismatch:
        cfg.allow_stage1_mismatch = True

    cv2.setNumThreads(1)
    setup_logging(args.log_level)
    service = MultiGPUPolicyService(cfg)
    asyncio.run(service.serve_forever())


if __name__ == "__main__":
    main()
