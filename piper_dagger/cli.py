from __future__ import annotations

import argparse
import json
import logging
import sys

from piper_dagger import __version__
from piper_dagger.config import DaggerTrainConfig, MonitorConfig
from piper_dagger.logger import setup_logging


def build_train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dagger-train",
        description="Full-parameter Pi0.5 HG-DAgger / IWR+SiriuS SFT trainer.",
    )
    p.add_argument("--config", required=True, help="Path to Scheme A or Scheme B YAML config.")
    p.add_argument("--scheme", choices=["A", "B"], default=None, help="Override training scheme (A or B).")
    p.add_argument("--output-dir", default=None, help="Override deployable checkpoint output directory.")
    p.add_argument("--resume", action="store_true", help="Resume lossless training state if present.")
    p.add_argument("--smoke-steps", type=int, default=None, help="Run a short smoke test of N steps and exit.")
    p.add_argument("--log-level", default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"dagger-train {__version__}")
    return p


def train_main(argv: list[str] | None = None) -> None:
    parser = build_train_parser()
    args = parser.parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        cfg = DaggerTrainConfig.from_file(args.config)
        if args.scheme is not None:
            cfg.scheme = args.scheme
        if args.output_dir is not None:
            cfg.output_dir = args.output_dir
        if args.resume:
            cfg.resume = True
        if args.smoke_steps is not None:
            cfg.smoke_steps = int(args.smoke_steps)
        cfg.validate()
    except (FileNotFoundError, ValueError) as exc:
        logging.getLogger("piper_dagger.cli").error("Configuration error: %s", exc)
        sys.exit(2)

    from piper_dagger.trainer import DaggerTrainer

    result_path = DaggerTrainer(cfg).run()
    print(json.dumps({"scheme": cfg.scheme, "output_dir": str(result_path)}))


def build_monitor_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dagger-monitor",
        description="Live Rich terminal dashboard for Pi0.5 DAgger SFT training.",
    )
    p.add_argument("--config", required=True, help="Path to monitor YAML configuration.")
    p.add_argument("--scheme", default="all", help="Scheme key to watch (e.g. A, B, or all).")
    p.add_argument("--interval", type=float, default=None, help="Override refresh interval in seconds.")
    p.add_argument("--once", action="store_true", help="Render a single snapshot and exit.")
    p.add_argument("--log-level", default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"dagger-monitor {__version__}")
    return p


def monitor_main(argv: list[str] | None = None) -> None:
    parser = build_monitor_parser()
    args = parser.parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        cfg = MonitorConfig.from_file(args.config)
        if args.interval is not None:
            cfg.interval_s = max(0.25, float(args.interval))
        from piper_dagger.monitor import run_monitor

        run_monitor(cfg, scheme=args.scheme, once=args.once)
    except (FileNotFoundError, ValueError) as exc:
        logging.getLogger("piper_dagger.cli").error("Monitor error: %s", exc)
        sys.exit(2)


if __name__ == "__main__":
    train_main()
