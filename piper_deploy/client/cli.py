"""Command-line entrypoint for the robot-side Pi-RLT rollout and teleoperation client."""
from __future__ import annotations

import argparse
import importlib
import logging

from piper_deploy import __version__
from piper_deploy.client.collector import RolloutCollector
from piper_deploy.client.hardware import PiperRobotHardware
from piper_deploy.client.web_ui import RLTWebServer, WebStateBridge, local_address
from piper_deploy.client.writer import AsyncEpisodeWriter
from piper_deploy.common.logging_utils import log_ok, setup_logging
from piper_deploy.config import ClientConfig
from piper_deploy.transport.ws_client import PiperWSClient

# Explicit rollout parameter presets for quick controlled A/B switching without editing JSON.
ROLLOUT_PRESETS: dict[str, dict[str, int | None]] = {
    "vla-10s-50h": {"stage1_num_steps": 10, "stage1_exec_horizon": 50},
    "vla-5s-10h": {"stage1_num_steps": 5, "stage1_exec_horizon": 10},
    "vla-10s-10h": {"stage1_num_steps": 10, "stage1_exec_horizon": 10},
    "vla-5s-50h": {"stage1_num_steps": 5, "stage1_exec_horizon": 50},
    "all-10s-50h": {
        "stage1_num_steps": 10,
        "stage1_exec_horizon": 50,
        "stage2_num_steps": 10,
        "exec_horizon": 50,
    },
    "all-5s-10h": {
        "stage1_num_steps": 5,
        "stage1_exec_horizon": 10,
        "stage2_num_steps": 5,
        "exec_horizon": 10,
    },
}


def _load_symbol(spec: str):
    """Dynamically resolve a ``module.path:ClassName`` driver specification.

    Allows plugging in custom robot/camera drivers without hardcoded ``sys.path`` edits.

    Args:
        spec: Import path in ``"package.module:Symbol"`` format.

    Returns:
        Imported Python class or callable.
    """
    mod_name, attr_name = spec.split(":", 1)
    return getattr(importlib.import_module(mod_name), attr_name)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``piper-client``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    p = argparse.ArgumentParser(description="AgileX Piper real-robot rollout and teleoperation client.")
    p.add_argument("--config", type=str, required=True, help="Path to client JSON/YAML configuration file.")
    p.add_argument("--server-url", type=str, default=None, help="Override inference server WebSocket URL.")
    p.add_argument("--output-dir", type=str, default=None, help="Override recorded episodes directory.")
    p.add_argument(
        "--preset",
        choices=sorted(ROLLOUT_PRESETS.keys()),
        default=None,
        help="Quick parameter preset (e.g. vla-10s-50h, vla-5s-10h, all-10s-50h).",
    )
    p.add_argument("--stage1-num-steps", type=int, default=None, help="Denoising steps for pure Stage 1 VLA ([s]).")
    p.add_argument("--stage1-exec-horizon", type=int, default=None, help="Executed action steps for pure Stage 1 VLA ([s]).")
    p.add_argument("--stage2-num-steps", type=int, default=None, help="Optional denoising steps override for Stage 2 RL ([n]/[b]).")
    p.add_argument("--exec-horizon", type=int, default=None, help="Executed action steps for Stage 2 RL ([n]/[b]).")
    p.add_argument("--arm-driver", type=str, default="collection.robot:PiperArm", help="Import spec for arm driver.")
    p.add_argument("--camera-driver", type=str, default="collection.cameras:Camera", help="Import spec for camera driver.")
    p.add_argument("--dry-run", action="store_true", help="Read sensors & query server without commanding arm motion.")
    p.add_argument("--enable-teacher", action="store_true", help="Enable leader-arm teleoperation.")
    p.add_argument("--auto-align-teacher", action="store_true", help="Allow [a]/[t] 0xFA<->0xFC hot switching.")
    p.add_argument("--align-teacher-gripper", action="store_true", help="Also align leader gripper on [a].")
    p.add_argument("--no-web", action="store_true", help="Disable the Flask Web UI console.")
    p.add_argument("--log-level", type=str, default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def apply_cli_overrides(cfg: ClientConfig, args: argparse.Namespace) -> ClientConfig:
    """Apply ``--preset`` and explicit CLI overrides onto ``cfg`` in deterministic order.

    Args:
        cfg: Base :class:`ClientConfig` loaded from file.
        args: Parsed CLI namespace from :func:`build_parser`.

    Returns:
        Updated :class:`ClientConfig`.
    """
    if args.preset:
        for attr, val in ROLLOUT_PRESETS[args.preset].items():
            setattr(cfg, attr, val)
    for attr in ("server_url", "output_dir", "stage1_num_steps", "stage1_exec_horizon", "stage2_num_steps", "exec_horizon"):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, attr, val)
    return cfg


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, initialize robot/network/storage layers, and start the rollout loop.

    Args:
        argv: Optional explicit argument list for programmatic testing.
    """
    args = build_parser().parse_args(argv)
    cfg = apply_cli_overrides(ClientConfig.from_file(args.config), args)

    setup_logging(args.log_level)
    arm_cls = _load_symbol(args.arm_driver)
    camera_cls = _load_symbol(args.camera_driver)

    client = PiperWSClient(cfg.server_url, recv_timeout=cfg.recv_timeout_s)
    meta = client.metadata
    log_ok(
        "Server connected | %s | workers=%s | server_defaults=s1:%s/s2:%s | stage2=%s",
        cfg.server_url,
        meta.get("num_workers", "?"),
        meta.get("stage1_num_steps", 10),
        meta.get("num_steps", 5),
        meta.get("stage2_exp_name") or "none",
    )
    s2_steps_disp = (
        str(cfg.stage2_num_steps)
        if cfg.stage2_num_steps is not None
        else f"{meta.get('num_steps', 5)}(server)"
    )
    log_ok(
        "PARAMS  | Stage1 VLA ([s]): denoise=%d, exec=%d | Stage2 RL ([n]/[b]): denoise=%s, exec=%d",
        cfg.stage1_num_steps,
        cfg.stage1_exec_horizon,
        s2_steps_disp,
        cfg.exec_horizon,
    )
    hw = PiperRobotHardware(
        cfg.to_dict(),
        arm_cls=arm_cls,
        camera_cls=camera_cls,
        execute=(not args.dry_run),
        enable_teacher=args.enable_teacher,
        auto_align_teacher=args.auto_align_teacher,
        align_teacher_gripper=args.align_teacher_gripper,
    )
    writer = AsyncEpisodeWriter(
        cfg.output_dir,
        prompt=cfg.prompt,
        fps=int(cfg.camera.get("fps", 30)),
        encoding=cfg.video_encoding,
    )

    web_bridge = None
    web_server = None
    if not args.no_web and cfg.web_ui.get("enabled", True):
        web_bridge = WebStateBridge(
            hw=hw,
            server_meta=client.metadata,
            enable_teacher=args.enable_teacher,
            execute=(not args.dry_run),
            auto_align_teacher=args.auto_align_teacher,
            cfg=cfg.to_dict(),
        )
        setup_logging(args.log_level, extra_handlers=[web_bridge.log_handler])
        bind_host = str(cfg.web_ui.get("host", "0.0.0.0"))
        web_server = RLTWebServer(
            web_bridge,
            host=bind_host,
            port=int(cfg.web_ui.get("port", 8080)),
        )
        web_server.start()
        log_ok("Web UI ready | http://%s:%d", local_address(bind_host), web_server.port)

    collector = RolloutCollector(
        hw=hw,
        client=client,
        writer=writer,
        prompt=cfg.prompt,
        stage1_num_steps=cfg.stage1_num_steps,
        stage1_exec_horizon=cfg.stage1_exec_horizon,
        stage2_num_steps=cfg.stage2_num_steps,
        exec_horizon=cfg.exec_horizon,
        max_step_deg=cfg.max_step_deg,
        enable_teacher=args.enable_teacher,
        auto_align_teacher=args.auto_align_teacher,
        web_bridge=web_bridge,
    )
    try:
        collector.run()
    finally:
        if web_server is not None:
            web_server.close()
        writer.close()
        hw.close(park_on_exit=False)
        client.close()


if __name__ == "__main__":
    main()
