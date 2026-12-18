"""Controlled offline Stage 2 RLT Actor-Critic trainer with physical-unit diagnostics."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from piper_rlt import __version__
from piper_deploy.common.logging_utils import log_ok, setup_logging
from piper_deploy.common.normalizer import ActionNormalizer
from piper_rlt.config import Stage2TrainConfig
from piper_deploy.models.stage2 import build_stage2_policy
from piper_deploy.models.stage2_checkpoint import save_stage2_checkpoint
from piper_rlt.dataset import flatten_episodes, gather_batch, split_episodes_stratified
from piper_rlt.evaluation import evaluate_pool
from piper_rlt.rlt_ac import RLTACUpdater

logger = logging.getLogger("piper_rlt.train")


def train_offline_stage2(cfg: Stage2TrainConfig) -> Path:
    """Run controlled Stage 2 RLT-AC offline training and save checkpoint + JSON summary.

    Args:
        cfg: :class:`Stage2TrainConfig` hyperparameters and paths.

    Returns:
        Path to saved ``stage2_final.pt`` checkpoint.
    """
    if cfg.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() and cfg.gpu >= 0 else "cpu")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = torch.load(cfg.features_file, map_location="cpu", weights_only=False)
    meta = data["meta"]
    episodes = data["episodes"]
    exec_horizon = int(meta["exec_horizon"])
    norm_path = Path(meta["norm_stats"])

    train_eps, val_eps = split_episodes_stratified(episodes, cfg.val_ratio, cfg.seed)
    normalizer = (
        ActionNormalizer.from_legacy_norm_stats(norm_path)
        if cfg.norm_mode == "legacy_50step"
        else ActionNormalizer.fit_tight_10step(norm_path, train_eps)
    )
    train_pool, tr_clip = flatten_episodes(train_eps, normalizer, device)
    val_pool, va_clip = flatten_episodes(val_eps, normalizer, device) if val_eps else (None, {})

    policy = build_stage2_policy(cfg.arch, exec_horizon=exec_horizon, fixed_std=cfg.fixed_std).to(device)
    updater = RLTACUpdater(
        policy,
        lr=cfg.lr,
        gamma=cfg.gamma,
        tau=cfg.tau,
        q_weight=cfg.q_weight,
        bc_weight=cfg.bc_weight,
        ref_dropout=cfg.ref_dropout,
        exec_horizon=exec_horizon,
        clamp_target_q=cfg.clamp_target_q,
        mask_fail_ai_bc=cfg.mask_fail_ai_bc,
    )

    n_train = int(train_pool["curr_idx"].numel())
    history: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for step in range(1, cfg.critic_steps + 1):
        idx = torch.randint(0, n_train, (cfg.batch_size,), device=device)
        batch = gather_batch(train_pool, idx)
        updater.update_critic(batch)
        updater.update_targets()
        if step > cfg.critic_warmup_steps and (step % cfg.critic_actor_ratio == 0):
            updater.update_actor(batch)

        if step % cfg.eval_interval == 0 or step == cfg.critic_steps:
            history.append(
                {
                    "step": step,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "train": evaluate_pool(
                        policy,
                        updater.target_critic,
                        train_pool,
                        normalizer,
                        exec_horizon=exec_horizon,
                        gamma=cfg.gamma,
                        clamp_target_q=cfg.clamp_target_q,
                    ),
                    "val": (
                        evaluate_pool(
                            policy,
                            updater.target_critic,
                            val_pool,
                            normalizer,
                            exec_horizon=exec_horizon,
                            gamma=cfg.gamma,
                            clamp_target_q=cfg.clamp_target_q,
                        )
                        if val_pool is not None
                        else None
                    ),
                }
            )

    final_ckpt = save_stage2_checkpoint(
        out_dir / "stage2_final.pt",
        policy=policy,
        normalizer=normalizer,
        exp_name=cfg.exp_name,
        arch=cfg.arch,
        step=cfg.critic_steps,
        exec_horizon=exec_horizon,
        num_steps=int(meta["num_steps"]),
        stage1_checkpoint=str(meta["stage1_checkpoint"]),
        args_meta=cfg.to_dict(),
    )
    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "exp_name": cfg.exp_name,
                "arch": cfg.arch,
                "norm_mode": cfg.norm_mode,
                "normalizer": normalizer.to_dict(),
                "clip_train": tr_clip,
                "clip_val": va_clip,
                "train_episodes": [int(e["episode_index"]) for e in train_eps],
                "val_episodes": [int(e["episode_index"]) for e in val_eps],
                "history": history,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return final_ckpt


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``pirlt-train``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    p = argparse.ArgumentParser(description="Offline Stage 2 RLT Actor-Critic trainer.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML/JSON Stage2TrainConfig file.")
    p.add_argument("--features-file", type=str, default=None, help="Lossless raw feature bundle .pt path.")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for checkpoint and summary.")
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=None)
    p.add_argument("--norm-mode", choices=["legacy_50step", "tight_10step"], default=None)
    p.add_argument("--arch", choices=["rlt_mlp", "residual_ln"], default=None)
    p.add_argument("--mask-fail-ai-bc", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--critic-steps", type=int, default=None)
    p.add_argument("--critic-warmup-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--q-weight", type=float, default=None)
    p.add_argument("--bc-weight", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--clamp-target-q", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--log-level", default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"pirlt-train {__version__}")
    return p


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint (``pirlt-train``) for Stage 2 offline training.

    Args:
        argv: Optional explicit CLI argument list.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        parser.error(str(exc))
    cfg = Stage2TrainConfig.from_file(args.config) if args.config else Stage2TrainConfig()
    for field_name, val in vars(args).items():
        if field_name not in ("config", "log_level") and val is not None:
            setattr(cfg, field_name, val)
    if not cfg.features_file:
        parser.error("--features-file is required (or specify features_file in --config).")
    logger.info(
        "Starting Stage 2 offline training | exp=%s | arch=%s | norm=%s | steps=%d",
        cfg.exp_name,
        cfg.arch,
        cfg.norm_mode,
        cfg.critic_steps,
    )
    ckpt = train_offline_stage2(cfg)
    log_ok("Stage 2 offline training complete -> %s", ckpt)
    print(json.dumps({"checkpoint": str(ckpt), "exp_name": cfg.exp_name}))


if __name__ == "__main__":
    main()
