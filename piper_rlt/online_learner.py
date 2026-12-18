"""Background single-GPU online Stage 2 RL learner with safety-gated WebSocket hot-reload.

Watches a local or remote SSH episodes directory, extracts frozen Stage 1 features
for each newly completed episode, performs calibrated UTD online RLT-AC gradient
updates with a recent-fraction curriculum, validates physical smoothness and policy
shift bounds, and pushes atomic ``reload_stage2`` updates to the live inference server.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch

from piper_rlt import __version__
from piper_deploy.common.logging_utils import log_ok, setup_logging
from piper_deploy.common.normalizer import ActionNormalizer
from piper_rlt.config import OnlineLearnerConfig
from piper_deploy.models.stage1 import load_stage1_vla
from piper_deploy.models.stage2_checkpoint import load_stage2_checkpoint, save_stage2_checkpoint
from piper_rlt.dataset import flatten_episodes, gather_batch
from piper_rlt.evaluation import evaluate_pool
from piper_rlt.extract import extract_single_episode
from piper_rlt.rlt_ac import RLTACUpdater
from piper_deploy.transport.ws_client import PiperWSClient


def check_safety_gate(
    metrics: dict[str, float],
    *,
    shift_j_mae: float,
    max_step_deg: float = 4.5,
    max_shift_deg: float = 3.0,
) -> tuple[bool, str]:
    """Validate candidate online policy against physical smoothness and shift gates.

    Args:
        metrics: Evaluation metrics dictionary containing ``step_max_deg``.
        shift_j_mae: Mean joint output shift (degrees) relative to previous round.
        max_step_deg: Hard upper bound on per-step joint delta (degrees).
        max_shift_deg: Hard upper bound on round-to-round policy shift (degrees).

    Returns:
        Tuple ``(passed, reason)``.
    """
    step_max = float(metrics.get("step_max_deg", 999.0))
    if not np.isfinite(step_max) or not np.isfinite(shift_j_mae):
        return False, "non-finite metrics"
    if step_max > float(max_step_deg):
        return False, f"step_max_deg={step_max:.2f}° > {max_step_deg:.2f}°"
    if shift_j_mae > float(max_shift_deg):
        return False, f"shift_j_mae={shift_j_mae:.2f}° > {max_shift_deg:.2f}°"
    return True, "ok"


def _concat_batches(batch_a: dict[str, Any], batch_b: dict[str, Any]) -> dict[str, Any]:
    """Concatenate two replay minibatches (including nested observation dicts) along dim 0."""
    return {
        k: (
            {ok: torch.cat([batch_a[k][ok], batch_b[k][ok]], dim=0) for ok in batch_a[k]}
            if isinstance(batch_a[k], dict)
            else torch.cat([batch_a[k], batch_b[k]], dim=0)
        )
        for k in batch_a
    }


class OnlineStage2Learner:
    """Persistent online RL background daemon coordinating extraction, updates, and hot-reload."""

    def __init__(self, cfg: OnlineLearnerConfig) -> None:
        """Load base replay pool, Stage 2 weights, and frozen Stage 1 feature extractor.

        Args:
            cfg: :class:`OnlineLearnerConfig` instance.
        """
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
        self.cfg = cfg
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.work_dir = Path(cfg.work_dir)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.ext_dir = self.work_dir / "extracted_episodes"
        self.raw_dir = self.work_dir / "raw_downloads"
        for d in (self.work_dir, self.ckpt_dir, self.ext_dir, self.raw_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.latest_ckpt = self.work_dir / "stage2_online_latest.pt"
        self.state_file = self.work_dir / "online_state.json"

        base = torch.load(cfg.base_features_path, map_location="cpu", weights_only=False)
        self.base_episodes: list[dict[str, Any]] = list(base["episodes"])
        self.online_episodes: list[dict[str, Any]] = []
        self.ingested_ids: set[int] = {int(e["episode_index"]) for e in self.base_episodes}
        for ep_pt in sorted(self.ext_dir.glob("ep_*.pt")):
            ep_d = torch.load(ep_pt, map_location="cpu", weights_only=False)
            idx = int(ep_d["episode_index"])
            if idx not in self.ingested_ids:
                self.online_episodes.append(ep_d)
                self.ingested_ids.add(idx)

        fallback_norm = ActionNormalizer.from_legacy_norm_stats(cfg.norm_stats_path)
        init_path = self.latest_ckpt if self.latest_ckpt.is_file() else Path(cfg.init_stage2_checkpoint)
        self.policy, self.normalizer, init_meta = load_stage2_checkpoint(
            init_path,
            fallback_normalizer=fallback_norm,
            exec_horizon=cfg.exec_horizon,
            expected_num_steps=cfg.num_steps,
            expected_stage1_checkpoint=cfg.stage1_checkpoint,
            device=str(self.device),
        )
        self.arch = str(init_meta.get("arch", "rlt_mlp"))
        self.policy.train()
        self.updater = RLTACUpdater(
            self.policy,
            lr=cfg.lr,
            gamma=cfg.gamma,
            tau=cfg.tau,
            q_weight=cfg.q_weight,
            bc_weight=cfg.bc_weight,
            ref_dropout=cfg.ref_dropout,
            exec_horizon=cfg.exec_horizon,
            clamp_target_q=True,
            mask_fail_ai_bc=False,
        )

        from rlinf.models.embodiment.openpi.modules.model import preprocess_observation

        self.preprocess_observation = preprocess_observation
        self.stage1_model = load_stage1_vla(
            cfg.stage1_checkpoint,
            cfg.norm_stats_path,
            config_name=cfg.config_name,
            num_steps=cfg.num_steps,
            device=str(self.device),
            use_compile=False,
        )
        self.rounds = 0
        self.total_critic_steps = 0
        if self.state_file.is_file():
            try:
                prev_st = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.rounds = int(prev_st.get("online_rounds", 0))
                self.total_critic_steps = int(prev_st.get("total_critic_steps", 0))
            except Exception:
                pass
        self._rebuild_pools()
        self._write_state("watching")
        log_ok(
            "ONLINE_LEARNER_READY | gpu=%d | episodes=%d (base=%d online=%d) | rounds=%d steps=%d",
            cfg.gpu,
            len(self.ingested_ids),
            len(self.base_episodes),
            len(self.online_episodes),
            self.rounds,
            self.total_critic_steps,
        )

    def _write_state(self, status: str) -> None:
        """Atomically persist runtime status counters into ``online_state.json``."""
        total_trans = int(self.base_pool["curr_idx"].numel()) + (
            int(self.online_pool["curr_idx"].numel()) if self.online_pool is not None else 0
        )
        payload = {
            "status": status,
            "pid": os.getpid(),
            "phys_gpu": str(self.cfg.gpu),
            "total_episodes": len(self.ingested_ids),
            "base_episodes": len(self.base_episodes),
            "online_episodes": len(self.online_episodes),
            "total_transitions": total_trans,
            "total_critic_steps": self.total_critic_steps,
            "online_rounds": self.rounds,
            "latest_infer_ckpt": str(self.latest_ckpt),
            "server_url": self.cfg.server_ws_url,
            "updated_at_unix": time.time(),
        }
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_file)

    def _rebuild_pools(self) -> None:
        """Flatten base and online episode lists onto GPU memory."""
        self.base_pool, _ = flatten_episodes(self.base_episodes, self.normalizer, self.device)
        self.online_pool = (
            flatten_episodes(self.online_episodes, self.normalizer, self.device)[0]
            if self.online_episodes
            else None
        )

    def _sample_mixed_batch(self, n_old: int, n_recent: int) -> dict[str, Any]:
        """Draw a replay batch mixing historical base transitions and recent online episodes."""
        n_base = int(self.base_pool["curr_idx"].numel())
        b_old = gather_batch(self.base_pool, torch.randint(0, n_base, (n_old,), device=self.device))
        if n_recent > 0 and self.online_pool is not None:
            n_onl = int(self.online_pool["curr_idx"].numel())
            b_new = gather_batch(self.online_pool, torch.randint(0, n_onl, (n_recent,), device=self.device))
            return _concat_batches(b_old, b_new)
        return b_old

    def _discover_new_episodes(self) -> list[Path]:
        """Locate newly finalized episode directories from local disk or remote SSH host."""
        src = self.cfg.episodes_source
        is_remote = ":" in src and not Path(src).drive
        if not is_remote:
            ep_root = Path(src) / "episodes"
            if not ep_root.is_dir():
                return []
            found = []
            for p in sorted(ep_root.glob("episode_*")):
                if p.is_dir() and (p / "meta.json").is_file():
                    idx = int(json.loads((p / "meta.json").read_text(encoding="utf-8"))["episode_index"])
                    if idx not in self.ingested_ids:
                        found.append(p)
            return found

        host, remote_root = src.split(":", 1)
        ssh_opts = [
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=accept-new",
        ]
        if self.cfg.ssh_identity_file:
            ssh_opts += ["-i", self.cfg.ssh_identity_file]
        ssh_base = ["ssh", "-n", *ssh_opts]
        scp_base = ["scp", "-rq", *ssh_opts]
        out = subprocess.check_output(
            ssh_base + [host, f"test -f {remote_root}/episodes.jsonl && cat {remote_root}/episodes.jsonl || true"],
            text=True,
        )
        pulled: list[Path] = []
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = int(row["episode_index"])
            if idx in self.ingested_ids:
                continue
            name = str(row.get("dir_name") or f"episode_{idx:06d}_{row.get('episode_id', '')}")
            local_dst = self.raw_dir / name
            if not (local_dst / "meta.json").is_file():
                tmp_dst = self.raw_dir / f".{name}.tmp.{os.getpid()}"
                if tmp_dst.exists():
                    import shutil
                    shutil.rmtree(tmp_dst, ignore_errors=True)
                subprocess.check_call(scp_base + [f"{host}:{remote_root}/episodes/{name}", str(tmp_dst)])
                if local_dst.exists():
                    import shutil
                    shutil.rmtree(local_dst, ignore_errors=True)
                os.replace(tmp_dst, local_dst)
            if (local_dst / "meta.json").is_file():
                pulled.append(local_dst)
        return pulled

    def run_one_round(self, new_dirs: list[Path]) -> None:
        """Ingest new episodes, run calibrated online RL updates, gate, and hot-reload server.

        Args:
            new_dirs: List of newly finalized local episode directories to ingest.
        """
        t_ext = time.monotonic()
        added_trans = 0
        for ep_dir in new_dirs:
            ep_d = extract_single_episode(
                self.stage1_model,
                self.preprocess_observation,
                ep_dir,
                stride=self.cfg.stride,
                exec_horizon=self.cfg.exec_horizon,
                num_steps=self.cfg.num_steps,
                batch_size=16,
            )
            ep_dst = self.ext_dir / f"ep_{ep_d['episode_index']:06d}.pt"
            ep_tmp = ep_dst.with_suffix(".pt.tmp")
            torch.save(ep_d, ep_tmp)
            os.replace(ep_tmp, ep_dst)
            self.online_episodes.append(ep_d)
            self.ingested_ids.add(int(ep_d["episode_index"]))
            added_trans += int(ep_d["curr_pos"].numel())
        extract_s = time.monotonic() - t_ext
        self._rebuild_pools()

        # Snapshot predictions before update to measure round shift
        eval_pool = self.online_pool if self.online_pool is not None else self.base_pool
        probe_idx = torch.arange(min(512, int(eval_pool["curr_idx"].numel())), device=self.device)
        probe_batch = gather_batch(eval_pool, probe_idx)
        with torch.no_grad():
            pre_pi = self.normalizer.norm_to_delta_torch(
                self.policy.sac_forward(probe_batch["curr_obs"], deterministic=True)[0].reshape(
                    -1, self.cfg.exec_horizon, 7
                )
            )

        c_steps = int(
            np.clip(round(added_trans * self.cfg.utd_ratio), self.cfg.min_critic_steps, self.cfg.max_critic_steps)
        )
        r_frac = min(self.cfg.recent_frac_end, self.cfg.recent_frac_start + 0.02 * len(self.online_episodes))
        n_onl = int(self.online_pool["curr_idx"].numel()) if self.online_pool is not None else 0
        n_recent = int(round(self.cfg.batch_size * r_frac)) if n_onl > 0 else 0
        n_old = self.cfg.batch_size - n_recent

        t_tr = time.monotonic()
        for step in range(1, c_steps + 1):
            batch = self._sample_mixed_batch(n_old, n_recent)
            self.updater.update_critic(batch)
            self.updater.update_targets()
            if step % 4 == 0:
                self.updater.update_actor(batch)
        train_s = time.monotonic() - t_tr

        with torch.no_grad():
            post_pi = self.normalizer.norm_to_delta_torch(
                self.policy.sac_forward(probe_batch["curr_obs"], deterministic=True)[0].reshape(
                    -1, self.cfg.exec_horizon, 7
                )
            )
            shift_j = float(torch.abs(post_pi[..., :6] - pre_pi[..., :6]).mean().item())

        metrics = evaluate_pool(
            self.policy,
            self.updater.target_critic,
            eval_pool,
            self.normalizer,
            exec_horizon=self.cfg.exec_horizon,
            gamma=self.cfg.gamma,
            clamp_target_q=True,
        )
        ok_gate, reason = check_safety_gate(
            metrics,
            shift_j_mae=shift_j,
            max_step_deg=self.cfg.gate_max_step_deg,
            max_shift_deg=self.cfg.gate_max_shift_deg,
        )
        self.rounds += 1
        self.total_critic_steps += c_steps
        if not ok_gate:
            self._write_state("watching")
            logging.warning("GATE_BLOCKED round=%d (%s); skipping hot-reload.", self.rounds, reason)
            return

        save_stage2_checkpoint(
            self.latest_ckpt,
            policy=self.policy,
            normalizer=self.normalizer,
            exp_name=f"online_ep{len(self.ingested_ids)}",
            arch=self.arch,
            step=self.total_critic_steps,
            exec_horizon=self.cfg.exec_horizon,
            num_steps=self.cfg.num_steps,
            stage1_checkpoint=self.cfg.stage1_checkpoint,
            args_meta={"fixed_std": self.cfg.fixed_std},
        )
        self._write_state("watching")

        ws = PiperWSClient(self.cfg.server_ws_url, recv_timeout=30.0)
        try:
            r_resp = ws.reload_stage2(str(self.latest_ckpt))
        finally:
            ws.close()
        log_ok(
            "PUSH_OK | round=%d eps=%d (+%d trans) | extract=%.1fs train=%.2fs reload=%.1fms (v=%s) | Q=%.3f/%.3f stepMax=%.2f° shiftJ=%.2f°",
            self.rounds,
            len(self.ingested_ids),
            added_trans,
            extract_s,
            train_s,
            float(r_resp.get("total_ms", 0.0)),
            r_resp.get("stage2_version"),
            metrics["q_succ"],
            metrics["q_fail"],
            metrics["step_max_deg"],
            shift_j,
        )

    def run_forever(self) -> None:
        """Continuously poll for newly recorded episodes and run online RL rounds."""
        while True:
            try:
                new_dirs = self._discover_new_episodes()
                if new_dirs:
                    self.run_one_round(new_dirs)
            except Exception:
                logging.exception("Online learner poll cycle failed; retrying after sleep.")
            time.sleep(self.cfg.poll_interval_s)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint (``pirlt-online``) for the online Stage 2 RL daemon.

    Args:
        argv: Optional explicit CLI argument list.
    """
    p = argparse.ArgumentParser(description="Background single-GPU online Stage 2 RL learner.")
    p.add_argument("--config", required=True, help="Path to online_learner YAML/JSON config.")
    p.add_argument("--log-level", default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"pirlt-online {__version__}")
    args = p.parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        p.error(str(exc))
    cfg = OnlineLearnerConfig.from_file(args.config)
    OnlineStage2Learner(cfg).run_forever()


if __name__ == "__main__":
    main()
