"""Physical-unit evaluation diagnostics for Stage 2 RLT Actor-Critic replay pools."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from piper_deploy.common.normalizer import ActionNormalizer
from piper_rlt.dataset import gather_batch
from piper_rlt.rlt_ac import compute_bc_loss


def _mean_direction_cosine(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute mean cosine similarity across non-trivial joint displacement vectors."""
    norm_p = np.linalg.norm(pred, axis=-1)
    norm_t = np.linalg.norm(target, axis=-1)
    valid = (norm_p > 1e-4) & (norm_t > 1e-4)
    if not valid.any():
        return 0.0
    return float(np.mean((pred[valid] * target[valid]).sum(axis=-1) / (norm_p[valid] * norm_t[valid])))


@torch.no_grad()
def evaluate_pool(
    policy: Any,
    target_critic: Any,
    pool: dict[str, torch.Tensor],
    normalizer: ActionNormalizer,
    *,
    exec_horizon: int,
    gamma: float,
    clamp_target_q: bool = True,
) -> dict[str, float]:
    """Evaluate critic calibration, physical human/AI joint & gripper MAE, and smoothness.

    Args:
        policy: Active Stage 2 policy module.
        target_critic: Polyak target critic module.
        pool: Evaluation replay pool on GPU/CPU.
        normalizer: Active :class:`ActionNormalizer`.
        exec_horizon: Macro-step action chunk length.
        gamma: Macro-step discount factor.
        clamp_target_q: Whether to clamp bootstrapped TD targets to ``[0, 1]``.

    Returns:
        Dictionary of scalar validation metrics (``critic_loss``, ``bc_loss``,
        ``q_succ``, ``q_fail``, ``q_gap``, ``q_pi_minus_data``, ``hum_j_mae``,
        ``hum_grip_mae``, ``hum_dir_cos``, ``ai_j_mae``, ``ai_grip_mae``,
        ``ai_dir_cos``, ``step_p99_deg``, ``step_max_deg``).
    """
    was_training = bool(policy.training)
    policy.eval()
    n_total = int(pool["curr_idx"].numel())
    c_mse_all, bc_all = [], []
    q_data_all, q_pi_all, succ_all = [], [], []
    pi_deltas, gt_deltas, iv_masks = [], [], []

    for start in range(0, n_total, 512):
        idx = torch.arange(start, min(start + 512, n_total), device=pool["curr_idx"].device)
        batch = gather_batch(pool, idx)
        curr_obs, next_obs = batch["curr_obs"], batch["next_obs"]
        pi, _, _ = policy.sac_forward(curr_obs, deterministic=True)
        next_pi, _, _ = policy.sac_forward(next_obs, deterministic=True)
        next_q = target_critic.sac_q_forward(next_obs, next_pi).min(dim=-1, keepdim=True).values
        bootstrap = next_q.masked_fill(batch["dones"].reshape(-1, 1), 0.0)
        target_q = batch["rewards"].reshape(-1, 1) + gamma * bootstrap
        if clamp_target_q:
            target_q = target_q.clamp(0.0, 1.0)
        q_data = policy.sac_q_forward(curr_obs, batch["actions"])
        q_pi = policy.sac_q_forward(curr_obs, pi)[..., 0:1]

        c_mse_all.append(float(F.mse_loss(q_data, target_q.expand_as(q_data)).item()))
        bc_all.append(
            float(
                compute_bc_loss(
                    pi,
                    batch["actions"],
                    curr_obs["ref_chunk"],
                    batch["intervene_flags"],
                    batch["ep_success"],
                    exec_horizon,
                    7,
                ).item()
            )
        )
        q_data_all.append(q_data.mean(dim=-1).cpu())
        q_pi_all.append(q_pi.squeeze(-1).cpu())
        succ_all.append(batch["ep_success"].cpu())
        pi_deltas.append(normalizer.norm_to_delta_torch(pi.reshape(-1, exec_horizon, 7)).cpu())
        gt_deltas.append(batch["raw_act_delta"].cpu())
        iv_masks.append(batch["intervene_flags"].any(dim=-1).cpu())

    pi_d = torch.cat(pi_deltas, dim=0).numpy()
    gt_d = torch.cat(gt_deltas, dim=0).numpy()
    iv_m = torch.cat(iv_masks, dim=0).numpy()
    qd = torch.cat(q_data_all, dim=0).numpy()
    qp = torch.cat(q_pi_all, dim=0).numpy()
    sm = torch.cat(succ_all, dim=0).numpy()

    steps_j = np.abs(np.diff(pi_d[..., :6], axis=1)).max(axis=-1).reshape(-1)
    q_s = float(qd[sm].mean()) if sm.any() else 0.0
    q_f = float(qd[~sm].mean()) if (~sm).any() else 0.0
    hum_ok = iv_m.any()
    ai_ok = (~iv_m).any()

    if was_training:
        policy.train()
    return {
        "critic_loss": float(np.mean(c_mse_all)),
        "bc_loss": float(np.mean(bc_all)),
        "q_succ": q_s,
        "q_fail": q_f,
        "q_gap": q_s - q_f,
        "q_pi_minus_data": float((qp - qd).mean()),
        "hum_j_mae": float(np.abs(pi_d[iv_m, :6] - gt_d[iv_m, :6]).mean()) if hum_ok else 0.0,
        "hum_grip_mae": float(np.abs(pi_d[iv_m, 6] - gt_d[iv_m, 6]).mean()) if hum_ok else 0.0,
        "hum_dir_cos": _mean_direction_cosine(pi_d[iv_m, :6], gt_d[iv_m, :6]) if hum_ok else 0.0,
        "ai_j_mae": float(np.abs(pi_d[~iv_m, :6] - gt_d[~iv_m, :6]).mean()) if ai_ok else 0.0,
        "ai_grip_mae": float(np.abs(pi_d[~iv_m, 6] - gt_d[~iv_m, 6]).mean()) if ai_ok else 0.0,
        "ai_dir_cos": _mean_direction_cosine(pi_d[~iv_m, :6], gt_d[~iv_m, :6]) if ai_ok else 0.0,
        "step_p99_deg": float(np.percentile(steps_j, 99)),
        "step_max_deg": float(steps_j.max()),
    }
