"""Reusable RLT Actor-Critic update primitives shared by offline and online trainers."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_bc_loss(
    pi: torch.Tensor,
    actions: torch.Tensor,
    ref_chunk: torch.Tensor,
    intervene_flags: torch.Tensor,
    ep_success: torch.Tensor,
    exec_horizon: int,
    action_dim: int = 7,
    *,
    mask_fail_ai_bc: bool = False,
) -> torch.Tensor:
    """Compute HG-DAgger behavior-cloning regularization loss.

    Supervises human-intervention steps toward executed human actions and
    non-intervention steps toward the Stage 1 reference chunk to prevent
    catastrophic drift away from the pretrained VLA.

    Args:
        pi: Predicted normalized actions ``[B, exec_horizon * action_dim]``.
        actions: Executed normalized actions ``[B, exec_horizon, action_dim]``.
        ref_chunk: Stage 1 reference actions ``[B, exec_horizon, action_dim]``.
        intervene_flags: Boolean intervention mask ``[B, exec_horizon, action_dim]``.
        ep_success: Episode-level success mask ``[B]``.
        exec_horizon: Macro-step action chunk length.
        action_dim: Per-step action dimension (default ``7``).
        mask_fail_ai_bc: If ``True``, ignore non-intervention AI steps in failed episodes.

    Returns:
        Scalar mean-squared BC loss tensor.
    """
    pi_c = pi.reshape(-1, exec_horizon, action_dim)
    act_c = actions.reshape(-1, exec_horizon, action_dim)
    ref_c = ref_chunk.reshape(-1, exec_horizon, action_dim)
    human_mask = intervene_flags.reshape(-1, exec_horizon, action_dim).any(dim=-1)
    bc_target = torch.where(human_mask[..., None], act_c, ref_c)
    bc_err = torch.mean(torch.square(pi_c - bc_target), dim=-1)
    if mask_fail_ai_bc:
        weights = (ep_success[:, None] | human_mask).to(bc_err.dtype)
        return (bc_err * weights).sum() / weights.sum().clamp(min=1.0)
    return bc_err.mean()


class RLTACUpdater:
    """Encapsulates twin-Q critic, Polyak target, and BC-regularized actor gradient steps.

    Intentionally keeps sampling, warmup schedules, evaluation cadence, and online
    safety gates in the caller so offline and online training loops stay explicit
    while sharing one canonical RLT-AC update implementation.
    """

    def __init__(
        self,
        policy: nn.Module,
        *,
        lr: float,
        gamma: float,
        tau: float,
        q_weight: float,
        bc_weight: float,
        ref_dropout: float,
        exec_horizon: int,
        action_dim: int = 7,
        weight_decay: float = 1e-4,
        grad_clip_norm: float = 1.0,
        clamp_target_q: bool = True,
        mask_fail_ai_bc: bool = False,
    ) -> None:
        """Initialize target critic copy and separate AdamW optimizers for critic and actor.

        Args:
            policy: Stage 2 Actor-Critic module exposing ``q_head``, ``sac_forward``,
                and ``sac_q_forward``.
            lr: AdamW learning rate for both critic and actor parameter groups.
            gamma: Macro-step discount factor.
            tau: Polyak averaging coefficient for target critic updates.
            q_weight: Actor Q-maximization coefficient.
            bc_weight: Actor behavior-cloning regularization coefficient.
            ref_dropout: Probability of zeroing ``ref_chunk`` during actor forward pass.
            exec_horizon: Macro-step action chunk length.
            action_dim: Per-step action dimension (default ``7``).
            weight_decay: AdamW weight decay.
            grad_clip_norm: Global gradient norm clip for critic and actor updates.
            clamp_target_q: Clamp bootstrapped TD targets into ``[0, 1]``.
            mask_fail_ai_bc: Mask non-intervention AI steps in failed episodes from BC loss.
        """
        self.policy = policy
        self.target_critic = copy.deepcopy(policy).eval()
        for param in self.target_critic.parameters():
            param.requires_grad_(False)

        self.gamma = float(gamma)
        self.tau = float(tau)
        self.q_weight = float(q_weight)
        self.bc_weight = float(bc_weight)
        self.ref_dropout = float(ref_dropout)
        self.exec_horizon = int(exec_horizon)
        self.action_dim = int(action_dim)
        self.grad_clip_norm = float(grad_clip_norm)
        self.clamp_target_q = bool(clamp_target_q)
        self.mask_fail_ai_bc = bool(mask_fail_ai_bc)

        self.critic_params = list(policy.q_head.parameters())  # type: ignore[union-attr]
        critic_ids = {id(p) for p in self.critic_params}
        self.actor_params = [p for p in policy.parameters() if id(p) not in critic_ids]
        self.opt_critic = torch.optim.AdamW(self.critic_params, lr=float(lr), weight_decay=float(weight_decay))
        self.opt_actor = torch.optim.AdamW(self.actor_params, lr=float(lr), weight_decay=float(weight_decay))

    def update_critic(self, batch: dict[str, Any]) -> float:
        """Perform one clipped twin-Q TD backup step on ``batch``.

        Args:
            batch: Minibatch dict returned by :func:`piper_rlt.training.dataset.gather_batch`.

        Returns:
            Scalar critic MSE loss value.
        """
        curr_obs, next_obs = batch["curr_obs"], batch["next_obs"]
        with torch.no_grad():
            next_pi, _, _ = self.policy.sac_forward(next_obs, deterministic=False)  # type: ignore[operator]
            next_q = self.target_critic.sac_q_forward(next_obs, next_pi).min(dim=-1, keepdim=True).values  # type: ignore[operator]
            bootstrap = next_q.masked_fill(batch["dones"].reshape(-1, 1), 0.0)
            target_q = batch["rewards"].reshape(-1, 1) + self.gamma * bootstrap
            if self.clamp_target_q:
                target_q = target_q.clamp(0.0, 1.0)

        q_pred = self.policy.sac_q_forward(curr_obs, batch["actions"])  # type: ignore[operator]
        critic_loss = F.mse_loss(q_pred, target_q.expand_as(q_pred))
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_params, self.grad_clip_norm)
        self.opt_critic.step()
        return float(critic_loss.item())

    def update_targets(self) -> None:
        """Apply one Polyak averaging update from ``policy.q_head`` to ``target_critic.q_head``."""
        with torch.no_grad():
            for p_src, p_tgt in zip(
                self.policy.q_head.parameters(),  # type: ignore[union-attr]
                self.target_critic.q_head.parameters(),  # type: ignore[union-attr]
            ):
                p_tgt.data.mul_(1.0 - self.tau).add_(p_src.data, alpha=self.tau)

    def update_actor(self, batch: dict[str, Any]) -> tuple[float, float]:
        """Perform one Q-guided + HG-DAgger BC actor update step on ``batch``.

        Args:
            batch: Minibatch dict returned by :func:`piper_rlt.training.dataset.gather_batch`.

        Returns:
            Tuple ``(actor_loss, bc_loss)`` as Python floats.
        """
        curr_obs = batch["curr_obs"]
        pi, _, _ = self.policy.sac_forward(  # type: ignore[operator]
            curr_obs,
            apply_reference_dropout=(self.ref_dropout > 0.0),
            reference_dropout_prob=self.ref_dropout,
            deterministic=False,
        )
        q1_pi = self.policy.sac_q_forward(curr_obs, pi, detach_encoder=True)[..., 0:1]  # type: ignore[operator]
        bc_loss = compute_bc_loss(
            pi,
            batch["actions"],
            curr_obs["ref_chunk"],
            batch["intervene_flags"],
            batch["ep_success"],
            self.exec_horizon,
            self.action_dim,
            mask_fail_ai_bc=self.mask_fail_ai_bc,
        )
        actor_loss = -self.q_weight * q1_pi.mean() + self.bc_weight * bc_loss
        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, self.grad_clip_norm)
        self.opt_actor.step()
        return float(actor_loss.item()), float(bc_loss.item())
