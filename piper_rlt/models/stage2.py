"""Single canonical Stage 2 Actor-Critic factory and residual LayerNorm ablation model."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class _SingleBalancedQ(nn.Module):
    """Single Q-head with separate LayerNorm branch encoders for z_rl, proprio, and action."""

    def __init__(self, z_dim: int, proprio_dim: int, flat_action_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.z_enc = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.p_enc = nn.Sequential(nn.LayerNorm(proprio_dim), nn.Linear(proprio_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.a_enc = nn.Sequential(nn.Linear(flat_action_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(256 + 64 + 128, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z: torch.Tensor, proprio: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Compute scalar Q-value prediction ``[B, 1]``."""
        return self.head(torch.cat([self.z_enc(z), self.p_enc(proprio), self.a_enc(actions)], dim=-1))


class _BalancedTwinQ(nn.Module):
    """Twin-Q ensemble returning concatenated ``[B, 2]`` value predictions."""

    def __init__(self, z_dim: int, proprio_dim: int, flat_action_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.qs = nn.ModuleList(
            [_SingleBalancedQ(z_dim, proprio_dim, flat_action_dim, hidden) for _ in range(2)]
        )

    def forward(self, z: torch.Tensor, proprio: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Evaluate both Q-heads and concatenate along the last dimension."""
        return torch.cat([q(z, proprio, actions) for q in self.qs], dim=-1)


class ResidualRLTMLPPolicy(nn.Module):
    """Logit-space residual LayerNorm Actor-Critic retained for OFAT ablation reproducibility."""

    def __init__(
        self,
        z_dim: int = 2048,
        proprio_dim: int = 7,
        action_dim: int = 7,
        num_action_chunks: int = 10,
        fixed_std: float = 0.002,
        hidden_dim: int = 256,
    ) -> None:
        """Initialize branch encoders, zero-init residual head, and twin-Q critic.

        Args:
            z_dim: Stage 1 ``z_rl`` embedding dimension.
            proprio_dim: Proprioceptive state dimension (7 for Piper).
            action_dim: Per-step action dimension (7 for Piper).
            num_action_chunks: Macro-step action horizon ``exec_horizon``.
            fixed_std: Fixed Gaussian std in pre-tanh logit space.
            hidden_dim: MLP width.
        """
        super().__init__()
        self.z_dim = int(z_dim)
        self.proprio_dim = int(proprio_dim)
        self.step_action_dim = int(action_dim)
        self.chunk_len = int(num_action_chunks)
        self.flat_action_dim = self.chunk_len * self.step_action_dim
        self.fixed_std = float(fixed_std)

        self.z_enc = nn.Sequential(nn.LayerNorm(self.z_dim), nn.Linear(self.z_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.p_enc = nn.Sequential(nn.LayerNorm(self.proprio_dim), nn.Linear(self.proprio_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.r_enc = nn.Sequential(nn.Linear(self.flat_action_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.actor_mlp = nn.Sequential(
            nn.Linear(256 + 64 + 128 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, self.flat_action_dim)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        self.q_head = _BalancedTwinQ(self.z_dim, self.proprio_dim, self.flat_action_dim, hidden_dim)

    @staticmethod
    def _flat(x: torch.Tensor) -> torch.Tensor:
        return x if x.dim() <= 2 else x.reshape(x.shape[0], -1)

    def _get_ref(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        rc = self._flat(obs["ref_chunk"]).reshape(obs["ref_chunk"].shape[0], -1, self.step_action_dim)
        return rc[:, : self.chunk_len].reshape(rc.shape[0], -1)

    def sac_forward(
        self,
        obs: dict[str, torch.Tensor],
        apply_reference_dropout: bool = False,
        reference_dropout_prob: float = 0.0,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Compute squashed normalized actions and Gaussian log-probabilities.

        Args:
            obs: Dictionary containing ``z_rl``, ``proprio``, and ``ref_chunk``.
            apply_reference_dropout: If ``True``, randomly zero ``ref_chunk`` per sample.
            reference_dropout_prob: Drop probability when ``apply_reference_dropout=True``.
            deterministic: Return squashed mean action when ``True``, else reparameterized sample.
            **kwargs: Unused extra arguments accepted for API parity with ``RLTMLPPolicy``.

        Returns:
            Tuple ``(actions [B, exec_horizon * 7], log_prob, None)``.
        """
        del kwargs
        z = self._flat(obs["z_rl"])
        p = self._flat(obs["proprio"])
        ref = self._get_ref(obs)
        bsz = ref.shape[0]
        if apply_reference_dropout and reference_dropout_prob > 0.0:
            keep = (torch.rand((bsz, 1), device=ref.device) < (1.0 - float(reference_dropout_prob))).to(ref.dtype)
        else:
            keep = torch.ones((bsz, 1), device=ref.device, dtype=ref.dtype)
        h = torch.cat([self.z_enc(z), self.p_enc(p), self.r_enc(ref * keep), keep], dim=-1)
        mean = torch.atanh(ref.clamp(-0.995, 0.995)) + self.delta_head(self.actor_mlp(h))
        dist = Normal(mean, torch.full_like(mean, self.fixed_std))
        pre_tanh = mean if deterministic else dist.rsample()
        return torch.tanh(pre_tanh), dist.log_prob(pre_tanh), None

    def sac_q_forward(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        shared_feature: Any = None,
        detach_encoder: bool = False,
    ) -> torch.Tensor:
        """Evaluate twin Q-heads for observation-action pairs.

        Args:
            obs: Dictionary containing ``z_rl`` and ``proprio``.
            actions: Flattened or chunked normalized actions.
            shared_feature: Unused argument accepted for parity with ``RLTMLPPolicy``.
            detach_encoder: Detach ``z_rl`` and ``proprio`` inputs when ``True``.

        Returns:
            Twin-Q prediction tensor of shape ``[B, 2]``.
        """
        del shared_feature
        z = self._flat(obs["z_rl"])
        p = self._flat(obs["proprio"])
        if detach_encoder:
            z, p = z.detach(), p.detach()
        return self.q_head(z, p, self._flat(actions))


def build_stage2_policy(
    arch: str = "rlt_mlp",
    *,
    exec_horizon: int = 10,
    fixed_std: float = 0.002,
    z_dim: int = 2048,
    proprio_dim: int = 7,
    action_dim: int = 7,
) -> nn.Module:
    """Single canonical Stage 2 Actor-Critic factory used by serving and training.

    Args:
        arch: Architecture name (``"rlt_mlp"`` or ``"residual_ln"``).
        exec_horizon: Action chunk length (default ``10``).
        fixed_std: Fixed Gaussian action standard deviation.
        z_dim: Frozen Stage 1 embedding dimension.
        proprio_dim: Proprioception dimension.
        action_dim: Per-step action dimension.

    Returns:
        Constructed ``nn.Module`` implementing ``sac_forward`` and ``sac_q_forward``.

    Raises:
        ValueError: If ``arch`` is unrecognized.
    """
    if arch == "residual_ln":
        return ResidualRLTMLPPolicy(
            z_dim=z_dim,
            proprio_dim=proprio_dim,
            action_dim=action_dim,
            num_action_chunks=int(exec_horizon),
            fixed_std=float(fixed_std),
        )
    if arch == "rlt_mlp":
        from rlinf.models.embodiment.mlp_policy.rlt_mlp_policy import RLTMLPPolicy

        return RLTMLPPolicy(
            z_dim=int(z_dim),
            proprio_dim=int(proprio_dim),
            action_dim=int(action_dim),
            num_action_chunks=int(exec_horizon),
            ref_num_action_chunks=50,
            add_q_head=True,
            q_head_type="default",
            fixed_std=float(fixed_std),
        )
    raise ValueError(f"Unknown Stage 2 architecture: {arch!r}")
