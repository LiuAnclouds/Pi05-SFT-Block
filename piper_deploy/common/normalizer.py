"""Unified physical-unit <-> [-1, 1] action and state normalizer for Stage 1 and Stage 2.

Eliminates duplicate normalizer implementations between inference serving,
offline Stage 2 training, and online RL fine-tuning. Supports both:
  - ``legacy_50step``: OpenPI 50-step quantile bounds loaded from ``norm_stats.json``.
  - ``tight_10step``: Symmetric 10-step delta quantile bounds fitted strictly on
    training episodes (zero validation leakage) and embedded in checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class ActionNormalizer:
    """Bijective normalizer between physical units (6 deg + 1 mm) and ``[-1, 1]``.

    Joint actions (indices ``0..5``) are represented as deltas relative to the
    current joint state; the gripper channel (index ``6``) is represented as an
    absolute opening width in millimeters ``[0, 100]``.
    """

    def __init__(
        self,
        *,
        mode: str,
        state_q01: np.ndarray,
        state_q99: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
    ) -> None:
        """Initialize normalizer bounds.

        Args:
            mode: Normalization regime tag (``"legacy_50step"`` or ``"tight_10step"``).
            state_q01: Lower 1% quantile for 7-D proprioceptive state ``[6 deg, 1 mm]``.
            state_q99: Upper 99% quantile for 7-D proprioceptive state ``[6 deg, 1 mm]``.
            act_low: Lower bound for 7-D action vector ``[6 delta-deg, 1 abs-mm]``.
            act_high: Upper bound for 7-D action vector ``[6 delta-deg, 1 abs-mm]``.
        """
        self.mode = str(mode)
        self.state_q01 = np.asarray(state_q01, dtype=np.float32).reshape(7)
        self.state_q99 = np.asarray(state_q99, dtype=np.float32).reshape(7)
        self.state_span = np.maximum(self.state_q99 - self.state_q01, 1e-6).astype(np.float32)

        self.act_low = np.asarray(act_low, dtype=np.float32).reshape(7)
        self.act_high = np.asarray(act_high, dtype=np.float32).reshape(7)
        self.act_span = np.maximum(self.act_high - self.act_low, 1e-6).astype(np.float32)

    @property
    def span(self) -> np.ndarray:
        """Return the 7-D physical action span ``act_high - act_low``."""
        return self.act_span

    @classmethod
    def from_legacy_norm_stats(cls, norm_stats_path: str | Path) -> "ActionNormalizer":
        """Construct a ``legacy_50step`` normalizer from OpenPI ``norm_stats.json``.

        Args:
            norm_stats_path: Path to OpenPI quantile statistics file.

        Returns:
            ``ActionNormalizer`` initialized with ``q01``/``q99`` bounds.
        """
        raw = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))["norm_stats"]
        return cls(
            mode="legacy_50step",
            state_q01=np.asarray(raw["state"]["q01"], dtype=np.float32)[:7],
            state_q99=np.asarray(raw["state"]["q99"], dtype=np.float32)[:7],
            act_low=np.asarray(raw["actions"]["q01"], dtype=np.float32)[:7],
            act_high=np.asarray(raw["actions"]["q99"], dtype=np.float32)[:7],
        )

    @classmethod
    def fit_tight_10step(
        cls,
        norm_stats_path: str | Path,
        train_episodes: list[dict[str, Any]],
        *,
        percentile: float = 99.5,
        min_joint_scale_deg: float = 2.5,
    ) -> "ActionNormalizer":
        """Fit symmetric 10-step joint delta bounds strictly on training episodes.

        Combines both executed actions and Stage 1 ``ref_chunk`` deltas so neither
        distribution saturates the ``tanh`` squash boundary during Stage 2 training.

        Args:
            norm_stats_path: Path to OpenPI ``norm_stats.json`` (used for state quantiles).
            train_episodes: List of raw-unit episode dicts containing ``proprio_deg_mm``,
                ``curr_pos``, ``actions_deg_mm``, and ``ref_chunk_deg_mm``.
            percentile: Symmetric absolute-delta quantile across joints (default ``99.5``).
            min_joint_scale_deg: Floor on per-joint scale in degrees to prevent division
                amplification on low-motion joints.

        Returns:
            Fitted ``ActionNormalizer`` with ``mode="tight_10step"``.

        Raises:
            ValueError: If ``train_episodes`` is empty.
        """
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty when fitting tight_10step bounds.")
        raw = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))["norm_stats"]
        deltas: list[np.ndarray] = []
        for ep in train_episodes:
            proprio = np.asarray(ep["proprio_deg_mm"], dtype=np.float32)
            curr_pos = np.asarray(ep["curr_pos"], dtype=np.int64)
            curr_p = proprio[curr_pos]
            act_raw = np.asarray(ep["actions_deg_mm"], dtype=np.float32)
            ref_raw = np.asarray(ep["ref_chunk_deg_mm"], dtype=np.float32)[curr_pos]
            deltas.append((act_raw[..., :6] - curr_p[:, None, :6]).reshape(-1, 6))
            deltas.append((ref_raw[..., :6] - curr_p[:, None, :6]).reshape(-1, 6))
        all_d = np.concatenate(deltas, axis=0)
        j_scale = np.maximum(
            np.percentile(np.abs(all_d), float(percentile), axis=0),
            float(min_joint_scale_deg),
        ).astype(np.float32)
        act_low = np.concatenate([-j_scale, np.array([0.0], dtype=np.float32)])
        act_high = np.concatenate([+j_scale, np.array([100.0], dtype=np.float32)])
        return cls(
            mode="tight_10step",
            state_q01=np.asarray(raw["state"]["q01"], dtype=np.float32)[:7],
            state_q99=np.asarray(raw["state"]["q99"], dtype=np.float32)[:7],
            act_low=act_low,
            act_high=act_high,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer parameters into a JSON-compatible dictionary.

        Returns:
            Dictionary suitable for embedding in Stage 2 checkpoints and summaries.
        """
        return {
            "mode": self.mode,
            "state_q01": self.state_q01.tolist(),
            "state_q99": self.state_q99.tolist(),
            "act_low": self.act_low.tolist(),
            "act_high": self.act_high.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionNormalizer":
        """Reconstruct an ``ActionNormalizer`` from a serialized dictionary.

        Args:
            data: Dictionary produced by :meth:`to_dict`.

        Returns:
            Restored ``ActionNormalizer`` instance.
        """
        return cls(
            mode=str(data["mode"]),
            state_q01=np.asarray(data["state_q01"], dtype=np.float32),
            state_q99=np.asarray(data["state_q99"], dtype=np.float32),
            act_low=np.asarray(data["act_low"], dtype=np.float32),
            act_high=np.asarray(data["act_high"], dtype=np.float32),
        )

    def normalize_state(self, state_deg_mm: np.ndarray) -> np.ndarray:
        """Map physical proprioception ``[..., 7]`` into clipped ``[-1, 1]``.

        Args:
            state_deg_mm: Physical state array with last dimension 7 (6 deg + 1 mm).

        Returns:
            Normalized float32 array clipped to ``[-1, 1]``.
        """
        st = np.asarray(state_deg_mm, dtype=np.float32)
        norm = (st - self.state_q01) / self.state_span * 2.0 - 1.0
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def normalize(
        self,
        state_deg_mm: np.ndarray,
        abs_actions_deg_mm: np.ndarray,
        *,
        clip: bool = True,
    ) -> np.ndarray:
        """Convert absolute physical actions into normalized ``[-1, 1]`` delta-joint actions.

        Args:
            state_deg_mm: Reference proprioceptive state ``[7]`` or ``[B, 7]``.
            abs_actions_deg_mm: Absolute physical target chunk ``[H, 7]`` or ``[B, H, 7]``.
            clip: If ``True``, clip outputs to ``[-1, 1]``; set ``False`` for saturation audits.

        Returns:
            Normalized float32 action array matching ``abs_actions_deg_mm.shape``.
        """
        st = np.asarray(state_deg_mm, dtype=np.float32)
        delta = np.asarray(abs_actions_deg_mm, dtype=np.float32).copy()
        delta[..., :6] -= st[..., None, :6] if delta.ndim == st.ndim + 1 else st[..., :6]
        norm = (delta - self.act_low) / self.act_span * 2.0 - 1.0
        if clip:
            norm = np.clip(norm, -1.0, 1.0)
        return norm.astype(np.float32)

    def unnormalize(self, state_deg_mm: np.ndarray, norm_actions: np.ndarray) -> np.ndarray:
        """Convert normalized ``[-1, 1]`` actions back into absolute physical units.

        Args:
            state_deg_mm: Reference proprioceptive state ``[7]`` or ``[B, 7]``.
            norm_actions: Normalized actions ``[H, 7]`` or ``[B, H, 7]``.

        Returns:
            Absolute physical action array ``[..., 7]`` in degrees and millimeters.
        """
        st = np.asarray(state_deg_mm, dtype=np.float32)
        delta = (np.asarray(norm_actions, dtype=np.float32) + 1.0) * 0.5 * self.act_span + self.act_low
        delta[..., :6] += st[..., None, :6] if delta.ndim == st.ndim + 1 else st[..., :6]
        return delta.astype(np.float32)

    def norm_to_delta_torch(self, norm_actions: Any) -> Any:
        """Differentiable PyTorch conversion from normalized actions to physical deltas.

        Args:
            norm_actions: ``torch.Tensor`` of shape ``[..., 7]`` in ``[-1, 1]``.

        Returns:
            ``torch.Tensor`` of shape ``[..., 7]`` in physical delta-deg / abs-mm units.
        """
        import torch

        span = torch.as_tensor(self.act_span, device=norm_actions.device, dtype=norm_actions.dtype)
        low = torch.as_tensor(self.act_low, device=norm_actions.device, dtype=norm_actions.dtype)
        return (norm_actions + 1.0) * 0.5 * span + low
