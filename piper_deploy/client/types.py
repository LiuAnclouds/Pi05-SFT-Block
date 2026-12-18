"""Client-owned episode, teleoperation, and safety exception types."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class SafetyAbortError(RuntimeError):
    """Raised when a model prediction or hardware fault violates robot safety bounds."""


@dataclass
class EpisodeFrame:
    """Single 30 Hz control/observation frame recorded after ``[b]`` is pressed.

    Attributes:
        timestamp: Elapsed seconds since episode start.
        frame_index: Zero-based frame index inside the recorded segment.
        state_deg_mm: Observed follower pose ``[6 joints in deg, gripper in mm]``.
        action_deg_mm: Executed command ``[6 joints in deg, gripper in mm]``.
        policy_action_deg_mm: Raw policy target prior to execution clamping.
        is_intervention: ``1.0`` during human teleop, ``0.0`` during AI rollout.
        rlt_switch: ``1.0`` when Stage 2 RL was active, ``0.0`` otherwise.
        chunk_id: Monotonic inference chunk counter.
        collector_policy_id: Policy source tag (``stage1_vla`` / ``stage2_actor`` / ``human_teacher``).
        reward: Per-frame scalar reward populated at finalization.
        terminated: Terminal success flag.
        truncated: Failure/timeout truncation flag.
        done: Episode boundary flag.
    """

    timestamp: float
    frame_index: int
    state_deg_mm: np.ndarray
    action_deg_mm: np.ndarray
    policy_action_deg_mm: np.ndarray
    is_intervention: float
    rlt_switch: float
    chunk_id: int
    collector_policy_id: str
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    done: bool = False


@dataclass(frozen=True)
class EpisodeOutcome:
    """Terminal operator decision concluding an active rollout episode.

    Attributes:
        kind: One of ``"save"``, ``"discard"``, ``"demo_stop"``, ``"demo_home"``, or ``"quit"``.
        success: Task success flag (valid when ``kind="save"``).
        reward: Terminal scalar reward.
        terminated: Terminal RL flag.
        truncated: Truncation RL flag.
    """

    kind: str
    success: bool = False
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class RobotSnapshot:
    """Synchronized high-rate teleoperation snapshot emitted by the 200 Hz follower thread.

    Attributes:
        state_deg_mm: Measured follower pose ``[6 deg, 1 mm]``.
        action_deg_mm: Commanded teacher-driven target ``[6 deg, 1 mm]``.
        timestamp: Monotonic capture timestamp in seconds.
    """

    state_deg_mm: np.ndarray
    action_deg_mm: np.ndarray
    timestamp: float
