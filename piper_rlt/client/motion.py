"""Client-owned kinematic unit conversions and bounded-speed cosine trajectory ramps."""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable

import numpy as np

FPS = 30
FOLLOW_CONTROL_HZ = 200
MAX_SAFE_ALIGN_DEG_S = 25.0
RAD_TO_DEG = 180.0 / math.pi
DEG_TO_RAD = math.pi / 180.0


def rad_m_to_deg_mm(state_rad_m: np.ndarray) -> np.ndarray:
    """Convert SDK joint radians + gripper meters into policy degrees + millimeters.

    Args:
        state_rad_m: 7-element vector ``[6 joints in rad, gripper in m]``.

    Returns:
        Float32 7-element vector ``[6 joints in deg, gripper in mm]``.
    """
    out = np.empty(7, dtype=np.float32)
    out[:6] = np.asarray(state_rad_m[:6], dtype=np.float64) * RAD_TO_DEG
    out[6] = float(state_rad_m[6]) * 1000.0
    return out


def deg_mm_to_rad_m(act_deg_mm: np.ndarray) -> np.ndarray:
    """Convert policy degrees + millimeters into SDK joint radians + gripper meters.

    Args:
        act_deg_mm: 7-element vector ``[6 joints in deg, gripper in mm]``.

    Returns:
        Float64 7-element vector ``[6 joints in rad, gripper in m]``.
    """
    out = np.empty(7, dtype=np.float64)
    out[:6] = np.asarray(act_deg_mm[:6], dtype=np.float64) * DEG_TO_RAD
    out[6] = float(act_deg_mm[6]) * 0.001
    return out


def run_cosine_ramp(
    cur: np.ndarray,
    goal: np.ndarray,
    *,
    max_deg_s: float,
    max_grip_mm_s: float,
    send_fn: Callable[[np.ndarray], np.ndarray],
    fps: int = FPS,
    min_dur_s: float = 0.20,
    stop_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    log_prefix: str = "",
) -> bool:
    """Execute a velocity-bounded cosine-eased trajectory from ``cur`` to ``goal``.

    Args:
        cur: Starting 7-D pose ``[6 deg, 1 mm]``.
        goal: Target 7-D pose ``[6 deg, 1 mm]``.
        max_deg_s: Maximum joint speed in degrees per second.
        max_grip_mm_s: Maximum gripper speed in millimeters per second.
        send_fn: Callback commanding a 7-D pose and returning the sent pose.
        fps: Control loop frequency in Hz (default ``30``).
        min_dur_s: Minimum trajectory duration in seconds.
        stop_event: Optional global shutdown signal.
        cancel_check: Optional predicate returning ``True`` to abort early.
        log_prefix: Optional descriptive label for logging.

    Returns:
        ``True`` if the ramp completed, ``False`` if interrupted early.
    """
    delta = goal - cur
    max_j = float(np.max(np.abs(delta[:6])))
    max_g = float(abs(delta[6]))
    if max_j < 0.3 and max_g < 1.0:
        send_fn(goal)
        return True

    dur = max(max_j / max(float(max_deg_s), 1.0), max_g / max(float(max_grip_mm_s), 1.0), float(min_dur_s))
    steps = max(2, int(math.ceil(dur * fps)))
    if log_prefix:
        logging.info("%s: max_joint=%.2f° (<=%.1f°/s, %d steps %.2fs)", log_prefix, max_j, max_deg_s, steps, dur)

    for idx in range(1, steps + 1):
        if (stop_event is not None and stop_event.is_set()) or (cancel_check is not None and cancel_check()):
            return False
        t0 = time.monotonic()
        alpha = 0.5 * (1.0 - math.cos(math.pi * idx / steps))
        send_fn(cur + alpha * delta)
        rem = (1.0 / float(fps)) - (time.monotonic() - t0)
        if rem > 0.0:
            time.sleep(rem)
    return True
