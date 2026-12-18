"""Unit tests for TeacherArmController stale CAN timestamp defense and safety invariants."""
from __future__ import annotations

from types import SimpleNamespace
import time

import numpy as np
import pytest

from piper_deploy.client.teacher import TeacherArmController, check_takeover_gap


class _MockSDK:
    def __init__(self, *, arm_status: int = 0, stale_first: bool = False) -> None:
        self._ts = 100.0
        self._arm_status = arm_status
        self._ctrl_mode = 0
        self._stale_polls = 2 if stale_first else 0
        self.reset_called = False
        self.enable_calls = 0

    def GetArmJointMsgs(self):
        return SimpleNamespace(time_stamp=self._ts)

    def GetArmGripperMsgs_V3(self):
        return SimpleNamespace(time_stamp=self._ts)

    def GetArmStatus(self):
        if self._stale_polls > 0:
            self._stale_polls -= 1
        else:
            self._ts += 0.01
        return SimpleNamespace(
            time_stamp=self._ts,
            arm_status=SimpleNamespace(ctrl_mode=self._ctrl_mode, arm_status=self._arm_status, err_code=0),
        )

    def GetArmEnableStatus(self):
        return [True] * 6

    def EnableArm(self) -> None:
        self.enable_calls += 1

    def MotionCtrl_1(self, a: int, b: int, c: int) -> None:
        if a == 0x02:
            self.reset_called = True

    def MotionCtrl_2(self, ctrl_mode: int, move_mode: int, is_mit_mode: int) -> None:
        self._ctrl_mode = ctrl_mode
        self._ts += 0.02


class _MockArm:
    def __init__(self, sdk: _MockSDK) -> None:
        self.sdk = sdk
        self.pose = np.zeros(7, dtype=np.float64)

    def read(self, teacher: bool = False):
        return SimpleNamespace(values=self.pose.copy())

    def send_action(self, target: np.ndarray) -> np.ndarray:
        self.pose = np.asarray(target, dtype=np.float64).copy()
        return self.pose.copy()

    def close(self) -> None:
        pass


def test_is_fresh_ts_rejects_stale_cache() -> None:
    """Timestamp freshness check must reject unchanged or old cached Unix timestamps."""
    now = time.time()
    assert not TeacherArmController._is_fresh_ts(100.0, 100.0, now)
    assert not TeacherArmController._is_fresh_ts(0.0, 0.0, now)
    assert not TeacherArmController._is_fresh_ts(now - 5.0, now - 10.0, now)
    assert TeacherArmController._is_fresh_ts(now + 0.01, now - 1.0, now)


def test_estop_raises_without_auto_reset() -> None:
    """When arm_status==1 (E-stop), _fast_enable_and_lock must abort and NEVER send MotionCtrl_1(0x02)."""
    sdk = _MockSDK(arm_status=1)
    arm = _MockArm(sdk)
    ctrl = TeacherArmController("can-mock", {}, lambda ch, cfg: arm)
    with pytest.raises(RuntimeError, match="E-stop"):
        ctrl._fast_enable_and_lock(arm, timeout_s=0.5)
    assert not sdk.reset_called


def test_fast_enable_verifies_fresh_ctrl_mode_1() -> None:
    """_fast_enable_and_lock waits for fresh timestamps and confirms ctrl_mode == 1."""
    sdk = _MockSDK(arm_status=0, stale_first=True)
    arm = _MockArm(sdk)
    ctrl = TeacherArmController("can-mock", {}, lambda ch, cfg: arm)
    pose = ctrl._fast_enable_and_lock(arm, timeout_s=1.0)
    assert pose.shape == (7,)
    assert sdk._ctrl_mode == 1
    assert sdk.enable_calls >= 1


def test_takeover_gap_guard() -> None:
    """First-frame takeover guard blocks gaps > 15 deg and permits aligned poses."""
    s = np.array([0.0, 60.0, -50.0, 0.0, 60.0, -80.0, 20.0], dtype=np.float32)
    t_bad = s.copy()
    t_bad[1] += 20.0
    ok_bad, gap_bad = check_takeover_gap(t_bad, s, max_gap_deg=15.0)
    assert not ok_bad and gap_bad == pytest.approx(20.0)

    t_ok = s.copy()
    t_ok[1] += 5.0
    ok_good, gap_good = check_takeover_gap(t_ok, s, max_gap_deg=15.0)
    assert ok_good and gap_good == pytest.approx(5.0)
