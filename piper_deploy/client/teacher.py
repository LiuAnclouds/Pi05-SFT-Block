"""Safe leader-arm controller (strict user-only 0xFA<->0xFC) and 200 Hz teleop follower.

Safety invariants enforced by this module:
  1. Mode transitions are strictly operator-initiated: only ``switch_to_slave_and_align``
     (key ``[a]``) switches ``0xFA -> 0xFC``, and only ``switch_to_master`` (key ``[t]``)
     switches ``0xFC -> 0xFA``.
  2. Never emits automatic E-stop resets (``MotionCtrl_1(0x02, 0, 0)``) that would
     de-energize motors and drop the arm under gravity.
  3. Fresh-timestamp verification (``_is_fresh_ts`` / ``_is_recent_ts``) defeats stale
     CAN frames retained by ``C_PiperInterface_V3`` singletons across mode switches.
  4. First-frame takeover guard blocks ``[t]`` teleoperation if the initial teacher-student
     joint discrepancy exceeds ``max_takeover_gap_deg`` (default 15 deg).
"""
from __future__ import annotations

from collections import Counter
import logging
import threading
import time
from typing import Any, Callable

import numpy as np

from piper_deploy.client.motion import (
    FOLLOW_CONTROL_HZ,
    MAX_SAFE_ALIGN_DEG_S,
    deg_mm_to_rad_m,
    rad_m_to_deg_mm,
    run_cosine_ramp,
)
from piper_deploy.client.types import RobotSnapshot
from piper_deploy.common.logging_utils import log_ok


def check_takeover_gap(
    teacher_deg_mm: np.ndarray,
    student_deg_mm: np.ndarray,
    max_gap_deg: float = 15.0,
) -> tuple[bool, float]:
    """Check whether leader and follower arms are close enough for safe teleop takeover.

    Args:
        teacher_deg_mm: Leader arm pose ``[6 deg, 1 mm]``.
        student_deg_mm: Follower arm pose ``[6 deg, 1 mm]``.
        max_gap_deg: Maximum permissible per-joint discrepancy in degrees.

    Returns:
        Tuple ``(is_safe, max_joint_diff_deg)``.
    """
    t = np.asarray(teacher_deg_mm, dtype=np.float32).reshape(7)
    s = np.asarray(student_deg_mm, dtype=np.float32).reshape(7)
    gap = float(np.max(np.abs(t[:6] - s[:6])))
    return (gap <= float(max_gap_deg)), gap


class TeacherArmController:
    """Manages the leader arm CAN interface with stale-cache-safe 0xFA <-> 0xFC switching."""

    def __init__(
        self,
        channel: str,
        cfg: dict[str, Any],
        arm_factory: Callable[[str, dict[str, Any]], Any],
        *,
        allow_hotswitch: bool = True,
        align_gripper: bool = False,
        can_sniffer: Callable[[str, float], str] | None = None,
    ) -> None:
        """Initialize the leader-arm controller.

        Args:
            channel: SocketCAN interface name (e.g. ``"can-l-teacher"``).
            cfg: Client configuration dictionary.
            arm_factory: Callable ``(channel, cfg) -> arm_handle`` creating a CAN arm instance.
            allow_hotswitch: Whether ``0xFA <-> 0xFC`` hot switching is permitted.
            align_gripper: Whether ``[a]`` also drives the leader gripper during alignment.
            can_sniffer: Optional callable ``(channel, duration_s) -> mode_tag`` for passive
                startup mode detection without sending any CAN control frames.
        """
        self.channel = str(channel)
        self.cfg = cfg
        self._arm_factory = arm_factory
        self._can_sniffer = can_sniffer
        self.allow_hotswitch = bool(allow_hotswitch)
        self.align_gripper = bool(align_gripper)
        self.lock = threading.Lock()
        self.arm: Any = None
        self.mode: str = "0xFA"
        self.enabled_in_fc: bool = False
        self.switching: bool = False
        self.last_cmd_deg_mm: np.ndarray | None = None
        self.initial_pose_deg_mm: np.ndarray | None = None

    def _sniff_can_mode(self, duration_s: float = 0.5) -> str:
        """Passively classify leader arm CAN mode without transmitting any control frame."""
        if self._can_sniffer is not None:
            return self._can_sniffer(self.channel, duration_s)
        try:
            import can

            counts: Counter[int] = Counter()
            bus = can.Bus(interface="socketcan", channel=self.channel)
            try:
                deadline = time.monotonic() + duration_s
                while time.monotonic() < deadline:
                    msg = bus.recv(timeout=0.05)
                    if msg is not None:
                        counts[int(msg.arbitration_id)] += 1
            finally:
                bus.shutdown()
            if any(counts.get(cid, 0) > 0 for cid in (0x2A5, 0x2A6, 0x2A7, 0x2A8)):
                return "0xFC_SERVO_OR_DRAG"
            if any(counts.get(cid, 0) > 0 for cid in (0x155, 0x156, 0x157, 0x159)):
                return "0xFA_MASTER"
            return "SILENT_OR_OFFLINE"
        except Exception as exc:
            logging.warning("Passive CAN sniff skipped on %s: %s", self.channel, exc)
            return "SILENT_OR_OFFLINE"

    @staticmethod
    def _wait_fc_feedback(arm: Any, timeout_s: float = 3.0) -> bool:
        """Wait for non-zero joint and gripper feedback timestamps in ``0xFC`` mode."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if (
                float(arm.sdk.GetArmJointMsgs().time_stamp) > 0.0
                and float(arm.sdk.GetArmGripperMsgs_V3().time_stamp) > 0.0
            ):
                return True
            time.sleep(0.01)
        return False

    def connect_passive(self) -> str:
        """Attach to the leader arm in its current ``0xFC`` or ``0xFA`` mode without altering mode.

        Returns:
            Detected leader arm mode string (``"0xFC"`` or ``"0xFA"``).
        """
        detected = self._sniff_can_mode(0.5)
        with self.lock:
            if detected == "0xFC_SERVO_OR_DRAG":
                arm_fc = self._arm_factory(self.channel, self.cfg)
                if self._wait_fc_feedback(arm_fc, 3.0):
                    self.arm = arm_fc
                    self.mode = "0xFC"
                    self.enabled_in_fc = False
                    pose = rad_m_to_deg_mm(arm_fc.read(teacher=False).values)
                    self.initial_pose_deg_mm = pose.copy()
                    self.last_cmd_deg_mm = pose.copy()
                    log_ok("Leader connected passively in 0xFC mode (%s)", self.channel)
                    return self.mode
                arm_fc.close()

            arm_fa = self._arm_factory(self.channel, self.cfg)
            arm_fa.listen_for_teaching()
            self.arm = arm_fa
            self.mode = "0xFA"
            self.enabled_in_fc = False
            log_ok("Leader connected passively in 0xFA mode (%s, sniff=%s)", self.channel, detected)
            return self.mode

    @staticmethod
    def _is_fresh_ts(ts: float, prev_ts: float, sent_unix: float) -> bool:
        """Check that an SDK feedback timestamp strictly advanced after a sent command.

        Defeats ``C_PiperInterface_V3`` singletons that retain non-zero timestamps
        from previous ``0xFC`` sessions.

        Args:
            ts: Current feedback timestamp reported by the SDK.
            prev_ts: Feedback timestamp sampled immediately prior to sending the command.
            sent_unix: Wall-clock Unix timestamp when the command was transmitted.

        Returns:
            ``True`` only if ``ts`` strictly increased beyond ``prev_ts`` and (for Unix
            epoch timestamps) arrived after ``sent_unix - 0.05``.
        """
        if ts <= 0.0 or ts <= prev_ts:
            return False
        if ts > 1e9 and ts < (sent_unix - 0.05):
            return False
        return True

    @staticmethod
    def _is_recent_ts(ts: float, max_age_s: float = 0.5) -> bool:
        """Check whether an SDK feedback timestamp is non-zero and recent.

        Args:
            ts: Feedback timestamp from the SDK.
            max_age_s: Maximum allowed age in seconds for Unix epoch timestamps.

        Returns:
            ``True`` if the timestamp is valid and within ``max_age_s``.
        """
        if ts <= 0.0:
            return False
        if ts > 1e9:
            return (time.time() - ts) <= max_age_s
        return True

    @staticmethod
    def _restore_full_can_rx(arm: Any) -> None:
        """Clear SocketCAN RX filters on a shared ``C_PiperInterface_V3`` singleton.

        Restores motor diagnostic frames (``0x261-0x266``) that ``receive_only()``
        filters out during passive teaching, ensuring ``GetArmEnableStatus()``
        updates accurately on subsequent ``0xFA -> 0xFC`` transitions.

        Args:
            arm: Hardware arm wrapper exposing ``arm.sdk``.
        """
        sdk = getattr(arm, "sdk", None)
        if sdk is None:
            return
        get_bus = getattr(sdk, "GetCanBus", None)
        if not callable(get_bus):
            return
        bus = get_bus()
        if bus is None:
            return
        parse_fn = getattr(sdk, "ParseCANFrame", None)
        if callable(parse_fn):
            bus.callback_function = parse_fn
        recv_bus = getattr(bus, "recv_bus", None)
        if recv_bus is not None and hasattr(recv_bus, "set_filters"):
            recv_bus.set_filters(None)

    def _switch_to_fc_arm(self) -> Any:
        """Send ``MasterSlaveConfig(0xFC)`` and wait for strictly fresh ``0x2A5-0x2A8`` frames.

        Returns:
            Connected arm handle in ``0xFC`` slave mode.

        Raises:
            RuntimeError: If no fresh feedback frames arrive within the retry budget.
        """
        attempts = (
            ("direct_0xFC", False, 2.0),
            ("exit_teach_then_0xFC", True, 2.5),
        )
        for label, exit_teach_first, wait_s in attempts:
            arm = self._arm_factory(self.channel, self.cfg)
            self._restore_full_can_rx(arm)
            ok = False
            try:
                prev_j_ts = float(arm.sdk.GetArmJointMsgs().time_stamp)
                prev_g_ts = float(arm.sdk.GetArmGripperMsgs_V3().time_stamp)
                sent_unix = time.time()

                if exit_teach_first:
                    try:
                        arm.sdk.MotionCtrl_1(0, 0, 0x02)
                        time.sleep(0.06)
                    except Exception:
                        pass

                arm.sdk.MasterSlaveConfig(0xFC, 0, 0, 0)
                t0 = time.monotonic()
                deadline = t0 + wait_s
                next_resend = t0 + 0.12
                resends = 0
                while time.monotonic() < deadline:
                    j_ts = float(arm.sdk.GetArmJointMsgs().time_stamp)
                    g_ts = float(arm.sdk.GetArmGripperMsgs_V3().time_stamp)
                    if self._is_fresh_ts(j_ts, prev_j_ts, sent_unix) and self._is_fresh_ts(
                        g_ts, prev_g_ts, sent_unix
                    ):
                        ok = True
                        break
                    now = time.monotonic()
                    if resends < 5 and now >= next_resend:
                        arm.sdk.MasterSlaveConfig(0xFC, 0, 0, 0)
                        resends += 1
                        next_resend = now + 0.15
                    time.sleep(0.005)
                if ok:
                    try:
                        arm.sdk.EnableArm()
                    except Exception:
                        pass
                    return arm
            except Exception as exc:
                logging.warning("Teacher 0xFC switch (%s) error: %s", label, exc)
            finally:
                if not ok:
                    try:
                        arm.close()
                    except Exception:
                        pass
        raise RuntimeError(f"{self.channel}: no fresh 0xFC feedback received after MasterSlaveConfig(0xFC)")

    def _fast_enable_and_lock(self, arm: Any, timeout_s: float = 3.0) -> np.ndarray:
        """Energize all 6 drives and verify fresh ``ctrl_mode == 1`` CAN control.

        Refuses to issue automatic E-stop resets if ``arm_status == 1``; instead
        raises an operator-facing error so gravity drops cannot occur.

        Args:
            arm: Connected arm handle in ``0xFC`` mode.
            timeout_s: Maximum seconds to wait for drive enablement.

        Returns:
            Current holding command vector ``[6 rad, 1 m]``.

        Raises:
            RuntimeError: If emergency stop is active or enable/control confirmation times out.
        """
        sdk = arm.sdk
        get_st = getattr(sdk, "GetArmStatus", None)
        get_en = getattr(sdk, "GetArmEnableStatus", None)
        if not callable(get_st) or not callable(get_en):
            return arm.prepare_student()

        prev_st_ts = float(get_st().time_stamp)
        sent_unix = time.time()
        deadline = time.monotonic() + timeout_s
        enabled_since: float | None = None

        # Phase 1: Confirm fresh status + all 6 motors enabled (stable >= 50ms)
        while time.monotonic() < deadline:
            sdk.EnableArm()
            msg = get_st()
            st = msg.arm_status
            en = list(get_en())
            fresh = self._is_fresh_ts(float(msg.time_stamp), prev_st_ts, sent_unix)
            if fresh and int(getattr(st, "arm_status", 0)) == 1:
                raise RuntimeError(
                    f"{self.channel}: arm_status=1 (E-stop / fault). Release physical E-stop manually; "
                    "automatic MotionCtrl_1(0x02) reset is disabled for drop safety."
                )
            if (
                fresh
                and int(getattr(st, "arm_status", 0)) == 0
                and int(getattr(st, "err_code", 0)) == 0
                and len(en) == 6
                and all(en)
            ):
                if enabled_since is None:
                    enabled_since = time.monotonic()
                if (time.monotonic() - enabled_since) >= 0.05:
                    break
            else:
                enabled_since = None
            time.sleep(0.015)
        else:
            raise RuntimeError(f"{self.channel}: drive enable confirmation timed out")

        # Phase 2: Enter CAN motion mode and verify fresh ctrl_mode == 1
        cur = arm.read(teacher=False).values
        mit_flag = 0xAD if self.cfg.get("teleop", {}).get("control_mode") == "move_js" else 0x00
        ctrl_prev_ts = float(get_st().time_stamp)
        ctrl_sent_unix = time.time()
        ctrl_deadline = min(deadline + 0.8, time.monotonic() + 1.2)
        while time.monotonic() < ctrl_deadline:
            arm.send_action(cur)
            sdk.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, is_mit_mode=mit_flag)
            action = arm.send_action(cur)
            msg2 = get_st()
            st2 = msg2.arm_status
            en2 = list(get_en())
            if (
                self._is_fresh_ts(float(msg2.time_stamp), ctrl_prev_ts, ctrl_sent_unix)
                and int(getattr(st2, "ctrl_mode", 0)) == 1
                and int(getattr(st2, "arm_status", 0)) == 0
                and len(en2) == 6
                and all(en2)
            ):
                if hasattr(arm, "receive_only"):
                    arm.receive_only((0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8))
                return action
            time.sleep(0.015)
        raise RuntimeError(f"{self.channel}: CAN control mode (ctrl_mode=1) confirmation timed out")

    def switch_to_slave_and_align(
        self,
        target_deg_mm: np.ndarray,
        clamp_fn: Callable[[np.ndarray, np.ndarray | None], np.ndarray],
        *,
        stop_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
        reason: str = "Align leader arm (0xFC) to follower",
    ) -> tuple[bool, float]:
        """Switch leader arm to ``0xFC`` (if needed) and smoothly ramp to ``target_deg_mm``.

        If a requested move ``>= 1.5 deg`` results in ``< 0.3 deg`` actual motion
        (indicative of a controller that silently ignored commands), automatically
        re-locks CAN control once and retries the alignment ramp.

        Args:
            target_deg_mm: Desired follower pose ``[6 deg, 1 mm]``.
            clamp_fn: Workspace safety clamp ``(target, reference) -> clamped``.
            stop_event: Optional global stop signal.
            cancel_check: Optional per-step cancellation predicate.
            reason: Human-readable log prefix.

        Returns:
            Tuple ``(completed, residual_max_joint_deg)``.
        """
        if not self.allow_hotswitch:
            raise RuntimeError("Teacher hot-switching is disabled.")
        self.switching = True
        try:
            with self.lock:
                if self.mode != "0xFC" or self.arm is None or not self.enabled_in_fc:
                    if self.arm is not None:
                        try:
                            self.arm.close()
                        except Exception:
                            pass
                        self.arm = None
                    arm_fc = self._switch_to_fc_arm()
                    locked = self._fast_enable_and_lock(arm_fc)
                    self.arm = arm_fc
                    self.mode = "0xFC"
                    self.enabled_in_fc = True
                    self.last_cmd_deg_mm = rad_m_to_deg_mm(locked)

                assert self.arm is not None
                for attempt in range(2):
                    cur = rad_m_to_deg_mm(self.arm.read(teacher=False).values)
                    goal = clamp_fn(np.asarray(target_deg_mm, dtype=np.float32), cur)
                    if not self.align_gripper:
                        goal[6] = cur[6]
                    req_move = float(np.max(np.abs(goal[:6] - cur[:6])))

                    def _send(pose: np.ndarray) -> np.ndarray:
                        sent = self.arm.send_action(deg_mm_to_rad_m(pose))
                        out = rad_m_to_deg_mm(sent)
                        self.last_cmd_deg_mm = out
                        return out

                    completed = run_cosine_ramp(
                        cur,
                        goal,
                        max_deg_s=MAX_SAFE_ALIGN_DEG_S,
                        max_grip_mm_s=40.0,
                        send_fn=_send,
                        min_dur_s=0.25,
                        stop_event=stop_event,
                        cancel_check=cancel_check,
                        log_prefix=reason,
                    )
                    after = rad_m_to_deg_mm(self.arm.read(teacher=False).values)
                    actual_move = float(np.max(np.abs(after[:6] - cur[:6])))
                    residual = float(np.max(np.abs(goal[:6] - after[:6])))
                    if not completed or req_move < 1.5 or actual_move >= 0.3 or attempt == 1:
                        return completed, residual

                    logging.warning(
                        "Teacher align stalled (req=%.2f°, moved=%.2f°); re-locking 0xFC CAN control and retrying...",
                        req_move,
                        actual_move,
                    )
                    self._restore_full_can_rx(self.arm)
                    self._fast_enable_and_lock(self.arm)
                return False, residual
        finally:
            self.switching = False

    def switch_to_master(self) -> None:
        """Switch the leader arm into ``0xFA`` passive drag-teach mode."""
        if not self.allow_hotswitch:
            return
        self.switching = True
        try:
            with self.lock:
                if self.mode == "0xFA" and self.arm is not None:
                    return
                if self.arm is not None:
                    try:
                        self.arm.sdk.MasterSlaveConfig(0xFA, 0, 0, 0)
                        time.sleep(0.05)
                    finally:
                        self.arm.close()
                        self.arm = None
                arm_fa = self._arm_factory(self.channel, self.cfg)
                arm_fa.listen_for_teaching()
                self.arm = arm_fa
                self.mode = "0xFA"
                self.enabled_in_fc = False
            log_ok("Teacher arm switched to 0xFA passive teach mode (%s)", self.channel)
        finally:
            self.switching = False

    def read_deg_mm(self) -> np.ndarray:
        """Read current leader arm pose in degrees and millimeters.

        Returns:
            Float32 array ``[6 deg, 1 mm]``.
        """
        with self.lock:
            if self.arm is None:
                raise RuntimeError("Teacher arm is not connected.")
            sample = self.arm.read(teacher=(self.mode == "0xFA"))
            return rad_m_to_deg_mm(sample.values)

    def close(self) -> None:
        """Close the CAN connection without modifying the arm's ``0xFA``/``0xFC`` mode."""
        with self.lock:
            if self.arm is not None:
                try:
                    self.arm.close()
                except Exception:
                    pass
                self.arm = None


class DirectTeleopFollower:
    """200 Hz background thread mirroring leader ``0xFA`` motion to the follower arm."""

    def __init__(
        self,
        teacher_ctrl: TeacherArmController,
        read_student_rad_m: Callable[[], np.ndarray],
        send_student_rad_m: Callable[[np.ndarray], np.ndarray],
        *,
        max_takeover_gap_deg: float | None = None,
    ) -> None:
        """Initialize the direct teleoperation follower.

        Args:
            teacher_ctrl: Connected :class:`TeacherArmController`.
            read_student_rad_m: Callback returning current follower pose ``[6 rad, 1 m]``.
            send_student_rad_m: Callback commanding follower pose ``[6 rad, 1 m]``.
            max_takeover_gap_deg: Optional first-frame gap limit in degrees (``None`` disables gate).
        """
        self.teacher_ctrl = teacher_ctrl
        self._read_student = read_student_rad_m
        self._send_student = send_student_rad_m
        self.max_takeover_gap_deg = float(max_takeover_gap_deg) if max_takeover_gap_deg is not None else None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snap_lock = threading.Lock()
        self._latest_snap: RobotSnapshot | None = None
        self.ready_to_record: bool = False
        self.last_error: str | None = None

    def start(self) -> None:
        """Launch the 200 Hz teleoperation loop immediately (waits smoothly for first ``0xFA`` frame)."""
        self.stop()
        self._stop_event.clear()
        self.ready_to_record = False
        self.last_error = None
        self._thread = threading.Thread(target=self._loop, name="piper-teleop-200hz", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        """Run the 200 Hz 1:1 hardware pass-through control loop."""
        period = 1.0 / float(FOLLOW_CONTROL_HZ)
        verified_first = False
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                t_deg_mm = self.teacher_ctrl.read_deg_mm()
            except Exception:
                # Leader arm in 0xFA does not emit frames until moved slightly; wait without aborting.
                time.sleep(0.005)
                continue
            try:
                if not verified_first:
                    if self.max_takeover_gap_deg is not None:
                        s_pose = rad_m_to_deg_mm(self._read_student())
                        safe, gap = check_takeover_gap(t_deg_mm, s_pose, self.max_takeover_gap_deg)
                        if not safe:
                            self.last_error = f"Takeover gap {gap:.1f}° > {self.max_takeover_gap_deg:.1f}°"
                            logging.warning("Teleop takeover gap warning: %s", self.last_error)
                            break
                    verified_first = True
                sent_rad_m = self._send_student(deg_mm_to_rad_m(t_deg_mm))
                s_deg_mm = rad_m_to_deg_mm(self._read_student())
                snap = RobotSnapshot(
                    state_deg_mm=s_deg_mm,
                    action_deg_mm=rad_m_to_deg_mm(sent_rad_m),
                    timestamp=time.monotonic(),
                )
                with self._snap_lock:
                    self._latest_snap = snap
                self.ready_to_record = True
            except Exception as exc:
                self.last_error = str(exc)
                logging.error("Teleop follower error: %s", exc)
                break
            rem = period - (time.monotonic() - t0)
            if rem > 0.0:
                time.sleep(rem)

    def snapshot(self) -> RobotSnapshot | None:
        """Return the most recent synchronized follower state/action snapshot.

        Returns:
            Latest :class:`RobotSnapshot`, or ``None`` if no frame has arrived yet.
        """
        with self._snap_lock:
            return self._latest_snap

    def stop(self) -> None:
        """Stop the 200 Hz teleoperation loop cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.ready_to_record = False
