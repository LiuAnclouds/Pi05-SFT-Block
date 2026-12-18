"""Hardware abstraction protocol and AgileX Piper + UVC camera facade.

Separating ``RobotHardwareProtocol`` from ``PiperRobotHardware`` allows the
rollout state machine (``RolloutCollector``) and full regression suite to run
deterministically without physical arms, CAN interfaces, or cameras attached.
"""
from __future__ import annotations

from contextlib import ExitStack
import logging
import threading
import time
from typing import Any, Protocol

import cv2
import numpy as np

from piper_deploy.client.motion import deg_mm_to_rad_m, rad_m_to_deg_mm, run_cosine_ramp
from piper_deploy.client.teacher import DirectTeleopFollower, TeacherArmController
from piper_deploy.client.types import RobotSnapshot, SafetyAbortError
from piper_deploy.common.images import resize_max_side
from piper_deploy.common.logging_utils import log_ok


def _encode_policy_jpeg(image_bgr: np.ndarray, max_side: int, quality: int) -> bytes:
    """Downscale a BGR camera frame and encode it as JPEG bytes for inference transport.

    Args:
        image_bgr: Input uint8 BGR image ``[H, W, 3]``.
        max_side: Maximum output side length in pixels (``<= 0`` disables resizing).
        quality: JPEG compression quality in ``[1, 100]``.

    Returns:
        Raw JPEG byte buffer.

    Raises:
        RuntimeError: If OpenCV fails to encode the frame.
    """
    resized = resize_max_side(image_bgr, max_side)
    ok, data = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return data.tobytes()


class RobotHardwareProtocol(Protocol):
    """Minimal hardware contract consumed by :class:`RolloutCollector`."""

    initial_pose_deg_mm: np.ndarray
    last_cmd_deg_mm: np.ndarray
    teacher_mode: str

    def enable(self) -> None: ...
    def read_student_deg_mm(self) -> np.ndarray: ...
    def read_cameras(self) -> dict[str, Any]: ...
    def encode_policy_images(self, frames: dict[str, Any]) -> dict[str, bytes]: ...
    def clamp_deg_mm(self, target: np.ndarray, ref_pose: np.ndarray | None = None) -> np.ndarray: ...
    def send_deg_mm(self, cmd_deg_mm: np.ndarray) -> np.ndarray: ...
    def smooth_move_to(
        self, target_deg_mm: np.ndarray, *, stop_event: threading.Event | None = None, reason: str = ""
    ) -> np.ndarray: ...
    def hold_position(self) -> None: ...
    def align_teacher_to_student(
        self,
        *,
        stop_event: threading.Event | None = None,
        cancel_check: Any = None,
        reason: str = "",
    ) -> tuple[bool, float]: ...
    def start_teleop_follow(self) -> None: ...
    def stop_teleop_follow(self) -> None: ...
    def teleop_snapshot(self) -> RobotSnapshot | None: ...
    def close(self, *, park_on_exit: bool = False) -> None: ...


class PiperRobotHardware:
    """Live AgileX Piper follower arm, dual cameras, and optional leader arm facade."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        arm_cls: Any,
        camera_cls: Any,
        execute: bool = True,
        enable_teacher: bool = False,
        auto_align_teacher: bool = False,
        align_teacher_gripper: bool = False,
    ) -> None:
        """Initialize physical arms and dual camera capture threads.

        Args:
            cfg: Client configuration dictionary (from :meth:`ClientConfig.to_dict`).
            arm_cls: Hardware driver class implementing ``read``, ``send_action``,
                ``configure_student``, ``prepare_student``, ``listen_for_teaching``, ``close``.
            camera_cls: Camera capture class implementing ``latest()`` and ``close()``.
            execute: If ``False``, run in dry-run observation mode without commanding motion.
            enable_teacher: Enable leader arm teleoperation support.
            auto_align_teacher: Allow ``[a]``/``[t]`` ``0xFA <-> 0xFC`` hot switching.
            align_teacher_gripper: Also align leader gripper width during ``[a]``.
        """
        cv2.setNumThreads(int(cfg.get("opencv_threads", 1)))
        self.cfg = cfg
        self.execute = bool(execute)
        self.enable_teacher = bool(enable_teacher)
        self.auto_align_teacher = bool(auto_align_teacher and enable_teacher)
        self.resources = ExitStack()
        self.moving = False
        self.can_lock = threading.Lock()
        self.joint_limits = np.asarray(cfg["joint_limits_deg_mm"], dtype=np.float32)

        self.arm = arm_cls(cfg["can_interface"], cfg)
        self.resources.callback(self.arm.close)
        self.teacher_ctrl: TeacherArmController | None = None
        self.follower: DirectTeleopFollower | None = None

        try:
            self.cameras: dict[str, Any] = {}
            for role, node in cfg["cameras"].items():
                cam = camera_cls(role, node, cfg)
                self.cameras[role] = cam
                self.resources.callback(cam.close)

            deadline = time.monotonic() + 8.0
            for role, cam in self.cameras.items():
                cond = getattr(cam, "condition", None)
                if cond is not None and hasattr(cam, "frames"):
                    with cond:
                        cond.wait_for(
                            lambda c=cam: bool(c.frames or getattr(c, "error", None)),
                            timeout=max(0.1, deadline - time.monotonic()),
                        )
                        err = getattr(cam, "error", None)
                        if err is not None:
                            raise RuntimeError(f"Camera {role} error ({cfg['cameras'][role]})") from err
                        if not cam.frames:
                            raise TimeoutError(f"Camera {role} produced no frames in 8s ({cfg['cameras'][role]})")
                log_ok("Camera ready %-5s | %s", role, cfg["cameras"][role])

            wait_for = getattr(self.arm, "wait_for", None)
            if callable(wait_for) and hasattr(self.arm, "sdk"):
                wait_for(
                    lambda: self.arm.sdk.GetArmJointMsgs().time_stamp > 0
                    and self.arm.sdk.GetArmGripperMsgs_V3().time_stamp > 0,
                    "Student arm feedback",
                )
            self.initial_pose_deg_mm = self.read_student_deg_mm()
            self.last_cmd_deg_mm = self.initial_pose_deg_mm.copy()

            if self.enable_teacher:
                safety = cfg.get("safety", {})
                self.teacher_ctrl = TeacherArmController(
                    cfg.get("teacher_can_interface", "can-l-teacher"),
                    cfg,
                    arm_cls,
                    allow_hotswitch=self.auto_align_teacher,
                    align_gripper=align_teacher_gripper,
                )
                self.teacher_ctrl.connect_passive()
                self.follower = DirectTeleopFollower(
                    self.teacher_ctrl,
                    lambda: self._read_student_sample().values,
                    self._send_student_rad_m,
                    max_takeover_gap_deg=None,
                )
        except BaseException:
            if self.follower is not None:
                self.follower.stop()
            if self.teacher_ctrl is not None:
                self.teacher_ctrl.close()
            self.resources.close()
            raise

    @property
    def teacher_mode(self) -> str:
        """Return active leader arm mode (``'0xFA'``, ``'0xFC'``, or ``'OFF'``)."""
        return "OFF" if self.teacher_ctrl is None else self.teacher_ctrl.mode

    @property
    def teacher_switching(self) -> bool:
        """Return whether the leader arm is mid-transition between ``0xFA`` and ``0xFC``."""
        return bool(self.teacher_ctrl is not None and self.teacher_ctrl.switching)

    def read_teacher_deg_mm(self) -> np.ndarray:
        """Read current leader arm pose in degrees and millimeters.

        Returns:
            Float32 array ``[6 deg, 1 mm]``.
        """
        if self.teacher_ctrl is None:
            raise RuntimeError("Teacher arm is not initialized.")
        return self.teacher_ctrl.read_deg_mm()

    def _read_student_sample(self) -> Any:
        """Thread-safe read of the follower CAN joint/gripper state."""
        with self.can_lock:
            return self.arm.read(teacher=False)

    def _send_student_rad_m(self, target_rad_m: np.ndarray) -> np.ndarray:
        """Command follower joint radians and gripper meters with finiteness validation.

        Args:
            target_rad_m: Target vector ``[6 rad, 1 m]``.

        Returns:
            Actually transmitted vector ``[6 rad, 1 m]``.
        """
        arr = np.asarray(target_rad_m, dtype=np.float64).reshape(7).copy()
        if not np.isfinite(arr).all():
            raise SafetyAbortError(f"Non-finite teleop target: {arr}")
        arr[6] = float(np.clip(arr[6], 0.0, 0.100))
        with self.can_lock:
            sent_rad_m = self.arm.send_action(arr)
        self.last_cmd_deg_mm = rad_m_to_deg_mm(sent_rad_m)
        return sent_rad_m

    def read_student_deg_mm(self) -> np.ndarray:
        """Read current follower pose in degrees and millimeters.

        Returns:
            Float32 array ``[6 deg, 1 mm]``.
        """
        return rad_m_to_deg_mm(self._read_student_sample().values)

    def read_cameras(self) -> dict[str, Any]:
        """Snapshot the latest frames from all configured cameras.

        Returns:
            Mapping from camera role (``"front"``, ``"wrist"``) to latest frame object.
        """
        return {role: cam.latest() for role, cam in self.cameras.items()}

    def encode_policy_images(self, frames: dict[str, Any]) -> dict[str, bytes]:
        """Resize and JPEG-encode camera frames for low-latency WebSocket inference.

        Args:
            frames: Camera frame mapping produced by :meth:`read_cameras`.

        Returns:
            Mapping from camera role to compressed JPEG bytes.
        """
        max_side = int(self.cfg.get("policy_image_max_side", 224))
        quality = int(self.cfg.get("policy_jpeg_quality", 85))
        return {role: _encode_policy_jpeg(frame.image, max_side, quality) for role, frame in frames.items()}

    def clamp_deg_mm(self, target: np.ndarray, ref_pose: np.ndarray | None = None) -> np.ndarray:
        """Clamp a 7-D target pose to workspace joint limits without snapping back a starting pose.

        Args:
            target: Proposed pose ``[6 deg, 1 mm]``.
            ref_pose: Reference pose whose bounds are unioned with ``joint_limits``.

        Returns:
            Clamped float32 pose ``[6 deg, 1 mm]``.

        Raises:
            SafetyAbortError: If ``target`` contains NaN or Inf values.
        """
        arr = np.asarray(target, dtype=np.float32).reshape(7)
        if not np.isfinite(arr).all():
            raise SafetyAbortError(f"Non-finite joint target: {arr}")
        out = np.empty(7, dtype=np.float32)
        base = self.initial_pose_deg_mm if ref_pose is None else ref_pose
        for i, (low, high) in enumerate(self.joint_limits):
            out[i] = float(np.clip(arr[i], min(float(low), float(base[i])), max(float(high), float(base[i]))))
        out[6] = float(np.clip(out[6], 0.0, 100.0))
        return out

    def enable(self) -> None:
        """Energize follower motors and initialize holding command at actual pose.

        In dry-run mode (``execute=False``), skips motor activation completely so
        no CAN write frames are ever emitted to hardware.
        """
        if not self.execute:
            log_ok("Dry-run mode (%s): skipped motor enable (read-only).", self.cfg["can_interface"])
            return
        with self.can_lock:
            self.moving = True
            self.arm.configure_student()
            actual = self.arm.prepare_student()
        self.last_cmd_deg_mm = rad_m_to_deg_mm(actual)
        log_ok("Follower enabled (%s) | gripper=%.1fmm", self.cfg["can_interface"], float(self.last_cmd_deg_mm[6]))

    def send_deg_mm(self, cmd_deg_mm: np.ndarray) -> np.ndarray:
        """Clamp and transmit a single follower command in degrees and millimeters.

        Args:
            cmd_deg_mm: Desired 7-D pose ``[6 deg, 1 mm]``.

        Returns:
            Transmitted 7-D pose ``[6 deg, 1 mm]``.
        """
        clamped = self.clamp_deg_mm(cmd_deg_mm, self.last_cmd_deg_mm)
        if not self.execute:
            self.last_cmd_deg_mm = clamped
            return clamped
        with self.can_lock:
            sent_rad_m = self.arm.send_action(deg_mm_to_rad_m(clamped))
        sent = rad_m_to_deg_mm(sent_rad_m)
        self.last_cmd_deg_mm = sent
        return sent

    def smooth_move_to(
        self,
        target_deg_mm: np.ndarray,
        *,
        stop_event: threading.Event | None = None,
        reason: str = "Smooth move",
    ) -> np.ndarray:
        """Execute a velocity-bounded cosine ramp to ``target_deg_mm``.

        Args:
            target_deg_mm: Goal 7-D pose ``[6 deg, 1 mm]``.
            stop_event: Optional global shutdown event.
            reason: Descriptive label for logging.

        Returns:
            Final commanded pose ``[6 deg, 1 mm]``.
        """
        if not self.execute or not self.moving:
            return self.read_student_deg_mm()
        safety = self.cfg.get("safety", {})
        cur = self.read_student_deg_mm()
        goal = self.clamp_deg_mm(target_deg_mm, cur)
        run_cosine_ramp(
            cur,
            goal,
            max_deg_s=float(safety.get("return_home_deg_s", 25.0)),
            max_grip_mm_s=float(safety.get("return_home_gripper_m_s", 0.04)) * 1000.0,
            send_fn=self.send_deg_mm,
            min_dur_s=0.20,
            stop_event=stop_event,
            log_prefix=reason,
        )
        return self.last_cmd_deg_mm.copy()

    def hold_position(self) -> None:
        """Command the follower arm to hold its current measured joint pose."""
        if not self.moving or not self.execute:
            return
        try:
            with self.can_lock:
                cur = self.arm.read(teacher=False).values
                sent = self.arm.send_action(cur)
            self.last_cmd_deg_mm = rad_m_to_deg_mm(sent)
        except Exception as exc:
            logging.warning("Skipped hold_position: %s", exc)

    def align_teacher_to_student(
        self,
        *,
        stop_event: threading.Event | None = None,
        cancel_check: Any = None,
        reason: str = "Align leader (0xFC) to follower",
    ) -> tuple[bool, float]:
        """Switch leader arm to ``0xFC`` and smoothly align it to the follower arm.

        Args:
            stop_event: Optional global shutdown signal.
            cancel_check: Optional per-step predicate returning ``True`` to abort early.
            reason: Human-readable log prefix.

        Returns:
            Tuple ``(completed, residual_max_joint_deg)``.
        """
        if not self.execute:
            raise RuntimeError("Leader alignment is disabled in dry-run mode.")
        if self.teacher_ctrl is None:
            raise RuntimeError("Teacher arm is not initialized.")
        self.stop_teleop_follow()
        return self.teacher_ctrl.switch_to_slave_and_align(
            self.read_student_deg_mm(),
            self.clamp_deg_mm,
            stop_event=stop_event,
            cancel_check=cancel_check,
            reason=reason,
        )

    def start_teleop_follow(self) -> None:
        """Switch leader arm to ``0xFA`` (if enabled) and start 200 Hz teleoperation."""
        if not self.execute:
            raise RuntimeError("Teleop follow is disabled in dry-run mode.")
        if self.teacher_ctrl is None or self.follower is None:
            raise RuntimeError("Teacher arm is not initialized.")
        if self.auto_align_teacher:
            self.teacher_ctrl.switch_to_master()
        self.follower.start()

    def stop_teleop_follow(self) -> None:
        """Stop 200 Hz teleoperation without altering leader arm CAN mode."""
        if self.follower is not None:
            self.follower.stop()

    def teleop_snapshot(self) -> RobotSnapshot | None:
        """Return latest synchronized teleop snapshot when follower thread is ready.

        Returns:
            Latest :class:`RobotSnapshot`, or ``None`` if teleop is inactive/unready.
        """
        if self.follower is None or not self.follower.ready_to_record:
            return None
        return self.follower.snapshot()

    def close(self, *, park_on_exit: bool = False) -> None:
        """Stop teleoperation, hold or park follower safely, and release CAN/camera handles.

        Args:
            park_on_exit: If ``True``, smoothly return follower to initial pose before closing.
        """
        try:
            self.stop_teleop_follow()
            if self.moving:
                if park_on_exit:
                    try:
                        self.smooth_move_to(self.initial_pose_deg_mm, reason="Park to initial pose")
                    except Exception as exc:
                        logging.warning("Park move failed (%s); holding pose instead", exc)
                        self.hold_position()
                else:
                    self.hold_position()
                self.moving = False
        finally:
            if self.teacher_ctrl is not None:
                self.teacher_ctrl.close()
            self.resources.close()
