"""Decoupled rollout & teleoperation state machine with non-blocking async inference.

Separates policy switching from data recording cleanly:
  - ``[s]``: Pure Stage 1 VLA (10-step denoising on server), no recording.
  - ``[n]``: Toggle Stage 2 RL pure demo (5-step denoising on server), no recording,
             ``[c]/[f]`` disabled, ``[r]`` directly returns home with zero writer calls.
  - ``[b]``: Activate Stage 2 RL (5-step denoising) AND start 30 Hz recording; unlocks
             ``[c]`` (success save) / ``[f]`` (failure save) / ``[x]`` (discard).
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any
import uuid

import numpy as np

from piper_deploy.client.hardware import RobotHardwareProtocol
from piper_deploy.client.keys import KeyReader, print_inline_keybar
from piper_deploy.client.motion import FPS
from piper_deploy.client.types import EpisodeFrame, EpisodeOutcome, SafetyAbortError
from piper_deploy.client.writer import AsyncEpisodeWriter, StreamingEpisode
from piper_deploy.common.logging_utils import log_ok, use_ansi_color


@dataclass
class EpisodeState:
    """Mutable per-episode rollout, teleoperation, and ``[b]``/``[n]`` gating state.

    Attributes:
        ep_id: Short unique episode identifier.
        t0: Monotonic start timestamp.
        stream_ep: Active :class:`StreamingEpisode` (created lazily only when ``record_enabled=True``).
        rlt_switch: ``True`` to request Stage 2 RL (5-step) on server, ``False`` for pure Stage 1 VLA (10-step).
        record_enabled: ``True`` only after operator presses ``[b]``; gates all disk recording and ``[c]/[f]``.
        rlt_switch_frames: Number of recorded frames with Stage 2 RL active.
        intervention_frames: Number of recorded human-teleoperation frames.
        mode: Active control state (``"running"``, ``"paused"``, or ``"teacher"``).
        outcome: Terminal :class:`EpisodeOutcome` once an exit key is pressed.
        chunk_id: Monotonic inference chunk counter.
        control_gen: Monotonic generation token incremented on mode/policy switches to discard stale chunks.
    """

    ep_id: str = ""
    t0: float = 0.0
    stream_ep: StreamingEpisode | None = None
    rlt_switch: bool = False
    record_enabled: bool = False
    rlt_switch_frames: int = 0
    intervention_frames: int = 0
    mode: str = "running"
    outcome: EpisodeOutcome | None = None
    chunk_id: int = 0
    control_gen: int = 0

    @property
    def frames(self) -> list[EpisodeFrame]:
        """Return currently recorded frames (empty list if recording has not started)."""
        return self.stream_ep.frames if self.stream_ep is not None else []


class RolloutCollector:
    """Interactive robot rollout controller supporting pure VLA, RL demo, and HG-DAgger recording."""

    def __init__(
        self,
        *,
        hw: RobotHardwareProtocol,
        client: Any,
        writer: AsyncEpisodeWriter,
        prompt: str,
        stage1_num_steps: int | None = 10,
        stage1_exec_horizon: int = 50,
        stage2_num_steps: int | None = None,
        exec_horizon: int = 10,
        max_step_deg: float = 1.5,
        enable_teacher: bool = False,
        auto_align_teacher: bool = False,
        web_bridge: Any = None,
    ) -> None:
        """Initialize the rollout collector.

        Args:
            hw: Hardware facade implementing :class:`RobotHardwareProtocol`.
            client: Inference client exposing ``.call(payload) -> dict``.
            writer: Background :class:`AsyncEpisodeWriter`.
            prompt: Language instruction transmitted with inference requests.
            stage1_num_steps: Denoising steps requested for pure Stage 1 VLA (``None`` uses server default).
            stage1_exec_horizon: Action steps executed per pure Stage 1 VLA chunk (default ``50``).
            stage2_num_steps: Optional denoising steps override for Stage 2 RL (``None`` uses server default).
            exec_horizon: Action steps executed per Stage 2 RL chunk (default ``10``).
            max_step_deg: Per-step (30 Hz) joint delta clamp during AI execution.
            enable_teacher: Whether leader-arm intervention keys ``[a]``/``[t]`` are active.
            auto_align_teacher: Whether ``[a]`` aligns leader arm in ``0xFC`` mode.
            web_bridge: Optional Web UI state bridge.
        """
        self.hw = hw
        self.client = client
        self.writer = writer
        self.prompt = str(prompt)
        self.stage1_num_steps = int(stage1_num_steps) if stage1_num_steps is not None else None
        self.stage1_exec_horizon = int(stage1_exec_horizon)
        self.stage2_num_steps = int(stage2_num_steps) if stage2_num_steps is not None else None
        self.exec_horizon = int(exec_horizon)
        self.max_step_deg = float(max_step_deg)
        self.enable_teacher = bool(enable_teacher)
        self.auto_align_teacher = bool(auto_align_teacher and enable_teacher)
        self.web_bridge = web_bridge
        self.color = use_ansi_color()

        self.stop_event = threading.Event()
        self.ep = EpisodeState()
        self.ep_counter = 0
        self._keys: KeyReader | None = None
        self._infer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-infer")
        self._inflight_infer: Future[Any] | None = None

    def _sync_web(self, **kwargs: Any) -> None:
        """Push updated state fields to the optional Web UI bridge."""
        if self.web_bridge is not None:
            self.web_bridge.update(
                teacher_mode=self.hw.teacher_mode,
                **self.writer.stats(),
                **kwargs,
            )

    def _poll_key(self) -> str | None:
        """Read one pending hotkey without blocking."""
        return None if self._keys is None else self._keys.poll()

    def _ai_phase_label(self) -> str:
        """Return a concise human-readable label for the current AI operating mode."""
        s1_st = f"{self.stage1_num_steps}step" if self.stage1_num_steps is not None else "srv"
        s2_st = f"{self.stage2_num_steps}step" if self.stage2_num_steps is not None else "srv"
        if self.ep.record_enabled and not self.ep.rlt_switch:
            return f"Stage 1 Pure VLA Recording ({s1_st}/{self.stage1_exec_horizon}h, [V] ON)"
        if self.ep.record_enabled:
            return f"Stage 2 RL Recording ({s2_st}/{self.exec_horizon}h, [B] ON)"
        if self.ep.rlt_switch:
            return f"Stage 2 RL Demo ({s2_st}/{self.exec_horizon}h, [N] NoSave)"
        return f"Stage 1 Pure VLA ({s1_st}/{self.stage1_exec_horizon}h, NoSave)"

    def _append_frame(
        self,
        *,
        cam_frames: dict[str, Any],
        state_deg_mm: np.ndarray,
        action_deg_mm: np.ndarray,
        policy_action_deg_mm: np.ndarray,
        is_intervention: bool,
        policy_source: str,
    ) -> None:
        """Record one 30 Hz frame ONLY when ``[b]`` recording is enabled."""
        ep = self.ep
        if not ep.record_enabled:
            return
        if ep.stream_ep is None:
            ep.stream_ep = self.writer.begin_episode(ep.ep_id)
        frame = EpisodeFrame(
            timestamp=float(time.monotonic() - ep.t0),
            frame_index=len(ep.stream_ep.frames),
            state_deg_mm=state_deg_mm.copy(),
            action_deg_mm=action_deg_mm.copy(),
            policy_action_deg_mm=policy_action_deg_mm.copy(),
            is_intervention=1.0 if is_intervention else 0.0,
            rlt_switch=1.0 if ep.rlt_switch else 0.0,
            chunk_id=ep.chunk_id,
            collector_policy_id=policy_source,
        )
        ep.stream_ep.append_frame(frame, cam_frames["front"], cam_frames["wrist"])
        if ep.rlt_switch:
            ep.rlt_switch_frames += 1
        if is_intervention:
            ep.intervention_frames += 1
        self._sync_web(
            frame_count=len(ep.stream_ep.frames),
            rlt_switch_frames=ep.rlt_switch_frames,
            intervention_frames=ep.intervention_frames,
        )

    def _activate_vla_record(self) -> None:
        """Start 30 Hz recording on pure Stage 1 VLA (``rlt_switch=False``)."""
        if self.ep.record_enabled:
            return
        self.ep.rlt_switch = False
        self.ep.record_enabled = True
        self.ep.control_gen += 1
        self._sync_web(
            rlt_switch=False,
            record_enabled=True,
            recording=(self.ep.mode in ("running", "teacher")),
            phase_label=self._ai_phase_label(),
        )
        log_ok("[v] Recording ON: Pure Stage 1 VLA (%s); frames from now will be saved.", self._ai_phase_label())
        print_inline_keybar(
            enable_teacher=self.enable_teacher,
            paused=(self.ep.mode == "paused"),
            intervening=(self.ep.mode == "teacher"),
            rlt_switch=False,
            record_enabled=True,
            color=self.color,
        )

    def _activate_b(self) -> None:
        """Enable Stage 2 RL (or pure VLA if Stage 2 is unloaded) AND start recording."""
        if self.ep.record_enabled:
            return
        self.ep.rlt_switch = True
        self.ep.record_enabled = True
        self.ep.control_gen += 1
        self._sync_web(
            rlt_switch=True,
            record_enabled=True,
            recording=(self.ep.mode in ("running", "teacher")),
            phase_label=self._ai_phase_label(),
        )
        log_ok("[b] Recording ON (%s); only post-[b] frames will be saved.", self._ai_phase_label())
        print_inline_keybar(
            enable_teacher=self.enable_teacher,
            paused=(self.ep.mode == "paused"),
            intervening=(self.ep.mode == "teacher"),
            rlt_switch=True,
            record_enabled=True,
            color=self.color,
        )

    def _toggle_rl_eval(self) -> None:
        """Toggle Stage 2 RL (5-step) pure demo ON/OFF without recording or saving data."""
        if self.ep.record_enabled:
            logging.warning("[n] Ignored while [b] recording is active (press [x] to discard instead).")
            return
        self.ep.rlt_switch = not self.ep.rlt_switch
        self.ep.control_gen += 1
        self._sync_web(
            rlt_switch=self.ep.rlt_switch,
            record_enabled=False,
            recording=False,
            phase_label=self._ai_phase_label(),
        )
        if self.ep.rlt_switch:
            log_ok("[n] Switched to Stage 2 RL pure demo (5-step, no recording/saving).")
        else:
            log_ok("[n] Switched back to Stage 1 pure VLA (10-step, no recording/saving).")

    def _enter_pause(self, trigger: str, *, label_override: str | None = None) -> None:
        """Pause robot execution in place, optionally aligning leader arm on ``[a]``."""
        self.hw.stop_teleop_follow()
        self.hw.hold_position()
        self.ep.mode = "paused"
        self.ep.control_gen += 1
        if trigger == "a" and self.auto_align_teacher:
            self._sync_web(phase="aligning_teacher", phase_label="Aligning leader arm (0xFC)...", paused=True, recording=False)
            ok, residual = self.hw.align_teacher_to_student(stop_event=self.stop_event)
            log_ok("[a] Leader aligned in 0xFC (ok=%s, residual=%.2f°)", ok, residual)
        self._sync_web(
            phase="paused_align",
            phase_label=label_override or "Paused (no recording)",
            paused=True,
            recording=False,
            intervening=False,
        )

    def _enter_teacher(self) -> None:
        """Start 200 Hz leader-to-follower human teleoperation takeover."""
        if not self.enable_teacher:
            logging.warning("[t] Ignored: teacher arm not enabled.")
            return
        try:
            self.hw.start_teleop_follow()
        except Exception as exc:
            logging.error("[t] Takeover blocked: %s", exc)
            self._enter_pause("t_blocked", label_override=f"Takeover blocked: {exc}")
            return
        self.ep.mode = "teacher"
        self.ep.control_gen += 1
        self._sync_web(
            phase="teacher",
            phase_label="Human teleop (recording)" if self.ep.record_enabled else "Human teleop (no recording)",
            paused=False,
            intervening=True,
            recording=self.ep.record_enabled,
        )
        log_ok("[t] Teleoperation active.")

    def _resume_ai(self) -> None:
        """Resume autonomous AI rollout from fresh observation without changing leader mode."""
        self.hw.stop_teleop_follow()
        self.hw.hold_position()
        self.ep.mode = "running"
        self.ep.control_gen += 1
        self._sync_web(
            phase="running",
            phase_label=self._ai_phase_label(),
            paused=False,
            intervening=False,
            recording=self.ep.record_enabled,
        )
        log_ok("[s] Resumed AI rollout (%s).", self._ai_phase_label())

    def handle_ep_key(self, key: str | None) -> None:
        """Process a single hotkey during an active rollout.

        Args:
            key: Canonical key token from :class:`KeyReader` or ``None``.
        """
        if key is None:
            return
        if key == "v":
            self._activate_vla_record()
        elif key == "b":
            self._activate_b()
        elif key == "n":
            self._toggle_rl_eval()
        elif key == "a":
            self._enter_pause("a")
        elif key == "t" and self.ep.mode != "teacher":
            self._enter_teacher()
        elif key in ("space", "p") and self.ep.mode != "paused":
            self._enter_pause("space")
        elif key in ("s", "enter") and self.ep.mode != "running":
            self._resume_ai()
        elif key in ("c", "f"):
            if not self.ep.record_enabled:
                logging.info("[%s] Ignored in pure demo mode (press [r] home / [x] stop / [b] record).", key)
                return
            if key == "c":
                self.ep.outcome = EpisodeOutcome("save", success=True, reward=1.0, terminated=True, truncated=False)
            else:
                self.ep.outcome = EpisodeOutcome("save", success=False, reward=0.0, terminated=False, truncated=True)
        elif key == "x":
            self.ep.outcome = EpisodeOutcome("discard" if self.ep.record_enabled else "demo_stop")
        elif key == "r":
            if not self.ep.record_enabled:
                self.ep.outcome = EpisodeOutcome("demo_home")
            else:
                logging.warning("[r] Locked while recording (press [c]/[f] to save or [x] to discard first).")
        elif key == "q":
            self.ep.outcome = EpisodeOutcome("quit")

    def _drain_ep_keys(self) -> None:
        """Drain all queued hotkeys until empty or an episode outcome is reached."""
        while self.ep.outcome is None:
            key = self._poll_key()
            if key is None:
                break
            self.handle_ep_key(key)

    def _wait_future_nonblocking(self, fut: Future[Any], gen_before: int) -> bool:
        """Wait for an async inference future while polling hotkeys every 5 ms.

        Args:
            fut: In-flight inference future.
            gen_before: Control generation when the request was issued.

        Returns:
            ``True`` if ``fut`` completed while still valid, ``False`` if interrupted.
        """
        while not fut.done():
            self._drain_ep_keys()
            if self.stop_event.is_set() or self.ep.outcome is not None or self.ep.mode != "running" or self.ep.control_gen != gen_before:
                return False
            time.sleep(0.005)
        return True

    def _step_ai(self) -> None:
        """Execute one non-blocking inference + ``exec_horizon`` 30 Hz control cycle."""
        gen_before = self.ep.control_gen
        sent_switch = self.ep.rlt_switch

        if self._inflight_infer is not None:
            if not self._wait_future_nonblocking(self._inflight_infer, gen_before):
                return
            self._inflight_infer = None

        cam_frames = self.hw.read_cameras()
        obs_state = self.hw.read_student_deg_mm()
        req_steps = self.stage2_num_steps if sent_switch else self.stage1_num_steps
        payload: dict[str, Any] = {
            "op": "infer",
            "episode_id": self.ep.ep_id,
            "chunk_id": self.ep.chunk_id,
            "images": self.hw.encode_policy_images(cam_frames),
            "state": obs_state,
            "prompt": self.prompt,
            "rlt_switch": sent_switch,
        }
        if req_steps is not None:
            payload["num_steps"] = req_steps
        t_call0 = time.monotonic()
        fut = self._infer_pool.submit(self.client.call, payload)
        self._inflight_infer = fut
        if not self._wait_future_nonblocking(fut, gen_before):
            return
        self._inflight_infer = None

        try:
            resp = fut.result()
        except Exception as exc:
            logging.error("Inference error (%s); pausing safely.", exc)
            self._enter_pause("infer_err", label_override=f"Inference error (press [S] to retry): {exc}")
            return
        rtt_ms = (time.monotonic() - t_call0) * 1000.0

        self._drain_ep_keys()
        if self.ep.outcome is not None or self.ep.mode != "running" or self.ep.control_gen != gen_before or self.ep.rlt_switch != sent_switch:
            return

        policy_source = str(resp.get("policy_source", "stage1_vla"))
        chunk_horizon = self.exec_horizon if policy_source == "stage2_actor" else self.stage1_exec_horizon
        actions = np.asarray(resp["actions"], dtype=np.float32)[:chunk_horizon]
        gpu_ms = resp.get("server_timing", {}).get("infer_ms")
        delta0 = float(np.max(np.abs(actions[0, :6] - obs_state[:6]))) if len(actions) > 0 else None
        self._sync_web(
            policy_source=policy_source,
            chunk_id=self.ep.chunk_id,
            last_rtt_ms=round(rtt_ms, 1),
            last_gpu_ms=round(float(gpu_ms), 1) if gpu_ms is not None else None,
            delta0_max=round(delta0, 2) if delta0 is not None else None,
        )
        for step_idx in range(len(actions)):
            t_step = time.monotonic()
            self._drain_ep_keys()
            if self.ep.outcome is not None or self.ep.mode != "running" or self.ep.control_gen != gen_before:
                break
            cur_state = self.hw.read_student_deg_mm()
            target = self.hw.clamp_deg_mm(actions[step_idx], cur_state)
            prev = self.hw.last_cmd_deg_mm
            cmd = target.copy()
            cmd[:6] = prev[:6] + np.clip(target[:6] - prev[:6], -self.max_step_deg, self.max_step_deg)
            sent = self.hw.send_deg_mm(cmd)
            self._append_frame(
                cam_frames=self.hw.read_cameras(),
                state_deg_mm=cur_state,
                action_deg_mm=sent,
                policy_action_deg_mm=target,
                is_intervention=False,
                policy_source=policy_source,
            )
            rem = (1.0 / FPS) - (time.monotonic() - t_step)
            if rem > 0.0:
                time.sleep(rem)
        self.ep.chunk_id += 1

    def _step_teacher(self) -> None:
        """Record 30 Hz frames from the 200 Hz teleoperation follower thread."""
        snap = self.hw.teleop_snapshot()
        if snap is None:
            self._drain_ep_keys()
            time.sleep(0.005)
            return
        t0 = time.monotonic()
        self._drain_ep_keys()
        if self.ep.outcome is not None or self.ep.mode != "teacher":
            return
        self._append_frame(
            cam_frames=self.hw.read_cameras(),
            state_deg_mm=snap.state_deg_mm,
            action_deg_mm=snap.action_deg_mm,
            policy_action_deg_mm=snap.action_deg_mm,
            is_intervention=True,
            policy_source="human_teacher",
        )
        rem = (1.0 / FPS) - (time.monotonic() - t0)
        if rem > 0.0:
            time.sleep(rem)

    def _finalize_episode(self) -> None:
        """Finalize, discard, or cleanly conclude pure-demo rollouts without writer side effects."""
        self.hw.stop_teleop_follow()
        ep = self.ep
        stream_ep = ep.stream_ep
        ep.stream_ep = None
        outcome = ep.outcome or EpisodeOutcome("demo_stop")

        # Pure demo path (no [b]): NEVER touch writer, roll back display counter
        if not ep.record_enabled and stream_ep is None:
            self.ep_counter = max(0, self.ep_counter - 1)
            if outcome.kind == "quit":
                self.stop_event.set()
                return
            self.hw.hold_position()
            if outcome.kind == "demo_home":
                self._sync_web(phase="moving", phase_label="Demo finished · Returning home", recording=False, rlt_switch=False, record_enabled=False)
                self.hw.smooth_move_to(self.hw.initial_pose_deg_mm, stop_event=self.stop_event, reason="Demo return home")
            self._sync_web(phase="idle", phase_label="Idle (demo finished, no data saved)", recording=False, rlt_switch=False, record_enabled=False, frame_count=0)
            log_ok("Demo finished (not recorded).")
            return

        if outcome.kind != "save":
            self.writer.submit_discard(stream_ep, ep_num=self.ep_counter)
            if outcome.kind == "quit":
                self.stop_event.set()
            else:
                self.hw.hold_position()
            logging.warning("EP #%02d discarded.", self.ep_counter)
            return

        if stream_ep is None or not stream_ep.frames:
            self.writer.submit_discard(stream_ep, ep_num=self.ep_counter)
            self.hw.hold_position()
            logging.warning("EP #%02d had 0 frames after [b]; not saved.", self.ep_counter)
            return

        self.hw.hold_position()
        try:
            fin_frames = self.hw.read_cameras()
            fin_state = self.hw.read_student_deg_mm()
            job_id = self.writer.submit_save(
                stream_ep,
                ep_num=self.ep_counter,
                success=outcome.success,
                reward=outcome.reward,
                terminated=outcome.terminated,
                truncated=outcome.truncated,
                final_state_deg_mm=fin_state,
                final_front_img=fin_frames["front"],
                final_wrist_img=fin_frames["wrist"],
                exec_horizon=(self.exec_horizon if ep.rlt_switch else self.stage1_exec_horizon),
            )
            log_ok("EP #%02d (%s, %d frames) queued as save job #%d.", self.ep_counter, "SUCCESS" if outcome.success else "FAIL", len(stream_ep.frames), job_id)
        except Exception as exc:
            self.writer.submit_discard(stream_ep, ep_num=self.ep_counter)
            logging.error("EP #%02d finalization failed (staging discarded): %s", self.ep_counter, exc)

    def run_episode(self, start_mode: str = "demo") -> None:
        """Execute one full rollout episode until terminal decision.

        Args:
            start_mode: ``"demo"`` (pure VLA, no save), ``"vla_record"`` (pure VLA,
                recording from frame 0), or ``"rl_record"`` (``rlt_switch=True``,
                recording from frame 0).
        """
        self.ep_counter += 1
        start_record = start_mode in ("vla_record", "rl_record")
        start_rlt_switch = start_mode == "rl_record"
        self.ep = EpisodeState(
            ep_id=uuid.uuid4().hex[:12],
            t0=time.monotonic(),
            rlt_switch=start_rlt_switch,
            record_enabled=start_record,
        )
        self._sync_web(
            ep_t0=self.ep.t0,
            phase="running",
            phase_label=self._ai_phase_label(),
            recording=start_record,
            paused=False,
            rlt_switch=start_rlt_switch,
            record_enabled=start_record,
            ep_counter=self.ep_counter,
            episode_id=self.ep.ep_id,
            chunk_id=0,
            frame_count=0,
            rlt_switch_frames=0,
            intervention_frames=0,
            ep_elapsed_s=0.0,
        )
        if start_mode == "vla_record":
            log_ok("[v] Started Pure VLA recording from frame 0 (%s).", self._ai_phase_label())
        elif start_mode == "rl_record":
            log_ok("[b] Started RL recording from frame 0 (%s).", self._ai_phase_label())
        print_inline_keybar(
            enable_teacher=self.enable_teacher,
            rlt_switch=start_rlt_switch,
            record_enabled=start_record,
            color=self.color,
        )
        try:
            while not self.stop_event.is_set() and self.ep.outcome is None:
                if self.ep.mode == "paused":
                    self._drain_ep_keys()
                    time.sleep(0.01)
                elif self.ep.mode == "teacher":
                    self._step_teacher()
                else:
                    self._step_ai()
            self._finalize_episode()
        except SafetyAbortError as exc:
            orphan = self.ep.stream_ep
            self.ep.stream_ep = None
            self.writer.submit_discard(orphan, ep_num=self.ep_counter)
            self.hw.stop_teleop_follow()
            self.hw.hold_position()
            logging.error("EP #%02d safety abort: %s", self.ep_counter, exc)
        finally:
            if self.ep.stream_ep is not None:
                orphan = self.ep.stream_ep
                self.ep.stream_ep = None
                self.writer.submit_discard(orphan, ep_num=self.ep_counter)

    def run_idle(self) -> str | None:
        """Wait in IDLE mode for operator ``[v]``, ``[s]``, ``[b]``, ``[a]``, ``[r]``, or ``[q]``.

        Returns:
            Start mode (``"vla_record"``, ``"demo"``, or ``"rl_record"``), or ``None`` to quit.
        """
        self._sync_web(phase="idle", phase_label="Idle (ready)", recording=False, paused=False, rlt_switch=False, record_enabled=False)
        st = self.writer.stats()
        teacher_hint = " · [a] Align Leader" if self.auto_align_teacher else ""
        log_ok(
            "IDLE    | Ready (saved=%d, ok=%d, fail=%d) | [v] VLA Record (from f0) | [s] Pure Demo (no save) | [b] RL Record%s | [r] Home | [q] Quit",
            st["saved_total"],
            st["saved_success"],
            st["saved_fail"],
            teacher_hint,
        )
        while not self.stop_event.is_set():
            key = self._poll_key()
            if key == "v":
                return "vla_record"
            if key == "b":
                return "rl_record"
            if key in ("s", "enter"):
                return "demo"
            if key == "a" and self.auto_align_teacher:
                self.hw.align_teacher_to_student(stop_event=self.stop_event)
            elif key == "r":
                self.hw.smooth_move_to(self.hw.initial_pose_deg_mm, stop_event=self.stop_event, reason="Return home")
            elif key == "q":
                self.stop_event.set()
                return None
            time.sleep(0.01)
        return None

    def run(self) -> None:
        """Enable hardware and run the interactive IDLE <-> Episode loop until exit."""
        self.hw.enable()
        with KeyReader(self.web_bridge.key_queue if self.web_bridge is not None else None) as keys:
            self._keys = keys
            try:
                while not self.stop_event.is_set():
                    start_mode = self.run_idle()
                    if not start_mode:
                        break
                    self.run_episode(start_mode=start_mode)
            finally:
                self._keys = None
                self._infer_pool.shutdown(wait=False)
