"""Unit tests for RolloutCollector [s]/[n]/[b]/[c]/[f]/[x]/[r] gating and non-blocking pause."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from piper_deploy.client.collector import RolloutCollector
from piper_deploy.client.keys import format_inline_keybar
from piper_deploy.client.writer import AsyncEpisodeWriter


class _FakeHardware:
    def __init__(self) -> None:
        self.initial_pose_deg_mm = np.array([0.0, 60.0, -50.0, 0.0, 60.0, -80.0, 30.0], dtype=np.float32)
        self.last_cmd_deg_mm = self.initial_pose_deg_mm.copy()
        self.teacher_mode = "0xFC"
        self.home_moves = 0
        self.sent_cmds = 0

    def enable(self) -> None:
        pass

    def read_student_deg_mm(self) -> np.ndarray:
        return self.last_cmd_deg_mm.copy()

    def read_cameras(self) -> dict:
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        return {"front": SimpleNamespace(image=img), "wrist": SimpleNamespace(image=img)}

    def encode_policy_images(self, frames: dict) -> dict[str, bytes]:
        return {"front": b"jpg", "wrist": b"jpg"}

    def clamp_deg_mm(self, target: np.ndarray, ref_pose=None) -> np.ndarray:
        return np.asarray(target, dtype=np.float32).reshape(7)

    def send_deg_mm(self, cmd: np.ndarray) -> np.ndarray:
        self.last_cmd_deg_mm = cmd.copy()
        self.sent_cmds += 1
        return cmd.copy()

    def smooth_move_to(self, target: np.ndarray, *, stop_event=None, reason: str = "") -> np.ndarray:
        self.home_moves += 1
        self.last_cmd_deg_mm = target.copy()
        return target.copy()

    def hold_position(self) -> None:
        pass

    def align_teacher_to_student(self, *, stop_event=None, cancel_check=None, reason: str = "") -> tuple[bool, float]:
        return True, 0.1

    def start_teleop_follow(self) -> None:
        pass

    def stop_teleop_follow(self) -> None:
        pass

    def teleop_snapshot(self):
        return None

    def close(self, *, park_on_exit: bool = False) -> None:
        pass


class _FakeClient:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[dict] = []

    def call(self, payload: dict) -> dict:
        self.calls.append(payload)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        sw = bool(payload.get("rlt_switch", False))
        act = np.tile(np.asarray(payload["state"], dtype=np.float32), (10, 1))
        return {
            "actions": act,
            "policy_source": "stage2_actor" if sw else "stage1_vla",
            "num_steps_used": 5 if sw else 10,
        }


def test_pure_demo_locks_save_and_never_touches_writer(tmp_path: Path) -> None:
    """In pure [s] or [n] demo mode, [c]/[f] are ignored, [r] returns home cleanly, and 0 files are written."""
    hw = _FakeHardware()
    client = _FakeClient()
    writer = AsyncEpisodeWriter(tmp_path / "data", prompt="test")
    key_q: queue.Queue[str] = queue.Queue()
    bridge = SimpleNamespace(key_queue=key_q, update=lambda **kw: None)
    collector = RolloutCollector(hw=hw, client=client, writer=writer, prompt="test", web_bridge=bridge)

    # Start episode, toggle [n] ON, press [c] and [f] (must be ignored!), then press [r] to end demo and go home, then [q]
    def _script() -> None:
        key_q.put("s")
        time.sleep(0.05)
        key_q.put("n")
        time.sleep(0.08)
        key_q.put("c")
        key_q.put("f")
        time.sleep(0.05)
        key_q.put("r")
        time.sleep(0.08)
        key_q.put("q")

    t = threading.Thread(target=_script, daemon=True)
    t.start()
    collector.run()
    t.join(timeout=2.0)
    writer.close()

    assert writer.stats()["saved_total"] == 0
    assert list((tmp_path / "data" / "episodes").iterdir()) == []
    assert hw.home_moves >= 1
    assert collector.ep_counter == 0
    assert any(c["rlt_switch"] is True for c in client.calls)


def test_keybar_hides_save_discard_before_b() -> None:
    """Terminal keybar must not show [c]/[f]/Discard until record_enabled=True."""
    demo_bar = format_inline_keybar(enable_teacher=True, rlt_switch=True, record_enabled=False, color=False)
    assert "[c]" not in demo_bar and "[f]" not in demo_bar and "Discard" not in demo_bar
    assert "[r]Home" in demo_bar and "[x]StopDemo" in demo_bar

    rec_bar = format_inline_keybar(enable_teacher=True, rlt_switch=True, record_enabled=True, color=False)
    assert "[c]Success" in rec_bar and "[f]Fail" in rec_bar and "[x]Discard" in rec_bar


def test_nonblocking_pause_during_slow_inference(tmp_path: Path) -> None:
    """Pressing [Space] during a 250 ms server call must pause within < 100 ms."""
    hw = _FakeHardware()
    client = _FakeClient(delay_s=0.25)
    writer = AsyncEpisodeWriter(tmp_path / "data", prompt="test")
    key_q: queue.Queue[str] = queue.Queue()
    bridge = SimpleNamespace(key_queue=key_q, update=lambda **kw: None)
    collector = RolloutCollector(hw=hw, client=client, writer=writer, prompt="test", web_bridge=bridge)

    pause_latency = []

    def _script() -> None:
        key_q.put("s")
        time.sleep(0.03)
        t0 = time.monotonic()
        key_q.put("space")
        while collector.ep.mode != "paused":
            time.sleep(0.002)
        pause_latency.append(time.monotonic() - t0)
        key_q.put("x")
        time.sleep(0.05)
        key_q.put("q")

    t = threading.Thread(target=_script, daemon=True)
    t.start()
    collector.run()
    t.join(timeout=3.0)
    writer.close()

    assert pause_latency and pause_latency[0] < 0.10


def test_stage1_executes_50_steps_and_stage2_executes_10_steps(tmp_path: Path) -> None:
    """Pure Stage 1 VLA ([s]) executes 50 action steps per chunk; Stage 2 RL ([n]/[b]) executes 10."""
    hw = _FakeHardware()

    class _Chunk50Client:
        def call(self, payload: dict) -> dict:
            sw = bool(payload.get("rlt_switch", False))
            act = np.tile(np.asarray(payload["state"], dtype=np.float32), (50, 1))
            return {
                "actions": act,
                "policy_source": "stage2_actor" if sw else "stage1_vla",
                "num_steps_used": 5 if sw else 10,
            }

    writer = AsyncEpisodeWriter(tmp_path / "data", prompt="test")
    collector = RolloutCollector(
        hw=hw,
        client=_Chunk50Client(),
        writer=writer,
        prompt="test",
        stage1_exec_horizon=50,
        exec_horizon=10,
    )
    # 1. Pure Stage 1 VLA -> 50 steps
    collector.ep = collector.ep.__class__(ep_id="s1", t0=time.monotonic(), rlt_switch=False)
    collector._step_ai()
    assert hw.sent_cmds == 50

    # 2. Stage 2 RL -> 10 steps
    hw.sent_cmds = 0
    collector.ep = collector.ep.__class__(ep_id="s2", t0=time.monotonic(), rlt_switch=True)
    collector._step_ai()
    assert hw.sent_cmds == 10
    collector._infer_pool.shutdown(wait=False)
    writer.close()


def test_client_cli_presets_and_explicit_overrides() -> None:
    """CLI --preset selects rollout denoise/exec combos and explicit flags override presets."""
    from piper_deploy.client.cli import apply_cli_overrides, build_parser
    from piper_deploy.config import ClientConfig

    parser = build_parser()
    cfg = apply_cli_overrides(ClientConfig(), parser.parse_args(["--config", "x.json", "--preset", "vla-5s-10h"]))
    assert cfg.stage1_num_steps == 5 and cfg.stage1_exec_horizon == 10 and cfg.exec_horizon == 10

    cfg2 = apply_cli_overrides(
        ClientConfig(),
        parser.parse_args(["--config", "x.json", "--preset", "vla-5s-10h", "--stage1-exec-horizon", "50"]),
    )
    assert cfg2.stage1_num_steps == 5 and cfg2.stage1_exec_horizon == 50


def test_v_key_starts_pure_vla_recording_from_frame_zero(tmp_path: Path) -> None:
    """Pressing [v] from IDLE immediately records pure Stage 1 VLA from frame 0 without switching to RL."""
    hw = _FakeHardware()
    client = _FakeClient()
    writer = AsyncEpisodeWriter(tmp_path / "data", prompt="test")
    key_q: queue.Queue[str] = queue.Queue()
    bridge = SimpleNamespace(key_queue=key_q, update=lambda **kw: None)
    collector = RolloutCollector(
        hw=hw,
        client=client,
        writer=writer,
        prompt="test",
        stage1_exec_horizon=10,
        exec_horizon=10,
        web_bridge=bridge,
    )

    def _script() -> None:
        key_q.put("v")
        time.sleep(0.15)
        key_q.put("c")
        time.sleep(0.10)
        key_q.put("q")

    t = threading.Thread(target=_script, daemon=True)
    t.start()
    collector.run()
    t.join(timeout=3.0)
    writer.close()

    assert writer.stats()["saved_total"] == 1
    assert writer.stats()["saved_success"] == 1
    assert client.calls and all(c["rlt_switch"] is False for c in client.calls)
    ep_dirs = list((tmp_path / "data" / "episodes").glob("episode_*"))
    assert len(ep_dirs) == 1


def test_b_key_starts_recording_directly_from_idle(tmp_path: Path) -> None:
    """Pressing [b] from IDLE immediately starts recording from frame 0 with rlt_switch=True."""
    hw = _FakeHardware()
    client = _FakeClient()
    writer = AsyncEpisodeWriter(tmp_path / "data", prompt="test")
    key_q: queue.Queue[str] = queue.Queue()
    bridge = SimpleNamespace(key_queue=key_q, update=lambda **kw: None)
    collector = RolloutCollector(hw=hw, client=client, writer=writer, prompt="test", web_bridge=bridge)

    def _script() -> None:
        key_q.put("b")
        time.sleep(0.15)
        key_q.put("f")
        time.sleep(0.10)
        key_q.put("q")

    t = threading.Thread(target=_script, daemon=True)
    t.start()
    collector.run()
    t.join(timeout=3.0)
    writer.close()

    assert writer.stats()["saved_total"] == 1
    assert writer.stats()["saved_fail"] == 1
    assert client.calls and all(c["rlt_switch"] is True for c in client.calls)
