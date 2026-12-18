"""Lightweight Flask Web UI bridge for live telemetry, MJPEG cameras, and remote hotkeys."""
from __future__ import annotations

from dataclasses import dataclass, field
import errno
from pathlib import Path
import queue
import socket
import threading
import time
from typing import Any

from piper_deploy.client.keys import VALID_KEYS
from piper_deploy.client.motion import FPS
from piper_deploy.common.logging_utils import RingLogHandler


def local_address(host: str) -> str:
    """Resolve a wildcard bind address (``0.0.0.0``) into the host's primary LAN IP.

    Args:
        host: Configured bind address.

    Returns:
        Printable IPv4 address suitable for clickable terminal URLs.
    """
    if host not in ("0.0.0.0", "::", ""):
        return host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            return str(probe.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _available_port(host: str, candidates: list[int]) -> int:
    """Return the first bindable TCP port from ``candidates``."""
    bind_host = "0.0.0.0" if host in ("0.0.0.0", "") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    for idx, port in enumerate(candidates):
        if port == 0:
            return 0
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((bind_host, port))
                return port
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or idx == len(candidates) - 1:
                    raise
    return 0


@dataclass
class WebStateBridge:
    """Thread-safe state container bridging :class:`RolloutCollector` and the Flask dashboard."""

    hw: Any
    server_meta: dict[str, Any]
    enable_teacher: bool
    execute: bool = True
    auto_align_teacher: bool = False
    cfg: dict[str, Any] = field(default_factory=dict)
    key_queue: queue.Queue[str] = field(default_factory=queue.Queue)
    log_handler: RingLogHandler = field(default_factory=RingLogHandler)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._ep_t0: float | None = None
        self._state: dict[str, Any] = {
            "phase": "idle",
            "phase_label": "Idle",
            "recording": False,
            "paused": False,
            "intervening": False,
            "teacher_mode": "0xFC" if self.auto_align_teacher else "0xFA",
            "rlt_switch": False,
            "record_enabled": False,
            "ep_counter": 0,
            "episode_id": "",
            "chunk_id": 0,
            "frame_count": 0,
            "rlt_switch_frames": 0,
            "intervention_frames": 0,
            "ep_elapsed_s": 0.0,
            "last_rtt_ms": None,
            "last_gpu_ms": None,
            "policy_source": "stage1_vla",
            "delta0_max": None,
            "saved_total": 0,
            "saved_success": 0,
            "saved_fail": 0,
            "pending_jobs": 0,
            "local_saved_eps": 0,
            "session_ok": 0,
            "session_fail": 0,
            "save_pending": 0,
            "save_failed": 0,
        }

    def update(self, **kwargs: Any) -> None:
        """Atomically update one or more dashboard telemetry fields.

        Args:
            **kwargs: Key-value telemetry fields to merge into dashboard state.
        """
        with self._lock:
            if "ep_t0" in kwargs:
                self._ep_t0 = kwargs.pop("ep_t0")
            self._state.update(kwargs)
            if "saved_total" in kwargs:
                self._state["local_saved_eps"] = kwargs["saved_total"]
            if "saved_success" in kwargs:
                self._state["session_ok"] = kwargs["saved_success"]
            if "saved_fail" in kwargs:
                self._state["session_fail"] = kwargs["saved_fail"]
            if "pending_jobs" in kwargs:
                self._state["save_pending"] = kwargs["pending_jobs"]

    def push_key(self, key: str) -> None:
        """Enqueue a validated hotkey from the browser into the collector loop.

        Args:
            key: Canonical lowercase hotkey token from ``VALID_KEYS``.
        """
        self.key_queue.put(key)

    def _read_alignment(self) -> dict[str, Any]:
        """Compute non-blocking leader-follower alignment summary from cached/latest poses."""
        student: list[float] | None = None
        teacher: list[float] | None = None
        teacher_error: str | None = None

        read_s = getattr(self.hw, "read_student_deg_mm", None)
        if callable(read_s):
            try:
                student = [round(float(v), 2) for v in read_s()[:7]]
            except Exception:
                student = None
        if student is None:
            last_cmd = getattr(self.hw, "last_cmd_deg_mm", None)
            if last_cmd is not None:
                student = [round(float(v), 2) for v in last_cmd[:7]]

        if self.enable_teacher:
            read_t = getattr(self.hw, "read_teacher_deg_mm", None)
            if callable(read_t):
                try:
                    t_arr = read_t()
                    teacher = [round(float(v), 2) for v in t_arr[:7]]
                except Exception as exc:
                    teacher_error = (
                        "Leader arm switching mode..."
                        if getattr(self.hw, "teacher_switching", False)
                        else str(exc)
                    )

        delta: list[float] | None = None
        max_joint_diff = None
        max_joint_idx = None
        grip_diff = None
        if student is not None and teacher is not None:
            delta = [round(t - s, 2) for s, t in zip(student, teacher)]
            abs_j = [abs(d) for d in delta[:6]]
            max_joint_idx = int(max(range(6), key=lambda i: abs_j[i]))
            max_joint_diff = round(float(abs_j[max_joint_idx]), 2)
            grip_diff = delta[6]

        return {
            "enabled": self.enable_teacher,
            "teacher_ready": teacher is not None,
            "teacher_error": teacher_error,
            "student": student,
            "teacher": teacher,
            "delta": delta,
            "max_joint_diff_deg": max_joint_diff,
            "max_joint_idx": max_joint_idx,
            "gripper_diff_mm": grip_diff,
        }

    def _read_camera_stats(self) -> dict[str, Any]:
        """Read non-blocking camera frame readiness and FPS estimates."""
        out: dict[str, Any] = {}
        cameras = getattr(self.hw, "cameras", {}) or {}
        for role, cam in cameras.items():
            seq = -1
            fps = 0.0
            ready = False
            try:
                if hasattr(cam, "condition") and hasattr(cam, "frames"):
                    with cam.condition:
                        frames = cam.frames
                        if frames:
                            ready = True
                            seq = int(getattr(frames[-1], "sequence", 0))
                            if len(frames) >= 2:
                                dt_ns = int(frames[-1].receive_ns) - int(frames[0].receive_ns)
                                if dt_ns > 0:
                                    fps = round((len(frames) - 1) * 1e9 / float(dt_ns), 1)
                elif callable(getattr(cam, "latest", None)):
                    frame = cam.latest()
                    ready = frame is not None
                    seq = int(getattr(frame, "sequence", 0)) if ready else -1
            except Exception:
                pass
            out[role] = {"sequence": seq, "fps": fps, "ready": ready}
        return out

    def snapshot(self) -> dict[str, Any]:
        """Produce a JSON-serializable telemetry snapshot for ``/api/state``.

        Returns:
            Dictionary containing ``state``, ``server``, ``server_meta``, ``cameras``,
            ``alignment``, ``enable_teacher``, ``control_hz``, ``exec_horizon``, and ``logs``.
        """
        with self._lock:
            state_copy = dict(self._state)
            ep_t0 = self._ep_t0
        state_copy["teacher_mode"] = getattr(self.hw, "teacher_mode", state_copy.get("teacher_mode", "OFF"))
        if state_copy["phase"] in ("running", "paused_align", "teacher", "teacher_wait") and ep_t0 is not None:
            state_copy["ep_elapsed_s"] = round(max(0.0, time.monotonic() - ep_t0), 1)

        ckpt = str(self.server_meta.get("checkpoint") or "")
        ckpt_name = Path(ckpt).parent.name if ckpt else "stage1"
        server_info = {
            "url": self.cfg.get("server_url"),
            "config_name": self.server_meta.get("config_name", "pi05_piper_shape_sorting"),
            "checkpoint": ckpt_name,
            "devices": self.server_meta.get("devices", []),
            "num_workers": int(self.server_meta.get("num_workers", 1)),
            "num_steps": int(self.server_meta.get("num_steps", 5)),
            "stage1_num_steps": int(self.server_meta.get("stage1_num_steps", 10)),
        }
        return {
            "state": state_copy,
            "server": server_info,
            "server_meta": self.server_meta,
            "cameras": self._read_camera_stats(),
            "alignment": self._read_alignment(),
            "enable_teacher": self.enable_teacher,
            "execute": self.execute,
            "control_hz": int(self.cfg.get("camera", {}).get("fps", FPS)),
            "exec_horizon": int(self.cfg.get("exec_horizon", 10)),
            "logs": self.log_handler.recent(60),
            "ts": time.time(),
        }


def create_web_app(bridge: WebStateBridge) -> Any:
    """Create the Flask application serving the live control console and MJPEG streams.

    Args:
        bridge: Shared :class:`WebStateBridge` instance.

    Returns:
        Configured ``flask.Flask`` app.
    """
    from flask import Flask, Response, jsonify, render_template, request

    web_root = Path(__file__).resolve().parent / "web"
    app = Flask(
        __name__,
        template_folder=str(web_root / "templates"),
        static_folder=str(web_root / "static"),
    )

    @app.get("/")
    def index():
        roles = {"front": "前视相机 (Front)", "wrist": "腕部相机 (Wrist)"}
        return render_template("index.html", roles=roles, enable_teacher=bridge.enable_teacher, cfg=bridge.cfg)

    @app.get("/api/state")
    def api_state():
        resp = jsonify(bridge.snapshot())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.post("/api/key")
    def api_key():
        data = request.get_json(silent=True) or {}
        key = str(data.get("key", "")).strip().lower()
        if key not in VALID_KEYS:
            return jsonify({"ok": False, "error": f"Unsupported key: {key!r}"}), 400
        bridge.push_key(key)
        return jsonify({"ok": True, "key": key})

    @app.get("/video/<role>")
    def video_stream(role: str):
        cameras = getattr(bridge.hw, "cameras", {}) or {}
        cam = cameras.get(role)
        if cam is None:
            return ("Camera not found", 404)

        def _gen():
            if hasattr(cam, "condition") and hasattr(cam, "frames") and hasattr(cam, "stop"):
                seq = -1
                while not cam.stop.is_set():
                    with cam.condition:
                        cam.condition.wait_for(
                            lambda: cam.stop.is_set()
                            or getattr(cam, "error", None)
                            or (cam.frames and cam.frames[-1].sequence != seq),
                            timeout=1.0,
                        )
                        if cam.stop.is_set() or getattr(cam, "error", None) or not cam.frames:
                            continue
                        frame = cam.frames[-1]
                    seq = frame.sequence
                    jpg = getattr(frame, "jpeg", None)
                    if jpg:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
            else:
                while True:
                    frame = cam.latest()
                    jpg = getattr(frame, "jpeg", None)
                    if jpg:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    time.sleep(0.05)

        return Response(
            _gen(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app


class RLTWebServer:
    """Threaded Werkzeug HTTP server suppressing routine poll logs while preserving error logs."""

    def __init__(self, bridge: WebStateBridge, *, host: str = "0.0.0.0", port: int = 8080) -> None:
        """Bind a threaded HTTP server serving :func:`create_web_app`.

        Args:
            bridge: Shared :class:`WebStateBridge`.
            host: Bind host address.
            port: Preferred TCP port (falls back across ``port..port+9`` if busy).
        """
        from werkzeug.serving import WSGIRequestHandler, make_server

        class _QuietPollHandler(WSGIRequestHandler):
            def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
                if str(code).startswith(("2", "3")):
                    return
                super().log_request(code, size)

        app = create_web_app(bridge)
        candidates = [0] if port == 0 else [*range(port, port + 10), 0]
        chosen = _available_port(host, candidates)
        self.server = make_server(host, chosen, app, threaded=True, request_handler=_QuietPollHandler)
        self.port = int(self.server.server_port)
        self._thread = threading.Thread(target=self.server.serve_forever, name="piper-web-ui", daemon=True)

    def start(self) -> None:
        """Start serving HTTP requests in a background thread."""
        self._thread.start()

    def close(self) -> None:
        """Shut down the HTTP server cleanly."""
        self.server.shutdown()
        self.server.server_close()
