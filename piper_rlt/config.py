"""Typed configuration dataclasses with YAML/JSON loading and environment overrides.

This module intentionally has zero heavyweight dependencies (no torch, cv2, or
robot SDK imports) so configuration loading and validation work cleanly on any
edge host, GPU server, or CI environment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Sequence, TypeVar

import yaml

T = TypeVar("T")

DEFAULT_PROMPT = "Pick up the block and insert it into the hole of the matching shape."
DEFAULT_JOINT_LIMITS_DEG_MM: tuple[tuple[float, float], ...] = (
    (-150.0, 150.0),
    (0.0, 180.0),
    (-170.0, 0.0),
    (-100.0, 100.0),
    (-70.0, 70.0),
    (-120.0, 120.0),
    (0.0, 100.0),
)


def resolve_path(value: str | Path | None, *, base_dir: Path | None = None) -> Path | None:
    """Resolve a user-provided path string with environment variable expansion.

    Args:
        value: Relative or absolute filesystem path, or ``None``.
        base_dir: Optional directory against which relative paths are resolved.
            Defaults to the current working directory.

    Returns:
        Normalized ``Path`` instance, or ``None`` if ``value`` is ``None`` or empty.
    """
    if value is None or str(value).strip() == "":
        return None
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(expanded)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def load_mapping_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration mapping from disk.

    Args:
        path: Path to a ``.yaml``, ``.yml``, or ``.json`` file.

    Returns:
        Parsed top-level dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file content is not a key-value mapping.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {cfg_path}, got {type(data).__name__}")
    return data


def _env_str(name: str, default: str) -> str:
    """Return an environment variable value or a fallback default string."""
    val = os.environ.get(name)
    return val if val is not None and val.strip() != "" else default


def _env_opt_str(name: str, default: str | None) -> str | None:
    """Return an optional environment variable value or a fallback default."""
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    return val


def _load_dataclass_config(
    cls: type[T],
    path: str | Path,
    *,
    path_fields: Sequence[str] = (),
) -> tuple[T, Path]:
    """Instantiate a config dataclass from YAML/JSON and resolve relative path attributes.

    Args:
        cls: Target dataclass type.
        path: Path to a YAML or JSON configuration file.
        path_fields: Dataclass field names whose non-empty string values should be
            resolved relative to the configuration file's parent directory.

    Returns:
        Tuple ``(config_instance, config_parent_dir)``.
    """
    cfg_path = Path(path).resolve()
    raw = load_mapping_file(cfg_path)
    valid = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    cfg = cls(**{k: v for k, v in raw.items() if k in valid})
    base = cfg_path.parent
    for attr in path_fields:
        val = getattr(cfg, attr)
        if val:
            setattr(cfg, attr, str(resolve_path(val, base_dir=base)))
    return cfg, base


@dataclass
class ServerConfig:
    """Configuration for the multi-GPU Pi-RLT inference WebSocket server.

    Attributes:
        host: Bind address for the WebSocket server.
        port: TCP port for the WebSocket server.
        devices: Comma-separated GPU indices (e.g. ``"0,1,2"``) or ``"auto"``.
        min_free_gb: Minimum free VRAM (GiB) required when ``devices="auto"``.
        stage1_checkpoint: Path to the frozen Stage 1 OpenPI actor checkpoint.
        norm_stats_path: Path to OpenPI ``norm_stats.json``.
        stage2_checkpoint: Optional path to a Stage 2 RLT-AC checkpoint ``.pt``.
        config_name: OpenPI model config identifier.
        default_prompt: Fallback language instruction when requests omit one.
        exec_horizon: Number of action steps executed per chunk (default ``10``).
        stage1_num_steps: Flow-matching denoising steps for pure Stage 1 VLA
            (``rlt_switch=False``). Defaults to ``10`` to match standard OpenPI.
        stage2_num_steps: Flow-matching denoising steps when Stage 2 RL is active
            (``rlt_switch=True``) and for replay-buffer extraction.
        compile_mode: PyTorch compile mode (``"none"``, ``"default"``, ``"hybrid"``,
            or ``"reduce-overhead"``).
        allow_stage1_mismatch: Permit loading a Stage 2 checkpoint trained against
            a different Stage 1 checkpoint path.
        save_dir: Directory for optional server-side replay buffer snapshots.
        log_dir: Directory for server logs and readiness metadata.
        compile_cache_dir: Directory for TorchInductor FX graph cache.
    """

    host: str = "127.0.0.1"
    port: int = 8010
    devices: str = field(default_factory=lambda: _env_str("PIPER_RLT_DEVICES", "auto"))
    min_free_gb: float = 14.0
    stage1_checkpoint: str = field(default_factory=lambda: _env_str("PIPER_RLT_STAGE1_CKPT", ""))
    norm_stats_path: str = field(default_factory=lambda: _env_str("PIPER_RLT_NORM_STATS", ""))
    stage2_checkpoint: str | None = field(default_factory=lambda: _env_opt_str("PIPER_RLT_STAGE2_CKPT", None))
    config_name: str = "pi05_piper_shape_sorting"
    default_prompt: str = DEFAULT_PROMPT
    exec_horizon: int = 10
    stage1_num_steps: int = 10
    stage2_num_steps: int = 5
    compile_mode: str = "reduce-overhead"
    allow_stage1_mismatch: bool = False
    save_dir: str = "./runtime/stage2_data"
    log_dir: str = "./runtime/logs"
    compile_cache_dir: str = "./runtime/torch_compile_cache"

    @classmethod
    def from_file(cls, path: str | Path) -> "ServerConfig":
        """Build a ``ServerConfig`` from a YAML or JSON file.

        Args:
            path: Configuration file path.

        Returns:
            Populated ``ServerConfig`` instance with relative paths resolved
            against the configuration file directory.
        """
        cfg, _ = _load_dataclass_config(
            cls,
            path,
            path_fields=(
                "stage1_checkpoint",
                "norm_stats_path",
                "stage2_checkpoint",
                "save_dir",
                "log_dir",
                "compile_cache_dir",
            ),
        )
        return cfg

    def validate(self) -> None:
        """Validate required fields and numeric bounds before server startup.

        Raises:
            ValueError: If required paths are missing or step counts are out of range.
        """
        if not self.stage1_checkpoint:
            raise ValueError("stage1_checkpoint must be set via config, CLI, or PIPER_RLT_STAGE1_CKPT.")
        if not self.norm_stats_path:
            raise ValueError("norm_stats_path must be set via config, CLI, or PIPER_RLT_NORM_STATS.")
        if not (1 <= self.stage1_num_steps <= 50):
            raise ValueError(f"stage1_num_steps must be in [1, 50], got {self.stage1_num_steps}")
        if not (1 <= self.stage2_num_steps <= 50):
            raise ValueError(f"stage2_num_steps must be in [1, 50], got {self.stage2_num_steps}")
        if self.exec_horizon < 1 or self.exec_horizon > 50:
            raise ValueError(f"exec_horizon must be in [1, 50], got {self.exec_horizon}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a plain dictionary.

        Returns:
            Dictionary copy of all configuration attributes.
        """
        return asdict(self)


@dataclass
class ClientConfig:
    """Configuration for the robot-side rollout and teleoperation client.

    Attributes:
        server_url: WebSocket endpoint of the GPU inference server.
        recv_timeout_s: Per-request WebSocket receive timeout in seconds.
        output_dir: Root directory where recorded episodes are saved.
        prompt: Language task prompt sent with each inference request.
        exec_horizon: Action chunk length executed per inference cycle.
        max_step_deg: Per-step (30 Hz) joint delta clamp in degrees during AI execution.
        policy_image_max_side: Longest image side in pixels sent to the GPU server.
        policy_jpeg_quality: JPEG compression quality (1-100) for policy images.
        opencv_threads: Thread cap for OpenCV image encode/decode operations.
        can_interface: SocketCAN interface name for the follower (student) arm.
        teacher_can_interface: SocketCAN interface name for the leader (teacher) arm.
        cameras: Mapping from camera role (``"front"``, ``"wrist"``) to device path.
        camera: Capture parameters (``width``, ``height``, ``fps``, ``jpeg_quality``).
        video_encoding: H.264 encoder parameters (``codec``, ``crf``, ``preset``, ``gop``).
        joint_limits_deg_mm: Seven ``[low, high]`` physical workspace limits (6 deg + 1 mm).
        safety: Motion safety limits (``return_home_deg_s``, ``return_home_gripper_m_s``,
            ``max_takeover_gap_deg``).
        teleop: Teleoperation CAN mode dictionary (e.g. ``{"control_mode": "move_js"}``).
        web_ui: Web dashboard settings (``enabled``, ``host``, ``port``).
    """

    server_url: str = field(default_factory=lambda: _env_str("PIPER_RLT_SERVER_URL", "ws://127.0.0.1:8001"))
    recv_timeout_s: float = 5.0
    output_dir: str = "./collected_data"
    prompt: str = DEFAULT_PROMPT
    stage1_num_steps: int = 10
    stage1_exec_horizon: int = 50
    stage2_num_steps: int | None = None
    exec_horizon: int = 10
    max_step_deg: float = 1.5
    policy_image_max_side: int = 224
    policy_jpeg_quality: int = 85
    opencv_threads: int = 1
    data_timeout_s: float = 1.0
    can_interface: str = "can-l-student"
    teacher_can_interface: str = "can-l-teacher"
    cameras: dict[str, str] = field(default_factory=lambda: {"front": "/dev/video0", "wrist": "/dev/video2"})
    camera: dict[str, Any] = field(
        default_factory=lambda: {
            "width": 640,
            "height": 480,
            "fps": 30,
            "fourcc": "MJPG",
            "buffers": 4,
            "jpeg_quality": 85,
            "exposure_auto_priority": 0,
        }
    )
    video_encoding: dict[str, Any] = field(
        default_factory=lambda: {"codec": "h264", "crf": 18, "preset": "veryfast", "gop": 2}
    )
    joint_limits_deg_mm: list[list[float]] = field(
        default_factory=lambda: [list(pair) for pair in DEFAULT_JOINT_LIMITS_DEG_MM]
    )
    safety: dict[str, float] = field(
        default_factory=lambda: {
            "return_home_deg_s": 25.0,
            "return_home_gripper_m_s": 0.04,
            "max_takeover_gap_deg": 15.0,
        }
    )
    teleop: dict[str, Any] = field(
        default_factory=lambda: {"control_mode": "move_js", "gripper_effort": 1000}
    )
    web_ui: dict[str, Any] = field(default_factory=lambda: {"enabled": True, "host": "0.0.0.0", "port": 8080})

    @classmethod
    def from_file(cls, path: str | Path) -> "ClientConfig":
        """Load a ``ClientConfig`` from a JSON or YAML file with per-section default merging.

        Args:
            path: Path to client configuration file.

        Returns:
            Populated ``ClientConfig`` instance.
        """
        defaults = cls()
        cfg, _ = _load_dataclass_config(cls, path, path_fields=("output_dir",))
        for section in ("camera", "video_encoding", "safety", "teleop", "web_ui"):
            merged = {**getattr(defaults, section), **getattr(cfg, section)}
            setattr(cfg, section, merged)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a plain dictionary.

        Returns:
            Dictionary copy of all configuration attributes.
        """
        return asdict(self)


@dataclass
class Stage2TrainConfig:
    """Hyperparameters for offline Stage 2 RLT Actor-Critic training.

    Attributes:
        features_file: Path to lossless raw-unit feature bundle (``stage2_raw_deg_mm_v2``).
        out_dir: Output directory for checkpoints, TensorBoard logs, and JSON summary.
        exp_name: Experiment identifier stored inside checkpoint metadata.
        gpu: Physical GPU index (or ``-1`` for CPU).
        seed: Random seed for stratified episode splitting and training.
        val_ratio: Fraction of episodes held out for validation (``0.0`` trains on all data).
        norm_mode: Action normalization mode (``"tight_10step"`` or ``"legacy_50step"``).
        arch: Stage 2 actor-critic architecture (``"rlt_mlp"`` or ``"residual_ln"``).
        mask_fail_ai_bc: If ``True``, mask non-intervention AI frames in failed episodes from BC loss.
        critic_steps: Total critic gradient updates.
        critic_warmup_steps: Critic-only warmup steps before enabling actor updates.
        critic_actor_ratio: Number of critic steps per actor update.
        batch_size: Minibatch size per gradient step.
        lr: AdamW learning rate for actor and critic.
        gamma: Discount factor over 10-step macro transitions.
        tau: Polyak target-critic update rate.
        q_weight: Actor Q-maximization loss coefficient.
        bc_weight: Actor behavior cloning regularization coefficient.
        ref_dropout: Probability of dropping ``ref_chunk`` during actor forward pass.
        fixed_std: Fixed Gaussian action standard deviation in normalized space.
        eval_interval: Critic step interval between validation evaluations.
        clamp_target_q: Clamp bootstrapped TD targets into ``[0, 1]``.
    """

    features_file: str = ""
    out_dir: str = "./runtime/stage2_out"
    exp_name: str = "stage2_rlt"
    gpu: int = 0
    seed: int = 1234
    val_ratio: float = 0.10
    norm_mode: str = "tight_10step"
    arch: str = "rlt_mlp"
    mask_fail_ai_bc: bool = False
    critic_steps: int = 8000
    critic_warmup_steps: int = 500
    critic_actor_ratio: int = 4
    batch_size: int = 256
    lr: float = 3e-4
    gamma: float = 0.96
    tau: float = 0.005
    q_weight: float = 0.10
    bc_weight: float = 5.0
    ref_dropout: float = 0.5
    fixed_std: float = 0.002
    eval_interval: int = 1000
    clamp_target_q: bool = True

    @classmethod
    def from_file(cls, path: str | Path) -> "Stage2TrainConfig":
        """Load a ``Stage2TrainConfig`` from a YAML or JSON file.

        Args:
            path: Configuration file path.

        Returns:
            Populated ``Stage2TrainConfig`` instance.
        """
        cfg, _ = _load_dataclass_config(cls, path, path_fields=("features_file", "out_dir"))
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a plain dictionary.

        Returns:
            Dictionary copy of all configuration attributes.
        """
        return asdict(self)


@dataclass
class OnlineLearnerConfig:
    """Configuration for the background single-GPU online Stage 2 RL learner.

    Attributes:
        gpu: Physical GPU index dedicated to online extraction and updates.
        work_dir: Persistent state directory for checkpoints, extracted episodes, and JSON logs.
        server_ws_url: WebSocket URL of the live inference server for atomic ``reload_stage2`` pushes.
        episodes_source: Local path or SSH spec (``user@host:/remote/collected_data``).
        ssh_identity_file: Optional private key path when ``episodes_source`` uses SSH.
        poll_interval_s: Polling period in seconds to detect newly completed episodes.
        stage1_checkpoint: Path to frozen Stage 1 checkpoint used to extract ``z_rl`` and ``ref_chunk``.
        norm_stats_path: Path to OpenPI ``norm_stats.json``.
        base_features_path: Path to initial offline raw-unit feature bundle.
        init_stage2_checkpoint: Initial Stage 2 checkpoint loaded on first startup.
        config_name: OpenPI model config identifier.
        num_steps: Denoising steps matching the Stage 2 policy (default ``5``).
        exec_horizon: Macro-step action chunk length.
        stride: Frame stride when sampling observations from recorded episodes.
        batch_size: Minibatch size for online RL gradient updates.
        lr: Fine-tuning learning rate for online critic/actor updates.
        gamma: Macro-step discount factor.
        tau: Target critic Polyak rate.
        q_weight: Actor Q-loss weight.
        bc_weight: Actor BC-loss weight.
        ref_dropout: Reference chunk dropout probability.
        fixed_std: Fixed Gaussian action standard deviation.
        utd_ratio: Critic updates per newly ingested transition.
        min_critic_steps: Minimum critic updates per online round.
        max_critic_steps: Maximum critic updates per online round.
        recent_frac_start: Initial replay sampling ratio drawn from newly collected episodes.
        recent_frac_end: Final replay sampling ratio after curriculum ramp.
        gate_max_step_deg: Safety gate upper bound on predicted per-step joint jump (degrees).
        gate_max_shift_deg: Safety gate upper bound on policy shift from previous round (degrees).
    """

    gpu: int = 3
    work_dir: str = "./runtime/online_stage2"
    server_ws_url: str = "ws://127.0.0.1:8010"
    episodes_source: str = "./collected_data"
    ssh_identity_file: str | None = None
    poll_interval_s: float = 5.0
    stage1_checkpoint: str = field(default_factory=lambda: _env_str("PIPER_RLT_STAGE1_CKPT", ""))
    norm_stats_path: str = field(default_factory=lambda: _env_str("PIPER_RLT_NORM_STATS", ""))
    base_features_path: str = ""
    init_stage2_checkpoint: str = ""
    config_name: str = "pi05_piper_shape_sorting"
    num_steps: int = 5
    exec_horizon: int = 10
    stride: int = 2
    batch_size: int = 256
    lr: float = 1.5e-4
    gamma: float = 0.96
    tau: float = 0.005
    q_weight: float = 0.10
    bc_weight: float = 5.0
    ref_dropout: float = 0.5
    fixed_std: float = 0.002
    utd_ratio: float = 1.5
    min_critic_steps: int = 160
    max_critic_steps: int = 640
    recent_frac_start: float = 0.15
    recent_frac_end: float = 0.50
    gate_max_step_deg: float = 4.5
    gate_max_shift_deg: float = 3.0

    @classmethod
    def from_file(cls, path: str | Path) -> "OnlineLearnerConfig":
        """Load an ``OnlineLearnerConfig`` from a YAML or JSON file.

        Args:
            path: Configuration file path.

        Returns:
            Populated ``OnlineLearnerConfig`` instance.
        """
        cfg, base = _load_dataclass_config(
            cls,
            path,
            path_fields=(
                "work_dir",
                "stage1_checkpoint",
                "norm_stats_path",
                "base_features_path",
                "init_stage2_checkpoint",
                "ssh_identity_file",
            ),
        )
        if ":" not in cfg.episodes_source or Path(cfg.episodes_source).drive:
            cfg.episodes_source = str(resolve_path(cfg.episodes_source, base_dir=base))
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a plain dictionary.

        Returns:
            Dictionary copy of all configuration attributes.
        """
        return asdict(self)
