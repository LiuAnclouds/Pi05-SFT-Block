from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from piper_deploy.config import _env_str, _load_dataclass_config, resolve_path


@dataclass
class Stage2TrainConfig:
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
        cfg, _ = _load_dataclass_config(cls, path, path_fields=("features_file", "out_dir"))
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OnlineLearnerConfig:
    gpu: int = 3
    work_dir: str = "./runtime/online_stage2"
    server_ws_url: str = "ws://127.0.0.1:8010"
    episodes_source: str = "./collected_data"
    ssh_identity_file: str | None = None
    poll_interval_s: float = 5.0
    stage1_checkpoint: str = field(default_factory=lambda: _env_str("PIPER_MODEL_CKPT", "", legacy="PIPER_RLT_STAGE1_CKPT"))
    norm_stats_path: str = field(default_factory=lambda: _env_str("PIPER_NORM_STATS", "", legacy="PIPER_RLT_NORM_STATS"))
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
        return asdict(self)
