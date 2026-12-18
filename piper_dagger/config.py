from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Sequence

import yaml


def resolve_path(value: str | Path | None, *, base_dir: Path | None = None) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(expanded)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    data = json.loads(text) if cfg_path.suffix.lower() == ".json" else (yaml.safe_load(text) or {})
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {cfg_path}, got {type(data).__name__}")
    return data


def env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val is not None and val.strip() != "" else default


def env_opt_str(name: str, default: str | None) -> str | None:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    return val


@dataclass
class DaggerTrainConfig:
    scheme: str = "A"
    model_name: str = "pi05_piper_shape_sorting"
    ckpt_dir: str = field(default_factory=lambda: env_str("DAGGER_BASE_CKPT", "./checkpoints/base_pi05_29999_bf16"))
    norm_stats: str = field(default_factory=lambda: env_str("DAGGER_NORM_STATS", "./data/norm_stats_epoch7.json"))
    manifest: str = field(default_factory=lambda: env_str("DAGGER_MANIFEST", "./data/dagger_source_manifest.json"))
    datasets_home: str | None = field(default_factory=lambda: env_opt_str("HF_LEROBOT_HOME", "./datasets"))
    repo_id: str = "local/piper_shape_sorting_dagger_v21"
    work_dir: str = "./runtime/dagger_work"
    output_dir: str = "./runtime/dagger_runs/schemeA"
    mirror_dir: str | None = field(default_factory=lambda: env_opt_str("DAGGER_MIRROR_DIR", None))
    sync_resume_mirror_epochs: list[int] = field(default_factory=lambda: [2, 4, 6])

    # 锁定实验超参数（与实机已验证的 Scheme A / Scheme B 训练严格一致）
    action_horizon: int = 50
    epochs: int = 7
    micro_batch_size: int = 64
    global_batch_size: int = 64
    lr: float = 1.5e-5
    min_lr: float = 1.5e-6
    warmup_steps: int = 200
    weight_decay: float = 1e-10
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    clip_grad: float = 1.0
    ema_decay: float = 0.99
    torch_compile: bool = False
    log_every: int = 5
    num_workers: int = 6
    seed: int = 42
    resume: bool = False
    smoke_steps: int = 0
    expected_pool_counts: dict[str, int] | None = field(
        default_factory=lambda: {
            "orig_demo": 65401,
            "pure_auto_new": 4530,
            "pure_auto_old": 17134,
            "iv_strict50": 47664,
        }
    )

    @classmethod
    def from_file(cls, path: str | Path) -> "DaggerTrainConfig":
        cfg_path = Path(path).resolve()
        raw = load_yaml_mapping(cfg_path)
        valid = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw.keys()) - valid)
        if unknown:
            raise ValueError(f"Unknown configuration keys in {cfg_path.name}: {', '.join(unknown)}")
        cfg = cls(**raw)
        base = cfg_path.parent
        path_fields: Sequence[str] = (
            "ckpt_dir",
            "norm_stats",
            "manifest",
            "datasets_home",
            "work_dir",
            "output_dir",
            "mirror_dir",
        )
        for attr in path_fields:
            val = getattr(cfg, attr)
            if val is not None and str(val).strip() != "":
                setattr(cfg, attr, str(resolve_path(val, base_dir=base)))
        return cfg

    def validate(self) -> None:
        if self.scheme not in ("A", "B"):
            raise ValueError(f"scheme must be 'A' or 'B', got {self.scheme!r}")
        if self.micro_batch_size <= 0 or self.global_batch_size <= 0:
            raise ValueError("micro_batch_size and global_batch_size must be positive")
        if self.global_batch_size % self.micro_batch_size != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be divisible by micro_batch_size ({self.micro_batch_size})"
            )
        if self.scheme == "B" and self.micro_batch_size % 2 != 0:
            raise ValueError(f"Scheme B requires even micro_batch_size for 50:50 stratification, got {self.micro_batch_size}")
        if self.action_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {self.action_horizon}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise ValueError(f"Invalid learning rate range: lr={self.lr}, min_lr={self.min_lr}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")

    @property
    def grad_accum_steps(self) -> int:
        return self.global_batch_size // self.micro_batch_size

    @property
    def scheme_label(self) -> str:
        if self.scheme == "B":
            return "Scheme B - IWR + SiriuS (50:50)"
        return "Scheme A - Classic HG-DAgger (Pure Human)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MonitorTargetConfig:
    scheme: str = "A"
    title: str = "SCHEME A - Classic HG-DAgger (Pure Human)"
    accent: str = "bright_magenta"
    bar_style: str = "bright_magenta"
    status_file: str = "./runtime/dagger_work/status_schemeA.json"
    backend: str = "local"
    colab_session: str | None = None
    display_dir: str = "./runtime/dagger_runs/schemeA"
    default_steps_per_ep: int = 1767
    default_total_steps: int = 12369


@dataclass
class MonitorConfig:
    interval_s: float = 0.5
    targets: dict[str, MonitorTargetConfig] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "MonitorConfig":
        cfg_path = Path(path).resolve()
        raw = load_yaml_mapping(cfg_path)
        interval_s = float(raw.get("interval_s", 0.5))
        base = cfg_path.parent
        targets: dict[str, MonitorTargetConfig] = {}
        raw_targets = raw.get("targets", {})
        if not isinstance(raw_targets, dict) or not raw_targets:
            raise ValueError(f"Monitor config {cfg_path.name} must define a non-empty 'targets' mapping")
        valid_t = set(MonitorTargetConfig.__dataclass_fields__)
        for key, item in raw_targets.items():
            if not isinstance(item, dict):
                raise ValueError(f"Monitor target {key!r} must be a mapping")
            t = MonitorTargetConfig(**{k: v for k, v in item.items() if k in valid_t})
            if t.backend == "local" and t.status_file:
                t.status_file = str(resolve_path(t.status_file, base_dir=base))
            targets[str(key)] = t
        return cls(interval_s=interval_s, targets=targets)
