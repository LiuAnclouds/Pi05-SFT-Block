"""Canonical Stage 2 checkpoint contract: metadata validation, atomic save, and load.

Owning both save and load in one module guarantees that offline training,
online RL fine-tuning, and multi-GPU serving agree on exact checkpoint keys
and normalizer serialization without duplicating payload code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from piper_deploy.common.normalizer import ActionNormalizer


def validate_stage2_metadata(
    meta: dict[str, Any],
    *,
    ckpt_path: str | Path,
    expected_exec_horizon: int,
    expected_num_steps: int,
    expected_stage1_checkpoint: str | Path | None = None,
    allow_stage1_mismatch: bool = False,
    allowed_arches: tuple[str, ...] = ("rlt_mlp",),
) -> None:
    """Validate Stage 2 checkpoint metadata against active serving or training settings.

    Args:
        meta: Checkpoint ``"meta"`` dictionary.
        ckpt_path: Path string used in diagnostic messages.
        expected_exec_horizon: Active ``exec_horizon``.
        expected_num_steps: Active Stage 2 denoising ``num_steps``.
        expected_stage1_checkpoint: Active Stage 1 checkpoint path (optional).
        allow_stage1_mismatch: Skip strict Stage 1 path equality when ``True``.
        allowed_arches: Permitted architecture identifiers.

    Raises:
        ValueError: If architecture, horizon, denoising steps, or Stage 1 path mismatch.
    """
    arch = str(meta.get("arch", "rlt_mlp"))
    if arch not in allowed_arches:
        raise ValueError(f"Unsupported Stage 2 arch in {ckpt_path}: {arch!r} (expected one of {allowed_arches})")

    if "exec_horizon" in meta and int(meta["exec_horizon"]) != int(expected_exec_horizon):
        raise ValueError(
            f"Stage 2 exec_horizon mismatch: ckpt={meta['exec_horizon']} != expected={expected_exec_horizon}"
        )
    if "num_steps" in meta and int(meta["num_steps"]) != int(expected_num_steps):
        raise ValueError(
            f"Stage 2 num_steps mismatch: ckpt={meta['num_steps']} != expected={expected_num_steps}"
        )
    ckpt_s1 = meta.get("stage1_checkpoint")
    if ckpt_s1 and expected_stage1_checkpoint and not allow_stage1_mismatch:
        if Path(str(ckpt_s1)).resolve() != Path(str(expected_stage1_checkpoint)).resolve():
            raise ValueError(
                f"Stage 2 stage1_checkpoint mismatch: ckpt={ckpt_s1} != expected={expected_stage1_checkpoint}"
            )


def save_stage2_checkpoint(
    out_path: str | Path,
    *,
    policy: Any,
    normalizer: ActionNormalizer,
    exp_name: str,
    arch: str,
    step: int,
    exec_horizon: int,
    num_steps: int,
    stage1_checkpoint: str | Path,
    args_meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically serialize a Stage 2 checkpoint with its normalizer and compatibility metadata.

    Writes to a sibling ``.pt.tmp`` file before calling ``os.replace`` so concurrent
    inference hot-reloads never observe a partially written checkpoint.

    Args:
        out_path: Target ``.pt`` file path.
        policy: Trained Stage 2 policy module exposing ``state_dict()``.
        normalizer: Fitted :class:`ActionNormalizer` embedded into metadata.
        exp_name: Human-readable run or online version tag.
        arch: Architecture name (``"rlt_mlp"`` or ``"residual_ln"``).
        step: Total critic gradient updates completed.
        exec_horizon: Macro-step action chunk length.
        num_steps: Stage 1 denoising steps used to extract training ``ref_chunk``.
        stage1_checkpoint: Path to the frozen Stage 1 checkpoint used during extraction.
        args_meta: Optional hyperparameter dictionary (e.g., ``{"fixed_std": 0.002}``).

    Returns:
        Resolved output ``Path``.
    """
    import torch

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": policy.state_dict(),
        "meta": {
            "exp_name": str(exp_name),
            "arch": str(arch),
            "step": int(step),
            "exec_horizon": int(exec_horizon),
            "num_steps": int(num_steps),
            "stage1_checkpoint": str(stage1_checkpoint),
            "stage2_normalizer": normalizer.to_dict(),
            "args": dict(args_meta or {}),
        },
    }
    tmp = dest.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)
    return dest


def load_stage2_checkpoint(
    ckpt_path: str | Path,
    *,
    fallback_normalizer: ActionNormalizer,
    exec_horizon: int,
    expected_num_steps: int,
    expected_stage1_checkpoint: str | Path | None = None,
    allow_stage1_mismatch: bool = False,
    allowed_arches: tuple[str, ...] = ("rlt_mlp",),
    device: str = "cuda:0",
) -> tuple[Any, ActionNormalizer, dict[str, Any]]:
    """Load, validate, and move a Stage 2 policy checkpoint to ``device``.

    Args:
        ckpt_path: Path to Stage 2 ``.pt`` checkpoint.
        fallback_normalizer: Used only when older checkpoints omit ``stage2_normalizer``.
        exec_horizon: Expected macro-step horizon.
        expected_num_steps: Expected Stage 2 denoising steps.
        expected_stage1_checkpoint: Expected Stage 1 checkpoint path.
        allow_stage1_mismatch: Skip strict Stage 1 path equality when ``True``.
        allowed_arches: Permitted architectures (default ``("rlt_mlp",)`` for serving).
        device: Target PyTorch device string.

    Returns:
        Tuple ``(policy_eval, normalizer, meta_dict)``.

    Raises:
        FileNotFoundError: If ``ckpt_path`` does not exist.
        ValueError: If metadata fails validation.
    """
    import torch
    from piper_deploy.models.stage2 import build_stage2_policy

    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {path}")

    ckpt_obj = torch.load(str(path), map_location="cpu", weights_only=False)
    meta = ckpt_obj.get("meta", {}) if isinstance(ckpt_obj, dict) else {}
    state_dict = ckpt_obj["model"] if (isinstance(ckpt_obj, dict) and "model" in ckpt_obj) else ckpt_obj

    if isinstance(meta, dict):
        validate_stage2_metadata(
            meta,
            ckpt_path=path,
            expected_exec_horizon=exec_horizon,
            expected_num_steps=expected_num_steps,
            expected_stage1_checkpoint=expected_stage1_checkpoint,
            allow_stage1_mismatch=allow_stage1_mismatch,
            allowed_arches=allowed_arches,
        )

    arch = str(meta.get("arch", "rlt_mlp")) if isinstance(meta, dict) else "rlt_mlp"
    args_meta = meta.get("args", {}) if isinstance(meta, dict) else {}
    fixed_std = float(args_meta.get("fixed_std", 0.002))

    s2_norm_dict = meta.get("stage2_normalizer") if isinstance(meta, dict) else None
    normalizer = (
        ActionNormalizer.from_dict(s2_norm_dict)
        if isinstance(s2_norm_dict, dict)
        else fallback_normalizer
    )

    policy = build_stage2_policy(arch, exec_horizon=exec_horizon, fixed_std=fixed_std)
    policy.load_state_dict(state_dict, strict=True)
    policy = policy.to(device=device, dtype=torch.float32).eval()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return policy, normalizer, dict(meta) if isinstance(meta, dict) else {}
