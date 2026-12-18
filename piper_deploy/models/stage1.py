"""Frozen OpenPI Pi0.5 Stage 1 VLA loader isolated from the rest of the package."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def load_stage1_vla(
    checkpoint: str | Path,
    norm_stats: str | Path,
    *,
    config_name: str = "pi05_piper_shape_sorting",
    num_steps: int = 5,
    device: str = "cuda:0",
    use_compile: bool = True,
) -> Any:
    """Load the frozen OpenPI Pi0.5 Stage 1 VLA model (with RLT encoder) via RLinf.

    Args:
        checkpoint: Directory or file path of the Stage 1 actor checkpoint.
        norm_stats: Path to OpenPI ``norm_stats.json``.
        config_name: OpenPI model configuration identifier.
        num_steps: Default flow-matching denoising steps stored on the model config.
        device: Target PyTorch device string (e.g. ``"cuda:0"``).
        use_compile: Whether to enable OpenPI internal ``torch.compile`` hooks.

    Returns:
        Frozen eval-mode OpenPI VLA model placed on ``device`` with float32 ``rlt_module``.
    """
    from omegaconf import OmegaConf
    import torch
    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.create(
        {
            "precision": "bf16",
            "model_type": "openpi",
            "is_lora": False,
            "model_path": str(checkpoint),
            "num_action_chunks": 50,
            "action_dim": 7,
            "add_value_head": False,
            "num_steps": int(num_steps),
            "prefix": {"pool": "rlt_token", "image_only": False},
            "openpi_data": {
                "repo_id": "local/piper_shape_sorting_combined_openpi_v21",
                "norm_stats_path": str(norm_stats),
            },
            "openpi": {
                "embed_dtype": "bf16",
                "task": "eval",
                "config_name": config_name,
                "num_images_in_input": 2,
                "train_expert_only": False,
                "noise_method": "flow_noise",
                "noise_params": [0.16, 0.12, 200],
                "joint_logprob": True,
                "detach_critic_input": True,
                "action_horizon": 50,
                "action_chunk": 50,
                "action_env_dim": 7,
                "num_steps": int(num_steps),
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "max_token_len": 200,
                "discrete_state_input": True,
                "state_indices": [],
                "torch_compile": bool(use_compile),
                "sample_compile": False,
                "use_rlt": True,
                "rlt_alpha": 0.0,
                "rlt_input_dim": 2048,
                "rlt_embed_dim": 2048,
                "rlt_prefix_seq_len": 1024,
                "rlt_num_layers": 2,
                "rlt_num_heads": 8,
                "rlt_mlp_ratio": 4.0,
                "rlt_use_mask": True,
            },
        }
    )
    model = get_model(cfg).to(device=device)
    if getattr(model, "rlt_module", None) is not None:
        model.rlt_module = model.rlt_module.to(device=device, dtype=torch.float32)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
