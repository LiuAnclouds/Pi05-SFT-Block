"""Unit tests for per-request 10-step/5-step hot-switch routing and Stage 2 metadata validation."""
from __future__ import annotations

import pytest

from piper_deploy.models.stage2_checkpoint import validate_stage2_metadata
from piper_deploy.server.cli import build_parser as build_server_parser
from piper_deploy.server.runner import select_denoise_steps


def test_hotswitch_routing_rules() -> None:
    """Pure VLA uses 10 steps; active Stage 2 RL uses 5 steps; non-infer replay uses 5 steps."""
    # [s] Pure VLA -> 10 steps
    assert select_denoise_steps(op="infer", rlt_switch=False, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5) == 10
    # [b] / [n] RL active -> 5 steps
    assert select_denoise_steps(op="infer", rlt_switch=True, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5) == 5
    # rlt_switch=True but no Stage 2 loaded -> falls back to pure Stage 1 (10 steps)
    assert select_denoise_steps(op="infer", rlt_switch=True, has_stage2=False, stage1_num_steps=10, stage2_num_steps=5) == 10
    # Explicit per-request override
    assert select_denoise_steps(op="infer", rlt_switch=False, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5, explicit_steps=5) == 5
    # Non-infer replay extraction always uses Stage 2 steps (5)
    assert select_denoise_steps(op="extract_final", rlt_switch=False, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5) == 5


def test_hotswitch_rejects_invalid_steps() -> None:
    """Out-of-range denoising steps must raise ValueError."""
    with pytest.raises(ValueError):
        select_denoise_steps(op="infer", rlt_switch=False, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5, explicit_steps=0)
    with pytest.raises(ValueError):
        select_denoise_steps(op="infer", rlt_switch=False, has_stage2=True, stage1_num_steps=10, stage2_num_steps=5, explicit_steps=99)


def test_validate_stage2_metadata_catches_mismatches(tmp_path) -> None:
    """Metadata validation must catch arch, horizon, num_steps, and Stage 1 path mismatches."""
    s1 = tmp_path / "stage1_actor"
    s1.mkdir()
    good = {"arch": "rlt_mlp", "exec_horizon": 10, "num_steps": 5, "stage1_checkpoint": str(s1)}
    validate_stage2_metadata(good, ckpt_path="good.pt", expected_exec_horizon=10, expected_num_steps=5, expected_stage1_checkpoint=s1)

    with pytest.raises(ValueError, match="num_steps"):
        validate_stage2_metadata({**good, "num_steps": 10}, ckpt_path="bad.pt", expected_exec_horizon=10, expected_num_steps=5)

    with pytest.raises(ValueError, match="exec_horizon"):
        validate_stage2_metadata({**good, "exec_horizon": 20}, ckpt_path="bad.pt", expected_exec_horizon=10, expected_num_steps=5)

    with pytest.raises(ValueError, match="stage1_checkpoint"):
        validate_stage2_metadata(good, ckpt_path="bad.pt", expected_exec_horizon=10, expected_num_steps=5, expected_stage1_checkpoint=tmp_path / "other")

    # Explicit override allowed
    validate_stage2_metadata(
        good, ckpt_path="ok.pt", expected_exec_horizon=10, expected_num_steps=5, expected_stage1_checkpoint=tmp_path / "other", allow_stage1_mismatch=True
    )


def test_server_cli_supports_canonical_and_alias_stage2_steps() -> None:
    """Server CLI accepts --stage2-num-steps canonically and --num-steps as an alias."""
    parser = build_server_parser()
    assert parser.parse_args(["--stage2-num-steps", "5"]).stage2_num_steps == 5
    assert parser.parse_args(["--num-steps", "7"]).stage2_num_steps == 7
