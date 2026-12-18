from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import safetensors
import safetensors.torch
import torch

from piper_dagger.checkpoint import CheckpointMirror, export_deploy_checkpoint, pick_resume_file, read_reference_dtypes
from piper_dagger.config import DaggerTrainConfig, MonitorConfig
from piper_dagger.ema import AsyncCpuFp32Ema
from piper_dagger.indexing import build_index_pools_from_arrays, build_scheme_pools
from piper_dagger.logger import ColorLogFormatter, parse_log_level, setup_logging
from piper_dagger.sampling import InfiniteStratifiedBatchSampler, InfiniteUniformBatchSampler
from piper_dagger.schedules import ema_decay_at_step, lr_at_step
from piper_deploy.config import ClientConfig, ServerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DAGGER_PKG = REPO_ROOT / "piper_dagger"

# 冻结的黄金基线值（从原始 train_dagger_sft.py 实测采集，保证重构零数值漂移）
GOLDEN_LR_A = {
    0: 7.5e-08,
    1: 1.5e-07,
    199: 1.5e-05,
    200: 1.4999999999999999e-05,
    201: 1.499999977506153e-05,
    1767: 1.4455157746158505e-05,
    6184: 8.425112073168588e-06,
    12368: 1.5000002249384704e-06,
    12369: 1.5e-06,
}

GOLDEN_LR_B = {
    0: 7.5e-08,
    1: 1.5e-07,
    199: 1.5e-05,
    200: 1.4999999999999999e-05,
    201: 1.4999999842483793e-05,
    2106: 1.4435809031608867e-05,
    7371: 8.3958128245384e-06,
    14741: 1.5000001575162055e-06,
    14742: 1.5e-06,
}

GOLDEN_EMA_DECAY = {
    0: 0.1,
    1: 0.18181818181818182,
    10: 0.55,
    889: 0.9899888765294772,
    890: 0.99,
    891: 0.99,
    5000: 0.99,
}

GOLDEN_UNIFORM_FIRST5 = [
    [94, 41, 76, 34, 42, 26, 99, 90],
    [15, 61, 7, 12, 86, 6, 95, 1],
    [10, 25, 79, 77, 31, 91, 21, 45],
    [80, 81, 54, 62, 9, 56, 38, 8],
    [19, 28, 96, 30, 89, 52, 69, 37],
]

GOLDEN_STRATIFIED_FIRST5 = [
    [5, 102, 129, 3, 134, 0, 20, 115],
    [18, 139, 118, 146, 26, 28, 10, 140],
    [108, 110, 149, 25, 8, 127, 15, 29],
    [144, 138, 13, 12, 16, 122, 6, 101],
    [148, 19, 4, 2, 125, 119, 124, 21],
]

FORBIDDEN_PATTERNS = (
    r"/root/moonxkj",
    r"/content/rlt_work",
    r"172\.25\.100\.",
    r"219\.228\.144\.",
    r"sys\.path\.insert",
    r"dagger-sft-a100",
    r"gpu-a100-80g",
)

DAGGER_ALLOWED_DEPS: dict[str, set[str]] = {
    "config": set(),
    "logger": set(),
    "schedules": set(),
    "indexing": set(),
    "sampling": set(),
    "ema": set(),
    "checkpoint": {"logger"},
    "monitor": {"config", "logger"},
    "trainer": {"config", "logger", "indexing", "sampling", "schedules", "ema", "checkpoint"},
    "cli": {"config", "logger", "trainer", "monitor"},
}


def test_schedules_match_golden_baseline() -> None:
    for step, expected in GOLDEN_LR_A.items():
        assert lr_at_step(step, 1.5e-5, 1.5e-6, 200, 12369) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    for step, expected in GOLDEN_LR_B.items():
        assert lr_at_step(step, 1.5e-5, 1.5e-6, 200, 14742) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    for step, expected in GOLDEN_EMA_DECAY.items():
        assert ema_decay_at_step(step, 0.99) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_samplers_match_golden_and_resume_deterministically() -> None:
    u_sampler = InfiniteUniformBatchSampler(np.arange(100), micro_bs=8, seed=42, start_micro_step=0)
    u_it = iter(u_sampler)
    first5_u = [next(u_it) for _ in range(5)]
    assert first5_u == GOLDEN_UNIFORM_FIRST5
    next3_u = [next(u_it) for _ in range(3)]
    u_resumed = iter(InfiniteUniformBatchSampler(np.arange(100), micro_bs=8, seed=42, start_micro_step=5))
    assert [next(u_resumed) for _ in range(3)] == next3_u

    s_sampler = InfiniteStratifiedBatchSampler(
        pool_iv=np.arange(30), pool_anchor=np.arange(100, 150), micro_bs=8, seed=42, start_micro_step=0
    )
    s_it = iter(s_sampler)
    first5_s = [next(s_it) for _ in range(5)]
    assert first5_s == GOLDEN_STRATIFIED_FIRST5
    for batch in first5_s:
        n_iv = sum(1 for x in batch if x < 30)
        n_an = sum(1 for x in batch if x >= 100)
        assert n_iv == 4 and n_an == 4
    next3_s = [next(s_it) for _ in range(3)]
    s_resumed = iter(
        InfiniteStratifiedBatchSampler(
            pool_iv=np.arange(30), pool_anchor=np.arange(100, 150), micro_bs=8, seed=42, start_micro_step=5
        )
    )
    assert [next(s_resumed) for _ in range(3)] == next3_s


@pytest.mark.parametrize(
    ("seg_len", "expected_kept"),
    [
        (49, 0),
        (50, 1),
        (51, 2),
        (100, 51),
    ],
)
def test_strict_h50_interior_intervention_boundaries(seg_len: int, expected_kept: int) -> None:
    # 在 200 帧 rescued episode 内部插入长度为 seg_len 的人工介入段，检验 H=50 边界条件
    ep_len = 200
    ep_arr = np.zeros(ep_len, dtype=np.int64)
    fr_arr = np.arange(ep_len, dtype=np.int64)
    iv_arr = np.zeros(ep_len, dtype=np.float32)
    iv_arr[10 : 10 + seg_len] = 1.0

    pools = build_index_pools_from_arrays(ep_arr, fr_arr, iv_arr, {0: "old_313"}, action_horizon=50)
    assert len(pools["iv_strict50"]) == expected_kept
    assert pools["excluded_rescued_noniv"] == ep_len - seg_len
    assert pools["excluded_iv_cross"] == seg_len - expected_kept


def test_index_pool_routing_and_tail_padding_and_schemes() -> None:
    # 4 条轨迹：0=orig_sft_60(60帧), 1=new_vla纯自动(40帧), 2=old_313纯自动(30帧), 3=old_313尾部介入(100帧, 后50帧为介入)
    ep_arr = np.concatenate([np.full(60, 0), np.full(40, 1), np.full(30, 2), np.full(100, 3)])
    fr_arr = np.concatenate([np.arange(60), np.arange(40), np.arange(30), np.arange(100)])
    iv_arr = np.zeros(len(ep_arr), dtype=np.float32)
    iv_arr[-50:] = 1.0  # episode 3 尾部 50 帧全部介入 -> min(local_t+50, L) 全为 True，50 帧全部保留
    ep_source = {0: "orig_sft_60", 1: "new_vla", 2: "old_313", 3: "old_313"}

    pools = build_index_pools_from_arrays(ep_arr, fr_arr, iv_arr, ep_source, action_horizon=50)
    assert len(pools["orig_demo"]) == 60
    assert len(pools["pure_auto_new"]) == 40
    assert len(pools["pure_auto_old"]) == 30
    assert len(pools["iv_strict50"]) == 50
    assert pools["excluded_rescued_noniv"] == 50
    assert pools["excluded_iv_cross"] == 0

    sp_a, sum_a, eff_a = build_scheme_pools(pools, "A")
    assert eff_a == 110 and len(sp_a["human"]) == 110 and sum_a["excluded_pure_auto"] == 70
    sp_b, sum_b, eff_b = build_scheme_pools(pools, "B")
    assert eff_b == 180 and len(sp_b["iv"]) == 50 and len(sp_b["anchor"]) == 130 and sum_b["mode"] == "IWR_50_50_stratified"


def test_async_cpu_fp32_ema_matches_sync_reference() -> None:
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(8, 6), torch.nn.Linear(6, 4))
    ema = AsyncCpuFp32Ema(model)
    sync_ref = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}

    for step in range(1, 6):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        d = ema_decay_at_step(step, 0.99)
        ema.wait_before_opt_step()
        ema.schedule_update(d)
        for k, v in model.state_dict().items():
            sync_ref[k].mul_(d).add_(v.detach().to(torch.float32), alpha=1.0 - d)
    ema.flush()
    for k, ref_t in sync_ref.items():
        torch.testing.assert_close(ema.ema_cpu[k], ref_t, rtol=1e-6, atol=1e-6)


def test_checkpoint_export_and_optional_mirror(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    base_sd = {"w_bf16": torch.ones(4, 4, dtype=torch.bfloat16), "b_f32": torch.zeros(4, dtype=torch.float32)}
    safetensors.torch.save_file(base_sd, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text('{"pi05": true}', encoding="utf-8")
    ns_src = tmp_path / "norm_stats.json"
    ns_src.write_text('{"norm_stats": {}}', encoding="utf-8")

    dtypes = read_reference_dtypes(base_dir)
    assert dtypes == {"w_bf16": torch.bfloat16, "b_f32": torch.float32}

    ema_cpu = {"w_bf16": torch.full((4, 4), 2.5, dtype=torch.float32), "b_f32": torch.full((4,), -1.0, dtype=torch.float32)}
    out_dir = tmp_path / "out_ep1"
    export_deploy_checkpoint(ema_cpu, dtypes, base_dir, ns_src, out_dir, {"epoch": 1})

    with safetensors.safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        assert f.get_tensor("w_bf16").dtype == torch.bfloat16
        assert f.get_tensor("b_f32").dtype == torch.float32
    assert (out_dir / "norm_stats.json").is_file()
    assert (out_dir / "local" / "piper_shape_sorting_combined_openpi_v21" / "norm_stats.json").is_file()
    assert json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))["epoch"] == 1

    mirror_root = tmp_path / "mirror"
    mirror = CheckpointMirror(mirror_root)
    assert mirror.mirror_tree(out_dir, "epoch_1") is True
    assert (mirror_root / "epoch_1" / "model.safetensors").is_file()

    dummy_resume = tmp_path / "latest_resume.pt"
    dummy_resume.write_bytes(b"x" * 2048)
    assert mirror.mirror_resume_rotating(dummy_resume, step=1767, epoch_tag=1) is True
    assert pick_resume_file(tmp_path / "missing_local.pt", mirror_root, min_bytes=1024) == (
        mirror_root / "resume_ep1_step_001767.pt"
    )


def test_locked_dagger_configs_and_explicit_null(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAGGER_MIRROR_DIR", "/ambient/should_not_override_null")
    cfg_a = DaggerTrainConfig.from_file(REPO_ROOT / "configs" / "scheme_a_hgdagger.yaml")
    cfg_a.validate()
    assert cfg_a.scheme == "A"
    assert cfg_a.mirror_dir is None
    assert cfg_a.lr == pytest.approx(1.5e-5)
    assert cfg_a.min_lr == pytest.approx(1.5e-6)
    assert cfg_a.warmup_steps == 200
    assert cfg_a.global_batch_size == 64 and cfg_a.micro_batch_size == 64
    assert cfg_a.ema_decay == pytest.approx(0.99)
    assert cfg_a.epochs == 7 and cfg_a.action_horizon == 50

    cfg_b = DaggerTrainConfig.from_file(REPO_ROOT / "configs" / "scheme_b_iwr_sirius.yaml")
    cfg_b.validate()
    assert cfg_b.scheme == "B" and cfg_b.mirror_dir is None

    srv = ServerConfig.from_file(REPO_ROOT / "configs" / "serve_dagger.yaml")
    srv.validate()
    assert srv.stage2_checkpoint is None
    assert srv.stage1_num_steps == 10

    cli = ClientConfig.from_file(REPO_ROOT / "configs" / "client_dagger.yaml")
    assert cli.stage1_num_steps == 10 and cli.stage1_exec_horizon == 50 and cli.max_step_deg == pytest.approx(1.5)

    mon = MonitorConfig.from_file(REPO_ROOT / "configs" / "monitor.yaml")
    assert set(mon.targets.keys()) == {"A", "B"}
    assert mon.targets["A"].backend == "local"

    manifest = json.loads((REPO_ROOT / "data" / "dagger_source_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["episodes"]) == 377


def test_dagger_layered_dag_and_hygiene() -> None:
    violations: list[str] = []
    for py_file in sorted(DAGGER_PKG.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        owner = py_file.stem
        assert owner in DAGGER_ALLOWED_DEPS, f"Unclassified piper_dagger module: {owner}"
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("piper_dagger."):
                target = node.module.split(".")[1]
                if target not in DAGGER_ALLOWED_DEPS[owner]:
                    violations.append(f"{owner} imports forbidden piper_dagger.{target}")
    assert violations == [], "\n".join(violations)

    for folder in ("piper_dagger", "piper_deploy", "configs", "integrations"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or path.suffix not in (".py", ".yaml", ".yml", ".json"):
                continue
            text = path.read_text(encoding="utf-8")
            for pat in FORBIDDEN_PATTERNS:
                assert not re.search(pat, text), f"Forbidden pattern {pat!r} found in {path.relative_to(REPO_ROOT)}"
    assert not list(REPO_ROOT.rglob("*.sh"))
    assert not list(REPO_ROOT.rglob("*.ps1"))


def test_dagger_cli_help_version_and_monitor_snapshot() -> None:
    env = {**os.environ, "NO_COLOR": "1"}
    for func in ("train_main", "monitor_main"):
        proc = subprocess.run(
            [sys.executable, "-c", f"from piper_dagger.cli import {func}; {func}(['--version'])"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0 and "1.0.0" in proc.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "piper_dagger.cli", "--config", "does_not_exist.yaml"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad.returncode == 2
    assert "Configuration error" in bad.stderr
    assert "\033[" not in bad.stderr

    snap = subprocess.run(
        [
            sys.executable,
            "-c",
            "from piper_dagger.cli import monitor_main; monitor_main(['--config', 'configs/monitor.yaml', '--scheme', 'A', '--once'])",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert snap.returncode == 0, snap.stderr
    assert "SCHEME A" in snap.stdout

    assert parse_log_level("ok") == 25
    with pytest.raises(ValueError, match="Invalid log level"):
        parse_log_level("TRACE")
    setup_logging("INFO", color=False)
    rec = logging.LogRecord("piper_dagger.trainer", logging.INFO, __file__, 1, "Ready", (), None)
    assert "| INFO     | trainer    | Ready" in ColorLogFormatter(color=False).format(rec)
