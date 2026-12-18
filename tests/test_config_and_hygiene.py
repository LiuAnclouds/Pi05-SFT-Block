from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from piper_deploy.common.logging_utils import ColorLogFormatter, parse_log_level, setup_logging
import piper_deploy.config as deploy_config
from piper_deploy.config import ClientConfig, ServerConfig
from piper_rlt.config import OnlineLearnerConfig, Stage2TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = REPO_ROOT / "piper_deploy"

FORBIDDEN_PATTERNS = (
    r"/root/moonxkj",
    r"/content/rlt_work",
    r"172\.25\.100\.",
    r"219\.228\.144\.",
    r"sys\.path\.insert",
    r"rlt_3090_to_orangpi",
)

ALLOWED_DEPLOY_DEPS: dict[str, set[str]] = {
    "config": set(),
    "common": {"config", "common"},
    "transport": {"config", "common", "transport"},
    "models": {"config", "common", "models"},
    "server": {"config", "common", "transport", "models", "server"},
    "client": {"config", "common", "transport", "client"},
}


def extract_internal_targets(py_file: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    subpkgs: set[str] = set()
    forbidden_pkgs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ("piper_rlt", "piper_dagger"):
                    forbidden_pkgs.add(root)
                elif alias.name.startswith("piper_deploy."):
                    subpkgs.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("piper_rlt", "piper_dagger"):
                forbidden_pkgs.add(root)
            elif node.module.startswith("piper_deploy."):
                subpkgs.add(node.module.split(".")[1])
    return subpkgs, forbidden_pkgs


def test_no_hardcoded_host_paths_or_shell_wrappers() -> None:
    checked = 0
    for folder in ("piper_deploy", "piper_rlt", "configs", "integrations"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or path.suffix not in (".py", ".yaml", ".yml", ".json"):
                continue
            text = path.read_text(encoding="utf-8")
            checked += 1
            for pat in FORBIDDEN_PATTERNS:
                assert not re.search(pat, text), f"Forbidden pattern {pat!r} found in {path.relative_to(REPO_ROOT)}"
    assert checked >= 25
    assert not list(REPO_ROOT.rglob("*.sh")), "Opaque shell wrapper scripts must not exist in repository"


def test_strict_oneway_deploy_dag() -> None:
    assert not hasattr(deploy_config, "Stage2TrainConfig")
    assert not hasattr(deploy_config, "OnlineLearnerConfig")

    violations: list[str] = []
    for py_file in sorted(DEPLOY_ROOT.rglob("*.py")):
        rel = py_file.relative_to(DEPLOY_ROOT)
        if rel.name == "__init__.py" and len(rel.parts) == 1:
            continue
        owner = "config" if rel.parts[0] == "config.py" else rel.parts[0]
        assert owner in ALLOWED_DEPLOY_DEPS, f"Unclassified top-level module: {rel}"
        allowed = ALLOWED_DEPLOY_DEPS[owner]
        subpkgs, forbidden = extract_internal_targets(py_file)
        for bad in sorted(forbidden):
            violations.append(f"piper_deploy/{rel.as_posix()} imports training package {bad}")
        for target in sorted(subpkgs):
            if target not in allowed:
                violations.append(f"piper_deploy/{rel.as_posix()} imports forbidden layer piper_deploy.{target}")
    assert violations == [], "Import DAG violations:\n" + "\n".join(violations)


def test_lightweight_imports_avoid_heavy_deps() -> None:
    code = (
        "import sys; "
        "import piper_deploy.config, piper_deploy.common, piper_deploy.client, piper_deploy.client.keys, piper_rlt.config; "
        "loaded = [m for m in ('torch', 'websockets', 'flask', 'cv2', 'pyarrow') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_locked_pirlt_configs() -> None:
    srv = ServerConfig.from_file(REPO_ROOT / "configs" / "server.yaml")
    srv.validate()
    assert srv.stage1_num_steps == 10
    assert srv.stage2_num_steps == 5
    assert srv.exec_horizon == 10
    assert srv.stage2_checkpoint is not None

    cli = ClientConfig.from_file(REPO_ROOT / "configs" / "client.yaml")
    assert cli.stage1_num_steps == 10
    assert cli.stage1_exec_horizon == 50
    assert cli.exec_horizon == 10
    assert cli.max_step_deg == pytest.approx(1.5)

    s2 = Stage2TrainConfig.from_file(REPO_ROOT / "configs" / "stage2_offline.yaml")
    assert s2.arch == "rlt_mlp"
    assert s2.norm_mode == "tight_10step"
    assert s2.critic_steps == 8000
    assert s2.lr == pytest.approx(3e-4)
    assert s2.gamma == pytest.approx(0.96)
    assert s2.tau == pytest.approx(0.005)
    assert s2.q_weight == pytest.approx(0.10)
    assert s2.bc_weight == pytest.approx(5.0)
    assert s2.ref_dropout == pytest.approx(0.5)
    assert s2.fixed_std == pytest.approx(0.002)

    onl = OnlineLearnerConfig.from_file(REPO_ROOT / "configs" / "online_learner.yaml")
    assert onl.lr == pytest.approx(1.5e-4)
    assert onl.utd_ratio == pytest.approx(1.5)
    assert onl.min_critic_steps == 160
    assert onl.max_critic_steps == 640
    assert onl.gate_max_step_deg == pytest.approx(4.5)
    assert onl.gate_max_shift_deg == pytest.approx(3.0)

    s1 = yaml.safe_load((REPO_ROOT / "configs" / "stage1_rlt.yaml").read_text(encoding="utf-8"))
    assert s1["runner"]["max_steps"] == 5110
    assert s1["actor"]["global_batch_size"] == 128
    assert s1["actor"]["model"]["openpi"]["rlt_alpha"] == 0.0
    assert s1["actor"]["model"]["openpi"]["rlt_num_layers"] == 2
    assert s1["actor"]["model"]["openpi"]["rlt_num_heads"] == 8
    assert s1["actor"]["model"]["openpi"]["rlt_embed_dim"] == 2048


def test_english_logging_format_and_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_log_level("info") == logging.INFO
    with pytest.raises(ValueError, match="Invalid log level"):
        parse_log_level("VERBOSE")

    monkeypatch.setenv("NO_COLOR", "1")
    setup_logging("INFO")
    fmt = ColorLogFormatter()
    assert fmt.color is False
    rec = logging.LogRecord("piper_rlt.train", logging.INFO, __file__, 1, "Loaded config", (), None)
    rendered = fmt.format(rec)
    assert "\033[" not in rendered
    assert "| INFO     | train      | Loaded config" in rendered


@pytest.mark.parametrize(
    "module",
    [
        "piper_deploy.server.reload_cli",
        "piper_rlt.extract",
        "piper_rlt.offline_trainer",
        "piper_rlt.online_learner",
    ],
)
def test_training_and_reload_cli_help_and_version(module: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--log-level" in proc.stdout

    ver = subprocess.run(
        [sys.executable, "-m", module, "--version"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0
    assert "1.0.0" in ver.stdout
