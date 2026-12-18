from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from piper_deploy.common.logging_utils import ColorLogFormatter, parse_log_level, setup_logging
import piper_deploy.config as deploy_config
from piper_deploy.config import ClientConfig, ServerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "piper_deploy"

FORBIDDEN_PATTERNS = (
    r"/root/moonxkj",
    r"/content/rlt_work",
    r"172\.25\.100\.",
    r"219\.228\.144\.",
    r"sys\.path\.insert",
    r"rlt_3090_to_orangpi",
)

ALLOWED_SUBPKG_DEPS: dict[str, set[str]] = {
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
    for folder in ("piper_deploy", "configs", "integrations"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or path.suffix not in (".py", ".yaml", ".yml", ".json"):
                continue
            text = path.read_text(encoding="utf-8")
            checked += 1
            for pat in FORBIDDEN_PATTERNS:
                assert not re.search(pat, text), f"Forbidden pattern {pat!r} found in {path.relative_to(REPO_ROOT)}"
    assert checked >= 20
    assert not list(REPO_ROOT.rglob("*.sh")), "Opaque shell wrapper scripts must not exist in repository"


def test_strict_layered_import_dag_and_neutral_boundary() -> None:
    assert not hasattr(deploy_config, "Stage2TrainConfig")
    assert not hasattr(deploy_config, "OnlineLearnerConfig")

    violations: list[str] = []
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PKG_ROOT)
        if rel.name == "__init__.py" and len(rel.parts) == 1:
            continue
        owner = "config" if rel.parts[0] == "config.py" else rel.parts[0]
        assert owner in ALLOWED_SUBPKG_DEPS, f"Unclassified top-level module: {rel}"
        allowed = ALLOWED_SUBPKG_DEPS[owner]
        subpkgs, forbidden = extract_internal_targets(py_file)
        for bad in sorted(forbidden):
            violations.append(f"{rel.as_posix()} imports training package {bad}")
        for target in sorted(subpkgs):
            if target not in allowed:
                violations.append(f"{rel.as_posix()} imports forbidden layer piper_deploy.{target}")
    assert violations == [], "Import DAG violations:\n" + "\n".join(violations)


def test_lightweight_imports_avoid_heavy_deps() -> None:
    code = (
        "import sys; "
        "import piper_deploy.config, piper_deploy.common, piper_deploy.client, piper_deploy.client.keys; "
        "loaded = [m for m in ('torch', 'websockets', 'flask', 'cv2', 'pyarrow') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_locked_deployment_defaults_and_explicit_null(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPER_STAGE2_CKPT", "/some/env/stage2.pt")
    srv = ServerConfig.from_file(REPO_ROOT / "configs" / "server.yaml")
    srv.validate()
    assert srv.stage1_num_steps == 10
    assert srv.stage2_num_steps == 5
    assert srv.exec_horizon == 10
    assert srv.stage2_checkpoint is None

    cli = ClientConfig.from_file(REPO_ROOT / "configs" / "client.yaml")
    assert cli.stage1_num_steps == 10
    assert cli.stage1_exec_horizon == 50
    assert cli.exec_horizon == 10
    assert cli.max_step_deg == pytest.approx(1.5)
    assert len(cli.joint_limits_deg_mm) == 7


def test_english_logging_format_and_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_log_level("info") == logging.INFO
    with pytest.raises(ValueError, match="Invalid log level"):
        parse_log_level("VERBOSE")

    monkeypatch.setenv("NO_COLOR", "1")
    setup_logging("INFO")
    fmt = ColorLogFormatter()
    assert fmt.color is False
    rec = logging.LogRecord("piper_deploy.server", logging.INFO, __file__, 1, "Loaded config", (), None)
    rendered = fmt.format(rec)
    assert "\033[" not in rendered
    assert "| INFO     | server     | Loaded config" in rendered


def test_reload_cli_help_and_invalid_level() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "piper_deploy.server.reload_cli", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--checkpoint" in proc.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "piper_deploy.server.reload_cli", "--checkpoint", "x.pt", "--log-level", "NOPE"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "NO_COLOR": "1"},
        check=False,
    )
    assert bad.returncode == 2
    assert "Invalid log level" in bad.stderr
