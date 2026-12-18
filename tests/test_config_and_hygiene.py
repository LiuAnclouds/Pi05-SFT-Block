from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from piper_rlt.common.logging_utils import ColorLogFormatter, parse_log_level, setup_logging
from piper_rlt.config import ClientConfig, ServerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "piper_rlt"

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


def extract_internal_targets(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("piper_rlt."):
                    targets.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("piper_rlt"):
            parts = node.module.split(".")
            if len(parts) >= 2:
                targets.add(parts[1])
    return targets


def test_no_hardcoded_host_paths_or_shell_wrappers() -> None:
    checked = 0
    for folder in ("piper_rlt", "configs"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or path.suffix not in (".py", ".yaml", ".yml", ".json"):
                continue
            text = path.read_text(encoding="utf-8")
            checked += 1
            for pat in FORBIDDEN_PATTERNS:
                assert not re.search(pat, text), f"Forbidden pattern {pat!r} found in {path.relative_to(REPO_ROOT)}"
    assert checked >= 15
    assert not list(REPO_ROOT.rglob("*.sh")), "Opaque shell wrapper scripts must not exist in repository"


def test_strict_layered_import_dag() -> None:
    violations: list[str] = []
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PKG_ROOT)
        if rel.name == "__init__.py" and len(rel.parts) == 1:
            continue
        owner = "config" if rel.parts[0] == "config.py" else rel.parts[0]
        assert owner in ALLOWED_SUBPKG_DEPS, f"Unclassified top-level module: {rel}"
        allowed = ALLOWED_SUBPKG_DEPS[owner]
        for target in sorted(extract_internal_targets(py_file)):
            if target not in allowed:
                violations.append(f"{rel.as_posix()} imports forbidden layer piper_rlt.{target}")
    assert violations == [], "Import DAG violations:\n" + "\n".join(violations)


def test_lightweight_imports_avoid_heavy_deps() -> None:
    code = (
        "import sys; "
        "import piper_rlt.config, piper_rlt.common, piper_rlt.client, piper_rlt.client.keys; "
        "loaded = [m for m in ('torch', 'websockets', 'flask', 'cv2', 'pyarrow') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_locked_deployment_defaults_and_explicit_null(monkeypatch: pytest.MonkeyPatch) -> None:
    # 即使环境变量设置了 stage2，YAML 中显式 null 仍须禁用 Stage 2
    monkeypatch.setenv("PIPER_RLT_STAGE2_CKPT", "/some/env/stage2.pt")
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
    rec = logging.LogRecord("piper_rlt.server", logging.INFO, __file__, 1, "Loaded config", (), None)
    rendered = fmt.format(rec)
    assert "\033[" not in rendered
    assert "| INFO     | server     | Loaded config" in rendered


def test_reload_cli_help_and_invalid_level() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "piper_rlt.server.reload_cli", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--checkpoint" in proc.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "piper_rlt.server.reload_cli", "--checkpoint", "x.pt", "--log-level", "NOPE"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "NO_COLOR": "1"},
        check=False,
    )
    assert bad.returncode == 2
    assert "Invalid log level" in bad.stderr
