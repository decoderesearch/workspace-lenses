"""Every module of the package imports, and every CLI command resolves to a module with main()."""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import workspace_lenses
from workspace_lenses import cli

MODULES = sorted(
    info.name
    for info in pkgutil.walk_packages(workspace_lenses.__path__, prefix="workspace_lenses.")
)
REPO_ROOT = Path(__file__).resolve().parents[3]


def test_walk_finds_the_layout() -> None:
    for name in (
        "workspace_lenses.core.jlens.hf",
        "workspace_lenses.families.gemma",
        "workspace_lenses.families.llama",
        "workspace_lenses.families.inkling",
        "workspace_lenses.fit.jlens.fitting",
        "workspace_lenses.mirror.purge",
        "workspace_lenses.jobs.runpod",
        "workspace_lenses.cli",
    ):
        assert name in MODULES


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    if name.endswith((".mirror.hf_mirror", ".mirror.local")):
        pytest.importorskip("boto3")  # the [mirror] extra
    importlib.import_module(name)


@pytest.mark.parametrize("key", sorted(cli.COMMANDS, key=str))
def test_cli_command_has_main(key: tuple[str, str | None]) -> None:
    module_name = cli.COMMANDS[key]
    if module_name.endswith((".mirror.hf_mirror", ".mirror.local")):
        pytest.importorskip("boto3")
    assert callable(importlib.import_module(module_name).main)


def test_cli_resolve() -> None:
    assert cli.resolve(["jpp", "fit-router", "-h"]) == (
        "workspace_lenses.jpp_cli",
        ["fit-router", "-h"],
    )
    with pytest.raises(SystemExit):
        cli.resolve(["export"])
    with pytest.raises(SystemExit):
        cli.resolve(["nope"])


def test_jpp_cli_shim_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "jpp_cli.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "fit-router" in result.stdout


def test_console_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "workspace_lenses.cli", "jpp", "fit-router", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--chunks" in result.stdout and "--fit-device" in result.stdout
