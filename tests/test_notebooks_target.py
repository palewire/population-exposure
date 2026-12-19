"""Tests for the ``make notebooks`` recipe."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run_notebooks(
    tmp_path: Path, env_updates: dict[str, str]
) -> subprocess.CompletedProcess:
    """Run ``make notebooks`` with JupyterLab replaced by ``echo``.

    Args:
        tmp_path: Folder that holds a stand-in ``openssl`` that always fails.
        env_updates: Extra environment variables for the run.

    Returns:
        The finished process, with output captured as text.

    Examples:
        >>> # Needs ``make`` and a repository checkout.
        >>> _run_notebooks(Path("."), {})  # doctest: +SKIP
    """
    fake_openssl = tmp_path / "openssl"
    fake_openssl.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_openssl.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "JUPYTER_TOKEN"}
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    env.update(env_updates)
    return subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [shutil.which("make") or "make", "notebooks", "RUN=echo"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.unit
def test_notebooks_stops_when_token_generation_fails(tmp_path: Path) -> None:
    """Refuse to start JupyterLab without a token.

    Args:
        tmp_path: Pytest temporary folder.

    Returns:
        None.

    Examples:
        This test runs ``make`` with an ``openssl`` that fails.
    """
    result = _run_notebooks(tmp_path, {})

    assert result.returncode != 0
    assert "Could not generate a Jupyter token" in result.stderr
    assert "jupyter lab" not in result.stdout


@pytest.mark.unit
def test_notebooks_accepts_a_supplied_token(tmp_path: Path) -> None:
    """Use a token the caller provides, even when ``openssl`` fails.

    Args:
        tmp_path: Pytest temporary folder.

    Returns:
        None.

    Examples:
        This test runs ``make`` with ``JUPYTER_TOKEN`` set.
    """
    result = _run_notebooks(tmp_path, {"JUPYTER_TOKEN": "synthetic-token"})

    assert result.returncode == 0
    assert "--IdentityProvider.token synthetic-token" in result.stdout
