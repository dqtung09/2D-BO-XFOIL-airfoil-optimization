import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_run_bo_help_exposes_explicit_constraint():
    result = _run(str(ROOT / "scripts" / "run_bo.py"), "--help")

    assert result.returncode == 0
    assert "--cm-min" in result.stdout
    assert "--no-cm-constraint" in result.stdout
    assert "--no-canonical" in result.stdout


def test_seed_check_help_exposes_study_options():
    result = _run(str(ROOT / "scripts" / "seed_check.py"), "--help")

    assert result.returncode == 0
    assert "--cm-min" in result.stdout
    assert "--no-canonical" in result.stdout
    assert "--output-dir" in result.stdout


def test_run_bo_rejects_conflicting_constraint_flags():
    result = _run(
        str(ROOT / "scripts" / "run_bo.py"),
        "--cm-min",
        "-0.03",
        "--no-cm-constraint",
    )

    assert result.returncode != 0
    assert "cannot be combined" in result.stderr


def test_run_bo_no_canonical_requires_explicit_output():
    result = _run(
        str(ROOT / "scripts" / "run_bo.py"),
        "--no-canonical",
    )

    assert result.returncode != 0
    assert "requires an explicit --output" in result.stderr
