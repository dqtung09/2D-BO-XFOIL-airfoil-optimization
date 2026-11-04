import pytest

from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.constraints1 import AOA, N_CAMBER, N_THICK, N_VARS, RE
from src.optimization.data import N_VARS as DATA_N_VARS
from src.optimization.data import Z_COLS


def test_design_variable_count_has_one_source_of_truth():
    assert DATA_N_VARS == N_VARS
    assert N_VARS == N_CAMBER + N_THICK
    assert len(Z_COLS) == N_VARS


def test_run_conditions_are_re_exported_from_configs():
    assert RE == cfg.RE
    assert AOA == cfg.AOA


def test_design_alpha_lies_on_the_xfoil_sweep_grid():
    assert cfg.ASTART <= cfg.AOA <= cfg.AEND
    assert cfg.ASTEP > 0.0

    steps = round((cfg.AOA - cfg.ASTART) / cfg.ASTEP)
    assert abs(cfg.ASTART + steps * cfg.ASTEP - cfg.AOA) <= cfg.ALPHA_TOL


def test_xfoilrunner_defaults_come_from_configs(tmp_path):
    fake_exe = tmp_path / "xfoil.exe"
    fake_exe.write_bytes(b"")

    runner = xfoilrunner(executable=str(fake_exe))

    assert runner.re == cfg.RE
    assert runner.mach == cfg.MACH
    assert runner.astart == cfg.ASTART
    assert runner.aend == cfg.AEND
    assert runner.astep == cfg.ASTEP
    assert runner.iter == cfg.ITER
    assert runner.timeout == cfg.XFOIL_TIMEOUT


def test_xfoilrunner_fails_fast_when_executable_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        xfoilrunner(executable=str(tmp_path / "does-not-exist.exe"))
