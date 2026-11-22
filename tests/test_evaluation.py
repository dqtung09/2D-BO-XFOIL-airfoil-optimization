import numpy as np
import pytest
from src.constraints1 import N_VARS
from src.optimization.evaluation import evaluate_candidate


class StubRunner:
    def __init__(self, cl=0.55, cd=0.010, cm=-0.02):
        self.cl = cl
        self.cd = cd
        self.cm = cm
        self.calls = []

    def run_coords(self, coords):
        self.calls.append(np.array(coords, copy=True))
        alpha = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        return {
            "alpha": alpha,
            "CL": np.full(alpha.size, self.cl),
            "CD": np.full(alpha.size, self.cd),
            "CM": np.full(alpha.size, self.cm),
        }


class StubGP:
    def __init__(self, mean=-50.0, std=0.5):
        self.mean = mean
        self.std = std

    def predict(self, X, return_std=True):
        n = len(X)
        return np.full(n, self.mean), np.full(n, self.std)


def test_evaluate_candidate_records_full_schema_without_gp():
    runner = StubRunner()
    x = np.full(N_VARS, 0.5)

    row = evaluate_candidate(x, runner, iteration=2)

    assert row["iteration"] == 2
    assert np.isnan(row["acquisition"])
    assert np.isnan(row["pred_obj"])
    assert np.isnan(row["pred_cm"])
    assert row["geom_valid"] is True
    assert row["xfoil_ok"] is True
    assert row["alpha_ok"] is True
    assert row["alpha"] == pytest.approx(4.0)
    assert row["Cl"] == pytest.approx(0.55)
    assert row["Cd"] == pytest.approx(0.010)
    assert row["Cm"] == pytest.approx(-0.02)
    assert row["L_over_D"] == pytest.approx(55.0)
    assert row["obj"] == pytest.approx(-55.0)
    assert row["failure_reason"] is None
    assert len(runner.calls) == 1

    for index in range(N_VARS):
        assert row[f"z{index}"] == pytest.approx(0.5)


def test_evaluate_candidate_records_surrogate_predictions():
    row = evaluate_candidate(
        np.full(N_VARS, 0.5),
        StubRunner(),
        iteration=0,
        acquisition_value=1.25,
        gp_obj=StubGP(mean=-60.0, std=0.8),
        gp_cm=StubGP(mean=-0.03, std=0.01),
    )

    assert row["acquisition"] == pytest.approx(1.25)
    assert row["pred_obj"] == pytest.approx(-60.0)
    assert row["pred_obj_std"] == pytest.approx(0.8)
    assert row["pred_cm"] == pytest.approx(-0.03)
    assert row["pred_cm_std"] == pytest.approx(0.01)


def test_evaluate_candidate_rejects_wrong_length():
    with pytest.raises(ValueError):
        evaluate_candidate(np.zeros(N_VARS - 1), StubRunner(), iteration=0)


def test_evaluate_candidate_rejects_non_finite_design():
    x = np.full(N_VARS, 0.5)
    x[0] = np.nan

    with pytest.raises(ValueError):
        evaluate_candidate(x, StubRunner(), iteration=0)
