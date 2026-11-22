import numpy as np
import pytest
import src.optimization.bo_loop as bo_loop
from src.constraints1 import N_VARS
from src.optimization.bo_loop import best_feasible_objective, run_bo

class StubRunner:
    def run_coords(self, coords):
        alpha = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        return {
            "alpha": alpha,
            "CL": np.full(alpha.size, 0.55),
            "CD": np.full(alpha.size, 0.010),
            "CM": np.full(alpha.size, -0.02),
        }

class StubGP:
    def predict(self, X, return_std=True):
        n = len(X)
        return np.full(n, -55.0), np.full(n, 1.0)

def initial_data(n=12):
    X = np.tile(np.full(N_VARS, 0.5), (n, 1))
    y_obj = np.linspace(-60.0, -50.0, n)
    y_cm = np.linspace(-0.05, -0.02, n)
    return X, y_obj, y_cm

def test_best_feasible_objective_ignores_infeasible_samples():
    y_obj = np.array([-70.0, -60.0, -50.0])
    y_cm = np.array([-0.20, -0.05, -0.02])

    value = best_feasible_objective(y_obj, y_cm, cm_min=-0.10)

    assert value == pytest.approx(-60.0)

def test_best_feasible_objective_falls_back_when_none_are_feasible():
    y_obj = np.array([-70.0, -60.0])
    y_cm = np.array([-0.30, -0.20])

    value = best_feasible_objective(y_obj, y_cm, cm_min=-0.10)

    assert value == pytest.approx(-70.0)

def test_best_feasible_objective_without_constraint_uses_global_best():
    y_obj = np.array([-70.0, -60.0])
    y_cm = np.array([-0.30, -0.20])

    value = best_feasible_objective(
        y_obj,
        y_cm,
        cm_min=-0.10,
        use_cm_constraint=False,
    )

    assert value == pytest.approx(-70.0)

def test_run_bo_records_seed_and_improves(monkeypatch):
    X, y_obj, y_cm = initial_data()

    def fake_propose(**kwargs):
        return np.full(N_VARS, 0.5), 1.0, StubGP(), StubGP()

    monkeypatch.setattr(bo_loop, "propose_candidate", fake_propose)

    history = run_bo(
        X=X,
        y_obj=y_obj,
        y_cm=y_cm,
        runner=StubRunner(),
        cm_min=-0.10,
        seed=7,
        n_iterations=2,
        log_fn=None,
    )

    assert len(history) == 2
    assert history["seed"].tolist() == [7, 7]
    assert history["xfoil_ok"].all()
    assert history["alpha_ok"].all()
    assert history["L_over_D"].to_numpy() == pytest.approx([55.0, 55.0])
    assert history["obj"].to_numpy() == pytest.approx([-55.0, -55.0])
    assert history["pred_obj"].to_numpy() == pytest.approx([-55.0, -55.0])


def test_run_bo_records_no_candidate_failure(monkeypatch):
    X, y_obj, y_cm = initial_data()

    def fake_propose(**kwargs):
        return None, np.nan, StubGP(), StubGP()

    monkeypatch.setattr(bo_loop, "propose_candidate", fake_propose)

    history = run_bo(
        X=X,
        y_obj=y_obj,
        y_cm=y_cm,
        runner=StubRunner(),
        cm_min=-0.10,
        seed=0,
        n_iterations=1,
        log_fn=None,
    )

    assert len(history) == 1
    assert history.loc[0, "failure_reason"] == "no_candidate"
    assert bool(history.loc[0, "xfoil_ok"]) is False


def test_run_bo_requires_cm_when_constraint_is_active():
    X, y_obj, _ = initial_data()

    with pytest.raises(ValueError):
        run_bo(
            X=X,
            y_obj=y_obj,
            y_cm=None,
            runner=StubRunner(),
            cm_min=-0.10,
            n_iterations=1,
            log_fn=None,
        )