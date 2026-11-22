import numpy as np
import pytest

import src.optimization.baselines as baselines
from src.constraints1 import N_VARS
from src.optimization.baselines import run_random_search, sample_feasible_design

class StubRunner:
    def __init__(self):
        self.calls = []

    def run_coords(self, coords):
        self.calls.append(np.array(coords, copy=True))
        alpha = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        return {
            "alpha": alpha,
            "CL": np.full(alpha.size, 0.52),
            "CD": np.full(alpha.size, 0.0104),
            "CM": np.full(alpha.size, -0.03),
        }


def test_sample_feasible_design_respects_screen_and_avoid_radius():
    rng = np.random.default_rng(0)
    avoid = np.array([[0.25, 0.25]])

    candidate = sample_feasible_design(
        rng=rng,
        n_dims=2,
        cheap_feasible_fn=lambda x: x[0] < 0.5,
        avoid_points=avoid,
        avoid_radius=0.1,
    )

    assert candidate.shape == (2,)
    assert np.all(candidate >= 0.0)
    assert np.all(candidate <= 1.0)
    assert candidate[0] < 0.5
    assert np.linalg.norm(candidate - avoid[0]) > 0.1

def test_sample_feasible_design_raises_when_nothing_is_feasible():
    with pytest.raises(RuntimeError):
        sample_feasible_design(
            rng=np.random.default_rng(0),
            n_dims=2,
            cheap_feasible_fn=lambda x: False,
            max_attempts=10,
        )

def test_random_search_is_deterministic_and_uses_exact_budget(monkeypatch):
    monkeypatch.setattr(baselines, "cheap_geo_feasible", lambda x: True)

    initial = np.full((1, N_VARS), 0.5)
    runner = StubRunner()

    first = run_random_search(
        seed=3,
        n_iterations=2,
        runner=runner,
        initial_points=initial,
        log_fn=None,
    )
    second = run_random_search(
        seed=3,
        n_iterations=2,
        runner=runner,
        initial_points=initial,
        log_fn=None,
    )

    assert len(first) == 2
    assert len(runner.calls) == 4
    assert first["seed"].tolist() == [3, 3]
    assert first["xfoil_ok"].all()
    assert first["obj"].notna().all()

    for index in range(N_VARS):
        np.testing.assert_allclose(first[f"z{index}"], second[f"z{index}"])

def test_random_search_rejects_empty_initial_points_shape():
    with pytest.raises(ValueError):
        run_random_search(
            seed=0,
            n_iterations=1,
            runner=StubRunner(),
            initial_points=np.zeros((1, N_VARS - 1)),
            log_fn=None,
        )
