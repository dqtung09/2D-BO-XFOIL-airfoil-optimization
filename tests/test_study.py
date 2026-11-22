import numpy as np
import pandas as pd
import pytest

from src.optimization.study import (
    aggregate_runs,
    best_so_far_curve,
    compare_methods,
    run_metrics,
)


def make_history():
    return pd.DataFrame(
        {
            "iteration": [0, 1, 2],
            "obj": [-63.0, -70.0, np.nan],
            "Cm": [-0.05, -0.12, np.nan],
            "xfoil_ok": [True, True, False],
            "alpha_ok": [True, True, False],
        }
    )


def test_run_metrics_uses_best_feasible_point():
    metrics = run_metrics(make_history(), incumbent_obj=-62.0, cm_min=-0.10)

    assert metrics["best_new_ld"] == pytest.approx(70.0)
    assert metrics["final_best_ld"] == pytest.approx(70.0)
    assert metrics["final_best_feasible_ld"] == pytest.approx(63.0)
    assert metrics["best_cm"] == pytest.approx(-0.05)
    assert metrics["best_iteration"] == 0
    assert metrics["n_valid"] == 2
    assert metrics["n_failed"] == 1
    assert metrics["n_feasible"] == 1
    assert metrics["improvement_pct"] == pytest.approx((63.0 / 62.0 - 1.0) * 100.0)


def test_run_metrics_keeps_incumbent_when_new_points_are_worse():
    metrics = run_metrics(make_history(), incumbent_obj=-80.0, cm_min=-0.10)

    assert metrics["final_best_feasible_ld"] == pytest.approx(80.0)
    assert metrics["improvement_pct"] == pytest.approx(0.0)
    assert metrics["found_improvement"] is False


def test_run_metrics_handles_empty_history():
    metrics = run_metrics(pd.DataFrame(), incumbent_obj=-62.0, cm_min=-0.10)

    assert metrics["n_evaluations"] == 0
    assert metrics["final_best_feasible_ld"] == pytest.approx(62.0)
    assert metrics["found_improvement"] is False


def test_best_so_far_curve_ignores_infeasible_points():
    curve = best_so_far_curve(
        make_history(),
        incumbent_obj=-62.0,
        n_iterations=3,
        cm_min=-0.10,
    )

    np.testing.assert_allclose(curve, [62.0, 63.0, 63.0, 63.0])


def make_summary():
    rows = []
    paired_differences = [4.0, 5.5, 6.0, 4.5, 5.0]

    for seed, difference in enumerate(paired_differences):
        random_ld = 60.0 + seed
        bo_ld = random_ld + difference

        rows.append(
            {
                "method": "bo",
                "seed": seed,
                "final_best_feasible_ld": bo_ld,
                "final_best_ld": bo_ld,
                "improvement_pct": bo_ld / 62.0 - 1.0,
                "best_new_feasible_ld": bo_ld,
                "n_valid": 5,
                "n_failed": 0,
                "cm_feasible_rate": 1.0,
                "found_improvement": True,
            }
        )
        rows.append(
            {
                "method": "random",
                "seed": seed,
                "final_best_feasible_ld": random_ld,
                "final_best_ld": random_ld,
                "improvement_pct": random_ld / 62.0 - 1.0,
                "best_new_feasible_ld": random_ld,
                "n_valid": 5,
                "n_failed": 0,
                "cm_feasible_rate": 1.0,
                "found_improvement": seed > 2,
            }
        )

    return pd.DataFrame(rows)


def test_aggregate_runs_reports_mean_and_spread():
    aggregate = aggregate_runs(make_summary())

    assert aggregate["bo"]["final_best_feasible_ld"]["mean"] == pytest.approx(67.0)
    assert aggregate["bo"]["final_best_feasible_ld"]["std"] > 0.0
    assert aggregate["random"]["final_best_feasible_ld"]["mean"] == pytest.approx(62.0)
    assert aggregate["bo"]["found_improvement_rate"] == pytest.approx(1.0)


def test_compare_methods_pairs_by_seed_and_detects_improvement():
    comparison = compare_methods(make_summary(), treatment="bo", control="random")

    assert comparison["n_pairs"] == 5
    assert comparison["mean_difference"] == pytest.approx(5.0)
    assert comparison["win_rate"] == pytest.approx(1.0)
    assert comparison["ci95_low"] > 0.0
    assert comparison["wilcoxon_p"] < 0.1
    assert comparison["ttest_p"] < 0.01


def test_compare_methods_handles_zero_variance_paired_differences():
    summary = make_summary()
    random_ld = summary.loc[
        summary["method"] == "random", "final_best_feasible_ld"
    ].to_numpy(dtype=float)
    summary.loc[summary["method"] == "bo", "final_best_feasible_ld"] = (
        random_ld + 5.0
    )

    comparison = compare_methods(
        summary,
        treatment="bo",
        control="random",
        n_bootstrap=100,
    )

    assert comparison["std_difference"] == pytest.approx(0.0)
    assert comparison["ttest_p"] == pytest.approx(0.0)
    assert comparison["mean_difference"] == pytest.approx(5.0)
