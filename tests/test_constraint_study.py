import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.optimization.constraint_plots import (
    plot_constraint_activation,
    plot_constraint_convergence,
    plot_constraint_tradeoff,
    plot_ld_vs_cm,
)
from src.optimization.constraint_study import (
    aggregate_constraint_study,
    combine_convergence,
    combine_studies,
    compare_bo_vs_random,
    compare_constraint_levels,
    constraint_activation_table,
    discover_study_dirs,
    endurance_sensitivity,
    load_histories,
    load_study,
)

LEVELS = (
    (-0.10, "cm_-0.10"),
    (-0.03, "cm_-0.03"),
    (-0.025, "cm_-0.025"),
)


def _write_study(
    root: Path,
    label: str,
    cm_min: float,
    bo_ld: float,
    seeds=(0, 1, 2),
) -> Path:
    study_dir = root / label
    (study_dir / "bo").mkdir(parents=True)
    (study_dir / "random").mkdir(parents=True)

    summary_rows = []

    for seed in seeds:
        summary_rows.append(
            {
                "method": "bo",
                "seed": seed,
                "runtime_s": 1.0,
                "incumbent_ld": 62.0,
                "best_new_ld": bo_ld,
                "final_best_ld": bo_ld,
                "best_new_feasible_ld": bo_ld,
                "final_best_feasible_ld": bo_ld,
                "improvement_pct": (bo_ld / 62.0 - 1.0) * 100.0,
                "best_cm": cm_min,
                "best_iteration": 1,
                "n_evaluations": 2,
                "n_valid": 2,
                "n_failed": 0,
                "n_feasible": 2,
                "cm_feasible_rate": 1.0,
                "found_improvement": True,
            }
        )
        summary_rows.append(
            {
                "method": "random",
                "seed": seed,
                "runtime_s": 0.5,
                "incumbent_ld": 62.0,
                "best_new_ld": 62.0,
                "final_best_ld": 62.0,
                "best_new_feasible_ld": 62.0,
                "final_best_feasible_ld": 62.0,
                "improvement_pct": 0.0,
                "best_cm": -0.01,
                "best_iteration": np.nan,
                "n_evaluations": 2,
                "n_valid": 2,
                "n_failed": 0,
                "n_feasible": 2,
                "cm_feasible_rate": 1.0,
                "found_improvement": False,
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        study_dir / "summary.csv",
        index=False,
    )

    metadata = {
        "cm_min": float(cm_min),
        "n_doe": 10,
        "n_iterations": 2,
        "seeds": list(seeds),
        "incumbent_ld": 62.0,
        "constraint": {
            "cm_min": float(cm_min),
            "feasible_ratio": 0.8,
            "n_feasible_doe": 8,
            "n_infeasible_doe": 2,
            "source": "cli",
        },
    }
    (study_dir / "study.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    curve_rows = []

    for method, final_ld in (("bo", bo_ld), ("random", 62.0)):
        for seed in seeds:
            for iteration, best_ld in enumerate((62.0, final_ld, final_ld)):
                curve_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "iteration": iteration,
                        "best_ld": best_ld,
                    }
                )

    pd.DataFrame(curve_rows).to_csv(
        study_dir / "convergence.csv",
        index=False,
    )

    for method in ("bo", "random"):
        for seed in seeds:
            if method == "bo":
                cm_values = [-0.034, -0.033, -0.032, -0.035, -0.031, -0.029]
                obj_values = [-63.0, -64.0, -65.0, -63.5, -64.5, -62.5]
            else:
                cm_values = [-0.010, -0.020, -0.005, -0.015, -0.008, -0.012]
                obj_values = [-61.0, -60.0, -59.0, -58.0, -57.0, -56.0]

            rows = []

            for index, (cm, obj) in enumerate(zip(cm_values, obj_values)):
                rows.append(
                    {
                        "iteration": index // 3,
                        "seed": seed,
                        "Cm": cm,
                        "obj": obj,
                        "L_over_D": -obj,
                        "xfoil_ok": True,
                        "alpha_ok": True,
                    }
                )

            pd.DataFrame(rows).to_csv(
                study_dir / method / f"seed_{seed}.csv",
                index=False,
            )

    return study_dir


@pytest.fixture()
def study_bundle(tmp_path):
    root = tmp_path / "constraint_studies"
    root.mkdir()
    _write_study(root, "cm_-0.10", -0.10, 66.0)
    _write_study(root, "cm_-0.03", -0.03, 64.0)
    _write_study(root, "cm_-0.025", -0.025, 63.0)
    return root


def test_load_and_combine_studies(study_bundle):
    study = load_study(study_bundle / "cm_-0.03")

    assert study["label"] == "cm_-0.03"
    assert study["metadata"]["cm_min"] == pytest.approx(-0.03)

    combined, metadata = combine_studies(
        [
            study_bundle / "cm_-0.10",
            study_bundle / "cm_-0.03",
            study_bundle / "cm_-0.025",
        ]
    )

    assert len(combined) == 18
    assert set(combined["constraint_label"]) == {
        "cm_-0.10",
        "cm_-0.03",
        "cm_-0.025",
    }
    assert len(metadata) == 3
    assert all(record["n_doe"] == 10 for record in metadata)


def test_aggregate_and_compare(study_bundle):
    combined, _ = combine_studies(
        [
            study_bundle / "cm_-0.10",
            study_bundle / "cm_-0.03",
            study_bundle / "cm_-0.025",
        ]
    )
    aggregate = aggregate_constraint_study(combined)
    comparison = compare_bo_vs_random(combined)
    level_comparison = compare_constraint_levels(
        combined,
        baseline_label="cm_-0.10",
    )

    baseline_bo = aggregate.loc[
        (aggregate["constraint_label"] == "cm_-0.10")
        & (aggregate["method"] == "bo")
    ].iloc[0]
    assert baseline_bo["mean"] == pytest.approx(66.0)
    assert baseline_bo["n_seeds"] == 3

    assert len(comparison) == 3
    assert comparison["mean_difference"].min() == pytest.approx(1.0)
    assert comparison["win_rate"].min() == pytest.approx(1.0)

    assert len(level_comparison) == 2
    assert level_comparison["mean_difference"].max() < 0.0


def test_activation_table_separates_doe_and_baseline(study_bundle):
    combined, _ = combine_studies(
        [
            study_bundle / "cm_-0.10",
            study_bundle / "cm_-0.03",
            study_bundle / "cm_-0.025",
        ]
    )
    histories = load_histories(
        [
            study_bundle / "cm_-0.10",
            study_bundle / "cm_-0.03",
            study_bundle / "cm_-0.025",
        ]
    )
    doe_cm = np.array(
        [-0.035, -0.032, -0.030, -0.028, -0.025, -0.022, -0.018, -0.015, -0.010, -0.005]
    )
    activation = constraint_activation_table(
        histories=histories,
        doe_cm=doe_cm,
        baseline_label="cm_-0.10",
        thresholds=(-0.10, -0.03, -0.025),
    )

    doe = activation.loc[activation["source"] == "doe"]
    baseline_bo = activation.loc[activation["source"] == "baseline_bo"]
    baseline_random = activation.loc[
        activation["source"] == "baseline_random"
    ]

    assert doe["feasible_rate"].tolist() == pytest.approx([1.0, 0.8, 0.6])
    assert baseline_bo["feasible_rate"].tolist() == pytest.approx(
        [1.0, 1.0 / 6.0, 0.0]
    )
    assert baseline_random["feasible_rate"].tolist() == pytest.approx(
        [1.0, 1.0, 1.0]
    )
    assert len(combined) == 18


def test_discover_and_plot(study_bundle, tmp_path):
    directories = discover_study_dirs(study_bundle)

    assert len(directories) == 3

    combined, _ = combine_studies(directories)
    aggregate = aggregate_constraint_study(combined)
    curves = combine_convergence(directories)
    histories = load_histories(directories)
    activation = constraint_activation_table(
        histories=histories,
        doe_cm=np.array([-0.03, -0.02, -0.01]),
        baseline_label="cm_-0.10",
        thresholds=(-0.10, -0.03, -0.025),
    )

    figures = {
        "tradeoff": plot_constraint_tradeoff(
            aggregate,
            tmp_path / "tradeoff.png",
            incumbent_ld=62.0,
            phase_labels={-0.10: "baseline", -0.03: "primary", -0.025: "stress"},
        ),
        "convergence": plot_constraint_convergence(
            curves,
            tmp_path / "convergence.png",
            incumbent_ld=62.0,
        ),
        "ld_vs_cm": plot_ld_vs_cm(
            histories,
            np.array([-0.03, -0.02, -0.01]),
            np.array([62.0, 55.0, 48.0]),
            tmp_path / "ld_vs_cm.png",
            primary_limit=-0.03,
        ),
        "activation": plot_constraint_activation(
            activation,
            combined,
            tmp_path / "activation.png",
            thresholds=(-0.10, -0.03, -0.025),
        ),
    }

    for path in figures.values():
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0


def test_endurance_sensitivity_uses_profile_drag_fraction():
    aggregate = pd.DataFrame(
        [
            {
                "constraint_label": "cm_-0.10",
                "cm_min": -0.10,
                "mean_dLD_design_pct": 6.0,
                "mean_dLD_fixed_cl_pct": 3.0,
            }
        ]
    )

    result = endurance_sensitivity(aggregate, [0.5])
    epsilon = 0.03
    profile_reduction = epsilon / (1.0 + epsilon)
    total = 0.5 * profile_reduction / (1.0 - 0.5 * profile_reduction)

    assert len(result) == 1
    assert result.loc[0, "endurance_gain_fixed_cl_pct"] == pytest.approx(
        100.0 * total
    )
    assert result.loc[0, "battery_energy_saving_fixed_cl_pct"] == pytest.approx(
        100.0 * total / (1.0 + total)
    )
    assert result.loc[0, "endurance_gain_fixed_alpha_pct"] > result.loc[
        0, "endurance_gain_fixed_cl_pct"
    ]


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_endurance_sensitivity_rejects_invalid_fraction(fraction):
    aggregate = pd.DataFrame(
        [
            {
                "constraint_label": "cm_-0.10",
                "cm_min": -0.10,
                "mean_dLD_design_pct": 6.0,
                "mean_dLD_fixed_cl_pct": 3.0,
            }
        ]
    )

    with pytest.raises(ValueError):
        endurance_sensitivity(aggregate, [fraction])


def test_endurance_sensitivity_requires_gain_columns():
    with pytest.raises(ValueError):
        endurance_sensitivity(
            pd.DataFrame(
                [{"constraint_label": "cm_-0.10", "cm_min": -0.10}]
            ),
            [0.5],
        )
