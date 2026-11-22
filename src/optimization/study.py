from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


def run_metrics(
    history: pd.DataFrame,
    incumbent_obj: float,
    cm_min: float,
) -> Dict[str, Any]:
    incumbent_ld = -float(incumbent_obj)

    if incumbent_ld <= 0.0:
        raise ValueError("incumbent_obj must be negative (objective is -L/D)")

    if history is None or len(history) == 0:
        return {
            "incumbent_ld": incumbent_ld,
            "best_new_ld": -np.inf,
            "final_best_ld": incumbent_ld,
            "best_new_feasible_ld": -np.inf,
            "final_best_feasible_ld": incumbent_ld,
            "improvement_pct": 0.0,
            "best_cm": np.nan,
            "best_iteration": np.nan,
            "n_evaluations": 0,
            "n_valid": 0,
            "n_failed": 0,
            "n_feasible": 0,
            "cm_feasible_rate": np.nan,
            "found_improvement": False,
        }

    required = {"obj", "Cm", "xfoil_ok", "alpha_ok", "iteration"}
    missing = required.difference(history.columns)

    if missing:
        raise ValueError(f"history is missing columns: {sorted(missing)}")

    valid_mask = (
        history["xfoil_ok"].astype(bool)
        & history["alpha_ok"].astype(bool)
        & np.isfinite(history["obj"])
    )
    valid = history.loc[valid_mask].copy()

    if len(valid) > 0:
        best_new_ld = -float(valid["obj"].min())
    else:
        best_new_ld = -np.inf

    final_best_ld = max(incumbent_ld, best_new_ld)

    feasible = valid.loc[np.isfinite(valid["Cm"]) & (valid["Cm"] >= cm_min)].copy()

    if len(feasible) > 0:
        best_row = feasible.loc[feasible["obj"].idxmin()]
        best_new_feasible_ld = -float(best_row["obj"])
        best_cm = float(best_row["Cm"])
        best_iteration = int(best_row["iteration"])
    else:
        best_new_feasible_ld = -np.inf
        best_cm = np.nan
        best_iteration = np.nan

    final_best_feasible_ld = max(incumbent_ld, best_new_feasible_ld)
    improvement_pct = (
        (final_best_feasible_ld / incumbent_ld - 1.0) * 100.0
        if incumbent_ld > 0.0
        else np.nan
    )

    return {
        "incumbent_ld": incumbent_ld,
        "best_new_ld": best_new_ld,
        "final_best_ld": final_best_ld,
        "best_new_feasible_ld": best_new_feasible_ld,
        "final_best_feasible_ld": final_best_feasible_ld,
        "improvement_pct": improvement_pct,
        "best_cm": best_cm,
        "best_iteration": best_iteration,
        "n_evaluations": int(len(history)),
        "n_valid": int(valid_mask.sum()),
        "n_failed": int((~valid_mask).sum()),
        "n_feasible": int(len(feasible)),
        "cm_feasible_rate": (
            float(len(feasible) / len(history)) if len(history) > 0 else np.nan
        ),
        "found_improvement": bool(best_new_feasible_ld > incumbent_ld),
    }


def best_so_far_curve(
    history: pd.DataFrame,
    incumbent_obj: float,
    n_iterations: int,
    cm_min: float,
) -> np.ndarray:

    if n_iterations < 0:
        raise ValueError("n_iterations must be non-negative")

    if not np.isfinite(incumbent_obj):
        raise ValueError("incumbent_obj must be finite")

    if np.isnan(cm_min):
        raise ValueError("cm_min must not be NaN")

    best = -float(incumbent_obj)
    curve = [best]

    if history is not None and len(history) > 0:
        ordered = history.sort_values("iteration")

        for _, row in ordered.iterrows():
            objective = row.get("obj", np.nan)
            cm = row.get("Cm", np.nan)

            if (
                bool(row.get("xfoil_ok", False))
                and bool(row.get("alpha_ok", False))
                and np.isfinite(objective)
                and np.isfinite(cm)
                and float(cm) >= float(cm_min)
            ):
                best = max(best, -float(objective))

            curve.append(best)

    while len(curve) < n_iterations + 1:
        curve.append(best)

    return np.asarray(curve[: n_iterations + 1], dtype=float)


def _summary_stats(values: Iterable[float]) -> Dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]

    if array.size == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
        }

    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def aggregate_runs(summary: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate per-seed metrics by method."""
    if "method" not in summary.columns:
        raise ValueError("summary must contain a 'method' column")

    result: Dict[str, Any] = {}

    for method, group in summary.groupby("method", sort=True):
        result[str(method)] = {
            "final_best_feasible_ld": _summary_stats(
                group["final_best_feasible_ld"]
            ),
            "final_best_ld": _summary_stats(group["final_best_ld"]),
            "improvement_pct": _summary_stats(group["improvement_pct"]),
            "best_new_feasible_ld": _summary_stats(group["best_new_feasible_ld"]),
            "n_valid": _summary_stats(group["n_valid"]),
            "n_failed": _summary_stats(group["n_failed"]),
            "cm_feasible_rate": _summary_stats(group["cm_feasible_rate"]),
            "found_improvement_rate": float(
                np.mean(group["found_improvement"].astype(bool))
            ),
        }

    return result


def compare_methods(
    summary: pd.DataFrame,
    treatment: str = "bo",
    control: str = "random",
    seed: int = 0,
    n_bootstrap: int = 10_000,
) -> Dict[str, Any]:

    if "seed" not in summary.columns or "method" not in summary.columns:
        raise ValueError("summary must contain 'seed' and 'method' columns")

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")

    pivot = summary.pivot_table(
        index="seed",
        columns="method",
        values="final_best_feasible_ld",
        aggfunc="first",
    )

    if treatment not in pivot.columns or control not in pivot.columns:
        raise ValueError(
            f"summary must contain both {treatment!r} and {control!r} methods"
        )

    paired = pivot[[treatment, control]].dropna()
    differences = (
        paired[treatment].to_numpy(dtype=float)
        - paired[control].to_numpy(dtype=float)
    )

    if differences.size == 0:
        return {
            "treatment": treatment,
            "control": control,
            "n_pairs": 0,
            "mean_difference": np.nan,
            "std_difference": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "win_rate": np.nan,
            "wilcoxon_p": np.nan,
            "ttest_p": np.nan,
            "mannwhitney_p": np.nan,
        }

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_bootstrap, dtype=float)

    for index in range(n_bootstrap):
        sample = rng.choice(differences, size=differences.size, replace=True)
        bootstrap_means[index] = float(np.mean(sample))

    ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])

    mean_difference = float(np.mean(differences))
    std_difference = (
        float(np.std(differences, ddof=1)) if differences.size > 1 else 0.0
    )

    if np.allclose(differences, 0.0):
        wilcoxon_p = 1.0
    else:
        try:
            wilcoxon_p = float(
                stats.wilcoxon(differences, alternative="two-sided").pvalue
            )
        except ValueError:
            wilcoxon_p = np.nan

    if differences.size < 2 or np.isclose(std_difference, 0.0):
        ttest_p = 1.0 if np.isclose(mean_difference, 0.0) else 0.0
    else:
        ttest_p = float(
            stats.ttest_rel(paired[treatment], paired[control]).pvalue
        )

    if np.allclose(paired[treatment], paired[control]):
        mannwhitney_p = 1.0
    else:
        mannwhitney_p = float(
            stats.mannwhitneyu(
                paired[treatment],
                paired[control],
                alternative="two-sided",
            ).pvalue
        )

    return {
        "treatment": treatment,
        "control": control,
        "n_pairs": int(differences.size),
        "mean_difference": mean_difference,
        "std_difference": std_difference,
        "median_difference": float(np.median(differences)),
        "min_difference": float(np.min(differences)),
        "max_difference": float(np.max(differences)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "win_rate": float(np.mean(differences > 0.0)),
        "tie_rate": float(np.mean(differences == 0.0)),
        "wilcoxon_p": wilcoxon_p,
        "ttest_p": ttest_p,
        "mannwhitney_p": mannwhitney_p,
    }
