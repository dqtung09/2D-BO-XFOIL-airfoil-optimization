from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.optimization.study import compare_methods

REQUIRED_SUMMARY_COLUMNS = {
    "method",
    "seed",
    "final_best_feasible_ld",
    "final_best_ld",
    "best_new_feasible_ld",
    "improvement_pct",
    "best_cm",
    "n_evaluations",
    "n_valid",
    "n_failed",
    "n_feasible",
    "cm_feasible_rate",
    "found_improvement",
}


def load_study(study_dir: Path) -> Dict[str, Any]:

    study_dir = Path(study_dir)

    summary_path = study_dir / "summary.csv"
    metadata_path = study_dir / "study.json"

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing study summary: {summary_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing study metadata: {metadata_path}")

    summary = pd.read_csv(summary_path)
    missing = REQUIRED_SUMMARY_COLUMNS.difference(summary.columns)

    if missing:
        raise ValueError(
            f"{summary_path} is missing columns: {sorted(missing)}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if "cm_min" not in metadata:
        raise ValueError(f"{metadata_path} does not define cm_min")

    return {
        "label": study_dir.name,
        "directory": study_dir,
        "summary": summary,
        "metadata": metadata,
    }


def combine_studies(
    study_dirs: Sequence[Path],
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:

    if not study_dirs:
        raise ValueError("At least one study directory is required")

    frames = []
    metadata_records = []

    for study_dir in study_dirs:
        study = load_study(study_dir)
        metadata = study["metadata"]
        constraint = metadata.get("constraint", {})
        summary = study["summary"].copy()

        summary["constraint_label"] = study["label"]
        summary["cm_min"] = float(metadata["cm_min"])
        summary["feasible_ratio"] = float(
            constraint.get(
                "feasible_ratio",
                metadata.get("feasible_ratio", np.nan),
            )
        )
        summary["n_feasible_doe"] = int(
            constraint.get("n_feasible_doe", 0)
        )
        summary["n_infeasible_doe"] = int(
            constraint.get("n_infeasible_doe", 0)
        )
        summary["constraint_source"] = str(
            constraint.get("source", "unknown")
        )

        frames.append(summary)
        metadata_records.append(
            {
                "label": study["label"],
                "directory": str(study["directory"]),
                "cm_min": float(metadata["cm_min"]),
                "feasible_ratio": float(
                    constraint.get(
                        "feasible_ratio",
                        metadata.get("feasible_ratio", np.nan),
                    )
                ),
                "n_feasible_doe": int(
                    constraint.get("n_feasible_doe", 0)
                ),
                "n_infeasible_doe": int(
                    constraint.get("n_infeasible_doe", 0)
                ),
                "n_doe": int(metadata.get("n_doe", 0)),
                "n_iterations": int(metadata.get("n_iterations", 0)),
                "seeds": list(metadata.get("seeds", [])),
                "incumbent_ld": float(metadata.get("incumbent_ld", np.nan)),
            }
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["cm_min", "method", "seed"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    return combined, metadata_records


def aggregate_constraint_study(summary: pd.DataFrame) -> pd.DataFrame:
 
    required = {
        "constraint_label",
        "cm_min",
        "method",
        "final_best_feasible_ld",
        "final_best_ld",
        "best_new_feasible_ld",
        "improvement_pct",
        "best_cm",
        "n_evaluations",
        "n_valid",
        "n_failed",
        "n_feasible",
        "cm_feasible_rate",
        "found_improvement",
    }
    missing = required.difference(summary.columns)

    if missing:
        raise ValueError(f"summary is missing columns: {sorted(missing)}")

    rows = []

    for (label, cm_min, method), group in summary.groupby(
        ["constraint_label", "cm_min", "method"],
        sort=False,
    ):
        values = group["final_best_feasible_ld"].to_numpy(dtype=float)
        total_evaluations = int(group["n_evaluations"].sum())
        total_feasible = int(group["n_feasible"].sum())

        rows.append(
            {
                "constraint_label": label,
                "cm_min": float(cm_min),
                "method": method,
                "n_seeds": int(len(group)),
                "mean": float(np.mean(values)),
                "std": (
                    float(np.std(values, ddof=1))
                    if len(values) > 1
                    else 0.0
                ),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "mean_improvement_pct": float(
                    np.mean(group["improvement_pct"])
                ),
                "mean_best_cm": float(
                    np.nanmean(group["best_cm"].to_numpy(dtype=float))
                ),
                "total_valid": int(group["n_valid"].sum()),
                "total_failed": int(group["n_failed"].sum()),
                "total_feasible": total_feasible,
                "total_evaluations": total_evaluations,
                "feasible_rate": (
                    float(total_feasible / total_evaluations)
                    if total_evaluations > 0
                    else np.nan
                ),
                "found_improvement_rate": float(
                    np.mean(group["found_improvement"].astype(bool))
                ),
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values(
        ["cm_min", "method"],
        ascending=[False, True],
    ).reset_index(drop=True)


def compare_bo_vs_random(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, group in summary.groupby("constraint_label", sort=False):
        comparison = compare_methods(
            group,
            treatment="bo",
            control="random",
        )
        comparison["constraint_label"] = label
        comparison["cm_min"] = float(group["cm_min"].iloc[0])
        rows.append(comparison)

    result = pd.DataFrame(rows)
    return result.sort_values("cm_min", ascending=False).reset_index(drop=True)


def compare_constraint_levels(
    summary: pd.DataFrame,
    baseline_label: str,
) -> pd.DataFrame:

    bo = summary.loc[summary["method"] == "bo"].copy()

    if baseline_label not in set(bo["constraint_label"]):
        raise ValueError(f"Unknown baseline label: {baseline_label}")

    baseline = bo.loc[bo["constraint_label"] == baseline_label]
    rows = []

    for label, group in bo.groupby("constraint_label", sort=False):
        if label == baseline_label:
            continue

        paired = pd.concat(
            [
                group.assign(method=label),
                baseline.assign(method=baseline_label),
            ],
            ignore_index=True,
        )
        comparison = compare_methods(
            paired,
            treatment=label,
            control=baseline_label,
        )
        comparison["constraint_label"] = label
        comparison["baseline_label"] = baseline_label
        comparison["cm_min"] = float(group["cm_min"].iloc[0])
        comparison["baseline_cm_min"] = float(
            baseline["cm_min"].iloc[0]
        )
        rows.append(comparison)

    result = pd.DataFrame(rows)
    return result.sort_values("cm_min", ascending=False).reset_index(drop=True)


def discover_study_dirs(root: Path) -> List[Path]:
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Study root does not exist: {root}")

    directories = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir()
        and (path / "summary.csv").exists()
        and (path / "study.json").exists()
    ]

    if not directories:
        raise FileNotFoundError(
            f"No constraint studies found under {root}; expected "
            "subdirectories containing summary.csv and study.json"
        )

    return directories


def combine_convergence(study_dirs: Sequence[Path]) -> pd.DataFrame:
    if not study_dirs:
        raise ValueError("At least one study directory is required")

    frames = []

    for study_dir in study_dirs:
        study = load_study(study_dir)
        path = Path(study_dir) / "convergence.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing convergence data: {path}")

        curves = pd.read_csv(path)
        required = {"method", "seed", "iteration", "best_ld"}
        missing = required.difference(curves.columns)

        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        curves = curves.copy()
        curves["constraint_label"] = study["label"]
        curves["cm_min"] = float(study["metadata"]["cm_min"])
        frames.append(curves)

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(
        ["cm_min", "method", "seed", "iteration"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)


def load_histories(study_dirs: Sequence[Path]) -> pd.DataFrame:
    if not study_dirs:
        raise ValueError("At least one study directory is required")

    frames = []

    for study_dir in study_dirs:
        study = load_study(study_dir)
        study_path = Path(study_dir)

        for method in ("bo", "random"):
            method_dir = study_path / method

            if not method_dir.exists():
                continue

            for path in sorted(method_dir.glob("seed_*.csv")):
                history = pd.read_csv(path)

                if len(history) == 0:
                    continue

                history = history.copy()
                history["constraint_label"] = study["label"]
                history["cm_min"] = float(study["metadata"]["cm_min"])
                history["method"] = method
                history["seed"] = int(
                    history["seed"].iloc[0]
                    if "seed" in history.columns
                    else path.stem.split("_")[-1]
                )
                frames.append(history)

    if not frames:
        raise FileNotFoundError(
            "No per-seed histories found under the supplied study directories"
        )

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(
        ["cm_min", "method", "seed", "iteration"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)


def constraint_activation_table(
    histories: pd.DataFrame,
    doe_cm: Iterable[float],
    baseline_label: str,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    required = {"method", "constraint_label", "Cm", "xfoil_ok", "alpha_ok"}
    missing = required.difference(histories.columns)

    if missing:
        raise ValueError(f"histories is missing columns: {sorted(missing)}")

    doe_cm = np.asarray(list(doe_cm), dtype=float)
    doe_cm = doe_cm[np.isfinite(doe_cm)]
    valid = histories.loc[
        histories["xfoil_ok"].astype(bool)
        & histories["alpha_ok"].astype(bool)
        & np.isfinite(histories["Cm"])
    ]

    rows = []

    for threshold in thresholds:
        rows.append(
            {
                "source": "doe",
                "constraint_label": "doe",
                "cm_min": float(threshold),
                "n_samples": int(doe_cm.size),
                "n_feasible": int(np.sum(doe_cm >= threshold)),
                "feasible_rate": (
                    float(np.mean(doe_cm >= threshold))
                    if doe_cm.size > 0
                    else np.nan
                ),
            }
        )

        for method in ("bo", "random"):
            group = valid.loc[
                (valid["method"] == method)
                & (valid["constraint_label"] == baseline_label)
            ]

            rows.append(
                {
                    "source": f"baseline_{method}",
                    "constraint_label": baseline_label,
                    "cm_min": float(threshold),
                    "n_samples": int(len(group)),
                    "n_feasible": int(np.sum(group["Cm"] >= threshold)),
                    "feasible_rate": (
                        float(np.mean(group["Cm"] >= threshold))
                        if len(group) > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)

def endurance_sensitivity(
    aggregate: pd.DataFrame,
    profile_drag_fractions: Iterable[float],
) -> pd.DataFrame:
    required = {
        "constraint_label",
        "cm_min",
        "mean_dLD_design_pct",
        "mean_dLD_fixed_cl_pct",
    }
    missing = required.difference(aggregate.columns)

    if missing:
        raise ValueError(f"aggregate is missing columns: {sorted(missing)}")

    fractions = [float(value) for value in profile_drag_fractions]

    if not fractions:
        raise ValueError("At least one profile-drag fraction is required")

    if any(not (0.0 < value < 1.0) for value in fractions):
        raise ValueError("profile-drag fractions must lie strictly in (0, 1)")

    rows = []

    for _, study in aggregate.iterrows():
        for fraction in fractions:
            epsilon_alpha = float(study["mean_dLD_design_pct"]) / 100.0
            epsilon_cl = float(study["mean_dLD_fixed_cl_pct"]) / 100.0
            profile_reduction_alpha = epsilon_alpha / (1.0 + epsilon_alpha)
            profile_reduction_cl = epsilon_cl / (1.0 + epsilon_cl)
            total_alpha = (
                fraction * profile_reduction_alpha
                / (1.0 - fraction * profile_reduction_alpha)
            )
            total_cl = (
                fraction * profile_reduction_cl
                / (1.0 - fraction * profile_reduction_cl)
            )

            rows.append(
                {
                    "constraint_label": str(study["constraint_label"]),
                    "cm_min": float(study["cm_min"]),
                    "profile_drag_fraction": fraction,
                    "airfoil_ld_gain_fixed_alpha_pct": 100.0 * epsilon_alpha,
                    "airfoil_ld_gain_fixed_cl_pct": 100.0 * epsilon_cl,
                    "profile_drag_reduction_fixed_alpha_pct": (
                        100.0 * profile_reduction_alpha
                    ),
                    "profile_drag_reduction_fixed_cl_pct": (
                        100.0 * profile_reduction_cl
                    ),
                    "aircraft_ld_gain_fixed_alpha_pct": 100.0 * total_alpha,
                    "aircraft_ld_gain_fixed_cl_pct": 100.0 * total_cl,
                    "endurance_gain_fixed_alpha_pct": 100.0 * total_alpha,
                    "endurance_gain_fixed_cl_pct": 100.0 * total_cl,
                    "battery_energy_saving_fixed_alpha_pct": (
                        100.0 * total_alpha / (1.0 + total_alpha)
                    ),
                    "battery_energy_saving_fixed_cl_pct": (
                        100.0 * total_cl / (1.0 + total_cl)
                    ),
                }
            )

    return pd.DataFrame(rows)
