#quick check use this: python scripts/seed_check.py  --seeds 0 1 2 3 4
from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.optimization.baselines import run_random_search
from src.optimization.bo_loop import best_feasible_objective, run_bo
from src.optimization.data import load_data, prepdata
from src.optimization.study import (
    aggregate_runs,
    best_so_far_curve,
    compare_methods,
    run_metrics,
)
from src.optimization.surrogate import (
    LENGTH_SCALE_PRIOR_MEAN,
    LENGTH_SCALE_PRIOR_SIGMA,
    NOISE_PRIOR_MEAN,
    NOISE_PRIOR_SIGMA,
    crossvalidate,
    fit_gp,
    kernel_diagnostics,
)
from src.optimization.z_constraint import resolve_cm_min


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(10)),
        help="Seeds to run (default: 0..9)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="XFOIL evaluations per seed and method",
    )
    parser.add_argument("--xi", type=float, default=1e-3, help="EI margin")
    parser.add_argument(
        "--avoid-radius",
        type=float,
        default=0.01,
        help="Minimum Euclidean distance between candidates",
    )
    parser.add_argument(
        "--cm-min",
        type=float,
        default=None,
        help=(
            "Explicit pitching-moment lower bound. Default: automatic "
            "selection from the DOE."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cfg.DATA_DIR / "tier1",
        help="Study output directory",
    )
    parser.add_argument(
        "--no-canonical",
        action="store_true",
        help=(
            "Write only study-local artefacts. Do not overwrite the canonical "
            "bo_history.csv, model metadata, or Tier 1 figures."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse per-seed CSVs that already exist",
    )
    return parser.parse_args()


def _run_one(
    method: str,
    seed: int,
    X: np.ndarray,
    y_obj: np.ndarray,
    y_cm: np.ndarray,
    runner,
    cm_min: float,
    args: argparse.Namespace,
) -> pd.DataFrame:
    if method == "bo":
        return run_bo(
            X=X,
            y_obj=y_obj,
            y_cm=y_cm,
            runner=runner,
            cm_min=cm_min,
            seed=seed,
            n_iterations=args.iterations,
            xi=args.xi,
            avoid_radius=args.avoid_radius,
            use_cm_constraint=True,
            log_fn=None,
        )

    if method == "random":
        return run_random_search(
            seed=seed,
            n_iterations=args.iterations,
            runner=runner,
            initial_points=X,
            avoid_radius=args.avoid_radius,
            log_fn=None,
        )

    raise ValueError(f"Unknown method: {method}")


def _plot_final_ld(
    summary: pd.DataFrame,
    incumbent_ld: float,
    path: Path,
) -> None:
    methods = ["bo", "random"]
    labels = {"bo": "BO (CEI)", "random": "Random search"}
    colors = {"bo": "#18669e", "random": "#d62728"}

    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for position, method in enumerate(methods):
        group = summary.loc[summary["method"] == method]
        values = group["final_best_feasible_ld"].to_numpy(dtype=float)
        jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0.0]

        ax.scatter(
            position + np.asarray(jitter),
            values,
            color=colors[method],
            alpha=0.75,
            s=45,
            label=labels[method],
            zorder=3,
        )
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        ax.errorbar(
            position,
            mean,
            yerr=std,
            fmt="D",
            color="black",
            markersize=7,
            capsize=6,
            zorder=4,
        )
        ax.annotate(
            f"{mean:.2f} ± {std:.2f}",
            xy=(position, mean),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.axhline(
        incumbent_ld,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"DOE incumbent ({incumbent_ld:.2f})",
    )
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([labels[method] for method in methods])
    ax.set_ylabel("Final best feasible L/D")
    ax.set_title("Equal-budget comparison (5 XFOIL evaluations per seed)")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_convergence(
    curves: pd.DataFrame,
    incumbent_ld: float,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    colors = {"bo": "#1f77b4", "random": "#d62728"}
    labels = {"bo": "BO (CEI)", "random": "Random search"}

    for method in ["bo", "random"]:
        group = curves.loc[curves["method"] == method]
        pivot = group.pivot_table(
            index="iteration",
            columns="seed",
            values="best_ld",
        )
        mean = pivot.mean(axis=1)
        low = pivot.min(axis=1)
        high = pivot.max(axis=1)

        ax.plot(
            mean.index,
            mean.to_numpy(),
            marker="o",
            color=colors[method],
            label=labels[method],
        )
        ax.fill_between(
            mean.index,
            low.to_numpy(),
            high.to_numpy(),
            color=colors[method],
            alpha=0.15,
        )

    ax.axhline(
        incumbent_ld,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label="DOE incumbent",
    )
    ax.set_xlabel("Evaluation number")
    ax.set_ylabel("Best feasible L/D")
    ax.set_title("Best-so-far convergence (mean, min–max band)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_gp_validation(
    y_obj: np.ndarray,
    cv_obj: Dict[str, object],
    y_cm: np.ndarray,
    cv_cm: Dict[str, object],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))

    panels = [
        (axes[0], y_obj, cv_obj, "Objective (−L/D)"),
        (axes[1], y_cm, cv_cm, "Pitching moment Cm"),
    ]

    for ax, target, cv, title in panels:
        predictions = np.asarray(cv["predictions"], dtype=float)
        ax.scatter(target, predictions, alpha=0.7, s=30)
        limits = [
            min(float(np.min(target)), float(np.min(predictions))),
            max(float(np.max(target)), float(np.max(predictions))),
        ]
        ax.plot(limits, limits, "k--", linewidth=1.0)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(
            f"{title}\n"
            f"R² = {cv['r2']:.4f} ± {cv['r2_std']:.4f}, "
            f"RMSE = {cv['rmse']:.4g}"
        )
        ax.grid(True, alpha=0.35)

    fig.suptitle("Repeated 5-fold GP cross-validation (5 repeats)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    seeds: List[int] = list(dict.fromkeys(args.seeds))

    if len(seeds) == 0:
        raise ValueError("At least one seed is required")

    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bo").mkdir(parents=True, exist_ok=True)
    (output_dir / "random").mkdir(parents=True, exist_ok=True)

    dataset_path = cfg.DATA_DIR / "doe_dataset.csv"
    df = load_data(dataset_path)
    X, y_obj, y_cm, _usable = prepdata(
        df,
        obj_col="obj",
        cm_col="Cm",
        require_cm=True,
    )

    if len(X) < 30:
        raise ValueError("Not enough usable DOE samples. Need at least 30.")

    cm_min = resolve_cm_min(y_cm, args.cm_min)
    feasible_mask = np.isfinite(y_cm) & (y_cm >= cm_min)
    feasible_ratio = float(np.mean(feasible_mask))
    n_feasible_doe = int(np.sum(feasible_mask))
    n_infeasible_doe = int(np.sum(~feasible_mask))
    constraint_source = "cli" if args.cm_min is not None else "auto"

    incumbent_obj = best_feasible_objective(y_obj, y_cm, cm_min)
    incumbent_ld = -incumbent_obj

    print("DOE samples:", len(X))
    print("Incumbent L/D:", incumbent_ld)
    print("Cm constraint:", cm_min)
    print(
        "DOE constraint status:",
        f"{n_feasible_doe}/{len(X)} feasible",
        f"(ratio {feasible_ratio:.3f}, source {constraint_source})",
    )
    print("Seeds:", seeds)
    print("Evaluations per seed:", args.iterations)

    runner = xfoilrunner()
    summary_rows = []
    curve_rows = []

    for method in ["bo", "random"]:
        for seed in seeds:
            path = output_dir / method / f"seed_{seed}.csv"
            runtime = np.nan

            if args.resume and path.exists():
                history = pd.read_csv(path)
                print(f"[{method} seed {seed}] resumed {path}")
            else:
                started = time.perf_counter()
                history = _run_one(
                    method=method,
                    seed=seed,
                    X=X,
                    y_obj=y_obj,
                    y_cm=y_cm,
                    runner=runner,
                    cm_min=cm_min,
                    args=args,
                )
                runtime = time.perf_counter() - started
                history.to_csv(path, index=False)
                print(f"[{method} seed {seed}] wrote {path}")

            metrics = run_metrics(history, incumbent_obj, cm_min)
            summary_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "runtime_s": runtime,
                    **metrics,
                }
            )

            curve = best_so_far_curve(
                history,
                incumbent_obj,
                n_iterations=args.iterations,
                cm_min=cm_min,
            )

            for iteration, best_ld in enumerate(curve):
                curve_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "iteration": iteration,
                        "best_ld": float(best_ld),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)

    curves = pd.DataFrame(curve_rows)
    curves.to_csv(output_dir / "convergence.csv", index=False)

    aggregate = aggregate_runs(summary)
    comparison = compare_methods(summary, treatment="bo", control="random")

    print("\nPer-seed results")
    print(
        summary[
            [
                "method",
                "seed",
                "final_best_feasible_ld",
                "improvement_pct",
                "best_cm",
                "n_valid",
                "n_failed",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nAggregate")
    for method in ["bo", "random"]:
        stats = aggregate[method]["final_best_feasible_ld"]
        print(
            f"  {method:6s}: {stats['mean']:.3f} +/- {stats['std']:.3f} "
            f"(min {stats['min']:.3f}, max {stats['max']:.3f}, n={stats['n']})"
        )

    print("\nPaired BO - random")
    for key in (
        "n_pairs",
        "mean_difference",
        "std_difference",
        "ci95_low",
        "ci95_high",
        "win_rate",
        "wilcoxon_p",
        "ttest_p",
        "mannwhitney_p",
    ):
        print(f"  {key}: {comparison[key]}")

    print("\nSurrogate cross-validation ...")
    cv_obj = crossvalidate(
        X,
        y_obj,
        k=5,
        seed=0,
        n_repeats=5,
        kernel="ard",
    )
    cv_cm = crossvalidate(
        X,
        y_cm,
        k=5,
        seed=0,
        n_repeats=5,
        kernel="ard",
    )

    gp_obj = fit_gp(X, y_obj, random_state=0, kernel="ard")
    gp_cm = fit_gp(X, y_cm, random_state=0, kernel="ard")

    surrogate_summary = {
        "objective": {
            "r2": cv_obj["r2"],
            "r2_std": cv_obj["r2_std"],
            "rmse": cv_obj["rmse"],
            "rmse_std": cv_obj["rmse_std"],
            "mae": cv_obj["mae"],
            "standardized_residual_mean": cv_obj["standardized_residual_mean"],
            "standardized_residual_std": cv_obj["standardized_residual_std"],
            "kernel": kernel_diagnostics(gp_obj),
        },
        "cm": {
            "r2": cv_cm["r2"],
            "r2_std": cv_cm["r2_std"],
            "rmse": cv_cm["rmse"],
            "rmse_std": cv_cm["rmse_std"],
            "mae": cv_cm["mae"],
            "standardized_residual_mean": cv_cm["standardized_residual_mean"],
            "standardized_residual_std": cv_cm["standardized_residual_std"],
            "kernel": kernel_diagnostics(gp_cm),
        },
        "n_repeats": 5,
        "n_splits": 5,
    }

    if args.no_canonical:
        figure_dir = output_dir / "figures"
        gp_figure = figure_dir / "gp_validation.png"
        final_ld_figure = figure_dir / "final_ld.png"
        convergence_figure = figure_dir / "convergence.png"
    else:
        figure_dir = cfg.FIGURES_DIR
        gp_figure = figure_dir / "tier1_gp_validation.png"
        final_ld_figure = figure_dir / "tier1_final_ld.png"
        convergence_figure = figure_dir / "tier1_convergence.png"

    _plot_gp_validation(
        y_obj,
        cv_obj,
        y_cm,
        cv_cm,
        gp_figure,
    )

    bo_summary = summary.loc[summary["method"] == "bo"].sort_values(
        ["final_best_feasible_ld", "best_new_feasible_ld", "seed"],
        ascending=[False, False, True],
    )
    best_bo = bo_summary.iloc[0]
    best_seed = int(best_bo["seed"])
    best_history_path = output_dir / "bo" / f"seed_{best_seed}.csv"
    best_history = pd.read_csv(best_history_path)
    best_history_output = (
        output_dir / "best_bo_history.csv"
        if args.no_canonical
        else cfg.DATA_DIR / "bo_history.csv"
    )
    best_history.to_csv(best_history_output, index=False)

    study = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.relative_to(ROOT)),
        "n_doe": int(len(X)),
        "incumbent_ld": float(incumbent_ld),
        "cm_min": float(cm_min),
        "constraint": {
            "cm_min": float(cm_min),
            "feasible_ratio": feasible_ratio,
            "n_feasible_doe": n_feasible_doe,
            "n_infeasible_doe": n_infeasible_doe,
            "source": constraint_source,
        },
        "canonical": not args.no_canonical,
        "n_iterations": int(args.iterations),
        "seeds": seeds,
        "methods": ["bo", "random"],
        "selection_rule": (
            "max final_best_feasible_ld across BO seeds; ties broken by "
            "best_new_feasible_ld then seed"
        ),
        "best_seed": best_seed,
        "best_final_feasible_ld": float(best_bo["final_best_feasible_ld"]),
        "aggregate": aggregate,
        "comparison": comparison,
        "surrogate": surrogate_summary,
        "config": {
            "xi": float(args.xi),
            "avoid_radius": float(args.avoid_radius),
            "kernel": "ard",
            "length_scale_prior_mean": float(LENGTH_SCALE_PRIOR_MEAN),
            "length_scale_prior_sigma": float(LENGTH_SCALE_PRIOR_SIGMA),
            "noise_prior_mean": float(NOISE_PRIOR_MEAN),
            "noise_prior_sigma": float(NOISE_PRIOR_SIGMA),
            "re": float(cfg.RE),
            "aoa": float(cfg.AOA),
            "xfoil_iter": int(cfg.ITER),
            "n_points_design": int(cfg.N_POINTS_DESIGN),
        },
    }

    if args.no_canonical:
        study_path = output_dir / "study.json"
    else:
        cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        study_path = cfg.MODELS_DIR / "bo_study.json"

    with open(study_path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(study), handle, indent=2, allow_nan=False)

    constraint_config = {
        "cm_min": float(cm_min),
        "feasible_ratio": feasible_ratio,
        "n_feasible_doe": n_feasible_doe,
        "n_infeasible_doe": n_infeasible_doe,
        "source": constraint_source,
        "constraint_type": "Cm >= cm_min",
        "seeds": seeds,
        "n_iterations": int(args.iterations),
        "best_seed": best_seed,
        "selection_rule": study["selection_rule"],
    }
    with open(output_dir / "constraint_config.json", "w", encoding="utf-8") as handle:
        json.dump(_json_safe(constraint_config), handle, indent=2, allow_nan=False)

    if not args.no_canonical:
        with open(
            cfg.MODELS_DIR / "constraint_config.json",
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                _json_safe(constraint_config),
                handle,
                indent=2,
                allow_nan=False,
            )

    _plot_final_ld(
        summary,
        incumbent_ld,
        final_ld_figure,
    )
    _plot_convergence(
        curves,
        incumbent_ld,
        convergence_figure,
    )

    print("\nBest BO seed:", best_seed)
    print("Best history:", best_history_output)
    print("Study metadata:", study_path)
    print("Summary:", output_dir / "summary.csv")
    print("Constraint config:", output_dir / "constraint_config.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
