"""Run and analyse the pitching-moment constraint ladder.

The script is a thin, reproducible driver around ``scripts/seed_check.py``.
Each constraint level is written to its own directory and never touches the
canonical Tier 1 artefacts.  After the runs finish, the per-seed summaries are
combined into the tables and figures used by the report and the paper.

Typical use
-----------
Run all three levels with ten seeds and five XFOIL evaluations per seed::

    python scripts/run_constraint_study.py

Reuse existing per-seed histories and regenerate only the report::

    python scripts/run_constraint_study.py --skip-runs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import configs as cfg
from src.optimization.constraint_plots import (
    plot_constraint_activation,
    plot_constraint_convergence,
    plot_constraint_tradeoff,
    plot_ld_vs_cm,
)
from src.optimization.constraint_study import (
    BASELINE_LABEL,
    PRIMARY_LABEL,
    STRESS_LABEL,
    STUDY_LEVELS,
    THRESHOLDS,
    aggregate_constraint_study,
    combine_convergence,
    combine_studies,
    compare_bo_vs_random,
    compare_constraint_levels,
    constraint_activation_table,
    load_histories,
)
from src.optimization.data import load_data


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
    parser.add_argument(
        "--output-root",
        type=Path,
        default=cfg.DATA_DIR / "constraint_studies",
        help="Root directory for the three constraint studies",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=cfg.FIGURES_DIR / "constraint_study",
        help="Directory for publication figures",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "docs" / "reports" / "constraint_study",
        help="Directory for paper-support tables",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse per-seed CSVs that already exist",
    )
    parser.add_argument(
        "--skip-runs",
        action="store_true",
        help="Analyse existing studies without invoking XFOIL",
    )
    return parser.parse_args()


def _run_seed_check(
    cm_min: float,
    study_dir: Path,
    seeds: Sequence[int],
    iterations: int,
    resume: bool,
) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "seed_check.py"),
        "--seeds",
        *[str(seed) for seed in seeds],
        "--iterations",
        str(iterations),
        "--cm-min",
        str(cm_min),
        "--output-dir",
        str(study_dir),
        "--no-canonical",
    ]

    if resume:
        command.append("--resume")

    environment = os.environ.copy()
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")

    print("\n" + "=" * 78)
    print(f"Constraint level Cm >= {cm_min:g}")
    print("=" * 78, flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def _to_markdown(
    frame: pd.DataFrame,
    path: Path,
    title: str,
    note: str | None = None,
) -> Path:
    lines = [f"# {title}", ""]

    if note:
        lines.extend([note, ""])

    lines.append(frame.to_markdown(index=False))
    lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip() or None


def _display_path(path: Path) -> str:
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(Path(path))


def _format_aggregate(aggregate: pd.DataFrame) -> pd.DataFrame:
    frame = aggregate[
        [
            "constraint_label",
            "cm_min",
            "method",
            "n_seeds",
            "mean",
            "std",
            "median",
            "min",
            "max",
            "mean_improvement_pct",
            "feasible_rate",
            "found_improvement_rate",
        ]
    ].copy()
    frame["mean"] = frame["mean"].map(lambda value: f"{value:.4f}")
    frame["std"] = frame["std"].map(lambda value: f"{value:.4f}")
    frame["median"] = frame["median"].map(lambda value: f"{value:.4f}")
    frame["min"] = frame["min"].map(lambda value: f"{value:.4f}")
    frame["max"] = frame["max"].map(lambda value: f"{value:.4f}")
    frame["mean_improvement_pct"] = frame["mean_improvement_pct"].map(
        lambda value: f"{value:+.4f}"
    )
    frame["feasible_rate"] = frame["feasible_rate"].map(
        lambda value: f"{value:.4f}"
    )
    frame["found_improvement_rate"] = frame["found_improvement_rate"].map(
        lambda value: f"{value:.4f}"
    )
    return frame


def _format_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    frame = comparison[
        [
            "constraint_label",
            "cm_min",
            "treatment",
            "control",
            "n_pairs",
            "mean_difference",
            "std_difference",
            "ci95_low",
            "ci95_high",
            "win_rate",
            "wilcoxon_p",
            "ttest_p",
            "mannwhitney_p",
        ]
    ].copy()

    for column in (
        "mean_difference",
        "std_difference",
        "ci95_low",
        "ci95_high",
    ):
        frame[column] = frame[column].map(lambda value: f"{value:+.4f}")

    frame["win_rate"] = frame["win_rate"].map(lambda value: f"{value:.4f}")

    for column in ("wilcoxon_p", "ttest_p", "mannwhitney_p"):
        frame[column] = frame[column].map(lambda value: f"{value:.4g}")

    return frame


def _format_level_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    frame = comparison[
        [
            "constraint_label",
            "baseline_label",
            "cm_min",
            "baseline_cm_min",
            "n_pairs",
            "mean_difference",
            "std_difference",
            "ci95_low",
            "ci95_high",
            "win_rate",
            "wilcoxon_p",
            "ttest_p",
            "mannwhitney_p",
        ]
    ].copy()

    for column in (
        "mean_difference",
        "std_difference",
        "ci95_low",
        "ci95_high",
    ):
        frame[column] = frame[column].map(lambda value: f"{value:+.4f}")

    frame["win_rate"] = frame["win_rate"].map(lambda value: f"{value:.4f}")

    for column in ("wilcoxon_p", "ttest_p", "mannwhitney_p"):
        frame[column] = frame[column].map(lambda value: f"{value:.4g}")

    return frame


def _format_activation(activation: pd.DataFrame) -> pd.DataFrame:
    frame = activation.copy()
    frame["feasible_rate"] = frame["feasible_rate"].map(
        lambda value: f"{value:.4f}"
    )
    return frame


def generate_report(
    output_root: Path,
    figures_dir: Path,
    reports_dir: Path,
    seeds: Sequence[int],
    iterations: int,
) -> Dict[str, object]:
    study_dirs = [
        Path(output_root) / label
        for _level, label, _phase in STUDY_LEVELS
    ]

    missing = [path for path in study_dirs if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing constraint-study directories: "
            + ", ".join(str(path) for path in missing)
        )

    combined, metadata_records = combine_studies(study_dirs)

    for record in metadata_records:
        record["directory"] = _display_path(Path(record["directory"]))
    aggregate = aggregate_constraint_study(combined)
    comparison = compare_bo_vs_random(combined)
    level_comparison = compare_constraint_levels(
        combined,
        baseline_label=BASELINE_LABEL,
    )
    curves = combine_convergence(study_dirs)
    histories = load_histories(study_dirs)

    doe = load_data(cfg.DATA_DIR / "doe_dataset.csv")
    doe_cm = doe["Cm"].to_numpy(dtype=float)
    doe_ld = -doe["obj"].to_numpy(dtype=float)
    activation = constraint_activation_table(
        histories=histories,
        doe_cm=doe_cm,
        baseline_label=BASELINE_LABEL,
        thresholds=THRESHOLDS,
    )

    output_root = Path(output_root)
    figures_dir = Path(figures_dir)
    reports_dir = Path(reports_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(output_root / "combined_summary.csv", index=False)
    aggregate.to_csv(output_root / "aggregate.csv", index=False)
    comparison.to_csv(output_root / "bo_vs_random.csv", index=False)
    level_comparison.to_csv(
        output_root / "constraint_comparison.csv",
        index=False,
    )
    curves.to_csv(output_root / "combined_convergence.csv", index=False)
    activation.to_csv(output_root / "activation.csv", index=False)

    phase_labels = {
        float(level): phase for level, _label, phase in STUDY_LEVELS
    }
    baseline_mask = (
        np.isfinite(doe_cm)
        & np.isfinite(doe_ld)
        & (doe_cm >= -0.10)
    )
    incumbent_ld = float(np.max(doe_ld[baseline_mask]))
    figure_paths = {
        "tradeoff": plot_constraint_tradeoff(
            aggregate,
            figures_dir / "constraint_tradeoff.png",
            incumbent_ld=incumbent_ld,
            phase_labels=phase_labels,
        ),
        "convergence": plot_constraint_convergence(
            curves,
            figures_dir / "constraint_convergence.png",
            incumbent_ld=incumbent_ld,
        ),
        "ld_vs_cm": plot_ld_vs_cm(
            histories,
            doe_cm,
            doe_ld,
            figures_dir / "ld_vs_cm.png",
            primary_limit=-0.03,
        ),
        "activation": plot_constraint_activation(
            activation,
            combined,
            figures_dir / "constraint_activation.png",
            thresholds=THRESHOLDS,
        ),
    }

    _to_markdown(
        _format_aggregate(aggregate),
        reports_dir / "constraint_aggregate.md",
        "Constraint-study aggregate results",
        "Mean and standard deviation are across seeds. Feasibility is "
        "measured under each study's own Cm limit.",
    )
    _to_markdown(
        _format_comparison(comparison),
        reports_dir / "constraint_bo_vs_random.md",
        "BO versus random search at each constraint level",
        "Paired by seed. Positive differences favour BO.",
    )
    _to_markdown(
        _format_level_comparison(level_comparison),
        reports_dir / "constraint_comparison.md",
        "Effect of tightening the Cm constraint",
        "Paired by seed. Each tighter level is compared with the "
        f"{BASELINE_LABEL} baseline; negative differences are the cost of "
        "the tighter limit.",
    )
    _to_markdown(
        _format_activation(activation),
        reports_dir / "constraint_activation.md",
        "Constraint activation",
        "Fractions are computed from valid XFOIL evaluations. The baseline "
        "BO row shows how often the original policy would satisfy each "
        "proposed limit.",
    )

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "baseline_label": BASELINE_LABEL,
        "primary_label": PRIMARY_LABEL,
        "stress_label": STRESS_LABEL,
        "thresholds": [float(value) for value in THRESHOLDS],
        "seeds": [int(seed) for seed in seeds],
        "n_iterations": int(iterations),
        "n_doe": int(len(doe)),
        "incumbent_ld": incumbent_ld,
        "studies": metadata_records,
        "files": {
            "combined_summary": _display_path(
                output_root / "combined_summary.csv"
            ),
            "aggregate": _display_path(output_root / "aggregate.csv"),
            "bo_vs_random": _display_path(
                output_root / "bo_vs_random.csv"
            ),
            "constraint_comparison": _display_path(
                output_root / "constraint_comparison.csv"
            ),
            "combined_convergence": _display_path(
                output_root / "combined_convergence.csv"
            ),
            "activation": _display_path(output_root / "activation.csv"),
            "figures": {
                key: _display_path(path)
                for key, path in figure_paths.items()
            },
            "reports": {
                "aggregate": _display_path(
                    reports_dir / "constraint_aggregate.md"
                ),
                "bo_vs_random": _display_path(
                    reports_dir / "constraint_bo_vs_random.md"
                ),
                "constraint_comparison": _display_path(
                    reports_dir / "constraint_comparison.md"
                ),
                "activation": _display_path(
                    reports_dir / "constraint_activation.md"
                ),
            },
        },
    }

    with open(
        output_root / "study_manifest.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)

    print("\nConstraint-study aggregate")
    print(
        aggregate[
            [
                "constraint_label",
                "method",
                "n_seeds",
                "mean",
                "std",
                "feasible_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nBO versus random")
    print(
        comparison[
            [
                "constraint_label",
                "mean_difference",
                "ci95_low",
                "ci95_high",
                "win_rate",
                "wilcoxon_p",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print("\nCost of tightening the constraint")
    print(
        level_comparison[
            [
                "constraint_label",
                "baseline_label",
                "mean_difference",
                "ci95_low",
                "ci95_high",
                "wilcoxon_p",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print("\nFigures")
    for key, path in figure_paths.items():
        print(f"  {key}: {path}")
    print("\nManifest:", output_root / "study_manifest.json")

    return manifest


def main() -> int:
    args = parse_args()
    seeds: List[int] = list(dict.fromkeys(args.seeds))

    if len(seeds) == 0:
        raise ValueError("At least one seed is required")

    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")

    output_root = Path(args.output_root)

    if not args.skip_runs:
        for cm_min, label, _phase in STUDY_LEVELS:
            _run_seed_check(
                cm_min=cm_min,
                study_dir=output_root / label,
                seeds=seeds,
                iterations=args.iterations,
                resume=args.resume,
            )

    generate_report(
        output_root=output_root,
        figures_dir=Path(args.figures_dir),
        reports_dir=Path(args.reports_dir),
        seeds=seeds,
        iterations=args.iterations,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
