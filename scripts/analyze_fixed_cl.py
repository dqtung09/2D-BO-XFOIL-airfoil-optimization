"""Fixed-lift analysis of the constraint-study designs.

The optimizer evaluates every airfoil at a fixed angle of attack
(``alpha = 4 deg``).  A fixed-wing UAV, however, trims at a lift coefficient
set by its weight and cruise speed.  This script re-evaluates the DOE
incumbent and the best BO design from every seed at a wider angle-of-attack
range, interpolates the drag and pitching moment at the incumbent's lift
coefficient, and reports the fixed-lift efficiency change.

The output is used to translate airfoil-level L/D gains into first-order
battery-endurance estimates for low-altitude UAVs.  The translation is
deliberately conservative: only the profile-drag share of the aircraft drag
budget is assumed to benefit from the airfoil shape change.

Typical use::

    python scripts/analyze_fixed_cl.py

The script requires XFOIL and writes its results next to the constraint-study
tables.  It does not modify the canonical Tier 1 artefacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.constraints1 import N_CAMBER, N_THICK, N_VARS, unit_to_physZ
from src.geometry.cst import new_airfoil
from src.optimization.constraint_study import (
    STUDY_LEVELS,
    endurance_sensitivity,
)

Z_COLS = [f"z{i}" for i in range(N_VARS)]
PROFILE_DRAG_FRACTIONS = (0.40, 0.50, 0.60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=cfg.DATA_DIR / "constraint_studies",
        help="Root directory of the three constraint studies",
    )
    parser.add_argument(
        "--doe-path",
        type=Path,
        default=cfg.DATA_DIR / "doe_dataset.csv",
        help="DOE dataset used to define the fixed-lift target",
    )
    parser.add_argument(
        "--target-cl",
        type=float,
        default=None,
        help=(
            "Target lift coefficient. Default: the DOE incumbent's Cl at the "
            "design point."
        ),
    )
    parser.add_argument(
        "--alpha-start",
        type=float,
        default=-2.0,
        help="Start of the XFOIL angle-of-attack sweep",
    )
    parser.add_argument(
        "--alpha-end",
        type=float,
        default=8.0,
        help="End of the XFOIL angle-of-attack sweep",
    )
    parser.add_argument(
        "--alpha-step",
        type=float,
        default=0.5,
        help="Angle-of-attack step",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="XFOIL timeout per polar",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to analyse. Default: the seeds recorded in study.json",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse rows already present in fixed_cl_analysis.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Per-design CSV. Default: <output-root>/fixed_cl_analysis.csv",
    )
    parser.add_argument(
        "--aggregate-csv",
        type=Path,
        default=None,
        help="Aggregate CSV. Default: <output-root>/fixed_cl_aggregate.csv",
    )
    parser.add_argument(
        "--endurance-csv",
        type=Path,
        default=None,
        help=(
            "Endurance sensitivity CSV. Default: "
            "<output-root>/endurance_sensitivity.csv"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "docs" / "reports" / "constraint_study" / "fixed_cl_analysis.md",
        help="Markdown report",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=cfg.FIGURES_DIR / "constraint_study",
        help="Directory for the fixed-lift figures",
    )
    return parser.parse_args()


def _load_incumbent(doe_path: Path) -> pd.Series:
    doe = pd.read_csv(doe_path)

    if "obj" not in doe.columns:
        raise ValueError(f"{doe_path} is missing the 'obj' column")

    valid = doe.loc[
        doe["geom_valid"].astype(bool)
        & doe["xfoil_ok"].astype(bool)
        & np.isfinite(doe["obj"])
        & np.isfinite(doe["Cl"])
        & np.isfinite(doe["Cd"])
        & np.isfinite(doe["Cm"])
    ]

    if len(valid) == 0:
        raise ValueError("No valid DOE samples found")

    return valid.loc[valid["obj"].idxmin()]


def _best_feasible_row(
    history: pd.DataFrame,
    cm_min: float,
) -> Optional[pd.Series]:
    valid = history.loc[
        history["xfoil_ok"].astype(bool)
        & history["alpha_ok"].astype(bool)
        & np.isfinite(history["obj"])
        & np.isfinite(history["Cl"])
        & np.isfinite(history["Cd"])
        & np.isfinite(history["Cm"])
    ]

    feasible = valid.loc[valid["Cm"] >= float(cm_min)]

    if len(feasible) == 0:
        return None

    return feasible.loc[feasible["obj"].idxmin()]


def _coords_from_row(row: pd.Series) -> np.ndarray:
    z_unit = row[Z_COLS].to_numpy(dtype=float)
    z_phys = unit_to_physZ(z_unit)
    coords, _x, _camber, _thickness = new_airfoil(
        camber_coeffs=z_phys[:N_CAMBER].tolist(),
        thickness_coeffs=z_phys[N_CAMBER:].tolist(),
        n_points=cfg.N_POINTS_DESIGN,
    )
    return coords


def _interpolate_at_cl(
    polar: Dict[str, np.ndarray],
    target_cl: float,
) -> Optional[Dict[str, float]]:
    required = {"alpha", "CL", "CD", "CM"}
    missing = required.difference(polar)

    if missing:
        return None

    alpha = np.asarray(polar["alpha"], dtype=float)
    cl = np.asarray(polar["CL"], dtype=float)
    cd = np.asarray(polar["CD"], dtype=float)
    cm = np.asarray(polar["CM"], dtype=float)
    mask = np.isfinite(alpha) & np.isfinite(cl) & np.isfinite(cd) & np.isfinite(cm)

    if np.sum(mask) < 2:
        return None

    alpha = alpha[mask]
    cl = cl[mask]
    cd = cd[mask]
    cm = cm[mask]
    order = np.argsort(cl)
    alpha = alpha[order]
    cl = cl[order]
    cd = cd[order]
    cm = cm[order]

    if not (cl.min() <= target_cl <= cl.max()):
        return None

    return {
        "alpha": float(np.interp(target_cl, cl, alpha)),
        "Cd": float(np.interp(target_cl, cl, cd)),
        "Cm": float(np.interp(target_cl, cl, cm)),
    }


def _to_markdown(
    frame: pd.DataFrame,
    path: Path,
    title: str,
    note: str,
) -> Path:
    lines = [f"# {title}", "", note, ""]
    lines.append(frame.to_markdown(index=False))
    lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    output_csv = (
        Path(args.output_csv)
        if args.output_csv is not None
        else output_root / "fixed_cl_analysis.csv"
    )
    aggregate_csv = (
        Path(args.aggregate_csv)
        if args.aggregate_csv is not None
        else output_root / "fixed_cl_aggregate.csv"
    )
    endurance_csv = (
        Path(args.endurance_csv)
        if args.endurance_csv is not None
        else output_root / "endurance_sensitivity.csv"
    )
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    incumbent = _load_incumbent(Path(args.doe_path))
    target_cl = (
        float(args.target_cl)
        if args.target_cl is not None
        else float(incumbent["Cl"])
    )
    incumbent_ld = float(incumbent["L_over_D"])
    runner = xfoilrunner(
        astart=float(args.alpha_start),
        aend=float(args.alpha_end),
        astep=float(args.alpha_step),
        iter=cfg.ITER,
        timeout=float(args.timeout),
    )

    existing = pd.DataFrame()

    if args.resume and output_csv.exists():
        existing = pd.read_csv(output_csv)
        print(f"Resuming from {output_csv} ({len(existing)} rows)")

    rows: List[Dict[str, Any]] = []
    incumbent_polar: Optional[pd.DataFrame] = None

    print(f"Target lift coefficient (DOE incumbent): {target_cl:.6f}")
    print(f"DOE incumbent L/D: {incumbent_ld:.6f}")
    print("Running incumbent polar ...")
    incumbent_coords = _coords_from_row(incumbent)
    incumbent_raw = runner.run_coords(incumbent_coords)

    if incumbent_raw is not None:
        incumbent_polar = pd.DataFrame(
            {
                "CL": incumbent_raw["CL"],
                "CD": incumbent_raw["CD"],
                "CM": incumbent_raw["CM"],
            }
        )
        incumbent_fixed = _interpolate_at_cl(incumbent_raw, target_cl)

        if incumbent_fixed is not None:
            print(
                "Incumbent fixed-lift point: "
                f"alpha={incumbent_fixed['alpha']:.4f} deg, "
                f"Cd={incumbent_fixed['Cd']:.6f}, "
                f"Cm={incumbent_fixed['Cm']:.6f}"
            )

    best_polars: Dict[str, pd.DataFrame] = {}

    for cm_min, label, _phase in STUDY_LEVELS:
        study_dir = output_root / label
        summary_path = study_dir / "summary.csv"
        study_path = study_dir / "study.json"

        if not summary_path.exists() or not study_path.exists():
            raise FileNotFoundError(
                f"Missing constraint study artefacts under {study_dir}"
            )

        metadata = json.loads(study_path.read_text(encoding="utf-8"))
        seeds = (
            [int(seed) for seed in args.seeds]
            if args.seeds is not None
            else [int(seed) for seed in metadata.get("seeds", [])]
        )

        if not seeds:
            raise ValueError(f"{study_path} does not define any seeds")

        for seed in seeds:
            key = (label, int(seed))

            if len(existing) > 0:
                match = existing.loc[
                    (existing["constraint_label"] == label)
                    & (existing["seed"] == int(seed))
                    & existing["polar_ok"].astype(bool)
                ]

                if len(match) > 0:
                    rows.append(match.iloc[0].to_dict())
                    continue

            history_path = study_dir / "bo" / f"seed_{seed}.csv"

            if not history_path.exists():
                print(f"[{label} seed {seed}] missing history; skipped")
                continue

            history = pd.read_csv(history_path)
            best = _best_feasible_row(history, cm_min)

            if best is None:
                print(f"[{label} seed {seed}] no feasible design; skipped")
                continue

            print(f"[{label} seed {seed}] running polar ...", flush=True)
            coords = _coords_from_row(best)
            polar_raw = runner.run_coords(coords)
            fixed = (
                _interpolate_at_cl(polar_raw, target_cl)
                if polar_raw is not None
                else None
            )
            polar_ok = polar_raw is not None and fixed is not None

            row: Dict[str, Any] = {
                "constraint_label": label,
                "cm_min": float(cm_min),
                "seed": int(seed),
                "polar_ok": bool(polar_ok),
                "Cl_design": float(best["Cl"]),
                "Cd_design": float(best["Cd"]),
                "Cm_design": float(best["Cm"]),
                "LD_design": float(best["L_over_D"]),
                "dLD_design_pct": (
                    (float(best["L_over_D"]) / incumbent_ld - 1.0) * 100.0
                ),
            }

            if polar_ok:
                fixed_cd = float(fixed["Cd"])
                fixed_ld = float(target_cl / fixed_cd)
                row.update(
                    {
                        "alpha_fixed_cl": float(fixed["alpha"]),
                        "Cd_fixed_cl": fixed_cd,
                        "Cm_fixed_cl": float(fixed["Cm"]),
                        "LD_fixed_cl": fixed_ld,
                        "dCd_fixed_cl_pct": (
                            (fixed_cd / float(incumbent["Cd"]) - 1.0) * 100.0
                        ),
                        "dLD_fixed_cl_pct": (
                            (fixed_ld / incumbent_ld - 1.0) * 100.0
                        ),
                        "Cm_fixed_cl_feasible": bool(
                            float(fixed["Cm"]) >= float(cm_min)
                        ),
                    }
                )

                if (
                    label not in best_polars
                    or fixed_ld
                    > float(
                        best_polars[label].attrs.get("fixed_ld", -np.inf)
                    )
                ):
                    polar_frame = pd.DataFrame(
                        {
                            "CL": polar_raw["CL"],
                            "CD": polar_raw["CD"],
                            "CM": polar_raw["CM"],
                        }
                    )
                    polar_frame.attrs["fixed_ld"] = fixed_ld
                    polar_frame.attrs["seed"] = int(seed)
                    best_polars[label] = polar_frame
            else:
                row.update(
                    {
                        "alpha_fixed_cl": np.nan,
                        "Cd_fixed_cl": np.nan,
                        "Cm_fixed_cl": np.nan,
                        "LD_fixed_cl": np.nan,
                        "dCd_fixed_cl_pct": np.nan,
                        "dLD_fixed_cl_pct": np.nan,
                        "Cm_fixed_cl_feasible": False,
                    }
                )

            rows.append(row)

    results = pd.DataFrame(rows)

    if len(results) == 0:
        raise RuntimeError("No fixed-lift results were produced")

    results = results.sort_values(
        ["cm_min", "seed"], ascending=[False, True]
    ).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)

    aggregate_rows = []

    for (label, cm_min), group in results.groupby(
        ["constraint_label", "cm_min"],
        sort=False,
    ):
        valid = group.loc[group["polar_ok"].astype(bool)]
        aggregate_rows.append(
            {
                "constraint_label": label,
                "cm_min": float(cm_min),
                "n_seeds": int(len(group)),
                "n_polar_ok": int(len(valid)),
                "mean_dLD_design_pct": float(
                    group["dLD_design_pct"].mean()
                ),
                "std_dLD_design_pct": float(
                    group["dLD_design_pct"].std(ddof=1)
                ),
                "mean_dLD_fixed_cl_pct": float(
                    valid["dLD_fixed_cl_pct"].mean()
                ),
                "std_dLD_fixed_cl_pct": float(
                    valid["dLD_fixed_cl_pct"].std(ddof=1)
                ),
                "mean_dCd_fixed_cl_pct": float(
                    valid["dCd_fixed_cl_pct"].mean()
                ),
                "std_dCd_fixed_cl_pct": float(
                    valid["dCd_fixed_cl_pct"].std(ddof=1)
                ),
                "mean_alpha_fixed_cl": float(
                    valid["alpha_fixed_cl"].mean()
                ),
                "mean_Cm_fixed_cl": float(valid["Cm_fixed_cl"].mean()),
                "fixed_cl_cm_feasible_rate": float(
                    valid["Cm_fixed_cl_feasible"].astype(bool).mean()
                ),
            }
        )

    aggregate = pd.DataFrame(aggregate_rows).sort_values(
        "cm_min", ascending=False
    ).reset_index(drop=True)
    aggregate.to_csv(aggregate_csv, index=False)

    endurance = endurance_sensitivity(aggregate, PROFILE_DRAG_FRACTIONS)
    endurance.to_csv(endurance_csv, index=False)

    report_rows = aggregate[
        [
            "constraint_label",
            "cm_min",
            "n_seeds",
            "mean_dLD_design_pct",
            "std_dLD_design_pct",
            "mean_dLD_fixed_cl_pct",
            "std_dLD_fixed_cl_pct",
            "mean_dCd_fixed_cl_pct",
            "fixed_cl_cm_feasible_rate",
        ]
    ].copy()

    for column in report_rows.columns:
        if column in {"constraint_label", "cm_min", "n_seeds"}:
            continue
        report_rows[column] = report_rows[column].map(
            lambda value: f"{value:.4f}"
        )

    endurance_report = endurance[
        [
            "constraint_label",
            "cm_min",
            "profile_drag_fraction",
            "airfoil_ld_gain_fixed_alpha_pct",
            "airfoil_ld_gain_fixed_cl_pct",
            "endurance_gain_fixed_alpha_pct",
            "endurance_gain_fixed_cl_pct",
            "battery_energy_saving_fixed_cl_pct",
        ]
    ].copy()

    for column in endurance_report.columns:
        if column in {"constraint_label", "cm_min", "profile_drag_fraction"}:
            continue
        endurance_report[column] = endurance_report[column].map(
            lambda value: f"{value:.3f}"
        )

    note = (
        "The fixed-lift target is the DOE incumbent's lift coefficient at the "
        "design point. `mean_dLD_design_pct` is the airfoil L/D gain at fixed "
        "angle of attack; `mean_dLD_fixed_cl_pct` is the gain at the fixed "
        "lift coefficient. `fixed_cl_cm_feasible_rate` is the fraction of "
        "seeds whose pitching moment still satisfies the study's Cm limit at "
        "the fixed-lift point. Endurance gains assume a fixed aircraft weight, "
        "cruise speed, battery energy, and propulsive efficiency, and that "
        "only the profile-drag share of total drag benefits from the airfoil. "
        "Because those quantities are fixed, the percentage gain is "
        "independent of absolute aircraft size, speed, or battery capacity; "
        "only the profile-drag share matters. A constant-power mission scales "
        "approximately as (1 + gain)^(3/2), so the constant-speed values are "
        "conservative."
    )

    _to_markdown(
        report_rows,
        Path(args.report),
        "Fixed-lift efficiency of the constraint-study designs",
        note,
    )

    report_path = Path(args.report)
    report_path.write_text(
        report_path.read_text(encoding="utf-8")
        + "\n## Battery-endurance sensitivity\n\n"
        + endurance_report.to_markdown(index=False)
        + "\n\nRepresentative class mapping: high-aspect-ratio loitering wing "
        "(`f_p = 0.40`), small fixed-wing logistics UAV (`f_p = 0.50`), and "
        "compact/hybrid VTOL cruise (`f_p = 0.60`). The percentage gain is "
        "independent of absolute MTOW, cruise speed, battery capacity, and "
        "propulsive efficiency because those quantities are held fixed.\n",
        encoding="utf-8",
    )

    from src.optimization.constraint_plots import (
        plot_endurance_sensitivity,
        plot_fixed_cl_polar,
    )

    polars_for_plot: Dict[str, pd.DataFrame] = {}

    if incumbent_polar is not None:
        polars_for_plot["DOE incumbent"] = incumbent_polar

    for cm_min, label, _phase in STUDY_LEVELS:
        if label in best_polars:
            polars_for_plot[
                f"BO, {label.replace('cm_', 'Cm >= ')}"
            ] = best_polars[label]

    polar_path = plot_fixed_cl_polar(
        polars_for_plot,
        target_cl,
        figures_dir / "fixed_cl_polar.png",
    )
    endurance_path = plot_endurance_sensitivity(
        endurance,
        figures_dir / "endurance_sensitivity.png",
    )

    print("\nFixed-lift aggregate")
    print(
        aggregate[
            [
                "constraint_label",
                "n_polar_ok",
                "mean_dLD_design_pct",
                "mean_dLD_fixed_cl_pct",
                "mean_dCd_fixed_cl_pct",
                "fixed_cl_cm_feasible_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nEndurance sensitivity (fixed-lift)")
    print(
        endurance[
            [
                "constraint_label",
                "profile_drag_fraction",
                "endurance_gain_fixed_cl_pct",
                "battery_energy_saving_fixed_cl_pct",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print("\nPer-design results:", output_csv)
    print("Aggregate:", aggregate_csv)
    print("Endurance sensitivity:", endurance_csv)
    print("Report:", report_path)
    print("Fixed-lift polar:", polar_path)
    print("Endurance figure:", endurance_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
