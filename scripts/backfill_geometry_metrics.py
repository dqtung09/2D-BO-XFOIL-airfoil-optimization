from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.constraints1 import N_CAMBER, N_VARS, des_check, unit_to_physZ
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics

Z_COLS = [f"z{i}" for i in range(N_VARS)]
METRIC_COLS = ("t_max", "t_min", "R_le")
DEFAULT_FILES = (
    cfg.DATA_DIR / "doe_dataset.csv",
    cfg.DATA_DIR / "bo_history.csv",
)

def geometry_metrics(z_unit: np.ndarray, n_points: int) -> Dict[str, float]:
    z_phys = unit_to_physZ(z_unit)
    coords, _x, camber, thickness = new_airfoil(
        camber_coeffs=z_phys[:N_CAMBER].tolist(),
        thickness_coeffs=z_phys[N_CAMBER:].tolist(),
        n_points=n_points,
    )
    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)
    return {key: float(metrics[key]) for key in METRIC_COLS}


def backfill_file(
    path: Path,
    runner: xfoilrunner | None,
    n_points: int,
    dry_run: bool,
) -> Dict[str, object]:
    df = pd.read_csv(path)

    missing = [column for column in Z_COLS if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing design columns {missing}")

    geometry_rows: List[Dict[str, float]] = []
    geometry_failures = 0

    for _, row in df.iterrows():
        try:
            geometry_rows.append(geometry_metrics(row[Z_COLS].to_numpy(dtype=float), n_points))
        except (TypeError, ValueError, FloatingPointError):
            geometry_rows.append({key: np.nan for key in METRIC_COLS})
            geometry_failures += 1

    for key in METRIC_COLS:
        df[key] = [record[key] for record in geometry_rows]

    summary: Dict[str, object] = {
        "path": path,
        "rows": len(df),
        "geometry_failures": geometry_failures,
        "xfoil_checked": 0,
        "xfoil_failures": [],
        "alpha_values": [],
        "objective_max_delta": None,
        "wrote": False,
    }

    if runner is not None:
        alpha_values: List[float] = []
        alpha_ok: List[bool] = []
        failure_reasons: List[object] = []
        objective_deltas: List[float] = []

        for index, row in df.iterrows():
            result = des_check(row[Z_COLS].to_numpy(dtype=float), runner, n_points=n_points)
            alpha_values.append(float(result["alpha"]))
            alpha_ok.append(bool(result["alpha_ok"]))
            failure_reasons.append(result["failure_reason"])

            stored_obj = row.get("obj")
            checked_obj = result["obj"]

            if (
                stored_obj is not None
                and np.isfinite(stored_obj)
                and np.isfinite(checked_obj)
            ):
                objective_deltas.append(abs(float(stored_obj) - float(checked_obj)))

        summary["xfoil_checked"] = len(df)
        summary["alpha_values"] = alpha_values
        summary["xfoil_failures"] = [
            (int(index), reason)
            for index, reason in enumerate(failure_reasons)
            if reason is not None
        ]
        summary["objective_max_delta"] = (
            float(max(objective_deltas)) if objective_deltas else None
        )

        if all(alpha_ok) and not summary["xfoil_failures"]:
            df["alpha_target"] = float(cfg.AOA)
            df["alpha"] = alpha_values
            df["alpha_ok"] = alpha_ok
            df["failure_reason"] = failure_reasons

    if not dry_run:
        df.to_csv(path, index=False)
        summary["wrote"] = True

    return summary

def print_summary(summary: Dict[str, object]) -> None:
    path = summary["path"]
    print(f"\n== {path}")
    print(f"rows: {summary['rows']}")
    print(f"geometry metrics filled: {summary['rows'] - summary['geometry_failures']}/{summary['rows']}")

    if summary["geometry_failures"]:
        print(f"WARNING: {summary['geometry_failures']} geometries could not be rebuilt")

    if summary["xfoil_checked"]:
        alpha = np.asarray(summary["alpha_values"], dtype=float)
        print(f"xfoil re-checks: {summary['xfoil_checked']}")
        print(
            "alpha: "
            f"min={np.nanmin(alpha):.4f}, "
            f"max={np.nanmax(alpha):.4f}, "
            f"unique={np.unique(np.round(alpha, 6)).tolist()}"
        )
        delta = summary["objective_max_delta"]
        print(f"objective max |delta|: {'n/a' if delta is None else f'{delta:.3e}'}")
        print(f"failed re-checks: {summary['xfoil_failures'] or 'none'}")

    print("wrote file" if summary["wrote"] else "dry run: file not written")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        default=list(DEFAULT_FILES),
        help="CSV files to process (default: DOE dataset and BO history)",
    )
    parser.add_argument(
        "--with-xfoil",
        action="store_true",
        help="re-evaluate every stored design and audit the design angle",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=cfg.N_POINTS_DESIGN,
        help="CST panel count used to rebuild the geometry",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report results without writing the CSV files",
    )
    args = parser.parse_args()

    runner = None
    if args.with_xfoil:
        runner = xfoilrunner()

    summaries = [
        backfill_file(path, runner, args.n_points, args.dry_run)
        for path in args.files
    ]

    for summary in summaries:
        print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
