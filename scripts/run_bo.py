from __future__ import annotation
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.optimization.bo_loop import best_feasible_objective, run_bo
from src.optimization.data import load_data, prepdata
from src.optimization.study import run_metrics
from src.optimization.z_constraint import choose_cm_min


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1, help="BO random seed")
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Number of XFOIL evaluations to spend",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=cfg.DATA_DIR / "bo_history.csv",
        help="Destination CSV for the evaluation history",
    )
    parser.add_argument("--xi", type=float, default=1e-3, help="EI exploration margin")
    parser.add_argument(
        "--avoid-radius",
        type=float,
        default=0.01,
        help="Minimum Euclidean distance between candidates",
    )
    parser.add_argument(
        "--no-cm-constraint",
        action="store_true",
        help="Disable the pitching-moment constraint",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-iteration logging",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    use_cm_constraint = not args.no_cm_constraint

    dataset_path = cfg.DATA_DIR / "doe_dataset.csv"
    df = load_data(dataset_path)

    X, y_obj, y_cm, usable = prepdata(
        df,
        obj_col="obj",
        cm_col="Cm",
        require_cm=use_cm_constraint,
    )

    if len(X) < 30:
        raise ValueError("Not enough usable DOE samples. Need at least 30.")

    cm_min = choose_cm_min(y_cm) if use_cm_constraint else -np.inf
    incumbent_obj = best_feasible_objective(
        y_obj,
        y_cm,
        cm_min,
        use_cm_constraint=use_cm_constraint,
    )
    incumbent_ld = -float(incumbent_obj)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    constraint_config = {
        "enabled": bool(use_cm_constraint),
        "cm_min": float(cm_min),
        "feasible_ratio": (
            float(np.mean(y_cm >= cm_min)) if use_cm_constraint else None
        ),
        "constraint_type": "Cm >= cm_min" if use_cm_constraint else "none",
        "seed": int(args.seed),
        "n_iterations": int(args.iterations),
    }
    constraint_path = cfg.MODELS_DIR / "constraint_config.json"

    with open(constraint_path, "w", encoding="utf-8") as handle:
        json.dump(constraint_config, handle, indent=2)

    print("Initial samples:", len(X))
    print("Incumbent L/D:", incumbent_ld)
    print("Cm constraint:", cm_min if use_cm_constraint else "disabled")
    print("Constraint config saved to:", constraint_path)

    runner = xfoilrunner()

    history = run_bo(
        X=X,
        y_obj=y_obj,
        y_cm=y_cm,
        runner=runner,
        cm_min=cm_min,
        seed=args.seed,
        n_iterations=args.iterations,
        xi=args.xi,
        avoid_radius=args.avoid_radius,
        use_cm_constraint=use_cm_constraint,
        log_fn=None if args.quiet else print,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.output, index=False)

    metrics = run_metrics(history, incumbent_obj, cm_min)

    print("BO complete.")
    print("History saved to:", args.output)
    print(
        "Best feasible L/D:",
        metrics["final_best_feasible_ld"],
        f"({metrics['improvement_pct']:.2f} % over incumbent)",
    )
    print(
        "Valid evaluations:",
        f"{metrics['n_valid']}/{metrics['n_evaluations']}",
        "| Cm-feasible:",
        f"{metrics['n_feasible']}/{metrics['n_evaluations']}",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
