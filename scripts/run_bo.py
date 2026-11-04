import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from src import configs as cfg
from src.aero.xfoilauto import xfoilrunner
from src.optimization.data import load_data, prepdata
from src.optimization.z_constraint import choose_cm_min
from src.optimization.bo_loop import (propose_candidate, check_cand)


N_BO_ITERATIONS = 5
SEED = 1
XI = 1e-3
AVOID_RADIUS = 0.01
USE_CM_CONSTRAINT = True


def main():
    dataset_path = ROOT / "data" / "processed" / "doe_dataset.csv"
    history_path = ROOT / "data" / "processed" / "bo_history.csv"

    df = load_data(dataset_path)

    X, y_obj, y_cm, usable = prepdata(
        df,
        obj_col="obj",
        cm_col="Cm",
        require_cm=USE_CM_CONSTRAINT,
    )

    if len(X) < 30:
        raise ValueError("Not enough usable DOE samples. Need at least 30.")

    cm_min = choose_cm_min(y_cm)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    constraint_config = {
        "cm_min": float(cm_min),
        "feasible_ratio": float(np.mean(y_cm >= cm_min)),
        "constraint_type": "Cm >= cm_min",
    }
    with open(cfg.MODELS_DIR / "constraint_config.json", "w") as handle:
        json.dump(constraint_config, handle, indent=2)

    print("Initial samples:", len(X))
    print("Best DOE L/D:", -np.min(y_obj))
    print("Cm constraint:", cm_min)
    print("Constraint config saved to:", cfg.MODELS_DIR / "constraint_config.json")

    evaluated_points = X.copy()

    history_rows = []

    runner = xfoilrunner(
        executable=cfg.XFOIL_EXE,
        re=cfg.RE,
        mach=0,
        astart=cfg.ASTART,
        aend=cfg.AEND,
        astep=cfg.ASTEP,
        iter=cfg.ITER,
        timeout=cfg.XFOIL_TIMEOUT,
    )

    best_LD = -np.min(y_obj)

    for it in range(N_BO_ITERATIONS):
        f_best = float(np.min(y_obj))

        x_next, acq_val, gp_obj, gp_cm = propose_candidate(
            X_train=X,
            y_obj=y_obj,
            y_cm=y_cm,
            f_best=f_best,
            cm_min=cm_min,
            evaluated_points=evaluated_points,
            seed=SEED + it,
            xi=XI,
            avoid_radius=AVOID_RADIUS,
            use_cm_constraint=USE_CM_CONSTRAINT,
        )
        if x_next is None:
            print(f"Iteration {it}: no valid candidate found.")
            continue

        row = check_cand(x_next=x_next, runner=runner, gp_obj=gp_obj, gp_cm=gp_cm, iteration=it, acquisition_value=acq_val)
        history_rows.append(row)
        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(history_path, index=False)

        evaluated_points = np.vstack([evaluated_points, x_next])

        if row["xfoil_ok"] and np.isfinite(row["obj"]):
            X = np.vstack([X, x_next])
            y_obj = np.append(y_obj, row["obj"])

            if USE_CM_CONSTRAINT and np.isfinite(row["Cm"]):
                y_cm = np.append(y_cm, row["Cm"])

            current_ld = -row["obj"]

            if current_ld > best_LD:
                best_LD = current_ld
                print(
                    f"Iteration {it:02d}: NEW BEST L/D = {current_ld:.4f}"
                )
            else:
                print(
                    f"Iteration {it:02d}: L/D = {current_ld:.4f}, "
                    f"best = {best_LD:.4f}"
                )

        else:
            print(
                f"Iteration {it:02d}: candidate failed. "
                f"geom_valid={row['geom_valid']}, "
                f"xfoil_ok={row['xfoil_ok']}, "
                f"alpha_ok={row['alpha_ok']}, "
                f"reason={row['failure_reason']}"
            )

    print("BO complete.")
    print("History saved to:", history_path)
    print("Best L/D found:", best_LD)


if __name__ == "__main__":
    main()