from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from src.constraints1 import N_VARS
from src.optimization.acquisition import CEI, max_acqui
from src.optimization.evaluation import evaluate_candidate
from src.optimization.surrogate import fit_gp
from src.optimization.z_constraint import cheap_geo_feasible

Z_COLS = [f"z{i}" for i in range(N_VARS)]
AERO_KEYS = (
    "t_max",
    "t_min",
    "R_le",
    "Cl",
    "Cd",
    "Cm",
    "L_over_D",
    "obj",
)


def best_feasible_objective(
    y_obj: np.ndarray,
    y_cm: Optional[np.ndarray],
    cm_min: float,
    use_cm_constraint: bool = True,
) -> float:
    
    y_obj = np.asarray(y_obj, dtype=float)

    if y_obj.size == 0:
        raise ValueError("y_obj must contain at least one value")

    if not np.all(np.isfinite(y_obj)):
        raise ValueError("y_obj contains non-finite values")

    if use_cm_constraint and y_cm is not None:
        y_cm = np.asarray(y_cm, dtype=float)

        if y_cm.shape != y_obj.shape:
            raise ValueError("y_cm and y_obj must have the same shape")

        feasible = np.isfinite(y_cm) & (y_cm >= cm_min)

        if np.any(feasible):
            return float(np.min(y_obj[feasible]))

    return float(np.min(y_obj))


def make_acqui(
    gp_obj,
    gp_cm,
    f_best: float,
    cm_min: float,
    xi: float = 1e-3,
    use_cm_constraint: bool = True,
):
    def acq_fn(X: np.ndarray) -> np.ndarray:
        return CEI(
            X=X,
            gp_obj=gp_obj,
            f_best=f_best,
            gp_cm=gp_cm,
            cm_min=cm_min,
            cheap_feasible_fn=cheap_geo_feasible,
            xi=xi,
            use_cm_constraint=use_cm_constraint,
        )

    return acq_fn


def propose_candidate(
    X_train: np.ndarray,
    y_obj: np.ndarray,
    y_cm: Optional[np.ndarray],
    f_best: float,
    cm_min: float,
    evaluated_points: np.ndarray,
    seed: int = 0,
    xi: float = 1e-3,
    avoid_radius: float = 0.01,
    use_cm_constraint: bool = True,
) -> Tuple[Optional[np.ndarray], float, object, object]:

    gp_obj = fit_gp(X_train, y_obj, random_state=seed)

    if use_cm_constraint and y_cm is not None and len(y_cm) == len(X_train):
        gp_cm = fit_gp(X_train, y_cm, random_state=seed)
    else:
        gp_cm = None
        use_cm_constraint = False

    acq_fn = make_acqui(
        gp_obj=gp_obj,
        gp_cm=gp_cm,
        f_best=f_best,
        cm_min=cm_min,
        xi=xi,
        use_cm_constraint=use_cm_constraint,
    )

    x_next, acq_val = max_acqui(
        acq_fn=acq_fn,
        n_dims=N_VARS,
        n_random=2048,
        n_restarts=20,
        seed=seed,
        avoid_points=evaluated_points,
        avoid_radius=avoid_radius,
        cheap_feasible_fn=cheap_geo_feasible,
    )

    return x_next, acq_val, gp_obj, gp_cm


def check_cand(
    x_next: np.ndarray,
    runner,
    gp_obj,
    gp_cm,
    iteration: int,
    acquisition_value: float,
) -> dict:
    return evaluate_candidate(
        x_next=x_next,
        runner=runner,
        iteration=iteration,
        acquisition_value=acquisition_value,
        gp_obj=gp_obj,
        gp_cm=gp_cm,
    )


def _empty_history_row(iteration: int, seed: int, reason: str) -> dict:
    row = {
        "iteration": int(iteration),
        "seed": int(seed),
        "acquisition": np.nan,
        "pred_obj": np.nan,
        "pred_obj_std": np.nan,
        "pred_cm": np.nan,
        "pred_cm_std": np.nan,
        "geom_valid": False,
        "xfoil_ok": False,
        "alpha_ok": False,
        "alpha": np.nan,
        "failure_reason": reason,
    }

    for index in range(N_VARS):
        row[f"z{index}"] = np.nan

    for key in AERO_KEYS:
        row[key] = np.nan

    return row


def run_bo(
    X: np.ndarray,
    y_obj: np.ndarray,
    y_cm: Optional[np.ndarray],
    runner,
    cm_min: float,
    seed: int = 1,
    n_iterations: int = 5,
    xi: float = 1e-3,
    avoid_radius: float = 0.01,
    use_cm_constraint: bool = True,
    log_fn: Optional[Callable[[str], None]] = print,
) -> pd.DataFrame:
    X = np.asarray(X, dtype=float)
    y_obj = np.asarray(y_obj, dtype=float)
    y_cm_array = None if y_cm is None else np.asarray(y_cm, dtype=float)

    if X.ndim != 2 or X.shape[1] != N_VARS:
        raise ValueError(f"X must have shape (n, {N_VARS})")

    if y_obj.shape != (len(X),):
        raise ValueError("y_obj must have one value per row of X")

    if y_cm_array is not None and y_cm_array.shape != y_obj.shape:
        raise ValueError("y_cm must have the same shape as y_obj")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y_obj)):
        raise ValueError("X and y_obj must be finite")

    if y_cm_array is not None and not np.all(np.isfinite(y_cm_array)):
        raise ValueError("y_cm must be finite")

    if np.any(X < -1e-9) or np.any(X > 1.0 + 1e-9):
        raise ValueError("X must lie in the unit hypercube")

    if n_iterations < 0:
        raise ValueError("n_iterations must be non-negative")

    if use_cm_constraint and y_cm_array is None:
        raise ValueError("use_cm_constraint=True requires y_cm")

    log = log_fn if log_fn is not None else (lambda _message: None)

    X_train = np.array(X, dtype=float, copy=True)
    y_obj_train = np.array(y_obj, dtype=float, copy=True)
    y_cm_train = (
        None if y_cm_array is None else np.array(y_cm_array, dtype=float, copy=True)
    )
    evaluated_points = X_train.copy()
    history_rows = []
    best_ld = -float(np.min(y_obj_train))

    for iteration in range(n_iterations):
        f_best = best_feasible_objective(
            y_obj_train,
            y_cm_train,
            cm_min,
            use_cm_constraint=use_cm_constraint,
        )

        x_next, acq_val, gp_obj, gp_cm = propose_candidate(
            X_train=X_train,
            y_obj=y_obj_train,
            y_cm=y_cm_train,
            f_best=f_best,
            cm_min=cm_min,
            evaluated_points=evaluated_points,
            seed=seed + iteration,
            xi=xi,
            avoid_radius=avoid_radius,
            use_cm_constraint=use_cm_constraint,
        )

        if x_next is None:
            history_rows.append(
                _empty_history_row(iteration, seed, "no_candidate")
            )
            log(f"Iteration {iteration:02d}: no valid candidate found.")
            continue

        row = check_cand(
            x_next=x_next,
            runner=runner,
            gp_obj=gp_obj,
            gp_cm=gp_cm,
            iteration=iteration,
            acquisition_value=acq_val,
        )
        row["seed"] = int(seed)
        history_rows.append(row)
        evaluated_points = np.vstack([evaluated_points, x_next])

        if row["xfoil_ok"] and row["alpha_ok"] and np.isfinite(row["obj"]):
            X_train = np.vstack([X_train, x_next])
            y_obj_train = np.append(y_obj_train, row["obj"])

            if use_cm_constraint:
                if not np.isfinite(row["Cm"]):
                    raise RuntimeError(
                        "Constrained BO received a successful objective without "
                        "a finite Cm value."
                    )
                y_cm_train = np.append(y_cm_train, row["Cm"])

            current_ld = -float(row["obj"])

            if current_ld > best_ld:
                best_ld = current_ld
                log(f"Iteration {iteration:02d}: NEW BEST L/D = {current_ld:.4f}")
            else:
                log(
                    f"Iteration {iteration:02d}: L/D = {current_ld:.4f}, "
                    f"best = {best_ld:.4f}"
                )
        else:
            log(
                f"Iteration {iteration:02d}: candidate failed. "
                f"geom_valid={row['geom_valid']}, "
                f"xfoil_ok={row['xfoil_ok']}, "
                f"alpha_ok={row['alpha_ok']}, "
                f"reason={row['failure_reason']}"
            )

    return pd.DataFrame(history_rows)
