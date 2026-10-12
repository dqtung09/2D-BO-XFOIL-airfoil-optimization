import numpy as np
import pandas as pd
from typing import Optional, Tuple
from src.optimization.surrogate import fit_gp
from src.optimization.z_constraint import cheap_geo_feasible
from src.optimization.acquisition import (CEI, max_acqui)
from src.constraints1 import des_check, N_VARS


Z_COLS = [f"z{i}" for i in range(N_VARS)]


def make_acquisition_function(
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
    """
    Fit surrogate models and propose the next candidate.
    """

    gp_obj = fit_gp(X_train, y_obj)

    if use_cm_constraint and y_cm is not None and len(y_cm) == len(X_train):
        gp_cm = fit_gp(X_train, y_cm)
    else:
        gp_cm = None
        use_cm_constraint = False

    acq_fn = make_acquisition_function(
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


def evaluate_and_log_candidate(
    x_next: np.ndarray,
    runner,
    gp_obj,
    gp_cm,
    iteration: int,
    acquisition_value: float,
) -> dict:
    """
    Evaluate proposed candidate with the true XFOIL evaluator.
    Also log surrogate predictions for calibration analysis.
    """

    x_query = x_next.reshape(1, -1)

    mu_obj, sd_obj = gp_obj.predict(x_query, return_std=True)

    if gp_cm is not None:
        mu_cm, sd_cm = gp_cm.predict(x_query, return_std=True)
    else:
        mu_cm = [np.nan]
        sd_cm = [np.nan]

    result = des_check(x_next, runner)

    row = {
        "iteration": iteration,
        "acquisition": float(acquisition_value),
        "pred_obj": float(mu_obj[0]),
        "pred_obj_std": float(sd_obj[0]),
        "pred_cm": float(mu_cm[0]),
        "pred_cm_std": float(sd_cm[0]),
    }

    for i in range(N_VARS):
        row[f"z{i}"] = float(x_next[i])

    row["geom_valid"] = bool(result.get("geom_valid", False))
    row["xfoil_ok"] = bool(result.get("xfoil_ok", False))

    for key in ["t_max", "t_min", "R_le", "Cl", "Cd", "Cm", "L_over_D", "obj"]:
        row[key] = result.get(key, np.nan)

    return row