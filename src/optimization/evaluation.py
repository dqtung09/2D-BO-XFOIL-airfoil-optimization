"""Shared single-candidate evaluation for BO and baseline studies.

Both the optimiser and the random-search baseline must produce the same row
schema and go through the same :func:`src.constraints1.des_check` path.  Keeping
that logic in one place is what makes an equal-budget comparison meaningful.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from src.constraints1 import N_VARS, des_check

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


def evaluate_candidate(
    x_next: np.ndarray,
    runner,
    iteration: int,
    acquisition_value: float = np.nan,
    gp_obj: Optional[Any] = None,
    gp_cm: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate one unit-cube candidate and return a flat result row.

    Parameters
    ----------
    x_next:
        Design vector in the unit hypercube.
    runner:
        Object exposing ``run_coords(coords)``.
    iteration:
        Zero-based iteration index recorded in the row.
    acquisition_value:
        Acquisition value used to propose the point, if any.
    gp_obj, gp_cm:
        Optional fitted GPs used to record the surrogate prediction alongside
        the true evaluation.
    """
    x_next = np.asarray(x_next, dtype=float).ravel()

    if x_next.size != N_VARS:
        raise ValueError(f"x_next must have length {N_VARS}, got {x_next.size}")

    if not np.all(np.isfinite(x_next)):
        raise ValueError("x_next contains non-finite values")

    row: Dict[str, Any] = {
        "iteration": int(iteration),
        "acquisition": (
            float(acquisition_value) if np.isfinite(acquisition_value) else np.nan
        ),
    }

    if gp_obj is not None:
        mu_obj, sd_obj = gp_obj.predict(x_next.reshape(1, -1), return_std=True)
        row["pred_obj"] = float(mu_obj[0])
        row["pred_obj_std"] = float(sd_obj[0])
    else:
        row["pred_obj"] = np.nan
        row["pred_obj_std"] = np.nan

    if gp_cm is not None:
        mu_cm, sd_cm = gp_cm.predict(x_next.reshape(1, -1), return_std=True)
        row["pred_cm"] = float(mu_cm[0])
        row["pred_cm_std"] = float(sd_cm[0])
    else:
        row["pred_cm"] = np.nan
        row["pred_cm_std"] = np.nan

    for index, value in enumerate(x_next):
        row[f"z{index}"] = float(value)

    result = des_check(x_next, runner)

    row["geom_valid"] = bool(result.get("geom_valid", False))
    row["xfoil_ok"] = bool(result.get("xfoil_ok", False))
    row["alpha_ok"] = bool(result.get("alpha_ok", False))
    row["alpha"] = float(result.get("alpha", np.nan))
    row["failure_reason"] = result.get("failure_reason")

    for key in AERO_KEYS:
        row[key] = result.get(key, np.nan)

    return row
