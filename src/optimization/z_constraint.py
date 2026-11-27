from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from src import configs as cfg
from src.constraints1 import (
    N_CAMBER,
    N_THICK,
    geometry_valid,
    unit_to_physZ,
)
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics


def cheap_geo_feasible(z_unit: np.ndarray, n_points: int = cfg.N_POINTS_CHEAP) -> bool:
    z_unit = np.asarray(z_unit, dtype=float)

    if z_unit.ndim != 1:
        raise ValueError("z_unit must be 1D")

    if z_unit.size != N_CAMBER + N_THICK:
        raise ValueError("z_unit has the wrong number of variables")

    if np.any(z_unit < 0.0) or np.any(z_unit > 1.0):
        return False

    z_phys = unit_to_physZ(z_unit)

    try:
        coords, _x, camber, thickness = new_airfoil(
            camber_coeffs=z_phys[:N_CAMBER].tolist(),
            thickness_coeffs=z_phys[N_CAMBER:].tolist(),
            n_points=n_points,
        )
    except (TypeError, ValueError, FloatingPointError):
        return False

    if not np.all(np.isfinite(coords)):
        return False

    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)

    return geometry_valid(metrics, thickness)


def choose_cm_min(
    y_cm: np.ndarray,
    preferred_limits: Tuple[float, ...] = (-0.10, -0.12, -0.15, -0.18, -0.20),
    min_feasible_ratio: float = 0.25,
) -> float:
    y_cm = np.asarray(y_cm, dtype=float)
    y_cm = y_cm[np.isfinite(y_cm)]

    if y_cm.size == 0:
        raise ValueError("y_cm must contain at least one finite value")

    if not (0.0 < min_feasible_ratio < 1.0):
        raise ValueError("min_feasible_ratio must lie strictly between 0 and 1")

    for cm_min in preferred_limits:
        if float(np.mean(y_cm >= cm_min)) >= min_feasible_ratio:
            return float(cm_min)

    return float(np.quantile(y_cm, 1.0 - min_feasible_ratio))


def resolve_cm_min(
    y_cm: np.ndarray,
    cm_min: Optional[float] = None,
) -> float:
    """Return an explicit or automatically selected pitching-moment limit.

    An explicit limit is validated before use: it must be finite and leave at
    least one DOE sample feasible.  ``None`` preserves the original automatic
    selection behaviour from :func:`choose_cm_min`.
    """
    y_cm = np.asarray(y_cm, dtype=float)

    if cm_min is None:
        return choose_cm_min(y_cm)

    cm_min = float(cm_min)

    if not np.isfinite(cm_min):
        raise ValueError("cm_min must be finite")

    if not np.any(np.isfinite(y_cm) & (y_cm >= cm_min)):
        raise ValueError("cm_min leaves no feasible DOE samples")

    return cm_min
