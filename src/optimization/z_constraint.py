import numpy as np
from typing import Dict, Any
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics
from src.constraints1 import (unit_to_physZ, N_CAMBER, N_THICK, GEO_THR)


def cheap_geo_feasible(z_unit: np.ndarray, n_points: int = 70) -> bool:
    z_unit = np.asarray(z_unit, dtype=float)

    if z_unit.ndim != 1:
        raise ValueError("z_unit must be 1D")

    if np.any(z_unit < 0.0) or np.any(z_unit > 1.0):
        return False

    z_phys = unit_to_physZ(z_unit)

    camber_coeffs = z_phys[:N_CAMBER].tolist()
    thickness_coeffs = z_phys[N_CAMBER:].tolist()

    try:
        coords, x, camber, thickness = new_airfoil(camber_coeffs=camber_coeffs, thickness_coeffs=thickness_coeffs, n_points=n_points)
        
    except Exception:
        return False

    if not np.all(np.isfinite(coords)):
        return False

    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)

    t_max = metrics["t_max"]
    t_min = metrics["t_min"]
    R_le = metrics["R_le"]

    if not np.isfinite([t_max, t_min, R_le]).all():
        return False

    if t_max < GEO_THR["tmin"]:
        return False

    if t_max > GEO_THR["tmax"]:
        return False

    if t_min < GEO_THR["min_t"]:
        return False

    if R_le < GEO_THR["min_Rle"]:
        return False

    if int(np.sum(thickness < -1e-8)) > 0:
        return False

    return True


def choose_cm_min(y_cm: np.ndarray, preferred_limits: tuple = (-0.10, -0.12, -0.15, -0.18, -0.20), min_feasible_ratio: float = 0.25) -> float:

    y_cm = np.asarray(y_cm, dtype=float)

    if len(y_cm) == 0:
        raise ValueError("y_cm is empty")

    for cm_min in preferred_limits:
        feasible_ratio = float(np.mean(y_cm >= cm_min))

        if feasible_ratio >= min_feasible_ratio:
            return float(cm_min)

    return float(np.quantile(y_cm, min_feasible_ratio))