from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

import numpy as np

from src import configs as cfg
from src.aero.polar import polar_at_alpha
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics

RE = cfg.RE
AOA = cfg.AOA

N_CAMBER = 3
N_THICK = 5
N_VARS = N_CAMBER + N_THICK

CAMBER_BOUNDS: List[Tuple[float, float]] = [
    (0.00, 0.04),
    (0.00, 0.06),
    (0.00, 0.04),
]

THICK_BOUNDS: List[Tuple[float, float]] = [
    (0.25, 0.30),
    (0.18, 0.28),
    (0.15, 0.26),
    (0.13, 0.24),
    (0.09, 0.13),
]

GEO_THR: Dict[str, float] = {
    "tmin": 0.06,
    "tmax": 0.12,
    "min_t": -1e-6,
    "min_Rle": 0.006,
}


class PolarRunner(Protocol):
    def run_coords(self, coords: np.ndarray) -> Optional[Mapping[str, Any]]:
        """Return an XFOIL polar for ``coords`` or ``None`` on failure."""




def bounds_arrays() -> Tuple[np.ndarray, np.ndarray]:
    all_bounds = CAMBER_BOUNDS + THICK_BOUNDS

    lower = np.array([b[0] for b in all_bounds], dtype=float)
    upper = np.array([b[1] for b in all_bounds], dtype=float)

    if lower.size != N_VARS:
        raise ValueError("lower bounds length does not match N_VARS")

    if upper.size != N_VARS:
        raise ValueError("upper bounds length does not match N_VARS")

    if np.any(upper < lower):
        raise ValueError("upper bound must be >= lower bound")

    return lower, upper


def _as_design_array(values: np.ndarray, name: str) -> np.ndarray:
    """Validate shape and finiteness of a 1-D or 2-D design array."""
    array = np.asarray(values, dtype=float)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")

    if array.ndim == 1:
        if array.shape[0] != N_VARS:
            raise ValueError(
                f"Expected 1D array of length {N_VARS}, got shape {array.shape}"
            )
    elif array.ndim == 2:
        if array.shape[1] != N_VARS:
            raise ValueError(
                f"Expected 2D array with {N_VARS} columns, got shape {array.shape}"
            )
    else:
        raise ValueError(f"{name} must be 1D or 2D")

    return array


def unit_to_physZ(z_unit: np.ndarray) -> np.ndarray:
    z_unit = _as_design_array(z_unit, "z_unit")
    lower, upper = bounds_arrays()
    return lower + z_unit * (upper - lower)


def phys_to_unitZ(z_phys: np.ndarray) -> np.ndarray:
    z_phys = _as_design_array(z_phys, "z_phys")
    lower, upper = bounds_arrays()

    width = upper - lower

    if np.any(width <= 0.0):
        raise ValueError("Bounds must have positive width")

    return (z_phys - lower) / width


def geometry_valid(metrics: Mapping[str, float], thickness: np.ndarray) -> bool:
    required = ("t_max", "t_min", "R_le")

    if any(key not in metrics for key in required):
        return False

    values = np.array([metrics[key] for key in required], dtype=float)

    if not np.all(np.isfinite(values)):
        return False

    if not (GEO_THR["tmin"] <= metrics["t_max"] <= GEO_THR["tmax"]):
        return False

    if metrics["t_min"] < GEO_THR["min_t"]:
        return False

    if metrics["R_le"] < GEO_THR["min_Rle"]:
        return False

    if np.any(np.asarray(thickness, dtype=float) < -1e-8):
        return False

    return True


def _empty_result(z_unit: np.ndarray, z_phys: np.ndarray, aoa: float) -> Dict[str, Any]:
    return {
        "z_unit": z_unit,
        "z_phys": z_phys,
        "geom_valid": False,
        "xfoil_ok": False,
        "alpha_ok": False,
        "alpha_target": float(aoa),
        "alpha": np.nan,
        "t_max": np.nan,
        "t_min": np.nan,
        "R_le": np.nan,
        "Cl": np.nan,
        "Cd": np.nan,
        "Cm": np.nan,
        "L_over_D": np.nan,
        "obj": np.inf,
        "failure_reason": None,
    }


def des_check(
    z_unit: np.ndarray,
    runner: PolarRunner,
    n_points: int = cfg.N_POINTS_DESIGN,
    aoa: float = cfg.AOA,
    alpha_tol: float = cfg.ALPHA_TOL,
) -> Dict[str, Any]:

    z_unit = _as_design_array(z_unit, "z_unit")

    if z_unit.ndim != 1:
        raise ValueError("z_unit must be 1D for a single design evaluation")

    if np.any(z_unit < -1e-9) or np.any(z_unit > 1.0 + 1e-9):
        raise ValueError("z_unit must lie in [0, 1]")

    z_unit = np.clip(z_unit, 0.0, 1.0)
    z_phys = unit_to_physZ(z_unit)

    result = _empty_result(z_unit, z_phys, aoa)

    camber_coeffs = z_phys[:N_CAMBER].tolist()
    thickness_coeffs = z_phys[N_CAMBER:].tolist()

    try:
        coords, _x, camber, thickness = new_airfoil(
            camber_coeffs=camber_coeffs,
            thickness_coeffs=thickness_coeffs,
            n_points=n_points,
        )
    except (TypeError, ValueError, FloatingPointError) as exc:
        result["failure_reason"] = f"geometry_error: {exc}"
        return result

    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)
    result.update(metrics)

    if not geometry_valid(metrics, thickness):
        result["failure_reason"] = "invalid_geometry"
        return result

    result["geom_valid"] = True

    polar = runner.run_coords(coords)

    if polar is None:
        result["failure_reason"] = "xfoil_failed"
        return result

    result["xfoil_ok"] = True

    point = polar_at_alpha(polar, aoa, tol=alpha_tol)

    if point is None:
        result["failure_reason"] = "alpha_not_evaluated"
        return result

    result["alpha_ok"] = True
    result["alpha"] = point["alpha"]

    cl = point.get("CL")
    cd = point.get("CD")
    cm = point.get("CM")

    if cl is None or cd is None or cm is None:
        result["failure_reason"] = "missing_aero_coefficients"
        return result

    if not np.all(np.isfinite([cl, cd, cm])) or cd <= 0.0:
        result["failure_reason"] = "invalid_aero_coefficients"
        return result

    result.update(
        {
            "Cl": cl,
            "Cd": cd,
            "Cm": cm,
            "L_over_D": cl / cd,
            "obj": -(cl / cd),
        }
    )

    return result
