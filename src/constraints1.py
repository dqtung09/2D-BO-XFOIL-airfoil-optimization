import numpy as np
from typing import Dict, Any, Sequence, List, Tuple
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics

N_CAMBER = 3
N_THICK  = 5
N_VARS   = N_CAMBER + N_THICK #28/9/26 claarify: ts is the number of coeffs used(3 camber)

CAMBER_BOUNDS: List[Tuple[float, float]]=[
    (0.00, 0.02), 
    (0.00, 0.04), 
    (0.00, 0.02),
    ]
THICK_BOUNDS: List[Tuple[float, float]]=[
    (0.25, 0.3), 
    (0.18, 0.28), 
    (0.15, 0.26), 
    (0.13, 0.24), 
    (0.09, 0.13),
    ]

RE  = 200000
AOA = 4

GEO_THR = {"tmin":0.06, "tmax":0.12, "min_t":-1e-6, "min_Rle":0.006}


def bounds_arrays() -> Tuple[np.ndarray, np.ndarray]:
    all_bounds = CAMBER_BOUNDS + THICK_BOUNDS

    lower = np.array([b[0] for b in all_bounds], dtype=float)
    upper = np.array([b[1] for b in all_bounds], dtype=float)

    if len(lower) != N_VARS:
        raise ValueError("lower bounds length does not match N_VARS")

    if len(upper) != N_VARS:
        raise ValueError("upper bounds length does not match N_VARS")

    if np.any(upper < lower):
        raise ValueError("upper bound must be >= lower bound")

    return lower, upper

def unit_to_physZ(z_unit: np.ndarray) -> np.ndarray:
    z_unit = np.asarray(z_unit, dtype=float)

    if not np.all(np.isfinite(z_unit)):
        raise ValueError("z_unit contains non-finite values")

    lower, upper = bounds_arrays()

    if z_unit.ndim == 1:
        if z_unit.shape[0] != N_VARS:
            raise ValueError(
                f"Expected 1D array of length {N_VARS}, "
                f"got shape {z_unit.shape}"
            )

        return lower + z_unit * (upper - lower)

    if z_unit.ndim == 2:
        if z_unit.shape[1] != N_VARS:
            raise ValueError(
                f"Expected 2D array with {N_VARS} columns, "
                f"got shape {z_unit.shape}"
            )

        return lower + z_unit * (upper - lower)

    raise ValueError("z_unit must be 1D or 2D")


def phys_to_unitZ(z_phys: np.ndarray) -> np.ndarray:
    z_phys = np.asarray(z_phys, dtype=float)

    if not np.all(np.isfinite(z_phys)):
        raise ValueError("z_phys contains non-finite values")

    lower, upper = bounds_arrays()

    width = upper - lower

    if np.any(width <= 0.0):
        raise ValueError("Bounds must have positive width")

    if z_phys.ndim == 1:
        if z_phys.shape[0] != N_VARS:
            raise ValueError(
                f"Expected 1D array of length {N_VARS}, "
                f"got shape {z_phys.shape}"
            )

        return (z_phys - lower) / width

    if z_phys.ndim == 2:
        if z_phys.shape[1] != N_VARS:
            raise ValueError(
                f"Expected 2D array with {N_VARS} columns, "
                f"got shape {z_phys.shape}"
            )

        return (z_phys - lower) / width

    raise ValueError("z_phys must be 1D or 2D")


def OkGeo(thickness, coords) -> bool:
    m = geo_metrics(camber=np.zeros_like(thickness), thickness=thickness, coords=coords)
    if not np.isfinite([m["t_max"], m["t_min"], m["R_le"]]).all():
        return False
    if not (GEO_THR["tmin"] <= m["t_max"] <= GEO_THR["tmax"]):
        return False
    if m["t_min"] < GEO_THR["min_t"]:
        return False
    if m["R_le"] < GEO_THR["min_Rle"]:
        return False
    if np.sum(thickness < -1e-8) > 0:
        return False
    return True


def des_check(z_unit: np.ndarray, runner) -> Dict[str, Any]:
    lo, hi = bounds_arrays()
    z_phys = lo + z_unit * (hi - lo)

    c = z_phys[:N_CAMBER].tolist()
    t = z_phys[N_CAMBER:].tolist()

    coords, x, camber, thickness = new_airfoil(c, t, n_points=160) 
    #note for future works: the x and camber variables jst there bc the function returns it, not because its useless; you can replace with _x,_camber

    out = {"z_unit": z_unit, "z_phys": z_phys, "geom_valid": False,
           "xfoil_ok": False, "obj": np.inf}

    if not OkGeo(thickness, coords):
        return out
    out["geom_valid"] = True

    polar = runner.run_coords(coords)
    if polar is None:
        return out
    out["xfoil_ok"] = True

    i = int(np.argmin(np.abs(polar["alpha"] - AOA)))
    cl, cd, cm = polar["CL"][i], polar["CD"][i], polar["CM"][i]

    if cd <= 0 or not np.isfinite([cl, cd, cm]).all():
        return out

    out.update({"Cl": cl, "Cd": cd, "Cm": cm,
                "L_over_D": cl / cd, "obj": -(cl / cd)})
    return out