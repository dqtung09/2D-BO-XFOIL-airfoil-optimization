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


def bounds_arrays():
    b = CAMBER_BOUNDS + THICK_BOUNDS
    lo = np.array([x[0] for x in b], float)
    hi = np.array([x[1] for x in b], float)
    return lo, hi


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