import numpy as np
from typing import Dict

def max_t(thickness: np.ndarray) -> float:
    return float(np.max(thickness))

def min_t(thickness: np.ndarray) -> float:
    return float(np.min(thickness))

def le_radius(coords: np.ndarray, x_threshold: float = 0.03) -> float:
    coords = np.asarray(coords, dtype=float)
    masked = coords[:, 0] < x_threshold
    pts = coords[masked]
    pts = pts[np.linalg.norm(pts, axis=1) > 1e-12]

    if len(pts) < 8:
        return np.nan

    A = np.column_stack([ pts[:, 0], pts[:, 1], np.ones(len(pts))]) #coeffs matrix btw

    rhs = pts[:, 0] ** 2 + pts[:, 1] ** 2  #note: rhs is short for right hand side of the least sq equation
    try: 
        ans =np.linalg.lstsq(A, rhs, rcond=None)
        sol = ans[0]
    except np.linalg.LinAlgError:
        return np.nan

    a, b, c = sol
    r_squared = a ** 2 + b ** 2 + 4 * c

    if not (np.isfinite(r_squared) and r_squared > 0.0):
        return np.nan
    return float(0.5 * np.sqrt(r_squared))

def geo_metrics(camber: np.ndarray, thickness: np.ndarray, coords: np.ndarray) -> Dict[str, float]:
    return {
        "t_max": max_t(thickness),
        "t_min": min_t(thickness),
        "R_le": le_radius(coords),
    }
