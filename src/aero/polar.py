from __future__ import annotations
from typing import Any, Mapping, Optional
import numpy as np
from src.configs import ALPHA_TOL

def alpha_index(
    polar: Mapping[str, Any],
    alpha_target: float,
    tol: float = ALPHA_TOL,
) -> Optional[int]:

    if "alpha" not in polar:
        raise KeyError("polar is missing the 'alpha' column")

    alpha = np.asarray(polar["alpha"], dtype=float).ravel()

    if alpha.size == 0:
        return None

    if not np.all(np.isfinite(alpha)):
        return None

    if not np.isfinite(alpha_target):
        raise ValueError("alpha_target must be finite")

    if tol <= 0.0:
        raise ValueError("tol must be positive")

    matches = np.flatnonzero(np.abs(alpha - float(alpha_target)) <= float(tol))

    if matches.size == 0:
        return None

    return int(matches[np.argmin(np.abs(alpha[matches] - float(alpha_target)))])


def polar_at_alpha(
    polar: Mapping[str, Any],
    alpha_target: float,
    tol: float = ALPHA_TOL,
) -> Optional[dict[str, float]]:

    idx = alpha_index(polar, alpha_target, tol=tol)

    if idx is None:
        return None

    alpha = np.asarray(polar["alpha"], dtype=float).ravel()
    point: dict[str, float] = {"alpha": float(alpha[idx])}

    for key, values in polar.items():
        if key == "alpha":
            continue

        array = np.asarray(values)

        if array.ndim != 1 or array.size != alpha.size:
            continue

        if not np.issubdtype(array.dtype, np.number):
            continue

        point[str(key)] = float(array[idx])

    return point
