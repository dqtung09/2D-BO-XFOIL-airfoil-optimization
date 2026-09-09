import numpy as np
from math import comb
from typing import Sequence, Tuple

def cst_basis(x: np.ndarray, coeffs: Sequence[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 0.0, 1.0)
    n = len(coeffs) - 1
    y = np.zeros_like(x)

    for i, a in enumerate(coeffs):
        K = comb(n,i)
        y += a * K * (x ** i) * ((1.0 - x) ** (n - i))

    C = np.sqrt(x) * (1 - x) #ts is for N1 = 0.5 btw 

    return C * y 

def new_airfoil(camber_coeffs: Sequence[float], thickness_coeffs: Sequence[float], n_points: int = 160) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_points < 70: 
        raise ValueError("MUST USE MINNIMUM 70 POINTS") #prevent the geometry to be too coarse

    anpha = np.linspace(0.0, np.pi, n_points)
    x = 0.5 * (1 - np.cos(anpha))
    camber = cst_basis(x, camber_coeffs)
    thickness = cst_basis(x, thickness_coeffs)
    y_upper = camber + 0.5 * thickness
    y_lower = camber - 0.5 * thickness

    x_upper = x[::-1]
    y_upper = y_upper[::-1]

    x_full = np.concatenate([x_upper , x[1:]])
    y_full = np.concatenate([y_upper, y_lower[1:]])

    coords = np.column_stack([x_full, y_full])
    return coords, x, camber, thickness






