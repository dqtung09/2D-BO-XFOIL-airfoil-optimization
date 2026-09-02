import numpy as np
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics


def test_airfoil_shape():
    camber_coeffs = [0.02, 0.04, 0.01]
    thickness_coeffs = [0.20, 0.22, 0.18, 0.12, 0.06]

    coords, x, camber, thickness = new_airfoil(camber_coeffs, thickness_coeffs, n_points= 200)

    assert np.all(np.isfinite(coords))

    assert abs(coords[0, 0] - 1.0) < 1e-6
    assert abs(coords[-1, 0] - 1.0) < 1e-6

    assert np.min(coords[:, 0]) < 1e-3
    
    metrics = geo_metrics(camber, thickness, coords)

    assert metrics["t_max"] > 0.0
    assert np.isfinite(metrics["R_le"])