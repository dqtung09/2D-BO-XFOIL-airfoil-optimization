import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.model_selection import KFold


def build_gp(n_dims: int, random_state: int = 0) -> GaussianProcessRegressor:
    if n_dims <= 0:
        raise ValueError("n_dims must be positive")

    length_scales = np.ones(n_dims) * 0.3

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=length_scales, length_scale_bounds=(1e-2, 10.0), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e-1))
    )

    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=10,
        alpha=1e-8,
        copy_X_train=True,
        random_state=random_state,
    )

    return gp


def fit_gp(X: np.ndarray, y: np.ndarray, random_state: int = 0) -> GaussianProcessRegressor:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be 2D")

    if len(X) != len(y):
        raise ValueError("X and y must have same length")

    if len(X) < 10:
        raise ValueError("Need at least 10 samples to fit a meaningful GP")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values")

    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values")

    gp = build_gp(X.shape[1], random_state=random_state)
    gp.fit(X, y)

    return gp

def crossvalidate(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> dict:

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(y)

    if n < 20:
        raise ValueError("Need at least 20 samples for reliable cross-validation")

    k = min(k, n)

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)

    pred = np.full(n, np.nan, dtype=float)
    std = np.full(n, np.nan, dtype=float)

    for train_idx, test_idx in kf.split(X):
        gp = build_gp(X.shape[1], random_state=seed)
        gp.fit(X[train_idx], y[train_idx])

        mu, s = gp.predict(X[test_idx], return_std=True)

        pred[test_idx] = mu
        std[test_idx] = np.maximum(s, 1e-9)

    residual = y - pred

    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    if ss_tot <= 1e-12:
        r2 = 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot

    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))

    standardized = residual / std

    return {
        "r2": float(r2),
        "rmse": rmse,
        "mae": mae,
        "standardized_residual_mean": float(np.mean(standardized)),
        "standardized_residual_std": float(np.std(standardized)),
        "predictions": pred,
        "std": std,
        "residuals": residual,
    }