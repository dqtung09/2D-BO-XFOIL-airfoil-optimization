from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
NOISE_LEVEL_BOUNDS = (1e-8, 1e-1)

LENGTH_SCALE_PRIOR_MEAN = 1.0
LENGTH_SCALE_PRIOR_SIGMA = 1.0
NOISE_PRIOR_MEAN = 1e-6
NOISE_PRIOR_SIGMA = 2.0

def _map_optimizer(
    n_length_scales: int,
    length_scale_sigma: Optional[float] = LENGTH_SCALE_PRIOR_SIGMA,
    noise_sigma: Optional[float] = NOISE_PRIOR_SIGMA,
):
    if n_length_scales <= 0:
        raise ValueError("n_length_scales must be positive")

    if length_scale_sigma is not None and length_scale_sigma <= 0.0:
        raise ValueError("length_scale_sigma must be positive or None")

    if noise_sigma is not None and noise_sigma <= 0.0:
        raise ValueError("noise_sigma must be positive or None")

    def optimizer(obj_func, initial_theta, bounds):
        initial_theta = np.asarray(initial_theta, dtype=float)
        prior_mean = np.zeros_like(initial_theta)
        prior_sd = np.full_like(initial_theta, np.inf)

        ls_slice = slice(1, 1 + n_length_scales)
        prior_mean[ls_slice] = np.log(LENGTH_SCALE_PRIOR_MEAN)
        if length_scale_sigma is not None:
            prior_sd[ls_slice] = float(length_scale_sigma)

        if initial_theta.size > 1 + n_length_scales and noise_sigma is not None:
            prior_mean[-1] = np.log(NOISE_PRIOR_MEAN)
            prior_sd[-1] = float(noise_sigma)

        mask = np.isfinite(prior_sd)

        def penalised(theta: np.ndarray):
            value, gradient = obj_func(theta, eval_gradient=True)
            z = (theta[mask] - prior_mean[mask]) / prior_sd[mask]
            penalty = 0.5 * float(np.dot(z, z))
            penalty_gradient = np.zeros_like(theta)
            penalty_gradient[mask] = z / prior_sd[mask]
            return value + penalty, gradient + penalty_gradient

        result = minimize(
            penalised,
            initial_theta,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if not np.all(np.isfinite(result.x)):
            return initial_theta, float(obj_func(initial_theta, eval_gradient=False))

        value = float(result.fun) if np.isfinite(result.fun) else float(
            obj_func(result.x, eval_gradient=False)
        )
        return np.asarray(result.x, dtype=float), value

    return optimizer

def build_gp(
    n_dims: int,
    random_state: int = 0,
    kernel: str = "ard",
    length_scale_sigma: Optional[float] = LENGTH_SCALE_PRIOR_SIGMA,
    noise_sigma: Optional[float] = NOISE_PRIOR_SIGMA,
) -> GaussianProcessRegressor:

    if n_dims <= 0:
        raise ValueError("n_dims must be positive")

    if kernel not in {"ard", "isotropic"}:
        raise ValueError("kernel must be 'ard' or 'isotropic'")

    n_length_scales = n_dims if kernel == "ard" else 1
    initial_length_scale: Any = (
        np.ones(n_dims, dtype=float) * 0.3 if kernel == "ard" else 0.3
    )

    matern = Matern(
        length_scale=initial_length_scale,
        length_scale_bounds=LENGTH_SCALE_BOUNDS,
        nu=2.5,
    )
    kernel_object = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * matern
        + WhiteKernel(
            noise_level=NOISE_PRIOR_MEAN,
            noise_level_bounds=NOISE_LEVEL_BOUNDS,
        )
    )

    if length_scale_sigma is None and noise_sigma is None:
        optimizer: Any = "fmin_l_bfgs_b"
    else:
        optimizer = _map_optimizer(
            n_length_scales=n_length_scales,
            length_scale_sigma=length_scale_sigma,
            noise_sigma=noise_sigma,
        )

    return GaussianProcessRegressor(
        kernel=kernel_object,
        normalize_y=True,
        n_restarts_optimizer=10,
        alpha=1e-8,
        copy_X_train=True,
        random_state=random_state,
        optimizer=optimizer,
    )

def fit_gp(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 0,
    kernel: str = "ard",
    length_scale_sigma: Optional[float] = LENGTH_SCALE_PRIOR_SIGMA,
    noise_sigma: Optional[float] = NOISE_PRIOR_SIGMA,
) -> GaussianProcessRegressor:

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be 2D")

    if y.ndim != 1:
        raise ValueError("y must be 1D")

    if len(X) != len(y):
        raise ValueError("X and y must have same length")

    if len(X) < 10:
        raise ValueError("Need at least 10 samples to fit a meaningful GP")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values")

    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values")

    gp = build_gp(
        X.shape[1],
        random_state=random_state,
        kernel=kernel,
        length_scale_sigma=length_scale_sigma,
        noise_sigma=noise_sigma,
    )
    gp.fit(X, y)
    return gp

def kernel_diagnostics(gp: GaussianProcessRegressor) -> Dict[str, Any]:    
    kernel_object = gp.kernel_
    matern = kernel_object.k1.k2
    length_scales = np.atleast_1d(
        np.asarray(matern.length_scale, dtype=float)
    ).ravel()
    lower, upper = (float(value) for value in matern.length_scale_bounds)

    at_lower = np.isclose(length_scales, lower, rtol=1e-3, atol=0.0)
    at_upper = np.isclose(length_scales, upper, rtol=1e-3, atol=0.0)

    noise = float(kernel_object.k2.noise_level)
    noise_lower, noise_upper = (
        float(value) for value in kernel_object.k2.noise_level_bounds
    )

    return {
        "length_scales": length_scales.tolist(),
        "length_scale_bounds": (lower, upper),
        "length_scale_at_lower": at_lower.tolist(),
        "length_scale_at_upper": at_upper.tolist(),
        "inactive_dims": np.flatnonzero(at_upper).tolist(),
        "noise_level": noise,
        "noise_level_bounds": (noise_lower, noise_upper),
        "noise_at_bound": bool(
            np.isclose(noise, noise_lower, rtol=1e-3, atol=0.0)
            or np.isclose(noise, noise_upper, rtol=1e-3, atol=0.0)
        ),
        "kernel": str(kernel_object),
    }

def _metrics_from_predictions(
    y: np.ndarray,
    predictions: np.ndarray,
    std: np.ndarray,
) -> Dict[str, float]:
    residual = y - predictions
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    r2 = 0.0 if ss_tot <= 1e-12 else 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    standardised = residual / np.maximum(std, 1e-9)

    return {
        "r2": float(r2),
        "rmse": rmse,
        "mae": mae,
        "standardized_residual_mean": float(np.mean(standardised)),
        "standardized_residual_std": float(np.std(standardised)),
    }

def crossvalidate(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    seed: int = 0,
    n_repeats: int = 5,
    kernel: str = "ard",
    length_scale_sigma: Optional[float] = LENGTH_SCALE_PRIOR_SIGMA,
    noise_sigma: Optional[float] = NOISE_PRIOR_SIGMA,
) -> Dict[str, Any]:

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be 2D")

    if y.ndim != 1:
        raise ValueError("y must be 1D")

    if len(X) != len(y):
        raise ValueError("X and y must have same length")

    n = len(y)

    if n < 20:
        raise ValueError("Need at least 20 samples for reliable cross-validation")

    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")

    k = min(int(k), n)

    predictions_sum = np.zeros(n, dtype=float)
    std_sum = np.zeros(n, dtype=float)
    per_repeat = []

    for repeat in range(n_repeats):
        splitter = KFold(
            n_splits=k,
            shuffle=True,
            random_state=int(seed) + repeat,
        )

        predictions = np.full(n, np.nan, dtype=float)
        std = np.full(n, np.nan, dtype=float)

        for train_idx, test_idx in splitter.split(X):
            gp = build_gp(
                X.shape[1],
                random_state=seed,
                kernel=kernel,
                length_scale_sigma=length_scale_sigma,
                noise_sigma=noise_sigma,
            )
            gp.fit(X[train_idx], y[train_idx])
            mu, sigma = gp.predict(X[test_idx], return_std=True)
            predictions[test_idx] = mu
            std[test_idx] = np.maximum(sigma, 1e-9)

        per_repeat.append(_metrics_from_predictions(y, predictions, std))
        predictions_sum += predictions
        std_sum += std

    averaged_predictions = predictions_sum / n_repeats
    averaged_std = std_sum / n_repeats
    residuals = y - averaged_predictions

    def mean(key: str) -> float:
        return float(np.mean([metrics[key] for metrics in per_repeat]))

    def spread(key: str) -> float:
        return float(np.std([metrics[key] for metrics in per_repeat]))

    return {
        "r2": mean("r2"),
        "r2_std": spread("r2"),
        "rmse": mean("rmse"),
        "rmse_std": spread("rmse"),
        "mae": mean("mae"),
        "mae_std": spread("mae"),
        "standardized_residual_mean": mean("standardized_residual_mean"),
        "standardized_residual_std": mean("standardized_residual_std"),
        "predictions": averaged_predictions,
        "std": averaged_std,
        "residuals": residuals,
        "per_repeat": per_repeat,
        "n_repeats": n_repeats,
        "n_splits": k,
        "kernel": kernel,
    }