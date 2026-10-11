import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from typing import Callable, Optional


def expected_improvement(
    X: np.ndarray,
    gp,
    f_best: float,
    xi: float = 1e-3,
) -> np.ndarray:
    X = np.atleast_2d(X)

    mu, sigma = gp.predict(X, return_std=True)
    sigma = np.maximum(sigma, 1e-9)

    improvement = f_best - mu - xi

    Z = improvement / sigma

    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)

    ei = np.where(sigma > 1e-9, ei, 0.0)
    ei = np.maximum(ei, 0.0)

    return ei


def chance_goodcm(X: np.ndarray, gp_cm, cm_min: float) -> np.ndarray:
    X = np.atleast_2d(X)

    mu, sigma = gp_cm.predict(X, return_std=True)
    sigma = np.maximum(sigma, 1e-9)

    Z = (mu - cm_min) / sigma

    return norm.cdf(Z)


def CEI(
    X: np.ndarray,
    gp_obj,
    f_best: float,
    gp_cm,
    cm_min: float,
    cheap_feasible_fn: Optional[Callable[[np.ndarray], bool]] = None,
    xi: float = 1e-3,
    use_cm_constraint: bool = True,
) -> np.ndarray: #clarify for abbre: constraned expected improvements  

    X = np.atleast_2d(X)

    ei = expected_improvement(X, gp_obj, f_best, xi)

    if use_cm_constraint and gp_cm is not None:
        p_cm = chance_goodcm(X, gp_cm, cm_min)
    else:
        p_cm = np.ones(len(X))

    if cheap_feasible_fn is not None:
        geom_feasible = np.array(
            [1.0 if cheap_feasible_fn(x) else 0.0 for x in X],
            dtype=float,
        )
    else:
        geom_feasible = np.ones(len(X))

    cei = ei * p_cm * geom_feasible
    return cei


def max_acqui(
    acq_fn: Callable[[np.ndarray], np.ndarray],
    n_dims: int,
    n_random: int = 2048,
    n_restarts: int = 20,
    seed: int = 0,
    avoid_points: Optional[np.ndarray] = None,
    avoid_radius: float = 0.01,
    cheap_feasible_fn: Optional[Callable[[np.ndarray], bool]] = None,
):
    rng = np.random.default_rng(seed)
    candidates = rng.random((n_random, n_dims))

    if avoid_points is not None and len(avoid_points) > 0:
        avoid_points = np.asarray(avoid_points, dtype=float)

        distances = np.min(
            np.linalg.norm(
                candidates[:, None, :] - avoid_points[None, :, :],
                axis=2,
            ),
            axis=1,
        )

        candidates = candidates[distances > avoid_radius]

        if len(candidates) == 0:
            candidates = rng.random((n_random, n_dims))

    values = np.asarray(acq_fn(candidates), dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    top_idx = np.argsort(values)[-n_restarts:]

    best_x = None
    best_val = -np.inf

    for idx in top_idx:
        x0 = candidates[idx]

        try:
            res = minimize(
                fun=lambda x: -float(acq_fn(x.reshape(1, -1))[0]),
                x0=x0,
                bounds=[(0.0, 1.0)] * n_dims,
                method="L-BFGS-B",
            )
        except Exception:
            continue

        x_candidate = np.clip(res.x, 0.0, 1.0)

        if avoid_points is not None and len(avoid_points) > 0:
            min_dist = np.min(np.linalg.norm(avoid_points - x_candidate, axis=1))
            if min_dist <= avoid_radius:
                continue

        if cheap_feasible_fn is not None:
            if not cheap_feasible_fn(x_candidate):
                continue

        val = float(acq_fn(x_candidate.reshape(1, -1))[0])

        if np.isfinite(val) and val > best_val:
            best_val = val
            best_x = x_candidate

    if best_x is None:
        for _ in range(5000):
            x_candidate = rng.random(n_dims)

            if avoid_points is not None and len(avoid_points) > 0:
                min_dist = np.min(np.linalg.norm(avoid_points - x_candidate, axis=1))
                if min_dist <= avoid_radius:
                    continue

            if cheap_feasible_fn is not None:
                if not cheap_feasible_fn(x_candidate):
                    continue

            val = float(acq_fn(x_candidate.reshape(1, -1))[0])

            if np.isfinite(val) and val > best_val:
                best_val = val
                best_x = x_candidate
    return best_x, best_val