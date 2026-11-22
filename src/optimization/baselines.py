from __future__ import annotations
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.constraints1 import N_VARS
from src.optimization.evaluation import evaluate_candidate
from src.optimization.z_constraint import cheap_geo_feasible

def sample_feasible_design(
    rng: np.random.Generator,
    n_dims: int,
    cheap_feasible_fn: Callable[[np.ndarray], bool] = cheap_geo_feasible,
    avoid_points: Optional[np.ndarray] = None,
    avoid_radius: float = 0.01,
    max_attempts: int = 100_000,
) -> np.ndarray:
    if n_dims <= 0:
        raise ValueError("n_dims must be positive")

    if avoid_radius < 0.0:
        raise ValueError("avoid_radius must be non-negative")

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    if avoid_points is not None:
        avoid_points = np.asarray(avoid_points, dtype=float)

        if avoid_points.ndim != 2 or avoid_points.shape[1] != n_dims:
            raise ValueError("avoid_points must have shape (n, n_dims)")

    for _ in range(max_attempts):
        candidate = rng.random(n_dims)

        if avoid_points is not None and len(avoid_points) > 0:
            distance = float(
                np.min(np.linalg.norm(avoid_points - candidate, axis=1))
            )

            if distance <= avoid_radius:
                continue

        if not cheap_feasible_fn(candidate):
            continue

        return candidate

    raise RuntimeError(
        f"Could not draw a feasible design in {max_attempts} attempts; "
        "check the geometric constraints or reduce avoid_radius."
    )


def run_random_search(
    seed: int,
    n_iterations: int,
    runner,
    initial_points: np.ndarray,
    avoid_radius: float = 0.01,
    log_fn: Optional[Callable[[str], None]] = print,
) -> pd.DataFrame:
    if n_iterations < 0:
        raise ValueError("n_iterations must be non-negative")

    initial_points = np.asarray(initial_points, dtype=float)

    if initial_points.ndim != 2 or initial_points.shape[1] != N_VARS:
        raise ValueError(f"initial_points must have shape (n, {N_VARS})")

    if not np.all(np.isfinite(initial_points)):
        raise ValueError("initial_points contains non-finite values")

    rng = np.random.default_rng(seed)
    evaluated_points = initial_points.copy()
    rows = []
    log = log_fn if log_fn is not None else (lambda _message: None)

    for iteration in range(n_iterations):
        x_next = sample_feasible_design(
            rng=rng,
            n_dims=N_VARS,
            cheap_feasible_fn=cheap_geo_feasible,
            avoid_points=evaluated_points,
            avoid_radius=avoid_radius,
        )

        row = evaluate_candidate(
            x_next=x_next,
            runner=runner,
            iteration=iteration,
            acquisition_value=np.nan,
        )
        row["seed"] = int(seed)
        rows.append(row)
        evaluated_points = np.vstack([evaluated_points, x_next])

        if row["xfoil_ok"] and row["alpha_ok"] and np.isfinite(row["obj"]):
            log(
                f"Random {iteration:02d}: L/D = {-float(row['obj']):.4f} "
                f"(Cm = {row['Cm']:.4f})"
            )
        else:
            log(
                f"Random {iteration:02d}: candidate failed "
                f"(reason={row['failure_reason']})"
            )

    return pd.DataFrame(rows)
