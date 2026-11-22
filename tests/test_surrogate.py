import json
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from src.optimization.surrogate import (
    build_gp,
    crossvalidate,
    fit_gp,
    kernel_diagnostics,
)


def synthetic_data(n=30, n_dims=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, n_dims))
    y = (
        np.sin(2.0 * np.pi * X[:, 0])
        + 0.5 * X[:, 1] ** 2
        + 0.1 * X[:, 2]
    )
    return X, y


def test_fit_gp_emits_no_convergence_warnings():
    X, y = synthetic_data()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp = fit_gp(X, y, random_state=0)

    convergence_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, ConvergenceWarning)
    ]

    assert convergence_warnings == []
    assert np.all(np.isfinite(gp.predict(X[:3])))


def test_map_prior_keeps_length_scales_interior():
    X, y = synthetic_data(n=40, n_dims=4, seed=1)

    gp = fit_gp(X, y, random_state=0)
    diagnostics = kernel_diagnostics(gp)

    lower, upper = diagnostics["length_scale_bounds"]
    length_scales = np.asarray(diagnostics["length_scales"], dtype=float)

    assert len(length_scales) == 4
    assert np.all(length_scales > lower)
    assert np.all(length_scales < upper)
    assert diagnostics["inactive_dims"] == []


def test_kernel_diagnostics_is_json_serialisable():
    X, y = synthetic_data()
    gp = fit_gp(X, y, random_state=0)
    diagnostics = kernel_diagnostics(gp)

    json.dumps(diagnostics)

    assert isinstance(diagnostics["length_scales"], list)
    assert isinstance(diagnostics["inactive_dims"], list)
    assert diagnostics["noise_level"] > 0.0


def test_crossvalidate_repeats_returns_stable_metrics():
    X, y = synthetic_data(n=30, n_dims=3, seed=2)

    result = crossvalidate(X, y, k=5, seed=0, n_repeats=2)

    assert np.isfinite(result["r2"])
    assert np.isfinite(result["rmse"])
    assert np.isfinite(result["mae"])
    assert result["n_repeats"] == 2
    assert len(result["per_repeat"]) == 2
    assert result["predictions"].shape == (len(y),)
    assert result["std"].shape == (len(y),)
    assert np.all(result["std"] > 0.0)


def test_isotropic_kernel_is_available_as_a_low_data_baseline():
    X, y = synthetic_data()

    gp = fit_gp(X, y, random_state=0, kernel="isotropic")
    diagnostics = kernel_diagnostics(gp)

    assert len(diagnostics["length_scales"]) == 1


def test_build_gp_rejects_unknown_kernel():
    with pytest.raises(ValueError):
        build_gp(3, kernel="rbf")


def test_fit_gp_rejects_too_few_samples():
    with pytest.raises(ValueError):
        fit_gp(np.zeros((9, 3)), np.zeros(9))


def test_fit_gp_rejects_non_finite_inputs():
    X, y = synthetic_data()

    with pytest.raises(ValueError):
        fit_gp(np.where(np.arange(len(X))[:, None] == 0, np.nan, X), y)

    with pytest.raises(ValueError):
        fit_gp(X, np.where(np.arange(len(y)) == 0, np.nan, y))
