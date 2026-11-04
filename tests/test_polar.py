import numpy as np
import pytest

from src.aero.polar import alpha_index, polar_at_alpha


def make_polar(alphas):
    alphas = np.asarray(alphas, dtype=float)
    return {
        "alpha": alphas,
        "CL": np.linspace(0.1, 0.6, alphas.size),
        "CD": np.linspace(0.008, 0.012, alphas.size),
        "CM": np.linspace(-0.04, -0.01, alphas.size),
    }


def test_alpha_index_finds_exact_angle():
    polar = make_polar([0.0, 1.0, 2.0, 3.0, 4.0])
    assert alpha_index(polar, 4.0) == 4


def test_alpha_index_accepts_roundoff_within_tolerance():
    polar = make_polar([0.0, 1.0, 2.0, 3.0, 3.999999])
    assert alpha_index(polar, 4.0, tol=1e-3) == 4


def test_alpha_index_returns_none_when_target_was_not_evaluated():
    polar = make_polar([0.0, 1.0, 2.0, 3.0])
    assert alpha_index(polar, 4.0) is None


def test_alpha_index_returns_none_when_alpha_is_non_finite():
    polar = make_polar([0.0, 1.0, np.nan, 3.0, 4.0])
    assert alpha_index(polar, 4.0) is None


def test_alpha_index_picks_closest_duplicate():
    polar = make_polar([0.0, 4.0004, 3.9998])
    assert alpha_index(polar, 4.0, tol=1e-2) == 2


def test_alpha_index_requires_alpha_column():
    with pytest.raises(KeyError):
        alpha_index({"CL": np.array([0.1])}, 4.0)


def test_alpha_index_rejects_invalid_tolerance():
    polar = make_polar([0.0, 4.0])
    with pytest.raises(ValueError):
        alpha_index(polar, 4.0, tol=0.0)


def test_polar_at_alpha_returns_all_scalar_columns():
    polar = make_polar([0.0, 1.0, 2.0, 3.0, 4.0])
    point = polar_at_alpha(polar, 4.0)

    assert point is not None
    assert point["alpha"] == pytest.approx(4.0)
    assert point["CL"] == pytest.approx(polar["CL"][4])
    assert point["CD"] == pytest.approx(polar["CD"][4])
    assert point["CM"] == pytest.approx(polar["CM"][4])


def test_polar_at_alpha_returns_none_for_missing_angle():
    polar = make_polar([0.0, 1.0, 2.0, 3.0])
    assert polar_at_alpha(polar, 4.0) is None
