import numpy as np
import pytest

import src.constraints1 as constraints
from src.constraints1 import (
    N_CAMBER,
    N_VARS,
    bounds_arrays,
    des_check,
    geometry_valid,
    phys_to_unitZ,
    unit_to_physZ,
)
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics


class StubRunner:
    def __init__(self, polar=None):
        self.polar = polar
        self.calls = []

    def run_coords(self, coords):
        self.calls.append(np.array(coords, copy=True))
        return self.polar


def make_polar(alphas, cl=0.55, cd=0.010, cm=-0.02):
    alphas = np.asarray(alphas, dtype=float)
    return {
        "alpha": alphas,
        "CL": np.full(alphas.size, cl),
        "CD": np.full(alphas.size, cd),
        "CM": np.full(alphas.size, cm),
    }


def valid_design():
    return np.full(N_VARS, 0.5)


def test_des_check_returns_geometry_metrics():
    runner = StubRunner(make_polar([0.0, 1.0, 2.0, 3.0, 4.0]))
    z = valid_design()

    result = des_check(z, runner)

    lower, upper = bounds_arrays()
    z_phys = lower + z * (upper - lower)
    coords, _x, camber, thickness = new_airfoil(
        camber_coeffs=z_phys[:N_CAMBER].tolist(),
        thickness_coeffs=z_phys[N_CAMBER:].tolist(),
        n_points=constraints.cfg.N_POINTS_DESIGN,
    )
    expected = geo_metrics(camber=camber, thickness=thickness, coords=coords)

    assert result["geom_valid"] is True
    assert result["xfoil_ok"] is True
    assert result["alpha_ok"] is True
    assert result["alpha"] == pytest.approx(4.0)
    assert result["failure_reason"] is None

    for key in ("t_max", "t_min", "R_le"):
        assert np.isfinite(result[key])
        assert result[key] == pytest.approx(expected[key])

    assert result["Cl"] == pytest.approx(0.55)
    assert result["Cd"] == pytest.approx(0.010)
    assert result["L_over_D"] == pytest.approx(55.0)
    assert result["obj"] == pytest.approx(-55.0)
    assert len(runner.calls) == 1


def test_des_check_does_not_fall_back_to_nearest_alpha():
    runner = StubRunner(make_polar([0.0, 1.0, 2.0, 3.0]))

    result = des_check(valid_design(), runner)

    assert result["xfoil_ok"] is True
    assert result["alpha_ok"] is False
    assert result["failure_reason"] == "alpha_not_evaluated"
    assert result["obj"] == np.inf
    assert np.isnan(result["alpha"])


def test_des_check_records_xfoil_failure():
    result = des_check(valid_design(), StubRunner(None))

    assert result["geom_valid"] is True
    assert result["xfoil_ok"] is False
    assert result["failure_reason"] == "xfoil_failed"
    assert result["obj"] == np.inf


def test_des_check_rejects_non_positive_drag():
    runner = StubRunner(make_polar([0.0, 4.0], cd=0.0))

    result = des_check(valid_design(), runner)

    assert result["xfoil_ok"] is True
    assert result["alpha_ok"] is True
    assert result["failure_reason"] == "invalid_aero_coefficients"
    assert result["obj"] == np.inf


def test_des_check_skips_xfoil_for_invalid_geometry(monkeypatch):
    monkeypatch.setitem(constraints.GEO_THR, "tmax", 1e-6)
    runner = StubRunner(make_polar([0.0, 4.0]))

    result = des_check(valid_design(), runner)

    assert result["geom_valid"] is False
    assert result["failure_reason"] == "invalid_geometry"
    assert result["t_max"] > 0.0
    assert result["obj"] == np.inf
    assert runner.calls == []


@pytest.mark.parametrize(
    "bad_design",
    [
        np.zeros(N_VARS - 1),
        np.zeros((1, N_VARS)),
        np.full(N_VARS, np.nan),
        np.full(N_VARS, -0.1),
        np.full(N_VARS, 1.1),
    ],
)
def test_des_check_rejects_invalid_design_vectors(bad_design):
    with pytest.raises(ValueError):
        des_check(bad_design, StubRunner(make_polar([0.0, 4.0])))


def test_bounds_round_trip():
    z = np.linspace(0.05, 0.95, N_VARS)
    np.testing.assert_allclose(phys_to_unitZ(unit_to_physZ(z)), z)


def test_geometry_valid_matches_expected_criteria():
    lower, upper = bounds_arrays()
    z = np.full(N_VARS, 0.5)
    z_phys = lower + z * (upper - lower)
    coords, _x, camber, thickness = new_airfoil(
        z_phys[:N_CAMBER].tolist(),
        z_phys[N_CAMBER:].tolist(),
        n_points=constraints.cfg.N_POINTS_DESIGN,
    )
    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)

    assert geometry_valid(metrics, thickness) is True
    assert geometry_valid({**metrics, "R_le": 0.0}, thickness) is False
    assert geometry_valid({**metrics, "t_max": 1.0}, thickness) is False
    assert geometry_valid(metrics, np.full_like(thickness, -1e-3)) is False
