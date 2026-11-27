import numpy as np
import pytest

from src.optimization.z_constraint import choose_cm_min, resolve_cm_min

def test_preferred_limit_is_used_when_feasible():
    y_cm = np.linspace(-0.3, 0.0, 101)

    cm_min = choose_cm_min(y_cm, preferred_limits=(-0.10,), min_feasible_ratio=0.25)

    assert cm_min == pytest.approx(-0.10)

def test_fallback_keeps_requested_feasible_fraction():
    # No sample satisfies the preferred limit, so the quantile fallback is used.
    y_cm = np.linspace(-1.0, -0.5, 101)

    cm_min = choose_cm_min(y_cm, preferred_limits=(-0.10,), min_feasible_ratio=0.25)

    feasible_ratio = float(np.mean(y_cm >= cm_min))
    assert feasible_ratio >= 0.25 - 1e-12
    assert feasible_ratio <= 0.25 + 1.0 / y_cm.size + 1e-12
    assert cm_min < -0.5

def test_fallback_does_not_loosen_the_constraint():
    # Regression test: quantile(y, ratio) would return a threshold with ~75 %
    # feasible samples here, defeating the requested 25 % ratio.
    y_cm = np.linspace(-1.0, -0.5, 101)

    cm_min = choose_cm_min(y_cm, preferred_limits=(-0.10,), min_feasible_ratio=0.25)

    assert float(np.mean(y_cm >= cm_min)) < 0.30

def test_non_finite_samples_are_ignored():
    y_cm = np.array([np.nan, -0.05, -0.08, np.inf, -0.12])

    cm_min = choose_cm_min(y_cm, preferred_limits=(-0.10,), min_feasible_ratio=0.25)

    assert cm_min == pytest.approx(-0.10)

@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.5])
def test_invalid_feasible_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        choose_cm_min(np.array([-0.1, -0.2]), min_feasible_ratio=ratio)

def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        choose_cm_min(np.array([np.nan, np.inf]))


def test_explicit_cm_min_is_returned_unchanged():
    y_cm = np.array([-0.04, -0.03, -0.02, -0.01])

    cm_min = resolve_cm_min(y_cm, cm_min=-0.03)

    assert cm_min == pytest.approx(-0.03)


def test_explicit_cm_min_falls_back_to_automatic_selection():
    y_cm = np.array([-0.12, -0.08, -0.04, -0.02])

    assert resolve_cm_min(y_cm, cm_min=None) == pytest.approx(
        choose_cm_min(y_cm)
    )


def test_explicit_cm_min_must_leave_a_feasible_sample():
    y_cm = np.array([-0.20, -0.15, -0.12])

    with pytest.raises(ValueError, match="no feasible DOE samples"):
        resolve_cm_min(y_cm, cm_min=-0.05)


def test_explicit_cm_min_must_be_finite():
    with pytest.raises(ValueError, match="finite"):
        resolve_cm_min(np.array([-0.03, -0.02]), cm_min=np.nan)
