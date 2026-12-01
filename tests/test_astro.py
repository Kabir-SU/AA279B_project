"""Element conversions, Kepler's equation, and the degenerate-orbit branches."""

import numpy as np
import pytest
from astro import (
    cart_to_coe,
    coe_to_cart,
    latitude_rate,
    plane_angle,
    relative_node,
    secular_rates,
    solve_kepler,
    wrap_to_pi,
)
from constants import J2, MU_EARTH, R_EARTH


@pytest.mark.parametrize("e", [0.0, 1e-6, 0.01, 0.3, 0.7, 0.9])
@pytest.mark.parametrize("M", [0.0, 0.5, np.pi, 4.0, 6.0])
def test_kepler_solution_satisfies_the_equation(e, M):
    E = solve_kepler(M, e)
    assert abs(wrap_to_pi(E - e * np.sin(E) - M)) < 1e-11


def test_kepler_rejects_arrays_and_non_elliptic_eccentricity():
    with pytest.raises(TypeError):
        solve_kepler(np.array([0.1, 0.2]), 0.1)
    with pytest.raises(ValueError):
        solve_kepler(0.1, 1.0)


@pytest.mark.parametrize(
    "elements",
    [
        (7000.0, 0.001, 0.9, 0.3, 0.5, 0.7),  # general
        (7000.0, 0.0, 0.9, 0.3, 0.0, 0.7),  # circular inclined
        (7000.0, 0.01, 0.0, 0.0, 0.5, 0.7),  # equatorial elliptic
        (7000.0, 0.0, 0.0, 0.0, 0.0, 0.7),  # circular equatorial
        (26578.0, 0.0, np.deg2rad(55.0), 2.0, 0.0, 1.0),
    ],
)
def test_coe_cart_round_trip(elements):
    r, v = coe_to_cart(elements, MU_EARTH)
    back = cart_to_coe(r, v, MU_EARTH)
    assert back[0] == pytest.approx(elements[0], rel=1e-10)
    assert back[1] == pytest.approx(elements[1], abs=1e-10)
    assert back[2] == pytest.approx(elements[2], abs=1e-10)
    # The degenerate branches fold the undefined angles together, so compare
    # the combination each case actually determines.
    if elements[1] < 1e-10 and elements[2] < 1e-10:
        total = elements[3] + elements[4] + elements[5]
        assert wrap_to_pi(back[5] - total) == pytest.approx(0.0, abs=1e-10)
    elif elements[1] < 1e-10:
        assert wrap_to_pi(back[3] - elements[3]) == pytest.approx(0.0, abs=1e-10)
        assert wrap_to_pi(back[4] + back[5] - elements[4] - elements[5]) == (
            pytest.approx(0.0, abs=1e-10)
        )
    else:
        assert wrap_to_pi(back[4] - elements[4]) == pytest.approx(0.0, abs=1e-10)
        assert wrap_to_pi(back[5] - elements[5]) == pytest.approx(0.0, abs=1e-10)


def test_cart_to_coe_rejects_a_hyperbolic_state():
    r = np.array([7000.0, 0.0, 0.0])
    v = np.array([0.0, 12.0, 0.0])  # well above escape
    with pytest.raises(ValueError, match="elliptic only"):
        cart_to_coe(r, v, MU_EARTH)


def test_secular_rates_match_the_closed_form():
    a, e, inc = 7000.0, 0.001, np.deg2rad(51.6)
    node_rate, _, _ = secular_rates(a, e, inc)
    n = np.sqrt(MU_EARTH / a**3)
    p = a * (1.0 - e * e)
    expected = -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(inc)
    assert node_rate == pytest.approx(expected, rel=1e-12)


def test_latitude_rate_is_the_sum_of_the_two_angle_rates():
    a, inc = 26578.0, np.deg2rad(55.0)
    _, omega_rate, mean_rate = secular_rates(a, 0.0, inc)
    assert latitude_rate(a, inc) == pytest.approx(omega_rate + mean_rate, rel=1e-14)


def test_plane_angle_collapses_to_the_target_inclination_when_equatorial():
    inc_f = np.deg2rad(55.0)
    for delta_raan in (0.0, 1.0, np.pi):
        assert plane_angle(0.0, inc_f, delta_raan) == pytest.approx(inc_f, abs=1e-12)


def test_plane_angle_spans_difference_to_sum_off_the_equator():
    inc_p, inc_f = np.deg2rad(28.5), np.deg2rad(55.0)
    assert plane_angle(inc_p, inc_f, 0.0) == pytest.approx(inc_f - inc_p, abs=1e-12)
    assert plane_angle(inc_p, inc_f, np.pi) == pytest.approx(inc_f + inc_p, abs=1e-12)


def test_relative_node_lies_in_both_planes():
    from astro import orbit_normal

    inc_a, raan_a = np.deg2rad(28.5), 0.4
    inc_b, raan_b = np.deg2rad(55.0), 2.1
    line = relative_node(inc_a, raan_a, inc_b, raan_b)
    assert np.linalg.norm(line) == pytest.approx(1.0, abs=1e-12)
    assert orbit_normal(inc_a, raan_a) @ line == pytest.approx(0.0, abs=1e-12)
    assert orbit_normal(inc_b, raan_b) @ line == pytest.approx(0.0, abs=1e-12)


def test_relative_node_is_zero_for_coplanar_orbits():
    line = relative_node(0.5, 1.0, 0.5, 1.0)
    assert np.linalg.norm(line) == pytest.approx(0.0, abs=1e-12)
