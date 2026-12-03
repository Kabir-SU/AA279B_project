"""Propagator checks: the assertions example.py prints but never enforces."""

import numpy as np
import pytest
from astro import cart_to_coe
from burns import Burn
from constants import DAY_TO_SEC, J2, MASS_INDEX, MU_EARTH, R_EARTH
from dynamics import density
from sim import Satellite, Simulator, Thruster, walker
from transfers import hohmann_split, transfer_burns


def test_two_body_closes_over_one_period():
    a = 7000.0
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    sat = Satellite.from_elements(
        (a, 0.001, np.deg2rad(45.0), 0.3, 0.5, 0.7), mass=100.0, area=1.0
    )
    sim = Simulator([sat], perturbations=())
    _, states = sim.propagate((0.0, period), t_eval=np.array([0.0, period]))
    drift = np.linalg.norm(states[0, :3, -1] - states[0, :3, 0])
    assert drift < 1e-6


def test_j2_nodal_regression_matches_secular_theory():
    a, e, inc = 6778.0, 0.001, np.deg2rad(51.6)
    sat = Satellite.from_elements(
        (a, e, inc, 0.0, 0.0, 0.0), mass=420000.0, area=2500.0
    )
    sim = Simulator([sat], perturbations=("J2",))
    times, states = sim.propagate(
        (0.0, DAY_TO_SEC), t_eval=np.linspace(0.0, DAY_TO_SEC, 500)
    )
    raans = np.unwrap(
        [
            cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)[3]
            for k in range(len(times))
        ]
    )
    slope = np.polyfit(times, raans, 1)[0]
    n = np.sqrt(MU_EARTH / a**3)
    p = a * (1.0 - e * e)
    analytic = -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(inc)
    assert abs(slope - analytic) / abs(analytic) < 0.01


def test_drag_lowers_the_orbit():
    a0 = R_EARTH + 400.0
    period = 2.0 * np.pi * np.sqrt(a0**3 / MU_EARTH)
    sat = Satellite.from_elements(
        (a0, 0.001, np.deg2rad(51.6), 0.0, 0.0, 0.0), mass=420000.0, area=2500.0
    )
    sim = Simulator([sat], perturbations=("J2", "drag"))
    times, states = sim.propagate(
        (0.0, DAY_TO_SEC), t_eval=np.linspace(0.0, DAY_TO_SEC, 2000)
    )
    axes = np.array(
        [
            cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)[0]
            for k in range(len(times))
        ]
    )
    first = axes[times < period].mean()
    last = axes[times > times[-1] - period].mean()
    assert last < first
    assert 0.01 < (first - last) < 1.0  # O(100 m/day) for ISS at 400 km


def test_walker_geometry():
    sats = walker(T=24, P=6, F=2, a=26559.0, e=0.0, inc_deg=55.0, mass=1.0, area=1.0)
    elements = np.array([cart_to_coe(s.r, s.v, MU_EARTH) for s in sats])
    raans = np.rad2deg(elements[:, 3]).reshape(6, 4)
    anomalies = np.rad2deg(elements[:, 5]).reshape(6, 4)
    assert (raans[1, 0] - raans[0, 0]) % 360.0 == pytest.approx(60.0, abs=1e-9)
    assert (anomalies[1, 0] - anomalies[0, 0]) % 360.0 == pytest.approx(30.0, abs=1e-9)


@pytest.mark.parametrize("F", [6, 7, -1, 2.5])
def test_walker_rejects_out_of_range_phasing(F):
    with pytest.raises(ValueError, match="phasing"):
        walker(T=24, P=6, F=F, a=7000.0, e=0.0, inc_deg=55.0, mass=1.0, area=1.0)


def test_walker_rejects_indivisible_total():
    with pytest.raises(ValueError, match="divisible"):
        walker(T=25, P=6, F=1, a=7000.0, e=0.0, inc_deg=55.0, mass=1.0, area=1.0)


def test_density_is_continuous_and_bounded_at_the_edges():
    assert density(0.0) == pytest.approx(1.225, rel=1e-9)
    # Below the surface the sea-level value is held, not dropped to zero: a
    # satellite there must decay rather than coast through the planet.
    assert density(-1.0) == pytest.approx(density(0.0), rel=1e-12)
    assert density(-5000.0) == pytest.approx(density(0.0), rel=1e-12)
    assert density(1000.0) == 0.0
    assert density(999.9) > 0.0


def test_satellite_requires_a_thruster_and_dry_mass_for_finite_thrust():
    with pytest.raises(ValueError, match="thrust_command"):
        Satellite(
            np.array([7000.0, 0.0, 0.0]),
            np.array([0.0, 7.5, 0.0]),
            mass=100.0,
            area=1.0,
            thrust_command=lambda t, s: (1.0, np.array([0.0, 1.0, 0.0])),
        )


def test_thruster_honours_its_minimum_operating_point():
    thruster = Thruster(max_thrust=1.0, isp=3000.0, min_thrust=0.4)
    assert thruster.force(1.0) == pytest.approx(1.0)
    assert thruster.force(0.5) == pytest.approx(0.5)
    assert thruster.force(0.1) == 0.0  # below the floor the thruster is off
    assert Thruster(1.0, 3000.0).force(0.01) == pytest.approx(0.01)


def test_a_burn_stranded_at_the_horizon_raises():
    sat = Satellite.from_elements(
        (7000.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        mass=100.0,
        area=1.0,
        dry_mass=0.0,
        maneuvers=[Burn(100.0, [0.0, 0.01, 0.0], isp=300.0, label="final")],
    )
    sim = Simulator([sat], perturbations=())
    with pytest.raises(ValueError, match="propagation end"):
        sim.propagate((0.0, 100.0), t_eval=np.array([0.0, 100.0]))


def test_impulsive_transfer_reaches_its_target_orbit_in_two_body():
    r1, r2 = R_EARTH + 300.0, R_EARTH + 20200.0
    inc = np.deg2rad(55.0)
    transfer = hohmann_split(r1, r2, inc)
    longitude = np.deg2rad(37.0)
    position = r1 * np.array([np.cos(longitude), np.sin(longitude), 0.0])
    velocity = np.sqrt(MU_EARTH / r1) * np.array(
        [-np.sin(longitude), np.cos(longitude), 0.0]
    )
    sat = Satellite(
        position,
        velocity,
        mass=500.0,
        area=1.0,
        dry_mass=0.0,
        maneuvers=transfer_burns(transfer, 0.0, MU_EARTH, 320.0),
    )
    sim = Simulator([sat], perturbations=())
    end = transfer.tof + 1.0
    _, states = sim.propagate((0.0, end), t_eval=np.array([0.0, end]))
    a, e, i, raan, _, _ = cart_to_coe(states[0, :3, -1], states[0, 3:6, -1], MU_EARTH)
    assert a == pytest.approx(r2, abs=1e-3)
    assert e == pytest.approx(0.0, abs=1e-9)
    assert i == pytest.approx(inc, abs=1e-9)
    # An equatorial departure puts the line of nodes through the burn point.
    assert raan == pytest.approx(longitude, abs=1e-8)
    expected = 500.0 * np.exp(-transfer.total_dv * 1000.0 / (320.0 * 9.80665))
    assert states[0, MASS_INDEX, -1] == pytest.approx(expected, rel=1e-9)
