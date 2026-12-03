"""Transfer sizing, phasing closure, and the planners.

The phasing tests are the regression guard for the defect that produced the
published 0.187 deg slot error: a drift timed on the target's period instead
of the phasing orbit's ends away from the apsis it left, so the closing burn
circularizes at the wrong radius.
"""

import numpy as np
import pytest
from astro import cart_to_coe, latitude_rate, wrap_to_pi
from burns import Burn, target_axis
from constants import MU_EARTH, R_EARTH
from impulsive.deployment import (
    PhasingInfeasible,
    plan_phasing,
    walker_slots,
)
from impulsive.planner import _leg_node_drift, algorithm_1
from sim import Satellite, Simulator
from transfers import hohmann_split

GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)


def test_hohmann_split_beats_taking_the_plane_change_at_apoapsis():
    r1, r2 = R_EARTH + 300.0, GPS_A
    inc = np.deg2rad(55.0)
    transfer = hohmann_split(r1, r2, inc)
    v1, v2 = np.sqrt(MU_EARTH / r1), np.sqrt(MU_EARTH / r2)
    a_t = 0.5 * (r1 + r2)
    vp = np.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a_t))
    va = np.sqrt(MU_EARTH * (2.0 / r2 - 1.0 / a_t))
    all_at_apoapsis = (vp - v1) + np.sqrt(
        va**2 + v2**2 - 2.0 * va * v2 * np.cos(inc)
    )
    assert transfer.total_dv < all_at_apoapsis
    assert sum(transfer.turns) == pytest.approx(inc, rel=1e-12)
    assert 0.0 < transfer.turns[0] < inc  # the split is genuinely interior


def test_phasing_delivers_the_angle_it_was_asked_for():
    """Fly the maneuver and check the slot error it actually leaves."""
    for delta_u_deg, revolutions in ((0.5, 10), (5.0, 10), (22.0, 10), (45.0, 3)):
        delta_u = np.deg2rad(delta_u_deg)
        phasing = plan_phasing(delta_u, revolutions, GPS_A, GPS_I)
        position = np.array([GPS_A, 0.0, 0.0])
        velocity = np.sqrt(MU_EARTH / GPS_A) * np.array(
            [0.0, np.cos(GPS_I), np.sin(GPS_I)]
        )
        sat = Satellite(
            position,
            velocity,
            mass=500.0,
            area=1.0,
            dry_mass=0.0,
            maneuvers=[
                Burn(0.0, target_axis(phasing.commanded_axis, MU_EARTH), "ECI", 320.0),
                Burn(phasing.duration, target_axis(GPS_A, MU_EARTH), "ECI", 320.0),
            ],
        )
        sim = Simulator([sat], perturbations=())
        end = phasing.duration + 1.0
        _, states = sim.propagate((0.0, end), t_eval=np.array([0.0, end]))
        _, e, _, _, omega, mean = cart_to_coe(
            states[0, :3, -1], states[0, 3:6, -1], MU_EARTH
        )
        # Keplerian coast, so the slot advances at the mean motion.
        slot = np.sqrt(MU_EARTH / GPS_A**3) * end
        delivered = wrap_to_pi(omega + mean - slot)
        assert np.rad2deg(abs(delivered - delta_u)) < 0.01, (
            f"{delta_u_deg} deg over {revolutions} rev delivered "
            f"{np.rad2deg(delivered):.4f} deg"
        )
        # Closing on the apsis it departed from leaves the orbit circular.
        assert e < 1e-6, f"{delta_u_deg} deg over {revolutions} rev left e={e:.2e}"


def test_phasing_takes_the_short_way_round():
    forward = plan_phasing(np.deg2rad(270.0), 10, GPS_A, GPS_I)
    backward = plan_phasing(np.deg2rad(-90.0), 10, GPS_A, GPS_I)
    assert forward.delta_u == pytest.approx(backward.delta_u, abs=1e-12)
    assert forward.total_dv == pytest.approx(backward.total_dv, rel=1e-12)


def test_phasing_rejects_an_orbit_that_hits_the_ground():
    # A half turn in one revolution needs a period change no circular-ish
    # drift orbit at this altitude can supply without burying an apsis.
    with pytest.raises(PhasingInfeasible):
        plan_phasing(np.deg2rad(179.0), 1, R_EARTH + 700.0, GPS_I)


def test_phasing_duration_is_a_whole_number_of_its_own_revolutions():
    delta_u, revolutions = np.deg2rad(45.0), 7
    phasing = plan_phasing(delta_u, revolutions, GPS_A, GPS_I)
    turned = latitude_rate(phasing.semimajor_axis, GPS_I) * phasing.duration
    assert turned == pytest.approx(revolutions * 2.0 * np.pi, rel=1e-9)


def test_node_drift_follows_the_real_inclination_direction():
    r1, r2 = R_EARTH + 300.0, GPS_A
    low, high = np.deg2rad(28.5), np.deg2rad(55.0)
    up = hohmann_split(r1, r2, high - low)
    climbing = _leg_node_drift(up, low, high, MU_EARTH, R_EARTH)
    descending = _leg_node_drift(up, high, low, MU_EARTH, R_EARTH)
    # Climbing coasts near `low + turns[0]`, descending near `high - turns[0]`,
    # which precess at different rates. Equal values mean the direction was
    # thrown away.
    assert climbing != pytest.approx(descending, rel=1e-6)
    assert abs(descending) < abs(climbing)  # higher inclination, slower node


def test_algorithm_1_is_symmetric_in_cost_but_not_in_node_drift():
    r1, r2 = R_EARTH + 300.0, GPS_A
    low, high = np.deg2rad(28.5), np.deg2rad(55.0)
    up = algorithm_1(0.0, r1, r2, low, high, 0.0, 500.0, 320.0)
    down = algorithm_1(0.0, r1, r2, high, low, 0.0, 500.0, 320.0)
    assert up[0] == pytest.approx(down[0], rel=1e-12)  # same delta-v
    assert up[1] == pytest.approx(down[1], rel=1e-12)  # same time of flight
    assert up[2] != pytest.approx(down[2], rel=1e-6)  # different RAAN drift


def test_walker_slots_match_the_sim_walker_convention():
    from sim import walker

    slots = walker_slots(24, 6, 1)
    sats = walker(T=24, P=6, F=1, a=GPS_A, e=0.0, inc_deg=55.0, mass=1.0, area=1.0)
    assert len(slots) == len(sats)
    for slot, sat in zip(slots, sats):
        _, _, _, raan, omega, mean = cart_to_coe(sat.r, sat.v, MU_EARTH)
        assert slot.name == sat.name
        assert wrap_to_pi(raan - slot.node) == pytest.approx(0.0, abs=1e-9)
        assert wrap_to_pi(omega + mean - slot.latitude) == pytest.approx(0.0, abs=1e-9)
