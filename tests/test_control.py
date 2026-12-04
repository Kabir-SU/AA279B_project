"""Steering laws: frame construction, shadow geometry and Edelbaum replay.

These lock the behaviour of the open-loop controller before a feedback law is
added beside it, so the comparison between the two is against a fixed
reference rather than a moving one.
"""

import numpy as np
import pytest
from constants import MU_EARTH, R_EARTH
from lowthrust.control import (
    edelbaum_direction,
    edelbaum_open_loop,
    rtn_frame,
)


def circular_state(radius=7000.0, inc=0.0, u=0.0, mass=500.0):
    """ECI state on a circular orbit at argument of latitude `u`."""
    speed = np.sqrt(MU_EARTH / radius)
    r = radius * np.array([np.cos(u), np.sin(u) * np.cos(inc), np.sin(u) * np.sin(inc)])
    v = speed * np.array(
        [-np.sin(u), np.cos(u) * np.cos(inc), np.cos(u) * np.sin(inc)]
    )
    return np.concatenate([r, v, [mass]])


def test_rtn_frame_is_orthonormal_and_right_handed():
    state = circular_state(inc=0.6, u=1.1)
    radial, tangent, normal = rtn_frame(state[:3], state[3:6])
    for vec in (radial, tangent, normal):
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)
    assert radial @ tangent == pytest.approx(0.0, abs=1e-12)
    assert radial @ normal == pytest.approx(0.0, abs=1e-12)
    assert tangent @ normal == pytest.approx(0.0, abs=1e-12)
    assert np.cross(radial, tangent) @ normal == pytest.approx(1.0, abs=1e-12)


def test_tangent_is_along_velocity_on_a_circular_orbit():
    state = circular_state(inc=0.4, u=2.0)
    _, tangent, _ = rtn_frame(state[:3], state[3:6])
    assert tangent @ (state[3:6] / np.linalg.norm(state[3:6])) == pytest.approx(
        1.0, abs=1e-12
    )


def test_edelbaum_direction_is_tangential_at_zero_yaw():
    state = circular_state(inc=0.5, u=0.3)
    _, tangent, _ = rtn_frame(state[:3], state[3:6])
    assert edelbaum_direction(state, 0.0, 0.0) == pytest.approx(tangent, abs=1e-12)


def test_edelbaum_normal_component_reverses_across_the_node():
    """The sign flip each half revolution is what accumulates inclination."""
    beta, node = 0.5, 0.0
    ahead = edelbaum_direction(circular_state(inc=0.5, u=0.4), beta, node)
    behind = edelbaum_direction(circular_state(inc=0.5, u=np.pi + 0.4), beta, node)
    _, _, normal = rtn_frame(*np.split(circular_state(inc=0.5, u=0.4)[:6], 2))
    assert np.sign(ahead @ normal) == -np.sign(behind @ normal)
    assert abs(ahead @ normal) == pytest.approx(abs(np.sin(beta)), abs=1e-12)


@pytest.mark.parametrize("turn", [1.0, -1.0])
@pytest.mark.parametrize("u", [0.4, np.pi - 0.4, np.pi + 0.4, 2 * np.pi - 0.4])
def test_edelbaum_moves_inclination_the_commanded_way(turn, u):
    """di/dt goes as cos(u) * a_N, so its sign must be `turn` all round the orbit.

    Before `turn` existed the law could only raise inclination, and a
    transfer to GEO rotated its plane from 28.5 deg up to 58 deg.
    """
    state = circular_state(inc=0.5, u=u)
    _, _, normal = rtn_frame(state[:3], state[3:6])
    a_n = edelbaum_direction(state, 0.5, 0.0, turn) @ normal
    assert np.sign(np.cos(u) * a_n) == turn


def test_edelbaum_open_loop_lowers_inclination_when_the_plan_does():
    profile = {"t": np.array([0.0, 1e5]), "beta": np.array([0.5, 0.5]),
               "Omega": np.zeros(2), "m": np.array([500.0, 490.0]),
               "i": np.array([0.5, 0.1])}
    state = circular_state(inc=0.5, u=0.4)
    _, direction = edelbaum_open_loop(profile, eclipses=False)(10.0, state)
    _, _, normal = rtn_frame(state[:3], state[3:6])
    assert np.cos(0.4) * (direction @ normal) < 0.0


def flat_profile(end=1000.0, beta=0.3, node=0.0, m0=500.0, m1=450.0):
    return {
        "t": np.array([0.0, end]),
        "beta": np.array([beta, beta]),
        "Omega": np.array([node, node]),
        "m": np.array([m0, m1]),
    }


def test_open_loop_thrusts_in_sunlight_and_coasts_in_shadow():
    command = edelbaum_open_loop(flat_profile())
    sunlit = circular_state(u=0.0)  # +x, toward the Sun
    shadowed = circular_state(u=np.pi)  # -x, behind the Earth
    assert command(0.0, sunlit)[0] == pytest.approx(1.0)
    assert command(0.0, shadowed)[0] == 0.0


def test_open_loop_ignores_eclipse_when_asked():
    command = edelbaum_open_loop(flat_profile(), eclipses=False)
    assert command(0.0, circular_state(u=np.pi))[0] == pytest.approx(1.0)


def test_open_loop_stops_at_the_profile_end():
    command = edelbaum_open_loop(flat_profile(end=1000.0))
    assert command(999.0, circular_state())[0] == pytest.approx(1.0)
    assert command(1000.0, circular_state())[0] == 0.0


def test_open_loop_honours_an_explicit_duration():
    command = edelbaum_open_loop(flat_profile(end=1000.0), duration=500.0)
    assert command(499.0, circular_state())[0] == pytest.approx(1.0)
    assert command(500.0, circular_state())[0] == 0.0


def test_impulse_limited_stops_on_mass_not_clock():
    command = edelbaum_open_loop(
        flat_profile(end=1000.0, m0=500.0, m1=450.0), impulse_limited=True
    )
    # Past the profile's end epoch but with propellant left: still thrusting.
    assert command(5000.0, circular_state(mass=480.0))[0] == pytest.approx(1.0)
    # Budget spent: stopped, whatever the clock says.
    assert command(10.0, circular_state(mass=450.0))[0] == 0.0


def test_command_direction_is_always_finite_and_nonzero():
    """dynamics.accelerations rejects a zero or non-finite direction."""
    command = edelbaum_open_loop(flat_profile())
    for state in (circular_state(u=0.0), circular_state(u=np.pi)):
        _, direction = command(0.0, state)
        assert np.all(np.isfinite(direction))
        assert np.linalg.norm(direction) > 0.0


# --- feedback laws ---------------------------------------------------------


def target_state(radius=7000.0, inc=0.0, u=0.0, e=0.0, mass=500.0):
    from astro import coe_to_cart
    r, v = coe_to_cart((radius, e, inc, 0.0, 0.0, u), MU_EARTH)
    return np.concatenate([r, v, [mass]])


def test_feedback_commands_a_unit_direction():
    from lowthrust.control import ruggiero_feedback
    cmd = ruggiero_feedback(R_EARTH + 20200.0, np.deg2rad(55.0))
    throttle, direction = cmd(0.0, target_state(u=0.3))
    assert throttle == pytest.approx(1.0)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.isfinite(direction))


def test_feedback_coasts_in_shadow():
    from lowthrust.control import ruggiero_feedback
    cmd = ruggiero_feedback(R_EARTH + 20200.0, np.deg2rad(55.0))
    assert cmd(0.0, target_state(u=np.pi))[0] == 0.0  # behind Earth, +x Sun
    assert cmd(0.0, target_state(u=0.0))[0] == pytest.approx(1.0)


def test_feedback_redirects_rather_than_throttling():
    """The distinction from the retired circularization weight.

    That heuristic only scaled the throttle, so it could subtract progress
    and never redirect it. These laws always command full thrust and move
    the direction instead.
    """
    from lowthrust.control import ruggiero_feedback
    cmd = ruggiero_feedback(R_EARTH + 20200.0, np.deg2rad(55.0))
    circular = cmd(0.0, target_state(u=0.4, e=0.0))[1]
    eccentric = cmd(0.0, target_state(u=0.4, e=0.02))[1]
    assert not np.allclose(circular, eccentric, atol=1e-6)


def test_eccentricity_barrier_steers_harder_as_e_grows():
    """The term time-to-go weighting cannot supply on its own."""
    from lowthrust.control import rtn_frame, ruggiero_feedback
    cmd = ruggiero_feedback(R_EARTH + 20200.0, np.deg2rad(55.0),
                            eccentricity_gain=2000.0)
    shares = []
    for e in (0.001, 0.02, 0.05):
        state = target_state(u=0.6, e=e)
        _, direction = cmd(0.0, state)
        _, _, normal = rtn_frame(state[:3], state[3:6])
        # Out-of-plane share falls as eccentricity claims the thrust.
        shares.append(abs(direction @ normal))
    assert shares[0] > shares[1] > shares[2]


def test_thrust_noise_is_held_and_reproducible():
    """Constant within a hold interval, so the integrator sees a smooth
    right-hand side, and the same for the same seed."""
    from lowthrust.control import with_thrust_noise
    law = lambda t, state: (0.8, np.array([0.0, 2.0, 0.0]))
    a = with_thrust_noise(law, 7, hold=300.0)
    b = with_thrust_noise(law, 7, hold=300.0)
    first = a(10.0, None)
    assert a(290.0, None)[0] == first[0]
    np.testing.assert_array_equal(a(290.0, None)[1], first[1])
    assert b(10.0, None)[0] == first[0]
    assert a(310.0, None)[0] != first[0]


def test_thrust_noise_tilts_perpendicular_and_passes_coast_through():
    from lowthrust.control import with_thrust_noise
    tangent = np.array([0.0, 1.0, 0.0])
    noisy = with_thrust_noise(lambda t, state: (1.0, tangent), 3,
                              pointing_sigma=np.deg2rad(1.0))
    angles = []
    for t in np.arange(0.0, 3e6, 300.0):
        _, direction = noisy(t, None)
        assert direction @ tangent == pytest.approx(1.0)  # tilt is perpendicular
        angles.append(np.arccos(direction[1] / np.linalg.norm(direction)))
    # Rayleigh mean for 1 deg per axis is sqrt(pi/2) deg.
    assert np.rad2deg(np.mean(angles)) == pytest.approx(np.sqrt(np.pi / 2), rel=0.05)

    coasting = with_thrust_noise(lambda t, state: (0.0, tangent), 3)
    throttle, direction = coasting(0.0, None)
    assert throttle == 0.0
    np.testing.assert_array_equal(direction, tangent)
