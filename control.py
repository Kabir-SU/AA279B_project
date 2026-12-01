"""Thrust steering laws: the execution layer between a plan and the propagator.

`Satellite.thrust_command` is a callable `(t, state) -> (throttle, direction)`,
with throttle in 0-1 and direction an ECI vector. This module holds the laws
that produce them, so a scenario selects a controller instead of writing one,
and two controllers can be compared on the same scenario.

Everything here is an execution adapter, not a planning result. Apa's
Algorithm 1 supplies the beta profile; turning that profile into ECI thrust --
the local-frame rotation, the normal-sign reversal each half revolution, and
the choice to switch on the *planned* node rather than the instantaneous one
-- is this module's business and is not in the paper.

`edelbaum_open_loop` replays a planned profile and cannot respond to what the
spacecraft actually does, which is why runs that use it accumulate
eccentricity they never recover from. A feedback law belongs beside it here.
"""

import numpy as np
from constants import MU_EARTH, R_EARTH

# Sun direction used when a scenario does not supply one. A fixed +x Sun is an
# illustrative geometry, not an ephemeris.
FIXED_SUN = np.array([1.0, 0.0, 0.0])


def rtn_frame(r, v):
    """Unit radial, tangent and normal vectors of an ECI state.

    Tangent is normal x radial, so it is along-track and equals the velocity
    direction only where the flight path angle is zero.
    """
    radial = np.asarray(r, dtype=float)
    radial = radial / np.linalg.norm(radial)
    normal = np.cross(r, v)
    normal = normal / np.linalg.norm(normal)
    return radial, np.cross(normal, radial), normal


def in_shadow(r, sun_direction=FIXED_SUN, R_e=R_EARTH):
    """Cylindrical-shadow test: behind the Earth and within its radius.

    No penumbra and no oblateness, matching the averaged availability model
    the plans are built with (`planner.make_w_ecl`).
    """
    sun = np.asarray(sun_direction, dtype=float)
    sun = sun / np.linalg.norm(sun)
    along = float(np.asarray(r, dtype=float) @ sun)
    return along < 0.0 and np.linalg.norm(r - along * sun) < R_e


def edelbaum_direction(state, beta, node):
    """ECI thrust direction for out-of-plane yaw `beta` about plane `node`.

    Edelbaum steering yaws out of plane by beta and reverses the normal
    component each half revolution, so inclination change accumulates instead
    of cancelling over a revolution. The reversal is taken on the *planned*
    node, which stays defined at zero inclination where the instantaneous
    ascending node does not.
    """
    radial, tangent, normal = rtn_frame(state[:3], state[3:6])
    node_axis = np.array([np.cos(node), np.sin(node), 0.0])
    return np.cos(beta) * tangent + np.sin(beta) * np.sign(radial @ node_axis) * normal


def circularization_weight(state, direction, sun_direction):
    """Throttle weight for eccentricity-reducing, perigee-raising thrust.

    A heuristic execution refinement, not part of Apa's algorithms. It
    preserves steering and never increases thrust above the nominal value.
    Activation uses the sufficient condition rp*|sin(beta_sun)| >= R_E: even
    the periapsis-radius circle in the current plane clears the shadow, which
    guarantees illumination of the osculating ellipse, conservatively.
    Rates below are the thrust contributions from Gauss/eccentricity-vector
    dynamics for unit acceleration; gravity and drag are not differentiated.

    Measured on `gps_deployment --satellite 4`, this buys 6% in eccentricity
    (0.117 -> 0.105) and costs 32 degrees of inclination (56.3 -> 22.9 against
    a 55 degree target), so it is not a substitute for closing the loop.
    """
    r, v = state[:3], state[3:6]
    radius = np.linalg.norm(r)
    h = np.cross(r, v)
    eccentricity_vector = ((v @ v - MU_EARTH / radius) * r - (r @ v) * v) / MU_EARTH
    e = np.linalg.norm(eccentricity_vector)
    a = 1 / (2 / radius - v @ v / MU_EARTH)
    sun = np.asarray(sun_direction) / np.linalg.norm(sun_direction)
    clearance = a * (1 - e) * abs(h @ sun) / np.linalg.norm(h) - R_EARTH
    if a <= 0 or e >= 1 or clearance < 0:
        return 1.0  # Keep the original planner command until fully illuminated.
    if e < 1e-4:
        return 1.0
    direction = np.asarray(direction) / np.linalg.norm(direction)
    e_vector_rate = (
        2 * (v @ direction) * r - (r @ direction) * v - (r @ v) * direction
    ) / MU_EARTH
    e_rate = eccentricity_vector @ e_vector_rate / e
    a_rate = 2 * a * a / MU_EARTH * (v @ direction)
    perigee_rate = (1 - e) * a_rate - a * e_rate
    weight = np.clip(-e_rate * np.linalg.norm(v) / 2, 0, 1) if perigee_rate > 0 else 0.0
    # Fade out near circularity instead of switching abruptly at the tolerance.
    strength = np.clip((e - 1e-4) / 1e-3, 0, 1) * np.clip(clearance / 100.0, 0, 1)
    return float(1 - strength + strength * weight)


def edelbaum_open_loop(
    profile,
    *,
    eclipses=True,
    sun_direction=None,
    duration=None,
    circularize=False,
    impulse_limited=False,
):
    """Replay an Algorithm 1 beta profile open loop.

    profile : the dictionary `planner.algorithm_1(..., return_details=True)`
        returns, carrying t, beta, Omega and m arrays.
    eclipses : zero the throttle in shadow. The plan was timed with an
        orbit-averaged availability factor, so the arc it expected to fly is
        longer than the arc it gets; nothing here compensates.
    sun_direction : callable t -> ECI Sun vector, or None for a fixed +x Sun.
    duration : thrust cutoff epoch, defaulting to the profile's own end.
    circularize : weight the throttle by `circularization_weight`.
    impulse_limited : track progress through the profile by consumed
        propellant rather than by clock, and stop at the profile's final mass.
        Keeps coast and low-throttle periods from skipping steering.
    """
    sun = (lambda t: FIXED_SUN) if sun_direction is None else sun_direction
    end = profile["t"][-1] if duration is None else duration

    def command(t, state):
        # Only the tangent is needed here; it is the fallback direction when
        # the throttle is zero, where direction is unused but must be finite.
        _, tangent, _ = rtn_frame(state[:3], state[3:6])
        finished = (
            state[6] <= profile["m"][-1] if impulse_limited else t >= end
        )
        if finished or (eclipses and in_shadow(state[:3], sun(t))):
            return 0.0, tangent
        progress = (
            np.interp(state[6], profile["m"][::-1], profile["t"][::-1])
            if impulse_limited
            else t
        )
        beta = np.interp(progress, profile["t"], profile["beta"])
        node = np.interp(progress, profile["t"], profile["Omega"])
        direction = edelbaum_direction(state, beta, node)
        weight = (
            circularization_weight(state, direction, sun(t)) if circularize else 1.0
        )
        return weight, direction

    return command
