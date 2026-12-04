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
from astro import cart_to_coe
from constants import MU_EARTH
from sun import in_earth_shadow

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


def edelbaum_direction(state, beta, node, turn=1.0):
    """ECI thrust direction for out-of-plane yaw `beta` about plane `node`.

    Edelbaum steering yaws out of plane by beta and reverses the normal
    component each half revolution, so inclination change accumulates instead
    of cancelling over a revolution. The reversal is taken on the *planned*
    node, which stays defined at zero inclination where the instantaneous
    ascending node does not.

    turn : +1 to raise inclination, -1 to lower it. Algorithm 1's beta is a
        magnitude -- it applies the sign of the change to i, not to beta --
        and di/dt goes as cos(u) * a_N while sign(r . node) is sign(cos u),
        so without this factor the law can only ever raise inclination. A
        transfer to GEO, which lowers it, then rotates the plane the wrong way.
    """
    radial, tangent, normal = rtn_frame(state[:3], state[3:6])
    node_axis = np.array([np.cos(node), np.sin(node), 0.0])
    return (np.cos(beta) * tangent
            + turn * np.sin(beta) * np.sign(radial @ node_axis) * normal)


def edelbaum_open_loop(
    profile,
    *,
    eclipses=True,
    sun_direction=None,
    duration=None,
    impulse_limited=False,
):
    """Replay an Algorithm 1 beta profile open loop.

    profile : the dictionary `lowthrust.planner.algorithm_1(..., return_details=True)`
        returns, carrying t, beta, Omega and m arrays.
    eclipses : zero the throttle in shadow. The plan was timed with an
        orbit-averaged availability factor, so the arc it expected to fly is
        longer than the arc it gets; nothing here compensates.
    sun_direction : callable t -> ECI Sun vector, or None for a fixed +x Sun.
    duration : thrust cutoff epoch, defaulting to the profile's own end.
    impulse_limited : track progress through the profile by consumed
        propellant rather than by clock, and stop at the profile's final mass.
        Keeps coast and low-throttle periods from skipping steering.
    """
    sun = (lambda t: FIXED_SUN) if sun_direction is None else sun_direction
    end = profile["t"][-1] if duration is None else duration
    # Raise or lower the plane as the plan does; see edelbaum_direction.
    # A profile with no inclination history keeps the old behaviour (raise).
    inc = profile.get("i")
    turn = -1.0 if inc is not None and inc[-1] < inc[0] else 1.0

    def command(t, state):
        # Only the tangent is needed here; it is the fallback direction when
        # the throttle is zero, where direction is unused but must be finite.
        _, tangent, _ = rtn_frame(state[:3], state[3:6])
        finished = (
            state[6] <= profile["m"][-1] if impulse_limited else t >= end
        )
        if finished or (eclipses and in_earth_shadow(state[:3], sun(t))):
            return 0.0, tangent
        progress = (
            np.interp(state[6], profile["m"][::-1], profile["t"][::-1])
            if impulse_limited
            else t
        )
        beta = np.interp(progress, profile["t"], profile["beta"])
        node = np.interp(progress, profile["t"], profile["Omega"])
        return 1.0, edelbaum_direction(state, beta, node, turn)

    return command


# ---------------------------------------------------------------------------
# Feedback steering
# ---------------------------------------------------------------------------
#
# Two laws, both closing on the target elements instead of replaying a plan.
#
# `ruggiero_feedback` blends the per-element optimal thrust directions of
# Ruggiero et al., IEPC-2011-102, Table 1, weighting each by how long that
# element would take to fix at its best achievable rate. Weighting by the
# relative error instead is tempting and does not work: the target
# eccentricity is zero, so error/target is undefined for the one element the
# controller exists to hold.
#
# RAAN is deliberately not controlled. An equinoctial Q-law closing on the
# node was tried and removed: the node is cheaper to buy with launch timing,
# since rotating the injection longitude rotates the whole transfer, and
# spending thrust on it costs semimajor axis and inclination that nothing
# else can supply.


def _max_rates(a, e, inc, p, accel, mu=MU_EARTH):
    """Largest achievable |d/dt| for a, e and i at this state [per second].

    From the Gauss equations maximised over thrust direction and true
    anomaly; these are the denominators of Ruggiero's efficiency ratio
    (Table 4) and the `oe_xx` of the Q-law.
    """
    n = np.sqrt(mu / a**3)
    h = np.sqrt(mu * p)
    return {
        "a": 2.0 * accel / n * np.sqrt((1.0 + e) / max(1.0 - e, 1e-12)),
        "e": 2.0 * accel * np.sqrt(p / mu),
        "i": accel * a * (1.0 + e) / h,
    }


def _element_directions(e, nu, E, theta, switch_softness=0.0):
    """Unit thrust directions maximising each element's rate, in RCN.

    Ruggiero Table 1: `a` and `e` are purely in-plane, `i` purely
    out-of-plane, so the three compete for the same thrust vector rather
    than composing freely.

    The inclination direction is sgn(cos theta), a hard reversal twice per
    revolution. That is right physically and expensive numerically: the
    right-hand side jumps, the integrator rejects steps around the switch
    and collapses its step size. `switch_softness` > 0 replaces the sign
    with tanh(cos theta / softness), which is within a rounding error of
    the sign except in a narrow band about the switch -- and in that band
    normal thrust barely moves inclination anyway, so almost nothing is
    given up. This is Ruggiero's own efficiency argument applied to the
    switch rather than to the orbit arc.
    """
    alpha_a = np.arctan2(e * np.sin(nu), 1.0 + e * np.cos(nu))
    alpha_e = np.arctan2(np.sin(nu), np.cos(nu) + np.cos(E))
    # The reversal is taken on the orbit's own node, where normal thrust is
    # most effective for inclination. Offsetting it does rotate the RAAN the
    # transfer arrives on, but costs inclination authority -- 60 degrees of
    # offset dropped the achieved inclination from 54.94 to 33.88. RAAN is
    # bought with a separate phasing maneuver instead; see lowthrust/phasing.py.
    swing = np.cos(theta)
    if switch_softness > 0.0:
        normal_sign = float(np.tanh(swing / switch_softness))
    else:
        normal_sign = float(np.sign(swing) or 1.0)
    return {
        # (radial, circumferential, normal)
        "a": np.array([np.sin(alpha_a), np.cos(alpha_a), 0.0]),
        "e": np.array([np.sin(alpha_e), np.cos(alpha_e), 0.0]),
        "i": np.array([0.0, 0.0, normal_sign]),
    }


def ruggiero_feedback(
    a_target,
    inc_target,
    e_target=0.0,
    *,
    eccentricity_limit=0.05,
    eccentricity_gain=20.0,
    tolerances=(10.0, 1e-3, 1e-3),
    thrust=1.0,
    taper=3600.0,
    switch_softness=0.0,
    eclipses=True,
    sun_direction=None,
    mu=MU_EARTH,
):
    """Blend Ruggiero's per-element optimal directions by time-to-go.

    tolerances : (a [km], e, inclination [rad]) deadband. Inside it the
        thruster coasts.
    thrust : thruster force [N], used only to turn the blend into real
        seconds of time-to-go so `taper` means what it says. It does not
        scale the commanded direction.
    taper : the blend vector has units of seconds -- it is a sum of
        per-element times-to-go -- so its magnitude measures how far the
        orbit still has to travel. Below `taper` seconds of remaining work
        the throttle ramps down linearly to zero. Without this the law
        commands FULL thrust right up to the deadband edge, normalising a
        blend vector that has shrunk to rounding noise: the direction then
        flails, the right-hand side stops being smooth, and the integrator
        collapses its step size. Measured: the 50-to-60 day segment of a
        GPS transfer went from 7 seconds to over 16 minutes without it.
    eccentricity_limit, eccentricity_gain : the e weight is multiplied by
        1 + gain * (e/limit)^2, so eccentricity is ignored while it is
        harmless and dominates once it approaches the limit. This is the
        penalty idea of the Q-law applied to the simpler law.
    """
    sun = (lambda t: FIXED_SUN) if sun_direction is None else sun_direction

    def command(t, state):
        r, v = state[:3], state[3:6]
        radial, tangent, normal = rtn_frame(r, v)
        if eclipses and in_earth_shadow(r, sun(t)):
            return 0.0, tangent
        a, e, inc, _, arg_peri, mean = cart_to_coe(r, v, mu)
        accel = thrust / max(state[6], 1e-9) / 1000.0  # km/s^2
        p = a * (1.0 - e * e)
        nu = _true_anomaly(e, mean)
        E = _eccentric_anomaly(e, nu)
        theta = arg_peri + nu
        rates = _max_rates(a, e, inc, p, accel, mu)
        errors = {"a": a_target - a, "e": e_target - e, "i": inc_target - inc}
        directions = _element_directions(e, nu, E, theta, switch_softness)

        gain = {"a": 1.0, "i": 1.0}
        gain["e"] = 1.0 + eccentricity_gain * (e / eccentricity_limit) ** 2

        if (
            abs(errors["a"]) <= tolerances[0]
            and abs(errors["e"]) <= tolerances[1]
            and abs(errors["i"]) <= tolerances[2]
        ):
            return 0.0, tangent  # converged: hold, do not chatter

        blend = np.zeros(3)
        for key, err in errors.items():
            weight = gain[key] * err / rates[key]
            blend += weight * directions[key]
        if not np.any(blend):
            return 0.0, tangent
        magnitude = float(np.linalg.norm(blend))
        unit = blend / magnitude
        direction = unit[0] * radial + unit[1] * tangent + unit[2] * normal
        return float(np.clip(magnitude / taper, 0.0, 1.0)), direction

    return command


def _true_anomaly(e, mean_anomaly):
    """True anomaly from mean anomaly [rad]; mean anomaly is the argument of
    latitude for a circular orbit, where true anomaly is the same angle."""
    from astro import solve_kepler

    if e < 1e-12:
        return float(mean_anomaly)
    E = solve_kepler(float(mean_anomaly), float(e))
    return float(
        2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E),
                         np.sqrt(1.0 - e) * np.cos(0.5 * E))
    )


def _eccentric_anomaly(e, nu):
    """Eccentric anomaly from true anomaly [rad]."""
    return float(
        2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu),
                         np.sqrt(1.0 + e) * np.cos(0.5 * nu))
    )


# ---------------------------------------------------------------------------
# Execution noise
# ---------------------------------------------------------------------------


def with_thrust_noise(
    command,
    seed,
    *,
    magnitude_sigma=0.02,
    pointing_sigma=np.pi / 180.0,  # 1 degree
    hold=300.0,
):
    """Corrupt the thrust a steering law actually delivers.

    Wraps any `(t, state) -> (throttle, direction)` command. The law still
    sees the true state and still computes its intended thrust; what the
    spacecraft receives is that thrust with an execution error on top, so an
    open-loop law passes the error straight through and a feedback law sees
    it come back as a state error.

    magnitude_sigma : 1-sigma fractional throttle error. The thruster clips
        at full throttle, so while a law is commanding 100% the high side is
        lost and the noise also reads as a small mean thrust deficit.
    pointing_sigma : 1-sigma per-axis pointing error [rad], applied in the
        plane perpendicular to the commanded direction, so the total
        off-pointing angle is Rayleigh distributed.
    hold : each draw is held for this many seconds. White noise in a
        right-hand side breaks the adaptive integrator -- it evaluates the
        same step several times and rejects steps, and would get a different
        answer each time -- so the error is a zero-order hold keyed on
        floor(t / hold), deterministic for a given seed. It also matches an
        attitude loop that settles on a time scale of minutes.
    """
    last = {"key": None}

    def draw(t):
        key = int(t // hold)
        if key != last["key"]:
            rng = np.random.default_rng([seed, key])
            last["key"] = key
            last["scale"] = 1.0 + magnitude_sigma * rng.standard_normal()
            last["tilt"] = pointing_sigma * rng.standard_normal(3)
        return last["scale"], last["tilt"]

    def noisy(t, state):
        throttle, direction = command(t, state)
        if throttle <= 0.0:
            return throttle, direction
        scale, tilt = draw(t)
        unit = np.asarray(direction, dtype=float)
        unit = unit / np.linalg.norm(unit)
        # Keep only the component perpendicular to the command: the
        # magnitude error is the throttle's job, not the pointing's.
        tilt = tilt - (tilt @ unit) * unit
        return max(throttle * scale, 0.0), unit + tilt

    return noisy
