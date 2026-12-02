"""User-facing API: Satellite, walker(), Simulator."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from astro import coe_to_cart
from constants import (
    MASS_INDEX,
    MU_EARTH,
    N_STATES,
    POSITION_SLICE,
    R_EARTH,
    VELOCITY_SLICE,
)
from dynamics import accelerations
from scipy.integrate import solve_ivp


@dataclass
class Thruster:
    max_thrust: float
    isp: float
    min_thrust: float = 0.0

    def __post_init__(self):
        if not (
            0 <= self.min_thrust <= self.max_thrust < np.inf
            and 0 < self.max_thrust
            and 0 < self.isp < np.inf
        ):
            raise ValueError(
                "Require 0 <= min_thrust <= max_thrust, max_thrust > 0, isp > 0."
            )

    def force(self, throttle):
        """Thrust [N] for a throttle in 0-1, below min_thrust the thruster is off.

        A thruster with a minimum operating point cannot be commanded under it;
        the honest model is a deadband, not a silent extrapolation toward zero.
        min_thrust defaults to 0, which makes this a plain linear throttle.
        """
        throttle = np.clip(throttle, 0, 1)
        force = throttle * self.max_thrust
        return force if force >= self.min_thrust else 0.0


@dataclass
class Satellite:
    """ECI state (km, km/s) plus ballistic properties for a single spacecraft.

    `maneuvers` holds impulsive burns (see maneuver.Burn); propagation splits
    at their epochs and applies them instantaneously. They are independent of
    `thrust_command`, which models finite thrust, though a satellite may carry
    both. Impulsive burns use each burn's isp, falling back to the thruster's.
    """

    r: np.ndarray
    v: np.ndarray
    mass: float
    area: float
    cd: float = 2.2
    name: str = ""
    thruster: Thruster = None
    dry_mass: float = None
    thrust_command: object = None
    maneuvers: list = None

    def __post_init__(self):
        self.r = np.asarray(self.r, dtype=float)
        self.v = np.asarray(self.v, dtype=float)
        # Finite thrust needs all three of command, thruster and dry mass. Any
        # one missing otherwise fails inside the integrator's right-hand side,
        # where the traceback says nothing about which satellite is at fault.
        if self.thrust_command is not None:
            missing = [
                name
                for name, value in (
                    ("thruster", self.thruster),
                    ("dry_mass", self.dry_mass),
                )
                if value is None
            ]
            if missing:
                raise ValueError(
                    f"{self.name or 'satellite'} has a thrust_command but no "
                    f"{' and no '.join(missing)}; finite thrust needs a "
                    "thruster to size it and a dry_mass to stop it."
                )

    @classmethod
    def from_elements(
        cls,
        elements,
        mass,
        area,
        cd=2.2,
        name="",
        *,
        thruster=None,
        dry_mass=None,
        thrust_command=None,
        maneuvers=None,
    ):
        """Build from classical elements (a, e, inc, raan, arg_peri, M). Angles in rad."""
        r, v = coe_to_cart(elements, MU_EARTH)
        return cls(
            r, v, mass, area, cd, name, thruster, dry_mass, thrust_command, maneuvers
        )


def walker(T, P, F, a, e, inc_deg, mass, area, cd=2.2, arg_peri=0.0, raan0=0.0):
    """Walker T/P/F constellation builder.

    T : total number of satellites (must be divisible by P)
    P : number of equally-spaced orbital planes
    F : phase offset parameter (integer, 0 <= F < P)
    a : semi-major axis [km]
    e : eccentricity
    inc_deg : inclination [deg]
    mass, area, cd : per-satellite ballistic properties (applied uniformly)
    arg_peri : argument of periapsis [rad] (default 0; irrelevant for circular)
    raan0 : RAAN offset for plane 0 [rad]

    Returns list[Satellite] of length T, ordered plane-major then satellite-in-plane.
    """
    if P < 1 or T < 1:
        raise ValueError(f"Require T >= 1 and P >= 1; got T={T}, P={P}.")
    if T % P:
        raise ValueError(f"T={T} must be divisible by P={P}.")
    if F != int(F) or not 0 <= F < P:
        raise ValueError(
            f"Walker phasing F must be an integer in [0, P); got F={F}, P={P}."
        )
    F = int(F)
    S = T // P
    inc = np.deg2rad(inc_deg)
    sats = []
    for p in range(P):
        raan = raan0 + 2.0 * np.pi * p / P
        for s in range(S):
            M = 2.0 * np.pi * (s / S + p * F / T)
            sats.append(
                Satellite.from_elements(
                    elements=(a, e, inc, raan, arg_peri, M),
                    mass=mass,
                    area=area,
                    cd=cd,
                    name=f"w{p}_{s}",
                )
            )
    return sats


class Simulator:
    """Propagate a list of satellites forward in time under central-body + perturbations.

    All N satellites are integrated in a single solve_ivp call for efficiency.
    """

    def __init__(
        self,
        satellites,
        perturbations=("J2", "drag"),
        earth_rotation=True,
        rtol=1e-12,
        atol=1e-12,
        method="DOP853",
    ):
        self.satellites = list(satellites)
        self.perturbations = set(perturbations)
        self.earth_rotation = earth_rotation
        self.rtol = rtol
        self.atol = atol
        self.method = method

    def _apply_burns(self, state, time):
        """Apply every burn scheduled at `time` to the (N, N_STATES) state in place."""
        from maneuver import apply_burn

        for i, sat in enumerate(self.satellites):
            for burn in sat.maneuvers or []:
                if burn.time != time:
                    continue
                isp = (
                    burn.isp
                    if burn.isp is not None
                    else getattr(sat.thruster, "isp", None)
                )
                if isp is None:
                    raise ValueError(
                        f"{sat.name or f'satellite {i}'} has an impulsive burn with no "
                        "isp and no thruster to inherit one from."
                    )
                velocity, mass = apply_burn(
                    state[i, POSITION_SLICE],
                    state[i, VELOCITY_SLICE],
                    state[i, MASS_INDEX],
                    burn,
                    isp,
                )
                floor = sat.dry_mass or 0.0
                if mass < floor:
                    raise ValueError(
                        f"{sat.name or f'satellite {i}'} burn '{burn.label}' at "
                        f"t={time:.1f}s needs {state[i, MASS_INDEX] - mass:.2f} kg but "
                        f"only {state[i, MASS_INDEX] - floor:.2f} kg of propellant remains."
                    )
                state[i, VELOCITY_SLICE] = velocity
                state[i, MASS_INDEX] = mass

    def propagate(
        self,
        t_span,
        t_eval=None,
        max_step=np.inf,
        *,
        min_altitude=None,
        target_masses=None,
    ):
        """Integrate from t_span[0] to t_span[1].
        max_step limits adaptive steps [s]
        min_altitude optionally stops all satellites when any descends through
        that altitude [km]. The exact stopping state is included in the output.
        target_masses optionally stops when every satellite has reached its
        propellant-budget final mass [kg], within 1e-6 kg. Individual thrust
        callbacks must stop their own thrust once their budget is spent.

        Satellites carrying `maneuvers` split the integration at each burn
        epoch; burns are applied instantaneously between legs. With `t_eval`
        given, output samples at a burn epoch hold the pre-burn state, so the
        velocity discontinuity appears between that sample and the next; with
        `t_eval=None` the solver chooses its own samples and the one at a seam
        is post-burn.

        Burns outside [t_span[0], t_span[1]) are not applied -- a burn in the
        past is normal when propagating a later segment of a plan, but a burn
        at exactly t_span[1] could never affect the output and is almost
        always a horizon written as `(0, burns[-1].time)`, so it raises rather
        than disappearing.

        Returns
        -------
        times : ndarray (M,)
        states : ndarray (N, N_STATES, M)
            ECI position [km], velocity [km/s], and mass [kg].
        """
        t_start, t_end = float(t_span[0]), float(t_span[1])
        stranded = {
            f"{sat.name or f'satellite {i}'}: '{burn.label or 'unlabelled'}'"
            for i, sat in enumerate(self.satellites)
            for burn in sat.maneuvers or []
            if burn.time == t_end
        }
        if stranded:
            raise ValueError(
                f"Burn(s) scheduled at exactly the propagation end t={t_end:g} s "
                f"could never be applied: {', '.join(sorted(stranded))}. Extend "
                "t_span past the last burn."
            )
        burn_times = sorted(
            {
                float(burn.time)
                for sat in self.satellites
                for burn in sat.maneuvers or []
                if t_start <= burn.time < t_end
            }
        )
        if burn_times:
            return self._propagate_with_burns(
                (t_start, t_end),
                burn_times,
                t_eval,
                max_step,
                min_altitude=min_altitude,
                target_masses=target_masses,
            )
        times, states, _ = self._propagate_leg(
            (t_start, t_end),
            None,
            t_eval,
            max_step,
            min_altitude=min_altitude,
            target_masses=target_masses,
        )
        return times, states

    def _propagate_with_burns(
        self,
        t_span,
        burn_times,
        t_eval,
        max_step,
        *,
        min_altitude=None,
        target_masses=None,
    ):
        """Integrate leg by leg between burn epochs, applying burns at the seams."""
        boundaries = [t_span[0], *(t for t in burn_times if t > t_span[0]), t_span[1]]
        t_eval = None if t_eval is None else np.asarray(t_eval, dtype=float)
        state = self._initial_state()
        all_times, all_states = [], []
        for leg, (start, stop) in enumerate(pairwise(boundaries)):
            self._apply_burns(state, start)
            final_leg = leg == len(boundaries) - 2
            if t_eval is None:
                leg_eval = None
                wanted_stop = final_leg
            else:
                # Keep samples unique across seams: a burn epoch belongs to the
                # leg ending there, holding the pre-burn state, so every leg
                # after the first takes the half-open interval (start, stop].
                inside = (t_eval >= start if leg == 0 else t_eval > start) & (
                    t_eval <= stop
                )
                requested = t_eval[inside]
                wanted_stop = bool(requested.size) and requested[-1] == stop
                # Always land on `stop` so the next leg starts from an exact state.
                leg_eval = np.unique(np.append(requested, stop))
            times, states, stopped = self._propagate_leg(
                (start, stop),
                state,
                leg_eval,
                max_step,
                min_altitude=min_altitude,
                target_masses=target_masses,
            )
            state = states[:, :, -1].copy()
            if not stopped and not wanted_stop:
                # Drop the handoff sample; it opens the next leg instead.
                times, states = times[:-1], states[:, :, :-1]
            if times.size:
                all_times.append(times)
                all_states.append(states)
            if stopped:  # A terminal event fired; later burns never happen.
                break
        if not all_times:
            # Every leg was dropped as a handoff sample, so there is nothing to
            # concatenate. Possible when t_eval asks for no point in t_span.
            N = len(self.satellites)
            return np.empty(0), np.empty((N, N_STATES, 0))
        return np.concatenate(all_times), np.concatenate(all_states, axis=2)

    def _initial_state(self):
        """Pack the satellites' initial conditions into an (N, N_STATES) array."""
        N = len(self.satellites)
        initial_state = np.zeros((N, N_STATES))
        for i, sat in enumerate(self.satellites):
            if not np.isfinite(sat.mass) or sat.mass <= 0:
                raise ValueError("Satellite mass must be finite and positive.")
            initial_state[i, POSITION_SLICE] = sat.r
            initial_state[i, VELOCITY_SLICE] = sat.v
            initial_state[i, MASS_INDEX] = sat.mass
        return initial_state

    def _propagate_leg(
        self,
        t_span,
        initial_state=None,
        t_eval=None,
        max_step=np.inf,
        *,
        min_altitude=None,
        target_masses=None,
    ):
        """Integrate one burn-free leg. initial_state None starts from the satellites."""
        N = len(self.satellites)
        if initial_state is None:
            initial_state = self._initial_state()
        cda = np.empty(N)
        for i, sat in enumerate(self.satellites):
            cda[i] = sat.cd * sat.area

        use_j2 = "J2" in self.perturbations
        use_drag = "drag" in self.perturbations

        events = []
        if min_altitude is not None:

            def altitude_stop(t, flat_state, *args):
                positions = flat_state.reshape(N, N_STATES)[:, POSITION_SLICE]
                return (
                    np.min(np.linalg.norm(positions, axis=1)) - R_EARTH - min_altitude
                )

            altitude_stop.terminal = True
            altitude_stop.direction = -1
            events.append(altitude_stop)
        if target_masses is not None:
            target_masses = np.asarray(target_masses)

            def impulse_stop(t, flat_state, *args):
                masses = flat_state.reshape(N, N_STATES)[:, MASS_INDEX]
                return np.max(masses - target_masses) - 1e-6

            impulse_stop.terminal = True
            impulse_stop.direction = -1
            events.append(impulse_stop)

        sol = solve_ivp(
            accelerations,
            t_span,
            initial_state.ravel(),
            t_eval=t_eval,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
            max_step=max_step,
            events=events or None,
            args=(cda, use_j2, use_drag, self.earth_rotation, self.satellites),
        )
        if not sol.success:
            raise RuntimeError(f"Propagation failed: {sol.message}")

        times, values = sol.t, sol.y
        stopped = False
        for event_times, event_states in zip(sol.t_events or [], sol.y_events or []):
            if not len(event_times):
                continue
            stopped = True
            stop_time = event_times[0]
            if len(times) == 0:
                values = np.empty((N * N_STATES, 0))
            if len(times) == 0 or times[-1] != stop_time:
                times = np.append(times, stop_time)
                values = np.column_stack([values, event_states[0]])
        states = values.reshape(N, N_STATES, -1)

        # Clamp numerical undershoot at fuel cutoff.
        for i, sat in enumerate(self.satellites):
            if sat.thrust_command is not None:
                states[i, MASS_INDEX] = np.maximum(states[i, MASS_INDEX], sat.dry_mass)
        return times, states, stopped
