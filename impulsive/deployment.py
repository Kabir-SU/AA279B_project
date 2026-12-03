"""Optimal impulsive deployment from a shared parking orbit into a Walker shell.

The geometry this module exploits is specific to an equatorial parking orbit.
A burn on the equator places the line of nodes through the burn point, so the
RAAN of the resulting orbit equals the inertial longitude at which the
departure burn occurs. RAAN therefore costs no propellant at all: it is bought
with waiting time, and the wait never exceeds one parking revolution.

The slot phase is not free in the same way. An apsis-to-apsis transfer arrives
a whole number of half revolutions after departure, so the arrival argument of
latitude is pinned to 0 or pi relative to the node. Matching RAAN and slot
phase at the same epoch is then two conditions on one unknown departure time,
and they close only at a beat between the parking-orbit repeat and the target
slot period. Waiting for that beat is free but slow; a small phasing maneuver
at the target removes the residual quickly. Trading the two is the deployment
optimization, and plan_slot() searches both together.

All rates are first-order secular J2, consistent with astro.secular_rates().
Plans are approximations to be validated by Cartesian propagation; drag on the
parking orbit in particular is neglected here and is not negligible at 300 km.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from astro import (
    cart_to_coe,
    latitude_rate,
    secular_rates,
    wrap_to_pi,
)
from burns import Burn, propellant_for, target_axis
from constants import MU_EARTH, R_EARTH
from scipy.optimize import brentq, linear_sum_assignment
from transfers import Transfer, transfer_burns

# Floor on the free apsis of a phasing orbit [km]. A large phase correction in
# few revolutions needs a large period change, and the apsis opposite the
# target circle drops fast: 180 degrees in one revolution at GPS altitude asks
# for a 7610 x 20200 km ellipse. Such a plan is not expensive, it is unflyable,
# and it has to be rejected rather than priced.
MIN_PHASING_RADIUS = R_EARTH + 200.0


class PhasingInfeasible(ValueError):
    """A phasing maneuver whose drift orbit cannot be flown as sized."""


@dataclass
class Slot:
    """One Walker slot: plane node and argument of latitude at epoch zero."""

    plane: int
    index: int
    node: float
    latitude: float

    @property
    def name(self) -> str:
        return f"w{self.plane}_{self.index}"


def walker_slots(
    total: int, planes: int, phasing: int, node0: float = 0.0
) -> list[Slot]:
    """Walker T/P/F slots, matching sim.walker()'s ordering and phase convention."""
    if total % planes:
        raise ValueError(f"T={total} must be divisible by P={planes}")
    per_plane = total // planes
    return [
        Slot(
            plane=p,
            index=s,
            node=node0 + 2.0 * np.pi * p / planes,
            latitude=2.0 * np.pi * (s / per_plane + p * phasing / total),
        )
        for p in range(planes)
        for s in range(per_plane)
    ]


def phasing_semimajor_axis(a_target: float, inc: float, drift_rate: float) -> float:
    """Semimajor axis whose secular latitude rate exceeds the target's by drift_rate.

    Solved numerically rather than from the Keplerian period alone so the J2
    contribution to the along-track rate is consistent with the target's. Takes
    no gravitational parameter: astro.latitude_rate is Earth-specific, so one
    passed here would be silently ignored.
    """
    target_rate = latitude_rate(a_target, inc)

    def residual(a: float) -> float:
        return latitude_rate(a, inc) - target_rate - drift_rate

    # Latitude rate falls monotonically with a, so bracket on the needed side.
    low, high = 0.5 * a_target, 2.0 * a_target
    if residual(low) * residual(high) > 0:
        raise ValueError("Requested phasing drift rate is out of bracket.")
    return float(brentq(residual, low, high, xtol=1e-9, rtol=1e-14))


@dataclass
class Phasing:
    """A two-burn phasing maneuver flown on the target circle.

    The spacecraft drops into (or lifts onto) an orbit whose period differs
    from the target's, coasts `revolutions`, and circularizes back. Both burns
    are tangential and equal in magnitude.

    semimajor_axis is the mean axis the drift rate is sized from;
    commanded_axis is the osculating axis a burn must actually produce.
    """

    delta_u: float
    revolutions: int
    semimajor_axis: float
    commanded_axis: float
    dv: float
    duration: float

    @property
    def total_dv(self) -> float:
        return 2.0 * self.dv


def plan_phasing(
    delta_u: float,
    revolutions: int,
    a_target: float,
    inc: float,
    mu: float = MU_EARTH,
    axis_offset: float = 0.0,
    min_radius: float = MIN_PHASING_RADIUS,
) -> Phasing:
    """Phasing maneuver advancing the spacecraft by delta_u over `revolutions`.

    delta_u is how far the spacecraft must gain on its slot [rad]; negative
    means it must fall back. It is wrapped to +-pi, because gaining 270 degrees
    and falling back 90 reach the same slot and the second costs a third as
    much.

    `revolutions` counts revolutions of the *phasing* orbit, not of the target.
    That distinction is the whole maneuver: the closing burn zeroes the radial
    velocity, so it only circularizes cleanly at the apsis the opening burn
    created, and the spacecraft is back at that apsis only after a whole number
    of its own revolutions. Timing the drift off the target's period instead
    ends the maneuver short of that apsis, which leaves eccentricity behind and
    delivers less phase than was asked for -- two thirds of a degree at a 45
    degree correction over ten revolutions, against a 0.05 degree tolerance.

    axis_offset is added to the commanded axis so the resulting mean axis,
    which is what sets the drift rate, is the one the sizing asked for.
    """
    if revolutions < 1:
        raise ValueError("Phasing needs at least one revolution.")
    delta_u = float(wrap_to_pi(delta_u))
    rate = latitude_rate(a_target, inc)
    # The spacecraft turns through `revolutions` whole revolutions while the
    # slot turns through that less delta_u, which is what gaining delta_u on
    # the slot means. The slot's rate is known, so the drift duration follows,
    # and the phasing orbit is then sized to cover its own turn in that time.
    span = revolutions * 2.0 * np.pi
    duration = (span - delta_u) / rate
    a_phase = phasing_semimajor_axis(a_target, inc, delta_u / duration)
    # The burn makes the target radius one apsis; the other follows from the
    # axis, and is what a large correction in few revolutions drives into the
    # ground.
    opposite = 2.0 * a_phase - a_target
    if opposite < min_radius:
        raise PhasingInfeasible(
            f"Phasing {np.rad2deg(delta_u):+.2f} deg over {revolutions} "
            f"revolution(s) needs a {min(a_target, opposite):.0f} x "
            f"{max(a_target, opposite):.0f} km drift orbit, whose free apsis is "
            f"{opposite - R_EARTH:+.0f} km altitude. Allow more revolutions."
        )
    commanded = a_phase + axis_offset
    speed_target = np.sqrt(mu / a_target)
    speed_phase = np.sqrt(mu * (2.0 / a_target - 1.0 / commanded))
    return Phasing(
        delta_u=float(delta_u),
        revolutions=int(revolutions),
        semimajor_axis=a_phase,
        commanded_axis=float(commanded),
        dv=float(abs(speed_phase - speed_target)),
        duration=float(duration),
    )


@dataclass
class SlotPlan:
    """A complete impulsive plan taking one spacecraft to one Walker slot."""

    slot: Slot
    departure: float
    transfer: Transfer
    arrival: float
    parking_revolutions: int
    phasing: Phasing | None
    slot_error: float
    burns: list[Burn] = field(default_factory=list)

    @property
    def total_dv(self) -> float:
        return self.transfer.total_dv + (self.phasing.total_dv if self.phasing else 0.0)

    @property
    def duration(self) -> float:
        """Parking wait, transfer, and any phasing drift, from epoch zero."""
        return self.arrival

    def propellant(self, mass: float, isp: float) -> float:
        return propellant_for(self.total_dv, mass, isp)


def plan_slot(
    slot: Slot,
    parking_longitude: float,
    a_parking: float,
    a_target: float,
    inc_target: float,
    transfer: Transfer,
    *,
    tolerance: float = np.deg2rad(0.05),
    deadline: float | None = None,
    departure: float | None = None,
    phasing_revolutions: int | None = None,
    max_parking_revolutions: int = 20000,
    isp: float | None = None,
    apsis_targets: tuple[float, ...] | None = None,
    latitude_bias: float = 0.0,
    axis_offset: float = 0.0,
    inc_parking: float = 0.0,
    mu: float = MU_EARTH,
) -> SlotPlan:
    """Minimum-delta-v plan reaching `slot` within tolerance by `deadline`.

    The RAAN condition admits a discrete ladder of departure times spaced by
    the parking/target node repeat period, so the search walks that ladder. At
    each rung the slot residual is either already inside tolerance, costing
    nothing, or is removed by a phasing maneuver at the target. Phasing cost
    falls monotonically with the number of drift revolutions, so the cheapest
    option at any rung is always the longest drift the deadline still allows;
    no revolution count has to be supplied.

    With deadline None, phasing is forbidden and the function returns the
    earliest departure whose residual falls inside tolerance on its own. That
    is the pure-waiting baseline, free in propellant and slow, and the natural
    comparison for the phasing-assisted plans.

    Passing `departure` fixes the departure epoch instead of searching for it,
    and prices the phasing that the resulting residual demands. Use it to
    re-cost a plan against a departure recovered from a propagated parking
    ephemeris, which is the only way the RAAN condition stays exact once drag
    has moved the spacecraft away from its secular longitude.
    """
    if inc_parking != 0.0:
        raise ValueError(
            "plan_slot models an equatorial parking orbit only: it buys RAAN "
            "by choosing the departure longitude, which an inclined parking "
            "orbit cannot do. Use impulsive.planner.optimize_drift_orbit for "
            f"inc_parking = {np.rad2deg(inc_parking):.2f} deg."
        )
    node_rate_t, _, _ = secular_rates(a_target, 0.0, inc_target)
    node_rate_p, _, _ = secular_rates(a_parking, 0.0, inc_parking)
    longitude_rate = latitude_rate(a_parking, 0.0) + node_rate_p
    slot_rate = latitude_rate(a_target, inc_target)
    tof = transfer.tof
    # An apsis-to-apsis sequence turns through a half revolution per leg,
    # plus whatever J2 adds to that, as measured by calibrate_transfer().
    arrival_latitude = np.pi * (len(transfer.radii) - 1) + latitude_bias

    repeat = 2.0 * np.pi / (longitude_rate - node_rate_t)
    # Earliest departure satisfying the RAAN condition, then the ladder above it.
    offset = (slot.node + node_rate_t * tof - parking_longitude) / (
        longitude_rate - node_rate_t
    )
    offset -= repeat * np.floor(offset / repeat)

    target_period = 2.0 * np.pi / slot_rate
    if departure is not None:
        ladder = [(round((departure - offset) / repeat), float(departure))]
    else:
        ladder = (
            (revolution, offset + revolution * repeat)
            for revolution in range(max_parking_revolutions)
        )

    best: SlotPlan | None = None
    for revolution, departure_time in ladder:
        arrival = departure_time + tof
        if deadline is not None and arrival > deadline:
            break
        residual = wrap_to_pi(slot.latitude + slot_rate * arrival - arrival_latitude)
        if abs(residual) <= tolerance:
            candidate = SlotPlan(
                slot=slot,
                departure=departure_time,
                transfer=transfer,
                arrival=arrival,
                parking_revolutions=revolution,
                phasing=None,
                slot_error=float(residual),
            )
        else:
            if phasing_revolutions is not None:
                revolutions = phasing_revolutions
            elif deadline is not None:
                revolutions = int((deadline - arrival) // target_period)
            else:
                continue  # Pure waiting: keep climbing until the beat closes.
            if revolutions < 1:
                continue
            try:
                phasing = plan_phasing(
                    residual, revolutions, a_target, inc_target, mu, axis_offset
                )
            except PhasingInfeasible:
                # Too much phase to buy in the revolutions left at this rung.
                # A later rung has less time, not more, so nothing is lost by
                # moving on; the deadline check ends the walk.
                continue
            candidate = SlotPlan(
                slot=slot,
                departure=departure_time,
                transfer=transfer,
                arrival=arrival + phasing.duration,
                parking_revolutions=revolution,
                phasing=phasing,
                slot_error=0.0,
            )
        if best is None or (candidate.total_dv, candidate.arrival) < (
            best.total_dv,
            best.arrival,
        ):
            best = candidate
        if deadline is None:
            break  # The first rung inside tolerance is the earliest one.
    if best is None:
        limit = (
            f"by the {deadline / 86400:.2f} day deadline"
            if deadline is not None
            else f"within {max_parking_revolutions} parking revolutions"
        )
        raise RuntimeError(
            f"{slot.name}: no departure {limit} meets the "
            f"{np.rad2deg(tolerance):.3f} deg slot tolerance. Extend the deadline, "
            "loosen the tolerance, or search longer."
        )
    best.burns = _slot_burns(
        best, a_target, inc_target, isp, apsis_targets, axis_offset, mu
    )
    return best


def _slot_burns(
    plan: SlotPlan,
    a_target: float,
    inc_target: float,
    isp: float | None,
    apsis_targets: tuple[float, ...] | None,
    axis_offset: float,
    mu: float,
) -> list[Burn]:
    """Transfer burns plus the phasing pair, on the plan's absolute timebase."""
    burns = transfer_burns(
        plan.transfer,
        plan.departure,
        mu,
        isp,
        inc_target=inc_target,
        apsis_targets=apsis_targets,
    )
    if plan.phasing is None:
        return burns
    insertion = burns[-1].time
    burns.append(
        Burn(
            insertion,
            target_axis(plan.phasing.commanded_axis, mu),
            "ECI",
            isp,
            "phase-in",
        )
    )
    burns.append(
        Burn(
            insertion + plan.phasing.duration,
            # Restore the mean target axis, not the osculating one, or the
            # satellite leaves phasing already drifting out of its slot.
            target_axis(a_target + axis_offset, mu),
            "ECI",
            isp,
            "phase-out",
        )
    )
    return burns


@dataclass
class Calibration:
    """What a transfer does under J2 and drag, measured by propagating it.

    transfer : the input transfer with its execution fields filled in.
    node_bias : RAAN the propagated transfer gains over the two-body ideal
        [rad]. The transfer ellipse has a low perigee and a small
        inclination, so its own nodal regression is far from negligible even
        over a few hours.
    latitude_bias : argument of latitude likewise gained over the ideal
        half-revolution count [rad].
    axis_offset : osculating minus mean semimajor axis at the arrival orbit
        [km], recovered from the along-track drift the arrival orbit actually
        shows. Along-track drift rate is set by the mean axis, while a burn
        commands the osculating one, and at GPS altitude the two differ by
        under two kilometres -- which is nonetheless enough to leave a
        satellite slowly walking out of its slot, and to make a phasing
        maneuver deliver well under half the drift it was sized for.

    Subtracting these biases from the departure longitude and the expected
    arrival phase makes the plan aim where the spacecraft will actually end
    up rather than where two-body geometry says it should, and adding
    axis_offset to any commanded semimajor axis makes the mean axis, which is
    the one that governs drift, come out right.
    """

    transfer: Transfer
    node_bias: float
    latitude_bias: float
    axis_offset: float


def calibrate_transfer(
    transfer: Transfer,
    r_start: float,
    inc_target: float,
    *,
    mass: float,
    inc_start: float = 0.0,
    area: float,
    cd: float = 2.2,
    isp: float = 320.0,
    perturbations: tuple[str, ...] = ("J2", "drag"),
    iterations: int = 4,
    drift_revolutions: int = 9,
    samples: int = 4000,
    mu: float = MU_EARTH,
) -> Calibration:
    """Shoot the transfer against the perturbed dynamics and return it calibrated.

    A transfer planned from patched two-body geometry does not fly as planned:
    J2 pulls the apogee of a transfer leaving low altitude down by tens of
    kilometres, and the resulting semimajor axis error is the error that
    matters, because it integrates into along-track phase for as long as the
    spacecraft afterwards drifts. This propagates the transfer, measures the
    radius and epoch of each apsis it actually reaches, and corrects the aim
    points and coast times until they land on the plan.

    The correction uses an identity Jacobian, which converges quickly because
    an apsis target moves its own apsis almost one for one. The returned
    transfer has the same delta-v budget as the input; only its execution
    fields change, so planned costs stay comparable across strategies. A final
    pass flies the whole sequence, including the closing burn, to measure the
    node and phase offsets reported alongside it.
    """
    from sim import Satellite, Simulator  # Local: sim imports burns, not this.

    targets = list(transfer.radii[1:])
    durations = list(transfer.durations(mu))
    # Probe departs from the ascending node of a circular orbit at inc_start,
    # so its node is zero and the measured biases are relative to departure.
    position = np.array([r_start, 0.0, 0.0])
    velocity = np.sqrt(mu / r_start) * np.array(
        [0.0, np.cos(inc_start), np.sin(inc_start)]
    )

    for _ in range(iterations):
        trial = replace(
            transfer,
            apsis_targets=tuple(targets),
            leg_durations=tuple(durations),
            tof=float(sum(durations)),
        )
        burns = transfer_burns(trial, 0.0, mu, isp, inc_target=inc_target)
        probe = Satellite(
            position,
            velocity,
            mass=mass,
            area=area,
            cd=cd,
            name="calibration",
            dry_mass=0.0,
            # The closing burn only circularizes; it cannot move an apsis.
            maneuvers=burns[:-1],
        )
        simulator = Simulator(
            [probe], perturbations=perturbations, rtol=1e-10, atol=1e-12
        )
        end = sum(durations) * 1.05
        times, states = simulator.propagate(
            (0.0, end), t_eval=np.linspace(0.0, end, samples)
        )
        radii = np.linalg.norm(states[0, :3, :], axis=0)
        radial_rate = np.einsum("ij,ij->j", states[0, :3, :], states[0, 3:6, :])

        start = 0.0
        for leg in range(len(targets)):
            start += durations[leg]
            # The apsis is where the radial rate changes sign; bracket the
            # crossing that follows this leg's burn and interpolate it.
            window = times > start - 0.5 * durations[leg]
            signs = np.signbit(radial_rate[window])
            crossings = np.flatnonzero(signs[1:] != signs[:-1])
            if crossings.size == 0:
                raise RuntimeError(
                    "Calibration lost the apsis; check the transfer geometry."
                )
            k = int(np.flatnonzero(window)[0] + crossings[0])
            span = radial_rate[k + 1] - radial_rate[k]
            weight = 0.0 if span == 0 else -radial_rate[k] / span
            apsis_time = times[k] + weight * (times[k + 1] - times[k])
            apsis_radius = radii[k] + weight * (radii[k + 1] - radii[k])
            targets[leg] += transfer.radii[leg + 1] - apsis_radius
            durations[leg] += apsis_time - start
            start = apsis_time

    calibrated = replace(
        transfer,
        apsis_targets=tuple(targets),
        leg_durations=tuple(durations),
        tof=float(sum(durations)),
    )

    # Fly the complete sequence once to read off the orientation it delivers.
    probe = Satellite(
        position,
        velocity,
        mass=mass,
        area=area,
        cd=cd,
        name="calibration",
        dry_mass=0.0,
        maneuvers=transfer_burns(calibrated, 0.0, mu, isp, inc_target=inc_target),
    )
    simulator = Simulator([probe], perturbations=perturbations, rtol=1e-10, atol=1e-12)
    # Run past the closing burn so it executes: the plane change lands a
    # fraction of a degree off the line of nodes, because J2 has advanced the
    # argument of latitude during the coast, and that drags the node too.
    arrival = calibrated.tof + 1.0
    # Then keep flying the arrival orbit, so its along-track drift reveals the
    # mean semimajor axis the closing burn actually delivered.
    reference = latitude_rate(transfer.radii[-1], inc_target)
    coast = drift_revolutions * 2.0 * np.pi / reference
    _, states = simulator.propagate(
        (0.0, arrival + coast), t_eval=np.array([0.0, arrival, arrival + coast])
    )
    _, _, _, node, omega, mean = cart_to_coe(states[0, :3, 1], states[0, 3:6, 1], mu)
    _, _, _, _, omega_end, mean_end = cart_to_coe(
        states[0, :3, 2], states[0, 3:6, 2], mu
    )
    drift = wrap_to_pi(omega_end + mean_end - omega - mean - reference * coast)
    measured = reference + drift / coast
    return Calibration(
        transfer=calibrated,
        # The probe departs from longitude zero, so the ideal node is zero.
        node_bias=float(wrap_to_pi(node)),
        latitude_bias=float(
            wrap_to_pi(omega + mean - np.pi * (len(calibrated.radii) - 1))
        ),
        axis_offset=float(
            transfer.radii[-1]
            - brentq(
                lambda a: latitude_rate(a, inc_target) - measured,
                0.9 * transfer.radii[-1],
                1.1 * transfer.radii[-1],
                xtol=1e-9,
                rtol=8.9e-16,
            )
        ),
    )


def required_longitude(
    plan: SlotPlan, a_target: float, inc_target: float, node_bias: float = 0.0
) -> float:
    """Inertial longitude the departure burn must occur at, for this plan's timing.

    Equals the target plane's node at the arrival epoch, because an equatorial
    departure burn puts the line of nodes through the burn point, less
    whatever the transfer's own nodal regression contributes on the way.
    """
    node_rate, _, _ = secular_rates(a_target, 0.0, inc_target)
    arrival = plan.departure + plan.transfer.tof
    return float(plan.slot.node + node_rate * arrival - node_bias)


def plane_crossing(
    times: np.ndarray,
    states: np.ndarray,
    inc_target: float,
    raan_target: float,
    node_rate: float,
    near: float,
) -> float:
    """Epoch nearest `near` at which the spacecraft crosses the target plane.

    A plane change is only possible where the spacecraft already lies in the
    target plane, so this is the inclined-parking generalization of
    longitude_crossing(): instead of hunting an equatorial longitude it finds a
    zero of r . n_target, which happens twice per revolution. The target plane
    itself precesses, so its normal is evaluated at each sample rather than
    fixed.

    `states` is (N_STATES, M) for one spacecraft. Crossings are bracketed on
    the sample grid and interpolated linearly, which is accurate as long as the
    sampling resolves each revolution well.
    """
    times = np.asarray(times, dtype=float)
    nodes = raan_target + node_rate * times
    sin_i, cos_i = np.sin(inc_target), np.cos(inc_target)
    # orbit_normal() sample by sample, built as whole rows instead: this runs
    # over tens of thousands of ephemeris points.
    normals = np.stack(
        [sin_i * np.sin(nodes), -sin_i * np.cos(nodes), np.full(times.size, cos_i)]
    )
    offsets = np.einsum("ij,ij->j", states[:3, : times.size], normals)
    signs = np.signbit(offsets)
    brackets = np.flatnonzero(signs[1:] != signs[:-1])
    if brackets.size == 0:
        raise ValueError("The ephemeris never crosses the target plane.")
    span = offsets[brackets + 1] - offsets[brackets]
    weight = np.where(span == 0.0, 0.0, -offsets[brackets] / span)
    crossings = times[brackets] + weight * (times[brackets + 1] - times[brackets])
    return float(crossings[np.argmin(np.abs(crossings - near))])


def longitude_crossing(
    times: np.ndarray, longitudes: np.ndarray, target: float, near: float
) -> float:
    """Epoch nearest `near` at which an unwrapped longitude history passes `target`.

    `longitudes` must be unwrapped and monotonic, as a parking-orbit ephemeris
    is. Linear interpolation between samples is enough because the sampling
    resolves each revolution many times over.
    """
    times = np.asarray(times, dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)
    if longitudes[-1] < longitudes[0]:
        times, longitudes = times[::-1], longitudes[::-1]
    turns = np.arange(
        np.ceil((longitudes[0] - target) / (2.0 * np.pi)),
        np.floor((longitudes[-1] - target) / (2.0 * np.pi)) + 1,
    )
    if turns.size == 0:
        raise ValueError(
            "The parking ephemeris never reaches the required departure longitude."
        )
    candidates = np.interp(target + 2.0 * np.pi * turns, longitudes, times)
    return float(candidates[np.argmin(np.abs(candidates - near))])


def plan_constellation(
    slots: list[Slot],
    parking_longitudes: np.ndarray,
    a_parking: float,
    a_target: float,
    inc_target: float,
    transfer: Transfer,
    *,
    objective: str = "time",
    **kwargs: object,
) -> list[SlotPlan]:
    """Assign spacecraft to slots optimally and return one plan per spacecraft.

    Spacecraft are interchangeable apart from where they sit in the parking
    orbit, so the assignment is a linear sum assignment on the cost of every
    spacecraft/slot pair. `objective` selects "time" to minimize total arrival
    time or "dv" to minimize total propellant; the returned list is ordered by
    spacecraft, not by slot.
    """
    if len(parking_longitudes) != len(slots):
        raise ValueError("Need one parking longitude per slot.")
    if objective not in ("time", "dv"):
        raise ValueError('objective must be "time" or "dv".')
    # A spacecraft/slot pair that cannot be flown is one entry of the cost
    # matrix, not the end of the search: another assignment may well avoid it.
    # Price it out of reach and let the assignment route around it.
    grid: list[list[SlotPlan | None]] = []
    reasons: list[str] = []
    for longitude in parking_longitudes:
        row: list[SlotPlan | None] = []
        for slot in slots:
            try:
                row.append(
                    plan_slot(
                        slot,
                        longitude,
                        a_parking,
                        a_target,
                        inc_target,
                        transfer,
                        **kwargs,
                    )
                )
            except (RuntimeError, PhasingInfeasible) as exc:
                reasons.append(str(exc))
                row.append(None)
        grid.append(row)
    cost = np.array(
        [
            [
                np.inf
                if plan is None
                else (plan.arrival if objective == "time" else plan.total_dv)
                for plan in row
            ]
            for row in grid
        ]
    )
    feasible = cost[np.isfinite(cost)]
    if not feasible.size:
        raise RuntimeError(
            "No spacecraft/slot pair is feasible. First reason: "
            + (reasons[0] if reasons else "unknown")
        )
    # linear_sum_assignment rejects a matrix holding inf, so bar the
    # impossible pairs with a cost no feasible assignment would ever pay.
    barred = float(feasible.max()) * len(slots) + 1.0
    rows, columns = linear_sum_assignment(np.where(np.isfinite(cost), cost, barred))
    chosen = [grid[row][column] for row, column in zip(rows, columns)]
    if any(plan is None for plan in chosen):
        raise RuntimeError(
            f"{sum(plan is None for plan in chosen)} of {len(chosen)} spacecraft "
            "cannot reach any free slot. First reason: "
            + (reasons[0] if reasons else "unknown")
        )
    return chosen
