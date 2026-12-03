"""Impulsive transfers between circular orbits, with an optimally split plane change.

Hohmann and capped bielliptic transfers are planned in patched two-body
geometry and realized as burns by transfer_burns(), which can either replay
the fixed open-loop vectors or issue targeted commands that absorb J2 and
drag errors at execution.
"""

from dataclasses import dataclass

import numpy as np
from burns import Burn, propellant_for, target_apsis, target_circular, visviva
from constants import MU_EARTH
from scipy.optimize import minimize_scalar


def _join(v_a: float, v_b: float, turn: float) -> float:
    """Delta-v magnitude joining speeds v_a and v_b across an angle."""
    return float(np.sqrt(v_a**2 + v_b**2 - 2.0 * v_a * v_b * np.cos(turn)))


@dataclass
class Transfer:
    """A planned impulsive transfer between circular orbits.

    radii : burn radii [km], in order.
    turns : plane-change angle absorbed by each burn [rad]; these sum to the
        requested total.
    dvs : per-burn delta-v magnitudes [km/s].
    tof : coast time from the first burn to the last [s].
    kind : "hohmann" or "bielliptic".

    The last two fields are filled by calibrate_transfer() and are empty on a
    freshly planned transfer. They record what the perturbed dynamics actually
    require: the apsis radii each targeted burn must aim at to arrive at the
    planned ones, and the coast time each leg really takes. Carrying them on
    the transfer keeps the delta-v budget in `dvs` the planned, comparable
    quantity while letting the burns that execute it account for J2 and drag.
    """

    radii: tuple[float, ...]
    turns: tuple[float, ...]
    dvs: tuple[float, ...]
    tof: float
    kind: str
    apsis_targets: tuple[float, ...] | None = None
    leg_durations: tuple[float, ...] | None = None

    def leg_axes(self) -> list[float]:
        """Semimajor axis of the coast ellipse following each burn but the last."""
        return [
            0.5 * (self.radii[k] + self.radii[k + 1])
            for k in range(len(self.radii) - 1)
        ]

    def durations(self, mu: float = MU_EARTH) -> tuple[float, ...]:
        """Coast time after each burn: measured if calibrated, else half-period."""
        if self.leg_durations is not None:
            return self.leg_durations
        return tuple(np.pi * np.sqrt(a**3 / mu) for a in self.leg_axes())

    @property
    def total_dv(self) -> float:
        return float(sum(self.dvs))

    @property
    def delta_i(self) -> float:
        return float(sum(self.turns))

    def propellant(self, mass: float, isp: float) -> float:
        """Propellant [kg] consumed by the whole sequence from an initial mass."""
        return propellant_for(self.total_dv, mass, isp)

    def summary(self) -> str:
        parts = ", ".join(
            f"{dv * 1000:.1f} m/s at {r:.0f} km ({np.rad2deg(turn):.2f} deg)"
            for r, turn, dv in zip(self.radii, self.turns, self.dvs)
        )
        return (
            f"{self.kind}: {self.total_dv * 1000:.1f} m/s total, "
            f"{self.tof / 3600:.2f} h -- {parts}"
        )


def hohmann_split(
    r1: float, r2: float, delta_i: float, mu: float = MU_EARTH
) -> Transfer:
    """Two-burn transfer between circular orbits with an optimally split plane change.

    Splitting the inclination change between departure and arrival beats
    taking it all at the slower apoapsis burn, because the departure burn is
    already turning the velocity vector. The split is found by a bounded
    one-dimensional minimization, which is well conditioned since the cost is
    convex in the fraction taken at the first burn.
    """
    if not (r1 > 0 and r2 > 0):
        raise ValueError("Transfer radii must be positive.")
    a_t = 0.5 * (r1 + r2)
    v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
    vp, va = visviva(r1, a_t, mu), visviva(r2, a_t, mu)

    def cost(fraction: float) -> float:
        first = fraction * delta_i
        return _join(v1, vp, first) + _join(va, v2, delta_i - first)

    fraction = (
        0.0
        if delta_i == 0.0
        else minimize_scalar(
            cost, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12}
        ).x
    )
    first = fraction * delta_i
    return Transfer(
        radii=(r1, r2),
        turns=(first, delta_i - first),
        dvs=(_join(v1, vp, first), _join(va, v2, delta_i - first)),
        tof=float(np.pi * np.sqrt(a_t**3 / mu)),
        kind="hohmann",
    )


def bielliptic_split(
    r1: float, r2: float, r_b: float, delta_i: float, mu: float = MU_EARTH
) -> Transfer:
    """Three-burn transfer via an intermediate apoapsis r_b, plane change split.

    Raising apoapsis above the target makes the middle burn slow, so a large
    plane change becomes cheap there. The two split fractions are optimized by
    nested bounded minimizations, which is adequate because the cost is smooth
    and the middle burn dominates the inclination budget.
    """
    if r_b <= max(r1, r2):
        raise ValueError("Bielliptic apoapsis must exceed both circular radii.")
    a_1, a_2 = 0.5 * (r1 + r_b), 0.5 * (r_b + r2)
    v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
    v_p1, v_a1 = visviva(r1, a_1, mu), visviva(r_b, a_1, mu)
    v_a2, v_p2 = visviva(r_b, a_2, mu), visviva(r2, a_2, mu)

    def cost(first: float, middle: float) -> float:
        return (
            _join(v1, v_p1, first)
            + _join(v_a1, v_a2, middle)
            + _join(v_p2, v2, delta_i - first - middle)
        )

    def outer(fraction: float) -> float:
        first = fraction * delta_i
        remaining = delta_i - first
        middle = (
            0.0
            if remaining == 0.0
            else minimize_scalar(
                lambda g: cost(first, g * remaining),
                bounds=(0.0, 1.0),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
            * remaining
        )
        return cost(first, middle)

    if delta_i == 0.0:
        first = middle = 0.0
    else:
        fraction = minimize_scalar(
            outer, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12}
        ).x
        first = fraction * delta_i
        remaining = delta_i - first
        middle = (
            minimize_scalar(
                lambda g: cost(first, g * remaining),
                bounds=(0.0, 1.0),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
            * remaining
        )
    last = delta_i - first - middle
    return Transfer(
        radii=(r1, r_b, r2),
        turns=(first, middle, last),
        dvs=(
            _join(v1, v_p1, first),
            _join(v_a1, v_a2, middle),
            _join(v_p2, v2, last),
        ),
        tof=float(np.pi * (np.sqrt(a_1**3 / mu) + np.sqrt(a_2**3 / mu))),
        kind="bielliptic",
    )


def optimal_bielliptic(
    r1: float,
    r2: float,
    delta_i: float,
    r_b_max: float,
    mu: float = MU_EARTH,
    samples: int = 60,
) -> Transfer:
    """Best bielliptic transfer with intermediate apoapsis capped at r_b_max.

    The cap is required, not a convenience: with a plane change the cost
    decreases monotonically in r_b toward a finite limit, so the unconstrained
    optimum is at infinity and the useful question is how much a bounded
    apoapsis -- equivalently a bounded time of flight -- can save. The optimum
    therefore lies at the cap whenever a plane change is present; the coarse
    scan before the local refinement keeps the result correct if that ever
    fails to hold.
    """
    if r_b_max <= max(r1, r2):
        raise ValueError("r_b_max must exceed both circular radii.")
    lower = max(r1, r2) * (1.0 + 1e-6)
    grid = np.geomspace(lower, r_b_max, samples)
    costs = [bielliptic_split(r1, r2, r_b, delta_i, mu).total_dv for r_b in grid]
    best = int(np.argmin(costs))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, samples - 1)]
    if high > low:
        refined = minimize_scalar(
            lambda r_b: bielliptic_split(r1, r2, r_b, delta_i, mu).total_dv,
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1e-6},
        ).x
        if bielliptic_split(r1, r2, refined, delta_i, mu).total_dv < costs[best]:
            return bielliptic_split(r1, r2, refined, delta_i, mu)
    return bielliptic_split(r1, r2, grid[best], delta_i, mu)


def best_transfer(
    r1: float,
    r2: float,
    delta_i: float,
    r_b_max: float | None = None,
    mu: float = MU_EARTH,
) -> Transfer:
    """Cheaper of the Hohmann and capped bielliptic transfers.

    With r_b_max None only the Hohmann transfer is considered, which is the
    right default when deployment time is the binding constraint.
    """
    hohmann = hohmann_split(r1, r2, delta_i, mu)
    if r_b_max is None:
        return hohmann
    bielliptic = optimal_bielliptic(r1, r2, delta_i, r_b_max, mu)
    return min(hohmann, bielliptic, key=lambda t: t.total_dv)


def transfer_burns(
    transfer: Transfer,
    t_start: float,
    mu: float = MU_EARTH,
    isp: float | None = None,
    normal_signs: tuple[int, ...] | None = None,
    inc_target: float | None = None,
    apsis_targets: tuple[float, ...] | None = None,
) -> list[Burn]:
    """Burns realizing a Transfer, starting from a circular orbit at t_start.

    Each burn is placed at the apsis reached by the previous coast, so the
    epochs follow from the half-period of each transfer ellipse. The normal
    component alternates sign by default: successive apsides lie on opposite
    sides of the line of nodes, so the plane change must reverse to keep
    rotating the orbit the same way. Pass normal_signs to override.

    With inc_target given, the burns are targeted rather than fixed: each
    intermediate burn places the next apsis at its planned radius and the
    final burn circularizes at inc_target. The commanded magnitudes then
    differ slightly from the plan, by whatever the perturbations cost, but
    the achieved orbit is far closer to the target. A semimajor axis error at
    insertion is the error worth removing, because it integrates into
    along-track phase for as long as the spacecraft drifts afterwards.

    With inc_target None the burns are the fixed open-loop vectors, which
    assume each burn occurs at an apsis of a coasting two-body orbit.

    apsis_targets replaces the radius each targeted intermediate burn aims
    its next apsis at, one entry per intermediate burn; it defaults to the
    transfer's own calibrated targets. Aiming at the planned radius does not
    reach it under J2, which lowers the apogee of a transfer departing from
    low altitude by tens of kilometres, so calibrate_transfer() biases the
    target against a propagated trajectory and stores the result there.
    """
    radii, turns, dvs = transfer.radii, transfer.turns, transfer.dvs
    if normal_signs is None:
        normal_signs = tuple((-1) ** k for k in range(len(radii)))
    if len(normal_signs) != len(radii):
        raise ValueError("normal_signs must supply one sign per burn.")
    if apsis_targets is None:
        apsis_targets = transfer.apsis_targets or radii[1:]
    if len(apsis_targets) != len(radii) - 1:
        raise ValueError("apsis_targets must supply one radius per intermediate burn.")

    # Semi-major axes of the orbit before and after each burn.
    legs = transfer.leg_axes()
    durations = transfer.durations(mu)
    before = [radii[0], *legs]
    after = [*legs, radii[-1]]

    burns: list[Burn] = []
    time = t_start
    for k, (radius, turn, dv_magnitude) in enumerate(zip(radii, turns, dvs)):
        label = f"{transfer.kind}-{k + 1}"
        if inc_target is not None:
            command = (
                target_circular(inc_target, mu)
                if k == len(radii) - 1
                else target_apsis(apsis_targets[k], turn, normal_signs[k], mu)
            )
            burns.append(Burn(time, command, "ECI", isp, label))
        else:
            speed_before = visviva(radius, before[k], mu)
            speed_after = visviva(radius, after[k], mu)
            dv = np.array(
                [
                    0.0,
                    speed_after * np.cos(turn) - speed_before,
                    normal_signs[k] * speed_after * np.sin(turn),
                ]
            )
            # Guard against a geometry/sign slip silently changing the plan's
            # cost. The absolute floor matters: a degenerate transfer between
            # equal radii with a near-zero plane change has burns of a few
            # tens of micrometres per second built from differences of
            # kilometres per second, so a purely relative test fails on
            # rounding. A real sign slip is of order the burn itself, so a
            # 1 mm/s floor still catches everything worth catching.
            tolerance = max(1e-9 * dv_magnitude, 1e-6)
            if abs(np.linalg.norm(dv) - dv_magnitude) > tolerance:
                raise ValueError(
                    f"Burn {k} magnitude {np.linalg.norm(dv):.9f} does not match the "
                    f"planned {dv_magnitude:.9f} km/s."
                )
            burns.append(Burn(time, dv, "RTN", isp, label))
        if k < len(legs):
            time += durations[k]
    return burns
