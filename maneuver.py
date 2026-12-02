"""Impulsive transfers: burn primitives and plane-split transfer optimization.

Burns are instantaneous velocity changes applied by Simulator.propagate(),
which splits the integration at each burn epoch. Magnitudes come from patched
two-body geometry; the propagation that executes them still includes J2 and
drag, so planned and achieved orbits differ and should be compared.

Delta-v vectors are expressed in the RTN frame of the state at the burn
epoch: radial (outward), transverse (along-track, completing the triad), and
normal (along the orbit angular momentum). Specifying burns this way lets a
plan execute against the actual state rather than a precomputed inertial
vector, so small timing and perturbation errors tilt the burn with the orbit
instead of being applied in a stale direction.

Distances are km, speeds km/s, angles radians, masses kg, and specific
impulse seconds, matching the rest of the package.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from astro import orbit_normal, wrap_to_pi
from constants import G0, MU_EARTH
from scipy.optimize import minimize_scalar


def rtn_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rows (radial, transverse, normal) of the RTN frame for an ECI state.

    Transverse is normal x radial, so it points along-track and equals the
    velocity direction only where the flight path angle is zero.
    """
    radial = np.asarray(r, dtype=float)
    radial = radial / np.linalg.norm(radial)
    normal = np.cross(r, v)
    normal = normal / np.linalg.norm(normal)
    return np.array([radial, np.cross(normal, radial), normal])


@dataclass
class Burn:
    """One instantaneous velocity change.

    time : burn epoch [s], in the same timebase as the propagation.
    dv : three components [km/s] in the frame named by `frame`, or a callable
        (r, v) -> three components in that frame. A callable is evaluated
        against the state actually reached, which lets a burn absorb the
        drag and J2 errors an open-loop vector would pass straight through to
        the final orbit. See target_apsis() and target_circular().
    frame : "RTN" to resolve against the state at the burn epoch, or "ECI"
        to apply the vector as given.
    isp : specific impulse [s] for the mass update. None uses the
        satellite's thruster isp.
    label : optional name reported by plans and plots.
    """

    time: float
    dv: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray]
    frame: str = "RTN"
    isp: float | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if not callable(self.dv):
            self.dv = np.asarray(self.dv, dtype=float)
            if self.dv.shape != (3,):
                raise ValueError("Burn dv must have three components.")
        if self.frame not in ("RTN", "ECI"):
            raise ValueError('Burn frame must be "RTN" or "ECI".')

    @property
    def targeted(self) -> bool:
        return callable(self.dv)

    @property
    def magnitude(self) -> float:
        """Planned magnitude [km/s]. Targeted burns are only known at execution."""
        if self.targeted:
            raise AttributeError(
                "A targeted burn's magnitude depends on the state it executes "
                "from; resolve it with dv_eci() instead."
            )
        return float(np.linalg.norm(self.dv))

    def dv_eci(self, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Resolve this burn into ECI components at the given state."""
        dv = (
            self.dv(np.asarray(r, dtype=float), np.asarray(v, dtype=float))
            if self.targeted
            else self.dv
        )
        dv = np.asarray(dv, dtype=float)
        if dv.shape != (3,):
            raise ValueError("Burn dv must resolve to three components.")
        return dv if self.frame == "ECI" else dv @ rtn_basis(r, v)


def target_apsis(
    r_next: float, turn: float, normal_sign: int = 1, mu: float = MU_EARTH
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Burn command placing the opposite apsis at r_next, rotating the plane by `turn`.

    The burn zeroes any radial velocity, which makes the burn point an exact
    apsis of the new orbit, and sets the transverse speed from vis-viva for a
    semimajor axis of (r + r_next)/2. Whatever radius and radial rate the
    spacecraft actually arrives with are therefore absorbed here rather than
    propagated into the next apsis.
    """

    def command(r: np.ndarray, v: np.ndarray) -> np.ndarray:
        radius = float(np.linalg.norm(r))
        speed = _visviva(radius, 0.5 * (radius + r_next), mu)
        basis = rtn_basis(r, v)
        after = speed * (
            np.cos(turn) * basis[1] + normal_sign * np.sin(turn) * basis[2]
        )
        return after - v

    return command


def target_axis(
    a: float, mu: float = MU_EARTH
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Burn command putting the orbit on semimajor axis `a` with an apsis here.

    Radial velocity is zeroed and the transverse speed comes from vis-viva at
    the current radius, so the resulting period -- and hence the along-track
    drift rate -- is exact whatever radius and radial rate the spacecraft
    actually has. Phasing depends on the period directly, so an open-loop
    version of this burn passes its own error straight into the slot error.
    """

    def command(r: np.ndarray, v: np.ndarray) -> np.ndarray:
        radius = float(np.linalg.norm(r))
        basis = rtn_basis(r, v)
        return _visviva(radius, a, mu) * basis[1] - v

    return command


def target_plane(
    inc: float, raan: float, mu: float = MU_EARTH, tolerance: float = 1e-6
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Burn command circularizing into the specific plane (inc, raan).

    Unlike target_circular(), which fixes only the inclination and leaves the
    node whereever the geometry puts it, this targets one plane outright. That
    is what a transfer between two inclined orbits needs, and it is only
    possible where the spacecraft already lies in the target plane -- on the
    line where the two planes intersect. Burning anywhere else cannot produce
    the target plane at any cost, so an out-of-plane position is an error
    rather than something to approximate.
    """

    def command(r: np.ndarray, v: np.ndarray) -> np.ndarray:
        radius = float(np.linalg.norm(r))
        radial = np.asarray(r, dtype=float) / radius
        normal = orbit_normal(inc, raan)
        out_of_plane = float(normal @ radial)
        if abs(out_of_plane) > tolerance:
            # No orbit through this position lies in the target plane, so take
            # the closest admissible one: project the target normal onto the
            # directions perpendicular to the radius. The residual is the
            # out-of-plane angle, and removing it is the departure epoch's job,
            # not this burn's.
            normal = normal - out_of_plane * radial
            normal = normal / np.linalg.norm(normal)
        return np.sqrt(mu / radius) * np.cross(normal, radial) - v

    return command


def plane_change_sign(r: np.ndarray, v: np.ndarray, normal_target: np.ndarray) -> int:
    """Normal-component sign that rotates the orbit plane toward normal_target.

    target_apsis() turns the orbit normal from N toward -sign*T, so the sign
    that closes on the target is the one opposing the target normal's
    transverse component.
    """
    transverse = rtn_basis(r, v)[1]
    return -1 if float(normal_target @ transverse) > 0 else 1


def target_energy(
    a: float, mu: float = MU_EARTH
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Burn command restoring semimajor axis `a` with a purely tangential burn.

    The efficient way to hold an orbit against drag: add energy along the
    velocity and leave the radial component alone. target_axis() also zeroes
    the radial velocity, which re-circularizes the orbit and, repeated every
    few days, costs far more than the drag it is compensating -- tens of m/s
    against a couple, for an eccentricity of only 1e-3.
    """

    def command(r: np.ndarray, v: np.ndarray) -> np.ndarray:
        radius = float(np.linalg.norm(r))
        speed = float(np.linalg.norm(v))
        return (_visviva(radius, a, mu) - speed) * (np.asarray(v, dtype=float) / speed)

    return command


def target_circular(
    inc: float, mu: float = MU_EARTH
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Burn command circularizing at the current radius with inclination `inc`.

    The post-burn orbit plane must contain the current position, so its
    admissible normals form a circle about the radius vector. The two normals
    on that circle with the requested inclination are found in closed form and
    the one nearer the current plane is taken, which keeps the maneuver small
    and preserves the direction of motion and the line of nodes.
    """

    def command(r: np.ndarray, v: np.ndarray) -> np.ndarray:
        radius = float(np.linalg.norm(r))
        radial = np.asarray(r, dtype=float) / radius
        normal = np.cross(r, v)
        normal = normal / np.linalg.norm(normal)
        # Normals perpendicular to the radius: n(x) = cos(x) * normal + sin(x) * cross.
        cross = np.cross(radial, normal)
        amplitude = np.hypot(normal[2], cross[2])
        if amplitude < abs(np.cos(inc)):
            raise ValueError(
                f"No orbit through this position reaches inclination "
                f"{np.rad2deg(inc):.3f} deg; the position's latitude forbids it."
            )
        # A cos(x) + B sin(x) = amplitude cos(x - phase) = cos(inc).
        phase = np.arctan2(cross[2], normal[2])
        base = np.arccos(np.clip(np.cos(inc) / amplitude, -1.0, 1.0))
        angle = min((phase + base, phase - base), key=lambda x: abs(wrap_to_pi(x)))
        new_normal = np.cos(angle) * normal + np.sin(angle) * cross
        return np.sqrt(mu / radius) * np.cross(new_normal, radial) - v

    return command


def apply_burn(
    r: np.ndarray, v: np.ndarray, mass: float, burn: Burn, isp: float
) -> tuple[np.ndarray, float]:
    """Return the post-burn velocity and the mass after Tsiolkovsky depletion."""
    if not 0 < isp < np.inf:
        raise ValueError("Impulsive burns require a finite, positive isp.")
    dv = burn.dv_eci(r, v)
    new_mass = mass * np.exp(-np.linalg.norm(dv) * 1000.0 / (isp * G0))
    return v + dv, float(new_mass)


def propellant_for(dv: float, mass: float, isp: float) -> float:
    """Propellant [kg] for a total delta-v [km/s] from an initial mass."""
    return mass * (-np.expm1(-dv * 1000.0 / (isp * G0)))


# Inert mass of a chemical stage as a fraction of the propellant it carries:
# tanks, structure, engine, pressurant and residuals. Representative of a
# storable bipropellant apogee stage, where 0.10-0.15 is the usual band. This
# is an engineering assumption, not a result from `papers/`, and it is the
# single number the payload accounting is most sensitive to.
INERT_FRACTION = 0.12


@dataclass
class Stage:
    """Mass breakdown of one chemical stage delivering a payload through a burn.

    The distinction this exists to enforce: the mass left over after a
    transfer is *not* the delivered spacecraft. Propellant needs tanks, an
    engine and structure, and all of that arrives at the target orbit as
    inert mass. Reporting burnout mass as if it were payload overstates what
    a deployment actually delivers, by more the harder the transfer is --
    which is exactly the regime a deployment trade explores.

    payload : what reaches the target orbit and is not stage hardware [kg].
    propellant : expended [kg].
    inert : stage hardware, `INERT_FRACTION` of propellant [kg].
    """

    payload: float
    propellant: float
    inert: float
    delta_v: float
    isp: float

    @property
    def wet(self) -> float:
        """Mass at ignition [kg]."""
        return self.payload + self.propellant + self.inert

    @property
    def burnout(self) -> float:
        """Mass after the burn [kg]: payload plus the stage that delivered it."""
        return self.payload + self.inert

    @property
    def mass_ratio(self) -> float:
        return self.wet / self.burnout

    @property
    def feasible(self) -> bool:
        return self.payload > 0.0

    def summary(self) -> str:
        return (
            f"{self.wet:.0f} kg wet = {self.payload:.0f} kg payload + "
            f"{self.propellant:.0f} kg propellant + {self.inert:.0f} kg inert "
            f"(ratio {self.mass_ratio:.2f})"
        )


def max_stage_delta_v(isp: float, inert_fraction: float = INERT_FRACTION) -> float:
    """Delta-v at which a stage of this quality delivers zero payload [km/s].

    The whole vehicle is then propellant and the tankage to hold it. Beyond
    this a single stage cannot fly the transfer at any size, so it is the
    ceiling a staging decision has to be measured against.
    """
    if not inert_fraction > 0.0:
        raise ValueError("inert_fraction must be positive.")
    return float(isp * G0 * np.log1p(1.0 / inert_fraction) / 1000.0)


def stage_for_payload(
    payload: float,
    dv: float,
    isp: float,
    inert_fraction: float = INERT_FRACTION,
) -> Stage:
    """Size the stage that delivers `payload` [kg] through `dv` [km/s]."""
    ratio = float(np.exp(dv * 1000.0 / (isp * G0)))
    share = (1.0 + inert_fraction) / ratio - inert_fraction
    if share <= 0.0:
        raise ValueError(
            f"A single stage at Isp {isp:.0f} s with inert fraction "
            f"{inert_fraction:.2f} cannot fly {dv * 1000:.0f} m/s at any size; "
            f"the ceiling is {max_stage_delta_v(isp, inert_fraction) * 1000:.0f} m/s. "
            "Stage the transfer or raise the specific impulse."
        )
    wet = payload / share
    propellant = wet * (1.0 - 1.0 / ratio)
    return Stage(payload, propellant, inert_fraction * propellant, dv, isp)


def payload_for_wet_mass(
    wet: float,
    dv: float,
    isp: float,
    inert_fraction: float = INERT_FRACTION,
) -> Stage:
    """Payload [kg] a vehicle of mass `wet` delivers through `dv` [km/s].

    The payload comes back negative when the transfer cannot be flown at this
    vehicle size, which is informative in a sweep; check `Stage.feasible`.
    """
    ratio = float(np.exp(dv * 1000.0 / (isp * G0)))
    propellant = wet * (1.0 - 1.0 / ratio)
    inert = inert_fraction * propellant
    return Stage(wet - propellant - inert, propellant, inert, dv, isp)


# Electric-propulsion inert mass. Unlike a chemical stage, whose hardware
# scales with the propellant it holds, an electric stage is dominated by the
# power chain -- solar array, PMAD, PPU and thruster -- which scales with
# *power*, and therefore with thrust and Isp, not with tank size. A high Isp
# does not buy free payload: it raises the power needed per newton.
#
# 20 kg/kW is a whole-chain figure for solar electric propulsion; the usual
# band is 10-30 and the choice matters, so every number below scales with
# it directly. It has no source in `papers/` and needs the same citation
# INERT_FRACTION does.
ELECTRIC_SPECIFIC_MASS = 20.0     # kg per kW of input power
XENON_TANK_FRACTION = 0.12        # tankage as a fraction of propellant


@dataclass
class ElectricStage:
    """Mass breakdown of an electric stage delivering a payload through a burn.

    Mirrors `Stage`, and exists for the same reason: burnout mass is not
    payload. The difference is where the inert mass comes from. A chemical
    stage's hardware is a fraction of its propellant; an electric stage's is
    mostly the power chain, which scales with thrust and Isp.

    That makes the penalty depend on how the vehicle is specified. At a
    *fixed thrust* -- this class -- the power mass is a flat overhead, so it
    hurts small vehicles most: the 500 kg / 1 N GPS vehicle in
    `gps_deployment` carries 453 kg of power system and delivers negative
    payload. Size the thrust from a *deadline* instead, as
    `scenarios.branch_comparison` does, and thrust scales with vehicle mass,
    so the overhead scales too and the penalty becomes size-independent.
    """

    payload: float
    propellant: float
    power_mass: float
    tank_mass: float
    delta_v: float
    isp: float
    power_w: float

    @property
    def inert(self) -> float:
        return self.power_mass + self.tank_mass

    @property
    def wet(self) -> float:
        return self.payload + self.propellant + self.inert

    @property
    def feasible(self) -> bool:
        return self.payload > 0.0


def jet_power(thrust: float, isp: float, efficiency: float = 0.65) -> float:
    """Input power [W] for `thrust` [N] at `isp` [s]: P = F*g0*Isp/(2*eta)."""
    return float(thrust * G0 * isp / (2.0 * efficiency))


def electric_payload_for_wet_mass(
    wet: float,
    dv: float,
    isp: float,
    thrust: float,
    efficiency: float = 0.65,
    specific_mass: float = ELECTRIC_SPECIFIC_MASS,
    tank_fraction: float = XENON_TANK_FRACTION,
) -> ElectricStage:
    """Payload [kg] an electric vehicle of mass `wet` delivers through `dv`.

    Negative payload means the power system and propellant exceed the
    vehicle, which is informative in a sweep; check `feasible`.
    """
    power_w = jet_power(thrust, isp, efficiency)
    propellant = wet * (1.0 - float(np.exp(-dv * 1000.0 / (isp * G0))))
    power_mass = specific_mass * power_w / 1000.0
    tank_mass = tank_fraction * propellant
    return ElectricStage(
        wet - propellant - power_mass - tank_mass,
        propellant, power_mass, tank_mass, dv, isp, power_w,
    )


def electric_stage_for_payload(
    payload: float,
    dv: float,
    isp: float,
    thrust: float,
    efficiency: float = 0.65,
    specific_mass: float = ELECTRIC_SPECIFIC_MASS,
    tank_fraction: float = XENON_TANK_FRACTION,
) -> ElectricStage:
    """Size the electric vehicle delivering `payload` [kg] through `dv`.

    Closed form: with r = exp(-dv/(g0*Isp)) the propellant and tankage are
    both proportional to wet mass while the power chain is not, so

        wet = (payload + power_mass) / (r - tank_fraction*(1 - r)).

    The denominator vanishes at the same delta-v ceiling a chemical stage
    has; past it no vehicle size closes, whatever the power system weighs.
    """
    power_w = jet_power(thrust, isp, efficiency)
    power_mass = specific_mass * power_w / 1000.0
    r = float(np.exp(-dv * 1000.0 / (isp * G0)))
    denom = r - tank_fraction * (1.0 - r)
    if denom <= 0.0:
        return ElectricStage(payload, float("inf"), power_mass, float("inf"),
                             dv, isp, power_w)
    wet = (payload + power_mass) / denom
    propellant = wet * (1.0 - r)
    return ElectricStage(payload, propellant, power_mass,
                         tank_fraction * propellant, dv, isp, power_w)


def _join(v_a: float, v_b: float, turn: float) -> float:
    """Delta-v magnitude joining speeds v_a and v_b across an angle."""
    return float(np.sqrt(v_a**2 + v_b**2 - 2.0 * v_a * v_b * np.cos(turn)))


def _visviva(r: float, a: float, mu: float) -> float:
    return float(np.sqrt(mu * (2.0 / r - 1.0 / a)))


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
    vp, va = _visviva(r1, a_t, mu), _visviva(r2, a_t, mu)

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
    v_p1, v_a1 = _visviva(r1, a_1, mu), _visviva(r_b, a_1, mu)
    v_a2, v_p2 = _visviva(r_b, a_2, mu), _visviva(r2, a_2, mu)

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
            speed_before = _visviva(radius, before[k], mu)
            speed_after = _visviva(radius, after[k], mu)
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
