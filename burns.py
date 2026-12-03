"""Impulsive burns: the burn primitive, targeted burn commands, mass update.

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
        speed = visviva(radius, 0.5 * (radius + r_next), mu)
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
        return visviva(radius, a, mu) * basis[1] - v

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
        return (visviva(radius, a, mu) - speed) * (np.asarray(v, dtype=float) / speed)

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


def visviva(r: float, a: float, mu: float) -> float:
    """Two-body speed [km/s] at radius r on an orbit of semimajor axis a."""
    return float(np.sqrt(mu * (2.0 / r - 1.0 / a)))
