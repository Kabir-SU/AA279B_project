"""Orbital-element / Cartesian conversions and the small rotations they need.

Angles in radians, distances in km, speeds in km/s. Elements are classical
Keplerian: (a, e, inc, raan, arg_peri, M).
"""

import numpy as np
from constants import J2, MU_EARTH, R_EARTH


def wrap_to_2pi(angle):
    return angle % (2.0 * np.pi)


def wrap_to_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def orbit_normal(inc, raan):
    """Unit angular-momentum direction of the orbit plane (inc, raan)."""
    return np.array(
        [np.sin(inc) * np.sin(raan), -np.sin(inc) * np.cos(raan), np.cos(inc)]
    )


def node_vector(raan):
    """Unit vector toward the ascending node of a plane with this RAAN."""
    return np.array([np.cos(raan), np.sin(raan), 0.0])


def plane_angle(inc_a, inc_b, delta_raan):
    """Dihedral angle between two orbit planes, from the spherical law of cosines.

    This is the inclination change a single burn must supply to move between
    them. It collapses to inc_b when inc_a is zero: an equatorial orbit has no
    line of nodes, so every target plane is the same angle away and the RAAN
    difference costs nothing. For any other parking inclination the angle runs
    from |inc_b - inc_a| at delta_raan = 0 to inc_a + inc_b at delta_raan = pi,
    which is what makes RAAN expensive off the equator.
    """
    return np.arccos(
        np.clip(
            np.cos(inc_a) * np.cos(inc_b)
            + np.sin(inc_a) * np.sin(inc_b) * np.cos(delta_raan),
            -1.0,
            1.0,
        )
    )


def relative_node(inc_a, raan_a, inc_b, raan_b):
    """Unit vector along the intersection of two orbit planes.

    A burn here, and only here, can rotate one plane into the other, because
    the position lies in both. The antipode -1 times this vector is the second
    crossing. Returns a zero vector for coplanar orbits, where the
    intersection is undefined.
    """
    line = np.cross(orbit_normal(inc_a, raan_a), orbit_normal(inc_b, raan_b))
    norm = np.linalg.norm(line)
    return line if norm < 1e-12 else line / norm


def argument_of_latitude(direction, inc, raan):
    """Argument of latitude of a direction within the plane (inc, raan) [rad].

    Measured from the ascending node in the direction of motion. The direction
    is assumed to lie in the plane; any out-of-plane part is ignored.
    """
    node = node_vector(raan)
    ahead = np.cross(orbit_normal(inc, raan), node)
    return wrap_to_2pi(np.arctan2(direction @ ahead, direction @ node))


def secular_rates(a, e, inc):
    """First-order secular J2 rates (dRAAN/dt, d(arg peri)/dt, dM/dt) in rad/s.

    The mean-anomaly rate includes the Keplerian mean motion. For a circular
    orbit the argument of periapsis is undefined and only the sum of the last
    two rates is meaningful, as the argument-of-latitude rate.
    """
    n = np.sqrt(MU_EARTH / a**3)
    k = 0.75 * J2 * n * (R_EARTH / (a * (1 - e * e))) ** 2
    cos_i = np.cos(inc)
    return (
        -2 * k * cos_i,
        k * (5 * cos_i**2 - 1),
        n + k * np.sqrt(1 - e * e) * (3 * cos_i**2 - 1),
    )


def latitude_rate(a, inc):
    """Secular rate of the argument of latitude for a circular orbit [rad/s].

    This is the along-track rate a slot in a circular constellation moves at,
    measured from its own ascending node.
    """
    _, omega_rate, mean_rate = secular_rates(a, 0.0, inc)
    return omega_rate + mean_rate


def j2_reference(elements, times, epoch=0.0):
    """Sample a target orbit using first-order secular J2 rates: shape (6, M).

    Elements are (a, e, i, RAAN, argument of periapsis, M), in km/radians;
    times and epoch are seconds. Circular orbits use argument of latitude in
    M and zero argument of periapsis. These are mean reference elements,
    without short-period perturbations, drag, or thrust.
    """

    a, e, inc, node, omega, mean = elements
    node_rate, omega_rate, mean_rate = secular_rates(a, e, inc)
    if e < 1e-10:
        mean += omega
        omega = 0.0
        mean_rate += omega_rate
        omega_rate = 0.0
    result = np.repeat(
        np.array([a, e, inc, node, omega, mean], dtype=float)[:, None],
        len(times),
        axis=1,
    )
    result[3:] += np.array([node_rate, omega_rate, mean_rate])[:, None] * (
        np.asarray(times) - epoch
    )
    return result


def solve_kepler(M, e, eps=1e-12, max_iter=50):
    """Newton-Raphson solve of Kepler's equation E - e sin E = M.

    Scalar only, and elliptic only: the convergence test is `abs(dE) < eps`,
    which an array makes ambiguous, and the equation itself assumes e < 1.
    """
    if np.ndim(M) or np.ndim(e):
        raise TypeError("solve_kepler is scalar only; loop or vectorize outside.")
    if not 0.0 <= e < 1.0:
        raise ValueError(f"Kepler's equation needs 0 <= e < 1; got e={e}.")
    M = wrap_to_2pi(M)
    E = M if e < 0.8 else np.pi
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E -= dE
        if abs(dE) < eps:
            break
    return wrap_to_2pi(E)


def rv_perifocal(a, e, E, mu):
    """Position and velocity in the perifocal (PQW) frame."""
    n = np.sqrt(mu / a**3)
    r = np.array([a * (np.cos(E) - e), a * np.sqrt(1.0 - e**2) * np.sin(E), 0.0])
    v = (a * n / (1.0 - e * np.cos(E))) * np.array(
        [
            -np.sin(E),
            np.sqrt(1.0 - e**2) * np.cos(E),
            0.0,
        ]
    )
    return r, v


def rot_perifocal_to_eci(inc, raan, arg_peri):
    """3-1-3 rotation PQW -> ECI (Vallado 2-74)."""
    cO, sO = np.cos(raan), np.sin(raan)
    co, so = np.cos(arg_peri), np.sin(arg_peri)
    ci, si = np.cos(inc), np.sin(inc)
    return np.array(
        [
            [cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si],
            [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
            [so * si, co * si, ci],
        ]
    )


def coe_to_cart(elements, mu):
    """Classical elements (a, e, inc, raan, arg_peri, M) -> ECI (r, v) in km, km/s."""
    a, e, inc, raan, arg_peri, M = elements
    E = solve_kepler(M, e)
    r_pqw, v_pqw = rv_perifocal(a, e, E, mu)
    R = rot_perifocal_to_eci(inc, raan, arg_peri)
    return R @ r_pqw, R @ v_pqw


def cart_to_coe(r_vec, v_vec, mu, tol=1e-10):
    """ECI (r, v) -> classical elements (a, e, inc, raan, arg_peri, M).

    Handles degenerate cases:
      - circular (e < tol): M becomes the argument of latitude
      - equatorial (|n_vec| < tol): raan is set to 0, arg_peri becomes longitude of periapsis
      - circular + equatorial: M becomes the true longitude

    Elliptic only. The mean anomaly comes from E - e sin E, which is not the
    parabolic or hyperbolic relation, so e >= 1 raises rather than returning a
    number that looks like an element set.
    """
    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)

    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    n_vec = np.cross([0.0, 0.0, 1.0], h_vec)
    n = np.linalg.norm(n_vec)

    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = np.linalg.norm(e_vec)
    if e >= 1.0:
        raise ValueError(
            f"cart_to_coe is elliptic only; this state has e = {e:.6f}. "
            "Check for a burn that over-shot or an unstable integration."
        )

    xi = 0.5 * v**2 - mu / r
    a = -mu / (2.0 * xi)

    inc = np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0))

    circular = e < tol
    equatorial = n < tol

    if not equatorial:
        raan = np.arctan2(n_vec[1], n_vec[0])
    else:
        raan = 0.0

    if not circular and not equatorial:
        arg_peri = np.arccos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0))
        if e_vec[2] < 0.0:
            arg_peri = 2.0 * np.pi - arg_peri
    elif not circular and equatorial:
        arg_peri = np.arctan2(e_vec[1], e_vec[0])
    else:
        arg_peri = 0.0

    if not circular:
        cos_nu = np.dot(e_vec, r_vec) / (e * r)
        nu = np.arccos(np.clip(cos_nu, -1.0, 1.0))
        if np.dot(r_vec, v_vec) < 0.0:
            nu = 2.0 * np.pi - nu
        E = 2.0 * np.arctan2(
            np.sqrt(1.0 - e) * np.sin(0.5 * nu), np.sqrt(1.0 + e) * np.cos(0.5 * nu)
        )
        M = E - e * np.sin(E)
    elif not equatorial:
        # Circular inclined: argument of latitude from the ascending node.
        cos_u = np.dot(n_vec, r_vec) / (n * r)
        u = np.arccos(np.clip(cos_u, -1.0, 1.0))
        if r_vec[2] < 0.0:
            u = 2.0 * np.pi - u
        M = u
    else:
        # Circular equatorial: true longitude from +x.
        M = np.arctan2(r_vec[1], r_vec[0])

    return (a, e, inc, wrap_to_2pi(raan), wrap_to_2pi(arg_peri), wrap_to_2pi(M))
