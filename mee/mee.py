"""Modified equinoctial elements (MEE) and their Gauss variational equations.

State l = [p, f, g, h, k, L] (Shannon 2024, Eq. 2-3). All functions broadcast
over leading axes. Distances km, times s, angles rad.

Fast variable: we track the MEAN LONGITUDE ell = M + omega + Omega instead of
Shannon's mean anomaly M (his Eq. 32 has a 1/e singularity; both the LEO
parking and GPS orbits are near-circular). Its Gauss rate, derived from
M_dot + omega_dot + Omega_dot with (sqrt(1-e^2) - 1)/e = -e/(1 + sqrt(1-e^2)),
is nonsingular at e = 0 and i = 0:

  ell_dot = n - (2 r beta / H) a_r
              - (1 / (H (1 + beta))) [p (f cL + g sL) a_r - (p + r)(f sL - g cL) a_t]
              + (r / H)(h sL - k cL) a_n

with beta = sqrt(1 - f^2 - g^2), H = sqrt(mu p), r = p / q.
"""

import numpy as np

from constants import MU_EARTH


def coe_to_mee(a, e, inc, raan, argp, nu):
    p = a * (1.0 - e * e)
    lon_peri = argp + raan
    t = np.tan(0.5 * inc)
    return (p, e * np.cos(lon_peri), e * np.sin(lon_peri),
            t * np.cos(raan), t * np.sin(raan), raan + argp + nu)


def mee_to_coe(p, f, g, h, k, L):
    """Returns (a, e, inc, raan, argp, nu). argp/nu are ill-defined at e=0."""
    e = np.sqrt(f * f + g * g)
    a = p / (1.0 - e * e)
    inc = 2.0 * np.arctan(np.sqrt(h * h + k * k))
    raan = np.arctan2(k, h)
    lon_peri = np.arctan2(g, f)
    return a, e, inc, raan, lon_peri - raan, L - lon_peri


def mee_to_rv(p, f, g, h, k, L, mu=MU_EARTH):
    """ECI position/velocity, shape (..., 3)."""
    cL, sL = np.cos(L), np.sin(L)
    al2 = h * h - k * k
    s2 = 1.0 + h * h + k * k
    q = 1.0 + f * cL + g * sL
    r = p / q
    hk2 = 2.0 * h * k
    rv = np.stack([cL + al2 * cL + hk2 * sL,
                   sL - al2 * sL + hk2 * cL,
                   2.0 * (h * sL - k * cL)], axis=-1) * (r / s2)[..., None]
    sm = np.sqrt(mu / p) / s2
    vv = -np.stack([sL + al2 * sL - hk2 * cL + g - 2.0 * f * h * k + al2 * g,
                    -cL + al2 * cL + hk2 * sL - f + 2.0 * g * h * k + al2 * f,
                    -2.0 * (h * cL + k * sL + f * h + g * k)], axis=-1) * sm[..., None]
    return rv, vv


def rv_to_mee(r, v, mu=MU_EARTH):
    """ECI (..., 3) -> (p, f, g, h, k, L). Nonsingular except i = 180 deg."""
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv, axis=-1)
    hh = hv / hn[..., None]
    p = hn * hn / mu
    den = 1.0 + hh[..., 2]
    h = -hh[..., 1] / den
    k = hh[..., 0] / den
    s2 = 1.0 + h * h + k * k
    fhat = np.stack([1.0 - k * k + h * h, 2.0 * h * k, -2.0 * k], axis=-1) / s2[..., None]
    ghat = np.stack([2.0 * h * k, 1.0 + k * k - h * h, 2.0 * h], axis=-1) / s2[..., None]
    rn = np.linalg.norm(r, axis=-1)
    ev = np.cross(v, hv) / mu - r / rn[..., None]
    f = np.sum(ev * fhat, axis=-1)
    g = np.sum(ev * ghat, axis=-1)
    L = np.arctan2(np.sum(r * ghat, axis=-1), np.sum(r * fhat, axis=-1))
    return p, f, g, h, k, L


def true_to_mean_longitude(f, g, L):
    """ell = M + lon_peri from true longitude L. Continuous through e = 0."""
    e = np.sqrt(f * f + g * g)
    lon_peri = np.arctan2(g, f)
    nu = L - lon_peri
    E = np.arctan2(np.sqrt(1.0 - e * e) * np.sin(nu), e + np.cos(nu))
    dE = (E - nu + np.pi) % (2.0 * np.pi) - np.pi
    return L + dE - e * np.sin(E)


def mean_to_true_longitude(f, g, ell):
    """Inverse of true_to_mean_longitude (Kepler's equation, valid to e ~ 0.95)."""
    e = np.hypot(f, g)
    lp = np.arctan2(g, f)
    M = np.asarray(ell - lp, dtype=float)
    E = M + e * np.sin(M)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    nu = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return nu + lp


def gve(p, f, g, h, k, L, mu=MU_EARTH):
    """Gauss matrix, shape (..., 7, 3), columns = (radial, transverse, normal).

    Rows 0-4: d(p, f, g, h, k)/dt  (Shannon Eq. 5, first five rows)
    Row 5   : perturbation part of dL/dt   (Keplerian part sqrt(mu p)(q/p)^2 excluded)
    Row 6   : perturbation part of d(ell)/dt (Keplerian part n excluded)
    """
    cL, sL = np.cos(L), np.sin(L)
    q = 1.0 + f * cL + g * sL
    sp = np.sqrt(p / mu)
    s2 = 1.0 + h * h + k * k
    hs = h * sL - k * cL
    z = np.zeros(np.broadcast(p, f, g, h, k, L).shape)
    r = p / q
    H = np.sqrt(mu * p)
    beta = np.sqrt(np.maximum(1.0 - f * f - g * g, 1e-12))
    c1 = 1.0 / (H * (1.0 + beta))
    rows = [
        [z, 2.0 * p * sp / q, z],
        [sp * sL, sp * ((q + 1.0) * cL + f) / q, -sp * g * hs / q],
        [-sp * cL, sp * ((q + 1.0) * sL + g) / q, sp * f * hs / q],
        [z, z, sp * s2 * cL / (2.0 * q)],
        [z, z, sp * s2 * sL / (2.0 * q)],
        [z, z, sp * hs / q],
        [-2.0 * r * beta / H - c1 * p * (f * cL + g * sL),
         c1 * (p + r) * (f * sL - g * cL),
         r * hs / H],
    ]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def rtn_basis(r, v):
    """Unit radial, transverse, normal vectors, each (..., 3)."""
    ir = r / np.linalg.norm(r, axis=-1, keepdims=True)
    hv = np.cross(r, v)
    ih = hv / np.linalg.norm(hv, axis=-1, keepdims=True)
    return ir, np.cross(ih, ir), ih
