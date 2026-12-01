"""Vectorized dynamics for N spacecraft about Earth.

flat_state has shape (6N,) laid out as [r1 (3), v1 (3), r2 (3), v2 (3), ...].
Reshaped to (N, 6) with columns [rx, ry, rz, vx, vy, vz].
"""

import numpy as np

from constants import (
    MU_EARTH, R_EARTH, J2, OMEGA_EARTH,
    ATMOSPHERE_H0, ATMOSPHERE_RHO0, ATMOSPHERE_H_SCALE, ATMOSPHERE_MAX_ALT,
)


def density(h_km):
    """Piecewise-exponential atmospheric density [kg/m^3]. Zero above 1000 km."""
    h = np.asarray(h_km, dtype=float)
    idx = np.clip(
        np.searchsorted(ATMOSPHERE_H0, h, side="right") - 1,
        0, len(ATMOSPHERE_H0) - 1,
    )
    rho = ATMOSPHERE_RHO0[idx] * np.exp(
        -(h - ATMOSPHERE_H0[idx]) / ATMOSPHERE_H_SCALE[idx]
    )
    return np.where((h >= 0.0) & (h < ATMOSPHERE_MAX_ALT), rho, 0.0)


def accelerations(t, flat_state, cda_over_m, use_j2, use_drag, earth_rotation,
                  thrust_fn=None):
    """Right-hand side for N-satellite propagation. Returns d/dt flat_state.

    If thrust_fn is given, it is called as thrust_fn(t, state) with state
    shaped (N, 6) [rx, ry, rz, vx, vy, vz] and must return (N, 3) ECI thrust
    acceleration in km/s^2, added to the total acceleration.
    """
    N = cda_over_m.size
    state = flat_state.reshape(N, 6)
    r = state[:, 0:3]
    v = state[:, 3:6]

    r_norm = np.linalg.norm(r, axis=1)

    # Central-body gravity (always on)
    a = -MU_EARTH * r / (r_norm**3)[:, None]

    if use_j2:
        z_over_r_sq = (r[:, 2] / r_norm) ** 2
        k = -1.5 * J2 * MU_EARTH * R_EARTH**2 / r_norm**5
        xy_factor = 1.0 - 5.0 * z_over_r_sq
        z_factor = 3.0 - 5.0 * z_over_r_sq
        a[:, 0] += k * r[:, 0] * xy_factor
        a[:, 1] += k * r[:, 1] * xy_factor
        a[:, 2] += k * r[:, 2] * z_factor

    if use_drag:
        altitude = r_norm - R_EARTH
        rho = density(altitude)
        if earth_rotation:
            # omega x r = (0, 0, w) x (x, y, z) = (-w*y, w*x, 0)
            v_rel = v.copy()
            v_rel[:, 0] += OMEGA_EARTH * r[:, 1]
            v_rel[:, 1] -= OMEGA_EARTH * r[:, 0]
        else:
            v_rel = v
        v_rel_norm = np.linalg.norm(v_rel, axis=1)
        # a_SI[m/s^2] = -0.5 * rho[kg/m^3] * (Cd*A/m)[m^2/kg] * |v_SI| * v_SI
        # Convert to km/s^2 when v is in km/s: multiply by 1e3
        # (plugging km/s into v*v drops the result by 1e6, converting m/s^2 -> km/s^2 adds 1e-3,
        #  net factor 1e3).
        drag_coef = -500.0 * rho * cda_over_m * v_rel_norm
        a += drag_coef[:, None] * v_rel

    if thrust_fn is not None:
        a = a + thrust_fn(t, state)

    deriv = np.empty_like(state)
    deriv[:, 0:3] = v
    deriv[:, 3:6] = a
    return deriv.ravel()
