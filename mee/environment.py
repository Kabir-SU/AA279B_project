"""Sun / eclipse and trapped-radiation dose models.

Eclipse: smooth logistic shadow function of Aziz et al. as written in
Shannon (2024) Eqs. 22-25. I -> 1 in sunlight, I -> 0 in umbra.

Dose: daily dose rate in a silicon target vs altitude, digitized by eye from
Badavi (2013, Acta Astronautica 83:18-26) Fig. 11 (AP8/AE8 trapped p+/e- plus
GCR, equatorial plane, solar-quiet). Anchored to the values quoted in the
text: 5 g/cm^2 Al shell = 50 rad/day at 3000 km and 1 rad/day at 20 000 km.
APPROXIMATE (a hand digitization of a log-log plot, roughly +/-factor 2), and
altitude-only: the curve is used for every latitude, which over-estimates
inner-belt dose for a 55 deg orbit.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from constants import R_EARTH, DAY_TO_SEC
from sun import sun_direction_eci

AU_KM = 149597870.7
R_SUN_KM = 695700.0

# Aziz logistic sharpness [1/rad] and shadow-cone multiplier.
C_S = 289.78
C_T = 1.0


def sun_position_eci(jd):
    """Sun position from Earth [km], shape (..., 3). Distance fixed at 1 AU."""
    u = np.asarray(sun_direction_eci(np.asarray(jd, dtype=float)))
    return AU_KM * np.moveaxis(u, 0, -1)


def illumination(r_sc, r_sun):
    """Logistic illumination factor in [0, 1] (Shannon Eqs. 22-25).

    r_sc  : spacecraft position from Earth, (..., 3) [km]
    r_sun : Sun position from Earth, broadcastable to r_sc [km]
    """
    r_sun_sc = r_sun - r_sc                                  # Sun w.r.t. spacecraft
    r_b = -r_sc                                              # Earth w.r.t. spacecraft
    d_sun = np.linalg.norm(r_sun_sc, axis=-1)
    d_b = np.linalg.norm(r_b, axis=-1)
    a_sr = np.arcsin(R_SUN_KM / d_sun)
    a_br = np.arcsin(np.minimum(R_EARTH / d_b, 1.0))
    cos_d = np.sum(r_b * r_sun_sc, axis=-1) / (d_b * d_sun)
    a_d = np.arccos(np.clip(cos_d, -1.0, 1.0))
    x = C_S * (a_d - C_T * (a_sr + a_br))
    return 0.5 * (1.0 + np.tanh(0.5 * x))                    # = 1/(1+exp(-x)), overflow-safe


def sunlit_arc(p, f, g, h, k, sun_hat):
    """Sunlit arc of a near-circular orbit in true longitude: (start, length).

    Why not sample Shannon's Eq. 25 logistic: with c_s ~ 290/rad it is a step
    at the resolution of a 120-point grid; the sampled duty jumps whenever an
    edge crosses a node, which is not smooth in time or in the decision
    variables and was measured to cause tens of degrees of mean-longitude
    error over a LEO->MEO spiral. Grid-cell overlap weights fix the bias but
    still kink at every node crossing. So the thrust integral is taken over
    the sunlit arc itself (Gauss-Legendre in averaged.rhs), with edges from
    the analytic cylindrical shadow: centre at the in-plane anti-Sun
    longitude L_c, half-width phi, cos(phi) = sqrt(1 - (R/r)^2)/cos(beta),
    r evaluated at L_c. The cylinder edge is the point-Sun (mid-penumbra)
    edge, i.e. the Eq. 25 logistic midpoint with c_t = 0.

    p..k : (B, 1);  sun_hat : (B, 3).  Returns start (B,), length (B,) [rad].
    """
    s2 = 1.0 + h * h + k * k
    fh = np.concatenate([1 - k * k + h * h, 2 * h * k, -2 * k], axis=1) / s2
    gh = np.concatenate([2 * h * k, 1 + k * k - h * h, 2 * h], axis=1) / s2
    wh = np.concatenate([2 * k, -2 * h, 1 - h * h - k * k], axis=1) / s2
    sin_b = np.sum(sun_hat * wh, axis=1)
    cos_b = np.sqrt(np.maximum(1.0 - sin_b * sin_b, 1e-300))
    L_c = np.arctan2(-np.sum(sun_hat * gh, axis=1), -np.sum(sun_hat * fh, axis=1))
    r_c = p[:, 0] / (1.0 + f[:, 0] * np.cos(L_c) + g[:, 0] * np.sin(L_c))
    c = np.sqrt(np.maximum(1.0 - (R_EARTH / r_c) ** 2, 0.0)) / cos_b
    phi = np.arccos(np.minimum(c, 1.0))                     # 0 when no eclipse
    return L_c + phi, 2.0 * np.pi - 2.0 * phi


# ---- Badavi Fig. 11 digitization: (altitude km, rad(Si)/day) --------------
_ALT = np.array([200, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000,
                 7000, 10000, 13000, 16000, 20000, 25000, 30000, 36000, 45000,
                 55000, 70000], dtype=float)
_DOSE_5GCM2 = np.array([6e-4, 8e-4, 2e-3, 1e-2, 1e-1, 5e-1, 5.0, 20.0, 50.0,
                        40.0, 20.0, 4.0, 0.6, 0.6, 0.9, 1.0, 0.8, 0.3, 0.1,
                        1e-2, 3e-3, 3e-3])
_DOSE_THIN = np.array([1e-3, 2e-3, 5e-3, 5e-2, 1e1, 1e3, 5e3, 1e4, 3e4, 5e4,
                       6e4, 8e4, 1e5, 1.5e5, 2.5e5, 3e5, 2.5e5, 1e5, 3e4,
                       1e3, 1e1, 1e-2])
_CURVES = {"5gcm2": _DOSE_5GCM2, "thin": _DOSE_THIN}

# Fine log-log lookup table built once from a PCHIP fit (np.interp is far
# cheaper than evaluating PCHIP inside the dynamics).
_LOG_ALT_GRID = np.linspace(np.log10(_ALT[0]), np.log10(_ALT[-1]), 4000)
_TABLES = {name: PchipInterpolator(np.log10(_ALT), np.log10(d))(_LOG_ALT_GRID)
           for name, d in _CURVES.items()}


def dose_rate(alt_km, shield="5gcm2"):
    """Dose rate [rad(Si)/s] at altitude [km]. Clamped outside 200-70 000 km."""
    x = np.log10(np.clip(alt_km, _ALT[0], _ALT[-1]))
    return 10.0 ** np.interp(x, _LOG_ALT_GRID, _TABLES[shield]) / DAY_TO_SEC


def dose_points(shield="5gcm2"):
    return _ALT.copy(), _CURVES[shield].copy()
