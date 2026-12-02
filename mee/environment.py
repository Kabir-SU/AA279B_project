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
