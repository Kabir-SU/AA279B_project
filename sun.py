"""Low-precision Sun ephemeris + cylindrical Earth-shadow test.

sun_direction_eci(jd) returns the unit vector from Earth to the Sun, expressed
in the mean-of-date equatorial frame — accurate to ~0.01° (Vallado 4e, Alg. 29),
which is plenty for shadow / illumination decisions.

in_earth_shadow(r, sun_hat) performs a cylindrical Earth-shadow test: the
spacecraft is in shadow iff it is on the anti-sun side AND its perpendicular
distance from the Sun-Earth line is less than R_EARTH. Ignores penumbra (<1%).
"""

import numpy as np

from constants import R_EARTH


def sun_direction_eci(jd):
    """Return a (3,) unit vector pointing from Earth to the Sun in ECI (MOD).

    jd : Julian Date (UT1; UT1 ≈ TDB at this precision).
    """
    T = (jd - 2451545.0) / 36525.0                          # Julian centuries from J2000

    lam_M_deg = (280.460 + 36000.771 * T) % 360.0           # mean longitude [deg]
    M_deg = 357.5277233 + 35999.05034 * T                   # mean anomaly [deg]
    M = np.deg2rad(M_deg)

    lam_ecl_deg = (lam_M_deg
                   + 1.914666471 * np.sin(M)
                   + 0.019994643 * np.sin(2.0 * M))         # ecliptic longitude [deg]
    eps_deg = 23.439291 - 0.0130042 * T                     # obliquity [deg]

    lam_ecl = np.deg2rad(lam_ecl_deg)
    eps = np.deg2rad(eps_deg)

    return np.array([
        np.cos(lam_ecl),
        np.cos(eps) * np.sin(lam_ecl),
        np.sin(eps) * np.sin(lam_ecl),
    ])


def in_earth_shadow(r_eci_km, sun_hat):
    """True if the point r is inside Earth's cylindrical anti-sun shadow."""
    dot = float(np.dot(r_eci_km, sun_hat))
    if dot >= 0.0:
        return False                                         # sunward hemisphere
    perp = r_eci_km - dot * sun_hat
    return float(np.linalg.norm(perp)) < R_EARTH
