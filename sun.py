"""Low-precision Sun ephemeris + cylindrical Earth-shadow test.

Taken from the `kabir` branch (commit b78ea74) unchanged apart from using
the named JD_J2000 constant. It plugs into `lowthrust/control.py` directly: every law
there takes a `sun_direction` callable, so a scenario passes
`lambda t: sun_direction_eci(jd0 + t / DAY_TO_SEC)` instead of accepting the
fixed +x Sun, which is wrong by up to 60 degrees over a transfer long enough
for the Earth to move that far around its orbit.

sun_direction_eci(jd) returns the unit vector from Earth to the Sun, expressed
in the mean-of-date equatorial frame — accurate to ~0.01° (Vallado 4e, Alg. 29),
which is plenty for shadow / illumination decisions.

in_earth_shadow(r, sun_direction) performs a cylindrical Earth-shadow test: the
spacecraft is in shadow iff it is on the anti-sun side AND its perpendicular
distance from the Sun-Earth line is less than R_EARTH. Ignores penumbra (<1%).
"""

import numpy as np
from constants import JD_J2000, R_EARTH


def sun_direction_eci(jd):
    """Return a (3,) unit vector pointing from Earth to the Sun in ECI (MOD).

    jd : Julian Date (UT1; UT1 ≈ TDB at this precision).
    """
    T = (jd - JD_J2000) / 36525.0                          # Julian centuries from J2000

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


def in_earth_shadow(r_eci_km, sun_direction, R_e=R_EARTH):
    """True if the point r is inside Earth's cylindrical anti-sun shadow.

    `sun_direction` need not be normalised; it is normalised here. The
    projection is meaningless otherwise, and silently so -- a Sun vector of
    length 2 reports a shadowed point as sunlit rather than raising.
    """
    sun = np.asarray(sun_direction, dtype=float)
    sun = sun / np.linalg.norm(sun)
    along = float(np.dot(r_eci_km, sun))
    if along >= 0.0:
        return False                                         # sunward hemisphere
    perp = np.asarray(r_eci_km, dtype=float) - along * sun
    return float(np.linalg.norm(perp)) < R_e
