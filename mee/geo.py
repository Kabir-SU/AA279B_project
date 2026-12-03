"""GEO SBAS deployment scenario: 10 representative SBAS GEO slots.

Every satellite starts from the same injection orbit at the same epoch (JD0)
and must be geostationary over its station longitude at the common
operational epoch T_ops: e = 0, i = 0, semi-major axis geosynchronous
INCLUDING J2 (A_GEO: mean-longitude rate = Earth rotation, so a station does
not drift during the final coast), mean longitude ell = GMST(T_ops) + lon.

Station longitudes are as of the author's knowledge (late 2025) and should be
checked against the operators' current lists before quoting results.
"""

import numpy as np
from scipy.optimize import brentq

from constants import R_EARTH, DAY_TO_SEC, OMEGA_EARTH
from mee import mee, averaged as av
from mee.constellation import M0, SC, JD0              # same bus and epoch as the GPS case

# name, system, host spacecraft, station longitude [deg east]
SATS = [
    ("WAAS-117W", "WAAS", "Eutelsat 117 West B", -117.0),
    ("WAAS-125W", "WAAS", "Galaxy 30", -125.0),
    ("WAAS-129W", "WAAS", "SES-15", -129.0),
    ("EGNOS-5W", "EGNOS", "Eutelsat 5 West B", -5.0),
    ("EGNOS-5E", "EGNOS", "SES-5", 5.0),
    ("EGNOS-31E", "EGNOS", "Astra 5B", 31.5),
    ("GAGAN-55E", "GAGAN", "GSAT-8", 55.0),
    ("GAGAN-83E", "GAGAN", "GSAT-10", 83.0),
    ("GAGAN-93E", "GAGAN", "GSAT-15", 93.5),
    ("QZS-3", "QZSS", "QZS-3", 127.0),
]
SYSTEM_COLORS = {"WAAS": "#1f5fa8", "EGNOS": "#e0a100", "GAGAN": "#d1495b", "QZSS": "#2a9d8f"}

# injection orbits: (perigee alt, apogee alt [km], inc, raan, argp [deg]); nu = 0 at t = 0
INJECTIONS = {
    "gto": (250.0, 35786.0, 27.0, 0.0, 178.0),        # standard Cape GTO
    "leo": (500.0, 500.0, 28.5, 0.0, 0.0),            # LEO rideshare-style start
}

GMST_J2000 = np.deg2rad(280.46061837)                 # IAU-82 GMST at JD 2451545.0


def gmst(jd):
    """Greenwich mean sidereal angle [rad], linear in time at OMEGA_EARTH."""
    return GMST_J2000 + OMEGA_EARTH * (np.asarray(jd) - 2451545.0) * DAY_TO_SEC


def _geo_a():
    """Circular equatorial a whose J2 mean-longitude rate equals OMEGA_EARTH."""
    def rate(a):
        z = np.zeros(1)
        return av.j2_rates(np.array([a]), z, z, z, z)[2][0] - OMEGA_EARTH
    return brentq(rate, 42000.0, 42300.0, xtol=1e-9)


A_GEO = _geo_a()


def y_injection(name):
    hp, ha, inc, raan, argp = INJECTIONS[name]
    rp, ra = R_EARTH + hp, R_EARTH + ha
    a, e = 0.5 * (rp + ra), (ra - rp) / (ra + rp)
    p, f, g, h, k, L = mee.coe_to_mee(a, e, np.deg2rad(inc), np.deg2rad(raan), np.deg2rad(argp), 0.0)
    ell = mee.true_to_mean_longitude(f, g, L)
    return np.array([p, f, g, h, k, ell, M0, 0.0])


def targets(lon_deg, t_ops):
    """Absolute targets at T_ops [s]; ell is the inertial mean longitude."""
    ell = gmst(JD0 + t_ops / DAY_TO_SEC) + np.deg2rad(lon_deg)
    return {"p": A_GEO, "f": 0.0, "g": 0.0, "h": 0.0, "k": 0.0, "ell": float(ell)}


def longitude(y, t):
    """Sub-satellite mean longitude [deg east, -180..180] of state y at time t [s]."""
    lon = np.asarray(y)[..., 5] - gmst(JD0 + np.asarray(t) / DAY_TO_SEC)
    return np.rad2deg((lon + np.pi) % (2 * np.pi) - np.pi)
