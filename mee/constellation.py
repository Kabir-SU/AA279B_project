"""GPS-like Walker 24/6/1 deployment from one shared LEO parking orbit.

Slot (j, k), j = plane 0..5, k = in-plane 0..3 (Walker T/P/F = 24/6/1):
    Omega_j  = Omega_0 + 60 deg * j
    u_jk     = u_00 + 90 deg * k + 15 deg * j
    ell_jk   = Omega_j + u_jk          (circular orbit: mean longitude = Omega + u)
Omega_0 and u_00 are set by the reference trajectory: slot (0, 0) departs
immediately on the minimum-time spiral. All targets are absolute and stated at
the common operational epoch T_ops (propagated with final-orbit J2 rates).

Planes j >= 1 need Omega_j - Omega_0 - 360 deg (negative) of extra nodal
regression, obtained (to first order for free) by waiting at LEO, where the
J2 regression is ~3.4 deg/day faster than at GPS altitude.
"""

import numpy as np

from constants import R_EARTH, DAY_TO_SEC
from mee import mee, averaged as av

# Mission parameters (spacecraft/thruster as in scenarios/raan_phasing.py)
PARK_ALT = 500.0
INC = np.deg2rad(55.0)
A_GPS = 26560.0
T_SATS, P_PLANES, F_PHASE = 24, 6, 1
M0 = 1200.0
CD = 2.2
AREA = 30.0                     # m^2 mean projected area (20 kW sun-tracking arrays)
SC = av.Spacecraft.from_power(20e3, 0.65, 3300.0, cd_area=CD * AREA)
JD0 = 2461406.5                                   # 2027-01-01 00:00 UTC
RAAN0 = 0.0


def y_parking():
    x = mee.coe_to_mee(R_EARTH + PARK_ALT, 0.0, INC, RAAN0, 0.0, 0.0)
    return np.array([*x[:5], 0.0, M0, 0.0])


def raan_of(y):
    return np.arctan2(y[..., 4], y[..., 3])


def regression_rates():
    """(Omega_dot LEO, Omega_dot GPS, ell_dot LEO, ell_dot GPS) [rad/s]."""
    out = []
    for a in (R_EARTH + PARK_ALT, A_GPS):
        x = [np.array([c]) for c in mee.coe_to_mee(a, 0.0, INC, 0.0, 0.0, 0.0)[:5]]
        rd, _, ld = av.j2_rates(*x)
        out.append((rd[0], ld[0]))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def raan_offset(j):
    """Required extra regression for plane j relative to the reference [rad], <= 0."""
    d = (360.0 * j / P_PLANES) % 360.0
    return np.deg2rad(d - 360.0) if d > 0 else 0.0


def wait_guess(j, branch=0):
    """Wait time [s] so differential J2 regression supplies plane j's RAAN offset."""
    rl, rg, _, _ = regression_rates()
    return (raan_offset(j) - 2 * np.pi * branch) / (rl - rg)


def phase_offset_wait(k):
    """Extra wait [s] that adds +90 deg * k of in-plane phase (LEO outruns GPS)."""
    _, _, ll, lg = regression_rates()
    return (np.pi / 2 * k) / (ll - lg)


def slot_targets(ref_y_end, j, k):
    """Absolute targets at T_ops given the reference sat's state at T_ops."""
    om0 = raan_of(ref_y_end)
    ell00 = ref_y_end[5]
    om = om0 + 2 * np.pi * j / P_PLANES
    ell = ell00 + 2 * np.pi * j / P_PLANES + np.pi / 2 * k + 2 * np.pi * F_PHASE * j / T_SATS
    t = np.tan(0.5 * INC)
    return {"p": A_GPS, "f": 0.0, "g": 0.0, "h": t * np.cos(om), "k": t * np.sin(om),
            "ell": ell}
