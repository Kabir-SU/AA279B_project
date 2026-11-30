"""Impulsive counterpart to planner.py, following Apa et al.'s Algorithms 1 and 2.

This module deliberately mirrors `planner.py` function for function so the two
propulsion regimes can be compared on one architecture. The three-phase
thrust-drift-thrust decomposition, the RAAN-matching drift time, the drag
compensation during drift, and the drift-orbit optimization are all Apa's. Only
the powered arcs differ: `planner.algorithm_1` flies an averaged, many-revolution
Edelbaum spiral, while `algorithm_1` here flies a patched-conic impulsive
transfer with the plane change split optimally between burns.

Keeping the architecture fixed and swapping only the powered arc is what makes
the comparison a comparison. Differences in the result are then attributable to
the propulsion model rather than to two unrelated mission designs.

The impulsive case differs from the low-thrust case in three ways that matter
and are not hidden:

* Powered arcs are effectively instantaneous -- hours against weeks -- so the
  RAAN drift accumulated *during* a transfer is a small correction rather than
  a design mechanism, and eclipse availability does not enter at all.
* Delta-v does not depend on spacecraft mass, so Apa's mass-dependent cost
  arrays collapse in one dimension. Mass still enters the drift-phase drag
  compensation and the propellant accounting.
* An impulsive plane change can alter RAAN directly, by burning away from the
  relative node. Algorithm 2 here does not use that freedom, exactly as Apa's
  does not: the transfers change (a, i) and the drift supplies RAAN. That keeps
  the baseline comparable. `deployment.py` explores the general case.

References
----------
Apa, Hudson, and Romano, "Low-Thrust Propulsion and Drift Orbit Optimization
for Multi-Client Servicing Missions in Low Earth Orbit," Algorithms 1 and 2 and
Problem 2.
Impulsive transfer geometry is standard; see docs/impulsive_deployment_findings.md
for the reading that supports it, which is not among the supplied papers.
"""

from dataclasses import dataclass

import numpy as np
from astro import secular_rates
from constants import G0, J2, MU_EARTH, R_EARTH
from maneuver import Transfer, best_transfer, propellant_for


def _leg_node_drift(
    transfer: Transfer, inc_start: float, turns_before: float, mu: float, R_e: float
) -> float:
    """Secular J2 RAAN drift accumulated on the coast legs of a transfer [rad].

    Each coast runs on an ellipse whose semi-latus rectum, not its semimajor
    axis, sets the precession rate, and whose inclination is whatever the burns
    so far have produced. Over the hours an impulsive transfer lasts this is a
    fraction of a degree, but it is the same fraction of a degree that
    `deployment.calibrate_transfer` has to measure and remove, so it belongs in
    the plan rather than in the residual.
    """
    radii = transfer.radii
    drift = 0.0
    inclination = inc_start + turns_before
    for leg, duration in enumerate(transfer.durations(mu)):
        r_a, r_b = radii[leg], radii[leg + 1]
        a = 0.5 * (r_a + r_b)
        e = abs(r_b - r_a) / (r_a + r_b)
        p = a * (1.0 - e * e)
        n = np.sqrt(mu / a**3)
        drift += -1.5 * J2 * n * (R_e / p) ** 2 * np.cos(inclination) * duration
        inclination += transfer.turns[leg + 1] if leg + 1 < len(transfer.turns) else 0.0
    return float(drift)


def algorithm_1(
    t_i,
    a_i,
    a_f,
    i_i,
    i_f,
    Omega_i,
    m_i,
    I_sp,
    mu=MU_EARTH,
    R_e=R_EARTH,
    r_b_max=None,
    *,
    return_details=False,
):
    """Impulsive transfer (a_i, i_i) -> (a_f, i_f) between circular orbits.

    The impulsive analogue of `planner.algorithm_1`, with the same signature
    ordering and the same three return values, so the two can be swapped. The
    plane change |i_f - i_i| is split optimally between the burns; RAAN is not
    targeted, and the returned Delta_Omega is the J2 drift the transfer
    accumulates on the way, which is Apa's convention.

    Arguments the low-thrust version needs and this one does not -- maximum
    thrust, eclipse availability, atmospheric parameters, discretization count
    -- are absent rather than ignored: an impulsive arc has no duty cycle and
    spends no appreciable time in the atmosphere.

    Parameters
    ----------
    t_i : float
        Initial epoch [s]. Carried through for signature parity.
    a_i, a_f : float
        Initial and final semimajor axes [km].
    i_i, i_f : float
        Initial and final inclinations [rad].
    Omega_i : float
        Initial RAAN [rad].
    m_i : float
        Initial spacecraft mass [kg].
    I_sp : float
        Specific impulse [s].
    r_b_max : float, optional
        Cap on the intermediate apoapsis of a bielliptic transfer. None
        considers only the Hohmann transfer. A cap is mandatory when set,
        because with a plane change the bielliptic cost falls monotonically
        toward a finite limit as the intermediate apoapsis grows.

    Returns
    -------
    Delta_V : float
        Total velocity increment [km/s].
    Delta_t : float
        Transfer duration [s].
    Delta_Omega : float
        Accumulated secular J2 RAAN change over the transfer [rad].
    details : dict, optional
        Appended when return_details=True: the Transfer, final mass, and
        propellant.
    """
    if a_i == a_f and i_i == i_f:
        result = (0.0, 0.0, 0.0)
        if return_details:
            return (*result, {"transfer": None, "m_f": m_i, "propellant": 0.0})
        return result

    transfer = best_transfer(a_i, a_f, abs(i_f - i_i), r_b_max, mu)
    drift = _leg_node_drift(transfer, min(i_i, i_f), transfer.turns[0], mu, R_e)
    propellant = propellant_for(transfer.total_dv, m_i, I_sp)
    result = (transfer.total_dv, transfer.tof, drift)
    if return_details:
        return (
            *result,
            {
                "transfer": transfer,
                "m_f": m_i - propellant,
                "propellant": propellant,
                "t_f": t_i + transfer.tof,
                "Omega_f": Omega_i + drift,
            },
        )
    return result


def algorithm_2(
    t_i,
    a_i,
    a_f,
    i_i,
    i_f,
    Omega_i,
    m_i,
    I_sp,
    rho_0,
    H_0,
    C_D,
    S,
    Omega_c_i,
    a_D,
    i_D,
    mu=MU_EARTH,
    R_e=R_EARTH,
    r_b_max=None,
    *,
    return_details=False,
):
    """Impulsive thrust-drift-thrust transfer with RAAN matching.

    The impulsive analogue of `planner.algorithm_2`, following Apa's Algorithm 2
    step for step: leg 1 raises the spacecraft to the drift orbit, differential
    secular J2 precession between the drift orbit and the target plane supplies
    the RAAN change, and leg 3 inserts. The drift time follows from the RAAN gap
    and the relative nodal rate, with the same wrap convention as the low-thrust
    version, and the drift leg pays a constant-acceleration drag compensation.

    Drift parameters are inputs here; `optimize_drift_orbit` chooses them.

    Returns
    -------
    Delta_V : float
        Total velocity increment including drift drag compensation [km/s].
    ToF : float
        Total duration of the three phases [s].
    details : dict, optional
        Appended when return_details=True: per-phase delta-v and durations,
        the two Transfer objects, and the propellant.
    """
    # 1: initial orbit -> drift orbit
    Delta_V_1, Delta_t_1, Delta_Omega_1, leg1 = algorithm_1(
        t_i,
        a_i,
        a_D,
        i_i,
        i_D,
        Omega_i,
        m_i,
        I_sp,
        mu,
        R_e,
        r_b_max,
        return_details=True,
    )
    m_D = leg1["m_f"]

    # 2: drift orbit -> final orbit
    Delta_V_3, Delta_t_3, Delta_Omega_3, leg3 = algorithm_1(
        t_i + Delta_t_1,
        a_D,
        a_f,
        i_D,
        i_f,
        Omega_i + Delta_Omega_1,
        m_D,
        I_sp,
        mu,
        R_e,
        r_b_max,
        return_details=True,
    )

    Omega_dot_D = secular_rates(a_D, 0.0, i_D)[0]
    Omega_dot_c = secular_rates(a_f, 0.0, i_f)[0]

    # 3
    Delta_Omega_S = Omega_i + Delta_Omega_1 + Delta_Omega_3
    Delta_Omega_c = Omega_c_i + Omega_dot_c * (Delta_t_1 + Delta_t_3)

    # 4: select the RAAN wrap in the direction of relative precession
    rate = Omega_dot_D - Omega_dot_c
    gap = Delta_Omega_c - Delta_Omega_S
    if rate == 0.0:
        return (np.inf, np.inf, {}) if return_details else (np.inf, np.inf)
    Delta_t_2 = (
        (gap % (2 * np.pi)) / rate if rate > 0 else -((-gap) % (2 * np.pi)) / rate
    )

    # 6-7: drag compensation over the drift, as in planner.algorithm_2
    f_d_2 = S * rho_0 * C_D / 2 * mu / (a_D * m_D) * np.exp(-(a_D - R_e) / H_0)
    Delta_V_2 = f_d_2 * Delta_t_2

    Delta_V = Delta_V_1 + Delta_V_2 + Delta_V_3
    ToF = Delta_t_1 + Delta_t_2 + Delta_t_3
    if return_details:
        propellant = propellant_for(Delta_V, m_i, I_sp)
        return (
            Delta_V,
            ToF,
            {
                "leg1": leg1,
                "leg3": leg3,
                "delta_v": (Delta_V_1, Delta_V_2, Delta_V_3),
                "durations": (Delta_t_1, Delta_t_2, Delta_t_3),
                "propellant": propellant,
                "m_f": m_i - propellant,
            },
        )
    return Delta_V, ToF


@dataclass
class DriftOrbit:
    """Solution of Apa's Problem 2 for one transfer."""

    a_D: float
    i_D: float
    delta_v: float
    tof: float
    feasible: bool

    def summary(self) -> str:
        state = "" if self.feasible else "  [INFEASIBLE: no drift orbit meets ToF_max]"
        return (
            f"a_D={self.a_D - R_EARTH:7.1f} km alt, i_D={np.rad2deg(self.i_D):6.2f} deg, "
            f"dV={self.delta_v * 1000:7.1f} m/s, ToF={self.tof / 86400:6.2f} d{state}"
        )


def optimize_drift_orbit(
    t_i,
    a_i,
    a_f,
    i_i,
    i_f,
    Omega_i,
    m_i,
    I_sp,
    rho_0,
    H_0,
    C_D,
    S,
    Omega_c_i,
    tof_max,
    a_D_bounds,
    i_D_bounds,
    mu=MU_EARTH,
    R_e=R_EARTH,
    r_b_max=None,
    samples=(40, 25),
) -> DriftOrbit:
    """Apa's Problem 2: minimize delta-v over (a_D, i_D) subject to a ToF cap.

        min_{a_D, i_D} Delta_V   s.t.   a_D,min <= a_D <= a_D,max
                                        i_D,min <= i_D <= i_D,max
                                        ToF <= ToF_max

    Solved by a grid scan rather than a gradient method. The drift time carries
    a modulo in the RAAN gap, so the cost surface is discontinuous wherever the
    required wait rolls over a full revolution of relative precession, and a
    local method started off that cliff converges to the wrong branch. The grid
    is coarse but global; sweeping tof_max then traces the Pareto front.
    """
    a_grid = np.linspace(a_D_bounds[0], a_D_bounds[1], samples[0])
    i_grid = np.linspace(i_D_bounds[0], i_D_bounds[1], samples[1])
    best = DriftOrbit(np.nan, np.nan, np.inf, np.inf, False)
    for a_D in a_grid:
        for i_D in i_grid:
            delta_v, tof = algorithm_2(
                t_i,
                a_i,
                a_f,
                i_i,
                i_f,
                Omega_i,
                m_i,
                I_sp,
                rho_0,
                H_0,
                C_D,
                S,
                Omega_c_i,
                a_D,
                i_D,
                mu,
                R_e,
                r_b_max,
            )
            if not np.isfinite(delta_v) or tof > tof_max:
                continue
            if delta_v < best.delta_v:
                best = DriftOrbit(
                    float(a_D), float(i_D), float(delta_v), float(tof), True
                )
    return best


def propellant(delta_v, m_i, I_sp):
    """Propellant [kg] for a total delta-v [km/s]; thin wrapper for parity."""
    return propellant_for(delta_v, m_i, I_sp)


def rocket_equation_mass(delta_v, m_i, I_sp):
    """Final mass [kg] after expending delta_v [km/s]."""
    return m_i * np.exp(-delta_v * 1000.0 / (I_sp * G0))
