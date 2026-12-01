"""Averaged low-thrust planning following Apa et al.'s Algorithms 1 and 2.

Powered arcs use the extended Edelbaum formulation, not Cartesian shooting or
feedback control. Scenario callbacks such as make_command() are implementation
adapters that turn these profiles into ECI thrust commands; they are not
textbook functions or part of the planner's optimality assumptions.
"""

import numpy as np
from constants import G0, J2, MU_EARTH, R_EARTH
from scipy.optimize import minimize


def circularization_weight(state, direction, sun_direction):
    """Throttle weight for eccentricity-reducing, perigee-raising thrust.

    This is a heuristic execution refinement, not part of Apa's algorithms.
    It preserves steering and never increases thrust above the nominal value.
    Activation uses the sufficient condition rp*|sin(beta_sun)| >= R_E:
    even the periapsis-radius circle in the current plane clears the shadow.
    This guarantees illumination of the osculating ellipse, conservatively.
    Rates below are the thrust contributions from Gauss/eccentricity-vector
    dynamics for unit acceleration; gravity and drag are not differentiated.
    """
    r, v = state[:3], state[3:6]
    radius = np.linalg.norm(r)
    h = np.cross(r, v)
    eccentricity_vector = ((v @ v - MU_EARTH / radius) * r - (r @ v) * v) / MU_EARTH
    e = np.linalg.norm(eccentricity_vector)
    a = 1 / (2 / radius - v @ v / MU_EARTH)
    sun = np.asarray(sun_direction) / np.linalg.norm(sun_direction)
    clearance = a * (1 - e) * abs(h @ sun) / np.linalg.norm(h) - R_EARTH
    if a <= 0 or e >= 1 or clearance < 0:
        return 1.0  # Keep the original planner command until fully illuminated.
    if e < 1e-4:
        return 1.0
    direction = np.asarray(direction) / np.linalg.norm(direction)
    e_vector_rate = (
        2 * (v @ direction) * r - (r @ direction) * v - (r @ v) * direction
    ) / MU_EARTH
    e_rate = eccentricity_vector @ e_vector_rate / e
    a_rate = 2 * a * a / MU_EARTH * (v @ direction)
    perigee_rate = (1 - e) * a_rate - a * e_rate
    weight = np.clip(-e_rate * np.linalg.norm(v) / 2, 0, 1) if perigee_rate > 0 else 0.0
    # Fade out near circularity instead of switching abruptly at the tolerance.
    strength = np.clip((e - 1e-4) / 1e-3, 0, 1) * np.clip(clearance / 100.0, 0, 1)
    return float(1 - strength + strength * weight)


def make_w_ecl(sun_vector_eci, R_e=R_EARTH):
    """Create Sumanth's circular-orbit, cylindrical-shadow sunlight model.

    Use the same ECI frame for the Sun and orbit, km for radii, radians for
    angles, and define the calendar epoch inside sun_vector_eci.
    The returned callback w_ecl(t, a, i, Omega) gives 1 - eclipse_fraction:
    1 means full sunlight. This averages availability over an orbit; it does
    not locate instantaneous eclipse entry/exit or model penumbra.

    References
    ----------
    Sumanth R M, "Computation of Eclipse Time for Low-Earth Orbiting Small
    Satellites," Eqs. (5), (7), (10)-(13).
    """

    def w_ecl(t, a, i, Omega):
        sun = np.asarray(sun_vector_eci(t), dtype=float)
        sun = sun / np.linalg.norm(sun)
        normal = np.array(
            [np.sin(i) * np.sin(Omega), -np.sin(i) * np.cos(Omega), np.cos(i)]
        )
        sin_beta = np.clip(normal @ sun, -1.0, 1.0)
        ratio = R_e / a
        if abs(sin_beta) >= ratio:
            return 1.0
        argument = np.sqrt(1 - ratio**2) / np.sqrt(1 - sin_beta**2)
        return float(1 - np.arccos(np.clip(argument, 0, 1)) / np.pi)

    return w_ecl


def algorithm_1(
    t_i,
    a_i,
    a_f,
    i_i,
    i_f,
    Omega_i,
    m_i,
    I_sp,
    T_max,
    rho_0,
    H_0,
    C_D,
    S,
    N,
    w_ecl,
    mu=MU_EARTH,
    R_e=R_EARTH,
    *,
    return_details=False,
):
    """Estimate an averaged Edelbaum transfer (a_i, i_i) -> (a_f, i_f).

    Follows Apa et al.'s Algorithm 1: quasi-circular orbit geometry with
    maximum thrust when available, mass depletion, averaged eclipse/drag
    timing corrections, and secular J2 RAAN drift. This is a preliminary
    minimum-time approximation, not a constrained trajectory optimization.

    The beta profile is the out-of-plane yaw angle relative to tangential
    thrust. Executing it requires local-frame to ECI conversion and normal
    thrust sign reversals over each revolution (Edelbaum/Gauss steering).
    Those operations, including the choice to use planned RAAN for switching,
    belong to scenario callbacks such as make_command(), not this algorithm.
    Final orbital phase and eccentricity are not independently targeted.

    Parameters
    ----------
    t_i : float
        Initial epoch [s].
    a_i, a_f : float
        Initial and final semimajor axes [km].
    i_i, i_f : float
        Initial and final inclinations [rad].
    Omega_i : float
        Initial right ascension of the ascending node (RAAN) [rad].
    m_i : float
        Initial spacecraft mass [kg].
    I_sp : float
        Specific impulse [s].
    T_max : float
        Maximum thrust [N].
    rho_0 : float
        Atmospheric density normalization in rho = rho_0*exp(-altitude/H_0)
        [kg/km^3]. Set to zero to neglect drag.
    H_0 : float
        Atmospheric scale height [km].
    C_D : float
        Dimensionless drag coefficient.
    S : float
        Reference drag area [km^2].
    N : int
        Number of transfer discretization points; at least two.
    w_ecl : callable
        Function (t, a, i, Omega) returning the orbit-averaged fraction
        available for thrusting, in (0, 1]. Use 1 for continuous sunlight.
    mu : float, optional
        Central-body gravitational parameter [km^3/s^2].
    R_e : float, optional
        Central-body equatorial radius [km].
    return_details : bool, keyword-only
        Append a dictionary of phase/profile arrays without changing the calculation.

    Returns
    -------
    Delta_V_f : float
        Edelbaum characteristic velocity increment [km/s]. Drag changes the
        estimated duration; it does not add a separate loss to this value.
    Delta_t : float
        Transfer duration, including eclipse and drag effects [s].
    Delta_Omega : float
        Accumulated, unwrapped J2 RAAN change [rad].
    details : dict, optional
        Appended when return_details=True: arrays t [absolute seconds], a [km],
        i and Omega [rad], m [kg], and beta [rad].

    References
    ----------
    Apa, Hudson, and Romano, "Low-Thrust Propulsion and Drift Orbit
    Optimization for Multi-Client Servicing Missions in Low Earth Orbit,"
    Algorithm 1.
    Kluever, "Using Edelbaum's Method to Compute Low-Thrust Transfers with
    Earth-Shadow Eclipses."
    Kluever, "Low-Thrust Trajectory Optimization Using Orbital Averaging and
    Control Parameterization," in Spacecraft Trajectory Optimization,
    edited by Conway, Chapter 5 (textbook background).
    """

    if a_i == a_f and i_i == i_f:
        result = (0.0, 0.0, 0.0)
        return (
            (
                *result,
                {
                    "t": np.array([t_i]),
                    "a": np.array([a_i]),
                    "i": np.array([i_i]),
                    "Omega": np.array([Omega_i]),
                    "m": np.array([m_i]),
                    "beta": np.array([0.0]),
                },
            )
            if return_details
            else result
        )

    # 1
    V_i = np.sqrt(mu / a_i)
    V_f = np.sqrt(mu / a_f)
    Delta_i = i_f - i_i
    f_t = T_max / m_i / 1000.0

    # 2
    Delta_V_f = np.sqrt(V_i**2 + V_f**2 - 2 * V_i * V_f * np.cos(np.pi / 2 * Delta_i))

    # 3: Use the steering magnitude; step 10 applies the inclination sign.
    beta_0 = np.arctan2(
        np.sin(np.pi / 2 * abs(Delta_i)),
        V_i / V_f - np.cos(np.pi / 2 * Delta_i),
    )

    # 4
    t_f = Delta_V_f / f_t + t_i
    Delta_t = (t_f - t_i) / (N - 1)

    t = np.zeros(N)
    Delta_V = np.zeros(N)
    a = np.zeros(N)
    V = np.zeros(N)
    i = np.zeros(N)
    beta = np.zeros(N)
    Omega = np.zeros(N)
    m = np.zeros(N)

    # 5–12
    for k in range(N):
        t[k] = t_i + k * Delta_t  # 6
        Delta_V[k] = (t[k] - t_i) * f_t  # 7

        a[k] = mu / (  # 8
            V_i**2 + Delta_V[k] ** 2 - 2 * V_i * Delta_V[k] * np.cos(beta_0)
        )

        V[k] = np.sqrt(mu / a[k])  # 9

        i[k] = i_i + 2 * np.sign(Delta_i) / np.pi * (  # 10
            np.arctan2((Delta_V[k] - V_i * np.cos(beta_0)), (V_i * np.sin(beta_0)))
            + np.pi / 2
            - beta_0
        )

        beta[k] = np.arctan2(  # 11
            V_i * np.sin(beta_0), (V_i * np.cos(beta_0) - Delta_V[k])
        )

    # 13
    Omega[0] = Omega_i
    m[0] = m_i

    # 14–23
    for j in range(N - 1):
        w = w_ecl(t[j], a[j], i[j], Omega[j])  # 15

        m[j + 1] = m[j] * np.exp(  # 16
            -(Delta_V[j + 1] - Delta_V[j]) / (I_sp * G0 / 1000.0)
        )

        m_bar = (m[j] + m[j + 1]) / 2  # 17

        f_d = (
            S
            * rho_0
            * C_D
            / 2
            * 0.5
            * (  # 18
                V[j] ** 2 / m[j] * np.exp(-(a[j] - R_e) / H_0)
                + V[j + 1] ** 2 / m[j + 1] * np.exp(-(a[j + 1] - R_e) / H_0)
            )
        )

        f_t_j = T_max / m_bar / 1000.0 - f_d * np.cos(  # 19
            (beta[j] + beta[j + 1]) / 2
        )

        # Drag can exceed what the thruster delivers along track, and eclipse
        # can leave no sunlit arc at all. Either way the next step's duration
        # is not merely large, it is negative or infinite, and the transfer
        # does not exist. Returning that silently puts a nonsense duration
        # into a cost array that nothing downstream re-checks.
        if not f_t_j > 0 or not w > 0:
            raise ValueError(
                f"No net along-track acceleration at step {j}: thrust "
                f"{T_max / m_bar / 1000.0:.3e} km/s^2 against drag "
                f"{f_d:.3e} km/s^2 with sunlit fraction {w:.3f}. The transfer "
                "is infeasible at this altitude, thrust and duty cycle."
            )

        t[j + 1] = t[j] + (  # 20
            (Delta_V[j + 1] - Delta_V[j]) / (f_t_j * w)
        )

        Omega_dot_j = (  # 21
            -3 / 2 * J2 * np.sqrt(mu / a[j] ** 3) * (R_e / a[j]) ** 2 * np.cos(i[j])
        )

        Omega[j + 1] = Omega[j] + Omega_dot_j * (  # 22
            t[j + 1] - t[j]
        )

    result = (Delta_V_f, t[-1] - t_i, Omega[-1] - Omega_i)
    if return_details:
        return (*result, {"t": t, "a": a, "i": i, "Omega": Omega, "m": m, "beta": beta})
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
    T_max,
    rho_0,
    H_0,
    C_D,
    S,
    N,
    Omega_c_i,
    a_D,
    i_D,
    w_ecl,
    mu=MU_EARTH,
    R_e=R_EARTH,
    *,
    return_details=False,
):
    """Estimate a thrust-drift-thrust transfer with approximate RAAN matching.

    Follows Apa et al.'s Algorithm 2 for specified drift parameters a_D, i_D;
    it does not optimize those parameters. Algorithm 1 supplies the powered
    legs, differential J2 precession supplies the RAAN correction, and the
    drift includes a constant-acceleration drag-compensation estimate.

    This is the non-iterative approximation: leg 3 is evaluated immediately
    after leg 1 using its predicted end mass/RAAN, without shifting the
    eclipse model to the post-drift epoch or including drift fuel depletion
    in leg 3. Final slot phase is not targeted. Equal drift/target nodal
    rates make the drift-time expression singular.

    Parameters
    ----------
    t_i : float
        Initial epoch [s].
    a_i, a_f : float
        Initial and final semimajor axes [km].
    i_i, i_f : float
        Initial and final inclinations [rad].
    Omega_i : float
        Initial spacecraft RAAN [rad].
    m_i : float
        Initial spacecraft mass [kg].
    I_sp : float
        Specific impulse [s].
    T_max : float
        Maximum thrust [N].
    rho_0 : float
        Atmospheric density normalization in rho = rho_0*exp(-altitude/H_0)
        [kg/km^3]. Set to zero to neglect drag.
    H_0 : float
        Atmospheric scale height [km].
    C_D : float
        Dimensionless drag coefficient.
    S : float
        Reference drag area [km^2].
    N : int
        Number of discretization points per thrusting leg; at least two.
    Omega_c_i : float
        Target orbit RAAN at epoch t_i [rad].
    a_D : float
        Drift-orbit semimajor axis [km].
    i_D : float
        Drift-orbit inclination [rad].
    w_ecl : callable
        Function (t, a, i, Omega) returning the orbit-averaged fraction
        available for thrusting, in (0, 1].
    mu : float, optional
        Central-body gravitational parameter [km^3/s^2].
    R_e : float, optional
        Central-body equatorial radius [km].
    return_details : bool, keyword-only
        Append a dictionary of phase/profile arrays without changing the calculation.

    Returns
    -------
    Delta_V : float
        Total velocity increment, including drift drag compensation [km/s].
    ToF : float
        Total duration of the three phases [s].
    details : dict, optional
        Appended when return_details=True: leg1 and leg3 Algorithm 1 profile
        dictionaries and durations=(thrust_1, drift, thrust_3) [s]. The leg3
        time array retains its nominal pre-drift epoch.

    References
    ----------
    Apa, Hudson, and Romano, "Low-Thrust Propulsion and Drift Orbit
    Optimization for Multi-Client Servicing Missions in Low Earth Orbit,"
    Algorithm 2. See algorithm_1 for the Edelbaum/Kluever powered-arc sources.
    """
    # 1: Initial orbit -> drift orbit
    Delta_V_1, Delta_t_1, Delta_Omega_1, leg1 = algorithm_1(
        t_i,
        a_i,
        a_D,
        i_i,
        i_D,
        Omega_i,
        m_i,
        I_sp,
        T_max,
        rho_0,
        H_0,
        C_D,
        S,
        N,
        w_ecl,
        mu,
        R_e,
        return_details=True,
    )

    # Mass after phase 1, needed for the second Algorithm 1 call.
    m_D = m_i * np.exp(-Delta_V_1 / (I_sp * G0 / 1000.0))

    # 2: Drift orbit -> final orbit (paper's non-iterative approximation).
    Delta_V_3, Delta_t_3, Delta_Omega_3, leg3 = algorithm_1(
        t_i + Delta_t_1,
        a_D,
        a_f,
        i_D,
        i_f,
        Omega_i + Delta_Omega_1,
        m_D,
        I_sp,
        T_max,
        rho_0,
        H_0,
        C_D,
        S,
        N,
        w_ecl,
        mu,
        R_e,
        return_details=True,
    )

    Omega_dot_D = -1.5 * J2 * np.sqrt(mu / a_D**3) * (R_e / a_D) ** 2 * np.cos(i_D)
    Omega_dot_c = -1.5 * J2 * np.sqrt(mu / a_f**3) * (R_e / a_f) ** 2 * np.cos(i_f)

    # 3
    Delta_Omega_S = Omega_i + Delta_Omega_1 + Delta_Omega_3
    Delta_Omega_c = Omega_c_i + Omega_dot_c * (Delta_t_1 + Delta_t_3)

    # 4: Select the RAAN wrap in the direction of relative precession.
    rate = Omega_dot_D - Omega_dot_c
    gap = Delta_Omega_c - Delta_Omega_S
    if rate == 0.0:
        # The drift orbit precesses exactly with the target, so it can never
        # close the RAAN gap. Matches impulsive_planner.algorithm_2.
        return (np.inf, np.inf, {}) if return_details else (np.inf, np.inf)
    Delta_t_2 = (
        (gap % (2 * np.pi)) / rate if rate > 0 else -((-gap) % (2 * np.pi)) / rate
    )

    # 5: m_D computed above.
    # 6
    f_d_2 = S * rho_0 * C_D / 2 * mu / (a_D * m_D) * np.exp(-(a_D - R_e) / H_0)

    # 7
    Delta_V_2 = f_d_2 * Delta_t_2
    Delta_V = Delta_V_1 + Delta_V_2 + Delta_V_3
    ToF = Delta_t_1 + Delta_t_2 + Delta_t_3
    if return_details:
        return (
            Delta_V,
            ToF,
            {
                "leg1": leg1,
                "leg3": leg3,
                "durations": (Delta_t_1, Delta_t_2, Delta_t_3),
            },
        )
    return Delta_V, ToF


def optimize_drift_orbit(
    t_i,
    a_i,
    a_f,
    i_i,
    i_f,
    Omega_i,
    m_i,
    I_sp,
    T_max,
    rho_0,
    H_0,
    C_D,
    S,
    N,
    Omega_c_i,
    w_ecl,
    tof_max,
    a_D_bounds,
    i_D_bounds,
    mu=MU_EARTH,
    R_e=R_EARTH,
    samples=(25, 15),
    polish=True,
):
    """Apa et al.'s Problem 2 for the low-thrust case: the drift orbit choice.

        min_{a_D, i_D} Delta_V   s.t.  a_D,min <= a_D <= a_D,max
                                       i_D,min <= i_D <= i_D,max
                                       ToF <= ToF_max

    Apa solves this with fmincon's interior-point method; a grid scan is used
    here because the drift time carries a modulo in the RAAN gap, so the cost
    surface is discontinuous wherever the required wait rolls over a full
    revolution of relative precession, and a local method started on the wrong
    side of that cliff converges to the wrong branch.

    The grid is followed by a Nelder-Mead polish, because grid resolution alone
    is not enough here: the feasible region is extremely narrow. For a typical
    leg the time of flight runs from 70 to 40,000 days across 1.4 degrees of
    i_D, so a scan at 22.5 degrees finds nothing feasible at all and one at 1
    degree still leaves about 10% of the delta-v on the table.

    Set polish=False for the grid-only result. The polish changes the answer
    qualitatively, not just numerically -- it drives each leg onto the ToF cap
    (see docs/impulsive_deployment_findings.md section 7.4) -- so the
    unpolished result has to stay reachable for that comparison to be
    reproducible.

    Returns (a_D, i_D, Delta_V, ToF), with Delta_V infinite when no drift orbit
    inside the bounds meets the time cap.
    """

    def evaluate(a_D, i_D):
        if not (a_D_bounds[0] <= a_D <= a_D_bounds[1]):
            return np.inf, np.inf
        if not (i_D_bounds[0] <= i_D <= i_D_bounds[1]):
            return np.inf, np.inf
        try:
            delta_v, tof = algorithm_2(
                t_i, a_i, a_f, i_i, i_f, Omega_i, m_i, I_sp, T_max,
                rho_0, H_0, C_D, S, N, Omega_c_i, a_D, i_D, w_ecl, mu, R_e,
            )
        except ValueError:
            # Drag beats thrust, or no sunlit arc, at this drift orbit.
            return np.inf, np.inf
        if not np.isfinite(delta_v) or tof <= 0 or tof > tof_max:
            return np.inf, np.inf
        return delta_v, tof

    best = (np.nan, np.nan, np.inf, np.inf)
    for a_D in np.linspace(a_D_bounds[0], a_D_bounds[1], samples[0]):
        for i_D in np.linspace(i_D_bounds[0], i_D_bounds[1], samples[1]):
            delta_v, tof = evaluate(a_D, i_D)
            if delta_v < best[2]:
                best = (float(a_D), float(i_D), float(delta_v), float(tof))
    if not np.isfinite(best[2]) or not polish:
        return best

    # Polish the grid winner. The simplex is seeded at a fraction of the grid
    # spacing so it stays inside the feasible pocket the scan located.
    scale = np.array(
        [
            (a_D_bounds[1] - a_D_bounds[0]) / max(samples[0] - 1, 1),
            (i_D_bounds[1] - i_D_bounds[0]) / max(samples[1] - 1, 1),
        ]
    )
    result = minimize(
        lambda x: evaluate(x[0], x[1])[0],
        np.array([best[0], best[1]]),
        method="Nelder-Mead",
        options={
            "initial_simplex": np.array(
                [
                    [best[0], best[1]],
                    [best[0] + 0.5 * scale[0], best[1]],
                    [best[0], best[1] + 0.5 * scale[1]],
                ]
            ),
            "xatol": 1e-4,
            "fatol": 1e-10,
            "maxiter": 400,
        },
    )
    if np.isfinite(result.fun) and result.fun < best[2]:
        delta_v, tof = evaluate(result.x[0], result.x[1])
        if np.isfinite(delta_v):
            return (float(result.x[0]), float(result.x[1]), float(delta_v), float(tof))
    return best
