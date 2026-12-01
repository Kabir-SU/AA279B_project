"""Orbital-averaged low-thrust dynamics (Kluever ch. 5).

Full eccentric Gauss VOP (paper Eqs. 5.4-5.9) averaged over one revolution
with Kepler-weighted trapezoidal quadrature (time-average via dt/dθ =
(1-e²)^(3/2)/(1 + e cos θ)²), plus the quasi-circular optimal steering laws
(paper Eqs. 5.24, 5.30). Matches the paper's Case A treatment: eccentric VOP
+ simplified pitch/yaw.

Secular J2 rates for Ω̇, ω̇ (paper Eqs. 5.13, 5.14) are added when j2=True.
Cylindrical Earth-shadow gating available via eclipse=True.
"""

import numpy as np

from astro import rot_perifocal_to_eci
from constants import MU_EARTH, R_EARTH, J2, G0, JD_J2000, DAY_TO_SEC
from sun import sun_direction_eci, in_earth_shadow


_SIN_I_MIN = 1e-6
_EPS = 1e-30


def _steering_qc(theta, a_la, le, li, omega):
    """Quasi-circular optimal steering (paper Eqs. 5.24 pitch, 5.30 yaw).

    Derived under e=0 for pitch and α*=0 (i.e. λ_e=0) for yaw. Numerically
    well-behaved; what the paper uses for LEO→GEO Case A.
    """
    s_theta = np.sin(theta)
    c_theta = np.cos(theta)
    c_wt = np.cos(omega + theta)

    inner = a_la + le * c_theta
    denom_a = np.sqrt(4.0 * inner * inner + le * le * s_theta * s_theta)
    small_a = denom_a < _EPS
    safe_a = np.where(small_a, 1.0, denom_a)
    sin_a = np.where(small_a, 0.0, -le * s_theta / safe_a)
    cos_a = np.where(small_a, 1.0, -2.0 * inner / safe_a)

    denom_b = np.sqrt(li * li * c_wt * c_wt + 4.0 * a_la * a_la)
    small_b = denom_b < _EPS
    safe_b = np.where(small_b, 1.0, denom_b)
    sin_b = np.where(small_b, 0.0, -li * c_wt / safe_b)
    cos_b = np.where(small_b, 1.0, -2.0 * a_la / safe_b)
    return sin_a, cos_a, sin_b, cos_b


def _steering_complete(theta, a, e, r, v, h, la, le, li, omega):
    """Complete optimal steering (paper Eqs. 5.20-5.21 pitch, 5.27-5.29 yaw).

    Minimizes H = λ_a·da/dt + λ_e·de/dt + λ_i·di/dt against α, β under the
    full eccentric Gauss' VOP. Collapses to the quasi-circular forms when
    e=0 and λ_e=0. Numerically stiffer than the QC form — SLSQP + finite-
    difference gradients may hit "Singular matrix in LSQ subproblem" on
    low-eccentricity transfers where QC is sufficient. Use for GTO→GEO or
    other high-eccentricity cases.

    Clean form: write H ∝ C1 cos α cos β + C2 sin α cos β + C3 sin β with
        C1 = λ_a·(2a²v²/μ) + 2λ_e·(e + cos θ)
        C2 = λ_e·(r/a)·sin θ
        C3 = λ_i·(r·v/h)·cos(ω + θ)
    Minimum at
        sin α* = -C2/d_α, cos α* = -C1/d_α,  d_α = √(C1² + C2²)
        sin β* = -C3/d,   cos β* = +d_α/d,   d   = √(d_α² + C3²)
    """
    s_theta = np.sin(theta)
    c_theta = np.cos(theta)
    c_wt = np.cos(omega + theta)

    a2v2_over_mu = a * a * v * v / MU_EARTH
    C1 = la * (2.0 * a2v2_over_mu) + 2.0 * le * (e + c_theta)
    C2 = le * (r / a) * s_theta
    C3 = li * (r * v / h) * c_wt

    d_alpha_sq = C1 * C1 + C2 * C2
    d_alpha = np.sqrt(d_alpha_sq)
    small_a = d_alpha < _EPS
    safe_da = np.where(small_a, 1.0, d_alpha)
    sin_a = np.where(small_a, 0.0, -C2 / safe_da)
    cos_a = np.where(small_a, 1.0, -C1 / safe_da)

    d = np.sqrt(d_alpha_sq + C3 * C3)
    small_b = d < _EPS
    safe_d = np.where(small_b, 1.0, d)
    sin_b = np.where(small_b, 0.0, -C3 / safe_d)
    cos_b = np.where(small_b, 1.0, d_alpha / safe_d)
    return sin_a, cos_a, sin_b, cos_b


def averaged_rates(elements, mass, thrust_params, lambdas, j2=True, n_quad=20,
                   t=0.0, eclipse=False, departure_date=JD_J2000,
                   steering="quasi_circular"):
    """Return (6,) ndarray of averaged rates [da, de, di, dΩ, dω, dm]/dt.

    elements       : (a, e, i, Ω, ω) current mean elements [km, -, rad, rad, rad]
    mass           : spacecraft mass [kg]
    thrust_params  : (power_W, eta, isp_s)
    lambdas        : (λ_a, λ_e, λ_i) costates
    j2             : add secular J2 rates to Ω̇, ω̇
    n_quad         : trapezoidal quadrature steps over θ ∈ [0, 2π]
    t              : seconds since departure (used only when eclipse=True)
    eclipse        : gate thrust + mass flow on illumination (cylindrical model)
    departure_date : JD at t=0; ignored when eclipse=False
    """
    a, e, inc, Omega, omega = elements
    power, eta, isp = thrust_params
    la, le, li = lambdas

    # Thrust-acceleration magnitude (paper Eq. 5.17). SI then km/s^2.
    a_T = 2.0 * eta * power / (mass * G0 * isp) * 1e-3

    # Mass-flow rate (paper Eq. 5.10). Constant while thrust is on.
    mdot = -2.0 * eta * power / (G0 * isp) ** 2

    # Guard against unphysical states probed by SLSQP's finite-difference
    # search (SMA ≤ 0, |e| ≥ 1). These shouldn't appear in a converged
    # solution, but the gradient probe can pass through weird intermediate
    # values; return a benign "bad" rate rather than NaN/Inf so SLSQP can
    # reject the probe instead of giving up with a singular-matrix error.
    if a <= 0.0 or not np.isfinite(a) or abs(e) >= 1.0 or not np.isfinite(e):
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    n = np.sqrt(MU_EARTH / a ** 3)
    one_m_e2 = max(1.0 - e * e, 1e-12)
    p_orb = a * one_m_e2
    h = np.sqrt(MU_EARTH * p_orb)
    sin_i = max(np.sin(inc), _SIN_I_MIN)

    # Quadrature nodes in true anomaly θ ∈ [0, 2π]
    theta = np.linspace(0.0, 2.0 * np.pi, n_quad + 1)
    c_theta = np.cos(theta)
    s_theta = np.sin(theta)
    s_wt = np.sin(omega + theta)
    c_wt = np.cos(omega + theta)

    # Full eccentric geometry at each node
    r = p_orb / (1.0 + e * c_theta)
    # vis-viva (clip for numerical safety; r shouldn't exceed 2a for bound orbits)
    v = np.sqrt(np.maximum(MU_EARTH * (2.0 / r - 1.0 / a), 0.0))

    # Steering law:
    #   "quasi_circular" — paper Eqs. 5.24, 5.30 (default; what paper uses for
    #       LEO→GEO; numerically well-behaved with SLSQP + fdiff gradients).
    #   "complete" — paper Eqs. 5.20-5.21, 5.27-5.29 (consistent with full
    #       eccentric VOP; use for GTO→GEO or other high-e transfers).
    if steering == "complete":
        sin_al, cos_al, sin_be, cos_be = _steering_complete(
            theta, a, e, r, v, h, la, le, li, omega)
    else:
        sin_al, cos_al, sin_be, cos_be = _steering_qc(
            theta, a * la, le, li, omega)
    a_n = a_T * sin_al * cos_be
    a_t = a_T * cos_al * cos_be
    a_h = a_T * sin_be

    # Full eccentric Gauss VOP (paper Eqs. 5.4-5.8)
    da = (2.0 * a * a * v / MU_EARTH) * a_t
    de = (1.0 / v) * (2.0 * (e + c_theta) * a_t
                      + (r / a) * s_theta * a_n)
    di = (r / h) * a_h * c_wt
    dOmega_thrust = (r / (h * sin_i)) * a_h * s_wt
    # ω̇ from thrust (paper Eq. 5.8) is singular at e=0 — zero it when
    # eccentricity is numerically tiny; argument of periapsis is physically
    # degenerate there and the terminal constraint doesn't touch ω anyway.
    if abs(e) > 1e-4:
        domega_thrust = ((1.0 / (e * v))
                         * (2.0 * a_t * s_theta
                            - (2.0 * e + (r / a) * c_theta) * a_n)
                         - (r / (h * sin_i)) * a_h * s_wt * np.cos(inc))
    else:
        domega_thrust = np.zeros_like(theta)

    # Eclipse mask: cylindrical Earth-shadow test on the actual eccentric
    # perifocal position. Sun direction held constant over one revolution
    # (moves <1°/day; orbit is <few hours).
    if eclipse:
        jd = departure_date + t / DAY_TO_SEC
        sun_hat = sun_direction_eci(jd)
        R = rot_perifocal_to_eci(inc, Omega, omega)
        r_pqw = np.stack([r * c_theta, r * s_theta, np.zeros_like(theta)], axis=1)
        r_eci = r_pqw @ R.T
        illum = np.array([not in_earth_shadow(r_eci[k], sun_hat)
                          for k in range(n_quad + 1)], dtype=float)
        da *= illum
        de *= illum
        di *= illum
        dOmega_thrust *= illum
        domega_thrust = domega_thrust * illum
    else:
        illum = None

    # Time-average via Kepler's 2nd law: <f>_t = (1/2π) ∫ f · w_t dθ, where
    # w_t(θ) = (1-e²)^(3/2) / (1 + e cos θ)² = n · (dt/dθ). Reduces to the
    # θ-average when e=0.
    w_t = one_m_e2 ** 1.5 / (1.0 + e * c_theta) ** 2
    weights = np.ones(n_quad + 1)
    weights[0] = 0.5
    weights[-1] = 0.5
    def time_avg(y):
        return np.sum(weights * y * w_t) / n_quad

    da_avg = time_avg(da)
    de_avg = time_avg(de)
    di_avg = time_avg(di)
    dOmega_avg = time_avg(dOmega_thrust)
    domega_avg = time_avg(domega_thrust)

    if eclipse:
        mdot_eff = mdot * (np.sum(weights * illum * w_t) / n_quad)
    else:
        mdot_eff = mdot

    if j2:
        common = n * R_EARTH ** 2 * J2 / (a ** 2 * one_m_e2 ** 2)
        dOmega_avg += -1.5 * common * np.cos(inc)
        domega_avg += 0.75 * common * (4.0 - 5.0 * np.sin(inc) ** 2)

    return np.array([da_avg, de_avg, di_avg, dOmega_avg, domega_avg, mdot_eff])


def propagate_averaged(elements_0, mass_0, lambda_fn, thrust_params,
                       t_span, n_steps=40, j2=True, n_quad=20,
                       eclipse=False, departure_date=JD_J2000,
                       steering="quasi_circular"):
    """Fixed-step RK4 over averaged dynamics from t_span[0] to t_span[1].

    lambda_fn(t, a) → (λ_a, λ_e, λ_i).  Returns times (M,), state (M, 6) with
    columns [a, e, i, Ω, ω, m].

    When eclipse=True, thrust is gated on illumination per quadrature node
    using a cylindrical Earth-shadow model seeded by `departure_date` (JD).
    """
    t0, tf = t_span
    dt = (tf - t0) / n_steps

    y = np.array([*elements_0, mass_0], dtype=float)
    times = np.empty(n_steps + 1)
    states = np.empty((n_steps + 1, 6))
    times[0] = t0
    states[0] = y

    def f(t, y):
        a, e, inc, Om, om, m = y
        lambdas = lambda_fn(t, a)
        return averaged_rates((a, e, inc, Om, om), m, thrust_params, lambdas,
                              j2=j2, n_quad=n_quad,
                              t=t, eclipse=eclipse, departure_date=departure_date,
                              steering=steering)

    t = t0
    for k in range(n_steps):
        k1 = f(t, y)
        k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = f(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # NaN rescue only — no hard clipping. Clipping to a physical range
        # here would make many perturbed decision vectors yield identical
        # terminal state, which starves SLSQP's finite-difference gradient
        # (manifests as "Singular matrix E in LSQ subproblem").
        if not np.isfinite(y).all():
            y = np.nan_to_num(y, nan=1e9, posinf=1e12, neginf=-1e12)
        t = t + dt
        times[k + 1] = t
        states[k + 1] = y

    return times, states
