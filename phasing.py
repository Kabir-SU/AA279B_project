"""RAAN phasing via J2 nodal regression using symmetric bang-bang Δa profiles.

Mechanism (closed-form; no NLP): N satellites start in a common inclined
parking orbit. Each sat executes a symmetric trapezoid in semi-major axis:

    thrust ON (± tangential) for T_b     → a: a₀ → a₀ + Δa
    coast                    for T_c     → a stays at a₀ + Δa
    thrust ON (∓ tangential) for T_b     → a: a₀ + Δa → a₀

During the full maneuver (2·T_b + T_c) sat i drifts at a different J2 nodal
regression rate than the nominal sat (Δa=0), accumulating a RAAN offset
    ΔΩ_i = dΩ̇/da · ∫Δa(t) dt  =  −(7/2)·(Ω̇₀/a₀) · Δa_i · (T_b + T_c).
After the trapezoid closes, all sats are back at a₀ and share Ω̇ going
forward — the constellation is RAAN-locked.

Scope: constant mass; tangential thrust; cylindrical eclipse via orbit-averaged
duty cycle f_sun (see plan_trapezoid docstring); no optimizer.
"""

from dataclasses import dataclass

import numpy as np
from astro import rot_perifocal_to_eci
from constants import DAY_TO_SEC, G0, J2, MU_EARTH, R_EARTH
from scipy.optimize import brentq
from sun import in_earth_shadow, sun_direction_eci


def j2_omega_dot(a, e, inc):
    """Secular J2 RAAN regression rate [rad/s] for classical (a, e, i)."""
    n = np.sqrt(MU_EARTH / a ** 3)
    p = a * (1.0 - e * e)
    return -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(inc)


def f_sun_for_orbit(a, inc, Omega, jd_ref, n=200):
    """Orbit-averaged sunlit fraction for a circular orbit at a given epoch.

    Uniform sampling in mean anomaly ≈ time-average for a circular orbit.
    Uses the project's cylindrical Earth-shadow model (sun.in_earth_shadow).
    Returns a scalar in (0, 1]; 1.0 means no eclipse at the reference epoch.
    """
    sun_hat = sun_direction_eci(jd_ref)
    R = rot_perifocal_to_eci(inc, Omega, 0.0)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r_pqw = a * np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], axis=1)
    r_eci = r_pqw @ R.T
    lit = sum(not in_earth_shadow(r_eci[k], sun_hat) for k in range(n))
    return lit / n


@dataclass
class TrapezoidPlan:
    """Per-sat symmetric trapezoid-in-a profile.

    Fields with shape (N,) are per-satellite. Scalars are shared.
    Signed `delta_a`: positive → burn-up first (prograde), burn-down second.
    """
    delta_omega_targets: np.ndarray   # (N,) target ΔΩ relative to nominal sat [rad]
    delta_a: np.ndarray               # (N,) [km], signed (peak offset from a_0)
    t_burn_up: np.ndarray             # (N,) duration of the leg that raises a [s]
    t_burn_dn: np.ndarray             # (N,) duration of the leg that lowers a [s]
    t_coast: np.ndarray               # (N,) coast duration [s]
    t_total: float                    # T_b_up + T_c + T_b_dn, common across sats [s]
    a_0: float                        # parking SMA [km]
    i_0: float                        # parking inclination [rad]
    a_T: float                        # raw thrust magnitude [km/s²]
    f_sun_up: np.ndarray              # (N,) duty cycle used for the raise leg (1.0 if eclipse off)
    f_sun_dn: np.ndarray              # (N,) duty cycle used for the lower leg (1.0 if eclipse off)


def plan_trapezoid(parking, target_delta_raan, t_total, thrust_params, mass_0,
                   eclipse=False, departure_date=None, parking_raan=0.0):
    """Solve per-sat asymmetric trapezoid given target RAAN offsets.

    Design variable per sat: peak altitude a_f (signed via s = sign(ΔΩ_target)).
    The semi-major axis during each burn leg follows the Gauss tangential-thrust
    closed form

        u(t) = 1/√a₀ − s·a_T_leg·t/√μ,   a(t) = 1/u(t)²

    and the J2 rate scales as Ω̇(a) = Ω̇₀·(a/a₀)^(−7/2). Each leg sweeps the
    same altitude range (a₀ ↔ a_f), but takes a different time because the
    per-leg effective thrust differs: a_T_up = f_sun_up·a_T during the raise
    leg, a_T_dn = f_sun_dn·a_T during the lower leg. Burn durations are then

        T_b_up = s·(u_0 − u_f)·√μ/a_T_up
        T_b_dn = s·(u_0 − u_f)·√μ/a_T_dn

    and the RAAN closed form becomes

        ΔΩ(a_f) = Ω̇₀·a₀^(7/2) · {I_up + I_dn + T_c·(a_f^(−7/2) − a₀^(−7/2))}
        I_leg   = s·√μ/(8·a_T_leg)·(a₀^(−4) − a_f^(−4)) − T_b_leg·a₀^(−7/2)
        T_c     = t_total − T_b_up − T_b_dn

    We root-find a_f with brentq. Eclipse handling: each leg gets its own
    f_sun, averaged over the leg's time window at that leg's sun direction
    and sat RAAN (burn-up leg uses early-mission jd and Ω near parking;
    burn-down uses late-mission jd and Ω near target). Picard iterates until
    T_b_up and T_b_dn stabilise — converges in 2–4 passes.

    parking            : (a_0, e_0, i_0) [km, -, rad]
    target_delta_raan  : (N,) target ΔΩ per sat relative to nominal [rad]
    t_total            : common mission duration [s]
    thrust_params      : (power_W, eta, isp_s)
    mass_0             : spacecraft mass [kg] (constant; depletion deferred)
    eclipse            : if True, reduce effective thrust per-leg by f_sun
    departure_date     : Julian date at t=0 (required if eclipse=True)
    parking_raan       : initial RAAN of the parking orbit [rad]

    Raises ValueError if any target is unreachable.
    """
    a_0, e_0, i_0 = parking
    power, eta, isp = thrust_params

    # Thrust acceleration [km/s²] at the *initial* mass. Kept because the
    # TrapezoidPlan reports it and `phasing_thruster` sizes from it; the
    # burn integrals below no longer assume it is constant.
    a_T = 2.0 * eta * power / (mass_0 * G0 * isp) * 1e-3

    # Mass-aware constants. Thrust and mass flow are fixed by the hardware;
    # acceleration is not, because the vehicle gets lighter as it burns.
    thrust_km = 2.0 * eta * power / (G0 * isp) * 1e-3   # [kg·km/s²]
    v_ex = G0 * isp * 1e-3                              # [km/s]
    m_dot = thrust_km / v_ex                            # [kg/s]

    sqrt_mu = np.sqrt(MU_EARTH)
    u_0 = 1.0 / np.sqrt(a_0)
    omega_dot_0 = j2_omega_dot(a_0, e_0, i_0)
    inv_a0_72 = a_0 ** -3.5
    coef = omega_dot_0 * a_0 ** 3.5       # Ω̇₀·a₀^(7/2)
    # Fixed Gauss-Legendre nodes for the per-leg Ω̇ integral. The integrand
    # u⁷·m(u) is smooth and monotone, so a modest order is exact to roundoff
    # and costs microseconds.
    _gl_x, _gl_w = np.polynomial.legendre.leggauss(32)

    def leg(a_f, duty, m_start):
        """One burn leg a₀ ↔ a_f at duty cycle `duty`, starting at `m_start`.

        With tangential thrust on a near-circular orbit and u = a^(−1/2),
        du/dt = −a_T/√μ. Holding a_T constant — what the original closed
        form does — makes u linear in t and the Ω̇ integral a polynomial.
        It also makes both legs take the same time, which is wrong: the
        lowering leg runs on a lighter vehicle and is quicker.

        Carrying m(t) = m_start − duty·ṁ·t instead gives
        u₀ − u_f = (v_ex/√μ)·ln(m_start/m_end), i.e. the rocket equation,
        since Δ(a^(−1/2)) = Δv/√μ. Hence

            Δv    = |u_start − u_f|·√μ
            m_end = m_start·exp(−Δv/v_ex)
            T     = (m_start − m_end)/(duty·ṁ)

        Returns (T_leg, m_end, ∫a^(−7/2)dt over the leg).
        """
        u_f = 1.0 / np.sqrt(a_f)
        delta_v = abs(u_0 - u_f) * sqrt_mu
        m_end = m_start * np.exp(-delta_v / v_ex)
        t_leg = (m_start - m_end) / (duty * m_dot)

        # ∫u⁷dt = √μ/(duty·F)·∫u⁷·m(u)du, with m(u) following the same
        # exponential in |u − u_start| that the rocket equation gives.
        lo, hi = min(u_0, u_f), max(u_0, u_f)
        u = 0.5 * (hi - lo) * _gl_x + 0.5 * (hi + lo)
        m_u = m_start * np.exp(-np.abs(u - u_0) * sqrt_mu / v_ex)
        integral = 0.5 * (hi - lo) * np.dot(_gl_w, u ** 7 * m_u)
        return t_leg, m_end, sqrt_mu / (duty * thrust_km) * integral

    def delta_omega_asymm(a_f, duty_up, duty_dn, s):
        """ΔΩ relative to a satellite that stays at a₀ for `t_total`.

        Legs run in flight order, because the second one starts at whatever
        mass the first one left: raise→coast→lower for s>0, the reverse for
        s<0. The original form evaluated both legs at mass_0 and so could
        not produce the asymmetry.
        """
        first_duty, second_duty = (duty_up, duty_dn) if s > 0 else (duty_dn, duty_up)
        t_first, m_1, int_first = leg(a_f, first_duty, mass_0)
        t_second, _, int_second = leg(a_f, second_duty, m_1)
        t_c = t_total - t_first - t_second
        i_burns = (int_first + int_second) - (t_first + t_second) * inv_a0_72
        i_coast = t_c * (a_f ** -3.5 - inv_a0_72)
        return coef * (i_burns + i_coast)

    def t_burn_legs(a_f, duty_up, duty_dn, s):
        """(T_up, T_dn) in flight order-aware form, for the caller."""
        first_duty, second_duty = (duty_up, duty_dn) if s > 0 else (duty_dn, duty_up)
        t_first, m_1, _ = leg(a_f, first_duty, mass_0)
        t_second, _, _ = leg(a_f, second_duty, m_1)
        return (t_first, t_second) if s > 0 else (t_second, t_first)

    def total_burn(a_f, duty_up, duty_dn, s):
        first, second = (duty_up, duty_dn) if s > 0 else (duty_dn, duty_up)
        t_1, m_1, _ = leg(a_f, first, mass_0)
        t_2, _, _ = leg(a_f, second, m_1)
        return t_1 + t_2

    def a_f_limit(duty_up, duty_dn, s):
        """Furthest a_f whose two burns still fit inside t_total.

        The original bracket inverted T = Δv/a_T for a constant a_T. With
        mass in the loop there is no such inverse, so bisect instead: burn
        time rises monotonically with |a_f − a₀|. If even the physical
        extreme fits, that extreme is the bracket.
        """
        lo, hi = (a_0 * (1.0 + 1e-6), 20.0 * a_0) if s > 0 else (
            R_EARTH + 150.0, a_0 * (1.0 - 1e-6))
        far = hi if s > 0 else lo
        if total_burn(far, duty_up, duty_dn, s) <= t_total:
            return far
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            inner = total_burn(mid, duty_up, duty_dn, s) <= t_total
            if s > 0:
                lo, hi = (mid, hi) if inner else (lo, mid)
            else:
                lo, hi = (lo, mid) if inner else (mid, hi)
        return 0.5 * (lo + hi)

    def f_sun_leg_mean(t_start, t_end, dO, n=10):
        ts = np.linspace(t_start, t_end, n)
        vals = [f_sun_for_orbit(a_0, i_0,
                                parking_raan + dO * t / t_total,
                                departure_date + t / DAY_TO_SEC)
                for t in ts]
        return float(np.mean(vals))

    targets = np.asarray(target_delta_raan, dtype=float)
    delta_a = np.zeros_like(targets)
    t_burn_up = np.zeros_like(targets)
    t_burn_dn = np.zeros_like(targets)
    f_sun_up = np.ones_like(targets)
    f_sun_dn = np.ones_like(targets)

    if eclipse and departure_date is None:
        raise ValueError("eclipse=True requires departure_date (Julian date).")

    for k, dO in enumerate(targets):
        if dO == 0.0:
            continue
        s = float(np.sign(dO))
        T_up_k = 0.25 * t_total                          # bootstrap
        T_dn_k = 0.25 * t_total

        n_iter = 8 if eclipse else 1
        for _ in range(n_iter):
            if eclipse:
                # Raise leg comes first for s=+1, second for s=-1; lower is
                # opposite. The leg's time window on the mission timeline:
                if s > 0:
                    t_up_start, t_up_end = 0.0, T_up_k
                    t_dn_start, t_dn_end = t_total - T_dn_k, t_total
                else:
                    t_dn_start, t_dn_end = 0.0, T_dn_k
                    t_up_start, t_up_end = t_total - T_up_k, t_total
                f_sun_up[k] = f_sun_leg_mean(t_up_start, t_up_end, dO)
                f_sun_dn[k] = f_sun_leg_mean(t_dn_start, t_dn_end, dO)

            limit = a_f_limit(f_sun_up[k], f_sun_dn[k], s)
            if s > 0:
                a_f_lo, a_f_hi = a_0 * (1.0 + 1e-6), limit
            else:
                a_f_lo, a_f_hi = limit, a_0 * (1.0 - 1e-6)

            reach = delta_omega_asymm(a_f_hi if s > 0 else a_f_lo,
                                      f_sun_up[k], f_sun_dn[k], s)
            if abs(reach) < abs(dO):
                raise ValueError(
                    f"Infeasible: sat {k} target ΔΩ = {np.rad2deg(dO):+.2f}° "
                    f"exceeds max reach {np.rad2deg(reach):+.2f}° at "
                    f"T_total = {t_total/86400.0:.2f} d "
                    f"(f_sun_up={f_sun_up[k]:.3f}, f_sun_dn={f_sun_dn[k]:.3f})"
                )
            a_f_new = brentq(
                # Bind the loop variables: brentq consumes this immediately,
                # so late binding is harmless, but explicit is checkable.
                lambda a_f, up=f_sun_up[k], dn=f_sun_dn[k], sg=s, tgt=dO: (
                    delta_omega_asymm(a_f, up, dn, sg) - tgt
                ),
                a_f_lo, a_f_hi,
            )
            T_up_new, T_dn_new = t_burn_legs(a_f_new, f_sun_up[k],
                                             f_sun_dn[k], s)
            if (abs(T_up_new - T_up_k) < 100.0 and
                    abs(T_dn_new - T_dn_k) < 100.0):
                T_up_k, T_dn_k = T_up_new, T_dn_new
                break
            T_up_k, T_dn_k = T_up_new, T_dn_new

        t_burn_up[k] = T_up_k
        t_burn_dn[k] = T_dn_k
        delta_a[k] = a_f_new - a_0

    t_coast = t_total - t_burn_up - t_burn_dn

    return TrapezoidPlan(
        delta_omega_targets=targets,
        delta_a=delta_a,
        t_burn_up=t_burn_up,
        t_burn_dn=t_burn_dn,
        t_coast=t_coast,
        t_total=float(t_total),
        a_0=float(a_0),
        i_0=float(i_0),
        a_T=float(a_T),
        f_sun_up=f_sun_up,
        f_sun_dn=f_sun_dn,
    )


def make_phasing_commands(plan: TrapezoidPlan, eclipse=False, departure_date=None,
                          constant_accel=False, mass_0=None):
    """Per-satellite `thrust_command` callables for `sim.Satellite`.

    Returns a list of N callables, each `(t, state) -> (throttle, direction)`
    matching `Satellite.thrust_command`. Replaces the `thrust_fn(t, state) ->
    (N, 3)` hook of the originating branch, which that branch's six-state
    propagator needed; this one carries mass, so thrust is specified as a
    throttle against a `Thruster` and the propellant is actually spent.

    Legs are laid out "first" -> coast -> "second":
      sign(delta_a) = +1  first = raise (t_burn_up), second = lower (t_burn_dn)
      sign(delta_a) = -1  first = lower (t_burn_dn), second = raise (t_burn_up)
    The raise leg thrusts +v_hat, the lower leg -v_hat.

    constant_accel : hold acceleration at `plan.a_T` by throttling down as
        mass falls. Requires `mass_0` and a thruster sized
        `plan.a_T * mass_0 * 1000` newtons, so the throttle starts at 1.0 and
        falls as m/m_0. The default (False) runs full throttle and lets
        acceleration rise as propellant burns, which is what actually
        happens over a maneuver this long.

        This no longer reproduces the originating branch. That needed a
        constant-mass *planner* as well, and `plan_trapezoid` is now
        mass-aware, so the pairing is inconsistent in the opposite
        direction: the plan expects an acceleration that rises and the sim
        holds it fixed. The resulting RAAN errors change sign and happen to
        be smaller than the consistent pairing's, because that mismatch
        partially cancels the planner's Jensen bias. It is cancellation,
        not accuracy -- do not read it as the better configuration.
    """
    t_up, t_dn, t_c = plan.t_burn_up, plan.t_burn_dn, plan.t_coast
    t_total = plan.t_total
    signs = np.sign(plan.delta_a)
    if eclipse and departure_date is None:
        raise ValueError("eclipse=True requires departure_date (Julian date).")
    if constant_accel and mass_0 is None:
        raise ValueError("constant_accel=True requires mass_0.")

    def make(k):
        def command(t, state):
            r, v = state[:3], state[3:6]
            speed = np.linalg.norm(v)
            tangent = v / speed if speed > 1e-12 else np.array([0.0, 1.0, 0.0])
            s = signs[k]
            if s == 0.0 or t >= t_total:
                return 0.0, tangent
            t_first = t_up[k] if s > 0 else t_dn[k]
            t_second = t_dn[k] if s > 0 else t_up[k]
            if t_first == 0.0 and t_second == 0.0:
                return 0.0, tangent
            if t < t_first:
                raise_leg = s > 0
            elif t < t_first + t_c[k]:
                return 0.0, tangent
            elif t < t_first + t_c[k] + t_second:
                raise_leg = s < 0
            else:
                return 0.0, tangent
            if eclipse and in_earth_shadow(
                r, sun_direction_eci(departure_date + t / DAY_TO_SEC)
            ):
                return 0.0, tangent
            throttle = state[6] / mass_0 if constant_accel else 1.0
            return throttle, tangent if raise_leg else -tangent

        return command

    return [make(k) for k in range(signs.shape[0])]


def phasing_thruster(plan: TrapezoidPlan, mass_0, isp):
    """`Thruster` sized so throttle 1.0 delivers `plan.a_T` at `mass_0`."""
    from sim import Thruster

    return Thruster(max_thrust=plan.a_T * mass_0 * 1000.0, isp=isp)
