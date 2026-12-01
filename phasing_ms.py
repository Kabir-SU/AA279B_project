"""Per-sat 2D root-find with real-sim dynamics for RAAN phasing.

Companion to phasing.py. The closed-form planner in phasing.py approximates
bang-bang eclipsed thrust as continuous thrust at reduced magnitude
(a_T·f_sun). That approximation preserves orbit-averaged thrust but biases
the integrated ΔΩ via Jensen's inequality on the convex Ω̇(a) ∝ a^(−7/2)
— a gap the closed form cannot close no matter how we tune f_sun.

This module replaces the closed form with the actual simulator for each
per-sat solve. Decision variables: (T_b_up, T_b_dn). Residuals: (a_final − a₀,
Ω_final − Ω_ref − target). scipy.optimize.root(method='hybr') handles the
2D Newton iteration; each function evaluation is one single-sat sim run.

Warm-started from phasing.plan_trapezoid, so typically 5–10 iterations per sat.
"""

import numpy as np
from scipy.optimize import root

from astro import cart_to_coe
from constants import G0, MU_EARTH
from phasing import TrapezoidPlan, make_phasing_thrust_fn, plan_trapezoid
from sim import Satellite, Simulator


def plan_trapezoid_ms(parking, target_delta_raan, t_total, thrust_params, mass_0,
                      eclipse=False, departure_date=None, parking_raan=0.0,
                      perturbations=("J2",), earth_rotation=False, verbose=False):
    """Per-sat 2D root-find using the real sim as the dynamics model.

    Signature matches phasing.plan_trapezoid plus:
      perturbations, earth_rotation : forwarded to Simulator. MUST match the
          validation sim or planner and sim will disagree systematically.
      verbose : per-sat convergence messages.

    Returns TrapezoidPlan (same dataclass). f_sun_up/dn are set to 1.0 since
    the sim handles duty cycle directly; they're placeholders for API parity.
    """
    a_0, e_0, i_0 = parking
    power, eta, isp = thrust_params
    a_T = 2.0 * eta * power / (mass_0 * G0 * isp) * 1e-3

    targets = np.asarray(target_delta_raan, dtype=float)
    N = len(targets)

    # Warm start from the closed-form planner (also handles feasibility check).
    plan0 = plan_trapezoid(parking, targets, t_total, thrust_params, mass_0,
                           eclipse=eclipse, departure_date=departure_date,
                           parking_raan=parking_raan)

    def make_sat(name):
        return Satellite.from_elements(
            elements=(a_0, e_0, i_0, parking_raan, 0.0, 0.0),
            mass=mass_0, area=1.0, cd=2.2, name=name,
        )

    # Reference RAAN at t_total — one unforced propagation.
    ref_sim = Simulator([make_sat("ref")], perturbations=perturbations,
                        earth_rotation=earth_rotation)
    _, ref_states = ref_sim.propagate((0.0, t_total),
                                      t_eval=np.array([0.0, t_total]))
    Omega_ref = cart_to_coe(ref_states[0, :3, -1], ref_states[0, 3:, -1],
                            MU_EARTH)[3]

    def eval_sat(k, T_up, T_dn):
        """Single-sat sim with given burn durations; return (a_f, Ω_f)."""
        s = np.sign(targets[k])
        mini = TrapezoidPlan(
            delta_omega_targets=np.array([targets[k]]),
            delta_a=np.array([s]),                   # only sign is used downstream
            t_burn_up=np.array([T_up]),
            t_burn_dn=np.array([T_dn]),
            t_coast=np.array([t_total - T_up - T_dn]),
            t_total=float(t_total),
            a_0=float(a_0), i_0=float(i_0), a_T=float(a_T),
            f_sun_up=np.array([1.0]), f_sun_dn=np.array([1.0]),
        )
        tf = make_phasing_thrust_fn(mini, eclipse=eclipse,
                                    departure_date=departure_date)
        sim = Simulator([make_sat(f"s{k}")], perturbations=perturbations,
                        earth_rotation=earth_rotation, thrust_fn=tf)
        _, st = sim.propagate((0.0, t_total), t_eval=np.array([0.0, t_total]))
        a_f, _, _, Om_f, _, _ = cart_to_coe(st[0, :3, -1], st[0, 3:, -1], MU_EARTH)
        return a_f, Om_f

    t_burn_up = np.zeros(N)
    t_burn_dn = np.zeros(N)
    delta_a = np.zeros(N)
    nfev_total = 0

    for k in range(N):
        dO_k = targets[k]
        if dO_k == 0.0:
            continue

        def residual(x):
            T_up, T_dn = float(x[0]), float(x[1])
            # Soft out-of-bounds penalty — keeps root() in feasible box.
            if T_up <= 0.0 or T_dn <= 0.0 or T_up + T_dn >= t_total:
                return np.array([1e3, 1e3])
            a_f, Om_f = eval_sat(k, T_up, T_dn)
            # Wrap Ω difference to [-π, π] so target can be ≥ 180°.
            dOm = (Om_f - Omega_ref - dO_k + np.pi) % (2.0 * np.pi) - np.pi
            return np.array([(a_f - a_0) / a_0, dOm])

        # LM is more robust than hybr to small FD-Jacobian noise from the
        # bang-bang/eclipse-gated sim. eps sets the finite-diff step; too small
        # amplifies integrator noise, too large loses local linearity.
        # LM frequently declares false convergence at points where the sim-
        # computed Jacobian is near-singular (typical at ±180° targets, or
        # whenever the SMA/ΔΩ residuals aren't yet fully traded off). We
        # restart from the current best point with fresh nudges until the
        # residual drops below tol or the budget runs out.
        TOL = 1e-3
        starts = [np.array([plan0.t_burn_up[k], plan0.t_burn_dn[k]])]
        starts += [starts[0] * np.array(n) for n in
                   [(1.05, 0.95), (0.95, 1.05), (1.10, 1.10), (0.90, 0.90)]]
        sol = root(residual, starts[0], method="lm",
                   options={"xtol": 1e-8, "ftol": 1e-8, "maxiter": 80,
                            "eps": 1e2})
        best = sol
        for x0_retry in starts[1:]:
            if np.linalg.norm(best.fun) < TOL:
                break
            # Restart from the better of {nudge, current best} to not lose ground.
            if np.linalg.norm(best.fun) < 1e-1:
                x0_retry = best.x * np.array([1.02, 0.98])
            s = root(residual, x0_retry, method="lm",
                     options={"xtol": 1e-8, "ftol": 1e-8, "maxiter": 80,
                              "eps": 1e2})
            if np.linalg.norm(s.fun) < np.linalg.norm(best.fun):
                best = s
        sol = best
        nfev_total += sol.nfev
        if verbose:
            print(f"  sat {k:>2}: {'ok ' if sol.success else 'FAIL'}  "
                  f"nfev={sol.nfev:>2}  |res|={np.linalg.norm(sol.fun):.2e}  "
                  f"T_up={sol.x[0]/86400:.3f}d  T_dn={sol.x[1]/86400:.3f}d")

        T_up, T_dn = float(sol.x[0]), float(sol.x[1])
        t_burn_up[k] = T_up
        t_burn_dn[k] = T_dn
        # Record peak altitude from one extra fine-time-grid sim for reporting.
        delta_a[k] = _peak_altitude(k, T_up, T_dn, targets, a_0, e_0, i_0,
                                    parking_raan, mass_0, a_T, t_total,
                                    eclipse, departure_date,
                                    perturbations, earth_rotation) - a_0

    if verbose:
        print(f"  total sim evaluations: {nfev_total}")

    t_coast = t_total - t_burn_up - t_burn_dn

    return TrapezoidPlan(
        delta_omega_targets=targets,
        delta_a=delta_a,
        t_burn_up=t_burn_up,
        t_burn_dn=t_burn_dn,
        t_coast=t_coast,
        t_total=float(t_total),
        a_0=float(a_0), i_0=float(i_0), a_T=float(a_T),
        f_sun_up=np.ones(N),                          # placeholder (sim handles it)
        f_sun_dn=np.ones(N),
    )


def _peak_altitude(k, T_up, T_dn, targets, a_0, e_0, i_0, parking_raan,
                   mass_0, a_T, t_total, eclipse, departure_date,
                   perturbations, earth_rotation, n_sample=120):
    """Run one single-sat sim with a fine time grid; return max(a(t)) during burn-up."""
    s = np.sign(targets[k])
    mini = TrapezoidPlan(
        delta_omega_targets=np.array([targets[k]]),
        delta_a=np.array([s]),
        t_burn_up=np.array([T_up]),
        t_burn_dn=np.array([T_dn]),
        t_coast=np.array([t_total - T_up - T_dn]),
        t_total=float(t_total),
        a_0=float(a_0), i_0=float(i_0), a_T=float(a_T),
        f_sun_up=np.array([1.0]), f_sun_dn=np.array([1.0]),
    )
    tf = make_phasing_thrust_fn(mini, eclipse=eclipse,
                                departure_date=departure_date)
    sat = Satellite.from_elements(
        elements=(a_0, e_0, i_0, parking_raan, 0.0, 0.0),
        mass=mass_0, area=1.0, cd=2.2, name=f"peak{k}",
    )
    sim = Simulator([sat], perturbations=perturbations,
                    earth_rotation=earth_rotation, thrust_fn=tf)
    t_eval = np.linspace(0.0, t_total, n_sample)
    _, st = sim.propagate((0.0, t_total), t_eval=t_eval)
    a_vs_t = np.array([cart_to_coe(st[0, :3, j], st[0, 3:, j], MU_EARTH)[0]
                        for j in range(n_sample)])
    return a_vs_t.max() if s > 0 else a_vs_t.min()
