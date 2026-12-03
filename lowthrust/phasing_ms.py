"""Per-sat 2D root-find with real-sim dynamics for RAAN phasing.

Companion to lowthrust/phasing.py. The closed-form planner in lowthrust/phasing.py approximates
bang-bang eclipsed thrust as continuous thrust at reduced magnitude
(a_T·f_sun). That approximation preserves orbit-averaged thrust but biases
the integrated ΔΩ via Jensen's inequality on the convex Ω̇(a) ∝ a^(−7/2)
— a gap the closed form cannot close no matter how we tune f_sun.

This module replaces the closed form with the actual simulator for each
per-sat solve. Decision variables: (T_b_up, T_b_dn). Residuals: (a_final − a₀,
Ω_final − Ω_ref − target). scipy.optimize.root handles the 2D Newton
iteration; each function evaluation is one single-sat sim run.

Warm-started from lowthrust.phasing.plan_trapezoid, so typically 5–10 iterations per sat.

Ported from the originating branch with the minimum needed to bind to this
tree's seven-state propagator:

  * thrust arrives as a per-satellite `thrust_command` with a `Thruster` and
    a `dry_mass`, not a global `thrust_fn`, so `make_sat` builds the loaded
    satellite rather than `Simulator` taking the hook.
  * the state is `[r, v, m]`, so velocity slices are `3:6`, not `3:`.
  * `constant_accel` is forwarded for the same reason `perturbations` is:
    the originating propagator had no mass, so the question could not arise
    there, but solving against one mass model and validating against another
    reintroduces exactly the kind of bias this module exists to remove.
"""

import numpy as np
from astro import cart_to_coe
from constants import G0, MU_EARTH
from scipy.optimize import root
from sim import Satellite, Simulator

from lowthrust.phasing import (
    TrapezoidPlan,
    make_phasing_commands,
    phasing_thruster,
    plan_trapezoid,
)

# Inner-solve integrator tolerances, looser than the Simulator default of
# 1e-12. Every residual evaluation is a full-duration propagation, which at
# the default costs ~15 s and puts this module at ~35 min; here it is ~8.
# The planner/validation mismatch this introduces is ~1e-9 relative, six
# orders below the 1e-3 residual the root find is asked to reach, so it
# cannot account for a RAAN error the closed form already makes at ~1e-2 rad.
MS_RTOL = 1e-9
MS_ATOL = 1e-11

# Finite-difference step for the LM Jacobian, as MINPACK's `epsfcn`: the step
# actually taken is sqrt(MS_FD_EPS)·|x|, so this is 6e-4 relative, ~100 s on a
# two-day burn. The originating branch passed 1e2 here while its comment
# described a 100 s step; sqrt(1e2)·|x| is a 19-day perturbation on a 1.9-day
# burn, so its Jacobian was meaningless and the solver returned the warm start
# unchanged. The retry ladder below was compensating for that, not for the
# genuine ill-conditioning its comment describes.
MS_FD_EPS = 3.5e-7


def plan_trapezoid_ms(parking, target_delta_raan, t_total, thrust_params, mass_0,
                      eclipse=False, departure_date=None, parking_raan=0.0,
                      perturbations=("J2",), earth_rotation=False,
                      constant_accel=False, dry_mass=None, verbose=False):
    """Per-sat 2D root-find using the real sim as the dynamics model.

    Signature matches lowthrust.phasing.plan_trapezoid plus:
      perturbations, earth_rotation, constant_accel, dry_mass : forwarded to
          the inner sims. These MUST match the validation sim or planner and
          sim will disagree systematically.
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
    thruster = phasing_thruster(plan0, mass_0, isp)

    def make_sat(name, command=None):
        return Satellite.from_elements(
            elements=(a_0, e_0, i_0, parking_raan, 0.0, 0.0),
            mass=mass_0, area=1.0, cd=2.2, name=name,
            thruster=thruster, dry_mass=dry_mass, thrust_command=command,
        )

    def run_sim(sat, t_eval):
        sim = Simulator([sat], perturbations=perturbations,
                        earth_rotation=earth_rotation,
                        rtol=MS_RTOL, atol=MS_ATOL)
        _, st = sim.propagate((0.0, t_total), t_eval=t_eval)
        return st

    def mini_command(k, T_up, T_dn):
        """The one-satellite trapezoid for sat k as a `thrust_command`."""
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
        return make_phasing_commands(mini, eclipse=eclipse,
                                     departure_date=departure_date,
                                     constant_accel=constant_accel,
                                     mass_0=mass_0)[0]

    # Reference RAAN at t_total — one unforced propagation.
    ref_states = run_sim(make_sat("ref"), np.array([0.0, t_total]))
    Omega_ref = cart_to_coe(ref_states[0, :3, -1], ref_states[0, 3:6, -1],
                            MU_EARTH)[3]

    def eval_sat(k, T_up, T_dn):
        """Single-sat sim with given burn durations; return (a_f, Ω_f)."""
        st = run_sim(make_sat(f"s{k}", mini_command(k, T_up, T_dn)),
                     np.array([0.0, t_total]))
        a_f, _, _, Om_f, _, _ = cart_to_coe(st[0, :3, -1], st[0, 3:6, -1], MU_EARTH)
        return a_f, Om_f

    t_burn_up = np.zeros(N)
    t_burn_dn = np.zeros(N)
    delta_a = np.zeros(N)
    nfev_total = 0

    for k in range(N):
        dO_k = targets[k]
        if dO_k == 0.0:
            continue

        def residual(x, k=k, dO_k=dO_k):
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
                            "eps": MS_FD_EPS})
        best = sol
        for x0_retry in starts[1:]:
            if np.linalg.norm(best.fun) < TOL:
                break
            # Restart from the better of {nudge, current best} to not lose ground.
            if np.linalg.norm(best.fun) < 1e-1:
                x0_retry = best.x * np.array([1.02, 0.98])
            s = root(residual, x0_retry, method="lm",
                     options={"xtol": 1e-8, "ftol": 1e-8, "maxiter": 80,
                              "eps": MS_FD_EPS})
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
        delta_a[k] = _peak_altitude(k, T_up, T_dn, targets, make_sat,
                                    mini_command, run_sim, t_total) - a_0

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


def _peak_altitude(k, T_up, T_dn, targets, make_sat, mini_command,
                   run_sim, t_total, n_sample=120):
    """Run one single-sat sim with a fine time grid; return max(a(t)) during burn-up."""
    s = np.sign(targets[k])
    st = run_sim(make_sat(f"peak{k}", mini_command(k, T_up, T_dn)),
                 np.linspace(0.0, t_total, n_sample))
    a_vs_t = np.array([cart_to_coe(st[0, :3, j], st[0, 3:6, j], MU_EARTH)[0]
                       for j in range(n_sample)])
    return a_vs_t.max() if s > 0 else a_vs_t.min()
