"""Shared helpers for low-thrust transfer scenarios.

Builds the ECI `thrust_fn` from an optimizer result, runs the validation sim,
and produces the standard panel set (averaged elements, costates, ECI elements,
averaged-vs-ECI comparison, 3D trajectory with and without Earth, illuminated
fraction vs. time). Scenario files should import `run_and_plot`.

The thrust_fn and all plots honor `result.eclipse` / `result.departure_date` —
no eclipse plumbing needed at the call site beyond passing them to
`optimize_transfer`.
"""

import matplotlib.pyplot as plt
import numpy as np
from astro import cart_to_coe, coe_to_cart, solve_kepler
from constants import DAY_TO_SEC, G0, MU_EARTH, R_EARTH
from optimize import make_lambda_fn, optimize_transfer
from plots import PLOT_DIR, plot_earth, set_axes_equal
from sim import Satellite, Simulator, Thruster
from sun import in_earth_shadow, sun_direction_eci


def masses_of(result):
    """Mass history of an averaged solution [kg].

    Mass is the last column of `result.elements`, not column 5. The two are
    the same only while the formulation is classical, where the elements are
    (a, e, i, Omega, omega) and mass makes six. A modified-equinoctial
    formulation carries six elements -- (p, f, g, h, k, L) -- so mass moves
    to column 6 and index 5 silently returns true longitude instead.

    That failure is quiet and expensive: `thrust_command_from_result` cuts
    the throttle when the interpolated mass is non-positive, so a longitude
    in radians would switch the thruster off partway through the validation
    run and the result would read as a steering failure rather than as a
    shape mismatch. Hence the explicit check.
    """
    elements = np.asarray(result.elements, dtype=float)
    masses = elements[:, -1]
    if not np.all(np.isfinite(masses)) or not np.all(masses > 0.0):
        raise ValueError(
            "last column of result.elements is not a mass history "
            f"(range {np.nanmin(masses):.4g} to {np.nanmax(masses):.4g}). "
            "If the element set changed, mass must stay the last column.")
    if np.any(np.diff(masses) > 1e-6):
        raise ValueError(
            "mass history increases; the last column of result.elements is "
            "probably not mass. If the element set changed, mass must stay "
            "the last column.")
    return masses


# ---------------------------------------------------------------------------
# ECI thrust_fn (shadow-aware)
# ---------------------------------------------------------------------------

def thrust_command_from_result(result, a_0, a_target, reproduce=False):
    """Build `thrust_command(t, state) -> (throttle, direction)` from an
    optimizer result.

    Replaces the originating branch's `thrust_fn(t, state) -> (N, 3)`
    acceleration hook, which that branch's six-state propagator needed. This
    tree carries mass in the state, so thrust is a throttle against a
    `Thruster` and the propellant is actually spent.

    The steering law below is his, unchanged: it reproduces avg.py's choice
    so the averaged and ECI runs stay consistent. Only the magnitude changes.

    reproduce : scale the throttle so delivered acceleration follows the
        averaged solution's own mass column (`np.interp` over result.times),
        reproducing the originating branch, whose propagator did not deplete
        mass at all. Use it to check his published numbers. The default runs
        full throttle against the propagator's real mass, which is
        self-consistent and is what actually happens.
    """
    lam_fn = make_lambda_fn(result.lambda_nodes, a_0, a_target)
    masses = masses_of(result)

    def thrust_command(t, state):
        r_vec = state[:3]
        v_vec = state[3:6]
        speed = float(np.linalg.norm(v_vec))
        coast = v_vec / speed if speed > 1e-12 else np.array([0.0, 1.0, 0.0])

        if t > result.t_f:
            return 0.0, coast
        m_t = float(np.interp(t, result.times, masses))
        if m_t <= 0.0:
            return 0.0, coast

        if result.eclipse:
            jd = result.departure_date + t / DAY_TO_SEC
            sun_hat = sun_direction_eci(jd)
            if in_earth_shadow(r_vec, sun_hat):
                return 0.0, coast

        a, e, _, _, om, M = cart_to_coe(r_vec, v_vec, MU_EARTH)
        r_mag = float(np.linalg.norm(r_vec))
        v_mag = float(np.linalg.norm(v_vec))
        h_mag = float(np.linalg.norm(np.cross(r_vec, v_vec)))

        E = solve_kepler(M, e)
        sE, cE = np.sin(E), np.cos(E)
        sqrt1me2 = np.sqrt(max(1.0 - e * e, 0.0))
        denom_kep = 1.0 - e * cE
        cos_theta = (cE - e) / denom_kep
        sin_theta = sE * sqrt1me2 / denom_kep
        theta = np.arctan2(sin_theta, cos_theta)

        la, le, li = lam_fn(t, a)
        c_wt = np.cos(om + theta)

        # Match avg.py's steering choice so avg and ECI stay consistent.
        if result.steering == "complete":
            a2v2_over_mu = a * a * v_mag * v_mag / MU_EARTH
            C1 = la * (2.0 * a2v2_over_mu) + 2.0 * le * (e + cos_theta)
            C2 = le * (r_mag / a) * sin_theta
            C3 = li * (r_mag * v_mag / h_mag) * c_wt
            d_alpha = np.sqrt(C1 * C1 + C2 * C2)
            if d_alpha < 1e-30:
                sin_al, cos_al = 0.0, 1.0
            else:
                sin_al = -C2 / d_alpha
                cos_al = -C1 / d_alpha
            d = np.sqrt(d_alpha * d_alpha + C3 * C3)
            if d < 1e-30:
                sin_be, cos_be = 0.0, 1.0
            else:
                sin_be = -C3 / d
                cos_be = d_alpha / d
        else:                                              # quasi-circular
            a_la = a * la
            inner = a_la + le * cos_theta
            den_a = np.sqrt(4.0 * inner * inner + le * le * sin_theta ** 2)
            if den_a < 1e-30:
                sin_al, cos_al = 0.0, 1.0
            else:
                sin_al = -le * sin_theta / den_a
                cos_al = -2.0 * inner / den_a
            den_b = np.sqrt(li * li * c_wt * c_wt + 4.0 * a_la * a_la)
            if den_b < 1e-30:
                sin_be, cos_be = 0.0, 1.0
            else:
                sin_be = -li * c_wt / den_b
                cos_be = -2.0 * a_la / den_b

        v_hat = v_vec / np.linalg.norm(v_vec)
        h_vec = np.cross(r_vec, v_vec)
        h_hat = h_vec / np.linalg.norm(h_vec)
        n_hat = np.cross(h_hat, v_hat)

        v_hat = v_vec / np.linalg.norm(v_vec)
        h_vec = np.cross(r_vec, v_vec)
        h_hat = h_vec / np.linalg.norm(h_vec)
        n_hat = np.cross(h_hat, v_hat)

        # Unit by construction: the three coefficients are a direction
        # cosine set over an orthonormal triad.
        direction = (sin_al * cos_be * n_hat
                     + cos_al * cos_be * v_hat
                     + sin_be * h_hat)
        throttle = state[6] / m_t if reproduce else 1.0
        return float(np.clip(throttle, 0.0, 1.0)), direction

    return thrust_command



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _elements_to_rv(elements):
    a, e, inc, Om, om = elements
    r, v = coe_to_cart((a, e, inc, Om, om, 0.0), MU_EARTH)
    return r, v


def _orbit_curve(elements, n=200):
    a, e, inc, Om, om = elements
    Ms = np.linspace(0.0, 2.0 * np.pi, n)
    pts = np.empty((n, 3))
    for k, M in enumerate(Ms):
        r, _ = coe_to_cart((a, e, inc, Om, om, M), MU_EARTH)
        pts[k] = r
    return pts


def _wrapped_vs_t(t_d, y_rad):
    y_deg = np.mod(np.rad2deg(y_rad), 360.0)
    jumps = np.where(np.abs(np.diff(y_deg)) > 180.0)[0]
    return np.insert(t_d, jumps + 1, np.nan), np.insert(y_deg, jumps + 1, np.nan)


def _eclipse_tag(result):
    return " (cylindrical Earth shadow)" if result.eclipse else ""


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_averaged(result, out_dir, name):
    t_d = result.times / DAY_TO_SEC
    s = result.elements

    t_raan, raan_deg = _wrapped_vs_t(t_d, s[:, 3])
    t_argp, argp_deg = _wrapped_vs_t(t_d, s[:, 4])

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    panels = [
        ("a [km]",         t_d,    s[:, 0]),
        ("|e| [-]",        t_d,    np.abs(s[:, 1])),
        ("inc [deg]",      t_d,    np.rad2deg(s[:, 2])),
        ("RAAN [deg]",     t_raan, raan_deg),
        ("arg peri [deg]", t_argp, argp_deg),
        ("mass [kg]",      t_d,    s[:, 5]),
    ]
    for ax, (title, tx, y) in zip(axes.flat, panels):
        ax.plot(tx, y, "k-")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [days]")
    fig.suptitle(f"Averaged mean elements — {name}{_eclipse_tag(result)}")
    fig.tight_layout()
    fig.savefig(out_dir / "averaged_elements.png", dpi=120, bbox_inches="tight")


def _plot_costates(result, initial, target, out_dir):
    nodes = result.lambda_nodes
    a_0, a_t = initial[0], target[0]

    lam_fn = make_lambda_fn(nodes, a_0, a_t)
    a_grid = np.linspace(a_0, a_t, 200)
    interp = np.array([lam_fn(0.0, a) for a in a_grid])
    a_la_interp = interp[:, 0] * a_grid
    le_interp = interp[:, 1]
    li_interp = interp[:, 2]

    n_nodes = nodes.shape[0]
    a_nodes = np.linspace(a_0, a_t, n_nodes)
    a_nodes_RE = a_nodes / R_EARTH
    a_RE = a_grid / R_EARTH

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(a_RE, li_interp,  "b-",  label=r"$\lambda_i$")
    ax.plot(a_RE, le_interp,  "g-",  label=r"$\lambda_e$")
    ax.plot(a_RE, a_la_interp, "r-", label=r"$a \cdot \lambda_a$")
    ax.plot(a_nodes_RE, nodes[:, 2], "bo", markersize=8, fillstyle="none")
    ax.plot(a_nodes_RE, nodes[:, 1], "go", markersize=8, fillstyle="none")
    ax.plot(a_nodes_RE, nodes[:, 0], "ro", markersize=8, fillstyle="none")
    ax.axhline(0.0, color="k", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("semi-major axis [Earth radii]")
    ax.set_ylabel("optimal costates")
    ax.set_title("Optimal costates vs. SMA (open circles = nodes)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "costates.png", dpi=120, bbox_inches="tight")


def _plot_eci_elements(result, times_eci, states_eci, out_dir):
    stride = max(1, len(times_eci) // 2000)
    sl = slice(0, len(times_eci), stride)
    t_d = times_eci[sl] / DAY_TO_SEC

    M = len(t_d)
    elems = np.empty((M, 5))
    for j, k in enumerate(range(0, len(times_eci), stride)[:M]):
        r = states_eci[0, :3, k]
        v = states_eci[0, 3:6, k]
        a, e, inc, Om, om, _ = cart_to_coe(r, v, MU_EARTH)
        elems[j] = (a, e, inc, Om, om)

    # Mass from the averaged solution — honors eclipse-induced ṁ variation.
    mass = np.interp(times_eci[sl], result.times, masses_of(result))

    t_raan, raan_deg = _wrapped_vs_t(t_d, elems[:, 3])
    t_argp, argp_deg = _wrapped_vs_t(t_d, elems[:, 4])

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    panels = [
        ("a [km]",         t_d,    elems[:, 0]),
        ("|e| [-]",        t_d,    np.abs(elems[:, 1])),
        ("inc [deg]",      t_d,    np.rad2deg(elems[:, 2])),
        ("RAAN [deg]",     t_raan, raan_deg),
        ("arg peri [deg]", t_argp, argp_deg),
        ("mass [kg]",      t_d,    mass),
    ]
    for ax, (title, tx, y) in zip(axes.flat, panels):
        ax.plot(tx, y, "r-", linewidth=0.5)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [days]")
    fig.suptitle(f"Full-ECI mean elements under the optimizer's steering law"
                 f"{_eclipse_tag(result)}")
    fig.tight_layout()
    fig.savefig(out_dir / "eci_elements.png", dpi=120, bbox_inches="tight")


def _plot_compare(result, times_eci, states_eci, out_dir):
    t_avg_d = result.times / DAY_TO_SEC

    stride = max(1, len(times_eci) // 500)
    t_eci_d = times_eci[::stride] / DAY_TO_SEC

    elems_eci = np.empty((len(t_eci_d), 3))
    for j, k in enumerate(range(0, len(times_eci), stride)[: len(t_eci_d)]):
        r = states_eci[0, :3, k]
        v = states_eci[0, 3:6, k]
        a, e, inc, _, _, _ = cart_to_coe(r, v, MU_EARTH)
        elems_eci[j] = (a, e, inc)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].plot(t_avg_d, result.elements[:, 0], "k-", label="averaged")
    axes[0].plot(t_eci_d, elems_eci[:, 0], "r-", alpha=0.6, label="ECI (validation)")
    axes[0].set_ylabel("a [km]")

    axes[1].plot(t_avg_d, np.abs(result.elements[:, 1]), "k-")
    axes[1].plot(t_eci_d, elems_eci[:, 1], "r-", alpha=0.6)
    axes[1].set_ylabel("|e| [-]")

    axes[2].plot(t_avg_d, np.rad2deg(result.elements[:, 2]), "k-")
    axes[2].plot(t_eci_d, np.rad2deg(elems_eci[:, 2]), "r-", alpha=0.6)
    axes[2].set_ylabel("inc [deg]")

    for ax in axes:
        ax.set_xlabel("time [days]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"Averaged vs. full-ECI (J2) validation{_eclipse_tag(result)}")
    fig.tight_layout()
    fig.savefig(out_dir / "averaged_vs_eci.png", dpi=120, bbox_inches="tight")


def _plot_illuminated_fraction(result, out_dir, n_theta=72):
    """Paper Fig. 5.8 analogue: illuminated fraction (= 1 − shadow fraction)
    of the orbit vs. transfer time. At each averaged step, sample the orbit at
    n_theta true-anomaly values and count sun-lit points."""
    if not result.eclipse:
        return
    s = result.elements
    t_d = result.times / DAY_TO_SEC
    illum_frac = np.empty(len(result.times))

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    for k, t in enumerate(result.times):
        a, e, inc, Om, om = s[k, :5]
        jd = result.departure_date + t / DAY_TO_SEC
        sun_hat = sun_direction_eci(jd)
        pts = _orbit_curve_from_theta(a, e, inc, Om, om, thetas)
        n_illum = sum(not in_earth_shadow(pts[j], sun_hat) for j in range(n_theta))
        illum_frac[k] = n_illum / n_theta

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t_d, illum_frac, "k-")
    ax.axhline(1.0, color="k", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("transfer time [days]")
    ax.set_ylabel("illuminated fraction of orbit")
    ax.set_title("Thrust duty cycle vs. time (cylindrical Earth-shadow model)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "illuminated_fraction.png", dpi=120, bbox_inches="tight")


def _orbit_curve_from_theta(a, e, inc, Om, om, thetas):
    """ECI positions at the given true anomalies for a Keplerian orbit.

    avg.py carries eccentricity as a scalar, which is singular at e = 0. A
    circular-to-circular transfer rides that point for its whole duration,
    so the averaged solution wanders a few parts in 1e3 either side of zero
    -- harmless for the dynamics, but astro.solve_kepler requires
    0 <= e < 1 and raises. At this magnitude a negative e is numerically
    zero and draws the same circle.
    """
    e = max(e, 0.0)
    n = len(thetas)
    pts = np.empty((n, 3))
    for k, th in enumerate(thetas):
        # Convert θ → M via E (Kepler); for the orbit-curve use, this is
        # overkill — but exact.
        E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * th),
                             np.sqrt(1.0 + e) * np.cos(0.5 * th))
        M_anom = E - e * np.sin(E)
        r, _ = coe_to_cart((a, e, inc, Om, om, M_anom), MU_EARTH)
        pts[k] = r
    return pts


def _draw_trajectory_3d(ax, states_eci, initial_elements, with_earth):
    r_traj = states_eci[0, :3, :]
    init_orbit = _orbit_curve(initial_elements)
    r_f = states_eci[0, :3, -1]
    v_f = states_eci[0, 3:6, -1]
    af, ef, incf, Omf, omf, _ = cart_to_coe(r_f, v_f, MU_EARTH)
    final_orbit = _orbit_curve((af, ef, incf, Omf, omf))

    if with_earth:
        plot_earth(ax)
        traj_alpha, traj_lw = 0.35, 0.6
    else:
        traj_alpha, traj_lw = 0.75, 0.8

    ax.plot(r_traj[0], r_traj[1], r_traj[2],
            color="purple", linewidth=traj_lw, alpha=traj_alpha, label="transfer")
    ax.plot(init_orbit[:, 0], init_orbit[:, 1], init_orbit[:, 2],
            color="tab:blue", linewidth=2.2, label="initial orbit", zorder=5)
    ax.plot(final_orbit[:, 0], final_orbit[:, 1], final_orbit[:, 2],
            color="tab:red", linewidth=2.2, label="final orbit", zorder=5)
    ax.scatter(*r_traj[:, 0], color="tab:blue", s=40, zorder=6)
    ax.scatter(*r_f, color="tab:red", s=40, zorder=6)

    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
    ax.set_zlabel("z [km]")
    set_axes_equal(ax)
    ax.legend(loc="upper right", fontsize=9)


def _plot_trajectory_3d(result, states_eci, initial_elements, out_dir, title_root):
    for suffix, with_earth, label in [
        ("", True, ""),
        ("_bare", False, "   (no Earth)"),
    ]:
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection="3d")
        _draw_trajectory_3d(ax, states_eci, initial_elements, with_earth=with_earth)
        ax.set_title(f"{title_root}, {result.t_f/DAY_TO_SEC:.1f} days" + label)
        fig.tight_layout()
        fig.savefig(out_dir / f"trajectories{suffix}.png",
                    dpi=120, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_and_plot(name, initial, target, mass_0, thrust_params, *,
                 n_nodes, t_f_bounds, t_f_guess,
                 eclipse=False, departure_date=None,
                 steering="quasi_circular",
                 maxiter=300, show=False, title_root=None,
                 reproduce=False, dry_mass=None,
                 eci_rtol=1e-9, eci_atol=1e-9, n_eci=30000):
    """Full pipeline: optimize → validate in ECI → render all panels.

    Saves plots under scenarios/plots/<name>/. Returns (result, times_eci,
    states_eci) for interactive use.
    """
    from constants import JD_J2000
    if departure_date is None:
        departure_date = JD_J2000

    out_dir = PLOT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    title_root = title_root or name

    # 1. Solve the NLP
    print(f"[1/3] Solving the averaged NLP (SLSQP, {n_nodes} nodes, "
          f"eclipse={'on' if eclipse else 'off'})...")
    result = optimize_transfer(
        initial, target, mass_0, thrust_params,
        n_nodes=n_nodes, objective="time",
        t_f_bounds=t_f_bounds, t_f_guess=t_f_guess,
        eclipse=eclipse, departure_date=departure_date,
        steering=steering,
        verbose=True, maxiter=maxiter,
    )
    mass_f = result.elements[-1, 5]
    power, eta, isp = thrust_params
    dv = G0 * isp * np.log(mass_0 / max(mass_f, 1.0)) * 1e-3

    print()
    print(f"  success           : {result.success}")
    print(f"  message           : {result.message}")
    print(f"  t_f               : {result.t_f/DAY_TO_SEC:8.3f} days")
    print(f"  m_f/m_0           : {mass_f/mass_0:8.4f}")
    print(f"  Δv                : {dv:8.4f} km/s")
    print(f"  final (a, e, i)   : {result.elements[-1, 0]:.1f} km, "
          f"{result.elements[-1, 1]:.5f}, {np.rad2deg(result.elements[-1, 2]):.3f}°")

    _plot_averaged(result, out_dir, name)
    _plot_costates(result, initial, target, out_dir)
    _plot_illuminated_fraction(result, out_dir)

    # 2. Validate in the full ECI Simulator
    print()
    print("[2/3] Validating in the full ECI sim (J2 + thrust)...")
    r0, v0 = _elements_to_rv(initial)
    # Thrust is physical and constant; the propagator divides by its own
    # mass. Sizing the thruster this way makes throttle 1.0 deliver exactly
    # 2*eta*P/(m*g0*Isp), the acceleration avg.py assumes.
    thruster = Thruster(max_thrust=2.0 * eta * power / (G0 * isp), isp=isp)
    if dry_mass is None:
        dry_mass = 0.5 * mass_0
    command = thrust_command_from_result(result, initial[0], target[0],
                                         reproduce=reproduce)
    sat = Satellite(r=r0, v=v0, mass=mass_0, area=1.0, cd=2.2, name=name,
                    thruster=thruster, dry_mass=dry_mass,
                    thrust_command=command)
    sim = Simulator([sat], perturbations=("J2",), earth_rotation=False,
                    rtol=eci_rtol, atol=eci_atol)
    t_eval = np.linspace(0.0, result.t_f, n_eci)
    times_eci, states_eci = sim.propagate((0.0, result.t_f), t_eval=t_eval)

    r_f = states_eci[0, :3, -1]
    v_f = states_eci[0, 3:6, -1]
    a_f, e_f, i_f, _, _, _ = cart_to_coe(r_f, v_f, MU_EARTH)
    print(f"  ECI final a       : {a_f:.1f} km   (target {target[0]:.1f})")
    print(f"  ECI final e       : {e_f:.4f}      (target ~0)")
    print(f"  ECI final i       : {np.rad2deg(i_f):.3f}°")

    # Same layout as the GPS scenarios' propagation.npz, plus the averaged
    # solution, so animate.py can replay the flight against its plan.
    np.savez_compressed(out_dir / "propagation.npz", times=times_eci, states=states_eci,
                        avg_times=result.times, avg_elements=result.elements)

    _plot_compare(result, times_eci, states_eci, out_dir)
    _plot_eci_elements(result, times_eci, states_eci, out_dir)

    print()
    print("[3/3] Rendering 3D trajectory...")
    _plot_trajectory_3d(result, states_eci, initial, out_dir, title_root)

    print(f"\nplots saved to {out_dir}/")
    if show:
        plt.show()
    return result, times_eci, states_eci
