"""RAAN-phasing demo: 6 sats from a common LEO parking orbit → 60° RAAN spread.

Each sat executes a symmetric trapezoid-in-SMA maneuver (prograde burn →
coast → retrograde burn). During the full maneuver, differential J2 nodal
regression spreads the RAANs. All sats return to the parking SMA, so going
forward the constellation is RAAN-locked (identical Ω̇).

A 10-day no-thrust tail validates the RAAN-locking: six near-parallel Ω(t)
lines after t_total.

    python -m scenarios.raan_phasing
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from astro import cart_to_coe
from constants import DAY_TO_SEC, JD_J2000, MU_EARTH, R_EARTH
from lowthrust.phasing import (
    j2_omega_dot,
    make_phasing_commands,
    phasing_thruster,
    plan_trapezoid,
)
from plots import PLOT_DIR, plot_earth, set_axes_equal
from sim import Satellite, Simulator

NAME = "raan_phasing"

PARKING = (R_EARTH + 500.0, 1e-4, np.deg2rad(55.0))    # a, e, i
THRUST_PARAMS = (20e3, 0.65, 3300.0)                   # 20 kW, η=0.65, I_sp=3300 s
MASS_0 = 1200.0
T_TOTAL = 140.0 * DAY_TO_SEC
T_TAIL = 15.0 * DAY_TO_SEC                              # no-thrust validation tail
ECLIPSE = False
DEPARTURE_DATE_JD = JD_J2000
PARKING_RAAN = 0.0
DRY_MASS = 600.0                                         # propellant floor [kg]

# All-positive spread: every sat burns up above parking (no sub-Earth dip).
# Covers 360° in 60° steps using differential J2 drift relative to sat 0.
TARGET_DELTA_RAAN_DEG = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])


def run(show=True, constant_accel=False, ms=False):
    # The MS planner writes alongside, not over, the closed-form figures: the
    # two differ precisely in the bias this module removes, and results.md
    # records the closed-form numbers.
    out_dir = PLOT_DIR / (NAME + "_ms" if ms else NAME)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = np.deg2rad(TARGET_DELTA_RAAN_DEG)
    if ms:
        from lowthrust.phasing_ms import plan_trapezoid_ms
        print(f"[1/3] MS planner — per-sat 2D root-find with real sim ({len(targets)} sats, "
              f"T_total={T_TOTAL/DAY_TO_SEC:.1f} d, eclipse={ECLIPSE})")
        plan = plan_trapezoid_ms(PARKING, targets, T_TOTAL, THRUST_PARAMS, MASS_0,
                                 eclipse=ECLIPSE, departure_date=DEPARTURE_DATE_JD,
                                 parking_raan=PARKING_RAAN,
                                 perturbations=("J2",), earth_rotation=False,
                                 constant_accel=constant_accel,
                                 dry_mass=DRY_MASS, verbose=True)
    else:
        plan = plan_trapezoid(PARKING, targets, T_TOTAL, THRUST_PARAMS, MASS_0,
                              eclipse=ECLIPSE, departure_date=DEPARTURE_DATE_JD,
                              parking_raan=PARKING_RAAN)
        print(f"[1/3] Closed-form planner ({len(targets)} sats, T_total={T_TOTAL/DAY_TO_SEC:.1f} d, "
              f"eclipse={ECLIPSE})")
    print(f"       a_T = {plan.a_T*1e3:.4e} m/s², Ω̇₀ = "
          f"{np.rad2deg(j2_omega_dot(*PARKING))*DAY_TO_SEC:+.4f} °/day")
    print(f"  {'sat':>3} {'ΔΩ tgt [°]':>11} {'f_up':>6} {'f_dn':>6} "
          f"{'Δa [km]':>10} {'T_up [d]':>9} {'T_dn [d]':>9} {'T_c [d]':>9}")
    for k in range(len(targets)):
        print(f"  {k:>3} {TARGET_DELTA_RAAN_DEG[k]:>11.2f} "
              f"{plan.f_sun_up[k]:>6.3f} {plan.f_sun_dn[k]:>6.3f} "
              f"{plan.delta_a[k]:>10.3f} "
              f"{plan.t_burn_up[k]/DAY_TO_SEC:>9.3f} "
              f"{plan.t_burn_dn[k]/DAY_TO_SEC:>9.3f} "
              f"{plan.t_coast[k]/DAY_TO_SEC:>9.3f}")

    # 6 identical sats at parking state (RAAN=0, arg_peri=0, M=0 initially).
    commands = make_phasing_commands(plan, eclipse=ECLIPSE,
                                     departure_date=DEPARTURE_DATE_JD,
                                     constant_accel=constant_accel,
                                     mass_0=MASS_0)
    thruster = phasing_thruster(plan, MASS_0, THRUST_PARAMS[2])
    sats = [
        Satellite.from_elements(
            elements=(*PARKING, 0.0, 0.0, 0.0),
            mass=MASS_0, area=1.0, cd=2.2, name=f"sat{k}",
            thruster=thruster, dry_mass=DRY_MASS, thrust_command=commands[k],
        )
        for k in range(len(targets))
    ]
    sim = Simulator(sats, perturbations=("J2",), earth_rotation=False)

    t_end = T_TOTAL + T_TAIL
    t_eval = np.linspace(0.0, t_end, 3000)
    print(f"\n[2/3] Propagating ECI (J2 + bang-bang thrust, {t_end/DAY_TO_SEC:.1f} d)")
    times, states = sim.propagate((0.0, t_end), t_eval=t_eval)

    # Reduce to classical elements per step.
    N, _, M = states.shape
    elems = np.empty((N, 6, M))
    for i in range(N):
        for k in range(M):
            elems[i, :, k] = cart_to_coe(states[i, :3, k], states[i, 3:6, k], MU_EARTH)

    # Verification numbers.
    idx_end = int(np.searchsorted(times, T_TOTAL))
    a_f = elems[:, 0, idx_end]
    om_f = np.unwrap(elems[:, 3, :], axis=1)[:, idx_end]
    om_ref = om_f[0]
    # Wrap to [0, 360), not +-180: the targets run 0 to 300, so a +-180 wrap
    # reports 300.0 as -58.7 and the bars read as though three satellites
    # went the wrong way. The error below stays signed and small, since it
    # is wrapped separately.
    achieved_deg = np.rad2deg((om_f - om_ref) % (2.0 * np.pi))

    print(f"\n[3/3] Verification at t = {T_TOTAL/DAY_TO_SEC:.1f} d")
    print(f"  {'sat':>3} {'a_f [km]':>12} {'a_f − a₀ [km]':>14} "
          f"{'ΔΩ achieved [°]':>16} {'target [°]':>12} {'error [°]':>10} "
          f"{'prop [kg]':>10}")
    for k in range(N):
        err = achieved_deg[k] - TARGET_DELTA_RAAN_DEG[k]
        err = (err + 180.0) % 360.0 - 180.0
        print(f"  {k:>3} {a_f[k]:>12.3f} {a_f[k]-PARKING[0]:>14.4f} "
              f"{achieved_deg[k]:>16.3f} {TARGET_DELTA_RAAN_DEG[k]:>12.2f} "
              f"{err:>10.3f} {MASS_0 - states[k, 6, idx_end]:>10.2f}")

    # Plots
    cmap = plt.get_cmap("tab10")
    colors = [cmap(k) for k in range(N)]
    t_d = times / DAY_TO_SEC

    # 1. a(t)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(N):
        ax.plot(t_d, elems[i, 0, :], color=colors[i],
                label=f"sat {i} (ΔΩ={TARGET_DELTA_RAAN_DEG[i]:+.0f}°)")
    ax.axhline(PARKING[0], color="k", linewidth=0.5, alpha=0.5, linestyle="--",
               label="parking a₀")
    ax.axvline(T_TOTAL / DAY_TO_SEC, color="gray", linewidth=0.5, alpha=0.5,
               linestyle=":", label="t_total")
    ax.set_xlabel("time [days]")
    ax.set_ylabel("a [km]")
    ax.set_title("SMA trapezoids (bang-bang tangential thrust)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "sma.png", dpi=120, bbox_inches="tight")

    # 2. Ω(t), unwrapped, shown relative to sat 0 to make the spread visible.
    raan_unwrap = np.unwrap(elems[:, 3, :], axis=1)
    raan_rel_deg = np.rad2deg(raan_unwrap - raan_unwrap[0:1, :])
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(N):
        ax.plot(t_d, raan_rel_deg[i], color=colors[i],
                label=f"sat {i} → {TARGET_DELTA_RAAN_DEG[i]:+.0f}°")
    for tgt in TARGET_DELTA_RAAN_DEG[1:]:
        ax.axhline(tgt, color="gray", linewidth=0.5, alpha=0.4, linestyle=":")
    ax.axvline(T_TOTAL / DAY_TO_SEC, color="gray", linewidth=0.5, alpha=0.5,
               linestyle=":")
    ax.set_xlabel("time [days]")
    ax.set_ylabel("Ω − Ω_sat0  [deg]")
    ax.set_title("RAAN spread (zero before t=0, locked after t_total)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "raan.png", dpi=120, bbox_inches="tight")

    # 3. Ω̇(t) numerical — should fan apart during burns, collapse to one curve after.
    dt = np.diff(times)
    omega_dot = np.diff(raan_unwrap, axis=1) / dt            # rad/s
    t_mid = 0.5 * (times[:-1] + times[1:]) / DAY_TO_SEC
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(N):
        ax.plot(t_mid, np.rad2deg(omega_dot[i]) * DAY_TO_SEC, color=colors[i],
                label=f"sat {i}", linewidth=0.8)
    ax.axvline(T_TOTAL / DAY_TO_SEC, color="gray", linewidth=0.5, alpha=0.5,
               linestyle=":")
    ax.set_xlabel("time [days]")
    ax.set_ylabel(r"$\dot\Omega$  [deg/day]")
    ax.set_title("Nodal regression rate (differential during maneuver, locked after)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "raan_rate.png", dpi=120, bbox_inches="tight")

    # 4. Final-state bar chart: achieved vs target.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    idx = np.arange(N)
    width = 0.35
    ax.bar(idx - width / 2, TARGET_DELTA_RAAN_DEG, width,
           color="lightgray", edgecolor="k", label="target")
    ax.bar(idx + width / 2, achieved_deg, width, color=colors, label="achieved")
    ax.set_xticks(idx, [f"sat {k}" for k in range(N)])
    ax.axhline(0.0, color="k", linewidth=0.5)
    ax.set_ylabel("ΔΩ at t_total [deg]")
    ax.set_title(f"Achieved vs target RAAN offsets  (t = {T_TOTAL/DAY_TO_SEC:.0f} d)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "final_raan_bar.png", dpi=120, bbox_inches="tight")

    # 5. 3D view of final constellation: one orbit per sat at t_total.
    _plot_3d_final_constellation(elems, idx_end, out_dir)

    print(f"\nplots saved to {out_dir}/")
    if show:
        plt.show()

    return plan, times, states


def _plot_3d_final_constellation(elems, idx, out_dir, n_pts=200):
    """6 final orbits (one per sat) around Earth, colored distinctly."""
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    plot_earth(ax)

    cmap = plt.get_cmap("tab10")
    N = elems.shape[0]
    thetas = np.linspace(0.0, 2.0 * np.pi, n_pts)
    for i in range(N):
        a, e, inc, Om, om = elems[i, :5, idx]
        pts = np.empty((n_pts, 3))
        for j, th in enumerate(thetas):
            E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * th),
                                 np.sqrt(1.0 + e) * np.cos(0.5 * th))
            M = E - e * np.sin(E)
            from astro import coe_to_cart
            r, _ = coe_to_cart((a, e, inc, Om, om, M), MU_EARTH)
            pts[j] = r
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=cmap(i),
                linewidth=1.3, label=f"sat {i} (Ω={np.rad2deg(Om):.1f}°)")
    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
    ax.set_zlabel("z [km]")
    ax.set_title(f"Final constellation at t_total = {T_TOTAL/DAY_TO_SEC:.0f} d")
    set_axes_equal(ax)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "final_constellation_3d.png", dpi=120, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--constant-accel", action="store_true",
        help="Hold acceleration at plan.a_T by throttling down as mass falls, "
             "isolating the sim's mass model. The planner is mass-aware "
             "either way, so this pairing is inconsistent and its smaller "
             "errors are cancellation, not accuracy. Default lets "
             "acceleration rise as propellant burns.",
    )
    parser.add_argument(
        "--ms", action="store_true",
        help="Solve burn durations by per-satellite root-find against the real "
             "sim (phasing_ms) instead of the closed form. Removes the Jensen "
             "and mass-depletion biases; costs minutes instead of seconds.",
    )
    args = parser.parse_args()
    run(show=not args.no_show, constant_accel=args.constant_accel, ms=args.ms)


if __name__ == "__main__":
    main()
