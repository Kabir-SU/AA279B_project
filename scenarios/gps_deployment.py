"""300 km equatorial injection -> GPS-like Walker 24/6/1.

Run: python -m scenarios.gps_deployment --mode one   # or third / full
The planner targets orbit elements; final slot phasing is only an initial guess.
Impulse-limited runs use fuel progress for steering and stop at the planner's
fuel budget, with a maximum-time cap (default 3x planned duration).
GPS orbit reference: https://www.gps.gov/space-segment
"""

import argparse
from pathlib import Path

import numpy as np
from astro import (
    cart_to_coe,
    coe_to_cart,
    j2_reference,
    latitude_rate,
    secular_rates,
    wrap_to_pi,
)
from constants import (
    DAY_TO_SEC,
    G0,
    J2,
    LEO_RHO_0,
    LEO_SCALE_HEIGHT,
    MU_EARTH,
    R_EARTH,
)
from lowthrust.control import edelbaum_open_loop, ruggiero_feedback
from lowthrust.planner import algorithm_1, make_w_ecl
from plots import finish_plots, plot_target_constellation, summary
from scipy.integrate import trapezoid
from sim import Satellite, Simulator, Thruster, walker

GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)
NSTEPS = 10000


def target_rates():
    """Secular J2 node and argument-of-latitude rates of the target shell."""
    return secular_rates(GPS_A, 0.0, GPS_I)[0], latitude_rate(GPS_A, GPS_I)


CONTROLLERS = ("open-loop", "ruggiero")


def make_command(profile, target, eclipses=True, impulse_limited=False,
                 control="open-loop"):
    """Steering for this scenario; see `control` for the laws themselves.

    "open-loop" replays the Algorithm 1 beta profile and is the baseline.
    "ruggiero" closes on `target`, a tuple (a, inclination), and so responds
    to the eccentricity that eclipse-interrupted thrust builds up, which the
    open-loop law cannot by construction. It does not target RAAN: the node
    is bought with launch timing instead, by iterating the injection
    longitude, which costs no propellant.
    """
    if control == "open-loop":
        return edelbaum_open_loop(
            profile, eclipses=eclipses, impulse_limited=impulse_limited
        )
    a_target, inc_target = target
    if control == "ruggiero":
        # Time-to-go blend of Ruggiero's per-element directions, with the
        # eccentricity barrier that time-to-go alone cannot supply. The
        # barrier carries the whole eccentricity weighting: a constant
        # multiplier on top of it never relaxes, so late in the transfer a
        # physically irrelevant e ~ 1e-4 still produces a weight that
        # cancels a real 90 km altitude error, the blend collapses, and the
        # throttle taper reads that as "arrived" 65 km short.
        return ruggiero_feedback(
            a_target, inc_target, eclipses=eclipses,
            eccentricity_gain=2000.0, switch_softness=0.05,
        )
    raise ValueError(f"control must be one of {CONTROLLERS}; got {control!r}")


def build(
    mode="one",
    eclipses=True,
    satellite=0,
    impulse_limited=False,
    control="open-loop",
):
    count = {"one": 1, "third": 8, "full": 24}[mode]
    indices = [satellite] if count == 1 else np.arange(0, 24, 24 // count)
    targets = walker(24, 6, 1, GPS_A, 0.0, 55.0, 500.0, 5.0)
    eclipse = make_w_ecl(lambda t: [1.0, 0.0, 0.0]) if eclipses else lambda *args: 1.0
    node_rate, u_rate = target_rates()
    satellites, profiles, selected = [], [], []
    for index in indices:
        plane, slot = divmod(int(index), 4)
        target_node = plane * np.pi / 3
        target_u = 2 * np.pi * (slot / 4 + plane / 24)  # Walker F=1
        initial_node = target_node
        # Pick the otherwise-free initial steering axis to account for the
        # planner's predicted J2 precession. This does not modify Algorithm 1.
        for _ in range(4):
            dv, duration, dn, profile = algorithm_1(
                0,
                R_EARTH + 300,
                GPS_A,
                0,
                GPS_I,
                initial_node,
                500,
                3000,
                1.0,
                LEO_RHO_0,
                LEO_SCALE_HEIGHT,
                2.2,
                5e-6,
                500,
                eclipse,
                return_details=True,
            )
            corrected = target_node + node_rate * duration - dn
            if abs(wrap_to_pi(corrected - initial_node)) < 1e-8:
                break
            initial_node = corrected
        # Keep the command's equatorial steering axis consistent with profile.
        initial_node = profile["Omega"][0]
        n = np.sqrt(MU_EARTH / profile["a"] ** 3)
        c = np.cos(profile["i"])
        u_dot = n + 0.75 * J2 * n * (R_EARTH / profile["a"]) ** 2 * (8 * c * c - 2)
        accumulated_u = trapezoid(u_dot, profile["t"])
        initial_longitude = initial_node + target_u + u_rate * duration - accumulated_u
        satellites.append(
            Satellite.from_elements(
                (R_EARTH + 300, 0, 0, 0, 0, initial_longitude),
                mass=500,
                area=5,
                cd=2.2,
                name=f"w{plane}_{slot}",
                thruster=Thruster(1.0, 3000),
                dry_mass=250,
                thrust_command=make_command(
                    profile,
                    (GPS_A, GPS_I),
                    eclipses,
                    impulse_limited,
                    control,
                ),
            )
        )
        profiles.append(profile)
        selected.append(targets[int(index)])
        fuel = 500 * (-np.expm1(-dv * 1000 / (3000 * G0)))
        print(
            f"w{plane}_{slot}: {duration / DAY_TO_SEC:.2f} days, "
            f"{dv * 1000:.1f} m/s, planned fuel {fuel:.2f} kg",
            flush=True,
        )
    return satellites, profiles, selected


def close_slot_phase(sats, times, states, targets, end, window):
    """Second stage: a drift trapezoid that closes the slot phase error.

    The steering laws deliberately leave this undone -- Ruggiero "explicitly
    omits true-anomaly targeting", Varga's Q-law "leaves final anomaly free"
    -- and Apa's drift-orbit optimization likewise neglects phasing cost and
    estimates it afterwards (Sect. 6.5.2). So phase is a separate stage, the
    low-thrust counterpart of `impulsive.deployment.plan_phasing`.

    It works because phase and RAAN respond very differently to the same
    knob. Both are driven by a semimajor-axis offset, but at GPS altitude
    the along-track rate 1.5*n*da/a is ~500x the nodal rate, so a stage
    sized for a hundred degrees of phase costs grams and perturbs the node
    by hundredths of a degree.

    Returns (times, states) for the stage, continuing from `states[..., -1]`.
    """
    from lowthrust.phasing import make_phasing_commands, plan_phase_trapezoid

    _, u_rate = target_rates()
    n_target = np.sqrt(MU_EARTH / GPS_A**3)
    thrust_params = (1.0, 3000.0)          # matches the Thruster in build()
    staged = []
    print(f"\nClosing slot phase over {window / DAY_TO_SEC:.2f} days "
          f"({len(sats)} satellites)...", flush=True)
    # Mean, not osculating, semimajor axis. J2 short-period oscillation at
    # this altitude is of the same order as the transfer's real SMA error
    # (findings Sect. 4 measures osculating minus mean at +1.67 km), so a
    # single end-of-transfer sample turns that oscillation into a fictitious
    # secular drift -- worth 3.6 deg over a 40-day stage, which is larger
    # than the error being corrected. Averaging over the last two
    # revolutions removes it.
    period = 2.0 * np.pi * np.sqrt(GPS_A**3 / MU_EARTH)
    window_start = np.searchsorted(times, times[-1] - 2.0 * period)
    for j, target in enumerate(targets):
        a, _, _, _, omega, mean = cart_to_coe(
            states[j, :3, -1], states[j, 3:6, -1], MU_EARTH
        )
        a_mean = float(np.mean([
            cart_to_coe(states[j, :3, k], states[j, 3:6, k], MU_EARTH)[0]
            for k in range(window_start, states.shape[2])
        ]))
        target_u = cart_to_coe(target.r, target.v, MU_EARTH)[5] + u_rate * end
        phase_error = wrap_to_pi(omega + mean - target_u)
        # The transfer does not finish exactly at GPS_A, and that residual
        # keeps moving the phase for the whole stage. Aim at where the error
        # will be, not where it is.
        drift = (np.sqrt(MU_EARTH / a_mean**3) - n_target) * window
        plan = plan_phase_trapezoid(
            (a_mean, 0.0, GPS_I), np.array([-(phase_error + drift)]), window,
            thrust_params, np.array([states[j, 6, -1]]),
        )
        staged.append((plan, make_phasing_commands(plan, mass_0=None)[0]))

    stage_sats = [
        Satellite(
            r=states[j, :3, -1].copy(), v=states[j, 3:6, -1].copy(),
            mass=float(states[j, 6, -1]), area=5.0, cd=2.2,
            name=sats[j].name, thruster=Thruster(1.0, 3000),
            dry_mass=sats[j].dry_mass, thrust_command=cmd,
        )
        for j, (_, cmd) in enumerate(staged)
    ]
    sim = Simulator(stage_sats, perturbations=("J2", "drag"),
                    rtol=1e-8, atol=1e-10)
    times, out = sim.propagate(
        (0, window), t_eval=np.linspace(0, window, NSTEPS), max_step=180
    )
    print(f"  {'sat':>6} {'da [km]':>9} {'before [deg]':>13} "
          f"{'after [deg]':>12} {'prop [kg]':>10} {'a err [km]':>11} {'e':>9}")
    for j, target in enumerate(targets):
        a, _, _, _, omega, mean = cart_to_coe(
            out[j, :3, -1], out[j, 3:6, -1], MU_EARTH
        )
        target_u = (cart_to_coe(target.r, target.v, MU_EARTH)[5]
                    + u_rate * (end + times[-1]))
        before = np.rad2deg(wrap_to_pi(
            -staged[j][0].delta_theta_targets[0]))
        after = np.rad2deg(wrap_to_pi(omega + mean - target_u))
        e_f = cart_to_coe(out[j, :3, -1], out[j, 3:6, -1], MU_EARTH)[1]
        print(f"  {sats[j].name:>6} {staged[j][0].delta_a[0]:>9.2f} "
              f"{before:>13.2f} {after:>12.2f} "
              f"{states[j, 6, -1] - out[j, 6, -1]:>10.3f} "
              f"{a - GPS_A:>11.3f} {e_f:>9.2e}")
    return times, out


def run(
    mode="one",
    show=True,
    plan_only=False,
    days=None,
    eclipses=True,
    satellite=0,
    impulse_limited=False,
    max_days=None,
    control="open-loop",
    phase_days=None,
):
    sats, profiles, targets = build(
        mode, eclipses, satellite, impulse_limited, control
    )
    end = max(p["t"][-1] for p in profiles)
    if plan_only:
        return sats, profiles, targets
    if days is not None:
        end = min(end, days * DAY_TO_SEC)
    if max_days is not None:
        # Sets the horizon outright, unlike --days which only truncates. A
        # feedback law that spends thrust holding eccentricity climbs more
        # slowly than the Edelbaum plan assumes, so it needs room to finish.
        end = max_days * DAY_TO_SEC
    elif impulse_limited:
        end = 3 * end
    print(
        f"Propagating {len(sats)} satellites for {end / DAY_TO_SEC:.2f} days...",
        flush=True,
    )
    sim = Simulator(sats, perturbations=("J2", "drag"), rtol=1e-8, atol=1e-10)
    mass_targets = np.array([p["m"][-1] for p in profiles]) if impulse_limited else None
    times, states = sim.propagate(
        (0, end),
        t_eval=np.linspace(0, end, NSTEPS),
        max_step=180,
        target_masses=mass_targets,
    )
    end = times[-1]
    if impulse_limited:
        spent = np.all(states[:, 6, -1] <= mass_targets + 1.1e-6)
        print(
            f"Impulse budget {'met' if spent else 'not met before time cap'} at {end / DAY_TO_SEC:.2f} days."
        )
    name = f"gps_deployment_{mode}" + ("" if eclipses else "_no_eclipse")
    if control != "open-loop":
        name += f"_{control}"
    if satellite and mode == "one":
        name += f"_sat{satellite}"
    if impulse_limited:
        name += "_impulse"
    references = np.array(
        [j2_reference(cart_to_coe(s.r, s.v, MU_EARTH), times) for s in targets]
    )
    summary(
        times,
        states,
        sats,
        name=name,
        show=False,
        plot_endpoints=True,
        target_elements=references,
    )

    node_rate, u_rate = target_rates()
    planes = [
        (GPS_A, 0, GPS_I, plane * np.pi / 3 + node_rate * end, 0, 0)
        for plane in range(6)
    ]
    expected = []
    print("Osculating errors at the propagation end relative to moving Walker targets:")
    for j, target in enumerate(targets):
        a, e, inc, node, omega, mean = cart_to_coe(
            states[j, :3, -1], states[j, 3:6, -1], MU_EARTH
        )
        target_coe = list(cart_to_coe(target.r, target.v, MU_EARTH))
        target_coe[3] += node_rate * end
        target_coe[5] += u_rate * end
        expected.append(coe_to_cart(target_coe, MU_EARTH)[0])
        phase_error = wrap_to_pi(omega + mean - target_coe[5])
        print(
            f"{sats[j].name}: altitude={a - R_EARTH:.1f} km, e={e:.4f}, "
            f"i={np.rad2deg(inc):.2f} deg, "
            f"RAAN error={np.rad2deg(wrap_to_pi(node - target_coe[3])):.2f} deg, "
            f"phase error={np.rad2deg(phase_error):.2f} deg, "
            f"fuel={500 - states[j, 6, -1]:.2f} kg"
        )
    if phase_days is not None:
        close_slot_phase(sats, times, states, targets, end,
                         phase_days * DAY_TO_SEC)

    plot_target_constellation(
        states[:, :3, -1],
        expected,
        planes,
        name=name,
        title="GPS-like Walker 24/6/1 target and propagated endpoints",
        final_velocities=states[:, 3:6, -1],
    )
    output = Path(__file__).parent / "plots" / name
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "propagation.npz", times=times, states=states)
    print(
        "Slot phases are initial guesses; the planner does not enforce final phasing."
    )
    finish_plots(show)
    return times, states


def main(default_eclipses=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("one", "third", "full"), default="one")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--satellite",
        type=int,
        choices=range(24),
        default=0,
        help="Walker satellite index for --mode one (4 selects plane 1, slot 0).",
    )
    parser.add_argument(
        "--impulse-limited",
        action="store_true",
        help="Run until the planner's propellant/impulse budget is spent.",
    )
    parser.add_argument(
        "--max-days",
        type=float,
        help="Propagate this many days, overriding the plan's nominal "
             "duration. Use it to give a feedback controller room to "
             "converge; --days only truncates.",
    )
    parser.add_argument(
        "--phase-days",
        type=float,
        help="After the transfer, run a drift trapezoid for this many days "
             "to close the slot phase the steering laws leave open. Phase "
             "is ~500x cheaper than RAAN per km of semimajor-axis offset, "
             "so this costs grams.",
    )
    parser.add_argument(
        "--control", choices=CONTROLLERS, default="open-loop",
        help="Steering law. open-loop replays the plan; the others close on "
             "the target elements.",
    )
    parser.add_argument(
        "--days", type=float, help="Truncate propagation for a quick check."
    )
    parser.add_argument(
        "--eclipses", action=argparse.BooleanOptionalAction, default=default_eclipses
    )
    args = parser.parse_args()
    run(
        args.mode,
        show=not args.no_show,
        plan_only=args.plan_only,
        days=args.days,
        eclipses=args.eclipses,
        satellite=args.satellite,
        impulse_limited=args.impulse_limited,
        max_days=args.max_days,
        phase_days=args.phase_days,
        control=args.control,
    )


if __name__ == "__main__":
    main()
