"""Ruggiero feedback flown on the MEE package's GPS scenario, for comparison.

Run: python -m scenarios.gps_mee_ruggiero [--drag] [--days 120]

`mee/` and `gps_deployment` solve different GPS problems -- 500 km at 55 deg
on a 1200 kg, 0.80 N bus against 300 km equatorial on a 500 kg, 1 N bus -- so
their propellant figures cannot be compared directly. This flies
`lowthrust.control.ruggiero_feedback` from the MEE parking orbit with the MEE
vehicle and epoch, all taken from `mee.constellation` rather than restated,
so the result sits beside the MEE no-wait minimum-time reference in
`mee/RESULTS.md`.

Like that reference it closes a, e and i only: no LEO wait, so no RAAN or
in-plane phase targeting. Drag is off by default because the reference is
from the no-drag base case.
"""

import argparse
from pathlib import Path

import numpy as np
from astro import cart_to_coe
from constants import DAY_TO_SEC, G0, MU_EARTH, R_EARTH
from lowthrust.control import ruggiero_feedback
from mee import constellation as C
from sim import Satellite, Simulator, Thruster
from sun import sun_direction_eci

# The MEE base case's no-wait minimum-time transfer (mee/RESULTS.md,
# "Headline numbers (base case)"). Quoted, not recomputed: reproducing it
# means running the MEE NLP.
MEE_REFERENCE = {"days": 69.61, "propellant_kg": 132.0}
DRY_MASS = 600.0      # never reached; required for finite thrust
TOLERANCES = (10.0, 1e-3, 1e-3)   # ruggiero_feedback's default deadband


def run(drag=False, days=120.0, samples=4000):
    a_target = C.A_GPS
    sun = lambda t: sun_direction_eci(C.JD0 + t / DAY_TO_SEC)
    command = ruggiero_feedback(
        a_target, C.INC, eclipses=True, sun_direction=sun, thrust=C.SC.thrust_N,
        eccentricity_gain=2000.0, switch_softness=0.05, tolerances=TOLERANCES,
    )
    sat = Satellite.from_elements(
        elements=(R_EARTH + C.PARK_ALT, 0.0, C.INC, C.RAAN0, 0.0, 0.0),
        mass=C.M0, area=C.AREA, cd=C.CD, name="ruggiero",
        thruster=Thruster(C.SC.thrust_N, C.SC.isp_s), dry_mass=DRY_MASS,
        thrust_command=command,
    )
    perturbations = ("J2", "drag") if drag else ("J2",)
    t_end = days * DAY_TO_SEC
    # Same integrator settings as the other feedback runs (scenarios/_sso.py).
    # The Simulator defaults are 1e-12, which over a 120-day eclipsing spiral
    # runs for tens of minutes for no gain at this deadband.
    times, states = Simulator([sat], perturbations=perturbations,
                              rtol=1e-9, atol=1e-11).propagate(
        (0.0, t_end), t_eval=np.linspace(0.0, t_end, samples), max_step=120)

    elems = np.array([cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)
                      for k in range(times.size)])
    a, e, inc = elems[:, 0], elems[:, 1], elems[:, 2]
    inside = ((np.abs(a - a_target) <= TOLERANCES[0]) & (e <= TOLERANCES[1])
              & (np.abs(inc - C.INC) <= TOLERANCES[2]))
    # Arrival is the first sample after which the orbit stays in the deadband.
    still_out = np.flatnonzero(~inside)
    k = 0 if still_out.size == 0 else still_out[-1] + 1
    arrived = k < times.size

    print(f"MEE GPS scenario, Ruggiero feedback: {C.PARK_ALT:.0f} km / "
          f"{np.rad2deg(C.INC):.0f} deg -> {a_target - R_EARTH:.0f} km, "
          f"{C.M0:.0f} kg, {C.SC.thrust_N:.3f} N, Isp {C.SC.isp_s:.0f} s, "
          f"eclipse on, drag {'on' if drag else 'off'}")
    if not arrived:
        print(f"Did not settle inside the deadband within {days:.0f} days: "
              f"a err {a[-1] - a_target:+.1f} km, e {e[-1]:.5f}, "
              f"i err {np.rad2deg(inc[-1] - C.INC):+.4f} deg")
        return None
    prop = C.M0 - states[0, 6, k]
    dv = C.SC.isp_s * G0 * np.log(C.M0 / states[0, 6, k])
    print(f"Arrived day {times[k] / DAY_TO_SEC:.2f}: propellant {prop:.1f} kg, "
          f"dv {dv:.0f} m/s; a err {a[k] - a_target:+.2f} km, e {e[k]:.5f}, "
          f"i err {np.rad2deg(inc[k] - C.INC):+.4f} deg")
    print(f"MEE no-wait min-time reference (mee/RESULTS.md): "
          f"day {MEE_REFERENCE['days']:.2f}, propellant "
          f"{MEE_REFERENCE['propellant_kg']:.1f} kg")
    return {"days": times[k] / DAY_TO_SEC, "propellant_kg": prop, "dv": dv}


# ---------------------------------------------------------------------------
# The whole 24/6/1 shell, Ruggiero raising each satellite
# ---------------------------------------------------------------------------
#
# Ruggiero closes a, e and i but not the node or the in-plane phase. The MEE
# campaign gets both from a LEO wait before thrusting: differential J2
# regression sets the plane, and the LEO-vs-GPS mean-motion difference sets
# the slot. Here every satellite takes the first-order wait from
# `mee.constellation` and then flies the *same* Ruggiero transfer, so the
# spacing comes from the wait alone and the errors at the end say how good
# that first-order wait is for a feedback-flown transfer.


def _waited(command, wait):
    """Coast at the parking orbit until `wait`, then hand over to `command`."""
    def gated(t, state):
        if t < wait:
            v = state[3:6]
            return 0.0, v / np.linalg.norm(v)
        return command(t, state)
    return gated


def _fly_slot(args):
    """One satellite, one propagation. Module level so a process pool can run it."""
    j, k, wait, t_end, samples = args
    sun = lambda t: sun_direction_eci(C.JD0 + t / DAY_TO_SEC)
    command = ruggiero_feedback(
        C.A_GPS, C.INC, eclipses=True, sun_direction=sun, thrust=C.SC.thrust_N,
        eccentricity_gain=2000.0, switch_softness=0.05, tolerances=TOLERANCES,
    )
    sat = Satellite.from_elements(
        elements=(R_EARTH + C.PARK_ALT, 0.0, C.INC, C.RAAN0, 0.0, 0.0),
        mass=C.M0, area=C.AREA, cd=C.CD, name=f"w{j}_{k}",
        thruster=Thruster(C.SC.thrust_N, C.SC.isp_s), dry_mass=DRY_MASS,
        thrust_command=_waited(command, wait),
    )
    times, states = Simulator([sat], perturbations=("J2",), rtol=1e-9, atol=1e-11).propagate(
        (0.0, t_end), t_eval=np.linspace(0.0, t_end, samples), max_step=120)
    return j, k, times, states[0]


def run_constellation(days=170.0, samples=3000, workers=10):
    """Fly all 24 slots in parallel and save them like the other runs."""
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    jobs = [(j, k, C.wait_guess(j) + C.phase_offset_wait(k), days * DAY_TO_SEC, samples)
            for j in range(C.P_PLANES) for k in range(C.T_SATS // C.P_PLANES)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = sorted(pool.map(_fly_slot, jobs), key=lambda r: (r[0], r[1]))
    times = results[0][2]
    states = np.stack([r[3] for r in results])
    out = Path(__file__).parent / "plots" / "gps_mee_ruggiero_constellation"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "propagation.npz", times=times, states=states,
                        waits=np.array([jb[2] for jb in jobs]))

    # Spacing achieved at the end, relative to slot (0, 0), against Walker 24/6/1.
    el = np.array([cart_to_coe(states[i, :3, -1], states[i, 3:6, -1], MU_EARTH)
                   for i in range(states.shape[0])])
    wrap = lambda x: (x + 180.0) % 360.0 - 180.0
    node = np.rad2deg(el[:, 3]); lat = np.rad2deg(el[:, 4] + el[:, 5])
    print(f"Ruggiero, full shell on the MEE GPS scenario: {len(jobs)} satellites, "
          f"{days:.0f} days, waits {min(jb[2] for jb in jobs) / DAY_TO_SEC:.1f}-"
          f"{max(jb[2] for jb in jobs) / DAY_TO_SEC:.1f} d")
    print(f"  {'slot':>5} {'wait [d]':>8} {'alt [km]':>9} {'e':>8} {'i [deg]':>8} "
          f"{'RAAN err':>9} {'phase err':>10} {'prop [kg]':>9}")
    for i, (j, k, *_rest) in enumerate(results):
        d_node = wrap(node[i] - node[0] - 60.0 * j)
        d_lat = wrap(lat[i] - lat[0] - (90.0 * k + 15.0 * j))
        print(f"  w{j}_{k:<3} {jobs[i][2] / DAY_TO_SEC:8.2f} {el[i, 0] - R_EARTH:9.1f} "
              f"{el[i, 1]:8.5f} {np.rad2deg(el[i, 2]):8.3f} {d_node:+9.2f} {d_lat:+10.2f} "
              f"{C.M0 - states[i, 6, -1]:9.1f}")
    print(f"  total propellant {sum(C.M0 - states[:, 6, -1]):.0f} kg; "
          f"MEE min-fuel campaign: 3124 kg (mee/RESULTS.md)")
    return times, states


# ---------------------------------------------------------------------------
# One satellite, Edelbaum open loop against Ruggiero feedback
# ---------------------------------------------------------------------------

PAIR_DIR = Path(__file__).parent / "plots" / "gps_mee_compare"


def edelbaum_plan(eclipse=True):
    """Algorithm 1 on the MEE GPS setup, with eclipse. Coplanar: 55 deg to 55 deg."""
    from constants import LEO_RHO_0, LEO_SCALE_HEIGHT
    from lowthrust.planner import algorithm_1, make_w_ecl

    sun = lambda t: sun_direction_eci(C.JD0 + t / DAY_TO_SEC)
    return algorithm_1(0.0, R_EARTH + C.PARK_ALT, C.A_GPS, C.INC, C.INC, C.RAAN0, C.M0,
                       C.SC.isp_s, C.SC.thrust_N, LEO_RHO_0, LEO_SCALE_HEIGHT, C.CD,
                       C.AREA * 1e-6, 400, make_w_ecl(sun) if eclipse else (lambda *_: 1.0),
                       return_details=True)


def _fly_law(args):
    """One law on slot (0, 0), one propagation. Module level for the process pool."""
    from lowthrust.control import edelbaum_open_loop

    law, t_end, samples = args
    sun = lambda t: sun_direction_eci(C.JD0 + t / DAY_TO_SEC)
    if law == "edelbaum":
        _dv, duration, _dn, profile = edelbaum_plan()
        command = edelbaum_open_loop(profile, eclipses=True, sun_direction=sun, duration=duration)
        t_end = duration
    else:
        command = ruggiero_feedback(
            C.A_GPS, C.INC, eclipses=True, sun_direction=sun, thrust=C.SC.thrust_N,
            eccentricity_gain=2000.0, switch_softness=0.05, tolerances=TOLERANCES)
    sat = Satellite.from_elements(
        elements=(R_EARTH + C.PARK_ALT, 0.0, C.INC, C.RAAN0, 0.0, 0.0),
        mass=C.M0, area=C.AREA, cd=C.CD, name=law,
        thruster=Thruster(C.SC.thrust_N, C.SC.isp_s), dry_mass=DRY_MASS, thrust_command=command)
    times, states = Simulator([sat], perturbations=("J2",), rtol=1e-9, atol=1e-11).propagate(
        (0.0, t_end), t_eval=np.linspace(0.0, t_end, samples), max_step=120)
    return law, times, states


def run_pair(days=120.0, samples=4000):
    """Fly Edelbaum's plan open loop and Ruggiero, in parallel, and save both."""
    from concurrent.futures import ProcessPoolExecutor

    dv, duration, _dn, prof = edelbaum_plan()
    print(f"MEE GPS slot (0,0), one satellite: {C.PARK_ALT:.0f} km / {np.rad2deg(C.INC):.0f} deg "
          f"-> {C.A_GPS - R_EARTH:.0f} km; Edelbaum plan {duration / DAY_TO_SEC:.1f} d, "
          f"dv {dv * 1000:.0f} m/s, propellant {C.M0 - prof['m'][-1]:.1f} kg")
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("edelbaum", days * DAY_TO_SEC, samples), ("ruggiero", days * DAY_TO_SEC, samples)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for law, times, states in pool.map(_fly_law, jobs):
            np.savez_compressed(PAIR_DIR / f"{law}.npz", times=times, states=states)
            el = np.array([cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)
                           for k in range(times.size)])
            inside = ((np.abs(el[:, 0] - C.A_GPS) <= TOLERANCES[0]) & (el[:, 1] <= TOLERANCES[1])
                      & (np.abs(el[:, 2] - C.INC) <= TOLERANCES[2]))
            out = np.flatnonzero(~inside)
            k = 0 if out.size == 0 else out[-1] + 1
            end = k if k < times.size else -1
            when = (f"arrived day {times[k] / DAY_TO_SEC:.2f}" if k < times.size
                    else f"did not arrive; state at day {times[-1] / DAY_TO_SEC:.2f}")
            print(f"  {law:9} flown: {when}: propellant {C.M0 - states[0, 6, end]:.1f} kg; "
                  f"a err {el[end, 0] - C.A_GPS:+.1f} km, e {el[end, 1]:.4f}, "
                  f"i {np.rad2deg(el[end, 2]):.3f} deg")


# ---------------------------------------------------------------------------
# Delta-v and propellant on the scenario, every method side by side
# ---------------------------------------------------------------------------

# MEE results on this scenario (mee/RESULTS.md, base case). Quoted, not
# recomputed: reproducing them means running the MEE campaign.
MEE_MIN_FUEL = {"propellant_kg": 130.2, "window_d": 174.0}
IMPULSIVE_ISP = 320.0


def plot_budget(path=None):
    """Delta-v and propellant for each method, for the fixed scenario parameters."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from burns import propellant_for
    from transfers import hohmann_split

    dv_of = lambda kg, isp: isp * G0 * np.log(C.M0 / (C.M0 - kg))
    hoh = hohmann_split(R_EARTH + C.PARK_ALT, C.A_GPS, 0.0)
    imp_kg = propellant_for(hoh.total_dv, C.M0, IMPULSIVE_ISP)
    _dv, edel_t, _dn, prof = edelbaum_plan()
    edel_kg = C.M0 - prof["m"][-1]
    z = np.load(PAIR_DIR / "ruggiero.npz")
    t, s = z["times"], z["states"][0]
    el = np.array([cart_to_coe(s[:3, k], s[3:6, k], MU_EARTH) for k in range(t.size)])
    inside = ((np.abs(el[:, 0] - C.A_GPS) <= TOLERANCES[0]) & (el[:, 1] <= TOLERANCES[1])
              & (np.abs(el[:, 2] - C.INC) <= TOLERANCES[2]))
    k = np.flatnonzero(~inside)[-1] + 1
    rug_kg, rug_t = C.M0 - s[6, k], t[k]

    rows = [  # label, propellant [kg], Isp, time label, kind
        ("Impulsive Hohmann", imp_kg, IMPULSIVE_ISP, f"{hoh.tof / 3600:.1f} h", "impulsive"),
        ("MEE optimizer, min-time", MEE_REFERENCE["propellant_kg"], C.SC.isp_s,
         f"{MEE_REFERENCE['days']:.1f} d", "plan"),
        ("MEE optimizer, min-fuel", MEE_MIN_FUEL["propellant_kg"], C.SC.isp_s,
         f"≤ {MEE_MIN_FUEL['window_d']:.0f} d", "plan"),
        ("Edelbaum plan", edel_kg, C.SC.isp_s, f"{edel_t / DAY_TO_SEC:.1f} d", "plan"),
        ("Ruggiero, flown", rug_kg, C.SC.isp_s, f"{rug_t / DAY_TO_SEC:.1f} d", "flown"),
    ]
    colours = {"impulsive": "#53565a", "plan": "#007c92", "flown": "#8c1515"}
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))[::-1]

    fig, (ax_dv, ax_kg) = plt.subplots(1, 2, figsize=(13.3, 5.2), dpi=144, sharey=True)
    for ax, values, unit, fmt in (
            (ax_dv, [dv_of(r[1], r[2]) / 1000 for r in rows], "Δv [km/s]", "{:.2f} km/s"),
            (ax_kg, [r[1] for r in rows], "propellant [kg]", "{:.0f} kg")):
        bars = ax.barh(y, values, color=[colours[r[4]] for r in rows], height=0.62)
        for bar, v, r in zip(bars, values, rows):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    "  " + fmt.format(v) + (f"   ({r[3]})" if ax is ax_kg else ""),
                    va="center", fontsize=11)
        ax.set_xlabel(unit, fontsize=12)
        ax.set_xlim(0, max(values) * 1.45)
        ax.grid(axis="x", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax_dv.set_yticks(y, labels, fontsize=12)
    ax_dv.set_title("Δv: impulsive needs the least", fontsize=13)
    ax_kg.set_title("propellant: impulsive needs 6× more", fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    fig.legend(handles, ["impulsive, Isp 320 s (planned)", "low-thrust plan, Isp 3300 s",
                         "low-thrust flown, Isp 3300 s"], loc="lower center", ncol=3,
               fontsize=11, frameon=False)
    fig.suptitle(f"500 km, 55° → GPS (26,560 km), {C.M0:.0f} kg wet: "
                 f"Δv and propellant by method", fontsize=14)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    path = path or PAIR_DIR / "dv_propellant.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    for r in rows:
        print(f"  {r[0]:26} {dv_of(r[1], r[2]):6.0f} m/s  {r[1]:6.1f} kg  {r[3]}")
    print(f"wrote {path}")


def plot_crossover(path=None, days_max=250.0):
    """Wet mass against deadline, impulsive vs electric, at equal delivered payload.

    The `branch_comparison` sizing model on this scenario's orbits: electric
    delta-v is Edelbaum's (fixed by the orbit change, not the clock), and the
    thruster is sized to meet each deadline, so a tighter deadline buys more
    power-system mass -- until, below a floor, no vehicle of any size closes.
    Thrust runs only in sunlight, at the duty cycle Algorithm 1 implies for
    this orbit. The payload is the one the scenario's own 1200 kg, 20 kW bus
    delivers, so the electric curve passes through that vehicle.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scenarios.branch_comparison import electric_vehicle, impulsive_vehicle
    from sizing import ELECTRIC_SPECIFIC_MASS, XENON_TANK_FRACTION, jet_power
    from transfers import hohmann_split

    dv_e, t_ecl, _dn, prof = edelbaum_plan()
    _dv, t_sun, _dn, _p = edelbaum_plan(eclipse=False)
    duty = t_sun / t_ecl
    prop = C.M0 - prof["m"][-1]
    power_kw = jet_power(C.SC.thrust_N, C.SC.isp_s, 0.65) / 1000.0
    payload = C.M0 - prop - ELECTRIC_SPECIFIC_MASS * power_kw - XENON_TANK_FRACTION * prop
    dv_i = hohmann_split(R_EARTH + C.PARK_ALT, C.A_GPS, 0.0).total_dv
    imp_wet = impulsive_vehicle(payload, dv_i, isp=IMPULSIVE_ISP).wet

    days = np.arange(1.0, days_max + 0.25, 0.25)

    def curve(alpha):
        out = [electric_vehicle(payload, dv_e, d * duty, isp=C.SC.isp_s, eta=0.65, alpha=alpha)
               for d in days]
        return np.array([np.nan if v is None else v[0] for v in out])

    mid, lo, hi = curve(ELECTRIC_SPECIFIC_MASS), curve(10.0), curve(30.0)
    floor = days[np.flatnonzero(np.isfinite(mid))[0]]
    cross = days[np.flatnonzero(mid < imp_wet)[0]]

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=144)
    top = 3.0 * imp_wet
    ax.axvspan(0, floor, color="#53565a", alpha=0.12, lw=0)
    ax.axvspan(floor, cross, color="#53565a", alpha=0.05, lw=0)
    ax.fill_between(days, lo, np.where(np.isfinite(hi), hi, top), color="#8c1515", alpha=0.12,
                    lw=0, label="electric, 10–30 kg/kW power chain")
    ax.plot(days, mid, color="#8c1515", lw=2.6, label="electric, 20 kg/kW")
    ax.axhline(imp_wet, color="#53565a", lw=2.6,
               label=f"impulsive Hohmann, Isp {IMPULSIVE_ISP:.0f} s (3 hours)")
    ax.plot([t_ecl / DAY_TO_SEC], [C.M0], "o", color="#8c1515", ms=9, mec="k",
            label=f"the scenario's bus: {C.M0:.0f} kg, {power_kw:.0f} kW")
    # The two left-hand bands are narrow, so their labels run vertically, low
    # down, under the electric curve and the impulsive line.
    ax.text(floor / 2, 0.165 * top, "low thrust infeasible", ha="center", va="center",
            rotation=90, fontsize=11)
    ax.text((floor + cross) / 2, 0.165 * top, "impulsive lighter", ha="center", va="center",
            rotation=90, fontsize=11)
    ax.text(0.5 * (cross + days_max), 0.92 * top, "low thrust lighter", ha="center", va="top",
            fontsize=11)
    ax.axvline(floor, color="#53565a", lw=0.8, ls=":")
    ax.axvline(cross, color="#53565a", lw=0.8, ls=":")
    ax.set_xlim(0, days_max); ax.set_ylim(0, top)
    ax.set_xlabel("deadline [days]", fontsize=12)
    ax.set_ylabel(f"wet mass per satellite [kg], {payload:.0f} kg delivered", fontsize=12)
    ax.set_title(f"500 km, 55° → GPS: below {floor:.0f} days low thrust is infeasible; "
                 f"beyond {cross:.0f} days it wins", fontsize=13)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=10, loc="center right", frameon=False)
    fig.tight_layout()
    path = path or PAIR_DIR / "crossover.png"
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    k240 = np.argmin(abs(days - 240.0))
    print(f"payload {payload:.0f} kg; electric dv {dv_e * 1000:.0f} m/s, impulsive {dv_i * 1000:.0f} m/s; "
          f"sunlit duty {duty:.3f}")
    print(f"impulsive wet {imp_wet:.0f} kg (flat); electric floor {floor:.1f} d; crossover {cross:.1f} d; "
          f"at 240 d electric {mid[k240]:.0f} kg ({imp_wet / mid[k240]:.2f}x lighter)")
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Orbital elements over time: Edelbaum open loop vs Ruggiero vs the slot
# ---------------------------------------------------------------------------

def plot_elements(path=None):
    """Element histories of the `--pair` runs against slot (0,0)'s orbit.

    The target is the one `animate.py gps_compare` draws: GPS radius, circular,
    55 deg, its node regressing at the GPS J2 rate from the plane the planned
    transfer arrives in.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lowthrust.phasing import j2_omega_dot

    _dv, t_arr, _dn, prof = edelbaum_plan()
    rate = j2_omega_dot(C.A_GPS, 0.0, C.INC)
    target_raan = lambda t: prof["Omega"][-1] + rate * (t - t_arr)

    runs = []
    for law, label, colour in (("edelbaum", "Edelbaum, flown open loop", "#53565a"),
                               ("ruggiero", "Ruggiero, flown with feedback", "#8c1515")):
        z = np.load(PAIR_DIR / f"{law}.npz")
        t, s = z["times"], z["states"][0]
        el = np.array([cart_to_coe(s[:3, k], s[3:6, k], MU_EARTH) for k in range(t.size)])
        node_err = np.rad2deg(np.angle(np.exp(1j * (el[:, 3] - target_raan(t)))))
        runs.append({"t": t / DAY_TO_SEC, "alt": el[:, 0] - R_EARTH, "e": el[:, 1],
                     "inc": np.rad2deg(el[:, 2]), "raan": np.rad2deg(np.unwrap(el[:, 3])),
                     "node_err": node_err, "used": C.M0 - s[6], "label": label,
                     "colour": colour})
    t_end = max(r["t"][-1] for r in runs)
    tt = np.linspace(0.0, t_end * DAY_TO_SEC, 400)
    target = {"t": tt / DAY_TO_SEC, "alt": np.full(tt.size, C.A_GPS - R_EARTH),
              "inc": np.full(tt.size, np.rad2deg(C.INC)),
              "raan": np.rad2deg(np.unwrap(target_raan(tt))), "node_err": np.zeros(tt.size)}

    panels = [("alt", "semimajor-axis altitude [km]", "altitude"),
              ("e", "e", "eccentricity: open loop drifts, feedback holds"),
              ("inc", "inclination [deg]", "inclination"),
              ("raan", "RAAN [deg]", "node: the target plane regresses under J2"),
              ("node_err", "RAAN − target [deg]", "plane error: feedback falls behind"),
              ("used", "propellant used [kg]", "propellant")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=144, sharex=True)
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        if key in target:
            ax.plot(target["t"], target[key], "--", color="#007c92", lw=1.8,
                    label="target: slot (0,0) orbit")
        for r in runs:
            ax.plot(r["t"], r[key], color=r["colour"], lw=1.6, label=r["label"])
        if key == "e":
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1.0)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xlim(0, t_end)
        ax.minorticks_on()
        ax.grid(which="major", alpha=0.5)
        ax.grid(which="minor", alpha=0.2, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("t [days]", fontsize=11)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.suptitle(f"500 km, 55° → GPS slot (0,0), one {C.M0:.0f} kg satellite: "
                 f"Edelbaum vs Ruggiero, flown", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path = path or PAIR_DIR / "elements.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    for r in runs:
        print(f"  {r['label']:30} day {r['t'][-1]:6.1f}: alt {r['alt'][-1]:8.0f} km, "
              f"e {r['e'][-1]:.4f}, i {r['inc'][-1]:.3f} deg, node err {r['node_err'][-1]:+.1f} deg, "
              f"{r['used'][-1]:.1f} kg")
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossover", action="store_true",
                        help="Plot wet mass against deadline, impulsive vs electric.")
    parser.add_argument("--elements", action="store_true",
                        help="Plot element histories of the --pair runs against the slot.")
    parser.add_argument("--budget", action="store_true",
                        help="Plot delta-v and propellant for every method on the scenario.")
    parser.add_argument("--pair", action="store_true",
                        help="One satellite: Edelbaum open loop vs Ruggiero, saved for animate.py.")
    parser.add_argument("--drag", action="store_true",
                        help="Add drag with the MEE bus's Cd*A.")
    parser.add_argument("--days", type=float, default=None)
    parser.add_argument("--constellation", action="store_true",
                        help="Fly all 24 slots, each after its first-order LEO wait.")
    args = parser.parse_args()
    if args.crossover:
        plot_crossover()
    elif args.budget:
        plot_budget()
    elif args.elements:
        plot_elements()
    elif args.pair:
        run_pair(days=args.days or 120.0)
    elif args.constellation:
        run_constellation(days=args.days or 170.0)
    else:
        run(drag=args.drag, days=args.days or 120.0)
