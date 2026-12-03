"""LEO to GEO on the MEE package's own setup: Edelbaum, Ruggiero and impulsive.

Run: python -m scenarios.geo_mee_compare [--days 170]

The setup is `mee.geo`'s LEO start -- 500 km circular at 28.5 deg, RAAN 0,
epoch 2027-01-01 -- on the `mee.constellation` bus (1200 kg, 0.80 N, Isp
3300 s, Cd*A 66 m^2), taken from those modules rather than restated, so the
numbers sit beside the MEE LEO->GEO results in mee/RESULTS.md:

  * Edelbaum: Algorithm 1's plan, with eclipse, replayed open loop;
  * Ruggiero: feedback on a, e and i to geosynchronous a, e = 0, i = 0;
  * impulsive: a Hohmann transfer with the plane change split optimally
    between the burns, sized at Isp 320 s. Closed form, not propagated.

Both low-thrust runs are flown in the full ECI propagator with J2, drag and
the cylindrical shadow, like the MEE ECI validation. Neither targets station
longitude, so compare them with the MEE constant-max-thrust reference, which
does not either.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astro import cart_to_coe
from burns import propellant_for
from constants import DAY_TO_SEC, LEO_RHO_0, LEO_SCALE_HEIGHT, MU_EARTH, R_EARTH
from lowthrust.control import edelbaum_open_loop, ruggiero_feedback
from lowthrust.planner import algorithm_1, make_w_ecl
from mee import constellation as C
from mee import geo
from sim import Satellite, Simulator, Thruster
from sun import sun_direction_eci
from transfers import hohmann_split

# MEE LEO->GEO results, mee/RESULTS.md ("SBAS GEO deployment"). Quoted, not
# recomputed: reproducing them means running the MEE campaign.
MEE_REFERENCE = {"days": 100.0, "propellant_kg": 197.1}
MEE_MIN_FUEL_KG = 183.0
DRY_MASS = 600.0                  # never reached; required for finite thrust
TOLERANCES = (10.0, 1e-3, 1e-3)   # ruggiero_feedback's default deadband
IMPULSIVE_ISP = 320.0
OUT = Path(__file__).parent / "plots" / "geo_mee_compare"


def _sun(t):
    return sun_direction_eci(C.JD0 + t / DAY_TO_SEC)


def injection():
    hp, _, inc, raan, argp = geo.INJECTIONS["leo"]
    return R_EARTH + hp, np.deg2rad(inc), np.deg2rad(raan), np.deg2rad(argp)


def edelbaum_plan():
    a0, inc0, raan0, _ = injection()
    return algorithm_1(0.0, a0, geo.A_GEO, inc0, 0.0, raan0, C.M0, C.SC.isp_s,
                       C.SC.thrust_N, LEO_RHO_0, LEO_SCALE_HEIGHT, C.CD, C.AREA * 1e-6,
                       400, make_w_ecl(_sun), return_details=True)


def _fly(args):
    """One law, one propagation. Module level so a process pool can run it."""
    law, t_end, samples = args
    a0, inc0, raan0, argp0 = injection()
    if law == "edelbaum":
        _dv, duration, _dn, profile = edelbaum_plan()
        command = edelbaum_open_loop(profile, eclipses=True, sun_direction=_sun,
                                     duration=duration)
        t_end = duration
    else:
        command = ruggiero_feedback(geo.A_GEO, 0.0, eclipses=True, sun_direction=_sun,
                                    thrust=C.SC.thrust_N, eccentricity_gain=2000.0,
                                    switch_softness=0.05, tolerances=TOLERANCES)
    sat = Satellite.from_elements(
        elements=(a0, 0.0, inc0, raan0, argp0, 0.0), mass=C.M0, area=C.AREA, cd=C.CD,
        name=law, thruster=Thruster(C.SC.thrust_N, C.SC.isp_s), dry_mass=DRY_MASS,
        thrust_command=command)
    times, states = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11).propagate(
        (0.0, t_end), t_eval=np.linspace(0.0, t_end, samples), max_step=120, min_altitude=120.0)
    return law, times, states


def arrival(times, states):
    """First sample after which the orbit stays inside Ruggiero's deadband, or None."""
    el = np.array([cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)
                   for k in range(times.size)])
    inside = ((np.abs(el[:, 0] - geo.A_GEO) <= TOLERANCES[0]) & (el[:, 1] <= TOLERANCES[1])
              & (np.abs(el[:, 2]) <= TOLERANCES[2]))
    out = np.flatnonzero(~inside)
    k = 0 if out.size == 0 else out[-1] + 1
    return (k if k < times.size else None), el


def run(days=170.0, samples=4000):
    a0, inc0, _, _ = injection()
    dv_plan, dur_plan, _, prof = edelbaum_plan()
    print(f"LEO -> GEO on the MEE setup: {a0 - R_EARTH:.0f} km / {np.rad2deg(inc0):.1f} deg -> "
          f"{geo.A_GEO:.2f} km / 0 deg; {C.M0:.0f} kg, {C.SC.thrust_N:.3f} N, Isp {C.SC.isp_s:.0f} s; "
          f"J2, drag, eclipse")
    print(f"  Edelbaum plan (Algorithm 1): {dur_plan / DAY_TO_SEC:.1f} d, dv {dv_plan * 1000:.0f} m/s, "
          f"propellant {C.M0 - prof['m'][-1]:.1f} kg")

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("edelbaum", days * DAY_TO_SEC, samples), ("ruggiero", days * DAY_TO_SEC, samples)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        flown = {law: (t, s) for law, t, s in pool.map(_fly, jobs)}
    for law, (times, states) in flown.items():
        np.savez_compressed(OUT / f"{law}.npz", times=times, states=states)
        k, el = arrival(times, states)
        end = -1 if k is None else k
        a, e, inc = el[end, 0], el[end, 1], el[end, 2]
        prop = C.M0 - states[0, 6, end]
        when = (f"arrived day {times[k] / DAY_TO_SEC:.2f}" if k is not None
                else f"did not arrive; state at day {times[-1] / DAY_TO_SEC:.2f}")
        print(f"  {law:9} flown: {when}: propellant {prop:.1f} kg; a err {a - geo.A_GEO:+.1f} km, "
              f"e {e:.4f}, i {np.rad2deg(inc):.3f} deg")

    hoh = hohmann_split(a0, geo.A_GEO, inc0)
    prop_imp = propellant_for(hoh.total_dv, C.M0, IMPULSIVE_ISP)
    print(f"  impulsive Hohmann (planned): {hoh.tof / 3600:.2f} h, dv {hoh.total_dv * 1000:.0f} m/s "
          f"({hoh.dvs[0] * 1000:.0f} + {hoh.dvs[1] * 1000:.0f}; plane change "
          f"{np.rad2deg(hoh.turns[0]):.1f} + {np.rad2deg(hoh.turns[1]):.1f} deg); "
          f"propellant {prop_imp:.0f} kg of {C.M0:.0f} kg at Isp {IMPULSIVE_ISP:.0f} s")
    print(f"  MEE (mee/RESULTS.md): constant-max-thrust reference {MEE_REFERENCE['days']:.1f} d, "
          f"{MEE_REFERENCE['propellant_kg']:.1f} kg; min-fuel {MEE_MIN_FUEL_KG:.1f} kg")
    return flown


def run_impulsive(hours_after=48.0, samples=3000):
    """Fly the Hohmann transfer: two targeted burns, propagated with J2 and drag.

    The spacecraft coasts one parking revolution first, so the record starts
    from the parking orbit, and burns on its return to the ascending node,
    which is where the first plane change has to happen. Burn 1 places apogee at GEO radius and takes
    the planned share of the plane change; burn 2, half a transfer period
    later, circularizes straight into the equatorial plane. `target_plane` is
    used for that rather than `target_circular(0)`, which refuses any
    position even slightly off the equator, and J2 moves the apogee a little.
    Nothing is calibrated against the propagation first, so the arrival error
    is the open-loop error of the impulsive plan.
    """
    from astro import orbit_normal
    from burns import Burn, plane_change_sign, target_apsis, target_plane

    a0, inc0, raan0, argp0 = injection()
    hoh = hohmann_split(a0, geo.A_GEO, inc0)
    start = Satellite.from_elements((a0, 0.0, inc0, raan0, argp0, 0.0), mass=C.M0,
                                    area=C.AREA, cd=C.CD)
    sign = plane_change_sign(start.r, start.v, orbit_normal(0.0, 0.0))
    # The next ascending-node crossing, found on the propagated coast rather
    # than as one Keplerian period: J2 makes the node-to-node period differ,
    # and burning even slightly off the equator leaves the plane change short.
    period = 2.0 * np.pi * np.sqrt(a0 ** 3 / MU_EARTH)
    tc, sc = Simulator([start], perturbations=("J2", "drag"), rtol=1e-10, atol=1e-12).propagate(
        (0.0, 1.3 * period), t_eval=np.linspace(0.0, 1.3 * period, 4001))
    z = sc[0, 2]
    up = np.flatnonzero((z[:-1] < 0.0) & (z[1:] >= 0.0) & (tc[:-1] > 0.5 * period))[0]
    t_burn = tc[up] - z[up] * (tc[up + 1] - tc[up]) / (z[up + 1] - z[up])
    burns = [Burn(t_burn, target_apsis(geo.A_GEO, hoh.turns[0], sign), "ECI", IMPULSIVE_ISP,
                  "hohmann-1"),
             Burn(t_burn + hoh.tof, target_plane(0.0, 0.0), "ECI", IMPULSIVE_ISP, "hohmann-2")]
    sat = Satellite.from_elements((a0, 0.0, inc0, raan0, argp0, 0.0), mass=C.M0,
                                  area=C.AREA, cd=C.CD, name="impulsive", maneuvers=burns)
    t_end = t_burn + hoh.tof + hours_after * 3600.0
    times, states = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-10, atol=1e-12).propagate(
        (0.0, t_end), t_eval=np.linspace(0.0, t_end, samples))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "impulsive.npz", times=times, states=states)

    a, e, inc, *_ = cart_to_coe(states[0, :3, -1], states[0, 3:6, -1], MU_EARTH)
    m_f = states[0, 6, -1]
    dv = IMPULSIVE_ISP * 9.80665 * np.log(C.M0 / m_f)
    print(f"Impulsive LEO -> GEO flown (two targeted burns, Isp {IMPULSIVE_ISP:.0f} s, J2 + drag):")
    print(f"  planned: {hoh.tof / 3600:.2f} h, dv {hoh.total_dv * 1000:.0f} m/s")
    print(f"  flown:   dv {dv:.0f} m/s, propellant {C.M0 - m_f:.0f} kg of {C.M0:.0f} kg; "
          f"{hours_after:.0f} h after burn 2: a err {a - geo.A_GEO:+.1f} km, e {e:.5f}, "
          f"i {np.rad2deg(inc):.4f} deg")
    return times, states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=float, default=170.0)
    parser.add_argument("--impulsive", action="store_true",
                        help="Fly only the impulsive Hohmann transfer.")
    args = parser.parse_args()
    if args.impulsive:
        run_impulsive()
    else:
        run(days=args.days)
