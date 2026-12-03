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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drag", action="store_true",
                        help="Add drag with the MEE bus's Cd*A.")
    parser.add_argument("--days", type=float, default=120.0)
    args = parser.parse_args()
    run(drag=args.drag, days=args.days)
