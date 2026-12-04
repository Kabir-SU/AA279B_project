"""Impulsive versus low-thrust GPS deployment, at equal delivered payload.

Run: python -m scenarios.branch_comparison

This is the comparison the project exists to make. Both branches deploy the
same Walker 24/6/1 shell from the same 500 km / 55 deg parking orbit; the
question is what each costs to put a given satellite on station by a given
deadline.

Two rules make the comparison honest, and both were learned the hard way:

* **Delivered payload is held fixed, not wet mass.** Burnout mass is not
  payload -- the tanks, engine and power system arrive too. Comparing wet
  masses repeats the error findings Sect. 3 corrected on the impulsive side.
* **Each branch pays for speed in its own currency.** A chemical stage
  buys a tighter deadline with delta-v: the transfer leaves off the relative
  node and pays the full plane change. An electric stage's delta-v barely
  moves -- the Edelbaum cost depends on the orbit change, not the clock --
  and it buys the deadline with *thrust*, hence power, hence power-system
  mass. So the two fronts have different shapes, not just different levels.

For the electric branch the vehicle size closes in one step. With
r = exp(-dv/(g0*Isp)), tankage beta and specific mass alpha, a transfer of
duration t needs thrust F = wet*(1-r)*g0*Isp/t, so the power mass is itself
proportional to wet, and

    wet = payload / (r - beta*(1 - r) - k),
    k   = alpha*(1 - r)*(g0*Isp)^2 / (2*eta*t*1000).

The denominator going non-positive is a hard deadline floor: below it no
vehicle of any size closes, because the power system needed to hit the date
outweighs everything it could carry.

RAAN is charged to the electric branch in time, not delta-v. Parking and
target share 55 deg, so the Edelbaum spiral changes only the semimajor axis,
and every satellite flies the same spiral. A satellite that waits t in the
parking orbit before departing ends (Omega_dot_park - Omega_dot_GPS) * t
behind one that left at once, so the six planes come from staggered
departures. The worst plane needs 300 deg, which fixes the stagger; the
spiral then has only the rest of the deadline, and that is what sizes the
thrust. The impulsive optimiser reaches the same answer on its own: at this
parking orbit its best drift orbit is the parking orbit itself.
"""

import argparse

import numpy as np
from constants import DAY_TO_SEC, G0, MU_EARTH, R_EARTH
from lowthrust.phasing import j2_omega_dot
from scenarios.impulsive_pareto import GPS_A, GPS_I, PARKING_A, PARKING_I
from sizing import (
    ELECTRIC_SPECIFIC_MASS,
    XENON_TANK_FRACTION,
    jet_power,
    stage_for_payload,
)

# Per-satellite transfer costs, both from this repo's own planners.
IMPULSIVE_ISP = 320.0
ELECTRIC_ISP = 3300.0          # the shared 1200 kg, 20 kW bus (mee/constellation.py)
ELECTRIC_ETA = 0.65
# Edelbaum with no plane change reduces to the difference of circular
# speeds; parking and target share an inclination.
ELECTRIC_DV = float(np.sqrt(MU_EARTH / PARKING_A) - np.sqrt(MU_EARTH / GPS_A))
PAYLOAD = 400.0               # kg delivered to the slot, both branches
# Departure stagger that buys the worst plane's RAAN; see the module docstring.
WORST_RAAN = np.deg2rad(300.0)
STAGGER_DAYS = WORST_RAAN / (
    abs(j2_omega_dot(PARKING_A, 0.0, PARKING_I) - j2_omega_dot(GPS_A, 0.0, GPS_I))
    * DAY_TO_SEC)


def electric_vehicle(payload, dv, days, isp=ELECTRIC_ISP, eta=ELECTRIC_ETA,
                     alpha=ELECTRIC_SPECIFIC_MASS, beta=XENON_TANK_FRACTION):
    """(wet, propellant, power_mass, thrust_N, power_kW) or None if infeasible."""
    t = days * DAY_TO_SEC
    r = float(np.exp(-dv * 1000.0 / (isp * G0)))
    k = alpha * (1.0 - r) * (isp * G0) ** 2 / (2.0 * eta * t * 1000.0)
    denom = r - beta * (1.0 - r) - k
    if denom <= 0.0:
        return None
    wet = payload / denom
    propellant = wet * (1.0 - r)
    thrust = wet * (1.0 - r) * G0 * isp / t
    power = jet_power(thrust, isp, eta)
    return wet, propellant, alpha * power / 1000.0, thrust, power / 1000.0


def impulsive_vehicle(payload, dv, isp=IMPULSIVE_ISP):
    """Chemical stage delivering the same payload through its own delta-v."""
    return stage_for_payload(payload, dv, isp)


def impulsive_dv(days):
    """Sizing delta-v [km/s] at this deadline: the costliest single satellite.

    Taken live from `impulsive_pareto.plane_options`, the same code the
    findings Sect. 6.6 front is built from, so the two cannot drift apart.
    The worst satellite sizes the stage, not the mean -- every vehicle is
    built alike.
    """
    from scenarios.impulsive_pareto import PLANES, plane_options

    tof_max = days * DAY_TO_SEC
    worst = 0.0
    for plane in range(PLANES):
        option = plane_options(2.0 * np.pi * plane / PLANES, tof_max)
        if option is None:
            return None
        worst = max(worst, option.worst_sat_dv)
    return worst


def compare(deadlines, impulsive_dvs):
    print(
        f"GPS Walker 24/6/1 from a {PARKING_A - R_EARTH:.0f} km / "
        f"{np.rad2deg(PARKING_I):.0f} deg parking orbit, {PAYLOAD:.0f} kg "
        f"delivered per satellite.\n"
        f"Impulsive: Isp {IMPULSIVE_ISP:.0f} s, inert mass 0.12 of propellant.\n"
        f"Electric:  Isp {ELECTRIC_ISP:.0f} s, eta {ELECTRIC_ETA}, "
        f"{ELECTRIC_SPECIFIC_MASS:.0f} kg/kW power chain, "
        f"tankage {XENON_TANK_FRACTION:.2f} of propellant.\n"
        f"Electric RAAN by staggered departure: {STAGGER_DAYS:.1f} d for the "
        f"worst plane, leaving the spiral the rest of each deadline.\n"
    )
    header = (f"{'deadline':>9} {'imp dv':>8} {'ele dv':>8} {'imp wet':>9} "
              f"{'ele wet':>9} {'imp prop':>9} {'ele prop':>9} "
              f"{'pwr kg':>8} {'kW':>6} {'thrust':>8} {'winner':>10}")
    print(header)
    print("-" * len(header))
    rows = []
    for days, dv_imp in zip(deadlines, impulsive_dvs):
        if dv_imp is None:
            print(f"{days:7.5g} d {'no impulsive plan places every slot':>40}")
            rows.append((days, None, None))
            continue
        try:
            chem = impulsive_vehicle(PAYLOAD, dv_imp)
        except ValueError:
            print(f"{days:7.5g} d {dv_imp:7.3f} {'above the single-stage ceiling':>40}")
            rows.append((days, None, None))
            continue
        spiral = days - STAGGER_DAYS
        ele = electric_vehicle(PAYLOAD, ELECTRIC_DV, spiral) if spiral > 0 else None
        if ele is None:
            why = ("deadline inside the RAAN stagger" if spiral <= 0
                   else "power exceeds the vehicle")
            print(f"{days:7.5g} d {dv_imp:7.3f} {ELECTRIC_DV:8.3f} "
                  f"{chem.wet:9.0f} {'--':>9} {chem.propellant:9.0f} "
                  f"{'infeasible: ' + why:>38}")
            rows.append((days, chem.wet, None))
            continue
        wet, prop, pmass, thrust, power_kw = ele
        winner = "electric" if wet < chem.wet else "impulsive"
        print(f"{days:7.5g} d {dv_imp:7.3f} {ELECTRIC_DV:8.3f} "
              f"{chem.wet:9.0f} {wet:9.0f} {chem.propellant:9.0f} "
              f"{prop:9.0f} {pmass:8.0f} {power_kw:6.1f} {thrust:7.3f}N "
              f"{winner:>10}")
        rows.append((days, chem.wet, wet))
    flyable = [r for r in rows if r[2] is not None and r[1] is not None]
    blocked = [r for r in rows if r[2] is None and r[1] is not None]
    if flyable:
        best = min(flyable, key=lambda r: r[2])
        print(f"\nLightest electric at {best[0]:g} d: {best[2]:.0f} kg vs "
              f"{best[1]:.0f} kg impulsive ({best[1] / best[2]:.2f}x).")
    if blocked:
        print(f"Electric infeasible at: "
              f"{', '.join(f'{r[0]:g} d' for r in blocked)}.")
    print("Interpretation in docs/low_thrust_constellation_research.md "
          "(items 13-15).")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deadlines", type=float, nargs="+",
        default=[20, 40, 45, 60, 75, 90, 100, 110, 120, 180, 240],
    )
    parser.add_argument(
        "--impulsive-dv", type=float, nargs="+",
        default=None,
        help="Override the per-satellite impulsive delta-v [km/s] at each "
             "deadline. By default these come live from "
             "impulsive_pareto.plane_options.",
    )
    args = parser.parse_args()
    dv = args.impulsive_dv
    if dv is None:
        print("Sizing the impulsive branch from impulsive_pareto...", flush=True)
        dv = [impulsive_dv(d) for d in args.deadlines]
    elif len(dv) != len(args.deadlines):
        parser.error("--impulsive-dv needs one value per deadline")
    compare(args.deadlines, dv)


def run(show=True):
    main()


if __name__ == "__main__":
    main()
