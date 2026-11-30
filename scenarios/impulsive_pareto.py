"""Delta-v versus deployment-time Pareto for impulsive GPS Walker 24/6/1 deployment.

Run: python -m scenarios.impulsive_pareto

One launch into a 300 km / 28.5 deg Cape parking orbit carries all 24
satellites. For each target plane the planner takes the cheaper of two options:

* a direct transfer at the relative node, paying the full dihedral angle, which
  is fast and expensive;
* Apa's three-phase thrust-drift-thrust maneuver, where differential secular J2
  precession supplies the RAAN change, which is slow and cheap.

Sweeping the time-of-flight cap traces the trade between them. The cap is Apa's
own Problem 2 constraint, so the curve is the paper's formulation rather than an
invention of this scenario.

Costs come from the planner, which scenarios.gps_impulsive_drift validates
against the full J2 + drag propagator for a representative plane. Evaluating
every point of the sweep by propagation would cost hours for no change in the
conclusion; Apa likewise builds cost arrays analytically and validates
separately.
"""

import argparse

import numpy as np
from astro import latitude_rate, plane_angle
from constants import DAY_TO_SEC, R_EARTH
from deployment import plan_phasing
from impulsive_planner import optimize_drift_orbit, propellant
from maneuver import hohmann_split

PARKING_A = R_EARTH + 300.0
PARKING_I = np.deg2rad(28.5)
GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)
WET_MASS = 1630.0
ISP = 320.0
PLANES, PER_PLANE = 6, 4
RHO_0 = 2.418e-11 * 1e9 * np.exp(300 / 53.628)
H_0, C_D, S_REF = 53.628, 2.2, 5e-6


def plane_options(target_raan, tof_max):
    """Cheapest way to populate one plane, counting the phasing it forces.

    An option that arrives later leaves less of the deadline for phasing, and
    phasing cost rises steeply as the drift time shrinks. Choosing on transfer
    delta-v alone therefore picks the wrong option near the knee of the curve
    and makes the Pareto front non-monotonic, so both options are priced
    complete before comparing.
    """
    direct = hohmann_split(
        PARKING_A, GPS_A, plane_angle(PARKING_I, GPS_I, target_raan)
    )
    drift = optimize_drift_orbit(
        0.0, PARKING_A, GPS_A, PARKING_I, GPS_I, 0.0, WET_MASS, ISP,
        RHO_0, H_0, C_D, S_REF, target_raan, tof_max,
        a_D_bounds=(R_EARTH + 300.0, R_EARTH + 2500.0),
        i_D_bounds=(np.deg2rad(20.0), np.deg2rad(60.0)),
        samples=(30, 20),
    )
    candidates = [(direct.total_dv, direct.tof, "direct")]
    if drift.feasible:
        candidates.append((drift.delta_v, drift.tof, "drift"))
    priced = []
    for dv, tof, label in candidates:
        phase_dv, _ = slot_phasing_cost(tof, tof_max)
        priced.append((PER_PLANE * dv + phase_dv, dv, tof, label, phase_dv))
    return min(priced)


def slot_phasing_cost(arrival, tof_max):
    """Delta-v to spread PER_PLANE satellites around a plane after insertion.

    Slots are set by a phasing orbit at the target altitude, which keeps RAAN
    and slot phase independent. Each satellite drifts for whatever time the cap
    leaves it, and phasing cost falls as that time grows, so a late arrival is
    penalised twice.
    """
    period = 2.0 * np.pi / latitude_rate(GPS_A, GPS_I)
    spare = max(tof_max - arrival, 0.0)
    revolutions = max(int(spare // period), 1)
    total = 0.0
    for slot in range(PER_PLANE):
        separation = 2.0 * np.pi * slot / PER_PLANE
        if separation == 0.0:
            continue
        total += plan_phasing(separation, revolutions, GPS_A, GPS_I).total_dv
    return total, revolutions


def sweep(deadlines):
    print(
        f"One launch, {PLANES * PER_PLANE} satellites, 300 km / "
        f"{np.rad2deg(PARKING_I):.1f} deg parking -> GPS Walker 24/6/1\n"
        f"Wet mass {WET_MASS:.0f} kg, Isp {ISP:.0f} s\n"
    )
    header = (
        f"{'deadline':>9} {'total dv':>10} {'per sat':>9} {'last arr':>9} "
        f"{'propellant':>11} {'dry':>7}  planes"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for days in deadlines:
        tof_max = days * DAY_TO_SEC
        total_dv = 0.0
        last = 0.0
        modes = []
        worst_sat = 0.0
        for plane in range(PLANES):
            target_raan = 2.0 * np.pi * plane / PLANES
            plane_total, dv, tof, mode, phase_dv = plane_options(
                target_raan, tof_max
            )
            total_dv += plane_total
            worst_sat = max(worst_sat, dv + phase_dv / max(PER_PLANE - 1, 1))
            last = max(last, tof)
            modes.append("D" if mode == "drift" else ".")
        prop = propellant(worst_sat, WET_MASS, ISP)
        rows.append((days, total_dv, last, prop))
        print(
            f"{days:7.0f} d {total_dv:9.2f} km/s {total_dv / 24 * 1000:8.0f} "
            f"{last / DAY_TO_SEC:8.2f} d {prop:9.0f} kg {WET_MASS - prop:6.0f} kg  "
            + "".join(modes)
        )
    print("\nplanes column: . = direct transfer, D = drift maneuver (planes 0..5)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deadlines", type=float, nargs="+",
        default=[1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 60],
    )
    args = parser.parse_args()
    sweep(args.deadlines)


if __name__ == "__main__":
    main()
