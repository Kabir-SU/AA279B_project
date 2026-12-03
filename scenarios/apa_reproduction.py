"""Reproduce Apa et al.'s test case 1 to validate lowthrust/planner.py against the paper.

Run: python -m scenarios.apa_reproduction            # grid + polish
    python -m scenarios.apa_reproduction --no-polish  # grid only

This checks whether lowthrust.planner.algorithm_1/algorithm_2 implement the published
algorithms correctly, by re-walking the optimal visiting sequence the paper
reports and comparing total propellant and time of flight against its own
numbers. It is an implementation check and nothing more: both sides are the
same averaged, quasi-circular model, so agreement says the code matches the
paper, not that the model matches reality. The repository's own low-thrust run
shows the gap between those two -- it reaches e = 0.15, three times outside
Apa's Assumption 1 of e <= 0.05.

The combinatorial half of the paper is not reproduced and is not needed: Table 6
publishes the optimal sequence, so the genetic algorithm and the 36,432-point
cost array can be skipped and the eleven legs of that sequence evaluated
directly.

Paper data, all from Apa, Hudson and Romano (2026):
  Table 1  satellite initial elements (a, i, Omega); eccentricity is not given,
           consistent with Assumption 1
  Table 2  servicer: NEXT ion thruster, Isp 4170 s, Tmax 0.236 N, Cd 2, S 1.5 m^2
  Table 3  NLP data: rho_0, H_0, drift-orbit bounds, ToF_max 150 days, N = 100
  Table 4  mission start 01-Jan-2023, M_dry 300 kg, M_0 700 kg
  Table 6  optimal sequence and interpolated totals for test case 1
  Table 9  directly evaluated totals, with and without perturbations

Reported for test case 1 with perturbations: 119.3 kg over 1437.6 days
(Table 9). Table 6's 115.43 kg is the bilinear-interpolated surrogate value,
which its own 3.27% error reconciles with Table 9: 115.43 * 1.0327 = 119.2.
"""

import argparse
from itertools import pairwise

import numpy as np
from astro import secular_rates
from constants import DAY_TO_SEC, G0, R_EARTH
from lowthrust.planner import make_w_ecl, optimize_drift_orbit
from sun import sun_direction_eci

# Table 1: (a [km], i [deg], RAAN [deg]) at the mission start epoch.
TABLE_1 = [
    (7164.04, 86.43, 164.8), (6989.20, 86.44, 151.3), (7148.54, 86.44, 163.1),
    (7159.28, 86.41, 157.9), (7163.26, 86.45, 173.5), (7123.77, 86.42, 154.0),
    (7105.55, 86.09, 77.07), (7142.54, 86.39, 147.4), (7312.32, 86.00, 127.3),
    (7048.23, 86.23, 62.44), (7078.63, 86.37, 196.4), (6945.29, 86.14, 7.535),
    (7127.60, 86.39, 150.9), (7064.04, 87.55, 56.76), (6988.20, 88.71, 124.0),
    (7144.54, 87.09, 74.86), (7160.00, 85.28, 107.3), (7163.30, 85.81, 117.1),
    (7125.67, 87.53, 175.4), (7305.55, 89.52, 174.0),
]

# Table 2
I_SP = 4170.0
T_MAX = 0.236
C_D = 2.0
S_REF = 1.5e-6  # 1.5 m^2 in km^2

# Table 3. rho_0 is given in kg/m^3; lowthrust.planner.algorithm_2 wants kg/km^3.
RHO_0 = 2.34e-13 * 1e9
H_0 = 687.00
A_D_BOUNDS = (6728.14, 7378.14)
# Table 3 prints iD,max = 360 deg. Inclination is physically [0, 180], so the
# upper bound is never active; the search is clamped accordingly.
I_D_BOUNDS = (0.0, np.pi)
TOF_MAX = 150.0 * DAY_TO_SEC
N_STEPS = 100

# Table 4. Mission start 01-Jan-2023 12:00, as a Julian Date.
MISSION_START_JD = 2459946.0
M_0 = 700.0
M_DRY = 300.0

# Table 6: optimal sequence for test case 1, one-based satellite IDs.
D_OPT = [1, 2, 8, 6, 4, 3, 5, 11, 9, 7, 10, 12]
REPORTED_MASS = 119.3  # Table 9, perturbations included
REPORTED_TOF = 1437.6  # days
REPORTED_INTERPOLATED_MASS = 115.43  # Table 6
REPORTED_MASS_ERROR = 0.0327  # Table 6


def sun_vector(t):
    """Sun direction at mission time t, from the real low-precision ephemeris.

    Was a circular annual model seeded at the 01-Jan ecliptic longitude. The
    paper does not state its ephemeris, so neither choice can be matched to
    it; this one is at least right about the Sun, which moves non-uniformly
    by up to 3.5 degrees of longitude over a year. It enters only through the
    orbit-averaged eclipse fraction.
    """
    return sun_direction_eci(MISSION_START_JD + t / DAY_TO_SEC)


def elements(index):
    """Table 1 entry for a one-based satellite ID, in km and radians."""
    a, inc, raan = TABLE_1[index - 1]
    return a, np.deg2rad(inc), np.deg2rad(raan)


def run(eclipses=True, samples=(20, 181), polish=True, verbose=True):
    w_ecl = make_w_ecl(sun_vector) if eclipses else (lambda *args: 1.0)
    time = 0.0
    mass = M_0
    spent = 0.0
    if verbose:
        print(
            f"Apa test case 1: sequence {D_OPT}\n"
            f"M_0 {M_0:.0f} kg, M_dry {M_DRY:.0f} kg, Isp {I_SP:.0f} s, "
            f"Tmax {T_MAX} N, ToF_max {TOF_MAX / DAY_TO_SEC:.0f} d\n"
        )
        print(
            f"{'leg':>5} {'from':>5} {'to':>4} {'a_D':>9} {'i_D':>7} "
            f"{'dV':>9} {'ToF':>9} {'dM':>8} {'mass':>8}"
        )
        print("-" * 72)

    for leg, (source, target) in enumerate(pairwise(D_OPT), 1):
        a_i, i_i, raan_i0 = elements(source)
        a_f, i_f, raan_f0 = elements(target)
        # Both orbits precess from the mission start epoch to this departure.
        raan_i = raan_i0 + secular_rates(a_i, 0.0, i_i)[0] * time
        raan_c = raan_f0 + secular_rates(a_f, 0.0, i_f)[0] * time
        a_D, i_D, delta_v, tof = optimize_drift_orbit(
            time, a_i, a_f, i_i, i_f, raan_i, mass, I_SP, T_MAX,
            RHO_0, H_0, C_D, S_REF, N_STEPS, raan_c, w_ecl,
            TOF_MAX, A_D_BOUNDS, I_D_BOUNDS, samples=samples, polish=polish,
        )
        if not np.isfinite(delta_v):
            # Still a result, and the one section 7.4 of the findings doc
            # predicts: ten legs pinned to the 150 d cap consume the budget
            # and leg 11 has nothing left. Report the partial totals rather
            # than returning None and printing no verdict at all.
            print(
                f"\n  leg {leg} ({source}->{target}): no feasible drift orbit.\n"
                f"  Stopped after {leg - 1} of {len(D_OPT) - 1} legs, having "
                f"spent {spent:.2f} kg over {time / DAY_TO_SEC:.1f} d.\n"
                f"  This is the boundary-optimum dead end of findings section "
                f"7.4, not a crash: every leg takes the full {TOF_MAX / DAY_TO_SEC:.0f} d\n"
                f"  cap, so the {REPORTED_TOF:.0f} d budget runs out early. Compare "
                f"Apa's {REPORTED_MASS} kg / {REPORTED_TOF} d.\n"
                f"  Run with --no-polish for the grid-only result that "
                f"completes all eleven legs."
            )
            return None
        new_mass = mass * np.exp(-delta_v * 1000.0 / (I_SP * G0))
        spent += mass - new_mass
        if verbose:
            print(
                f"{leg:5d} {source:5d} {target:4d} {a_D - R_EARTH:8.1f}k "
                f"{np.rad2deg(i_D):6.2f}d {delta_v * 1000:8.1f} "
                f"{tof / DAY_TO_SEC:8.2f}d {mass - new_mass:7.2f}k {new_mass:7.2f}k"
            )
        mass = new_mass
        time += tof

    days = time / DAY_TO_SEC
    print(
        f"\n{'':25}{'reproduced':>12} {'Apa Table 9':>12} {'error':>10}\n"
        f"{'total propellant [kg]':25}{spent:12.2f} {REPORTED_MASS:12.1f} "
        f"{100 * (spent - REPORTED_MASS) / REPORTED_MASS:9.1f}%\n"
        f"{'total ToF [days]':25}{days:12.1f} {REPORTED_TOF:12.1f} "
        f"{100 * (days - REPORTED_TOF) / REPORTED_TOF:9.1f}%\n"
        f"{'final mass [kg]':25}{mass:12.2f} {'':12} "
        f"{'(dry limit ' + str(M_DRY) + ')':>10}"
    )
    print(
        f"\nTable 6 interpolated {REPORTED_INTERPOLATED_MASS} kg x "
        f"(1 + {REPORTED_MASS_ERROR}) = "
        f"{REPORTED_INTERPOLATED_MASS * (1 + REPORTED_MASS_ERROR):.1f} kg, "
        f"consistent with Table 9's {REPORTED_MASS} kg."
    )
    return spent, days


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-eclipses", action="store_true")
    parser.add_argument(
        "--samples", type=int, nargs=2, default=(20, 181),
        help="Grid resolution (a_D, i_D). The i_D feasible pocket is ~1.4 deg "
             "wide, so a coarse scan finds nothing at all.",
    )
    parser.add_argument(
        "--no-polish", action="store_true",
        help="Grid only, skipping the Nelder-Mead polish. The polish drives "
             "every leg onto the ToF cap (findings section 7.4); without it "
             "the sequence completes.",
    )
    args = parser.parse_args()
    run(
        eclipses=not args.no_eclipses,
        samples=tuple(args.samples),
        polish=not args.no_polish,
    )


if __name__ == "__main__":
    main()
