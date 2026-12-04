"""Delta-v versus deployment-time Pareto for impulsive GPS Walker 24/6/1 deployment.

Run: python -m scenarios.impulsive_pareto

One launch into a 500 km / 55 deg parking orbit carries all 24 satellites,
each a 1200 kg vehicle. For each target plane the planner takes the cheaper of two options:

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
from dataclasses import dataclass

import numpy as np
from astro import latitude_rate, plane_angle, wrap_to_pi
from constants import DAY_TO_SEC, LEO_RHO_0, LEO_SCALE_HEIGHT, R_EARTH
from impulsive.deployment import PhasingInfeasible, plan_phasing
from impulsive.planner import optimize_drift_orbit
from sizing import INERT_FRACTION, max_stage_delta_v, payload_for_wet_mass
from transfers import hohmann_split

PARKING_A = R_EARTH + 500.0
PARKING_I = np.deg2rad(55.0)
GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)
WET_MASS = 1200.0
ISP = 320.0
PLANES, PER_PLANE = 6, 4
RHO_0 = LEO_RHO_0
H_0, C_D, S_REF = LEO_SCALE_HEIGHT, 2.2, 5e-6


@dataclass
class PlaneOption:
    """One way to populate a plane, priced complete with its slot phasing."""

    total_dv: float  # all PER_PLANE satellites, transfer + phasing
    transfer_dv: float  # one satellite's transfer
    worst_sat_dv: float  # transfer + the costliest single phasing
    arrival: float  # insertion epoch of the transfer [s]
    complete: float  # epoch the last satellite reaches its slot [s]
    phasing_dv: float  # all phasing in the plane
    label: str

    def key(self):
        return (self.total_dv, self.complete)


def plane_options(target_raan, tof_max):
    """Cheapest way to populate one plane, counting the phasing it forces.

    An option that arrives later leaves less of the deadline for phasing, and
    phasing cost rises steeply as the drift time shrinks. Choosing on transfer
    delta-v alone therefore picks the wrong option near the knee of the curve
    and makes the Pareto front non-monotonic, so both options are priced
    complete before comparing.

    Returns None when neither option can place every slot by the deadline.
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
        try:
            phase_dv, worst_phase, phase_span, _ = slot_phasing_cost(tof, tof_max)
        except PhasingInfeasible:
            # Not merely expensive: the drift orbit this slot would need
            # cannot be flown in the time the deadline leaves.
            continue
        priced.append(
            PlaneOption(
                total_dv=PER_PLANE * dv + phase_dv,
                transfer_dv=dv,
                worst_sat_dv=dv + worst_phase,
                arrival=tof,
                complete=tof + phase_span,
                phasing_dv=phase_dv,
                label=label,
            )
        )
    return min(priced, key=PlaneOption.key) if priced else None


def slot_phasing_cost(arrival, tof_max):
    """Delta-v to spread PER_PLANE satellites around a plane after insertion.

    Slots are set by a phasing orbit at the target altitude, which keeps RAAN
    and slot phase independent. Each satellite drifts for whatever time the cap
    leaves it, and phasing cost falls as that time grows, so a late arrival is
    penalised twice.

    Separations are taken the short way round: the satellite bound for the
    270 degree slot drifts 90 degrees back, not 270 forward, and the cost is
    proportional to the angle. Returns the plane total, the costliest single
    maneuver, how long the slowest one runs, and the revolutions allowed.
    """
    rate = latitude_rate(GPS_A, GPS_I)
    spare = max(tof_max - arrival, 0.0)
    total = 0.0
    worst = 0.0
    span = 0.0
    revolutions = 0
    for slot in range(1, PER_PLANE):
        separation = float(wrap_to_pi(2.0 * np.pi * slot / PER_PLANE))
        if separation == 0.0:
            continue
        # A maneuver of N phasing revolutions runs for (2*pi*N - separation)/rate,
        # so the revolutions that fit in `spare` depend on which way the slot
        # lies. Sizing on the target's period instead overruns the deadline by
        # up to half a revolution, which is what the deadline is there to stop.
        allowed = int((spare * rate + separation) // (2.0 * np.pi))
        if allowed < 1:
            raise PhasingInfeasible(
                f"{np.rad2deg(separation):+.0f} deg slot needs more than the "
                f"{spare / DAY_TO_SEC:.2f} d this deadline leaves after insertion."
            )
        phasing = plan_phasing(separation, allowed, GPS_A, GPS_I)
        total += phasing.total_dv
        worst = max(worst, phasing.total_dv)
        span = max(span, phasing.duration)
        revolutions = max(revolutions, allowed)
    return total, worst, span, revolutions


def sweep(deadlines):
    print(
        f"{PLANES * PER_PLANE} satellites, {PARKING_A - R_EARTH:.0f} km / "
        f"{np.rad2deg(PARKING_I):.1f} deg parking -> GPS Walker 24/6/1\n"
        f"Each vehicle {WET_MASS:.0f} kg wet, Isp {ISP:.0f} s, stage inert "
        f"fraction {INERT_FRACTION:.2f} of propellant.\n"
        f"Single-stage ceiling at this Isp: "
        f"{max_stage_delta_v(ISP) * 1000:.0f} m/s.\n\n"
        f"'total dv' sums all {PLANES * PER_PLANE}; the mass columns follow "
        f"'worst dv'. 'payload' excludes\nstage hardware, so it is not the "
        f"burnout mass.\n"
    )
    header = (
        f"{'deadline':>9} {'total dv':>10} {'mean dv':>8} {'worst dv':>9} "
        f"{'last arr':>9} {'complete':>9} {'propellant':>11} {'inert':>7} "
        f"{'payload':>8}  planes"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for days in deadlines:
        tof_max = days * DAY_TO_SEC
        total_dv = 0.0
        last = 0.0
        complete = 0.0
        modes = []
        worst_sat = 0.0
        infeasible = False
        for plane in range(PLANES):
            target_raan = 2.0 * np.pi * plane / PLANES
            option = plane_options(target_raan, tof_max)
            if option is None:
                infeasible = True
                break
            total_dv += option.total_dv
            worst_sat = max(worst_sat, option.worst_sat_dv)
            last = max(last, option.arrival)
            complete = max(complete, option.complete)
            modes.append("D" if option.label == "drift" else ".")
        if infeasible:
            print(f"{days:7.5g} d {'no feasible plan for every plane':>50}")
            continue
        stage = payload_for_wet_mass(WET_MASS, worst_sat, ISP)
        rows.append((days, total_dv, last, complete, stage))
        print(
            f"{days:7.5g} d {total_dv:9.2f} km/s {total_dv / 24 * 1000:7.0f} "
            f"{worst_sat * 1000:8.0f} "
            f"{last / DAY_TO_SEC:8.2f} d {complete / DAY_TO_SEC:8.2f} d "
            f"{stage.propellant:9.0f} kg {stage.inert:5.0f} kg "
            f"{stage.payload:6.0f} kg  " + "".join(modes)
            + ("   <- no payload: stage cannot fly this" if not stage.feasible else "")
        )
    print("\nplanes column: . = direct transfer, D = drift maneuver (planes 0..5)")
    print(
        "'last arr' is the final transfer insertion; 'complete' adds the slot "
        "phasing\nthat follows it, and is when the constellation is actually "
        "on station."
    )
    flyable = [r for r in rows if r[4].feasible]
    infeasible = [r for r in rows if not r[4].feasible]
    if infeasible:
        print(f"\nNo payload delivered at: "
              f"{', '.join(f'{r[0]:g} d' for r in infeasible)}.")
    if flyable:
        print(f"Payload per satellite {flyable[0][4].payload:.0f} kg at "
              f"{flyable[0][0]:g} d to {flyable[-1][4].payload:.0f} kg at "
              f"{flyable[-1][0]:g} d.")
    print("Interpretation in docs/impulsive_deployment_findings.md "
          "(Sects. 3 and 6.6).")
    return rows


def configure(parking_alt, parking_inc_deg, wet_mass):
    """Point the sweep at another parking orbit and vehicle (module constants)."""
    global PARKING_A, PARKING_I, WET_MASS
    PARKING_A = R_EARTH + parking_alt
    PARKING_I = np.deg2rad(parking_inc_deg)
    WET_MASS = wet_mass


def plot_fronts(deadlines, path=None):
    """Delta-v per satellite against deadline, for two parking orbits.

    The study's start (500 km, 55 deg, 1200 kg, this module's own case) and
    a Cape rideshare alternative (300 km, 28.5 deg, 1630 kg). Even the first
    needs a plane change for every plane but one, because the GPS planes are
    60 deg apart in RAAN, so both fronts have the same shape.
    """
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [("this study: 500 km, 55°", 500.0, 55.0, 1200.0, "#8c1515"),
             ("Cape rideshare: 300 km, 28.5°", 300.0, 28.5, 1630.0, "#53565a")]
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=144)
    for label, alt, inc, wet, colour in cases:
        configure(alt, inc, wet)
        rows = sweep(deadlines)
        d = np.array([r[0] for r in rows])
        mean = np.array([r[1] / (PLANES * PER_PLANE) for r in rows])
        # The worst satellite sizes the vehicle, so it is the line the ceiling
        # applies to; the mean is what the constellation spends on average.
        worst = np.array([r[4].delta_v for r in rows])
        flyable = np.array([r[4].feasible for r in rows])
        ax.plot(d, worst, "-", color=colour, lw=2.4, label=f"{label}: worst satellite")
        ax.plot(d[flyable], worst[flyable], "o", color=colour, ms=5)
        ax.plot(d[~flyable], worst[~flyable], "x", color=colour, ms=8, mew=2)
        ax.plot(d, mean, "--", color=colour, lw=1.2, alpha=0.8, label=f"{label}: mean")
        ax.annotate(f"{worst[-1]:.2f} km/s", (d[-1], worst[-1]), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=10, color=colour)
    ax.axhline(max_stage_delta_v(ISP), color="#53565a", lw=1, ls=":")
    ax.text(deadlines[-1], max_stage_delta_v(ISP), "single-stage ceiling, Isp 320 s",
            ha="right", va="bottom", fontsize=10, color="#53565a")
    ax.set_xscale("log")
    ax.set_xlabel("deployment deadline [days]", fontsize=12)
    ax.set_ylabel("Δv per satellite [km/s]", fontsize=12)
    ax.set_title("Impulsive Walker 24/6/1 deployment: a tighter deadline buys plane "
                 "changes with Δv", fontsize=13)
    ax.grid(alpha=0.3, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.plot([], [], "x", color="#53565a", ms=8, mew=2,
            label="worst satellite above the ceiling: cannot fly at any size")
    ax.legend(fontsize=10, frameon=False, loc="lower left")
    fig.tight_layout()
    out = Path(path) if path else Path(__file__).parent / "plots" / "impulsive_pareto" / "pareto.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    configure(500.0, 55.0, 1200.0)          # leave the module as it was found
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deadlines", type=float, nargs="+",
        default=[1, 5, 10, 20, 30, 40, 45, 50, 60, 75, 90, 120, 240],
    )
    parser.add_argument("--plot", action="store_true",
                        help="Sweep this study's 500 km / 55 deg start and the Cape case, "
                             "and plot both fronts.")
    args = parser.parse_args()
    if args.plot:
        plot_fronts(args.deadlines)
    else:
        sweep(args.deadlines)


if __name__ == "__main__":
    main()
