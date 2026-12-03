"""300 km equatorial parking -> GPS-like Walker 24/6/1 with impulsive burns.

Run: python -m scenarios.gps_impulsive --mode one   # or third / full
Compare strategies: --deadline 5 (phasing allowed) against --wait-only.

The impulsive counterpart to scenarios.gps_deployment. RAAN costs nothing
from an equatorial parking orbit, so the deployment problem is choosing when
each spacecraft leaves and how it removes the slot-phase residual it arrives
with. Plans come from secular J2 geometry, are re-timed against a propagated
parking ephemeris so drag cannot spoil the RAAN condition, and are then flown
in the full J2 + drag model.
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
from burns import propellant_for
from constants import DAY_TO_SEC, MU_EARTH, R_EARTH
from impulsive.deployment import (
    calibrate_transfer,
    longitude_crossing,
    plan_constellation,
    plan_slot,
    required_longitude,
    walker_slots,
)
from plots import finish_plots, plot_target_constellation, summary
from sim import Satellite, Simulator, Thruster
from sizing import INERT_FRACTION, max_stage_delta_v
from transfers import hohmann_split, optimal_bielliptic

GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)
PARKING_A = R_EARTH + 300.0
WET_MASS = 500.0
AREA = 5.0
ISP = 320.0  # storable bipropellant apogee engine
MARGIN = 1.05  # propellant budgeted over the plan, for perturbation corrections
DECAY_ALTITUDE = 150.0  # parking orbit is considered lost below this [km]
NSTEPS = 6000


def choose_transfer(kind, r_target=GPS_A, r_b_max_factor=5.0):
    """Hohmann, capped bielliptic, or whichever of the two is cheaper."""
    hohmann = hohmann_split(PARKING_A, r_target, GPS_I)
    if kind == "hohmann":
        return hohmann
    bielliptic = optimal_bielliptic(
        PARKING_A, r_target, GPS_I, r_b_max=r_b_max_factor * r_target
    )
    if kind == "bielliptic":
        return bielliptic
    return min(hohmann, bielliptic, key=lambda t: t.total_dv)


def stage_breakdown(dv, isp, wet=WET_MASS, margin=MARGIN):
    """(burnout, payload, loaded propellant, inert) masses [kg] for one vehicle.

    Loading `margin` times the planned propellant sizes the tanks for it, so
    the inert mass follows what is actually carried rather than what the plan
    nominally spends. Payload is the remainder, and it is the only part of the
    burnout mass that is a satellite: reporting burnout as delivered mass
    counts the empty stage as payload.
    """
    loaded = margin * propellant_for(dv, wet, isp)
    inert = INERT_FRACTION * loaded
    burnout = wet - loaded
    return burnout, burnout - inert, loaded, inert


def parking_longitudes(times, states):
    """Unwrapped inertial longitude history per satellite from an ECI ephemeris.

    Taken straight from the position vector, which for a near-equatorial orbit
    is the longitude the departure burn actually occurs at. Summing the
    angular elements instead would give the mean longitude, and drag leaves
    the parking orbit eccentric enough for mean and true to differ by a couple
    of tenths of a degree -- which is the RAAN error that would follow, since
    the burn point sets the node one for one.
    """
    del times  # Sampling epochs are carried alongside by the caller.
    return np.unwrap(np.arctan2(states[:, 1, :], states[:, 0, :]), axis=1)


def build(mode="one", deadline_days=5.0, wait_only=False, kind="hohmann", isp=ISP):
    """Plan, calibrate against a propagated parking ephemeris, and build satellites."""
    count = {"one": 1, "third": 8, "full": 24}[mode]
    indices = np.arange(0, 24, 24 // count)
    slots = walker_slots(24, 6, 1)
    selected = [slots[int(i)] for i in indices]
    transfer = choose_transfer(kind)
    print(transfer.summary())
    # Every spacecraft flies the same geometry from the same parking altitude,
    # so one shooting calibration serves the whole constellation.
    planned = transfer
    calibration = calibrate_transfer(
        transfer, PARKING_A, GPS_I, mass=WET_MASS, area=AREA, isp=isp
    )
    # Aim at the osculating radius whose mean value is the target: drift rate
    # follows the mean axis, so inserting at an osculating GPS_A would leave
    # the satellite walking out of its slot at a fraction of a degree a day.
    transfer = choose_transfer(kind, GPS_A + calibration.axis_offset)
    calibration = calibrate_transfer(
        transfer, PARKING_A, GPS_I, mass=WET_MASS, area=AREA, isp=isp
    )
    transfer = calibration.transfer
    bias = np.array(transfer.apsis_targets) - np.array(planned.radii[1:])
    print(
        "Calibrated against J2 + drag: apsis aim points biased by "
        + ", ".join(f"{b:+.2f} km" for b in bias)
        + f"; time of flight {transfer.tof - planned.tof:+.2f} s; "
        f"node {np.rad2deg(calibration.node_bias):+.4f} deg, "
        f"phase {np.rad2deg(calibration.latitude_bias):+.4f} deg, "
        f"osculating-mean axis offset {calibration.axis_offset:+.3f} km."
    )

    deadline = None if wait_only else deadline_days * DAY_TO_SEC
    # Spread the spacecraft around the parking orbit; co-location would leave
    # the assignment with nothing to choose between.
    longitudes = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    plans = plan_constellation(
        selected,
        longitudes,
        PARKING_A,
        GPS_A,
        GPS_I,
        transfer,
        objective="time",
        deadline=deadline,
        isp=isp,
        latitude_bias=calibration.latitude_bias,
        axis_offset=calibration.axis_offset,
    )

    horizon = max(plan.departure for plan in plans) + 2 * transfer.tof
    parking = [
        Satellite.from_elements(
            (PARKING_A, 0.0, 0.0, 0.0, 0.0, longitude),
            mass=WET_MASS,
            area=AREA,
            cd=2.2,
            name=f"park{j}",
        )
        for j, longitude in enumerate(longitudes)
    ]
    print(f"Propagating the parking orbit for {horizon / DAY_TO_SEC:.2f} days...")
    sim = Simulator(parking, perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
    # Resolve every parking revolution well enough to unwrap its longitude.
    period = 2.0 * np.pi * np.sqrt(PARKING_A**3 / MU_EARTH)
    samples = max(4000, int(50 * horizon / period))
    times, states = sim.propagate(
        (0.0, horizon),
        t_eval=np.linspace(0.0, horizon, samples),
        min_altitude=DECAY_ALTITUDE,
    )
    if times[-1] < horizon:
        raise RuntimeError(
            f"The {PARKING_A - R_EARTH:.0f} km parking orbit decays through "
            f"{DECAY_ALTITUDE:.0f} km after {times[-1] / DAY_TO_SEC:.2f} days, but "
            f"this plan waits {horizon / DAY_TO_SEC:.2f} days to depart. Waiting for "
            "the RAAN and slot conditions to close on their own is not physical from "
            "this altitude: allow phasing by dropping --wait-only, loosen the slot "
            "tolerance, or park higher."
        )
    histories = parking_longitudes(times, states)

    satellites = []
    for j, plan in enumerate(plans):
        wanted = required_longitude(plan, GPS_A, GPS_I, calibration.node_bias)
        departure = longitude_crossing(times, histories[j], wanted, near=plan.departure)
        # Re-cost the phasing against the epoch the spacecraft actually reaches
        # that longitude; the drag-driven shift is minutes to hours.
        plans[j] = plan = plan_slot(
            plan.slot,
            0.0,
            PARKING_A,
            GPS_A,
            GPS_I,
            transfer,
            deadline=deadline,
            departure=departure,
            phasing_revolutions=(
                None if plan.phasing is None else plan.phasing.revolutions
            ),
            isp=isp,
            latitude_bias=calibration.latitude_bias,
            axis_offset=calibration.axis_offset,
        )
        # Start from the parking state at epoch zero and let the spacecraft
        # coast to its own departure; the burn epoch is already the time this
        # trajectory reaches the required longitude.
        satellites.append(
            Satellite(
                parking[j].r,
                parking[j].v,
                mass=WET_MASS,
                area=AREA,
                cd=2.2,
                name=plan.slot.name,
                thruster=Thruster(1.0, isp),
                # Targeted burns also pay for the J2 and drag errors they
                # absorb, so the plan's propellant needs a margin to execute.
                # The floor is burnout mass: payload plus the tankage and
                # engine that carried the propellant, which stay with the
                # vehicle and are not delivered.
                dry_mass=stage_breakdown(plan.total_dv, isp)[0],
                maneuvers=plan.burns,
            )
        )
        print(
            f"{plan.slot.name}: depart {departure / 3600:7.3f} h "
            f"(rev {plan.parking_revolutions}), arrive {plan.arrival / DAY_TO_SEC:6.3f} d, "
            f"dv {plan.total_dv * 1000:8.2f} m/s, "
            f"propellant {plan.propellant(WET_MASS, isp):6.2f} kg, "
            + (
                "no phasing"
                if plan.phasing is None
                else f"phase {np.rad2deg(plan.phasing.delta_u):+7.2f} deg "
                f"over {plan.phasing.revolutions} rev "
                f"({plan.phasing.total_dv * 1000:.2f} m/s)"
            )
        )
    return satellites, plans, transfer, calibration


def run(
    mode="one",
    show=True,
    deadline_days=5.0,
    wait_only=False,
    kind="hohmann",
    isp=ISP,
):
    sats, plans, transfer, calibration = build(
        mode, deadline_days, wait_only, kind, isp
    )
    end = max(plan.arrival for plan in plans) + 600.0
    print(f"Propagating {len(sats)} satellites for {end / DAY_TO_SEC:.3f} days...")
    sim = Simulator(sats, perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
    times, states = sim.propagate((0.0, end), t_eval=np.linspace(0.0, end, NSTEPS))

    name = f"gps_impulsive_{mode}_{kind}" + ("_wait" if wait_only else "")
    node_rate, _, _ = secular_rates(GPS_A, 0.0, GPS_I)
    slot_rate = latitude_rate(GPS_A, GPS_I)
    references = np.array(
        [
            j2_reference((GPS_A, 0.0, GPS_I, p.slot.node, 0.0, p.slot.latitude), times)
            for p in plans
        ]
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

    offset = calibration.axis_offset
    print(
        "\nErrors at the propagation end versus the moving Walker slots. "
        "Altitude is mean,\nwith the calibrated osculating offset removed; "
        "the rest are osculating."
    )
    expected, dv_total = [], 0.0
    for j, plan in enumerate(plans):
        a, e, inc, node, omega, mean = cart_to_coe(
            states[j, :3, -1], states[j, 3:6, -1], MU_EARTH
        )
        target = (
            GPS_A,
            0.0,
            GPS_I,
            plan.slot.node + node_rate * end,
            0.0,
            plan.slot.latitude + slot_rate * end,
        )
        expected.append(coe_to_cart(target, MU_EARTH)[0])
        dv_total += plan.total_dv
        print(
            f"{plan.slot.name}: altitude={a - offset - R_EARTH:9.3f} km, e={e:.5f}, "
            f"i={np.rad2deg(inc):7.3f} deg, "
            f"RAAN error={np.rad2deg(wrap_to_pi(node - target[3])):+7.3f} deg, "
            f"phase error={np.rad2deg(wrap_to_pi(omega + mean - target[5])):+8.3f} deg, "
            f"propellant={WET_MASS - states[j, 6, -1]:6.2f} kg"
        )
    worst = max(plan.total_dv for plan in plans)
    _, payload, loaded, inert = stage_breakdown(worst, ISP)
    print(
        f"\nMass, worst satellite at {worst * 1000:.0f} m/s and Isp {ISP:.0f} s "
        f"(inert fraction {INERT_FRACTION:.2f},\nmargin {MARGIN:.2f}): "
        f"{WET_MASS:.0f} kg wet = {payload:.0f} kg payload + {loaded:.0f} kg "
        f"propellant\n+ {inert:.0f} kg inert. Single-stage ceiling at this Isp "
        f"is {max_stage_delta_v(ISP) * 1000:.0f} m/s."
        + (
            "\n*** Payload is not positive: this vehicle cannot fly the "
            "transfer at any size. ***"
            if payload <= 0
            else ""
        )
    )
    print(
        f"\nTotal delta-v {dv_total * 1000:.1f} m/s over {len(plans)} satellites "
        f"({dv_total / len(plans) * 1000:.1f} m/s each); "
        f"bare transfer is {transfer.total_dv * 1000:.1f} m/s each.\n"
        f"Deployment complete at {max(p.arrival for p in plans) / DAY_TO_SEC:.3f} days."
    )
    planes = [
        (GPS_A, 0.0, GPS_I, p * np.pi / 3 + node_rate * end, 0.0, 0.0) for p in range(6)
    ]
    plot_target_constellation(
        states[:, :3, -1],
        expected,
        planes,
        name=name,
        title="GPS-like Walker 24/6/1, impulsive deployment endpoints",
        final_velocities=states[:, 3:6, -1],
    )
    output = Path(__file__).parent / "plots" / name
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "propagation.npz", times=times, states=states)
    finish_plots(show)
    return times, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("one", "third", "full"), default="one")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--transfer", choices=("hohmann", "bielliptic", "best"), default="hohmann"
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=5.0,
        help="Days by which every satellite must be on station.",
    )
    parser.add_argument(
        "--wait-only",
        action="store_true",
        help="Forbid phasing; wait in the parking orbit until the beat closes.",
    )
    parser.add_argument("--isp", type=float, default=ISP)
    args = parser.parse_args()
    run(
        args.mode,
        show=not args.no_show,
        deadline_days=args.deadline,
        wait_only=args.wait_only,
        kind=args.transfer,
        isp=args.isp,
    )


if __name__ == "__main__":
    main()
