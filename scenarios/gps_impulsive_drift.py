"""500 km / 55 deg parking -> GPS Walker 24/6/1 by thrust-drift-thrust.

Run: python -m scenarios.gps_impulsive_drift --plane 3

The realistic counterpart to scenarios.gps_impulsive, which parks equatorially
and so gets RAAN for free. Here the parking plane is fixed at 55 deg, the
target inclination, so RAAN is the only plane change and must be bought, and the architecture is Apa's three-phase
maneuver with impulsive legs (impulsive/planner.py):

    raise to the drift orbit -> drift until the plane lines up -> insert

Drag does not merely cost the delta-v that Apa's analytic compensation budgets;
it actually lowers the drift orbit, which changes its nodal rate. This scenario
therefore flies explicit station-keeping burns during the drift and compares
what they cost against the analytic estimate.
"""

import argparse

import numpy as np
from astro import (
    cart_to_coe,
    orbit_normal,
    plane_angle,
    relative_node,
    secular_rates,
    wrap_to_pi,
)
from burns import (
    Burn,
    plane_change_sign,
    propellant_for,
    target_apsis,
    target_circular,
    target_energy,
    target_plane,
)
from constants import (
    DAY_TO_SEC,
    LEO_RHO_0,
    LEO_SCALE_HEIGHT,
    MU_EARTH,
    R_EARTH,
)
from impulsive.deployment import calibrate_transfer, plane_crossing
from impulsive.planner import algorithm_1, optimize_drift_orbit
from sim import Satellite, Simulator, Thruster
from sizing import INERT_FRACTION, max_stage_delta_v
from transfers import hohmann_split, transfer_burns

PARKING_A = R_EARTH + 500.0
PARKING_I = np.deg2rad(55.0)  # the target inclination; only RAAN separates the planes
GPS_A = R_EARTH + 20200.0
GPS_I = np.deg2rad(55.0)
WET_MASS = 1200.0
AREA = 5.0
ISP = 320.0
MARGIN = 1.10
# Drift-phase atmosphere parameters, matching lowthrust/planner.py's usage.
RHO_0 = LEO_RHO_0
H_0 = LEO_SCALE_HEIGHT
C_D = 2.2
S_REF = 5e-6
SK_INTERVAL = 2.0 * DAY_TO_SEC  # station-keeping cadence during the drift


def plan(plane, tof_max_days):
    """Apa Problem 2 for one target plane, against a direct transfer."""
    target_raan = plane * np.pi / 3.0
    direct_dv, direct_tof, _ = algorithm_1(
        0.0, PARKING_A, GPS_A, PARKING_I, GPS_I, 0.0, WET_MASS, ISP
    )
    # algorithm_1 assumes the transfer is made at the relative node, where only
    # the inclination difference is paid; a direct transfer must also absorb
    # the RAAN difference, so price it on the true dihedral angle.
    direct = hohmann_split(
        PARKING_A, GPS_A, plane_angle(PARKING_I, GPS_I, target_raan)
    )
    drift = optimize_drift_orbit(
        0.0, PARKING_A, GPS_A, PARKING_I, GPS_I, 0.0, WET_MASS, ISP,
        RHO_0, H_0, C_D, S_REF, target_raan, tof_max_days * DAY_TO_SEC,
        a_D_bounds=(R_EARTH + 300.0, R_EARTH + 2500.0),
        i_D_bounds=(np.deg2rad(20.0), np.deg2rad(60.0)),
        samples=(30, 20),
    )
    print(
        f"plane {plane} (target RAAN {np.rad2deg(target_raan):.0f} deg)\n"
        f"  direct transfer : {direct.total_dv * 1000:7.1f} m/s, "
        f"{direct.tof / 3600:.2f} h  (plane change "
        f"{np.rad2deg(plane_angle(PARKING_I, GPS_I, target_raan)):.2f} deg)\n"
        f"  Apa Problem 2   : {drift.summary()}\n"
        f"  (relative-node transfer alone: {direct_dv * 1000:.1f} m/s, "
        f"{direct_tof / 3600:.2f} h)"
    )
    use_drift = drift.feasible and drift.delta_v < direct.total_dv
    print(f"  chosen          : {'drift' if use_drift else 'direct'}")
    return target_raan, direct, drift, use_drift


def insertion_tof(drift):
    """Duration of Apa's leg 3, drift orbit -> target insertion [s]."""
    return hohmann_split(drift.a_D, GPS_A, abs(GPS_I - drift.i_D)).tof


def build_direct(target_raan, transfer):
    """Burns for an immediate transfer at the relative node, no drift.

    Calibrated against the perturbed propagator exactly as the drift branch
    is. Skipping it costs 83.7 km of mean altitude and 0.08 deg of RAAN --
    the J2 apogee droop and transfer nodal regression of findings section 4,
    which calibrate_transfer exists to remove.
    """
    normal_p = orbit_normal(PARKING_I, 0.0)
    line = relative_node(PARKING_I, 0.0, GPS_I, target_raan)
    position = PARKING_A * line
    velocity = np.sqrt(MU_EARTH / PARKING_A) * np.cross(normal_p, line)
    delta_i = transfer.delta_i
    calibration = calibrate_transfer(
        transfer, PARKING_A, GPS_I, mass=WET_MASS, area=AREA, isp=ISP,
        inc_start=PARKING_I,
    )
    # Aim at the osculating radius whose mean value is the target, then
    # recalibrate against that transfer.
    calibration = calibrate_transfer(
        hohmann_split(PARKING_A, GPS_A + calibration.axis_offset, delta_i),
        PARKING_A, GPS_I, mass=WET_MASS, area=AREA, isp=ISP,
        inc_start=PARKING_I,
    )
    insertion = calibration.transfer
    print(
        f"  insertion calibrated: apsis bias "
        f"{insertion.apsis_targets[0] - GPS_A:+.2f} km, node "
        f"{np.rad2deg(calibration.node_bias):+.4f} deg, axis offset "
        f"{calibration.axis_offset:+.3f} km"
    )
    sign = plane_change_sign(position, velocity, orbit_normal(GPS_I, target_raan))
    burns = transfer_burns(
        insertion, 0.0, MU_EARTH, ISP, normal_signs=(sign, -sign), inc_target=GPS_I
    )
    # Aim the closing burn at the target plane as it stands on arrival, not as
    # it stood at departure: it precesses during the coast like everything else.
    node_rate_c = secular_rates(GPS_A, 0.0, GPS_I)[0]
    burns[-1].dv = target_plane(
        GPS_I, target_raan + node_rate_c * insertion.tof, MU_EARTH
    )
    return position, velocity, burns, calibration


def build_drift(target_raan, drift):
    """Burns for raise -> station-kept drift -> relative-node insertion."""
    node_rate_c = secular_rates(GPS_A, 0.0, GPS_I)[0]
    # Phase 1: raise from parking to the drift orbit. Apa's Problem 2 chooses
    # both a_D and i_D, so both have to be flown: dropping i_D leaves the
    # spacecraft at the parking inclination with the wrong nodal rate, and the
    # whole point of the 2-D search is that the inclination is optimized
    # rather than assumed.
    raise_transfer = hohmann_split(
        PARKING_A, drift.a_D, abs(drift.i_D - PARKING_I)
    )
    # Only the epochs are wanted; the burns themselves are targeted below, so
    # building open-loop ones first would be throwaway work that also trips
    # the magnitude guard when a_D lands on the parking radius.
    raise_epochs = (0.0, raise_transfer.durations(MU_EARTH)[0])
    # Targeted burns, so the drift orbit's period and inclination,
    # and therefore its nodal rate, are exact rather than open loop. The whole
    # inclination change is taken at the upper apsis, where it is cheapest;
    # target_circular picks the admissible normal nearest the current plane,
    # so it leaves the node where the raise put it.
    raise_burns = [
        Burn(
            raise_epochs[0],
            target_apsis(drift.a_D, 0.0, 1, MU_EARTH),
            "ECI", ISP, "raise-1",
        ),
        Burn(
            raise_epochs[1],
            target_circular(drift.i_D, MU_EARTH),
            "ECI", ISP, "raise-2",
        ),
    ]
    arrival = raise_burns[-1].time

    # Phase 2: hold the drift orbit against drag until the planes line up.
    # Stop short of the insertion: a station-keeping burn fired during the
    # transfer would wreck it, and nothing else enforces the separation.
    sk_end = drift.tof - raise_transfer.tof
    sk_times = np.arange(arrival + SK_INTERVAL, sk_end, SK_INTERVAL)
    sk_burns = [
        Burn(float(t), target_energy(drift.a_D, MU_EARTH), "ECI", ISP, "station-keep")
        for t in sk_times
    ]

    # Start the spacecraft at the parking-orbit relative node so phase 1 is
    # in-plane; the plane change is entirely in phase 3.
    line = relative_node(PARKING_I, 0.0, GPS_I, target_raan)
    position = PARKING_A * line
    velocity = np.sqrt(MU_EARTH / PARKING_A) * np.cross(
        orbit_normal(PARKING_I, 0.0), line
    )
    return position, velocity, raise_burns + sk_burns, node_rate_c


def run(plane=3, tof_max_days=120.0, show=True):
    target_raan, direct, drift, use_drift = plan(plane, tof_max_days)
    del show

    if not use_drift:
        position, velocity, burns, calibration = build_direct(target_raan, direct)
        end = burns[-1].time + 60.0
    else:
        position, velocity, burns, node_rate_c = build_drift(target_raan, drift)
        # Fly the raise and the drift first, then find the real plane crossing.
        probe = Satellite(
            position, velocity, mass=WET_MASS, area=AREA, cd=2.2, name="probe",
            dry_mass=0.0, maneuvers=burns,
        )
        sim = Simulator([probe], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
        scan_end = drift.tof + 2.0 * DAY_TO_SEC
        times, states = sim.propagate(
            (0.0, scan_end), t_eval=np.linspace(0.0, scan_end, 60000)
        )
        # Separate the cost of climbing to the drift orbit from the cost of
        # holding it: the raise is Apa's leg 1, the holding is his drag term.
        # 'right' so a t_eval sample landing exactly on the burn epoch, which
        # holds the pre-burn state, is not mistaken for the post-burn one.
        after_raise = int(
            np.searchsorted(times, arrival_of_raise := burns[1].time, side="right")
        )
        raise_cost = WET_MASS - states[0, 6, after_raise]
        sk_cost = states[0, 6, after_raise] - states[0, 6, -1]
        del arrival_of_raise
        # Apa Algorithm 2 steps 6-7: constant-acceleration drag compensation.
        f_d_2 = (
            S_REF * RHO_0 * C_D / 2 * MU_EARTH / (drift.a_D * WET_MASS)
            * np.exp(-(drift.a_D - R_EARTH) / H_0)
        )
        analytic_sk = f_d_2 * drift.tof
        # First pass: find the crossing to learn the drift orbit's state, then
        # calibrate the insertion against it, then re-aim. The transfer is the
        # same for every satellite leaving this drift orbit, so one calibration
        # serves them all.
        # drift.tof is Delta_t_1 + Delta_t_2 + Delta_t_3; the planned
        # departure is that less the insertion leg. Anchoring on the total
        # instead compares a departure epoch against a time of flight, which
        # is a transfer time out and silently flatters the agreement.
        planned_departure = drift.tof - insertion_tof(drift)
        departure = plane_crossing(
            times, states[0], GPS_I, target_raan, node_rate_c,
            near=planned_departure,
        )
        index = int(np.searchsorted(times, departure))
        r_dep, v_dep = states[0, :3, index], states[0, 3:6, index]
        a_dep, _, inc_dep = cart_to_coe(r_dep, v_dep, MU_EARTH)[:3]
        mass_dep = states[0, 6, index]
        calibration = calibrate_transfer(
            hohmann_split(a_dep, GPS_A, abs(GPS_I - inc_dep)),
            a_dep, GPS_I, mass=mass_dep, area=AREA, isp=ISP, inc_start=inc_dep,
        )
        # Aim at the osculating radius whose mean value is the target: drift
        # rate follows the mean axis, so inserting at an osculating GPS_A would
        # leave the satellite walking out of its slot.
        calibration = calibrate_transfer(
            hohmann_split(
                a_dep, GPS_A + calibration.axis_offset, abs(GPS_I - inc_dep)
            ),
            a_dep, GPS_I, mass=mass_dep, area=AREA, isp=ISP, inc_start=inc_dep,
        )
        print(
            f"  insertion calibrated: apsis bias "
            f"{calibration.transfer.apsis_targets[0] - GPS_A:+.2f} km, node "
            f"{np.rad2deg(calibration.node_bias):+.4f} deg, axis offset "
            f"{calibration.axis_offset:+.3f} km"
        )
        # Depart on the crossing of a plane rolled back by the transfer's own
        # nodal regression, so the drift during the coast lands it on target.
        departure = plane_crossing(
            times, states[0], GPS_I, target_raan - calibration.node_bias,
            node_rate_c, near=departure,
        )
        index = int(np.searchsorted(times, departure))
        r_dep, v_dep = states[0, :3, index], states[0, 3:6, index]
        raan_now = target_raan + node_rate_c * departure
        insertion = calibration.transfer
        sign = plane_change_sign(r_dep, v_dep, orbit_normal(GPS_I, raan_now))
        burns = burns + transfer_burns(
            insertion, departure, MU_EARTH, ISP,
            normal_signs=(sign, -sign), inc_target=GPS_I,
        )
        # Aim the closing burn at the target plane as it stands on arrival.
        burns[-1].dv = target_plane(
            GPS_I, raan_now + node_rate_c * insertion.tof, MU_EARTH
        )
        end = burns[-1].time + 60.0
        print(
            f"\n  drift flown: departure at {departure / DAY_TO_SEC:.3f} d "
            f"(planned {planned_departure / DAY_TO_SEC:.3f} d), drift orbit "
            f"a-R_E={a_dep - R_EARTH:.1f} km, i={np.rad2deg(inc_dep):.3f} deg\n"
            f"  raise to drift orbit: {raise_cost:.2f} kg = "
            f"{ISP * 9.80665 * np.log(WET_MASS / (WET_MASS - raise_cost)):.1f} m/s\n"
            f"  station-keeping flown: {sk_cost:.2f} kg over "
            f"{len([b for b in burns if b.label == 'station-keep'])} burns = "
            f"{ISP * 9.80665 * np.log(states[0, 6, after_raise] / states[0, 6, -1]):.1f} m/s; "
            f"Apa's analytic drag compensation budgets {analytic_sk * 1000:.1f} m/s"
        )

    # Budget the planned cost with a margin for what the targeted burns absorb,
    # so an over-run shows up as a propellant error instead of being swallowed
    # by a dry mass set near zero. The floor is burnout mass -- payload plus
    # the tanks, engine and structure that carried the propellant. Those stay
    # with the vehicle, so only `payload` is delivered to the slot.
    planned_dv = drift.delta_v if use_drift else direct.total_dv
    loaded = MARGIN * propellant_for(planned_dv, WET_MASS, ISP)
    inert = INERT_FRACTION * loaded
    dry_mass = WET_MASS - loaded
    payload = dry_mass - inert
    sat = Satellite(
        position, velocity, mass=WET_MASS, area=AREA, cd=2.2,
        name=f"w{plane}_0", thruster=Thruster(1.0, ISP),
        dry_mass=dry_mass, maneuvers=burns,
    )
    sim = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
    times, states = sim.propagate((0.0, end), t_eval=np.linspace(0.0, end, 40000))
    a, e, inc, node, _, _ = cart_to_coe(states[0, :3, -1], states[0, 3:6, -1], MU_EARTH)
    axis_offset = calibration.axis_offset  # both branches calibrate now
    raan_f = target_raan + secular_rates(GPS_A, 0.0, GPS_I)[0] * times[-1]
    print(
        f"\nFlown to {times[-1] / DAY_TO_SEC:.3f} d under J2 + drag:\n"
        f"  altitude {a - axis_offset - R_EARTH:9.2f} km mean "
        f"(target {GPS_A - R_EARTH:.0f})\n"
        f"  e        {e:.6f}\n"
        f"  i        {np.rad2deg(inc):8.4f} deg (target {np.rad2deg(GPS_I):.3f})\n"
        f"  RAAN err {np.rad2deg(wrap_to_pi(node - raan_f)):+8.4f} deg\n"
        f"  propellant {WET_MASS - states[0, 6, -1]:.2f} kg of {WET_MASS:.0f} kg\n"
        f"  mass       {WET_MASS:.0f} kg wet = {payload:.0f} kg payload + "
        f"{loaded:.0f} kg propellant + {inert:.0f} kg inert\n"
        f"             (inert fraction {INERT_FRACTION:.2f}, margin "
        f"{MARGIN:.2f}; single-stage ceiling "
        f"{max_stage_delta_v(ISP) * 1000:.0f} m/s)"
    )
    return times, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plane", type=int, choices=range(6), default=3)
    parser.add_argument("--tof-max", type=float, default=120.0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    run(args.plane, args.tof_max, show=not args.no_show)


if __name__ == "__main__":
    main()
