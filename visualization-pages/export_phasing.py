"""Export the 6-satellite RAAN-phasing run for lowthrust/phasing.py.

Moderately slow: six satellites propagated over 155 days with J2 and
bang-bang thrust. Cached in data/phasing.json and committed, so the page
rebuilds in seconds. Re-run when lowthrust/phasing.py or the scenario change.

    PYTHONPATH=. python3 visualization-pages/export_phasing.py
"""
import json
import pathlib
import time

import numpy as np
import scenarios.raan_phasing as P
from astro import cart_to_coe
from constants import DAY_TO_SEC, MU_EARTH
from lowthrust.phasing import (
    j2_omega_dot,
    make_phasing_commands,
    phasing_thruster,
    plan_trapezoid,
)
from sim import Satellite, Simulator

OUT = str(pathlib.Path(__file__).parent / "data" / "phasing.json")
N = 600          # samples kept per satellite
N_PROP = 3000    # propagation steps, matching the scenario


t_start = time.time()
targets = np.deg2rad(P.TARGET_DELTA_RAAN_DEG)
plan = plan_trapezoid(P.PARKING, targets, P.T_TOTAL, P.THRUST_PARAMS, P.MASS_0,
                      eclipse=P.ECLIPSE, departure_date=P.DEPARTURE_DATE_JD,
                      parking_raan=P.PARKING_RAAN)
omega_dot_0 = j2_omega_dot(*P.PARKING)
print(f"planned {len(targets)} sats, a_T={plan.a_T * 1e3:.4e} m/s^2, "
      f"Omega_dot_0={np.rad2deg(omega_dot_0) * DAY_TO_SEC:+.4f} deg/day")

commands = make_phasing_commands(plan, eclipse=P.ECLIPSE,
                                 departure_date=P.DEPARTURE_DATE_JD,
                                 constant_accel=False, mass_0=P.MASS_0)
thruster = phasing_thruster(plan, P.MASS_0, P.THRUST_PARAMS[2])
sats = [
    Satellite.from_elements(
        elements=(*P.PARKING, 0.0, 0.0, 0.0),
        mass=P.MASS_0, area=1.0, cd=2.2, name=f"sat{k}",
        thruster=thruster, dry_mass=P.DRY_MASS, thrust_command=commands[k],
    )
    for k in range(len(targets))
]

t_end = P.T_TOTAL + P.T_TAIL
print(f"propagating {t_end / DAY_TO_SEC:.1f} d (J2 + bang-bang thrust)")
times, states = Simulator(sats, perturbations=("J2",),
                          earth_rotation=False).propagate(
    (0.0, t_end), t_eval=np.linspace(0.0, t_end, N_PROP))

n_sat, _, n_step = states.shape
elems = np.empty((n_sat, 6, n_step))
for i in range(n_sat):
    for k in range(n_step):
        elems[i, :, k] = cart_to_coe(states[i, :3, k], states[i, 3:6, k], MU_EARTH)

# Relative to sat 0, unwrapped: the spread is the quantity, not the absolute node.
raan_unwrap = np.unwrap(elems[:, 3, :], axis=1)
raan_rel_deg = np.rad2deg(raan_unwrap - raan_unwrap[0:1, :])

idx_end = int(np.searchsorted(times, P.T_TOTAL))
achieved = np.rad2deg((raan_unwrap[:, idx_end] - raan_unwrap[0, idx_end])
                      % (2.0 * np.pi))

keep = np.linspace(0, n_step - 1, min(N, n_step)).astype(int)
runs = []
for i in range(n_sat):
    err = (achieved[i] - P.TARGET_DELTA_RAAN_DEG[i] + 180.0) % 360.0 - 180.0
    # Instantaneous nodal rate, from the sampled node history rather than the
    # formula, so the tail genuinely shows the rates re-converging.
    rate = np.gradient(np.rad2deg(raan_unwrap[i]), times / DAY_TO_SEC)
    runs.append({
        "sat": i,
        "target_deg": float(P.TARGET_DELTA_RAAN_DEG[i]),
        "achieved_deg": round(float(achieved[i]), 4),
        "error_deg": round(float(err), 4),
        "delta_a_km": round(float(plan.delta_a[i]), 4),
        "t_burn_up_d": round(float(plan.t_burn_up[i]) / DAY_TO_SEC, 4),
        "t_burn_dn_d": round(float(plan.t_burn_dn[i]) / DAY_TO_SEC, 4),
        "t_coast_d": round(float(plan.t_coast[i]) / DAY_TO_SEC, 4),
        "f_sun_up": round(float(plan.f_sun_up[i]), 4),
        "f_sun_dn": round(float(plan.f_sun_dn[i]), 4),
        "a_f_km": round(float(elems[i, 0, idx_end]), 4),
        "prop_kg": round(float(P.MASS_0 - states[i, 6, idx_end]), 3),
        "rows": [[round(float(times[k]) / DAY_TO_SEC, 3),
                  round(float(elems[i, 0, k]), 4),
                  round(float(raan_rel_deg[i, k]), 4),
                  round(float(rate[k]), 5),
                  round(float(states[i, 6, k]), 3)] for k in keep],
    })

data = {
    "cols": ["t_d", "a_km", "raan_rel_deg", "raan_rate_dpd", "m_kg"],
    "case": {
        "a_park": P.PARKING[0], "inc_deg": round(float(np.rad2deg(P.PARKING[2])), 2),
        "mass_0": P.MASS_0, "dry_mass": P.DRY_MASS,
        "power_kw": P.THRUST_PARAMS[0] / 1e3, "isp": P.THRUST_PARAMS[2],
        "eclipse": P.ECLIPSE,
        "t_total_d": P.T_TOTAL / DAY_TO_SEC, "t_tail_d": P.T_TAIL / DAY_TO_SEC,
        "a_T": plan.a_T,
        "omega_dot_0_dpd": round(float(np.rad2deg(omega_dot_0) * DAY_TO_SEC), 5),
    },
    "runs": runs,
}
with open(OUT, "w") as f:
    json.dump(data, f, separators=(",", ":"))
print(f'  {"sat":>3} {"target":>8} {"achieved":>9} {"error":>8} '
      f'{"da [km]":>9} {"prop [kg]":>10}')
for r in runs:
    print(f'  {r["sat"]:>3} {r["target_deg"]:>8.2f} {r["achieved_deg"]:>9.3f} '
          f'{r["error_deg"]:>8.3f} {r["delta_a_km"]:>9.3f} {r["prop_kg"]:>10.2f}')
print("wrote", OUT, f"({time.time() - t_start:.0f} s)")
