"""Export Cape SSO trajectories (open-loop vs ruggiero) for cape_transfer.py.

Slow: two full propagations, about six minutes. The result is cached in
data/cape.json and committed, so the pages rebuild in seconds. Re-run this
only when the steering laws or the scenario change.

    PYTHONPATH=. python3 visualization-pages/export_cape.py
"""
import json
import pathlib

import numpy as np
import scenarios._sso as S
from astro import cart_to_coe, wrap_to_pi
from constants import DAY_TO_SEC, MU_EARTH, R_EARTH
from sim import Satellite, Thruster

OUT = str(pathlib.Path(__file__).parent / "data" / "cape.json")
N = 500

def steering(sat, t, state):
    """Throttle and thrust direction in the RTN frame at this state.

    The direction the laws actually command, resolved into radial /
    along-track / cross-track, plus the two angles that name it: beta out of
    plane (Edelbaum's yaw) and alpha in plane, measured from along-track
    toward radial.
    """
    if sat.thrust_command is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    throttle, d = sat.thrust_command(t, state)
    r, v = state[:3], state[3:6]
    rhat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    nhat = h / np.linalg.norm(h)
    that = np.cross(nhat, rhat)
    d = np.asarray(d, dtype=float)
    nrm = np.linalg.norm(d)
    if nrm < 1e-12:
        return float(throttle), 0.0, 0.0, 0.0, 0.0, 0.0
    d = d / nrm
    uR, uT, uN = float(d @ rhat), float(d @ that), float(d @ nhat)
    return (float(throttle), uR, uT, uN,
            float(np.rad2deg(np.arctan2(uR, uT))),
            float(np.rad2deg(np.arcsin(np.clip(uN, -1.0, 1.0)))))


def one_orbit(sat, t0, state, n=140):
    """Thrust direction around a single revolution, for the geometry page.

    Propagates one period from `state` with thrust on, sampling the command
    densely. This is what the law looks like from the spacecraft, as opposed
    to what it does to the orbit over weeks.
    """
    from sim import Simulator
    a = cart_to_coe(state[:3], state[3:6], MU_EARTH)[0]
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    probe = Satellite(state[:3].copy(), state[3:6].copy(), mass=float(state[6]),
                      area=S.AREA_M2, cd=S.CD, name="probe",
                      thruster=Thruster(S.THRUST_N, S.ISP), dry_mass=S.DRY_MASS,
                      thrust_command=sat.thrust_command)
    tt, ss = Simulator([probe], perturbations=("J2",), rtol=1e-9,
                       atol=1e-11).propagate(
        (t0, t0 + period), t_eval=np.linspace(t0, t0 + period, n), max_step=120)
    out = []
    for k in range(len(tt)):
        thr, uR, uT, uN, _, _ = steering(sat, tt[k], ss[0, :, k])
        out.append([round(float(x), 3) for x in ss[0, :3, k]] +
                   [round(thr, 3), round(uR, 4), round(uT, 4), round(uN, 4)])
    return {"t_d": round(t0 / DAY_TO_SEC, 2), "period_min": round(period / 60.0, 1),
            "cols": ["x", "y", "z", "throttle", "u_R", "u_T", "u_N"], "pts": out}


def fly(control):
    sat, _profile, _dv, duration = S.build(S.CAPE_CANAVERAL, eclipses=True, control=control)
    horizon = 1.7 * duration if control == "ruggiero" else duration
    from sim import Simulator
    t, st = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11).propagate(
        (0, horizon), t_eval=np.linspace(0, horizon, S.CAPE_CANAVERAL.nsteps),
        max_step=120, min_altitude=S.DECAY_ALT)
    idx = np.linspace(0, len(t) - 1, min(N, len(t))).astype(int)
    rows = []
    for k in idx:
        a, e, i, Om, w, _ = cart_to_coe(st[0, :3, k], st[0, 3:6, k], MU_EARTH)
        thr, dr, dt_, dn, al, be = steering(sat, t[k], st[0, :, k])
        rows.append([round(t[k] / DAY_TO_SEC, 3), round(a - R_EARTH, 2), round(float(e), 6),
                     round(float(np.rad2deg(i)), 4),
                     round(float(np.rad2deg(wrap_to_pi(Om - (np.pi/2 + S.SUN_RATE*t[k])))), 3),
                     round(a * (1 - e) - R_EARTH, 2), round(S.MASS_0 - st[0, 6, k], 2),
                     round(float(np.rad2deg(Om)) % 360.0, 3),
                     round(float(np.rad2deg(w)) % 360.0, 3),
                     round(thr, 4), round(dr, 4), round(dt_, 4), round(dn, 4),
                     round(al, 2), round(be, 2)])
    # one dense revolution at a few epochs, for the geometry page
    orbits = []
    for frac in (0.08, 0.45, 0.92):
        k = int(frac * (len(t) - 1))
        orbits.append(one_orbit(sat, float(t[k]), st[0, :, k].copy()))
    return {"control": control, "decayed": bool(t[-1] < horizon - 1),
            "t_end": round(t[-1] / DAY_TO_SEC, 2), "rows": rows, "orbits": orbits}

data = {"cols": ["t_d", "alt_km", "e", "inc_deg", "raan_err_deg", "perigee_km", "fuel_kg",
                 "raan_deg", "argp_deg", "throttle",
                 "u_R", "u_T", "u_N", "alpha_deg", "beta_deg"],
        "target": {"alt": round(S.TARGET_A - R_EARTH, 1),
                   "inc": round(float(np.rad2deg(S.TARGET_I)), 3), "guard": S.DECAY_ALT},
        "runs": [fly("open-loop"), fly("ruggiero")]}
with open(OUT, "w") as f:
    json.dump(data, f, separators=(",", ":"))
for r in data["runs"]:
    last = r["rows"][-1]
    print(f'{r["control"]:10} decayed={r["decayed"]!s:5} end={r["t_end"]:6.2f} d  '
          f'alt={last[1]:7.2f} e={last[2]:.5f} i={last[3]:.3f} peri={last[5]:7.2f}')
print("wrote", OUT)
