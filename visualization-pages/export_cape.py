"""Export Cape SSO trajectories (open-loop vs ruggiero) for cape_transfer.py.

Slow: two full propagations, about six minutes. The result is cached in
data/cape.json and committed, so the pages rebuild in seconds. Re-run this
only when the steering laws or the scenario change.

    PYTHONPATH=. python3 visualization-pages/export_cape.py
"""
import json, pathlib
import numpy as np
from astro import cart_to_coe, wrap_to_pi
from constants import DAY_TO_SEC, MU_EARTH, R_EARTH
import scenarios._sso as S

OUT = str(pathlib.Path(__file__).parent / "data" / "cape.json")
N = 500

def fly(control):
    sat, profile, dv, duration = S.build(S.CAPE_CANAVERAL, eclipses=True, control=control)
    horizon = 1.7 * duration if control == "ruggiero" else duration
    from sim import Simulator
    t, st = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11).propagate(
        (0, horizon), t_eval=np.linspace(0, horizon, S.CAPE_CANAVERAL.nsteps),
        max_step=120, min_altitude=S.DECAY_ALT)
    idx = np.linspace(0, len(t) - 1, min(N, len(t))).astype(int)
    rows = []
    for k in idx:
        a, e, i, Om, _, _ = cart_to_coe(st[0, :3, k], st[0, 3:6, k], MU_EARTH)
        rows.append([round(t[k] / DAY_TO_SEC, 3), round(a - R_EARTH, 2), round(float(e), 6),
                     round(float(np.rad2deg(i)), 4),
                     round(float(np.rad2deg(wrap_to_pi(Om - (np.pi/2 + S.SUN_RATE*t[k])))), 3),
                     round(a * (1 - e) - R_EARTH, 2), round(S.MASS_0 - st[0, 6, k], 2)])
    return {"control": control, "decayed": bool(t[-1] < horizon - 1),
            "t_end": round(t[-1] / DAY_TO_SEC, 2), "rows": rows}

data = {"cols": ["t_d", "alt_km", "e", "inc_deg", "raan_err_deg", "perigee_km", "fuel_kg"],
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
