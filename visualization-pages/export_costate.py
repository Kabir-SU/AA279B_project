"""Export the Kluever Case A costate solution for costate.py.

Slow: one averaged NLP plus an ECI validation pass, a few minutes. Cached in
data/costate.json and committed, so the page rebuilds in seconds. Re-run when
avg.py, optimize.py or the Case A inputs change.

    PYTHONPATH=. python3 visualization-pages/export_costate.py
"""
import json
import pathlib
import time

import numpy as np
import scenarios.leo_to_geo_case_a as A
from avg import _steering_complete, _steering_qc
from constants import DAY_TO_SEC, G0, MU_EARTH, R_EARTH
from optimize import make_lambda_fn, optimize_transfer

OUT = str(pathlib.Path(__file__).parent / "data" / "costate.json")
N = 400
# Where along the transfer to take a one-revolution snapshot of the steering
# angles. Early is nearly all pitch, late is nearly all yaw; the middle is
# where the law is genuinely trading the two.
SNAPSHOTS = (0.02, 0.25, 0.55, 0.85, 0.99)
N_THETA = 180


def angles(theta, a, e, inc, omega, la, le, li, mass, power, eta):
    """Pitch and yaw [deg] of the optimal law at one point on one revolution.

    Both forms are evaluated so the page can show what the complete law adds
    over the quasi-circular one actually flown. alpha is measured from
    along-track toward the in-plane normal, beta out of plane toward h.
    """
    r = a * (1.0 - e * e) / (1.0 + e * np.cos(theta))
    v = np.sqrt(MU_EARTH * (2.0 / r - 1.0 / a))
    h = np.sqrt(MU_EARTH * a * (1.0 - e * e))
    sa_q, ca_q, sb_q, cb_q = _steering_qc(theta, a * la, le, li, omega)
    sa_c, ca_c, sb_c, cb_c = _steering_complete(
        theta, a, e, r, v, h, la, le, li, omega)
    return (float(np.rad2deg(np.arctan2(sa_q, ca_q))),
            float(np.rad2deg(np.arctan2(sb_q, cb_q))),
            float(np.rad2deg(np.arctan2(sa_c, ca_c))),
            float(np.rad2deg(np.arctan2(sb_c, cb_c))))


t_start = time.time()
power, eta, isp = A.THRUST_PARAMS
print(f"solving Case A ({A.INITIAL[0] - R_EARTH:.0f} km, "
      f"{np.rad2deg(A.INITIAL[2]):.1f} deg -> GEO), eclipse={A.ECLIPSE}")
result = optimize_transfer(
    A.INITIAL, A.TARGET, A.MASS_0, A.THRUST_PARAMS,
    n_nodes=5, objective="time",
    t_f_bounds=(30 * DAY_TO_SEC, 300 * DAY_TO_SEC),
    t_f_guess=150 * DAY_TO_SEC,
    eclipse=A.ECLIPSE, departure_date=A.DEPARTURE_DATE_JD,
    steering="quasi_circular", verbose=True, maxiter=800,
)
print(f"  success={result.success} t_f={result.t_f / DAY_TO_SEC:.3f} d "
      f"({time.time() - t_start:.0f} s)")

# This exporter, and the page it feeds, are pinned to the three-costate
# classical formulation: it reads (a, e, i, Omega, omega, m) by position and
# calls avg's two steering forms by name. A modified-equinoctial rewrite
# changes both. Fail here with a readable message rather than further down
# with an unpacking error or, worse, a plausible-looking wrong figure.
if result.lambda_nodes.shape[1] != 3 or result.elements.shape[1] != 6:
    raise SystemExit(
        f"export_costate expects 3 costates and 6 element columns, got "
        f"{result.lambda_nodes.shape[1]} and {result.elements.shape[1]}. "
        f"The formulation changed; costate.py and this exporter both need "
        f"porting (see visualization-pages/README.md).")

lam_fn = make_lambda_fn(result.lambda_nodes, A.INITIAL[0], A.TARGET[0])
idx = np.linspace(0, len(result.times) - 1, min(N, len(result.times))).astype(int)
rows = []
for k in idx:
    t = float(result.times[k])
    a, e, inc, raan, argp, m = (float(x) for x in result.elements[k])
    la, le, li = lam_fn(t, a)
    rows.append([
        round(t / DAY_TO_SEC, 4), round(a, 2), round(e, 6),
        round(float(np.rad2deg(inc)), 4), round(m, 3),
        round(a * la, 6), round(le, 6), round(li, 6),
        round(float(np.rad2deg(raan)) % 360.0, 3),
        round(float(np.rad2deg(argp)) % 360.0, 3),
    ])

# One-revolution angle sweeps at a few points along the transfer.
snaps = []
for frac in SNAPSHOTS:
    k = int(frac * (len(result.times) - 1))
    t = float(result.times[k])
    a, e, inc, _raan, argp, m = (float(x) for x in result.elements[k])
    la, le, li = lam_fn(t, a)
    pts = []
    for theta in np.linspace(-np.pi, np.pi, N_THETA):
        aq, bq, ac, bc = angles(theta, a, e, inc, argp, la, le, li, m, power, eta)
        pts.append([round(float(np.rad2deg(theta)), 2),
                    round(aq, 3), round(bq, 3), round(ac, 3), round(bc, 3)])
    snaps.append({
        "t_d": round(t / DAY_TO_SEC, 2), "frac": frac,
        "a_km": round(a, 1), "e": round(e, 5),
        "inc_deg": round(float(np.rad2deg(inc)), 3),
        "alt_km": round(a - R_EARTH, 1),
        "lam": [round(a * la, 5), round(le, 5), round(li, 5)],
        "cols": ["theta_deg", "alpha_qc", "beta_qc", "alpha_full", "beta_full"],
        "pts": pts,
    })

mass_f = float(result.elements[-1, 5])
data = {
    "cols": ["t_d", "a_km", "e", "inc_deg", "m_kg",
             "a_lam_a", "lam_e", "lam_i", "raan_deg", "argp_deg"],
    "case": {
        "alt_0": round(A.INITIAL[0] - R_EARTH, 1),
        "inc_0": round(float(np.rad2deg(A.INITIAL[2])), 2),
        "a_f": A.TARGET[0], "mass_0": A.MASS_0,
        "power_kw": power / 1e3, "eta": eta, "isp": isp,
        "eclipse": A.ECLIPSE, "n_nodes": int(result.lambda_nodes.shape[0]),
        "steering": result.steering,
    },
    "solution": {
        "success": bool(result.success), "message": str(result.message),
        "t_f_d": round(result.t_f / DAY_TO_SEC, 3),
        "m_f": round(mass_f, 2), "mass_ratio": round(mass_f / A.MASS_0, 4),
        "dv_kms": round(G0 * isp * np.log(A.MASS_0 / max(mass_f, 1.0)) * 1e-3, 4),
        # Paper Table 5.1, for the page to compare against.
        "paper": {"t_f_d": 199.0, "dv_kms": 5.675, "mass_ratio": 0.8392},
    },
    "nodes": [[round(float(x), 5) for x in row] for row in result.lambda_nodes],
    "rows": rows,
    "snapshots": snaps,
}
with open(OUT, "w") as f:
    json.dump(data, f, separators=(",", ":"))
s = data["solution"]
print(f'  t_f={s["t_f_d"]:.2f} d (paper 199.0)  dv={s["dv_kms"]:.4f} km/s '
      f'(paper 5.675)  m_f/m_0={s["mass_ratio"]:.4f} (paper 0.8392)')
print(f"  {len(rows)} samples, {len(snaps)} one-rev snapshots")
print("wrote", OUT, f"({time.time() - t_start:.0f} s total)")
