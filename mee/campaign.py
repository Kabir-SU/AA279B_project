"""Overnight campaign: min-fuel / min-dose / Pareto for all 24 GPS-like slots.

    python -m mee.campaign                 # all planes, all stages (resumable)
    python -m mee.campaign --planes 3      # subset
    python -m mee.campaign --tops-extra 60 --tag tops+60   # T_ops sensitivity
    python -m mee.campaign --shield thin --tag thin        # thin-shell dose curve

Every solve is checkpointed to mee/results/<tag>/<name>.npz; re-running skips
finished solves. Log: mee/results/<tag>/campaign.log.
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from constants import DAY_TO_SEC
from astro import wrap_to_pi
from mee import averaged as av, nlp, constellation as C

ROOT = Path(__file__).parent / "results"
N_EPS = 6
OUT = ROOT / "base"
SHIELD = "5gcm2"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(OUT / "campaign.log", "a") as fh:
        fh.write(line + "\n")


def save(sol):
    np.savez(OUT / f"{sol['name']}.npz", **sol)


def load(name):
    path = OUT / f"{name}.npz"
    if not path.exists():
        return None
    d = dict(np.load(path, allow_pickle=True))
    return {k: (v.item() if v.ndim == 0 else v) for k, v in d.items()}


def describe(s):
    return (f"{s['name']:<22} ok={s['resid_norm'] < 1e-5!s:<5} |r|={s['resid_norm']:.1e} "
            f"nit={s.get('nit', 0):>3} w={s['w']/DAY_TO_SEC:7.2f}d dt={s['dt']/DAY_TO_SEC:6.2f}d "
            f"fuel={s['fuel']:7.2f}kg dose={s['dose']:7.1f}rad (transfer {s['dose_transfer']:6.1f}) "
            f"[{s.get('message', '')}]")


def cfg(use_eta=False):
    return av.Config(jd0=C.JD0, use_eta=use_eta, shield=SHIELD)


# --------------------------------------------------------------------------
def reference():
    s = load("ref")
    if s is not None:
        return s
    prob = nlp.Problem(y0=C.y_parking(), sc=C.SC, cfg=cfg(),
                       targets={"p": C.A_GPS, "f": 0.0, "g": 0.0, "inc": C.INC},
                       objective="time", w_fixed=0.0, name="ref")
    lam = np.zeros((6, 5)); lam[:, 0] = 1.0
    s = nlp.solve(prob, prob.pack(0.0, 70 * DAY_TO_SEC, lam, None), maxiter=300)
    save(s)
    log(describe(s))
    return s


def t_ops_of(ref, extra_days=0.0):
    rl, rg, _, _ = C.regression_rates()
    w_max = C.raan_offset(1) / (rl - rg)
    return np.ceil(1.25 * (ref["dt"] + w_max) / DAY_TO_SEC + extra_days) * DAY_TO_SEC


def ref_state_at(ref, t_ops):
    y = ref["y_arr"][None, :]
    return av.coast(y, np.array([t_ops - ref["dt"]]), cfg())[0]


def problem(targets, t_ops, name, objective="fuel", use_eta=False, dose_max=None, meta=None):
    return nlp.Problem(y0=C.y_parking(), sc=C.SC, cfg=cfg(use_eta), targets=targets,
                       objective=objective, t_end=t_ops, dose_max=dose_max, name=name,
                       meta=meta or {})


def run(prob, z0, maxiter=300):
    s = load(prob.name)
    if s is None:
        t0 = time.time()
        s = nlp.solve(prob, z0, maxiter=maxiter)
        s["wall_s"] = time.time() - t0
        save(s)
        log(describe(s) + f" {s['wall_s']:.0f}s")
    return s


# --------------------------------------------------------------------------
def initial_guess(prob, ref, w0):
    """Sequential 1-D fixes: dt for p, w for RAAN, then w nudge for ell."""
    lam = ref["lam_nodes"]
    tgt = prob.targets
    raan_t = np.arctan2(tgt["k"], tgt["h"])
    day = DAY_TO_SEC

    def Y(w, dt):
        return prob.propagate(prob.pack(w, dt, lam, None)[None, :])[0]

    w, dt = w0, ref["dt"]
    for _ in range(2):
        r = nlp.scan_root(lambda d: Y(w, d * day)[0] / tgt["p"] - 1.0,
                          dt / day - 3.0, dt / day + 3.0, n=7)
        dt = r * day if r is not None else dt
        r = nlp.scan_root(lambda x: wrap_to_pi(C.raan_of(Y(x * day, dt)) - raan_t),
                          max(w / day - 10.0, 0.0), w / day + 10.0, n=21)
        w = r * day if r is not None else w
    for _ in range(8):                                   # Newton on ell (85 rad/day)
        r0 = wrap_to_pi(Y(w, dt)[5] - tgt["ell"])
        dr = wrap_to_pi(Y(w + 10.0, dt)[5] - tgt["ell"]) - r0
        if abs(r0) < 1e-6 or dr == 0.0:
            break
        w = max(w - r0 * 10.0 / dr, 0.0)
    return prob.pack(w, dt, lam, None)


def polish(prob5, raw, tgt):
    """Phase-polished copy of a raw (ell-free) solution, cached under prob5's name."""
    name = prob5.name.replace("_raw", "")
    s = load(name)
    if s is None:
        t0 = time.time()
        s = nlp.phase_polish(replace(prob5, targets=tgt, name=name), raw["z"])
        s["wall_s"] = time.time() - t0
        s["raw_fuel"], s["raw_dose"] = raw["fuel"], raw["dose"]
        save(s)
        log(describe(s) + f" {s['wall_s']:.0f}s (polish)")
    return s


def solve_slot(j, k, ref, t_ops, ref_end, plane_raw=None, branch=0):
    """All solves for slot (j, k). For k>0 warm-start from the plane's k=0 raw sols.

    Optimisation stages (fuel, dose, eps-sweep) target p, f, g, h, k only; the
    wrapped mean-longitude constraint is restored afterwards by a phase polish
    (sub-hour departure shift + feasibility solve). Returns the raw solutions.
    """
    tgt = C.slot_targets(ref_end, j, k)
    tgt5 = {key: v for key, v in tgt.items() if key != "ell"}
    tag = f"p{j}k{k}" + (f"b{branch}" if branch else "")
    meta = {"plane": j, "slot": k, "branch": branch, "t_ops": t_ops}
    dw = C.phase_offset_wait(k)
    raw = {}

    feas = problem(tgt, t_ops, f"{tag}_feas", meta=meta)
    if plane_raw is None:
        z0 = initial_guess(feas, ref, C.wait_guess(j, branch))
    else:
        b = plane_raw["feas"]
        z0 = feas.pack(b["w"] + dw, b["dt"], b["lam_nodes"], None)
    s_feas = run(feas, z0)

    p5, z_fuel = nlp.with_eta(replace(feas, targets=tgt5), s_feas["z"],
                              objective="fuel", name=f"{tag}_fuel_raw")

    def z_warm(key, prob, default):
        if plane_raw is None or key not in plane_raw:
            return default
        b = plane_raw[key]
        return prob.pack(b["w"] + dw, b["dt"], b["lam_nodes"], b["eta_nodes"])

    raw["feas"] = s_feas
    raw["fuel"] = run(p5, z_warm("fuel", p5, z_fuel))
    polish(p5, raw["fuel"], tgt)

    p_dose = replace(p5, objective="dose", name=f"{tag}_dose_raw")
    raw["dose"] = run(p_dose, z_warm("dose", p_dose, raw["fuel"]["z"]))
    polish(p_dose, raw["dose"], tgt)

    d_lo, d_hi = raw["dose"]["dose"], raw["fuel"]["dose"]
    if d_hi - d_lo > 0.5:
        z = raw["dose"]["z"]
        for i, frac in enumerate(np.linspace(0.0, 1.0, N_EPS + 2)[1:-1]):
            key = f"eps{i}"
            p_eps = replace(p5, dose_max=d_lo + frac * (d_hi - d_lo), name=f"{tag}_{key}_raw")
            raw[key] = run(p_eps, z_warm(key, p_eps, z))
            polish(p_eps, raw[key], tgt)
            z = raw[key]["z"]
    return raw


def solve_plane(args):
    j, ref, t_ops, ref_end, do_slots = args
    sols = {}
    try:
        sols[0] = solve_slot(j, 0, ref, t_ops, ref_end)
        # alternate branch: one extra full RAAN cycle of waiting, if it fits
        if C.wait_guess(j, 1) + 1.05 * ref["dt"] < t_ops:
            solve_slot(j, 0, ref, t_ops, ref_end, branch=1)
        if do_slots:
            for k in (1, 2, 3):
                sols[k] = solve_slot(j, k, ref, t_ops, ref_end, plane_raw=sols[0])
    except Exception as exc:                       # keep other planes running
        import traceback
        log(f"plane {j} FAILED: {exc!r}\n{traceback.format_exc()}")
    return j


def main():
    global OUT, SHIELD
    ap = argparse.ArgumentParser()
    ap.add_argument("--planes", type=int, nargs="*", default=list(range(C.P_PLANES)))
    ap.add_argument("--no-slots", action="store_true", help="skip k=1..3")
    ap.add_argument("--tops-extra", type=float, default=0.0, help="extra days on T_ops")
    ap.add_argument("--shield", default="5gcm2")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT = ROOT / a.tag
    SHIELD = a.shield
    OUT.mkdir(parents=True, exist_ok=True)
    _init(a.tag, a.shield)

    ref = reference()
    t_ops = t_ops_of(ref, a.tops_extra)
    ref_end = ref_state_at(ref, t_ops)
    log(f"reference: dt={ref['dt']/DAY_TO_SEC:.2f} d fuel={ref['fuel']:.2f} kg "
        f"dose={ref['dose']:.1f} rad; T_ops={t_ops/DAY_TO_SEC:.0f} d; shield={SHIELD}")
    jobs = [(j, ref, t_ops, ref_end, not a.no_slots) for j in a.planes]
    with Pool(min(a.workers, len(jobs)), initializer=_init, initargs=(a.tag, a.shield)) as pool:
        for j in pool.imap_unordered(solve_plane, jobs):
            log(f"plane {j} done")
    log("campaign finished")


def _init(tag, shield):
    global OUT, SHIELD
    OUT = ROOT / tag
    SHIELD = shield


if __name__ == "__main__":
    main()
