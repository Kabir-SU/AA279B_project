"""Campaigns: min-fuel / min-dose / Pareto for the 24 GPS-like slots, or for
the 10 SBAS GEO slots (mee/geo.py) from GTO or LEO.

    python -m mee.campaign                 # GPS: all planes, all stages (resumable)
    python -m mee.campaign --scenario geo --injection gto --tag geo_gto --workers 10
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
from mee import averaged as av, nlp, constellation as C, geo

ROOT = Path(__file__).parent / "results"
N_EPS = 6
OUT = ROOT / "base"
SHIELD = "5gcm2"
SC = C.SC
Y0 = C.y_parking()                  # injection state at t = 0 (GPS: shared parking orbit)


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
    ddd = s.get("ddd", np.nan)
    return (f"{s['name']:<22} ok={s['resid_norm'] < 1e-5!s:<5} |r|={s['resid_norm']:.1e} "
            f"nit={s.get('nit', 0):>3} w={s['w']/DAY_TO_SEC:7.2f}d dt={s['dt']/DAY_TO_SEC:6.2f}d "
            f"fuel={s['fuel']:7.2f}kg dose={s['dose']:7.1f}rad (transfer {s['dose_transfer']:6.1f}) "
            + (f"Dd={ddd:.3e} " if np.isfinite(ddd) else "") + f"[{s.get('message', '')}]")


def cfg(use_eta=False):
    return av.Config(jd0=C.JD0, use_eta=use_eta, shield=SHIELD)


# --------------------------------------------------------------------------
def reference():
    s = load("ref")
    if s is not None:
        return s
    prob = nlp.Problem(y0=C.y_parking(), sc=SC, cfg=cfg(),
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
    return nlp.Problem(y0=Y0, sc=SC, cfg=cfg(use_eta), targets=targets,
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
    lam = np.zeros_like(ref["lam_nodes"])
    lam[:, 0] = 1.0                                       # clean tangential spiral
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


EPS_STEP = 0.06        # fraction of the min-fuel dose per epsilon step
EPS_MAX_STEPS = 8
GEO_EPS_MAX_STEPS = 16  # GEO fronts were still descending after 8 steps of 6 %


def ok(s):
    return (s is not None and s["resid_norm"] < 1e-5
            and float(s.get("perigee_viol", 0.0)) <= 2.0 * nlp.RP_VIOL_MAX)


def promote(s, name):
    """Save a copy of a solution under a canonical name (eps{i}, dose)."""
    c = dict(s)
    c["name"] = name
    save(c)
    return c


def solve_slot(j, k, ref, t_ops, ref_end, plane_raw=None, branch=0):
    """All solves for slot (j, k).

    feas : full-thrust (no coasting) solution meeting all six targets.
    fuel : min propellant with effectivity coasting.
    eps* : min propellant s.t. dose <= eps, eps stepped DOWN from the min-fuel
           dose (k = 0) or taken from the plane's k = 0 levels (k > 0).
    dose : the lowest-dose epsilon point reached (min-dose endpoint).
    Optimisation stages target p, f, g, h, k only; the wrapped mean-longitude
    constraint is restored by a phase polish (sub-hour departure shift +
    feasibility solve). For k > 0 every stage warm-starts from k = 0 with the
    in-plane departure offset. Returns a dict of polished solutions.
    """
    tgt = C.slot_targets(ref_end, j, k)
    tgt5 = {key: v for key, v in tgt.items() if key != "ell"}
    tag = f"p{j}k{k}" + (f"b{branch}" if branch else "")
    meta = {"plane": j, "slot": k, "branch": branch, "t_ops": t_ops}
    dw = C.phase_offset_wait(k)
    out = {}

    def shifted(prob, s):
        return prob.pack(s["w"] + dw, s["dt"], s["lam_nodes"], s["eta_nodes"])

    feas = problem(tgt, t_ops, f"{tag}_feas", meta=meta)
    if plane_raw is None:
        z0 = initial_guess(feas, ref, C.wait_guess(j, branch))
    else:
        z0 = shifted(feas, plane_raw["feas"])
    out["feas"] = run(feas, z0, maxiter=500)

    p5, z_fuel = nlp.with_eta(replace(feas, targets=tgt5), out["feas"]["z"],
                              objective="fuel", name=f"{tag}_fuel_raw")
    if plane_raw is not None:
        z_fuel = shifted(p5, plane_raw["fuel"])
    raw = run(p5, z_fuel)
    out["fuel"] = polish(p5, raw, tgt)
    out.update(pareto_chain(p5, raw, out["fuel"], tgt, tag,
                            base=plane_raw, shift=None if plane_raw is None else shifted))
    return out


METRIC = {"dose": ("dose_max", lambda eps: eps + 1.0, "rad"),       # TID [rad], +1 rad slack
          "ddd": ("ddd_max", lambda eps: 1.01 * eps, "MeV/g")}     # D_d [MeV/g], +1 % slack


def pareto_chain(p5, raw_fuel, fuel, tgt, tag, base=None, shift=None, max_steps=EPS_MAX_STEPS,
                 metric="dose"):
    """Epsilon-constraint front from a min-fuel solution: min propellant s.t.
    metric <= eps (metric "dose" = TID y[7], "ddd" = D_d y[8]). eps is stepped
    DOWN from the min-fuel value by EPS_STEP (halved on failure, up to 3
    attempts per level), or, when base (a dict of a sibling slot's eps
    solutions) is given, taken from those levels and warm-started with
    shift(prob, base_solution). Returns {eps0.., dose} (polished; "dose" is the
    lowest-metric point)."""
    out = {}
    field, slack, unit = METRIC[metric]

    def attempt(i, a, eps, z0, maxiter=150):
        p = replace(p5, **{field: eps}, name=f"{tag}_eps{i}t{a}_raw")
        r = run(p, z0, maxiter=maxiter)
        s = polish(p, r, tgt)
        good = ok(s) and s[metric] <= slack(eps)
        return r, s, good

    if base is None:
        z_prev, d_prev = raw_fuel["z"], fuel[metric]
        step = EPS_STEP * d_prev
        i, a = 0, 0
        while i < max_steps:
            r, s, good = attempt(i, a, d_prev - step, z_prev)
            if good:
                out[f"eps{i}"] = promote(s, f"{tag}_eps{i}")
                z_prev, d_prev = r["z"], s[metric]
                i, a = i + 1, 0
            else:
                a += 1
                step *= 0.5
                if a > 2:
                    break
    else:
        for i in range(max_steps):
            b = base.get(f"eps{i}")
            if b is None:
                break
            r, s, good = attempt(i, 0, float(b[field]), shift(p5, b))
            if good:
                out[f"eps{i}"] = promote(s, f"{tag}_eps{i}")
    best = min(out.values(), key=lambda s: s[metric], default=fuel)
    out["dose"] = promote(best, f"{tag}_dose")
    log(f"{tag}: fuel {fuel['fuel']:.1f} kg / {fuel[metric]:.4g} {unit} -> "
        f"min-{metric} {best['fuel']:.1f} kg / {best[metric]:.4g} {unit} ({len(out) - 1} eps points)")
    return out


def solve_plane(args):
    j, ref, t_ops, ref_end, do_slots = args
    sols = {}
    try:
        sols[0] = solve_slot(j, 0, ref, t_ops, ref_end)
        if do_slots:
            for k in (1, 2, 3):
                sols[k] = solve_slot(j, k, ref, t_ops, ref_end, plane_raw=sols[0])
        # alternate branch: one extra full RAAN cycle of waiting, if it fits
        if C.wait_guess(j, 1) + 1.05 * ref["dt"] < t_ops:
            solve_slot(j, 0, ref, t_ops, ref_end, branch=1)
    except Exception as exc:                       # keep other planes running
        import traceback
        log(f"plane {j} FAILED: {exc!r}\n{traceback.format_exc()}")
    return j


def fix_feas(ref, t_ops, ref_end):
    """Feasibility-only re-solve of any full-thrust solution left above tolerance."""
    for f in sorted(OUT.glob("p*_feas.npz")):
        s = load(f.stem)
        if ok(s):
            continue
        tgt = C.slot_targets(ref_end, int(s["plane"]), int(s["slot"]))
        prob = replace(problem(tgt, t_ops, f.stem, meta={k: s[k] for k in ("plane", "slot", "branch", "t_ops")}),
                       objective="none")
        new = nlp.solve(prob, s["z"], maxiter=300)
        if new["resid_norm"] < s["resid_norm"]:
            new["objective"] = "fuel"
            save(new)
        log(f"fix-feas {describe(new)}")


# --------------------------------------------------------------------------
# GEO SBAS scenario
def geo_seed_lam(y0, c=0.5):
    """Costate seed for large e and i changes: raise p, and push (f, g) and
    (h, k) toward zero (the tangential-only seed cannot remove 27 deg / e 0.73)."""
    lam = np.zeros(5)
    lam[0] = 1.0
    e, t = np.hypot(y0[1], y0[2]), np.hypot(y0[3], y0[4])
    if e > 1e-6:
        lam[1:3] = -c * y0[1:3] / e
    if t > 1e-6:
        lam[3:5] = -c * y0[3:5] / t
    return np.repeat(lam[None, :], 6, 0)


def geo_dt_guess(y0):
    """Edelbaum-like duration [s] for the circularize + raise + plane change."""
    from constants import MU_EARTH
    a0 = y0[0] / (1 - y0[1] ** 2 - y0[2] ** 2)
    v1, v2 = np.sqrt(MU_EARTH / a0), np.sqrt(MU_EARTH / geo.A_GEO)
    di = 2 * np.arctan(np.hypot(y0[3], y0[4]))
    dv = np.sqrt(v1 * v1 + v2 * v2 - 2 * v1 * v2 * np.cos(0.5 * np.pi * di))
    return 1.05 * dv * 1e3 * y0[6] / SC.thrust_N


def geo_reference():
    """Constant-max-thrust (no coasting) min-time transfer to a circular
    equatorial orbit at A_GEO; sets T_ops and seeds every satellite."""
    s = load("ref")
    if s is not None:
        return s
    tg = {"p": geo.A_GEO, "f": 0.0, "g": 0.0, "h": 0.0, "k": 0.0}
    prob = nlp.Problem(y0=Y0, sc=SC, cfg=cfg(), targets=tg, objective="time", w_fixed=0.0, name="ref")
    best = None
    for c in (0.5, 0.3, 0.8):
        s = nlp.solve(prob, prob.pack(0.0, geo_dt_guess(Y0), geo_seed_lam(Y0, c), None), maxiter=400)
        log(describe(s) + f" (seed c={c})")
        if best is None or s["resid_norm"] < best["resid_norm"]:
            best = s
        if ok(s):
            break
    save(best)
    return best


def geo_feas_guess(prob, ref):
    """Reference costates and duration; departure delay w from a wrapped root
    of the longitude residual over one synodic period of the injection orbit."""
    from constants import MU_EARTH, OMEGA_EARTH
    lam, dt = ref["lam_nodes"], ref["dt"]
    a0 = Y0[0] / (1 - Y0[1] ** 2 - Y0[2] ** 2)
    P_syn = 2 * np.pi / (np.sqrt(MU_EARTH / a0 ** 3) - OMEGA_EARTH)
    ell_t = prob.targets["ell"]

    def res(w):
        return wrap_to_pi(prob.propagate(prob.pack(w, dt, lam, None)[None, :])[0, 5] - ell_t)
    w = nlp.scan_root(res, 0.0, 1.2 * P_syn, n=40)
    return prob.pack(0.0 if w is None else w, dt, lam, None)


def solve_geo_sat(args):
    i, ref, t_ops = args
    name, system, host, lon = geo.SATS[i]
    tgt = geo.targets(lon, t_ops)
    tgt5 = {key: v for key, v in tgt.items() if key != "ell"}
    meta = {"sat": i, "lon": lon, "t_ops": t_ops}
    try:
        feas = problem(tgt, t_ops, f"{name}_feas", meta=meta)
        f = run(feas, geo_feas_guess(feas, ref), maxiter=500)
        p5, z_fuel = nlp.with_eta(replace(feas, targets=tgt5), f["z"], objective="fuel",
                                  name=f"{name}_fuel_raw")
        raw = run(p5, z_fuel)
        fuel = polish(p5, raw, tgt)
        pareto_chain(p5, raw, fuel, tgt, name, max_steps=GEO_EPS_MAX_STEPS)
    except Exception as exc:                       # keep other satellites running
        import traceback
        log(f"{name} FAILED: {exc!r}\n{traceback.format_exc()}")
    return name


def run_geo(a):
    ref = geo_reference()
    t_ops = np.ceil(a.tops_k * ref["dt"] / DAY_TO_SEC) * DAY_TO_SEC
    log(f"GEO reference ({a.injection}): dt={ref['dt']/DAY_TO_SEC:.2f} d fuel={ref['fuel']:.2f} kg "
        f"dose={ref['dose']:.1f} rad |r|={ref['resid_norm']:.1e}; T_ops={t_ops/DAY_TO_SEC:.0f} d "
        f"(k={a.tops_k}); CdA={SC.cd_area:.1f} m^2")
    idx = [i for i, s in enumerate(geo.SATS) if not a.sats or s[0] in a.sats]
    if a.fix_feas:
        for i in idx:
            name, _, _, lon = geo.SATS[i]
            s = load(f"{name}_feas")
            if s is None or ok(s):
                continue
            prob = replace(problem(geo.targets(lon, t_ops), t_ops, f"{name}_feas",
                                   meta={"sat": i, "lon": lon, "t_ops": t_ops}), objective="none")
            new = nlp.solve(prob, s["z"], maxiter=300)
            if new["resid_norm"] < s["resid_norm"]:
                new["objective"] = "fuel"
                save(new)
            log(f"fix-feas {describe(new)}")
        return
    jobs = [(i, ref, t_ops) for i in idx]
    with Pool(min(a.workers, len(jobs)), initializer=_init,
              initargs=(a.tag, a.shield, a.cd_area, not a.numpy_fd, a.injection)) as pool:
        for name in pool.imap_unordered(solve_geo_sat, jobs):
            log(f"{name} done")
    log("campaign finished")


# --------------------------------------------------------------------------
# GEO, three objectives: propellant, TID (Badavi 5 g/cm^2), D_d (arrays)
GRID_FRACS = (0.2, 0.4, 0.6, 0.8)      # eps levels between each metric's min and its min-fuel value


def _geo3d_base(name, ref, t_ops):
    """Phase A: full-thrust feasibility + min-fuel (polished), 9-state."""
    lon = next(sat[3] for sat in geo.SATS if sat[0] == name)
    tgt = geo.targets(lon, t_ops)
    tgt5 = {key: v for key, v in tgt.items() if key != "ell"}
    feas = problem(tgt, t_ops, f"{name}_feas", meta={"lon": lon, "t_ops": t_ops})
    f = run(feas, geo_feas_guess(feas, ref), maxiter=500)
    p5, z_fuel = nlp.with_eta(replace(feas, targets=tgt5), f["z"], objective="fuel", name=f"{name}_fuel_raw")
    raw = run(p5, z_fuel)
    return p5, raw, polish(p5, raw, tgt), tgt


def geo3d_base(args):
    name, ref, t_ops = args
    try:
        _geo3d_base(name, ref, t_ops)
    except Exception as exc:
        import traceback
        log(f"{name} base FAILED: {exc!r}\n{traceback.format_exc()}")
    return name


def geo3d_chain(args):
    """Phase B: min-TID or min-D_d epsilon chain for one satellite."""
    name, metric, ref, t_ops = args
    try:
        p5, raw, fuel, tgt = _geo3d_base(name, ref, t_ops)
        pareto_chain(p5, raw, fuel, tgt, f"{name}_{'T' if metric == 'dose' else 'D'}",
                     max_steps=GEO_EPS_MAX_STEPS, metric=metric)
    except Exception as exc:
        import traceback
        log(f"{name} {metric} FAILED: {exc!r}\n{traceback.format_exc()}")
    return name, metric


def _chain(name, letter):
    pts = [load(f"{name}_fuel")] + [load(f"{name}_{letter}_eps{i}") for i in range(GEO_EPS_MAX_STEPS)]
    return [s for s in pts if s is not None and ok(s)]


def geo3d_grid_point(args):
    """Phase C: min fuel s.t. TID <= eT and D_d <= eD, warm-started from the
    chain solution closest to satisfying both caps."""
    name, i, j, eT, eD, ref, t_ops = args
    try:
        p5, raw, fuel, tgt = _geo3d_base(name, ref, t_ops)
        cands = _chain(name, "T") + _chain(name, "D")
        viol = lambda s: max(0.0, s["dose"] / eT - 1.0) + max(0.0, s["ddd"] / eD - 1.0)
        start = min(cands, key=lambda s: (round(viol(s), 3), s["fuel"]))
        p = replace(p5, dose_max=eT, ddd_max=eD, name=f"{name}_G{i}{j}_raw")
        r = run(p, p5.pack(start["w"], start["dt"], start["lam_nodes"], start["eta_nodes"]), maxiter=150)
        sol = polish(p, r, tgt)
        good = ok(sol) and sol["dose"] <= eT + 1.0 and sol["ddd"] <= 1.01 * eD
        log(f"{name} grid ({i},{j}) eT={eT:.1f} rad eD={eD:.3e}: {'ok' if good else 'REJECTED'} "
            f"fuel {sol['fuel']:.2f} kg TID {sol['dose']:.1f} D_d {sol['ddd']:.3e} (start {start['name']})")
    except Exception as exc:
        import traceback
        log(f"{name} grid ({i},{j}) FAILED: {exc!r}\n{traceback.format_exc()}")
    return name, i, j


def run_geo3d(a):
    """Three-objective GEO deployment for a subset of SBAS GEOs (default the 3 WAAS)."""
    ref = geo_reference()
    t_ops = np.ceil(a.tops_k * ref["dt"] / DAY_TO_SEC) * DAY_TO_SEC
    log(f"GEO-3D reference ({a.injection}, 9-state): dt={ref['dt']/DAY_TO_SEC:.2f} d fuel={ref['fuel']:.2f} kg "
        f"TID={ref['dose']:.1f} rad D_d={ref.get('ddd', np.nan):.3e} MeV/g; T_ops={t_ops/DAY_TO_SEC:.0f} d")
    names = a.sats or [s[0] for s in geo.SATS if s[1] == "WAAS"]
    init = (a.tag, a.shield, a.cd_area, not a.numpy_fd, a.injection, True)
    with Pool(min(a.workers, len(names)), initializer=_init, initargs=init) as pool:   # phase A
        for name in pool.imap_unordered(geo3d_base, [(n, ref, t_ops) for n in names]):
            log(f"{name} min-fuel done")
    with Pool(min(a.workers, 2 * len(names)), initializer=_init, initargs=init) as pool:   # phase B
        for name, metric in pool.imap_unordered(geo3d_chain, [(n, m, ref, t_ops) for n in names
                                                              for m in ("dose", "ddd")]):
            log(f"{name} {metric} chain done")
    jobs = []
    for n in names:
        T, D = _chain(n, "T"), _chain(n, "D")
        t_lo, t_hi = min(s["dose"] for s in T), max(s["dose"] for s in T + D)
        d_lo, d_hi = min(s["ddd"] for s in D), max(s["ddd"] for s in T + D)
        for i, fi in enumerate(GRID_FRACS):
            for j, fj in enumerate(GRID_FRACS):
                jobs.append((n, i, j, t_lo + fi * (t_hi - t_lo), d_lo + fj * (d_hi - d_lo), ref, t_ops))
    with Pool(min(a.workers, len(jobs)), initializer=_init, initargs=init) as pool:   # phase C
        for _ in pool.imap_unordered(geo3d_grid_point, jobs):
            pass
    log("campaign finished")


def main():
    global OUT, SHIELD
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=("gps", "geo", "geo3d"), default="gps")
    ap.add_argument("--injection", choices=tuple(geo.INJECTIONS), default="gto", help="geo only")
    ap.add_argument("--tops-k", type=float, default=1.5, help="geo only: T_ops = k * t_ref")
    ap.add_argument("--sats", nargs="*", default=None, help="geo only: subset by name")
    ap.add_argument("--planes", type=int, nargs="*", default=list(range(C.P_PLANES)))
    ap.add_argument("--no-slots", action="store_true", help="skip k=1..3")
    ap.add_argument("--tops-extra", type=float, default=0.0, help="extra days on T_ops")
    ap.add_argument("--shield", default="5gcm2")
    ap.add_argument("--cd-area", type=float, default=C.CD * C.AREA, help="Cd*A [m^2]; 0 = no drag")
    ap.add_argument("--numpy-fd", action="store_true", help="finite-difference Jacobians, no JAX")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fix-feas", action="store_true", help="only re-solve unconverged feas")
    a = ap.parse_args()
    OUT = ROOT / a.tag
    SHIELD = a.shield
    OUT.mkdir(parents=True, exist_ok=True)
    _init(a.tag, a.shield, a.cd_area, not a.numpy_fd,
          a.injection if a.scenario in ("geo", "geo3d") else None, a.scenario == "geo3d")
    if a.scenario == "geo":
        run_geo(a)
        return
    if a.scenario == "geo3d":
        run_geo3d(a)
        return

    ref = reference()
    t_ops = t_ops_of(ref, a.tops_extra)
    ref_end = ref_state_at(ref, t_ops)
    log(f"reference: dt={ref['dt']/DAY_TO_SEC:.2f} d fuel={ref['fuel']:.2f} kg "
        f"dose={ref['dose']:.1f} rad; T_ops={t_ops/DAY_TO_SEC:.0f} d; shield={SHIELD}; CdA={SC.cd_area:.1f} m^2")
    if a.fix_feas:
        fix_feas(ref, t_ops, ref_end)
        return
    jobs = [(j, ref, t_ops, ref_end, not a.no_slots) for j in a.planes]
    with Pool(min(a.workers, len(jobs)), initializer=_init, initargs=(a.tag, a.shield, a.cd_area, not a.numpy_fd)) as pool:
        for j in pool.imap_unordered(solve_plane, jobs):
            log(f"plane {j} done")
    log("campaign finished")


def _init(tag, shield, cd_area, use_jax=True, injection=None, ddd=False):
    global OUT, SHIELD, SC, Y0
    nlp.USE_JAX = use_jax
    Y0 = C.y_parking() if injection is None else geo.y_injection(injection)
    if ddd:                                       # 9-state: y[8] = D_d [MeV/g]
        Y0 = np.append(Y0, 0.0)
    OUT = ROOT / tag
    SHIELD = shield
    SC = replace(C.SC, cd_area=cd_area)


if __name__ == "__main__":
    main()
