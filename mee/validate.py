"""Feed averaged-optimizer solutions back through the full ECI Simulator.

The costate time history lambda(t) is applied as open-loop steering on the
osculating MEE (Shannon Sec. 4 validation): u = A^T lambda / |A^T lambda|,
with the effectivity gate evaluated on the current osculating orbit and
thrust zeroed in Earth's cylindrical shadow (sun.in_earth_shadow).
"""

import numpy as np

from constants import MU_EARTH, R_EARTH, DAY_TO_SEC
from sun import sun_direction_eci, in_earth_shadow
from sim import Satellite, Simulator
from mee import mee, averaged as av, environment as env

_LG = 2.0 * np.pi * np.arange(120) / 120


def _primer(x, lam, L):
    G = mee.gve(*x, L)[..., :5, :]
    lc = np.array(lam, dtype=float)
    lc[0] /= R_EARTH
    return np.einsum("i,...ij->...j", lc, G)


def steering_thrust_fn(lam_of_t, mass_of_t, sc, eclipse, jd0,
                       eta_of_t=None, t_window=(0.0, np.inf), shadow="cylinder"):
    """thrust_fn(t, state) for one or more sats.

    lam_of_t, mass_of_t, eta_of_t, t_window may each be a single callable /
    tuple (shared) or a list with one entry per satellite.
    """
    def per(obj, i):
        return obj[i] if isinstance(obj, list) else obj

    def thrust_fn(t, state):
        N = state.shape[0]
        acc = np.zeros((N, 3))
        sun_hat = sun_direction_eci(jd0 + t / DAY_TO_SEC) if eclipse else None
        for i in range(N):
            t0, t1 = per(t_window, i)
            if not (t0 <= t <= t1):
                continue
            r, v = state[i, :3], state[i, 3:]
            illum = 1.0
            if sun_hat is not None:
                if shadow == "cylinder":
                    illum = 0.0 if in_earth_shadow(r, sun_hat) else 1.0
                else:
                    illum = float(env.illumination(r, env.AU_KM * sun_hat))
                if illum < 1e-6:
                    continue
            x = mee.rv_to_mee(r, v)
            lam = per(lam_of_t, i)(t)
            u = _primer(x[:5], lam, x[5])
            eta_f = per(eta_of_t, i) if eta_of_t is not None else None
            if eta_f is not None:
                ec = eta_f(t)
                if ec > 0.0:
                    etas = np.linalg.norm(_primer(x[:5], lam, _LG), axis=-1)
                    lo, hi = etas.min(), etas.max()
                    if (np.linalg.norm(u) - lo) / (hi - lo + 1e-3 * hi) < ec:
                        continue
            uh = u / np.linalg.norm(u)
            ir, it, ih = mee.rtn_basis(r, v)
            a_T = sc.thrust_N / per(mass_of_t, i)(t) * 1e-3
            acc[i] = illum * a_T * (uh[0] * ir + uh[1] * it + uh[2] * ih)
        return acc

    return thrust_fn


def solution_callables(sol):
    """lam(t), m(t), eta(t), window from a saved solution dict (see nlp.py)."""
    w, dt = sol["w"], sol["dt"]
    nodes, etas = sol["lam_nodes"], sol["eta_nodes"]
    tau_n = np.linspace(0.0, 1.0, nodes.shape[0])
    t_hist, m_hist = sol["t_arc"], sol["y_arc"][:, 6]

    def lam(t):
        tau = np.clip((t - w) / dt, 0.0, 1.0)
        return np.array([np.interp(tau, tau_n, nodes[:, j]) for j in range(5)])

    def mass(t):
        return float(np.interp(t, t_hist, m_hist))

    def eta(t):
        tau = np.clip((t - w) / dt, 0.0, 1.0)
        return float(np.interp(tau, tau_n, etas)) if sol["use_eta"] else 0.0

    return lam, mass, eta, (w, w + dt)


def osculating_start(y_mean, jd0, perturbations=("J2",), n_iter=4):
    """Osculating ECI state whose 1-day ECI mean-longitude drift and mean p match
    the averaged model's (mean->osculating fix by numerical averaging)."""
    cfg = av.Config(jd0=jd0)
    _, _, ell_dot = av.j2_rates(*[np.array([c]) for c in y_mean[:5]])
    x = np.array(y_mean[:5], dtype=float)
    L0 = y_mean[5]                                   # e ~ 0: true ~ mean longitude
    T = DAY_TO_SEC
    tt = np.linspace(0.0, T, 600)
    for _ in range(n_iter):
        r, v = mee.mee_to_rv(*x, L0)
        sim = Simulator([Satellite(r=r, v=v, mass=1.0, area=1.0)], perturbations=perturbations,
                        earth_rotation=False, rtol=1e-11, atol=1e-11)
        _, st = sim.propagate((0.0, T), t_eval=tt)
        els = np.array([mee.rv_to_mee(st[0, :3, j], st[0, 3:, j]) for j in range(tt.size)])
        ell = np.unwrap(mee.true_to_mean_longitude(els[:, 1], els[:, 2], els[:, 5]))
        rate = np.polyfit(tt, ell, 1)[0]
        # d(ell_dot)/dp ~ -1.5 n / p  -> Newton step on osculating p
        n = np.sqrt(MU_EARTH / x[0] ** 3)
        x[0] -= (rate - ell_dot[0]) / (-1.5 * n / x[0])
    return mee.mee_to_rv(*x, L0)


def run_eci(sols, jd0, t_end, n_out=400, perturbations=("J2",), rtol=1e-10):
    """Propagate a list of solutions in one Simulator call. Returns times, states, sats."""
    sats, lams, masses, etas, wins = [], [], [], [], []
    sc = av.Spacecraft(sols[0]["thrust_N"], sols[0]["isp_s"])
    for i, s in enumerate(sols):
        r, v = osculating_start(s["y0"], jd0, perturbations)
        sats.append(Satellite(r=r, v=v, mass=float(s["y0"][6]), area=1.0, name=s["name"]))
        lam, m, eta, win = solution_callables(s)
        lams.append(lam); masses.append(m); etas.append(eta); wins.append(win)
    tf = steering_thrust_fn(lams, masses, sc, True, jd0, eta_of_t=etas, t_window=wins)
    sim = Simulator(sats, perturbations=perturbations, earth_rotation=False,
                    rtol=rtol, atol=rtol, thrust_fn=tf)
    times, states = sim.propagate((0.0, t_end), t_eval=np.linspace(0.0, t_end, n_out))
    return times, states, sats


def eci_mean_elements(times, states, window=None):
    """Osculating MEE + mean longitude per sample, shape (N, M, 7)."""
    N, _, M = states.shape
    out = np.empty((N, M, 7))
    for i in range(N):
        p, f, g, h, k, L = mee.rv_to_mee(states[i, :3, :].T, states[i, 3:, :].T)
        out[i] = np.stack([p, f, g, h, k, L, mee.true_to_mean_longitude(f, g, L)], -1)
    return out


# --------------------------------------------------------------------------
def _validate_one(args):
    path, rtol = args
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from mee.plots import timeline
    from astro import wrap_to_pi
    d = dict(np.load(path, allow_pickle=True))
    s = {k: (v.item() if v.ndim == 0 else v) for k, v in d.items()}
    t_av, Y = timeline(s)
    t_av, idx = np.unique(t_av, return_index=True)
    Y = Y[idx]
    r, v = osculating_start(s["y0"], s["jd0"])
    sat = Satellite(r=r, v=v, mass=float(s["y0"][6]), area=1.0, name=s["name"])
    sc = av.Spacecraft(s["thrust_N"], s["isp_s"])
    lam, m, eta, win = solution_callables(s)
    tf = steering_thrust_fn(lam, m, sc, True, s["jd0"], eta_of_t=eta, t_window=win)
    sim = Simulator([sat], perturbations=("J2",), earth_rotation=False, rtol=rtol, atol=rtol,
                    thrust_fn=tf)
    t, st = sim.propagate((0.0, t_av[-1]), t_eval=t_av)
    E = eci_mean_elements(t, st)[0]
    a_e = E[:, 0] / (1 - E[:, 1] ** 2 - E[:, 2] ** 2)
    a_a = Y[:, 0] / (1 - Y[:, 1] ** 2 - Y[:, 2] ** 2)
    inc = lambda X: 2 * np.arctan(np.hypot(X[:, 3], X[:, 4]))
    raan = lambda X: np.arctan2(X[:, 4], X[:, 3])
    err = np.stack([a_e - a_a, np.rad2deg(inc(E) - inc(Y)),
                    np.rad2deg(wrap_to_pi(raan(E) - raan(Y))),
                    np.rad2deg(wrap_to_pi(E[:, 6] - Y[:, 5]))], -1)
    return s["name"], t, err


def main():
    """ECI re-propagation of saved solutions (stage S8).

        python -m mee.validate --tag base --names p0k0_fuel p0k0_dose ...
    """
    import argparse, time
    from multiprocessing import Pool
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    res = Path(__file__).parent / "results" / a.tag
    names = a.names or [f"p{j}k0_{key}" for j in range(6) for key in ("fuel", "dose")]
    paths = [res / f"{n}.npz" for n in names if (res / f"{n}.npz").exists()]
    t0 = time.time()
    with Pool(min(a.workers, len(paths))) as pool:
        out = pool.map(_validate_one, [(p, a.rtol) for p in paths])
    arrs = {"names": np.array([o[0] for o in out])}
    for i, (_, t, err) in enumerate(out):
        arrs[f"t{i}"], arrs[f"err{i}"] = t, err
    np.savez(res / "eci_validation.npz", **arrs)
    for nm, t, err in out:
        print(f"{nm:<14} final errors: da={err[-1,0]:+8.2f} km di={err[-1,1]:+.4f} deg "
              f"dRAAN={err[-1,2]:+.3f} deg dell={err[-1,3]:+8.2f} deg | "
              f"max|dRAAN|={np.abs(err[:,2]).max():.3f} max|dell|={np.abs(err[:,3]).max():.1f}")
    print(f"{time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
