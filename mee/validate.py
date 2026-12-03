"""Feed averaged-optimizer solutions back through the full ECI Simulator.

The costate time history lambda(t) is applied as open-loop steering on the
osculating MEE (Shannon Sec. 4 validation): u = A^T lambda / |A^T lambda|,
with the same soft effectivity throttle as the averaged model evaluated on
the current osculating orbit, and thrust zeroed in Earth's cylindrical shadow.
"""

import numpy as np

from constants import MU_EARTH, R_EARTH, DAY_TO_SEC
from sun import sun_direction_eci, in_earth_shadow
from sim import Satellite, Simulator, Thruster
from mee import mee, averaged as av, environment as env

_LG = 2.0 * np.pi * np.arange(120) / 120
K_EFF = av.Config(jd0=0.0).k_eff


def _primer(x, lam, L):
    G = mee.gve(*x, L)[..., :5, :]
    lc = np.array(lam, dtype=float)
    lc[0] /= R_EARTH
    return np.einsum("i,...ij->...j", lc, G)


def steering_thrust_command(lam_of_t, sc, eclipse, jd0, eta_of_t=None,
                            t_window=(0.0, np.inf), shadow="cylinder",
                            mass_of_t=None):
    """`Satellite.thrust_command` for one satellite: (t, state) -> (throttle, dir).

    Ported from the `thrust_fn(t, state) -> (N, 3)` acceleration hook this
    module used on its own branch, where the propagator carried no mass and
    the caller had to supply the averaged solution's mass history. This tree
    carries mass in the state, so thrust is a throttle against a `Thruster`
    and the propellant is actually spent.

    That is not only tidier, it removes a known error: feeding the ECI replay
    a constant initial mass made it overstate drag by up to ~11% on the
    min-dose paths, which burn 130 kg while still inside the atmosphere
    (RESULTS.md, "New caveats"). Taking mass from the state removes the
    mismatch by construction.

    mass_of_t : optional. If given, the throttle is scaled by
        state_mass / mass_of_t(t) so the delivered acceleration follows the
        averaged solution's own mass column rather than the propagator's.
        Only for reproducing the averaged run exactly; the default is
        self-consistent and is what actually happens.
    """
    t0, t1 = t_window

    def command(t, state):
        r, v = state[:3], state[3:6]
        speed = np.linalg.norm(v)
        coast = v / speed if speed > 1e-12 else np.array([0.0, 1.0, 0.0])
        if not (t0 <= t <= t1):
            return 0.0, coast

        illum = 1.0
        if eclipse:
            sun_hat = sun_direction_eci(jd0 + t / DAY_TO_SEC)
            if shadow == "cylinder":
                illum = 0.0 if in_earth_shadow(r, sun_hat) else 1.0
            else:
                illum = float(env.illumination(r, env.AU_KM * sun_hat))
            if illum < 1e-6:
                return 0.0, coast

        x = mee.rv_to_mee(r, v)
        lam = lam_of_t(t)
        u = _primer(x[:5], lam, x[5])

        throttle = 1.0
        if eta_of_t is not None:
            ec = eta_of_t(t)
            if ec > -1.0:
                # same soft effectivity throttle as averaged.rhs (k_eff logistic)
                etas = np.linalg.norm(_primer(x[:5], lam, _LG), axis=-1)
                lo, hi = etas.min(), etas.max()
                eh = (np.linalg.norm(u) - lo) / (hi - lo + 1e-3 * hi)
                throttle = 0.5 * (1.0 + np.tanh(0.5 * K_EFF * (eh - ec)))
                if throttle < 1e-6:
                    return 0.0, coast

        if mass_of_t is not None:
            throttle *= float(state[6]) / mass_of_t(t)

        norm = np.linalg.norm(u)
        if not 0.0 < norm < np.inf:
            return 0.0, coast
        uh = u / norm
        ir, it, ih = mee.rtn_basis(r, v)
        return float(np.clip(throttle * illum, 0.0, 1.0)), (
            uh[0] * ir + uh[1] * it + uh[2] * ih)

    return command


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
        return float(np.interp(tau, tau_n, etas)) if sol["use_eta"] else -2.0

    return lam, mass, eta, (w, w + dt)


def osculating_start(y_mean, jd0, perturbations=("J2",), n_iter=4):
    """Osculating ECI state whose 1-day ECI mean-longitude drift and mean p match
    the averaged model's (mean->osculating fix by numerical averaging)."""
    cfg = av.Config(jd0=jd0)
    _, _, ell_dot = av.j2_rates(*[np.array([c]) for c in y_mean[:5]])
    x = np.array(y_mean[:5], dtype=float)
    L0 = mee.mean_to_true_longitude(y_mean[1], y_mean[2], y_mean[5])   # valid for GTO too
    T = DAY_TO_SEC
    tt = np.linspace(0.0, T, 600)
    for _ in range(n_iter):
        r, v = mee.mee_to_rv(*x, L0)
        sim = Simulator([Satellite(r=r, v=v, mass=1.0, area=1.0)], perturbations=perturbations,
                        earth_rotation=False, rtol=1e-11, atol=1e-11)
        _, st = sim.propagate((0.0, T), t_eval=tt)
        els = np.array([mee.rv_to_mee(st[0, :3, j], st[0, 3:6, j]) for j in range(tt.size)])
        ell = np.unwrap(mee.true_to_mean_longitude(els[:, 1], els[:, 2], els[:, 5]))
        rate = np.polyfit(tt, ell, 1)[0]
        # d(ell_dot)/dp ~ -1.5 n / p  -> Newton step on osculating p
        n = np.sqrt(MU_EARTH / x[0] ** 3)
        x[0] -= (rate - ell_dot[0]) / (-1.5 * n / x[0])
    return mee.mee_to_rv(*x, L0)


def run_eci(sols, jd0, t_end, n_out=400, perturbations=("J2",), rtol=1e-10):
    """Propagate a list of solutions in one Simulator call. Returns times, states, sats."""
    sats = []
    sc = av.Spacecraft(sols[0]["thrust_N"], sols[0]["isp_s"])
    thruster = Thruster(sc.thrust_N, sc.isp_s)
    for s in sols:
        r, v = osculating_start(s["y0"], jd0, perturbations)
        lam, _m, eta, win = solution_callables(s)
        sats.append(Satellite(
            r=r, v=v, mass=float(s["y0"][6]), area=1.0, name=s["name"],
            thruster=thruster, dry_mass=0.0,
            thrust_command=steering_thrust_command(
                lam, sc, True, jd0, eta_of_t=eta, t_window=win)))
    sim = Simulator(sats, perturbations=perturbations, earth_rotation=False,
                    rtol=rtol, atol=rtol)
    times, states = sim.propagate((0.0, t_end), t_eval=np.linspace(0.0, t_end, n_out))
    return times, states, sats


def eci_mean_elements(times, states, window=None):
    """Osculating MEE + mean longitude per sample, shape (N, M, 7)."""
    N, _, M = states.shape
    out = np.empty((N, M, 7))
    for i in range(N):
        p, f, g, h, k, L = mee.rv_to_mee(states[i, :3, :].T, states[i, 3:6, :].T)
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
    cd_area = float(s.get("cd_area", 0.0))
    sc = av.Spacecraft(s["thrust_N"], s["isp_s"], cd_area)
    lam, _m, eta, win = solution_callables(s)
    sat = Satellite(r=r, v=v, mass=float(s["y0"][6]), area=max(cd_area, 1e-9) / 2.2, cd=2.2,
                    name=s["name"], thruster=Thruster(sc.thrust_N, sc.isp_s), dry_mass=0.0,
                    thrust_command=steering_thrust_command(
                        lam, sc, True, s["jd0"], eta_of_t=eta, t_window=win))
    pert = ("J2", "drag") if cd_area > 0.0 else ("J2",)
    sim = Simulator([sat], perturbations=pert, earth_rotation=True, rtol=rtol, atol=rtol)
    t, st = sim.propagate((0.0, t_av[-1]), t_eval=t_av)
    E = eci_mean_elements(t, st)[0]
    a_e = E[:, 0] / (1 - E[:, 1] ** 2 - E[:, 2] ** 2)
    a_a = Y[:, 0] / (1 - Y[:, 1] ** 2 - Y[:, 2] ** 2)
    inc = lambda X: 2 * np.arctan(np.hypot(X[:, 3], X[:, 4]))
    raan = lambda X: np.arctan2(X[:, 4], X[:, 3])
    err = np.stack([a_e - a_a, np.rad2deg(inc(E) - inc(Y)),
                    np.rad2deg(wrap_to_pi(raan(E) - raan(Y))),
                    np.rad2deg(wrap_to_pi(E[:, 6] - Y[:, 5])),
                    np.hypot(E[:, 1], E[:, 2]) - np.hypot(Y[:, 1], Y[:, 2])], -1)
    return s["name"], t, err, float(s["w"] + s["dt"])


TRIM_PHASE_DAYS = 20.0


def trim_dv(err_row, a=26560.0, inc=np.deg2rad(55.0), with_e=False):
    """Rough impulsive clean-up [m/s] of an arrival error row (da km, di, dRAAN, dell deg,
    de): tangential a-fix + one plane change + a two-burn phasing drift over
    TRIM_PHASE_DAYS (+ circularization v |de| / 2 when with_e, used for GEO)."""
    from constants import MU_EARTH, DAY_TO_SEC
    v = np.sqrt(MU_EARTH / a)
    n = v / a
    da, di, dO, dl = err_row[0], *np.deg2rad(err_row[1:4])
    dv_a = 0.5 * v * abs(da) / a
    dv_plane = v * np.hypot(di, np.sin(inc) * dO)
    dv_phase = v * (2.0 / 3.0) * abs(dl) / (TRIM_PHASE_DAYS * DAY_TO_SEC) / n
    dv_e = 0.5 * v * abs(err_row[4]) if with_e else 0.0
    return 1e3 * (dv_a + dv_plane + dv_phase + dv_e)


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
    ap.add_argument("--suffix", default="", help="output file suffix")
    a = ap.parse_args()
    res = Path(__file__).parent / "results" / a.tag
    is_geo = a.tag.startswith("geo")
    if is_geo:
        from mee import geo
        one_per_system = ["WAAS-117W", "EGNOS-31E", "GAGAN-83E", "QZS-3"]
        names = a.names or [f"{n}_{key}" for n in one_per_system for key in ("fuel", "knee", "dose")]
        trim = lambda e: trim_dv(e, a=geo.A_GEO, inc=0.0, with_e=True)
    else:
        names = a.names or [f"p{j}k0_{key}" for j in range(6) for key in ("fuel", "dose")]
        trim = trim_dv
    paths = [res / f"{n}.npz" for n in names if (res / f"{n}.npz").exists()]
    t0 = time.time()
    with Pool(min(a.workers, len(paths))) as pool:
        out = pool.map(_validate_one, [(p, a.rtol) for p in paths])
    arrs = {"names": np.array([o[0] for o in out])}
    for i, (_, t, err, ta) in enumerate(out):
        arrs[f"t{i}"], arrs[f"err{i}"], arrs[f"tarr{i}"] = t, err, ta
    np.savez(res / f"eci_validation{a.suffix}.npz", **arrs)
    for nm, t, err, ta in out:
        e = err[np.argmin(np.abs(t - ta))]
        if is_geo:                               # dell = longitude error (same GMST)
            print(f"{nm:<16} arrival: da={e[0]:+8.2f} km de={e[4]:+.4f} di={e[1]:+.3f} deg "
                  f"dlon={e[3]:+7.2f} deg trim~{trim(e):5.1f} m/s | T_ops: da={err[-1,0]:+8.2f} km "
                  f"dlon={err[-1,3]:+8.2f} deg")
        else:
            print(f"{nm:<14} arrival: da={e[0]:+8.2f} km di={e[1]:+.3f} dRAAN={e[2]:+.3f} "
                  f"dell={e[3]:+7.2f} deg trim~{trim(e):5.1f} m/s | T_ops: da={err[-1,0]:+8.2f} km "
                  f"dRAAN={err[-1,2]:+.3f} dell={err[-1,3]:+8.2f} deg")
    print(f"{time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
