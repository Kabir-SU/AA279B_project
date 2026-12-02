"""Verification gates G1-G7 for the MEE averaged model.

    python -m mee.verify
"""

import numpy as np

from constants import MU_EARTH, R_EARTH, J2, DAY_TO_SEC
from astro import wrap_to_pi
from phasing import j2_omega_dot, f_sun_for_orbit
from avg import propagate_averaged
from sim import Satellite, Simulator
from mee import mee, averaged as av, environment as env

JD0 = 2461406.5                       # 2027-01-01
SC = av.Spacecraft.from_power(20e3, 0.65, 3300.0)
M0 = 1200.0
RESULTS = []


def report(name, ok, msg):
    RESULTS.append((name, ok, msg))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")


def _mee_ell(r, v):
    p, f, g, h, k, L = mee.rv_to_mee(r, v)
    return np.array([p, f, g, h, k, L, mee.true_to_mean_longitude(f, g, L)])


def g1_gauss_matrix():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        x = (rng.uniform(7000, 30000), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3),
             rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-2.5, 2.5))
        r, v = mee.mee_to_rv(*[np.float64(c) for c in x])
        ir, it, ih = mee.rtn_basis(r, v)
        d_rtn = rng.normal(size=3) * 1e-6
        a_p = d_rtn[0] * ir + d_rtn[1] * it + d_rtn[2] * ih
        eps = 1e-2

        def deriv(ap):
            a = -MU_EARTH * r / np.linalg.norm(r) ** 3 + ap
            hi = _mee_ell(r + eps * v, v + eps * a)
            lo = _mee_ell(r - eps * v, v - eps * a)
            dd = hi - lo
            dd[5:] = wrap_to_pi(dd[5:])
            return dd / (2 * eps)

        num = deriv(a_p) - deriv(np.zeros(3))
        G = mee.gve(*x)
        ana = G[[0, 1, 2, 3, 4, 5, 6]] @ d_rtn
        rel = np.max(np.abs(num - ana) / (np.abs(ana) + 1e-3 * (np.abs(G) @ np.abs(d_rtn))))
        worst = max(worst, rel)
    report("G1 Gauss matrix vs finite-difference", worst < 1e-4, f"max rel err {worst:.2e}")


def g2_averaged_j2():
    """Quadrature-average the J2 acceleration through the Gauss matrix."""
    cfg = av.Config(jd0=JD0, n_L=400)
    L, cL, sL = av._grid(cfg.n_L)
    msgs, ok = [], True
    for a, e, inc in [(6878.0, 0.01, 55.0), (26560.0, 0.01, 55.0), (15000.0, 0.1, 30.0)]:
        x = mee.coe_to_mee(a, e, np.deg2rad(inc), 0.4, 0.7, 0.0)
        p, f, g, h, k = x[:5]
        r, v = mee.mee_to_rv(p, f, g, h, k, L)
        rn = np.linalg.norm(r, axis=-1)
        z2 = (r[:, 2] / rn) ** 2
        c = -1.5 * J2 * MU_EARTH * R_EARTH ** 2 / rn ** 5
        aj = np.stack([c * r[:, 0] * (1 - 5 * z2), c * r[:, 1] * (1 - 5 * z2),
                       c * r[:, 2] * (3 - 5 * z2)], axis=-1)
        ir, it, ih = mee.rtn_basis(r, v)
        d = np.stack([np.sum(aj * ir, -1), np.sum(aj * it, -1), np.sum(aj * ih, -1)], -1)
        G = mee.gve(p, f, g, h, k, L)
        w = av._weights(p, f, g, cL, sL)
        avg = np.einsum("n,nij,nj->i", w, G, d)
        raan_q = (h * avg[4] - k * avg[3]) / (h * h + k * k)
        lp_q = (f * avg[2] - g * avg[1]) / (f * f + g * g)
        raan_a, lp_a, ell_a = av.j2_rates(p, f, g, h, k)
        n = np.sqrt(MU_EARTH / a ** 3)
        ell_q = avg[6]
        e_r = abs(raan_q / raan_a - 1)
        e_w = abs(lp_q / lp_a - 1)
        e_l = abs(ell_q / (ell_a - n) - 1)
        e_ph = abs(raan_a / j2_omega_dot(a, e, np.deg2rad(inc)) - 1)
        ok &= (e_r < 5e-3) and (e_w < 5e-3) and (e_ph < 5e-3) and abs(avg[0]) < 1e-9
        msgs.append(f"a={a:.0f}: raan {e_r:.1e}, lon_peri {e_w:.1e}, ell {e_l:.1e} "
                    f"(dl_q={np.rad2deg(ell_q)*DAY_TO_SEC:+.3f} vs "
                    f"{np.rad2deg(ell_a-n)*DAY_TO_SEC:+.3f} deg/d), vs phasing {e_ph:.1e}")
    report("G2 averaged J2 vs secular", ok, " | ".join(msgs))


def g3_cross_check():
    """Transverse thrust, no eclipse, no J2: new MEE averager vs avg.py and Edelbaum."""
    a0, at = R_EARTH + 500.0, 26560.0
    c = SC.isp_s * 9.80665e-3
    dv = np.sqrt(MU_EARTH / a0) - np.sqrt(MU_EARTH / at)
    mf = M0 * np.exp(-dv / c)
    t_edel = (M0 - mf) / SC.mdot
    cfg = av.Config(jd0=JD0, eclipse=False, n_steps=200)
    inc = np.deg2rad(55.0)
    y0 = np.array([*mee.coe_to_mee(a0, 0.0, inc, 0.0, 0.0, 0.0)[:5], 0.0, M0, 0.0])
    lam = np.zeros((1, 3, 5)); lam[:, :, 0] = 1.0
    # turn off J2 for an apples-to-apples Edelbaum check
    J2_save = av.J2
    av.J2 = 0.0
    yf = av.propagate(y0, np.zeros(1), np.array([t_edel]), lam, np.zeros((1, 3)), None, SC, cfg)
    av.J2 = J2_save
    a_new = yf[0, 0] / (1 - yf[0, 1] ** 2 - yf[0, 2] ** 2)
    tp = (20e3, 0.65, 3300.0)
    _, st = propagate_averaged((a0, 1e-4, inc, 0.0, 0.0), M0, lambda t, a: (-1.0 / a, 0.0, 0.0),
                               tp, (0.0, t_edel), n_steps=200, j2=False)
    ok = abs(a_new - at) < 20.0 and abs(st[-1, 0] - a_new) < 20.0 and abs(yf[0, 6] - mf) < 0.5
    report("G3 transverse raise vs Edelbaum / avg.py", ok,
           f"t_Edelbaum={t_edel/DAY_TO_SEC:.2f} d dv={dv:.3f} km/s dm={M0-mf:.1f} kg; "
           f"a_new={a_new:.1f} a_old={st[-1,0]:.1f} target={at:.1f}; m_new={yf[0,6]:.2f} m_Edel={mf:.2f}")


def g4_eclipse():
    cfg = av.Config(jd0=JD0, eclipse=True, n_L=360)
    worst = 0.0
    for a in (6878.0, 12000.0, 26560.0):
        for raan in np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]):
            x = mee.coe_to_mee(a, 0.0, np.deg2rad(55.0), raan, 0.0, 0.0)
            y = np.array([[*x[:5], 0.0, M0, 0.0]])
            _, d = av.rhs(np.zeros(1), y, np.array([[1.0, 0, 0, 0, 0]]), np.zeros(1), SC, cfg, diag=True)
            ref = f_sun_for_orbit(a, np.deg2rad(55.0), raan, JD0, n=720)
            worst = max(worst, abs(d["illum"][0] - ref))
    report("G4 exact-edge vs sampled cylindrical sunlit fraction", worst < 0.015, f"max |diff| {worst:.4f}")


def g5_ell_accuracy():
    inc = np.deg2rad(55.0)
    y0 = np.array([*mee.coe_to_mee(R_EARTH + 500.0, 0.0, inc, 0.0, 0.0, 0.0)[:5], 0.0, M0, 0.0])
    lam = np.zeros((1, 6, 5)); lam[:, :, 0] = 1.0; lam[0, :, 3] = [0.2, -0.2, 0.3, 0.1, 0.0, -0.1]
    out = []
    for N in (100, 200, 400):  # multiples of n_nodes-1 so costate kinks sit on step edges
        cfg = av.Config(jd0=JD0, n_steps=N)
        yf = av.propagate(y0, np.zeros(1), np.array([75 * DAY_TO_SEC]), lam, np.zeros((1, 6)), None, SC, cfg)
        out.append(yf[0, 5])
    d200 = np.rad2deg(abs(out[1] - out[2]))
    # Eclipse-season onset makes the shadow half-width ~ sqrt(beta* - beta), so
    # RK4 converges only ~h^1.5 there; 3 deg at N=200 is far below the
    # open-loop ECI discrepancy (G5c) and the result is continuous in z.
    report("G5a RK4 step convergence of ell (75 d arc)", d200 < 3.0,
           f"|ell(100)-ell(400)|={np.rad2deg(abs(out[0]-out[2])):.3f} deg, "
           f"|ell(200)-ell(400)|={d200:.4f} deg")

    # ECI vs averaged over a 3-day thrust arc, J2 off (pure thrust terms).
    T = 3 * DAY_TO_SEC
    lam1 = np.array([[[0.6, 0.0, 0.0, 0.5, -0.4]] * 2])
    cfg = av.Config(jd0=JD0, eclipse=False, n_steps=60)
    J2_save = av.J2
    av.J2 = 0.0
    ya = av.propagate(y0, np.zeros(1), np.array([T]), lam1, np.zeros((1, 2)), None, SC, cfg)[0]
    av.J2 = J2_save
    from mee.validate import steering_thrust_fn
    tf = steering_thrust_fn(lambda t: lam1[0, 0], lambda t: M0 - SC.mdot * t, SC, eclipse=False, jd0=JD0)
    r0, v0 = mee.mee_to_rv(*y0[:5], 0.0)
    sat = Satellite(r=r0, v=v0, mass=M0, area=1.0, cd=2.2, name="g5")
    sim = Simulator([sat], perturbations=(), thrust_fn=tf, rtol=1e-10, atol=1e-10)
    tt = np.linspace(T - 2 * np.pi * np.sqrt(6878.0 ** 3 / MU_EARTH), T, 200)
    _, st = sim.propagate((0.0, T), t_eval=tt)
    els = np.array([_mee_ell(st[0, :3, j], st[0, 3:, j]) for j in range(tt.size)])
    # average the osculating set over the last revolution; compare ell at t=T
    n_last = np.sqrt(MU_EARTH * (1 - els[:, 1]**2 - els[:, 2]**2) ** 3 / els[:, 0] ** 3)
    ell_unw = np.unwrap(els[:, 6])
    ell_T = np.mean(ell_unw - n_last * (tt - T))
    ell_err = np.rad2deg(wrap_to_pi(ell_T - ya[5]))
    p_err = np.polyval(np.polyfit(tt - T, els[:, 0], 1), 0.0) - ya[0]
    h_err = np.polyval(np.polyfit(tt - T, els[:, 3], 1), 0.0) - ya[3]
    report("G5b ECI vs averaged, 3-day thrust arc (no J2)", abs(ell_err) < 0.5 and abs(p_err) < 1.0,
           f"ell err {ell_err:+.3f} deg, p err {p_err:+.3f} km, h err {h_err:+.2e}")


def g6_drag():
    """Averaged drag (co-rotating exponential atmosphere) vs the ECI propagator,
    J2 off in both so only drag acts: decay of p and drift of ell, i."""
    sc = av.Spacecraft(SC.thrust_N, SC.isp_s, cd_area=2.2 * 30.0)
    cfg = av.Config(jd0=JD0)
    msgs, good = [], True
    for alt_p, e, days in ((400.0, 0.0, 4.0), (250.0, 0.0, 0.5), (300.0, 0.03, 2.0)):
        a = (R_EARTH + alt_p) / (1.0 - e)
        y0 = np.array([a * (1 - e * e), e, 0.0, np.tan(np.deg2rad(27.5)), 0.0, 0.0, M0, 0.0])
        T = days * DAY_TO_SEC
        P = 2 * np.pi * np.sqrt(a ** 3 / MU_EARTH)
        J2_save = av.J2
        av.J2 = 0.0
        ya, ym = av.wait(np.repeat(y0[None, :], 2, 0), np.array([T, T - 0.5 * P]), sc, cfg)
        av.J2 = J2_save
        r0, v0 = mee.mee_to_rv(*y0[:5], 0.0)
        sat = Satellite(r=r0, v=v0, mass=M0, area=30.0, cd=2.2, name="g6")
        sim = Simulator([sat], perturbations=("drag",), earth_rotation=True, rtol=1e-11, atol=1e-11)
        tt = np.linspace(T - P, T, 300)
        _, st = sim.propagate((0.0, T), t_eval=tt)
        els = np.array([_mee_ell(st[0, :3, j], st[0, 3:, j]) for j in range(tt.size)])
        n_last = np.sqrt(MU_EARTH * (1 - els[:, 1]**2 - els[:, 2]**2) ** 3 / els[:, 0] ** 3)
        ell_T = np.mean(np.unwrap(els[:, 6]) - n_last * (tt - T))
        dp_eci = np.mean(els[:, 0]) - y0[0]          # last-rev mean ~ value at T - P/2
        dp_av = ym[0] - y0[0]
        inc = lambda x: 2 * np.arctan(np.hypot(x[3], x[4]))
        di_eci = np.rad2deg(np.mean(2 * np.arctan(np.hypot(els[:, 3], els[:, 4]))) - inc(y0))
        di_av = np.rad2deg(inc(ym) - inc(y0))
        rel = abs(dp_av - dp_eci) / abs(dp_eci)
        dl = np.rad2deg(wrap_to_pi(ell_T - ya[5]))
        good &= rel < 0.05 and abs(dl) < 2.0
        msgs.append(f"hp={alt_p:.0f} e={e} {days}d: dp {dp_av:+.2f} vs {dp_eci:+.2f} km ({100*rel:.1f}%), "
                    f"di {di_av:+.4f} vs {di_eci:+.4f} deg, ell err {dl:+.2f} deg")
    report("G6 averaged drag vs ECI (J2 off, CdA = 66 m^2)", good, " | ".join(msgs))


def g7_jax():
    """JAX evaluator (mee/jx.py) vs the numpy NLP: values and exact Jacobian vs
    forward differences, on a drag + eclipse + coasting + dose-capped problem."""
    from mee import nlp, jx
    sc = av.Spacecraft(SC.thrust_N, SC.isp_s, cd_area=2.2 * 30.0)
    cfg = av.Config(jd0=JD0, use_eta=True)
    y0 = np.array([6878.0, 0.0, 0.0, np.tan(np.deg2rad(27.5)), 0.0, 0.3, M0, 0.0])
    tg = {"p": 26560.0, "f": 0.0, "g": 0.0, "h": 0.4, "k": 0.2, "ell": 1.0}
    prob = nlp.Problem(y0=y0, sc=sc, cfg=cfg, targets=tg, objective="fuel",
                       t_end=170 * DAY_TO_SEC, dose_max=900.0)
    rng = np.random.default_rng(1)
    lam = np.zeros((6, 5)); lam[:, 0] = 1.0
    lam += 0.2 * rng.normal(size=lam.shape)
    z = prob.pack(12 * DAY_TO_SEC, 80 * DAY_TO_SEC, lam, np.full(6, 0.2))
    fd, ad = nlp._Evaluator(prob), jx.Evaluator(prob)
    dv = max(abs(fd.f(z) - ad.f(z)), np.max(np.abs(fd.ceq(z) - ad.ceq(z))),
             np.max(np.abs(fd.cin(z) - ad.cin(z))))
    # numpy central differences with a small step (the production forward step
    # is ~1% off on costate columns where the k_eff = 100 coasting logistic bends)
    hs = 1e-7
    Z = np.concatenate([z + hs * np.eye(z.size), z - hs * np.eye(z.size)])
    Y = prob.propagate(Z)
    O = np.column_stack([prob.objective_vals(Z, Y), prob.residuals(Y), prob.ineq_vals(Z, Y)])
    J_c = (O[:z.size] - O[z.size:]).T / (2 * hs)
    J_c[1 + len(tg) - 1] = wrap_to_pi((O[:z.size] - O[z.size:]).T[len(tg)]) / (2 * hs)   # ell row
    J_ad = np.vstack([ad.g(z)[None], ad.jeq(z), ad.jin(z)])
    J_fw = np.vstack([fd.g(z)[None], fd.jeq(z), fd.jin(z)])
    def worst(J):
        return max(np.max(np.abs(J[i] - J_ad[i])) / np.max(np.abs(J_ad[i]))
                   for i in range(J_ad.shape[0]) if np.max(np.abs(J_ad[i])) > 0)
    w_c, w_f = worst(J_c), worst(J_fw)
    # no wait from an exactly circular orbit: e = 0 must not give NaN gradients
    z0 = z.copy(); z0[0] = 0.0
    finite = all(np.all(np.isfinite(J)) for J in (ad.g(z0), ad.jeq(z0), ad.jin(z0)))
    report("G7 JAX evaluator vs numpy (values, exact Jacobian vs central FD)",
           dv < 1e-9 and w_c < 1e-4 and finite,
           f"max value diff {dv:.1e}, worst row rel err vs central FD (h=1e-7) {w_c:.1e} "
           f"(production forward FD: {w_f:.1e}); finite Jacobian at w=0: {finite}")


if __name__ == "__main__":
    g1_gauss_matrix()
    g2_averaged_j2()
    g3_cross_check()
    g4_eclipse()
    g5_ell_accuracy()
    g6_drag()
    g7_jax()
    print("\nALL PASS" if all(ok for _, ok, _ in RESULTS) else "\nSOME GATES FAILED")
