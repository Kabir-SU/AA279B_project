"""Verification gates G1-G9 for the MEE averaged model.

    python -m mee.verify
"""

import numpy as np

from constants import MU_EARTH, R_EARTH, J2, DAY_TO_SEC
from astro import wrap_to_pi
from lowthrust.phasing import j2_omega_dot, f_sun_for_orbit
from avg import propagate_averaged
from sim import Satellite, Simulator, Thruster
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
    out = {}
    for N in (100, 200, 400, 3200):  # multiples of n_nodes-1 so costate kinks sit on step edges
        cfg = av.Config(jd0=JD0, n_steps=N)
        yf = av.propagate(y0, np.zeros(1), np.array([75 * DAY_TO_SEC]), lam, np.zeros((1, 6)), None, SC, cfg)
        out[N] = yf[0, 5]
    err = {N: np.rad2deg(abs(out[N] - out[3200])) for N in (100, 200, 400)}
    # Eclipse-season onset makes the shadow half-width ~ sqrt(beta* - beta), so
    # RK4 converges non-monotonically (~h^1.5) until N ~ 400 and ~h^2 beyond
    # (0.78 / 0.18 / 0.03 deg at N = 400 / 800 / 1600). The production N = 200
    # error vs a converged N = 3200 reference (~3 deg over 75 d) is far below
    # the open-loop ECI phase discrepancy and continuous in z.
    report("G5a RK4 step convergence of ell (75 d arc, vs N = 3200)", err[200] < 4.0 and err[400] < 1.0,
           f"|ell(N) - ell(3200)|: N=100 {err[100]:.3f}, N=200 {err[200]:.3f}, N=400 {err[400]:.3f} deg")

    # ECI vs averaged over a 3-day thrust arc, J2 off (pure thrust terms).
    T = 3 * DAY_TO_SEC
    lam1 = np.array([[[0.6, 0.0, 0.0, 0.5, -0.4]] * 2])
    cfg = av.Config(jd0=JD0, eclipse=False, n_steps=60)
    J2_save = av.J2
    av.J2 = 0.0
    ya = av.propagate(y0, np.zeros(1), np.array([T]), lam1, np.zeros((1, 2)), None, SC, cfg)[0]
    av.J2 = J2_save
    from mee.validate import steering_thrust_command
    # Mass now comes from the propagator state, so no mass history is passed.
    cmd = steering_thrust_command(lambda t: lam1[0, 0], SC, eclipse=False, jd0=JD0)
    r0, v0 = mee.mee_to_rv(*y0[:5], 0.0)
    sat = Satellite(r=r0, v=v0, mass=M0, area=1.0, cd=2.2, name="g5",
                    thruster=Thruster(SC.thrust_N, SC.isp_s), dry_mass=0.0,
                    thrust_command=cmd)
    sim = Simulator([sat], perturbations=(), rtol=1e-10, atol=1e-10)
    tt = np.linspace(T - 2 * np.pi * np.sqrt(6878.0 ** 3 / MU_EARTH), T, 200)
    _, st = sim.propagate((0.0, T), t_eval=tt)
    els = np.array([_mee_ell(st[0, :3, j], st[0, 3:6, j]) for j in range(tt.size)])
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
        els = np.array([_mee_ell(st[0, :3, j], st[0, 3:6, j]) for j in range(tt.size)])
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


def _g7_case(y0, tg, t_end, dose_max, w_days, dt_days, seed, ddd_max=None, objective="fuel"):
    from mee import nlp, jx
    sc = av.Spacecraft(SC.thrust_N, SC.isp_s, cd_area=2.2 * 30.0)
    cfg = av.Config(jd0=JD0, use_eta=True)
    prob = nlp.Problem(y0=y0, sc=sc, cfg=cfg, targets=tg, objective=objective,
                       t_end=t_end * DAY_TO_SEC, dose_max=dose_max, ddd_max=ddd_max)
    rng = np.random.default_rng(seed)
    lam = np.zeros((6, 5)); lam[:, 0] = 1.0
    lam += 0.2 * rng.normal(size=lam.shape)
    z = prob.pack(w_days * DAY_TO_SEC, dt_days * DAY_TO_SEC, lam, np.full(6, 0.2))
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
    # no wait from the injection orbit (exactly circular for LEO): no NaN gradients
    z0 = z.copy(); z0[0] = 0.0
    finite = all(np.all(np.isfinite(J)) for J in (ad.g(z0), ad.jeq(z0), ad.jin(z0)))
    return dv, worst(J_c), worst(J_fw), finite


def g7_jax():
    """JAX evaluator (mee/jx.py) vs the numpy NLP: values and exact Jacobian vs
    central differences, on drag + eclipse + coasting + dose-capped problems:
    LEO -> MEO, and GTO -> GEO (e = 0.73, eccentric eclipse arc)."""
    from mee import geo
    cases = {
        "LEO->MEO": (np.array([6878.0, 0.0, 0.0, np.tan(np.deg2rad(27.5)), 0.0, 0.3, M0, 0.0]),
                     {"p": 26560.0, "f": 0.0, "g": 0.0, "h": 0.4, "k": 0.2, "ell": 1.0}, 170, 900.0, 12, 80, 1),
        "GTO->GEO": (geo.y_injection("gto"), geo.targets(31.5, 60 * DAY_TO_SEC), 60, 150.0, 1, 40, 2),
        "GTO->GEO +DDD (min D_d, TID cap)": (np.append(geo.y_injection("gto"), 0.0), geo.targets(31.5, 60 * DAY_TO_SEC),
                                             60, 150.0, 1, 40, 3, 2e9, "ddd"),
    }
    good, msgs = True, []
    for name, args in cases.items():
        dv, w_c, w_f, finite = _g7_case(*args)
        good &= dv < 1e-9 and w_c < 1e-4 and finite
        msgs.append(f"{name}: value diff {dv:.1e}, Jacobian rel err vs central FD {w_c:.1e} "
                    f"(production forward FD {w_f:.1e}), finite at w=0 {finite}")
    report("G7 JAX evaluator vs numpy (values, exact Jacobian)", good, " | ".join(msgs))


def g4b_eccentric_eclipse():
    """Exact eccentric sunlit arc vs a densely sampled cylindrical shadow (GTO),
    and unchanged circular limit (the formula used before eccentric orbits)."""
    from sun import sun_direction_eci
    s = np.asarray(sun_direction_eci(JD0))
    worst_e, worst_c, n_ecl = 0.0, 0.0, 0
    L = np.linspace(0, 2 * np.pi, 100000, endpoint=False)
    for e, a in ((0.73, 24396.0), (0.3, 12000.0), (0.0, 7000.0)):
        for raan in np.deg2rad(np.arange(0, 360, 30)):
            for argp in np.deg2rad([0, 90, 178, 270]):
                x = np.array(mee.coe_to_mee(a, e, np.deg2rad(27.0), raan, argp, 0.0)[:5])
                _, arc = env.sunlit_arc(*[np.array([[c]]) for c in x], s[None])
                r, _ = mee.mee_to_rv(*[np.full(L.size, c) for c in x], L)
                d = r @ s
                shadow = (d < 0) & (np.linalg.norm(r - d[:, None] * s, axis=1) < R_EARTH)
                err = abs(arc[0] / (2 * np.pi) - (1 - shadow.mean()))
                n_ecl += shadow.any()
                if e == 0.0:
                    worst_c = max(worst_c, err)
                else:
                    worst_e = max(worst_e, err)
    report("G4b eccentric sunlit fraction vs sampled cylinder (e = 0.3, 0.73; circular)",
           worst_e < 0.002 and worst_c < 0.002,
           f"max |diff| eccentric {worst_e:.1e}, circular {worst_c:.1e} ({n_ecl} eclipsing geometries)")


def g5c_gto_thrust_arc():
    """3-day thrust arc on GTO with eclipse ON (eccentric sunlit arc), J2 and
    drag off: averaged vs ECI (cylindrical shadow), as G5b.

    p and e are compared at the last-revolution midpoint (the ECI value is a
    one-rev mean; thrust raises p ~270 km per GTO rev). The ~1 deg mean-
    longitude difference scales linearly with thrust (1.01 / 0.44 / 0.20 deg
    at 1, 1/2, 1/4 thrust) and is the same with eclipse off: it is the first-
    order mean-vs-osculating offset of starting the ECI run from mean
    elements, not an averaging or eclipse error. Hence the 2 deg tolerance."""
    from mee import geo
    from mee.validate import steering_thrust_command
    y0 = geo.y_injection("gto")
    T = 3 * DAY_TO_SEC
    lam1 = np.array([[[0.6, -0.3, 0.1, -0.4, 0.2]] * 2])
    cfg = av.Config(jd0=JD0, eclipse=True, n_steps=120)
    J2_save = av.J2
    av.J2 = 0.0
    yh, hist = av.propagate(y0, np.zeros(1), np.array([T]), lam1, np.zeros((1, 2)), None, SC, cfg,
                            history=True)
    av.J2 = J2_save
    ya = yh[0]
    t_h = hist["t_arc"][0]
    cmd = steering_thrust_command(lambda t: lam1[0, 0], SC, eclipse=True, jd0=JD0)
    L0 = mee.mean_to_true_longitude(y0[1], y0[2], y0[5])
    r0, v0 = mee.mee_to_rv(*y0[:5], L0)
    sim = Simulator([Satellite(r=r0, v=v0, mass=M0, area=1.0, cd=2.2, name="g5c",
                               thruster=Thruster(SC.thrust_N, SC.isp_s), dry_mass=0.0,
                               thrust_command=cmd)],
                    perturbations=(), rtol=1e-10, atol=1e-10)
    P = 2 * np.pi * np.sqrt((ya[0] / (1 - ya[1] ** 2 - ya[2] ** 2)) ** 3 / MU_EARTH)
    tt = np.linspace(T - P, T, 400)
    _, st = sim.propagate((0.0, T), t_eval=tt)
    els = np.array([_mee_ell(st[0, :3, j], st[0, 3:6, j]) for j in range(tt.size)])
    n_last = np.sqrt(MU_EARTH * (1 - els[:, 1]**2 - els[:, 2]**2) ** 3 / els[:, 0] ** 3)
    ell_T = np.mean(np.unwrap(els[:, 6]) - n_last * (tt - T))
    ell_err = np.rad2deg(wrap_to_pi(ell_T - ya[5]))
    ym = np.array([np.interp(T - 0.5 * P, t_h, hist["y_arc"][0, :, c]) for c in range(8)])
    p_err = np.mean(els[:, 0]) - ym[0]
    e_err = np.mean(np.hypot(els[:, 1], els[:, 2])) - np.hypot(ym[1], ym[2])
    dp = ya[0] - y0[0]
    report("G5c ECI vs averaged, 3-day GTO thrust arc with eclipse (no J2)",
           abs(ell_err) < 2.0 and abs(p_err) < 0.01 * abs(dp) + 1.0,
           f"ell err {ell_err:+.3f} deg, p err {p_err:+.2f} km (dp {dp:+.0f} km), e err {e_err:+.1e}")


def g6b_gto_drag():
    """Averaged drag on GTO (250 km perigee) vs ECI, J2 off: decay of a and e
    over 5 days, and mean-longitude drift. Checks the 120-point L grid at a
    perigee where the density scale height spans only a few grid cells."""
    from mee import geo
    sc = av.Spacecraft(SC.thrust_N, SC.isp_s, cd_area=2.2 * 30.0)
    cfg = av.Config(jd0=JD0)
    y0 = geo.y_injection("gto")
    a0 = y0[0] / (1 - y0[1] ** 2 - y0[2] ** 2)
    P = 2 * np.pi * np.sqrt(a0 ** 3 / MU_EARTH)
    T = 5 * DAY_TO_SEC
    J2_save = av.J2
    av.J2 = 0.0
    ym = av.wait(np.repeat(y0[None, :], 1, 0), np.array([T - 0.5 * P]), sc, cfg)[0]
    av.J2 = J2_save
    L0 = mee.mean_to_true_longitude(y0[1], y0[2], y0[5])
    r0, v0 = mee.mee_to_rv(*y0[:5], L0)
    sim = Simulator([Satellite(r=r0, v=v0, mass=M0, area=30.0, cd=2.2, name="g6b")],
                    perturbations=("drag",), earth_rotation=True, rtol=1e-11, atol=1e-11)
    tt = np.linspace(T - P, T, 600)
    _, st = sim.propagate((0.0, T), t_eval=tt)
    els = np.array([_mee_ell(st[0, :3, j], st[0, 3:6, j]) for j in range(tt.size)])
    a_eci = np.mean(els[:, 0] / (1 - els[:, 1] ** 2 - els[:, 2] ** 2))
    a_av = ym[0] / (1 - ym[1] ** 2 - ym[2] ** 2)
    e_eci, e_av = np.mean(np.hypot(els[:, 1], els[:, 2])), np.hypot(ym[1], ym[2])
    da_eci, da_av = a_eci - a0, a_av - a0
    de_eci, de_av = e_eci - np.hypot(y0[1], y0[2]), e_av - np.hypot(y0[1], y0[2])
    rel_a, rel_e = abs(da_av - da_eci) / abs(da_eci), abs(de_av - de_eci) / abs(de_eci)
    report("G6b averaged drag vs ECI on GTO (250 km perigee, 5 d, J2 off)", rel_a < 0.05 and rel_e < 0.05,
           f"da {da_av:+.2f} vs {da_eci:+.2f} km ({100*rel_a:.1f}%), de {de_av:+.2e} vs {de_eci:+.2e} ({100*rel_e:.1f}%)")


def g9_ddd_table():
    """In-loop D_d (zonal-mean ddd_table along the averaged orbit) vs the full
    post-hoc AE8/AP8 evaluation (mee/degradation.py, converged sampling) on
    saved GTO solutions."""
    from pathlib import Path
    from dataclasses import replace
    from mee import nlp, degradation, campaign as cp, constellation as C
    res = Path(__file__).parent / "results" / "geo_gto"
    if not res.exists():
        report("G9 in-loop D_d table vs full AE8/AP8 post-hoc", False, "no geo_gto results to compare")
        return
    cp._init("geo_gto", "5gcm2", C.CD * C.AREA, True, "gto")
    msgs, worst = [], 0.0
    for name in ("WAAS-117W_fuel", "WAAS-117W_dose", "QZS-3_knee"):
        s = cp.load(name)
        prob = cp.problem({"p": 1.0}, s["t_end"], "g9", use_eta=bool(s["use_eta"]))
        prob = replace(prob, y0=np.append(s["y0"], 0.0))
        Y = prob.propagate(s["z"][None, :])[0]
        full = degradation.degradation(s)["Dd_end"]
        rel = Y[8] / full - 1.0
        worst = max(worst, abs(rel))
        msgs.append(f"{name}: table {Y[8]:.3e} vs full {full:.3e} MeV/g ({100*rel:+.1f}%)")
    report("G9 in-loop D_d table vs full AE8/AP8 post-hoc (GTO)", worst < 0.05, " | ".join(msgs))


def g8_geo_station():
    """A J2-corrected geosynchronous target holds its longitude (< 0.01 deg/day)."""
    from mee import geo
    y = geo.targets(-117.0, 60 * DAY_TO_SEC)
    x = np.array([[y["p"], 0, 0, 0, 0, y["ell"], M0, 0]])
    T = 30 * DAY_TO_SEC
    x1 = av.coast(x, np.array([T]), av.Config(jd0=JD0))[0]
    drift = (geo.longitude(x1, 60 * DAY_TO_SEC + T) - geo.longitude(x[0], 60 * DAY_TO_SEC)) / 30.0
    report("G8 GEO station longitude hold (J2-corrected a)", abs(drift) < 0.01 and
           abs(geo.longitude(x[0], 60 * DAY_TO_SEC) + 117.0) < 1e-9,
           f"A_GEO {geo.A_GEO:.3f} km, drift {drift:+.1e} deg/day, longitude at T_ops "
           f"{geo.longitude(x[0], 60 * DAY_TO_SEC):+.6f} deg (target -117)")


if __name__ == "__main__":
    g1_gauss_matrix()
    g2_averaged_j2()
    g3_cross_check()
    g4_eclipse()
    g5_ell_accuracy()
    g6_drag()
    g7_jax()
    g4b_eccentric_eclipse()
    g5c_gto_thrust_arc()
    g6b_gto_drag()
    g8_geo_station()
    g9_ddd_table()
    print("\nALL PASS" if all(ok for _, ok, _ in RESULTS) else "\nSOME GATES FAILED")
