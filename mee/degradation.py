"""Post-hoc solar-array degradation along saved trajectories (no re-optimization).

    python -m mee.degradation --tags drag geo_gto geo_leo

Quantifies what the constant-power assumption of the optimizer leaves out:
radiation damage to the arrays during the transfer.

Environment: AE8MAX trapped electrons and AP8MIN trapped protons (the standard
conservative pairing), from the IRBEM library bundled with SpacePy, called
directly (batched) through ctypes. Positions come from the saved mean
elements, sampled uniformly in time around each orbit and rotated to
Earth-fixed coordinates with GMST, so latitude, longitude and the South
Atlantic Anomaly enter (the Badavi dose curve used in the optimizer is
altitude-only).

Damage: NRL displacement damage dose (Walters et al., NASA/CP-2007-214494,
pp. 25-33, Eqs. 1-3):
    D_d = int phi_p NIEL_p dE + R_ep int phi_e NIEL_e (NIEL_e / NIEL_e(1 MeV))^(n-1) dE
    P / P0 = 1 - C log10(1 + D_d / D_x)
with their triple-junction (Spectrolab / Emcore 3J) parameters C = 0.199,
D_x = 1.2e9 MeV/g, n = 1.8, R_ep = 0.17. GaAs NIEL digitized from Messenger
et al. (same volume, pp. 8-17, Fig. 2), roughly +-25 %.

Shielding: isotropic omnidirectional flux through slabs in the continuous-
slowing-down approximation, front 6 mil (152 um) fused-silica cover glass and
rear 30 mil (762 um) SiO2-equivalent substrate (Messenger et al. Sec. 3).
Ranges: protons Bragg-Kleeman R = a E^1.75 fitted to a 10 MeV CSDA range of
0.165 g/cm^2 in SiO2; electrons Katz-Penfold. Scattering is ignored.

Expected accuracy of absolute degradation ~ factor 2 in D_d (NIEL
digitization, CSDA shielding, AE8/AP8 themselves); comparisons between
trajectories are much tighter.
"""

import argparse
import ctypes
import os
import numpy as np

from constants import R_EARTH, DAY_TO_SEC
from mee import mee, geo, constellation as C
from mee.plots import ROOT, load_all, ok, timeline

# ---- cell technology (3J InGaP/GaAs/Ge, NRL D_d fit) -----------------------
C_FIT, DX, N_EXP, R_EP = 0.199, 1.2e9, 1.8, 0.17
T_FRONT = 152e-4 * 2.2          # g/cm^2: 6 mil fused silica cover glass
T_BACK = 762e-4 * 2.2           # g/cm^2: 30 mil SiO2-equivalent substrate

# GaAs NIEL [MeV cm^2/g] (Messenger et al. 2007 Fig. 2, digitized)
_NP_E = np.array([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
_NP_V = np.array([1.5, 1.6, 1.2, 0.75, 0.30, 0.12, 0.042, 0.016, 0.0068, 0.0042, 0.0036, 0.0034, 0.0036])
_NE_E = np.array([0.25, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
_NE_V = np.array([5e-7, 2e-6, 1.2e-5, 3.0e-5, 4.8e-5, 7.0e-5, 9.0e-5, 1.1e-4, 1.3e-4, 1.5e-4])


def niel_p(E):
    return 10 ** np.interp(np.log10(E), np.log10(_NP_E), np.log10(_NP_V))


def niel_e(E):
    v = 10 ** np.interp(np.log10(np.maximum(E, _NE_E[0])), np.log10(_NE_E), np.log10(_NE_V))
    return np.where(E < _NE_E[0], 0.0, v)


# ---- ranges in SiO2 [g/cm^2], E in MeV -------------------------------------
_P_BK = 1.75
_A_BK = 0.165 / 10.0 ** _P_BK


def range_p(E):
    return _A_BK * E ** _P_BK


def energy_p(R):
    return (R / _A_BK) ** (1.0 / _P_BK)


def range_e(E):                      # Katz-Penfold
    E = np.asarray(E, float)
    lo = 0.412 * E ** (1.265 - 0.0954 * np.log(np.maximum(E, 1e-6)))
    return np.where(E <= 2.5, lo, 0.530 * E - 0.106)


_EG = np.logspace(-3, 2, 4000)
_RG = range_e(_EG)


def energy_e(R):
    return np.interp(R, _RG, _EG, left=0.0, right=_EG[-1])


# ---- response: damage dose per unit incident omnidirectional fluence --------
P_GRID = np.logspace(np.log10(0.1), np.log10(400.0), 24)     # AP8 energies [MeV]
E_GRID = np.logspace(np.log10(0.04), np.log10(7.0), 22)       # AE8 energies [MeV]


def _response(Ein, rng, erng, niel_eff, thicknesses):
    """Vector w with D_d = sum_i w_i phi_in(E_i) for an isotropic omnidirectional
    differential fluence phi_in tabulated on Ein (piecewise linear in log E),
    after slab shielding (CSDA) from each side with weight 1/2."""
    Eout = np.logspace(-3, np.log10(Ein[-1]), 1500)
    mu, wmu = np.polynomial.legendre.leggauss(48)
    mu, wmu = 0.5 * (mu + 1.0), 0.5 * wmu                         # (0, 1]
    w = np.zeros(Ein.size)
    lE = np.log(Ein)
    for t in thicknesses:
        R_in = rng(Eout)[:, None] + t / mu[None, :]
        Ei = erng(R_in)                                            # (n_out, n_mu)
        jac = np.where(Ei > 0, _stopping_ratio(np.maximum(Ei, 1e-6), Eout[:, None], rng), 0.0)
        # hat-function weights of phi_in at Ei
        x = np.interp(np.log(np.clip(Ei, Ein[0], Ein[-1])), lE, np.arange(Ein.size))
        inside = (Ei >= Ein[0]) & (Ei <= Ein[-1])
        i0 = np.clip(np.floor(x).astype(int), 0, Ein.size - 2)
        fr = x - i0
        integrand = 0.5 * wmu[None, :] * jac * inside             # (n_out, n_mu)
        dE = np.gradient(Eout)[:, None]
        k = niel_eff(Eout)[:, None] * dE * integrand
        for j in range(mu.size):
            np.add.at(w, i0[:, j], k[:, j] * (1 - fr[:, j]))
            np.add.at(w, i0[:, j] + 1, k[:, j] * fr[:, j])
    return w


def _stopping_ratio(Ein, Eout, rng):
    """S(Ein)/S(Eout) = dEin/dEout along a CSDA path, from the range function."""
    h = 1e-4
    S = lambda E: 2 * h * E / (rng(E * (1 + h)) - rng(E * (1 - h)))
    return S(Ein) / S(Eout)


W_P = _response(P_GRID, range_p, energy_p, niel_p, (T_FRONT, T_BACK))
_NE1 = float(niel_e(np.array([1.0]))[0])
# Electron calibration: with the digitized NIEL the electron D_d of the
# SPENVIS/SAVANT benchmark (5093 km, 57 deg, 1 yr, 12 mil; Walters et al.
# Table 1: 6.0e8 SAVANT, 5.4e8 MULASSIS) comes out 3.0e8, i.e. 1.8-2.0x low
# (NIEL shape near the 0.25 MeV threshold). Protons match (4.0e10 vs
# 3.3e10 / 3.8e10). KAPPA_E = 1.9 brings electrons onto the benchmark and a
# 15-yr GEO 6-mil 3J array to P/P0 ~ 0.90 (typical); see degradation_check.
KAPPA_E = 1.9
W_E = KAPPA_E * R_EP * _response(E_GRID, range_e, energy_e,
                                 lambda E: niel_e(E) * (niel_e(E) / _NE1) ** (N_EXP - 1.0), (T_FRONT, T_BACK))


def remaining_power(Dd):
    return 1.0 - C_FIT * np.log10(1.0 + np.asarray(Dd) / DX)


# ---- IRBEM AE8/AP8, batched --------------------------------------------------
_LIB = None
NT_MAX, NE_MAX = 100000, 25


def _lib():
    global _LIB
    if _LIB is None:
        import spacepy.irbempy as ib
        _LIB = ctypes.CDLL(os.path.join(os.path.dirname(ib.__file__), "libirbem.so"))
    return _LIB


def aep8(which, E, xyz_re, year=2027, doy=1, ut=0.0):
    """Omnidirectional differential flux [#/cm^2/s/MeV], shape (n_pts, n_E).
    which: 2 = AE8MAX electrons, 3 = AP8MIN protons. xyz_re: Earth-fixed [Re]."""
    out = []
    for s in range(0, xyz_re.shape[0], NT_MAX):
        xyz = xyz_re[s:s + NT_MAX]
        n = xyz.shape[0]
        en = np.zeros((NE_MAX, 2)); en[:len(E), 0] = E
        iy = np.zeros(NT_MAX, np.int32); iy[:n] = year
        idy = np.zeros(NT_MAX, np.int32); idy[:n] = doy
        u = np.zeros(NT_MAX); u[:n] = ut
        x1, x2, x3 = np.zeros(NT_MAX), np.zeros(NT_MAX), np.zeros(NT_MAX)
        x1[:n], x2[:n], x3[:n] = xyz.T
        flux = np.zeros((NE_MAX, NT_MAX))
        i4 = lambda v: ctypes.byref(ctypes.c_int32(v))
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        _lib().fly_in_nasa_aeap1_(i4(n), i4(1), i4(which), i4(1), i4(len(E)), P(en), P(iy), P(idy), P(u),
                                  P(x1), P(x2), P(x3), P(flux))
        f = flux[:len(E), :n].T
        out.append(np.where(f > 0, f, 0.0))
    return np.concatenate(out)


# ---- trajectory sampling -----------------------------------------------------
def positions(Y, t, n_orb=24):
    """Earth-fixed positions [Re] at n_orb times uniformly spread over one
    orbit after each mean-element sample. Y (M, 8), t (M,) [s]."""
    from constants import MU_EARTH
    p, f, g, h, k, ell = (Y[:, i][:, None] for i in range(6))
    e2 = f * f + g * g
    a = p / (1 - e2)
    P = 2 * np.pi * np.sqrt(a ** 3 / MU_EARTH)
    frac = np.arange(n_orb)[None, :] / n_orb
    L = mee.mean_to_true_longitude(f, g, ell + 2 * np.pi * frac)
    shp = np.broadcast_shapes(p.shape, frac.shape)
    r, _ = mee.mee_to_rv(*[np.broadcast_to(x, shp) for x in (p, f, g, h, k)], L)
    th = geo.gmst(C.JD0 + (t[:, None] + frac * P) / DAY_TO_SEC)
    c, s = np.cos(-th), np.sin(-th)
    x = c * r[..., 0] - s * r[..., 1]
    y = s * r[..., 0] + c * r[..., 1]
    return np.stack([x, y, r[..., 2]], -1) / R_EARTH


def degradation(s, dt_day=0.25, n_orb=96):
    """Damage-dose rate history and P/P0 along a saved solution (to T_ops).
    Sampling: on GTO (e = 0.73) 1 d x 24/orbit over-estimated D_d by ~20 %
    (perigee belt passes under-resolved); 0.25 d x 96/orbit is converged to
    ~1 % (0.1 d x 192 and 1 h x 360 agree)."""
    t, Y = timeline(s)
    t, idx = np.unique(t, return_index=True)
    Y = Y[idx]
    tk = np.arange(0.0, t[-1], dt_day * DAY_TO_SEC) + 0.5 * dt_day * DAY_TO_SEC
    Yk = np.stack([np.interp(tk, t, Y[:, c]) for c in range(8)], -1)
    xyz = positions(Yk, tk, n_orb).reshape(-1, 3)
    fp = aep8(3, P_GRID, xyz).reshape(tk.size, n_orb, -1).mean(1)      # orbit-averaged
    fe = aep8(2, E_GRID, xyz).reshape(tk.size, n_orb, -1).mean(1)
    rate_p, rate_e = fp @ W_P, fe @ W_E                                   # MeV/g/s
    Dd_p = np.cumsum(rate_p) * dt_day * DAY_TO_SEC
    Dd_e = np.cumsum(rate_e) * dt_day * DAY_TO_SEC
    PP0 = remaining_power(Dd_p + Dd_e)
    # impulse the optimizer assumed (constant power) that the degraded array lacks
    on = (tk >= s["t_arc"][0]) & (tk <= s["t_arc"][-1])
    duty = np.where(on, np.interp(tk, s["t_arc"], s["duty"]), 0.0)
    lost = float(np.sum(duty * (1 - PP0)) / max(np.sum(duty), 1e-12))
    burn_days = float(np.sum(duty) * dt_day)                 # full-thrust-equivalent days
    arr = s["t_arc"][-1]
    i_arr = min(np.searchsorted(tk, arr), tk.size - 1)
    return dict(t=tk, Dd_p=Dd_p, Dd_e=Dd_e, PP0=PP0, impulse_lost=lost,
                PP0_arrival=float(PP0[i_arr]), PP0_end=float(PP0[-1]),
                Dd_end=float(Dd_p[-1] + Dd_e[-1]), frac_p=float(Dd_p[-1] / (Dd_p[-1] + Dd_e[-1] + 1e-300)),
                extra_days=lost * burn_days)


def station_rate(alt, inc_deg, n_t=73, n_orb=48):
    """On-station D_d per year [MeV/g/yr] for a circular orbit (same shielding)."""
    from constants import MU_EARTH
    a = R_EARTH + alt
    x = np.array(mee.coe_to_mee(a, 0.0, np.deg2rad(inc_deg), 0.0, 0.0, 0.0)[:5])
    tk = np.linspace(0, 365.25 * DAY_TO_SEC, n_t, endpoint=False)
    Yk = np.zeros((n_t, 8)); Yk[:, :5] = x; Yk[:, 5] = np.sqrt(MU_EARTH / a ** 3) * tk * 0.987
    xyz = positions(Yk, tk, n_orb).reshape(-1, 3)
    return float((aep8(3, P_GRID, xyz).mean(0) @ W_P + aep8(2, E_GRID, xyz).mean(0) @ W_E) * 365.25 * DAY_TO_SEC)


STATION = {"drag": (C.A_GPS - R_EARTH, 55.0, 12, "GPS"), "geo_gto": (geo.A_GEO - R_EARTH, 0.0, 15, "GEO"),
           "geo_leo": (geo.A_GEO - R_EARTH, 0.0, 15, "GEO")}
CASE_LABEL = {"drag": "GPS Walker (LEO 500 km)", "geo_gto": "SBAS GEO from GTO", "geo_leo": "SBAS GEO from LEO"}


def report(out, tags):
    """Table (stdout + mee/plots/degradation.md) and figure mee/plots/degradation.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = {tag: station_rate(*STATION[tag][:2]) for tag in tags}
    L = ["| deployment | case | sats | P/P0 at arrival: mean (worst) | impulse not delivered: mean (max) "
         "| extra full-thrust days | D_d [MeV/g] | = on-station years | proton share | 5 g/cm2 TID [rad] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        for case in ("fuel", "knee", "dose"):
            rows = [(f, d, r) for tg, n, c, f, d, r in out if tg == tag and c == case]
            if not rows:
                continue
            pa = np.array([r["PP0_arrival"] for *_, r in rows]); il = np.array([r["impulse_lost"] for *_, r in rows])
            dd = np.array([r["Dd_end"] for *_, r in rows]); fp = np.array([r["frac_p"] for *_, r in rows])
            ex = np.array([r["extra_days"] for *_, r in rows]); tid = np.array([d for f, d, r in rows])
            L.append(f"| {CASE_LABEL[tag]} | {case} | {len(rows)} | {pa.mean():.3f} ({pa.min():.3f}) | "
                     f"{100*il.mean():.1f} % ({100*il.max():.1f} %) | {ex.mean():.1f} | {dd.mean():.2e} | "
                     f"{dd.mean()/rates[tag]:.1f} | {100*fp.mean():.0f} % | {tid.mean():.0f} |")
    yrs = {tag: STATION[tag][2] for tag in tags}
    L += ["", "On-station reference (same cell, cover and substrate): " + "; ".join(
        f"{STATION[t][3]} {rates[t]:.2e} MeV/g/yr -> P/P0 after {yrs[t]} yr = {remaining_power(yrs[t]*rates[t]):.3f}"
        for t in dict.fromkeys(tags) if t != "geo_leo")]
    (ROOT / "plots" / "degradation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    sty = {"fuel": "-", "knee": "-.", "dose": "--"}
    col = {"drag": "#5b3a8c", "geo_gto": "#1f5fa8", "geo_leo": "#d1495b"}
    for tag in tags:
        for case in ("fuel", "knee", "dose"):
            rows = [r for tg, n, c, f, d, r in out if tg == tag and c == case]
            if rows:
                T = min(r["t"].size for r in rows)
                m = np.mean([r["PP0"][:T] for r in rows], 0)
                ax[0].plot(rows[0]["t"][:T] / DAY_TO_SEC, m, sty[case], color=col[tag], lw=1.4,
                           label=f"{CASE_LABEL[tag]}, {case}")
    for tag in tags:
        if tag != "geo_leo":
            ax[0].axhline(remaining_power(STATION[tag][2] * rates[tag]), color=col[tag], lw=0.6, ls=":")
    ax[0].set_xlabel("t [days]"); ax[0].set_ylabel("remaining array power P/P0 (3J, 6 mil cover)")
    ax[0].set_title("Array degradation during the transfer (mean over satellites)\n"
                    "dotted: whole on-station design life (GPS 12 yr, GEO 15 yr)", fontsize=10)
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7, ncol=1, loc="lower left")
    xs, labels = [], []
    for i, tag in enumerate(tags):
        for j, case in enumerate(("fuel", "knee", "dose")):
            rows = [r for tg, n, c, f, d, r in out if tg == tag and c == case]
            if not rows:
                continue
            x = i * 4 + j
            il = 100 * np.array([r["impulse_lost"] for r in rows])
            ax[1].bar(x, il.mean(), color=col[tag], alpha=[1.0, 0.7, 0.45][j])
            ax[1].plot([x, x], [il.min(), il.max()], "k-", lw=0.8)
            xs.append(x); labels.append(f"{STATION[tag][3]}{'←LEO' if tag == 'geo_leo' else ('←GTO' if tag == 'geo_gto' else '')}\n{case}")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labels, fontsize=7)
    ax[1].set_ylabel("impulse assumed but not delivered [%]")
    ax[1].set_title("Error of the constant-power assumption: ∫duty·(1 − P/P0) / ∫duty\n(bars: mean, whiskers: satellite range)", fontsize=10)
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(ROOT / "plots" / "degradation.png", dpi=140); plt.close(fig)


def solutions(tag, R):
    from mee.animate import knee_of
    if tag.startswith("geo"):
        names = [n for n, *_ in geo.SATS]
    else:
        names = [f"p{j}k{k}" for j in range(C.P_PLANES) for k in range(4)]
    for name in names:
        for case in ("fuel", "knee", "dose"):
            s = R.get(f"{name}_{case}") if case != "knee" else (R.get(f"{name}_knee") or knee_of(R, name))
            if ok(s):
                yield name, case, s


def _one(args):
    tag, name, case, path = args
    d = dict(np.load(path, allow_pickle=True))
    s = {k: (v.item() if v.ndim == 0 else v) for k, v in d.items()}
    r = degradation(s)
    return tag, name, case, float(s["fuel"]), float(s["dose"]), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["drag", "geo_gto", "geo_leo"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from multiprocessing import Pool
    jobs = []
    for tag in a.tags:
        res = ROOT / "results" / tag
        R = load_all(res)
        for name, case, s in solutions(tag, R):
            fn = res / f"{s['name']}.npz"
            jobs.append((tag, name, case, str(fn)))
    with Pool(a.workers) as pool:
        out = pool.map(_one, jobs)
    arrs = {}
    for i, (tag, name, case, fuel, dose, r) in enumerate(out):
        arrs[f"{tag}|{name}|{case}"] = np.array([fuel, dose, r["Dd_end"], r["frac_p"], r["PP0_arrival"],
                                                 r["PP0_end"], r["impulse_lost"]])
        arrs[f"{tag}|{name}|{case}|t"] = r["t"]
        arrs[f"{tag}|{name}|{case}|PP0"] = r["PP0"]
    np.savez(ROOT / "results" / "degradation.npz", **arrs)
    report(out, a.tags)


if __name__ == "__main__":
    main()
