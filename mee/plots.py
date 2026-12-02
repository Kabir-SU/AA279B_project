"""Figures from saved campaign results (no re-solving).

    python -m mee.plots [--tag base]
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants import R_EARTH, DAY_TO_SEC
from astro import wrap_to_pi
from mee import averaged as av, constellation as C, environment as env, mee

ROOT = Path(__file__).parent
PLANE_COLORS = plt.cm.viridis(np.linspace(0.0, 0.9, C.P_PLANES))


def load_all(res_dir):
    out = {}
    for f in sorted(res_dir.glob("*.npz")):
        d = dict(np.load(f, allow_pickle=True))
        out[f.stem] = {k: (v.item() if v.ndim == 0 else v) for k, v in d.items()}
    return out


def ok(s):
    return s is not None and s["resid_norm"] < 1e-5


def timeline(s, n_coast=150):
    """Full 0..T_ops averaged history (t [s], Y (M, 8))."""
    cfg = av.Config(jd0=C.JD0)
    if "y_wait" in s:                                  # drag-aware wait history
        tw, Yw = s["t_wait"], s["y_wait"]
    else:
        tw = np.linspace(0.0, s["w"], n_coast)
        Yw = av.coast(np.repeat(s["y0"][None], n_coast, 0), tw, cfg)
    tc = np.linspace(0.0, s["t_end"] - s["w"] - s["dt"], n_coast)
    Yc = av.coast(np.repeat(s["y_arr"][None], n_coast, 0), tc, cfg)
    t = np.concatenate([tw, s["t_arc"], s["w"] + s["dt"] + tc])
    return t, np.concatenate([Yw, s["y_arc"], Yc])


def coe(Y):
    p, f, g, h, k = (Y[:, i] for i in range(5))
    e = np.hypot(f, g)
    return p / (1 - e * e), e, 2 * np.arctan(np.hypot(h, k)), np.arctan2(k, h)


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def plot_histories(R, out, j=3):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for key, ls in (("fuel", "-"), ("dose", "--")):
        s = R.get(f"p{j}k0_{key}")
        if not ok(s):
            continue
        t, Y = timeline(s)
        a, e, i, om = coe(Y)
        td = t / DAY_TO_SEC
        lab = f"min-{key}"
        ax[0, 0].plot(td, a - R_EARTH, ls, label=lab)
        ax[0, 1].plot(td, e, ls, label=lab)
        ax[0, 2].plot(td, np.rad2deg(i), ls, label=lab)
        ax[1, 0].plot(td, np.rad2deg(np.unwrap(om)), ls, label=lab)
        ax[1, 1].plot(td, Y[:, 6], ls, label=lab)
        ax[1, 2].plot(td, Y[:, 7], ls, label=lab)
    for a_, yl in zip(ax.flat, ["altitude [km]", "e", "i [deg]", "RAAN [deg] (unwrapped)",
                                "mass [kg]", "accumulated dose [rad(Si)]"]):
        a_.set_xlabel("t [days]"); a_.set_ylabel(yl); a_.grid(alpha=0.3)
    ax[0, 0].legend()
    fig.suptitle(f"Plane {j}, slot 0: averaged histories (wait -> spiral -> MEO coast)")
    _save(fig, out, f"histories_plane{j}")


def plot_costates(R, out, j=3):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a_, key in zip(ax, ("fuel", "dose")):
        s = R.get(f"p{j}k0_{key}")
        if not ok(s):
            continue
        tn = (s["w"] + np.linspace(0, s["dt"], s["lam_nodes"].shape[0])) / DAY_TO_SEC
        for c, name in enumerate(["λp", "λf", "λg", "λh", "λk"]):
            a_.plot(tn, s["lam_nodes"][:, c], "o-", label=name)
        if s["use_eta"]:
            a_.plot(tn, s["eta_nodes"], "s--", color="k", label="η̄_cut")
        a_.set_title(f"plane {j} min-{key}"); a_.set_xlabel("t [days]"); a_.grid(alpha=0.3)
    ax[0].set_ylabel("costate / cut-off"); ax[0].legend(ncol=3, fontsize=8)
    _save(fig, out, f"costates_plane{j}")


def plot_duty(R, out):
    fig, ax = plt.subplots(C.P_PLANES, 1, figsize=(11, 10), sharex=True)
    for j in range(C.P_PLANES):
        for key, ls in (("fuel", "-"), ("dose", "--")):
            s = R.get(f"p{j}k0_{key}")
            if ok(s):
                ax[j].plot(s["t_arc"] / DAY_TO_SEC, s["duty"], ls, label=f"min-{key}")
        ax[j].set_ylabel(f"P{j} duty"); ax[j].set_ylim(0, 1.05); ax[j].grid(alpha=0.3)
    ax[0].legend(loc="lower right"); ax[-1].set_xlabel("t [days]")
    fig.suptitle("Orbit-averaged thrust duty (eclipse × effectivity throttle); zero = waiting/coasting")
    _save(fig, out, "duty_timeline")


def plot_dose_profile(R, out):
    alt, d5 = env.dose_points("5gcm2")
    _, dth = env.dose_points("thin")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    xs = np.geomspace(200, 70000, 400)
    ax[0].loglog(xs, env.dose_rate(xs) * DAY_TO_SEC, label="5 g/cm² Al (used)")
    ax[0].loglog(alt, d5, "o", ms=3, color="C0")
    ax[0].loglog(xs, env.dose_rate(xs, "thin") * DAY_TO_SEC, label="thin shell (1e-4 g/cm²)")
    ax[0].loglog(alt, dth, "o", ms=3, color="C1")
    ax[0].axvline(C.PARK_ALT, color="gray", ls=":"); ax[0].axvline(C.A_GPS - R_EARTH, color="gray", ls=":")
    ax[0].set_xlabel("altitude [km]"); ax[0].set_ylabel("dose rate [rad(Si)/day]")
    ax[0].set_title("Badavi (2013) Fig. 11, hand-digitized"); ax[0].legend(); ax[0].grid(alpha=0.3, which="both")
    for j in range(C.P_PLANES):
        s = R.get(f"p{j}k0_fuel")
        if ok(s):
            t, Y = timeline(s)
            ax[1].plot(t / DAY_TO_SEC, Y[:, 7], color=PLANE_COLORS[j], label=f"P{j}")
            s2 = R.get(f"p{j}k0_dose")
            if ok(s2):
                t2, Y2 = timeline(s2)
                ax[1].plot(t2 / DAY_TO_SEC, Y2[:, 7], "--", color=PLANE_COLORS[j])
    ax[1].set_xlabel("t [days]"); ax[1].set_ylabel("accumulated dose [rad]")
    ax[1].set_title("solid: min-fuel, dashed: min-dose"); ax[1].legend(ncol=3, fontsize=8); ax[1].grid(alpha=0.3)
    _save(fig, out, "dose_profile")


def pareto_points(R, j, k=0, branch=0):
    tag = f"p{j}k{k}" + (f"b{branch}" if branch else "")
    pts = []
    for key in ["dose"] + [f"eps{i}" for i in range(10)] + ["fuel"]:
        s = R.get(f"{tag}_{key}")
        if ok(s):
            pts.append((s["dose"], s["fuel"], key))
    return sorted(pts)


def nondominated(pts):
    """Subset of (dose, fuel, key) points not dominated in both objectives."""
    keep = []
    for d, f, k_ in sorted(pts):
        if not keep or f < keep[-1][1] - 1e-6:
            keep.append((d, f, k_))
    return keep


def full_thrust_point(R, j, k=0, branch=0):
    s = R.get(f"p{j}k{k}" + (f"b{branch}" if branch else "") + "_feas")
    return (s["dose"], s["fuel"]) if ok(s) else None


def plot_pareto(R, out):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for j in range(C.P_PLANES):
        for b, mk in ((0, "o-"), (1, "s:")):
            pts = pareto_points(R, j, 0, b)
            if pts:
                d, f, _ = zip(*pts)
                ax.plot(d, f, "o" if b == 0 else "s", color=PLANE_COLORS[j], ms=3, alpha=0.3)
                d, f, _ = zip(*nondominated(pts))
                ax.plot(d, f, mk, color=PLANE_COLORS[j], ms=4,
                        label=f"P{j}" + (" (+1 RAAN cycle wait)" if b else ""))
            ft = full_thrust_point(R, j, 0, b)
            if ft:
                ax.plot(*ft, "*", color=PLANE_COLORS[j], ms=11, mec="k", mew=0.5)
    ref = R.get("ref")
    ax.set_xlabel("dose to T_ops [rad(Si), 5 g/cm² Al]"); ax.set_ylabel("propellant [kg]")
    ax.plot([], [], "*", color="gray", ms=11, mec="k", mew=0.5, label="full-thrust (no coasting)")
    ax.set_title("Fuel–radiation Pareto fronts, slot 0 of each plane"
                 + (f"\n(min-time reference: {ref['fuel']:.1f} kg)" if ref else ""))
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    _save(fig, out, "pareto")


def plot_per_sat(R, out):
    keys = ("fuel", "dose")
    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    width = 0.38
    x = np.arange(C.T_SATS)
    labels = [f"P{j}S{k}" for j in range(C.P_PLANES) for k in range(4)]
    for m, key in enumerate(keys):
        vals = np.full((4, C.T_SATS), np.nan)
        for j in range(C.P_PLANES):
            for k in range(4):
                s = R.get(f"p{j}k{k}_{key}")
                if ok(s):
                    vals[:, 4 * j + k] = [s["fuel"], s["dose"], s["w"] / DAY_TO_SEC,
                                          (s["w"] + s["dt"]) / DAY_TO_SEC]
        for r in range(4):
            ax[r].bar(x + (m - 0.5) * width, vals[r], width, label=f"min-{key}")
    for a_, yl in zip(ax, ["propellant [kg]", "dose to T_ops [rad]", "LEO wait [d]", "arrival [d]"]):
        a_.set_ylabel(yl); a_.grid(alpha=0.3, axis="y")
    ax[0].legend(); ax[-1].set_xticks(x, labels, rotation=90)
    fig.suptitle("Per-satellite results, all 24 slots")
    _save(fig, out, "per_satellite")


def plot_constellation(R, out, key="fuel"):
    fig = plt.figure(figsize=(13, 5.5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ref = R.get("ref")
    for j in range(C.P_PLANES):
        for k in range(4):
            s = R.get(f"p{j}k{k}_{key}")
            if not ok(s):
                continue
            y = s["y_end"]
            om = np.arctan2(y[4], y[3])
            u = wrap_to_pi(y[5] - om)
            ax1.plot(np.rad2deg(om) % 360, np.rad2deg(u) % 360, "o", color=PLANE_COLORS[j])
            L = np.linspace(0, 2 * np.pi, 200)
            r, _ = mee.mee_to_rv(*[np.full_like(L, c) for c in y[:5]], L)
            ax2.plot(*r.T, color=PLANE_COLORS[j], lw=0.6)
            rs, _ = mee.mee_to_rv(*y[:5], y[5])          # e~0: mean ~ true longitude
            ax2.scatter(*rs, color=PLANE_COLORS[j], s=12)
    ax1.set_xlabel("RAAN at T_ops [deg]"); ax1.set_ylabel("argument of latitude at T_ops [deg]")
    ax1.set_title(f"Walker 24/6/1 slot check (min-{key})"); ax1.grid(alpha=0.3)
    ax2.set_title("Final constellation (averaged elements)")
    lim = 27000; ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim); ax2.set_zlim(-lim, lim)
    _save(fig, out, f"constellation_{key}")


def plot_eci(R, res_dir, out):
    f = res_dir / "eci_validation.npz"
    if not f.exists():
        return
    d = np.load(f, allow_pickle=True)
    names = list(d["names"])
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for i, nm in enumerate(names):
        t = d[f"t{i}"] / DAY_TO_SEC
        err = d[f"err{i}"]                      # (M, 4): da km, di deg, dRAAN deg, dell deg
        c = PLANE_COLORS[int(nm[1])]
        ls = "-" if nm.endswith("fuel") else "--"
        for a_, col in zip(ax.flat, range(4)):
            a_.plot(t, err[:, col], ls, color=c, lw=0.8, label=nm if col == 0 else None)
    for a_, yl in zip(ax.flat, ["Δa [km]", "Δi [deg]", "ΔRAAN [deg]", "Δ mean longitude [deg]"]):
        a_.set_xlabel("t [days]"); a_.set_ylabel(yl); a_.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Full ECI (J2) open-loop costate steering minus averaged solution")
    _save(fig, out, "eci_validation")


def tables(R, out):
    """Markdown tables of the key numbers -> <plots>/tables.md."""
    L = []
    ref = R.get("ref")
    if ref:
        L += [f"Reference (slot P0S0, min-time, no wait): {ref['dt']/DAY_TO_SEC:.2f} d, "
              f"{ref['fuel']:.2f} kg, {ref['dose']:.1f} rad", ""]
    L += ["| slot | case | wait [d] | arc [d] | arrive [d] | propellant [kg] | dose to T_ops [rad] | transfer dose [rad] | min perigee alt [km] | resid |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for j in range(C.P_PLANES):
        for k in range(4):
            for b in (0, 1):
                for key in ("feas", "fuel", "dose"):
                    nm = f"p{j}k{k}" + (f"b{b}" if b else "") + f"_{key}"
                    s = R.get(nm)
                    if s is None:
                        continue
                    ya = s["y_arc"]
                    rp = np.min(ya[:, 0] / (1.0 + np.hypot(ya[:, 1], ya[:, 2]))) - R_EARTH
                    L.append(f"| P{j}S{k}{' (+cycle)' if b else ''} | {key} | {s['w']/DAY_TO_SEC:.2f} | "
                             f"{s['dt']/DAY_TO_SEC:.2f} | {(s['w']+s['dt'])/DAY_TO_SEC:.2f} | {s['fuel']:.2f} | "
                             f"{s['dose']:.1f} | {s['dose_transfer']:.1f} | {rp:.0f} | {s['resid_norm']:.1e} |")
    L += ["", "Pareto points (slot 0 of each plane): dose [rad] / propellant [kg]", ""]
    for j in range(C.P_PLANES):
        for b in (0, 1):
            pts = nondominated(pareto_points(R, j, 0, b))
            if pts:
                L.append(f"- P{j}{' (+cycle)' if b else ''}: " +
                         ", ".join(f"{k_}: {d:.0f}/{f:.1f}" for d, f, k_ in pts))
    tot = {}
    for key in ("fuel", "dose"):
        vals = [R.get(f"p{j}k{k}_{key}") for j in range(C.P_PLANES) for k in range(4)]
        good = [v for v in vals if ok(v)]
        tot[key] = (len(good), sum(v["fuel"] for v in good), sum(v["dose"] for v in good))
    L += ["", "| constellation total | sats converged | propellant [kg] | dose summed over sats [rad] |",
          "|---|---|---|---|"]
    for key, (n, f, d) in tot.items():
        L.append(f"| all min-{key} | {n}/24 | {f:.1f} | {d:.0f} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    res_dir = ROOT / "results" / a.tag
    out = ROOT / "plots" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    R = load_all(res_dir)
    for j in range(C.P_PLANES):
        plot_histories(R, out, j)
        plot_costates(R, out, j)
    plot_duty(R, out)
    plot_dose_profile(R, out)
    plot_pareto(R, out)
    plot_per_sat(R, out)
    plot_constellation(R, out, "fuel")
    plot_constellation(R, out, "dose")
    plot_eci(R, res_dir, out)
    tables(R, out)
    print(f"wrote plots to {out}")


if __name__ == "__main__":
    main()
