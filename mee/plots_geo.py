"""GEO SBAS post-processing: knee selection, plots, tables.

    python -m mee.plots_geo --tags geo_gto geo_leo

Per tag (mee/results/<tag> -> mee/plots/<tag>):
  saves <sat>_knee.npz (lowest dose within +2 kg of min-fuel), then
  pareto.png, histories.png, longitudes.png, tables.md.
With both tags: mee/plots/geo_compare.png (GTO vs LEO fronts on one axes).

Thin-shield dose is re-integrated post hoc along the saved (5 g/cm^2-optimal)
trajectories; it is not re-optimized.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants import R_EARTH, DAY_TO_SEC
from mee import averaged as av, environment as env, geo
from mee.plots import ROOT, load_all, ok, timeline, _save, nondominated
from mee.animate import knee_of

CASES = ("fuel", "knee", "dose")
MARK = {"fuel": "o", "knee": "D", "dose": "s"}
INJ_LABEL = {"geo_gto": "GTO 250 × 35 786 km, 27°", "geo_leo": "LEO 500 km, 28.5°"}


def save_knees(R, res_dir):
    for name, *_ in geo.SATS:
        if not ok(R.get(f"{name}_fuel")):
            continue
        k = dict(knee_of(R, name))
        k["knee_of"] = k["name"]
        k["name"] = f"{name}_knee"
        np.savez(res_dir / f"{name}_knee.npz", **k)
        R[f"{name}_knee"] = k


def front(R, name):
    pts = [(s["dose"], s["fuel"], key) for key in ["fuel"] + [f"eps{i}" for i in range(32)]
           if ok(s := R.get(f"{name}_{key}"))]
    return nondominated(sorted(pts))


def dose_along(s, shield):
    """Dose t = 0 -> T_ops [rad] along the saved mean-element history, any shield curve."""
    t, Y = timeline(s)
    t, idx = np.unique(t, return_index=True)
    Y = Y[idx]
    L = 2 * np.pi * np.arange(240) / 240
    cL, sL = np.cos(L), np.sin(L)
    p, f, g = Y[:, :1], Y[:, 1:2], Y[:, 2:3]
    w = av._weights(p, f, g, cL, sL)
    r = p / (1 + f * cL + g * sL)
    rate = np.sum(w * env.dose_rate(r - R_EARTH, shield), axis=1)
    return float(np.trapezoid(rate, t))


def plot_pareto(R, out, tag):
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, sys, _, _ in geo.SATS:
        pts = front(R, name)
        if not pts:
            continue
        c = geo.SYSTEM_COLORS[sys]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=c, lw=0.9, alpha=0.8)
        for case in CASES:
            s = R.get(f"{name}_{case}")
            if ok(s):
                ax.plot(s["dose"], s["fuel"], MARK[case], color=c, ms=6, mec="k", mew=0.4)
        fs = R.get(f"{name}_feas")
        if ok(fs):
            ax.plot(fs["dose"], fs["fuel"], "*", color=c, ms=11, mec="k", mew=0.4)
    for sys, c in geo.SYSTEM_COLORS.items():
        ax.plot([], [], "-", color=c, label=sys)
    for case, m in MARK.items():
        ax.plot([], [], m, color="gray", mec="k", label=f"min-{case}" if case != "knee" else "knee (+2 kg)")
    ax.plot([], [], "*", color="gray", mec="k", ms=10, label="full thrust (no coasting)")
    ax.set_xlabel("dose to T_ops [rad(Si), 5 g/cm² Al]"); ax.set_ylabel("propellant [kg]")
    ax.set_title(f"SBAS GEO fuel–dose fronts from {INJ_LABEL[tag]}")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    _save(fig, out, "pareto")


def plot_compare(Rs, out):
    fig, ax = plt.subplots(figsize=(10, 6))
    for tag, R in Rs.items():
        ls = "-" if "gto" in tag else "--"
        for name, sys, _, _ in geo.SATS:
            pts = front(R, name)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=geo.SYSTEM_COLORS[sys], lw=0.9)
            for case in CASES:
                s = R.get(f"{name}_{case}")
                if ok(s):
                    ax.plot(s["dose"], s["fuel"], MARK[case], color=geo.SYSTEM_COLORS[sys], ms=5, mec="k", mew=0.3)
        ax.plot([], [], ls, color="k", label=INJ_LABEL[tag])
    for sys, c in geo.SYSTEM_COLORS.items():
        ax.plot([], [], "-", color=c, label=sys)
    ax.set_xscale("log")
    ax.set_xlabel("dose to T_ops [rad(Si), 5 g/cm² Al] (log)"); ax.set_ylabel("propellant [kg]")
    ax.set_title("SBAS GEO deployment: GTO start vs LEO start (o min-fuel, ◆ knee, ■ min-dose)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, ncol=2)
    _save(fig, out, "geo_compare")


def plot_histories(R, out, tag, names=("WAAS-117W", "EGNOS-31E", "GAGAN-83E", "QZS-3")):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for name in names:
        sys = next(s[1] for s in geo.SATS if s[0] == name)
        c = geo.SYSTEM_COLORS[sys]
        for case, ls in (("fuel", "-"), ("dose", "--")):
            s = R.get(f"{name}_{case}")
            if not ok(s):
                continue
            t, Y = timeline(s)
            td = t / DAY_TO_SEC
            e = np.hypot(Y[:, 1], Y[:, 2]); a = Y[:, 0] / (1 - e * e)
            lab = f"{name} {case}"
            ax[0, 0].plot(td, a * (1 - e) - R_EARTH, ls, color=c, lw=1, label=lab)
            ax[0, 0].plot(td, a * (1 + e) - R_EARTH, ls, color=c, lw=0.5)
            ax[0, 1].plot(td, e, ls, color=c, lw=1)
            ax[0, 2].plot(td, np.rad2deg(2 * np.arctan(np.hypot(Y[:, 3], Y[:, 4]))), ls, color=c, lw=1)
            arr = t >= s["t_end"] - 15 * DAY_TO_SEC               # last 15 days: drift onto station
            ax[1, 0].plot(td[arr], geo.longitude(Y[arr], t[arr]), ls, color=c, lw=1.5)
            ax[1, 1].plot(td, Y[:, 6], ls, color=c, lw=1)
            ax[1, 2].plot(td, Y[:, 7], ls, color=c, lw=1)
        ax[1, 0].axhline(next(s[3] for s in geo.SATS if s[0] == name), color=c, lw=0.5, ls=":")
    ax[0, 0].set_yscale("log"); ax[0, 0].set_ylabel("perigee (thick) / apogee (thin) alt [km]")
    ax[0, 1].set_ylabel("e"); ax[0, 2].set_ylabel("i [deg]")
    ax[1, 0].set_ylabel("sub-satellite longitude, last 15 d [deg E]"); ax[1, 1].set_ylabel("mass [kg]")
    ax[1, 2].set_ylabel("accumulated dose [rad]")
    for a_ in ax.flat:
        a_.set_xlabel("t [days]"); a_.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"SBAS GEO from {INJ_LABEL[tag]}: min-fuel (solid) vs min-dose (dashed)")
    _save(fig, out, "histories")


def plot_longitudes(R, out, tag):
    fig, ax = plt.subplots(figsize=(11, 2.8))
    for i, (name, sys, _, lon) in enumerate(geo.SATS):
        c = geo.SYSTEM_COLORS[sys]
        ax.plot(lon, 0, "|", color=c, ms=25, mew=2)
        ax.annotate(name, (lon, 0.35), ha="center", fontsize=7, rotation=90, color=c)
        for j, case in enumerate(CASES):
            s = R.get(f"{name}_{case}")
            if ok(s):
                ax.plot(geo.longitude(s["y_end"], s["t_end"]), -0.3 - 0.2 * j, MARK[case], color=c, ms=5)
    ax.set_xlim(-180, 180); ax.set_ylim(-1.0, 1.4); ax.set_yticks([])
    ax.set_xlabel("longitude at T_ops [deg E]  (ticks: station; o / ◆ / ■: achieved min-fuel / knee / min-dose)")
    ax.set_title(f"GEO station check, {INJ_LABEL[tag]}"); ax.grid(alpha=0.3, axis="x")
    _save(fig, out, "longitudes")


def tables(R, out, tag):
    L = []
    ref = R.get("ref")
    t_ops = next((R[f"{n}_fuel"]["t_end"] for n, *_ in geo.SATS if f"{n}_fuel" in R), np.nan)
    if ref:
        L += [f"Reference (constant max thrust, no coasting, min time): {ref['dt']/DAY_TO_SEC:.2f} d, "
              f"{ref['fuel']:.2f} kg, {ref['dose']:.1f} rad; T_ops = {t_ops/DAY_TO_SEC:.0f} d", ""]
    L += ["| satellite | case | wait [d] | arc [d] | propellant [kg] | dose 5 g/cm² [rad] | transfer dose [rad] "
          "| thin-shield dose [rad] | lon err at T_ops [deg] | min perigee [km] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tot = {c: [0, 0.0, 0.0, 0.0] for c in CASES + ("feas",)}
    for name, sys, host, lon in geo.SATS:
        for case in ("feas",) + CASES:
            s = R.get(f"{name}_{case}")
            if not ok(s):
                L.append(f"| {name} | {case} | — | — | — | — | — | — | — | — |")
                continue
            thin = dose_along(s, "thin")
            dl = geo.longitude(s["y_end"], s["t_end"]) - lon
            ya = s["y_arc"]; rp = np.min(ya[:, 0] / (1 + np.hypot(ya[:, 1], ya[:, 2]))) - R_EARTH
            L.append(f"| {name} | {case} | {s['w']/DAY_TO_SEC:.2f} | {s['dt']/DAY_TO_SEC:.2f} | {s['fuel']:.2f} | "
                     f"{s['dose']:.1f} | {s['dose_transfer']:.1f} | {thin:.3g} | {dl:+.1e} | {rp:.0f} |")
            t_ = tot[case]; t_[0] += 1; t_[1] += s["fuel"]; t_[2] += s["dose"]; t_[3] += thin
    L += ["", "| case | sats converged | mean propellant [kg] | mean dose 5 g/cm² [rad] | mean thin-shield dose [rad] |",
          "|---|---|---|---|---|"]
    for case, (n, f, d, th) in tot.items():
        if n:
            L.append(f"| {case} | {n}/{len(geo.SATS)} | {f/n:.2f} | {d/n:.1f} | {th/n:.3g} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["geo_gto", "geo_leo"])
    a = ap.parse_args()
    Rs = {}
    for tag in a.tags:
        res = ROOT / "results" / tag
        if not res.exists():
            continue
        R = load_all(res)
        save_knees(R, res)
        out = ROOT / "plots" / tag
        out.mkdir(parents=True, exist_ok=True)
        plot_pareto(R, out, tag); plot_histories(R, out, tag); plot_longitudes(R, out, tag)
        tot = tables(R, out, tag)
        print(tag, {c: f"{v[0]} sats, {v[1]/max(v[0],1):.1f} kg, {v[2]/max(v[0],1):.0f} rad" for c, v in tot.items()})
        Rs[tag] = R
    if len(Rs) == 2:
        plot_compare(Rs, ROOT / "plots")
    print("wrote plots")


if __name__ == "__main__":
    main()
