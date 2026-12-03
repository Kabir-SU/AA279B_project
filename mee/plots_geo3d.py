"""Three-objective (propellant, TID, D_d) fronts for the GEO-3D runs.

    python -m mee.plots_geo3d --tag geo_gto3d

Points per satellite: min-fuel, the min-TID and min-D_d epsilon chains, the
(TID, D_d) epsilon grid, and the full-thrust point. Non-dominated set in all
three objectives (minimize propellant, TID behind 5 g/cm^2, array D_d).
Writes mee/plots/<tag>/pareto3d.png and pareto3d.md.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mee import geo
from mee.degradation import remaining_power
from mee.plots import ROOT, load_all, ok, _save

SAT_COLORS = {"WAAS-117W": "#1f5fa8", "WAAS-125W": "#e0a100", "WAAS-129W": "#d1495b"}


def points(R, name):
    """[(fuel, TID, D_d, label, solution)] for one satellite."""
    out = []
    keys = [("fuel", "min-fuel")] + [(f"T_eps{i}", "TID chain") for i in range(32)] \
        + [(f"D_eps{i}", "DDD chain") for i in range(32)] \
        + [(f"G{i}{j}", "grid") for i in range(8) for j in range(8)]
    for key, lab in keys:
        s = R.get(f"{name}_{key}")
        if ok(s):
            out.append((s["fuel"], s["dose"], s["ddd"], lab, s))
    return out


def nondominated3(P):
    keep = []
    for a in P:
        dom = any(all(b[k] <= a[k] + 1e-9 for k in range(3)) and any(b[k] < a[k] - 1e-9 for k in range(3))
                  for b in P)
        if not dom:
            keep.append(a)
    return keep


def corners(P):
    """min-fuel, min-TID, min-D_d solutions."""
    return (min(P, key=lambda q: q[0]), min(P, key=lambda q: (q[1], q[0])), min(P, key=lambda q: (q[2], q[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="geo_gto3d")
    a = ap.parse_args()
    R = load_all(ROOT / "results" / a.tag)
    out = ROOT / "plots" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in SAT_COLORS if f"{n}_fuel" in R]

    fig = plt.figure(figsize=(16, 9))
    ax3 = fig.add_subplot(2, 3, (1, 4), projection="3d")
    axTF, axDF, axTD = fig.add_subplot(2, 3, 2), fig.add_subplot(2, 3, 3), fig.add_subplot(2, 3, 5)
    axP = fig.add_subplot(2, 3, 6)
    L = ["| satellite | point | propellant [kg] | TID 5 g/cm² [rad] | array D_d [MeV/g] | array P/P0 |",
         "|---|---|---|---|---|---|"]
    for n in names:
        c = SAT_COLORS[n]
        P = points(R, n)
        nd = nondominated3([q[:3] for q in P])
        f, t, d = (np.array([q[k] for q in P]) for k in range(3))
        nf, nt, nn = (np.array([q[k] for q in nd]) for k in range(3))
        ax3.scatter(t, d / 1e9, f, color=c, s=10, alpha=0.25)
        ax3.scatter(nt, nn / 1e9, nf, color=c, s=28, edgecolors="k", linewidths=0.4, label=f"{n} ({len(nd)} non-dominated)")
        for ax, x, y, xn, yn in ((axTF, t, f, nt, nf), (axDF, d / 1e9, f, nn / 1e9, nf), (axTD, t, d / 1e9, nt, nn / 1e9)):
            ax.scatter(x, y, color=c, s=8, alpha=0.25)
            ax.scatter(xn, yn, color=c, s=22, edgecolors="k", linewidths=0.4)
        mf, mt, md = corners([q[:3] for q in P])
        for q, mk, lab in ((mf, "o", "min-fuel"), (mt, "s", "min-TID"), (md, "^", "min-D_d")):
            for ax, x, y in ((axTF, q[1], q[0]), (axDF, q[2] / 1e9, q[0]), (axTD, q[1], q[2] / 1e9)):
                ax.plot(x, y, mk, color=c, ms=9, mec="k", mew=0.8)
            L.append(f"| {n} | {lab} | {q[0]:.2f} | {q[1]:.1f} | {q[2]:.3e} | {remaining_power(q[2]):.3f} |")
        L.append(f"| {n} | non-dominated / total points | {len(nd)} / {len(P)} | | | |")
        # propellant cost of protecting the arrays vs the electronics
        axP.scatter(remaining_power(nn), nt, c=nf, cmap="viridis", s=24, edgecolors=c, linewidths=0.8)
    ax3.set_xlabel("TID [rad]"); ax3.set_ylabel("D_d [1e9 MeV/g]"); ax3.set_zlabel("propellant [kg]")
    ax3.set_title("3-objective front (non-dominated outlined)"); ax3.legend(fontsize=8, loc="upper left")
    ax3.view_init(elev=22, azim=-130)
    axTF.set_xlabel("TID [rad]"); axTF.set_ylabel("propellant [kg]"); axTF.set_title("TID vs propellant")
    axDF.set_xlabel("array D_d [1e9 MeV/g]"); axDF.set_ylabel("propellant [kg]"); axDF.set_title("D_d vs propellant")
    axTD.set_xlabel("TID [rad]"); axTD.set_ylabel("array D_d [1e9 MeV/g]"); axTD.set_title("TID vs D_d")
    sc = axP.collections[-1] if axP.collections else None
    axP.set_xlabel("array P/P0 after transfer"); axP.set_ylabel("TID [rad]")
    axP.set_title("non-dominated set: array power vs TID (color: propellant)")
    if sc is not None:
        fig.colorbar(sc, ax=axP, label="propellant [kg]")
    for ax in (axTF, axDF, axTD, axP):
        ax.grid(alpha=0.3)
    axTF.plot([], [], "o", color="gray", mec="k", label="min-fuel")
    axTF.plot([], [], "s", color="gray", mec="k", label="min-TID")
    axTF.plot([], [], "^", color="gray", mec="k", label="min-D_d")
    axTF.legend(fontsize=8)
    fig.suptitle("WAAS GEOs from GTO 250 × 35 786 km, 27°: propellant vs ionizing dose (electronics) "
                 "vs displacement damage (solar arrays)", fontsize=12)
    _save(fig, out, "pareto3d")
    (out / "pareto3d.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
